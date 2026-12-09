// reduce.cu: four sum reductions (v0-v3) in one PyTorch extension, for test and benchmark.
//
// v0: tree in shared memory, __syncthreads() at every level
// v1: tree in shared memory for the cross-warp levels, warp shuffle for the last 6 levels
// v2: warp shuffle first, then one value per warp through shared memory
// v3: v2 + grid-stride loop (2 elements per thread per pass), grid from the GPU size

#include <climits>
#include <algorithm>
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>

#define threadsPerBlock 256

static_assert(threadsPerBlock % 32 == 0 && threadsPerBlock <= 1024,
              "Block size must be a multiple of 32 and at most 1024");
static_assert((threadsPerBlock & (threadsPerBlock - 1)) == 0 && threadsPerBlock >= 64,
              "v0 and v1 need a power-of-two block size of at least 64");

__device__ __forceinline__ float warpReduceSum(float v) {
    for (int offset = 16; offset > 0; offset >>= 1)
        v += __shfl_down_sync(0xffffffff, v, offset);   // lane l gets v from lane l + offset
    return v;                                           // lane 0 holds the warp sum
}

// ---------------------------------------------------------------- kernels

__global__ void reduce_v0_kernel(const float* d_A, float* d_O, int n) {
    extern __shared__ float sdata[];
    unsigned int tid = threadIdx.x;
    unsigned int i   = blockIdx.x * blockDim.x + tid;
    sdata[tid] = (i < n) ? d_A[i] : 0.0f;
    __syncthreads();
    for (unsigned int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) sdata[tid] += sdata[tid + s];
        __syncthreads();
    }
    if (tid == 0) d_O[blockIdx.x] = sdata[0];
}

__global__ void reduce_v1_kernel(const float* d_A, float* d_O, int n) {
    extern __shared__ float sdata[];
    unsigned int tid = threadIdx.x;
    unsigned int i   = blockIdx.x * blockDim.x + tid;
    sdata[tid] = (i < n) ? d_A[i] : 0.0f;
    __syncthreads();
    for (unsigned int s = blockDim.x / 2; s > 32; s >>= 1) {   // cross-warp levels
        if (tid < s) sdata[tid] += sdata[tid + s];
        __syncthreads();
    }
    if (tid < 32) {                                // all of warp 0, so the full mask is correct
        float v = sdata[tid] + sdata[tid + 32];    // level s = 32
        v = warpReduceSum(v);                      // levels 16, 8, 4, 2, 1
        if (tid == 0) d_O[blockIdx.x] = v;
    }
}

__global__ void reduce_v2_kernel(const float* d_A, float* d_O, int n) {
    __shared__ float warpSums[32];
    unsigned int tid = threadIdx.x;
    unsigned int i   = blockIdx.x * blockDim.x + tid;
    float v = (i < n) ? d_A[i] : 0.0f;
    v = warpReduceSum(v);
    if (tid % 32 == 0) warpSums[tid / 32] = v;
    __syncthreads();
    if (tid == 0) {
        float sum = 0.0f;
        for (unsigned int w = 0; w < blockDim.x / 32; ++w) sum += warpSums[w];
        d_O[blockIdx.x] = sum;
    }
}

__global__ void reduce_v3_kernel(const float* d_A, float* d_O, int n) {
    __shared__ float warpSums[32];
    unsigned int tid       = threadIdx.x;
    unsigned int blockSize = blockDim.x;
    unsigned int i         = blockIdx.x * (blockSize * 2) + tid;
    unsigned int gridSize  = blockSize * 2 * gridDim.x;
    float v = 0.0f;
    while (i < n) {
        v += d_A[i] + ((i + blockSize) >= n ? 0.0f : d_A[i + blockSize]);
        i += gridSize;
    }
    v = warpReduceSum(v);
    if (tid % 32 == 0) warpSums[tid / 32] = v;
    __syncthreads();
    if (tid == 0) {
        float sum = 0.0f;
        for (unsigned int w = 0; w < blockDim.x / 32; ++w) sum += warpSums[w];
        d_O[blockIdx.x] = sum;
    }
}

// ---------------------------------------------------------------- host side

using KernelFn = void (*)(const float*, float*, int);

// One driver for all versions. Each pass turns n values into one value per block,
// until one value is left.
//   elemsPerBlock: elements that one block covers in one pass
//   smemBytes:     dynamic shared memory per block (v0 and v1 only)
//   maxBlocks:     grid cap (v3 only), 0 = no cap
static torch::Tensor run_passes(torch::Tensor a, KernelFn kernel, int elemsPerBlock,
                                size_t smemBytes, int maxBlocks) {
    TORCH_CHECK(a.is_cuda(), "Input must be on the GPU");
    TORCH_CHECK(a.dtype() == torch::kFloat32, "Input must be float32");
    TORCH_CHECK(a.is_contiguous(), "Input must be contiguous");
    TORCH_CHECK(a.numel() > 0, "Input must have at least one element");
    TORCH_CHECK(a.numel() <= INT_MAX, "Input is too large for int indexing");

    const c10::cuda::CUDAGuard guard(a.device());             // use the GPU that holds a
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();    // use PyTorch's current stream

    int n = static_cast<int>(a.numel());
    while (n > 1) {
        int blocks = (n + elemsPerBlock - 1) / elemsPerBlock;
        if (maxBlocks > 0) blocks = std::min(blocks, maxBlocks);
        auto o = torch::empty({blocks}, a.options());
        kernel<<<blocks, threadsPerBlock, smemBytes, stream>>>(
            a.data_ptr<float>(), o.data_ptr<float>(), n);
        C10_CUDA_KERNEL_LAUNCH_CHECK();
        a = o;
        n = blocks;
    }
    return a.squeeze();
}

// Grid cap for v3: number of SMs x blocks of v3 that fit on one SM.
// Computed one time per device, so the query is not in the timed path.
static int v3_max_blocks(int dev) {
    static int cache[64] = {0};
    TORCH_CHECK(dev >= 0 && dev < 64, "Device index out of range");
    if (cache[dev] == 0) {
        int numSMs = 0, blocksPerSM = 0;
        C10_CUDA_CHECK(cudaDeviceGetAttribute(&numSMs, cudaDevAttrMultiProcessorCount, dev));
        C10_CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(
            &blocksPerSM, reduce_v3_kernel, threadsPerBlock, 0));
        TORCH_CHECK(numSMs * blocksPerSM > 0, "Occupancy query returned 0 blocks");
        cache[dev] = numSMs * blocksPerSM;
    }
    return cache[dev];
}

torch::Tensor reduce_v0(torch::Tensor a) {
    return run_passes(a, reduce_v0_kernel, threadsPerBlock, threadsPerBlock * sizeof(float), 0);
}

torch::Tensor reduce_v1(torch::Tensor a) {
    return run_passes(a, reduce_v1_kernel, threadsPerBlock, threadsPerBlock * sizeof(float), 0);
}

torch::Tensor reduce_v2(torch::Tensor a) {
    return run_passes(a, reduce_v2_kernel, threadsPerBlock, 0, 0);
}

torch::Tensor reduce_v3(torch::Tensor a) {
    TORCH_CHECK(a.is_cuda(), "Input must be on the GPU");
    const c10::cuda::CUDAGuard guard(a.device());
    int maxBlocks = v3_max_blocks(a.get_device());
    return run_passes(a, reduce_v3_kernel, 2 * threadsPerBlock, 0, maxBlocks);
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("reduce_v0", &reduce_v0, "Tree in shared memory, __syncthreads at every level");
    m.def("reduce_v1", &reduce_v1, "Tree in shared memory + warp shuffle for the last warp");
    m.def("reduce_v2", &reduce_v2, "Warp shuffle first, one value per warp in shared memory");
    m.def("reduce_v3", &reduce_v3, "v2 + grid-stride loop, grid from the GPU size");
}