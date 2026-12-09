//  Warp wise reduction + shuffle down + grid stride loop.


#include <stdio.h> 
#include <cuda_runtime.h> 
#include <climits> 
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h> 
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>

#define threadsPerBlock 256


static_assert(threadsPerBlock % 32 == 0 && threadsPerBlock <= 1024,
              "Block size must be a multiple of 32 and at most 1024");

__device__ __forceinline__ float warpReduceSum(float v) {
    for (int offset = 16; offset > 0; offset >>= 1)
        v += __shfl_down_sync(0xffffffff, v, offset);   // lane l gets v from lane l + offset
    return v;                                           // lane 0 holds the warp sum
}

__global__ void reduction(const float* d_A,float* d_O, int n){ 
	unsigned int tid = threadIdx.x;
	unsigned int i = blockIdx.x * (blockDim.x * 2) + threadIdx.x;
    unsigned int gridSize = blockDim.x * 2 * gridDim.x;
    unsigned int blockSize = blockDim.x;
    float v = 0.0f; 
    
    while(i < n){
        v += d_A[i] +  ((i + blockSize) >=n ? 0.0f : d_A[i + blockSize]);
        i+=gridSize;
    }
    __syncthreads();

    v = warpReduceSum(v); 
    __shared__ float warpSums[32];
    if (tid % 32 == 0) warpSums[tid / 32] = v;
    __syncthreads();

    if (tid == 0) {
        float sum = 0.0f;
        for (unsigned int w = 0; w < blockDim.x / 32; ++w) sum += warpSums[w];
        d_O[blockIdx.x] = sum;                     // one thread, one write
    }

}

torch::Tensor reduce_v3(torch::Tensor a){
	TORCH_CHECK(a.is_cuda(),"Inputs must be on the GPU");
	TORCH_CHECK(a.dtype() == torch::kFloat32,"Inputs and outputs must be float32");
	TORCH_CHECK(a.is_contiguous(),"Inputs must be contiguous");
	TORCH_CHECK(a.numel() > 0,"Inputs must have at least one element");
    TORCH_CHECK(a.numel() <= INT_MAX, "Input is too large for int indexing");



    const c10::cuda::CUDAGuard guard(a.device());             // use the GPU that holds a
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();    // use PyTorch's current stream

    int n = static_cast<int>(a.numel());
    int dev, numSMs,blocksPerSM;
    const int threads = threadsPerBlock;
    cudaGetDevice(&dev);
    cudaDeviceGetAttribute(&numSMs, cudaDevAttrMultiProcessorCount, dev);
    cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blocksPerSM, reduction, threads, 0);
    int maxBlocks = numSMs * blocksPerSM;
    
    
    while(n > 1){
        int blocks = (n + (2*threads) - 1) / (2*threads);
        blocks = min(blocks, maxBlocks);
        auto o = torch::empty({blocks}, a.options());
        reduction<<<blocks, threads, 0, stream>>>(a.data_ptr<float>(), o.data_ptr<float>(), n);
        C10_CUDA_KERNEL_LAUNCH_CHECK();
        a = o;
        n = blocks;
        
    }
    return a.squeeze();
        


}


PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("reduce_v3", &reduce_v3, "Reduction kernel");
}
