//  Warp wise reduction instead of block wise reduction. This is more efficient as it reduces the number of synchronizations required.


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

__global__ void reduce_v2_kernel(const float* d_A,float* d_O, int n){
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

torch::Tensor reduce_v2(torch::Tensor a) {
    TORCH_CHECK(a.is_cuda(), "Input must be on the GPU");
    TORCH_CHECK(a.dtype() == torch::kFloat32, "Input must be float32");
    TORCH_CHECK(a.is_contiguous(), "Input must be contiguous");
    TORCH_CHECK(a.numel() > 0, "Input must have at least one element");
    TORCH_CHECK(a.numel() <= INT_MAX, "Input is too large for int indexing");

    const c10::cuda::CUDAGuard guard(a.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();

    int n = static_cast<int>(a.numel());
    const int threads = threadsPerBlock;

    while (n > 1) {
        int blocks = (n + threads - 1) / threads;   // v2: one element per thread
        auto o = torch::empty({blocks}, a.options());
        reduce_v2_kernel<<<blocks, threads, 0, stream>>>(a.data_ptr<float>(), o.data_ptr<float>(), n);
        C10_CUDA_KERNEL_LAUNCH_CHECK();
        a = o;
        n = blocks;
    }
    return a.squeeze();
}


PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("reduce_v2", &reduce_v2, "Reduction kernel");
}
