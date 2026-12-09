//  Added warpreduce for the section which diverges in the previous version. This is a more efficient way to reduce the last 32 threads in a block.


#include <stdio.h> 
#include <cuda_runtime.h> 
#include <torch/extension.h>
#include <c10/cuda/CUDAException.h>

#define threadsPerBlock 256

__device__ __forceinline__ float warpReduceSum(float v) {
    for (int offset = 16; offset > 0; offset >>= 1)
        v += __shfl_down_sync(0xffffffff, v, offset);   // lane l gets v from lane l + offset
    return v;                                           // lane 0 holds the warp sum
}


__global__ void reduction(const float* d_A,float* d_O, int n){ 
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

torch::Tensor reducev1(torch::Tensor a){
	TORCH_CHECK(a.is_cuda(),"Inputs must be on the GPU");
	TORCH_CHECK(a.dtype() == torch::kFloat32,"Inputs and outputs must be float32");
	TORCH_CHECK(a.is_contiguous(),"Inputs must be contiguous");
	TORCH_CHECK(a.numel() > 0,"Inputs must have at least one element");



	int n = a.numel();
	int threads = threadsPerBlock;
	
	while(n > 1){
		int blocks = (n + threads - 1) / threads;
		auto o = torch::empty({blocks}, a.options());
		reduction<<<blocks, threads, sizeof(float) * threads>>>(a.data_ptr<float>(), o.data_ptr<float>(), n);
		C10_CUDA_KERNEL_LAUNCH_CHECK(); 
		a = o;
		n = blocks;
	}
	
	

	return a;


}


PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("reduce_v1", &reducev1, "Reduction kernel");
}
