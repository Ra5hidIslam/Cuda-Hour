#include <stdio.h> 
#include <cuda_runtime.h> 
#include <torch/extension.h>
#include <c10/cuda/CUDAException.h>

#define threadsPerBlock 256

__global__ void reduction(const float* d_A,float* d_O, int n){ 
	extern __shared__ float sdata[];
	unsigned int tid = threadIdx.x;
	unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
	sdata[tid] = (i < n) ? d_A[i] : 0.0f; // loading the data from global memory to shared memory
	__syncthreads();
	for (unsigned int s = blockDim.x / 2; s > 0 ; s>>=1){
		if(tid < s){
			sdata[tid] += sdata[tid + s];
		}
		__syncthreads();
	}

	if(tid == 0){
		d_O[blockIdx.x] = sdata[0];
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
    m.def("reduce_v0", &reducev1, "Reduction kernel");
}
