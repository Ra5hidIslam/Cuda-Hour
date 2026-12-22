// softmax.cu: row-wise softmax over a [rows, cols] float32 matrix, four versions in one
// PyTorch extension, for test and benchmark.
//
// v0: one thread per row, three passes over the row (max, sum of exp, write)
// v1: one thread per row, online softmax: one pass for (m, d), one pass to write
// v2: one block per row, each thread keeps its own (m, d), block combines the pairs
//     with a tree in shared memory
// v3: v2 + warp shuffle to combine the pairs + float4 loads and stores
//
// softmax_tuned.cu builds on v3: block size chosen per shape, and a tiled kernel for long rows.

#include <climits>
#include <cmath>
#include <algorithm>
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>

#define threadsPerBlock 256

static_assert(threadsPerBlock % 32 == 0 && threadsPerBlock <= 1024,
              "Block size must be a multiple of 32 and at most 1024");
static_assert((threadsPerBlock & (threadsPerBlock - 1)) == 0,
              "v2 uses a tree in shared memory, so the block size must be a power of two");

// The running state of online softmax for part of a row:
//   m = the largest value seen so far
//   d = sum over the values seen so far of exp(x - m)
// The empty part of a row is (m = -INFINITY, d = 0).
struct MD {
    float m;
    float d;
};

// Combine the states of two disjoint parts of the same row.
// Each d was summed against its own max, so both are brought to the new max before the add.
// If both maxima are -INFINITY, a.m - m would be (-inf) - (-inf) = NaN, so that case returns
// the empty state. It happens for threads with no element (cols < blockDim.x) and for rows
// that start with masked (-inf) values.
__device__ __forceinline__ MD md_combine(MD a, MD b) {
    // a is one part of the row and b is another part of the row
    float d; 
    float m = fmaxf(a.m,b.m);
    if (m == -INFINITY){    
        d = 0;
        a.d = d;
        a.m = m;
        return a;
    }
    d = a.d * expf(a.m - m) + b.d * expf(b.m - m);
    a.d = d;
    a.m = m;
    return a;

}

// Combine the (m, d) states of the 32 lanes of a warp. Same 5 steps as warpReduceSum in
// kernels/Reduction/reduce.cu, but each step moves two floats. Lane 0 ends with the result.
__device__ __forceinline__ MD warpReduceMD(MD v) {
    MD nv;
    for (int offset = 16; offset > 0; offset >>= 1){
        nv.m = __shfl_down_sync(0xffffffff, v.m, offset);   
        nv.d = __shfl_down_sync(0xffffffff, v.d, offset);
        v = md_combine(v,nv);   
    }
        
    return v;                                           
}

// ---------------------------------------------------------------- kernels

// v0: one thread per row, three passes.
// Launch: grid = ceil(rows / threadsPerBlock), block = threadsPerBlock.
// The 32 threads of a warp read 32 different rows at the same column, so their addresses are
// cols * 4 bytes apart and the loads are not coalesced.
__global__ void softmax_v0_kernel(const float* __restrict__ x, float* __restrict__ y,
                                  size_t rows, size_t cols) {
    unsigned int row = blockIdx.x * blockDim.x + threadIdx.x;
    if ( row >= rows){
        return;
    }
    float m = -INFINITY;
    size_t offset = row*cols;
    for(size_t i=0;i<cols;i++){
        m = fmaxf(m,x[offset + i]);
    }
    float s = 0.0f; 
    for(size_t i = 0;i<cols;i++){
        s+=expf(x[offset+i]-m);
    }
    float div = 1/s;
    for(size_t i = 0;i<cols;i++){
        y[offset + i] = expf(x[offset + i]-m) * div;
    }

}

// v1: one thread per row, online softmax. Same launch as v0, one read pass fewer.
__global__ void softmax_v1_kernel(const float* __restrict__ x, float* __restrict__ y,
                                  size_t rows, size_t cols) {
    unsigned int row = blockIdx.x * blockDim.x + threadIdx.x;
    if ( row >= rows){
        return;
    }
    size_t offset = row*cols;
    MD result{-INFINITY,0};
    for(size_t i =0;i < cols; i++){
        result = md_combine(result,{x[offset + i],1}); 
    }
    float divisor = 1/result.d;
    for(size_t i =0;i < cols; i++){
        y[offset + i] = expf(x[offset + i] - result.m) * divisor;
    }
}

// v2: one block per row, tree of (m, d) pairs in shared memory.
// Launch: grid = rows, block = threadsPerBlock, dynamic shared memory = threadsPerBlock * sizeof(MD).
// Thread t takes columns t, t + blockDim.x, ... so the loads of a warp are coalesced.
__global__ void softmax_v2_kernel(const float* __restrict__ x, float* __restrict__ y,
                                  int rows, int cols) {
    extern __shared__ MD sdata[];
    unsigned int row = blockIdx.x; // it knows the block 
    unsigned int tid = threadIdx.x;
    size_t offset = (size_t)row*cols;
    MD p{-INFINITY,0.f};
    // however big the cols is, all the sum will be inside the blockDim.x threads
    for(size_t i = tid; i < cols; i+=blockDim.x){ 
        p = md_combine(p,{x[offset + i],1.f});
    }
    sdata[tid] = p;
    __syncthreads();
    for (unsigned int s = blockDim.x / 2; s > 0 ; s>>=1){
        if(tid < s){
            sdata[tid] = md_combine(sdata[tid],sdata[tid+s]);
        }
        __syncthreads();
    }
    // we have the result for row now
    float inverse = 1/sdata[0].d;
    for(size_t i = threadIdx.x; i < cols; i+=blockDim.x){
        y[offset + i] = expf(x[offset + i]-sdata[0].m) * inverse;
    }

}

// v3: one block per row, warp shuffle for the (m, d) pairs, float4 loads and stores.
// Launch: grid = rows, block = threadsPerBlock, static shared memory only.
// vec is true when cols % 4 == 0 and the pointers are 16-byte aligned (checked on the host).
// Otherwise the scalar loop from v2 is used.
__global__ void softmax_v3_kernel(const float* __restrict__ x, float* __restrict__ y,
                                  int rows, int cols, bool vec) {
    __shared__ MD warpMD[32];
    __shared__ MD rowMD;
    unsigned int row = blockIdx.x;
    unsigned int tid = threadIdx.x;
    size_t offset = (size_t)row*cols;
    MD p{-INFINITY,0.f};
    //  This means its safe to use float4 
    const float4* x4 = reinterpret_cast<const float4*>(x + offset);
    float4* y4 = reinterpret_cast<float4*>(y + offset);
    int n4 = cols/4;
    if(vec){        
        for(size_t i = tid; i < n4; i+=blockDim.x){  //same loop but each thread will get 4 elements. 
            float4 v = x4[i];
            p = md_combine(p,{v.x,1.f});
            p = md_combine(p,{v.y,1.f});
            p = md_combine(p,{v.z,1.f});
            p = md_combine(p,{v.w,1.f});
        }
    }
    else{
        for (int i = tid; i < cols; i += blockDim.x){
            p = md_combine(p, {x[offset + i], 1.f});
        }
    }
    
    MD v;
    v = warpReduceMD(p);
    
    if(tid % 32 == 0){
        warpMD[tid/32] = v;
    }
    __syncthreads();

    if (tid < 32){  //warp 0 
        v = (tid < blockDim.x/32) ? warpMD[tid] : MD{-INFINITY, 0.f};
        v = warpReduceMD(v);
    }
    if(tid == 0){
        rowMD = v;
    }
    __syncthreads();
    
    float invD = 1/rowMD.d;
    if(vec){
        for (int k = tid; k < n4; k += blockDim.x) {
            float4 val = x4[k];
            y4[k] = make_float4(expf(val.x - rowMD.m) * invD,expf(val.y - rowMD.m) * invD,expf(val.z - rowMD.m) * invD,expf(val.w - rowMD.m) * invD); 
        }
    }
    else{
        for (int i = tid; i < cols; i += blockDim.x){
            y[offset + i] = expf(x[offset + i] - rowMD.m) * invD;
        }
            
        
    }

}

// ---------------------------------------------------------------- host side

static void check_input(const torch::Tensor& x) {
    TORCH_CHECK(x.is_cuda(), "Input must be on the GPU");
    TORCH_CHECK(x.dtype() == torch::kFloat32, "Input must be float32");
    TORCH_CHECK(x.dim() == 2, "Input must be 2-D: [rows, cols]");
    TORCH_CHECK(x.is_contiguous(), "Input must be contiguous");
    TORCH_CHECK(x.size(0) > 0 && x.size(1) > 0, "Input must have at least one row and one column");
    TORCH_CHECK(x.size(0) <= INT_MAX && x.size(1) <= INT_MAX, "rows and cols must fit in int");
}

torch::Tensor softmax_v0(torch::Tensor x) {
    check_input(x);
    const c10::cuda::CUDAGuard guard(x.device());             // use the GPU that holds x
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();    // use PyTorch's current stream
    int rows = static_cast<int>(x.size(0)), cols = static_cast<int>(x.size(1));
    auto y = torch::empty_like(x);
    int blocks = (rows + threadsPerBlock - 1) / threadsPerBlock;
    softmax_v0_kernel<<<blocks, threadsPerBlock, 0, stream>>>(
        x.data_ptr<float>(), y.data_ptr<float>(), rows, cols);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return y;
}

torch::Tensor softmax_v1(torch::Tensor x) {
    check_input(x);
    const c10::cuda::CUDAGuard guard(x.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    int rows = static_cast<int>(x.size(0)), cols = static_cast<int>(x.size(1));
    auto y = torch::empty_like(x);
    int blocks = (rows + threadsPerBlock - 1) / threadsPerBlock;
    softmax_v1_kernel<<<blocks, threadsPerBlock, 0, stream>>>(
        x.data_ptr<float>(), y.data_ptr<float>(), rows, cols);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return y;
}

torch::Tensor softmax_v2(torch::Tensor x) {
    check_input(x);
    const c10::cuda::CUDAGuard guard(x.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    int rows = static_cast<int>(x.size(0)), cols = static_cast<int>(x.size(1));
    auto y = torch::empty_like(x);
    softmax_v2_kernel<<<rows, threadsPerBlock, threadsPerBlock * sizeof(MD), stream>>>(
        x.data_ptr<float>(), y.data_ptr<float>(), rows, cols);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return y;
}

torch::Tensor softmax_v3(torch::Tensor x) {
    check_input(x);
    const c10::cuda::CUDAGuard guard(x.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    int rows = static_cast<int>(x.size(0)), cols = static_cast<int>(x.size(1));
    auto y = torch::empty_like(x);
    // float4 needs every row start to be 16-byte aligned: base pointers aligned and cols % 4 == 0.
    bool vec = (cols % 4 == 0)
            && (reinterpret_cast<uintptr_t>(x.data_ptr<float>()) % 16 == 0)
            && (reinterpret_cast<uintptr_t>(y.data_ptr<float>()) % 16 == 0);
    softmax_v3_kernel<<<rows, threadsPerBlock, 0, stream>>>(
        x.data_ptr<float>(), y.data_ptr<float>(), rows, cols, vec);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return y;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("softmax_v0", &softmax_v0, "One thread per row, three passes");
    m.def("softmax_v1", &softmax_v1, "One thread per row, online (m, d) then write");
    m.def("softmax_v2", &softmax_v2, "One block per row, (m, d) tree in shared memory");
    m.def("softmax_v3", &softmax_v3, "One block per row, warp shuffle of (m, d), float4");
}
