// softmax_tuned.cu: v3 with launch settings chosen per shape, plus v4 (tiled) for long rows.
//
// v3_cfg: the v3 kernel with the block size and an extra shared-memory request as arguments.
//         The extra request is never touched. It only limits how many blocks fit on one SM,
//         so that the rows in flight stay in L2 until the second read. This helps v3 near
//         16384 columns, but v4 is faster there, so tuned does not use it.
// v4:     rows are split into tiles, one block per tile. Rows go through in chunks that fit
//         in L2: one launch writes an (m, d) per tile, the next launch combines the row's
//         pairs with md_combine and writes y while the chunk is still in cache.
// tuned:  picks one of the two from cols. See softmax_tuned() at the bottom.

#include <algorithm>
#include <climits>
#include <cmath>
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>

// State of part of a row: m = max, d = sum of exp(x - m). Empty part: (-INFINITY, 0).
struct MD {
    float m;
    float d;
};

__device__ __forceinline__ MD md_combine(MD a, MD b) {
    float m = fmaxf(a.m, b.m);
    if (m == -INFINITY) return {-INFINITY, 0.f};   // avoids (-inf) - (-inf) = NaN
    return {m, a.d * expf(a.m - m) + b.d * expf(b.m - m)};
}

__device__ __forceinline__ MD warpReduceMD(MD v) {
    for (int offset = 16; offset > 0; offset >>= 1) {
        MD nv;
        nv.m = __shfl_down_sync(0xffffffff, v.m, offset);
        nv.d = __shfl_down_sync(0xffffffff, v.d, offset);
        v = md_combine(v, nv);
    }
    return v;
}

// Combine one MD per thread over the block. Every thread gets the result.
__device__ __forceinline__ MD blockReduceMD(MD p, MD* warpMD, MD* out) {
    unsigned int tid = threadIdx.x;
    MD v = warpReduceMD(p);
    if (tid % 32 == 0) warpMD[tid / 32] = v;
    __syncthreads();
    if (tid < 32) {
        v = (tid < blockDim.x / 32) ? warpMD[tid] : MD{-INFINITY, 0.f};
        v = warpReduceMD(v);
        if (tid == 0) *out = v;
    }
    __syncthreads();
    return *out;
}

// This thread's share of x[0 .. n).
__device__ __forceinline__ MD foldSpan(const float* x, int n, bool vec) {
    MD p{-INFINITY, 0.f};
    if (vec) {
        const float4* x4 = reinterpret_cast<const float4*>(x);
        for (int i = threadIdx.x; i < n / 4; i += blockDim.x) {
            float4 v = x4[i];
            p = md_combine(p, {v.x, 1.f});
            p = md_combine(p, {v.y, 1.f});
            p = md_combine(p, {v.z, 1.f});
            p = md_combine(p, {v.w, 1.f});
        }
    } else {
        for (int i = threadIdx.x; i < n; i += blockDim.x) p = md_combine(p, {x[i], 1.f});
    }
    return p;
}

// y = exp(x - m) / d for this thread's share of x[0 .. n).
__device__ __forceinline__ void writeSpan(const float* x, float* y, int n, bool vec, MD s) {
    float inv = 1.f / s.d;
    if (vec) {
        const float4* x4 = reinterpret_cast<const float4*>(x);
        float4* y4 = reinterpret_cast<float4*>(y);
        for (int i = threadIdx.x; i < n / 4; i += blockDim.x) {
            float4 v = x4[i];
            y4[i] = make_float4(expf(v.x - s.m) * inv, expf(v.y - s.m) * inv,
                                expf(v.z - s.m) * inv, expf(v.w - s.m) * inv);
        }
    } else {
        for (int i = threadIdx.x; i < n; i += blockDim.x) y[i] = expf(x[i] - s.m) * inv;
    }
}

// ---------------------------------------------------------------- kernels

__global__ void softmax_v3_cfg_kernel(const float* __restrict__ x, float* __restrict__ y,
                                      int cols, bool vec) {
    __shared__ MD warpMD[32];
    __shared__ MD rowMD;
    size_t offset = (size_t)blockIdx.x * cols;
    MD s = blockReduceMD(foldSpan(x + offset, cols, vec), warpMD, &rowMD);
    writeSpan(x + offset, y + offset, cols, vec, s);
}

// v4, step 1. Block b handles tile (b % tiles) of row (row0 + b / tiles).
__global__ void softmax_v4_reduce_kernel(const float* __restrict__ x, MD* __restrict__ parts,
                                         int row0, int cols, int tile, int tiles, bool vec) {
    __shared__ MD warpMD[32];
    __shared__ MD tileMD;
    int row = row0 + blockIdx.x / tiles, t = blockIdx.x % tiles;
    int start = t * tile, n = min(tile, cols - start);
    MD s = blockReduceMD(foldSpan(x + (size_t)row * cols + start, n, vec), warpMD, &tileMD);
    if (threadIdx.x == 0) parts[(size_t)row * tiles + t] = s;
}

// v4, step 2. Same block-to-tile map; each block combines all the pairs of its row.
__global__ void softmax_v4_write_kernel(const float* __restrict__ x, const MD* __restrict__ parts,
                                        float* __restrict__ y, int row0, int cols, int tile,
                                        int tiles, bool vec) {
    __shared__ MD warpMD[32];
    __shared__ MD rowMD;
    int row = row0 + blockIdx.x / tiles, t = blockIdx.x % tiles;
    MD p{-INFINITY, 0.f};
    for (int i = threadIdx.x; i < tiles; i += blockDim.x)
        p = md_combine(p, parts[(size_t)row * tiles + i]);
    MD s = blockReduceMD(p, warpMD, &rowMD);
    int start = t * tile, n = min(tile, cols - start);
    size_t offset = (size_t)row * cols + start;
    writeSpan(x + offset, y + offset, n, vec, s);
}

// ---------------------------------------------------------------- host side

static void check_input(const torch::Tensor& x) {
    TORCH_CHECK(x.is_cuda(), "Input must be on the GPU");
    TORCH_CHECK(x.dtype() == torch::kFloat32, "Input must be float32");
    TORCH_CHECK(x.dim() == 2, "Input must be 2-D: [rows, cols]");
    TORCH_CHECK(x.is_contiguous(), "Input must be contiguous");
    TORCH_CHECK(x.size(0) > 0 && x.size(1) > 0, "Input must have at least one row and one column");
    // Leave room for the loop index to step past cols without overflow.
    TORCH_CHECK(x.size(0) <= INT_MAX && x.size(1) <= INT_MAX - 1024, "rows and cols must fit in int");
}

// float4 needs every row start to be 16-byte aligned.
static bool can_vec(const torch::Tensor& x, const torch::Tensor& y) {
    return x.size(1) % 4 == 0
        && reinterpret_cast<uintptr_t>(x.data_ptr<float>()) % 16 == 0
        && reinterpret_cast<uintptr_t>(y.data_ptr<float>()) % 16 == 0;
}

torch::Tensor softmax_v3_cfg(torch::Tensor x, int block, int extra_shmem) {
    check_input(x);
    TORCH_CHECK(block >= 32 && block <= 1024 && block % 32 == 0, "block: multiple of 32, max 1024");
    TORCH_CHECK(extra_shmem >= 0 && extra_shmem <= 45000, "extra_shmem must be in [0, 45000]");
    const c10::cuda::CUDAGuard guard(x.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    int rows = static_cast<int>(x.size(0)), cols = static_cast<int>(x.size(1));
    auto y = torch::empty_like(x);
    softmax_v3_cfg_kernel<<<rows, block, extra_shmem, stream>>>(
        x.data_ptr<float>(), y.data_ptr<float>(), cols, can_vec(x, y));
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return y;
}

torch::Tensor softmax_v4(torch::Tensor x, int tile, int64_t chunk_bytes) {
    check_input(x);
    TORCH_CHECK(tile >= 256 && tile % 4 == 0, "tile must be a multiple of 4, at least 256");
    TORCH_CHECK(chunk_bytes > 0, "chunk_bytes must be positive");
    const c10::cuda::CUDAGuard guard(x.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    int rows = static_cast<int>(x.size(0)), cols = static_cast<int>(x.size(1));
    int tiles = (cols - 1) / tile + 1;
    auto y = torch::empty_like(x);
    auto parts = torch::empty({x.size(0), (int64_t)tiles, 2}, x.options());
    MD* pp = reinterpret_cast<MD*>(parts.data_ptr<float>());
    bool vec = can_vec(x, y);
    int64_t per = std::max<int64_t>(1, chunk_bytes / ((int64_t)cols * 4));
    per = std::min<int64_t>(per, std::max(1, INT_MAX / tiles));   // the grid size is an int
    for (int64_t r = 0; r < rows; r += per) {
        int blocks = static_cast<int>(std::min<int64_t>(per, rows - r) * tiles);
        softmax_v4_reduce_kernel<<<blocks, 256, 0, stream>>>(
            x.data_ptr<float>(), pp, (int)r, cols, tile, tiles, vec);
        C10_CUDA_KERNEL_LAUNCH_CHECK();
        softmax_v4_write_kernel<<<blocks, 256, 0, stream>>>(
            x.data_ptr<float>(), pp, y.data_ptr<float>(), (int)r, cols, tile, tiles, vec);
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }
    return y;
}

// Limits measured on an RTX 5090 (96 MB L2) with bench_tuned.py --sweep. The 32 MB chunk
// depends on the L2 size, so sweep again on another GPU.
torch::Tensor softmax_tuned(torch::Tensor x) {
    check_input(x);
    int64_t cols = x.size(1);
    if (cols <= 512) return softmax_v3_cfg(x, 128, 0);
    if (cols < 2048) return softmax_v3_cfg(x, 256, 0);
    // Tiles of at most 4096 columns, all about the same size, rounded up to a multiple of 4.
    int64_t tiles = (cols + 4095) / 4096;
    int64_t tile = ((cols + tiles - 1) / tiles + 3) / 4 * 4;
    return softmax_v4(x, static_cast<int>(tile), 32 << 20);
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("softmax_v3_cfg", &softmax_v3_cfg, "v3 with (block size, extra shared memory bytes)");
    m.def("softmax_v4", &softmax_v4, "Tiled rows in L2-sized chunks: (tile cols, chunk bytes)");
    m.def("softmax_tuned", &softmax_tuned, "Picks v3 settings or v4 from cols");
}
