# Sum reduction: four versions, measured

Four CUDA kernels that sum a float32 array. Each version changes one thing
and is measured against the one before it and against `torch.sum`. All four
are built as a PyTorch C++/CUDA extension, so you can test and time them from
Python.

## Results

n = 2^28 float32 (1 GiB), median of 100 single-call timings. On the RTX 5090,
two separate runs agreed within 1%.

| Version   | What changes                                    | RTX 5090 GB/s | % of 1792 | T4 GB/s | % of 320 |
|-----------|-------------------------------------------------|--------------:|----------:|--------:|---------:|
| v0        | Tree in shared memory, barrier at every level    |          1014 |       57% |      94 |      29% |
| v1        | Last warp done with `__shfl_down_sync`           |          1403 |       78% |     145 |      45% |
| v2        | Warp shuffle first, one value per warp in smem   |          1467 |       82% |     155 |      48% |
| v3        | v2 + grid-stride loop, grid sized from the GPU   |      **1655** |   **92%** |     226 |      71% |
| torch.sum | PyTorch's own reduction                          |          1611 |       90% |     275 |      86% |

The peak values are the specification numbers: 1792 GB/s for the RTX 5090
and 320 GB/s for the T4. On the 5090, v3 is about 3% faster than `torch.sum`
at this size.

The raw 5090 output is in [`results/rtx5090/`](results/rtx5090/): both
benchmark runs, the correctness test, both sanitizer runs, and kernel-only
times. The T4 numbers come from a free Kaggle notebook. Its raw output is in
[`results/t4/`](results/t4/): three benchmark runs and the end of a test run.
Its `%peak` column is against the 5090's peak, so read the notes there first.

## The four versions

| Version | Barriers per block | Shared memory per block | Passes for 2^28 (5090) |
|---------|-------------------:|------------------------:|-----------------------:|
| v0      | 9                  | 256 floats              | 4                      |
| v1      | 3                  | 256 floats              | 4                      |
| v2      | 1                  | 32 floats (8 used)      | 4                      |
| v3      | 1                  | 32 floats (8 used)      | 3                      |

- **v0**: each thread loads one element into shared memory. The block halves
  the active threads at each level (s = 128, 64, ..., 1), with a
  `__syncthreads()` after every level. Thread 0 writes the block sum. The
  host launches the kernel again on the block sums until one value is left.
- **v1**: the shared-memory loop stops before s = 32. Warp 0 does level 32 in
  registers and the last five levels with warp shuffles, which need no block
  barrier.
- **v2**: each warp reduces its own 32 values with shuffles first. Lane 0 of
  each warp writes one value to shared memory, and after one barrier thread 0
  adds the 8 warp sums.
- **v3**: each thread first adds many elements in a register, two per loop
  pass, with a stride of `2 * blockDim.x * gridDim.x` so that the loads of a
  warp stay coalesced. The grid is (SMs × active blocks per SM), from the
  occupancy API, so the first pass does almost all of the work.

## Files

| File | What it is |
|------|------------|
| `reduce.cu` | All four kernels in one extension (`reduce_v0` ... `reduce_v3`). The scripts build this file. |
| `reduce_v0.cu` ... `reduce_v3.cu` | The versions as I wrote them, one step at a time. Each one builds as its own extension. |
| `test_reduce.py` | Correctness test against a float64 reference, for sizes from 1 to 2^26. |
| `sanitize.py` | Small runs of every version, for `compute-sanitizer`. |
| `bench.py` | Times `torch.sum` and v0-v3 for n = 2^20 to 2^28. |
| `profile.py` | One run of each version at 2^26, for Nsight Compute and Nsight Systems. |
| `kprof.py` | Kernel-only times from the PyTorch profiler. Use it when Nsight Compute cannot read the counters. |

## Run it yourself

### Requirements

- An NVIDIA GPU.
- PyTorch with CUDA, and the CUDA toolkit (`nvcc`) with the **same CUDA
  version** that your PyTorch was built with (`python -c "import torch; print(torch.version.cuda)"`).
- `ninja`, for the extension build.
- For an RTX 50-series GPU (compute capability 12.0): CUDA 12.8 or newer, and
  a PyTorch build that lists `sm_120` in `torch.cuda.get_arch_list()`.

Tested with:

- RTX 5090, Docker image `pytorch/pytorch:2.9.1-cuda12.8-cudnn9-devel`.
- Tesla T4, on a Kaggle notebook.

The `-devel` image matters, because the `-runtime` images do not include `nvcc`.

### Steps

```bash
git clone https://github.com/Ra5hidIslam/Cuda-Hour.git
cd Cuda-Hour/kernels/Reduction
pip install ninja
```

Optional: build only for your GPU, which makes the first build faster. Use
your GPU's compute capability, for example 12.0 for an RTX 5090 or 7.5 for a T4:

```bash
export TORCH_CUDA_ARCH_LIST="12.0"
```

**1. Correctness.** The first run compiles `reduce.cu`, which can take a few
minutes. Later runs reuse the build. The test must end with `0 failures`:

```bash
python test_reduce.py
```

**2. Sanitizers.** Both must end with `ERROR SUMMARY: 0 errors`:

```bash
compute-sanitizer --tool memcheck python sanitize.py
```

```bash
compute-sanitizer --tool synccheck python sanitize.py
```

**3. Benchmark.** First set `PEAK` in `bench.py` to your GPU's memory
bandwidth in bytes/s. It is set for the RTX 5090 (`1792e9`); a T4 is `320e9`.
Otherwise the `%peak` column is wrong for your GPU. Then:

```bash
python bench.py
```

Run it twice. If the two runs differ by more than a few percent, the
numbers are not stable yet. Common causes are clock changes and other work
on the GPU.

**4. Profiling (optional).** Nsight Compute needs access to the GPU
performance counters:

```bash
ncu -k regex:reduce_v --set full -o reduce python profile.py
```

On many rented GPUs (containers on Vast.ai, RunPod and similar) this stops
with `ERR_NVGPUCTRPERM`, and you cannot fix that from inside the container.
`kprof.py` still gives the kernel-only time of each version:

```bash
python kprof.py
```

### On Kaggle

Upload the files to the notebook, choose a GPU accelerator, and run each
command in a cell with `!` in front, for example `!python test_reduce.py`.
`test_reduce.py` ends with `sys.exit(0)` when it passes. In a notebook this
shows as `SystemExit: 0`, which is not an error.

## How to read the numbers

- **Use the 2^26 and 2^28 rows.** At 2^24 (64 MiB) the input fits in the RTX
  5090's L2 cache, and the benchmark reads the same tensor again and again.
  So that row shows more than 100% of the DRAM peak (`torch.sum` at 130%).
  At 2^20 every version takes about 30 µs, which is mostly launch and host
  cost.
- **A reduction is memory-bound.** Each element is read once and takes one
  add, so the score is the percentage of peak memory bandwidth, not FLOPs.
- **The T4 is power-limited.** It is a 70 W card, and in these runs its SM
  clock moved between 1245 and 1590 MHz. The memory clock stayed constant.
  `torch.sum`, which is limited by DRAM, did not change, but v3 is slower at
  2^28 than at 2^26.
- **Results differ in the last digits between versions.** Float addition is
  not associative, and each version adds in a different order. v3 has the
  largest error, because each thread adds hundreds of elements one after the
  other before the tree. The test compares with a tolerance for this reason,
  and every version is still within about 1 part per million of the float64
  sum at 2^26.

## Limits

- float32 input only, at most `INT_MAX` elements (32-bit indexing).
- The block size is fixed at 256 threads. v0 and v1 need a power of two of
  at least 64, and v2 and v3 need a multiple of 32. `static_assert`s in
  `reduce.cu` check both.
- The standalone `reduce_v0.cu` and `reduce_v1.cu` launch on the default
  stream and return a 1-element tensor. `reduce.cu` uses PyTorch's current
  stream for every version and returns a 0-d tensor.
