# Row-wise softmax: from three passes to a tiled online softmax, measured

CUDA kernels that compute softmax over each row of a `[rows, cols]` float32
matrix. v0 to v3 each change one thing. `softmax_tuned` then picks v3 settings
or a new tiled kernel (v4) from the number of columns. All of them are built as
PyTorch C++/CUDA extensions and measured against `torch.softmax`.

This is the shape of two real jobs: attention scores (`cols` is the sequence
length) and sampling (`cols` is the vocabulary size, 128,256 for Llama 3).

## Results

RTX 5090, about 2^26 elements per matrix (256 MiB in, 256 MiB out). Effective
bandwidth as a percentage of the 1792 GB/s specification peak. It counts 8
bytes per element, one read and one write, which is the minimum for a softmax.

| Rows x cols      | torch | v3    | tuned     | v3 time | tuned time |
|------------------|------:|------:|----------:|--------:|-----------:|
| 262,144 x 256    | 84.8% | 67.8% | **85.5%** |  442 µs |     351 µs |
| 65,536 x 1,024   | 84.5% | 85.4% | **85.4%** |  351 µs |     351 µs |
| 32,768 x 2,048   | 84.0% | 85.0% | **92.6%** |  353 µs |     323 µs |
| 16,384 x 4,096   | 86.1% | 84.8% | **89.4%** |  353 µs |     335 µs |
| 4,096 x 16,384   | 85.2% | 61.8% | **89.7%** |  485 µs |     334 µs |
| 1,024 x 65,536   | 71.9% | 57.0% | **89.5%** |  526 µs |     335 µs |
| 512 x 128,256    | 45.7% | 57.9% | **86.2%** |  506 µs |     340 µs |

How many times faster `softmax_tuned` is than each version:

| Rows x cols      | vs torch | vs v0  | vs v1  | vs v2 | vs v3 |
|------------------|---------:|-------:|-------:|------:|------:|
| 262,144 x 256    |    1.01x |   4.5x |   3.5x | 1.23x | 1.26x |
| 65,536 x 1,024   |    1.01x |   4.7x |   3.6x | 1.00x | 1.00x |
| 32,768 x 2,048   |    1.10x |      – |      – | 1.09x | 1.09x |
| 16,384 x 4,096   |    1.04x |   5.0x |   4.2x | 1.06x | 1.05x |
| 4,096 x 16,384   |    1.05x |  19.1x |  15.5x | 1.46x | 1.45x |
| 1,024 x 65,536   |    1.25x |  75.9x |  61.4x | 1.88x | 1.57x |
| 512 x 128,256    |    1.89x | 160.5x | 136.4x | 1.68x | 1.49x |

- Each number is the mean of the medians from two `bench_tuned.py` runs, which
  agreed within 1.4%. So the 1.01x rows are a tie with `torch.softmax`.
- The v0 and v1 times come from an earlier run of `bench.py` on the same card.
  They were not run at 2,048 columns.
- Setup: driver 580.178.04, CUDA 12.8, PyTorch 2.9.1.

The full report is in
[`results/rtx5090/softmax_report.pdf`](results/rtx5090/softmax_report.pdf).

### Checks

| Check                                   | v0 to v3   | tuned      |
|-----------------------------------------|------------|------------|
| Correctness, against float64 softmax    | 0 failures | 0 failures |
| `compute-sanitizer --tool memcheck`     | 0 errors   | 0 errors   |
| `compute-sanitizer --tool synccheck`    | 0 errors   | 0 errors   |
| `ncu` profile                           | blocked by permissions | not run |

## The math

**Safe softmax.** `exp(x)` overflows float32 when x is above about 88.7, so
subtract the row max M first. The factor exp(-M) cancels:

    y_j = exp(x_j - M) / sum_k exp(x_k - M)

Done directly, this is three passes over the row: max, sum, write.

**Online softmax.** Keep m, the largest value so far, and d, the sum of
exp(x_k - m) so far. Start with m = -inf, d = 0. For each new x:

    m_new = max(m, x)
    d     = d * exp(m - m_new) + exp(x - m_new)
    m     = m_new

The factor exp(m - m_new) moves the old sum to the new max. At the end, d is
the full denominator, so one more pass writes the output: two passes, not three.

**Combining two parts of a row.** This is `md_combine` in the code:

    m = max(m_a, m_b)
    d = d_a * exp(m_a - m) + d_b * exp(m_b - m)

In exact arithmetic it is associative and commutative, like `+`, so it can run
in a tree, in a warp shuffle, or across tiles. One trap: if both m are -inf,
then m_a - m is NaN. This happens for threads with no element and for masked
rows, so `md_combine` returns the empty state (-inf, 0) in that case.

FlashAttention-2 uses the same (m, d) recurrence for each query row.

## The versions

| Version | Work split                    | Passes over the row  | Barriers per block |
|---------|-------------------------------|----------------------|-------------------:|
| v0      | One thread per row            | 3 reads + 1 write    | 0                  |
| v1      | One thread per row            | 2 reads + 1 write    | 0                  |
| v2      | One block per row             | 2 reads + 1 write    | 9                  |
| v3      | One block per row             | 2 reads + 1 write    | 2                  |
| v4      | One block per tile, two launches | 2 reads + 1 write | 2 per launch       |

- **v0**: max, then sum, then write. The 32 threads of a warp read 32 different
  rows, `cols * 4` bytes apart, so the loads are not coalesced.
- **v1**: the online (m, d) recurrence. One read fewer, and 1.2x to 1.3x faster
  than v0, close to the 4/3 you expect from the pass count.
- **v2**: one block per row with a block-stride loop, so loads are coalesced.
  The 256 (m, d) pairs are combined in a shared-memory tree. This is the big
  step: about 3x to 80x faster than v1, and more for longer rows.
- **v3**: warp shuffles instead of the tree, and `float4` loads and stores. It
  is level with v2 up to 16,384 columns, and 1.1x to 1.2x faster above that.
- **v4**: each row is split into tiles, one block per tile. Rows go through in
  groups of about 32 MB of input. The first launch writes one (m, d) per tile.
  The second launch combines the pairs of the row and writes the output while
  the group should still be in L2.

`softmax_tuned` picks from `cols`:

| Columns       | Kernel | Setting                                              |
|---------------|--------|------------------------------------------------------|
| up to 512     | v3     | 128 threads per block                                |
| 513 to 2,047  | v3     | 256 threads per block, same as the original          |
| 2,048 and up  | v4     | Tiles of up to 4,096 columns, 32 MB of input at a time |

## Why v3 was slow, and what fixed it

**Short rows.** With 256 columns, v3 reads four values at a time, so only 64 of
its 256 threads get any input. With 128 threads per block it goes from 67.8% to
85.5% of peak.

**Long rows.** v3 reads each row twice, and the second read is cheap only if
the row is still in cache. At 16,384 columns, an estimated 1,360 rows of 64 KB
are in flight at once. That is about 89 MB, close to the 96 MB L2. At 65,536
columns and above, v3 stays near 57% of peak. That is two thirds of the 85% that
a plain copy reaches, as you expect when both reads come from DRAM.

The size of the v4 row group supports this. At 65,536 columns with 4,096-column
tiles:

| Input per group | 32 MB | 48 MB | 64 MB |
|-----------------|------:|------:|------:|
| % of peak       | 89.8% | 63.7% | 57.2% |

This explanation rests on timings. DRAM traffic was not measured, because `ncu`
had no permission to read the counters on the test machine.

**Tried and not used.** Asking for 45,000 extra bytes of shared memory per block
limits how many blocks run at once. It took v3 from 61.8% to 84.2% at 16,384
columns, but v4 is faster there, and it did nothing at 65,536 columns and above.
It is still available through `softmax_v3_cfg`.

## Files

| File | What it is |
|------|------------|
| `softmax.cu` | v0 to v3 in one extension (`softmax_v0` ... `softmax_v3`). |
| `softmax_tuned.cu` | `softmax_v3_cfg`, `softmax_v4`, and `softmax_tuned`, which picks between them. |
| `test_softmax.py` | Correctness of v0 to v3 against `torch.softmax` in float64: 16 shapes, up to 6 input cases (random, large, very negative, one spike per row, constant, masked with -inf). Also checks row sums and run-to-run equality. |
| `test_tuned.py` | The same checks for the tuned kernels, on 26 shapes, including settings that `softmax_tuned` would not pick. |
| `md_combine_test.cpp` | CPU test for `md_combine`. Needs no GPU. |
| `sanitize.py`, `sanitize_tuned.py` | Small runs for `compute-sanitizer`. |
| `bench.py` | Times `torch.softmax` and v0 to v3. |
| `bench_tuned.py` | Times `torch.softmax`, v2, v3 and tuned. `--sweep` times every setting. |
| `ncu_run.py` | One run of each version, for Nsight Compute and Nsight Systems. |
| `kprof.py` | Kernel-only times of `torch.softmax` and v0 to v3 from the PyTorch profiler. |

## Run it yourself

The requirements are the same as for
[`kernels/Reduction`](../Reduction/README.md#requirements).

```bash
git clone https://github.com/Ra5hidIslam/Cuda-Hour.git
cd Cuda-Hour/kernels/Softmax
pip install ninja
export TORCH_CUDA_ARCH_LIST="12.0"      # your GPU's compute capability, 7.5 for a T4
```

**1. Correctness.** Both must end with `0 failures`. You can name versions
while you work on one, for example `python test_softmax.py v1`.

```bash
python test_softmax.py
python test_tuned.py
```

The CPU test needs only a C++ compiler:

```bash
g++ -O2 -Wall -Wextra md_combine_test.cpp -o md_test && ./md_test
```

**2. Sanitizers.** Each must end with `ERROR SUMMARY: 0 errors`:

```bash
compute-sanitizer --tool memcheck python sanitize.py
compute-sanitizer --tool synccheck python sanitize.py
compute-sanitizer --tool memcheck python sanitize_tuned.py
compute-sanitizer --tool synccheck python sanitize_tuned.py
```

**3. Benchmark.** First set `PEAK` in `bench.py` and `bench_tuned.py` to your
GPU's memory bandwidth in bytes/s. Run each one twice.

```bash
python bench.py
python bench_tuned.py
```

**4. Tune for your GPU.** The 32 MB group depends on the L2 size. Run the sweep,
then change the limits in `softmax_tuned()`:

```bash
python bench_tuned.py --sweep
```

**5. Profiling (optional).** `ncu` needs access to the performance counters. If
it stops with `ERR_NVGPUCTRPERM`, use `kprof.py`.

```bash
ncu -k regex:softmax_v --set full -o softmax python ncu_run.py
python kprof.py
```

## Limits

These shapes are outside the main benchmark, and the tuned version is not always
the best choice for them:

| Rows x cols     | torch    | v3       | tuned    | tuned vs v3 | tuned vs torch |
|-----------------|---------:|---------:|---------:|------------:|---------------:|
| 64 x 4,096      |   7.7 µs |   7.3 µs |  11.4 µs |       0.64x |          0.67x |
| 13,421 x 5,000  | 349.0 µs | 358.1 µs | 363.5 µs |       0.99x |          0.96x |
| 4,095 x 16,385  | 353.9 µs | 505.2 µs | 427.2 µs |       1.18x |          0.83x |
| 4 x 128,256     |  29.8 µs |  54.3 µs |  11.2 µs |       4.83x |          2.65x |

- **Small inputs with 2,048 columns or more.** v4 needs two launches, which
  probably explains the extra time. `softmax_tuned` looks only at `cols`, not at
  `rows`.
- **Column counts that are not a multiple of 4.** The kernels fall back to
  reading one value at a time.
- **Other GPUs.** The limits in `softmax_tuned()` were measured on an RTX 5090.
- float32 input only, 2-D and contiguous, softmax over the last dimension.

## References

- Milakov and Gimelshein, "Online normalizer calculation for softmax", 2018,
  [arXiv 1805.02867](https://arxiv.org/abs/1805.02867).
- Dao, "FlashAttention-2", 2023, [arXiv 2307.08691](https://arxiv.org/abs/2307.08691).
