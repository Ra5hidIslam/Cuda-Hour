# Timing and bandwidth for torch.softmax and softmax_v0 .. softmax_v3.
#
# GB/s here is "effective" bandwidth: the minimum bytes a softmax must move, which is one
# read and one write of the matrix (8 bytes per element), divided by the time. A version
# that reads the row twice from DRAM can still show a high number if its second read hits
# L1 or L2. Use ncu to see the real DRAM bytes.
#
# Most shapes have rows * cols = 2^26 (256 MiB in, 256 MiB out), so they do not fit in L2.
# The last shape is an LLM vocabulary softmax (Llama 3 vocab, 128256).
# Run with no argument for all versions, or name some: python bench.py v2 v3
import statistics
import sys
import torch
from torch.utils.cpp_extension import load

ext = load(name="softmax_ext", sources=["softmax.cu"], extra_cuda_cflags=["-O3", "-lineinfo"])
PEAK = 1792e9  # RTX 5090 specification, bytes/s. A T4 is 320e9.
fns = {"torch": lambda x: torch.softmax(x, dim=1), "v0": ext.softmax_v0, "v1": ext.softmax_v1,
       "v2": ext.softmax_v2, "v3": ext.softmax_v3}
if len(sys.argv) > 1:
    fns = {k: v for k, v in fns.items() if k == "torch" or k in sys.argv[1:]}

N = 2**26
shapes = [(N // 256, 256), (N // 1024, 1024), (N // 4096, 4096), (N // 16384, 16384),
          (N // 65536, 65536), (512, 128256)]


def bench(fn, x, iters=100):
    fn(x)                                        # warm-up, and a first timing
    torch.cuda.synchronize()
    s = torch.cuda.Event(enable_timing=True)
    e = torch.cuda.Event(enable_timing=True)
    s.record(); fn(x); e.record(); e.synchronize()
    if s.elapsed_time(e) > 10:                   # over 10 ms (v0 and v1 can be): fewer runs
        iters = 10
    for _ in range(5):
        fn(x)
    torch.cuda.synchronize()
    times = []
    for _ in range(iters):
        s = torch.cuda.Event(enable_timing=True)
        e = torch.cuda.Event(enable_timing=True)
        s.record(); fn(x); e.record(); e.synchronize()
        times.append(s.elapsed_time(e) * 1e-3)   # ms -> s
    return statistics.median(times)


print(torch.cuda.get_device_name(0))
print(f"{'rows':>8} {'cols':>7} {'version':>8} {'time_us':>10} {'GB/s':>8} {'%peak':>7}")
for rows, cols in shapes:
    x = torch.randn(rows, cols, device="cuda")
    for name, fn in fns.items():
        t = bench(fn, x)
        bw = rows * cols * 8 / t                 # 4 bytes read + 4 bytes written per element
        print(f"{rows:>8} {cols:>7} {name:>8} {t*1e6:>10.1f} {bw/1e9:>8.1f} {100*bw/PEAK:>6.1f}%")
    print()
