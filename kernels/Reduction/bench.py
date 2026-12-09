# Timing and bandwidth for torch.sum and reduce_v0 .. reduce_v3.
# Use the 2^26 and 2^28 rows for DRAM bandwidth: smaller inputs can fit in L2
# and then show numbers above the DRAM peak.
import statistics
import torch
from torch.utils.cpp_extension import load

ext = load(name="reduce_ext", sources=["reduce.cu"], extra_cuda_cflags=["-O3", "-lineinfo"])
PEAK = 1792e9  # RTX 5090 specification, bytes/s
fns = {"torch.sum": torch.sum, "v0": ext.reduce_v0, "v1": ext.reduce_v1,
       "v2": ext.reduce_v2, "v3": ext.reduce_v3}

def bench(fn, x, iters=100):
    for _ in range(10):                          # warm-up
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
print(f"{'n':>11} {'version':>10} {'time_us':>9} {'GB/s':>8} {'%peak':>7}")
for n in [2**20, 2**24, 2**26, 2**28]:
    x = torch.randn(n, device="cuda")
    for name, fn in fns.items():
        t = bench(fn, x)
        bw = n * 4 / t
        print(f"{n:>11} {name:>10} {t*1e6:>9.1f} {bw/1e9:>8.1f} {100*bw/PEAK:>6.1f}%")
    print()