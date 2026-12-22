# Times torch, the original v2/v3 and the tuned version. GB/s is effective: 8 bytes per element.
#   python bench_tuned.py           main table
#   python bench_tuned.py --sweep   every setting, to choose the limits in softmax_tuned()
import statistics
import sys
import torch
from torch.utils.cpp_extension import load

flags = ["-O3", "-lineinfo"]
new = load(name="softmax_tuned_ext", sources=["softmax_tuned.cu"], extra_cuda_cflags=flags)
PEAK = 1792e9  # RTX 5090 specification, bytes/s
N = 2**26


def bench(fn, x, iters):
    for _ in range(5):
        fn(x)
    times = []
    for _ in range(iters):
        s = torch.cuda.Event(enable_timing=True)
        e = torch.cuda.Event(enable_timing=True)
        s.record(); fn(x); e.record(); e.synchronize()
        times.append(s.elapsed_time(e) * 1e-3)
    return statistics.median(times)


sweep = "--sweep" in sys.argv
if sweep:
    fns = {f"v3 b{b} s{s}": (lambda x, b=b, s=s: new.softmax_v3_cfg(x, b, s))
           for b, s in [(128, 0), (256, 0), (256, 24000), (256, 45000)]}
    fns |= {f"v4 t{t} c{c}M": (lambda x, t=t, c=c: new.softmax_v4(x, t, c << 20))
            for t in (4096, 8192, 16384) for c in (8, 16, 32, 48, 64)}
    cols_list = [256, 512, 1024, 2048, 4096, 8192, 12288, 16384, 24576, 32768, 65536, 128256]
else:
    old = load(name="softmax_ext", sources=["softmax.cu"], extra_cuda_cflags=flags)
    fns = {"torch": lambda x: torch.softmax(x, dim=1), "v2": old.softmax_v2,
           "v3": old.softmax_v3, "tuned": new.softmax_tuned}
    cols_list = [256, 1024, 2048, 4096, 16384, 65536, 128256]

print(torch.cuda.get_device_name(0))
shapes = [(512 if c == 128256 else N // c, c) for c in cols_list]
if not sweep:   # cols not a multiple of the tile or of 4, then small inputs
    shapes += [(13421, 5000), (4095, 16385), (64, 4096), (4, 128256)]
for rows, cols in shapes:
    x = torch.randn(rows, cols, device="cuda")
    print(f"\n{rows} x {cols}")
    for name, fn in fns.items():
        t = bench(fn, x, 20 if sweep else 100)
        bw = rows * cols * 8 / t
        print(f"  {name:<16} {t*1e6:>8.1f} us {bw/1e9:>8.1f} GB/s {100*bw/PEAK:>6.1f}%")
