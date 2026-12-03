
import os, torch
from torch.utils.cpp_extension import load
os.environ["TORCH_CUDA_ARCH_LIST"] = "12.0"   # sm_120; set before load
ext = load(name="reduce_v0", sources=["reduction.cu"], extra_cuda_cflags=["-O3"], verbose=True)


for n in [1, 1000, 1_000_003, (1<<20) + 3]:
    dummy = torch.ones(n, device="cuda", dtype=torch.float32)
    out = ext.reduce_v0(dummy)
    print(f"n: {n}, out: {out} and {out == n}")

x = torch.rand(1 << 28, device="cuda")
out = ext.reduce_v0(x)
ref = x.double().sum()
print(f"Result = {out}, expected = {ref} and relative error = {(out - ref) / ref}")

def bench(name, fn, x, iters=20):
    for _ in range(3):            # warm-up: the first calls include one-time start-up costs
        fn(x)
    torch.cuda.synchronize()      # wait for the warm-up to finish

    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(iters):
        fn(x)
    end.record()
    torch.cuda.synchronize()      # wait until the GPU reaches 'end'

    ms = start.elapsed_time(end) / iters
    gbs = x.numel() * x.element_size() / (ms * 1e-3) / 1e9   # bytes READ from the input
    print(f"{name:>10}: {ms:.3f} ms  {gbs:7.1f} GB/s  {gbs / 1792 * 100:5.1f}% of peak")

bench("reduce_v0", ext.reduce_v0, x)
bench("torch.sum", torch.sum, x)