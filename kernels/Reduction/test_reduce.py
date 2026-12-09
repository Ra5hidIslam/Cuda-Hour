# Correctness test for reduce_v0 .. reduce_v3.
# Checks each version against a float64 reference, and checks that two runs give
# bit-identical results (a race condition usually shows up as a run-to-run difference).
import sys
import torch
from torch.utils.cpp_extension import load

ext = load(name="reduce_ext", sources=["reduce.cu"], extra_cuda_cflags=["-O3", "-lineinfo"])
fns = {"v0": ext.reduce_v0, "v1": ext.reduce_v1, "v2": ext.reduce_v2, "v3": ext.reduce_v3}

sizes = [1, 2, 31, 32, 63, 64, 255, 256, 257, 511, 512, 513, 1_000_003, 2**24, 2**26]
fails = 0
torch.manual_seed(0)
for n in sizes:
    x = torch.randn(n, device="cuda")
    ref = x.double().sum().float()
    for name, fn in fns.items():
        r1 = fn(x).reshape(())
        r2 = fn(x).reshape(())
        torch.cuda.synchronize()
        close = torch.allclose(r1, ref, rtol=1e-4, atol=1e-4 * n**0.5)
        same = torch.equal(r1, r2)
        status = "OK" if (close and same) else ("FAIL value" if not close else "FAIL run-to-run")
        fails += status != "OK"
        print(f"n={n:>9} {name}  got={r1.item(): .5f}  ref={ref.item(): .5f}  {status}")

print(f"\n{fails} failures")
sys.exit(1 if fails else 0)