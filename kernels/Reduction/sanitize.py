# Small runs of every version, for compute-sanitizer (memcheck, synccheck).
# Keep n small: the sanitizer makes kernels 10-100x slower.
import torch
from torch.utils.cpp_extension import load

ext = load(name="reduce_ext", sources=["reduce.cu"], extra_cuda_cflags=["-O3", "-lineinfo"])
for fn in (ext.reduce_v0, ext.reduce_v1, ext.reduce_v2, ext.reduce_v3):
    for n in [1, 2, 257, 513, 100_003]:
        fn(torch.randn(n, device="cuda"))
torch.cuda.synchronize()
print("done")