# Small runs of every version, for compute-sanitizer (memcheck, synccheck).
# Keep the shapes small: the sanitizer makes kernels 10-100x slower.
import torch
from torch.utils.cpp_extension import load

ext = load(name="softmax_ext", sources=["softmax.cu"], extra_cuda_cflags=["-O3", "-lineinfo"])
for fn in (ext.softmax_v0, ext.softmax_v1, ext.softmax_v2, ext.softmax_v3):
    for rows, cols in [(1, 1), (3, 31), (2, 257), (5, 1023), (4, 4096), (3, 4097)]:
        fn(torch.randn(rows, cols, device="cuda"))
torch.cuda.synchronize()
print("done")
