# One run of each version at n = 2^26, for ncu and nsys.
import torch
from torch.utils.cpp_extension import load

ext = load(name="reduce_ext", sources=["reduce.cu"], extra_cuda_cflags=["-O3", "-lineinfo"])
x = torch.randn(2**26, device="cuda")
for fn in (ext.reduce_v0, ext.reduce_v1, ext.reduce_v2, ext.reduce_v3):
    fn(x)
torch.cuda.synchronize()