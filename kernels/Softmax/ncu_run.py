# One run of each version at 16384 x 4096, plus the tuned version on a long row, for ncu and nsys.
# Not called profile.py, because that name hides Python's standard "profile" module.
import torch
from torch.utils.cpp_extension import load

flags = ["-O3", "-lineinfo"]
old = load(name="softmax_ext", sources=["softmax.cu"], extra_cuda_cflags=flags)
new = load(name="softmax_tuned_ext", sources=["softmax_tuned.cu"], extra_cuda_cflags=flags)
x = torch.randn(16384, 4096, device="cuda")
for fn in (old.softmax_v0, old.softmax_v1, old.softmax_v2, old.softmax_v3, new.softmax_tuned):
    fn(x)
new.softmax_tuned(torch.randn(1024, 65536, device="cuda"))
torch.cuda.synchronize()
