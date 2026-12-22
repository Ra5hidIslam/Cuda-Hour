# Small runs of the tuned kernels, for compute-sanitizer (memcheck, synccheck).
import torch
from torch.utils.cpp_extension import load

ext = load(name="softmax_tuned_ext", sources=["softmax_tuned.cu"],
           extra_cuda_cflags=["-O3", "-lineinfo"])
fns = (ext.softmax_tuned, lambda x: ext.softmax_v3_cfg(x, 256, 45000),
       lambda x: ext.softmax_v4(x, 256, 1), lambda x: ext.softmax_v4(x, 4096, 32 << 20))
for fn in fns:
    for rows, cols in [(1, 1), (3, 31), (2, 257), (5, 1023), (4, 4096), (3, 4097), (2, 16385),
                       (2, 65536)]:
        fn(torch.randn(rows, cols, device="cuda"))
torch.cuda.synchronize()
print("done")
