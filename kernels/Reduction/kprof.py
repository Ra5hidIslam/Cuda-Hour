# Kernel-only GPU times at n = 2^28, from the PyTorch profiler.
# Works where Nsight Compute cannot read the performance counters (ERR_NVGPUCTRPERM),
# because the profiler only records kernel start and end times.
import torch
from torch.profiler import profile, ProfilerActivity
from torch.utils.cpp_extension import load

ext = load(name="reduce_ext", sources=["reduce.cu"], extra_cuda_cflags=["-O3", "-lineinfo"])
x = torch.randn(2**28, device="cuda")
fns = [torch.sum, ext.reduce_v0, ext.reduce_v1, ext.reduce_v2, ext.reduce_v3]
for f in fns:
    f(x)
torch.cuda.synchronize()
with profile(activities=[ProfilerActivity.CUDA]) as prof:
    for f in fns:
        for _ in range(10):
            f(x)
    torch.cuda.synchronize()
print(prof.key_averages().table(sort_by="cuda_time_total", row_limit=20))
