# Kernel-only GPU times at 16384 x 4096, from the PyTorch profiler.
# Works where Nsight Compute cannot read the performance counters (ERR_NVGPUCTRPERM),
# because the profiler only records kernel start and end times.
import torch
from torch.profiler import profile, ProfilerActivity
from torch.utils.cpp_extension import load

ext = load(name="softmax_ext", sources=["softmax.cu"], extra_cuda_cflags=["-O3", "-lineinfo"])
x = torch.randn(16384, 4096, device="cuda")
fns = [lambda t: torch.softmax(t, dim=1), ext.softmax_v0, ext.softmax_v1, ext.softmax_v2,
       ext.softmax_v3]
for f in fns:
    f(x)
torch.cuda.synchronize()
with profile(activities=[ProfilerActivity.CUDA]) as prof:
    for f in fns:
        for _ in range(10):
            f(x)
    torch.cuda.synchronize()
print(prof.key_averages().table(sort_by="cuda_time_total", row_limit=20))
