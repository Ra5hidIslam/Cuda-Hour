# Correctness test for softmax_tuned.cu, with the same checks and inputs as test_softmax.py.
# v3_cfg and v4 also run directly on every shape, with settings that softmax_tuned() may not pick.
import sys
import torch
from torch.utils.cpp_extension import load

ext = load(name="softmax_tuned_ext", sources=["softmax_tuned.cu"],
           extra_cuda_cflags=["-O3", "-lineinfo"])
fns = {"tuned": ext.softmax_tuned,
       "v3 b128": lambda x: ext.softmax_v3_cfg(x, 128, 0),
       "v3 s45000": lambda x: ext.softmax_v3_cfg(x, 256, 45000),
       "v4": lambda x: ext.softmax_v4(x, 4096, 32 << 20),
       # 256-wide tiles and one row per chunk: more pairs than threads on the long rows.
       "v4 small": lambda x: ext.softmax_v4(x, 256, 1)}

# (rows, cols). Small and odd cols find edge bugs: cols < 32, cols < 256 (threads with no
# element), cols not a multiple of 4 (v3 scalar path), cols just over a block's width.
shapes = [(1, 1), (1, 2), (3, 31), (5, 32), (7, 33), (2, 255), (4, 256), (3, 257),
          (9, 1000), (4, 1023), (2, 1025), (64, 4096), (3, 4097), (1000, 128),
          (128, 32000), (4, 128256),
          # Around the limits in softmax_tuned(), and enough rows for several v4 chunks.
          (5, 512), (5, 513), (5, 2047), (5, 2048), (5, 8193), (5, 16384), (5, 16385), (3, 65537),
          (300, 65536), (300, 65537)]


def make_inputs(rows, cols):
    """Yield (case name, input). Each case attacks a different weak point."""
    g = torch.Generator(device="cuda").manual_seed(rows * 100_003 + cols)
    base = torch.randn(rows, cols, device="cuda", generator=g)
    yield "randn", base
    # exp(x) overflows float32 above about 88.7, so naive softmax gives inf / inf = NaN here.
    yield "large", base * 100 + 1000
    # All values very negative: naive exp underflows to 0, so naive softmax gives 0 / 0 = NaN.
    yield "very negative", base * 100 - 1000
    # One huge value per row, in a random column: output is almost one-hot.
    spike = base.clone()
    spike[torch.arange(rows), torch.randint(0, cols, (rows,), device="cuda", generator=g)] = 1e4
    yield "spike", spike
    # Every value in the row the same: output is 1 / cols everywhere.
    yield "constant", torch.full((rows, cols), 7.0, device="cuda")
    # Causal-mask style: the first half of each row is -inf (at least one value stays finite).
    # A row that starts with -inf is the case that breaks a careless (m, d) update.
    if cols > 1:
        masked = base.clone()
        masked[:, : cols // 2] = float("-inf")
        yield "masked -inf", masked


fails = 0
for rows, cols in shapes:
    for case, x in make_inputs(rows, cols):
        ref = torch.softmax(x.double(), dim=1)
        for name, fn in fns.items():
            y1 = fn(x)
            y2 = fn(x)
            torch.cuda.synchronize()
            finite = bool(torch.isfinite(y1).all())
            err = (y1.double() - ref).abs().max().item() if finite else float("nan")
            close = finite and torch.allclose(y1.double(), ref, rtol=1e-4, atol=1e-6)
            sums_ok = finite and bool(((y1.double().sum(dim=1) - 1).abs() < 1e-4).all())
            same = torch.equal(y1, y2)
            if not finite:
                status = "FAIL inf/NaN"
            elif not close:
                status = "FAIL value"
            elif not sums_ok:
                status = "FAIL row sum"
            elif not same:
                status = "FAIL run-to-run"
            else:
                status = "OK"
            fails += status != "OK"
            if status != "OK" or case == "randn":
                print(f"{rows:>5} x {cols:<6} {case:<14} {name:<9}  max_err={err:.2e}  {status}")

print(f"\n{fails} failures")
sys.exit(1 if fails else 0)
