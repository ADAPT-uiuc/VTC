from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import torch
import triton
import torch._inductor.config as inductor_config

torch.set_default_device("cuda")
torch.set_default_dtype(torch.bfloat16)

from gemma.model_gemma import GemmaLayer, BS, H, L, N


def _run_one(label: str, use_vtc: bool, x, mask, k0, v0):
    inductor_config.enable_vtc = use_vtc
    torch._dynamo.reset()
    m = GemmaLayer(seed=0).cuda().eval()
    m.k_cache.copy_(k0)
    m.v_cache.copy_(v0)
    compiled = torch.compile(m)

    with torch.no_grad():
        out = compiled(x, mask).clone()

    torch.cuda.synchronize()
    t = triton.testing.do_bench(lambda: compiled(x, mask), warmup=50, rep=200)

    m.k_cache.copy_(k0)
    m.v_cache.copy_(v0)
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    with torch.no_grad():
        compiled(x, mask)
    torch.cuda.synchronize()
    mem_mb = torch.cuda.max_memory_allocated() / 1e6

    return out, t, mem_mb


def main() -> int:
    print("=" * 60)
    print("End-to-end VTC compile test (Gemma)")
    print("=" * 60)

    x = torch.randn(BS, L, H)
    mask = torch.zeros(1, 1, L, N, dtype=torch.bfloat16)
    _init = GemmaLayer(seed=0).cuda().eval()
    k0 = _init.k_cache.clone()
    v0 = _init.v_cache.clone()
    del _init

    out_baseline, t_baseline, mem_baseline = _run_one(
        "no VTC", use_vtc=False, x=x, mask=mask, k0=k0, v0=v0
    )
    out_vtc, t_vtc, mem_vtc = _run_one(
        "VTC", use_vtc=True, x=x, mask=mask, k0=k0, v0=v0
    )

    diff = (out_baseline.float() - out_vtc.float()).abs()
    abs_baseline = out_baseline.float().abs()
    rel = diff / abs_baseline.clamp(min=1e-3)
    magnitude = abs_baseline.mean().item()
    print()
    print("correctness (VTC vs no-VTC compile):")
    print(
        f"  max_abs={diff.max().item():.4f}  mean_abs={diff.mean().item():.4f}  "
        f"max_rel={rel.max().item():.4f}  mean_rel={rel.mean().item():.4f}  "
        f"magnitude={magnitude:.2f}"
    )
    assert diff.mean().item() < 0.5 * magnitude, (
        f"VTC-compiled mean error {diff.mean().item():.4f} is too large vs magnitude {magnitude:.2f}"
    )

    print()
    print("latency (ms):")
    print(f"  torch.compile (no VTC)            : {t_baseline:.4f}")
    print(f"  torch.compile (enable_vtc=True)   : {t_vtc:.4f}")
    print(f"  speedup vs no-VTC compile         : {t_baseline / t_vtc:.2f}x")

    print()
    print("peak GPU memory (MB):")
    print(f"  torch.compile (no VTC)            : {mem_baseline:.2f}")
    print(f"  torch.compile (enable_vtc=True)   : {mem_vtc:.2f}")
    delta = mem_baseline - mem_vtc
    pct = 100.0 * delta / mem_baseline if mem_baseline else 0.0
    sign = "saved" if delta >= 0 else "extra"
    print(f"  {sign} vs no-VTC compile             : {abs(delta):.2f} MB ({abs(pct):.1f}%)")

    return 0


if __name__ == "__main__":
    sys.exit(main())
