from __future__ import annotations

import os
import subprocess
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import torch
import triton
import torch._inductor.config as inductor_config

torch.set_default_device("cuda")
torch.set_default_dtype(torch.float32)

from c3k2.model_c3k2 import C3K2, C_IN, H, W

BS = 16


def _compiled(use_vtc: bool):
    inductor_config.enable_vtc = use_vtc
    torch._dynamo.reset()
    return torch.compile(C3K2(seed=0).cuda().eval())


def _run_one(use_vtc: bool, x):
    compiled = _compiled(use_vtc)
    with torch.no_grad():
        out_cpu = compiled(x).cpu()
    for _ in range(500):
        compiled(x)
    torch.cuda.synchronize()
    t = min(
        triton.testing.do_bench(lambda: compiled(x), warmup=100, rep=500,
                                return_mode="median")
        for _ in range(3)
    )
    return out_cpu, t


def _mem_child(mode: str) -> int:
    torch.manual_seed(42)
    x = torch.randn(BS, C_IN, H, W)
    compiled = _compiled(use_vtc=(mode == "vtc"))
    with torch.no_grad():
        compiled(x)
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    with torch.no_grad():
        compiled(x)
    torch.cuda.synchronize()
    print(f"MEM_MB={torch.cuda.max_memory_allocated() / 1e6:.3f}")
    return 0


def _measure_mem(mode: str) -> float:
    res = subprocess.run(
        [sys.executable, os.path.abspath(__file__), "__mem__", mode],
        capture_output=True, text=True, env=os.environ.copy(),
    )
    for line in res.stdout.splitlines():
        if line.startswith("MEM_MB="):
            return float(line.split("=", 1)[1])
    raise RuntimeError(
        f"memory subprocess ({mode}) failed:\n--- stdout ---\n{res.stdout}\n--- stderr ---\n{res.stderr}"
    )


def main() -> int:
    print("=" * 60)
    print("End-to-end VTC compile test (C3k2)")
    print("=" * 60)

    torch.manual_seed(42)
    x = torch.randn(BS, C_IN, H, W)

    out_baseline, t_baseline = _run_one(use_vtc=False, x=x)
    out_vtc, t_vtc = _run_one(use_vtc=True, x=x)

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

    mem_baseline = _measure_mem("base")
    mem_vtc = _measure_mem("vtc")
    print()
    print("peak GPU memory (MB, fresh process per config):")
    print(f"  torch.compile (no VTC)            : {mem_baseline:.2f}")
    print(f"  torch.compile (enable_vtc=True)   : {mem_vtc:.2f}")
    delta = mem_baseline - mem_vtc
    pct = 100.0 * delta / mem_baseline if mem_baseline else 0.0
    sign = "saved" if delta >= 0 else "extra"
    print(f"  {sign} vs no-VTC compile             : {abs(delta):.2f} MB ({abs(pct):.1f}%)")

    return 0


if __name__ == "__main__":
    if len(sys.argv) > 2 and sys.argv[1] == "__mem__":
        sys.exit(_mem_child(sys.argv[2]))
    sys.exit(main())
