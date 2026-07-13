from __future__ import annotations

from typing import Callable, Dict, Hashable, Tuple

import torch

# Fuse only if the fused kernel clearly beats the baseline by at least this
# fraction — a noise guard-band (should_fuse = t_fused < t_base * (1 - margin)).
DEFAULT_MARGIN = 0.05

_CACHE: Dict[Hashable, Tuple[float, float, bool]] = {}


def make_randn(shape, dtype: torch.dtype, device="cuda") -> torch.Tensor:
    shp = tuple(int(s) for s in shape)
    if dtype.is_floating_point or dtype.is_complex:
        return torch.randn(shp, dtype=dtype, device=device)
    return torch.randint(0, 2, shp, dtype=dtype, device=device)


def time_ms(fn: Callable[[], object]) -> float:
    from triton.testing import do_bench

    return float(do_bench(fn, return_mode="median"))


def profile_decomposition(
    fused_fn: Callable[[], object],
    baseline_fn: Callable[[], object],
    *,
    sig: Hashable,
    margin: float = DEFAULT_MARGIN,
) -> Tuple[float, float, bool]:
    cached = _CACHE.get(sig)
    if cached is not None:
        return cached
    t_fused = time_ms(fused_fn)
    t_base = time_ms(baseline_fn)
    should_fuse = t_fused < t_base * (1.0 - margin)
    result = (t_fused, t_base, should_fuse)
    _CACHE[sig] = result
    return result


def clear_cache() -> None:
    _CACHE.clear()
