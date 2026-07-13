from __future__ import annotations

import operator
from dataclasses import dataclass
from functools import reduce
from typing import Callable, List, Literal, Optional, Sequence, Tuple

from torch._inductor.vtc.layout import AffineMap, DivBias

GPU_COALESCING_SIZE = 32


def suffix_products(shape: Sequence[int]) -> List[int]:
    out = [1] * len(shape)
    for i in range(len(shape) - 2, -1, -1):
        out[i] = out[i + 1] * shape[i + 1]
    return out


def reshape_with_biases(
    in_shape: Sequence[int],
    in_strides: Sequence[int],
    out_shape: Sequence[int],
) -> Optional[Tuple[List[int], List[DivBias]]]:
    in_pairs = [(d, s) for d, s in zip(in_shape, in_strides) if d != 1]
    out_squeezed = [d for d in out_shape if d != 1]

    total_in = reduce(operator.mul, [d for d, _ in in_pairs], 1)
    total_out = reduce(operator.mul, out_squeezed, 1)
    if total_in != total_out:
        return None

    groups: List[Tuple[int, int]] = []
    if in_pairs:
        cur_size = in_pairs[-1][0]
        cur_inner = in_pairs[-1][1]
        for i in range(len(in_pairs) - 2, -1, -1):
            d_i, s_i = in_pairs[i]
            d_next, s_next = in_pairs[i + 1]
            if s_i == d_next * s_next:
                cur_size *= d_i
            else:
                groups.append((cur_size, cur_inner))
                cur_size = d_i
                cur_inner = s_i
        groups.append((cur_size, cur_inner))

    out_strides_sq = [0] * len(out_squeezed)
    out_biases_sq: List[Optional[DivBias]] = [None] * len(out_squeezed)

    if out_squeezed:
        if not groups:
            return None
        gi = 0
        cur_remaining = groups[gi][0]
        cur_inner = groups[gi][1]
        running = 1
        for j in range(len(out_squeezed) - 1, -1, -1):
            d_out = out_squeezed[j]
            if d_out <= cur_remaining and cur_remaining % d_out == 0:
                out_strides_sq[j] = cur_inner * running
                running *= d_out
                cur_remaining //= d_out
                if cur_remaining == 1:
                    gi += 1
                    if gi < len(groups):
                        cur_remaining = groups[gi][0]
                        cur_inner = groups[gi][1]
                        running = 1
                    elif j > 0:
                        return None
                continue

            if cur_inner != 0:
                return None
            if d_out % cur_remaining != 0:
                return None
            outer_factor = d_out // cur_remaining
            gi += 1
            if gi >= len(groups):
                return None
            next_size, next_inner = groups[gi]
            if outer_factor > next_size or next_size % outer_factor != 0:
                return None
            out_strides_sq[j] = 0
            out_biases_sq[j] = DivBias(
                dim=j,
                divisor=int(cur_remaining),
                multiplier=int(next_inner * running),
            )
            running = outer_factor
            cur_remaining = next_size // outer_factor
            cur_inner = next_inner
            if cur_remaining == 1:
                gi += 1
                if gi < len(groups):
                    cur_remaining = groups[gi][0]
                    cur_inner = groups[gi][1]
                    running = 1
                elif j > 0:
                    return None

    result_strides = [0] * len(out_shape)
    result_biases: List[DivBias] = []
    sq_idx = 0
    for i, d in enumerate(out_shape):
        if d == 1:
            result_strides[i] = 0
        else:
            result_strides[i] = out_strides_sq[sq_idx]
            if out_biases_sq[sq_idx] is not None:
                bias = out_biases_sq[sq_idx]
                result_biases.append(
                    DivBias(dim=i, divisor=bias.divisor, multiplier=bias.multiplier)
                )
            sq_idx += 1
    return result_strides, result_biases


def reshape_strides(
    in_shape: Sequence[int],
    in_strides: Sequence[int],
    out_shape: Sequence[int],
) -> Optional[List[int]]:
    in_pairs = [(d, s) for d, s in zip(in_shape, in_strides) if d != 1]
    out_squeezed = [d for d in out_shape if d != 1]

    total_in = reduce(operator.mul, [d for d, _ in in_pairs], 1)
    total_out = reduce(operator.mul, out_squeezed, 1)
    if total_in != total_out:
        return None

    groups: List[Tuple[int, int]] = []
    if in_pairs:
        cur_size = in_pairs[-1][0]
        cur_inner = in_pairs[-1][1]
        for i in range(len(in_pairs) - 2, -1, -1):
            d_i, s_i = in_pairs[i]
            d_next, s_next = in_pairs[i + 1]
            if s_i == d_next * s_next:
                cur_size *= d_i
            else:
                groups.append((cur_size, cur_inner))
                cur_size = d_i
                cur_inner = s_i
        groups.append((cur_size, cur_inner))

    out_strides_sq = [0] * len(out_squeezed)
    if out_squeezed:
        if not groups:
            return None
        gi = 0
        cur_remaining = groups[gi][0]
        cur_inner = groups[gi][1]
        running = 1
        for j in range(len(out_squeezed) - 1, -1, -1):
            d_out = out_squeezed[j]
            if d_out > cur_remaining or cur_remaining % d_out != 0:
                return None
            out_strides_sq[j] = cur_inner * running
            running *= d_out
            cur_remaining //= d_out
            if cur_remaining == 1:
                gi += 1
                if gi < len(groups):
                    cur_remaining = groups[gi][0]
                    cur_inner = groups[gi][1]
                    running = 1
                elif j > 0:
                    return None

    result = [0] * len(out_shape)
    sq_idx = 0
    for i, d in enumerate(out_shape):
        if d == 1:
            result[i] = 0
        else:
            result[i] = out_strides_sq[sq_idx]
            sq_idx += 1
    return result


def is_reshape_representable(
    old_shape: Sequence[int],
    new_shape: Sequence[int],
    old_strides: Sequence[int],
) -> bool:
    return reshape_strides(old_shape, old_strides, new_shape) is not None


@dataclass
class MapDelta:
    apply: Callable[[AffineMap], Optional[AffineMap]]
    label: str

    def __repr__(self) -> str:
        return f"MapDelta({self.label})"


def identity_delta(label: str = "identity") -> MapDelta:
    def apply(am: AffineMap) -> Optional[AffineMap]:
        return AffineMap(list(am.strides), am.offset, list(am.biases))

    return MapDelta(apply, label)


def reshape_delta(
    old_shape: Sequence[int],
    new_shape: Sequence[int],
    old_strides: Sequence[int] = (),
) -> MapDelta:
    old_shape_t = tuple(old_shape)
    new_shape_t = tuple(new_shape)

    def apply(base: AffineMap) -> Optional[AffineMap]:
        if base.biases:
            return None
        result = reshape_with_biases(old_shape_t, base.strides, new_shape_t)
        if result is None:
            return None
        new_strides, new_biases = result
        return AffineMap(new_strides, base.offset, new_biases)

    return MapDelta(apply, f"reshape {list(old_shape)} -> {list(new_shape)}")


def permute_delta(perm: Sequence[int]) -> MapDelta:
    perm_list = list(perm)
    inverse_perm = [0] * len(perm_list)
    for new_pos, old_dim in enumerate(perm_list):
        inverse_perm[old_dim] = new_pos

    def apply(base: AffineMap) -> Optional[AffineMap]:
        new_strides = [base.strides[perm_list[i]] for i in range(len(perm_list))]
        new_biases = [
            DivBias(dim=inverse_perm[b.dim], divisor=b.divisor, multiplier=b.multiplier)
            for b in base.biases
        ]
        return AffineMap(new_strides, base.offset, new_biases)

    return MapDelta(apply, f"permute {perm_list}")


def slice_delta(dim: int, start: int) -> MapDelta:
    def apply(base: AffineMap) -> Optional[AffineMap]:
        new_offset = base.offset + start * base.strides[dim]
        # If a bias lives on the sliced dim, the slice must be divisor-aligned
        # so the floor-division remains correct after the index shift; pull
        # the constant `⌊start/divisor⌋·multiplier` into offset.
        new_biases = []
        for b in base.biases:
            if b.dim == dim:
                if start % b.divisor != 0:
                    return None
                new_offset += (start // b.divisor) * b.multiplier
                new_biases.append(b)
            else:
                new_biases.append(b)
        return AffineMap(list(base.strides), new_offset, new_biases)

    return MapDelta(apply, f"slice dim={dim} start={start}")


def slice_scatter_delta(dim: int, start: int) -> MapDelta:
    def apply(base: AffineMap) -> Optional[AffineMap]:
        new_offset = base.offset + start * base.strides[dim]
        new_biases = []
        for b in base.biases:
            if b.dim == dim:
                if start % b.divisor != 0:
                    return None
                new_offset += (start // b.divisor) * b.multiplier
                new_biases.append(b)
            else:
                new_biases.append(b)
        return AffineMap(list(base.strides), new_offset, new_biases)

    return MapDelta(apply, f"slice_scatter dim={dim} start={start}")


def split_with_sizes_delta(
    dim: int, sizes: Sequence[int], output_index: int
) -> MapDelta:
    offset_chunks = int(sum(sizes[:output_index]))

    def apply(base: AffineMap) -> Optional[AffineMap]:
        new_offset = base.offset + offset_chunks * base.strides[dim]
        new_biases = []
        for b in base.biases:
            if b.dim == dim:
                if offset_chunks % b.divisor != 0:
                    return None
                new_offset += (offset_chunks // b.divisor) * b.multiplier
                new_biases.append(b)
            else:
                new_biases.append(b)
        return AffineMap(list(base.strides), new_offset, new_biases)

    return MapDelta(
        apply, f"split_with_sizes dim={dim} output_index={output_index}"
    )


def index_put_delta(dim: int, position: int) -> MapDelta:
    def apply(base: AffineMap) -> Optional[AffineMap]:
        new_offset = base.offset + position * base.strides[dim]
        new_biases = []
        for b in base.biases:
            if b.dim == dim:
                if position % b.divisor != 0:
                    return None
                new_offset += (position // b.divisor) * b.multiplier
                new_biases.append(b)
            else:
                new_biases.append(b)
        return AffineMap(list(base.strides), new_offset, new_biases)

    return MapDelta(apply, f"index_put_ dim={dim} pos={position}")


def expand_delta(broadcast_dims: Sequence[int]) -> MapDelta:
    bd = list(broadcast_dims)

    def apply(base: AffineMap) -> Optional[AffineMap]:
        new_strides = list(base.strides)
        for d in bd:
            new_strides[d] = 0
        return AffineMap(new_strides, base.offset, list(base.biases))

    return MapDelta(apply, f"expand broadcast_dims={bd}")


def unsqueeze_delta(dim: int) -> MapDelta:
    def apply(base: AffineMap) -> Optional[AffineMap]:
        new_strides = list(base.strides)
        new_strides.insert(dim, 0)
        new_biases = [
            DivBias(
                dim=(b.dim + 1) if b.dim >= dim else b.dim,
                divisor=b.divisor, multiplier=b.multiplier,
            )
            for b in base.biases
        ]
        return AffineMap(new_strides, base.offset, new_biases)

    return MapDelta(apply, f"unsqueeze dim={dim}")


def squeeze_delta(dim: int) -> MapDelta:
    def apply(base: AffineMap) -> Optional[AffineMap]:
        new_strides = list(base.strides)
        del new_strides[dim]
        # Reject if a bias sat on the removed dim.
        new_biases = []
        for b in base.biases:
            if b.dim == dim:
                return None
            new_biases.append(
                DivBias(
                    dim=(b.dim - 1) if b.dim > dim else b.dim,
                    divisor=b.divisor, multiplier=b.multiplier,
                )
            )
        return AffineMap(new_strides, base.offset, new_biases)

    return MapDelta(apply, f"squeeze dim={dim}")


def clone_delta(memory_format=None) -> MapDelta:
    return identity_delta(f"clone(memory_format={memory_format})")


def copy_delta() -> MapDelta:
    return identity_delta("copy")


def copy_inplace_delta() -> MapDelta:
    return identity_delta("copy_")


def classify_profitability(
    am: AffineMap, virtual_shape: Sequence[int]
) -> Literal["TYPE_I", "TYPE_II"]:
    n = len(virtual_shape)
    if n == 0:
        return "TYPE_I"
    strides = list(am.strides)
    if len(strides) != n:
        return "TYPE_II"
    suffix_prods = suffix_products(virtual_shape)
    d = n
    for i in range(n - 1, -1, -1):
        if virtual_shape[i] == 1 or strides[i] == suffix_prods[i]:
            d = i
        else:
            break
    if d == 0:
        return "TYPE_I"
    tail = 1
    for i in range(d, n):
        tail *= virtual_shape[i]
    if tail >= GPU_COALESCING_SIZE:
        return "TYPE_I"
    return "TYPE_II"
