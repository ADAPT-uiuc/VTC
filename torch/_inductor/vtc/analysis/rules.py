from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Dict, List, Literal, Optional, Tuple

import torch
import torch.fx as fx

from torch._inductor.vtc.layout import AffineMap
from torch._inductor.vtc.analysis.deltas import (
    MapDelta,
    classify_profitability,
    clone_delta,
    copy_delta,
    copy_inplace_delta,
    expand_delta,
    identity_delta,
    index_put_delta,
    permute_delta,
    reshape_delta,
    slice_delta,
    slice_scatter_delta,
    split_with_sizes_delta,
    squeeze_delta,
    unsqueeze_delta,
)


@dataclass
class EdgeMeta:
    fx_op_node: fx.Node
    delta: MapDelta
    affine_map: Optional[AffineMap]
    virtual_shape: tuple
    profitability: Literal["TYPE_I", "TYPE_II"]
    side_effect: bool = False
    # Region of the SOURCE node this edge covers, as (dim, start, end) along a
    # single dim; None = full footprint (the whole source maps to dst). Partial
    # footprints arise only from the reverse split/slice edges that decompose a
    # tensor into disjoint pieces.
    footprint: Optional[Tuple[int, int, int]] = None

    def __repr__(self) -> str:
        op = getattr(self.fx_op_node, "target", "?")
        return (
            f"EdgeMeta(op={op}, delta={self.delta.label}, "
            f"prof={self.profitability}"
            + (", side_effect" if self.side_effect else "")
            + (f", footprint={self.footprint}" if self.footprint is not None else "")
            + ")"
        )


def footprints_overlap(
    f1: Optional[Tuple[int, int, int]],
    f2: Optional[Tuple[int, int, int]],
) -> bool:
    if f1 is None or f2 is None:
        return True
    d1, s1, e1 = f1
    d2, s2, e2 = f2
    if d1 != d2:
        return True
    return s1 < e2 and s2 < e1


@dataclass
class EdgeSpec:
    src: str
    dst: str
    meta: EdgeMeta


VTRULES: Dict[torch._ops.OpOverload, Callable[[fx.Node], List[EdgeSpec]]] = {}


def register(op):
    def deco(fn):
        VTRULES[op] = fn
        return fn

    return deco


def _val(node: fx.Node):
    return node.meta.get("val", None)


def _shape_strides(node: fx.Node):
    v = _val(node)
    if v is None:
        return None, None
    shape = tuple(int(s) for s in v.shape)
    strides = tuple(int(s) for s in v.stride())
    return shape, strides


def _make_edge(
    src_node: fx.Node,
    dst_node: fx.Node,
    op_node: fx.Node,
    delta: MapDelta,
    base_strides,
    base_offset: int,
    virtual_shape,
    side_effect: bool = False,
    footprint: Optional[Tuple[int, int, int]] = None,
    prof_override: Optional[str] = None,
) -> EdgeSpec:
    base = AffineMap(list(base_strides), base_offset)
    am = delta.apply(base)
    if prof_override is not None:
        prof: Literal["TYPE_I", "TYPE_II"] = prof_override
    elif am is None or virtual_shape is None:
        prof = "TYPE_II"
    else:
        prof = classify_profitability(am, virtual_shape)
    return EdgeSpec(
        src=src_node.name,
        dst=dst_node.name,
        meta=EdgeMeta(
            fx_op_node=op_node,
            delta=delta,
            affine_map=am,
            virtual_shape=tuple(virtual_shape) if virtual_shape is not None else (),
            profitability=prof,
            side_effect=side_effect,
            footprint=footprint,
        ),
    )


def _inverse_perm(perm):
    inv = [0] * len(perm)
    for i, p in enumerate(perm):
        inv[p] = i
    return inv


@register(torch.ops.aten.reshape.default)
@register(torch.ops.aten.view.default)
def _reshape_rule(node: fx.Node) -> List[EdgeSpec]:
    inp = node.args[0]
    if not isinstance(inp, fx.Node):
        return []
    in_shape, in_strides = _shape_strides(inp)
    out_shape, out_strides = _shape_strides(node)
    if in_shape is None or out_shape is None:
        return []
    edges: List[EdgeSpec] = []
    edges.append(
        _make_edge(
            node, inp, node,
            reshape_delta(in_shape, out_shape, in_strides),
            in_strides, 0, out_shape,
        )
    )
    edges.append(
        _make_edge(
            inp, node, node,
            reshape_delta(out_shape, in_shape, out_strides),
            out_strides, 0, in_shape,
        )
    )
    return edges


@register(torch.ops.aten.permute.default)
def _permute_rule(node: fx.Node) -> List[EdgeSpec]:
    inp = node.args[0]
    if not isinstance(inp, fx.Node):
        return []
    perm = list(node.args[1])
    in_shape, in_strides = _shape_strides(inp)
    out_shape, _ = _shape_strides(node)
    if in_shape is None or out_shape is None:
        return []
    edges: List[EdgeSpec] = []
    edges.append(
        _make_edge(node, inp, node, permute_delta(perm), in_strides, 0, out_shape)
    )
    _, out_strides = _shape_strides(node)
    edges.append(
        _make_edge(
            inp, node, node,
            permute_delta(_inverse_perm(perm)),
            out_strides, 0, in_shape,
        )
    )
    return edges


@register(torch.ops.aten.transpose.int)
def _transpose_rule(node: fx.Node) -> List[EdgeSpec]:
    inp = node.args[0]
    if not isinstance(inp, fx.Node):
        return []
    in_shape, in_strides = _shape_strides(inp)
    out_shape, out_strides = _shape_strides(node)
    if in_shape is None or out_shape is None:
        return []
    ndim = len(in_shape)
    try:
        d0 = int(node.args[1])
        d1 = int(node.args[2])
    except (TypeError, ValueError, IndexError):
        return []
    if d0 < 0:
        d0 += ndim
    if d1 < 0:
        d1 += ndim
    perm = list(range(ndim))
    perm[d0], perm[d1] = perm[d1], perm[d0]
    edges: List[EdgeSpec] = []
    edges.append(
        _make_edge(node, inp, node, permute_delta(perm), in_strides, 0, out_shape)
    )
    edges.append(
        _make_edge(inp, node, node, permute_delta(perm), out_strides, 0, in_shape)
    )
    return edges


@register(torch.ops.aten.cat.default)
def _cat_rule(node: fx.Node) -> List[EdgeSpec]:
    inputs = node.args[0]
    if not isinstance(inputs, (list, tuple)) or not inputs:
        return []
    dim = int(node.args[1]) if len(node.args) > 1 else 0
    out_shape, out_strides = _shape_strides(node)
    if out_shape is None:
        return []
    if dim < 0:
        dim += len(out_shape)
    edges: List[EdgeSpec] = []
    start = 0
    for inp in inputs:
        if not isinstance(inp, fx.Node):
            return []
        in_shape, _ = _shape_strides(inp)
        if in_shape is None:
            return []
        width = int(in_shape[dim])
        edges.append(
            _make_edge(
                inp, node, node,
                slice_delta(dim, start),
                out_strides, 0, in_shape,
            )
        )
        start += width
    return edges


@register(torch.ops.aten.slice.Tensor)
def _slice_rule(node: fx.Node) -> List[EdgeSpec]:
    inp = node.args[0]
    if not isinstance(inp, fx.Node):
        return []
    dim = int(node.args[1])
    start = int(node.args[2]) if len(node.args) > 2 and node.args[2] is not None else 0
    in_shape, in_strides = _shape_strides(inp)
    out_shape, _ = _shape_strides(node)
    if in_shape is None or out_shape is None:
        return []
    return [
        _make_edge(
            node, inp, node,
            slice_delta(dim, start),
            in_strides, 0, out_shape,
        )
    ]


@register(torch.ops.aten.expand.default)
def _expand_rule(node: fx.Node) -> List[EdgeSpec]:
    inp = node.args[0]
    if not isinstance(inp, fx.Node):
        return []
    in_shape, in_strides = _shape_strides(inp)
    out_shape, out_strides = _shape_strides(node)
    if in_shape is None or out_shape is None:
        return []
    if len(in_shape) != len(out_shape):
        return []
    bcast = [d for d in range(len(in_shape)) if in_shape[d] == 1 and out_shape[d] != 1]
    edges: List[EdgeSpec] = []
    edges.append(
        _make_edge(
            node, inp, node,
            expand_delta(bcast),
            in_strides, 0, out_shape,
        )
    )
    edges.append(
        _make_edge(
            inp, node, node,
            identity_delta(label=f"expand-inverse(bcast={bcast})"),
            out_strides, 0, in_shape,
        )
    )
    return edges


@register(torch.ops.aten.unsqueeze.default)
def _unsqueeze_rule(node: fx.Node) -> List[EdgeSpec]:
    inp = node.args[0]
    if not isinstance(inp, fx.Node):
        return []
    dim = int(node.args[1])
    in_shape, in_strides = _shape_strides(inp)
    out_shape, out_strides = _shape_strides(node)
    if in_shape is None or out_shape is None:
        return []
    if dim < 0:
        dim += len(out_shape)
    edges: List[EdgeSpec] = []
    edges.append(
        _make_edge(
            node, inp, node,
            unsqueeze_delta(dim),
            in_strides, 0, out_shape,
        )
    )
    edges.append(
        _make_edge(
            inp, node, node,
            squeeze_delta(dim),
            out_strides, 0, in_shape,
        )
    )
    return edges


@register(torch.ops.aten.clone.default)
def _clone_rule(node: fx.Node) -> List[EdgeSpec]:
    inp = node.args[0]
    if not isinstance(inp, fx.Node):
        return []
    memory_format = None
    if "memory_format" in (node.kwargs or {}):
        memory_format = node.kwargs["memory_format"]
    in_shape, in_strides = _shape_strides(inp)
    out_shape, out_strides = _shape_strides(node)
    if in_shape is None or out_shape is None:
        return []
    edges: List[EdgeSpec] = []
    edges.append(
        _make_edge(
            node, inp, node,
            clone_delta(memory_format),
            in_strides, 0, out_shape,
        )
    )
    edges.append(
        _make_edge(
            inp, node, node,
            identity_delta(label=f"clone-inverse(memory_format={memory_format})"),
            out_strides, 0, in_shape,
        )
    )
    return edges


@register(torch.ops.aten.copy.default)
def _copy_rule(node: fx.Node) -> List[EdgeSpec]:
    if len(node.args) < 2:
        return []
    dst, src = node.args[0], node.args[1]
    if not isinstance(dst, fx.Node) or not isinstance(src, fx.Node):
        return []
    src_shape, src_strides = _shape_strides(src)
    dst_shape, dst_strides = _shape_strides(dst)
    out_shape, out_strides = _shape_strides(node)
    if src_shape is None or out_shape is None:
        return []
    edges: List[EdgeSpec] = []
    edges.append(
        _make_edge(
            node, src, node,
            copy_delta(),
            src_strides, 0, out_shape,
        )
    )
    edges.append(
        _make_edge(
            src, node, node,
            copy_delta(),
            out_strides, 0, src_shape,
        )
    )
    if dst_shape is not None:
        edges.append(
            _make_edge(
                node, dst, node,
                identity_delta(label="copy-out-as-dst"),
                dst_strides, 0, out_shape,
            )
        )
        edges.append(
            _make_edge(
                dst, node, node,
                identity_delta(label="copy-dst-as-out"),
                out_strides, 0, dst_shape,
            )
        )
    return edges


@register(torch.ops.aten.copy_.default)
def _copy_inplace_rule(node: fx.Node) -> List[EdgeSpec]:
    if len(node.args) < 2:
        return []
    dst, src = node.args[0], node.args[1]
    if not isinstance(dst, fx.Node) or not isinstance(src, fx.Node):
        return []
    src_shape, src_strides = _shape_strides(src)
    dst_shape, dst_strides = _shape_strides(dst)
    if src_shape is None or dst_shape is None:
        return []
    edges: List[EdgeSpec] = []
    edges.append(
        _make_edge(
            node, src, node,
            copy_inplace_delta(),
            src_strides, 0, dst_shape,
            side_effect=True,
        )
    )
    edges.append(
        _make_edge(
            src, node, node,
            copy_inplace_delta(),
            dst_strides, 0, src_shape,
            side_effect=True,
        )
    )
    return edges


@register(torch.ops.aten.slice_scatter.default)
def _slice_scatter_rule(node: fx.Node) -> List[EdgeSpec]:
    if len(node.args) < 4:
        return []
    inp = node.args[0]
    src = node.args[1]
    if not isinstance(inp, fx.Node) or not isinstance(src, fx.Node):
        return []
    try:
        dim = int(node.args[2])
        start = int(node.args[3])
    except (TypeError, ValueError):
        return []
    in_shape, in_strides = _shape_strides(inp)
    src_shape, _ = _shape_strides(src)
    out_shape, _ = _shape_strides(node)
    if in_shape is None or src_shape is None or out_shape is None:
        return []
    if dim < 0:
        dim += len(in_shape)
    edges: List[EdgeSpec] = []
    edges.append(
        _make_edge(
            node, inp, node,
            identity_delta(label="slice_scatter-out-is-input"),
            in_strides, 0, out_shape,
            side_effect=True,
        )
    )
    edges.append(
        _make_edge(
            src, node, node,
            slice_scatter_delta(dim, start),
            in_strides, 0, src_shape,
            side_effect=True,
        )
    )
    return edges


@register(torch.ops.aten.split_with_sizes.default)
def _split_with_sizes_rule(node: fx.Node) -> List[EdgeSpec]:
    import operator as op_mod

    inp = node.args[0]
    if not isinstance(inp, fx.Node):
        return []
    sizes = node.args[1]
    if not isinstance(sizes, (list, tuple)):
        return []
    dim = int(node.args[2]) if len(node.args) > 2 else 0
    in_shape, in_strides = _shape_strides(inp)
    if in_shape is None:
        return []
    if dim < 0:
        dim += len(in_shape)
    edges: List[EdgeSpec] = []
    for u in node.users:
        if u.op != "call_function" or u.target is not op_mod.getitem:
            continue
        if not isinstance(u.args, tuple) or len(u.args) < 2 or u.args[0] is not node:
            continue
        try:
            idx = int(u.args[1])
        except (TypeError, ValueError):
            continue
        out_shape, _ = _shape_strides(u)
        if out_shape is None:
            continue
        edges.append(
            _make_edge(
                u, inp, node,
                split_with_sizes_delta(dim, sizes, idx),
                in_strides, 0, out_shape,
            )
        )
    return edges


@register(torch.ops.aten.index_put_.default)
def _index_put_inplace_rule(node: fx.Node) -> List[EdgeSpec]:
    if len(node.args) < 3:
        return []
    cache = node.args[0]
    indices = node.args[1]
    value = node.args[2]
    if not isinstance(cache, fx.Node) or not isinstance(value, fx.Node):
        return []
    if not isinstance(indices, (list, tuple)) or len(indices) < 2:
        return []
    if indices[0] is not None:
        return []
    full_node = indices[1]
    if not isinstance(full_node, fx.Node):
        return []
    if full_node.target is not torch.ops.aten.full.default:
        return []
    if len(full_node.args) < 2:
        return []
    try:
        position = int(full_node.args[1])
    except (TypeError, ValueError):
        return []
    for extra in indices[2:]:
        if extra is not None:
            return []

    dim = 1
    cache_shape, cache_strides = _shape_strides(cache)
    value_shape, _ = _shape_strides(value)
    out_shape, _ = _shape_strides(node)
    if cache_shape is None or value_shape is None or out_shape is None:
        return []

    edges: List[EdgeSpec] = []
    edges.append(
        _make_edge(
            node, cache, node,
            identity_delta(label="index_put_-out-is-cache"),
            cache_strides, 0, out_shape,
            side_effect=True,
        )
    )
    edges.append(
        _make_edge(
            value, node, node,
            index_put_delta(dim, position),
            cache_strides, 0, value_shape,
            side_effect=True,
        )
    )
    return edges
