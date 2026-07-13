from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Dict, FrozenSet, List, Optional, Set, Tuple

import torch
import torch.fx as fx

from torch._inductor.vtc.layout import AffineMap, Segment, VirtualLayout
from torch._inductor.vtc.analysis.deltas import classify_profitability
from torch._inductor.vtc.analysis.rules import VTRULES, EdgeMeta
from torch._inductor.vtc.analysis.vtog import VTOG

logger = logging.getLogger(__name__)

EdgeId = Tuple[str, str, int]


@dataclass
class PointsToGraph:
    selected_edges: Set[EdgeId]
    edge_meta: Dict[EdgeId, EdgeMeta]
    layouts: Dict[str, AffineMap] = field(default_factory=dict)
    virtual_shapes: Dict[str, Tuple[int, ...]] = field(default_factory=dict)
    anchors: Set[str] = field(default_factory=set)
    eliminable_dm_ops: Set[fx.Node] = field(default_factory=set)
    total_saving: float = 0.0

    multi_layouts: Dict[str, VirtualLayout] = field(default_factory=dict)
    multi_anchors: Dict[str, List[Optional[str]]] = field(default_factory=dict)
    multi_writers: Dict[str, List[Optional[str]]] = field(default_factory=dict)
    multi_targets: Dict[str, List[Optional[str]]] = field(default_factory=dict)

    cat_layouts: Dict[str, VirtualLayout] = field(default_factory=dict)
    cat_producers: Dict[str, List[str]] = field(default_factory=dict)

    _outgoing_by_src: Dict[str, List[Tuple[str, int, EdgeMeta]]] = field(
        default_factory=dict
    )

    def __post_init__(self) -> None:
        self._index()

    def _index(self) -> None:
        self._outgoing_by_src = {}
        for eid in self.selected_edges:
            src, dst, key = eid
            meta = self.edge_meta[eid]
            self._outgoing_by_src.setdefault(src, []).append((dst, key, meta))

    def selected_out(self, src: str) -> List[Tuple[str, int, EdgeMeta]]:
        return self._outgoing_by_src.get(src, [])


def _node_numel(node: fx.Node) -> int:
    v = node.meta.get("val", None)
    if v is None or not hasattr(v, "shape"):
        return 0
    n = 1
    for d in v.shape:
        n *= int(d)
    return n


def _shape_strides(node: fx.Node):
    v = node.meta.get("val", None)
    if v is None or not hasattr(v, "shape"):
        return None, None
    return tuple(int(s) for s in v.shape), tuple(int(s) for s in v.stride())


# Static auto-approve floor: below this the eliminated copy is negligible
# (~2 cache lines), so defer the fuse/no-fuse call to profiling.
_MIN_FUSE_BYTES = 256


def _dtype_itemsize(node: Optional[fx.Node], default: int = 4) -> int:
    if node is None:
        return default
    v = node.meta.get("val", None)
    if v is None or not hasattr(v, "dtype"):
        return default
    return v.dtype.itemsize


def _node_nbytes(node: fx.Node) -> int:
    return _node_numel(node) * _dtype_itemsize(node)


def _materialization_cost(shape, itemsize: int) -> int:
    n = 1
    for d in shape:
        n *= int(d)
    return n * itemsize


def _segment_virtual_shape(shape, split_dim: int, lo: int, hi: int) -> List[int]:
    s = list(shape)
    s[split_dim] = hi - lo
    return s


def _would_close_cycle(selected_edges: Set[EdgeId], src: str, dst: str) -> bool:
    if src == dst:
        return True
    adj: Dict[str, List[str]] = {}
    for (s, d, _k) in selected_edges:
        adj.setdefault(s, []).append(d)
    seen: Set[str] = set()
    stack = [dst]
    while stack:
        n = stack.pop()
        if n == src:
            return True
        if n in seen:
            continue
        seen.add(n)
        stack.extend(adj.get(n, ()))
    return False


def _best_outgoing_subset(
    v: str,
    out_edges: List[Tuple[EdgeId, EdgeMeta]],
    conflict_pairs: List[FrozenSet[EdgeId]],
    type_filter: str,
) -> Tuple[List[Tuple[EdgeId, EdgeMeta]], int]:
    candidates = [
        (eid, meta)
        for (eid, meta) in out_edges
        if meta.profitability == type_filter
    ]
    if not candidates:
        return [], 0

    cand_set = {eid for eid, _ in candidates}
    relevant_conflicts = [c for c in conflict_pairs if c.issubset(cand_set)]

    if not relevant_conflicts:
        w = sum(_node_numel(meta.fx_op_node) for _eid, meta in candidates)
        return candidates, w

    best_subset: List[Tuple[EdgeId, EdgeMeta]] = []
    best_weight = -1
    n = len(candidates)
    for mask in range(1, 1 << n):
        chosen = [candidates[i] for i in range(n) if mask & (1 << i)]
        chosen_ids = {eid for eid, _ in chosen}
        conflict = False
        for cpair in relevant_conflicts:
            if cpair.issubset(chosen_ids):
                conflict = True
                break
        if conflict:
            continue
        w = 0
        for _eid, meta in chosen:
            w += _node_numel(meta.fx_op_node)
        if w > best_weight:
            best_weight = w
            best_subset = chosen
    if best_weight < 0:
        return [], 0
    return best_subset, best_weight


def run_greedy(vtog: VTOG) -> PointsToGraph:
    A: Set[str] = set(vtog.physical)
    C: Set[EdgeId] = set()
    edge_meta_for_selected: Dict[EdgeId, EdgeMeta] = {}
    total_saving = 0

    nodes = set(vtog.g.nodes)
    skip: Set[str] = set()
    while True:
        best_v: Optional[str] = None
        best_subset: List[Tuple[EdgeId, EdgeMeta]] = []
        best_weight = -1
        for v in nodes - A - skip:
            out_edges: List[Tuple[EdgeId, EdgeMeta]] = []
            for u, t, k, d in vtog.g.out_edges(v, keys=True, data=True):
                if t not in A:
                    continue
                meta: EdgeMeta = d["meta"]
                out_edges.append(((u, t, k), meta))
            if not out_edges:
                continue
            subset, weight = _best_outgoing_subset(
                v, out_edges, vtog.conflict_sets[v], "TYPE_I"
            )
            if not subset:
                continue
            if weight > best_weight:
                best_v = v
                best_subset = subset
                best_weight = weight
        if best_v is None:
            break
        safe_subset = [
            (eid, meta)
            for (eid, meta) in best_subset
            if not _would_close_cycle(C, eid[0], eid[1])
        ]
        if not safe_subset:
            skip.add(best_v)
            continue
        A.add(best_v)
        committed_weight = 0
        for eid, meta in safe_subset:
            C.add(eid)
            edge_meta_for_selected[eid] = meta
            committed_weight += _node_numel(meta.fx_op_node)
        total_saving += committed_weight

    virtual_srcs = {eid[0] for eid in C}
    anchors = set(vtog.physical) | {
        n
        for n in vtog.g.nodes
        if vtog.g.nodes[n].get("fx_node") is not None and n not in virtual_srcs
    }
    ptg = PointsToGraph(
        selected_edges=C,
        edge_meta=edge_meta_for_selected,
        anchors=anchors,
        total_saving=float(total_saving),
    )

    for v in nodes - vtog.physical:
        if v not in A:
            continue
        layout = realize_chain(ptg, v, vtog.gm)
        if layout is not None:
            ptg.layouts[v] = layout
            shape, _ = _shape_strides(_get_node(vtog.gm, v))
            if shape is not None:
                ptg.virtual_shapes[v] = shape

    for node in vtog.gm.graph.nodes:
        if node.op == "call_function" and node.target == torch.ops.aten.mm.default:
            res = realize_chain_multi(ptg, vtog, node.name, 1, vtog.gm)
            if res is not None:
                res = _apply_decomp_gate(ptg, vtog, node, res, vtog.gm)
            if res is not None:
                vlayout, anchors, writers, targets = res
                ptg.multi_layouts[node.name] = vlayout
                ptg.multi_anchors[node.name] = anchors
                ptg.multi_writers[node.name] = writers
                ptg.multi_targets[node.name] = targets

    for node in vtog.gm.graph.nodes:
        if node.op == "call_function" and node.target == torch.ops.aten.convolution.default:
            res = realize_chain_multi(ptg, vtog, node.name, 1, vtog.gm)
            if res is not None:
                vlayout, anchors, writers, targets = res
                ptg.multi_layouts[node.name] = vlayout
                ptg.multi_anchors[node.name] = anchors
                ptg.multi_writers[node.name] = writers
                ptg.multi_targets[node.name] = targets

    for node in vtog.gm.graph.nodes:
        if node.op == "call_function" and node.target == torch.ops.aten.cat.default:
            res = realize_chain_cat(ptg, vtog, node.name, vtog.gm)
            if res is not None:
                vlayout, _anchor, producers, _sp = res
                ptg.cat_layouts[node.name] = vlayout
                ptg.cat_producers[node.name] = producers

    ptg.eliminable_dm_ops = {
        n
        for n in vtog.gm.graph.nodes
        if n.op == "call_function"
        and n.target in VTRULES
        and n.name in A
        and n.name not in vtog.physical
    }
    return ptg


def _get_node(gm: fx.GraphModule, name: str) -> Optional[fx.Node]:
    for n in gm.graph.nodes:
        if n.name == name:
            return n
    return None


def _is_physical_anchor(node: Optional[fx.Node], vtog: VTOG) -> bool:
    return node is not None and node.name in vtog.physical


def realize_chain_to_anchor(
    ptg: PointsToGraph, virtual_node: str, gm: fx.GraphModule
) -> Optional[Tuple[AffineMap, str]]:
    if virtual_node in ptg.anchors:
        anchor_node = _get_node(gm, virtual_node)
        if anchor_node is None:
            return None
        anchor_shape, anchor_strides = _shape_strides(anchor_node)
        if anchor_strides is None:
            return None
        return AffineMap(list(anchor_strides), 0), virtual_node

    chain: List[Tuple[str, str, EdgeMeta]] = []
    current = virtual_node
    visited = {current}
    while current not in ptg.anchors:
        out = ptg.selected_out(current)
        if len(out) != 1:
            return None
        target, _key, meta = out[0]
        chain.append((current, target, meta))
        if target in visited:
            return None
        visited.add(target)
        current = target

    anchor_node = _get_node(gm, current)
    if anchor_node is None:
        return None
    anchor_shape, anchor_strides = _shape_strides(anchor_node)
    if anchor_strides is None:
        return None

    am: Optional[AffineMap] = AffineMap(list(anchor_strides), 0)
    for (_src, _tgt, meta) in reversed(chain):
        am = meta.delta.apply(am)
        if am is None:
            return None
    return am, current


def realize_chain(
    ptg: PointsToGraph, virtual_node: str, gm: fx.GraphModule
) -> Optional[AffineMap]:
    result = realize_chain_to_anchor(ptg, virtual_node, gm)
    if result is None:
        return None
    return result[0]


def _fresh_segment_affine(shape, split_dim: int, width: int) -> AffineMap:
    ndim = len(shape)
    strides = [0] * ndim
    acc = 1
    for d in range(ndim - 1, -1, -1):
        if d == split_dim:
            strides[d] = acc
            acc *= width
        else:
            strides[d] = acc
            acc *= int(shape[d])
    return AffineMap(strides, 0)


def _segment_roots(
    vtog: VTOG, op_name: str, dim: int, n_total: int, gm: fx.GraphModule
) -> List[Tuple[str, int, int]]:
    roots: List[Tuple[str, int, int]] = []
    op_node = _get_node(gm, op_name)
    if op_node is None:
        return roots
    visited: Set[str] = set()
    queue: List[fx.Node] = list(op_node.users)
    while queue:
        u = queue.pop(0)
        if u.name in visited:
            continue
        visited.add(u.name)
        if u.name not in vtog.g:
            queue.extend(u.users)
            continue
        direct = [
            d["meta"]
            for _s, t, _k, d in vtog.g.out_edges(u.name, keys=True, data=True)
            if t == op_name
        ]
        meta_am = next(
            (m for m in direct
             if m.affine_map is not None and dim < len(m.affine_map.strides)),
            None,
        )
        if meta_am is None:
            queue.extend(u.users)
            continue
        am = meta_am.affine_map
        stride = int(am.strides[dim])
        if stride == 0:
            continue
        start = int(am.offset) // stride
        u_shape, _ = _shape_strides(u)
        if u_shape is None or dim >= len(u_shape):
            continue
        end = min(start + int(u_shape[dim]), n_total)
        roots.append((u.name, start, end))
    return roots


def _walk_to_side_effect_leaf(
    ptg: PointsToGraph, gm: fx.GraphModule, start_name: str
) -> Tuple[Optional[str], Optional[str]]:
    start = _get_node(gm, start_name)
    if start is None:
        return None, None
    visited: Set[str] = set()
    frontier: List[fx.Node] = [start]
    while frontier:
        n = frontier.pop(0)
        if n.name in visited:
            continue
        visited.add(n.name)
        for (dst_name, _key, meta) in ptg.selected_out(n.name):
            if meta.side_effect:
                return n.name, dst_name
        for u in n.users:
            frontier.append(u)
    return None, None


def realize_chain_multi(
    ptg: PointsToGraph, vtog: VTOG, node_name: str, n_dim: int, gm: fx.GraphModule
) -> Optional[Tuple[VirtualLayout, List[Optional[str]], List[Optional[str]], List[Optional[str]]]]:
    node = _get_node(gm, node_name)
    if node is None:
        return None
    shape, _ = _shape_strides(node)
    if shape is None or n_dim >= len(shape):
        return None
    n_total = int(shape[n_dim])

    roots = _segment_roots(vtog, node_name, n_dim, n_total, gm)
    if len(roots) <= 1:
        return None
    roots.sort(key=lambda r: r[1])

    segments: List[Segment] = []
    anchors: List[Optional[str]] = []
    writers: List[Optional[str]] = []
    targets: List[Optional[str]] = []
    split_points: List[int] = [0]
    cursor = 0

    def add_fresh(start: int, end: int, target: Optional[str]) -> None:
        segments.append(
            Segment(len(segments), _fresh_segment_affine(shape, n_dim, end - start))
        )
        anchors.append(None)
        writers.append(None)
        targets.append(target)
        split_points.append(end)

    for (root_name, start, end) in roots:
        if start < cursor:
            return None
        if start > cursor:
            add_fresh(cursor, start, None)
        sub = realize_chain_to_anchor(ptg, root_name, gm)
        anchor_node = _get_node(gm, sub[1]) if sub is not None else None
        if (
            sub is None
            or anchor_node is None
            or not _is_physical_anchor(anchor_node, vtog)
            or len(sub[0].strides) != len(shape)
        ):
            add_fresh(start, end, root_name)
        else:
            am, anchor_name = sub
            _leaf, writer = _walk_to_side_effect_leaf(ptg, gm, root_name)
            segments.append(Segment(len(segments), am))
            anchors.append(anchor_name)
            writers.append(writer)
            targets.append(root_name)
            split_points.append(end)
        cursor = end
    if cursor < n_total:
        add_fresh(cursor, n_total, None)

    if not any(a is not None for a in anchors):
        return None

    vlayout = VirtualLayout(
        dims_virtual=list(shape),
        segments=segments,
        split_dim=n_dim,
        split_points=split_points,
    )
    return vlayout, anchors, writers, targets


def realize_chain_cat(
    ptg: PointsToGraph, vtog: VTOG, cat_name: str, gm: fx.GraphModule
) -> Optional[Tuple[VirtualLayout, str, List[str], List[int]]]:
    cat = _get_node(gm, cat_name)
    if cat is None or not cat.args:
        return None
    inputs = cat.args[0]
    if not isinstance(inputs, (list, tuple)) or len(inputs) < 2:
        return None
    dim = int(cat.args[1]) if len(cat.args) > 1 else 0
    shape, _ = _shape_strides(cat)
    if shape is None:
        return None
    if dim < 0:
        dim += len(shape)
    if dim >= len(shape):
        return None

    segments: List[Segment] = []
    producers: List[str] = []
    split_points: List[int] = [0]
    cursor = 0
    for inp in inputs:
        if not isinstance(inp, fx.Node):
            return None
        in_shape, _ = _shape_strides(inp)
        if in_shape is None or dim >= len(in_shape):
            return None
        sub = realize_chain_to_anchor(ptg, inp.name, gm)
        if sub is None or sub[1] != cat_name:
            return None
        am, _anchor = sub
        if len(am.strides) != len(shape):
            return None
        segments.append(Segment(len(segments), am))
        producers.append(inp.name)
        cursor += int(in_shape[dim])
        split_points.append(cursor)
    if cursor != int(shape[dim]):
        return None

    vlayout = VirtualLayout(
        dims_virtual=list(shape),
        segments=segments,
        split_dim=dim,
        split_points=split_points,
    )
    return vlayout, cat_name, producers, split_points


def _downgrade_segment_to_fresh(
    vlayout: VirtualLayout,
    anchors: List[Optional[str]],
    writers: List[Optional[str]],
    i: int,
    shape: List[int],
    split_dim: int,
    split_points: List[int],
) -> None:
    anchors[i] = None
    writers[i] = None
    width = split_points[i + 1] - split_points[i]
    vlayout.segments[i] = Segment(
        vlayout.segments[i].ptr_idx,
        _fresh_segment_affine(shape, split_dim, width),
    )


def _apply_decomp_gate(
    ptg: PointsToGraph,
    vtog: VTOG,
    node: fx.Node,
    realized: Tuple[VirtualLayout, List[Optional[str]], List[Optional[str]], List[Optional[str]]],
    gm: fx.GraphModule,
) -> Optional[Tuple[VirtualLayout, List[Optional[str]], List[Optional[str]], List[Optional[str]]]]:
    vlayout, anchors, writers, targets = realized

    node_val = node.meta.get("val", None)
    itemsize = (
        node_val.dtype.itemsize
        if node_val is not None and hasattr(node_val, "dtype")
        else 4
    )
    shape = list(vlayout.dims_virtual)
    sd = vlayout.split_dim
    sp = vlayout.split_points
    cuda_ok = torch.cuda.is_available()

    for i, anchor in enumerate(anchors):
        if anchor is not None and _would_close_cycle(ptg.selected_edges, node.name, anchor):
            _downgrade_segment_to_fresh(vlayout, anchors, writers, i, shape, sd, sp)

    write_idxs = [i for i, a in enumerate(anchors) if a is not None]
    if not write_idxs:
        return None

    def _clear(i: int) -> bool:
        seg_shape = _segment_virtual_shape(shape, sd, sp[i], sp[i + 1])
        return (
            classify_profitability(vlayout.segments[i].affine, seg_shape) == "TYPE_I"
            and _materialization_cost(seg_shape, itemsize) >= _MIN_FUSE_BYTES
        )

    all_clear = all(_clear(i) for i in write_idxs)
    if all_clear:
        return vlayout, anchors, writers, targets

    if cuda_ok:
        try:
            keep = _profile_matmul_fusion(ptg, node, vlayout, anchors, gm)
        except Exception as e:
            logger.warning(
                "vtc decomp gate: profiling %s failed (%s) -> fusing", node.name, e
            )
            keep = True
    else:
        keep = all_clear

    if keep:
        return vlayout, anchors, writers, targets
    for i in list(write_idxs):
        _downgrade_segment_to_fresh(vlayout, anchors, writers, i, shape, sd, sp)
    return None


def _profile_matmul_fusion(
    ptg: PointsToGraph,
    node: fx.Node,
    vlayout: VirtualLayout,
    anchors: List[Optional[str]],
    gm: fx.GraphModule,
) -> bool:
    from torch._inductor.vtc.analysis import cost
    from torch._inductor.vtc.codegen.compiler import build_and_register_compute_op
    from torch._inductor.vtc.codegen.templates import VirtualMatMulTemplate
    from torch._inductor.vtc.passes.compute_fx import (
        _build_input_layout,
        _dummy_vt,
    )

    mm_val = node.meta.get("val", None)
    a_node = node.args[0] if len(node.args) > 0 else None
    b_node = node.args[1] if len(node.args) > 1 else None
    a_val = a_node.meta.get("val", None) if isinstance(a_node, fx.Node) else None
    b_val = b_node.meta.get("val", None) if isinstance(b_node, fx.Node) else None
    if mm_val is None or a_val is None or b_val is None:
        return True

    sd = vlayout.split_dim
    sp = vlayout.split_points
    fresh_idxs = [i for i, a in enumerate(anchors) if a is None]
    write_idxs = [i for i, a in enumerate(anchors) if a is not None]
    if len(fresh_idxs) != 1 or not write_idxs:
        return True
    fresh_idx = fresh_idxs[0]
    out_shape = list(mm_val.shape)
    out_shape[sd] = sp[fresh_idx + 1] - sp[fresh_idx]

    a_layout, _ = _build_input_layout(a_node, ptg, gm)
    b_layout, _ = _build_input_layout(b_node, ptg, gm)
    seg_kinds = ["write" if anchors[i] is not None else "fresh" for i in range(len(anchors))]
    op, _name, _n = build_and_register_compute_op(
        VirtualMatMulTemplate,
        _dummy_vt(a_layout, "a"), _dummy_vt(b_layout, "b"), _dummy_vt(vlayout, "c"),
        seg_kinds, out_shape, name_hint="gemm_v",
    )

    cache_nodes = [_get_node(gm, anchors[i]) for i in write_idxs]
    if any(c is None or c.meta.get("val", None) is None for c in cache_nodes):
        return True

    dtype = mm_val.dtype
    dev = "cuda"
    da = cost.make_randn(a_val.shape, dtype, dev)
    db = cost.make_randn(b_val.shape, dtype, dev)
    dcaches = [cost.make_randn(c.meta["val"].shape, dtype, dev) for c in cache_nodes]

    def fused() -> None:
        op(da, db, *dcaches)

    write_regions = [(sp[i], sp[i + 1] - sp[i]) for i in write_idxs]

    def baseline() -> None:
        out = torch.mm(da, db)
        for (lo, w), cache in zip(write_regions, dcaches):
            src = out.narrow(sd, lo, w).reshape(-1)
            flat = cache.view(-1)
            n = min(flat.numel(), src.numel())
            flat[:n].copy_(src[:n])

    sig = (
        "gemm_v",
        tuple(int(s) for s in a_val.shape),
        tuple(int(s) for s in b_val.shape),
        tuple(tuple(int(s) for s in c.meta["val"].shape) for c in cache_nodes),
        str(dtype),
    )
    t_fused, t_base, keep = cost.profile_decomposition(fused, baseline, sig=sig)
    logger.info(
        "vtc decomp gate: mm %s fused=%.4fms base=%.4fms -> %s",
        node.name, t_fused, t_base, "fuse" if keep else "plain",
    )
    return keep
