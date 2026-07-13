from __future__ import annotations

import logging
import operator
from typing import List, Optional, Tuple

import torch
import torch.fx as fx

from torch._inductor.vtc.layout import (
    AffineMap,
    Segment,
    VirtualLayout,
    VirtualTensor,
)
from torch._inductor.vtc.codegen.templates import (
    VirtualBatchedMatMulTemplate,
    VirtualConvTemplate,
    VirtualMatMulTemplate,
)
from torch._inductor.vtc.codegen.compiler import compile_kernel
from torch._inductor.vtc.passes.compute_lowering import (
    vtc_bmm_compute,
    vtc_conv_compute,
    vtc_mm_compute,
)
from torch._inductor.vtc.analysis.points_to import (
    PointsToGraph,
    realize_chain_to_anchor,
)

logger = logging.getLogger(__name__)

aten = torch.ops.aten


def _is_op(n, target) -> bool:
    return isinstance(n, fx.Node) and n.op == "call_function" and n.target == target


def _node_val(n):
    return n.meta.get("val", None) if isinstance(n, fx.Node) else None


def _get_node(gm: fx.GraphModule, name: str) -> Optional[fx.Node]:
    for n in gm.graph.nodes:
        if n.name == name:
            return n
    return None


def _dummy_vt(layout: VirtualLayout, suffix: str) -> VirtualTensor:
    nphys = max((seg.ptr_idx for seg in layout.segments), default=0) + 1
    return VirtualTensor([torch.empty(0) for _ in range(nphys)], layout, suffix)


def _build_input_layout(
    arg, ptg: PointsToGraph, gm: fx.GraphModule
) -> Tuple[VirtualLayout, object]:
    arg_val = _node_val(arg)
    if isinstance(arg, fx.Node) and arg_val is not None:
        result = realize_chain_to_anchor(ptg, arg.name, gm)
        if result is not None:
            am, anchor_name = result
            anchor = _get_node(gm, anchor_name)
            is_broadcast = (0 in am.strides) or bool(am.biases)
            if (
                anchor is not None
                and anchor.op == "placeholder"
                and anchor.name != arg.name
                and is_broadcast
                and len(am.strides) == arg_val.dim()
            ):
                layout = VirtualLayout(
                    dims_virtual=list(arg_val.shape), segments=[Segment(0, am)]
                )
                return layout, anchor
    strides = list(arg_val.stride()) if arg_val is not None else []
    layout = VirtualLayout(
        dims_virtual=list(arg_val.shape) if arg_val is not None else [],
        segments=[Segment(0, AffineMap(strides, 0))],
    )
    return layout, arg


def _detect_broadcast_operand(
    b_input: fx.Node,
    ptg: PointsToGraph,
    gm: fx.GraphModule,
) -> Optional[Tuple[fx.Node, AffineMap, fx.Node]]:
    n = b_input
    hops = 0
    # ad-hoc hop budget for the data-movement walk
    while isinstance(n, fx.Node) and hops < 8:
        result = realize_chain_to_anchor(ptg, n.name, gm)
        if result is not None:
            am, anchor_name = result
            anchor = _get_node(gm, anchor_name)
            anchor_val = _node_val(anchor) if anchor is not None else None
            is_broadcast = (0 in am.strides) or bool(am.biases)
            if (
                anchor is not None
                and anchor.op == "placeholder"
                and anchor_val is not None
                and is_broadcast
            ):
                return n, am, anchor
        if not (
            _is_op(n, aten.reshape.default)
            or _is_op(n, aten.view.default)
            or _is_op(n, aten.expand.default)
            or _is_op(n, aten.clone.default)
            or _is_op(n, aten.permute.default)
        ):
            return None
        n = n.args[0]
        hops += 1
    return None


def _contiguous_strides(shape) -> List[int]:
    strides = [1] * len(shape)
    acc = 1
    for d in range(len(shape) - 1, -1, -1):
        strides[d] = acc
        acc *= int(shape[d])
    return strides


def _walk_back_to_4d(n) -> Optional[fx.Node]:
    while isinstance(n, fx.Node):
        val = _node_val(n)
        if val is not None and val.dim() == 4:
            return n
        if not (
            _is_op(n, aten.reshape.default)
            or _is_op(n, aten.view.default)
            or _is_op(n, aten.expand.default)
            or _is_op(n, aten.clone.default)
        ):
            return None
        n = n.args[0]
    return None


def _find_post_op_4d_view(op_node: fx.Node) -> Optional[fx.Node]:
    for u in op_node.users:
        if (
            _is_op(u, aten.reshape.default) or _is_op(u, aten.view.default)
        ) and _node_val(u) is not None and _node_val(u).dim() == 4:
            return u
    return None


def _handle_mm(gm: fx.GraphModule, ptg: PointsToGraph, mm_node: fx.Node) -> bool:
    vlayout = ptg.multi_layouts.get(mm_node.name)
    if vlayout is None:
        return False
    anchors = ptg.multi_anchors.get(mm_node.name, [])
    writers = ptg.multi_writers.get(mm_node.name, [])
    targets = ptg.multi_targets.get(mm_node.name, [])

    write_idxs = [i for i, a in enumerate(anchors) if a is not None]
    fresh_idxs = [i for i, a in enumerate(anchors) if a is None]
    # Beneficial only: a plain fresh matmul -> leave it to inductor.
    if not write_idxs or len(fresh_idxs) != 1:
        return False
    fresh_idx = fresh_idxs[0]

    mm_val = _node_val(mm_node)
    if mm_val is None:
        return False
    M = int(mm_val.shape[0])
    split_dim = vlayout.split_dim
    sp = vlayout.split_points
    fresh_width = sp[fresh_idx + 1] - sp[fresh_idx]
    out_shape = list(mm_val.shape)
    out_shape[split_dim] = fresh_width

    for i in write_idxs:
        an = _get_node(gm, anchors[i])
        av = _node_val(an)
        if an is None or av is None or int(av.shape[0]) != M:
            return False

    a_layout, a_runtime = _build_input_layout(mm_node.args[0], ptg, gm)
    b_layout, b_runtime = _build_input_layout(mm_node.args[1], ptg, gm)
    va = _dummy_vt(a_layout, "a")
    vb = _dummy_vt(b_layout, "b")
    vc = _dummy_vt(vlayout, "c")

    seg_kinds = ["write" if anchors[i] is not None else "fresh" for i in range(len(anchors))]
    kernel = compile_kernel(VirtualMatMulTemplate, va, vb, vc, name_hint="gemm_v")
    Mk = int(a_layout.dims_virtual[0])
    Kk = int(a_layout.dims_virtual[1])
    Nk = int(vlayout.dims_virtual[1])

    write_anchor_nodes = [_get_node(gm, anchors[i]) for i in write_idxs]
    if any(n is None for n in write_anchor_nodes):
        return False

    graph = gm.graph
    with graph.inserting_after(mm_node):
        new = graph.call_function(
            vtc_mm_compute, args=(a_runtime, b_runtime, *write_anchor_nodes)
        )
        new.meta["val"] = mm_val.new_empty(tuple(out_shape))
        new.meta["vtc_compute"] = {
            "kernel": kernel,
            "va_layout": a_layout,
            "vb_layout": b_layout,
            "vc_layout": vlayout,
            "out_shape": tuple(int(s) for s in out_shape),
            "M": Mk, "N": Nk, "K": Kk,
            "seg_kinds": seg_kinds,
        }

    fresh_root = _get_node(gm, targets[fresh_idx]) if targets[fresh_idx] else None
    if fresh_root is None:
        return False
    fresh_root.replace_all_uses_with(new)

    for i in write_idxs:
        writer = _get_node(gm, writers[i]) if writers[i] else None
        anchor = _get_node(gm, anchors[i])
        if writer is None or anchor is None:
            continue
        writer.replace_all_uses_with(anchor)
        if writer.op == "call_function" and writer.target in (
            aten.index_put_.default,
            aten.index_put.default,
        ):
            graph.erase_node(writer)

    graph.eliminate_dead_code()
    logger.info(
        "vtc.virtual_op_driver: mm %s -> vtc_mm_compute (%d write segments)",
        mm_node.name, len(write_idxs),
    )
    return True


def _handle_bmm(gm: fx.GraphModule, ptg: PointsToGraph, bmm_node: fx.Node) -> bool:
    a_nd = _walk_back_to_4d(bmm_node.args[0])
    if a_nd is None:
        return False
    a_val = _node_val(a_nd)
    bmm_val = bmm_node.meta.get("val", None)
    if a_val is None or bmm_val is None or a_val.dim() < 3:
        return False

    detect = _detect_broadcast_operand(bmm_node.args[1], ptg, gm)
    if detect is None:
        return False
    b_nd, am_b, anchor = detect
    b_val = _node_val(b_nd)
    if b_val is None or _node_val(anchor) is None:
        return False

    ndim = a_val.dim()
    if b_val.dim() != ndim or len(am_b.strides) != ndim:
        return False
    bnd = ndim - 2
    batch_dims = [int(d) for d in a_val.shape[:bnd]]
    if [int(d) for d in b_val.shape[:bnd]] != batch_dims:
        return False

    M = int(a_val.shape[bnd])
    K = int(a_val.shape[bnd + 1])

    b_spatial = [int(d) for d in b_val.shape[bnd:]]
    if b_spatial[0] == K:
        kv_strides = list(am_b.strides)
        N_mm = b_spatial[1]
    elif b_spatial[1] == K:
        kv_strides = list(am_b.strides[:bnd]) + [am_b.strides[bnd + 1], am_b.strides[bnd]]
        N_mm = b_spatial[0]
    else:
        return False
    if N_mm != int(bmm_val.shape[-1]):
        return False

    va_layout = VirtualLayout(
        dims_virtual=list(a_val.shape),
        segments=[Segment(0, AffineMap(list(a_val.stride()), 0))],
    )
    vb_layout = VirtualLayout(
        dims_virtual=batch_dims + [K, N_mm],
        segments=[Segment(0, AffineMap(kv_strides, am_b.offset, am_b.biases))],
    )
    out_shape = tuple(batch_dims + [M, N_mm])
    vc_layout = VirtualLayout(
        dims_virtual=list(out_shape),
        segments=[Segment(0, AffineMap(_contiguous_strides(out_shape), 0))],
    )

    kernel = compile_kernel(
        VirtualBatchedMatMulTemplate,
        _dummy_vt(va_layout, "a"), _dummy_vt(vb_layout, "b"), _dummy_vt(vc_layout, "c"),
        name_hint="bmm_v",
    )
    batch_total = 1
    for d in batch_dims:
        batch_total *= int(d)

    graph = gm.graph
    with graph.inserting_after(bmm_node):
        new_node = graph.call_function(vtc_bmm_compute, args=(a_nd, anchor))
        new_node.meta["val"] = a_val.new_empty(out_shape)
        new_node.meta["vtc_compute"] = {
            "kernel": kernel,
            "va_layout": va_layout,
            "vb_layout": vb_layout,
            "vc_layout": vc_layout,
            "out_shape": tuple(int(s) for s in out_shape),
            "M": M, "N": N_mm, "K": K,
            "batch_total": batch_total,
        }

    post_view = _find_post_op_4d_view(bmm_node)
    if post_view is not None:
        post_view.replace_all_uses_with(new_node)
    else:
        with graph.inserting_after(new_node):
            flat = graph.call_function(
                aten.reshape.default,
                args=(new_node, list(bmm_val.shape)),
            )
        bmm_node.replace_all_uses_with(flat)

    logger.info(
        "vtc.virtual_op_driver: bmm %s -> vtc_bmm_compute (broadcast operand %s @ %s, ndim=%d)",
        bmm_node.name, b_nd.name, anchor.name, ndim,
    )
    return True


def _handle_conv(gm: fx.GraphModule, ptg: PointsToGraph, conv_node: fx.Node) -> bool:
    args = conv_node.args
    if len(args) < 9 or bool(args[6]) or int(args[8]) != 1:  # transposed / groups>1
        return False
    vlayout = ptg.multi_layouts.get(conv_node.name)
    if vlayout is None:
        return False
    anchors = ptg.multi_anchors.get(conv_node.name, [])
    writers = ptg.multi_writers.get(conv_node.name, [])
    targets = ptg.multi_targets.get(conv_node.name, [])
    write_idxs = [i for i, a in enumerate(anchors) if a is not None]
    fresh_idxs = [i for i, a in enumerate(anchors) if a is None]
    if not write_idxs or len(fresh_idxs) != 1:
        return False
    fresh_idx = fresh_idxs[0]

    conv_val = _node_val(conv_node)
    weight_val = _node_val(args[1])
    if conv_val is None or conv_val.dim() != 4 or weight_val is None:
        return False
    sp = vlayout.split_points
    out_shape = list(conv_val.shape)
    out_shape[1] = sp[fresh_idx + 1] - sp[fresh_idx]  # split_dim is OC (=1)

    x_layout, x_runtime = _build_input_layout(args[0], ptg, gm)
    w_layout, w_runtime = _build_input_layout(args[1], ptg, gm)
    if len(x_layout.segments) != 1:
        return False
    if any(b.dim != 0 for b in x_layout.segments[0].affine.biases):
        return False
    if any(s.affine.biases for s in w_layout.segments):
        return False

    bias_node = args[2] if len(args) > 2 else None
    operands: List[VirtualTensor] = []
    operand_nodes: List[fx.Node] = []
    op_layouts: List[VirtualLayout] = []
    epilogue: List[tuple] = []
    if bias_node is not None:
        oc = int(vlayout.dims_virtual[1])
        bias_layout = VirtualLayout([oc], [Segment(0, AffineMap([1], 0))])
        operands.append(_dummy_vt(bias_layout, "e"))
        operand_nodes.append(bias_node)
        op_layouts.append(bias_layout)
        epilogue.append(("add", 0))

    conv_kwargs = dict(
        stride=tuple(int(s) for s in args[3]),
        padding=tuple(int(s) for s in args[4]),
        dilation=tuple(int(s) for s in args[5]),
        groups=int(args[8]),
        kernel_hw=(int(weight_val.shape[2]), int(weight_val.shape[3])),
        epilogue=tuple(epilogue),
        allow_tf32=bool(torch.backends.cudnn.allow_tf32),
    )
    kernel = compile_kernel(
        VirtualConvTemplate, _dummy_vt(x_layout, "x"), _dummy_vt(w_layout, "w"),
        _dummy_vt(vlayout, "c"), name_hint="conv_v", template_kwargs=conv_kwargs,
        extra_operands=operands,
    )
    Nb, OH, OW = int(conv_val.shape[0]), int(conv_val.shape[2]), int(conv_val.shape[3])
    seg_kinds = ["write" if anchors[i] is not None else "fresh" for i in range(len(anchors))]
    write_anchor_nodes = [_get_node(gm, anchors[i]) for i in write_idxs]
    if any(n is None for n in write_anchor_nodes):
        return False

    graph = gm.graph
    with graph.inserting_after(conv_node):
        new = graph.call_function(
            vtc_conv_compute, args=(x_runtime, w_runtime, *operand_nodes, *write_anchor_nodes)
        )
        new.meta["val"] = conv_val.new_empty(tuple(out_shape))
        new.meta["vtc_compute"] = {
            "kernel": kernel,
            "vx_layout": x_layout, "vw_layout": w_layout, "vc_layout": vlayout,
            "out_shape": tuple(int(s) for s in out_shape),
            "M": Nb * OH * OW, "OC": int(vlayout.dims_virtual[1]),
            "seg_kinds": seg_kinds,
            "n_operands": len(operand_nodes), "op_layouts": op_layouts,
            "epilogue": tuple(epilogue),
        }

    fresh_root = _get_node(gm, targets[fresh_idx]) if targets[fresh_idx] else None
    if fresh_root is None:
        return False
    fresh_root.replace_all_uses_with(new)
    for i in write_idxs:
        writer = _get_node(gm, writers[i]) if writers[i] else None
        anchor = _get_node(gm, anchors[i])
        if writer is None or anchor is None:
            continue
        writer.replace_all_uses_with(anchor)
        if writer.op == "call_function" and writer.target in (
            aten.index_put_.default, aten.index_put.default,
        ):
            graph.erase_node(writer)
    graph.eliminate_dead_code()
    logger.info(
        "vtc.compute_fx: conv %s -> vtc_conv_compute (%d write segments)",
        conv_node.name, len(write_idxs),
    )
    return True


_TRACE_ACTS = {
    aten.relu.default: "relu",
    aten.tanh.default: "tanh",
    aten.gelu.default: "gelu",
}


def _silu_src(node: fx.Node) -> Optional[fx.Node]:
    if not _is_op(node, aten.mul.Tensor):
        return None
    a, b = node.args[0], node.args[1]
    if isinstance(b, fx.Node) and _is_op(b, aten.sigmoid.default) and b.args[0] is a:
        return a
    if isinstance(a, fx.Node) and _is_op(a, aten.sigmoid.default) and a.args[0] is b:
        return b
    return None


def _trace_cat_input(gm: fx.GraphModule, node: fx.Node):
    raw: List[tuple] = []
    intra = None
    cur = node
    for _ in range(64):
        if _is_op(cur, aten.convolution.default):
            oc = int(_node_val(cur).shape[1])
            lo, hi = intra if intra is not None else (0, oc)
            raw.reverse()
            eps: List[tuple] = []
            operands: List[fx.Node] = []
            for e in raw:
                if e[0] == "act":
                    eps.append(("act", e[1]))
                else:
                    eps.append((e[0], len(operands)))
                    operands.append(e[1])
            return cur, eps, operands, lo, hi
        if cur.op == "call_function" and cur.target is operator.getitem:
            split_node = cur.args[0]
            if not _is_op(split_node, aten.split.Tensor):
                return None
            if (int(split_node.args[2]) if len(split_node.args) > 2 else 0) != 1:
                return None
            base = int(cur.args[1]) * int(split_node.args[1])
            this = int(_node_val(cur).shape[1])
            intra = (base, base + this) if intra is None else (intra[0] + base, intra[0] + base + this)
            cur = split_node.args[0]
            continue
        src = _silu_src(cur)
        if src is not None:
            raw.append(("act", "silu"))
            cur = src
            continue
        if cur.op == "call_function" and cur.target in _TRACE_ACTS and isinstance(cur.args[0], fx.Node):
            raw.append(("act", _TRACE_ACTS[cur.target]))
            cur = cur.args[0]
            continue
        if cur.op == "call_function" and cur.target in (aten.add.Tensor, aten.mul.Tensor):
            a, b = cur.args[0], cur.args[1]
            if not (isinstance(a, fx.Node) and isinstance(b, fx.Node)):
                return None
            raw.append(("add" if cur.target is aten.add.Tensor else "mul", b))
            cur = a
            continue
        return None
    return None


def _handle_cat(gm: fx.GraphModule, ptg: PointsToGraph, cat_node: fx.Node) -> bool:
    name = cat_node.name
    cat_layout = ptg.cat_layouts.get(name)
    producers = ptg.cat_producers.get(name)
    if cat_layout is None or not producers:
        return False
    dim = cat_layout.split_dim
    cat_val = _node_val(cat_node)
    if dim != 1 or cat_val is None or cat_val.dim() != 4:
        return False
    out_shape = [int(s) for s in cat_val.shape]
    buf_strides = _contiguous_strides(out_shape)
    bdim_stride = buf_strides[dim]
    sps = cat_layout.split_points
    region_lo = {pname: sps[i] for i, pname in enumerate(producers)}

    traced = []
    for i, pname in enumerate(producers):
        pnode = _get_node(gm, pname)
        if pnode is None:
            return False
        info = _trace_cat_input(gm, pnode)
        if info is None:
            return False
        conv, eps, operands, ilo, ihi = info
        traced.append((conv, eps, operands, ilo, ihi, sps[i], sps[i + 1], i, pnode))

    by_conv: dict = {}
    order: List[str] = []
    for t in traced:
        cn = t[0].name
        if cn not in by_conv:
            by_conv[cn] = []
            order.append(cn)
        by_conv[cn].append(t)

    groups = []
    for cn in order:
        members = sorted(by_conv[cn], key=lambda t: t[3])
        conv = members[0][0]
        oc = int(_node_val(conv).shape[1])
        if len({m[5] - m[3] for m in members}) != 1:
            return False
        cur = 0
        for m in members:
            if m[3] != cur:
                return False
            cur = m[4]
        if cur != oc:
            return False
        if any(m[1] != members[0][1] for m in members):
            return False
        member_slots = [(mm[7], mm[8]) for mm in members]
        groups.append(
            (conv, members[0][1], members[0][2], members[0][5], members[-1][6], member_slots)
        )

    for (conv, eps, operands, clo, chi, _ms) in groups:
        cargs = conv.args
        if len(cargs) < 9 or bool(cargs[6]) or int(cargs[8]) != 1:
            return False
        for op in operands:
            if op.name not in region_lo:
                return False

    graph = gm.graph
    placeholders = [n for n in graph.nodes if n.op == "placeholder"]
    with graph.inserting_after(placeholders[-1] if placeholders else None):
        buf = graph.call_function(
            aten.empty_strided.default,
            args=(out_shape, buf_strides),
            kwargs={"dtype": cat_val.dtype, "device": cat_val.device},
        )
        buf.meta["val"] = cat_val.new_empty(out_shape)

    cur_buf = buf
    for (conv, eps, operands, clo, chi, member_slots) in groups:
        cval = _node_val(conv)
        N, oc = int(cval.shape[0]), int(cval.shape[1])
        OH, OW = int(cval.shape[2]), int(cval.shape[3])
        cargs = conv.args
        x_layout, x_runtime = _build_input_layout(cargs[0], ptg, gm)
        w_layout, w_runtime = _build_input_layout(cargs[1], ptg, gm)
        if len(x_layout.segments) != 1:
            return False

        op_vts: List[VirtualTensor] = []
        op_layouts: List[VirtualLayout] = []
        op_nodes: List[fx.Node] = []
        full_eps: List[tuple] = []
        bias_node = cargs[2] if len(cargs) > 2 else None
        if bias_node is not None:
            blay = VirtualLayout([oc], [Segment(0, AffineMap([1], 0))])
            op_vts.append(_dummy_vt(blay, "e"))
            op_layouts.append(blay)
            op_nodes.append(bias_node)
            full_eps.append(("add", 0))
        for step in eps:
            if step[0] == "act":
                full_eps.append(step)
                continue
            src = operands[step[1]]
            rlo = region_lo[src.name]
            rshape = [int(s) for s in _node_val(src).shape]
            rlay = VirtualLayout(rshape, [Segment(0, AffineMap(buf_strides, rlo * bdim_stride))])
            op_vts.append(_dummy_vt(rlay, "e"))
            op_layouts.append(rlay)
            op_nodes.append(cur_buf)
            full_eps.append((step[0], len(op_nodes) - 1))

        vc_layout = VirtualLayout(
            [N, oc, OH, OW], [Segment(0, AffineMap(buf_strides, clo * bdim_stride))]
        )
        conv_kwargs = dict(
            stride=tuple(int(s) for s in cargs[3]),
            padding=tuple(int(s) for s in cargs[4]),
            dilation=tuple(int(s) for s in cargs[5]),
            groups=int(cargs[8]),
            kernel_hw=(int(_node_val(cargs[1]).shape[2]), int(_node_val(cargs[1]).shape[3])),
            epilogue=tuple(full_eps),
            allow_tf32=bool(torch.backends.cudnn.allow_tf32),
        )
        kernel = compile_kernel(
            VirtualConvTemplate, _dummy_vt(x_layout, "x"), _dummy_vt(w_layout, "w"),
            _dummy_vt(vc_layout, "c"), name_hint="conv_v", template_kwargs=conv_kwargs,
            extra_operands=op_vts,
        )
        with graph.inserting_after(conv):
            m = graph.call_function(
                vtc_conv_compute, args=(x_runtime, w_runtime, *op_nodes, cur_buf)
            )
            m.meta["val"] = cat_val.new_empty(out_shape)
            m.meta["vtc_compute"] = {
                "kernel": kernel,
                "vx_layout": x_layout, "vw_layout": w_layout, "vc_layout": vc_layout,
                "out_shape": tuple(out_shape),
                "M": N * OH * OW, "OC": oc,
                "seg_kinds": ["write"],
                "n_operands": len(op_nodes), "op_layouts": op_layouts,
                "epilogue": tuple(full_eps),
            }
        for (slot_i, pnode) in member_slots:
            ext = [u for u in pnode.users if u is not cat_node]
            if not ext:
                continue
            with graph.inserting_after(m):
                view = graph.call_function(
                    aten.slice.Tensor, args=(m, dim, sps[slot_i], sps[slot_i + 1])
                )
                view.meta["val"] = _node_val(pnode)
            pnode.replace_all_uses_with(view)
        cur_buf = m

    cat_node.replace_all_uses_with(cur_buf)
    graph.eliminate_dead_code()
    logger.info("vtc.compute_fx: cat %s -> %d producer-store conv(s)", name, len(groups))
    return True


def virtual_op_driver(gm: fx.GraphModule) -> None:
    ptg = gm.meta.get("vtc_ptg")
    if ptg is None:
        return

    cat_rewrote = 0
    for node in list(gm.graph.nodes):
        if _is_op(node, aten.cat.default):
            if _handle_cat(gm, ptg, node):
                cat_rewrote += 1

    mm_rewrote = 0
    for node in list(gm.graph.nodes):
        if _is_op(node, aten.mm.default):
            if _handle_mm(gm, ptg, node):
                mm_rewrote += 1

    bmm_rewrote = 0
    for node in list(gm.graph.nodes):
        if _is_op(node, aten.bmm.default):
            if _handle_bmm(gm, ptg, node):
                bmm_rewrote += 1

    conv_rewrote = 0
    for node in list(gm.graph.nodes):
        if _is_op(node, aten.convolution.default):
            if _handle_conv(gm, ptg, node):
                conv_rewrote += 1

    if cat_rewrote or bmm_rewrote or conv_rewrote:
        gm.graph.eliminate_dead_code()

    if mm_rewrote or bmm_rewrote or conv_rewrote or cat_rewrote:
        logger.info(
            "vtc.compute_fx: rewrote %d cat + %d mm + %d bmm + %d conv",
            cat_rewrote, mm_rewrote, bmm_rewrote, conv_rewrote,
        )


def apply_vtc_rewrites(gm: fx.GraphModule) -> fx.GraphModule:
    ptg = gm.meta.get("vtc_ptg")
    if ptg is None:
        return gm
    nodes_before = len(list(gm.graph.nodes))
    virtual_op_driver(gm)
    nodes_after = len(list(gm.graph.nodes))
    logger.info(
        "vtc.compute_fx: %d -> %d nodes (virtual_op_driver)",
        nodes_before, nodes_after,
    )
    gm.graph.lint()
    gm.recompile()
    return gm
