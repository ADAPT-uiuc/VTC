from __future__ import annotations

import torch

from torch._inductor.virtualized import V

aten = torch.ops.aten


def vtc_mm_compute(*args):
    raise RuntimeError("vtc_mm_compute is a lowering-only marker")


def vtc_bmm_compute(*args):
    raise RuntimeError("vtc_bmm_compute is a lowering-only marker")


def vtc_conv_compute(*args):
    raise RuntimeError("vtc_conv_compute is a lowering-only marker")


def _arg_values(layout, tbs_per_seg):
    vals = []
    for seg in layout.segments:
        vals.append(tbs_per_seg[seg.ptr_idx])
    for seg in layout.segments:
        vals.append(int(seg.affine.offset))
        vals.extend(int(s) for s in seg.affine.strides)
    if len(layout.segments) > 1:
        for sp in layout.split_points[1:-1]:
            vals.append(int(sp))
    for seg in layout.segments:
        for b in seg.affine.biases:
            vals.append(int(b.multiplier))
    return vals


def _contig_strides(shape):
    strides = [1] * len(shape)
    acc = 1
    for d in range(len(shape) - 1, -1, -1):
        strides[d] = acc
        acc *= int(shape[d])
    return strides


def _alloc_fresh(shape, dtype, device):
    from torch._inductor.lowering import lowerings as L

    return L[aten.empty_strided.default](
        [int(s) for s in shape],
        _contig_strides(shape),
        dtype=dtype,
        device=device,
    )


def _build_udtk(
    kernel, va_layout, vb_layout, vc_layout, a_tbs, b_tbs, c_tbs, M, N, K,
    *, is_bmm, batch_total,
):
    from torch._higher_order_ops.triton_kernel_wrap import kernel_side_table
    from torch._inductor import ir
    from torch._inductor.utils import ceildiv

    values = (
        _arg_values(va_layout, a_tbs)
        + _arg_values(vb_layout, b_tbs)
        + _arg_values(vc_layout, c_tbs)
        + [int(M), int(N), int(K)]
    )

    fn = getattr(kernel, "fn", kernel)
    constexprs = set(fn.constexprs)
    nonconst_names = [n for i, n in enumerate(fn.arg_names) if i not in constexprs]
    assert len(nonconst_names) == len(values)
    kernel_args = dict(zip(nonconst_names, values))

    configs = list(getattr(kernel, "configs", []))
    grids = []
    for cfg in configs:
        kw = cfg.kwargs
        if is_bmm:
            spatial = ceildiv(int(M), kw["BLOCK_M"]) * ceildiv(int(N), kw["BLOCK_N"])
            grids.append((spatial, int(batch_total), 1))
        else:
            spatial = ceildiv(int(M), kw["BLOCK_SIZE_M"]) * ceildiv(int(N), kw["BLOCK_SIZE_N"])
            grids.append((spatial, 1, 1))
    if not grids:
        grids = [(1, int(batch_total), 1) if is_bmm else (1, 1, 1)]

    kidx = kernel_side_table.add_kernel(kernel)
    ir.UserDefinedTritonKernel(
        kernel_idx=kidx,
        grid=grids,
        tma_descriptor_metadata={},
        kernel_args=kernel_args,
    )


def _build_udtk_conv(
    kernel, vx_layout, vw_layout, vc_layout, x_tbs, w_tbs, c_tbs, op_layouts, op_tbs, M, OC,
):
    from torch._higher_order_ops.triton_kernel_wrap import kernel_side_table
    from torch._inductor import ir
    from torch._inductor.utils import ceildiv

    def _inp(layout, tb):
        seg = layout.segments[0]
        if len(layout.segments) == 1 and not seg.affine.biases and 0 not in seg.affine.strides:
            tb = ir.ExternKernel.require_channels_last(tb)
            n, c, h, w = [int(s) for s in tb.get_size()]
            return [tb, 0, c * h * w, 1, c * w, c]
        return _arg_values(layout, [tb])

    values = (
        _inp(vx_layout, x_tbs[0])
        + _inp(vw_layout, w_tbs[0])
        + _arg_values(vc_layout, c_tbs)
    )
    for olay, otb in zip(op_layouts, op_tbs):
        values += _arg_values(olay, [otb])

    fn = getattr(kernel, "fn", kernel)
    constexprs = set(fn.constexprs)
    nonconst_names = [n for i, n in enumerate(fn.arg_names) if i not in constexprs]
    assert len(nonconst_names) == len(values)
    kernel_args = dict(zip(nonconst_names, values))

    grids = []
    for cfg in list(getattr(kernel, "configs", [])):
        kw = cfg.kwargs
        grids.append((ceildiv(int(M), kw["BLOCK_M"]), ceildiv(int(OC), kw["BLOCK_N"]), 1))
    if not grids:
        grids = [(1, 1, 1)]

    kidx = kernel_side_table.add_kernel(kernel)
    ir.UserDefinedTritonKernel(
        kernel_idx=kidx,
        grid=grids,
        tma_descriptor_metadata={},
        kernel_args=kernel_args,
    )


def _lower_vtc_bmm(*args):
    info = V.current_node.meta["vtc_compute"]
    a_tb, anchor_tb = args[0], args[1]
    fresh = _alloc_fresh(info["out_shape"], a_tb.get_dtype(), a_tb.get_device())
    _build_udtk(
        info["kernel"], info["va_layout"], info["vb_layout"], info["vc_layout"],
        [a_tb], [anchor_tb], [fresh], info["M"], info["N"], info["K"],
        is_bmm=True, batch_total=info["batch_total"],
    )
    return fresh


def _lower_vtc_mm(*args):
    info = V.current_node.meta["vtc_compute"]
    a_tb, b_tb = args[0], args[1]
    anchor_tbs = list(args[2:])
    fresh = _alloc_fresh(info["out_shape"], a_tb.get_dtype(), a_tb.get_device())
    c_tbs = []
    ai = 0
    for k in info["seg_kinds"]:
        if k == "fresh":
            c_tbs.append(fresh)
        else:
            c_tbs.append(anchor_tbs[ai])
            ai += 1
    _build_udtk(
        info["kernel"], info["va_layout"], info["vb_layout"], info["vc_layout"],
        [a_tb], [b_tb], c_tbs, info["M"], info["N"], info["K"],
        is_bmm=False, batch_total=1,
    )
    return fresh


def _lower_vtc_conv(*args):
    info = V.current_node.meta["vtc_compute"]
    n_ops = info["n_operands"]
    x_tb, w_tb = args[0], args[1]
    op_tbs = list(args[2:2 + n_ops])
    anchor_tbs = list(args[2 + n_ops:])
    has_fresh = "fresh" in info["seg_kinds"]
    fresh = (
        _alloc_fresh(info["out_shape"], x_tb.get_dtype(), x_tb.get_device())
        if has_fresh else None
    )
    c_tbs = []
    ai = 0
    for k in info["seg_kinds"]:
        if k == "fresh":
            c_tbs.append(fresh)
        else:
            c_tbs.append(anchor_tbs[ai])
            ai += 1
    _build_udtk_conv(
        info["kernel"], info["vx_layout"], info["vw_layout"], info["vc_layout"],
        [x_tb], [w_tb], c_tbs, info["op_layouts"], op_tbs, info["M"], info["OC"],
    )
    return fresh if has_fresh else anchor_tbs[0]


_INSTALLED = False


def install_vtc_compute_lowerings() -> None:
    global _INSTALLED
    if _INSTALLED:
        return
    from torch._inductor.lowering import lowerings as _lowerings

    _lowerings[vtc_mm_compute] = _lower_vtc_mm
    _lowerings[vtc_bmm_compute] = _lower_vtc_bmm
    _lowerings[vtc_conv_compute] = _lower_vtc_conv
    _INSTALLED = True
