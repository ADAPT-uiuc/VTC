from __future__ import annotations

import os
import importlib.util
import tempfile
from typing import Any, Callable, Dict, Iterable, List, Optional, Tuple

import torch
import torch.library
import triton

from torch._inductor.vtc.layout import VirtualLayout, VirtualTensor
from torch._inductor.vtc.codegen.templates import (
    VirtualBatchedMatMulTemplate,
    VirtualConvTemplate,
    VirtualMatMulTemplate,
)


_KERNEL_CACHE: Dict[Tuple, Any] = {}

_OP_CACHE: Dict[str, Any] = {}


def _layout_signature(layout: VirtualLayout) -> Tuple:
    seg_sigs = []
    for seg in layout.segments:
        stride_pat = tuple(0 if s == 0 else 1 for s in seg.affine.strides)
        # DivBias dim+divisor change the GENERATED code (divisor is baked in, the
        # bias term is emitted per bias), so they must be part of the kernel cache
        # key — otherwise two broadcast layouts differing only in DivBias collide.
        bias_pat = tuple((b.dim, b.divisor) for b in seg.affine.biases)
        seg_sigs.append((seg.ptr_idx, stride_pat, bias_pat))
    return (
        tuple(layout.dims_virtual),
        tuple(seg_sigs),
        layout.split_dim,
        tuple(layout.split_points),
    )


def _kernel_function_name(template_cls: type) -> str:
    if template_cls is VirtualBatchedMatMulTemplate:
        return "bmm_kernel"
    if template_cls is VirtualMatMulTemplate:
        return "matmul_kernel"
    if template_cls is VirtualConvTemplate:
        return "conv_kernel"
    raise ValueError(f"Unknown template class: {template_cls!r}")


def compile_kernel(
    template_cls: type,
    va: VirtualTensor,
    vb: VirtualTensor,
    vc: VirtualTensor,
    name_hint: str = "compute",
    template_kwargs: dict | None = None,
    extra_operands: Optional[List[VirtualTensor]] = None,
) -> Any:
    template_kwargs = template_kwargs or {}
    extra_operands = list(extra_operands or [])
    key = (
        template_cls.__name__,
        _layout_signature(va.layout),
        _layout_signature(vb.layout),
        _layout_signature(vc.layout),
        tuple(_layout_signature(op.layout) for op in extra_operands),
        tuple(sorted(template_kwargs.items())),
    )
    if key in _KERNEL_CACHE:
        return _KERNEL_CACHE[key]

    if extra_operands:
        template = template_cls(va, vb, vc, operands=tuple(extra_operands), **template_kwargs)
    else:
        template = template_cls(va, vb, vc, **template_kwargs)
    code = template.render()

    sig_hash = abs(hash(key)) % (10**12)
    fname = f"vtc_compiled_{name_hint}_{sig_hash}.py"
    gen_path = os.path.join(tempfile.gettempdir(), fname)
    with open(gen_path, "w") as f:
        f.write(code)

    mod_name = f"vtc_generated_{name_hint}_{sig_hash}"
    spec = importlib.util.spec_from_file_location(mod_name, gen_path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    kernel_fn = getattr(mod, _kernel_function_name(template_cls))
    _KERNEL_CACHE[key] = kernel_fn
    return kernel_fn


def register_dynamic_op(
    op_name: str,
    launcher_fn: Callable,
    fake_fn: Callable,
    mutates_args: Iterable[str],
):
    if op_name in _OP_CACHE:
        return _OP_CACHE[op_name]

    qualname = f"vtc::{op_name}"
    op = torch.library.custom_op(
        qualname, mutates_args=set(mutates_args)
    )(launcher_fn)
    op.register_fake(fake_fn)

    overload = getattr(torch.ops.vtc, op_name).default
    _OP_CACHE[op_name] = overload
    return overload


def signature_hash(*parts) -> int:
    return abs(hash(parts)) % (10**12)


def _full_layout_sig(layout: VirtualLayout) -> Tuple:
    seg = []
    for s in layout.segments:
        seg.append((
            s.ptr_idx,
            tuple(int(x) for x in s.affine.strides),
            int(s.affine.offset),
            tuple((b.dim, b.divisor, b.multiplier) for b in s.affine.biases),
        ))
    return (tuple(layout.dims_virtual), tuple(seg), layout.split_dim, tuple(layout.split_points))


def _make_typed_fn(impl: Callable, n_anchors: int, kind: str) -> Callable:
    anchor_params = "".join(f", anchor{i}: torch.Tensor" for i in range(n_anchors))
    anchor_list = ", ".join(f"anchor{i}" for i in range(n_anchors))
    body = (
        f"return _impl(a, b, [{anchor_list}])" if kind == "launch" else "return _impl(a)"
    )
    src = f"def _fn(a: torch.Tensor, b: torch.Tensor{anchor_params}) -> torch.Tensor:\n    {body}\n"
    ns: Dict[str, Any] = {"torch": torch, "_impl": impl}
    exec(src, ns)  # noqa: S102
    return ns["_fn"]


def build_and_register_compute_op(
    template_cls: type,
    va: VirtualTensor,
    vb: VirtualTensor,
    vc: VirtualTensor,
    seg_kinds: Iterable[str],
    out_shape,
    name_hint: str = "compute",
):
    seg_kinds = list(seg_kinds)
    n_anchors = sum(1 for k in seg_kinds if k == "write")
    out_shape_t = tuple(int(s) for s in out_shape)

    kernel = compile_kernel(template_cls, va, vb, vc, name_hint=name_hint)

    op_name = "{}_{}".format(
        name_hint,
        signature_hash(
            template_cls.__name__,
            _full_layout_sig(va.layout),
            _full_layout_sig(vb.layout),
            _full_layout_sig(vc.layout),
            out_shape_t,
            tuple(seg_kinds),
        ),
    )
    if op_name in _OP_CACHE:
        return _OP_CACHE[op_name], op_name, n_anchors

    va_layout = va.layout
    vb_layout = vb.layout
    vc_layout = vc.layout
    is_bmm = template_cls is VirtualBatchedMatMulTemplate

    def _impl(a: torch.Tensor, b: torch.Tensor, anchors):
        fresh = torch.empty(out_shape_t, dtype=a.dtype, device=a.device)
        c_phys = []
        ai = 0
        for k in seg_kinds:
            if k == "fresh":
                c_phys.append(fresh)
            else:
                c_phys.append(anchors[ai])
                ai += 1
        va_r = VirtualTensor([a], va_layout, "a")
        vb_r = VirtualTensor([b], vb_layout, "b")
        vc_r = VirtualTensor(c_phys, vc_layout, "c")
        if is_bmm:
            bnd = va_layout.ndim - 2
            batch_total = 1
            for i in range(bnd):
                batch_total *= int(va_layout.dims_virtual[i])
            M = int(va_layout.dims_virtual[bnd])
            K = int(va_layout.dims_virtual[bnd + 1])
            N = int(vb_layout.dims_virtual[bnd + 1])
            grid = lambda META: (
                triton.cdiv(M, META["BLOCK_M"]) * triton.cdiv(N, META["BLOCK_N"]),
                batch_total,
            )
        else:
            M = int(va_layout.dims_virtual[0])
            K = int(va_layout.dims_virtual[1])
            N = int(vc_layout.dims_virtual[1])
            grid = lambda META: (
                triton.cdiv(M, META["BLOCK_SIZE_M"]) * triton.cdiv(N, META["BLOCK_SIZE_N"]),
            )
        kernel[grid](
            *va_r.get_launch_args(),
            *vb_r.get_launch_args(),
            *vc_r.get_launch_args(),
            M, N, K,
        )
        return fresh

    def _fake_impl(a: torch.Tensor):
        return torch.empty(out_shape_t, dtype=a.dtype, device=a.device)

    launcher = _make_typed_fn(_impl, n_anchors, "launch")
    fake = _make_typed_fn(_fake_impl, n_anchors, "fake")

    op = register_dynamic_op(
        op_name, launcher, fake,
        mutates_args={f"anchor{i}" for i in range(n_anchors)},
    )
    return op, op_name, n_anchors


def _make_conv_typed_fn(impl: Callable, writes_anchor: bool, kind: str) -> Callable:
    anchor_p = ", out_anchor: torch.Tensor" if writes_anchor else ""
    if kind == "launch":
        anchor_a = "out_anchor" if writes_anchor else "None"
        body = f"return _impl(x, weight, bias, {anchor_a})"
    else:
        anchor_a = "out_anchor" if writes_anchor else "None"
        body = f"return _impl(x, weight, bias, {anchor_a})"
    src = (
        f"def _fn(x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor"
        f"{anchor_p}) -> torch.Tensor:\n    {body}\n"
    )
    ns: Dict[str, Any] = {"torch": torch, "_impl": impl}
    exec(src, ns)  # noqa: S102
    return ns["_fn"]


def build_and_register_conv_op(
    vx: VirtualTensor,
    vw: VirtualTensor,
    vc: VirtualTensor,
    *,
    conv_kwargs: dict,
    out_shape,
    writes_anchor: bool,
    name_hint: str = "conv_v",
):
    out_shape_t = tuple(int(s) for s in out_shape)
    has_bias = bool(conv_kwargs.get("bias_epilogue", False))
    kernel = compile_kernel(
        VirtualConvTemplate, vx, vw, vc, name_hint=name_hint, template_kwargs=conv_kwargs
    )

    op_name = "{}_{}".format(
        name_hint,
        signature_hash(
            VirtualConvTemplate.__name__,
            _full_layout_sig(vx.layout),
            _full_layout_sig(vw.layout),
            _full_layout_sig(vc.layout),
            out_shape_t,
            tuple(sorted(conv_kwargs.items())),
            writes_anchor,
        ),
    )
    if op_name in _OP_CACHE:
        return _OP_CACHE[op_name], op_name

    vx_layout, vw_layout, vc_layout = vx.layout, vw.layout, vc.layout
    N = int(vc_layout.dims_virtual[0])
    OC = int(vc_layout.dims_virtual[1])
    OH = int(vc_layout.dims_virtual[2])
    OW = int(vc_layout.dims_virtual[3])
    M = N * OH * OW

    def _impl(x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor, out_anchor):
        if writes_anchor:
            c_phys = out_anchor
        else:
            c_phys = torch.empty(out_shape_t, dtype=x.dtype, device=x.device)
        vxr = VirtualTensor([x], vx_layout, "x")
        vwr = VirtualTensor([weight], vw_layout, "w")
        vcr = VirtualTensor([c_phys], vc_layout, "c")
        grid = lambda META: (  # noqa: E731
            triton.cdiv(M, META["BLOCK_M"]),
            triton.cdiv(OC, META["BLOCK_N"]),
        )
        args = [*vxr.get_launch_args(), *vwr.get_launch_args(), *vcr.get_launch_args()]
        if has_bias:
            args.append(bias)
        kernel[grid](*args)
        if writes_anchor:
            return torch.empty(out_shape_t, dtype=x.dtype, device=x.device)
        return c_phys

    def _fake_impl(x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor, out_anchor):
        return torch.empty(out_shape_t, dtype=x.dtype, device=x.device)

    launcher = _make_conv_typed_fn(_impl, writes_anchor, "launch")
    fake = _make_conv_typed_fn(_fake_impl, writes_anchor, "fake")

    op = register_dynamic_op(
        op_name, launcher, fake,
        mutates_args={"out_anchor"} if writes_anchor else set(),
    )
    return op, op_name
