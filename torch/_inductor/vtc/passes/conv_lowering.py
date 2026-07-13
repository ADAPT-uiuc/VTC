from __future__ import annotations

import torch

from torch._inductor import config, ir
from torch._inductor.virtualized import V

aten = torch.ops.aten

_LAYOUT_DTYPES = [torch.float16, torch.bfloat16, torch.float32]


def _build_vtc_conv(
    x, weight, bias, stride, padding, dilation, transposed, output_padding, groups
):
    from torch._inductor.kernel.conv import (
        conv2d_template,
        conv_configs,
        conv_layout,
    )
    from torch._inductor.lowering import lowerings as L
    from torch._inductor.select_algorithm import autotune_select_algorithm
    from torch._inductor.utils import (
        _use_template_for_cuda,
        is_ones,
        is_zeros,
        pad_listlike,
        sympy_product,
    )

    if transposed:
        return None
    if not isinstance(groups, int):
        groups = V.graph.sizevars.evaluate_static_shape(groups)
    if not isinstance(groups, int):
        return None

    stride = tuple(V.graph.sizevars.evaluate_static_shapes(tuple(stride)))
    padding = tuple(V.graph.sizevars.evaluate_static_shapes(tuple(padding)))
    dilation = tuple(dilation)
    output_padding = tuple(output_padding)

    if len(x.get_size()) != len(weight.get_size()):
        return None

    out_chan, in_chan, *kernel_shape = V.graph.sizevars.evaluate_static_shapes(
        weight.get_size()
    )
    ndim = len(kernel_shape)
    if ndim != 2:
        return None

    stride = pad_listlike(stride, ndim)
    padding = pad_listlike(padding, ndim)
    dilation = pad_listlike(dilation, ndim)
    output_padding = pad_listlike(output_padding, ndim)

    kwargs = {
        "stride": stride,
        "padding": padding,
        "dilation": dilation,
        "transposed": transposed,
        "output_padding": output_padding,
        "groups": groups,
    }

    if bias is not None and ir.get_device_type(x) != "cpu":
        result = _vtc_convolution(
            x, weight, None, stride, padding, dilation, transposed,
            output_padding, groups,
        )
        return L[aten.add](
            result, L[aten.view](bias, [result.get_size()[1]] + ndim * [1])
        )

    x.realize()
    weight.realize()

    if V.graph.layout_opt and ndim == 2:
        V.graph.num_channels_last_conv += 1
        x = ir.ExternKernel.require_channels_last(x)
        weight = ir.ExternKernel.require_channels_last(weight)
        layout = conv_layout(x, weight, None, **kwargs)
    else:
        layout = conv_layout(x, weight, None, **kwargs)
        req_stride_order = ir.get_stride_order(
            V.graph.sizevars.size_hints(layout.stride)
        )
        x = ir.ExternKernel.require_stride_order(x, req_stride_order)
        weight = ir.ExternKernel.require_stride_order(weight, req_stride_order)

    args = [x, weight]

    if not (
        _use_template_for_cuda(layout, _LAYOUT_DTYPES)
        and is_ones(dilation)
        and not transposed
        and is_zeros(output_padding)
        and V.graph.sizevars.statically_known_equals(in_chan, x.get_size()[1])
    ):
        return None

    choices = []
    for cfg in conv_configs(
        sympy_product([x.get_size()[0], *x.get_size()[2:]]),
        out_chan,
        in_chan,
        device_type=ir.get_device_type(x),
    ):
        conv2d_template.maybe_append_choice(
            choices,
            input_nodes=(x, weight),
            layout=layout,
            KERNEL_H=kernel_shape[0],
            KERNEL_W=kernel_shape[1],
            STRIDE_H=stride[0],
            STRIDE_W=stride[1],
            PADDING_H=padding[0],
            PADDING_W=padding[1],
            GROUPS=groups,
            UNROLL=is_ones(kernel_shape),
            ALLOW_TF32=torch.backends.cudnn.allow_tf32,
            num_stages=cfg.num_stages,
            num_warps=cfg.num_warps,
            **cfg.kwargs,
        )
    if not choices:
        return None
    return autotune_select_algorithm("convolution", choices, args, layout)


_ORIG_CONV_LOWERING = None


def _vtc_convolution(
    x, weight, bias, stride, padding, dilation, transposed, output_padding, groups
):
    try:
        if config.enable_vtc:
            built = _build_vtc_conv(
                x, weight, bias, stride, padding, dilation, transposed,
                output_padding, groups,
            )
            if built is not None:
                return built
    except Exception:
        pass
    return _ORIG_CONV_LOWERING(
        x, weight, bias, stride, padding, dilation, transposed,
        output_padding, groups,
    )


def install_vtc_conv_lowering() -> None:
    global _ORIG_CONV_LOWERING
    from torch._inductor import lowering as _lowering

    keys = [aten.convolution.default, aten.convolution]
    cur = None
    for k in keys:
        if k in _lowering.lowerings:
            cur = _lowering.lowerings[k]
            break
    if cur is None or cur is _vtc_convolution:
        return
    _ORIG_CONV_LOWERING = cur
    for k in keys:
        if k in _lowering.lowerings and _lowering.lowerings[k] is cur:
            _lowering.lowerings[k] = _vtc_convolution
