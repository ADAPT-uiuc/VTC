"""Rewrite attention to match the flash-attention API."""
from __future__ import annotations

import logging
from typing import Optional

import torch
import torch.fx as fx

logger = logging.getLogger(__name__)
aten = torch.ops.aten


def _is_op(n, target) -> bool:
    return n.op == "call_function" and n.target == target


def _trace_to_pre_expand(perm_node: fx.Node) -> Optional[fx.Node]:
    if not _is_op(perm_node, aten.permute.default):
        return None
    n = perm_node.args[0]
    if not isinstance(n, fx.Node) or not (
        _is_op(n, aten.reshape.default) or _is_op(n, aten.view.default)
    ):
        return None
    n = n.args[0]
    if not isinstance(n, fx.Node) or not _is_op(n, aten.clone.default):
        return None
    n = n.args[0]
    if not isinstance(n, fx.Node) or not _is_op(n, aten.expand.default):
        return None
    n = n.args[0]
    if not isinstance(n, fx.Node) or not _is_op(n, aten.unsqueeze.default):
        return None
    base = n.args[0]
    if not isinstance(base, fx.Node):
        return None
    return base


def _trace_q_pre_permute(perm_node: fx.Node) -> Optional[fx.Node]:
    if not _is_op(perm_node, aten.permute.default):
        return None
    base = perm_node.args[0]
    if not isinstance(base, fx.Node):
        return None
    return base


def gqa_expand_absorption(gm: fx.GraphModule) -> None:
    graph = gm.graph
    sdpa_nodes = [
        n
        for n in graph.nodes
        if _is_op(n, aten._scaled_dot_product_flash_attention.default)
    ]
    for sdpa in sdpa_nodes:
        q_pre = _trace_q_pre_permute(sdpa.args[0])
        k_pre = _trace_to_pre_expand(sdpa.args[1])
        v_pre = _trace_to_pre_expand(sdpa.args[2])
        if q_pre is None or k_pre is None or v_pre is None:
            logger.info("vtc.gqa_expand_absorption: pattern not matched at %s", sdpa.name)
            continue

        scale = sdpa.kwargs.get("scale", None)
        q_val = q_pre.meta.get("val", None)
        k_val = k_pre.meta.get("val", None)
        if q_val is None or k_val is None:
            continue
        s_q = int(q_val.shape[1])
        s_k = int(k_val.shape[1])

        with graph.inserting_before(sdpa):
            fa = graph.call_function(
                aten._flash_attention_forward.default,
                args=(
                    q_pre,
                    k_pre,
                    v_pre,
                    None,
                    None,
                    s_q,
                    s_k,
                    0.0,
                    False,
                    False,
                ),
                kwargs={"scale": scale} if scale is not None else {},
            )
        getitem_0 = None
        for u in sdpa.users:
            if u.op == "call_function" and u.target == __import__("operator").getitem and u.args == (sdpa, 0):
                getitem_0 = u
                break
        if getitem_0 is None:
            continue

        permute_back = None
        for u in getitem_0.users:
            if _is_op(u, aten.permute.default) and list(u.args[1]) == [0, 2, 1, 3]:
                permute_back = u
                break

        with graph.inserting_after(fa):
            fa_0 = graph.call_function(__import__("operator").getitem, args=(fa, 0))

        if permute_back is not None:
            permute_back.replace_all_uses_with(fa_0)
        else:
            with graph.inserting_after(fa_0):
                fa_0_perm = graph.call_function(
                    aten.permute.default, args=(fa_0, [0, 2, 1, 3])
                )
            getitem_0.replace_all_uses_with(fa_0_perm)


        logger.info("vtc.gqa_expand_absorption: rewrote SDPA->flash_attention_forward at %s", sdpa.name)

    graph.eliminate_dead_code()
