from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

BS = 16
L = 1
H = 3584
N = 4096
START = N - 1
HEAD_DIM = 256
N_HEADS = 16
N_KV_HEADS = 8
N_REP = N_HEADS // N_KV_HEADS
H_Q = N_HEADS * HEAD_DIM
H_KV = N_KV_HEADS * HEAD_DIM
N_TOTAL = H_Q + 2 * H_KV


class GemmaRMSNorm(nn.Module):

    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.randn(dim, dtype=torch.bfloat16) * 0.1)

    def forward(self, x):
        h = x.float()
        h = h * torch.rsqrt(h.pow(2).mean(-1, keepdim=True) + self.eps)
        return h.to(torch.bfloat16) * (1 + self.weight)


def repeat_kv(x: torch.Tensor, n_rep: int) -> torch.Tensor:
    bs, slen, n_kv_heads, head_dim = x.shape
    if n_rep == 1:
        return x
    return (
        x[:, :, :, None, :]
        .expand(bs, slen, n_kv_heads, n_rep, head_dim)
        .reshape(bs, slen, n_kv_heads * n_rep, head_dim)
        .contiguous()
    )


class GemmaLayer(nn.Module):

    def __init__(self, seed: int = 0):
        super().__init__()
        torch.manual_seed(seed)
        self.input_layernorm = GemmaRMSNorm(H)
        self.proj = nn.Parameter(torch.randn(H, N_TOTAL, dtype=torch.bfloat16))
        self.register_buffer(
            "k_cache", torch.randn(BS, N, N_KV_HEADS, HEAD_DIM, dtype=torch.bfloat16)
        )
        self.register_buffer(
            "v_cache", torch.randn(BS, N, N_KV_HEADS, HEAD_DIM, dtype=torch.bfloat16)
        )
        self.o_proj = nn.Linear(H_Q, H, bias=False, dtype=torch.bfloat16)
        for p in self.parameters():
            p.requires_grad_(False)

    def attention(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        bsz, seqlen, _ = x.shape
        x_flat = x.view(-1, H)
        qkv = x_flat @ self.proj

        xq, xk, xv = qkv.split([H_Q, H_KV, H_KV], dim=-1)
        xq = xq.view(bsz, seqlen, N_HEADS, HEAD_DIM)
        xk = xk.view(bsz, seqlen, N_KV_HEADS, HEAD_DIM)
        xv = xv.view(bsz, seqlen, N_KV_HEADS, HEAD_DIM)

        kv_write_indices = torch.tensor([START], device=x.device)
        self.k_cache.index_copy_(1, kv_write_indices, xk)
        self.v_cache.index_copy_(1, kv_write_indices, xv)

        key = repeat_kv(self.k_cache, N_REP)
        value = repeat_kv(self.v_cache, N_REP)

        q = xq.transpose(1, 2)
        k = key.transpose(1, 2)
        v = value.transpose(1, 2)

        scaling = HEAD_DIM ** -0.5
        scores = torch.matmul(q, k.transpose(2, 3)) * scaling
        scores = scores + mask
        scores = F.softmax(scores.float(), dim=-1).type_as(q)
        output = torch.matmul(scores, v)

        output = output.transpose(1, 2).contiguous().view(bsz, seqlen, -1)
        return self.o_proj(output)

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        residual = x
        h = self.input_layernorm(x)
        h = self.attention(h, mask)
        return residual + h
