from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

BS = 16
L = 1
H = 4096
N = 4096
START = N - 1
HEAD_DIM = 128
N_HEADS = 32
N_KV_HEADS = 8
N_REP = N_HEADS // N_KV_HEADS
H_KV = N_KV_HEADS * HEAD_DIM
N_TOTAL = H + H_KV + H_KV
FFN_HIDDEN = 14336


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-5):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim, dtype=torch.bfloat16))

    def forward(self, x):
        h = x.float()
        h = h * torch.rsqrt(h.pow(2).mean(-1, keepdim=True) + self.eps)
        return h.to(torch.bfloat16) * self.weight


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


class Llama3Layer(nn.Module):

    def __init__(self, seed: int = 0):
        super().__init__()
        torch.manual_seed(seed)
        self.attention_norm = RMSNorm(H)
        self.ffn_norm = RMSNorm(H)
        self.proj = nn.Parameter(torch.randn(H, N_TOTAL, dtype=torch.bfloat16))
        self.register_buffer(
            "k_cache", torch.randn(BS, N, H_KV, dtype=torch.bfloat16)
        )
        self.register_buffer(
            "v_cache", torch.randn(BS, N, H_KV, dtype=torch.bfloat16)
        )
        self.wo = nn.Linear(H, H, bias=False, dtype=torch.bfloat16)
        self.w1 = nn.Linear(H, FFN_HIDDEN, bias=False, dtype=torch.bfloat16)
        self.w2 = nn.Linear(FFN_HIDDEN, H, bias=False, dtype=torch.bfloat16)
        self.w3 = nn.Linear(H, FFN_HIDDEN, bias=False, dtype=torch.bfloat16)
        for p in self.parameters():
            p.requires_grad_(False)

    def attention(self, x: torch.Tensor) -> torch.Tensor:
        bsz, seqlen, _ = x.shape
        x_flat = x.view(-1, H)
        out = x_flat @ self.proj
        q = out[:, :H].view(bsz, seqlen, N_HEADS, HEAD_DIM)
        k_new = out[:, H : H + H_KV].view(bsz, seqlen, N_KV_HEADS, HEAD_DIM)
        v_new = out[:, H + H_KV :].view(bsz, seqlen, N_KV_HEADS, HEAD_DIM)

        k_cache_4d = self.k_cache.view(BS, N, N_KV_HEADS, HEAD_DIM)
        v_cache_4d = self.v_cache.view(BS, N, N_KV_HEADS, HEAD_DIM)
        k_cache_4d[:bsz, START : START + seqlen] = k_new
        v_cache_4d[:bsz, START : START + seqlen] = v_new

        keys = repeat_kv(k_cache_4d[:bsz, : START + seqlen], N_REP)
        values = repeat_kv(v_cache_4d[:bsz, : START + seqlen], N_REP)

        q_t = q.transpose(1, 2)
        k_t = keys.transpose(1, 2)
        v_t = values.transpose(1, 2)
        out = F.scaled_dot_product_attention(q_t, k_t, v_t)
        out = out.transpose(1, 2).contiguous().view(bsz, seqlen, -1)
        return self.wo(out)

    def feed_forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.w2(F.silu(self.w1(x)) * self.w3(x))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = x + self.attention(self.attention_norm(x))
        return h + self.feed_forward(self.ffn_norm(h))
