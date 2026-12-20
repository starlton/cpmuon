"""Reference pre-LN GPT with CompleteP built in (the model used for every experiment in the paper).

Numerically identical to the research code in ``legacy/cpmuon_v7/model.py``: same layers, same initialization order.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..scaling import Scaling


@dataclass
class GPTConfig:
    vocab_size: int
    block_size: int = 128
    head_dim: int = 64
    bias: bool = True
    init_std: float = 0.02
    input_alpha: float = 1.0
    output_alpha: float = 1.0


class LayerNorm(nn.Module):
    def __init__(self, nd: int, bias: bool):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(nd))
        self.bias = nn.Parameter(torch.zeros(nd)) if bias else None

    def forward(self, x):
        return F.layer_norm(x, self.weight.shape, self.weight, self.bias, 1e-5)


class CausalSelfAttention(nn.Module):
    def __init__(self, cfg: GPTConfig, sc: Scaling):
        super().__init__()
        n_embd = sc.width
        self.n_head = max(1, n_embd // cfg.head_dim)
        self.c_attn = nn.Linear(n_embd, 3 * n_embd, bias=cfg.bias)
        self.c_proj = nn.Linear(n_embd, n_embd, bias=cfg.bias)
        self.scale = sc.attention_scale(n_embd // self.n_head)
        self.use_sdpa = True   # off for forward-mode autodiff

    def forward(self, x):
        B, T, C = x.shape
        q, k, v = self.c_attn(x).split(C, dim=2)
        q, k, v = [t.view(B, T, self.n_head, C // self.n_head).transpose(1, 2) for t in (q, k, v)]
        if self.use_sdpa:
            y = F.scaled_dot_product_attention(q, k, v, is_causal=True, scale=self.scale)
        else:
            att = (q @ k.transpose(-2, -1)) * self.scale
            mask = torch.ones(T, T, dtype=torch.bool, device=x.device).tril()
            y = att.masked_fill(~mask, float("-inf")).softmax(-1) @ v
        return self.c_proj(y.transpose(1, 2).contiguous().view(B, T, C))


class MLP(nn.Module):
    def __init__(self, cfg: GPTConfig, sc: Scaling):
        super().__init__()
        self.c_fc = nn.Linear(sc.width, 4 * sc.width, bias=cfg.bias)
        self.c_proj = nn.Linear(4 * sc.width, sc.width, bias=cfg.bias)

    def forward(self, x):
        return self.c_proj(F.gelu(self.c_fc(x)))


class Block(nn.Module):
    def __init__(self, cfg: GPTConfig, sc: Scaling):
        super().__init__()
        self.ln_1, self.attn = LayerNorm(sc.width, cfg.bias), CausalSelfAttention(cfg, sc)
        self.ln_2, self.mlp = LayerNorm(sc.width, cfg.bias), MLP(cfg, sc)
        self.residual_scaling = sc.residual_multiplier

    def forward(self, x):
        x = x + self.residual_scaling * self.attn(self.ln_1(x))
        x = x + self.residual_scaling * self.mlp(self.ln_2(x))
        return x


class GPT(nn.Module):
    """``GPT(GPTConfig(vocab_size=...), Scaling(width=512, depth=16))``. Tied input/output embeddings."""

    def __init__(self, cfg: GPTConfig, scaling: Scaling):
        super().__init__()
        self.cfg, self.scaling = cfg, scaling
        sc = scaling
        self.transformer = nn.ModuleDict(dict(
            wte=nn.Embedding(cfg.vocab_size, sc.width),
            wpe=nn.Embedding(cfg.block_size, sc.width),
            h=nn.ModuleList([Block(cfg, sc) for _ in range(sc.depth)]),
            ln_f=LayerNorm(sc.width, cfg.bias),
        ))
        self.lm_head = nn.Linear(sc.width, cfg.vocab_size, bias=False)
        self.transformer.wte.weight = self.lm_head.weight
        self.apply(self._init_weights)
        for pn, p in self.named_parameters():
            if sc.is_mup:
                if pn.endswith(("c_attn.weight", "c_fc.weight", "c_proj.weight")):
                    nn.init.normal_(p, 0.0, sc.hidden_init_std(cfg.init_std))
            elif pn.endswith("c_proj.weight"):
                nn.init.normal_(p, 0.0, cfg.init_std / math.sqrt(2 * sc.depth))

    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            nn.init.normal_(m.weight, 0.0, self.cfg.init_std)
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, nn.Embedding):
            nn.init.normal_(m.weight, 0.0, self.cfg.init_std)

    def hidden_states(self, idx):
        """Final hidden states (after ln_f, before the output multiplier): (B, T, width)."""
        B, T = idx.shape
        x = self.transformer.wte(idx) + self.transformer.wpe(torch.arange(T, device=idx.device))
        if self.scaling.is_mup:
            x = x * self.cfg.input_alpha
        for blk in self.transformer.h:
            x = blk(x)
        return self.transformer.ln_f(x)

    def forward(self, idx, targets=None):
        x = self.hidden_states(idx)
        if self.scaling.is_mup:
            x = x * (self.cfg.output_alpha * self.scaling.output_multiplier)
        logits = self.lm_head(x)
        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)).float(), targets.reshape(-1), ignore_index=-1)
        return logits, loss
