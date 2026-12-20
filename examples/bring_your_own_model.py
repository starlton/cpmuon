"""Add CompleteP + the Muon/AdamW hybrid to your own transformer: the four changes, in one small model.

    python examples/bring_your_own_model.py
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

import cpmuon
from cpmuon.nn import MuReadout, ScaledResidual, init_hidden_


class Attention(nn.Module):
    def __init__(self, d, heads, sc):
        super().__init__()
        self.qkv, self.out, self.heads = nn.Linear(d, 3 * d), nn.Linear(d, d), heads
        self.scale = sc.attention_scale(d // heads)                  # change 3: 1/d_head softmax scale

    def forward(self, x):
        B, T, C = x.shape
        q, k, v = self.qkv(x).view(B, T, 3, self.heads, C // self.heads).permute(2, 0, 3, 1, 4)
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True, scale=self.scale)
        return self.out(y.transpose(1, 2).reshape(B, T, C))


class Block(nn.Module):
    def __init__(self, d, heads, sc):
        super().__init__()
        # change 1: every residual branch is scaled by depth^-alpha
        self.attn = ScaledResidual(nn.LayerNorm(d), Attention(d, heads, sc), sc)
        self.mlp = ScaledResidual(nn.LayerNorm(d), nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d)), sc)

    def forward(self, x):
        return self.mlp(self.attn(x))


class TransactionModel(nn.Module):
    """e.g. a sequence model over tokenized transactions, with a fraud head."""

    def __init__(self, sc, vocab=1000, n_classes=2):
        super().__init__()
        self.embed = nn.Embedding(vocab, sc.width)
        self.blocks = nn.ModuleList([Block(sc.width, max(1, sc.width // 32), sc) for _ in range(sc.depth)])
        self.norm = nn.LayerNorm(sc.width)
        self.head = MuReadout(sc.width, n_classes, sc)                # change 2: output multiplier 1/m

    def forward(self, x):
        h = self.embed(x)
        for b in self.blocks:
            h = b(h)
        return self.head(self.norm(h)[:, -1])


sc = cpmuon.Scaling(width=256, depth=8, base_width=64, base_depth=4)
model = TransactionModel(sc)
roles = cpmuon.classify_parameters(model)        # check this once: every parameter's role, fused QKV split in 3
print(roles.summary(model))
init_hidden_(model, sc, roles=roles)             # change 4: hidden matrices N(0, 0.02 / sqrt(m))
opt = cpmuon.make_optimizer(model, sc, lr=2 ** -7, roles=roles)
for g in opt.param_groups:
    print(f"{g['name']:<18s} muon={g['use_muon']!s:<5} lr x{g['lr_scale']:.3g}  wd {g['weight_decay']:.3g}")

x, y = torch.randint(0, 1000, (8, 32)), torch.randint(0, 2, (8,))
loss = F.cross_entropy(model(x), y)
loss.backward()
opt.step()
print("one step ok, loss", round(loss.item(), 4))
