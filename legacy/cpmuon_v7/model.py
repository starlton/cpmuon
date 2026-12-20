import math
from dataclasses import dataclass
import torch
import torch.nn as nn
import torch.nn.functional as F

@dataclass
class Cfg:
    n_layer: int
    n_embd: int
    head_dim: int = 64
    block_size: int = 256
    vocab_size: int = 65
    param: str = "completep"     # "sp" | "mup" | "completep"
    alpha: float = 1.0           # depth exponent; used only when param == "completep"
    base_width: int = 128
    base_depth: int = 2
    init_std: float = 0.02
    input_alpha: float = 1.0
    output_alpha: float = 1.0
    bias: bool = True

    @property
    def mup(self): return self.param in ("mup", "completep")
    @property
    def m_d(self): return self.n_embd / self.base_width if self.mup else 1.0
    @property
    def depth_mult(self): return self.n_layer / self.base_depth
    @property
    def res_scale(self):                                                   ### CompleteP: residual multiplier
        return self.depth_mult ** (-self.alpha) if self.param == "completep" else 1.0
    @property
    def depth_lr(self):                                                    ### CompleteP: hidden LR depth factor
        return self.depth_mult ** (self.alpha - 1) if self.param == "completep" else 1.0
    @property
    def n_head(self): return max(1, self.n_embd // self.head_dim)


class LayerNorm(nn.Module):
    def __init__(self, nd, bias):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(nd))
        self.bias = nn.Parameter(torch.zeros(nd)) if bias else None
    def forward(self, x): return F.layer_norm(x, self.weight.shape, self.weight, self.bias, 1e-5)


class CausalSelfAttention(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.c_attn = nn.Linear(cfg.n_embd, 3 * cfg.n_embd, bias=cfg.bias)
        self.c_proj = nn.Linear(cfg.n_embd, cfg.n_embd, bias=cfg.bias)
        self.n_head = cfg.n_head
        hd = cfg.n_embd // cfg.n_head
        self.scale = 1.0 / hd if cfg.mup else 1.0 / math.sqrt(hd)          ### muP: 1/d_head
        self.use_sdpa = True     # turned off for forward-mode autodiff (§10)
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
    def __init__(self, cfg):
        super().__init__()
        self.c_fc = nn.Linear(cfg.n_embd, 4 * cfg.n_embd, bias=cfg.bias)
        self.c_proj = nn.Linear(4 * cfg.n_embd, cfg.n_embd, bias=cfg.bias)
    def forward(self, x): return self.c_proj(F.gelu(self.c_fc(x)))


class Block(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.ln_1, self.attn = LayerNorm(cfg.n_embd, cfg.bias), CausalSelfAttention(cfg)
        self.ln_2, self.mlp = LayerNorm(cfg.n_embd, cfg.bias), MLP(cfg)
        self.residual_scaling = cfg.res_scale
    def forward(self, x):
        ### Begin CompleteP code ###
        x = x + self.residual_scaling * self.attn(self.ln_1(x))
        x = x + self.residual_scaling * self.mlp(self.ln_2(x))
        ### End CompleteP code ###
        return x


class GPT(nn.Module):
    def __init__(self, cfg: Cfg):
        super().__init__()
        self.cfg = cfg
        self.transformer = nn.ModuleDict(dict(
            wte=nn.Embedding(cfg.vocab_size, cfg.n_embd),
            wpe=nn.Embedding(cfg.block_size, cfg.n_embd),
            h=nn.ModuleList([Block(cfg) for _ in range(cfg.n_layer)]),
            ln_f=LayerNorm(cfg.n_embd, cfg.bias),
        ))
        self.lm_head = nn.Linear(cfg.n_embd, cfg.vocab_size, bias=False)
        self.transformer.wte.weight = self.lm_head.weight       # weight tying, as in the repo
        self.apply(self._init_weights)
        for pn, p in self.named_parameters():
            if cfg.mup:
                ### Begin muP code ###
                if pn.endswith(("c_attn.weight", "c_fc.weight", "c_proj.weight")):
                    nn.init.normal_(p, 0.0, cfg.init_std / math.sqrt(cfg.m_d))
                ### End muP code ###
            elif pn.endswith("c_proj.weight"):
                nn.init.normal_(p, 0.0, cfg.init_std / math.sqrt(2 * cfg.n_layer))

    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            nn.init.normal_(m.weight, 0.0, self.cfg.init_std)
            if m.bias is not None: nn.init.zeros_(m.bias)
        elif isinstance(m, nn.Embedding):
            nn.init.normal_(m.weight, 0.0, self.cfg.init_std)

    def forward(self, idx, targets=None):
        B, T = idx.shape
        x = self.transformer.wte(idx) + self.transformer.wpe(torch.arange(T, device=idx.device))
        if self.cfg.mup: x = x * self.cfg.input_alpha                                  ### muP
        for blk in self.transformer.h: x = blk(x)
        x = self.transformer.ln_f(x)
        if self.cfg.mup: x = x * (self.cfg.output_alpha / self.cfg.m_d)                  ### muP
        logits = self.lm_head(x)
        loss = None if targets is None else F.cross_entropy(logits.view(-1, logits.size(-1)).float(), targets.reshape(-1))
        return logits, loss