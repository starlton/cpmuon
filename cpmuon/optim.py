"""Muon/AdamW hybrid optimizer.

One ``torch.optim.Optimizer`` that applies Muon (momentum, Nesterov, Newton-Schulz orthogonalization, Kimi RMS
scaling 0.2*sqrt(max(m, n))) to groups with ``use_muon=True`` and AdamW to the rest. Usually built with
:func:`cpmuon.make_optimizer`, which also sets every group's learning rate, weight decay and epsilon multiplier.

Group keys: ``use_muon``, ``lr_scale`` (multiplier on the base LR), ``weight_decay`` (decoupled, multiplied by the
group's current lr), ``eps``, ``split`` (orthogonalize this many row blocks separately, e.g. 3 for a fused QKV),
``variant`` (``"muon"``, ``"pe"`` Polar Express, ``"normuon"``, ``"normuon_pe"``) and ``name``.
"""
from __future__ import annotations

import math

import torch

__all__ = ["MuonAdamW", "newton_schulz5", "polar_express", "MUON_VARIANTS"]


def _work_dtype(G: torch.Tensor) -> torch.dtype:
    """bf16 on GPUs with native bf16 tensor cores (sm80+), fp32 elsewhere (T4, CPU)."""
    if G.is_cuda and torch.cuda.get_device_capability(G.device)[0] >= 8:
        return torch.bfloat16
    return torch.float32


@torch.no_grad()
def newton_schulz5(G: torch.Tensor, steps: int = 5, eps: float = 1e-7) -> torch.Tensor:
    """Quintic Newton-Schulz iteration (Jordan et al., 2024). ``G`` may be (m, n) or batched (k, m, n)."""
    a, b, c = 3.4445, -4.7750, 2.0315
    X = G.to(_work_dtype(G))
    transposed = X.size(-2) > X.size(-1)
    if transposed:
        X = X.mT
    X = X / (X.norm(dim=(-2, -1), keepdim=True) + eps)
    for _ in range(steps):
        A = X @ X.mT
        X = a * X + (b * A + c * A @ A) @ X
    if transposed:
        X = X.mT
    return X.to(G.dtype)


# Polar Express (Amsel et al., arXiv 2505.16932, Alg. 1): optimal quintic per iteration, with the 1.01 safety factor.
_PE = [(8.28721201814563, -23.595886519098837, 17.300387312530933),
       (4.107059111542203, -2.9478499167379106, 0.5448431082926601),
       (3.9486908534822946, -2.908902115962949, 0.5518191394370137),
       (3.3184196573706015, -2.488488024314874, 0.51004894012372),
       (2.300652019954817, -1.6689039845747493, 0.4188073119525673)]
PE_COEFFS = [(a / 1.01, b / 1.01 ** 3, c / 1.01 ** 5) for a, b, c in _PE]


@torch.no_grad()
def polar_express(G: torch.Tensor, eps: float = 1e-7) -> torch.Tensor:
    X = G.to(_work_dtype(G))
    transposed = X.size(-2) > X.size(-1)
    if transposed:
        X = X.mT
    X = X / (X.norm(dim=(-2, -1), keepdim=True) * 1.01 + eps)
    for a, b, c in PE_COEFFS:
        A = X @ X.mT
        X = a * X + (b * A + c * A @ A) @ X
    if transposed:
        X = X.mT
    return X.to(G.dtype)


MUON_VARIANTS = {  # name -> (orthogonalizer, NorMuon beta2 or None)
    "muon": ("ns5", None),
    "pe": ("pe", None),
    "normuon": ("ns5", 0.95),
    "normuon_pe": ("pe", 0.95),
}


class MuonAdamW(torch.optim.Optimizer):
    """Muon for groups with ``use_muon=True``, AdamW for the rest. See the module docstring for group keys.

    Each group's ``lr`` is the learning rate actually applied. :meth:`set_base_lr` sets ``lr = base_lr * lr_scale`` for
    every group; standard ``torch.optim.lr_scheduler`` schedulers also work, because they rescale each group's initial lr.
    """

    def __init__(self, params, lr: float = 1e-3, momentum: float = 0.95, nesterov: bool = True, ns_steps: int = 5,
                 betas=(0.9, 0.95), eps: float = 1e-8, rms_match: float = 0.2, track: bool = False):
        defaults = dict(lr=lr, lr_scale=1.0, weight_decay=0.0, use_muon=False, momentum=momentum, nesterov=nesterov,
                        ns_steps=ns_steps, betas=betas, eps=eps, rms_match=rms_match, split=1, name="", variant="muon")
        super().__init__(params, defaults)
        for g in self.param_groups:
            if g["variant"] not in MUON_VARIANTS:
                raise ValueError(f"unknown Muon variant {g['variant']!r}; choose from {sorted(MUON_VARIANTS)}")
            if g["use_muon"]:
                for p in g["params"]:
                    if p.dim() != 2:
                        raise ValueError(f"Muon group {g['name']!r} holds a {p.dim()}-D parameter; Muon needs 2-D matrices")
                    if p.shape[0] % g["split"]:
                        raise ValueError(f"group {g['name']!r}: {p.shape[0]} rows do not split into {g['split']} blocks")
        self.track, self.last_stats = track, {}

    def set_base_lr(self, base_lr: float) -> None:
        for g in self.param_groups:
            g["lr"] = base_lr * g["lr_scale"]

    @torch.no_grad()
    def _muon_updates(self):
        """Momentum + Nesterov for every Muon parameter, then one batched orthogonalization per block shape."""
        items, by_shape = [], {}
        for g in self.param_groups:
            if not g["use_muon"]:
                continue
            for p in g["params"]:
                if p.grad is None:
                    continue
                st = self.state[p]
                if "m" not in st:
                    st["m"] = torch.zeros_like(p)
                st["m"].mul_(g["momentum"]).add_(p.grad)
                u = p.grad.add(st["m"], alpha=g["momentum"]) if g["nesterov"] else st["m"]
                blocks = u.chunk(g["split"], dim=0)
                ortho = MUON_VARIANTS[g["variant"]][0]
                for j, blk in enumerate(blocks):
                    by_shape.setdefault((tuple(blk.shape), g["ns_steps"], ortho), []).append((len(items), j, blk))
                items.append((p, g, len(blocks)))
        out = {}
        for (shape, ns, ortho), lst in by_shape.items():
            X = torch.stack([b for _, _, b in lst])
            O = polar_express(X) if ortho == "pe" else newton_schulz5(X, ns)
            for k, (i, j, _) in enumerate(lst):
                out[(i, j)] = O[k]
        upd = {}
        for i, (p, g, nb) in enumerate(items):
            b2 = MUON_VARIANTS[g["variant"]][1]
            blocks = []
            for j in range(nb):
                O = out[(i, j)]
                if b2 is None:  # Muon with Kimi scaling: RMS-matched to AdamW
                    blocks.append(O * (g["rms_match"] * math.sqrt(max(O.shape))))
                else:  # NorMuon (arXiv 2510.05491): per-output-neuron second moment, rescaled to RMS rms_match
                    st = self.state[p]
                    key = f"v{j}"
                    if key not in st:
                        st[key] = torch.zeros(O.shape[0], 1, device=O.device, dtype=torch.float32)
                    Of = O.float()
                    st[key].lerp_(Of.square().mean(dim=1, keepdim=True), 1 - b2)
                    On = Of / (st[key].sqrt() + 1e-8)
                    On = On * (g["rms_match"] * math.sqrt(On.numel()) / (On.norm() + 1e-7))
                    blocks.append(On.to(p.dtype))
            upd[p] = torch.cat(blocks, dim=0)
        return upd

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        stats = {}
        muon_upd = self._muon_updates()
        for g in self.param_groups:
            lr, wd = g["lr"], g["weight_decay"]
            sq, num = 0.0, 0
            for p in g["params"]:
                if p.grad is None:
                    continue
                st, grad = self.state[p], p.grad
                if g["use_muon"]:
                    upd = muon_upd[p]
                else:
                    if "step" not in st:
                        st["step"], st["m"], st["v"] = 0, torch.zeros_like(p), torch.zeros_like(p)
                    st["step"] += 1
                    b1, b2 = g["betas"]
                    st["m"].lerp_(grad, 1 - b1)
                    st["v"].mul_(b2).addcmul_(grad, grad, value=1 - b2)
                    upd = (st["m"] / (1 - b1 ** st["step"])) / ((st["v"] / (1 - b2 ** st["step"])).sqrt() + g["eps"])
                if wd:
                    p.mul_(1 - lr * wd)
                p.add_(upd, alpha=-lr)
                if self.track:
                    sq += float(upd.float().pow(2).sum())
                    num += upd.numel()
            if self.track and num:
                stats[g["name"]] = math.sqrt(sq / num)
        self.last_stats = stats
        return loss
