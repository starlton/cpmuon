"""Assign every parameter a role, then turn roles into optimizer groups with the right multipliers.

Roles
-----
``embedding``      input embeddings, and a readout tied to them (AdamW, LR x1, eps / m)
``readout``        an untied output layer; use :class:`cpmuon.nn.MuReadout` for it (AdamW, LR x1, eps / m)
``hidden_matrix``  2-D weights inside the repeated blocks (Muon; LR x m^rule x L_m^(alpha-1); coupled weight decay)
``hidden_vector``  norm gains and biases inside the blocks (AdamW, LR x L_m^(alpha-1), no decay)
``final_vector``   norm gains and biases outside the blocks, e.g. the final LayerNorm (AdamW, LR x1, no decay)

:func:`classify_parameters` guesses roles from module types and names and :meth:`ParamRoles.summary` prints them so
you can check. Anything it cannot place raises an error naming the parameter: pass ``overrides={name: role}``.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Dict, Iterable, Optional

import torch
import torch.nn as nn

from .optim import MuonAdamW
from .scaling import Scaling

ROLES = ("embedding", "readout", "hidden_matrix", "hidden_vector", "final_vector")
_QKV_NAMES = re.compile(r"(qkv|c_attn|in_proj|query_key_value|Wqkv)", re.IGNORECASE)
_NORM_TYPES = (nn.LayerNorm, nn.GroupNorm, nn.BatchNorm1d) + ((nn.RMSNorm,) if hasattr(nn, "RMSNorm") else ())


@dataclass
class ParamRoles:
    roles: Dict[str, str]                      # parameter name -> role
    splits: Dict[str, int] = field(default_factory=dict)   # parameter name -> row blocks for Muon (fused QKV = 3)

    def names(self, role: str):
        return [n for n, r in self.roles.items() if r == role]

    def summary(self, model: Optional[nn.Module] = None) -> str:
        shapes = {n: tuple(p.shape) for n, p in model.named_parameters()} if model is not None else {}
        lines = []
        for role in ROLES:
            ns = self.names(role)
            if not ns:
                continue
            lines.append(f"{role} ({len(ns)})")
            for n in ns:
                extra = f"  split={self.splits[n]}" if self.splits.get(n, 1) > 1 else ""
                lines.append(f"    {n} {shapes.get(n, '')}{extra}")
        return "\n".join(lines)


def _in_repeated_block(name: str) -> bool:
    """True if the parameter sits inside an nn.ModuleList/Sequential of blocks (a numeric path component)."""
    return any(part.isdigit() for part in name.split(".")[:-1])


def classify_parameters(model: nn.Module, *, overrides: Optional[Dict[str, str]] = None,
                        qkv_splits: Optional[Dict[str, int]] = None) -> ParamRoles:
    """Guess each parameter's role. Tied parameters are listed once, under their first name.

    Rules, in order: ``overrides``; parameters of ``nn.Embedding`` -> embedding (a Linear sharing that tensor is the tied
    readout); weights of :class:`cpmuon.nn.MuReadout` -> readout; 2-D parameters inside repeated blocks -> hidden_matrix;
    other parameters inside repeated blocks -> hidden_vector; 1-D parameters outside blocks -> final_vector.
    Fused QKV projections (names matching qkv / c_attn / in_proj / query_key_value with 3x more rows than columns)
    are orthogonalized as three blocks unless ``qkv_splits`` says otherwise.
    """
    from .nn import MuReadout

    overrides = dict(overrides or {})
    bad = {n: r for n, r in overrides.items() if r not in ROLES}
    if bad:
        raise ValueError(f"unknown roles {bad}; choose from {ROLES}")
    owner = {}
    for mname, mod in model.named_modules():
        for pname, p in mod.named_parameters(recurse=False):
            owner.setdefault(id(p), (mname, mod, pname))
    roles, splits, seen, problems = {}, {}, set(), []
    for name, p in model.named_parameters():   # named_parameters() already skips tied duplicates
        if id(p) in seen:
            continue
        seen.add(id(p))
        mname, mod, pname = owner[id(p)]
        if name in overrides:
            role = overrides[name]
        elif isinstance(mod, nn.Embedding):
            role = "embedding"
        elif isinstance(mod, MuReadout) and pname == "weight":
            role = "readout"
        elif _in_repeated_block(name):
            role = "hidden_matrix" if p.dim() == 2 else "hidden_vector"
        elif isinstance(mod, _NORM_TYPES) or p.dim() <= 1:
            role = "final_vector"      # final norm gains/biases and other 1-D parameters outside the blocks
        elif isinstance(mod, nn.Linear) and pname == "weight":
            problems.append(f"{name}: a Linear outside the repeated blocks. If it is the output layer, make it a "
                            f"cpmuon.nn.MuReadout (or tie it to the embedding); otherwise pass overrides={{'{name}': ...}}")
            continue
        else:
            problems.append(f"{name}: cannot tell its role; pass overrides={{'{name}': <one of {ROLES}>}}")
            continue
        roles[name] = role
        if role == "hidden_matrix" and p.dim() == 2:
            if qkv_splits and name in qkv_splits:
                splits[name] = int(qkv_splits[name])
            elif _QKV_NAMES.search(name) and p.shape[0] == 3 * p.shape[1]:
                splits[name] = 3
    if problems:
        raise ValueError("could not classify some parameters:\n  " + "\n  ".join(problems))
    return ParamRoles(roles, splits)


def param_groups(model: nn.Module, scaling: Scaling, *, optimizer: str = "muon", weight_decay: float = 0.1,
                 eps: float = 1e-8, roles: Optional[ParamRoles] = None, variant: str = "muon",
                 lr: Optional[float] = None) -> list:
    """Optimizer groups for :class:`cpmuon.MuonAdamW` with CompleteP/muP multipliers.

    ``optimizer="muon"`` puts hidden matrices on Muon (the hybrid); ``"adamw"`` keeps everything on AdamW (the CompleteP
    reference recipe). If ``lr`` is given each group's ``lr`` is set to ``lr * lr_scale``.
    """
    if optimizer not in ("muon", "adamw"):
        raise ValueError("optimizer must be 'muon' or 'adamw'")
    roles = roles or classify_parameters(model)
    params = {n: p for n, p in model.named_parameters()}
    muon = optimizer == "muon"
    if scaling.is_mup:
        depth_lr = scaling.depth_lr_multiplier
        emb_eps, hid_eps = scaling.embedding_eps(eps), scaling.hidden_eps(eps)
        spec = {
            "embedding": dict(lr_scale=1.0, weight_decay=weight_decay, eps=emb_eps, use_muon=False),
            "readout": dict(lr_scale=1.0, weight_decay=weight_decay, eps=emb_eps, use_muon=False),
            "hidden_matrix": dict(lr_scale=scaling.hidden_matrix_lr_multiplier(optimizer),
                                  weight_decay=scaling.hidden_weight_decay(weight_decay, optimizer),
                                  eps=hid_eps, use_muon=muon, variant=variant),
            "hidden_vector": dict(lr_scale=depth_lr, weight_decay=0.0, eps=hid_eps, use_muon=False),
            "final_vector": dict(lr_scale=1.0, weight_decay=0.0, eps=emb_eps, use_muon=False),
        }
    else:  # standard parameterization: nothing rescaled; decay on matrices and embeddings only
        spec = {k: dict(lr_scale=1.0, weight_decay=0.0, eps=eps, use_muon=False) for k in ROLES}
        spec["embedding"]["weight_decay"] = spec["readout"]["weight_decay"] = weight_decay
        spec["hidden_matrix"] = dict(lr_scale=1.0, weight_decay=weight_decay, eps=eps, use_muon=muon, variant=variant)
    groups = []
    for role in ROLES:
        names = roles.names(role)
        if not names:
            continue
        if role == "hidden_matrix" and muon:     # one group per split count, so fused QKV is orthogonalized per block
            by_split = {}
            for n in names:
                by_split.setdefault(roles.splits.get(n, 1), []).append(n)
            for split, ns in sorted(by_split.items(), reverse=True):
                groups.append(dict(params=[params[n] for n in ns], name=f"hidden_matrix_x{split}" if split > 1 else role,
                                   split=split, **spec[role]))
        else:
            groups.append(dict(params=[params[n] for n in names], name=role, **spec[role]))
    if lr is not None:
        for g in groups:
            g["lr"] = lr * g["lr_scale"]
    return groups


def make_optimizer(model: nn.Module, scaling: Scaling, lr: float, *, optimizer: str = "muon",
                   weight_decay: float = 0.1, betas=(0.9, 0.95), eps: float = 1e-8, variant: str = "muon",
                   roles: Optional[ParamRoles] = None, momentum: float = 0.95, track: bool = False) -> MuonAdamW:
    """The Muon/AdamW hybrid (or pure AdamW) with CompleteP multipliers; ``lr`` is the base LR tuned on the proxy."""
    groups = param_groups(model, scaling, optimizer=optimizer, weight_decay=weight_decay, eps=eps, roles=roles,
                          variant=variant, lr=lr)
    return MuonAdamW(groups, lr=lr, betas=betas, eps=eps, momentum=momentum, track=track)
