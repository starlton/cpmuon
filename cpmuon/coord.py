"""Coordinate check: do activations stay the same size as the model gets wider (or deeper)?

Train each width for a few steps at a fixed learning rate and record the mean absolute value of chosen activations.
Under a correct parameterization the curves are flat in width; under SP they grow. :func:`growth_exponents` turns the
records into one number per probe: the slope of log2 |activation| against log2 width (0 = flat).
"""
from __future__ import annotations

from typing import Callable, Dict, Iterable, Optional

import numpy as np
import torch
import torch.nn as nn

__all__ = ["coord_check", "growth_exponents", "plot_coord_check", "gpt_probes"]


def gpt_probes(model: nn.Module) -> Dict[str, nn.Module]:
    """Default probes for :class:`cpmuon.models.GPT`: embeddings, last block's branches, residual stream."""
    last = model.transformer.h[-1]
    return {"token embedding": model.transformer.wte, "last attention branch": last.attn,
            "last MLP branch": last.mlp, "residual stream": ("pre", model.transformer.ln_f)}


def coord_check(build: Callable[[int], tuple], sizes: Iterable[int], batch: Callable[[int], tuple], *, steps: int = 10,
                probes: Optional[Callable[[nn.Module], dict]] = None, loss_fn: Optional[Callable] = None,
                seeds: Iterable[int] = (0,)) -> list:
    """Run the check. ``build(size) -> (model, optimizer)`` with learning rates already set; ``batch(step) -> (x, y)``.

    ``probes(model)`` returns {label: module} (forward output recorded) or {label: ("pre", module)} (forward input).
    ``loss_fn(model, x, y)`` defaults to ``model(x, y)[1]``. Returns a list of records (size, seed, step, label, value).
    """
    probes = probes or gpt_probes
    loss_fn = loss_fn or (lambda m, x, y: m(x, y)[1])
    recs = []
    for size in sizes:
        for seed in seeds:
            torch.manual_seed(seed)
            model, opt = build(size)
            cur, hooks = {}, []
            for label, mod in probes(model).items():
                if isinstance(mod, tuple) and mod[0] == "pre":
                    hooks.append(mod[1].register_forward_pre_hook(
                        lambda m, i, label=label: cur.__setitem__(label, i[0].detach().abs().mean().item())))
                else:
                    def hook(m, i, o, label=label):
                        o = o[0] if isinstance(o, tuple) else o
                        cur[label] = o.detach().abs().mean().item()
                    hooks.append(mod.register_forward_hook(hook))
            for step in range(steps):
                x, y = batch(step)
                loss = loss_fn(model, x, y)
                for k, v in cur.items():
                    recs.append(dict(size=size, seed=seed, step=step, label=k, value=v))
                loss.backward()
                opt.step()
                opt.zero_grad(set_to_none=True)
            for h in hooks:
                h.remove()
    return recs


def growth_exponents(records: list, step: Optional[int] = None) -> Dict[str, float]:
    """Slope of log2 mean|activation| vs log2 size at ``step`` (default: last). 0 means size-independent."""
    step = max(r["step"] for r in records) if step is None else step
    out = {}
    for label in sorted({r["label"] for r in records}):
        pts = {}
        for r in records:
            if r["label"] == label and r["step"] == step:
                pts.setdefault(r["size"], []).append(r["value"])
        if len(pts) >= 2:
            s = np.array(sorted(pts))
            v = np.array([np.mean(pts[k]) for k in s])
            out[label] = float(np.polyfit(np.log2(s), np.log2(v + 1e-30), 1)[0])
    return out


def plot_coord_check(records: list, step: Optional[int] = None, ax=None):
    import matplotlib.pyplot as plt

    step = max(r["step"] for r in records) if step is None else step
    ax = ax or plt.gca()
    for label in sorted({r["label"] for r in records}):
        pts = {}
        for r in records:
            if r["label"] == label and r["step"] == step:
                pts.setdefault(r["size"], []).append(r["value"])
        s = sorted(pts)
        ax.plot(s, [np.mean(pts[k]) for k in s], marker="o", label=label)
    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    ax.set_xlabel("size")
    ax.set_ylabel(f"mean |activation| at step {step}")
    ax.legend()
    return ax
