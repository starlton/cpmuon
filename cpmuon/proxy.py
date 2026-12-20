"""Plan a proxy sweep for a target model."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional

import numpy as np

from .law import TransferLaw
from .scaling import Scaling

__all__ = ["ProxyPlan", "suggest_proxy"]


@dataclass
class ProxyPlan:
    proxy: Scaling                 # tune this model (its own base shape, so all multipliers are 1)
    target: Scaling                # then train this one with the same base LR
    steps: int                     # train the proxy for this many steps
    log2_lr_grid: List[float]      # sweep these base learning rates on the proxy
    predicted_log2_lr: Optional[float] = None
    notes: List[str] = field(default_factory=list)

    def __str__(self):
        lines = [f"Proxy {self.proxy.width}w x {self.proxy.depth}L  ->  target {self.target.width}w x {self.target.depth}L",
                 f"  train the proxy for {self.steps:,} steps (same batch size and schedule as the target)",
                 "  sweep base LR at 2^" + ", 2^".join(f"{x:g}" for x in self.log2_lr_grid)]
        if self.predicted_log2_lr is not None:
            lines.append(f"  the law expects the optimum near 2^{self.predicted_log2_lr:.2f} "
                         f"(= {2 ** self.predicted_log2_lr:.2e})")
        lines += [f"  - {n}" for n in self.notes]
        return "\n".join(lines)


def suggest_proxy(target_width: int, target_depth: int, target_steps: int, *, proxy_width: int = 128,
                  min_proxy_depth: int = 4, width_rule="mup", alpha: float = 1.0, law: Optional[TransferLaw] = None,
                  grid_halfwidth: float = 1.5, grid_step: float = 0.5) -> ProxyPlan:
    """A proxy shape, training length and LR grid for a target model, following the report's findings.

    - Width: tune at ``proxy_width``; the 1/m Muon rule transfers from there.
    - Depth: at least ``min_proxy_depth`` layers (the optimum shifts about half an octave between 2 and 3-4 layers).
    - Length: train the proxy as long as the target, because the optimal LR falls with training length. If you must
      tune shorter, shift the result with ``law.shift_lr``.
    """
    pw = min(proxy_width, target_width)
    pd = min(target_depth, max(min_proxy_depth, 1))
    proxy = Scaling(width=pw, depth=pd, base_width=pw, base_depth=pd, alpha=alpha, width_rule=width_rule)
    target = proxy.with_shape(target_width, target_depth)
    notes = []
    if pd < min_proxy_depth:
        notes.append(f"target has only {target_depth} layers; tuning at full depth")
    rule_name = width_rule if isinstance(width_rule, str) else f"m^{width_rule}"
    if rule_name in ("spectral",):
        notes.append("the 1/sqrt(m) rule drifted by about -0.35 octaves per width doubling at short training lengths "
                     "in the report; prefer width_rule='mup' unless you train well past one epoch")
    pred = None
    if law is not None:
        pred = law.predict_log2_lr(pw, target_steps)
        center = round(pred / grid_step) * grid_step
        d = law.drift_at(target_steps)
        if abs(d) >= 0.1:
            notes.append(f"the law predicts a width drift of {d:+.2f} octaves per doubling at this length: the target's "
                         f"optimum would sit about {d * np.log2(target_width / pw):+.2f} octaves from the proxy's")
    else:
        center = -6.0
        notes.append("no law given: the grid is centred on 2^-6; pass law=cpmuon.TransferLaw.paper() to centre it")
    grid = [float(center + k * grid_step) for k in np.arange(-grid_halfwidth / grid_step, grid_halfwidth / grid_step + 1)]
    notes.append("if the best LR lands on the first or last grid point, extend the grid before trusting it")
    return ProxyPlan(proxy, target, int(target_steps), grid, pred, notes)
