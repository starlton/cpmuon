"""A fitted law for the optimal base learning rate as a function of width and training length.

Form (for one Muon width rule, depth handled by CompleteP alpha=1, proxy depth >= 4)::

    log2 eta*(m, T) = a + b*t + q*t^2 + (d + s*t) * log2(m),     t = log2(T / T0),  m = width / base_width

- ``b, q``: how the optimum moves with training length (b < 0: longer runs want lower LR; q > 0: the fall slows).
- ``d``: width drift at T0 (0 = perfect width transfer at the reference length).
- ``s``: how the width drift changes per doubling of training length (0 = the width rule is right at every length).

Fit it to your own sweeps with :meth:`TransferLaw.fit`, or start from :meth:`TransferLaw.paper` (fitted on the 1,242
FineWeb-edu runs of the accompanying report; see docs/the_law.md for the evidence and its limits).
"""
from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass, field
from typing import Optional

import numpy as np

from .transfer import optimum

__all__ = ["TransferLaw"]

_NAMES = ("a", "b", "q", "d", "s")


@dataclass
class TransferLaw:
    a: float
    b: float
    q: float
    d: float
    s: float
    rule: str = "mup"
    base_width: int = 128
    T0: float = 1000.0
    cov: Optional[list] = None           # 5x5 covariance of (a, b, q, d, s)
    rmse: Optional[float] = None         # residual std of per-seed optima, octaves
    n_cells: Optional[int] = None
    source: str = ""
    notes: dict = field(default_factory=dict)

    # ------------------------------------------------------------------ prediction
    def _x(self, width, steps):
        t = math.log2(steps / self.T0)
        w = math.log2(width / self.base_width)
        return np.array([1.0, t, t * t, w, t * w])

    def predict_log2_lr(self, width: float, steps: float) -> float:
        return float(self._x(width, steps) @ np.array([getattr(self, n) for n in _NAMES]))

    def predict_lr(self, width: float, steps: float) -> float:
        return float(2.0 ** self.predict_log2_lr(width, steps))

    def interval(self, width: float, steps: float, level: float = 0.9, include_seed_noise: bool = True):
        """(low, high) log2 LR band: parameter uncertainty plus, optionally, seed-to-seed scatter."""
        if self.cov is None:
            raise ValueError("this law has no covariance; refit with TransferLaw.fit")
        x = self._x(width, steps)
        var = float(x @ np.asarray(self.cov) @ x) + ((self.rmse or 0.0) ** 2 if include_seed_noise else 0.0)
        z = {0.8: 1.2816, 0.9: 1.6449, 0.95: 1.96}.get(level, 1.6449)
        mid = self.predict_log2_lr(width, steps)
        return mid - z * math.sqrt(var), mid + z * math.sqrt(var)

    def drift_at(self, steps: float) -> float:
        """Width drift (octaves per width doubling) predicted at this training length."""
        return self.d + self.s * math.log2(steps / self.T0)

    def horizon_slope_at(self, steps: float) -> float:
        """d log2 eta* / d log2 T at the base width: octaves per doubling of training steps."""
        return self.b + 2 * self.q * math.log2(steps / self.T0)

    def shift_lr(self, lr: float, width: float, from_steps: float, to_steps: float) -> float:
        """Re-target a learning rate tuned at ``from_steps`` to ``to_steps`` (same width)."""
        return lr * 2.0 ** (self.predict_log2_lr(width, to_steps) - self.predict_log2_lr(width, from_steps))

    def anchored(self, width: float, steps: float, log2_lr: float) -> "TransferLaw":
        """The same law, shifted so it passes through an optimum you measured (e.g. one proxy sweep on your data).

        The absolute level ``a`` depends on data, batch size and schedule; the shape (b, q, d, s) is what the law claims
        carries over. Anchoring on one measured optimum keeps the shape and replaces the level.
        """
        from dataclasses import replace
        return replace(self, a=self.a + (log2_lr - self.predict_log2_lr(width, steps)),
                       source=f"{self.source} (anchored at {width:g}w, {steps:g} steps)".strip())

    # ------------------------------------------------------------------ fitting
    @classmethod
    def fit(cls, df, *, width_col="width", steps_col="steps", lr_col="lr", loss_col="val_loss", seed_col="seed",
            base_width: int = 128, T0: float = 1000.0, rule: str = "mup", source: str = "") -> "TransferLaw":
        """Fit to a sweep table (one row per run). Optima are found per (width, steps, seed); edge optima are dropped."""
        cells = cls.optima(df, width_col=width_col, steps_col=steps_col, lr_col=lr_col, loss_col=loss_col,
                           seed_col=seed_col)
        cells = [c for c in cells if not c["at_edge"]]
        if len(cells) < 6:
            raise ValueError(f"need at least 6 non-edge (width, steps, seed) optima, got {len(cells)}")
        X = np.array([[1.0, math.log2(c["steps"] / T0), math.log2(c["steps"] / T0) ** 2,
                       math.log2(c["width"] / base_width),
                       math.log2(c["steps"] / T0) * math.log2(c["width"] / base_width)] for c in cells])
        y = np.array([c["opt_log2_lr"] for c in cells])
        coef, *_ = np.linalg.lstsq(X, y, rcond=None)
        resid = y - X @ coef
        dof = max(1, len(y) - X.shape[1])
        s2 = float(resid @ resid) / dof
        cov = (s2 * np.linalg.pinv(X.T @ X)).tolist()
        return cls(*map(float, coef), rule=rule, base_width=base_width, T0=T0, cov=cov, rmse=math.sqrt(s2),
                   n_cells=len(cells), source=source)

    @staticmethod
    def optima(df, *, width_col="width", steps_col="steps", lr_col="lr", loss_col="val_loss", seed_col="seed"):
        keys = [width_col, steps_col] + ([seed_col] if seed_col and seed_col in df else [])
        out = []
        for k, g in df.groupby(keys):
            o = optimum(g[lr_col], g[loss_col])
            k = k if isinstance(k, tuple) else (k,)
            out.append(dict(width=float(k[0]), steps=float(k[1]), seed=k[2] if len(k) > 2 else 0,
                            opt_log2_lr=o.log2_lr, opt_loss=o.loss, at_edge=o.at_edge))
        return out

    def se(self) -> dict:
        if self.cov is None:
            return {}
        return {n: float(math.sqrt(self.cov[i][i])) for i, n in enumerate(_NAMES)}

    # ------------------------------------------------------------------ I/O
    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "TransferLaw":
        return cls(**d)

    def save(self, path: str) -> None:
        with open(path, "w") as f:
            json.dump(self.to_dict(), f, indent=1)

    @classmethod
    def load(cls, path: str) -> "TransferLaw":
        with open(path) as f:
            return cls.from_dict(json.load(f))

    @classmethod
    def paper(cls, rule: str = "mup") -> "TransferLaw":
        """The law fitted on the report's FineWeb-edu runs (widths 128-1024, depth 4, 1k-11k steps, batch 32x128)."""
        from ._paper_law import PAPER_LAWS
        if rule not in PAPER_LAWS:
            raise ValueError(f"no paper law for rule {rule!r}; available: {sorted(PAPER_LAWS)}")
        return cls.from_dict(PAPER_LAWS[rule])

    def summary(self) -> str:
        se = self.se()
        f = lambda n: f"{getattr(self, n):+.3f}" + (f" ± {se[n]:.3f}" if se else "")
        return "\n".join([
            f"TransferLaw(rule={self.rule}, base_width={self.base_width}, T0={self.T0:g}) {self.source}",
            f"  log2 eta* = a + b t + q t^2 + (d + s t) log2 m,   t = log2(T/{self.T0:g}), m = width/{self.base_width}",
            f"  a {f('a')}   b {f('b')}   q {f('q')}   d {f('d')}   s {f('s')}",
            f"  fit on {self.n_cells} optima; residual std {self.rmse:.3f} octaves" if self.rmse else "",
        ]).rstrip()
