"""Measure whether a learning rate transfers: optimum, drift and regret from a sweep.

A sweep is a table with one row per run: the size being scaled (width or depth), the base learning rate, the final
validation loss and, optionally, the seed. All learning rates are handled in log2 (octaves).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Optional, Sequence

import numpy as np

__all__ = ["Optimum", "optimum", "drift", "regret", "analyze_sweep"]

DRIFT_OK, REGRET_OK = 0.25, 0.01


@dataclass
class Optimum:
    log2_lr: float     # best log2 learning rate (quadratic fit through the grid minimum and its neighbours)
    loss: float        # fitted loss at that point
    at_edge: bool      # True if the grid minimum is the first or last grid point: widen the grid
    n_points: int

    @property
    def lr(self) -> float:
        return float(2.0 ** self.log2_lr)


def optimum(lrs: Sequence[float], losses: Sequence[float]) -> Optimum:
    """Best learning rate of one loss-vs-LR curve. Repeated LRs (seeds) are averaged; NaN losses (diverged) dropped."""
    lrs, losses = np.asarray(lrs, float), np.asarray(losses, float)
    ok = np.isfinite(losses)
    lrs, losses = lrs[ok], losses[ok]
    if len(lrs) == 0:
        raise ValueError("no finite losses")
    x_all = np.log2(lrs)
    xs = np.unique(np.round(x_all, 9))
    ys = np.array([losses[np.isclose(x_all, v)].mean() for v in xs])
    i = int(np.argmin(ys))
    edge = i in (0, len(xs) - 1)
    if 0 < i < len(xs) - 1:
        a, b, c = np.polyfit(xs[i - 1:i + 2], ys[i - 1:i + 2], 2)
        if a > 0:
            x0 = -b / (2 * a)
            if xs[i - 1] <= x0 <= xs[i + 1]:
                return Optimum(float(x0), float(np.polyval([a, b, c], x0)), edge, len(xs))
    return Optimum(float(xs[i]), float(ys[i]), edge, len(xs))


def drift(sizes: Sequence[float], log2_lrs: Sequence[float]) -> float:
    """Slope of the optimal log2 LR against log2 size: octaves the optimum moves per doubling. 0 = perfect transfer."""
    return float(np.polyfit(np.log2(np.asarray(sizes, float)), np.asarray(log2_lrs, float), 1)[0])


def regret(lrs: Sequence[float], losses: Sequence[float], transferred_lr: float) -> float:
    """Loss lost by using ``transferred_lr`` instead of this curve's own optimum (local quadratic, >= 0)."""
    lrs, losses = np.asarray(lrs, float), np.asarray(losses, float)
    ok = np.isfinite(losses)
    x, y = np.log2(lrs[ok]), losses[ok]
    xs = np.unique(np.round(x, 9))
    ys = np.array([y[np.isclose(x, v)].mean() for v in xs])
    opt = optimum(2.0 ** xs, ys)
    t = np.log2(transferred_lr)
    j = int(np.argmin(np.abs(xs - t)))
    lo, hi = max(0, j - 1), min(len(xs), j + 2)
    if hi - lo == 3:
        a, b, c = np.polyfit(xs[lo:hi], ys[lo:hi], 2)
        at_t = np.polyval([a, b, c], t) if a > 0 else np.interp(t, xs, ys)
    else:
        at_t = np.interp(t, xs, ys)
    return float(max(0.0, at_t - opt.loss))


def analyze_sweep(df, size_col: str = "width", lr_col: str = "lr", loss_col: str = "val_loss",
                  seed_col: Optional[str] = "seed", base_size: Optional[float] = None):
    """Per-size optima, drift and regret for a pandas DataFrame sweep. Returns (per_size_table, summary_dict).

    Seeds are averaged per learning rate before fitting (as in the paper); per-seed drifts are reported too.
    """
    import pandas as pd

    sizes = sorted(df[size_col].unique())
    base = base_size if base_size is not None else sizes[0]
    rows = []
    for s in sizes:
        g = df[df[size_col] == s]
        o = optimum(g[lr_col], g[loss_col])
        rows.append(dict(size=s, opt_log2_lr=o.log2_lr, opt_loss=o.loss, at_edge=o.at_edge))
    table = pd.DataFrame(rows)
    base_lr = 2.0 ** float(table.loc[table["size"] == base, "opt_log2_lr"].iloc[0])
    table["regret"] = [regret(df.loc[df[size_col] == s, lr_col], df.loc[df[size_col] == s, loss_col], base_lr)
                       for s in sizes]
    usable = table[~table.at_edge]
    d = drift(usable["size"], usable["opt_log2_lr"]) if len(usable) >= 2 else float("nan")
    per_seed = {}
    if seed_col and seed_col in df:
        for sd, gs in df.groupby(seed_col):
            opts = [(s, optimum(gs.loc[gs[size_col] == s, lr_col], gs.loc[gs[size_col] == s, loss_col]))
                    for s in sizes if (gs[size_col] == s).any()]
            opts = [(s, o) for s, o in opts if not o.at_edge]
            if len(opts) >= 2:
                per_seed[sd] = drift([s for s, _ in opts], [o.log2_lr for _, o in opts])
    summary = dict(drift=d, per_seed_drift=per_seed, mean_regret=float(table["regret"].mean()),
                   worst_regret=float(table["regret"].max()), edge_optima=int(table["at_edge"].sum()),
                   transfers=bool(np.isfinite(d) and abs(d) < DRIFT_OK and table["regret"].mean() < REGRET_OK))
    return table, summary
