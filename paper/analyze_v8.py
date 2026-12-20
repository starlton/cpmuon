"""Re-analysis of the v8 TabFormer runs: the registered metric (held-out users) and an exploratory one (training
users' windows, mostly unseen during training). Writes paper/v8_numbers.json and paper/figures/fig7_tabformer.*

    python paper/analyze_v8.py [results/2026-12-19_v8_kaggle_tabformer]
"""
import json
import math
import pathlib
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import cpmuon  # noqa: E402

RES = pathlib.Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "results" / "2026-12-19_v8_kaggle_tabformer"
runs = pd.read_csv(RES / "runs_all.csv")
W = runs[runs.depth == 4].dropna(subset=["train_loss"])
METRICS = {"val_loss": "held-out users (registered)", "train_loss": "training users' windows (exploratory)"}
N = {}

# 1. resolution: loss rise for one octave from the best grid point vs seed-to-seed noise at the same LR
for m in METRICS:
    rises = []
    for _, g in W.groupby(["rule", "width", "steps", "seed"]):
        x, y = np.log2(g.lr.values), g[m].values
        b = int(np.argmin(y))
        rises += [abs(y[np.isclose(x, x[b] + dx)][0] - y[b]) for dx in (-1, 1) if np.isclose(x, x[b] + dx).any()]
    p = W.pivot_table(index=["rule", "width", "steps", "lr"], columns="seed", values=m).dropna()
    N[f"resolution_{m}"] = dict(octave_rise_median=float(np.median(rises)), seed_diff_median=float((p[0] - p[1]).abs().median()),
                               seed_diff_p90=float((p[0] - p[1]).abs().quantile(0.9)))

# 2. per-seed width drift by length, both rules, both metrics
rows = []
for m in METRICS:
    for (rule, t, sd), g in W.groupby(["rule", "steps", "seed"]):
        oo = [(w, cpmuon.optimum(gw.lr, gw[m])) for w, gw in g.groupby("width")]
        ok = [(w, o.log2_lr) for w, o in oo if not o.at_edge]
        rows.append(dict(metric=m, rule=rule, steps=int(t), seed=int(sd), n_widths=len(ok),
                         drift=cpmuon.drift(*zip(*ok)) if len(ok) >= 3 or (len(ok) == 2 and t == 16000) else np.nan))
DR = pd.DataFrame(rows)
N["per_seed_drift"] = DR.dropna().to_dict(orient="records")

# 3. law fits on both metrics, and the anchored FineWeb law's error
fw = {k: cpmuon.TransferLaw.from_dict(v) for k, v in json.load(open(ROOT / "paper" / "law.json")).items()}
for m in METRICS:
    for rule in ("mup", "spectral"):
        sub = W[W.rule == rule].assign(val_loss=W[W.rule == rule][m])
        L = cpmuon.TransferLaw.fit(sub, rule=rule, source=f"TabFormer v8, {m}")
        g0 = sub[(sub.width == 128) & (sub.steps == 1000)]
        La = fw[rule].anchored(128, 1000, cpmuon.optimum(g0.lr, g0.val_loss).log2_lr)
        cells = [c for c in cpmuon.TransferLaw.optima(sub) if not c["at_edge"] and not (c["width"] == 128 and c["steps"] == 1000)]
        err = [c["opt_log2_lr"] - La.predict_log2_lr(c["width"], c["steps"]) for c in cells]
        N[f"law_{m}_{rule}"] = dict(**{k: getattr(L, k) for k in "abqds"}, se=L.se(), rmse=L.rmse, n=L.n_cells,
                                   anchored_fineweb_rmse=float(np.sqrt(np.mean(np.square(err)))), anchored_n=len(err))

# 4. generalization gap (best LR per cell, 1/m rule) and tuned-loss gap between rules
best = W.loc[W.groupby(["rule", "width", "steps", "seed"]).val_loss.idxmin()]
best = best[best.rule == "mup"].assign(gap=lambda d: d.val_loss - d.train_loss)
N["user_gap"] = best.groupby(["steps", "width"])[["val_loss", "train_loss", "gap"]].mean().reset_index().to_dict(orient="records")
gaps = []
for (t, w, sd), g in W[W.width > 128].groupby(["steps", "width", "seed"]):
    if g.rule.nunique() == 2:
        lo = {r: cpmuon.optimum(gg.lr, gg.train_loss).loss for r, gg in g.groupby("rule")}
        gaps.append(dict(steps=int(t), width=int(w), seed=int(sd), gap=lo["spectral"] - lo["mup"]))
N["rule_gap_train_users"] = gaps

# 5. depth
dd = runs[(runs.width == 128) & (runs.steps == 1000) & (runs.rule == "mup")].dropna(subset=["train_loss"])
for m in METRICS:
    oo = [(k, cpmuon.optimum(g.lr, g[m])) for k, g in dd.groupby("depth")]
    N[f"depth_{m}"] = dict(optima={int(k): o.log2_lr for k, o in oo}, drift=cpmuon.drift([k for k, _ in oo], [o.log2_lr for _, o in oo]))

# 6. probe, read from the cache directly
pr = []
for line in open(RES / "cache.jsonl"):
    r = json.loads(line)
    if r["spec"].get("kind") == "probe" and r["result"].get("probe"):
        pr.append(dict(steps=r["spec"]["steps"], log2_lr=round(math.log2(r["spec"]["lr"]), 2) if r["spec"]["steps"] else None,
                       val_loss=r["result"]["val_loss"], **r["result"]["probe"]))
N["probe"] = sorted(pr, key=lambda d: (d["steps"], d["log2_lr"] or 0))
pd.DataFrame(N["probe"]).to_csv(RES / "probe_from_cache.csv", index=False)
json.dump(N, open(ROOT / "paper" / "v8_numbers.json", "w"), indent=1, default=float)

# figure
plt.rcParams.update({"font.family": "serif", "font.size": 8.5, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": "#e9e9e9", "legend.frameon": False, "figure.constrained_layout.use": True})
fig, axes = plt.subplots(1, 3, figsize=(6.75, 2.35))
ax = axes[0]
g = W[(W.rule == "mup") & (W.width == 256) & (W.steps == 4000)]
for m, c, lab in (("val_loss", "#f47230", "held-out users"), ("train_loss", "#257de0", "training users")):
    s = g.groupby("lr")[m].mean()
    ax.plot(np.log2(s.index), s.values, marker="o", color=c, label=lab)
ax.set(xlabel=r"$\log_2$ base LR", ylabel="loss", title="(a) 256w, 4k steps: flat in LR")
ax.legend(fontsize=6.5)
ax = axes[1]
for (m, rule), dfm in DR.dropna().groupby(["metric", "rule"]):
    col = "#257de0" if rule == "mup" else "#00a383"
    mk = "o" if m == "train_loss" else "x"
    jit = {"mup": 0.97, "spectral": 1.03}[rule]
    ax.scatter(dfm.steps * jit, dfm.drift, color=col, marker=mk, s=16 if mk == "o" else 18, lw=1,
               label=f"{'1/$m$' if rule == 'mup' else '1/$\\sqrt{m}$'}, {'train users' if m == 'train_loss' else 'held-out'}")
ax.axhline(0, color="#999", lw=0.8)
ax.axhspan(-0.25, 0.25, color="#eef4fb", zorder=0)
ax.set_xscale("log", base=2)
ax.set_xticks([1000, 4000, 16000], ["1k", "4k", "16k"])
ax.minorticks_off()
ax.set(xlabel="training steps", ylabel="width drift, per seed", title="(b) width drift", ylim=(-1.2, 1.2))
ax.legend(fontsize=5.5, loc="lower left")
ax = axes[2]
ug = pd.DataFrame(N["user_gap"])
for i, (w, gw) in enumerate(ug.groupby("width")):
    ax.plot(gw.steps, gw.gap, marker="o", color=["#a9cdf6", "#6aabf1", "#1b64be", "#0e3d7e"][i], label=f"width {int(w)}")
ax.set_xscale("log", base=2)
ax.set_xticks([1000, 4000, 16000], ["1k", "4k", "16k"])
ax.minorticks_off()
ax.set(xlabel="training steps", ylabel="held-out minus train-user loss", title="(c) user memorization")
ax.legend(fontsize=6.5)
fig.savefig(ROOT / "paper" / "figures" / "fig7_tabformer.pdf")
fig.savefig(ROOT / "paper" / "figures" / "fig7_tabformer.png", dpi=200)
print(json.dumps({k: v for k, v in N.items() if k.startswith(("resolution", "law_", "depth"))}, indent=1, default=lambda x: round(float(x), 3)))
