"""Regenerate every figure and headline number in the technical report from the raw results.

    python paper/make_figures.py [results/<folder with the latest cumulative run>]

Writes vector PDFs to paper/figures/ and all quoted numbers to paper/numbers.json, so every value in the text can be
traced to a CSV in results/.
"""
import json
import pathlib
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parents[1]
RES = pathlib.Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "results" / "2026-12-13_v7_kaggle_fineweb"
OUT = ROOT / "paper" / "figures"
OUT.mkdir(parents=True, exist_ok=True)
N = {}  # numbers quoted in the paper

# ---- style: one colour per method (fixed order), one blue ramp for model size ----
BLUE, ORANGE, TEAL, PURPLE, GREY = "#257de0", "#f47230", "#00a383", "#6a4ce2", "#8a8a8a"
RAMP = ["#a9cdf6", "#6aabf1", "#338ced", "#1b64be", "#0e3d7e"]
plt.rcParams.update({
    "font.family": "serif", "mathtext.fontset": "cm", "font.size": 8.5, "axes.titlesize": 9, "axes.labelsize": 8.5,
    "legend.fontsize": 7, "xtick.labelsize": 7.5, "ytick.labelsize": 7.5, "axes.spines.top": False,
    "axes.spines.right": False, "axes.grid": True, "grid.color": "#e9e9e9", "grid.linewidth": 0.6,
    "lines.linewidth": 1.4, "lines.markersize": 4, "legend.frameon": False, "savefig.bbox": "tight", "pdf.fonttype": 42,
    "figure.constrained_layout.use": True,
})
W1, W2 = 3.3, 6.75  # inches: half and full text width


def save(fig, name):
    fig.savefig(OUT / f"{name}.pdf")
    fig.savefig(OUT / f"{name}.png", dpi=200)
    plt.close(fig)


def optimum(df, col="val_loss"):
    """Best log2 LR: quadratic fit through the grid minimum and its neighbours (as in the notebook)."""
    g = df.groupby("lr")[col].mean().dropna().sort_index()
    x, y = np.log2(g.index.values), g.values
    i = int(np.argmin(y)); edge = i in (0, len(x) - 1)
    if 0 < i < len(x) - 1:
        a, b, c = np.polyfit(x[i - 1:i + 2], y[i - 1:i + 2], 2)
        if a > 0:
            xs = -b / (2 * a)
            if x[i - 1] <= xs <= x[i + 1]:
                return xs, float(np.polyval([a, b, c], xs)), edge
    return x[i], y[i], edge


def logx(ax, ticks):
    ax.set_xscale("log", base=2); ax.set_xticks(ticks, [f"{t:,}" for t in ticks]); ax.minorticks_off()


sw = pd.read_csv(RES / "sweeps.csv")
dfw, dfd = sw[sw.sweep == "width"], sw[sw.sweep == "depth"]

# ======================================================================= Fig 1: coordinate check
cc = pd.read_csv(RES / "coord_check.csv"); last = cc[cc.step == cc.step.max()]
q = "residual stream (pre ln_f)"
fig, axes = plt.subplots(1, 2, figsize=(W2, 2.3))
for ax, axis, items in [(axes[0], "width", [("SP + Muon", "standard param. + Muon", GREY, "s"),
                                            ("CompleteP + Muon (adam_table)", "CompleteP + Muon", BLUE, "o")]),
                        (axes[1], "depth", [("μP only (α=0)", r"$\mu$P only ($\alpha=0$)", GREY, "s"),
                                            ("CompleteP α=0.5", r"CompleteP $\alpha=\frac{1}{2}$", ORANGE, "^"),
                                            ("CompleteP α=1", r"CompleteP $\alpha=1$", BLUE, "o")])]:
    for v, lab, c, m in items:
        d = last[(last.axis == axis) & (last.variant == v)].sort_values("size")
        ax.plot(d["size"], d[q], marker=m, color=c, label=lab)
        N[f"coord_{axis}_{v}"] = float(np.polyfit(np.log2(d["size"]), np.log2(d[q]), 1)[0])
    logx(ax, sorted(last[last.axis == axis]["size"].unique())); ax.set_yscale("log")
    ax.set(xlabel=axis, ylabel=r"mean $|h|$, residual stream" if axis == "width" else "")
    ax.legend()
axes[0].set_title("(a) width (depth 2)"); axes[1].set_title("(b) depth (width 128)")
save(fig, "fig1_coord_check")

# ======================================================================= Fig 2: width transfer
fig, axes = plt.subplots(1, 3, figsize=(W2, 2.35), gridspec_kw=dict(width_ratios=[1, 1, 1.1]))
for ax, v, title in [(axes[0], "CompleteP + Muon (adam_table)", "(a) CompleteP + Muon"),
                     (axes[1], "SP + Muon", "(b) no $\\mu$P + Muon")]:
    d = dfw[dfw.variant == v]; sizes = sorted(d["size"].unique())
    cols = RAMP[-len(sizes):] if len(sizes) < len(RAMP) else RAMP
    for s_, c in zip(sizes, cols):
        g = d[d["size"] == s_].groupby("lr")["val_loss"].mean().sort_index()
        ax.plot(np.log2(g.index), g.values, marker="o", ms=2.5, color=c, label=f"width {s_}")
        x, y, _ = optimum(d[d["size"] == s_]); ax.plot([x], [y], marker="*", ms=8, color=c, mec="white", mew=0.5, zorder=5)
    fin = d["val_loss"].dropna(); ax.set_ylim(fin.min() - 0.05, min(fin.min() + 0.9, fin.quantile(0.9)))
    ax.set(xlabel=r"$\log_2$ base learning rate", title=title); ax.legend(loc="upper right")
axes[0].set_ylabel("validation loss")
ax = axes[2]
lab = {"CompleteP + Muon (adam_table)": ("Muon, 1/$m_d$ rule", BLUE, "o", "-"),
       "CompleteP + Muon (spectral)": ("Muon, 1/$\\sqrt{m_d}$ rule", TEAL, "D", "--"),
       "SP + Muon": ("Muon, no $\\mu$P", GREY, "s", ":"),
       "CompleteP + AdamW (control)": ("AdamW (control)", PURPLE, "^", "-.")}
for v, (l, c, m, ls) in lab.items():
    d = dfw[dfw.variant == v]; sizes = sorted(d["size"].unique())
    o = [optimum(d[d["size"] == s_])[0] for s_ in sizes]
    ax.plot(sizes, o, marker=m, ls=ls, color=c, label=l)
    N[f"width_opt_{v}"] = dict(zip(map(int, sizes), map(float, o)))
logx(ax, [128, 256, 512, 1024]); ax.set(xlabel="width", ylabel=r"optimal $\log_2$ LR", title="(c) optimal LR vs width")
ax.set_ylim(-8.7, -5.05); ax.legend(loc="lower right", fontsize=6.5)
save(fig, "fig2_width_transfer")

# width metrics
sumw = pd.read_csv(RES / "summary_width.csv", index_col=0)
N["summary_width"] = sumw.to_dict(orient="index")
rule = pd.read_csv(RES / "h2b_rule_seeds.csv")
N["h2b"] = rule[["variant", "seed", "drift", "implied_exponent"]].to_dict(orient="records")

# ======================================================================= Fig 3: depth transfer (per seed)
ds = pd.read_csv(RES / "depth_seeds.csv")
fig, axes = plt.subplots(1, 2, figsize=(W2, 2.35))
ax = axes[0]
dlab = {"μP only (α=0) + Muon": (r"$\mu$P only ($\alpha=0$)", GREY, "s", ":"),
        "CompleteP α=0.5 + Muon": (r"CompleteP $\alpha=\frac{1}{2}$", ORANGE, "^", "--"),
        "CompleteP α=1 + Muon": (r"CompleteP $\alpha=1$", BLUE, "o", "-")}
for v, (l, c, m, ls) in dlab.items():
    for _, r in ds[ds.variant == v].iterrows():
        dd = [d for d in [2, 3, 4, 8, 16, 32] if f"opt@L{d}" in r and np.isfinite(r[f"opt@L{d}"])]
        ax.plot(dd, [r[f"opt@L{d}"] for d in dd], marker=m, ls=ls, color=c, alpha=0.9 if r.seed == 0 else 0.5,
                label=l if r.seed == 0 else None)
ax.axvspan(1.8, 3.6, color="#f2f2f2", zorder=0)
logx(ax, [2, 4, 8, 16, 32]); ax.set(xlabel="depth (layers)", ylabel=r"optimal $\log_2$ LR", title="(a) optimal LR vs depth (2 seeds)")
ax.legend(loc="lower right")
N["depth_seeds"] = ds.to_dict(orient="records")
lz = pd.read_csv(RES / "laziness.csv")
ax = axes[1]
llab = {"CompleteP α=0.5 + Muon": (r"Muon, $\alpha=\frac{1}{2}$", ORANGE, "^", "--"),
        "CompleteP α=1 + Muon": (r"Muon, $\alpha=1$", BLUE, "o", "-"),
        "CompleteP α=1 + AdamW (control)": (r"AdamW, $\alpha=1$", PURPLE, "s", "-.")}
for v, (l, c, m, ls) in llab.items():
    g = lz[lz.variant == v].groupby("depth")["rel_change"].mean()
    k = float(np.polyfit(np.log2(g.index), np.log2(g.values), 1)[0]); N[f"lazy_slope_{v}"] = k
    ax.plot(g.index, g.values, marker=m, ls=ls, color=c, label=f"{l}: $\\propto L^{{{k:+.2f}}}$")
logx(ax, [2, 4, 8, 16, 32]); ax.set_yscale("log")
ax.set(xlabel="depth (layers)", ylabel=r"$\|\Delta f_\ell\| / \|f_\ell(\theta_0)\|$", title="(b) per-block change during training")
ax.legend(loc="lower left")
save(fig, "fig3_depth")
sumd = pd.read_csv(RES / "summary_depth.csv", index_col=0); N["summary_depth"] = sumd.to_dict(orient="index")

# ======================================================================= Fig 4: training length (headline)
e1 = pd.read_csv(RES / "e1_exponents.csv")
fig, axes = plt.subplots(1, 3, figsize=(W2, 2.35))
ax = axes[0]
rl = {"Muon-paper rule (1/m_d)": ("1/$m_d$ rule", BLUE, "o", "-"), "spectral rule (1/√m_d)": ("1/$\\sqrt{m_d}$ rule", TEAL, "D", "--")}
for i, (r, (l, c, m, ls)) in enumerate(rl.items()):
    d = e1[(e1.rule == r) & ~e1.edge]
    ax.scatter(d.steps * (1 + 0.035 * (i - 0.5)), d.drift, color=c, marker=m, s=14, alpha=0.55, lw=0)
    g = d.groupby("steps")["drift"].agg(["mean", "std", "count"])
    se = (g["std"] / np.sqrt(g["count"])).fillna(0)
    ax.errorbar(g.index, g["mean"], yerr=2 * se, color=c, marker=m, ls=ls, capsize=2.5, label=l)
    N[f"e1_{r}"] = g.reset_index().to_dict(orient="records")
ax.axhline(0, color="#999", lw=0.8); ax.axhspan(-0.25, 0.25, color="#f4f4f4", zorder=0)
logx(ax, [1000, 4000, 8000]); ax.set(xlabel="training steps", ylabel="drift (octaves / width doubling)",
                                     title="(a) width drift, widths 128–512")
ax.legend(loc="lower right", fontsize=6.5)
# within-rule fixed-effect slope
def within(d):
    rules = sorted(d.rule.unique())
    A = np.column_stack([np.log2(d.steps.values)] + [(d.rule == r).astype(float).values for r in rules]); y = d.drift.values
    c, *_ = np.linalg.lstsq(A, y, rcond=None); s2 = ((y - A @ c) ** 2).sum() / (len(y) - A.shape[1])
    return float(c[0]), float(np.sqrt(s2 * np.linalg.inv(A.T @ A)[0, 0])), len(y)
ok = e1[~e1.edge]
N["e1_within_1k4k"] = within(ok[ok.steps <= 4000]); N["e1_within_all"] = within(ok)
for r in rl:
    g = ok[ok.rule == r].groupby("steps")["drift"].agg(["mean", "std", "count"])
    a, b = g.loc[1000], g.loc[4000]; se = np.sqrt(a["std"] ** 2 / a["count"] + b["std"] ** 2 / b["count"])
    N[f"e1_shift_1k4k_{r}"] = (float(b["mean"] - a["mean"]), float(se))
ax = axes[1]
# optimal LR vs training length at the base width (both rules identical there)
hz = pd.read_csv(RES / "e1all_runs.csv")
base = hz[(hz.width == 128)]
rows = []
for (st, sd), g in base.groupby(["steps", "seed"]):
    rows.append(dict(steps=st, seed=sd, opt=optimum(g)[0]))
ob = pd.DataFrame(rows).groupby("steps")["opt"].agg(["mean", "std", "count"])
ax.errorbar(ob.index, ob["mean"], yerr=2 * (ob["std"] / np.sqrt(ob["count"])).fillna(0), marker="o", color=BLUE, capsize=2.5)
xs = np.log2(ob.index.values); k = np.polyfit(xs, ob["mean"].values, 1)[0]; N["lr_vs_steps_slope"] = float(k)
N["opt_lr_by_steps_w128"] = ob.reset_index().to_dict(orient="records")
logx(ax, [1000, 4000, 11000]); ax.set(xlabel="training steps", ylabel=r"optimal $\log_2$ LR, width 128",
                                      title="(b) optimal LR vs steps")
# (c) best loss reached by each rule after tuning: spectral minus Muon-paper, paired by seed
ax = axes[2]
rows = []
for (r, st, w, sd), g in hz.groupby(["rule", "steps", "width", "seed"]):
    o, l, e = optimum(g); rows.append(dict(rule=r, steps=st, width=w, seed=sd, loss=l, edge=e))
tl = pd.DataFrame(rows); N["e1_edge_cells"] = int(tl.edge.sum())
pv = tl.pivot_table(index=["steps", "width", "seed"], columns="rule", values="loss")
dl = (pv["spectral rule (1/√m_d)"] - pv["Muon-paper rule (1/m_d)"]).dropna().rename("d").reset_index()
# widths 1024 at 1k come from the rule-comparison sweeps (2 seeds)
h2 = pd.read_csv(RES / "h2b_rule_seeds.csv") if (RES / "h2b_rule_seeds.csv").exists() else None
for j, w in enumerate([256, 512]):
    d = dl[dl.width == w]; c = [RAMP[1], RAMP[3]][j]
    ax.scatter(d.steps * (1 + 0.04 * (j - 0.5)), d.d, color=c, s=12, alpha=0.6, lw=0)
    g = d.groupby("steps")["d"].mean(); ax.plot(g.index, g.values, marker="o", color=c, label=f"width {w}")
    N[f"rule_loss_diff_w{w}"] = d.groupby("steps")["d"].agg(["mean", "std", "count", "max"]).reset_index().to_dict(orient="records")
ax.axhline(0, color="#999", lw=0.8)
logx(ax, [1000, 4000, 11000]); ax.set(xlabel="training steps", ylabel=r"$\Delta$ tuned loss (spectral $-$ 1/$m_d$)",
                                      title="(c) tuned loss, rule vs rule")
ax.legend(loc="upper right", fontsize=6.5)
save(fig, "fig4_training_length")

# ---- E3: weight-decay coupling (table numbers)
ind = pd.read_csv(RES / "e3_runs.csv").assign(wd="indep")
cp = hz[hz.steps == 1000].assign(wd="coupled")[list(ind.columns)]
e3 = []
for (r, wd, w, sd), g in pd.concat([ind, cp]).groupby(["rule", "wd", "width", "seed"]):
    o, l, e = optimum(g); e3.append(dict(rule=r, wd=wd, width=w, seed=sd, opt=o, loss=l, edge=e))
e3 = pd.DataFrame(e3)
for (r, wd), g in e3.groupby(["rule", "wd"]):
    dr = [float(np.polyfit(np.log2(x.width / 128), x.opt, 1)[0]) for _, x in g.groupby("seed")]
    N[f"e3_{r}_{wd}"] = dict(drift=float(np.mean(dr)), per_seed=dr, loss512=float(g[g.width == 512].loss.mean()), edges=int(g.edge.sum()))

# ======================================================================= Fig 5: target + NorMuon depth
fig, axes = plt.subplots(1, 2, figsize=(W2, 2.3))
ax = axes[0]
recs = [json.loads(l) for l in open(RES / "cache.jsonl")]
tg = [(np.log2(r["spec"]["lr"]), r["result"]["val_loss"]) for r in recs
      if r["spec"]["width"] == 512 and r["spec"]["depth"] == 16 and r["spec"]["steps"] == 2000
      and r["spec"].get("mv", "muon") == "muon" and r["spec"].get("opt", "muon") == "muon" and r["spec"].get("param", "completep") == "completep"]
# the same configuration ran in two Kaggle sessions (LRs differ by ~0.001 octave): merge near-duplicates
tgd = pd.DataFrame(tg, columns=["l2", "loss"]).assign(k=lambda d: d.l2.round(1)).groupby("k").agg(l2=("l2", "mean"), loss=("loss", "mean"))
tg = list(zip(tgd.l2.values, tgd.loss.values))
N["target_muon"] = tg
ax.plot([t[0] for t in tg], [t[1] for t in tg], marker="o", color=BLUE)
eta_star = -5.83
for t in tg:
    if abs(t[0] - eta_star) < 0.05: ax.plot([t[0]], [t[1]], marker="*", ms=10, color=BLUE, mec="white", zorder=5)
ax.set(xlabel=r"$\log_2$ base learning rate", ylabel="validation loss", title="(a) 512w×16L target (LR from 128w×2L)")
ax = axes[1]
e2 = pd.read_csv(RES / "e2_summary.csv")
ax.errorbar(e2.depth, e2["diff"], yerr=2 * e2["se"], marker="o", color=ORANGE, capsize=3, label="NorMuon − Muon (each tuned)")
ax.axhline(0, color="#999", lw=0.8)
logx(ax, [4, 8, 16, 32]); ax.set(xlabel="depth (width 256, 1k steps)", ylabel="best val. loss difference (±2 SE)",
                                 title="(b) NorMuon vs Muon across depth")
ax.legend(loc="upper right")
N["e2"] = e2.to_dict(orient="records")
save(fig, "fig5_target_normuon")

# ======================================================================= appendix figure: AdamW tuning + H9
at = pd.read_csv(RES / "adamw_tuning.csv"); h9 = pd.read_csv(RES / "h9_summary.csv")
N["adamw_tuning"] = at.groupby(["warmup", "beta2"])["val_loss"].min().reset_index().to_dict(orient="records")
N["h9"] = h9.to_dict(orient="records")
N["challengers"] = pd.read_csv(RES / "challengers_summary.csv").to_dict(orient="records")
N["telescope"] = pd.read_csv(RES / "telescope.csv").dropna().sort_values("val_loss").groupby("level").head(1).to_dict(orient="records")
fig, axes = plt.subplots(1, 2, figsize=(W2, 2.3))
ax = axes[0]
for i, ((w, b), g) in enumerate(at.groupby(["warmup", "beta2"])):
    g = g.sort_values("lr"); ax.plot(np.log2(g.lr), g.val_loss, marker="os^D"[i], color=[GREY, TEAL, ORANGE, PURPLE][i], label=f"warmup {w}, $\\beta_2$ {b}")
ax.set_ylim(at.val_loss.min() - 0.05, at.val_loss.min() + 0.9)
ax.set(xlabel=r"$\log_2$ LR", ylabel="validation loss", title="(a) AdamW baseline tuning (128w×4L)"); ax.legend()
ax = axes[1]
z = pd.read_csv(RES / "h9_runs.csv")
for i, st in enumerate(sorted(z.steps.unique())):
    for j, v in enumerate(["Muon (baseline)", "NorMuon"]):
        g = z[(z.steps == st) & (z.variant == v)].groupby("lr")["val_loss"].mean().sort_index()
        ax.plot(np.log2(g.index), g.values, marker="os"[j], ls=["-", "--"][j], color=[BLUE, ORANGE][j], alpha=[0.55, 1][i],
                label=f"{v.split(' (')[0]}, {st:,} steps")
ax.set(xlabel=r"$\log_2$ LR", ylabel="validation loss (mean of seeds)", title="(b) NorMuon vs Muon, 256w×8L"); ax.legend(fontsize=6)
save(fig, "figA1_adamw_h9")

json.dump(N, open(ROOT / "paper" / "numbers.json", "w"), indent=1, default=float)
print("figures:", sorted(p.name for p in OUT.glob("*.pdf")))
print("e1 within-rule:", N["e1_within_1k4k"], N["e1_within_all"], "lr slope", N["lr_vs_steps_slope"])
print("target:", N["target_muon"])
