# %% [markdown]
# ## 2. Data: IBM TabFormer credit-card transactions
# 24.4M synthetic transactions from 2,000 users (Altman, 2019). Each transaction becomes 8 field tokens; a 128-token
# window is 16 consecutive transactions of one user. Users with id % 10 == 0 are held out (validation loss and the fraud
# probe). The fraud label is never an input.

# %%
SEARCH = ["/kaggle/input"] if ON_KAGGLE else []
DATA_ROOT = os.path.abspath(os.path.join(ROOT, "data"))
common.DATA_ROOT = DATA_ROOT
csv = tfm_data.find_csv(SEARCH)
data_id_guess = f"tabformer_{tfm_data.VERSION}" + (f"_u{P['max_users']}" if P["max_users"] else "")
have_prepared = os.path.exists(os.path.join(DATA_ROOT, data_id_guess, "meta.json")) or \
    bool(glob.glob(os.path.join("/kaggle/input", "**", data_id_guess, "meta.json"), recursive=True)) if ON_KAGGLE else \
    os.path.exists(os.path.join(DATA_ROOT, data_id_guess, "meta.json"))
if csv is None and not have_prepared:
    errors = []
    try:                                   # Kaggle's own downloader (needs Internet on; no API key needed on Kaggle)
        import kagglehub
        path = kagglehub.dataset_download("ealtman2019/credit-card-transactions")
        csv = tfm_data.find_csv([path])
    except Exception as e:
        errors.append(f"kagglehub: {type(e).__name__}: {e}")
    if csv is None:
        try:                               # IBM's GitHub copy (often over its Git LFS bandwidth limit)
            csv = tfm_data.download_csv(os.path.join(ROOT, "raw"))
        except Exception as e:
            errors.append(f"GitHub: {type(e).__name__}: {e}")
    if csv is None:
        raise RuntimeError("TabFormer data not found. On Kaggle: Add Input -> Datasets -> search 'credit card transactions' "
                           "-> add 'Credit Card Transactions' by ealtman2019, then run again. Tried: " + " | ".join(errors))
DATA_ID, META = tfm_data.prepare(csv, DATA_ROOT, max_users=P["max_users"], search_dirs=SEARCH)
VOCAB, F = META["vocab"], META["fields_per_txn"]
tok_per_step = P["batch_size"] * P["block_size"]
longest = max(b[0] for b in P["horizon_blocks"]) * P["step_unit"] * tok_per_step
print(f"{DATA_ID}: {META['n_train_txn']:,} train / {META['n_val_txn']:,} val transactions "
      f"({META['n_train_users']} / {META['n_val_users']} users), vocab {VOCAB}, fraud {META['fraud_train']:,} / {META['fraud_val']:,}")
print(f"longest run sees {longest/1e6:.0f}M tokens = {longest / META['n_train']:.2f} of one epoch")
display(pd.DataFrame([dict(field=f, tokens=META["field_sizes"][f], first_id=META["field_offsets"][f]) for f in META["fields"]]))
D0 = common.load_data(DATA_ID)
print("first training transaction, decoded:", tfm_data.decode(D0["train"][:F], META))

# %% [markdown]
# ## 3. Runner, law and registered predictions

# %%
COMMON = dict({k: P[k] for k in ("block_size", "batch_size", "head_dim", "eval_iters", "base_width", "base_depth")}, data=DATA_ID)

def spec(width, depth, lr, steps, **kw):
    return dict(COMMON, width=int(width), depth=int(depth), lr=float(lr), steps=int(steps), **kw)

N_WORKERS = int(os.environ.get("CPM_WORKERS", 0)) or max(1, N_GPU)
DEVICES = [f"cuda:{i}" for i in range(N_GPU)] if N_GPU else ["cpu"] * N_WORKERS
# any .jsonl under the inputs is read as a run cache (lines that are not runs are skipped), whatever the file is called
extra = sorted(glob.glob("/kaggle/input/**/*.jsonl", recursive=True)) if ON_KAGGLE else []
runner = jobs.Runner(f"{OUT}/cache.jsonl", DEVICES, extra_caches=extra)
print(f"input caches: {extra or 'none'}")
if extra and not runner.cache:
    print("WARNING: cache files were attached but contained no usable runs; everything will be trained from scratch")
common.set_device(DEVICES[0])

LAWS_FW = {r: dataclasses.replace(cpmuon.TransferLaw.from_dict(d), base_width=P["base_width"])
           for r, d in json.load(open("law_fineweb.json")).items()}
PRED = json.load(open("predictions_tabformer.json"))
print(LAWS_FW["mup"].summary())
display(pd.DataFrame(PRED["predictions"])[["id", "claim", "test"]])

def lr_grid(center, half, step):
    return [float(center + k * step) for k in np.arange(-round(half / step), round(half / step) + 1)]

def cell_specs(c):
    kw = dict(rule=c.get("spec_rule", c["rule"]), seed=c["seed"])
    kw.update(c.get("extra", {}))
    return [spec(c["width"], c["depth"], 2.0 ** x, c["steps"], **kw) for x in c["grid"]]

def result_rows(cells):
    rows = []
    for c in cells:
        for s in cell_specs(c):
            r = runner.cache.get(jobs.spec_key(s))
            if r is not None:
                rows.append(dict(rule=c["rule"], width=c["width"], depth=c["depth"], steps=c["steps"], seed=c["seed"],
                                 lr=s["lr"], val_loss=r["val_loss"], train_loss=r.get("train_loss", np.nan),
                                 tag=c.get("tag", "")))
    return pd.DataFrame(rows)

def run_cells(cells, label, extend_rounds=3):
    """Run each cell's LR grid; if a cell's optimum lands on an edge, add two points beyond it and run again."""
    for rnd in range(extend_rounds + 1):
        specs = [s for c in cells for s in cell_specs(c)]
        if rnd == 0:
            est = runner.estimate(specs)
            print(f"[{label}] estimated {est:.2f} h on {len(DEVICES)} worker(s)")
        runner.run(specs, label=f"{label}" + (f" +ext{rnd}" if rnd else ""))
        grew = 0
        for c in cells:
            df = result_rows([c])
            if df.empty or df.val_loss.notna().sum() < 3:
                continue
            o = cpmuon.optimum(df.lr, df.val_loss)
            if o.at_edge and rnd < extend_rounds:
                st = c["grid"][1] - c["grid"][0]
                lo_edge = o.log2_lr <= min(c["grid"]) + 1e-9
                c["grid"] = sorted(c["grid"] + ([min(c["grid"]) - st, min(c["grid"]) - 2 * st] if lo_edge
                                                else [max(c["grid"]) + st, max(c["grid"]) + 2 * st]))
                grew += 1
        if not grew:
            break
        print(f"[{label}] {grew} cell(s) had an edge optimum; extending their grids")
    return result_rows(cells)

def optima_table(df, keys=("rule", "width", "depth", "steps", "seed")):
    if df.empty:                       # e.g. a width that was not run at this training length
        return pd.DataFrame(columns=[*keys, "opt", "loss", "edge"])
    rows = []
    for k, g in df.groupby(list(keys)):
        o = cpmuon.optimum(g.lr, g.val_loss)
        rows.append(dict(zip(keys, k), opt=o.log2_lr, loss=o.loss, edge=o.at_edge))
    return pd.DataFrame(rows)

def seed_avg_optima(df, keys=("rule", "width", "depth", "steps")):
    return optima_table(df, keys)

ALL = []          # every cell, for the final law fit
FIGS = []
def savefig(fig, name, caption=""):
    fig.savefig(f"{OUT}/figures/{name}.png", bbox_inches="tight")
    FIGS.append((name, caption))

# %% [markdown]
# ## 4. Calibration: where is the optimum on this data?
# One wide sweep at the proxy (128w x 4L, 1,000 steps). Its optimum anchors the FineWeb law's level; every later grid
# is centred on the anchored law's prediction, so each later sweep is itself a test of the law.

# %%
U = P["step_unit"]
S = lambda n: int(round(n * U))          # steps in this profile's units (1 on Kaggle)
cal = [dict(rule="mup", width=P["base_width"], depth=P["depth"], steps=S(1000), seed=s,
            grid=P["calib_grid"][:], tag="calib") for s in P["seeds"]]
cal_df = run_cells(cal, "calibration")
ALL += cal
o_cal = cpmuon.optimum(cal_df.lr, cal_df.val_loss)
ANCHOR = o_cal.log2_lr
LAWS = {r: L.anchored(P["base_width"], S(1000), ANCHOR) for r, L in LAWS_FW.items()}
print(f"calibration optimum: 2^{ANCHOR:.2f}" + ("  (EDGE: widen calib_grid)" if o_cal.at_edge else ""))
fig, ax = plt.subplots(figsize=(5, 3.2))
for s, g in cal_df.groupby("seed"):
    g = g.sort_values("lr"); ax.plot(np.log2(g.lr), g.val_loss, marker="o", color=CAT[s % len(CAT)], label=f"seed {s}")
ax.axvline(ANCHOR, color="#999", ls="--"); ax.set(xlabel="log2 base LR", ylabel="val loss", title="Calibration sweep, 128w x 4L, 1k steps")
ax.legend(); savefig(fig, "01_calibration"); plt.show()

# %% [markdown]
# ## 5. Coordinate check (width and depth)

# %%
def build_for(width, depth, param):
    def build(size):
        w, d = (size, depth) if width is None else (width, size)
        s = spec(w, d, 2 ** -6, 1, param=param)
        model = tfm_train.make_model(dict(tfm_train.DEFAULTS, **s)).to(common.DEVICE)
        return model, cpmuon.make_optimizer(model, model.scaling, lr=2 ** -6)
    return build

gen = torch.Generator().manual_seed(77)
cc_batches = [common.get_batch(DATA_ID, "train", 16, P["block_size"], gen) for _ in range(10)]
cc = {}
for name, w, d, param, sizes in [("width, CompleteP", None, 2, "completep", P["coord_widths"]),
                                 ("width, SP", None, 2, "sp", P["coord_widths"]),
                                 ("depth, CompleteP", P["base_width"], None, "completep", P["coord_depths"]),
                                 ("depth, muP only", P["base_width"], None, "mup", P["coord_depths"])]:
    recs = cpmuon.coord_check(build_for(w, d, param), sizes, lambda i: cc_batches[i], steps=10)
    cc[name] = (sizes, recs, cpmuon.growth_exponents(recs)["residual stream"])
fig, axes = plt.subplots(1, 2, figsize=(9, 3.2))
for ax, axis in zip(axes, ("width", "depth")):
    for i, (name, (sizes, recs, k)) in enumerate([(n, v) for n, v in cc.items() if n.startswith(axis)]):
        v = [np.mean([r["value"] for r in recs if r["size"] == s and r["label"] == "residual stream" and r["step"] == 9]) for s in sizes]
        ax.plot(sizes, v, marker="o", color=CAT[i], label=f"{name.split(', ')[1]} (exp {k:+.2f})")
    ax.set_xscale("log", base=2); ax.set_yscale("log"); ax.set(xlabel=axis, ylabel="mean |residual| after 9 updates"); ax.legend()
savefig(fig, "02_coord_check"); plt.show()
COORD = {k: v[2] for k, v in cc.items()}
print({k: round(v, 2) for k, v in COORD.items()})

# %% [markdown]
# ## 6. Width at 1,000 steps: both Muon width rules (P1, P3)

# %%
def law_cells(rule, widths, steps, seeds, half, step=0.5, depth=None, tag=""):
    """One cell per (width, seed), grid centred on the anchored law. At the base width both rules are the same model,
    so the spectral cell runs the 1/m specs (spec_rule) and shares their cache entries."""
    cells, steps = [], int(steps)
    for w in widths:
        for s in (seeds[w] if isinstance(seeds, dict) else seeds):
            center = round(LAWS["mup" if w == P["base_width"] else rule].predict_log2_lr(w, steps) / step) * step
            c = dict(rule=rule, width=w, depth=depth or P["depth"], steps=steps, seed=s, grid=lr_grid(center, half, step), tag=tag)
            if w == P["base_width"]:
                c["spec_rule"] = "mup"
            cells.append(c)
    return cells

w1k = [c for r in ("mup", "spectral") for c in law_cells(r, P["widths"], S(1000), P["seeds"], P["half_1k"], tag="width1k")]
w1k_df = run_cells(w1k, "width @1k")
ALL += w1k

def drift_table(df):
    rows = []
    for (rule, steps), g in df.groupby(["rule", "steps"]):
        opt = seed_avg_optima(g, ("width",))
        ok = opt[~opt.edge]
        per_seed = []
        for sd, gs in g.groupby("seed"):
            os_ = optima_table(gs, ("width",)); os_ = os_[~os_.edge]
            if len(os_) >= 2: per_seed.append(cpmuon.drift(os_.width, os_.opt))
        rows.append(dict(rule=rule, steps=steps, widths=",".join(map(str, sorted(g.width.unique()))),
                         drift=cpmuon.drift(ok.width, ok.opt) if len(ok) >= 2 else np.nan,
                         per_seed=", ".join(f"{d:+.2f}" for d in per_seed), edge_cells=int(opt.edge.sum())))
    return pd.DataFrame(rows)

display(drift_table(w1k_df))
fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.2), sharey=True)
for ax, rule in zip(axes, ("mup", "spectral")):
    g = w1k_df[w1k_df.rule == rule]
    cols = RAMP(len(P["widths"]))
    for i, w in enumerate(P["widths"]):
        m = g[g.width == w].groupby("lr").val_loss.mean()
        ax.plot(np.log2(m.index), m.values, marker="o", color=cols[i], label=f"width {w}")
    ax.set(title=f"{'1/m' if rule == 'mup' else '1/sqrt(m)'} rule, 1k steps", xlabel="log2 base LR")
axes[0].set_ylabel("val loss (mean of seeds)"); axes[0].legend()
savefig(fig, "03_width_1k"); plt.show()

# %% [markdown]
# ## 7. Depth at 1,000 steps: alpha = 1 (P7)

# %%
dcells = []
for d in P["depths"]:
    for s in P["seeds"]:
        center = round(LAWS["mup"].predict_log2_lr(P["base_width"], S(1000)) / 0.5) * 0.5
        dcells.append(dict(rule="mup", width=P["base_width"], depth=d, steps=S(1000), seed=s,
                           grid=lr_grid(center, P["half_1k"], 0.5), tag="depth1k"))
d_df = run_cells(dcells, "depth @1k")
ALL += dcells
dopt = seed_avg_optima(d_df, ("depth",))
DEPTH_DRIFT = cpmuon.drift(dopt[~dopt.edge].depth, dopt[~dopt.edge].opt) if (~dopt.edge).sum() >= 2 else np.nan
display(dopt); print(f"depth drift (alpha=1, from {min(P['depths'])} layers): {DEPTH_DRIFT:+.3f} octaves per doubling")

# %% [markdown]
# ## 8. Training length: 4k, 8k, 16k steps (P1-P6, the law's main test)
# Grids are centred on the anchored FineWeb law. Blocks run in priority order; if the session stops, re-run with this
# output attached and finished runs are skipped.

# %%
HZ = []
for steps, widths_seeds, rules in P["horizon_blocks"]:
    cells = []
    for rule in rules:
        cells += law_cells(rule, list(widths_seeds), S(steps), widths_seeds, P["half_long"], tag=f"h{steps}")
    df_ = run_cells(cells, f"{steps} steps")
    HZ += cells
    ALL += cells
    display(drift_table(df_))

# %% [markdown]
# ## 9. Width 1024 at 1,000 steps (one seed per rule)

# %%
w1024 = [c for r in ("mup", "spectral") for c in law_cells(r, [P["wide"]], S(1000), [0], P["half_wide"], tag="width1k")]
run_cells(w1024, "width 1024")
ALL += w1024

# %% [markdown]
# ## 10. Does pretraining quality show up in fraud detection? (probe)
# A 512w x 8L model trained at the learning rate the law transfers from the proxy (and at half and twice it), plus an
# untrained copy. A logistic-regression probe on held-out users' transaction embeddings predicts "Is Fraud?".

# %%
TW, TD = P["target"]
probe_specs = []
for steps in P["probe_steps"]:
    lr_t = round(LAWS["mup"].predict_log2_lr(TW, S(steps)), 6)   # rounded so the cache key is machine-independent
    for mult in ([-1, 0, 1] if steps == P["probe_steps"][0] else [0]):
        probe_specs.append(spec(TW, TD, 2.0 ** (lr_t + mult), S(steps), kind="probe", rule="mup", seed=0))
probe_specs.append(spec(TW, TD, 2 ** -6, 0, kind="probe", rule="mup", seed=0))
print(f"[probe] estimated {runner.estimate([s for s in probe_specs if s['steps'] > 0]):.2f} h")
runner.run(probe_specs, label="probe")
PROBE = []
def _probe_result(s):
    """By key, else by shape/steps/log2 LR (a recomputed LR can differ in the last float digit between machines)."""
    r = runner.cache.get(jobs.spec_key(s))
    if r is not None:
        return r
    for line in open(runner.cache_path):
        try:
            q = json.loads(line)
        except Exception:
            continue
        t = q["spec"]
        if t.get("kind") == "probe" and (t["width"], t["depth"], t["steps"]) == (s["width"], s["depth"], s["steps"]) \
                and abs(math.log2(t["lr"]) - math.log2(s["lr"])) < 1e-6:
            return q["result"]
    return None
for s in probe_specs:
    r = _probe_result(s)
    if r and r.get("probe"):
        PROBE.append(dict(model=f"{TW}w x {TD}L", steps=s["steps"], log2_lr=round(np.log2(s["lr"]), 2) if s["steps"] else None,
                          val_loss=r["val_loss"], **r["probe"]))
probe_df = pd.DataFrame(PROBE)
display(probe_df)

# %% [markdown]
# ## 11. Fit the law on TabFormer and score the registered predictions

# %%
all_df = result_rows(ALL)
all_df = all_df.drop_duplicates(subset=["rule", "width", "depth", "steps", "seed", "lr"])
w_df = all_df[all_df.depth == P["depth"]]
LAWS_TF = {}
for rule in ("mup", "spectral"):
    sub = w_df[w_df.rule == rule]
    try:
        LAWS_TF[rule] = cpmuon.TransferLaw.fit(sub, base_width=P["base_width"], rule=rule, source="TabFormer v8")
        print(LAWS_TF[rule].summary())
    except ValueError as e:
        print(rule, "law fit skipped:", e)

dt = drift_table(w_df).set_index(["rule", "steps"])
def dget(rule, steps):
    try: return float(dt.loc[(rule, steps), "drift"])
    except KeyError: return np.nan

def tuned_gap(width, steps):
    o = optima_table(w_df[(w_df.width == width) & (w_df.steps == steps)], ("rule", "seed"))
    p = o.pivot(index="seed", columns="rule", values="loss").dropna()
    return float((p["spectral"] - p["mup"]).mean()) if {"mup", "spectral"} <= set(p.columns) and len(p) else np.nan

def law_rmse():
    """Anchored FineWeb law vs every non-edge 1/m optimum except the anchor cell itself (128w, 1k steps)."""
    cells = cpmuon.TransferLaw.optima(w_df[w_df.rule == "mup"])
    errs = [c["opt_log2_lr"] - LAWS["mup"].predict_log2_lr(c["width"], c["steps"]) for c in cells
            if not c["at_edge"] and not (c["width"] == P["base_width"] and c["steps"] == S(1000))]
    return float(np.sqrt(np.mean(np.square(errs)))) if errs else np.nan, len(errs)

lengths = sorted(w_df.steps.unique())
mup_drifts = [dget("mup", t) for t in lengths]
rm, n_rm = law_rmse()
g1, g8 = tuned_gap(P["widths"][-1], S(1000)), tuned_gap(P["widths"][-1], S(8000))
LT = LAWS_TF.get("mup"); LS = LAWS_TF.get("spectral")
def verdict(*vals, test):
    """None (no data) if any input is missing, else the test's truth value."""
    if any(v is None or (isinstance(v, (float, np.floating)) and np.isnan(v)) for v in vals):
        return None
    return bool(test())
d_spec1k = dget("spectral", S(1000))
mup_ok = [d for d in mup_drifts if np.isfinite(d)]
checks = {
    "P1": (verdict(*(mup_ok or [np.nan]), test=lambda: max(map(abs, mup_ok)) < 0.25),
           "|drift| by length: " + ", ".join(f"{int(t)}: {d:+.2f}" for t, d in zip(lengths, mup_drifts))),
    "P2": (verdict(LT, test=lambda: -0.06 <= LT.s <= 0.06), f"s_mup = {LT.s:+.3f} ± {LT.se()['s']:.3f}" if LT else "no fit"),
    "P3": (verdict(d_spec1k, test=lambda: d_spec1k < -0.15), f"drift_spectral(1k) = {d_spec1k:+.2f}"),
    "P4": (verdict(LS, test=lambda: LS.s > 0.03), f"s_spectral = {LS.s:+.3f} ± {LS.se()['s']:.3f}" if LS else "no fit"),
    "P5": (verdict(LT, test=lambda: -1.3 <= LT.b <= -0.7 and LT.q > 0), f"b = {LT.b:+.2f}, q = {LT.q:+.3f}" if LT else "no fit"),
    "P6": (verdict(g1, g8, test=lambda: g1 > 0.01 and g8 < g1), f"gap at width {P['widths'][-1]}: 1k {g1:+.4f}, 8k {g8:+.4f}"),
    "P7": (verdict(DEPTH_DRIFT, test=lambda: abs(DEPTH_DRIFT) < 0.25), f"depth drift {DEPTH_DRIFT:+.3f}"),
    "P8": (verdict(rm, test=lambda: rm < 0.30), f"RMSE {rm:.3f} octaves over {n_rm} optima"),
}
SCORE = []
for p in PRED["predictions"]:
    ok, detail = checks[p["id"]]
    SCORE.append(dict(id=p["id"], claim=p["claim"], result=detail,
                      verdict="no data" if ok is None else ("confirmed" if ok else "refuted")))
score_df = pd.DataFrame(SCORE)
display(score_df)
json.dump(dict(registered=PRED["registered"], scored=time.strftime("%Y-%m-%d"), results=SCORE,
               laws_tabformer={k: v.to_dict() for k, v in LAWS_TF.items()}, anchor_log2_lr=ANCHOR),
          open(f"{OUT}/predictions_scored.json", "w"), indent=1, default=float)

# %% [markdown]
# ## 12. The law on both domains

# %%
fig, axes = plt.subplots(1, 3, figsize=(12, 3.4))
for ax, rule in zip(axes[:2], ("mup", "spectral")):
    cells = pd.DataFrame(cpmuon.TransferLaw.optima(w_df[w_df.rule == rule]))
    cols = dict(zip(sorted(cells.width.unique()), RAMP(cells.width.nunique())))
    for w, c in cols.items():
        g = cells[cells.width == w]
        ax.scatter(g.steps, g.opt_log2_lr, color=c, s=14, zorder=3, label=f"width {int(w)}")
        ts = np.geomspace(g.steps.min() * 0.8, g.steps.max() * 1.25, 40)
        ax.plot(ts, [LAWS[rule].predict_log2_lr(w, t) for t in ts], color=c, lw=1, ls="--")
        if rule in LAWS_TF:
            ax.plot(ts, [LAWS_TF[rule].predict_log2_lr(w, t) for t in ts], color=c, lw=1.4)
    ax.set_xscale("log", base=2); ax.set(xlabel="training steps", ylabel="optimal log2 LR",
                                         title=f"({'a' if rule == 'mup' else 'b'}) {'1/m' if rule == 'mup' else '1/sqrt(m)'} rule")
from matplotlib.lines import Line2D
handles, labels = axes[0].get_legend_handles_labels()
handles += [Line2D([], [], color="#555", ls="--", lw=1), Line2D([], [], color="#555", lw=1.4)]
labels += ["FineWeb law (anchored)", "TabFormer fit"]
axes[0].legend(handles, labels, fontsize=7)
ax = axes[2]
coef_names = ["b", "q", "d", "s"]
x = np.arange(len(coef_names))
for j, (rule, off) in enumerate((("mup", -0.2), ("spectral", 0.2))):
    fw = [getattr(LAWS_FW[rule], n) for n in coef_names]
    ax.scatter(x + off - 0.05, fw, marker="o", color=CAT[j], label=f"{rule}: FineWeb")
    if rule in LAWS_TF:
        se = LAWS_TF[rule].se()
        ax.errorbar(x + off + 0.05, [getattr(LAWS_TF[rule], n) for n in coef_names], yerr=[1.64 * se[n] for n in coef_names],
                    fmt="D", color=CAT[j], mfc="white", capsize=2, label=f"{rule}: TabFormer (90%)")
ax.axhline(0, color="#999", lw=0.8); ax.set_xticks(x, coef_names); ax.set(title="(c) law coefficients"); ax.legend(fontsize=7)
savefig(fig, "04_law_both_domains"); plt.show()

gaps = []
for t in lengths:
    for w in P["widths"][1:]:
        o = optima_table(w_df[(w_df.width == w) & (w_df.steps == t)], ("rule", "seed"))
        p = o.pivot(index="seed", columns="rule", values="loss").dropna()
        if {"mup", "spectral"} <= set(p.columns):
            for sd, row in p.iterrows():
                gaps.append(dict(steps=t, width=w, seed=sd, gap=row["spectral"] - row["mup"]))
gap_df = pd.DataFrame(gaps)
if len(gap_df):
    fig, ax = plt.subplots(figsize=(5, 3.2))
    for i, (w, g) in enumerate(gap_df.groupby("width")):
        m = g.groupby("steps").gap.mean()
        ax.scatter(g.steps, g.gap, color=RAMP(2)[i % 2], s=10, alpha=0.6)
        ax.plot(m.index, m.values, marker="o", color=RAMP(2)[i % 2], label=f"width {w}")
    ax.axhline(0, color="#999"); ax.set_xscale("log", base=2)
    ax.set(xlabel="training steps", ylabel="tuned loss: spectral - 1/m", title="Which width rule trains better"); ax.legend()
    savefig(fig, "05_rule_gap"); plt.show()

# %% [markdown]
# ## 13. Summary and downloadable results

# %%
w_df.to_csv(f"{OUT}/runs_width_depth4.csv", index=False)
all_df.to_csv(f"{OUT}/runs_all.csv", index=False)
optima_table(all_df).to_csv(f"{OUT}/optima.csv", index=False)
drift_table(w_df).to_csv(f"{OUT}/drifts.csv", index=False)
probe_df.to_csv(f"{OUT}/probe.csv", index=False)
gap_df.to_csv(f"{OUT}/rule_gap.csv", index=False)
for r, L in LAWS_TF.items():
    L.save(f"{OUT}/law_tabformer_{r}.json")
n_conf = sum(s["verdict"] == "confirmed" for s in SCORE)
lines = [f"# CompleteP x Muon on TabFormer transactions (v8)",
         f"Profile `{PROFILE}` · {len(DEVICES)}x {names[0] if names else 'CPU'} · {len(runner.cache)} cached runs · data `{DATA_ID}`",
         "", f"## Registered predictions: {n_conf} of {len(SCORE)} confirmed", ""]
lines += [f"- **{s['id']}** {s['verdict'].upper()}: {s['claim']} ({s['result']})" for s in SCORE]
lines += ["", "## Laws", "```", LAWS_FW["mup"].summary(), "", *(L.summary() for L in LAWS_TF.values()), "```",
          "", f"Calibration optimum ({P['base_width']}w x {P['depth']}L, {S(1000)} steps): 2^{ANCHOR:.2f}. Coordinate-check exponents: " +
          ", ".join(f"{k} {v:+.2f}" for k, v in COORD.items()), "", "## Fraud probe", "```", probe_df.to_string(index=False) if len(probe_df) else "(not run)", "```"]
open(f"{OUT}/SUMMARY.md", "w").write("\n".join(lines))
display(Markdown("\n".join(lines)))
html = ["<html><body style='font-family:sans-serif;max-width:1000px;margin:auto'>", "<pre>" + "\n".join(lines) + "</pre>"]
for name, cap in FIGS:
    b64 = base64.b64encode(open(f"{OUT}/figures/{name}.png", "rb").read()).decode()
    html.append(f"<h3>{name}</h3><img style='max-width:100%' src='data:image/png;base64,{b64}'><p>{cap}</p>")
open(f"{OUT}/report.html", "w").write("\n".join(html + ["</body></html>"]))
for d in ("cpmuon", "tfm"):
    shutil.copytree(d, f"{OUT}/code/{d}", dirs_exist_ok=True)
shutil.make_archive(f"{ROOT}/results_{PROFILE}", "zip", OUT)
print("wrote", f"{ROOT}/results_{PROFILE}.zip")
