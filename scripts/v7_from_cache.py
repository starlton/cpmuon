"""Independent re-analysis of E1/E1b/E3 straight from cache.jsonl (not the notebook CSVs)."""
import json, sys, numpy as np, pandas as pd
recs = [json.loads(l) for l in open(sys.argv[1])]
DEF = {'block_size','batch_size','head_dim','eval_iters','base_width','base_depth','data','width','depth','lr','steps','seed','rule'}
rows = []
for r in recs:
    s = r['spec']; ex = {k: v for k, v in s.items() if k not in DEF}
    if s['depth'] != 4 or (ex and ex.get('wd_mode') != 'indep'): continue
    res = r['result']
    rows.append(dict(rule=s.get('rule', 'adam_table'), wd=ex.get('wd_mode', 'coupled'), steps=s['steps'], width=s['width'], seed=s.get('seed', 0),
                     lr=s['lr'], val=res['val_loss'], train=res.get('train_loss'), div=res.get('diverged')))
D = pd.DataFrame(rows)
def optimum(g):
    g = g.groupby('lr')['val'].mean().dropna().sort_index(); x, y = np.log2(g.index.values), g.values
    i = int(np.argmin(y)); edge = i in (0, len(x) - 1)
    if 0 < i < len(x) - 1:
        a, b, c = np.polyfit(x[i-1:i+2], y[i-1:i+2], 2)
        if a > 0 and x[i-1] <= -b/(2*a) <= x[i+1]: xs = -b/(2*a); return xs, np.polyval([a, b, c], xs), edge
    return x[i], y[i], edge
O = []
for k, g in D.groupby(['rule', 'wd', 'steps', 'width', 'seed']):
    o, l, e = optimum(g); best = g.loc[g.val.idxmin()]
    O.append(dict(zip(['rule','wd','steps','width','seed'], k), opt=o, loss=l, edge=e, n=len(g), gap_best=best.val - best.train if best.train is not None else np.nan))
O = pd.DataFrame(O)
pd.set_option('display.width', 200)
print('cells:', len(O), 'edge optima:', O.edge.sum()); print(O[O.edge])
C = O[O.wd == 'coupled']
def drift(sub, widths):
    s = sub[sub.width.isin(widths)]
    if s.width.nunique() < len(widths) or s.edge.any(): return np.nan
    return np.polyfit(np.log2(s.width / 128), s.opt, 1)[0]
DR = []
for (r, st, sd), g in C.groupby(['rule', 'steps', 'seed']):
    DR.append(dict(rule=r, steps=st, seed=sd, d256=drift(g, [128, 256]), d512=drift(g, [128, 256, 512])))
DR = pd.DataFrame(DR)
print(DR.round(3).to_string())
def within(d, col, lo, hi):
    d = d[(d.steps >= lo) & (d.steps <= hi)].dropna(subset=[col]); rules = sorted(d.rule.unique())
    A = np.column_stack([np.log2(d.steps)] + [(d.rule == r).astype(float) for r in rules]); y = d[col].values
    c, *_ = np.linalg.lstsq(A, y, rcond=None); dof = len(y) - A.shape[1]; s2 = ((y - A @ c)**2).sum() / dof
    return round(c[0], 3), round(float(np.sqrt(s2 * np.linalg.inv(A.T @ A)[0, 0])), 3), len(y)
for col in ['d256', 'd512']:
    for lo, hi in [(1000, 4000), (4000, 11000), (1000, 11000)]: print(col, lo, hi, 'slope,se,n =', within(DR, col, lo, hi))
print(DR.groupby(['rule', 'steps'])[['d256', 'd512']].agg(['mean', 'count']).round(3))
# rule gap at width 256: optimal base LR, spectral - adam (paired by seed)
P = C.pivot_table(index=['steps', 'width', 'seed'], columns='rule', values=['opt', 'loss'])
dl = (P['loss']['spectral'] - P['loss']['adam_table']).rename('dloss'); print('tuned loss spectral - adam_table:'); print(dl.unstack('width').round(4))
print(dl.groupby(['steps', 'width']).agg(['mean', 'std', 'count']).round(4))
print('train/val gap at best LR (median):'); print(C.groupby(['steps', 'width']).gap_best.median().round(3).unstack())
# E3
E = O[(O.steps == 1000) & O.seed.isin([0, 1])]
E3 = []
for (r, wd, sd), g in E.groupby(['rule', 'wd', 'seed']):
    E3.append(dict(rule=r, wd=wd, seed=sd, drift=drift(g, [128, 256, 512]), **{f'opt{w}': g[g.width == w].opt.iloc[0] for w in [128, 256, 512]},
                   **{f'loss{w}': g[g.width == w].loss.iloc[0] for w in [128, 256, 512]}))
E3 = pd.DataFrame(E3); print(E3.round(3).to_string())
print(E3.groupby(['rule', 'wd'])[['drift', 'loss128', 'loss512']].mean().round(4))
O.to_csv('/home/claude/analysis/optima_v7.csv', index=False); DR.to_csv('/home/claude/analysis/drifts_v7.csv', index=False); E3.to_csv('/home/claude/analysis/e3_v7.csv', index=False)
