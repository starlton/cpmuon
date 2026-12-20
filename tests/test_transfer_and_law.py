import math

import numpy as np
import pandas as pd
import pytest

from cpmuon import TransferLaw, analyze_sweep, drift, optimum, regret, suggest_proxy


def bowl(log2_lr, opt, depth=0.05):
    return 4.0 + depth * (log2_lr - opt) ** 2


def test_optimum_recovers_vertex_and_flags_edges():
    xs = np.arange(-9, -3, 0.5)
    o = optimum(2.0 ** xs, bowl(xs, -6.3))
    assert o.log2_lr == pytest.approx(-6.3, abs=1e-6) and not o.at_edge
    assert optimum(2.0 ** xs, bowl(xs, -2.0)).at_edge


def test_drift_and_regret():
    assert drift([128, 256, 512], [-6.0, -6.5, -7.0]) == pytest.approx(-0.5)
    xs = np.arange(-9, -3, 0.5)
    assert regret(2.0 ** xs, bowl(xs, -6.0), 2.0 ** -6.0) == pytest.approx(0.0, abs=1e-9)
    assert regret(2.0 ** xs, bowl(xs, -6.0), 2.0 ** -7.0) == pytest.approx(0.05, rel=1e-6)


def synthetic(law, widths=(128, 256, 512), steps=(1000, 2000, 4000, 8000), seeds=(0, 1), noise=0.0):
    rng = np.random.default_rng(0)
    rows = []
    for w in widths:
        for t in steps:
            for s in seeds:
                opt = law.predict_log2_lr(w, t) + noise * rng.standard_normal()
                for x in np.arange(round(opt) - 2.5, round(opt) + 3.0, 0.5):
                    rows.append(dict(width=w, steps=t, seed=s, lr=2.0 ** x, val_loss=bowl(x, opt)))
    return pd.DataFrame(rows)


def test_law_fit_recovers_parameters():
    true = TransferLaw(a=-5.4, b=-1.0, q=0.05, d=-0.35, s=0.1)
    fit = TransferLaw.fit(synthetic(true))
    for k in "abqds":
        assert getattr(fit, k) == pytest.approx(getattr(true, k), abs=1e-6), k
    assert fit.drift_at(4000) == pytest.approx(-0.35 + 0.2)
    lo, hi = TransferLaw.fit(synthetic(true, noise=0.05)).interval(256, 4000)
    assert lo < true.predict_log2_lr(256, 4000) < hi


def test_law_io_and_shift(tmp_path):
    law = TransferLaw.paper("mup")
    assert law.n_cells and law.rule == "mup" and abs(law.s) < 0.1
    p = tmp_path / "law.json"
    law.save(p)
    assert TransferLaw.load(p).predict_lr(512, 4000) == pytest.approx(law.predict_lr(512, 4000))
    lr4k = law.shift_lr(law.predict_lr(128, 1000), 128, 1000, 4000)
    assert lr4k == pytest.approx(law.predict_lr(128, 4000))
    assert "a " in law.summary()
    assert TransferLaw.paper("spectral").s > 0


def test_analyze_sweep_and_proxy():
    rows = [dict(width=w, lr=2.0 ** x, val_loss=bowl(x, -6.0 + 0.02 * math.log2(w / 128)), seed=0)
            for w in (128, 256, 512) for x in np.arange(-8, -4, 0.5)]
    table, summ = analyze_sweep(pd.DataFrame(rows))
    assert summ["transfers"] and abs(summ["drift"]) < 0.05 and summ["worst_regret"] < 1e-3
    plan = suggest_proxy(2048, 24, 20000, law=TransferLaw.paper("mup"))
    assert plan.proxy.width == 128 and plan.proxy.depth == 4 and plan.target.width == 2048
    assert len(plan.log2_lr_grid) == 7 and "Proxy 128w x 4L" in str(plan)
