# A transfer law for Muon under CompleteP

**Status: candidate law fitted on FineWeb-edu text. The registered out-of-domain test on TabFormer transactions
(v8, 2026-12-19) scored 3 of 8 predictions confirmed; the registered metric turned out unable to resolve the optima
(see "TabFormer result" below).** Code: `cpmuon.TransferLaw`; fit: `paper/fit_law.py`; coefficients: `paper/law.json`.

## The law

For a pre-LN transformer with CompleteP (alpha = 1, proxy depth >= 4) and the Muon/AdamW hybrid, the optimal base
learning rate at width multiplier m = width / 128 after T steps is

    log2 eta*(m, T) = a + b t + q t^2 + (d + s t) log2 m,        t = log2(T / 1000)

The four shape coefficients carry the claims:

| coefficient | meaning | 1/m rule (recommended) | 1/sqrt(m) rule |
|---|---|---|---|
| b | optimum's fall per doubling of steps, at 1k | -1.02 (90% CI -1.12 to -0.77) | -1.13 (-1.36 to -0.89) |
| q | the fall slows with length | +0.049 (-0.001 to 0.079) | +0.071 (0.016 to 0.118) |
| d | width drift at 1k steps | +0.05 (0.00 to 0.20) | -0.35 (-0.48 to -0.11) |
| s | change in width drift per doubling of steps | **+0.015 (-0.049 to 0.052)** | **+0.096 (0.004 to 0.155)** |

Intervals: 5th-95th percentiles of 2,000 bootstraps over (width, steps) cells. Fitted on 28 seed-level optima per rule
(widths 128-512 at 1k-8k steps, plus 1024 at 1k and 128-256 at 11k). Held-out-seed prediction error: 0.084 octaves
(1/m) and 0.120 octaves (1/sqrt(m)).

## What it says

1. **The 1/m rule transfers across width at every length we tested.** Its drift is about +0.05 and does not detectably
   change with training length (s indistinguishable from 0).
2. **The 1/sqrt(m) rule under-scales at short lengths and catches up.** Its drift starts at -0.35 and rises by about 0.1
   per doubling of steps, crossing zero near 12k steps (about one epoch here). The interval on s barely excludes 0.
3. **The optimal LR falls about one octave per doubling of steps at first, then more slowly** (q > 0).

## A mechanism that explains all three, and the tuned-loss reversal

Both rules give AdamW groups (embeddings, norms) the same scaling; they differ only in Muon's hidden-matrix LR. If, as
training lengthens, the hidden matrices tolerate relatively larger learning rates at width (their best scaling moves
from 1/m toward 1/sqrt(m)), then:
- under 1/m the base-LR optimum stays put (the AdamW groups set it, and they are scaled right), but the hidden matrices
  are increasingly under-driven at width, so 1/m's tuned loss falls behind at long lengths (observed: Fig. 4c);
- under 1/sqrt(m) the hidden matrices are over-driven at short lengths, forcing the base LR down at width (drift < 0),
  and the constraint relaxes as training lengthens (s > 0).

This is a hypothesis consistent with the data, not something we have isolated. The clean test is a per-group sweep:
tune the Muon group's LR multiplier separately from the AdamW groups at several widths and lengths.

## Practical use

```python
import cpmuon
law = cpmuon.TransferLaw.paper("mup").anchored(width=128, steps=1000, log2_lr=my_proxy_optimum)
law.predict_lr(width=128, steps=8000)    # re-target a proxy LR to a longer run
law.drift_at(8000)                       # expected width drift at that length
cpmuon.suggest_proxy(2048, 24, 20000, law=law)
```

The absolute level `a` depends on data, batch size and schedule, so anchor it on one proxy sweep of your own; the shape
is what the law claims transfers.

## Limits

- One domain, one architecture, widths up to 1024 (and only at 1k steps), at most 11k steps (about one epoch).
- 2-3 seeds per cell; 5 parameters fitted on 28 optima per rule.
- Steps and tokens-per-parameter cannot be told apart with this data (both forms fit equally well).
- Extrapolation past 11k steps, or past width 1024, is untested. The TabFormer run tests 16k steps.

## TabFormer result (v8)

**As registered: 3 of 8 confirmed** (P4, P5, P7); P1, P2, P3, P6, P8 refuted (`results/2026-12-19_v8_kaggle_tabformer`).
The registered metric, loss on 200 held-out users, barely depends on the learning rate on this data (one octave moves
it 0.009 nats; seed noise is 0.005), because the models memorize the 1,800 training users and held-out-user loss stalls.
So the refutations mostly reflect an unresolvable measurement, which the registration should have guarded against.

**Exploratory, on training users' (mostly unseen) windows:** the width and depth claims behave as on text: 1/m transfers
at 1k-4k steps (per-seed drift -0.17 to +0.05; at 8k-16k this metric cannot test it), 1/sqrt(m) under-scales by about 0.35 as on FineWeb, alpha = 1 transfers. The horizon
claims do not carry over quantitatively: b = -1.38 (FineWeb -1.02), and the 1/sqrt(m) drift does not rise with length
(s = +0.03 ± 0.05). Anchored on one TabFormer optimum, the FineWeb law predicts the others with 0.40 octaves RMSE.

**What changes in the law's claims:** the width and depth parts may be domain-general (one synthetic second domain,
exploratory metric); the horizon part (b, q, and s for
the spectral rule) is domain-specific and must be measured on your own data. The mechanism above is weakened: a
tuned-loss sign change of about seed-noise size appeared on TabFormer without the drift catching up.

Original registered predictions: `paper/predictions_tabformer.json`.
