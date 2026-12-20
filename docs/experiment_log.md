# Experiment log

Newest entry first. Each entry: what ran, what changed, what we learned, and what is still open. Raw outputs live in
`results/<date>_<name>/`.

---

## 2026-12-12 · v6 on Kaggle 2× T4 (`results/2026-12-12_v6_kaggle_fineweb/`)

One session; `cache.jsonl` now merges all 1,092 runs (v3–v6). Read `NOTES.md` first: E1's automatic verdict pools
the two rules and understates the effect.

**E1, width scaling vs training length (re-analysed within rule):** both rules' drift rises from 1k to 4k steps
(Muon-paper +0.110 ± 0.042, t = 2.6; spectral +0.211 ± 0.064, t = 3.3); within-rule slope +0.080 ± 0.021 per
doubling of steps over 1k–4k (t = 3.9), +0.057 ± 0.019 including 8k (t = 3.0). No further shift from 4k to 8k
(1 seed). The optimal width scaling moves toward the √ rule with longer training but appears to level off; it
explains part, not all, of the gap to Qiu et al. / Zheng et al. The Muon-paper rule stays within ±0.16 drift at every
training length tested; the spectral rule reaches −0.37 at 1k steps. **Practical rule: keep the Muon-paper rule.**

**H10, NorMuon vs depth (each tuned, width 256, 1k steps, 2 seeds):** L4 +0.0040 ± 0.0011 (worse), L8 −0.0099 ±
0.0021, L16 −0.0145 ± 0.0028, L32 −0.0068 ± 0.0071. Not a monotone trend (slope −0.0037 ± 0.0025), but consistent with
every shape so far: NorMuon helps at ≥ 8 layers (≈ −0.01) and does not help at 4.

---

## 2026-12-09 · v6 prepared (not yet run on GPU)

**E1 (headline):** does the implied Muon width exponent move from −1 toward −0.5 as training lengthens? Seeds 1–2 at
4,000 steps (widths 128/256/512, both rules), plus an 8,000-step point (widths 128/512, 0.73 epochs). Fits the exponent
against log₂(steps); a positive slope beyond 2 SE supports the claim. Base-width runs are shared between rules.
**E2 / H10:** NorMuon vs Muon, each tuned (5 LRs), at depths 4/8/16/32, width 256, 1,000 steps, 2 paired seeds.
Run order: E1 seeds → E2 → E1 8k point. Budget ≈ 15 GPU-hours (E1 seeds 6.0, E2 4.3, E1 8k 4.7), ~7.5 h on 2× T4.
Guard requires ≥ 850 cached runs (v3 + v4 + v5).

**CPU smoke test:** all sections run, 0 errors, 27 min.

---

## 2026-12-09 · v5 on Kaggle 2× T4 (`results/2026-12-09_v5_kaggle_fineweb/`)

One session, 126 new runs (all v3/v4 runs reused). Read `NOTES.md` in the results folder first.

**H7, training length (valid this time, 1 seed at 4k steps):** drift per width doubling, 1,000 → 4,000 steps:
Muon-paper rule −0.03 → +0.11; spectral rule −0.28 → −0.11. Both move the same way (+0.14, +0.17), toward a
shallower width exponent: implied hidden-LR exponent −1.03 → −0.89 (Muon-paper rule) and −0.78 → −0.61 (spectral).
At 4,000 steps both rules are within the ±0.25 transfer threshold. Reading: the effective exponent sits between −1 and
−0.5 and appears to move toward −0.5 with longer training, which could reconcile our result with Qiu et al. and Zheng
et al. (25× longer runs). Below the 0.25 threshold and one seed, so a lead, not a result. Mean optimal log₂η moved
−5.45 → −7.23 (1.8 octaves lower with 4× training).

**H9, NorMuon vs Muon, each tuned (256w×8L):** NorMuon − Muon tuned-best = −0.0099 ± 0.0021 SE (1,000 steps, 2 seeds),
−0.0090 ± 0.0011 SE (4,000 steps, 3 seeds). NorMuon + Polar Express is the same (−0.0108, −0.0083). The advantage is
real at this shape but does **not** grow with training length (H9 as stated: not supported). NorMuon beats Muon at
every LR on both grids.

**Pattern across v4 and v5 (to test):** NorMuon ties at depth 4 (512w×4L: +0.004 ± 0.005) and wins at depth ≥ 8
(256w×8L −0.009; 128w×16L −0.008; 512w×16L −0.021, 1 seed). New hypothesis: NorMuon's gain grows with depth.

---

## 2026-12-08 · v5 prepared (not yet run on GPU)

**Changes:** H7 redone with the 4,000-step LR grid extended to 2⁻¹⁰ and width 256 added (v4 runs reused); new H9
(§13b): Muon vs NorMuon vs NorMuon + Polar Express, each tuned separately at 1,000 and 4,000 steps at 256w×8L,
paired seeds (2 at 1k, 3 at 4k); verdicts report "inconclusive" when an optimum is on the grid edge; the notebook
refuses to start on Kaggle with fewer than 700 cached runs (set `CPM_ALLOW_FRESH=1` to override). Budget ≈ 10 new
GPU-hours (~5 h on 2× T4), estimated from v3 timings.

**Run on Kaggle:** attach the outputs of v3 and of both v4 sessions as inputs.

**CPU smoke test:** all sections run, 0 errors, 22 min; the edge check correctly marks the smoke-scale H9 as inconclusive.

---

## 2026-12-08 · v4 on Kaggle 2× T4 (`results/2026-12-08_v4_kaggle_fineweb/`)

Ran in two sessions: the first hit the 12 h limit; the second resumed from its cache. Read `NOTES.md` in the
results folder first: the automatic H7 verdict is wrong (edge optima), and the H8 target comparison is LR-confounded.

**Findings**
- **AdamW control fixed:** warmup 0.25 / β₂ 0.99 (best 5.260 vs 5.364 for the v3 setting at 128w×4L). Re-tuned AdamW
  transfers across width (drift +0.06, regret 0.0002), so the pipeline reproduces published μP behaviour. Muon still
  leads by 0.28 loss at 128w×4L and 0.45 at the 512w×16L target.
- **H3 confirmed with 2 seeds from a 4-layer base:** α=1 + Muon per-seed drift +0.01 / +0.08, mean regret 0.004.
  μP-only (α=0) transfers equally (+0.03 / +0.06); α=0.5 drifts (+0.23 / +0.28). The shallow shift happens between
  depth 2 and 3–4 (L=3 optimum −5.71 / −5.37, noisy).
- **H8 challengers at 1,000 steps (3 paired seeds, zero-shot LR):** Polar Express is worse (+0.019 at 512w×4L,
  +0.008 at 128w×16L). NorMuon ties (+0.001; −0.0055 ± 0.003). NorMuon + Polar Express is worse or ties. All keep
  transfer (width drift −0.00 to +0.23).
- **H8 at the target (2,000 steps, 16 layers, 1 seed):** at matched LR, NorMuon + Polar Express −0.018 vs Muon;
  NorMuon ≈ −0.012, Polar Express ≈ −0.010 (interpolated). NorMuon is also 0.03–0.07 better than Muon at every LR
  below the optimum in the sweeps.
- **New hypothesis:** NorMuon's advantage grows as the optimal LR falls (longer training, deeper models), and it
  ties at short horizons. Needs matched-LR, multi-seed runs at longer horizons.
- **H7 inconclusive:** optima at the grid edge at 4,000 steps. Best LR at 4× training length is at least 1.7 octaves
  lower than at 1,000 steps, so LRs tuned at 1k steps must not be reused for longer runs.

---

## 2026-12-07 · v4 prepared (not yet run on GPU)

**Changes:** cache-compatible with v3; AdamW re-tuning (§6a); depth sweep 2nd seed, depth 3, base-4 scoring (§8b);
challenger optimizers Polar Express / NorMuon / both, with paired-seed zero-shot comparison (§12); width rules at 4×
training length (§13, H7). Budget ≈ 12 new GPU-hours on 2× T4.

**CPU smoke test (tiny models, 2 CPU workers):** all sections run, 0 errors. The AdamW tuning picked warmup 0.25 /
β₂ 0.99 at smoke scale (4.61 vs 4.74 for the v3 setting). Smoke numbers are not evidence.

**Run on Kaggle:** add the v3 output as an input so the 391 v3 runs are reused (all keys verified to match).

## 2026-12-07 · CPU screen of Muon variants (`results/2026-12-07_cpu_screen_gutenberg/`)

**Setup:** width 128, depth 4, CompleteP (base 64w×2L), 500 steps × 16 × 128 tokens (1.0M), Project Gutenberg
(NLTK corpus, 11.7M chars, shuffled 4k-char chunks), BPE-4096, 2 CPU threads.

| Optimizer | log₂ LR −7 | −6 | −5 | −4 | −3 |
|---|---|---|---|---|---|
| Muon (baseline) | 4.520 | 4.420 | **4.370** | 4.380 | 4.477 |
| NorMuon | | 4.408 | **4.367** | 4.383 | |
| NorMuon + Polar Express | | 4.410 | 4.371 | 4.375 | |
| Muon + Polar Express | | 4.416 | 4.373 | 4.385 | |

Paired seeds at 2⁻⁵ (seeds 0, 1, 2): NorMuon − Muon = −0.0031, −0.0044, −0.0095 → mean −0.0057 ± 0.0019 (SE).
**Takeaway:** NorMuon is a small but consistent win at this size; Polar Express is a tie. All share the same best LR.

## 2026-12-07 · Literature survey

See `docs/literature.md`. Key point: our width result (Muon-paper rule transfers, √ rule drifts) disagrees with Qiu et
al. (2512.05620) and Zheng et al. (2603.00541); our depth results agree with every paper.

## 2026-12-07 · v3 on Kaggle 2× T4 (`results/2026-12-07_v3_kaggle_fineweb/`)

**Setup:** FineWeb-edu sample-10BT, 45M train tokens, BPE-8192 trained on the corpus; context 128, batch 32;
1,000 steps per sweep run (4.1M tokens); widths 128–1024 (depth 4), depths 2–32 (width 128); 8 LRs 2⁻¹⁰…2⁻³;
~390 runs, 16.6 GPU-hours. No data repetition (longest run 0.18× of the training set); median train/val gap −0.004.

**Findings**
- H1 coordinate check ✅: residual-stream growth per doubling: width SP +0.92 vs CompleteP −0.17; depth μP-only +0.96 vs α=1 −0.05.
- H2 width ✅ for the Muon-paper rule (1/m_d): drift +0.03, regret ≤ 0.008 up to width 1024. Standard param. drift −0.58.
- H2b ✅ **Muon-paper rule beats spectral rule**: per-seed drift +0.02/+0.05 vs −0.39/−0.32; gap 0.32 = 9× seed noise; implied exponent −0.91. (Reverses the smoke-test result.)
- H3 depth: automatic verdict ❌ (mean regret 0.0148 > 0.01 from base depth 2), but the whole miss is a 2→4 jump
  (−5.83 → −5.30). From base 4: drift +0.01, worst regret 0.004 for α=1. α=0.5 drifts (+0.23 from base 4). The AdamW
  control also jumps 2→4.
- H4 laziness ✅: relative block change ∝ L^−0.24 (α=1) vs L^−0.97 (α=0.5).
- H5 target ✅: 512w×16L at η*/2, η*, 2η* → 4.261 / **4.238** / 4.316. Muon 4.24 vs SP 4.52 vs AdamW 4.82.
- H6 telescoping ✅: best log₂η −4.75 → −5.62 → −5.19.

**Problems:** AdamW control curves jagged (unstable), so AdamW comparisons are unreliable until re-tuned.

## 2026-12-04 · v2 on Kaggle 2× T4 (`results/2026-12-04_v2_kaggle_shakespeare/`)

**Setup:** Tiny Shakespeare, character level (1M chars); context 128; 800 steps; widths 128–512, depths 2–32.

**Findings that held up:** coordinate checks; SP fails width transfer (drift −1.12); α=1 and μP-only transfer in
depth, α=0.5 drifts (+0.46); width rules tied (adam_table +0.14 vs spectral −0.12).

**Invalid:** H5. The 512w×16L target made ~8 passes over the data and memorised (train 0.59, val 1.92), so val loss
favoured the optimizers that fit slowest. H4: the distance-from-linearisation metric saturated near 1.0 for every run.
→ Motivated v3 (bigger data, BPE, train/val gap tracking, relative-change metric).

## 2026-12-02 · v1 (CPU smoke only)

First notebook: CompleteP reimplementation from EleutherAI `nanoGPT-mup` (completep branch), Muon/AdamW hybrid from
arXiv 2505.02222, coordinate checks, LR sweeps, laziness metric, telescoping sweep. Smoke results only (tiny models).

## 2026-12-12 — v7 notebook (paper follow-ups)
- E1 training-length analysis now uses the within-rule fixed-effect slope (v6 pooled fit understated it: within-rule +0.080±0.021 over 1k–4k).
- **E1b plateau test:** widths 128/256 at 8k (3 seeds) and 11k steps (2 seeds) — does the drift toward the spectral rule keep going or level off? Decides the paper's reconciliation paragraph.
- **E3 weight-decay coupling:** coupled vs "independent" WD (decay = wd_ind/m_d) for both width rules, widths 128–512, 2 seeds — tests whether WD coupling explains the spectral-rule disagreement (Kosson et al.).
- Fixed a name clash (`gap`) in the summary cell found by the smoke test. Smoke run: 0 errors.
- Run on Kaggle 2×T4 attaching only the v6 output; ≈12 GPU-h, resumable.
- Paper draft committed in `paper/` (v7 placeholders marked `\pending`).

## 2026-12-13 — v7 results and paper update
- v7 ran cleanly (1,242 runs cumulative). See results/2026-12-13_v7_kaggle_fineweb/NOTES.md.
- Paper: v7 placeholders replaced; Fig. 4 gains the 11k point and a tuned-loss panel; new Table (weight-decay coupling).
  Wording re-checked by an independent fact-check pass (all numbers reproduced; overstatements toned down).
- Team presentation built (12 slides).

## 2026-12-13 — cpmuon library, the transfer law, v8 (TabFormer)
- **cpmuon 0.1.0**: the research code refactored into a library (`Scaling`, `MuonAdamW`/`make_optimizer`, parameter
  roles for arbitrary models, `coord_check`, transfer metrics, `TransferLaw`, `suggest_proxy`). 28 tests, including
  exact parity with `legacy/cpmuon_v7` (same weights, optimizer settings and parameters after three steps).
- **Law** fitted with `paper/fit_law.py` on the v7 runs (both width rules, 28 optima each). The 1/m rule's width drift
  does not change with training length (s = +0.015, 90% CI -0.05 to 0.05); the 1/sqrt(m) rule's rises (s = +0.096,
  CI 0.004 to 0.155). Held-out-seed error 0.08 / 0.12 octaves. Note: this joint fit is more informative than v7's
  two-width plateau test, which was underpowered.
- **Registered** 8 predictions for TabFormer (`paper/predictions_tabformer.json`) before any TabFormer run.
- **v8 notebook** built: TabFormer tokenizer (8 field tokens per transaction, held-out users), law-centred LR grids
  with automatic edge extension, widths 128-1024, depths 4-16, 1k-16k steps, fraud probe; scores every prediction.
  Smoke-tested end to end on real TabFormer data (60 users, CPU): 0 errors.

## 2026-12-19 — v8 TabFormer results
- 290 runs over two Kaggle sessions (first stopped at 12 h; rerun failed twice on data access before the dataset was
  attached; IBM's Git LFS link returns 404). Analysis cell crashed on an empty table; fixed and re-run from the cache.
- Registered predictions: 3 of 8 confirmed. Diagnosis: held-out-user loss is nearly flat in LR (octave rise 0.009 vs
  seed noise 0.005) because models memorize the 1,800 training users. Lesson: registrations need a resolution check.
- Exploratory (training users' windows): width and depth transfer replicate, including the spectral rule's -0.35 drift;
  horizon coefficients differ (b -1.38 vs -1.02; spectral drift does not catch up). Law doc updated.
- Fraud probe uninformative (untrained features AP 0.881 vs trained 0.865-0.884).
- Fixed: probe results are matched by shape/steps/LR when the cache key differs across machines; probe LR rounded.
