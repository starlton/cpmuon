# CompleteP × Muon: tune small, train big with a Muon/AdamW hybrid

Can you tune hyperparameters on a small proxy and reuse them on a much larger model when the optimizer is **Muon**
(with AdamW for embeddings and norms) instead of AdamW? This repository holds the study, a technical report, a
candidate **transfer law**, and **`cpmuon`**, a PyTorch library that makes the answer usable.

**Status (2026-12-19):** technical report complete (`paper/paper.pdf`): 1,242 runs on FineWeb-edu text (v3–v7), a fitted
transfer law, and an out-of-domain test on **IBM TabFormer credit-card transactions** (v8, 290 runs) with predictions
registered before any run. `cpmuon` 0.1.0 is ready for PyPI (see `RELEASING.md`).

## Use it: `cpmuon`

```bash
pip install -e .            # from this repo; `pip install cpmuon` once published
```

```python
import cpmuon
from cpmuon.models import GPT, GPTConfig

proxy = cpmuon.Scaling(width=128, depth=4, base_width=128, base_depth=4)   # tune the LR here
target = proxy.with_shape(width=2048, depth=24)                            # reuse it here
model = GPT(GPTConfig(vocab_size=V), target)
opt = cpmuon.make_optimizer(model, target, lr=best_proxy_lr)               # Muon on hidden matrices, AdamW elsewhere
```

Your own transformer needs four small changes ([`docs/package.md`](docs/package.md),
[`examples/bring_your_own_model.py`](examples/bring_your_own_model.py)). The test suite (`pytest`) includes exact
parity with the research code behind every result here.

## Findings (FineWeb-edu, models up to 59M parameters, up to one epoch)

| | Result | Evidence |
|---|---|---|
| Width | The AdamW μP table (Muon hidden LR ∝ 1/m) transfers from width 128 to 1024, at every training length tested. | drift +0.03 at 1k steps; worst regret 0.008; law: drift change +0.015 ± 0.013 per doubling of steps |
| Width rule | The spectral rule (∝ 1/√m) under-scales at short lengths and catches up: drift −0.35 at 1k steps, rising ~0.1 per doubling of steps. Its tuned loss is 0.037 worse at 1k, tied at 4k, marginally ahead at 8k–11k. | law fit; Fig. 4c of the report |
| Depth | CompleteP α=1 with no depth factor on Muon's LR transfers from 4 to 32 layers; tune on ≥ 4 layers. | per-seed drift +0.01 / +0.08 |
| Laziness | α=½ blocks go lazy with depth; α=1 blocks keep learning. | block change ∝ L^−0.97 vs L^−0.24 |
| Training length | The optimal LR falls about one octave per doubling of steps at first, then more slowly. | law: b = −1.02, q = +0.05 |
| Weight decay | Decoupling decay from the LR (∝ 1/m) does not rescue the spectral rule and costs up to 0.024 nats. | 1k steps, 2 seeds |
| Zero-shot target | The LR tuned on 128w×2L was optimal for 512w×16L. | 4.261 / **4.238** / 4.318 at η*/2, η*, 2η* |
| Muon variants | Tuned NorMuon beats Muon by ~0.01 at depths 8–16; Polar Express does not help. | 2–3 seeds |
| Transactions (TabFormer) | Registered predictions: 3 of 8 confirmed; the registered metric (held-out users) could not resolve the optima because models memorize the training users. Measured on training users' mostly unseen windows (exploratory): width transfer at 1k–4k steps and depth transfer behave as on text, including the spectral rule's −0.35 drift; the training-length coefficients do not. | [NOTES](results/2026-12-19_v8_kaggle_tabformer/NOTES.md) |

## The law

```
log2 η*(m, T) = a + b·t + q·t² + (d + s·t)·log2 m,     t = log2(T/1000),  m = width/128
```

Fitted per width rule on 28 seed-level optima each; predicts held-out seeds' optima to within 0.08 (1/m) and 0.12
(1/√m) octaves. On transactions its width part held and its training-length part did not, so anchor it on your own data. `cpmuon.TransferLaw.paper()` loads it; `.anchored(...)` re-levels it on one sweep of your own data.
Details, intervals, a proposed mechanism and limits: [`docs/the_law.md`](docs/the_law.md).

## Repository layout

```
cpmuon/                                  the library (scaling, optimizer, roles, coord check, transfer metrics, law, proxy planner)
tests/                                   pytest suite, incl. parity with legacy/cpmuon_v7
examples/                                quickstart, bring-your-own-model, plan-a-proxy
notebooks/v8_tabformer_law_test.ipynb    v8: tests the law on TabFormer transactions (Kaggle, standalone)
notebooks/v7_fineweb_completep_muon.ipynb v3–v7 FineWeb study notebook
notebooks/src/, scripts/build_v8_notebook.py   v8 notebook source and builder (embeds cpmuon + research/tfm)
research/tfm/                            TabFormer tokenizer, training jobs, fraud probe, cached runner
legacy/cpmuon_v7/                        the research code the v3–v7 notebooks embed
paper/                                   technical report (LaTeX/PDF), figures, fit_law.py, law.json, registered predictions
results/<date>_<version>_<where>_<data>/ every run's outputs: SUMMARY.md, report.html, CSVs, figures, cache.jsonl
docs/                                    the law, package docs, experiment log, literature, running on Kaggle
```

## Results index

| Date | Version | Where | Data | Runs | Notes |
|---|---|---|---|---|---|
| 2026-12-19 | v8 | Kaggle 2× T4 | IBM TabFormer transactions | 290 | Out-of-domain law test with registered predictions; fraud probe. [NOTES.md](results/2026-12-19_v8_kaggle_tabformer/NOTES.md) |
| 2026-12-13 | v7 | Kaggle 2× T4 | FineWeb-edu, BPE-8192 | 1,242 total | Plateau test to 11k steps (E1b), weight-decay coupling (E3). [NOTES.md](results/2026-12-13_v7_kaggle_fineweb/NOTES.md) |
| 2026-12-12 | v6 | Kaggle 2× T4 | FineWeb-edu, BPE-8192 | 1,092 total | Width scaling vs training length (E1), NorMuon vs depth (H10). [NOTES.md](results/2026-12-12_v6_kaggle_fineweb/NOTES.md) |
| 2026-12-09 | v5 | Kaggle 2× T4 | FineWeb-edu, BPE-8192 | 126 new | Horizon test (H7), NorMuon tuned at 1k/4k steps (H9). [NOTES.md](results/2026-12-09_v5_kaggle_fineweb/NOTES.md) |
| 2026-12-08 | v4 | Kaggle 2× T4 | FineWeb-edu, BPE-8192 | 536 sweep + extras | Challengers, depth seeds, AdamW fix, horizon. [NOTES.md](results/2026-12-08_v4_kaggle_fineweb/NOTES.md) |
| 2026-12-07 | CPU screen | 2 CPU cores | Gutenberg, BPE-4096 | 18 | Muon vs NorMuon vs Polar Express ([results](results/2026-12-07_cpu_screen_gutenberg/)) |
| 2026-12-07 | v3 | Kaggle 2× T4 | FineWeb-edu, BPE-8192 | 391 | Main results ([summary](results/2026-12-07_v3_kaggle_fineweb/SUMMARY.md)) |
| 2026-12-04 | v2 | Kaggle 2× T4 | Tiny Shakespeare, char | 350 | H5 invalid (memorisation); kept for the record ([summary](results/2026-12-04_v2_kaggle_shakespeare/SUMMARY.md)) |

## Cite

See `CITATION.cff`: Tarlton, *Hyperparameter Transfer for Muon under CompleteP: Width, Depth, and Training Length at
Small Scale*, technical report, 2026.

## Running

- **v8 on Kaggle:** [`docs/running_on_kaggle.md`](docs/running_on_kaggle.md#v8-tabformer). Attach the TabFormer dataset,
  run twice (~14 h on 2× T4), resume by attaching the previous output.
- **Library tests:** `pip install -e .[dev] && pytest`.

## Built on

- EleutherAI [`nanoGPT-mup`](https://github.com/EleutherAI/nanoGPT-mup/tree/completep), `completep` branch.
- Dey et al., [CompleteP](https://arxiv.org/abs/2505.01618); Essential AI, [Practical Efficiency of Muon for Pretraining](https://arxiv.org/abs/2505.02222).
- IBM [TabFormer](https://github.com/IBM/TabFormer) synthetic credit-card transactions (Altman, 2019; Padhi et al., 2021).
