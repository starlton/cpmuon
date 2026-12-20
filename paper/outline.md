# Paper outline (working draft)

Status: **not ready to write.** Current evidence is small-scale (≤ 50M non-embedding params, ≤ 8M tokens per run,
mostly one seed). This file tracks what a paper would claim and what evidence each claim still needs.

## Working title options

- *Does CompleteP transfer to Muon? Width and depth hyperparameter transfer for spectral optimizers*
- *The Muon width rule depends on training length* (only if v4 §13 supports H7)

## Candidate claims and evidence status

| # | Claim | Evidence so far | Needed before writing |
|---|---|---|---|
| C1 | With Kimi-scaled Muon, the AdamW μP width table (hidden LR ∝ 1/m_d) transfers; the spectral 1/√m_d rule drifts. | v3: 2 seeds, widths 128–1024, 1k steps; gap 9× seed noise. | ≥ 3 seeds; widths to ≥ 2048; longer horizons (v4 §13); a second dataset; WD-coupling ablation. This contradicts Qiu et al. and Zheng et al., so it needs the strongest evidence. |
| C2 | CompleteP's depth rule (α = 1, no depth factor on Muon's hidden LR) transfers for Muon from a ≥ 4-layer base; α = ½ drifts and goes lazy. | v4: 2 seeds, depths 2–32 (per-seed drift +0.01 / +0.08 from base 4). μP-only (α = 0) transfers the LR equally; α = 1 wins on laziness and loss. | ≥ 3 seeds; depth to 64+; mechanism for the 2→4 shift. Overlaps with Complete Scion (2611.15291); position as Muon-specific confirmation. |
| C3 | The right Muon width exponent changes with training length. | Hint: 10-step coordinate check vs 1k-step sweeps disagree. v4 §13 inconclusive (optima off the grid); the best LR falls ≥ 1.7 octaves from 1k to 4k steps. | v6: within-rule slope +0.080 ± 0.021 per doubling of steps (1k→4k, t = 3.9, 2–3 seeds); no further shift at 8k (1 seed). Real but partial: does not reach −0.5. Needs seeds at 8k and a 16k point to show the plateau, and a WD-coupling ablation for the rest of the gap. |
| C4 | NorMuon beats Muon by ~0.01 at ≥ 8 layers when each is tuned (not at 4), keeps CompleteP transfer; the gain does not grow with training length. | v4: tie at 1k steps (3 seeds); −0.018 at 2k steps, 16 layers, matched LR (1 seed). Keeps transfer (drift +0.07 width, +0.01 depth). | v5 §13b (each optimizer tuned at 1k and 4k steps, paired seeds). Incremental vs the NorMuon paper unless tied to C3. |

## Figures (planned)

1. Optimal LR vs width for both Muon width rules, SP and AdamW (exists: `results/2026-12-07_v3_kaggle_fineweb/figures/07a_*`, `07c_*`).
2. Optimal LR vs depth for α ∈ {0, ½, 1}, seeds as separate lines (v4 `08d_*`).
3. Relative block change vs depth (laziness) (v3 `09_*`).
4. Width-rule drift vs training length (v4 `13_*`, extended).
5. Zero-shot transfer to the target model (v3 `10a_*`).

## Related work to position against

See `docs/literature.md`: Dey et al. 2025 (CompleteP), Shah et al. 2025 (Muon + μP), Pot et al. 2026 (Complete Scion),
Qiu et al. 2025, Zheng et al. 2026, Mlodozeniec et al. 2025 (Complete(d)P), Kosson et al. 2025.

## Compute plan for a paper-grade version

The free Kaggle tier (2× T4, fp32, 30 h/week) is enough for the small-scale claims with seeds. Claims at ≥ 1024
width and ≥ 16k steps need Ampere+ GPUs (`standard` / `full` profiles, bf16).
