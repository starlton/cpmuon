# Related work

Notes from a literature survey on 2026-12-07. Papers were read through online extracts (arXiv HTML/PDF via
web fetch). Some tables came through garbled, so **check exact exponents against the PDFs before citing**.

## Parameterization and hyperparameter transfer

| Paper | Prescription relevant to us | Relation to our results |
|---|---|---|
| Dey et al., *Don't be lazy: CompleteP enables compute-efficient deep transformers*, NeurIPS 2025 — [arXiv 2505.01618](https://arxiv.org/abs/2505.01618), [code](https://github.com/EleutherAI/nanoGPT-mup/tree/completep) | Residual branches × L^−α, α = 1 ("CompleteP"); hidden LR × L^(α−1); Adam ε × L^−α. Derived and tested for AdamW, base depth 2. α = 1 is the only setting with complete (non-lazy) feature learning. | Our base implementation. We extend the depth rule to Muon. |
| Shah et al. (Essential AI), *Practical Efficiency of Muon for Pretraining* — [arXiv 2505.02222](https://arxiv.org/abs/2505.02222) | Muon update × 0.2·√max(m,n) ("Kimi" RMS matching), then the AdamW μP table unchanged (hidden LR ∝ 1/width). Telescoping (η, λ) sweep. Width only, 34 layers fixed, up to 3.7B. | **Agrees** with our width result (1/m_d transfers). |
| Pot et al., *Complete Scion* — [arXiv 2611.15291](https://arxiv.org/abs/2611.15291) | Constrained spectral optimizers: residual × L^−α, hidden LR × L^(α−1), hidden LMO ∝ √(d_out/d_in)·UVᵀ. α = 1 is the only α with lower loss as depth grows; α = ½ approaches a linearised (lazy) regime at rate 1/√L. nanoGPT on FineWeb, width 768, depths 2–32, 5.1k iterations, 3 seeds. Says results "can also apply to Muon, provided that the components relying on Adam are scaled appropriately". Appendix mentions "non stability we observe at small depth". | **Agrees** on depth (α = 1; α = ½ lazy). |
| Qiu et al. (NYU), *Hyperparameter Transfer Enables Consistent Gains of Matrix-Preconditioned Optimizers Across Scales* — [arXiv 2512.05620](https://arxiv.org/abs/2512.05620) | Muon LR ∝ √(d_out/d_in) (hidden width exponent 0); residual × 1/L; no LR depth factor for Muon. Reports that Kimi scaling + Adam-μP 1/d_in "transferred poorly" and plain 1/d_in "undershoots". Independent weight decay ∝ 1/width near-optimal across optimizers. Optimal LR decreases slowly with training horizon. Width 128→4096 at 100M tokens (OpenWebText); depth 3→192. | **Disagrees** with our width result. Agrees on depth. |
| Zheng et al., *Spectral Condition for μP under Width–Depth Scaling* — [arXiv 2603.00541](https://arxiv.org/abs/2603.00541), [code](https://github.com/ML-GSAI/Width-Depth-muP) | For Kimi-scaled Muon: residual × 1/L, hidden LR ∝ 1/√width, hidden WD ∝ √width (LR·WD constant), no depth factor. Base (n, L) = (256, 4); GPT-2 on OpenWebText, 300M tokens. Notes finite-size transfer is not guaranteed. | **Disagrees** on width (this is our "spectral" rule, which drifted). Agrees on depth. Uses base depth 4. |
| Mlodozeniec et al. (Apple), *Completed Hyperparameter Transfer across Modules, Width, Depth, Batch & Duration* — [arXiv 2512.22382](https://arxiv.org/abs/2512.22382) | AdamW only. Complete(d)P: CompleteP plus batch-size and training-duration rules (η, λ ∝ √κ for batch × κ; keeps the AdamW EMA timescale constant); per-module LR multipliers (~1.3× speedup at 7.2B). Embedding ε ∝ 1/width (says Dey et al. derived this incorrectly). Tunes on a 4-layer, 50M proxy. Notes transfer degrades at small scales. | Consistent; suggests a 4-layer base and rules for batch/duration. |
| Kosson et al. — [arXiv 2510.19093](https://arxiv.org/abs/2510.19093) | μP's alignment assumptions hold only briefly early in training; weight decay, not μP, stabilises update dynamics across widths later. AdamW only. | A candidate explanation for our width disagreement (training-length dependence; tested in v4 §13). |
| Fan et al. — [arXiv 2510.15262](https://arxiv.org/abs/2510.15262) | AdamW: singular values scale as √(η/λ); λ ∝ √d with η ∝ 1/d. | Background on WD scaling. |
| Ren et al., HyperP — [arXiv 2603.28743](https://arxiv.org/abs/2603.28743) | Muon on a Frobenius sphere; optimal LR ∝ D^−0.32 in data. | Duration rule to test later. |

## Muon variants (candidates to beat Muon)

| Variant | Update change | Reported gain | Status here |
|---|---|---|---|
| NorMuon — [arXiv 2510.05491](https://arxiv.org/abs/2510.05491) (ICML 2026) | After NS, divide each output row by its running RMS (β₂ ≈ 0.95), rescale to RMS 0.2. Also used in the modded-nanogpt speedrun record. | 1.1B: 21.7% vs 10.4% steps saved over AdamW; 5.4B: 13.9% vs 6.1% | CPU screen: beat Muon on 3/3 paired seeds (−0.0057 ± 0.0019). Tested at scale in v4 §12. |
| Polar Express — [arXiv 2505.16932](https://arxiv.org/abs/2505.16932) (ICLR 2026) | Per-iteration optimal NS coefficients (Algorithm 1). | GPT-2-Large, 1B tokens: 3.398 → 3.340 | CPU screen: tie. v4 §12. |
| AdaMuon — [arXiv 2507.11005](https://arxiv.org/abs/2507.11005) | Elementwise second moment after NS. | ~3% faster than Muon | Not tested (heavier; LR scaling differs). |
| Muon+ — [arXiv 2602.21545](https://arxiv.org/abs/2602.21545) | Column-then-row normalization after NS. | GPT-124M PPL 29.7 → 27.6 | Not tested. |
| Cautious weight decay — [arXiv 2510.12402](https://arxiv.org/abs/2510.12402) | Apply WD only where update and weight agree in sign. | OLMo-1B with Muon, 100B tokens: 2.51 → 2.42 | Not tested (WD matters little at 1k steps). |
| MARS-M — [arXiv 2510.21800](https://arxiv.org/abs/2510.21800) | Variance-reduced momentum before NS. | Small | Not tested. |
| Turbo-Muon — [arXiv 2512.04632](https://arxiv.org/abs/2512.04632) | AOL preconditioning, 4 NS steps. | Speed only (~3%) | Not tested. |
| MuonClip / QK-clip (Kimi K2) | Clip QK logits by rescaling W_q, W_k. | Stability at scale | Not relevant at our scale. |

## Open disagreement to resolve

Our runs say hidden Muon LR ∝ m_d^−0.91 (Muon-paper rule ≈ −1 transfers; the √ rule drifts at 9× seed noise).
Qiu et al. and Zheng et al. say ≈ −0.5. Candidate explanations, in order of how cheaply we can test them:

1. **Training length.** Our runs are 4M tokens, theirs 100M+. Our 10-step coordinate check favoured −0.5. Tested in v4 §13.
2. **Weight-decay coupling.** We keep LR·WD constant; Qiu et al. use LR-independent WD ∝ 1/width.
3. **Scale and data.** Widths to 1024 vs 4096; FineWeb-edu vs OpenWebText; context 128 vs 1024.
