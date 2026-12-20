# cpmuon

**Tune small, train big, with Muon.** `cpmuon` adds CompleteP hyperparameter transfer (muP in width, depth-scaled
residuals) to transformers trained with a Muon/AdamW hybrid, so a learning rate tuned on a 128-wide, 4-layer proxy can
be reused on a much wider and deeper model.

```bash
pip install cpmuon            # torch and numpy; add [analysis] for pandas + matplotlib
```

## Thirty seconds

```python
import cpmuon
from cpmuon.models import GPT, GPTConfig

proxy = cpmuon.Scaling(width=128, depth=4, base_width=128, base_depth=4)
# ... sweep the learning rate on GPT(GPTConfig(vocab_size=V), proxy) and keep the best, lr ...

target = proxy.with_shape(width=2048, depth=24)          # every multiplier follows from the shape
model = GPT(GPTConfig(vocab_size=V), target)
opt = cpmuon.make_optimizer(model, target, lr=lr)       # Muon on hidden matrices, AdamW elsewhere
```

## Your own model: four changes

```python
from cpmuon.nn import ScaledResidual, MuReadout, init_hidden_

x = x + sc.residual_multiplier * branch(norm(x))   # 1. scale residual branches (or use ScaledResidual)
head = MuReadout(width, n_out, sc)                  # 2. output multiplier 1/m
scale = sc.attention_scale(head_dim)                # 3. 1/d_head softmax scale
init_hidden_(model, sc)                             # 4. hidden matrices N(0, 0.02/sqrt(m))

roles = cpmuon.classify_parameters(model); print(roles.summary(model))   # check every parameter's role once
opt = cpmuon.make_optimizer(model, sc, lr=lr, roles=roles)
```

See `examples/bring_your_own_model.py` for a complete small transaction model.

## What is in it

| | |
|---|---|
| `Scaling` | every multiplier (residual, output, init, LR, weight decay, epsilon) from base and target shapes |
| `MuonAdamW`, `make_optimizer` | the hybrid: Muon with Newton-Schulz (or Polar Express, NorMuon) and Kimi RMS scaling, AdamW for the rest; fused QKV orthogonalized per block |
| `classify_parameters` | assigns embedding / readout / hidden matrix / hidden vector / final vector roles, with a readable summary |
| `coord_check`, `growth_exponents` | check that activations stay the same size as width grows |
| `optimum`, `drift`, `regret`, `analyze_sweep` | measure whether a learning rate transferred |
| `TransferLaw` | how the optimal LR moves with width and training length; fit your own or start from the paper's |
| `suggest_proxy` | proxy shape, training length and LR grid for a target model |

## Defaults and why

- **Width rule `"mup"` (1/m for Muon's hidden LR).** In the accompanying report it transferred from width 128 to 1024
  (drift +0.03 octaves per doubling) at every training length tested; `"spectral"` (1/sqrt m) drifted by -0.35 at 1k
  steps. The gap closes with longer training (see `docs/the_law.md`).
- **alpha = 1 with no depth factor on Muon's LR.** Transferred from 4 to 32 layers. Tune on a proxy with at least 4
  layers.
- **Coupled weight decay** (lr x wd constant in width). Decoupling it did not help.
- **Train the proxy as long as the target**, or shift its learning rate with `TransferLaw.shift_lr`: the optimum falls
  about one octave per doubling of steps early on.

These come from small models (up to 59M parameters, 45M tokens). Check them at your scale with `coord_check` and one
transfer test before relying on them.

## Correctness

The test suite (`pytest`) checks the optimizer against `torch.optim.AdamW`, the orthogonalizers, parameter roles, the
law fit on synthetic data, a coordinate check, and exact parity with the research code that produced the report's
1,242 runs (same weights, same optimizer settings, same parameters after three steps).

## Cite

If you use `cpmuon`, please cite the technical report: Tarlton, *Hyperparameter Transfer for Muon under CompleteP:
Width, Depth, and Training Length at Small Scale* (2026).
