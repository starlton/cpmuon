# Changelog

## 0.1.0 (2026-12-19)

First release.

- `Scaling`: CompleteP / muP / SP multipliers from base and target shapes; Muon width rules `"mup"` (1/m), `"spectral"`
  (1/sqrt m) or any exponent; depth exponent `alpha`.
- `MuonAdamW` and `make_optimizer`: Muon (Newton-Schulz, Polar Express, NorMuon; Kimi RMS scaling) for hidden matrices,
  AdamW for the rest, in one optimizer; fused QKV orthogonalized per block; works with torch LR schedulers.
- `classify_parameters` / `param_groups`: parameter roles for arbitrary pre-LN transformers, with a readable summary.
- `cpmuon.nn`: `MuReadout`, `ScaledResidual`, `init_hidden_`.
- `cpmuon.models.GPT`: the reference model used for every experiment in the report.
- `coord_check`, `growth_exponents`, `plot_coord_check`.
- `optimum`, `drift`, `regret`, `analyze_sweep`.
- `TransferLaw`: fit, predict, intervals, `anchored`, `shift_lr`; `TransferLaw.paper()` loads the FineWeb-edu fit.
- `suggest_proxy`: proxy shape, training length and LR grid for a target model.
- Tests include exact parity with the research code behind the report's results.
