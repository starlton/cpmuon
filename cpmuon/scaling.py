"""Scaling rules: how every multiplier changes when a model gets wider, deeper or both.

Everything is expressed relative to a *base* shape (the proxy you tune on). With ``width == base_width`` and
``depth == base_depth`` every multiplier is 1, so the base model trains exactly as tuned.

References
----------
- muP: Yang et al., "Tensor Programs V" (2022).
- CompleteP: Dey et al., "Don't be lazy: CompleteP enables compute-efficient deep transformers" (2025).
- Muon width rules: Essential AI (2025, arXiv 2505.02222) use the AdamW muP table (1/m); Qiu et al. (2025) and
  Zheng et al. (2026) argue for 1/sqrt(m). See ``docs/the_law.md`` for how the better choice depends on training length.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, replace
from typing import Union

WIDTH_RULES = {"mup": -1.0, "adam_table": -1.0, "spectral": -0.5}
PARAMS = ("completep", "mup", "sp")


@dataclass(frozen=True)
class Scaling:
    """Width/depth parameterization of one model relative to a tuned base shape.

    Parameters
    ----------
    width, depth: shape of this model (hidden size, number of residual blocks).
    base_width, base_depth: shape of the proxy the hyperparameters were tuned on.
    param: ``"completep"`` (muP in width + residual branches scaled by depth^-alpha), ``"mup"`` (width only) or
        ``"sp"`` (standard parameterization, no rescaling; for comparisons).
    alpha: CompleteP depth exponent. ``1.0`` is CompleteP proper; ``0.5`` is the earlier depth-muP choice.
    width_rule: how Muon's hidden-matrix learning rate scales with the width multiplier m. ``"mup"`` (= m^-1, the AdamW
        muP table; recommended), ``"spectral"`` (= m^-1/2) or a float exponent.
    """

    width: int
    depth: int
    base_width: int = 128
    base_depth: int = 2
    param: str = "completep"
    alpha: float = 1.0
    width_rule: Union[str, float] = "mup"

    def __post_init__(self):
        if self.param not in PARAMS:
            raise ValueError(f"param must be one of {PARAMS}, got {self.param!r}")
        if isinstance(self.width_rule, str) and self.width_rule not in WIDTH_RULES:
            raise ValueError(f"width_rule must be one of {sorted(WIDTH_RULES)} or a float, got {self.width_rule!r}")
        for name in ("width", "depth", "base_width", "base_depth"):
            if getattr(self, name) <= 0:
                raise ValueError(f"{name} must be positive")

    # ------------------------------------------------------------------ shape multipliers
    @property
    def is_mup(self) -> bool:
        return self.param in ("completep", "mup")

    @property
    def m_d(self) -> float:
        """Width multiplier m = width / base_width (1 under SP, where nothing is rescaled)."""
        return self.width / self.base_width if self.is_mup else 1.0

    @property
    def depth_mult(self) -> float:
        """Depth multiplier L_m = depth / base_depth."""
        return self.depth / self.base_depth

    @property
    def _alpha(self) -> float:
        return self.alpha if self.param == "completep" else 0.0

    @property
    def muon_width_exponent(self) -> float:
        return WIDTH_RULES[self.width_rule] if isinstance(self.width_rule, str) else float(self.width_rule)

    # ------------------------------------------------------------------ forward-pass multipliers
    @property
    def residual_multiplier(self) -> float:
        """Multiply every residual branch output by this: ``x = x + residual_multiplier * f(norm(x))``."""
        return self.depth_mult ** (-self._alpha)

    @property
    def output_multiplier(self) -> float:
        """Multiply the final hidden state by this before the readout (muP: 1/m)."""
        return 1.0 / self.m_d if self.is_mup else 1.0

    def attention_scale(self, head_dim: int) -> float:
        """Softmax temperature: 1/d_head under muP, 1/sqrt(d_head) under SP."""
        return 1.0 / head_dim if self.is_mup else 1.0 / math.sqrt(head_dim)

    def hidden_init_std(self, base_std: float = 0.02) -> float:
        """Init std for hidden (in-block) weight matrices: base_std / sqrt(m) under muP."""
        return base_std / math.sqrt(self.m_d) if self.is_mup else base_std

    # ------------------------------------------------------------------ optimizer multipliers
    @property
    def depth_lr_multiplier(self) -> float:
        """CompleteP hidden learning-rate depth factor L_m^(alpha-1) (1 for alpha=1)."""
        return self.depth_mult ** (self._alpha - 1.0) if self.param == "completep" else 1.0

    def hidden_width_lr_multiplier(self, optimizer: str = "muon") -> float:
        """Width part of the hidden-matrix LR multiplier: 1/m for AdamW, m^width_exponent for Muon."""
        if not self.is_mup:
            return 1.0
        if optimizer == "muon":
            return self.m_d ** self.muon_width_exponent
        return 1.0 / self.m_d

    def hidden_matrix_lr_multiplier(self, optimizer: str = "muon") -> float:
        return self.hidden_width_lr_multiplier(optimizer) * self.depth_lr_multiplier

    def hidden_weight_decay(self, weight_decay: float, optimizer: str = "muon") -> float:
        """Coupled decay for hidden matrices: wd / (width LR multiplier), so lr * wd stays constant in width."""
        if not self.is_mup:
            return weight_decay
        return weight_decay / self.hidden_width_lr_multiplier(optimizer)

    def embedding_eps(self, eps: float) -> float:
        return eps / self.m_d if self.is_mup else eps

    def hidden_eps(self, eps: float) -> float:
        return eps / self.m_d * self.depth_mult ** (-self._alpha) if self.is_mup else eps

    # ------------------------------------------------------------------ helpers
    def with_shape(self, width: int | None = None, depth: int | None = None) -> "Scaling":
        """Same rules, another shape (e.g. the target model for a tuned proxy)."""
        return replace(self, width=width or self.width, depth=depth or self.depth)

    def describe(self) -> str:
        rows = [
            ("width multiplier m", self.m_d), ("depth multiplier L_m", self.depth_mult),
            ("residual branch multiplier", self.residual_multiplier), ("output (logit) multiplier", self.output_multiplier),
            ("hidden init std (base 0.02)", self.hidden_init_std()),
            ("Muon hidden LR multiplier", self.hidden_matrix_lr_multiplier("muon")),
            ("AdamW hidden LR multiplier", self.hidden_matrix_lr_multiplier("adamw")),
            ("hidden vector LR multiplier", self.depth_lr_multiplier),
        ]
        head = f"Scaling({self.param}, alpha={self.alpha}, width_rule={self.width_rule}): " \
               f"{self.base_width}w x {self.base_depth}L -> {self.width}w x {self.depth}L"
        return "\n".join([head] + [f"  {k:<30s} {v:.6g}" for k, v in rows])
