"""Small building blocks for adding CompleteP to your own transformer.

Four changes make a pre-LN transformer CompleteP-ready (see ``examples/bring_your_own_model.py``):

1. Scale every residual branch: ``x = x + scaling.residual_multiplier * branch(norm(x))``.
2. Use :class:`MuReadout` for an untied output layer (or multiply the final hidden state by
   ``scaling.output_multiplier`` before a tied readout).
3. Use ``scaling.attention_scale(head_dim)`` (1/d_head) as the softmax scale.
4. Call :func:`init_hidden_` after construction so in-block matrices start at std base_std / sqrt(m).
"""
from __future__ import annotations

import torch
import torch.nn as nn

from .scaling import Scaling


class MuReadout(nn.Linear):
    """Output layer that multiplies its input by ``output_multiplier`` (muP: 1/m) before the linear map."""

    def __init__(self, in_features: int, out_features: int, scaling: Scaling, bias: bool = False, **kw):
        super().__init__(in_features, out_features, bias=bias, **kw)
        self.output_multiplier = scaling.output_multiplier

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return super().forward(x * self.output_multiplier)


class ScaledResidual(nn.Module):
    """``x + residual_multiplier * branch(norm(x))``: one pre-LN residual branch with CompleteP's depth scaling."""

    def __init__(self, norm: nn.Module, branch: nn.Module, scaling: Scaling):
        super().__init__()
        self.norm, self.branch = norm, branch
        self.residual_multiplier = scaling.residual_multiplier

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.residual_multiplier * self.branch(self.norm(x))


@torch.no_grad()
def init_hidden_(model: nn.Module, scaling: Scaling, base_std: float = 0.02, roles=None) -> None:
    """Re-initialize hidden matrices N(0, base_std / sqrt(m)), embeddings and readout N(0, base_std), biases 0."""
    from .groups import classify_parameters

    roles = roles or classify_parameters(model)
    params = dict(model.named_parameters())
    for name, role in roles.roles.items():
        p = params[name]
        if role == "hidden_matrix":
            p.normal_(0.0, scaling.hidden_init_std(base_std))
        elif role in ("embedding", "readout"):
            p.normal_(0.0, base_std)
        elif name.endswith("bias"):
            p.zero_()
