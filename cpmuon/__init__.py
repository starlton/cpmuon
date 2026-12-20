"""cpmuon: CompleteP hyperparameter transfer for Muon/AdamW hybrid optimizers.

Tune on a small proxy, reuse the learning rate on a wider and deeper model::

    import cpmuon
    sc = cpmuon.Scaling(width=1024, depth=24, base_width=128, base_depth=4)   # width_rule="mup", alpha=1
    model = cpmuon.models.GPT(cpmuon.models.GPTConfig(vocab_size=50304), sc)
    opt = cpmuon.make_optimizer(model, sc, lr=2**-7)                          # Muon on hidden matrices, AdamW elsewhere

For your own model, see cpmuon.nn and examples/bring_your_own_model.py.
"""
from . import models, nn
from .coord import coord_check, growth_exponents, plot_coord_check
from .groups import ParamRoles, classify_parameters, make_optimizer, param_groups
from .law import TransferLaw
from .optim import MuonAdamW, newton_schulz5, polar_express
from .proxy import ProxyPlan, suggest_proxy
from .scaling import Scaling
from .schedule import warmup_cosine, warmup_cosine_lambda
from .transfer import analyze_sweep, drift, optimum, regret

__version__ = "0.1.0"

__all__ = ["Scaling", "MuonAdamW", "make_optimizer", "param_groups", "classify_parameters", "ParamRoles",
           "TransferLaw", "suggest_proxy", "ProxyPlan", "coord_check", "growth_exponents", "plot_coord_check",
           "optimum", "drift", "regret", "analyze_sweep", "warmup_cosine", "warmup_cosine_lambda",
           "newton_schulz5", "polar_express", "models", "nn"]
