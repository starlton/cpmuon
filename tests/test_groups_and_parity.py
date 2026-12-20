import math
import sys

import pytest
import torch
import torch.nn as nn

import cpmuon
from cpmuon import Scaling, classify_parameters, make_optimizer, param_groups
from cpmuon.models import GPT, GPTConfig

from conftest import ROOT


def tiny(width=64, depth=3, **kw):
    sc = Scaling(width=width, depth=depth, base_width=32, base_depth=2, **kw)
    return GPT(GPTConfig(vocab_size=97, block_size=16, head_dim=16), sc), sc


def test_gpt_roles():
    model, sc = tiny()
    r = classify_parameters(model)
    assert set(r.names("embedding")) == {"transformer.wte.weight", "transformer.wpe.weight"}   # lm_head tied
    assert len(r.names("hidden_matrix")) == 4 * 3
    assert {n for n, s in r.splits.items() if s == 3} == {f"transformer.h.{i}.attn.c_attn.weight" for i in range(3)}
    assert set(r.names("final_vector")) == {"transformer.ln_f.weight", "transformer.ln_f.bias"}
    assert len(r.names("hidden_vector")) == 3 * 8
    assert "hidden_matrix" in r.summary(model)


def test_every_parameter_in_exactly_one_group():
    model, sc = tiny()
    groups = param_groups(model, sc)
    ids = [id(p) for g in groups for p in g["params"]]
    assert len(ids) == len(set(ids)) == len({id(p) for p in model.parameters()})


class CustomBlock(nn.Module):
    def __init__(self, d, sc):
        super().__init__()
        self.mix = cpmuon.nn.ScaledResidual(nn.LayerNorm(d), nn.Sequential(nn.Linear(d, 2 * d), nn.GELU(), nn.Linear(2 * d, d)), sc)

    def forward(self, x):
        return self.mix(x)


class Custom(nn.Module):
    def __init__(self, sc, n_features=10, n_out=3):
        super().__init__()
        self.inp = nn.Embedding(50, sc.width)
        self.blocks = nn.ModuleList([CustomBlock(sc.width, sc) for _ in range(sc.depth)])
        self.norm = nn.LayerNorm(sc.width)
        self.head = cpmuon.nn.MuReadout(sc.width, n_out, sc)

    def forward(self, x):
        h = self.inp(x)
        for b in self.blocks:
            h = b(h)
        return self.head(self.norm(h))


def test_custom_model_roles_and_training_step():
    sc = Scaling(width=64, depth=4, base_width=32, base_depth=2)
    m = Custom(sc)
    r = classify_parameters(m)
    assert r.names("readout") == ["head.weight"] and set(r.names("final_vector")) == {"norm.weight", "norm.bias"}
    cpmuon.nn.init_hidden_(m, sc, roles=r)
    opt = make_optimizer(m, sc, lr=1e-2, roles=r)
    x = torch.randint(0, 50, (4, 6))
    loss = m(x).pow(2).mean()
    loss.backward()
    opt.step()
    assert all(torch.isfinite(p).all() for p in m.parameters())


def test_unclassifiable_linear_raises():
    class Bad(nn.Module):
        def __init__(self):
            super().__init__()
            self.blocks = nn.ModuleList([nn.Linear(4, 4)])
            self.head = nn.Linear(4, 2)
    with pytest.raises(ValueError, match="head.weight"):
        classify_parameters(Bad())
    r = classify_parameters(Bad(), overrides={"head.weight": "readout", "head.bias": "final_vector"})
    assert r.roles["head.weight"] == "readout"


# ---------------------------------------------------------------- parity with the research code behind the report
@pytest.fixture(scope="module")
def legacy():
    sys.path.insert(0, str(ROOT / "legacy"))
    import cpmuon_v7.model as lm
    import cpmuon_v7.optim as lo
    return lm, lo


@pytest.mark.parametrize("param,rule,opt", [("completep", "adam_table", "muon"), ("completep", "spectral", "muon"),
                                            ("completep", "adam_table", "adamw"), ("sp", "adam_table", "muon"),
                                            ("mup", "adam_table", "muon")])
def test_parity_with_research_code(legacy, param, rule, opt):
    lm, lo = legacy
    torch.manual_seed(3)
    old = lm.GPT(lm.Cfg(n_layer=4, n_embd=64, head_dim=16, block_size=16, vocab_size=97, param=param, alpha=1.0,
                        base_width=32, base_depth=2))
    torch.manual_seed(3)
    sc = Scaling(width=64, depth=4, base_width=32, base_depth=2, param=param,
                 width_rule="mup" if rule == "adam_table" else rule)
    new = GPT(GPTConfig(vocab_size=97, block_size=16, head_dim=16), sc)
    for (n1, p1), (n2, p2) in zip(old.named_parameters(), new.named_parameters()):
        assert n1 == n2 and torch.equal(p1, p2), n1
    o_old = lo.build_optimizer(old, opt=opt, wd=0.1, muon_width_rule=rule)
    o_new = make_optimizer(new, sc, lr=1.0, optimizer=opt, weight_decay=0.1)
    key = lambda g: tuple(sorted(id(p) for p in g["params"]))
    pid = {id(p): n for n, p in old.named_parameters()}
    nid = {id(p): n for n, p in new.named_parameters()}
    hp_old = {n: (g["lr_scale"], g["weight_decay"], g["eps"], g["use_muon"], g.get("split", 1))
              for g in o_old.param_groups for n in [pid[id(p)] for p in g["params"]]}
    hp_new = {n: (g["lr_scale"], g["weight_decay"], g["eps"], g["use_muon"], g.get("split", 1))
              for g in o_new.param_groups for n in [nid[id(p)] for p in g["params"]]}
    assert hp_old.keys() == hp_new.keys()
    for n in hp_old:
        assert all(math.isclose(a, b, rel_tol=1e-12) if isinstance(a, float) else a == b
                   for a, b in zip(hp_old[n], hp_new[n])), (n, hp_old[n], hp_new[n])
    gen = torch.Generator().manual_seed(0)
    for step in range(3):
        x = torch.randint(0, 97, (4, 16), generator=gen)
        y = torch.randint(0, 97, (4, 16), generator=gen)
        for model, o in ((old, o_old), (new, o_new)):
            for g in o.param_groups:
                g["lr"] = 0.01 * g["lr_scale"]
            _, loss = model(x, y)
            loss.backward()
            o.step()
            o.zero_grad(set_to_none=True)
    for (n1, p1), (n2, p2) in zip(old.named_parameters(), new.named_parameters()):
        assert torch.allclose(p1, p2, atol=1e-6, rtol=1e-5), n1
