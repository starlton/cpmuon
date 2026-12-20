import torch

from cpmuon import Scaling, coord_check, growth_exponents, make_optimizer
from cpmuon.models import GPT, GPTConfig


def run(param):
    def build(w):
        sc = Scaling(width=w, depth=2, base_width=32, base_depth=2, param=param)
        m = GPT(GPTConfig(vocab_size=64, block_size=16, head_dim=16), sc)
        return m, make_optimizer(m, sc, lr=2 ** -5)
    gen = torch.Generator().manual_seed(0)
    data = [torch.randint(0, 64, (8, 17), generator=gen) for _ in range(6)]
    recs = coord_check(build, [32, 64, 128, 256], lambda i: (data[i][:, :-1], data[i][:, 1:]), steps=6)
    return growth_exponents(recs)["residual stream"]


def test_completep_flat_sp_grows():
    cp, sp = run("completep"), run("sp")
    assert abs(cp) < 0.35 and sp > cp + 0.3, (cp, sp)
