import math

import pytest
import torch

from cpmuon import MuonAdamW, newton_schulz5, polar_express


@pytest.mark.parametrize("shape", [(64, 64), (32, 96), (96, 32)])
def test_orthogonalizers_flatten_spectrum(shape):
    """NS5/Polar Express push singular values toward 1 (not exactly: Muon trades accuracy for speed)."""
    torch.manual_seed(0)
    G = torch.randn(*shape)
    for f in (newton_schulz5, polar_express):
        s = torch.linalg.svdvals(f(G))
        assert s.max() < 1.3 and 0.6 < s.median() < 1.2, (f.__name__, s.min(), s.max())
        if shape[0] != shape[1]:          # well-conditioned rectangular input: every direction is lifted
            assert s.min() > 0.3, (f.__name__, s.min())


def test_muon_update_rms_matches_kimi():
    torch.manual_seed(0)
    p = torch.nn.Parameter(torch.zeros(48, 32))
    p.grad = torch.randn(48, 32)
    opt = MuonAdamW([dict(params=[p], use_muon=True, lr=1.0, nesterov=False, momentum=0.0)])
    opt.step()
    rms = p.detach().pow(2).mean().sqrt().item()
    # 0.2 * sqrt(max(m, n)) * O with ||O||_F^2 ~ min(m, n): RMS ~ 0.2 * sqrt(max/ (max*min) * min) = 0.2
    assert rms == pytest.approx(0.2, rel=0.25)


def test_adamw_branch_matches_torch():
    torch.manual_seed(0)
    a = torch.nn.Parameter(torch.randn(7, 5))
    b = torch.nn.Parameter(a.detach().clone())
    ours = MuonAdamW([dict(params=[a], lr=0.01, weight_decay=0.1)], betas=(0.9, 0.95), eps=1e-8)
    ref = torch.optim.AdamW([b], lr=0.01, weight_decay=0.1, betas=(0.9, 0.95), eps=1e-8)
    for _ in range(5):
        g = torch.randn(7, 5)
        a.grad, b.grad = g.clone(), g.clone()
        ours.step()
        ref.step()
    assert torch.allclose(a, b, atol=1e-6)


def test_split_orthogonalizes_blocks_separately():
    torch.manual_seed(0)
    p = torch.nn.Parameter(torch.zeros(3 * 16, 16))
    g = torch.randn(48, 16)
    g[:16] *= 100.0                      # a huge Q block must not swamp K and V
    p.grad = g
    opt = MuonAdamW([dict(params=[p], use_muon=True, lr=1.0, split=3, momentum=0.0, nesterov=False)])
    opt.step()
    norms = [blk.norm().item() for blk in p.detach().chunk(3)]
    assert max(norms) / min(norms) < 1.5


def test_rejects_bad_groups():
    with pytest.raises(ValueError):
        MuonAdamW([dict(params=[torch.nn.Parameter(torch.zeros(4))], use_muon=True)])
    with pytest.raises(ValueError):
        MuonAdamW([dict(params=[torch.nn.Parameter(torch.zeros(4, 4))], use_muon=True, split=3)])
    with pytest.raises(ValueError):
        MuonAdamW([dict(params=[torch.nn.Parameter(torch.zeros(4, 4))], variant="nope")])


def test_set_base_lr_and_variants():
    p = torch.nn.Parameter(torch.randn(8, 8))
    for v in ("muon", "pe", "normuon", "normuon_pe"):
        opt = MuonAdamW([dict(params=[p], use_muon=True, lr_scale=0.5, variant=v)])
        opt.set_base_lr(0.1)
        assert opt.param_groups[0]["lr"] == pytest.approx(0.05)
        p.grad = torch.randn(8, 8)
        opt.step()
        assert torch.isfinite(p).all()
