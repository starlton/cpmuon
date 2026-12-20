import math

import pytest

from cpmuon import Scaling


def test_base_shape_is_identity():
    sc = Scaling(width=128, depth=2)
    assert sc.m_d == 1 and sc.depth_mult == 1
    assert sc.residual_multiplier == 1 and sc.output_multiplier == 1
    assert sc.hidden_matrix_lr_multiplier("muon") == 1 and sc.hidden_matrix_lr_multiplier("adamw") == 1


def test_completep_multipliers():
    sc = Scaling(width=512, depth=16, base_width=128, base_depth=2)          # m = 4, L_m = 8
    assert sc.residual_multiplier == pytest.approx(1 / 8)                    # alpha = 1
    assert sc.output_multiplier == pytest.approx(1 / 4)
    assert sc.hidden_init_std(0.02) == pytest.approx(0.01)
    assert sc.depth_lr_multiplier == pytest.approx(1.0)                      # no depth factor at alpha = 1
    assert sc.hidden_matrix_lr_multiplier("muon") == pytest.approx(1 / 4)    # "mup" rule
    assert sc.hidden_weight_decay(0.1, "muon") == pytest.approx(0.4)          # lr * wd constant in width
    assert sc.hidden_eps(1e-8) == pytest.approx(1e-8 / 4 / 8)
    assert sc.attention_scale(64) == pytest.approx(1 / 64)


def test_rules_and_alpha():
    sp = Scaling(width=512, depth=16, width_rule="spectral")
    assert sp.hidden_matrix_lr_multiplier("muon") == pytest.approx(0.5)
    assert sp.hidden_matrix_lr_multiplier("adamw") == pytest.approx(0.25)    # AdamW always 1/m
    half = Scaling(width=128, depth=8, alpha=0.5)                            # L_m = 4
    assert half.residual_multiplier == pytest.approx(0.5)
    assert half.depth_lr_multiplier == pytest.approx(4 ** -0.5)
    assert Scaling(width=512, depth=16, width_rule=-0.75).hidden_matrix_lr_multiplier() == pytest.approx(4 ** -0.75)


def test_sp_and_mup_only():
    sp = Scaling(width=512, depth=16, param="sp")
    assert sp.m_d == 1 and sp.residual_multiplier == 1 and sp.attention_scale(64) == pytest.approx(1 / 8)
    mup = Scaling(width=512, depth=16, param="mup")
    assert mup.residual_multiplier == 1 and mup.depth_lr_multiplier == 1 and mup.output_multiplier == pytest.approx(0.25)


def test_validation():
    with pytest.raises(ValueError):
        Scaling(width=128, depth=2, param="nope")
    with pytest.raises(ValueError):
        Scaling(width=128, depth=2, width_rule="nope")
    assert "512w" in Scaling(width=512, depth=4).describe()
