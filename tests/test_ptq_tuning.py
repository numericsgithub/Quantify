"""Tests for utils/ptq_tuning.py: LSB tuning and bit allocation of calibrated
fixed-point quantizers against a model-level objective."""

import brevitas.nn as qnn
import torch
import torch.nn as nn

from quantizers import FixedPointPerTensorActivationQuant, FixedPointPerTensorWeightQuant, QuantRMSNorm
from quantizers.manager import QuantizerManager
from utils.ptq_tuning import (
    allocate_bits, fixed_point_quantizers, get_format, restore, sensitivity_profile, snapshot, tune_lsbs)


class Toy(nn.Module):
    def __init__(self):
        super().__init__()
        self.inp = qnn.QuantIdentity(act_quant=FixedPointPerTensorActivationQuant, bit_width=12,
                                     return_quant_tensor=False)
        self.fc1 = qnn.QuantLinear(16, 32, bias=False, weight_quant=FixedPointPerTensorWeightQuant,
                                   weight_bit_width=12, return_quant_tensor=False)
        self.mid = qnn.QuantIdentity(act_quant=FixedPointPerTensorActivationQuant, bit_width=12,
                                     return_quant_tensor=False)
        self.fc2 = qnn.QuantLinear(32, 4, bias=False, weight_quant=FixedPointPerTensorWeightQuant,
                                   weight_bit_width=12, return_quant_tensor=False)

    def forward(self, x):
        return self.fc2(self.mid(self.fc1(self.inp(x))))


def _setup():
    QuantizerManager().reset()
    torch.manual_seed(0)
    m = Toy()
    x = torch.randn(256, 16)
    x[0, 0] = 40.0  # one outlier: coverage-first wastes range on it
    mgr = QuantizerManager()
    mgr.disable_quantization()
    with torch.no_grad():
        ref = m(x)
    mgr.enable_quantization()
    m.train()
    with torch.no_grad():
        m(x)
    m.eval()

    def objective():
        with torch.no_grad():
            return float((m(x) - ref).pow(2).mean() / ref.pow(2).mean())
    return m, objective


def test_fixed_point_quantizers_short_names():
    m, _ = _setup()
    assert set(fixed_point_quantizers(m)) == {"inp", "fc1.weight_quant", "mid", "fc2.weight_quant"}


def test_tune_lsbs_never_worse_and_snapshot_roundtrip():
    m, objective = _setup()
    quants = fixed_point_quantizers(m)
    before, snap = objective(), snapshot(quants)
    after = tune_lsbs(quants, objective, radius=3)
    assert after <= before
    assert abs(after - objective()) < 1e-12
    restore(quants, snap)
    assert abs(objective() - before) < 1e-12


def test_profile_and_allocation_respect_budget_and_save_bits():
    m, objective = _setup()
    quants = fixed_point_quantizers(m)
    base = objective()
    prof = sensitivity_profile(quants, objective, range(12, 1, -1), radius=1)
    assert all(max(p) == 12 for p in prof.values())
    budget = 1e-3
    formats = allocate_bits(quants, prof, budget, base)
    assert sum(b for b, _ in formats.values()) < 4 * 12
    assert {n: get_format(q) for n, q in quants.items()} == formats
    # predicted (additive) increase is within budget; the real one is close
    assert objective() - base < 3 * budget


def test_rejected_formats_are_skipped():
    QuantizerManager().reset()
    norm = QuantRMSNorm(8, bit_width=8)
    norm.train()
    with torch.no_grad():
        norm(torch.randn(16, 8))
    norm.eval()
    x = torch.randn(16, 8)

    def objective():
        with torch.no_grad():
            return float(norm(x).pow(2).mean())
    gamma = fixed_point_quantizers(norm)["weight_quant"]
    bw, lsb = get_format(gamma)
    # lsb = -bw would give gamma_frac == gamma_bits: QuantRMSNorm raises ValueError
    gamma.search_result_lsb.fill_(-(bw - 1))
    tune_lsbs({"g": gamma}, objective, radius=2)
    assert get_format(gamma)[1] >= -(bw - 1)
