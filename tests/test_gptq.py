"""Tests for utils/gptq.py: GPTQ with Quantify weight quantizers."""
import pytest
import torch
import torch.nn as nn

from quantizers.block_scaled import make_block_scaled
from quantizers.fixedpoint_per_tensor import FixedPointPerTensorQuantizer
from quantizers.manager import QuantizerManager
from utils.gptq import apply_gptq


def _setup(seed=0):
    torch.manual_seed(seed)
    lin = nn.Linear(128, 64, bias=False).double()
    # correlated inputs with a few strong channels: where GPTQ helps most
    base = torch.randn(2048, 16, dtype=torch.float64)
    x = base @ torch.randn(16, 128, dtype=torch.float64) + 0.1 * torch.randn(2048, 128, dtype=torch.float64)
    x[:, :4] *= 8
    return lin, x


def _rtn_err(lin, q, x):
    W = lin.weight.data
    Q = q._quantize(W, q._load_calibration())
    ref = x @ W.T
    return float((x @ Q.T - ref).norm() / ref.norm())


@pytest.mark.parametrize("spec", [("fixed:4", "pow2:8", 32), ("minifloat:2:1", "pow2:8", 32), ("fixed:5", "pow2:5", 16)])
def test_gptq_beats_round_to_nearest_block_scaled(spec):
    QuantizerManager().reset()
    lin, x = _setup()
    q = make_block_scaled(*spec)
    q.train()
    q(lin.weight.data)
    rtn = _rtn_err(lin, q, x)
    err = apply_gptq(lin, q, x)
    assert err < 0.8 * rtn, (err, rtn)
    # stored weights are on the quantizer's grid
    W = lin.weight.data
    assert torch.equal(q._quantize(W, q._load_calibration()), W)


def test_gptq_per_tensor_fixed_point():
    QuantizerManager().reset()
    lin, x = _setup(1)
    q = FixedPointPerTensorQuantizer(bit_width=4, quantizer_role="weight", max_clip_pct=0.0)
    q.train()
    q(lin.weight.data)
    rtn = _rtn_err(lin, q, x)
    assert apply_gptq(lin, q, x) < 0.8 * rtn
