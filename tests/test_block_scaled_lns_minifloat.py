"""Tests for the LNS / mini-float component quantizers and the composable
block-scaled quantizer (quantizers/lns_per_tensor.py, minifloat_per_tensor.py,
block_scaled.py)."""
import itertools
import os
import tempfile

import brevitas.nn as qnn
import numpy as np
import pytest
import torch
import torch.nn as nn

from quantizers.block_scaled import BlockScaledActivationQuant, BlockScaledQuantizer, make_block_scaled
from quantizers.lns_per_tensor import LNSPerTensorQuantizer, lns_codes, quantize_lns
from quantizers.manager import QuantizerManager
from quantizers.minifloat_per_tensor import MiniFloatPerTensorQuantizer, minifloat_info, quantize_minifloat
from tests.onnx_run import run_onnx
from utils.onnx_export import export_onnx_with_io

torch.manual_seed(0)


def _data(n=4096):
    return (torch.randn(n, dtype=torch.float64) * torch.exp(torch.randn(n, dtype=torch.float64))).reshape(8, -1)


# ---------------------------------------------------------------- mini float
def test_minifloat_fp4_e2m1_grid():
    q = quantize_minifloat(torch.linspace(-7, 7, 1401, dtype=torch.float64), 2, 1, 1)
    assert sorted(set(q.abs().tolist())) == [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0]


def test_minifloat_e4m3_saturates_and_subnormals():
    info = minifloat_info(4, 3)
    assert info["max_value"] == 480.0
    y = quantize_minifloat(torch.tensor([1e4, -1e4, 2.0 ** -9, 2.0 ** -11], dtype=torch.float64), 4, 3, 7)
    assert y.tolist() == [480.0, -480.0, 2.0 ** -9, 0.0]


def test_minifloat_unsigned_drops_negatives():
    y = quantize_minifloat(torch.tensor([-1.0, 1.0]), 4, 3, 7, signed=False)
    assert y.tolist() == [0.0, 1.0]


# ---------------------------------------------------------------- LNS
def test_lns_rounding_modes_and_zero():
    n = lns_codes(5, True, True)
    assert n == 15
    v = torch.tensor([0.75, -0.3, 0.0, 2.0 ** -12], dtype=torch.float64)
    assert quantize_lns(v, 1, 0, n, rounding="log").tolist()[:2] == pytest.approx([2 ** -0.5, -(2 ** -1.5)])
    assert quantize_lns(v, 1, 0, n, rounding="linear").tolist()[1] == -0.25       # nearer in linear domain
    assert quantize_lns(v, 1, 0, n, rounding="ceil").tolist()[0] == 1.0
    assert quantize_lns(v, 1, 0, n).tolist()[2:] == [0.0, 0.0]                    # zero code


def test_lns_pow2_ceil_is_exact_at_powers_of_two():
    s = torch.tensor([1.0, 1.0000001, 0.5, 0.75, 2.0 ** -20], dtype=torch.float64)
    y = quantize_lns(s, 0, 10, lns_codes(8, False, False), signed=False, zero_code=False, rounding="ceil")
    assert y.tolist() == [1.0, 2.0, 0.5, 1.0, 2.0 ** -20]


def test_lns_calibration_window_on_whole_octave():
    QuantizerManager().reset()
    q = LNSPerTensorQuantizer(bit_width=6, fraction_bits=2)
    q.train()
    q(torch.tensor([0.1, -3.0, 2.5]))
    assert q.max_value() == 4.0                      # ceil(log2 3) = 2, on an octave
    q2 = LNSPerTensorQuantizer(bit_width=6, fraction_bits=2, integer_offset=False)
    q2.train()
    q2(torch.tensor([0.1, -3.0, 2.5]))
    assert q2.max_value() == pytest.approx(2 ** 1.75)


# ---------------------------------------------------------------- ONNX == torch
class _Wrap(nn.Module):
    def __init__(self, q):
        super().__init__()
        self.q = q

    def forward(self, x):
        return self.q(x)[0]


def _export_matches(q, x):
    q.train()
    with torch.no_grad():
        q(x)
    m = _Wrap(q).eval()
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "q.onnx")
        export_onnx_with_io(m, x, path, canonical_checks="off")
        out = run_onnx(path, {"input": x.numpy()} if False else {
            __import__("onnx").load(path).graph.input[0].name: x.numpy()})[0]
    with torch.no_grad():
        ref = m.double()(x).numpy()
    return np.array_equal(out, ref), float(np.abs(out - ref).max())


@pytest.mark.parametrize("e,m,signed", [(2, 1, True), (4, 3, True), (3, 2, False), (5, 2, True)])
def test_minifloat_onnx_matches_torch(e, m, signed):
    QuantizerManager().reset()
    ok, err = _export_matches(MiniFloatPerTensorQuantizer(e, m, signed=signed, scale_to_data=True), _data())
    assert ok, err


@pytest.mark.parametrize("bits,frac,rounding,signed,zero",
                         [(6, 2, "log", True, True), (6, 2, "linear", True, True), (8, 3, "log", True, True),
                          (8, 0, "ceil", False, False), (8, 0, "floor", True, True), (5, 1, "ceil", True, True)])
def test_lns_onnx_matches_torch(bits, frac, rounding, signed, zero):
    QuantizerManager().reset()
    q = LNSPerTensorQuantizer(bit_width=bits, fraction_bits=frac, signed=signed, zero_code=zero, rounding=rounding)
    x = _data() if signed else _data().abs()
    ok, err = _export_matches(q, x)
    assert ok, err


# ---------------------------------------------------------------- block scaled
def test_block_scaled_matches_manual_mxint8():
    QuantizerManager().reset()
    x = _data()
    q = make_block_scaled("fixed:8", "pow2:8", 32)
    q.train()
    y = q(x)[0]
    xb = x.reshape(8, -1, 32)
    s = 2.0 ** torch.ceil(torch.log2(xb.abs().amax(-1, keepdim=True) / (127.5 / 128)))
    manual = (torch.clamp(torch.round(xb / s * 128), -127, 127) / 128 * s).reshape(8, -1)
    assert torch.allclose(y, manual, atol=0, rtol=0)
    assert q.bits_per_element() == 8 + 8 / 32


def test_block_scaled_padding_and_components_as_instances():
    QuantizerManager().reset()
    x = torch.randn(3, 50, dtype=torch.float64)
    value = MiniFloatPerTensorQuantizer(2, 1)
    scale = MiniFloatPerTensorQuantizer(4, 3, signed=False)
    q = BlockScaledQuantizer(value, scale, block_size=16)
    q.train()
    y = q(x)[0]
    assert y.shape == x.shape
    rel = float((y - x).norm() / x.norm())
    assert 0 < rel < 0.2


@pytest.mark.parametrize("value,scale,block", [("fixed:8", "pow2:8", 32), ("minifloat:2:1", "minifloat:4:3:unsigned", 16),
                                               ("lns:6:2", "pow2:5", 32)])
def test_block_scaled_onnx_matches_torch(value, scale, block):
    QuantizerManager().reset()
    ok, err = _export_matches(make_block_scaled(value, scale, block), _data())
    assert ok, err


def test_block_scaled_injector_in_brevitas_layer():
    QuantizerManager().reset()

    class LnsAct(BlockScaledActivationQuant):
        value_quant = "lns:6:2"
        block_size = 16

    layer = qnn.QuantIdentity(act_quant=LnsAct, return_quant_tensor=False)
    layer.train()
    x = torch.randn(4, 64)
    y = layer(x)
    q = next(m for m in layer.modules() if isinstance(m, BlockScaledQuantizer))
    assert q.block_size == 16 and q.bits_per_element() == 6 + 8 / 16
    assert float((y - x).norm() / x.norm()) < 0.2


@pytest.mark.parametrize("value", ["fixed:4", "minifloat:2:1", "lns:6:2"])
def test_block_scale_is_stable_at_the_top_code(value):
    """A block whose max sits exactly on the top code (what GPTQ / re-quantization
    produce) must not jump a whole octave when that value grows by a hair --
    the scale is sized against the rounding limit of the top code."""
    QuantizerManager().reset()
    q = make_block_scaled(value, "pow2:8", 32)
    x = torch.randn(4, 64, dtype=torch.float64)
    q.train()
    y = q(x)[0]
    q.eval()
    assert torch.equal(q(y)[0], y)                              # idempotent
    bumped = y.clone()
    top = bumped.abs().argmax(dim=-1)
    bumped[torch.arange(4), top] *= 1 + 1e-9                    # nudge each row's max upwards
    assert torch.equal(q(bumped)[0], y)                         # same grid, same values


def test_block_scaled_weight_dense_is_canonical():
    """A Dense whose weight goes through the block-scaled decomposition
    (Reshape/ReduceMax/scale quant/value quant/Mul/Reshape on constants only)
    still counts as a constant [out, in] weight for the canonical checks."""
    from quantizers import FixedPointPerTensorActivationQuant
    from quantizers.block_scaled import BlockScaledWeightQuant

    class MXInt4W(BlockScaledWeightQuant):
        value_quant = "fixed:4"
        block_size = 32

    QuantizerManager().reset()
    torch.manual_seed(0)
    m = nn.Sequential(qnn.QuantIdentity(act_quant=FixedPointPerTensorActivationQuant, return_quant_tensor=False),
                      qnn.QuantLinear(64, 8, bias=True, weight_quant=MXInt4W, return_quant_tensor=False))
    x = torch.randn(16, 64)
    m.train()
    with torch.no_grad():
        m(x)
    m.eval()
    with tempfile.TemporaryDirectory() as d:
        model = export_onnx_with_io(m, x[:1], os.path.join(d, "m.onnx"))  # canonical_checks="raise"
        assert sum(n.op_type == "Dense" for n in model.graph.node) == 1
        out = run_onnx(model, {model.graph.input[0].name: x[:1].numpy()})[0]
    m.double()
    with torch.no_grad():
        ref = m(x[:1].double()).numpy()
    assert np.array_equal(out, ref)
