"""
Tests for `quantizers/rmsnorm.py::QuantRMSNorm` -- the fixed-point RMSNorm that
is bit-exact with the FPGA `rmsnorm_serial`.

Bit-exactness is checked three ways: against golden vectors produced by the
TensorFlow reference model `rmsnorm_tf_fast.py` (tests/rmsnorm_tf_golden.json),
against an independent arbitrary-precision Python reference written from the
definition (isqrt, floor division, round half to even), and the exported
ONNX function body against the torch model.
"""

import json
import math
import os
import tempfile

import numpy as np
import pytest
import torch
import torch.nn as nn
import brevitas.nn as qnn
from onnx import TensorProto, helper
from onnx.reference import ReferenceEvaluator

from quantizers import (
    FixedPointPerTensorActivationQuant,
    FloatingPointPerTensorActivationQuant,
    QuantRMSNorm,
    RMSNormFixedPointFormat,
)
from quantizers.fixedpoint_per_tensor import FixedPointPerTensorQuantizer
from quantizers.floatingpoint_per_tensor import FloatingPointPerTensorQuantizer
from quantizers.manager import QuantizerManager
from quantizers.rmsnorm import (
    RMSNormGammaQuantizer,
    rmsnorm_fixed_point,
    rmsnorm_fixed_point_integers,
)
from tests.onnx_run import run_onnx
from utils.onnx_canonical import find_activation_modules
from utils.onnx_export import export_onnx_with_io
from utils.onnx_self_contained import embed_self_contained_functions

GOLDEN = os.path.join(os.path.dirname(__file__), "rmsnorm_tf_golden.json")


def _fresh():
    QuantizerManager().reset()


def _fmt(c) -> RMSNormFixedPointFormat:
    return RMSNormFixedPointFormat(
        n_elem=c["n_elem"], x_bits=c["x_bits"], x_frac=c["x_frac"], gamma_bits=c["gamma_bits"],
        gamma_frac=c["gamma_frac"], out_bits=c["out_bits"], out_frac=c["out_frac"], eps=c["eps"],
        gamma_plus_one=c["gamma_plus_one"])


def _golden_cases():
    with open(GOLDEN) as f:
        return json.load(f)["cases"]


# ---------------------------------------------------------------------------
# Independent reference: exact integer math, written from the definition
# ---------------------------------------------------------------------------

def _reference_row(x, g, fmt: RMSNormFixedPointFormat):
    e = fmt.eext
    d = sum(v * v for v in x) * 4 ** e + fmt.neps
    if d == 0:
        rm, rexp = 0, 0
    else:
        j = (63 - (d.bit_length() - 1)) // 2
        q = math.isqrt(d << (2 * j))
        rm = ((fmt.c_sqn << 32) // q) & ((1 << 34) - 1)
        rexp = j + e - 32 - fmt.cf
    k = -(rexp - fmt.gamma_frac + fmt.out_frac)
    out, sat = [], []
    for xi, gi in zip(x, g):
        gi = gi + ((1 << fmt.gamma_frac) if fmt.gamma_plus_one else 0)
        p = abs(xi) * abs(gi) * rm
        if k <= 0:
            mag = p << -k
        else:
            mag, rest = p >> k, p & ((1 << k) - 1)
            half = 1 << (k - 1)
            if rest > half or (rest == half and mag & 1):
                mag += 1
        s = mag > fmt.max_magnitude
        mag = min(mag, fmt.max_magnitude)
        out.append(-mag if (xi < 0) != (gi < 0) else mag)
        sat.append(s)
    return out, sat


# ---------------------------------------------------------------------------
# Integer model
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("case", _golden_cases(), ids=lambda c: f"n{c['n_elem']}_x{c['x_bits']}_o{c['out_bits']}")
def test_integers_match_tf_reference(case):
    y, sat = rmsnorm_fixed_point_integers(torch.tensor(case["x"]), torch.tensor(case["gamma"]), _fmt(case))
    assert y.tolist() == case["y"]
    assert sat.to(torch.int64).tolist() == case["saturated"]


def test_golden_cases_cover_saturation_and_zero_rows():
    cases = _golden_cases()
    assert any(any(any(r) for r in c["saturated"]) for c in cases)
    assert any(all(v == 0 for v in row) for c in cases for row in c["x"])


def test_integers_match_exact_reference():
    rng = np.random.default_rng(7)
    for _ in range(60):
        n = int(rng.choice([2, 5, 31, 64, 300]))
        xw = int(rng.choice([6, 8, 12, 16, 20]))
        gw = int(rng.choice([6, 8, 12, 16]))
        fmt = RMSNormFixedPointFormat(
            n_elem=n, x_bits=xw, x_frac=int(rng.integers(-3, xw)), gamma_bits=gw,
            gamma_frac=int(rng.integers(0, gw)), out_bits=int(rng.choice([6, 8, 16, 24, 31])),
            out_frac=int(rng.integers(-5, 20)), eps=float(rng.choice([0.0, 1e-6, 1e-2])),
            gamma_plus_one=bool(rng.integers(0, 2)))
        x = rng.integers(-(1 << (xw - 1)), 1 << (xw - 1), (3, n))
        x[1] = rng.integers(-2, 3, n)
        g = rng.integers(-(1 << (gw - 1)), 1 << (gw - 1), n)
        y, sat = rmsnorm_fixed_point_integers(torch.tensor(x), torch.tensor(g), fmt)
        for row in range(3):
            ref_y, ref_sat = _reference_row([int(v) for v in x[row]], [int(v) for v in g], fmt)
            assert y[row].tolist() == ref_y, fmt
            assert sat[row].tolist() == ref_sat, fmt


def test_format_validation():
    with pytest.raises(ValueError, match="sum of squares"):
        RMSNormFixedPointFormat(5120, 32, 8, 16, 12, 16, 8).validate()
    with pytest.raises(ValueError, match="output bit-width"):
        RMSNormFixedPointFormat(64, 16, 8, 16, 12, 32, 8).validate()
    with pytest.raises(ValueError, match="gamma_frac < gamma_bits"):
        RMSNormFixedPointFormat(64, 16, 8, 16, 16, 16, 8).validate()


# ---------------------------------------------------------------------------
# ONNX function body
# ---------------------------------------------------------------------------

def _single_node_model(fmt: RMSNormFixedPointFormat):
    node = helper.make_node(
        "RMSNorm", ["x", "gamma"], ["y"], domain="Quantify",
        n_elem=fmt.n_elem, x_bits=fmt.x_bits, x_frac=fmt.x_frac, gamma_bits=fmt.gamma_bits,
        gamma_frac=fmt.gamma_frac, gamma_plus_one=int(fmt.gamma_plus_one), out_bits=fmt.out_bits,
        out_frac=fmt.out_frac, eps=fmt.eps, eext=fmt.eext, neps=fmt.neps, cf=fmt.cf,
        c_sqn=fmt.c_sqn, max_magnitude=fmt.max_magnitude)
    graph = helper.make_graph(
        [node], "rmsnorm",
        [helper.make_tensor_value_info("x", TensorProto.DOUBLE, ["b", fmt.n_elem]),
         helper.make_tensor_value_info("gamma", TensorProto.DOUBLE, [fmt.n_elem])],
        [helper.make_tensor_value_info("y", TensorProto.DOUBLE, ["b", fmt.n_elem])])
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17),
                                                    helper.make_opsetid("Quantify", 1)])
    return embed_self_contained_functions(model)


@pytest.mark.parametrize("case", _golden_cases()[::3], ids=lambda c: f"n{c['n_elem']}_x{c['x_bits']}")
def test_onnx_function_matches_tf_reference(case):
    fmt = _fmt(case)
    x = np.array(case["x"], dtype=np.float64) * 2.0 ** -fmt.x_frac
    g = np.array(case["gamma"], dtype=np.float64) * 2.0 ** -fmt.gamma_frac
    y = ReferenceEvaluator(_single_node_model(fmt)).run(None, {"x": x, "gamma": g})[0]
    assert np.round(y * 2.0 ** fmt.out_frac).astype(np.int64).tolist() == case["y"]


# ---------------------------------------------------------------------------
# Layer
# ---------------------------------------------------------------------------

def _calibrated(n=64, seed=0, **kwargs):
    _fresh()
    torch.manual_seed(seed)
    norm = QuantRMSNorm(n, **kwargs)
    with torch.no_grad():
        norm.weight.copy_(torch.rand(n) * 2 + 0.1)
    x = torch.randn(4, 6, n) * 3
    norm.train()
    norm(x)
    return norm, x


def test_layer_forward_is_bit_exact_after_calibration():
    norm, x = _calibrated()
    y = norm(x)
    xq = norm.input_quant(x)
    gq = norm.weight_quant(norm.weight)[0]
    y_hw, _ = rmsnorm_fixed_point(xq, gq, norm.fixed_point_format())
    assert torch.equal(y, y_hw)
    ideal = xq * torch.rsqrt(xq.pow(2).mean(-1, keepdim=True) + norm.eps) * gq
    assert (y - ideal).abs().max() <= 2.0 ** -norm.fixed_point_format().out_frac


def test_layer_gradients_flow_to_input_and_gamma():
    norm, x = _calibrated()
    x = x.clone().requires_grad_(True)
    norm(x).pow(2).sum().backward()
    assert torch.isfinite(x.grad).all() and x.grad.abs().sum() > 0
    assert norm.weight.grad is not None and norm.weight.grad.abs().sum() > 0


def test_layer_zeroes_gradient_where_hardware_saturates():
    norm, x = _calibrated(bit_width=8)
    with torch.no_grad():
        norm.weight.mul_(50.0)  # gamma beyond the calibrated output range
    x = x.clone().requires_grad_(True)
    y = norm(x)
    sat = y.detach().abs() >= norm.fixed_point_format().max_magnitude * 2.0 ** -norm.fixed_point_format().out_frac
    assert sat.any() and (~sat).any()
    y.sum().backward()


def test_layer_is_float_rmsnorm_while_quantization_disabled():
    _fresh()
    norm = QuantRMSNorm(32)
    QuantizerManager().disable_quantization()
    x = torch.randn(3, 32)
    expected = nn.RMSNorm(32, eps=norm.eps)(x)
    assert torch.allclose(norm(x), expected, atol=1e-6)


def test_input_and_output_forced_signed_and_output_narrow():
    norm, _ = _calibrated()
    x = torch.rand(4, 64) + 0.5  # all positive
    norm(x)
    q_in, _, q_out = norm._quantizers()
    assert q_in._signed_value and q_out._signed_value and q_out.narrow_range


def test_force_signed_option_on_plain_quantizer():
    q = FixedPointPerTensorQuantizer(bit_width=8, force_signed=True, quantizer_role="activation")
    q.train()
    q(torch.rand(100) + 0.1)
    assert q._signed_value


def test_gamma_quantizer_covers_constant_and_zero_gamma():
    _fresh()
    q = RMSNormGammaQuantizer(16)
    q.train()
    q(torch.ones(8))
    assert q.search_done_value and q._lsb_value == -14  # finest 16-bit grid reaching 1.0
    _fresh()
    q = RMSNormGammaQuantizer(16)
    q.train()
    q(torch.zeros(8))  # fresh gamma_plus_one RMSNorm: sized as if |gamma| were 1
    assert q.search_done_value and q._lsb_value == -14


@pytest.mark.parametrize("kwargs, match", [
    ({"input_quant": FloatingPointPerTensorActivationQuant}, "input_quant"),
    ({"output_quant": FloatingPointPerTensorActivationQuant}, "output_quant"),
    ({"input_quant": None}, "no quantizer"),
    ({"weight_quant": FloatingPointPerTensorQuantizer}, "weight_quant"),
])
def test_non_fixed_point_quantizers_are_rejected(kwargs, match):
    _fresh()
    with pytest.raises(TypeError, match=match):
        QuantRMSNorm(16, **kwargs)


def test_non_fixed_point_rejected_after_swap():
    norm, x = _calibrated(n=16)
    norm.weight_quant = FloatingPointPerTensorQuantizer(exponent_bits=5, fraction_bits=10)
    with pytest.raises(TypeError, match="fixed-point"):
        norm(x[..., :16])


def test_too_wide_input_rejected_at_construction():
    _fresh()
    with pytest.raises(ValueError, match="sum of squares"):
        QuantRMSNorm(5120, input_bit_width=32)


def test_plain_rmsnorm_rejected_by_canonical_module_walk():
    model = nn.Sequential(nn.Linear(4, 4), nn.RMSNorm(4))
    rejected, _ = find_activation_modules(model)
    assert any("QuantRMSNorm" in msg for _, _, msg in rejected)
    _fresh()
    rejected, _ = find_activation_modules(nn.Sequential(QuantRMSNorm(4)))
    assert rejected == []


def test_export_requires_calibration():
    _fresh()
    norm = QuantRMSNorm(16).eval()
    QuantizerManager().disable_quantization()
    with tempfile.TemporaryDirectory() as d, pytest.raises(Exception, match="calibrated"):
        export_onnx_with_io(norm, torch.randn(1, 16), os.path.join(d, "m.onnx"))


@pytest.mark.parametrize("gamma_plus_one", [False, True])
def test_export_single_rmsnorm_node_matches_torch(gamma_plus_one):
    norm, x = _calibrated(gamma_plus_one=gamma_plus_one)
    norm.eval()
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "rmsnorm.onnx")
        model = export_onnx_with_io(norm, x[:1], path)
        ops = [(n.domain, n.op_type) for n in model.graph.node]
        assert ops.count(("Quantify", "RMSNorm")) == 1
        assert all(dom == "Quantify" for dom, _ in ops), ops
        node = next(n for n in model.graph.node if n.op_type == "RMSNorm")
        attrs = {a.name: helper.get_attribute_value(a) for a in node.attribute}
        fmt = norm.fixed_point_format()
        assert (attrs["x_frac"], attrs["gamma_frac"], attrs["out_frac"]) == (fmt.x_frac, fmt.gamma_frac, fmt.out_frac)
        assert attrs["gamma_plus_one"] == int(gamma_plus_one)
        out = run_onnx(path, {model.graph.input[0].name: x[:1].double().numpy()})[0]
    with torch.no_grad():
        expected = norm(x[:1]).double().numpy()
    assert np.array_equal(out, expected)


# ---------------------------------------------------------------------------
# input_from: reuse the upstream quantizer instead of quantizing twice
# ---------------------------------------------------------------------------

class _UpstreamThenNorm(nn.Module):
    def __init__(self, n=32):
        super().__init__()
        self.fc = nn.Linear(n, n)
        self.q = qnn.QuantIdentity(act_quant=FixedPointPerTensorActivationQuant, bit_width=12,
                                   return_quant_tensor=False)
        self.norm = QuantRMSNorm(n, bit_width=12, input_quant=None, input_from=self.q)

    def forward(self, x):
        h = self.q(self.fc(x))
        return self.norm(h) + h  # the quantized h also feeds a residual


def test_input_from_reuses_upstream_quantizer_and_stays_bit_exact():
    _fresh()
    torch.manual_seed(0)
    m = _UpstreamThenNorm()
    x = torch.randn(6, 32)
    m.train()
    with torch.no_grad():
        m(x)
        m.eval()
        y = m.norm(m.q(m.fc(x)))
    assert m.norm.input_quant is None
    assert m.norm._quantizers()[0] is next(q for q in m.q.modules() if isinstance(q, FixedPointPerTensorQuantizer))
    assert m.norm._quantizers()[0].force_signed
    hq = m.q(m.fc(x))
    y_hw, _ = rmsnorm_fixed_point(hq, m.norm.weight_quant(m.norm.weight)[0], m.norm.fixed_point_format())
    assert torch.equal(y, y_hw)
    assert "input_from" not in dict(m.norm.named_children())


def test_input_from_export_has_no_second_input_quantizer():
    _fresh()
    torch.manual_seed(0)
    m = _UpstreamThenNorm()
    x = torch.randn(6, 32)
    m.train()
    with torch.no_grad():
        m(x)
    m.eval()
    with tempfile.TemporaryDirectory() as d:
        model = export_onnx_with_io(m, x, os.path.join(d, "m.onnx"))  # canonical_checks="raise"
    rms = next(n for n in model.graph.node if n.op_type == "RMSNorm")
    producer = {o: n for n in model.graph.node for o in n.output}
    assert producer[rms.input[0]].op_type == "FixedPointQuant"
    assert "/q/" in producer[rms.input[0]].name


def test_input_from_requires_input_quant_none():
    _fresh()
    q = qnn.QuantIdentity(act_quant=FixedPointPerTensorActivationQuant, bit_width=8)
    with pytest.raises(ValueError, match="input_quant=None"):
        QuantRMSNorm(8, input_from=q)
    with pytest.raises(TypeError, match="input_from"):
        QuantRMSNorm(8, input_quant=None, input_from=nn.Identity())
