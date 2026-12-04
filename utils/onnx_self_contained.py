"""
Make exported Quantify ONNX models self-contained and executable with
vanilla ONNX Runtime -- no custom op registration required.

The custom `Quantify::*` nodes this project emits (`FixedPointQuant`,
`CoefficientQuant`, `FloatingPointQuant`, `Dense`, `RMSNorm`, and the activations `Relu`, `Relu6`,
`Sigmoid`, `Tanh`, `SiLU`, `GELU`, `LeakyRelu`, `Softmax`, `HardSwish`,
`HardSigmoid`) exist purely to
preserve exact quantization semantics in the exported graph for inspection
(see pitfall #8 in docs/llm/pitfalls/brevitas_pitfalls.md -- "custom nodes
are for graph inspection, not ORT inference"). This module closes that gap
using a standard, spec-compliant ONNX mechanism: a **local Function**
(`onnx.FunctionProto`) embedded directly in the model, implementing each
custom op's math using only standard ONNX operators (Clip, Round, Floor,
Sigmoid, Erf, ArgMin, Gather, ...). Any ONNX-Runtime-conformant executor
transparently expands and runs a node whose `(domain, op_type)` matches an
embedded function -- this is part of the ONNX spec itself, not a Quantify
extension, so it works in plain `onnxruntime.InferenceSession` with zero
custom kernels.

Each node's own attributes parameterize its function body via ONNX's
attribute-reference mechanism (`AttributeProto.ref_attr_name`): a `Constant`
node inside the function body declares `ref_attr_name="scale"`, and at each
call site that constant takes the VALUE of that specific node's own `scale`
attribute. This is why several symbolic() methods
(quantizers/fixedpoint_per_tensor.py, quantizers/activations.py,
quantizers/coefficient_per_tensor_weights.py)
emit a few redundant, precomputed attributes (`integer_min_f`,
`integer_max_f`, `rounding_mode_code_i`, `approximate_code_i`, `scale_f` on
CoefficientQuant) alongside their existing human-readable ones -- the
function bodies below consume those, computed once in Python at export time
rather than reconstructed via in-graph integer arithmetic or (impossible,
since ONNX has no string-equality op) string comparison.

IMPORTANT: PyTorch's ONNX exporter strips the type-suffix from a `g.op()`
kwarg when it writes the node's actual attribute (e.g. `scale_f=...` in
Python becomes an attribute literally named `scale` on the exported node --
see pitfall #22 in docs/llm/pitfalls/brevitas_pitfalls.md). Every
`ref_attr_name` below is therefore the STRIPPED name (`"scale"`, not
`"scale_f"`), and two of the new attributes above are named `..._code_i`
rather than the more obvious `rounding_mode_i`/`approximate_i` specifically
to avoid colliding, post-stripping, with the pre-existing
`rounding_mode_s`/`approximate_s` string attributes (both of which strip to
the same `rounding_mode`/`approximate` name).

`embed_self_contained_functions(onnx_model)` scans the graph for which
`Quantify::*` op_types actually appear and attaches only the matching
FunctionProtos (idempotent -- safe to call more than once, and a no-op for
an op_type the model doesn't use). `utils/onnx_export.py::export_onnx_with_io`
calls this automatically (`self_contained=True` by default).
"""

from __future__ import annotations

from typing import Dict, List, Set

import math

import onnx
from onnx import TensorProto, helper

DOMAIN = "Quantify"
_FUNCTION_OPSET = 17  # internal to each FunctionProto; independent of the calling model's opset


def _ref_attr(output_name: str, ref_attr_name: str, kind: str, node_name: str = None):
    """A `Constant` node whose value is substituted, per call site, from the
    calling node's own `ref_attr_name` attribute (ONNX's function-attribute
    reference mechanism). `kind` is one of "float"/"int"/"string" -- the
    placeholder value below is never actually used (it's overwritten by the
    reference at call time), only its TYPE matters for the attribute proto.
    """
    placeholder = {"float": "value_float", "int": "value_int", "string": "value_string"}[kind]
    default = {"float": 0.0, "int": 0, "string": ""}[kind]
    node = helper.make_node("Constant", [], [output_name], name=node_name or f"{output_name}_const")
    attr = helper.make_attribute(placeholder, default)
    attr.ref_attr_name = ref_attr_name
    del node.attribute[:]
    node.attribute.append(attr)
    return node


def _ref_float(name: str, ref_attr_name: str) -> List[onnx.NodeProto]:
    """Like `_ref_attr(..., "float")`, but the value is cast to the dtype of the
    function input `x`, so the body runs unchanged in float32 AND float64
    (the exporter emits float64 graphs; a bare float32 Constant would be a type
    mismatch against a double `x`)."""
    return [
        _ref_attr(f"{name}_f32", ref_attr_name, "float"),
        helper.make_node("CastLike", [f"{name}_f32", "x"], [name]),
    ]


def _ref_tensor(name: str, ref_attr_name: str) -> List[onnx.NodeProto]:
    """A `Constant` node whose TENSOR value is substituted, per call site, from
    the calling node's own `ref_attr_name` attribute, then cast to the dtype of
    the function input `x` (same reason as `_ref_float`). Used to keep data
    that belongs to a node (e.g. a coefficient set) as an attribute of it
    instead of a separate graph input."""
    node = helper.make_node("Constant", [], [f"{name}_raw"], name=f"{name}_raw_const")
    attr = helper.make_attribute("value", helper.make_tensor("placeholder", TensorProto.FLOAT, [1], [0.0]))
    attr.ref_attr_name = ref_attr_name
    del node.attribute[:]
    node.attribute.append(attr)
    return [node, helper.make_node("CastLike", [f"{name}_raw", "x"], [name])]


def _fconst(name: str, value: float) -> List[onnx.NodeProto]:
    """A float constant held in double precision and cast to `x`'s dtype, so a
    float64 graph gets the full-precision value (not a float32-rounded one)."""
    return [
        helper.make_node("Constant", [], [f"{name}_f64"],
                         value=helper.make_tensor(f"{name}_t", TensorProto.DOUBLE, [], [value])),
        helper.make_node("CastLike", [f"{name}_f64", "x"], [name]),
    ]


def _opset():
    return [helper.make_opsetid("", _FUNCTION_OPSET)]


# ---------------------------------------------------------------------------
# Quantify::FixedPointQuant
# ---------------------------------------------------------------------------

def _build_fixed_point_quant_function(op_type: str = "FixedPointQuant") -> onnx.FunctionProto:
    """y = Clip(round_or_floor(x / scale), integer_min, integer_max) * scale

    Rounding mode (`rounding_mode_i`: 0=floor, 1=round-half-up,
    2=round-half-to-even) is chosen via `Where` rather than branching, since
    one function body serves every node of this op_type in the model
    (which may calibrate different quantizers with different modes) and
    ONNX functions can't dispatch on a graph structure per call. All three
    candidate roundings are cheap elementwise ops, computed unconditionally
    then selected. `Round` (ONNX) is round-half-to-even, matching
    RoundingMode.ROUND_TO_NEAREST_EVEN / torch.round exactly.
    """
    nodes = [
        # NOTE: ref_attr_name values below are the attribute names as they
        # actually appear on the exported node -- PyTorch's ONNX exporter
        # strips the type-suffix from g.op() kwargs (e.g. "scale_f" ->
        # "scale") when writing the node, so these must match the STRIPPED
        # form, not the g.op() kwarg spelling.
        *_ref_float("scale", "scale"),
        *_ref_float("imin", "integer_min"),
        *_ref_float("imax", "integer_max"),
        _ref_attr("rm", "rounding_mode_code", "int"),
        *_fconst("half", 0.5),
        helper.make_node("Constant", [], ["zero_i"], value_int=0),
        helper.make_node("Constant", [], ["one_i"], value_int=1),

        helper.make_node("Div", ["x", "scale"], ["ratio"]),

        helper.make_node("Floor", ["ratio"], ["floor_val"]),
        helper.make_node("Add", ["ratio", "half"], ["ratio_plus_half"]),
        helper.make_node("Floor", ["ratio_plus_half"], ["round_val"]),
        helper.make_node("Round", ["ratio"], ["roundeven_val"]),

        helper.make_node("Equal", ["rm", "zero_i"], ["is_floor"]),
        helper.make_node("Equal", ["rm", "one_i"], ["is_round"]),
        helper.make_node("Where", ["is_round", "round_val", "roundeven_val"], ["tmp"]),
        helper.make_node("Where", ["is_floor", "floor_val", "tmp"], ["rounded"]),

        helper.make_node("Clip", ["rounded", "imin", "imax"], ["clipped"]),
        helper.make_node("Mul", ["clipped", "scale"], ["y"]),
    ]
    return helper.make_function(
        domain=DOMAIN,
        fname=op_type,
        inputs=["x"],
        outputs=["y"],
        nodes=nodes,
        opset_imports=_opset(),
        attributes=["scale", "integer_min", "integer_max", "rounding_mode_code"],
    )


# ---------------------------------------------------------------------------
# Quantify::Relu6
# ---------------------------------------------------------------------------

def _build_relu6_function() -> onnx.FunctionProto:
    nodes = [
        *_ref_float("lo", "min"),
        *_ref_float("hi", "max"),
        helper.make_node("Clip", ["x", "lo", "hi"], ["y"]),
    ]
    return helper.make_function(
        domain=DOMAIN, fname="Relu6", inputs=["x"], outputs=["y"],
        nodes=nodes, opset_imports=_opset(), attributes=["min", "max"],
    )


# ---------------------------------------------------------------------------
# Quantify::SiLU  (plain activation, no fused quantize)
# ---------------------------------------------------------------------------

def _build_silu_function() -> onnx.FunctionProto:
    nodes = [
        helper.make_node("Sigmoid", ["x"], ["sig"]),
        helper.make_node("Mul", ["x", "sig"], ["y"]),
    ]
    return helper.make_function(
        domain=DOMAIN, fname="SiLU", inputs=["x"], outputs=["y"],
        nodes=nodes, opset_imports=_opset(), attributes=[],
    )


# ---------------------------------------------------------------------------
# Quantify::GELU
# ---------------------------------------------------------------------------

def _build_gelu_function() -> onnx.FunctionProto:
    """approximate_i: 0 -> exact (erf-based), 1 -> tanh approximation.
    Both candidates are computed unconditionally and selected via `Where`,
    same reasoning as the rounding-mode dispatch above."""
    sqrt_half = 0.7071067811865476   # 1/sqrt(2)
    c0 = 0.7978845608028654          # sqrt(2/pi)
    c1 = 0.044715
    nodes = [
        _ref_attr("approx", "approximate_code", "int"),
        helper.make_node("Constant", [], ["zero_i"], value_int=0),
        *_fconst("half", 0.5),
        *_fconst("one", 1.0),
        *_fconst("sqrt_half", sqrt_half),
        *_fconst("c0", c0),
        *_fconst("c1", c1),
        *_fconst("three", 3.0),

        # exact: 0.5 * x * (1 + erf(x / sqrt(2)))
        helper.make_node("Mul", ["x", "sqrt_half"], ["_exact_arg"]),
        helper.make_node("Erf", ["_exact_arg"], ["_exact_erf"]),
        helper.make_node("Add", ["_exact_erf", "one"], ["_exact_1p"]),
        helper.make_node("Mul", ["x", "_exact_1p"], ["_exact_xp"]),
        helper.make_node("Mul", ["_exact_xp", "half"], ["exact_val"]),

        # tanh approx: 0.5 * x * (1 + tanh(c0 * (x + c1 * x^3)))
        helper.make_node("Pow", ["x", "three"], ["_x3"]),
        helper.make_node("Mul", ["_x3", "c1"], ["_c1x3"]),
        helper.make_node("Add", ["x", "_c1x3"], ["_inner"]),
        helper.make_node("Mul", ["_inner", "c0"], ["_tanh_arg"]),
        helper.make_node("Tanh", ["_tanh_arg"], ["_tanh_val"]),
        helper.make_node("Add", ["_tanh_val", "one"], ["_tanh_1p"]),
        helper.make_node("Mul", ["x", "_tanh_1p"], ["_tanh_xp"]),
        helper.make_node("Mul", ["_tanh_xp", "half"], ["tanh_val"]),

        helper.make_node("Equal", ["approx", "zero_i"], ["is_exact"]),
        helper.make_node("Where", ["is_exact", "exact_val", "tanh_val"], ["y"]),
    ]
    return helper.make_function(
        domain=DOMAIN, fname="GELU", inputs=["x"], outputs=["y"],
        nodes=nodes, opset_imports=_opset(), attributes=["approximate_code"],
    )


# ---------------------------------------------------------------------------
# Quantify::CoefficientQuant
# ---------------------------------------------------------------------------

def _build_coefficient_quant_function() -> onnx.FunctionProto:
    """Nearest-neighbor quantization to a nonuniform codebook: for each
    element of `x`, pick whichever of `coefficients * scale` it's closest
    to. Both `scale` and the `coefficients` set are attributes of the calling
    node (the set is part of the quantizer, not a graph input). `Gather` on a 1-D codebook with an arbitrary-shape index tensor is
    exactly numpy/torch "fancy indexing" (`codebook[indices]`), giving an
    output the same shape as `indices` (== the shape of `x`, since ArgMin
    with keepdims=0 removes the codebook axis introduced by Unsqueeze).
    """
    nodes = [
        *_ref_float("scale", "scale"),
        *_ref_tensor("coefficients", "coefficients"),
        helper.make_node("Constant", [], ["neg1"], value_ints=[-1]),

        helper.make_node("Mul", ["coefficients", "scale"], ["scaled_coeffs"]),
        helper.make_node("Unsqueeze", ["x", "neg1"], ["x_unsq"]),
        helper.make_node("Sub", ["x_unsq", "scaled_coeffs"], ["diffs"]),
        helper.make_node("Abs", ["diffs"], ["abs_diffs"]),
        helper.make_node("ArgMin", ["abs_diffs"], ["indices"], axis=-1, keepdims=0),
        helper.make_node("Gather", ["scaled_coeffs", "indices"], ["y"], axis=0),
    ]
    return helper.make_function(
        domain=DOMAIN, fname="CoefficientQuant", inputs=["x"], outputs=["y"],
        nodes=nodes, opset_imports=_opset(), attributes=["scale", "coefficients"],
    )


# ---------------------------------------------------------------------------
# Quantify::FloatingPointQuant
# ---------------------------------------------------------------------------

def _build_floating_point_quant_function() -> onnx.FunctionProto:
    """FloPoCo FPFloat(wE, wF) rounding (see quantizers/floatingpoint_per_tensor.py):
    round |x| to wF+1 significand bits (half-to-even, unbounded exponent), then
    flush |y| < 2^-bias to a signed zero and send |y| >= 2^(emax+1) to
    +-inf (`overflow_inf`=1) or +-max_value (0).

    ONNX has no frexp, so the exponent is floor(log2|x|) from `Log`, then
    corrected by +-1 against exact powers of two (Log is not exact near them).
    All powers of two are built with `Pow` in x's dtype from INT attributes
    (a float attribute is float32 and cannot hold 2^128). Zero / +-inf inputs
    are swapped for 1 during the rounding and patched afterwards; NaN flows
    through. An input of exactly -0.0 comes out as +0.0 (flushed negatives
    keep their sign).
    """
    nodes = [
        _ref_attr("bias_i", "exponent_bias", "int"),
        _ref_attr("wf_i", "fraction_bits", "int"),
        _ref_attr("emax_i", "emax", "int"),
        _ref_attr("ovf_inf_i", "overflow_inf", "int"),
        *_fconst("zero", 0.0),
        *_fconst("one", 1.0),
        *_fconst("two", 2.0),
        *_fconst("ln2", 0.6931471805599453),
        *_fconst("inf", float("inf")),
        *_fconst("e_floor", -900.0),
        helper.make_node("Constant", [], ["zero_i"], value_int=0),
        helper.make_node("CastLike", ["bias_i", "x"], ["bias"]),
        helper.make_node("CastLike", ["wf_i", "x"], ["wf"]),
        helper.make_node("CastLike", ["emax_i", "x"], ["emax"]),

        helper.make_node("Abs", ["x"], ["a"]),
        helper.make_node("IsInf", ["a"], ["is_inf"]),
        helper.make_node("Equal", ["a", "zero"], ["is_zero"]),
        helper.make_node("Or", ["is_inf", "is_zero"], ["special"]),
        helper.make_node("Where", ["special", "one", "a"], ["a_safe"]),

        # e = floor(log2 a), corrected against the exact power of two
        helper.make_node("Log", ["a_safe"], ["ln_a"]),
        helper.make_node("Div", ["ln_a", "ln2"], ["log2_a"]),
        helper.make_node("Floor", ["log2_a"], ["e0"]),
        helper.make_node("Pow", ["two", "e0"], ["p0"]),
        helper.make_node("Greater", ["p0", "a_safe"], ["too_big"]),
        helper.make_node("Sub", ["e0", "one"], ["e0_m1"]),
        helper.make_node("Where", ["too_big", "e0_m1", "e0"], ["e1"]),
        helper.make_node("Pow", ["two", "e1"], ["p1"]),
        helper.make_node("Mul", ["p1", "two"], ["p1x2"]),
        helper.make_node("GreaterOrEqual", ["a_safe", "p1x2"], ["too_small"]),
        helper.make_node("Add", ["e1", "one"], ["e1_p1"]),
        helper.make_node("Where", ["too_small", "e1_p1", "e1"], ["e2"]),
        # Anything this small flushes to zero anyway; the clamp only keeps
        # 2^(e-wF) from underflowing to 0 in the division below.
        helper.make_node("Max", ["e2", "e_floor"], ["e"]),

        helper.make_node("Sub", ["e", "wf"], ["ulp_exp"]),
        helper.make_node("Pow", ["two", "ulp_exp"], ["ulp"]),
        helper.make_node("Div", ["a_safe", "ulp"], ["ratio"]),
        helper.make_node("Round", ["ratio"], ["ratio_r"]),   # half-to-even
        helper.make_node("Mul", ["ratio_r", "ulp"], ["r"]),

        # range limits
        helper.make_node("Neg", ["bias"], ["neg_bias"]),
        helper.make_node("Pow", ["two", "neg_bias"], ["min_value"]),
        helper.make_node("Add", ["emax", "one"], ["emax_p1"]),
        helper.make_node("Pow", ["two", "emax_p1"], ["over_threshold"]),
        helper.make_node("Neg", ["wf"], ["neg_wf"]),
        helper.make_node("Pow", ["two", "neg_wf"], ["frac_ulp"]),
        helper.make_node("Sub", ["two", "frac_ulp"], ["sig_max"]),
        helper.make_node("Pow", ["two", "emax"], ["two_emax"]),
        helper.make_node("Mul", ["sig_max", "two_emax"], ["max_value"]),
        helper.make_node("Equal", ["ovf_inf_i", "zero_i"], ["saturate"]),
        helper.make_node("Where", ["saturate", "max_value", "inf"], ["over_value"]),

        helper.make_node("GreaterOrEqual", ["r", "over_threshold"], ["over_r"]),
        helper.make_node("Or", ["over_r", "is_inf"], ["over"]),
        helper.make_node("Less", ["r", "min_value"], ["under_r"]),
        helper.make_node("Or", ["under_r", "is_zero"], ["under"]),
        helper.make_node("Where", ["under", "zero", "r"], ["r_flushed"]),
        helper.make_node("Where", ["over", "over_value", "r_flushed"], ["mag"]),
        helper.make_node("Neg", ["mag"], ["neg_mag"]),
        helper.make_node("Less", ["x", "zero"], ["is_neg"]),
        helper.make_node("Where", ["is_neg", "neg_mag", "mag"], ["y"]),
    ]
    return helper.make_function(
        domain=DOMAIN, fname="FloatingPointQuant", inputs=["x"], outputs=["y"],
        nodes=nodes, opset_imports=_opset(),
        attributes=["exponent_bias", "fraction_bits", "emax", "overflow_inf"],
    )


# ---------------------------------------------------------------------------
# Quantify::Relu / Sigmoid / Tanh / HardSwish / LeakyRelu / Softmax /
# HardSigmoid -- each a single standard op; the custom domain only exists so
# a Quantify activation stays distinguishable from a plain one in the graph.
# ---------------------------------------------------------------------------

def _ref_node(op_type: str, inputs: List[str], outputs: List[str], refs: Dict[str, tuple]):
    """A standard-op node whose attributes are all taken, per call site, from
    the calling node's attributes: `refs` maps attribute name ->
    (ref_attr_name, placeholder value whose TYPE matters)."""
    node = helper.make_node(op_type, inputs, outputs)
    for name, (ref_name, placeholder) in refs.items():
        attr = helper.make_attribute(name, placeholder)
        attr.ref_attr_name = ref_name
        node.attribute.append(attr)
    return node


def _build_unary_function(op_type: str, refs: Dict[str, tuple] = None) -> onnx.FunctionProto:
    refs = refs or {}
    return helper.make_function(
        domain=DOMAIN, fname=op_type, inputs=["x"], outputs=["y"],
        nodes=[_ref_node(op_type, ["x"], ["y"], refs)],
        opset_imports=_opset(), attributes=[r[0] for r in refs.values()],
    )


# ---------------------------------------------------------------------------
# Quantify::Dense
# ---------------------------------------------------------------------------

def _build_dense_function() -> onnx.FunctionProto:
    """y = x @ W^T + b for x of any rank >= 1, W in PyTorch's `[out, in]`
    layout, b of shape `[out]` (always present -- zeros for a bias-less
    Linear). The Transpose is an implementation detail of this function body
    only; the graph itself never carries a runtime Transpose on the weight."""
    nodes = [
        helper.make_node("Transpose", ["W"], ["Wt"], perm=[1, 0]),
        helper.make_node("MatMul", ["x", "Wt"], ["xw"]),
        helper.make_node("Add", ["xw", "b"], ["y"]),
    ]
    return helper.make_function(
        domain=DOMAIN, fname="Dense", inputs=["x", "W", "b"], outputs=["y"],
        nodes=nodes, opset_imports=_opset(), attributes=[],
    )


def _build_hard_sigmoid_function() -> onnx.FunctionProto:
    """PyTorch's hardsigmoid, `Clip(x + 3, 0, 6) / 6`, evaluated exactly like
    eager. The node's `alpha`/`beta` attributes (1/6, 0.5 -- kept for graph
    readability) are deliberately NOT used: ONNX float attributes are float32,
    and `float32(1/6) * x` in a float64 graph rounds differently from `x / 6`,
    which can flip a downstream quantizer's rounding at a tie."""
    nodes = [
        *_fconst("three", 3.0),
        *_fconst("zero", 0.0),
        *_fconst("six", 6.0),
        helper.make_node("Add", ["x", "three"], ["x3"]),
        helper.make_node("Clip", ["x3", "zero", "six"], ["c"]),
        helper.make_node("Div", ["c", "six"], ["y"]),
    ]
    return helper.make_function(
        domain=DOMAIN, fname="HardSigmoid", inputs=["x"], outputs=["y"],
        nodes=nodes, opset_imports=_opset(), attributes=[],
        attribute_protos=[helper.make_attribute("alpha", 0.0), helper.make_attribute("beta", 0.0)],
    )


# ---------------------------------------------------------------------------
# Quantify::RMSNorm
# ---------------------------------------------------------------------------

class _IntEmitter:
    """Emits int64 ONNX nodes for the bit-exact RMSNorm body. Every helper
    returns the name of its output. Exactness: the reference evaluator runs
    integer `Div` through float64 (inexact above 2^53), so right shifts use
    `BitShift` on uint64 instead; `Mod`/`Mul`/`Pow` on int64 are exact. All
    shifted / masked values are non-negative."""

    def __init__(self):
        self.nodes: List[onnx.NodeProto] = []
        self._count = 0
        self._consts: Dict[tuple, str] = {}

    def op(self, op_type: str, *inputs: str, **attrs) -> str:
        self._count += 1
        out = f"v{self._count}"
        self.nodes.append(helper.make_node(op_type, list(inputs), [out], **attrs))
        return out

    def const(self, value, dtype=TensorProto.INT64) -> str:
        key = (value, dtype)
        if key not in self._consts:
            name = f"c{len(self._consts)}"
            self.nodes.append(helper.make_node(
                "Constant", [], [name], value=helper.make_tensor(f"{name}_t", dtype, [], [value])))
            self._consts[key] = name
        return self._consts[key]

    def attr(self, name: str) -> str:
        self.nodes.append(_ref_attr(f"a_{name}", name, "int"))
        return f"a_{name}"

    def _amount(self, k) -> str:
        return self.const(k) if isinstance(k, int) else k

    def pow2(self, k) -> str:
        return self.const(1 << k) if isinstance(k, int) else self.op("Pow", self.const(2), k)

    def shl(self, a: str, k) -> str:
        return self.op("Mul", a, self.pow2(k))

    def shr(self, a: str, k) -> str:
        au = self.op("Cast", a, to=TensorProto.UINT64)
        ku = self.op("Cast", self._amount(k), to=TensorProto.UINT64)
        return self.op("Cast", self.op("BitShift", au, ku, direction="RIGHT"), to=TensorProto.INT64)

    def low_bits(self, a: str, k) -> str:
        return self.op("Mod", a, self.pow2(k))

    def where(self, cond: str, a, b) -> str:
        return self.op("Where", cond, self._amount(a), self._amount(b))

    def clip(self, a: str, lo: int, hi: int) -> str:
        return self.op("Min", self.op("Max", a, self.const(lo)), self.const(hi))

    def add(self, *xs) -> str:
        out = self._amount(xs[0])
        for x in xs[1:]:
            out = self.op("Add", out, self._amount(x))
        return out

    def sub(self, a, b) -> str:
        return self.op("Sub", self._amount(a), self._amount(b))

    def mul(self, a, b) -> str:
        return self.op("Mul", self._amount(a), self._amount(b))

    def cmp(self, op_type: str, a, b) -> str:
        return self.op(op_type, self._amount(a), self._amount(b))


def _build_rmsnorm_function() -> onnx.FunctionProto:
    """Bit-exact FPGA RMSNorm (quantizers/rmsnorm.py::rmsnorm_fixed_point_integers,
    itself a port of rmsnorm_tf_fast.py), op for op in int64: exact sum of
    squares, reciprocal sqrt from a float64 first guess with exact integer
    correction, exact per-element product, round half to even, symmetric
    saturation. Inputs are the on-grid float values; codes are recovered with
    `x * 2^x_frac` (exact)."""
    e = _IntEmitter()
    D = TensorProto.DOUBLE
    i64 = TensorProto.INT64
    x_frac, g_frac = e.attr("x_frac"), e.attr("gamma_frac")
    out_frac, gp1 = e.attr("out_frac"), e.attr("gamma_plus_one")
    eext, neps, cf = e.attr("eext"), e.attr("neps"), e.attr("cf")
    c_sqn, max_mag = e.attr("c_sqn"), e.attr("max_magnitude")
    two_d = e.const(2.0, D)

    def to_int(v: str, frac: str) -> str:
        scaled = e.op("Mul", e.op("Cast", v, to=D), e.op("Pow", two_d, e.op("Cast", frac, to=D)))
        return e.op("Cast", e.op("Round", scaled), to=i64)

    x = to_int("x", x_frac)
    g = to_int("gamma", g_frac)

    # ---- per row: reciprocal RMS (rsqrt_unit) ----
    s = e.op("ReduceSum", e.mul(x, x), e.op("Constant", value=helper.make_tensor("ax", i64, [1], [-1])),
             keepdims=1)
    two_e = e.mul(eext, 2)
    lo = e.shl(e.low_bits(s, 32), two_e)
    hi = e.add(e.shl(e.shr(s, 32), two_e), e.shr(lo, 32))
    lo = e.add(e.low_bits(lo, 32), e.low_bits(neps, 32))
    hi = e.add(hi, e.shr(neps, 32), e.shr(lo, 32))
    lo = e.low_bits(lo, 32)
    zero = e.op("And", e.cmp("Equal", hi, 0), e.cmp("Equal", lo, 0))

    def bit_length(v: str) -> str:
        n = e.mul(v, 0)
        for k in (32, 16, 8, 4, 2, 1):
            t = e.shr(v, k)
            m = e.cmp("Greater", t, 0)
            n = e.add(n, e.where(m, k, 0))
            v = e.where(m, t, v)
        return e.add(n, e.op("Cast", e.cmp("Greater", v, 0), to=i64))

    msb = e.where(e.cmp("Greater", hi, 0), e.add(bit_length(hi), 31), e.sub(bit_length(lo), 1))
    j = e.where(zero, 0, e.shr(e.sub(63, msb), 1))
    shift = e.mul(j, 2)
    big = e.cmp("GreaterOrEqual", shift, 32)
    small_shift = e.where(big, 0, shift)
    big_shift = e.where(big, e.sub(shift, 32), 0)
    hi_n = e.where(big, e.low_bits(e.shl(lo, big_shift), 32),
                   e.low_bits(e.add(e.shl(hi, small_shift), e.shr(lo, e.sub(32, small_shift))), 32))
    lo_n = e.where(big, 0, e.low_bits(e.shl(lo, small_shift), 32))

    f = e.op("Add", e.op("Mul", e.op("Cast", hi_n, to=D), e.const(4294967296.0, D)), e.op("Cast", lo_n, to=D))
    q = e.op("Min", e.op("Cast", e.op("Floor", e.op("Sqrt", f)), to=i64), e.const((1 << 32) - 1))
    q = e.where(zero, 1 << 31, q)
    # q^2 as limbs
    qa, qb = e.shr(q, 16), e.low_bits(q, 16)
    mid = e.mul(e.mul(qa, qb), 2)
    sq_lo = e.add(e.mul(qb, qb), e.shl(e.low_bits(mid, 16), 16))
    qh = e.add(e.mul(qa, qa), e.shr(mid, 16), e.shr(sq_lo, 32))
    ql = e.low_bits(sq_lo, 32)
    r = e.add(e.mul(e.sub(hi_n, qh), 4294967296), e.sub(lo_n, ql))
    for _ in range(2):
        neg = e.cmp("Less", r, 0)
        r = e.where(neg, e.sub(e.add(r, e.mul(q, 2)), 1), r)
        q = e.where(neg, e.sub(q, 1), q)
        two_q1 = e.add(e.mul(q, 2), 1)
        up = e.cmp("GreaterOrEqual", r, two_q1)
        r = e.where(up, e.sub(r, two_q1), r)
        q = e.where(up, e.add(q, 1), q)

    c_d = e.op("Cast", c_sqn, to=D)
    m = e.op("Cast", e.op("Floor", e.op("Div", e.op("Mul", c_d, e.const(4294967296.0, D)),
                                        e.op("Cast", q, to=D))), to=i64)
    u, v = e.shr(m, 32), e.low_bits(m, 32)
    t = e.mul(v, e.shr(q, 16))
    low = e.add(e.shl(e.low_bits(t, 16), 16), e.mul(v, e.low_bits(q, 16)))
    high = e.add(e.mul(u, q), e.shr(t, 16), e.shr(low, 32))
    r = e.sub(e.mul(e.sub(c_sqn, high), 4294967296), e.low_bits(low, 32))
    for _ in range(2):
        neg = e.cmp("Less", r, 0)
        r = e.where(neg, e.add(r, q), r)
        m = e.where(neg, e.sub(m, 1), m)
        up = e.cmp("GreaterOrEqual", r, q)
        r = e.where(up, e.sub(r, q), r)
        m = e.where(up, e.add(m, 1), m)
    rm = e.where(zero, 0, e.low_bits(m, 34))
    rexp = e.where(zero, 0, e.sub(e.sub(e.add(j, eext), 32), cf))
    sh = e.add(e.sub(rexp, g_frac), out_frac)

    # ---- per element: exact product, round half to even, saturate ----
    g_one = e.op("Cast", e.op("Mul", e.op("Pow", two_d, e.op("Cast", g_frac, to=D)),
                              e.op("Cast", gp1, to=D)), to=i64)
    g_eff = e.add(g, g_one)
    prod = e.mul(e.op("Abs", x), e.op("Abs", g_eff))
    pa, pb = e.mul(prod, e.shr(rm, 17)), e.mul(prod, e.low_bits(rm, 17))
    high, low = e.add(pa, e.shr(pb, 17)), e.low_bits(pb, 17)
    negative = e.op("Xor", e.cmp("Less", x, 0), e.cmp("Less", g_eff, 0))

    k = e.op("Neg", sh)
    s_left = e.clip(e.op("Neg", k), 0, 40)
    p_capped = e.add(e.mul(e.op("Min", high, e.const(1 << 14)), 1 << 17), low)
    limit = e.shr(max_mag, s_left)
    sat_left = e.cmp("Greater", p_capped, limit)
    mag_left = e.where(sat_left, max_mag, e.shl(e.op("Min", p_capped, limit), s_left))
    a = e.clip(e.sub(k, 17), 0, 62)
    q_a = e.shr(high, a)
    rest = e.low_bits(high, a)
    half_a = e.pow2(e.op("Max", e.sub(a, 1), e.const(0)))
    a_zero = e.cmp("Equal", a, 0)
    rest_eq = e.cmp("Equal", rest, half_a)
    gt_a = e.where(a_zero, e.cmp("Greater", low, 1 << 16),
                   e.op("Or", e.cmp("Greater", rest, half_a), e.op("And", rest_eq, e.cmp("Greater", low, 0))))
    eq_a = e.where(a_zero, e.cmp("Equal", low, 1 << 16), e.op("And", rest_eq, e.cmp("Equal", low, 0)))
    kb = e.clip(k, 1, 16)
    q_b = e.add(e.shl(e.op("Min", high, e.const(1 << 31)), e.sub(17, kb)), e.shr(low, kb))
    rest_b = e.low_bits(low, kb)
    half_b = e.pow2(e.sub(kb, 1))
    use_a = e.cmp("GreaterOrEqual", k, 17)
    qr = e.where(use_a, q_a, q_b)
    gt = e.where(use_a, gt_a, e.cmp("Greater", rest_b, half_b))
    eq = e.where(use_a, eq_a, e.cmp("Equal", rest_b, half_b))
    odd = e.cmp("Equal", e.low_bits(qr, 1), 1)
    qr = e.add(qr, e.op("Cast", e.op("Or", gt, e.op("And", eq, odd)), to=i64))
    left = e.cmp("LessOrEqual", k, 0)
    mag = e.where(left, mag_left, e.op("Min", qr, max_mag))
    y_int = e.where(negative, e.op("Neg", mag), mag)

    out_scale = e.op("Pow", two_d, e.op("Neg", e.op("Cast", out_frac, to=D)))
    y = e.op("Mul", e.op("Cast", y_int, to=D), out_scale)
    e.nodes.append(helper.make_node("CastLike", [y, "x"], ["y"]))
    return helper.make_function(
        domain=DOMAIN, fname="RMSNorm", inputs=["x", "gamma"], outputs=["y"],
        nodes=e.nodes, opset_imports=_opset(),
        attributes=["x_frac", "gamma_frac", "out_frac", "gamma_plus_one", "eext", "neps",
                    "cf", "c_sqn", "max_magnitude"],
    )


# ---------------------------------------------------------------------------
# Quantify::MiniFloatQuant / Quantify::LNSQuant
# ---------------------------------------------------------------------------

class _Body:
    """Tiny helper for writing float64 function bodies: every op returns the
    name of its output; ints from attributes are cast to double."""

    def __init__(self):
        self.nodes: List[onnx.NodeProto] = []
        self.n = 0

    def op(self, op_type, *inputs, **attrs):
        self.n += 1
        out = f"t{self.n}"
        self.nodes.append(helper.make_node(op_type, list(inputs), [out], **attrs))
        return out

    def c(self, value: float):
        self.n += 1
        name = f"c{self.n}"
        self.nodes.extend(_fconst(name, float(value)))
        return name

    def attr(self, name: str):
        self.nodes.append(_ref_attr(f"i_{name}", name, "int"))
        return self.op("CastLike", f"i_{name}", "x")

    def where(self, cond, a, b):
        return self.op("Where", cond, a, b)

    def pow2(self, e):
        return self.op("Pow", self.two, e)


def _floor_log2(b: _Body, a_safe: str) -> str:
    """Exact floor(log2 a) for a > 0: Log-based guess corrected against
    exact powers of two (as in FloatingPointQuant)."""
    e0 = b.op("Floor", b.op("Div", b.op("Log", a_safe), b.ln2))
    e1 = b.where(b.op("Greater", b.pow2(e0), a_safe), b.op("Sub", e0, b.one), e0)
    return b.where(b.op("GreaterOrEqual", a_safe, b.pow2(b.op("Add", e1, b.one))), b.op("Add", e1, b.one), e1)


def _build_minifloat_quant_function() -> onnx.FunctionProto:
    """quantizers/minifloat_per_tensor.py::quantize_minifloat: round half to
    even to M mantissa bits at exponent max(floor(log2|x|), emin) (subnormals),
    saturate at (2 - 2^-M) * 2^emax, all times 2^shift; unsigned formats map
    negatives to 0."""
    b = _Body()
    b.two, b.one, b.ln2 = b.c(2.0), b.c(1.0), b.c(math.log(2.0))
    zero = b.c(0.0)
    m, emin, emax = b.attr("mantissa_bits"), b.attr("emin"), b.attr("emax")
    shift, signed = b.attr("shift"), b.attr("signed")
    a = b.op("Mul", b.op("Abs", "x"), b.pow2(b.op("Neg", shift)))
    is_zero = b.op("Equal", a, zero)
    a_safe = b.where(is_zero, b.one, a)
    ex = b.op("Max", _floor_log2(b, a_safe), emin)
    ulp = b.pow2(b.op("Sub", ex, m))
    r = b.op("Mul", b.op("Round", b.op("Div", a, ulp)), ulp)
    maxv = b.op("Mul", b.op("Sub", b.two, b.pow2(b.op("Neg", m))), b.pow2(emax))
    mag = b.op("Mul", b.op("Min", r, maxv), b.pow2(shift))
    neg = b.op("Less", "x", zero)
    y_signed = b.where(neg, b.op("Neg", mag), mag)
    y_unsigned = b.where(neg, zero, mag)
    b.nodes.append(helper.make_node("Where", [b.op("Equal", signed, b.one), y_signed, y_unsigned], ["y"]))
    return helper.make_function(
        domain=DOMAIN, fname="MiniFloatQuant", inputs=["x"], outputs=["y"], nodes=b.nodes,
        opset_imports=_opset(), attributes=["mantissa_bits", "emin", "emax", "shift", "signed"])


def _build_lns_quant_function() -> onnx.FunctionProto:
    """quantizers/lns_per_tensor.py::quantize_lns: exponent t = log2|x| * 2^F
    rounded per `rounding_code` (0 log, 1 linear, 2 ceil, 3 floor; ceil/floor
    exact against powers of two when F = 0), clamped to the code window,
    zero code / sign as configured."""
    b = _Body()
    b.two, b.one, b.ln2 = b.c(2.0), b.c(1.0), b.c(math.log(2.0))
    zero, half = b.c(0.0), b.c(0.5)
    f, kmax, kmin = b.attr("fraction_bits"), b.attr("e_max_code"), b.attr("e_min_code")
    signed, zcode, rc = b.attr("signed"), b.attr("zero_code"), b.attr("rounding_code")
    step = b.pow2(f)
    b.nodes.extend(_ref_tensor("frac_table", "frac_table"))   # 2^(r/2^F), r = 0..2^F-1 (float64)

    def grid(k):
        """2^(k / 2^F) = 2^q * table[r] -- same numbers as quantize_lns (exact)."""
        q = b.op("Floor", b.op("Div", k, step))
        r = b.op("Cast", b.op("Sub", k, b.op("Mul", q, step)), to=TensorProto.INT64)
        return b.op("Mul", b.op("Gather", "frac_table", r), b.pow2(q))

    a = b.op("Abs", "x")
    pos = b.op("Greater", a, zero)
    a_safe = b.where(pos, a, b.one)
    t = b.op("Mul", b.op("Div", b.op("Log", a_safe), b.ln2), step)
    k_log, k_ceil, k_floor = b.op("Round", t), b.op("Ceil", t), b.op("Floor", t)
    lo = k_floor
    lo1 = b.op("Add", lo, b.one)
    v_lo, v_hi = grid(lo), grid(lo1)
    k_lin = b.where(b.op("LessOrEqual", b.op("Sub", a_safe, v_lo), b.op("Sub", v_hi, a_safe)), lo, lo1)
    # F = 0: exact against powers of two
    km1 = b.op("Sub", k_ceil, b.one)
    kc = b.where(b.op("GreaterOrEqual", b.pow2(km1), a_safe), km1, k_ceil)
    kc = b.where(b.op("Less", b.pow2(kc), a_safe), b.op("Add", kc, b.one), kc)
    kf = b.where(b.op("Greater", b.pow2(k_floor), a_safe), b.op("Sub", k_floor, b.one), k_floor)
    kf = b.where(b.op("LessOrEqual", b.pow2(b.op("Add", kf, b.one)), a_safe), b.op("Add", kf, b.one), kf)
    f0 = b.op("Equal", f, zero)
    k_ceil = b.where(f0, kc, k_ceil)
    k_floor = b.where(f0, kf, k_floor)
    k = b.where(b.op("Equal", rc, zero), k_log,
                b.where(b.op("Equal", rc, b.one), k_lin,
                        b.where(b.op("Equal", rc, b.two), k_ceil, k_floor)))
    k = b.op("Min", k, kmax)
    small = b.op("Less", k, kmin)
    mag = grid(b.op("Max", k, kmin))
    v_min = grid(kmin)
    not_ceil = b.op("Not", b.op("Equal", rc, b.two))
    to_zero = b.op("And", b.op("And", small, b.op("Less", a, b.op("Mul", v_min, half))), not_ceil)
    zeroed = b.where(b.op("Or", to_zero, b.op("Not", pos)), zero, mag)
    no_zero_code = b.where(pos, mag, v_min)
    mag = b.where(b.op("Equal", zcode, b.one), zeroed, no_zero_code)
    y_signed = b.where(b.op("Less", "x", zero), b.op("Neg", mag), mag)
    b.nodes.append(helper.make_node("Where", [b.op("Equal", signed, b.one), y_signed, mag], ["y"]))
    return helper.make_function(
        domain=DOMAIN, fname="LNSQuant", inputs=["x"], outputs=["y"], nodes=b.nodes, opset_imports=_opset(),
        attributes=["fraction_bits", "e_max_code", "e_min_code", "signed", "zero_code", "rounding_code", "frac_table"])


_BUILDERS = {
    "FixedPointQuant": lambda: _build_fixed_point_quant_function(),
    "MiniFloatQuant": _build_minifloat_quant_function,
    "LNSQuant": _build_lns_quant_function,
    "RMSNorm": _build_rmsnorm_function,
    "Relu6": _build_relu6_function,
    "SiLU": _build_silu_function,
    "GELU": _build_gelu_function,
    "CoefficientQuant": _build_coefficient_quant_function,
    "FloatingPointQuant": _build_floating_point_quant_function,
    "Relu": lambda: _build_unary_function("Relu"),
    "Sigmoid": lambda: _build_unary_function("Sigmoid"),
    "Tanh": lambda: _build_unary_function("Tanh"),
    "HardSwish": lambda: _build_unary_function("HardSwish"),
    "LeakyRelu": lambda: _build_unary_function("LeakyRelu", {"alpha": ("alpha", 0.0)}),
    "Softmax": lambda: _build_unary_function("Softmax", {"axis": ("axis", 0)}),
    "HardSigmoid": _build_hard_sigmoid_function,
    "Dense": _build_dense_function,
}


def _used_quantify_op_types(graph: onnx.GraphProto) -> Set[str]:
    used = set()
    for node in graph.node:
        if node.domain == DOMAIN and node.op_type in _BUILDERS:
            used.add(node.op_type)
        # Subgraphs (If/Loop/Scan bodies) -- none of our exports currently
        # produce these, but walk them for robustness if that ever changes.
        for attr in node.attribute:
            if attr.HasField("g"):
                used |= _used_quantify_op_types(attr.g)
            for g in attr.graphs:
                used |= _used_quantify_op_types(g)
    return used


def embed_self_contained_functions(onnx_model: onnx.ModelProto) -> onnx.ModelProto:
    """Attach a `FunctionProto` for every `Quantify::*` op_type actually
    present in `onnx_model`'s graph, so it can be loaded and run with plain
    `onnxruntime.InferenceSession` -- no custom op registration. Idempotent:
    safe to call more than once (skips op_types already embedded), and a
    no-op for any op_type this module doesn't know how to implement (the
    model still exports/validates fine either way; it just won't be
    self-contained for that node until this module gains support for it).
    """
    already = {f.name for f in onnx_model.functions if f.domain == DOMAIN}
    needed = _used_quantify_op_types(onnx_model.graph) - already

    for op_type in sorted(needed):
        onnx_model.functions.append(_BUILDERS[op_type]())

    # Functions resolve via the model's own opset_import for their domain --
    # make sure "Quantify" is declared even if the caller's export_kwargs
    # didn't already set custom_opsets (export_onnx_with_io's default does).
    if needed and not any(o.domain == DOMAIN for o in onnx_model.opset_import):
        onnx_model.opset_import.append(helper.make_opsetid(DOMAIN, 1))

    return onnx_model
