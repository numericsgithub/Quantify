"""
Fixed-Point Per-Tensor Weight Quantizer for Brevitas.

This quantizer represents weights using fixed-point arithmetic with configurable
bit-width and rounding mode. The MSB/LSB positions and signed/unsigned mode
are automatically determined from the weight tensor to maximize the number of
unique representable values while minimizing quantization error.

Fixed-point representation:
    Given msb and lsb (both integers), the step size is 2^lsb.
    For unsigned with bit_width bits: representable values are
        k * 2^lsb  for k in [0, 2^bit_width - 1]
    For signed (two's complement) with bit_width bits:
        k * 2^lsb  for k in [-2^(bit_width-1), 2^(bit_width-1) - 1]

    The relationship: msb = lsb + bit_width - 1 (unsigned)
                      msb = lsb + bit_width - 1 (signed, MSB is sign bit)

Example (unsigned, bit_width=3, lsb=-1):
    step = 0.5, codes 0..7, values: 0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5

Example (signed, bit_width=4, lsb=-1):
    step = 0.5, codes -8..7, values: -4.0, -3.5, ..., 3.0, 3.5
    (narrow range excludes -4.0)
"""

import math
from enum import Enum
from typing import Tuple, Optional, Any, Union

import torch
import torch.nn as nn

from quantizers.base_injector import BaseWeightQuant, BaseActivationQuant
from brevitas.proxy.parameter_quant import BiasQuantProxyFromInjector
from torch.autograd import Function
from torch.onnx import symbolic_helper
from quantizers.base_quantizer import BaseQuantizer
from collections import deque

# ---------------------------------------------------------------------------
# Core fixed-point quantization
# ---------------------------------------------------------------------------

def quantize_fixed_point_with_integers(
    inputs: torch.Tensor,
    lsb: int,
    bit_width: int,
    signed: bool,
    rounding_mode: "RoundingMode",
    narrow_range: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Quantize a input tensor to a fixed-point grid.

    Parameters
    ----------
    inputs : torch.Tensor
        The floating-point input tensor.
    lsb : int
        Position of the least-significant bit (can be negative for fractional steps).
    bit_width : int
        Total number of bits (including sign bit for signed mode).
    signed : bool
        Whether to use signed two's-complement representation.
    rounding_mode : RoundingMode
        ROUND_TO_NEAREST_EVEN or FLOOR.
    narrow_range : bool
        If True and signed, exclude the most negative value (e.g. -4.0 for 4-bit)
        to make the range symmetric.  Default False.

    Returns
    -------
    torch.Tensor
        Quantized (dequantized) input tensor on the fixed-point grid.
    torch.Tensor
        Quantized (dequantized) input tensor on the fixed-point grid as integers.
    """
    orig_dtype = inputs.dtype
    # float32 has 24 bits of exact integer mantissa -- comfortably enough for
    # any bit_width used in this project (8-16b). Upcasting all the way to
    # float64 here used to roughly double the wall-clock cost of every
    # quantize call (extra memory traffic + cast kernels) for no precision
    # benefit at these bit-widths; only stay at float64 if the caller's input
    # tensor actually already is float64.
    calc_dtype = torch.float32 if orig_dtype != torch.float64 else torch.float64
    inputs_calc = inputs.to(calc_dtype)

    step = 2.0 ** lsb  # lsb is a plain Python int -- no tensor needed here

    if signed:
        integer_min = -(2 ** (bit_width - 1))
        if narrow_range:
            integer_min += 1  # exclude most-negative integer
        integer_max = 2 ** (bit_width - 1) - 1
    else:
        integer_min = 0
        integer_max = 2 ** bit_width - 1

    # Quantize: map to integer, round, clamp, scale back
    integers = inputs_calc / step
    integers = _round(integers, rounding_mode)
    integers = torch.clamp(integers, integer_min, integer_max)
    quantized = integers * step

    # Cast back to the caller's dtype
    quantized = quantized.to(orig_dtype)

    return quantized, integers

def quantize_fixed_point(inputs: torch.Tensor, lsb: int, bit_width: int, signed: bool, rounding_mode: "RoundingMode", narrow_range: bool = False) -> torch.Tensor:
    """
    Quantize a input tensor to a fixed-point grid.

    Parameters
    ----------
    inputs : torch.Tensor
        The floating-point input tensor.
    lsb : int
        Position of the least-significant bit (can be negative for fractional steps).
    bit_width : int
        Total number of bits (including sign bit for signed mode).
    signed : bool
        Whether to use signed two's-complement representation.
    rounding_mode : RoundingMode
        ROUND_TO_NEAREST_EVEN or FLOOR.
    narrow_range : bool
        If True and signed, exclude the most negative value (e.g. -4.0 for 4-bit)
        to make the range symmetric.  Default False.

    Returns
    -------
    torch.Tensor
        Quantized (dequantized) input tensor on the fixed-point grid.

    Note
    ----
    Backward is plain STE (slope 1 everywhere). Clipped STE is applied one level
    up in BaseQuantizer.forward via ClippedSTEFn + _in_range_mask, so it is
    shared by all quantizers rather than baked into this function.
    """
    quantized, _, _, _ = FixedPointQuantFnTestingThings.apply(inputs, lsb, bit_width, signed, rounding_mode, narrow_range)
    # quantized, _ =  quantize_fixed_point_with_integers(inputs, lsb, bit_width, signed, rounding_mode, narrow_range)

    return quantized


# ---------------------------------------------------------------------------
# Optimal LSB search
# ---------------------------------------------------------------------------

def find_optimal_lsb(
    inputs: torch.Tensor,
    bit_width: int,
    signed: bool,
    rounding_mode: "RoundingMode",
    narrow_range: bool = False,
    prefer_high_lsb: bool = False,
    max_clip_pct: Optional[float] = None,
    max_abs_value: Optional[float] = None,
    min_lsb: Optional[int] = None,
) -> Tuple[int, int, list]:
    """
    Search over LSB positions to find the best fixed-point step size.

    Two selection rules:
      prefer_high_lsb=False (weights, biases): maximise the number of unique
        quantised output values, ties broken by smallest SAD — prefers a
        finer grid when multiple LSBs reach the same unique count.
      prefer_high_lsb=True (activations): COVERAGE-FIRST. Maximising unique
        quantised values (the weight-mode objective) systematically clips
        outliers: a narrow grid packs many more distinct codes into a dense
        bulk-of-distribution cluster than a wide grid does, so it always wins
        the "maximise unique count" objective even though it saturates rare
        extreme values. Instead, pick the FINEST (lowest) LSB whose
        representable range still covers abs_max without clipping it — this
        guarantees the full observed range (including outliers) survives
        calibration, and is the finest resolution possible subject to that
        constraint.

    max_clip_pct : only consulted when prefer_high_lsb=False. A hard ceiling
        on the percentage of input values that may fall outside the
        representable range (and so get clipped) at the selected LSB. Any
        candidate LSB exceeding it is disqualified from the "maximise unique
        count" selection above, regardless of how good its unique-count/SAD
        would otherwise be -- a bit-width that technically resolves the bulk
        of the distribution very finely is useless if it clips too much of
        it. `max_clip_pct=0.0` means NO clipping at all is tolerated (used
        for biases). The search range (`search_lo`..`search_hi`, centered on
        `ideal_lsb` -- the LSB that exactly spans `abs_max` with zero
        clipping) always includes LSBs coarse enough to clip nothing, so
        there is always at least one qualifying candidate; if every tested
        LSB were somehow disqualified, the one that clipped the least is
        used as a defensive fallback instead of leaving the quantizer
        uncalibrated.

    max_abs_value : a hard ceiling on the observed `abs_max` BEFORE it drives
        LSB selection (either rule). Used for the input quantizer of a
        saturating activation (e.g. ReLU6, Sigmoid, Tanh -- see
        `quantizers/activations.py` and pitfall #21 in
        `docs/llm/pitfalls/brevitas_pitfalls.md`): without this, a huge
        pre-activation outlier would make coverage-first size the ENTIRE
        grid to cover it, even though the activation itself clips/saturates
        far below that -- wasting resolution on a range the activation
        throws away anyway. Capping `abs_max` here means any real input
        beyond the cap gets clipped by the quantizer (intentional: it would
        have been clipped/saturated by the activation right afterward
        regardless). `None` (default) leaves `abs_max` as observed, matching
        every other use of this function (weights, biases, non-saturating
        activations).

    min_lsb : a hard FLOOR on the selected LSB (the grid may be this fine or
        coarser, never finer). Used for the output quantizer of a
        value-preserving activation (ReLU, ReLU6 -- see
        `quantizers/activations.py`): its output values are a subset of its
        input quantizer's grid, so any LSB finer than the input's can only
        add codes that never occur ("empty LSBs"), wasting bits that could
        have gone to range. The floor is applied on top of whichever
        selection rule is active; `None` (default) leaves the search
        unconstrained.

    Returns
    -------
    (best_lsb, best_unique, search_records)
        search_records is a list of (lsb, n_unique, sad) for every position tested,
        ordered high→low, used by the diagnostic plot.
    """
    w_min = inputs.min().item()
    w_max = inputs.max().item()
    abs_max = max(abs(w_min), abs(w_max))
    if max_abs_value is not None:
        abs_max = min(abs_max, max_abs_value)

    if abs_max == 0.0:
        # all-zero tensor, LSB doesn't matter (but still honour the floor)
        return (0 if min_lsb is None else max(0, min_lsb)), 1, []

    if signed:
        n_positive_codes = 2 ** (bit_width - 1) - 1
        if n_positive_codes <= 0:
            n_positive_codes = 1
    else:
        n_positive_codes = 2 ** bit_width - 1
    integer_max = n_positive_codes
    if signed:
        integer_min = -(2 ** (bit_width - 1))
        if narrow_range:
            integer_min += 1
    else:
        integer_min = 0

    ideal_lsb = math.log2(abs_max / n_positive_codes) if n_positive_codes > 0 else 0
    search_lo = math.floor(ideal_lsb) - 12
    search_hi = math.ceil(ideal_lsb) + 12
    if min_lsb is not None:
        search_hi = max(search_hi, min_lsb)  # the floor itself must be a candidate

    if prefer_high_lsb:
        # Coverage-first: smallest step whose range still contains abs_max.
        coverage_lsb = math.ceil(ideal_lsb)
        while integer_max * (2.0 ** (coverage_lsb - 1)) >= abs_max:
            coverage_lsb -= 1  # a finer step still covers abs_max -- keep sharpening
        while integer_max * (2.0 ** coverage_lsb) < abs_max:
            coverage_lsb += 1  # float rounding left us a hair too fine -- back off
        if min_lsb is not None:
            coverage_lsb = max(coverage_lsb, min_lsb)  # never finer than the floor

    best_lsb = search_lo
    best_unique = -1
    best_sad = float("inf")
    search_records: list = []  # (lsb, n_unique, sad) — high to low

    n_total = inputs.numel()
    found_qualifying = False
    fallback_lsb = search_lo
    fallback_clip_pct = float("inf")

    for lsb in reversed(range(search_lo, search_hi + 1)):
        q = quantize_fixed_point(inputs, lsb, bit_width, signed, rounding_mode, narrow_range)
        n_unique = int(torch.unique(q).numel())
        sad = float(torch.sum(torch.abs(inputs - q)).item())
        search_records.append((lsb, n_unique, sad))

        if min_lsb is not None and lsb < min_lsb:
            continue  # finer than the floor -- recorded for the plot, never selectable

        if prefer_high_lsb:
            if lsb == coverage_lsb:
                best_lsb = lsb
                best_unique = n_unique
                best_sad = sad
        else:
            if max_clip_pct is not None:
                step = 2.0 ** lsb
                q_min = integer_min * step
                q_max = integer_max * step
                n_clip = int(((inputs < q_min) | (inputs > q_max)).sum().item())
                clip_pct = 100.0 * n_clip / max(n_total, 1)
                if clip_pct < fallback_clip_pct:
                    fallback_lsb = lsb
                    fallback_clip_pct = clip_pct
                if clip_pct > max_clip_pct:
                    continue  # disqualified -- clips more than the allowed ceiling
                found_qualifying = True
            # Weight/bias mode: ties broken by minimum SAD (finer grid preferred)
            if n_unique > best_unique or (n_unique == best_unique and sad < best_sad):
                best_lsb = lsb
                best_unique = n_unique
                best_sad = sad

    if min_lsb is not None and best_lsb < min_lsb:
        best_lsb = min_lsb  # defensive: nothing selectable (shouldn't happen)

    if max_clip_pct is not None and not found_qualifying:
        # Defensive fallback: every tested LSB clipped more than max_clip_pct
        # allows (shouldn't happen -- the search range always reaches an
        # LSB coarse enough for 0% clipping). Use the least-clipping one
        # rather than silently calibrating with an over-clipping grid.
        for lsb, n_unique, sad in search_records:
            if lsb == fallback_lsb:
                best_lsb, best_unique, best_sad = lsb, n_unique, sad
                break

    return best_lsb, best_unique, search_records


# ---------------------------------------------------------------------------
# Rounding helpers
# ---------------------------------------------------------------------------

class RoundingMode(Enum):
    ROUND_TO_NEAREST_EVEN = "round_to_nearest_even"
    FLOOR = "floor"
    ROUND = "round"


# Integer encoding of RoundingMode used ONLY for the `rounding_mode_i`
# attribute emitted alongside `rounding_mode_s` on exported ONNX nodes --
# see utils/onnx_self_contained.py. The embedded ONNX FunctionProto bodies
# need to pick a rounding operator per node *instance* (every node's
# attributes are fixed, but the function body is shared across all nodes of
# that op_type in the model), and there's no standard ONNX op for comparing
# strings, so the mode is also encoded numerically for a `Where`-based
# selection inside the function body. `rounding_mode_s` remains the
# human-readable source of truth; this is a derived, redundant attribute.
ROUNDING_MODE_TO_INT = {
    RoundingMode.FLOOR: 0,
    RoundingMode.ROUND: 1,
    RoundingMode.ROUND_TO_NEAREST_EVEN: 2,
}


def _round(x: torch.Tensor, mode: RoundingMode) -> torch.Tensor:
    """Round tensor according to the selected rounding mode."""
    if mode is RoundingMode.FLOOR:
        return torch.floor(x)
    if mode is RoundingMode.ROUND:
        return torch.floor(x + 0.5)
    if mode is RoundingMode.ROUND_TO_NEAREST_EVEN:
        return torch.round(x)
    raise Exception(f"Unknown rounding mode! {mode}")


# ---------------------------------------------------------------------------
# ONNX Custom Node Shim
# ---------------------------------------------------------------------------

class FixedPointQuantFnTestingThings(Function):
    """Symbolic shim: emits a single `Quantify::FixedPointQuant` ONNX node."""
    # inputs, lsb, bit_width, signed, rounding_mode, narrow_range
    @staticmethod
    def forward(ctx, x, lsb, bit_width, signed, rounding_mode, narrow_range):
        # Compute quantization for PyTorch inference/tracing
        quantized, integers = quantize_fixed_point_with_integers(
            x, int(lsb), int(bit_width), signed, rounding_mode, narrow_range
        )

        bw = torch.tensor(float(bit_width), dtype=x.dtype, device=x.device)
        return quantized, 0.0, 0.0, bw

    @staticmethod
    def backward(ctx, grad_quantized, grad_scale, grad_zero_point, grad_bw):
        # Plain Straight-Through Estimator (slope 1 everywhere). Clipped STE is
        # applied in BaseQuantizer.forward (shared across quantizers), not here.
        return grad_quantized, None, None, None, None, None, None


class FixedPointQuantFn(Function):
    """Symbolic shim: emits a single `Quantify::FixedPointQuant` ONNX node."""
    
    _integer_queue: deque = deque()

    @staticmethod
    def symbolic(g, x, scale, zero_point, lsb, bit_width, signed, narrow_range, rounding_mode):
        # Extract scale and zero_point values to embed as attributes instead of separate constant nodes
        # During ONNX export, scale and zero_point are torch._C.Value objects, not tensors.
        scale_val = symbolic_helper._maybe_get_const(scale, "t")
        zero_point_val = symbolic_helper._maybe_get_const(zero_point, "t")

        # Pop the integers that the corresponding forward() enqueued
        captured = FixedPointQuantFn._integer_queue.popleft()

        # integer_min_f/integer_max_f/rounding_mode_i are redundant with
        # bit_width_i/signed_i/narrow_range_i/rounding_mode_s -- precomputed
        # here (Python ints/mode are already known at export time) purely so
        # the embedded ONNX FunctionProto body (utils/onnx_self_contained.py)
        # doesn't need to reconstruct them via in-graph integer arithmetic or
        # string comparison. See ROUNDING_MODE_TO_INT's docstring.
        if signed:
            integer_min = -(2 ** (int(bit_width) - 1)) + (1 if narrow_range else 0)
            integer_max = 2 ** (int(bit_width) - 1) - 1
        else:
            integer_min = 0
            integer_max = 2 ** int(bit_width) - 1

        # min_value_f/max_value_f: the actual representable range in the
        # tensor's own units (integer_min/max * step) -- purely for graph
        # readability (e.g. in Netron), so a reader can see at a glance what
        # this node's grid spans without computing it from lsb/bit_width/
        # signed/narrow_range by hand. Not consumed by the embedded
        # FunctionProto body (utils/onnx_self_contained.py), which clips on
        # the integer domain via integer_min_f/integer_max_f instead.
        step = 2.0 ** int(lsb)
        min_value = integer_min * step
        max_value = integer_max * step

        quantized = g.op(
            "Quantify::FixedPointQuant",
            x,
            scale_f=scale_val,
            zero_point_f=zero_point_val,
            lsb_i=int(lsb),
            bit_width_i=int(bit_width),
            signed_i=int(signed),
            narrow_range_i=int(narrow_range),
            rounding_mode_s=str(rounding_mode.value),
            integer_min_f=float(integer_min),
            integer_max_f=float(integer_max),
            min_value_f=float(min_value),
            max_value_f=float(max_value),
            rounding_mode_code_i=ROUNDING_MODE_TO_INT[rounding_mode],
            quantized_ints_t=captured,
        ).setType(x.type())
        
        # Brevitas expects a 4-tuple output; create bw constant
        bw = g.op("Constant", value_t=torch.tensor(float(bit_width)))
        return quantized, scale, zero_point, bw

    @staticmethod
    def forward(ctx, x, scale, zero_point, lsb, bit_width, signed, narrow_range, rounding_mode):
        ctx.save_for_backward(x)
        # Compute quantization for PyTorch inference/tracing
        quantized, integers = quantize_fixed_point_with_integers(
            x, int(lsb), int(bit_width), signed, rounding_mode, narrow_range
        )
        
        if torch.onnx.is_in_onnx_export():
            with torch.no_grad():
                # Enqueue; symbolic() will dequeue in the same order
                FixedPointQuantFn._integer_queue.append(integers.cpu().to(torch.long))
                
        bw = torch.tensor(float(bit_width), dtype=x.dtype, device=x.device)
        return quantized, scale, zero_point, bw

    @staticmethod
    def backward(ctx, grad_quantized, grad_scale, grad_zero_point, grad_bw):
        print("grad_quantizedgrad_quantized", grad_quantized)
        # Straight-Through Estimator: pass gradient through for the first input
        return grad_quantized, None, None, None, None, None, None, None

    @classmethod
    def reset_capture_state(cls):
        cls._integer_queue.clear()


# ---------------------------------------------------------------------------
# Torch Module — usable as a standalone quantizer
# ---------------------------------------------------------------------------

# Per-role clipping ceiling consulted by FixedPointPerTensorQuantizer._calibrate
# via find_optimal_lsb's max_clip_pct. Weights tolerate up to 15% of values
# clipped (a bit-width that resolves the bulk of the weight distribution very
# finely is still useless if it clips more than that); biases tolerate none
# at all (0%) -- a clipped bias shifts every output of that channel by a
# fixed amount, every single forward pass, so it is never acceptable.
# Activations are untouched (prefer_high_lsb's own coverage-first rule
# already guarantees 0% clipping through a different mechanism -- see
# find_optimal_lsb's docstring) -- "unknown" (a standalone quantizer with no
# role set) is unconstrained, matching the pre-existing default behavior.
_MAX_CLIP_PCT_BY_ROLE = {
    "weight": 15.0,
    "bias": 0.0,
}


class LsbFloorLink:
    """Late-bound "my grid may not be finer than my sibling's" rule.

    Handed to an output quantizer through the Brevitas injector (it reaches
    `FixedPointPerTensorQuantizer.__init__` as `lsb_floor_link`), then bound
    to the owning activation module via `bind()`. The sibling input
    quantizer is looked up by walking `owner.<input_attr>` at EVERY call
    rather than cached, because Brevitas recreates quantizer objects on
    `load_state_dict()` (pitfall #12) and a held reference would go stale;
    the link itself survives that, as the injector keeps handing it to each
    new quantizer. It holds a plain strong reference to `owner` so that
    `copy.deepcopy`/pickling of the model re-point it at the copy.

    `lsb_floor()` returns `None` (no constraint) while the input quantizer
    is missing, not a `FixedPointPerTensorQuantizer`, or not yet calibrated.

    max_floor : optional ceiling on the returned floor. ReLU6 clamps at 6,
        which is a multiple of 2**1 but not of any coarser grid, so its
        output grid must be allowed to be as fine as 2**1 even when the
        input grid is coarser (`max_floor=1`).
    """

    def __init__(self, input_attr: str = "input_quant", max_floor: Optional[int] = None):
        self.input_attr = input_attr
        self.max_floor = max_floor
        self.owner = None

    def bind(self, owner) -> "LsbFloorLink":
        self.owner = owner
        return self

    def lsb_floor(self) -> Optional[int]:
        src = getattr(self.owner, self.input_attr, None) if self.owner is not None else None
        if src is None or not hasattr(src, "modules"):
            return None
        for m in src.modules():
            if isinstance(m, FixedPointPerTensorQuantizer):
                if not m.search_done_value:
                    return None
                floor = int(m._lsb_value)
                return floor if self.max_floor is None else min(floor, self.max_floor)
        return None


class FixedPointPerTensorQuantizer(BaseQuantizer):
    """
    A self-contained fixed-point per-tensor quantizer.

    Parameters
    ----------
    bit_width : int
        Number of bits for the quantized representation.
    signed : bool
        Whether to use signed two's-complement representation. Explicitly set
        to match Brevitas proxy expectations and avoid QuantTensor validity errors.
    rounding_mode : RoundingMode
        ROUND_TO_NEAREST_EVEN (default) or FLOOR.
    narrow_range : bool
        Exclude most-negative code in signed mode (default False).
    clipped_ste : bool or str
        Backward behavior for inputs the forward clamp saturated, one of:
          "not_clip" (or False): plain STE, slope 1 everywhere --
            a clipped weight keeps getting gradient and can drift arbitrarily
            far outside the range without changing the output.
          "clip" (or True, default): clipped STE, slope 0 outside the range -- no
            drift, but a clipped weight never gets gradient again (stuck
            unless the range changes).
          "single_direction_clip": slope 0 outside the range only for
            gradients pushing the value further out; gradients pointing back
            into the range pass -- no drift and no getting stuck.
        See examples/ste_clipping_demo.py (old_examples branch) for all three side by side. The
        setting and the masking mechanism live in BaseQuantizer; this class
        supplies the fixed-point range via _in_range_mask()/_clip_side().
        Only affects the live training/inference path; the ONNX-export path
        is unchanged.
    max_abs_value : Optional[float]
        Hard ceiling passed through to `find_optimal_lsb`'s `max_abs_value`
        (see its docstring) -- caps the observed `abs_max` before it drives
        LSB selection, regardless of `quantizer_role`. Used for the input
        quantizer of a saturating activation (ReLU6/Sigmoid/Tanh -- see
        `quantizers/activations.py`); `None` (default) leaves calibration
        unconstrained, as before.
    lsb_floor_link : Optional[LsbFloorLink]
        If set, consulted at every calibration for a minimum LSB (see
        `find_optimal_lsb`'s `min_lsb`): the quantizer never calibrates to a
        grid finer than the one it is linked to. Used for the output
        quantizer of ReLU/ReLU6 (`quantizers/activations.py`), whose output
        values already lie on the input quantizer's grid. `None` (default)
        = no floor.
    constant_ok : bool
        Treat a calibration that sees a single unique quantized value as
        successful. By default a one-valued tensor leaves `search_done` False
        (a degenerate "nothing to calibrate" signal), so the quantizer
        recalibrates on every forward and an active one in eval mode raises.
        That is wrong for tensors that are legitimately constant, like the
        frozen all-equal weights and zero bias of `QuantAvgPool*d`
        (`quantizers/layers.py`). Default False. (A non-zero one-element
        weight / bias, e.g. the bias of a Dense with one output, always
        counts as calibrated: it can never show two unique values.)
    force_signed : bool
        Always calibrate to a signed (two's complement) grid, even when the
        calibration data is all non-negative. By default the sign mode is
        taken from the data. Used where the consumer has a fixed signed
        datapath regardless of the data, like `QuantRMSNorm`
        (`quantizers/rmsnorm.py`). Default False.
    max_clip_pct : Optional[float]
        Overrides the role's clipping ceiling (`_MAX_CLIP_PCT_BY_ROLE`:
        weights 15%, biases 0%) for the unique-count LSB search used by
        weights/biases. `None` (default) keeps the role's ceiling. Large
        weight matrices with outliers (e.g. LLM projections) at high bit-width
        need a low ceiling: maximising unique codes would otherwise pick a
        fine grid that saturates up to 15% of the weights -- the outliers.
    """

    def __init__(
        self,
        bit_width: int = 8,
        signed: bool = True,
        rounding_mode: RoundingMode = RoundingMode.ROUND,
        narrow_range: bool = False,
        quantizer_role: str = "unknown",
        clipped_ste: Union[bool, str] = "clip",
        max_abs_value: Optional[float] = None,
        lsb_floor_link: Optional["LsbFloorLink"] = None,
        constant_ok: bool = False,
        force_signed: bool = False,
        max_clip_pct: Optional[float] = None,
    ):
        # clipped_ste is stored by BaseQuantizer (shared by all quantizers).
        super().__init__(bit_width=bit_width, clipped_ste=clipped_ste)
        self.signed = signed
        self.rounding_mode = rounding_mode
        self.narrow_range = narrow_range
        self.quantizer_role = quantizer_role
        self.max_abs_value = max_abs_value
        # Plain (non-Module) attribute on purpose: the link points back at the
        # owning activation module, which must not become a submodule here.
        self.lsb_floor_link = lsb_floor_link
        self.constant_ok = constant_ok
        self.force_signed = force_signed
        self.max_clip_pct = max_clip_pct

        # Register search results as buffers to ensure they are serialized in state_dict
        self.register_buffer('search_result_is_signed', torch.tensor(signed, dtype=torch.bool))
        self.register_buffer('search_result_lsb', torch.tensor(0, dtype=torch.long))
        # Python-side mirrors -- see BaseQuantizer._cached_scalar / the note
        # in BaseQuantizer.__init__. _load_calibration() runs on every
        # quantizing forward call once calibrated, so without this every
        # single forward pass would force two GPU syncs just to re-read two
        # numbers that rarely change after calibration (self-invalidates via
        # each buffer's `._version`, so an external override -- e.g. PTQ LSB
        # override scripts -- is still picked up correctly).
        self._search_result_lsb_cached: int = 0
        self._search_result_lsb_version: int = -1
        self._search_result_is_signed_cached: bool = bool(signed)
        self._search_result_is_signed_version: int = -1

    @property
    def _lsb_value(self) -> int:
        return self._cached_scalar(
            self.search_result_lsb, "_search_result_lsb_cached", "_search_result_lsb_version", int)

    @property
    def _signed_value(self) -> bool:
        return self._cached_scalar(
            self.search_result_is_signed, "_search_result_is_signed_cached",
            "_search_result_is_signed_version", bool)

    def _calibrate(self, x: torch.Tensor) -> Any:
        """Run calibration/search logic and return a params dict."""
        self.signed = bool(self.force_signed) or not bool(torch.all(x >= 0.0))
        lsb, num_unique, search_records = find_optimal_lsb(
            x,
            self.bit_width,
            self.signed,
            self.rounding_mode,
            self.narrow_range,
            prefer_high_lsb=(self.quantizer_role == "activation"),
            max_clip_pct=(self.max_clip_pct if self.max_clip_pct is not None
                          else _MAX_CLIP_PCT_BY_ROLE.get(self.quantizer_role)),
            max_abs_value=self.max_abs_value,
            min_lsb=(self.lsb_floor_link.lsb_floor()
                     if self.lsb_floor_link is not None else None),
        )
        return {
            'lsb': lsb,
            'signed': self.signed,
            'num_unique': num_unique,
            'search_records': search_records,
            # a one-element weight / bias (e.g. the bias of a 1-output Dense) can
            # never show two unique values: non-zero, it is calibrated
            'single_param': (self.quantizer_role in ("weight", "bias") and x.numel() == 1
                             and bool(torch.any(x != 0))),
        }

    def _save_calibration(self, params: Any) -> None:
        """Save calibration results to buffers (and their Python-side mirrors)."""
        self.search_result_is_signed.fill_(params['signed'])
        self.search_result_lsb.fill_(params['lsb'])
        self._search_result_is_signed_cached = bool(params['signed'])
        self._search_result_is_signed_version = self.search_result_is_signed._version
        self._search_result_lsb_cached = int(params['lsb'])
        self._search_result_lsb_version = self.search_result_lsb._version
        self.set_search_done(params['num_unique'] > 1 or self.constant_ok
                             or bool(params.get('single_param', False)))

    def _load_calibration(self) -> Any:
        """Load calibration results, reading the cache when the buffers
        haven't changed since the last read -- see BaseQuantizer._cached_scalar."""
        return {
            'lsb': self._lsb_value,
            'signed': self._signed_value,
        }

    def _quantize(self, x: torch.Tensor, params: Any) -> torch.Tensor:
        """Apply quantization using the provided parameters."""
        # Use the custom Function only during ONNX export to emit the custom node.
        # During training_harness/inference, call the direct math function to avoid overhead.
        if torch.onnx.is_in_onnx_export():
            quantized, _, _, _ = FixedPointQuantFn.apply(
                x,
                torch.tensor(2.0 ** params['lsb'], dtype=x.dtype, device=x.device),
                torch.tensor(0.0, dtype=x.dtype, device=x.device),
                params['lsb'],
                self.bit_width,
                params['signed'],
                self.narrow_range,
                self.rounding_mode
            )
            return quantized
        return quantize_fixed_point(
            x,
            int(params['lsb']),
            self.bit_width,
            params['signed'],
            self.rounding_mode,
            self.narrow_range
        )

    def _in_range_mask(self, x: torch.Tensor, params: Any) -> torch.Tensor:
        """Clipped-STE support: True where x lands inside the fixed-point grid's
        representable range, False where the forward clamp saturated it.

        The range limits in float units are integer_min*step and
        integer_max*step (step = 2**lsb) — the exact bounds torch.clamp()
        saturated against in quantize_fixed_point_with_integers. Boundary
        convention is inclusive (>= lower AND <= upper): a weight sitting
        exactly on the bottom or top code counts as in-range and keeps slope 1.
        """
        lower, upper = self._range_limits(params)
        return (x >= lower) & (x <= upper)

    def _clip_side(self, x: torch.Tensor, params: Any) -> torch.Tensor:
        """Single-direction clipped-STE support: -1 where x lies below the
        fixed-point range, +1 above it, 0 inside (inclusive, same bounds as
        _in_range_mask)."""
        lower, upper = self._range_limits(params)
        return (x > upper).to(torch.int8) - (x < lower).to(torch.int8)

    def _range_limits(self, params: Any) -> Tuple[float, float]:
        """Representable range in float units: integer_min*step, integer_max*step."""
        lsb = int(params['lsb'])
        signed = params['signed']
        step = 2.0 ** lsb
        if signed:
            integer_min = -(2 ** (self.bit_width - 1))
            if self.narrow_range:
                integer_min += 1  # exclude most-negative integer
            integer_max = 2 ** (self.bit_width - 1) - 1
        else:
            integer_min = 0
            integer_max = 2 ** self.bit_width - 1
        return integer_min * step, integer_max * step

    def _get_metadata(self, params: Any, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return scale, zero_point, and bit_width tensors matching x's dtype/device."""
        scale = torch.tensor(2.0 ** params['lsb'], dtype=x.dtype, device=x.device)
        zero_point = torch.tensor(0.0, dtype=x.dtype, device=x.device)
        bit_width = torch.tensor(float(self.bit_width), dtype=x.dtype, device=x.device)
        return scale, zero_point, bit_width

    def _get_diagnostics_params(self, params) -> dict:
        d = {
            "lsb":            int(params["lsb"]),
            "bit_width":      self.bit_width,
            "signed":         bool(params.get("signed", self.signed)),
            "quantizer_role": self.quantizer_role,
        }
        if "search_records" in params:
            d["search_records"] = params["search_records"]
        return d

    def detect_signed(self, inputs: torch.Tensor) -> bool:
        """Return True if any input is negative. (Kept for backward compatibility / manual checks)"""
        return bool((inputs < 0).any().item())


# ---------------------------------------------------------------------------
# Brevitas Injector — plug into QuantLinear, QuantConv2d, etc.
# ---------------------------------------------------------------------------

class FixedPointPerTensorWeightQuant(BaseWeightQuant):
    """
    Brevitas-compatible Injector for the fixed-point per-tensor weight
    quantizer.

    Usage::

        from brevitas.nn import QuantLinear
        layer = QuantLinear(
            in_features=64,
            out_features=32,
            bias=True,
            weight_quant=FixedPointPerTensorWeightQuant,
        )

    Override class attributes to customise::

        class My4bitQuant(FixedPointPerTensorWeightQuant):
            bit_width = 4
            rounding_mode = RoundingMode.FLOOR
    """

    rounding_mode = RoundingMode.ROUND
    narrow_range = False
    signed = True  # Explicitly declared to match proxy expectation and avoid QuantTensor validity errors
    tensor_quant = FixedPointPerTensorQuantizer


# ------ Brevitas Injector ------
class FixedPointPerTensorActivationQuant(BaseActivationQuant):
    """
    Brevitas-compatible Injector for the fixed-point per-tensor activation
    quantizer.

    Usage:
        act = QuantReLU(act_quant=FixedPointPerTensorActivationQuant)
    """

    rounding_mode = RoundingMode.FLOOR
    narrow_range = False
    signed = False  # Explicitly declared to match proxy expectation
    tensor_quant = FixedPointPerTensorQuantizer


# ------ Brevitas Injector for Bias ------
class FixedPointPerTensorBiasQuant(BaseWeightQuant):
    """
    Brevitas-compatible Injector for the fixed-point per-tensor bias quantizer.

    Usage:
        layer = QuantLinear(
            in_features=64, out_features=32, bias=True,
            weight_quant=FixedPointPerTensorWeightQuant,
            bias_quant=FixedPointPerTensorBiasQuant,
        )
    """

    proxy_class = BiasQuantProxyFromInjector
    requires_input_scale = False  # Bias scale is computed from bias data itself
    rounding_mode = RoundingMode.ROUND
    narrow_range = False
    signed = True  # Explicitly declared to match proxy expectation
    tensor_quant = FixedPointPerTensorQuantizer
    quantizer_role = "bias"
