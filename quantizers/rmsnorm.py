"""
Fixed-point RMSNorm for Quantify, bit-exact with the FPGA `rmsnorm_serial`.

    y_i = x_i * g_i       / sqrt(mean(x^2) + eps)     gamma_plus_one=False
    y_i = x_i * (1 + g_i) / sqrt(mean(x^2) + eps)     gamma_plus_one=True

The normalization runs over the last dimension. `QuantRMSNorm` owns three
fixed-point quantizers: the input (`input_quant`), the gain vector gamma
(`weight_quant`) and the output (`output_quant`). Their calibrated formats ARE
the hardware generics:

    X_W    = input bit-width       X_FRAC   = -input LSB
    G_W    = gamma bit-width       G_FRAC   = -gamma LSB
    OUT_W  = output bit-width      OUT_FRAC = -output LSB

`rmsnorm_fixed_point_integers()` is the torch port of the integer algorithm of
`rmsnorm_tf_fast.py` (the bit-exact TensorFlow model of the RTL): an exact sum
of squares, a reciprocal square root from a float64 first guess corrected with
exact integer arithmetic (the same floor() results as the RTL's digit-recurrence
sqrt and restoring division), then a per-element exact product, round to
nearest even and symmetric saturation to +-(2^(OUT_W-1) - 1).

Only fixed point is supported: the hardware datapath is integer-only, so a
non-fixed-point (or missing) quantizer raises `TypeError` -- at construction,
and again at every forward (Brevitas may rebuild quantizers on
`load_state_dict`, pitfall #12).

ONNX: input quantizer node -> one `Quantify::RMSNorm(x, gamma)` node -> output
quantizer node. Gamma enters through its own `Quantify::FixedPointQuant`. The
node carries the hardware generics as attributes plus a self-contained
FunctionProto (utils/onnx_self_contained.py) running the same integer
algorithm, so the graph reproduces the hardware output exactly.

See pitfall #28 in `docs/llm/pitfalls/brevitas_pitfalls.md`.
"""

import math
from dataclasses import dataclass
from typing import Optional, Tuple, Union

import brevitas.nn as qnn
import torch
import torch.nn as nn
from torch.autograd import Function

from quantizers.base_quantizer import BaseQuantizer, ClippedSTEFn, SingleDirectionClippedSTEFn
from quantizers.fixedpoint_per_tensor import (
    FixedPointPerTensorActivationQuant,
    FixedPointPerTensorQuantizer,
    RoundingMode,
    find_optimal_lsb,
)

_M32 = (1 << 32) - 1
_M17 = (1 << 17) - 1
_RSQRT_MANTISSA_BITS = 34
_MAX_ACCUMULATOR_BITS = 62
_MAX_OUTPUT_BITS = 31


# ---------------------------------------------------------------------------
# Hardware format
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class RMSNormFixedPointFormat:
    """The hardware generics, plus the constants the RTL derives from them at
    elaboration. All widths are signed two's complement; value = int / 2^frac."""

    n_elem: int
    x_bits: int
    x_frac: int
    gamma_bits: int
    gamma_frac: int
    out_bits: int
    out_frac: int
    eps: float = 1e-6
    gamma_plus_one: bool = False

    @property
    def index_bits(self) -> int:
        return max(0, (self.n_elem - 1).bit_length())

    @property
    def accumulator_bits(self) -> int:
        return 2 * self.x_bits - 1 + self.index_bits

    @property
    def eext(self) -> int:
        """Extra fractional bit pairs given to the sum of squares before the sqrt."""
        return max(0, min(8, (63 - self.accumulator_bits) // 2))

    @property
    def neps(self) -> int:
        """N * eps in the integer units of the extended sum of squares."""
        scale = 2.0 ** (2 * self.x_frac + 2 * self.eext)
        return math.floor(float(self.n_elem) * self.eps * scale + 0.5)

    @property
    def cf(self) -> int:
        root = math.sqrt(self.n_elem)
        return next(c for c in range(64) if root * 2.0 ** (c + 1) >= 2.0 ** 32)

    @property
    def c_sqn(self) -> int:
        """floor(sqrt(N) * 2^cf), a 32-bit constant."""
        return math.floor(math.sqrt(self.n_elem) * 2.0 ** self.cf)

    @property
    def max_magnitude(self) -> int:
        return (1 << (self.out_bits - 1)) - 1

    def validate(self) -> "RMSNormFixedPointFormat":
        if self.n_elem < 2:
            raise ValueError(f"RMSNorm needs at least 2 elements, got n_elem={self.n_elem}")
        if self.accumulator_bits > _MAX_ACCUMULATOR_BITS:
            raise ValueError(
                f"RMSNorm sum of squares needs {self.accumulator_bits} bits "
                f"(2*x_bits - 1 + clog2(n_elem)); the hardware allows at most "
                f"{_MAX_ACCUMULATOR_BITS}. Lower the input bit-width.")
        if self.out_bits > _MAX_OUTPUT_BITS:
            raise ValueError(f"RMSNorm output bit-width {self.out_bits} > {_MAX_OUTPUT_BITS}")
        if self.gamma_frac >= self.gamma_bits:
            raise ValueError(
                f"RMSNorm gamma has {self.gamma_frac} fractional bits but only "
                f"{self.gamma_bits} bits in total; the hardware needs gamma_frac < gamma_bits.")
        if self.gamma_plus_one and self.gamma_frac < 0:
            raise ValueError("gamma_plus_one needs gamma_frac >= 0 (1.0 must be on gamma's grid)")
        return self


# ---------------------------------------------------------------------------
# Bit-exact integer model (torch port of rmsnorm_tf_fast.py)
# ---------------------------------------------------------------------------

def _bit_length(v: torch.Tensor) -> torch.Tensor:
    """Number of significant bits of non-negative int64 values (0 for 0)."""
    n = torch.zeros_like(v)
    for s in (32, 16, 8, 4, 2, 1):
        t = v >> s
        m = t > 0
        n = n + torch.where(m, s, 0)
        v = torch.where(m, t, v)
    return n + (v > 0).to(torch.int64)


def _square_limbs(q: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """q^2 for 0 <= q < 2^33 as (hi, lo), q^2 = hi * 2^32 + lo, lo < 2^32."""
    a, b = q >> 16, q & 0xFFFF
    mid = 2 * a * b
    lo = b * b + ((mid & 0xFFFF) << 16)
    hi = a * a + (mid >> 16) + (lo >> 32)
    return hi, lo & _M32


def _rsqrt_unit(s: torch.Tensor, fmt: RMSNormFixedPointFormat) -> Tuple[torch.Tensor, torch.Tensor]:
    """1/sqrt(s/N + eps') ~= rm * 2^rexp for the exact sum of squares `s`,
    identical to the RTL rsqrt_unit."""
    e = fmt.eext
    # D = s * 4^E + NEPS as 32-bit limbs
    lo = (s & _M32) << (2 * e)
    hi = ((s >> 32) << (2 * e)) + (lo >> 32)
    lo = (lo & _M32) + (fmt.neps & _M32)
    hi = hi + (fmt.neps >> 32) + (lo >> 32)
    lo = lo & _M32
    zero = (hi == 0) & (lo == 0)

    # normalise D to [2^62, 2^64): shift left by 2j
    msb = torch.where(hi > 0, _bit_length(hi) + 31, _bit_length(lo) - 1)
    j = torch.where(zero, 0, (63 - msb) // 2)
    shift = 2 * j
    big = shift >= 32
    small_shift = torch.where(big, 0, shift)
    big_shift = torch.where(big, shift - 32, 0)
    hi_n = torch.where(big, (lo << big_shift) & _M32,
                       ((hi << small_shift) + (lo >> (32 - small_shift))) & _M32)
    lo_n = torch.where(big, 0, (lo << small_shift) & _M32)

    # Q = floor(sqrt(Dn)): float64 first guess (off by <= 1), exact correction
    f = hi_n.to(torch.float64) * 4294967296.0 + lo_n.to(torch.float64)
    q = torch.clamp(torch.floor(torch.sqrt(f)).to(torch.int64), max=_M32)
    q = torch.where(zero, 1 << 31, q)
    qh, ql = _square_limbs(q)
    r = (hi_n - qh) * 4294967296 + (lo_n - ql)
    for _ in range(2):
        neg = r < 0
        r = torch.where(neg, r + 2 * q - 1, r)
        q = torch.where(neg, q - 1, q)
        up = r >= 2 * q + 1
        r = torch.where(up, r - (2 * q + 1), r)
        q = torch.where(up, q + 1, q)

    # rm = floor(C * 2^32 / Q): float64 first guess, exact remainder correction
    c = fmt.c_sqn
    m = torch.floor(float(c) * 4294967296.0 / q.to(torch.float64)).to(torch.int64)
    u, v = m >> 32, m & _M32
    q_hi16, q_lo16 = q >> 16, q & 0xFFFF
    t = v * q_hi16
    low = ((t & 0xFFFF) << 16) + v * q_lo16
    high = u * q + (t >> 16) + (low >> 32)
    r = (c - high) * 4294967296 - (low & _M32)
    for _ in range(2):
        neg = r < 0
        r = torch.where(neg, r + q, r)
        m = torch.where(neg, m - 1, m)
        up = r >= q
        r = torch.where(up, r - q, r)
        m = torch.where(up, m + 1, m)

    rm = torch.where(zero, 0, m & ((1 << _RSQRT_MANTISSA_BITS) - 1))
    rexp = torch.where(zero, 0, j + e - 32 - fmt.cf)
    return rm, rexp


def _scale_round(high: torch.Tensor, low: torch.Tensor, neg: torch.Tensor,
                 shift: torch.Tensor, max_magnitude: int) -> Tuple[torch.Tensor, torch.Tensor]:
    """y = sat(RNE(+-P * 2^shift)) for P = high * 2^17 + low (low < 2^17)."""
    k = -shift
    # k <= 0: left shift by -k, saturating
    s = torch.clamp(-k, 0, 40)
    p_capped = torch.clamp(high, max=1 << 14) * (1 << 17) + low
    limit = max_magnitude >> s
    sat_left = p_capped > limit
    mag_left = torch.where(sat_left, max_magnitude, torch.minimum(p_capped, limit) << s)
    # k >= 17: drop all of `low` and k-17 bits of `high`
    a = torch.clamp(k - 17, 0, 62)
    q_a = high >> a
    rest = high & ((1 << a) - 1)
    half_a = 1 << torch.clamp(a - 1, min=0)
    gt_a = torch.where(a == 0, low > (1 << 16), (rest > half_a) | ((rest == half_a) & (low > 0)))
    eq_a = torch.where(a == 0, low == (1 << 16), (rest == half_a) & (low == 0))
    # 0 < k < 17: drop k bits of `low`
    kb = torch.clamp(k, 1, 16)
    q_b = (torch.clamp(high, max=1 << 31) << (17 - kb)) + (low >> kb)
    rest_b = low & ((1 << kb) - 1)
    half_b = 1 << (kb - 1)
    use_a = k >= 17
    q = torch.where(use_a, q_a, q_b)
    gt = torch.where(use_a, gt_a, rest_b > half_b)
    eq = torch.where(use_a, eq_a, rest_b == half_b)
    q = q + (gt | (eq & ((q & 1) == 1))).to(torch.int64)
    left = k <= 0
    mag = torch.where(left, mag_left, torch.clamp(q, max=max_magnitude))
    sat = torch.where(left, sat_left, q > max_magnitude)
    return torch.where(neg, -mag, mag), sat


def rmsnorm_fixed_point_integers(x_int: torch.Tensor, g_int: torch.Tensor,
                                 fmt: RMSNormFixedPointFormat) -> Tuple[torch.Tensor, torch.Tensor]:
    """Bit-exact hardware RMSNorm on integer codes.

    x_int [..., N] (x_bits-bit codes), g_int [N] (gamma_bits-bit codes)
    -> (y_int [..., N] int64 out_bits-bit codes, saturated [..., N] bool).
    """
    fmt.validate()
    x = x_int.to(torch.int64)
    g = g_int.to(torch.int64)
    if x.shape[-1] != fmt.n_elem:
        raise ValueError(f"RMSNorm expects last dim {fmt.n_elem}, got {tuple(x.shape)}")
    rm, rexp = _rsqrt_unit((x * x).sum(dim=-1, keepdim=True), fmt)
    shift = rexp - fmt.gamma_frac + fmt.out_frac

    g_eff = g + ((1 << fmt.gamma_frac) if fmt.gamma_plus_one else 0)
    t = x.abs() * g_eff.abs()
    a, b = t * (rm >> 17), t * (rm & _M17)
    high, low = a + (b >> 17), b & _M17
    neg = (x < 0) ^ (g_eff < 0)
    return _scale_round(high, low, neg, shift, fmt.max_magnitude)


def _to_integers(v: torch.Tensor, frac: int) -> torch.Tensor:
    """On-grid float values -> their integer codes (exact)."""
    return torch.round(v.to(torch.float64) * (2.0 ** frac)).to(torch.int64)


def rmsnorm_fixed_point(x: torch.Tensor, gamma: torch.Tensor,
                        fmt: RMSNormFixedPointFormat) -> Tuple[torch.Tensor, torch.Tensor]:
    """Bit-exact hardware RMSNorm on float values that already lie on the
    input / gamma grids. Returns (y in x's dtype, saturated mask)."""
    y_int, sat = rmsnorm_fixed_point_integers(
        _to_integers(x, fmt.x_frac), _to_integers(gamma, fmt.gamma_frac), fmt)
    y = (y_int.to(torch.float64) * (2.0 ** -fmt.out_frac)).to(x.dtype)
    return y, sat


def rmsnorm_float(x: torch.Tensor, gamma: torch.Tensor, eps: float, gamma_plus_one: bool) -> torch.Tensor:
    """The ideal RMSNorm the integer model approximates (gradient path)."""
    g = gamma + 1.0 if gamma_plus_one else gamma
    return x * torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + eps) * g


# ---------------------------------------------------------------------------
# ONNX shim
# ---------------------------------------------------------------------------

_FORMAT_FIELDS = ("n_elem", "x_bits", "x_frac", "gamma_bits", "gamma_frac",
                  "out_bits", "out_frac", "eps", "gamma_plus_one")


class RMSNormFn(Function):
    """Export shim: emits a single `Quantify::RMSNorm(x, gamma)` node whose
    attributes are the hardware generics (and the derived constants the
    embedded function body needs). Only used while exporting. The format
    travels as plain scalars (`RMSNormFn.apply(x, gamma, *as_args(fmt))`): the
    TorchScript tracer cannot carry an arbitrary Python object."""

    @staticmethod
    def as_args(fmt: RMSNormFixedPointFormat) -> tuple:
        return tuple(getattr(fmt, f) for f in _FORMAT_FIELDS)

    @staticmethod
    def symbolic(g, x, gamma, *args):
        fmt = RMSNormFixedPointFormat(*args)
        return g.op(
            "Quantify::RMSNorm", x, gamma,
            n_elem_i=fmt.n_elem,
            x_bits_i=fmt.x_bits,
            x_frac_i=fmt.x_frac,
            gamma_bits_i=fmt.gamma_bits,
            gamma_frac_i=fmt.gamma_frac,
            gamma_plus_one_i=int(fmt.gamma_plus_one),
            out_bits_i=fmt.out_bits,
            out_frac_i=fmt.out_frac,
            eps_f=float(fmt.eps),
            eext_i=fmt.eext,
            neps_i=fmt.neps,
            cf_i=fmt.cf,
            c_sqn_i=fmt.c_sqn,
            max_magnitude_i=fmt.max_magnitude,
        ).setType(x.type())

    @staticmethod
    def forward(ctx, x, gamma, *args):
        # The node is fully defined by symbolic(); the exporter must not trace
        # the int64 shift/mask arithmetic in here (its TorchScript peephole
        # pass crashes on it), so tracing is paused while the value is computed.
        # The traced body is then just `zeros_like(x) + <constant>`.
        state = torch._C._get_tracing_state()
        torch._C._set_tracing_state(None)
        try:
            y = rmsnorm_fixed_point(x.detach(), gamma.detach(), RMSNormFixedPointFormat(*args))[0]
        finally:
            torch._C._set_tracing_state(state)
        return torch.zeros_like(x) + y


# ---------------------------------------------------------------------------
# Quantizers
# ---------------------------------------------------------------------------

class RMSNormGammaQuantizer(FixedPointPerTensorQuantizer):
    """Default gamma quantizer: signed fixed point, COVERAGE-FIRST like an
    activation (the finest grid that represents max|gamma| without clipping),
    not the weight rule (which may clip up to 15%). A clipped gamma scales its
    channel wrongly on every forward pass. The grid is never finer than
    2^-(bit_width-1), as the hardware requires gamma_frac < gamma_bits.

    A constant gamma counts as calibrated (`constant_ok`): a fresh RMSNorm
    holds all ones. An all-zero gamma (fresh `gamma_plus_one` RMSNorm) is
    calibrated as if max|gamma| were 1, so it can still train away from 0.
    """

    def __init__(self, bit_width: int = 16, **kwargs):
        kwargs.setdefault("rounding_mode", RoundingMode.ROUND)
        kwargs.setdefault("quantizer_role", "weight")
        super().__init__(bit_width=bit_width, signed=True, constant_ok=True,
                         force_signed=True, **kwargs)

    def _calibrate(self, x: torch.Tensor):
        ref = x.detach()
        if not bool((ref != 0).any()):
            ref = torch.ones_like(ref)
        lsb, num_unique, search_records = find_optimal_lsb(
            ref, self.bit_width, True, self.rounding_mode, self.narrow_range,
            prefer_high_lsb=True, min_lsb=-(self.bit_width - 1))
        self.signed = True
        return {"lsb": lsb, "signed": True, "num_unique": num_unique,
                "search_records": search_records}


def _fixed_point_quantizer(owner: nn.Module, attr: str, module: Optional[nn.Module] = None
                           ) -> FixedPointPerTensorQuantizer:
    """The FixedPointPerTensorQuantizer behind `owner.<attr>` (or behind
    `module` if given), or TypeError."""
    if module is None:
        module = getattr(owner, attr, None)
    found = None
    if module is not None:
        for m in module.modules():
            if isinstance(m, BaseQuantizer):
                found = m
                break
    if isinstance(found, FixedPointPerTensorQuantizer):
        return found
    what = "no quantizer" if found is None else f"a {type(found).__name__}"
    raise TypeError(
        f"QuantRMSNorm.{attr} must be a fixed-point quantizer "
        f"(FixedPointPerTensorQuantizer, e.g. FixedPointPerTensorActivationQuant), but it has "
        f"{what}. The RMSNorm hardware is an integer datapath: its input, gamma and output "
        f"formats must all be fixed point.")


# ---------------------------------------------------------------------------
# Layer
# ---------------------------------------------------------------------------

class QuantRMSNorm(nn.Module):
    """RMSNorm over the last dimension, with fixed-point input, gamma and
    output quantizers, bit-exact with the FPGA RMSNorm once quantized.

    Forward:
      * all three quantizers calibrated and fully quantizing: the value is the
        bit-exact hardware output (`rmsnorm_fixed_point`) for the quantized x
        and gamma; the gradient is that of the float RMSNorm (straight-through),
        zeroed where the hardware saturated (per the output quantizer's
        `clipped_ste` mode);
      * otherwise (quantization disabled, gated, annealing, or the output
        quantizer not calibrated yet): the float RMSNorm of the (possibly
        quantized) x and gamma, through the output quantizer. This is also how
        the output quantizer calibrates: on the float RMSNorm output.

    Signedness: input and output quantizers are forced signed (`force_signed`)
    and the output uses `narrow_range` -- the hardware is signed two's
    complement throughout and saturates symmetrically.

    No double quantization: if `x` already comes out of a fixed-point
    quantizer (a QuantIdentity, an activation's output quantizer, ... -- also
    through reshapes/slices), pass `input_quant=None, input_from=<that
    module>`. The norm then has no input quantizer of its own and reads the
    input format from the upstream one (which it forces signed). A quantizer
    directly after another quantizer only adds a second rounding; the
    canonical ONNX checks reject it (`[double-quant]`).

    Parameters
    ----------
    normalized_shape : size N of the last dimension.
    eps : added to mean(x^2), in real units of x^2.
    gamma_plus_one : hardware GAMMA_PLUS_ONE: scale by (1 + gamma), gamma
        initialised to 0 (Qwen3-Next / Gemma style).
    input_quant, output_quant : Brevitas activation injectors; must build a
        FixedPointPerTensorQuantizer. `input_quant=None` requires `input_from`.
    input_from : the module whose fixed-point quantizer already produced `x`
        upstream (e.g. a `qnn.QuantIdentity`, or an activation's
        `output_quant`); used instead of an own input quantizer. Kept as a
        plain reference (not a submodule) and looked up at every call.
    weight_quant : gamma quantizer: a BaseQuantizer subclass (built as
        `weight_quant(bit_width=weight_bit_width)`) or instance; must be a
        FixedPointPerTensorQuantizer. Default `RMSNormGammaQuantizer`.
    bit_width : output bit-width (OUT_W, <= 31).
    input_bit_width : input bit-width (X_W); defaults to `bit_width`.
    weight_bit_width : gamma bit-width (G_W).
    """

    def __init__(
        self,
        normalized_shape: Union[int, Tuple[int]],
        eps: float = 1e-6,
        gamma_plus_one: bool = False,
        input_quant=FixedPointPerTensorActivationQuant,
        output_quant=FixedPointPerTensorActivationQuant,
        weight_quant=RMSNormGammaQuantizer,
        bit_width: int = 16,
        input_bit_width: Optional[int] = None,
        weight_bit_width: int = 16,
        input_from: Optional[nn.Module] = None,
    ):
        super().__init__()
        if isinstance(normalized_shape, (tuple, list, torch.Size)):
            if len(normalized_shape) != 1:
                raise ValueError("QuantRMSNorm normalizes over the last dimension only")
            normalized_shape = normalized_shape[0]
        self.normalized_shape = int(normalized_shape)
        self.eps = float(eps)
        self.gamma_plus_one = bool(gamma_plus_one)
        init = torch.zeros if self.gamma_plus_one else torch.ones
        self.weight = nn.Parameter(init(self.normalized_shape))

        # Plain attribute, not a submodule: the upstream quantizer belongs to
        # (and is saved by) the module that applies it.
        self.__dict__["input_from"] = input_from
        if input_from is not None:
            if input_quant is not None:
                raise ValueError("QuantRMSNorm: pass input_quant=None together with input_from "
                                 "(x is already quantized upstream -- no second input quantizer)")
            self.input_quant = None
            _fixed_point_quantizer(self, "input_from", input_from).force_signed = True
        else:
            ibw = bit_width if input_bit_width is None else input_bit_width
            self.input_quant = (None if input_quant is None else qnn.QuantIdentity(
                act_quant=input_quant, bit_width=ibw, signed=True, force_signed=True,
                return_quant_tensor=False))
        self.output_quant = qnn.QuantIdentity(
            act_quant=output_quant, bit_width=bit_width, signed=True, force_signed=True,
            narrow_range=True, return_quant_tensor=False)
        if isinstance(weight_quant, type):
            weight_quant = weight_quant(bit_width=weight_bit_width)
        self.weight_quant = weight_quant

        # Fail early: missing / non-fixed-point quantizers, impossible widths.
        quants = self._quantizers()
        RMSNormFixedPointFormat(
            n_elem=self.normalized_shape, x_bits=quants[0].bit_width, x_frac=0,
            gamma_bits=quants[1].bit_width, gamma_frac=0,
            out_bits=quants[2].bit_width, out_frac=0).validate()

    def extra_repr(self) -> str:
        return (f"{self.normalized_shape}, eps={self.eps}, "
                f"gamma_plus_one={self.gamma_plus_one}")

    def _quantizers(self) -> Tuple[FixedPointPerTensorQuantizer, ...]:
        """(input, gamma, output) quantizers, looked up at every call."""
        q_in = (_fixed_point_quantizer(self, "input_from", self.input_from)
                if self.input_from is not None else _fixed_point_quantizer(self, "input_quant"))
        return (q_in,
                _fixed_point_quantizer(self, "weight_quant"),
                _fixed_point_quantizer(self, "output_quant"))

    def fixed_point_format(self) -> RMSNormFixedPointFormat:
        """The hardware generics from the calibrated quantizers."""
        q_in, q_gamma, q_out = self._quantizers()
        for name, q in (("input", q_in), ("gamma", q_gamma), ("output", q_out)):
            if not q.search_done_value:
                raise RuntimeError(f"QuantRMSNorm {name} quantizer is not calibrated yet")
            if not q._signed_value:
                raise RuntimeError(f"QuantRMSNorm {name} quantizer calibrated unsigned; "
                                   f"the hardware is signed (force_signed lost?)")
        return RMSNormFixedPointFormat(
            n_elem=self.normalized_shape,
            x_bits=q_in.bit_width, x_frac=-q_in._lsb_value,
            gamma_bits=q_gamma.bit_width, gamma_frac=-q_gamma._lsb_value,
            out_bits=q_out.bit_width, out_frac=-q_out._lsb_value,
            eps=self.eps, gamma_plus_one=self.gamma_plus_one,
        ).validate()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        q_in, q_gamma, q_out = self._quantizers()
        xq = x if self.input_from is not None else self.input_quant(x)
        gq = self.weight_quant(self.weight)[0]

        ready = (q_in.last_forward_fully_quantized
                 and q_gamma.last_forward_fully_quantized
                 and q_out.search_done_value
                 and q_out.annealing_alpha_value >= 1.0
                 and not q_out.quantizer_manager.quantization_globally_disabled)

        if torch.onnx.is_in_onnx_export():
            if not ready:
                raise RuntimeError(
                    "QuantRMSNorm can only be exported with calibrated, fully quantizing "
                    "fixed-point input / gamma / output quantizers (the ONNX node carries "
                    "their formats). Calibrate (run QAT or a calibration forward) first.")
            fmt = self.fixed_point_format()
            return self.output_quant(RMSNormFn.apply(xq, gq, *RMSNormFn.as_args(fmt)))

        y_float = rmsnorm_float(xq, gq, self.eps, self.gamma_plus_one)
        if not ready:
            return self.output_quant(y_float)

        with torch.no_grad():
            y_hw, sat = rmsnorm_fixed_point(xq.detach(), gq.detach(), self.fixed_point_format())
        y = y_float + (y_hw - y_float).detach()
        if q_out.ste_mode == "clip":
            y = ClippedSTEFn.apply(y, (~sat).to(y.dtype))
        elif q_out.ste_mode == "single_direction_clip":
            side = torch.where(sat, torch.sign(y_hw), torch.zeros_like(y_hw))
            y = SingleDirectionClippedSTEFn.apply(y, side)
        # On-grid already: the output quantizer is the identity on y here.
        return self.output_quant(y)
