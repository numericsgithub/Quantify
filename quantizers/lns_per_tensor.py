"""
Logarithmic number system (LNS) per-tensor quantizer.

A value is stored as a sign and a fixed-point base-2 logarithm:

    value = (-1)^s * 2^e,   e = e_min + c * 2^-F,   c = 0 .. n_codes - 1

with F fractional exponent bits. The code word is `[sign] + exponent code`;
with `zero_code=True` one exponent code is reserved for zero (values whose
magnitude rounds below the smallest code). Bits:

    bit_width = (1 if signed) + exponent bits,  n_codes = 2^(exponent bits) - zero_code

The exponent window is placed from the data (or pinned): its top `e_max` is
the smallest grid exponent that covers max|x| (coverage-first, like the
fixed-point activation calibration), optionally moved down to trade clipping
of rare peaks for resolution (`clip_search`), and `e_min = e_max - (n_codes - 1) * 2^-F`.

Rounding (`rounding`):
  "log"     nearest grid point in the log domain (the natural LNS rounding);
  "linear"  nearest of the two neighbouring grid points in the LINEAR domain
            (lower MSE for the same codes -- the log midpoint is above the
            linear midpoint);
  "ceil"    smallest grid point >= |x| (never clips a block maximum: used for
            block scales, e.g. MX "E8M0" = `signed=False, fraction_bits=0`);
  "floor"   largest grid point <= |x|.

Exactness: log2 is computed as `log(|x|) / ln 2` in float64 (the same
operations the embedded ONNX function uses); for `fraction_bits = 0` the
result is corrected against exact powers of two, so power-of-two scales
(ceil / floor) are exact.

`quantize_lns(x, ...)` is the pure value function. The quantizer exports one
`Quantify::LNSQuant` node (attributes: fraction_bits, e_max_code / e_min_code
as integers in units of 2^-F, zero_code, signed, rounding) with a
self-contained function (utils/onnx_self_contained.py).
"""

import math
from typing import Any, Optional, Tuple, Union

import torch
from torch.autograd import Function

from quantizers.base_injector import BaseActivationQuant, BaseWeightQuant
from quantizers.base_quantizer import BaseQuantizer

ROUNDING_MODES = ("log", "linear", "ceil", "floor")
_LN2 = math.log(2.0)


def lns_codes(bit_width: int, signed: bool, zero_code: bool) -> int:
    """Number of non-zero magnitude codes."""
    e_bits = bit_width - (1 if signed else 0)
    if e_bits < 1:
        raise ValueError(f"LNS needs at least one exponent bit (bit_width={bit_width}, signed={signed})")
    return (1 << e_bits) - (1 if zero_code else 0)


def _log2(a: torch.Tensor) -> torch.Tensor:
    return torch.log(a) / _LN2


def frac_table(fraction_bits: int) -> torch.Tensor:
    """2^(r / 2^F) for r = 0 .. 2^F - 1, computed once in Python (float64).
    The ONNX node carries the same numbers as an attribute, so torch and the
    exported graph produce bit-identical grid values."""
    step = 2 ** fraction_bits
    return torch.tensor([2.0 ** (r / step) for r in range(step)], dtype=torch.float64)


def _grid(k: torch.Tensor, fraction_bits: int) -> torch.Tensor:
    """Exact grid value 2^(k / 2^F) = 2^q * table[r], k = q * 2^F + r (k integral)."""
    step = float(2 ** fraction_bits)
    q = torch.floor(k / step)
    r = (k - q * step).long()
    return frac_table(fraction_bits).to(k.device)[r] * torch.pow(2.0, q)


def quantize_lns(x: torch.Tensor, fraction_bits: int, e_max_code: int, n_codes: int,
                 signed: bool = True, zero_code: bool = True, rounding: str = "log") -> torch.Tensor:
    """Round `x` onto the LNS grid. Exponents are integers in units of
    2^-F: the grid is 2^(k / 2^F) for k in [e_max_code - n_codes + 1, e_max_code].
    Pure value function (no gradient through the rounding)."""
    if rounding not in ROUNDING_MODES:
        raise ValueError(f"rounding must be one of {ROUNDING_MODES}, got {rounding!r}")
    xd = x.detach().to(torch.float64)
    a = xd.abs()
    step = float(2 ** fraction_bits)
    k_min = e_max_code - n_codes + 1
    pos = a > 0
    a_safe = torch.where(pos, a, torch.ones_like(a))
    t = _log2(a_safe) * step                                    # exponent in grid units
    if rounding == "log":
        k = torch.round(t)
    elif rounding == "ceil":
        k = torch.ceil(t)
    elif rounding == "floor":
        k = torch.floor(t)
    else:  # "linear": the nearer of the two neighbours in the linear domain
        lo = torch.floor(t)
        v_lo, v_hi = _grid(lo, fraction_bits), _grid(lo + 1, fraction_bits)
        k = torch.where(a_safe - v_lo <= v_hi - a_safe, lo, lo + 1)
    if fraction_bits == 0 and rounding in ("ceil", "floor"):
        # exact against powers of two (log may be off by an ulp at 2^k)
        k = torch.where(torch.pow(2.0, k - 1) >= a_safe, k - 1, k) if rounding == "ceil" else k
        k = torch.where(torch.pow(2.0, k) < a_safe, k + 1, k) if rounding == "ceil" else k
        k = torch.where(torch.pow(2.0, k) > a_safe, k - 1, k) if rounding == "floor" else k
        k = torch.where(torch.pow(2.0, k + 1) <= a_safe, k + 1, k) if rounding == "floor" else k
    k = torch.clamp(k, max=float(e_max_code))
    mag = _grid(torch.clamp(k, min=float(k_min)), fraction_bits)
    small = k < k_min
    v_min = float(_grid(torch.tensor(float(k_min), dtype=torch.float64), fraction_bits))
    if zero_code:
        # below the smallest code: zero or the smallest code, whichever is nearer
        # (linear domain), except "ceil" which never rounds down to zero
        to_zero = small & (a < v_min / 2) if rounding != "ceil" else torch.zeros_like(small)
        mag = torch.where(to_zero | ~pos, torch.zeros_like(mag), mag)
    else:
        mag = torch.where(pos, mag, torch.full_like(mag, v_min))
    if signed:
        y = torch.where(xd < 0, -mag, mag)
    else:
        y = mag  # unsigned: magnitude only (negative inputs are not representable)
    return y.to(x.dtype)


class _STE(Function):
    @staticmethod
    def forward(ctx, x, *args):
        return quantize_lns(x, *args)

    @staticmethod
    def backward(ctx, g):
        return (g,) + (None,) * 6


class LNSQuantFn(Function):
    """Export shim: one `Quantify::LNSQuant` node."""

    @staticmethod
    def symbolic(g, x, fraction_bits, e_max_code, n_codes, signed, zero_code, rounding):
        e_min_code = e_max_code - n_codes + 1
        step = 2.0 ** int(fraction_bits)
        return g.op(
            "Quantify::LNSQuant", x,
            fraction_bits_i=int(fraction_bits), e_max_code_i=int(e_max_code), e_min_code_i=int(e_min_code),
            n_codes_i=int(n_codes), signed_i=int(signed), zero_code_i=int(zero_code),
            rounding_code_i=ROUNDING_MODES.index(rounding), rounding_s=str(rounding),
            frac_table_t=frac_table(int(fraction_bits)),
            max_value_f=float(2.0 ** (e_max_code / step)), min_value_f=float(2.0 ** (e_min_code / step)),
        ).setType(x.type())

    @staticmethod
    def forward(ctx, x, fraction_bits, e_max_code, n_codes, signed, zero_code, rounding):
        return quantize_lns(x, fraction_bits, e_max_code, n_codes, signed, zero_code, rounding)


class LNSPerTensorQuantizer(BaseQuantizer):
    """LNS quantizer (see module docstring).

    Parameters
    ----------
    bit_width : total bits (sign bit included when `signed`).
    fraction_bits : F, fractional bits of the log2 exponent.
    signed : store a sign bit (False: magnitudes only, e.g. block scales).
    zero_code : reserve one exponent code for an exact zero.
    rounding : "log" | "linear" | "ceil" | "floor".
    max_exponent : pin e_max (in log2 units, snapped to the 2^-F grid) instead
        of calibrating it; e.g. 0 for values normalised to |x| <= 1.
    clip_search : on calibration, also try moving e_max down by up to this
        many octaves and keep the lowest-MSE window (0 = coverage-first).
    integer_offset : place the window top on a whole octave (e_max an
        integer): the per-tensor offset is then a power-of-two pre-scaling, a
        plain shift in hardware (Christ et al. 2022 scale every tensor by a
        power of two into |x| < 1 and store the negated log).
    """

    def __init__(self, bit_width: int = 8, fraction_bits: int = 3, signed: bool = True,
                 zero_code: bool = True, rounding: str = "log", max_exponent: Optional[float] = None,
                 clip_search: float = 0.0, integer_offset: bool = True, quantizer_role: str = "unknown",
                 clipped_ste: Union[bool, str] = "clip"):
        if rounding not in ROUNDING_MODES:
            raise ValueError(f"rounding must be one of {ROUNDING_MODES}, got {rounding!r}")
        super().__init__(bit_width=bit_width, clipped_ste=clipped_ste)
        self.fraction_bits = int(fraction_bits)
        self.signed = bool(signed)
        self.zero_code = bool(zero_code)
        self.rounding = rounding
        self.clip_search = float(clip_search)
        self.integer_offset = bool(integer_offset)
        self.quantizer_role = quantizer_role
        self.n_codes = lns_codes(bit_width, self.signed, self.zero_code)
        self.register_buffer("search_result_e_max_code", torch.tensor(0, dtype=torch.long))
        self._e_max_cached, self._e_max_version = 0, -1
        if max_exponent is not None:
            self.set_max_exponent(max_exponent)

    def set_max_exponent(self, max_exponent: float) -> None:
        """Pin the top of the exponent window (log2 units, rounded up to the grid)."""
        step = 2 ** self.fraction_bits
        code = math.ceil(max_exponent * step - 1e-9)
        if self.integer_offset:
            code = math.ceil(code / step) * step
        self.search_result_e_max_code.fill_(code)
        self._e_max_cached, self._e_max_version = code, self.search_result_e_max_code._version
        self.set_search_done(True)

    @property
    def e_max_code(self) -> int:
        return self._cached_scalar(self.search_result_e_max_code, "_e_max_cached", "_e_max_version", int)

    def max_value(self) -> float:
        return 2.0 ** (self.e_max_code / 2 ** self.fraction_bits)

    def min_value(self) -> float:
        return 2.0 ** ((self.e_max_code - self.n_codes + 1) / 2 ** self.fraction_bits)

    def _args(self, e_max_code: int):
        return (self.fraction_bits, int(e_max_code), self.n_codes, self.signed, self.zero_code, self.rounding)

    def _calibrate(self, x: torch.Tensor) -> Any:
        a = x.detach().abs()
        amax = float(a.max())
        step = 2 ** self.fraction_bits
        if amax == 0.0:
            return {"e_max_code": 0}
        top = math.ceil(math.log2(amax) * step - 1e-9)
        stride = 1
        if self.integer_offset:  # window top on a whole octave
            top = math.ceil(top / step) * step
            stride = step
        if self.clip_search <= 0:
            return {"e_max_code": top}
        best, best_err = top, None
        for code in range(top, top - int(self.clip_search * step) - 1, -stride):
            err = float((quantize_lns(x.detach(), *self._args(code)) - x.detach()).pow(2).sum())
            if best_err is None or err < best_err:
                best, best_err = code, err
        return {"e_max_code": best}

    def _save_calibration(self, params: Any) -> None:
        self.search_result_e_max_code.fill_(int(params["e_max_code"]))
        self._e_max_cached = int(params["e_max_code"])
        self._e_max_version = self.search_result_e_max_code._version
        self.set_search_done(True)

    def _load_calibration(self) -> Any:
        return {"e_max_code": self.e_max_code}

    def _quantize(self, x: torch.Tensor, params: Any) -> torch.Tensor:
        args = self._args(params["e_max_code"])
        if torch.onnx.is_in_onnx_export():
            return LNSQuantFn.apply(x, *args)
        return _STE.apply(x, *args)

    def _get_metadata(self, params: Any, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        return (torch.tensor(1.0, dtype=x.dtype, device=x.device),
                torch.tensor(0.0, dtype=x.dtype, device=x.device),
                torch.tensor(float(self.bit_width), dtype=x.dtype, device=x.device))

    def _in_range_mask(self, x: torch.Tensor, params: Any) -> torch.Tensor:
        return x.abs() <= 2.0 ** (int(params["e_max_code"]) / 2 ** self.fraction_bits)

    def _clip_side(self, x: torch.Tensor, params: Any) -> torch.Tensor:
        over = ~self._in_range_mask(x, params)
        return (over & (x > 0)).to(torch.int8) - (over & (x < 0)).to(torch.int8)


class LNSPerTensorActivationQuant(BaseActivationQuant):
    """Brevitas injector: LNS activations (override bit_width / fraction_bits in a subclass)."""
    bit_width = 8
    fraction_bits = 3
    signed = True
    zero_code = True
    rounding = "log"
    tensor_quant = LNSPerTensorQuantizer


class LNSPerTensorWeightQuant(BaseWeightQuant):
    """Brevitas injector: LNS weights."""
    bit_width = 8
    fraction_bits = 3
    signed = True
    zero_code = True
    rounding = "log"
    tensor_quant = LNSPerTensorQuantizer
