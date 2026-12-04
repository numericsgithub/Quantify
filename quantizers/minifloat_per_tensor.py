"""
Mini floating-point ("OCP-style") per-tensor quantizer: E exponent bits, M
mantissa bits, optional sign bit, subnormals, NO inf/NaN codes (every code is
finite; out-of-range values saturate). Covers the MX element formats
(FP8 E4M3 / E5M2, FP6 E3M2 / E2M3, FP4 E2M1) and unsigned scale formats
(e.g. E4M3 without sign, E8M0 = 8 exponent bits, 0 mantissa bits).

    normal:     (-1)^s * (1 + m / 2^M) * 2^(e - bias),   e = 1 .. 2^E - 1
    subnormal:  (-1)^s * (m / 2^M)     * 2^(1 - bias),   e = 0
    max_value = (2 - 2^-M) * 2^(2^E - 1 - bias)

(OCP's E4M3 reserves one code for NaN, max 448; here all codes are finite,
max 480.) `bias` defaults to 2^(E-1) - 1. With `scale_to_data=True` the
quantizer additionally calibrates a power-of-two per-tensor shift of the
exponent range (coverage-first) -- for use as a standalone per-tensor format;
as an element format inside a block-scaled quantizer keep it off (the block
scale does that job).

`quantize_minifloat(x, ...)` is the pure value function (round to nearest
even, float64 internally). Exports one `Quantify::MiniFloatQuant` node with a
self-contained function.
"""

import math
from typing import Any, Optional, Tuple, Union

import torch
from torch.autograd import Function

from quantizers.base_injector import BaseActivationQuant, BaseWeightQuant
from quantizers.base_quantizer import BaseQuantizer


def minifloat_info(exponent_bits: int, mantissa_bits: int, bias: Optional[int] = None) -> dict:
    if exponent_bits < 1 or mantissa_bits < 0:
        raise ValueError("exponent_bits >= 1 and mantissa_bits >= 0 required")
    bias = (1 << (exponent_bits - 1)) - 1 if bias is None else int(bias)
    emin = 1 - bias                                   # exponent of the smallest normal
    emax = (1 << exponent_bits) - 1 - bias
    return {"bias": bias, "emin": emin, "emax": emax,
            "max_value": (2.0 - 2.0 ** -mantissa_bits) * 2.0 ** emax,
            "min_subnormal": 2.0 ** (emin - mantissa_bits)}


def quantize_minifloat(x: torch.Tensor, exponent_bits: int, mantissa_bits: int, bias: int,
                       signed: bool = True, shift: int = 0) -> torch.Tensor:
    """Round to nearest even onto the format's grid times 2^shift; saturate."""
    info = minifloat_info(exponent_bits, mantissa_bits, bias)
    xd = x.detach().to(torch.float64)
    a = xd.abs() * 2.0 ** -shift
    _, e = torch.frexp(a)                           # a = f * 2^e, f in [0.5, 1)
    exp = torch.clamp(e - 1, min=info["emin"])      # floor(log2 a), at least emin (subnormals)
    ulp = torch.ldexp(torch.ones_like(a), exp - mantissa_bits)
    mag = torch.clamp(torch.round(a / ulp) * ulp, max=info["max_value"]) * 2.0 ** shift
    y = torch.where(xd < 0, -mag, mag) if signed else torch.where(xd < 0, torch.zeros_like(mag), mag)
    return y.to(x.dtype)


class _STE(Function):
    @staticmethod
    def forward(ctx, x, *args):
        return quantize_minifloat(x, *args)

    @staticmethod
    def backward(ctx, g):
        return (g,) + (None,) * 5


class MiniFloatQuantFn(Function):
    """Export shim: one `Quantify::MiniFloatQuant` node."""

    @staticmethod
    def symbolic(g, x, exponent_bits, mantissa_bits, bias, signed, shift):
        info = minifloat_info(int(exponent_bits), int(mantissa_bits), int(bias))
        return g.op("Quantify::MiniFloatQuant", x,
                    exponent_bits_i=int(exponent_bits), mantissa_bits_i=int(mantissa_bits),
                    bias_i=int(bias), signed_i=int(signed), shift_i=int(shift), emin_i=info["emin"], emax_i=info["emax"],
                    max_value_f=float(info["max_value"] * 2.0 ** int(shift)),
                    total_bits_i=int(exponent_bits) + int(mantissa_bits) + int(bool(signed))).setType(x.type())

    @staticmethod
    def forward(ctx, x, exponent_bits, mantissa_bits, bias, signed, shift):
        return quantize_minifloat(x, exponent_bits, mantissa_bits, bias, signed, shift)


class MiniFloatPerTensorQuantizer(BaseQuantizer):
    """Mini-float quantizer (see module docstring).

    exponent_bits, mantissa_bits : E, M.
    signed : sign bit (False: magnitudes, negative inputs -> 0).
    bias : exponent bias (default 2^(E-1)-1).
    scale_to_data : calibrate a power-of-two shift so max|x| is covered.
    """

    def __init__(self, exponent_bits: int = 4, mantissa_bits: int = 3, signed: bool = True,
                 bias: Optional[int] = None, scale_to_data: bool = False, quantizer_role: str = "unknown",
                 clipped_ste: Union[bool, str] = "clip"):
        super().__init__(bit_width=exponent_bits + mantissa_bits + int(bool(signed)), clipped_ste=clipped_ste)
        self.exponent_bits, self.mantissa_bits, self.signed = int(exponent_bits), int(mantissa_bits), bool(signed)
        self.bias = minifloat_info(exponent_bits, mantissa_bits, bias)["bias"]
        self.scale_to_data = bool(scale_to_data)
        self.quantizer_role = quantizer_role
        self.register_buffer("search_result_shift", torch.tensor(0, dtype=torch.long))
        self._shift_cached, self._shift_version = 0, -1
        if not self.scale_to_data:
            self.set_search_done(True)

    @property
    def shift(self) -> int:
        return self._cached_scalar(self.search_result_shift, "_shift_cached", "_shift_version", int)

    def max_value(self) -> float:
        return minifloat_info(self.exponent_bits, self.mantissa_bits, self.bias)["max_value"] * 2.0 ** self.shift

    def _args(self, shift: int):
        return (self.exponent_bits, self.mantissa_bits, self.bias, self.signed, int(shift))

    def _calibrate(self, x: torch.Tensor) -> Any:
        if not self.scale_to_data:
            return {"shift": 0}
        amax = float(x.detach().abs().max())
        base = minifloat_info(self.exponent_bits, self.mantissa_bits, self.bias)["max_value"]
        return {"shift": 0 if amax == 0 else math.ceil(math.log2(amax / base) - 1e-12)}

    def _save_calibration(self, params: Any) -> None:
        self.search_result_shift.fill_(int(params["shift"]))
        self._shift_cached, self._shift_version = int(params["shift"]), self.search_result_shift._version
        self.set_search_done(True)

    def _load_calibration(self) -> Any:
        return {"shift": self.shift}

    def _quantize(self, x: torch.Tensor, params: Any) -> torch.Tensor:
        args = self._args(params["shift"])
        if torch.onnx.is_in_onnx_export():
            return MiniFloatQuantFn.apply(x, *args)
        return _STE.apply(x, *args)

    def _get_metadata(self, params: Any, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        return (torch.tensor(1.0, dtype=x.dtype, device=x.device),
                torch.tensor(0.0, dtype=x.dtype, device=x.device),
                torch.tensor(float(self.bit_width), dtype=x.dtype, device=x.device))

    def _in_range_mask(self, x: torch.Tensor, params: Any) -> torch.Tensor:
        return x.abs() <= minifloat_info(self.exponent_bits, self.mantissa_bits, self.bias)["max_value"] \
            * 2.0 ** int(params["shift"])

    def _clip_side(self, x: torch.Tensor, params: Any) -> torch.Tensor:
        over = ~self._in_range_mask(x, params)
        return (over & (x > 0)).to(torch.int8) - (over & (x < 0)).to(torch.int8)


class MiniFloatPerTensorActivationQuant(BaseActivationQuant):
    exponent_bits = 4
    mantissa_bits = 3
    signed = True
    scale_to_data = True
    tensor_quant = MiniFloatPerTensorQuantizer


class MiniFloatPerTensorWeightQuant(BaseWeightQuant):
    exponent_bits = 4
    mantissa_bits = 3
    signed = True
    scale_to_data = True
    tensor_quant = MiniFloatPerTensorQuantizer
