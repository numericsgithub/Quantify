"""
Block-scaled quantizer: a VALUE quantizer for the elements of each block and a
SCALE quantizer for the per-block scale, both interchangeable.

For blocks of `block_size` consecutive values along the last axis (padded with
zeros if needed):

    s_b   = max|x_b| / value_max            target scale of block b
    q_s_b = scale_quantizer(s_b)            the stored scale (e.g. a power of two)
    q_x   = q_s_b * value_quantizer(x_b / q_s_b)

`value_max` is the largest magnitude of the value format. With a scale format
that rounds UP (power-of-two `ceil`, MX "E8M0") no element of a block exceeds
the value range; with round-to-nearest scales (e.g. FP8 E4M3 like NVFP4) the
value quantizer saturates the few that do.

Scales are computed from the data at every forward: per token for
activations / states (in hardware: a max over the block, then a shift), and
-- since weights do not change after training -- effectively static for
weights. Typical combinations (`make_block_scaled(value, scale, block)`):

    MXINT8   value "fixed:8"        scale "pow2:8"    block 32
    MXFP4    value "minifloat:2:1"  scale "pow2:8"    block 32
    NVFP4    value "minifloat:2:1"  scale "minifloat:4:3:unsigned"  block 16
    block-LNS value "lns:6:2"       scale "pow2:8"

Component specs (`make_component`):
    "fixed:B"                         signed fixed point, B bits, grid [-1, 1)
    "lns:B:F[:unsigned][:ROUNDING]"   LNS (quantizers/lns_per_tensor.py), window top at 1
    "minifloat:E:M[:unsigned]"        mini float (quantizers/minifloat_per_tensor.py)
    "pow2:B"                          power-of-two scale: unsigned LNS, F = 0, rounding ceil,
                                      no zero code (MX E8M0 for B = 8)
or pass any already-configured quantizer instance with a `max_value()` (value
formats) -- they are used through their `_quantize`, i.e. as fixed formats.
A scale quantizer that needs calibration (its window placement) is calibrated
on the first batch of block scales.

Storage cost per element: value bits + scale bits / block_size
(`bits_per_element()`).

ONNX: exported as its decomposition -- Reshape to blocks, ReduceMax(|x|), Div,
the SCALE quantizer's own node, Div, the VALUE quantizer's own node, Mul,
Reshape back -- so the formats of both parts are visible in the graph.
"""

from typing import Any, Optional, Tuple, Union

import torch
import torch.nn.functional as F
from torch.autograd import Function

from quantizers.base_injector import BaseActivationQuant, BaseWeightQuant
from quantizers.base_quantizer import BaseQuantizer
from quantizers.fixedpoint_per_tensor import FixedPointPerTensorQuantizer, RoundingMode
from quantizers.lns_per_tensor import LNSPerTensorQuantizer
from quantizers.minifloat_per_tensor import MiniFloatPerTensorQuantizer


def make_component(spec: Union[str, BaseQuantizer]) -> BaseQuantizer:
    """Build a component quantizer from a spec string (see module docstring)."""
    if isinstance(spec, BaseQuantizer):
        return spec
    parts = spec.split(":")
    kind, args = parts[0], parts[1:]
    flags = {a for a in args if not a.lstrip("-").isdigit()}
    nums = [int(a) for a in args if a.lstrip("-").isdigit()]
    if kind == "fixed":
        (bits,) = nums
        # symmetric range (narrow): +-(2^(B-1)-1) codes, like MXINT8's [-127, 127]
        q = FixedPointPerTensorQuantizer(bit_width=bits, signed=True, rounding_mode=RoundingMode.ROUND_TO_NEAREST_EVEN,
                                         narrow_range=True, force_signed=True)
        q.search_result_lsb.fill_(-(bits - 1))          # grid [-1, 1 - 2^-(B-1)]
        q.search_result_is_signed.fill_(True)
        q.set_search_done(True)
        return q
    if kind == "lns":
        bits, frac = nums
        rounding = next((f for f in flags if f in ("log", "linear", "ceil", "floor")), "log")
        return LNSPerTensorQuantizer(bit_width=bits, fraction_bits=frac, signed="unsigned" not in flags,
                                     zero_code=True, rounding=rounding, max_exponent=0.0)
    if kind == "minifloat":
        e, m = nums
        return MiniFloatPerTensorQuantizer(exponent_bits=e, mantissa_bits=m, signed="unsigned" not in flags)
    if kind == "pow2":
        (bits,) = nums
        return LNSPerTensorQuantizer(bit_width=bits, fraction_bits=0, signed=False, zero_code=False,
                                     rounding="ceil")     # window placed on the first scales
    raise ValueError(f"unknown component spec {spec!r}")


def component_max(q: BaseQuantizer) -> float:
    """Largest representable magnitude of a configured value format."""
    if isinstance(q, FixedPointPerTensorQuantizer):
        bw, lsb = int(q.bit_width), int(q._lsb_value)
        return (2 ** (bw - 1) - 1) * 2.0 ** lsb
    if hasattr(q, "max_value"):
        mv = q.max_value
        return float(mv() if callable(mv) else mv)
    raise TypeError(f"cannot determine the range of {type(q).__name__}")


def component_round_max(q: BaseQuantizer) -> float:
    """Largest magnitude that still ROUNDS to the top code (value_max plus half
    a step at the top). Block scales are sized against this, not against
    value_max: a block whose max sits exactly on the top code -- which GPTQ and
    re-quantization produce all the time -- must keep its scale instead of
    jumping a whole power of two at the slightest increase."""
    vmax = component_max(q)
    if isinstance(q, FixedPointPerTensorQuantizer):
        return vmax + 0.5 * 2.0 ** int(q._lsb_value)
    if isinstance(q, MiniFloatPerTensorQuantizer):
        from quantizers.minifloat_per_tensor import minifloat_info
        info = minifloat_info(q.exponent_bits, q.mantissa_bits, q.bias)
        return vmax + 0.5 * 2.0 ** (info["emax"] - q.mantissa_bits + q.shift)
    if isinstance(q, LNSPerTensorQuantizer):
        ratio = 2.0 ** (1.0 / 2 ** q.fraction_bits)
        if q.rounding == "log":
            return vmax * ratio ** 0.5
        if q.rounding == "linear":
            return vmax * (1.0 + ratio) / 2.0
    return vmax


def component_bits(q: BaseQuantizer) -> int:
    return int(q.bit_width)


class _STE(Function):
    @staticmethod
    def forward(ctx, x, q):
        return q

    @staticmethod
    def backward(ctx, g):
        return g, None


class BlockScaledQuantizer(BaseQuantizer):
    """See module docstring.

    value_quant, scale_quant : component quantizers or spec strings.
    block_size : values per block (along the last axis).
    scale_headroom : target scale = max|x_b| / (value_max / scale_headroom). 1.0
        covers the block max exactly; < 1 ("overflow-aware", e.g. 0.875) lets
        the block max clip slightly so a ceil-rounded power-of-two scale is
        less often a whole octave too coarse.
    """

    def __init__(self, value_quant: Union[str, BaseQuantizer] = "fixed:8",
                 scale_quant: Union[str, BaseQuantizer] = "pow2:8", block_size: int = 32,
                 scale_headroom: float = 1.0,
                 quantizer_role: str = "unknown", clipped_ste: Union[bool, str] = "not_clip"):
        self_value = make_component(value_quant)
        self_scale = make_component(scale_quant)
        super().__init__(bit_width=component_bits(self_value), clipped_ste=clipped_ste)
        # registered as submodules: their formats live in their own buffers
        self.value_quant = self_value
        self.scale_quant = self_scale
        for q in (self.value_quant, self.scale_quant):
            q.suppress_lifecycle_logging = True
        self.block_size = int(block_size)
        self.scale_headroom = float(scale_headroom)
        self.quantizer_role = quantizer_role
        self.value_spec = value_quant if isinstance(value_quant, str) else type(value_quant).__name__
        self.scale_spec = scale_quant if isinstance(scale_quant, str) else type(scale_quant).__name__

    def bits_per_element(self) -> float:
        return component_bits(self.value_quant) + component_bits(self.scale_quant) / self.block_size

    # --- blocks -----------------------------------------------------------
    def _blocks(self, x: torch.Tensor):
        n = x.shape[-1]
        pad = (-n) % self.block_size
        xp = F.pad(x, (0, pad)) if pad else x
        return xp.reshape(*x.shape[:-1], -1, self.block_size), n, pad

    def _target_scale(self, xb: torch.Tensor) -> torch.Tensor:
        amax = xb.abs().amax(dim=-1, keepdim=True)
        return amax * (self.scale_headroom / self._sizing_max())  # one constant factor

    def _sizing_max(self) -> float:
        """What the block max is mapped to. With a scale that rounds UP (power
        of two, ceil) the rounding limit of the top code (keeps a block whose
        max sits on the top code stable); with a round-to-nearest scale (e.g.
        an E4M3 scale) the scale may come out smaller than the target, so size
        against value_max itself to avoid clipping the block max."""
        sq = self.scale_quant
        if isinstance(sq, LNSPerTensorQuantizer) and sq.rounding == "ceil":
            return component_round_max(self.value_quant)
        return component_max(self.value_quant)

    # --- BaseQuantizer interface ---------------------------------------------
    def _calibrate(self, x: torch.Tensor) -> Any:
        xb, _, _ = self._blocks(x.detach())
        s = self._target_scale(xb)
        sq = self.scale_quant
        if not sq.search_done_value:
            pos = s[s > 0]
            sq._save_calibration(sq._calibrate(pos if pos.numel() else torch.ones(1, dtype=s.dtype)))
        return {}

    def _save_calibration(self, params: Any) -> None:
        self.set_search_done(True)

    def _load_calibration(self) -> Any:
        return {}

    def _quantize(self, x: torch.Tensor, params: Any) -> torch.Tensor:
        exporting = torch.onnx.is_in_onnx_export()
        ctx = torch.enable_grad() if exporting else torch.no_grad()
        with ctx:
            xb, n, pad = self._blocks(x if exporting else x.detach())
            s = self._target_scale(xb)
            sq = self.scale_quant._quantize(s, self.scale_quant._load_calibration())
            # empty blocks (all zero) keep a harmless scale of 1
            sq = torch.where(sq > 0, sq, torch.ones_like(sq))
            v = self.value_quant._quantize(xb / sq, self.value_quant._load_calibration())
            q = (v * sq).reshape(*x.shape[:-1], -1)
            if pad:
                q = q[..., :n]
        if exporting:
            return q
        return _STE.apply(x, q.to(x.dtype))

    def _get_metadata(self, params: Any, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        return (torch.tensor(1.0, dtype=x.dtype, device=x.device),
                torch.tensor(0.0, dtype=x.dtype, device=x.device),
                torch.tensor(float(self.bit_width), dtype=x.dtype, device=x.device))

    def extra_repr(self) -> str:
        return (f"value={self.value_spec}, scale={self.scale_spec}, block={self.block_size}, "
                f"headroom={self.scale_headroom}, "
                f"bits/element={self.bits_per_element():.3f}")


def make_block_scaled(value: Union[str, BaseQuantizer] = "fixed:8", scale: Union[str, BaseQuantizer] = "pow2:8",
                      block_size: int = 32, **kwargs) -> BlockScaledQuantizer:
    return BlockScaledQuantizer(value_quant=value, scale_quant=scale, block_size=block_size, **kwargs)


class BlockScaledActivationQuant(BaseActivationQuant):
    """Brevitas injector (MXINT8-like by default); override value_quant /
    scale_quant / block_size in a subclass, e.g. value_quant = "lns:6:2"."""
    value_quant = "fixed:8"
    scale_quant = "pow2:8"
    block_size = 32
    scale_headroom = 1.0
    signed = True
    tensor_quant = BlockScaledQuantizer


class BlockScaledWeightQuant(BaseWeightQuant):
    """Brevitas injector for block-scaled weights (blocks along the input axis)."""
    value_quant = "fixed:8"
    scale_quant = "pow2:8"
    block_size = 32
    scale_headroom = 1.0
    signed = True
    tensor_quant = BlockScaledQuantizer
