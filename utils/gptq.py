"""
GPTQ (Frantar et al. 2022) for Quantify weight quantizers.

Rounds a Linear layer's weight one input column at a time and spreads each
column's rounding error onto the not-yet-quantized columns, weighted by the
inverse Hessian H = X^T X of the layer's inputs -- the error compensation that
makes 4-5-bit weights usable. Works with any weight quantizer through a
"quantize these columns" function:

  * BlockScaledQuantizer (blocks along the input axis): the block scale of each
    group of `block_size` columns is computed from the CURRENT (error-updated)
    weights when the group is reached, as in GPTQ with groups; elements are
    rounded column by column with that scale.
  * any per-tensor quantizer (e.g. FixedPointPerTensorQuantizer): its calibrated
    format is used as is.

The returned weights are the quantized values themselves. Writing them back
into the layer is idempotent for the quantizer when re-quantized (checked by
`apply_gptq`): power-of-two block scales recomputed from the quantized block
are never coarser, so its values stay on the grid.

    H = hessian(inputs)                     # inputs [N, in] of the layer
    Q = gptq_quantize(weight, H, column_quantizer(weight_quantizer))
"""

from typing import Callable, Optional

import torch

from quantizers.block_scaled import BlockScaledQuantizer, component_round_max


def hessian(inputs: torch.Tensor) -> torch.Tensor:
    x = inputs.reshape(-1, inputs.shape[-1]).to(torch.float64)
    return 2.0 * x.T @ x / max(x.shape[0], 1)


class column_quantizer:
    """Adapter: rounds weight columns the way `quant` (a Quantify weight
    quantizer) does. `start_group(W_group)` fixes the per-row scale of a
    block-scaled quantizer from the current weights of a column group."""

    def __init__(self, quant):
        self.quant = quant
        self.block = quant.block_size if isinstance(quant, BlockScaledQuantizer) else None
        self.scale = None

    def start_group(self, w_group: torch.Tensor) -> None:
        q = self.quant
        if self.block is None:
            return
        s = w_group.abs().amax(dim=1, keepdim=True) * q.scale_headroom / component_round_max(q.value_quant)
        sq = q.scale_quant._quantize(s, q.scale_quant._load_calibration())
        self.scale = torch.where(sq > 0, sq, torch.ones_like(sq))

    def __call__(self, w_col: torch.Tensor) -> torch.Tensor:
        q = self.quant
        if self.block is None:
            return q._quantize(w_col, q._load_calibration())
        v = q.value_quant._quantize(w_col / self.scale, q.value_quant._load_calibration())
        return v * self.scale


@torch.no_grad()
def gptq_quantize(weight: torch.Tensor, H: torch.Tensor, colq: column_quantizer,
                  block: int = 128, damp: float = 0.01) -> torch.Tensor:
    """Quantized weight [out, in] with GPTQ error compensation."""
    W = weight.detach().to(torch.float64).clone()
    n = W.shape[1]
    H = H.to(torch.float64).clone()
    dead = torch.diag(H) == 0
    H[dead, dead] = 1.0
    W[:, dead] = 0.0
    H += damp * torch.mean(torch.diag(H)) * torch.eye(n, dtype=H.dtype)
    Hinv = torch.linalg.cholesky(torch.cholesky_inverse(torch.linalg.cholesky(H)), upper=True)
    group = colq.block or n
    if block % group and group % block:
        block = group
    Q = torch.zeros_like(W)
    for i1 in range(0, n, block):
        i2 = min(i1 + block, n)
        W1 = W[:, i1:i2].clone()
        Q1 = torch.zeros_like(W1)
        E1 = torch.zeros_like(W1)
        Hinv1 = Hinv[i1:i2, i1:i2]
        for i in range(i2 - i1):
            col = i1 + i
            if col % group == 0:
                g_end = min(col + group, n)
                if g_end <= i2:
                    colq.start_group(W1[:, i:i + (g_end - col)])
                else:   # group reaches past this block: use current values from both
                    colq.start_group(torch.cat([W1[:, i:], W[:, i2:g_end]], dim=1))
            w = W1[:, i:i + 1]
            q = colq(w)
            Q1[:, i:i + 1] = q
            err = (w - q) / Hinv1[i, i]
            W1[:, i:] -= err @ Hinv1[i:i + 1, i:]
            E1[:, i:i + 1] = err
        Q[:, i1:i2] = Q1
        W[:, i2:] -= E1 @ Hinv[i1:i2, i2:]
    return Q.to(weight.dtype)


@torch.no_grad()
def apply_gptq(linear, weight_quantizer, inputs: torch.Tensor, block: int = 128, damp: float = 0.01,
               check: Optional[Callable] = None) -> float:
    """Replace `linear.weight` by its GPTQ-quantized values. Returns the
    relative output error ||X (W_q - W)^T|| / ||X W^T|| on `inputs`."""
    W = linear.weight.data
    Q = gptq_quantize(W, hessian(inputs), column_quantizer(weight_quantizer), block, damp)
    x = inputs.reshape(-1, inputs.shape[-1]).to(torch.float64)
    ref = x @ W.to(torch.float64).T
    err = float((x @ Q.to(torch.float64).T - ref).norm() / ref.norm().clamp_min(1e-30))
    linear.weight.data.copy_(Q)
    # the layer's quantizer should reproduce the GPTQ values exactly (true for
    # per-tensor formats and power-of-two block scales; a non-power-of-two
    # scale format may re-round a few blocks)
    requant = weight_quantizer._quantize(linear.weight.data, weight_quantizer._load_calibration())
    if not torch.allclose(requant.to(torch.float64), Q.to(torch.float64), rtol=0, atol=1e-12):
        import warnings
        warnings.warn("GPTQ weights are not exactly a fixed point of the layer's weight quantizer "
                      "(non-power-of-two block scales?); the layer re-quantizes them")
    return err
