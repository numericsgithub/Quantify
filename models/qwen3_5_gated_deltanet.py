"""
Fixed-point Qwen3.5 Gated DeltaNet decoder layer, one token per step.

Re-implements a `linear_attention` decoder layer of Qwen3.5 (e.g. layer 0 of
Qwen3.5-0.8B: hidden 1024, 16 key / 16 value heads of 128, conv kernel 4, MLP
3584) with Quantify fixed-point quantizers on every tensor, in the recurrent
form a hardware implementation streams tokens with:

    (x_t, conv_state, ssm_state) -> (y_t, conv_state', ssm_state')

    h      = RMSNorm_(1+w)(x)                                    QuantRMSNorm, gamma_plus_one
    qkv    = conv1d_causal(in_proj_qkv(h)) -> SiLU               window = [conv_state, new]
    q, k   = l2norm(q) / sqrt(dk), l2norm(k)                     QuantRMSNorm, frozen gamma
    beta   = sigmoid(in_proj_b(h))
    decay  = exp(-exp(A_log) * softplus(in_proj_a(h) + dt_bias))
    S      = decay * S
    delta  = (v - S^T k) * beta
    S      = S + k delta^T
    o      = RMSNorm_w(S^T q) * SiLU(in_proj_z(h))               QuantRMSNorm (gated norm)
    x1     = x + out_proj(o)
    y      = x1 + down(SiLU(gate(RMSNorm_(1+w)(x1))) * up(.))    QuantRMSNorm, gamma_plus_one

l2norm(v) = v / sqrt(sum v^2 + eps) is an RMSNorm with eps/N and gain 1/sqrt(N),
so k reuses `QuantRMSNorm` with the frozen gain 1/sqrt(dk) (the delta rule
needs unit-length keys). q's constant factor needs no multiplication: q only
enters core = S^T q, which is linear in q and goes straight into attn_norm, and
RMSNorm(c*x, eps) = RMSNorm(x, eps / c^2). So q is RMSNorm-ed with gain 1
instead of the reference's l2norm(q) / sqrt(dk) (= RMSNorm * 1/dk), and
attn_norm uses eps * dk^2 -- exactly the same function. (The eps matters:
core is small enough that dropping the factor without moving it into eps
changes the output.)

The state goes through ONE quantizer on the way in and on the way out
(`ssm_state_quant`, `qkv_quant` for the conv window), so the exported state
registers have a single format. The decay gate exp(-A * softplus(dt)) is
`Softplus -> FixedPointQuant -> Quantify::Dense(W = diag(-A)) -> Exp ->
FixedPointQuant`: the per-head scale -A is the weight of a diagonal Dense layer
(off-diagonal entries are zero and stay zero -- their gradient is masked), not
a constant + Neg + Mul. softplus and exp have no Quantify equivalent and export
as plain `Softplus`/`Exp`.

`load_qwen3_5_layer(path, layer_idx)` builds the layer from a Qwen3.5
safetensors checkpoint.
"""

from typing import Dict, Optional, Tuple

import brevitas.nn as qnn
import torch
import torch.nn as nn
import torch.nn.functional as F

from quantizers import (FixedPointPerTensorActivationQuant, FixedPointPerTensorBiasQuant,
                        FixedPointPerTensorWeightQuant)
from quantizers.activations import QuantSigmoid, QuantSiLU
from quantizers.fixedpoint_per_tensor import FixedPointPerTensorQuantizer, RoundingMode
from quantizers.layers import QuantConv1d
from quantizers.rmsnorm import QuantRMSNorm


def _act(bits: int) -> qnn.QuantIdentity:
    return qnn.QuantIdentity(act_quant=FixedPointPerTensorActivationQuant, bit_width=bits,
                             return_quant_tensor=False)


def hadamard_matrix(n: int) -> torch.Tensor:
    """Sylvester Hadamard matrix (+-1 entries, H = H^T, H H = n I), n a power of two."""
    if n < 1 or n & (n - 1):
        raise ValueError(f"Hadamard block size must be a power of two, got {n}")
    H = torch.ones(1, 1)
    while H.shape[0] < n:
        H = torch.cat([torch.cat([H, H], 1), torch.cat([H, -H], 1)], 0)
    return H


def _rotation(n: int, block: int) -> qnn.QuantLinear:
    """Frozen block-diagonal Walsh-Hadamard Dense (+-1 weights, exact in 2-bit
    fixed point). On an FPGA: a fast Walsh-Hadamard transform per block,
    log2(block) stages of add/sub, no multipliers."""
    if n % block:
        raise ValueError(f"dimension {n} is not a multiple of the Hadamard block {block}")
    lin = qnn.QuantLinear(n, n, bias=False, weight_quant=FixedPointPerTensorWeightQuant, weight_bit_width=2,
                          return_quant_tensor=False)
    with torch.no_grad():
        lin.weight.copy_(torch.block_diag(*[hadamard_matrix(block)] * (n // block)))
    lin.weight.requires_grad_(False)
    return lin


def _linear(n_in: int, n_out: int, weight_bits: int, clip_pct: float,
            bias_bits: Optional[int] = None) -> qnn.QuantLinear:
    """Fixed-point Dense; with `bias_bits` it also has a fixed-point bias."""
    extra = {} if bias_bits is None else {"bias_quant": FixedPointPerTensorBiasQuant,
                                          "bias_bit_width": bias_bits}
    return qnn.QuantLinear(n_in, n_out, bias=bias_bits is not None,
                           weight_quant=FixedPointPerTensorWeightQuant,
                           weight_bit_width=weight_bits, weight_max_clip_pct=clip_pct,
                           return_quant_tensor=False, **extra)


def _fixed_quant_of(module: nn.Module) -> FixedPointPerTensorQuantizer:
    return next(m for m in module.modules() if isinstance(m, FixedPointPerTensorQuantizer))


def _copy_fixed_quant(dst: nn.Module, src: FixedPointPerTensorQuantizer) -> None:
    """Give the fixed-point quantizer inside `dst` exactly `src`'s calibrated state (format)."""
    q = _fixed_quant_of(dst)
    q.bit_width = src.bit_width
    q.load_state_dict(src.state_dict())
    q.set_search_done(True)


def _constant_quant(bits: int) -> FixedPointPerTensorQuantizer:
    return FixedPointPerTensorQuantizer(bit_width=bits, rounding_mode=RoundingMode.ROUND,
                                        quantizer_role="weight", constant_ok=True)


class QuantGatedDeltaNetDecoderStep(nn.Module):
    """One token through a Qwen3.5 linear-attention decoder layer, fixed point.

    token_bits : width of every per-token activation (hidden states, projections, gates)
    weight_bits : width of the projection / conv weights (per tensor)
    state_bits : width of the recurrent state and of the products inside the delta rule
    hadamard_block : if > 0, an online block-wise Walsh-Hadamard rotation (blocks
        of this size, a power of two) in front of every projection: a frozen
        Dense with +-1 weights (`rot_*`, on an FPGA an adder tree: log2(block)
        stages of add/sub, exact in integers, +log2(block) bits) followed by its
        own quantizer; the inverse (H / block, H*H = block*I) is folded into the
        projection weights by `fold_hadamard()`, so the float function is
        unchanged. It spreads outliers over the block (lower crest factor) for
        low-bit weights and activations (QuaRot / MR-GPTQ style, block-local).
    """

    def __init__(self, hidden_size: int = 1024, num_heads: int = 16, head_dim: int = 128,
                 conv_kernel: int = 4, intermediate_size: int = 3584, eps: float = 1e-6,
                 token_bits: int = 24, weight_bits: int = 16, state_bits: int = 32,
                 weight_clip_pct: float = 0.0, hadamard_block: int = 0):
        super().__init__()
        self.hadamard_block = int(hadamard_block)
        self.hidden_size, self.num_heads, self.head_dim = hidden_size, num_heads, head_dim
        self.conv_kernel = conv_kernel
        key_dim = value_dim = num_heads * head_dim
        self.key_dim, self.value_dim = key_dim, value_dim
        self.conv_dim = 2 * key_dim + value_dim
        tb, wb, sb, wc = token_bits, weight_bits, state_bits, weight_clip_pct

        self.token_quant = _act(tb)
        self.input_layernorm = QuantRMSNorm(hidden_size, eps, gamma_plus_one=True, bit_width=tb,
                                            input_quant=None, input_from=self.token_quant)

        self.in_proj_qkv = _linear(hidden_size, self.conv_dim, wb, wc)
        self.qkv_quant = _act(tb)                     # also the conv-window state format
        self.in_proj_z = _linear(hidden_size, value_dim, wb, wc)
        self.in_proj_b = _linear(hidden_size, num_heads, wb, wc)
        # dt = in_proj_a(h) + dt_bias: dt_bias is this Dense layer's bias
        self.in_proj_a = _linear(hidden_size, num_heads, wb, wc, bias_bits=tb)

        self.conv1d = QuantConv1d(self.conv_dim, self.conv_dim, conv_kernel, groups=self.conv_dim,
                                  bias=False, weight_quant=FixedPointPerTensorWeightQuant,
                                  weight_bit_width=wb, weight_max_clip_pct=wc, return_quant_tensor=False)
        self.conv_act = QuantSiLU(bit_width=tb)
        self.conv_taps: Optional[nn.ModuleList] = None  # see split_conv_taps()
        self.conv_state_on_features = False             # conv_state [B, (K-1)*C, 1], see split_conv_taps()
        self.qkv_streams: Optional[nn.ModuleDict] = None  # see split_qkv_streams()

        # q / k are slices of the conv activation's (already quantized) output
        self.q_norm = QuantRMSNorm(head_dim, eps / head_dim, bit_width=tb,
                                   input_quant=None, input_from=self.conv_act.output_quant)
        self.k_norm = QuantRMSNorm(head_dim, eps / head_dim, bit_width=tb,
                                   input_quant=None, input_from=self.conv_act.output_quant)
        with torch.no_grad():
            self.q_norm.weight.fill_(1.0)  # 1/dk would be a no-op constant scale (cancelled by attn_norm)
            self.k_norm.weight.fill_(head_dim ** -0.5)
        self.q_norm.weight.requires_grad_(False)
        self.k_norm.weight.requires_grad_(False)

        self.beta_act = QuantSigmoid(bit_width=tb)
        # decay = exp(-A * softplus(dt)), A = exp(A_log). The per-head scale -A
        # is a diagonal Dense layer (decay_proj.weight = diag(-A)).
        self.dt_quant = _act(tb)
        self.softplus_quant = _act(tb)
        self.decay_proj = _linear(num_heads, num_heads, tb, 0.0)
        with torch.no_grad():
            self.decay_proj.weight.copy_(-torch.eye(num_heads))
        diag = torch.eye(num_heads)
        self.decay_proj.weight.register_hook(lambda g: g * diag.to(g))  # keep it diagonal
        self.decay_quant = _act(tb)

        self.ssm_state_quant = _act(sb)               # recurrent state, in and out
        self.decayed_state_quant = _act(sb)
        self.kv_mem_quant = _act(sb)
        self.delta_quant = _act(sb)

        # quantizes the delta-rule output itself (its own input quantizer)
        # q has gain 1 instead of 1/dk, so core is dk x larger; RMSNorm(c*x, eps)
        # = RMSNorm(x, eps / c^2), so eps * dk^2 keeps the math identical.
        self.attn_norm = QuantRMSNorm(head_dim, eps * head_dim ** 2, bit_width=tb)
        self.z_act = QuantSiLU(bit_width=tb)
        self.gated_quant = _act(tb)
        self.out_proj = _linear(value_dim, hidden_size, wb, wc)
        self.attn_out_quant = _act(tb)
        self.residual1_quant = _act(tb)

        self.post_attention_layernorm = QuantRMSNorm(hidden_size, eps, gamma_plus_one=True, bit_width=tb,
                                                     input_quant=None, input_from=self.residual1_quant)
        self.gate_proj = _linear(hidden_size, intermediate_size, wb, wc)
        self.up_proj = _linear(hidden_size, intermediate_size, wb, wc)
        self.mlp_act = QuantSiLU(bit_width=tb)
        self.up_quant = _act(tb)
        self.mlp_mul_quant = _act(tb)
        self.down_proj = _linear(intermediate_size, hidden_size, wb, wc)
        self.down_quant = _act(tb)
        self.residual2_quant = _act(tb)

        if self.hadamard_block:
            hb = self.hadamard_block
            for name, n in (("h", hidden_size), ("o", value_dim), ("h2", hidden_size), ("m", intermediate_size)):
                setattr(self, f"rot_{name}", _rotation(n, hb))
                setattr(self, f"rot_{name}_quant", _act(tb))

    def _rotate(self, name: str, v: torch.Tensor) -> torch.Tensor:
        if not self.hadamard_block:
            return v
        return getattr(self, f"rot_{name}_quant")(getattr(self, f"rot_{name}")(v))

    @torch.no_grad()
    def fold_hadamard(self) -> None:
        """Fold the inverse rotation H / block into the projection weights
        (call once after the float weights are set)."""
        if not self.hadamard_block:
            return
        hb = self.hadamard_block
        for rot, linears in (("h", [self.in_proj_qkv, self.in_proj_z, self.in_proj_b, self.in_proj_a]),
                             ("o", [self.out_proj]), ("h2", [self.gate_proj, self.up_proj]),
                             ("m", [self.down_proj])):
            H = getattr(self, f"rot_{rot}").weight.to(torch.float64)
            for lin in linears:
                lin.weight.copy_((lin.weight.to(torch.float64) @ H / hb).to(lin.weight.dtype))

    def initial_state(self, batch: int = 1, device=None) -> Tuple[torch.Tensor, torch.Tensor]:
        if self.qkv_streams is not None:  # (conv_state_q, conv_state_k, conv_state_v, ssm_state)
            convs = tuple(torch.zeros(batch, st["taps"][0].in_channels, self.conv_kernel - 1, device=device)
                          for st in self.qkv_streams.values())
            ssm = torch.zeros(batch, self.num_heads, self.head_dim, self.head_dim, device=device)
            return (*convs, ssm)
        if self.conv_state_on_features:
            conv = torch.zeros(batch, (self.conv_kernel - 1) * self.conv_dim, 1, device=device)
        else:
            conv = torch.zeros(batch, self.conv_dim, self.conv_kernel - 1, device=device)
        ssm = torch.zeros(batch, self.num_heads, self.head_dim, self.head_dim, device=device)
        return conv, ssm

    def split_conv_taps(self, state_on_features: bool = False) -> None:
        """Replace the kernel-K depthwise conv over the concatenated window by K
        depthwise kernel-1 convs, one per tap (taps from conv_state, then the new
        projection), summed with Adds: conv_act(sum_j w_j * tap_j).

        For hardware that streams pixel by pixel: the window Concat on the time
        axis in front of the conv disappears (the conv_state_out shift stays).
        Call after calibration: every tap conv gets an exact copy of the
        calibrated conv weight quantizer state, so the quantized weights and
        the result are bit-identical to the kernel-K conv.

        state_on_features: store the conv state as ONE pixel, conv_state
        [B, (K-1)*C, 1] = the K-1 past projections one after another as
        features (oldest first; = old layout .transpose(1, 2).reshape). Its
        Split / Concat then run on the feature axis, so nothing in the graph
        works along the time axis. Changes the state interface layout."""
        src = next(m for m in self.conv1d.weight_quant.modules()
                   if isinstance(m, FixedPointPerTensorQuantizer))
        if not src.search_done_value:
            raise RuntimeError("split_conv_taps() needs a calibrated conv1d weight quantizer")
        taps = nn.ModuleList()
        for j in range(self.conv_kernel):
            conv = QuantConv1d(self.conv_dim, self.conv_dim, 1, groups=self.conv_dim, bias=False,
                               weight_quant=FixedPointPerTensorWeightQuant,
                               weight_bit_width=int(src.bit_width), return_quant_tensor=False)
            conv.to(self.conv1d.weight.device)
            with torch.no_grad():
                conv.weight.copy_(self.conv1d.weight[:, :, j:j + 1])
            _copy_fixed_quant(conv.weight_quant, src)
            taps.append(conv)
        taps.train(self.training)
        self.conv_taps = taps
        self.conv_state_on_features = bool(state_on_features)

    def split_qkv_streams(self) -> None:
        """Run q, k and v as three separate streams from the input projection
        on, so the conv output needs no Split into q / k / v: in_proj_qkv
        becomes in_proj_q/k/v (row slices of its weights) and every tap conv
        three convs (channel slices; the conv is depthwise, so this is exact).
        The conv state is split the same way: the step then takes and returns
        (x, conv_state_q, conv_state_k, conv_state_v, ssm_state), each conv
        state [B, C_s, K-1] (time axis 2, as in split_conv_taps()).

        Call after split_conv_taps() (default layout). All weight quantizers
        get exact copies of the calibrated ones and the activation quantizers
        are shared, so the result is bit-identical."""
        if self.conv_taps is None or self.conv_state_on_features:
            raise RuntimeError("split_qkv_streams() needs split_conv_taps() (state_on_features=False) first")
        if self.hadamard_block:
            raise RuntimeError("split_qkv_streams() is not supported together with hadamard_block")
        w_src = _fixed_quant_of(self.in_proj_qkv.weight_quant)
        c_src = _fixed_quant_of(self.conv_taps[0].weight_quant)
        bounds = {"q": (0, self.key_dim), "k": (self.key_dim, 2 * self.key_dim),
                  "v": (2 * self.key_dim, self.conv_dim)}
        streams = nn.ModuleDict()
        dev = self.in_proj_qkv.weight.device
        for name, (lo, hi) in bounds.items():
            n = hi - lo
            proj = _linear(self.hidden_size, n, int(w_src.bit_width), 0.0).to(dev)
            with torch.no_grad():
                proj.weight.copy_(self.in_proj_qkv.weight[lo:hi])
            _copy_fixed_quant(proj.weight_quant, w_src)
            taps = nn.ModuleList()
            for full in self.conv_taps:
                conv = QuantConv1d(n, n, 1, groups=n, bias=False, weight_quant=FixedPointPerTensorWeightQuant,
                                   weight_bit_width=int(c_src.bit_width), return_quant_tensor=False).to(dev)
                with torch.no_grad():
                    conv.weight.copy_(full.weight[lo:hi])
                _copy_fixed_quant(conv.weight_quant, _fixed_quant_of(full.weight_quant))
                taps.append(conv)
            streams[name] = nn.ModuleDict({"proj": proj, "taps": taps})
        streams.train(self.training)
        self.qkv_streams = streams

    def _conv_stream(self, st: nn.ModuleDict, h: torch.Tensor, conv_state: torch.Tensor):
        """One q / k / v stream: projection -> per-tap kernel-1 convs + Adds -> SiLU."""
        new = self.qkv_quant(st["proj"](h)).unsqueeze(2)
        taps = torch.split(self.qkv_quant(conv_state), 1, dim=2)
        acc = None
        for conv, tap in zip(st["taps"], [*taps, new]):
            acc = conv(tap) if acc is None else acc + conv(tap)
        return self.conv_act(acc), torch.cat([*taps[1:], new], dim=2)

    def forward(self, x: torch.Tensor, *states: torch.Tensor):
        """x [B, hidden], states = (conv_state [B, conv_dim, K-1], ssm_state [B, heads, dk, dv]);
        after split_qkv_streams(): (conv_state_q, conv_state_k, conv_state_v, ssm_state).
        Returns (y, *new states) in the same order."""
        if self.qkv_streams is not None:
            *conv_states, ssm_state = states
        else:
            conv_state, ssm_state = states
        nh, d = self.num_heads, self.head_dim
        x = self.token_quant(x)
        h = self._rotate("h", self.input_layernorm(x))

        # causal depthwise conv over [previous K-1 projections, this one]
        # The delay line is built only from Split/Concat: conv_state -> K-1 taps
        # [B, C, 1]; the conv window is [taps..., new] and the next state is
        # [taps[1:]..., new]. Default layout [B, C, K-1] (time axis 2); with
        # split_conv_taps(state_on_features=True) [B, (K-1)*C, 1] (feature axis 1)
        # and no window at all (one kernel-1 conv per tap).
        if self.qkv_streams is not None:  # q, k, v as separate streams: no Split of the conv output
            outs = [self._conv_stream(st, h, cs) for st, cs in zip(self.qkv_streams.values(), conv_states)]
            (q, conv_q), (k, conv_k), (v, conv_v) = outs   # q, k, v [B, C, 1]
            conv_state_out = (conv_q, conv_k, conv_v)
        else:
            qkv_new = self.qkv_quant(self.in_proj_qkv(h)).unsqueeze(2)
            if self.conv_state_on_features:  # state = one pixel, taps one after another as features
                taps = torch.split(self.qkv_quant(conv_state), self.conv_dim, dim=1)
                window = None
                conv_state_out = torch.cat([*taps[1:], qkv_new], dim=1)
            else:
                taps = torch.split(self.qkv_quant(conv_state), 1, dim=2)
                window = torch.cat([*taps, qkv_new], dim=2)
                conv_state_out = torch.cat([*taps[1:], qkv_new], dim=2)
            if self.conv_taps is None:
                mixed = self.conv_act(self.conv1d(window)).squeeze(2)
            else:  # per-tap kernel-1 depthwise convs + Adds: no Concat in front of a conv
                acc = None
                for conv, tap in zip(self.conv_taps, [*taps, qkv_new]):
                    acc = conv(tap) if acc is None else acc + conv(tap)
                mixed = self.conv_act(acc).squeeze(2)
            q, k, v = torch.split(mixed, [self.key_dim, self.key_dim, self.value_dim], dim=1)
        # per-head row vectors [B, heads, 1, d]: the delta rule below is MatMuls
        q = self.q_norm(q.reshape(-1, nh, 1, d))
        k = self.k_norm(k.reshape(-1, nh, 1, d))
        v = v.reshape(-1, nh, 1, d)

        beta = self.beta_act(self.in_proj_b(h)).reshape(-1, nh, 1, 1)
        dt = self.dt_quant(self.in_proj_a(h))  # bias = dt_bias
        # g = -A * softplus(dt) as a diagonal Dense layer. g spans ~[-1e4, 0]
        # while decay needs its values near 0 resolved finely, so g itself is
        # deliberately not quantized: exp(g) goes straight to decay_quant.
        g = self.decay_proj(self.softplus_quant(F.softplus(dt)))
        decay = self.decay_quant(torch.exp(g)).reshape(-1, nh, 1, 1)

        # gated delta rule, one step, per head (S: [dk, dv]; k, q, v, delta: rows [1, d]).
        # No broadcasting anywhere: a per-head scalar is a [1, 1] matrix times a row
        # (MatMul with inner dimension 1); the decay scales S viewed as one row [1, dk*dv].
        # With a recent-write window (run_sequence(state_window=W)), the stored
        # state is only re-quantized every W steps; in between it is the stored
        # low-bit state plus the buffered rank-1 updates (exact accumulation).
        window = getattr(self, "_window_active", False)
        s = ssm_state if window else self.ssm_state_quant(ssm_state)
        s_row = s.reshape(-1, nh, 1, d * d)
        decayed = torch.matmul(decay, s_row)
        state = (decayed if window else self.decayed_state_quant(decayed)).reshape(-1, nh, d, d)
        kv_mem = self.kv_mem_quant(torch.matmul(k, state))                  # (S^T k)^T
        delta = self.delta_quant(torch.matmul(beta, v - kv_mem))            # beta * (v - kv_mem)
        state = state + torch.matmul(k.transpose(-1, -2), delta)            # k delta^T
        if not window or getattr(self, "_requant_now", True):
            state = self.ssm_state_quant(state)
        core = torch.matmul(q, state)  # (S^T q)^T; quantized by attn_norm's input quantizer

        z = self.z_act(self.in_proj_z(h)).reshape(-1, nh, 1, d)
        o = self.gated_quant(self.attn_norm(core) * z).reshape(-1, self.value_dim)
        x1 = self.residual1_quant(x + self.attn_out_quant(self.out_proj(self._rotate("o", o))))

        h2 = self._rotate("h2", self.post_attention_layernorm(x1))
        m = self.mlp_mul_quant(self.mlp_act(self.gate_proj(h2)) * self.up_quant(self.up_proj(h2)))
        y = self.residual2_quant(x1 + self.down_quant(self.down_proj(self._rotate("m", m))))
        if self.qkv_streams is not None:
            return (y, *conv_state_out, state)
        return y, conv_state_out, state

    def run_sequence(self, x_seq: torch.Tensor, conv_state: Optional[torch.Tensor] = None,
                     ssm_state: Optional[torch.Tensor] = None, collect: bool = False,
                     state_window: int = 0):
        """x_seq [B, T, hidden] -> y [B, T, hidden] (states start at 0). With
        `collect`, also returns the per-step inputs (x, conv_state, ssm_state).

        state_window = W > 0 simulates a recent-write window: the DeltaNet state
        is stored at ssm_state_quant's (low) precision and re-quantized only
        every W tokens; in between, the stored state plus the buffered rank-1
        updates k_j delta_j^T (W of them, at k's / delta's precision) give the
        exact state. In hardware: S^T k = decay-products * S_stored^T k +
        sum_j c_j delta_j (k_j . k), i.e. W extra dot products / axpys per
        token, and one full state update every W tokens."""
        b = x_seq.shape[0]
        states = self.initial_state(b, x_seq.device) if conv_state is None else (conv_state, ssm_state)
        ys, inputs = [], []
        self._window_active = state_window > 0
        try:
            for t in range(x_seq.shape[1]):
                if collect:
                    inputs.append((x_seq[:, t].clone(), *(s.clone() for s in states)))
                self._requant_now = state_window <= 0 or (t + 1) % state_window == 0
                y, *states = self(x_seq[:, t], *states)
                ys.append(y)
        finally:
            self._window_active, self._requant_now = False, True
        out = torch.stack(ys, dim=1)
        return (out, inputs) if collect else out


@torch.no_grad()
def calibrate_on_sequence(m: QuantGatedDeltaNetDecoderStep, x_seq: torch.Tensor) -> None:
    """PTQ calibration of every quantizer: run the float layer over `x_seq`
    [B, T, hidden], collect the inputs of EVERY step (token, conv window,
    recurrent state) and feed them as one batch in training mode -- so the
    state quantizers see the whole trajectory, not the all-zero first state.
    Leaves quantization enabled and the layer in eval mode."""
    from quantizers.manager import QuantizerManager
    mgr = QuantizerManager()
    mgr.disable_quantization()
    m.eval()
    _, steps = m.run_sequence(x_seq, collect=True)
    batch = [torch.cat([s[i] for s in steps]) for i in range(3)]
    mgr.enable_quantization()
    m.train()
    m(*batch)
    m.eval()


def _smooth_scale(act_max: torch.Tensor, w_max: torch.Tensor, alpha: float) -> torch.Tensor:
    """SmoothQuant scale s = act^a / w^(1-a), normalised to geometric mean 1."""
    s = act_max.clamp_min(1e-5).pow(alpha) / w_max.clamp_min(1e-5).pow(1 - alpha)
    return s / s.log().mean().exp()


@torch.no_grad()
def smooth_equalize(m: QuantGatedDeltaNetDecoderStep, x_seq: torch.Tensor, alpha: float = 0.5) -> None:
    """SmoothQuant / AWQ-style per-channel equalization, folded exactly into
    existing parameters (no new operation in the graph or the hardware): an
    activation channel is divided by s and the weights consuming it are
    multiplied by s, trading the activation's outlier channels against the
    weights' column ranges so both quantize better per tensor.

      input_layernorm gamma        <-> in_proj_qkv/z/a/b columns
      post_attention_layernorm     <-> gate_proj/up_proj columns
      up_proj rows                 <-> down_proj columns (silu(gate)*up is linear in up)
      attn_norm gamma (per d)      <-> out_proj columns (shared over heads)
      in_proj_qkv rows             <-> conv1d channel weights (conv state scales too)

    Run on the float model (quantization disabled) with a representative
    sequence `x_seq` [B, T, hidden], before calibration. The float function is
    unchanged."""
    stats = {}

    def amax(name):
        def hook(mod, inp, out):
            v = inp[0].detach().abs()
            v = v.reshape(-1, v.shape[-1]).amax(0) if name != "conv1d" else v.amax(dim=(0, 2))
            stats[name] = torch.maximum(stats[name], v) if name in stats else v
        return hook

    names = ["in_proj_qkv", "gate_proj", "down_proj", "out_proj", "conv1d"]
    hooks = [getattr(m, n).register_forward_hook(amax(n)) for n in names]
    m.run_sequence(x_seq)
    for h in hooks:
        h.remove()

    def fold_norm(norm: QuantRMSNorm, s: torch.Tensor):
        if norm.gamma_plus_one:
            norm.weight.copy_((1 + norm.weight) / s - 1)
        else:
            norm.weight.div_(s)

    # 1 + 2: RMSNorm gamma <-> following linears' columns
    for norm, linears, key in ((m.input_layernorm, [m.in_proj_qkv, m.in_proj_z, m.in_proj_a, m.in_proj_b], "in_proj_qkv"),
                               (m.post_attention_layernorm, [m.gate_proj, m.up_proj], "gate_proj")):
        w_max = torch.stack([l.weight.abs().amax(0) for l in linears]).amax(0)
        s = _smooth_scale(stats[key], w_max, alpha)
        fold_norm(norm, s)
        for l in linears:
            l.weight.mul_(s)
    # 3: up rows <-> down columns
    s = _smooth_scale(stats["down_proj"], m.down_proj.weight.abs().amax(0), alpha)
    m.up_proj.weight.div_(s[:, None])
    m.down_proj.weight.mul_(s)
    # 4: gated-norm gamma (per head dim, shared by all heads) <-> out_proj columns
    d = m.head_dim
    w_out = m.out_proj.weight.abs().amax(0).reshape(-1, d).amax(0)
    s = _smooth_scale(stats["out_proj"].reshape(-1, d).amax(0), w_out, alpha)
    m.attn_norm.weight.div_(s)
    m.out_proj.weight.mul_(s.repeat(m.value_dim // d))
    # 5: in_proj_qkv rows <-> depthwise conv channels
    s = _smooth_scale(stats["conv1d"], m.conv1d.weight.abs().amax(dim=(1, 2)), alpha)
    m.in_proj_qkv.weight.div_(s[:, None])
    m.conv1d.weight.mul_(s[:, None, None])


# Where the text model's weights live: the multimodal checkpoints
# (Qwen3_5ForConditionalGeneration) nest it under `model.language_model.`, a
# text-only Qwen3_5ForCausalLM uses `model.`.
_TEXT_PREFIXES = ("model.language_model.", "model.")


def qwen3_5_text_prefix(path: str) -> str:
    """`model.language_model.` or `model.`, whichever the checkpoint uses."""
    from safetensors import safe_open
    with safe_open(path, "pt") as f:
        keys = list(f.keys())
    for p in _TEXT_PREFIXES:
        if any(k.startswith(p + "layers.") for k in keys):
            return p
    raise ValueError(f"{path}: no Qwen3.5 decoder layers found")


def qwen3_5_layer_weights(path: str, layer_idx: int = 0) -> Dict[str, torch.Tensor]:
    """Float32 weights of one decoder layer from a Qwen3.5 safetensors file."""
    from safetensors import safe_open
    prefix = f"{qwen3_5_text_prefix(path)}layers.{layer_idx}."
    with safe_open(path, "pt") as f:
        return {k[len(prefix):]: f.get_tensor(k).float() for k in f.keys() if k.startswith(prefix)}


def qwen3_5_embedding(path: str) -> torch.Tensor:
    """Float32 token embedding matrix [vocab, hidden] (= the tied LM head)."""
    from safetensors import safe_open
    with safe_open(path, "pt") as f:
        return f.get_tensor(qwen3_5_text_prefix(path) + "embed_tokens.weight").float()


def qwen3_5_tokenize(model_dir: str, text: str) -> torch.Tensor:
    """Token ids of `text` with the checkpoint's tokenizer (tokenizer.json if
    present, else transformers' AutoTokenizer, e.g. a ByT5-style byte tokenizer)."""
    import os
    path = os.path.join(model_dir, "tokenizer.json")
    if os.path.exists(path):
        from tokenizers import Tokenizer
        return torch.tensor(Tokenizer.from_file(path).encode(text).ids)
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(model_dir)
    return torch.tensor(tok.encode(text, add_special_tokens=False))


def load_qwen3_5_layer(path: str, layer_idx: int = 0, **kwargs) -> QuantGatedDeltaNetDecoderStep:
    """Build the fixed-point step module for a linear-attention layer of a
    Qwen3.5 checkpoint (hidden 1024 / 16 heads of 128 / MLP 3584 for 0.8B)."""
    w = qwen3_5_layer_weights(path, layer_idx)
    if "linear_attn.A_log" not in w:
        raise ValueError(f"layer {layer_idx} is not a linear-attention (Gated DeltaNet) layer")
    nh = w["linear_attn.A_log"].numel()
    d = w["linear_attn.norm.weight"].numel()
    hidden = w["input_layernorm.weight"].numel()
    m = QuantGatedDeltaNetDecoderStep(
        hidden_size=hidden, num_heads=nh, head_dim=d,
        conv_kernel=w["linear_attn.conv1d.weight"].shape[-1],
        intermediate_size=w["mlp.gate_proj.weight"].shape[0], **kwargs)
    with torch.no_grad():
        m.input_layernorm.weight.copy_(w["input_layernorm.weight"])
        m.post_attention_layernorm.weight.copy_(w["post_attention_layernorm.weight"])
        for name in ("in_proj_qkv", "in_proj_z", "in_proj_b", "in_proj_a", "out_proj"):
            getattr(m, name).weight.copy_(w[f"linear_attn.{name}.weight"])
        m.conv1d.weight.copy_(w["linear_attn.conv1d.weight"])
        m.in_proj_a.bias.copy_(w["linear_attn.dt_bias"])
        m.decay_proj.weight.copy_(torch.diag(-w["linear_attn.A_log"].exp()))
        m.attn_norm.weight.copy_(w["linear_attn.norm.weight"])
        for name in ("gate_proj", "up_proj", "down_proj"):
            getattr(m, name).weight.copy_(w[f"mlp.{name}.weight"])
    m.fold_hadamard()
    return m
