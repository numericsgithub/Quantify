#!/usr/bin/env python
"""Tiny version of the tuned Qwen3.5 layer-0 export (v4 graph) for quick
hardware tests: same graph structure, single-digit sizes.

The weights are SLICED from the real trained layer (first `--hidden` hidden
channels, first `--heads` heads, first `--head-dim` dims per head, first
`--mlp` MLP channels), each Dense rescaled by sqrt(full fan-in / tiny fan-in)
so activations keep the ranges they have in the full layer. Every quantizer gets
the bit width of the tuned full-size layer (`--formats`, e.g.
formats_30dB_v3.json:30dB); the LSBs are calibrated on real token embeddings
(sliced the same way). Exported exactly like scripts/qwen35_layer0_export.py
without flags (= the v4 graph: conv window via Split/Concat on the time axis,
kernel-K depthwise conv, Split of the conv output into q / k / v).

Conv channels = 3 * heads * head_dim (q, k, v), e.g. 2 heads x 2 dims -> 12.

Checked: ONNX == torch, bit for bit, over 6 recurrent steps (states fed back).

Usage:
    python scripts/export_tiny_qwen35_layer.py --model-dir DIR --formats F.json:30dB --out OUT \\
        [--hidden 8 --heads 2 --head-dim 2 --mlp 8] [--name NAME]
"""
import argparse
import glob
import json
import os

import numpy as np
import torch

from models.qwen3_5_gated_deltanet import (QuantGatedDeltaNetDecoderStep, calibrate_on_sequence,
                                           qwen3_5_embedding, qwen3_5_layer_weights, qwen3_5_tokenize)
from quantizers.fixedpoint_per_tensor import FixedPointPerTensorQuantizer
from quantizers.manager import QuantizerManager
from utils.onnx_export import export_onnx_with_io, save_for_netron


def sliced_weights(w: dict, hidden: int, heads: int, head_dim: int, mlp: int, rescale: bool = True) -> dict:
    """First `hidden` / `heads` x `head_dim` / `mlp` channels of a full Qwen3.5 linear-attention layer.

    rescale: multiply every sliced Dense weight by sqrt(full fan-in / tiny fan-in), so its
    outputs keep the variance they have in the full layer (a sum over 8 instead of 192
    inputs is ~5x smaller) -- then the full layer's tuned bit widths fit the tiny one."""
    nh_full = w["linear_attn.A_log"].numel()
    d_full = w["linear_attn.norm.weight"].numel()
    h_full, i_full = w["input_layernorm.weight"].numel(), w["mlp.down_proj.weight"].shape[1]

    def g(n_full, n):  # fan-in correction
        return (n_full / n) ** 0.5 if rescale else 1.0
    gh, gv, gm = g(h_full, hidden), g(nh_full * d_full, heads * head_dim), g(i_full, mlp)
    hd = torch.tensor([h * d_full + j for h in range(heads) for j in range(head_dim)])  # within q / k / v
    qkv = torch.cat([hd + part * nh_full * d_full for part in range(3)])                  # conv / qkv channels
    a = "linear_attn."
    return {
        "input_layernorm.weight": w["input_layernorm.weight"][:hidden],
        "post_attention_layernorm.weight": w["post_attention_layernorm.weight"][:hidden],
        a + "in_proj_qkv.weight": w[a + "in_proj_qkv.weight"][qkv][:, :hidden] * gh,
        a + "in_proj_z.weight": w[a + "in_proj_z.weight"][hd][:, :hidden] * gh,
        a + "in_proj_b.weight": w[a + "in_proj_b.weight"][:heads, :hidden] * gh,
        a + "in_proj_a.weight": w[a + "in_proj_a.weight"][:heads, :hidden] * gh,
        a + "conv1d.weight": w[a + "conv1d.weight"][qkv],
        a + "dt_bias": w[a + "dt_bias"][:heads],
        a + "A_log": w[a + "A_log"][:heads],
        a + "norm.weight": w[a + "norm.weight"][:head_dim],
        a + "out_proj.weight": w[a + "out_proj.weight"][:hidden][:, hd] * gv,
        "mlp.gate_proj.weight": w["mlp.gate_proj.weight"][:mlp, :hidden] * gh,
        "mlp.up_proj.weight": w["mlp.up_proj.weight"][:mlp, :hidden] * gh,
        "mlp.down_proj.weight": w["mlp.down_proj.weight"][:hidden, :mlp] * gm,
    }


def build(w: dict, hidden: int, heads: int, head_dim: int, mlp: int) -> QuantGatedDeltaNetDecoderStep:
    """Same parameter mapping as load_qwen3_5_layer."""
    m = QuantGatedDeltaNetDecoderStep(hidden_size=hidden, num_heads=heads, head_dim=head_dim,
                                      conv_kernel=w["linear_attn.conv1d.weight"].shape[-1],
                                      intermediate_size=mlp, token_bits=24, weight_bits=16, state_bits=32)
    a = "linear_attn."
    with torch.no_grad():
        m.input_layernorm.weight.copy_(w["input_layernorm.weight"])
        m.post_attention_layernorm.weight.copy_(w["post_attention_layernorm.weight"])
        for name in ("in_proj_qkv", "in_proj_z", "in_proj_b", "in_proj_a", "out_proj"):
            getattr(m, name).weight.copy_(w[a + name + ".weight"])
        m.conv1d.weight.copy_(w[a + "conv1d.weight"])
        m.in_proj_a.bias.copy_(w[a + "dt_bias"])
        m.decay_proj.weight.copy_(torch.diag(-w[a + "A_log"].exp()))
        m.attn_norm.weight.copy_(w[a + "norm.weight"])
        for name in ("gate_proj", "up_proj", "down_proj"):
            getattr(m, name).weight.copy_(w["mlp." + name + ".weight"])
    return m


def apply_bit_widths(m, formats: dict) -> int:
    """Bit width of every fixed-point quantizer from the tuned full-size formats (LSB: calibrated)."""
    n = 0
    for name, q in m.named_modules():
        if isinstance(q, FixedPointPerTensorQuantizer):
            short = (name.replace(".act_quant.fused_activation_quant_proxy.tensor_quant", "")
                     .replace(".tensor_quant", ""))
            if short in formats:
                q.bit_width = int(formats[short][0])
                n += 1
    return n


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--formats", required=True, help="tuned full-size formats (bit widths), F.json:<target>")
    ap.add_argument("--out", required=True)
    ap.add_argument("--name", default=None)
    ap.add_argument("--hidden", type=int, default=8)
    ap.add_argument("--heads", type=int, default=2)
    ap.add_argument("--head-dim", type=int, default=2)
    ap.add_argument("--mlp", type=int, default=8)
    ap.add_argument("--calib-text", default="docs/llm/qat_brevitas_guide.md")
    ap.add_argument("--calib-tokens", type=int, default=128)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    weights = sorted(glob.glob(os.path.join(args.model_dir, "*.safetensors")))[0]
    path, _, key = args.formats.partition(":")
    formats = json.load(open(path))
    formats = formats[key]["formats"] if key else formats

    QuantizerManager().reset()
    torch.manual_seed(0)
    m = build(sliced_weights(qwen3_5_layer_weights(weights, 0), args.hidden, args.heads, args.head_dim, args.mlp),
              args.hidden, args.heads, args.head_dim, args.mlp)
    n_fmt = apply_bit_widths(m, formats)
    ids = qwen3_5_tokenize(args.model_dir, open(args.calib_text).read())[:args.calib_tokens]
    x_seq = qwen3_5_embedding(weights)[ids][None, :, :args.hidden]
    calibrate_on_sequence(m, x_seq)

    # quality of the tiny fixed-point layer vs its own float version (sanity only)
    mgr = QuantizerManager()
    with torch.no_grad():
        mgr.disable_quantization()
        y_float = m.run_sequence(x_seq) - x_seq
        mgr.enable_quantization()
        y_fixed = m.run_sequence(x_seq) - x_seq
    sqnr = float(10 * torch.log10(y_float.pow(2).sum() / (y_fixed - y_float).pow(2).sum()))

    name = args.name or f"qwen35_tiny_h{args.hidden}_n{args.heads}_d{args.head_dim}_m{args.mlp}"
    states = m.initial_state(1)
    with torch.no_grad():
        for t in range(8):  # a realistic, non-zero state for the embedded reference I/O
            _, *states = m(x_seq[:, t], *states)
    path = os.path.join(args.out, name + ".onnx")
    model = export_onnx_with_io(
        m, (x_seq[:, 8], *states), path,
        input_names=["x", "conv_state", "ssm_state"],
        output_names=["y", "conv_state_out", "ssm_state_out"],
        memory_inputs={"conv_state": "conv_state_out", "ssm_state": "ssm_state_out"},
        canonical_checks="warn")
    netron = save_for_netron(path, os.path.join(args.out, "netron"))

    # ONNX == torch over 6 recurrent steps
    from onnx.reference import ReferenceEvaluator
    sess = ReferenceEvaluator(model)
    m.double()
    st_t = tuple(s.double() for s in states)
    st_o = tuple(s.double().numpy() for s in states)
    exact = True
    with torch.no_grad():
        for t in range(9, 15):
            x = x_seq[:, t].double()
            ref = m(x, *st_t)
            out = sess.run(None, {"x": x.numpy(), "conv_state": st_o[0], "ssm_state": st_o[1]})
            exact &= all(np.array_equal(o, r.numpy()) for o, r in zip(out, ref))
            st_t, st_o = ref[1:], tuple(out[1:])

    shp = lambda v: [d.dim_value for d in v.type.tensor_type.shape.dim]  # noqa: E731
    report = {
        "sizes": {"hidden": args.hidden, "heads": args.heads, "head_dim": args.head_dim, "mlp": args.mlp,
                  "conv_channels": m.conv_dim, "conv_kernel": m.conv_kernel},
        "inputs": {i.name: shp(i) for i in model.graph.input},
        "outputs": {o.name: shp(o) for o in model.graph.output},
        "weights": sum(p.numel() for p in m.parameters()),
        "bit_widths_from": args.formats, "quantizers_with_tuned_width": n_fmt,
        "update_sqnr_db_vs_float": sqnr, "onnx_equals_torch_6_steps": bool(exact),
        "nodes": len([n for n in model.graph.node if n.op_type != "Constant"]),
        "onnx": path, "netron": netron,
    }
    with open(os.path.join(args.out, name + ".json"), "w") as f:
        json.dump(report, f, indent=1)
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
