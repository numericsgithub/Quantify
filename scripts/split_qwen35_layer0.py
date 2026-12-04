#!/usr/bin/env python
"""Cut an exported Qwen3.5 Gated DeltaNet layer (models/qwen3_5_gated_deltanet.py,
one token per step) into 8 standalone ONNX pieces with utils/onnx_split.py.

Every cut is at a quantizer output; every piece input carries its quantizer,
every output comes from one; each piece reproduces the full model bit-exactly
on the embedded reference I/O. Writes <out>/NN_<piece>.onnx + manifest.json.

Usage:
    python scripts/split_qwen35_layer0.py --onnx layer.onnx --out pieces/
"""
import argparse
import json

import onnx

from utils.onnx_split import Piece, split_onnx


def Q(module: str) -> str:
    """Output tensor of the activation quantizer of `module`."""
    return f"/{module}/act_quant/fused_activation_quant_proxy/tensor_quant/FixedPointQuant_output_0"


T = {
    "x_q": Q("token_quant"),
    "h": Q("input_layernorm/output_quant"),
    "qkv_new": Q("qkv_quant"),
    "z": Q("z_act/output_quant"),
    "beta": "/beta_act/act_quant/fused_activation_quant_proxy/tensor_quant/FixedPointQuant_output_0",
    "dt": Q("dt_quant"),
    "conv_out": Q("conv_act/output_quant"),
    "q": Q("q_norm/output_quant"),
    "k": Q("k_norm/output_quant"),
    "decay": Q("decay_quant"),
    "core": Q("attn_norm/input_quant"),
    "x1": Q("residual1_quant"),
}

PIECES = [
    Piece("01_input_norm", ["x"], [T["x_q"], T["h"]],
          "token quantizer + input RMSNorm (1+gamma); x_q also feeds the first residual"),
    Piece("02_projections", [T["h"]], [T["qkv_new"], T["z"], T["beta"], T["dt"]],
          "Dense in_proj_qkv / in_proj_z (+SiLU) / in_proj_b (+Sigmoid) / in_proj_a (+bias = dt_bias)"),
    Piece("03_conv", [T["qkv_new"], "conv_state"], [T["conv_out"], "conv_state_out"],
          "delay line (Split/Concat on axis 2) + depthwise causal conv (k=4) + SiLU"),
    Piece("04_qk_norm", [T["conv_out"]], [T["q"], T["k"]],
          "split q/k/v, per-head reshape, q RMSNorm (gain 1), k RMSNorm (gain 1/sqrt(dk))"),
    Piece("05_decay_gate", [T["dt"]], [T["decay"]],
          "Softplus -> Dense diag(-A) -> Exp"),
    Piece("06_delta_rule", [T["q"], T["k"], T["conv_out"], T["beta"], T["decay"], "ssm_state"],
          ["ssm_state_out", T["core"]],
          "gated delta rule as MatMuls: decay*S, kv_mem = k S, delta = beta (v - kv_mem), S += k^T delta, core = q S"),
    Piece("07_gated_norm_out_proj", [T["core"], T["z"], T["x_q"]], [T["x1"]],
          "gated RMSNorm (norm(core) * SiLU(z)), out_proj, first residual"),
    Piece("08_mlp", [T["x1"]], ["y"],
          "post-attention RMSNorm (1+gamma), SwiGLU MLP, second residual"),
]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--onnx", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    pieces = split_onnx(onnx.load(args.onnx), PIECES, args.out, aliases={v: k for k, v in T.items()})
    for pc in pieces:
        r = pc.result
        io = lambda xs: ", ".join(  # noqa: E731
            f"{x['name']}{x['shape']} {x['format'].get('bit_width')}b lsb {x['format'].get('lsb')}"
            + (f" (via {'/'.join(x['format']['via'])})" if 'via' in x['format'] else "") for x in xs)
        print(f"{r['file']:28s} exact={r['bit_exact_vs_full_model']} nodes={r['nodes']}\n"
              f"    in : {io(r['inputs'])}\n    out: {io(r['outputs'])}\n    ops: {', '.join(r['ops'])}")


if __name__ == "__main__":
    main()
