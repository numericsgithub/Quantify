#!/usr/bin/env python
"""Cut only the causal conv (with its delay line) out of an exported Qwen3.5
layer (v4 graph, e.g. from export_tiny_qwen35_layer.py), for hardware tests of
the conv input layout:

    qkv [1, C] -> FixedPointQuant -> Unsqueeze ----------------------------+
    conv_state [1, C, K-1] -> FixedPointQuant -> Split (axis 2) -> taps ---+-> Concat (axis 2) -> Conv (depthwise, k=K)
                                                                           |       -> FixedPointQuant -> conv_out [1, C, 1]
                                          Concat (taps[1:], new; axis 2) <-+-> conv_state_out [1, C, K-1]

The conv input is exactly the full layer's (same nodes, same formats; the qkv
input carries a copy of the layer's qkv quantizer, conv_out is the conv
output after the layer's conv_act input quantizer, i.e. before the SiLU).
utils/onnx_split.py checks the piece bit-exactly against the full model on its
embedded reference I/O and embeds the cut values as the piece's reference I/O.

Usage:
    python scripts/extract_conv_only.py --onnx layer.onnx --out DIR [--name NAME]
"""
import argparse
import json
import os

import onnx

from utils.onnx_export import save_for_netron
from utils.onnx_split import Piece, split_onnx

QKV = "/qkv_quant/act_quant/fused_activation_quant_proxy/tensor_quant/FixedPointQuant_output_0"
CONV_OUT = "/conv_act/input_quant/act_quant/fused_activation_quant_proxy/tensor_quant/FixedPointQuant_output_0"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--onnx", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--name", default=None)
    args = ap.parse_args()
    name = args.name or os.path.basename(args.onnx)[:-5] + "_conv_only"
    piece = Piece(name, [QKV, "conv_state"], [CONV_OUT, "conv_state_out"],
                  "delay line (Split/Concat on axis 2) + depthwise causal conv, output quantized (before SiLU)")
    (pc,) = split_onnx(onnx.load(args.onnx), [piece], args.out, aliases={QKV: "qkv", CONV_OUT: "conv_out"})
    r = pc.result
    r["netron"] = save_for_netron(os.path.join(args.out, name + ".onnx"), os.path.join(args.out, "netron"))
    print(json.dumps(r, indent=1))


if __name__ == "__main__":
    main()
