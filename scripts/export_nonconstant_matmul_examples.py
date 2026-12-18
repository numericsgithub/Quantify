#!/usr/bin/env python
"""Small ONNX test models for a MatMul with TWO activation inputs
("NonConstantMatMul"): one input, two convs on it, their outputs multiplied.

    x [1, C_in, L] - Q -+- Conv_a (k_a, stride s_a, SAME) - Q - Transpose - a [1, L_a, F] -+
                        +- Conv_b (k_b, stride s_b, SAME) - Q ------------- b [1, F, L_b] -+- MatMul - Q - y [1, L_a, L_b]

y[i, j] = sum_f a[f, i] * b[f, j]: an attention-score-like cross-correlation
of two conv feature maps with different stride / kernel size, contracted
over the F conv channels (so both convs have F filters; the different strides
make the two operands different lengths). Conv1d, so the only glue is the
Transpose of `a` (in a pixel-by-pixel stream, a is [L_a, F] already).
Every tensor is fixed point (Quantify FixedPointQuant), weights per tensor,
no bias. Canonical graph (checks "raise"), ONNX == torch bit for bit on 8
random inputs.

Usage:
    python scripts/export_nonconstant_matmul_examples.py --out-dir DIR [--only NAME ...]
"""
import argparse
import json
import os
from dataclasses import asdict, dataclass

import brevitas.nn as qnn
import numpy as np
import torch
import torch.nn as nn

from quantizers import FixedPointPerTensorActivationQuant, FixedPointPerTensorWeightQuant
from quantizers.layers import QuantConv1d
from quantizers.manager import QuantizerManager
from utils.onnx_export import export_onnx_with_io, save_for_netron


@dataclass
class Example:
    name: str
    c_in: int
    filters: int
    length: int
    k_a: int = 3
    s_a: int = 1
    k_b: int = 5
    s_b: int = 2
    act_bits: int = 8
    weight_bits: int = 8
    note: str = ""


EXAMPLES = [
    Example("matmul_s1_c4_f8_l16", 4, 8, 16, note="small: 4 input channels, 8 filters"),
    Example("matmul_s2_c16_f32_l32", 16, 32, 32, note="4x the filters / channels"),
    Example("matmul_s3_c64_f128_l64", 64, 128, 64, note="16x the filters / channels"),
    # realistic but irregular
    Example("matmul_weird_c3_f10_l20", 3, 10, 20,
            note="3 input channels (RGB-like), 10 filters"),
    Example("matmul_weird_c12_f44_l36_s3", 12, 44, 36, k_a=3, s_a=1, k_b=7, s_b=3, act_bits=10, weight_bits=6,
            note="44 filters, stride 3 with kernel 7, 10-bit activations, 6-bit weights"),
    Example("matmul_weird_c6_f24_l25_k4", 6, 24, 25, k_a=1, s_a=1, k_b=4, s_b=2, act_bits=12, weight_bits=8,
            note="odd length 25 + even kernel 4 at stride 2 (asymmetric SAME pads), pointwise conv_a, "
                 "12-bit activations"),
]


class NonConstantMatMul(nn.Module):
    def __init__(self, e: Example):
        super().__init__()

        def act():
            return qnn.QuantIdentity(act_quant=FixedPointPerTensorActivationQuant, bit_width=e.act_bits,
                                     return_quant_tensor=False)

        def conv(k, s):
            return QuantConv1d(e.c_in, e.filters, k, stride=s, padding="same", bias=False,
                               weight_quant=FixedPointPerTensorWeightQuant, weight_bit_width=e.weight_bits,
                               return_quant_tensor=False)

        self.in_quant = act()
        self.conv_a, self.conv_b = conv(e.k_a, e.s_a), conv(e.k_b, e.s_b)
        self.a_quant, self.b_quant, self.out_quant = act(), act(), act()

    def forward(self, x):
        x = self.in_quant(x)
        a = self.a_quant(self.conv_a(x))      # [1, F, L_a]
        b = self.b_quant(self.conv_b(x))      # [1, F, L_b]
        return self.out_quant(torch.matmul(a.transpose(1, 2), b))  # [1, L_a, L_b]


def export(e: Example, out_dir: str) -> dict:
    QuantizerManager().reset()
    torch.manual_seed(0)
    m = NonConstantMatMul(e)
    xs = torch.randn(32, e.c_in, e.length)
    m.train()
    with torch.no_grad():
        m(xs)  # calibration
    m.eval()
    path = os.path.join(out_dir, e.name + ".onnx")
    model = export_onnx_with_io(m, xs[:1], path, input_names=["x"], output_names=["y"])

    from onnx.reference import ReferenceEvaluator
    sess = ReferenceEvaluator(model)
    m.double()
    exact = True
    with torch.no_grad():
        for i in range(8):
            x = xs[i:i + 1].double()
            exact &= bool(np.array_equal(sess.run(None, {"x": x.numpy()})[0], m(x).numpy()))
    shp = lambda v: [d.dim_value for d in v.type.tensor_type.shape.dim]  # noqa: E731
    convs = {n.name: {a.name: list(a.ints) for a in n.attribute if a.name in ("kernel_shape", "strides", "pads")}
             for n in model.graph.node if n.op_type == "Conv"}
    l_a, l_b = shp(model.graph.output[0])[1:]
    report = {**asdict(e), "input": shp(model.graph.input[0]), "output": shp(model.graph.output[0]),
              "convs": convs, "conv_weights": sum(p.numel() for p in m.parameters()),
              "matmul": f"[1,{l_a},{e.filters}] x [1,{e.filters},{l_b}]",
              "matmul_macs": l_a * l_b * e.filters,
              "ops": [f"{n.domain + '::' if n.domain else ''}{n.op_type}" for n in model.graph.node
                      if n.op_type != "Constant"],
              "onnx_equals_torch_8_inputs": exact, "onnx": path,
              "netron": save_for_netron(path, os.path.join(out_dir, "netron"))}
    with open(os.path.join(out_dir, e.name + ".json"), "w") as f:
        json.dump(report, f, indent=1)
    return report


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--only", nargs="*", default=None, choices=[e.name for e in EXAMPLES])
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    for e in EXAMPLES:
        if args.only and e.name not in args.only:
            continue
        r = export(e, args.out_dir)
        print(f"{e.name:30s} x{r['input']} -> y{r['output']}  convs {r['convs']}  "
              f"MatMul {r['matmul']} ({r['matmul_macs']} MACs)  weights {r['conv_weights']}  "
              f"{e.act_bits}b act / {e.weight_bits}b w  exact={r['onnx_equals_torch_8_inputs']}")
        print(" " * 32 + "ops: " + ", ".join(r["ops"]))


if __name__ == "__main__":
    main()
