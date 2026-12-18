#!/usr/bin/env python
"""Small ONNX test models for a MatMul with TWO activation inputs
("NonConstantMatMul"): one input, two convs on it, their outputs multiplied
directly -- no Transpose, no Reshape:

    x [1, C_in, L] - Q -+- Conv_a (F_a filters, k_a, stride s_a) - Q - a [1, F_a, L_a] -+
                        +- Conv_b (F_b = L_a filters, k_b, stride s_b) - Q - b [1, L_a, L_b] -+- MatMul - Q - y [1, F_a, L_b]

y[f, j] = sum_i a[f, i] * b[i, j]: conv_b has as many filters as conv_a has
output positions, so its output is a mixing matrix computed from the input
(dynamic-weight / hypernetwork style) that mixes conv_a's positions.
Every tensor is fixed point (Quantify FixedPointQuant), weights per tensor,
no bias, SAME or VALID padding (exact TF-SAME pads). Canonical graph (checks
"raise"), ONNX == torch bit for bit on 8 random inputs.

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
    f_a: int              # conv_a filters; conv_b has F_b = L_a filters
    length: int
    k_a: int = 3
    s_a: int = 1
    pad_a: str = "same"   # "same" or "valid"
    k_b: int = 5
    s_b: int = 2
    act_bits: int = 8
    weight_bits: int = 8
    note: str = ""

    @property
    def l_a(self) -> int:
        if self.pad_a == "same":
            return -(-self.length // self.s_a)
        return (self.length - self.k_a) // self.s_a + 1

    @property
    def f_b(self) -> int:
        return self.l_a


EXAMPLES = [
    Example("matmul_s1_fa4_fb8", 4, 4, 8, note="small: conv_a 4 filters, conv_b 8 filters"),
    Example("matmul_s2_fa16_fb32", 16, 16, 32, note="4x: 16 / 32 filters"),
    Example("matmul_s3_fa64_fb128", 64, 64, 128, note="16x: 64 / 128 filters"),
    # realistic but irregular
    Example("matmul_weird_c3_fa10_fb20", 3, 10, 20,
            note="3 input channels (RGB-like), 10 / 20 filters"),
    Example("matmul_weird_c12_fa44_fb36_s3", 12, 44, 36, k_b=7, s_b=3, act_bits=10, weight_bits=6,
            note="44 / 36 filters, stride 3 with kernel 7, 10-bit activations, 6-bit weights"),
    Example("matmul_weird_c6_fa24_fb24_l25", 6, 24, 25, k_a=2, pad_a="valid", k_b=4, s_b=2, act_bits=12,
            note="odd length 25: conv_a kernel 2 VALID (-> 24), conv_b even kernel 4 at stride 2 SAME "
                 "(asymmetric pads, -> 13), 12-bit activations"),
]


class NonConstantMatMul(nn.Module):
    def __init__(self, e: Example):
        super().__init__()

        def act():
            return qnn.QuantIdentity(act_quant=FixedPointPerTensorActivationQuant, bit_width=e.act_bits,
                                     return_quant_tensor=False)

        def conv(filters, k, s, pad):
            return QuantConv1d(e.c_in, filters, k, stride=s, padding="same" if pad == "same" else 0, bias=False,
                               weight_quant=FixedPointPerTensorWeightQuant, weight_bit_width=e.weight_bits,
                               return_quant_tensor=False)

        self.in_quant = act()
        self.conv_a = conv(e.f_a, e.k_a, e.s_a, e.pad_a)
        self.conv_b = conv(e.f_b, e.k_b, e.s_b, "same")
        self.a_quant, self.b_quant, self.out_quant = act(), act(), act()

    def forward(self, x):
        x = self.in_quant(x)
        a = self.a_quant(self.conv_a(x))      # [1, F_a, L_a]
        b = self.b_quant(self.conv_b(x))      # [1, L_a, L_b]
        return self.out_quant(torch.matmul(a, b))  # [1, F_a, L_b]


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
    l_b = shp(model.graph.output[0])[2]
    report = {**asdict(e), "f_b": e.f_b, "l_a": e.l_a, "l_b": l_b,
              "input": shp(model.graph.input[0]), "output": shp(model.graph.output[0]),
              "convs": convs, "conv_weights": sum(p.numel() for p in m.parameters()),
              "matmul": f"[1,{e.f_a},{e.l_a}] x [1,{e.l_a},{l_b}]",
              "matmul_macs": e.f_a * e.l_a * l_b,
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
