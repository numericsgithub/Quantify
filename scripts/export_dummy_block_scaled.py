#!/usr/bin/env python
"""Tiny dummy model with the new FPGA building blocks, for code-generator
bring-up (see docs/llm/research/fpga_mapping.md for the hardware mapping):

    x[1,16] -> FixedPointQuant -> Dense(16->64)
            -> block-scaled activation (MXINT8: 8-bit fixed elements, power-of-two
               block exponent, blocks of 32)
            -> Walsh-Hadamard rotation (Dense with +-1 weights, 2 blocks of 32)
            -> FixedPointQuant
            -> Dense(64->8) with block-scaled weights (MXINT4: 4-bit elements,
               power-of-two exponent per 32 input weights)
            -> FixedPointQuant -> y[1,8]

The block-scaled quantizers export as their decomposition (Reshape -> Abs ->
ReduceMax -> Div -> LNSQuant (power-of-two ceil = shared exponent) -> Div ->
FixedPointQuant -> Mul -> Reshape). Checked: ONNX == torch, canonical graph.

Usage:
    python scripts/export_dummy_block_scaled.py --out dummy_block_scaled.onnx
"""
import argparse

import brevitas.nn as qnn
import numpy as np
import onnx
import torch
import torch.nn as nn

from models.qwen3_5_gated_deltanet import hadamard_matrix
from quantizers import FixedPointPerTensorActivationQuant, FixedPointPerTensorWeightQuant
from quantizers.block_scaled import BlockScaledActivationQuant, BlockScaledWeightQuant
from quantizers.manager import QuantizerManager
from utils.onnx_export import export_onnx_with_io, save_for_netron


class MXInt4Weights(BlockScaledWeightQuant):
    value_quant = "fixed:4"
    scale_quant = "pow2:8"
    block_size = 32


class DummyBlockScaled(nn.Module):
    def __init__(self):
        super().__init__()
        act = dict(act_quant=FixedPointPerTensorActivationQuant, bit_width=12, return_quant_tensor=False)
        self.q_in = qnn.QuantIdentity(**act)
        self.fc1 = qnn.QuantLinear(16, 64, bias=False, weight_quant=FixedPointPerTensorWeightQuant,
                                   weight_bit_width=8, return_quant_tensor=False)
        self.q_block = qnn.QuantIdentity(act_quant=BlockScaledActivationQuant, return_quant_tensor=False)  # MXINT8
        self.rot = qnn.QuantLinear(64, 64, bias=False, weight_quant=FixedPointPerTensorWeightQuant,
                                   weight_bit_width=2, return_quant_tensor=False)
        with torch.no_grad():
            self.rot.weight.copy_(torch.block_diag(hadamard_matrix(32), hadamard_matrix(32)))
        self.q_rot = qnn.QuantIdentity(**act)
        self.fc2 = qnn.QuantLinear(64, 8, bias=False, weight_quant=MXInt4Weights, return_quant_tensor=False)
        self.q_out = qnn.QuantIdentity(**act)

    def forward(self, x):
        h = self.q_block(self.fc1(self.q_in(x)))
        return self.q_out(self.fc2(self.q_rot(self.rot(h))))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    QuantizerManager().reset()
    torch.manual_seed(0)
    m = DummyBlockScaled()
    x = torch.randn(64, 16)
    m.train()
    with torch.no_grad():
        m(x)
    m.eval()
    model = export_onnx_with_io(m, x[:1], args.out, input_names=["x"], output_names=["y"])
    ops = [f"{n.domain + '::' if n.domain else ''}{n.op_type}" for n in model.graph.node if n.op_type != "Constant"]
    print("nodes:", ops)
    from onnx.reference import ReferenceEvaluator
    sess = ReferenceEvaluator(model)  # graph batch is fixed at 1 (block Reshape)
    m.double()
    for i in range(8):
        out = sess.run(None, {"x": x[i:i + 1].double().numpy()})[0]
        with torch.no_grad():
            ref = m(x[i:i + 1].double()).numpy()
        assert np.array_equal(out, ref), (i, float(np.abs(out - ref).max()))
    print("ONNX == torch (bit-exact) on 8 inputs; netron copy:", save_for_netron(args.out, args.out.rsplit("/", 1)[0] + "/netron"))


if __name__ == "__main__":
    main()
