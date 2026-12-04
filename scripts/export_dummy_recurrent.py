#!/usr/bin/env python
"""Tiny recurrent dummy model for code-generator development.

    h_out = Q_state( Dense_x(Q_in(x)) + Dense_h(Q_state(h_in)) )

x: [1, 2], h: [1, 2], two 2x2 weight matrices (no bias, no activation), all
8-bit fixed point. `h_in` is marked as a memory input fed by `h_out`
(`export_onnx_with_io(memory_inputs=...)`). `h_in` and `h_out` share one
quantizer, so the state register has one format. Graph: FixedPointQuant,
Quantify::Dense, Add.

Usage:
    python scripts/export_dummy_recurrent.py --out dummy_recurrent.onnx
"""
import argparse

import brevitas.nn as qnn
import numpy as np
import torch
import torch.nn as nn

from quantizers import FixedPointPerTensorActivationQuant, FixedPointPerTensorWeightQuant
from quantizers.manager import QuantizerManager
from utils.onnx_export import export_onnx_with_io, load_memory_inputs


class DummyRecurrent(nn.Module):
    def __init__(self, n_in: int = 2, n_hidden: int = 2, bits: int = 8):
        super().__init__()
        act = dict(act_quant=FixedPointPerTensorActivationQuant, bit_width=bits, return_quant_tensor=False)
        lin = dict(bias=False, weight_quant=FixedPointPerTensorWeightQuant, weight_bit_width=bits,
                   return_quant_tensor=False)
        self.in_quant = qnn.QuantIdentity(**act)
        self.state_quant = qnn.QuantIdentity(**act)  # h_in and h_out: one format
        self.fc_x = qnn.QuantLinear(n_in, n_hidden, **lin)
        self.fc_h = qnn.QuantLinear(n_hidden, n_hidden, **lin)

    def forward(self, x, h_in):
        return self.state_quant(self.fc_x(self.in_quant(x)) + self.fc_h(self.state_quant(h_in)))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    QuantizerManager().reset()
    torch.manual_seed(0)
    m = DummyRecurrent()
    with torch.no_grad():
        m.fc_x.weight.copy_(torch.tensor([[0.5, -0.25], [0.75, 0.125]]))
        m.fc_h.weight.copy_(torch.tensor([[0.5, 0.25], [-0.25, 0.5]]))  # stable: |eig| < 1

    # calibrate on the inputs of every step of a float run
    xs = torch.randn(64, 1, 2)
    mgr = QuantizerManager()
    mgr.disable_quantization()
    m.eval()
    h, hs = torch.zeros(1, 2), []
    with torch.no_grad():
        for x in xs:
            hs.append(h)
            h = m(x, h)
        mgr.enable_quantization()
        m.train()
        m(xs.reshape(-1, 2), torch.cat(hs))
    m.eval()

    with torch.no_grad():
        h = torch.zeros(1, 2)
        for x in xs[:3]:
            h = m(x, h)
    model = export_onnx_with_io(m, (xs[3], h), args.out, input_names=["x", "h_in"],
                                output_names=["h_out"], memory_inputs={"h_in": "h_out"})
    print("nodes:", [f"{n.domain + '::' if n.domain else ''}{n.op_type}" for n in model.graph.node])
    print("memory inputs:", load_memory_inputs(model))

    # check: run 5 steps in ONNX, feeding h_out back as h_in
    from onnx.reference import ReferenceEvaluator
    sess = ReferenceEvaluator(model)
    h_onnx, h_torch = np.zeros((1, 2)), torch.zeros(1, 2, dtype=torch.float64)
    m.double()
    for x in xs[:5].double():
        (h_onnx,) = sess.run(None, {"x": x.numpy(), "h_in": h_onnx})
        with torch.no_grad():
            h_torch = m(x, h_torch)
        assert np.array_equal(h_onnx, h_torch.numpy()), (h_onnx, h_torch)
    print("5 recurrent steps: ONNX == torch, last h =", h_onnx)


if __name__ == "__main__":
    main()
