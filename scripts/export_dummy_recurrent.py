#!/usr/bin/env python
"""Tiny recurrent dummy models for code-generator development.

All 8-bit fixed point, tiny Dense layers (no bias, no activation); the hidden
state input `h_in` is marked as a memory input fed by `h_out`
(`export_onnx_with_io(memory_inputs=...)`), and `h_in` / `h_out` share one
quantizer, so the state register has one format. Variants:

  state         x[1,2], h_in[1,2]       -> h_out[1,2]
                h_out = Qs( Dx(Qx(x)) + Dh(Qs(h_in)) )
  state_output  x[1,2], h_in[1,2]       -> y[1,2], h_out[1,2]
                h_out as above, y = Qy( Dy(h_out) )
  multi         x[1,2], h_in[1,2]       -> y1[1,2], y2[1,3], h_out[1,2]
                h_out as above, y1 = Qy1( D1(h_out) ), y2 = Qy2( D2(Qx(x)) )
                (two inputs, three outputs, different widths)

Each export is checked over 5 recurrent steps (h_out fed back as h_in):
ONNX == torch exactly.

Usage:
    python scripts/export_dummy_recurrent.py --out-dir DIR [--variants state state_output multi]
"""
import argparse
import os

import brevitas.nn as qnn
import numpy as np
import torch
import torch.nn as nn

from quantizers import FixedPointPerTensorActivationQuant, FixedPointPerTensorWeightQuant
from quantizers.manager import QuantizerManager
from utils.onnx_export import export_onnx_with_io, load_memory_inputs

BITS = 8


def _act():
    return qnn.QuantIdentity(act_quant=FixedPointPerTensorActivationQuant, bit_width=BITS,
                             return_quant_tensor=False)


def _dense(n_in, n_out):
    return qnn.QuantLinear(n_in, n_out, bias=False, weight_quant=FixedPointPerTensorWeightQuant,
                           weight_bit_width=BITS, return_quant_tensor=False)


class DummyRecurrent(nn.Module):
    """variant: "state", "state_output" or "multi" (see module docstring)."""

    def __init__(self, variant: str = "state"):
        super().__init__()
        self.variant = variant
        self.in_quant = _act()
        self.state_quant = _act()  # h_in and h_out: one format
        self.fc_x = _dense(2, 2)
        self.fc_h = _dense(2, 2)
        if variant in ("state_output", "multi"):
            self.fc_y = _dense(2, 2)
            self.y_quant = _act()
        if variant == "multi":
            self.fc_y2 = _dense(2, 3)
            self.y2_quant = _act()

    def forward(self, x, h_in):
        xq = self.in_quant(x)
        h_out = self.state_quant(self.fc_x(xq) + self.fc_h(self.state_quant(h_in)))
        if self.variant == "state":
            return h_out
        y = self.y_quant(self.fc_y(h_out))
        if self.variant == "state_output":
            return y, h_out
        return y, self.y2_quant(self.fc_y2(xq)), h_out


OUTPUTS = {"state": ["h_out"], "state_output": ["y", "h_out"], "multi": ["y1", "y2", "h_out"]}


def build(variant: str) -> DummyRecurrent:
    QuantizerManager().reset()
    torch.manual_seed(0)
    m = DummyRecurrent(variant)
    with torch.no_grad():
        m.fc_x.weight.copy_(torch.tensor([[0.5, -0.25], [0.75, 0.125]]))
        m.fc_h.weight.copy_(torch.tensor([[0.5, 0.25], [-0.25, 0.5]]))  # stable: |eig| < 1
        if hasattr(m, "fc_y"):
            m.fc_y.weight.copy_(torch.tensor([[1.0, -0.5], [0.25, 0.75]]))
        if hasattr(m, "fc_y2"):
            m.fc_y2.weight.copy_(torch.tensor([[0.5, 0.5], [-1.0, 0.25], [0.125, -0.75]]))

    # calibrate every quantizer on the inputs of all steps of a float run
    xs = torch.randn(64, 1, 2)
    mgr = QuantizerManager()
    mgr.disable_quantization()
    m.eval()
    h, hs = torch.zeros(1, 2), []
    with torch.no_grad():
        for x in xs:
            hs.append(h)
            out = m(x, h)
            h = out[-1] if isinstance(out, tuple) else out
        mgr.enable_quantization()
        m.train()
        m(xs.reshape(-1, 2), torch.cat(hs))
    m.eval()
    m.calib_inputs = xs
    return m


def export_and_check(variant: str, path: str) -> None:
    m = build(variant)
    xs = m.calib_inputs
    names = OUTPUTS[variant]
    with torch.no_grad():
        h = torch.zeros(1, 2)
        for x in xs[:3]:
            out = m(x, h)
            h = out[-1] if isinstance(out, tuple) else out
    model = export_onnx_with_io(m, (xs[3], h), path, input_names=["x", "h_in"], output_names=names,
                                memory_inputs={"h_in": "h_out"})
    print(f"== {variant}: {path}")
    print("  inputs :", [(i.name, [d.dim_value for d in i.type.tensor_type.shape.dim]) for i in model.graph.input])
    print("  outputs:", [(o.name, [d.dim_value for d in o.type.tensor_type.shape.dim]) for o in model.graph.output])
    print("  nodes  :", [f"{n.domain + '::' if n.domain else ''}{n.op_type}" for n in model.graph.node])
    print("  memory :", load_memory_inputs(model))

    from onnx.reference import ReferenceEvaluator
    sess = ReferenceEvaluator(model)
    h_onnx, h_torch = np.zeros((1, 2)), torch.zeros(1, 2, dtype=torch.float64)
    m.double()
    for x in xs[:5].double():
        outs = dict(zip(names, sess.run(None, {"x": x.numpy(), "h_in": h_onnx})))
        with torch.no_grad():
            ref = m(x, h_torch)
        ref = dict(zip(names, ref if isinstance(ref, tuple) else (ref,)))
        for n in names:
            assert np.array_equal(outs[n], ref[n].numpy()), (variant, n, outs[n], ref[n])
        h_onnx, h_torch = outs["h_out"], ref["h_out"]
    print("  5 recurrent steps: ONNX == torch for", names)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--variants", nargs="+", default=list(OUTPUTS), choices=list(OUTPUTS))
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    files = {"state": "dummy_recurrent.onnx", "state_output": "dummy_recurrent_with_output.onnx",
             "multi": "dummy_recurrent_2in_3out.onnx"}
    for v in args.variants:
        export_and_check(v, os.path.join(args.out_dir, files[v]))


if __name__ == "__main__":
    main()
