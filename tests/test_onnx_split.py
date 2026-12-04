"""Tests for utils/onnx_split.py: cutting an exported graph into standalone
pieces with a quantizer on every input and output."""
import json
import os
import tempfile

import brevitas.nn as qnn
import numpy as np
import onnx
import pytest
import torch
import torch.nn as nn

from quantizers import FixedPointPerTensorActivationQuant, FixedPointPerTensorWeightQuant
from quantizers.manager import QuantizerManager
from utils.onnx_export import export_onnx_with_io, load_embedded_io
from utils.onnx_split import Piece, split_onnx


def _q():
    return qnn.QuantIdentity(act_quant=FixedPointPerTensorActivationQuant, bit_width=8, return_quant_tensor=False)


def _d(i, o):
    return qnn.QuantLinear(i, o, bias=False, weight_quant=FixedPointPerTensorWeightQuant, weight_bit_width=8,
                           return_quant_tensor=False)


class Two(nn.Module):
    def __init__(self):
        super().__init__()
        self.q_in, self.fc1, self.q1, self.fc2, self.q2 = _q(), _d(6, 5), _q(), _d(5, 3), _q()

    def forward(self, x):
        return self.q2(self.fc2(self.q1(self.fc1(self.q_in(x)))))


def _export(d):
    QuantizerManager().reset()
    torch.manual_seed(0)
    m = Two()
    x = torch.randn(8, 6)
    m.train()
    with torch.no_grad():
        m(x)
    m.eval()
    path = os.path.join(d, "two.onnx")
    model = export_onnx_with_io(m, x[:1], path, input_names=["x"], output_names=["y"])
    return model


def test_split_two_pieces_bit_exact_with_quantized_io():
    with tempfile.TemporaryDirectory() as d:
        model = _export(d)
        mid = "/q1/act_quant/fused_activation_quant_proxy/tensor_quant/FixedPointQuant_output_0"
        pieces = split_onnx(model, [Piece("a", ["x"], [mid]), Piece("b", [mid], ["y"])],
                            os.path.join(d, "pieces"), aliases={mid: "h"})
        assert all(p.result["bit_exact_vs_full_model"] for p in pieces)
        b = onnx.load(os.path.join(d, "pieces", "b.onnx"))
        first = next(n for n in b.graph.node if "h" in n.input)
        assert first.op_type == "FixedPointQuant"           # input format declared inside the piece
        assert [o.name for o in b.graph.input] == ["h"]
        assert pieces[1].result["inputs"][0]["format"]["bit_width"] == 8
        inp, out = load_embedded_io(b)                       # reference I/O embedded
        assert inp.shape == (1, 5) and out.shape == (1, 3)
        manifest = json.load(open(os.path.join(d, "pieces", "manifest.json")))
        assert [m["file"] for m in manifest] == ["a.onnx", "b.onnx"]


def test_split_rejects_unquantized_cut():
    with tempfile.TemporaryDirectory() as d:
        model = _export(d)
        raw = "/fc1/Dense_output_0"
        with pytest.raises(ValueError, match="quantize"):
            split_onnx(model, [Piece("a", ["x"], [raw]), Piece("b", [raw], ["y"])], os.path.join(d, "p"))
