"""
Tests for `models/qwen3_5_gated_deltanet.py`: the fixed-point Qwen3.5 Gated
DeltaNet decoder layer in recurrent (one token per step) form, on a tiny
random configuration (no checkpoint / transformers needed).
"""

import os
import tempfile

import numpy as np
import torch
import torch.nn.functional as F

from models.qwen3_5_gated_deltanet import QuantGatedDeltaNetDecoderStep
from quantizers.manager import QuantizerManager
from tests.onnx_run import run_onnx
from utils.onnx_canonical import check_onnx_graph
from utils.onnx_export import export_onnx_with_io, load_memory_inputs

H, NH, D, K, I = 32, 2, 8, 4, 48


def _model(**kw):
    QuantizerManager().reset()
    torch.manual_seed(0)
    m = QuantGatedDeltaNetDecoderStep(hidden_size=H, num_heads=NH, head_dim=D, conv_kernel=K,
                                      intermediate_size=I, **kw)
    with torch.no_grad():
        for name, p in m.named_parameters():
            if name.endswith("weight") and p.dim() > 1:
                p.normal_(0, 0.2)
        m.input_layernorm.weight.uniform_(-0.2, 0.2)
        m.post_attention_layernorm.weight.uniform_(-0.2, 0.2)
        m.attn_norm.weight.uniform_(0.8, 1.2)
        m.in_proj_a.bias.uniform_(-2, 2)  # = dt_bias
        m.decay_proj.weight.copy_(torch.diag(-torch.empty(NH).uniform_(0.5, 8)))
    return m


def _rms(x, w, eps, plus_one):
    y = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps)
    return y * ((1 + w) if plus_one else w)


def _reference(m, x_seq, eps=1e-6):
    """Float Qwen3.5 linear-attention decoder layer, written from the
    transformers reference (causal conv + recurrent gated delta rule)."""
    T = x_seq.shape[1]
    W = {n: p.detach() for n, p in m.named_parameters()}
    h = _rms(x_seq, W["input_layernorm.weight"], eps, True)
    qkv = h @ W["in_proj_qkv.weight"].T
    conv = F.conv1d(F.pad(qkv.transpose(1, 2), (K - 1, 0)), W["conv1d.weight"], groups=qkv.shape[-1])
    mixed = F.silu(conv).transpose(1, 2)
    q, k, v = torch.split(mixed, [NH * D, NH * D, NH * D], dim=-1)
    q, k, v = (t.reshape(1, T, NH, D) for t in (q, k, v))
    q = q * torch.rsqrt((q * q).sum(-1, keepdim=True) + 1e-6) / D ** 0.5
    k = k * torch.rsqrt((k * k).sum(-1, keepdim=True) + 1e-6)
    beta = torch.sigmoid(h @ W["in_proj_b.weight"].T)
    A = -torch.diagonal(W["decay_proj.weight"])
    g = -A * F.softplus(h @ W["in_proj_a.weight"].T + W["in_proj_a.bias"])
    S = torch.zeros(1, NH, D, D)
    outs = []
    for t in range(T):
        S = S * g[:, t].exp()[..., None, None]
        kv = (S * k[:, t].unsqueeze(-1)).sum(-2)
        delta = (v[:, t] - kv) * beta[:, t].unsqueeze(-1)
        S = S + k[:, t].unsqueeze(-1) * delta.unsqueeze(-2)
        outs.append((S * q[:, t].unsqueeze(-1)).sum(-2))
    core = torch.stack(outs, 1)
    z = (h @ W["in_proj_z.weight"].T).reshape(1, T, NH, D)
    o = (_rms(core, W["attn_norm.weight"], eps, False) * F.silu(z)).reshape(1, T, -1)
    x1 = x_seq + o @ W["out_proj.weight"].T
    h2 = _rms(x1, W["post_attention_layernorm.weight"], eps, True)
    mlp = (F.silu(h2 @ W["gate_proj.weight"].T) * (h2 @ W["up_proj.weight"].T)) @ W["down_proj.weight"].T
    return x1 + mlp


def test_float_path_matches_reference():
    m = _model()
    QuantizerManager().disable_quantization()
    x = torch.randn(1, 12, H)
    with torch.no_grad():
        y = m.eval().run_sequence(x)
    assert torch.allclose(y, _reference(m, x), atol=1e-5, rtol=1e-4)


def _calibrated(**kw):
    m = _model(**kw)
    mgr = QuantizerManager()
    mgr.disable_quantization()
    x = torch.randn(1, 24, H)
    with torch.no_grad():
        _, steps = m.eval().run_sequence(x, collect=True)
        mgr.enable_quantization()
        m.train()
        m(*[torch.cat([s[i] for s in steps]) for i in range(3)])
    return m.eval(), x


def test_fixed_point_close_to_float():
    m, x = _calibrated(token_bits=24, weight_bits=16, state_bits=32)
    with torch.no_grad():
        y = m.run_sequence(x)
    ref = _reference(m, x)
    upd, upd_ref = y - x, ref - x
    assert (upd - upd_ref).norm() / upd_ref.norm() < 0.02


def test_step_export_marks_state_as_memory_and_matches_torch():
    m, x = _calibrated(token_bits=24, weight_bits=16, state_bits=32)
    conv, ssm = m.initial_state(1)
    with torch.no_grad():
        for t in range(4):
            _, conv, ssm = m(x[:, t], conv, ssm)
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "step.onnx")
        model = export_onnx_with_io(
            m, (x[:, 4], conv, ssm), path,
            input_names=["x", "conv_state", "ssm_state"],
            output_names=["y", "conv_state_out", "ssm_state_out"],
            memory_inputs={"conv_state": "conv_state_out", "ssm_state": "ssm_state_out"},
            canonical_checks="warn")
        ops = [n.op_type for n in model.graph.node]
        assert ops.count("RMSNorm") == 5
        violations, _ = check_onnx_graph(model)
        assert not [v for v in violations if "double-quant" in v], violations
        assert load_memory_inputs(model) == {"conv_state": "conv_state_out", "ssm_state": "ssm_state_out"}
        out = run_onnx(path, {"x": x[:, 4].double().numpy(), "conv_state": conv.double().numpy(),
                              "ssm_state": ssm.double().numpy()})
    # The export runs in float64 (pitfall #27); compare against torch in float64.
    with torch.no_grad():
        expected = [t.numpy() for t in m.double()(x[:, 4].double(), conv.double(), ssm.double())]
    for o, e in zip(out, expected):
        assert np.allclose(o, e, rtol=0, atol=1e-9), float(np.abs(o - e).max())


def test_decay_scale_is_a_diagonal_dense_layer():
    m, x = _calibrated(token_bits=24, weight_bits=16, state_bits=32)
    w = m.decay_proj.weight
    assert torch.equal(w, torch.diag(torch.diagonal(w)))
    m.train()
    m.run_sequence(x[:, :3]).sum().backward()
    assert torch.equal(w.grad, torch.diag(torch.diagonal(w.grad)))  # off-diagonal gradient masked
    conv, ssm = m.initial_state(1)
    with tempfile.TemporaryDirectory() as d:
        model = export_onnx_with_io(
            m.eval(), (x[:, 0], conv, ssm), os.path.join(d, "s.onnx"),
            input_names=["x", "conv_state", "ssm_state"],
            output_names=["y", "conv_state_out", "ssm_state_out"],
            memory_inputs={"conv_state": "conv_state_out", "ssm_state": "ssm_state_out"},
            canonical_checks="warn")
    producer = {o: n for n in model.graph.node for o in n.output}
    exp = next(n for n in model.graph.node if n.op_type == "Exp")
    dense = producer[exp.input[0]]
    assert dense.op_type == "Dense"
    assert producer[dense.input[0]].op_type == "FixedPointQuant"  # quantized softplus output
    softplus = producer[producer[dense.input[0]].input[0]]
    assert softplus.op_type == "Softplus"
    assert not any(n.op_type == "Neg" for n in model.graph.node)
    # dt_bias is the bias of in_proj_a: Dense(x, W, b) -> dt_quant -> Softplus, no Add
    dt_q = producer[softplus.input[0]]
    assert dt_q.op_type == "FixedPointQuant"
    in_proj_a = producer[dt_q.input[0]]
    assert in_proj_a.op_type == "Dense"
    assert producer[in_proj_a.input[2]].op_type == "FixedPointQuant"  # quantized bias
    # conv delay line: one Split of the state into taps, two Concats (window, next state),
    # all on the time axis; no Slice
    ops = [n.op_type for n in model.graph.node]
    assert "Slice" not in ops
    axis = {n.op_type: [a.i for a in n.attribute if a.name == "axis"] for n in model.graph.node
            if n.op_type in ("Split", "Concat")}
    concats = [n for n in model.graph.node if n.op_type == "Concat"]
    splits = [n for n in model.graph.node if n.op_type == "Split" and producer[n.input[0]].op_type == "FixedPointQuant"
              and "conv_state" in producer[n.input[0]].input[0]]
    assert len(concats) == 2 and len(splits) == 1
    assert all(a.i == 2 for n in concats + splits for a in n.attribute if a.name == "axis")
    assert model.graph.output[1].name == "conv_state_out"
    assert producer["conv_state_out"].op_type == "Concat"
    # no broadcasting: every element-wise op sees identical input shapes
    shape = {vi.name: [dd.dim_value for dd in vi.type.tensor_type.shape.dim]
             for vi in list(model.graph.input) + list(model.graph.value_info) + list(model.graph.output)}
    for n in model.graph.node:
        if n.op_type in ("Mul", "Add", "Sub"):
            shapes = [shape[i] for i in n.input]
            assert all(s == shapes[0] for s in shapes), (n.name, shapes)
