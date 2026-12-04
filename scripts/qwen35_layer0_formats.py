#!/usr/bin/env python
"""Memory vs quality of number formats on a Qwen3.5 Gated-DeltaNet layer.

Starts from the tuned fixed-point layer (formats file from
scripts/qwen35_layer0_tune.py), then swaps groups of quantizers for
block-scaled / LNS / mini-float formats (quantizers/block_scaled.py,
lns_per_tensor.py, minifloat_per_tensor.py) and scores every variant in the
full float model (scripts/qwen35_layer0_bench.py: KL, top-1, perplexity,
update SQNR). Quantizers that feed a hardware QuantRMSNorm stay fixed point
(the integer RMSNorm needs one fixed-point format per tensor).

On-chip memory = stored weights + DeltaNet state + conv window, each
element x bits incl. block-scale overhead.

Usage:
    python scripts/qwen35_layer0_formats.py --model-dir DIR --formats F.json:30dB --out results.jsonl [--only i,j]
    python scripts/qwen35_layer0_formats.py --model-dir QWEN35_0.8B --weight-bits 8 --out r.jsonl --only 0,46
    (no tuned formats: per-tensor quantizers keep their calibrated format at the given widths)
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys
import time

import torch

sys.path.insert(0, os.path.dirname(__file__))
from qwen35_layer0_bench import Bench  # noqa: E402

from models.qwen3_5_gated_deltanet import (calibrate_on_sequence, load_qwen3_5_layer, qwen3_5_embedding,  # noqa: E402
                                           qwen3_5_tokenize)
from quantizers.block_scaled import BlockScaledQuantizer  # noqa: E402
from quantizers.fixedpoint_per_tensor import FixedPointPerTensorQuantizer  # noqa: E402
from quantizers.manager import QuantizerManager  # noqa: E402
from utils.ptq_tuning import fixed_point_quantizers, set_format  # noqa: E402

WEIGHTS = ["in_proj_qkv", "in_proj_z", "in_proj_b", "in_proj_a", "out_proj", "gate_proj", "up_proj", "down_proj"]
STATE = ["ssm_state_quant", "decayed_state_quant"]
# activations that do not feed a QuantRMSNorm (those must stay fixed point)
ACTS = ["qkv_quant", "kv_mem_quant", "delta_quant", "gated_quant", "attn_out_quant", "up_quant",
        "mlp_mul_quant", "down_quant", "z_act.output_quant", "mlp_act.output_quant"]


def block(v, s="pow2:8", b=32, h=1.0):
    return {"value": v, "scale": s, "block": b, "headroom": h}


# name -> {group: format spec}   (group: "weights", "state", "acts", or a single quantizer name)
EXPERIMENTS = {
    "baseline fixed (tuned 30 dB)": {},
    "W MXINT8": {"weights": block("fixed:8")},
    "W MXINT6": {"weights": block("fixed:6")},
    "W MXINT5": {"weights": block("fixed:5")},
    "W MXINT4": {"weights": block("fixed:4")},
    "W MXINT4 b16": {"weights": block("fixed:4", b=16)},
    "W MXINT4 pow2:5": {"weights": block("fixed:4", "pow2:5")},
    "W MXINT4 headroom .875": {"weights": block("fixed:4", h=0.875)},
    "W MXFP4 (E2M1, pow2)": {"weights": block("minifloat:2:1")},
    "W NVFP4-like (E2M1, E4M3 scale, b16)": {"weights": block("minifloat:2:1", "minifloat:4:3:unsigned", 16)},
    "W MXFP6 (E2M3)": {"weights": block("minifloat:2:3")},
    "W block LNS 5b F1": {"weights": block("lns:5:1")},
    "W block LNS 6b F2": {"weights": block("lns:6:2")},
    "S MXINT8 (row scale)": {"state": block("fixed:8")},
    "S MXINT6": {"state": block("fixed:6")},
    "S MXINT4": {"state": block("fixed:4")},
    "S MXINT8 pow2:5": {"state": block("fixed:8", "pow2:5")},
    "A MXINT8": {"acts": block("fixed:8")},
    "A MXINT6": {"acts": block("fixed:6")},
    "W MXINT6 + S MXINT8 + A MXINT8": {"weights": block("fixed:6"), "state": block("fixed:8"), "acts": block("fixed:8")},
    "W MXINT5 + S MXINT8 + A MXINT8": {"weights": block("fixed:5"), "state": block("fixed:8"), "acts": block("fixed:8")},
    "W MXINT4 + S MXINT8 + A MXINT8": {"weights": block("fixed:4"), "state": block("fixed:8"), "acts": block("fixed:8")},
    # --- GPTQ (error-compensated weight rounding) ---
    "GPTQ W MXINT6": {"weights": block("fixed:6"), "gptq": True},
    "GPTQ W MXINT5": {"weights": block("fixed:5"), "gptq": True},
    "GPTQ W MXINT4": {"weights": block("fixed:4"), "gptq": True},
    "GPTQ W MXINT4 headroom .875": {"weights": block("fixed:4", h=0.875), "gptq": True},
    "GPTQ W MXFP4": {"weights": block("minifloat:2:1"), "gptq": True},
    "GPTQ W MXINT4 b16": {"weights": block("fixed:4", b=16), "gptq": True},
    "GPTQ W MXINT5 pow2:5": {"weights": block("fixed:5", "pow2:5"), "gptq": True},
    "GPTQ per-tensor fixed (tuned 30 dB)": {"gptq": True},
    "GPTQ W MXINT5 + S MXINT6 + A MXINT8": {"weights": block("fixed:5"), "state": block("fixed:6"),
                                            "acts": block("fixed:8"), "gptq": True},
    "GPTQ W MXINT4 + S MXINT6 + A MXINT8": {"weights": block("fixed:4"), "state": block("fixed:6"),
                                            "acts": block("fixed:8"), "gptq": True},
    # --- block-32 Walsh-Hadamard rotation in front of every projection ("R") ---
    "A MXINT4": {"acts": block("fixed:4")},
    "R baseline (rotation only, rot outputs 24 b)": {"rotate": True},
    "R W MXINT4": {"rotate": True, "weights": block("fixed:4")},
    "R W MXFP4": {"rotate": True, "weights": block("minifloat:2:1")},
    "R GPTQ W MXINT4": {"rotate": True, "weights": block("fixed:4"), "gptq": True},
    "R A MXINT6": {"rotate": True, "acts": block("fixed:6"), "rot_acts": block("fixed:6")},
    "R A MXINT4": {"rotate": True, "acts": block("fixed:4"), "rot_acts": block("fixed:4")},
    "R A MXINT8": {"rotate": True, "acts": block("fixed:8"), "rot_acts": block("fixed:8")},
    # --- recent-write window for the DeltaNet state (state re-quantized every W tokens) ---
    "S MXINT4 + window 8": {"state": block("fixed:4"), "window": 8},
    "S MXINT4 + window 16": {"state": block("fixed:4"), "window": 16},
    "S MXINT4 + window 32": {"state": block("fixed:4"), "window": 32},
    "S MXINT6 + window 16": {"state": block("fixed:6"), "window": 16},
    "S MXINT3 + window 16": {"state": block("fixed:3"), "window": 16},
    "S MXINT3": {"state": block("fixed:3")},
    # --- FPGA candidate: no training, 19% less memory than per-tensor, same KL ---
    "GPTQ W MXINT6 + S MXINT8 + A MXINT8": {"weights": block("fixed:6"), "state": block("fixed:8"),
                                            "acts": block("fixed:8"), "gptq": True},
}

ROT_ACTS = ["rot_h_quant", "rot_o_quant", "rot_h2_quant", "rot_m_quant"]


def _swap(layer, short: str, spec: dict, quants: dict = None) -> BlockScaledQuantizer:
    """Replace the fixed-point quantizer `short` (fixed_point_quantizers name) by a block-scaled one.
    Pass `quants` (taken before any set_search_done(False)): fixed_point_quantizers
    only lists calibrated quantizers."""
    full = {n: m for n, m in layer.named_modules()}
    target = (quants if quants is not None else fixed_point_quantizers(layer))[short]
    path = next(n for n, m in full.items() if m is target)
    parent_path, attr = path.rsplit(".", 1)
    q = BlockScaledQuantizer(spec["value"], spec["scale"], spec["block"], scale_headroom=spec["headroom"],
                             quantizer_role=target.quantizer_role)
    setattr(full[parent_path], attr, q)
    return q


def memory_bits(layer, window: int = 0) -> dict:
    """Stored bits: weights + recurrent state + conv window."""
    def bits(m):
        if isinstance(m, BlockScaledQuantizer):
            return m.bits_per_element()
        return float(m.bit_width)

    def q_of(module_path):
        mod = dict(layer.named_modules())[module_path]
        return next(m for m in mod.modules() if isinstance(m, (FixedPointPerTensorQuantizer, BlockScaledQuantizer)))
    w = sum(getattr(layer, n).weight.numel() * bits(q_of(f"{n}.weight_quant")) for n in WEIGHTS)
    w += layer.conv1d.weight.numel() * bits(q_of("conv1d.weight_quant"))
    state = layer.num_heads * layer.head_dim * layer.head_dim * bits(q_of("ssm_state_quant"))
    if window:  # buffered rank-1 updates: W x (k [dk] + delta [dv]) per head
        state += window * layer.num_heads * layer.head_dim * (bits(q_of("k_norm.output_quant"))
                                                              + bits(q_of("delta_quant")))
    conv = layer.conv_dim * (layer.conv_kernel - 1) * bits(q_of("qkv_quant"))
    n_w = sum(getattr(layer, n).weight.numel() for n in WEIGHTS) + layer.conv1d.weight.numel()
    return {"weight_kbit": w / 1e3, "state_kbit": state / 1e3, "conv_state_kbit": conv / 1e3,
            "total_kbit": (w + state + conv) / 1e3, "avg_weight_bits": w / n_w}


def build(args, weights_path, formats, swaps):
    QuantizerManager().reset()
    layer = load_qwen3_5_layer(weights_path, 0, token_bits=args.token_bits, weight_bits=args.weight_bits,
                               state_bits=args.state_bits,
                               hadamard_block=32 if swaps.get("rotate") else 0)
    emb = qwen3_5_embedding(weights_path)
    ids = qwen3_5_tokenize(args.model_dir, open(args.calib_text).read())[:args.calib_tokens]
    calibrate_on_sequence(layer, emb[ids][None])
    quants = fixed_point_quantizers(layer)
    for n, (bw, lsb) in formats.items():
        set_format(quants[n], bw, lsb)
    if swaps.get("rotate"):
        # rotated weights W H / block are sqrt(block) x smaller: keep the tuned
        # bit-width, re-calibrate the LSB in the calibration pass below
        for n in WEIGHTS:
            quants[f"{n}.weight_quant"].set_search_done(False)
    use_gptq = bool(swaps.get("gptq"))
    for group, spec in swaps.items():
        if group in ("gptq", "rotate", "window"):
            continue
        names = {"weights": [f"{n}.weight_quant" for n in WEIGHTS], "state": STATE, "acts": ACTS,
                 "rot_acts": ROT_ACTS}.get(group, [group])
        for n in names:
            _swap(layer, n, spec, quants)
    if swaps:  # calibrate the new block quantizers (scale windows) on the same data
        mgr = QuantizerManager()
        with torch.no_grad():
            mgr.disable_quantization()
            layer.eval()
            _, steps = layer.run_sequence(emb[ids][None], collect=True)
            batch = [torch.cat([s[i] for s in steps]) for i in range(3)]
            mgr.enable_quantization()
            layer.train()
            layer(*batch)
            layer.eval()
        if use_gptq:
            gptq_weights(layer, batch)
    return layer


def gptq_weights(layer, batch) -> None:
    """GPTQ every projection with its own weight quantizer, using the inputs
    each Dense layer sees on the calibration steps (all quantizers active)."""
    from utils.gptq import apply_gptq
    inputs, hooks = {}, []
    for n in WEIGHTS:
        hooks.append(getattr(layer, n).register_forward_pre_hook(
            lambda mod, args, n=n: inputs.__setitem__(n, args[0].detach().reshape(-1, args[0].shape[-1]))))
    with torch.no_grad():
        layer(*batch)
    for h in hooks:
        h.remove()
    for n in WEIGHTS:
        lin = getattr(layer, n)
        q = next(m for m in lin.weight_quant.modules()
                 if isinstance(m, (BlockScaledQuantizer, FixedPointPerTensorQuantizer)))
        err = apply_gptq(lin, q, inputs[n])
        print(f"  gptq {n}: rel. output error {err:.4f}", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--formats", default=None,
                    help="tuned per-tensor formats (F.json:<target>); without it every quantizer keeps "
                         "its calibrated format at --token/--weight/--state-bits (e.g. a bigger model)")
    ap.add_argument("--token-bits", type=int, default=24)
    ap.add_argument("--weight-bits", type=int, default=16)
    ap.add_argument("--state-bits", type=int, default=32)
    ap.add_argument("--out", required=True)
    ap.add_argument("--only", default=None, help="comma-separated experiment indices")
    ap.add_argument("--calib-text", default="docs/llm/qat_brevitas_guide.md")
    ap.add_argument("--calib-tokens", type=int, default=512)
    ap.add_argument("--bench-tokens", type=int, default=1024)
    ap.add_argument("--threads", type=int, default=16)
    ap.add_argument("--export", default=None, metavar="DIR",
                    help="also export each built layer (one step, ONNX + Netron copy) to DIR/<index>.onnx")
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    weights_path = sorted(glob.glob(os.path.join(args.model_dir, "*.safetensors")))[0]
    formats = {}
    if args.formats:
        path, _, key = args.formats.partition(":")
        formats = json.load(open(path))
        formats = formats[key]["formats"] if key else formats
    names = list(EXPERIMENTS)
    idx = [int(i) for i in args.only.split(",")] if args.only else range(len(names))
    bench = Bench(args.model_dir, ["docs/llm/importance_analysis.md", "docs/llm/ONNX_CUSTOM_NODE_EXPORT.md"],
                  args.bench_tokens)
    for i in idx:
        name = names[i]
        t0 = time.time()
        layer = build(args, weights_path, formats, EXPERIMENTS[name])
        with torch.no_grad():
            win = int(EXPERIMENTS[name].get("window", 0))
            r = bench.score(lambda x: layer.run_sequence(x, state_window=win))
        r.update(memory_bits(layer, win))
        r.update(name=name, swaps=EXPERIMENTS[name], seconds=time.time() - t0)
        with open(args.out, "a") as f:
            f.write(json.dumps(r) + "\n")
        print(f"[{i}] {name}: KL {r['kl_mean']:.3g} top1 {r['top1_agree']:.4f} ppl {r['perplexity']:.3f} "
              f"upd {r['update_sqnr_db']:.1f} dB | mem {r['total_kbit']:.0f} kbit (w {r['avg_weight_bits']:.2f} b)",
              flush=True)
        if args.export:
            export_step(layer, weights_path, args, os.path.join(args.export, f"qwen35_layer0_exp{i}.onnx"), r)


def _check_embedded_io(path) -> bool:
    """Run the ONNX (reference evaluator) on its embedded dummy input and compare
    every output with the embedded torch output, bit for bit."""
    import ast
    import base64
    import numpy as np
    import onnx
    from onnx.reference import ReferenceEvaluator
    from utils.onnx_export import _embedded_feeds
    m = onnx.load(path)
    props = {p.key: p.value for p in m.metadata_props}
    outs = ReferenceEvaluator(m).run(None, _embedded_feeds(m))
    ok = True
    for i, (o, got) in enumerate(zip(m.graph.output, outs)):
        key = "dummy_output" if i == 0 else f"dummy_output[{o.name}]"
        ref = np.frombuffer(base64.b64decode(props[key]), dtype=np.dtype(props[key + "_dtype"])).reshape(
            ast.literal_eval(props[key + "_shape"]))
        same = np.array_equal(np.asarray(got), ref)
        print(f"  {o.name}: {'bit-exact' if same else f'max diff {np.abs(np.asarray(got) - ref).max():.3g}'}")
        ok &= bool(same)
    return ok


def export_step(layer, weights_path, args, path, report):
    """One-token step with conv window + recurrent state in/out (as qwen35_layer0_export.py).
    The recent-write window is a sequence-level schedule and is not part of the step graph."""
    from utils.onnx_export import export_onnx_with_io, save_for_netron
    os.makedirs(os.path.dirname(path), exist_ok=True)
    emb = qwen3_5_embedding(weights_path)
    ids = qwen3_5_tokenize(args.model_dir, open(args.calib_text).read())[:9]
    x = emb[ids][None]
    conv, ssm = layer.initial_state(1)
    with torch.no_grad():
        for t in range(8):  # realistic non-zero state for the embedded reference I/O
            _, conv, ssm = layer(x[:, t], conv, ssm)
    export_onnx_with_io(
        layer, (x[:, 8], conv, ssm), path,
        input_names=["x", "conv_state", "ssm_state"],
        output_names=["y", "conv_state_out", "ssm_state_out"],
        memory_inputs={"conv_state": "conv_state_out", "ssm_state": "ssm_state_out"},
        # the residual skip from `x` and the dt Softplus are pre-existing layer
        # violations, unrelated to the block quantizers (same as qwen35_layer0_export.py)
        canonical_checks="warn")
    report["onnx_bit_exact"] = _check_embedded_io(path)
    print("ONNX == torch on the embedded reference I/O:", report["onnx_bit_exact"], flush=True)
    netron = save_for_netron(path, os.path.join(os.path.dirname(path), "netron"))
    with open(path[:-5] + ".json", "w") as f:
        json.dump(report, f, indent=1)
    print("exported", path, "and", netron, flush=True)


if __name__ == "__main__":
    main()
