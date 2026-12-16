#!/usr/bin/env python
"""Rebuild a tuned fixed-point Qwen3.5 layer and export it.

Repeats the calibration of `scripts/qwen35_layer0_tune.py` (same text, same
widths, same optional equalization -- deterministic), applies a formats file
(`{quantizer: [bit_width, lsb]}`, e.g. one entry of its tuned_results.json),
optionally scores it with `scripts/qwen35_layer0_bench.py`, and writes the
one-step ONNX plus a Netron copy (weights in an external file).

Usage:
    python scripts/qwen35_layer0_export.py --model-dir DIR --formats tuned_results.json:35dB --out OUT [--smooth 0.5] [--bench] [--conv-taps]
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(__file__))

from models.qwen3_5_gated_deltanet import calibrate_on_sequence, load_qwen3_5_layer, smooth_equalize, qwen3_5_embedding, qwen3_5_tokenize  # noqa: E402
from quantizers.manager import QuantizerManager  # noqa: E402
from utils.onnx_export import export_onnx_with_io, save_for_netron  # noqa: E402
from utils.ptq_tuning import fixed_point_quantizers, set_format  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--formats", required=True, help="formats.json or tuned_results.json:<target>")
    ap.add_argument("--out", required=True)
    ap.add_argument("--name", default=None)
    ap.add_argument("--smooth", type=float, default=None)
    ap.add_argument("--calib-text", default="docs/llm/qat_brevitas_guide.md")
    ap.add_argument("--calib-tokens", type=int, default=128)
    ap.add_argument("--bench", action="store_true")
    ap.add_argument("--conv-taps", action="store_true",
                    help="export the causal conv as one depthwise kernel-1 conv per tap + Adds "
                         "(no window Concat in front of a conv; bit-identical, see split_conv_taps)")
    ap.add_argument("--conv-state-features", action="store_true",
                    help="with --conv-taps: conv_state as one pixel [1, (K-1)*C, 1] (Split/Concat on the "
                         "feature axis instead of the time axis)")
    ap.add_argument("--qkv-streams", action="store_true",
                    help="with --conv-taps: q, k, v as separate streams from the input projection on "
                         "(no Split of the conv output; conv_state_q/k/v instead of one conv_state)")
    args = ap.parse_args()
    if args.qkv_streams and (not args.conv_taps or args.conv_state_features):
        ap.error("--qkv-streams needs --conv-taps (without --conv-state-features)")
    torch.set_num_threads(min(64, os.cpu_count() or 1))
    os.makedirs(args.out, exist_ok=True)
    weights = sorted(glob.glob(os.path.join(args.model_dir, "*.safetensors")))[0]

    path, _, key = args.formats.partition(":")
    formats = json.load(open(path))
    if key:
        formats = formats[key]["formats"]

    embed = qwen3_5_embedding(weights)
    ids = qwen3_5_tokenize(args.model_dir, open(args.calib_text).read())[:args.calib_tokens]

    QuantizerManager().reset()
    layer = load_qwen3_5_layer(weights, 0, token_bits=24, weight_bits=16, state_bits=32)
    if args.smooth is not None:
        QuantizerManager().disable_quantization()
        layer.eval()
        smooth_equalize(layer, embed[ids][None], args.smooth)
    calibrate_on_sequence(layer, embed[ids][None])
    quants = fixed_point_quantizers(layer)
    missing = set(formats) ^ set(quants)
    assert not missing, f"formats do not match the layer's quantizers: {sorted(missing)}"
    for n, (bw, lsb) in formats.items():
        set_format(quants[n], bw, lsb)
    if args.conv_taps:
        layer.split_conv_taps(state_on_features=args.conv_state_features)
    if args.qkv_streams:
        layer.split_qkv_streams()

    name = args.name or "qwen35_layer0_tuned"
    report = {"formats": formats}
    if args.bench:
        from qwen35_layer0_bench import Bench
        bench = Bench(args.model_dir, ["docs/llm/importance_analysis.md", "docs/llm/ONNX_CUSTOM_NODE_EXPORT.md"], 512)
        with torch.no_grad():
            report["bench"] = bench.score(lambda x: layer.run_sequence(x))
        print("bench:", report["bench"], flush=True)

    states = layer.initial_state(1)
    x = embed[ids[:9]][None]
    with torch.no_grad():
        for t in range(8):  # a realistic, non-zero state for the embedded reference I/O
            _, *states = layer(x[:, t], *states)
    state_names = (["conv_state_q", "conv_state_k", "conv_state_v"] if args.qkv_streams
                   else ["conv_state"]) + ["ssm_state"]
    path = os.path.join(args.out, name + ".onnx")
    export_onnx_with_io(
        layer, (x[:, 8], *states), path,
        input_names=["x", *state_names],
        output_names=["y", *(n + "_out" for n in state_names)],
        memory_inputs={n: n + "_out" for n in state_names},
        canonical_checks="warn")
    report["onnx"] = path
    report["netron"] = save_for_netron(path, os.path.join(args.out, "netron"))
    json.dump(report, open(os.path.join(args.out, name + ".json"), "w"), indent=1)
    print("exported", path, "and", report["netron"], flush=True)


if __name__ == "__main__":
    main()
