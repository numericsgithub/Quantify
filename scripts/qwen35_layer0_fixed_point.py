#!/usr/bin/env python
"""Fixed-point Qwen3.5 layer 0 (Gated DeltaNet) with Quantify: calibrate,
measure, export.

1. Checks the float path of `QuantGatedDeltaNetDecoderStep` (quantization
   disabled) against the official transformers `Qwen3_5DecoderLayer`.
2. PTQ calibration: runs the float layer token by token over a calibration
   text, collects every step's inputs (token, conv window, recurrent state) and
   feeds them as ONE batch, so every quantizer (including the state's)
   calibrates on the whole trajectory, not on the first token.
3. Runs the fixed-point layer recurrently over a different text and reports
   the error against the float layer, and the full model's perplexity with
   layer 0 replaced by the fixed-point one.
4. Exports one step as ONNX (state in/out marked as memory inputs).

Needs `transformers` with Qwen3.5 support (only for steps 1 and 3) and a
Qwen3.5 checkpoint directory (config.json, tokenizer.json, *.safetensors).

Usage:
    python scripts/qwen35_layer0_fixed_point.py --model-dir /path/Qwen3.5-0.8B --out out/
"""
from __future__ import annotations

import argparse
import dataclasses
import glob
import json
import math
import os
import time

import torch

from models.qwen3_5_gated_deltanet import load_qwen3_5_layer, qwen3_5_layer_weights
from quantizers.manager import QuantizerManager
from utils.onnx_export import export_onnx_with_io


def _tokens(model_dir: str, path: str, n: int) -> torch.Tensor:
    from tokenizers import Tokenizer
    ids = Tokenizer.from_file(os.path.join(model_dir, "tokenizer.json")).encode(open(path).read()).ids
    if len(ids) < n:
        raise ValueError(f"{path} has only {len(ids)} tokens, need {n}")
    return torch.tensor(ids[:n])


def _hf_text_model(model_dir: str, weights: str):
    """Float transformers Qwen3.5 text model with the checkpoint's weights."""
    from safetensors.torch import load_file
    from transformers.models.qwen3_5.configuration_qwen3_5 import Qwen3_5TextConfig
    from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5TextModel
    cfg = json.load(open(os.path.join(model_dir, "config.json")))["text_config"]
    config = Qwen3_5TextConfig(**cfg)
    model = Qwen3_5TextModel(config).float().eval()
    prefix = "model.language_model."
    state = {k[len(prefix):]: v.float() for k, v in load_file(weights).items() if k.startswith(prefix)}
    missing, _ = model.load_state_dict(state, strict=False)
    if missing:
        raise RuntimeError(f"missing weights: {missing[:5]}")
    return model


def _stats(y: torch.Tensor, ref: torch.Tensor, x: torch.Tensor) -> dict:
    """Errors of the layer output and of the layer's own contribution (y - x)."""
    err = (y - ref).double()
    upd, upd_ref = (y - x).double(), (ref - x).double()
    return {
        "rel_rms_output": float(err.norm() / ref.double().norm()),
        "rel_rms_update": float((upd - upd_ref).norm() / upd_ref.norm()),
        "sqnr_update_db": float(20 * math.log10(upd_ref.norm() / (upd - upd_ref).norm())),
        "cosine_update": float(torch.nn.functional.cosine_similarity(
            upd.flatten(), upd_ref.flatten(), dim=0)),
        "max_abs_output_err": float(err.abs().max()),
    }


def _perplexity(model, lm_head: torch.Tensor, ids: torch.Tensor, layer0_override=None) -> float:
    """Next-token perplexity; `layer0_override(x [1,T,H]) -> y` replaces layer 0."""
    handle = None
    if layer0_override is not None:
        handle = model.layers[0].register_forward_hook(
            lambda mod, args, kwargs, out: layer0_override(kwargs.get("hidden_states", args[0] if args else None)),
            with_kwargs=True)
    try:
        with torch.no_grad():
            h = model(input_ids=ids[None]).last_hidden_state[0]
            logits = h @ lm_head.T
            nll = torch.nn.functional.cross_entropy(logits[:-1], ids[1:])
    finally:
        if handle is not None:
            handle.remove()
    return float(nll.exp())


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--layer", type=int, default=0)
    ap.add_argument("--calib-text", default="docs/llm/qat_brevitas_guide.md")
    ap.add_argument("--eval-text", default="docs/llm/importance_analysis.md")
    ap.add_argument("--calib-tokens", type=int, default=256)
    ap.add_argument("--eval-tokens", type=int, default=256)
    ap.add_argument("--token-bits", type=int, default=24)
    ap.add_argument("--weight-bits", type=int, default=16)
    ap.add_argument("--state-bits", type=int, default=32)
    ap.add_argument("--weight-clip-pct", type=float, default=0.0,
                    help="max %% of weights a weight quantizer may clip (Quantify's default is 15)")
    ap.add_argument("--no-export", action="store_true")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    torch.manual_seed(0)
    torch.set_num_threads(min(64, os.cpu_count() or 1))
    weights = sorted(glob.glob(os.path.join(args.model_dir, "*.safetensors")))[0]
    report = {"config": vars(args)}
    t0 = time.time()

    from safetensors import safe_open
    with safe_open(weights, "pt") as f:
        embed = f.get_tensor("model.language_model.embed_tokens.weight").float()
    calib_ids = _tokens(args.model_dir, args.calib_text, args.calib_tokens)
    eval_ids = _tokens(args.model_dir, args.eval_text, args.eval_tokens)
    x_calib, x_eval = embed[calib_ids][None], embed[eval_ids][None]

    QuantizerManager().reset()
    layer = load_qwen3_5_layer(weights, args.layer, token_bits=args.token_bits,
                               weight_bits=args.weight_bits, state_bits=args.state_bits,
                               weight_clip_pct=args.weight_clip_pct)
    mgr = QuantizerManager()

    # 1. float path vs transformers
    hf = _hf_text_model(args.model_dir, weights)
    with torch.no_grad():
        ref_eval = hf.layers[args.layer](x_eval, position_embeddings=None)
        ref_eval = ref_eval[0] if isinstance(ref_eval, tuple) else ref_eval
        mgr.disable_quantization()
        layer.eval()
        y_float = layer.run_sequence(x_eval)
    report["float_vs_transformers"] = _stats(y_float, ref_eval, x_eval)
    print("float path vs transformers:", report["float_vs_transformers"], flush=True)

    # 2. calibration on the whole float trajectory, as one batch
    with torch.no_grad():
        _, steps = layer.run_sequence(x_calib, collect=True)
        xb = torch.cat([s[0] for s in steps])
        cb = torch.cat([s[1] for s in steps])
        sb = torch.cat([s[2] for s in steps])
        mgr.enable_quantization()
        layer.train()
        layer(xb, cb, sb)
        layer.eval()
    del steps, xb, cb, sb
    print(f"calibrated in {time.time() - t0:.0f}s", flush=True)

    # 3. fixed point, recurrent from zero state
    with torch.no_grad():
        y_fixed = layer.run_sequence(x_eval)
    report["fixed_vs_float"] = _stats(y_fixed, ref_eval, x_eval)
    print("fixed point vs float:", report["fixed_vs_float"], flush=True)

    lm_head = embed  # tied embeddings
    ppl_float = _perplexity(hf, lm_head, eval_ids)

    def fixed_layer0(x):
        with torch.no_grad():
            return layer.run_sequence(x)

    ppl_fixed = _perplexity(hf, lm_head, eval_ids, fixed_layer0)
    report["perplexity"] = {"float": ppl_float, "layer0_fixed_point": ppl_fixed}
    print("perplexity:", report["perplexity"], flush=True)

    formats = {}
    for name, mod in layer.named_modules():
        if hasattr(mod, "fixed_point_format"):
            formats[name] = dataclasses.asdict(mod.fixed_point_format())
    report["rmsnorm_formats"] = formats
    tag = f"t{args.token_bits}_w{args.weight_bits}_s{args.state_bits}"
    report_path = os.path.join(args.out, f"report_{tag}.json")
    with open(report_path, "w") as f:
        json.dump(report, f, indent=1)

    # 4. export one step
    if not args.no_export:
        conv0, ssm0 = layer.initial_state(1)
        with torch.no_grad():
            for t in range(8):  # a realistic, non-zero state for the embedded dummy I/O
                _, conv0, ssm0 = layer(x_eval[:, t], conv0, ssm0)
        path = os.path.join(args.out, f"qwen35_layer{args.layer}_{tag}.onnx")
        export_onnx_with_io(
            layer, (x_eval[:, 8], conv0, ssm0), path,
            input_names=["x", "conv_state", "ssm_state"],
            output_names=["y", "conv_state_out", "ssm_state_out"],
            memory_inputs={"conv_state": "conv_state_out", "ssm_state": "ssm_state_out"},
            canonical_checks="warn")
        report["onnx"] = path
        print("exported", path, flush=True)

    report["seconds"] = time.time() - t0
    with open(report_path, "w") as f:
        json.dump(report, f, indent=1)


if __name__ == "__main__":
    main()
