#!/usr/bin/env python
"""Fewer bits for the fixed-point Qwen3.5 layer: LSB tuning + bit allocation.

1. Build the layer at generous widths and calibrate it on the inputs of every
   step of a float run (one batch).
2. Objective: relative squared error of the layer's update (y - x) against the
   float layer, on a fixed batch of calibration steps (teacher-forced states,
   so one batched forward per evaluation).
3. Tune every quantizer's LSB, measure each quantizer's sensitivity at every
   bit-width (`utils/ptq_tuning.py`), and for each error budget pick the
   bit-widths minimising a hardware cost (weights: bits x elements; per-token
   activations: bits x elements x ACT_COST), re-tune LSBs, and score the
   result recurrently in the full model (`scripts/qwen35_layer0_bench.py`).

Usage:
    python scripts/qwen35_layer0_tune.py --model-dir DIR --out OUT [--targets-db 25 30 35]
"""
from __future__ import annotations

import argparse
import glob
import json
import math
import os
import sys
import time

import torch

sys.path.insert(0, os.path.dirname(__file__))
from qwen35_layer0_bench import Bench  # noqa: E402

from models.qwen3_5_gated_deltanet import load_qwen3_5_layer, smooth_equalize  # noqa: E402
from quantizers.manager import QuantizerManager  # noqa: E402
from utils.ptq_tuning import (  # noqa: E402
    allocate_bits, fixed_point_quantizers, restore, sensitivity_profile, snapshot, tune_lsbs)

ACT_COST = 64.0  # weight of one per-token activation element vs one stored weight
STATE_QUANTS = {"ssm_state_quant", "decayed_state_quant"}  # state memory: costed like stored weights


def log(msg):
    print(time.strftime("%H:%M:%S"), msg, flush=True)


def summarize(layer, quants, n_per_token):
    w_bits, w_n, act = 0.0, 0, {}
    for name, q in quants.items():
        if name.endswith("weight_quant") and "norm" not in name:
            w_bits += q.bit_width * n_per_token[name]
            w_n += n_per_token[name]
        else:
            act[name] = (int(q.bit_width), int(q._lsb_value))
    return {"avg_weight_bits": w_bits / max(w_n, 1), "formats": {n: (int(q.bit_width), int(q._lsb_value))
                                                                for n, q in quants.items()}}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--calib-text", default="docs/llm/qat_brevitas_guide.md")
    ap.add_argument("--calib-tokens", type=int, default=128)
    ap.add_argument("--objective-steps", type=int, default=64, help="steps used for the cost model's shapes")
    ap.add_argument("--objective-texts", nargs="+",
                    default=["docs/llm/BREVITAS_QUANTIZERS_DOCUMENTATION.md", "docs/llm/qat_brevitas_guide.md"])
    ap.add_argument("--objective-seqs", type=int, default=16)
    ap.add_argument("--objective-len", type=int, default=96)
    ap.add_argument("--targets-db", type=float, nargs="+", default=[25, 30, 35, 40])
    ap.add_argument("--bench-tokens", type=int, default=512)
    ap.add_argument("--profile", help="reuse a saved sensitivity profile (json)")
    ap.add_argument("--smooth", type=float, default=None,
                    help="SmoothQuant alpha for smooth_equalize() before calibration (e.g. 0.5)")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    torch.manual_seed(0)
    torch.set_num_threads(min(64, os.cpu_count() or 1))
    weights = sorted(glob.glob(os.path.join(args.model_dir, "*.safetensors")))[0]

    from safetensors import safe_open
    from tokenizers import Tokenizer
    with safe_open(weights, "pt") as f:
        embed = f.get_tensor("model.language_model.embed_tokens.weight").float()
    tok = Tokenizer.from_file(os.path.join(args.model_dir, "tokenizer.json"))
    ids = torch.tensor(tok.encode(open(args.calib_text).read()).ids[:args.calib_tokens])

    QuantizerManager().reset()
    layer = load_qwen3_5_layer(weights, 0, token_bits=24, weight_bits=16, state_bits=32)
    mgr = QuantizerManager()
    mgr.disable_quantization()
    layer.eval()
    if args.smooth is not None:
        smooth_equalize(layer, embed[ids][None], args.smooth)
        log(f"smooth_equalize(alpha={args.smooth})")
    with torch.no_grad():
        _, steps = layer.run_sequence(embed[ids][None], collect=True)
    batch = [torch.cat([s[i] for s in steps]) for i in range(3)]
    pick = torch.linspace(0, len(steps) - 1, args.objective_steps).long()
    obj_in = [t[pick] for t in batch]
    # Recurrent objective: several text segments run token by token from zero
    # state, so error that accumulates in the recurrent state is seen.
    obj_ids = torch.cat([torch.tensor(tok.encode(open(p).read()).ids) for p in args.objective_texts])
    n = args.objective_seqs * args.objective_len
    assert len(obj_ids) >= n, f"objective texts have {len(obj_ids)} tokens, need {n}"
    x_obj = embed[obj_ids[:n]].reshape(args.objective_seqs, args.objective_len, -1)
    with torch.no_grad():
        y_float = layer.run_sequence(x_obj)
    upd_energy = float((y_float - x_obj).pow(2).sum())

    mgr.enable_quantization()
    layer.train()
    with torch.no_grad():
        layer(*batch)
    layer.eval()
    del steps, batch
    log("calibrated")

    # per-token element counts (cost model)
    shapes = {}
    hooks = [m.register_forward_hook(lambda mod, i, o, n=n: shapes.__setitem__(n, o[0].shape if isinstance(o, tuple) else o.shape))
             for n, m in layer.named_modules()]
    quants = fixed_point_quantizers(layer)
    with torch.no_grad():
        layer(*obj_in)
    for h in hooks:
        h.remove()
    n_per_token, cost = {}, {}
    for name, q in quants.items():
        full = next(n for n, m in layer.named_modules() if m is q)
        shp = shapes.get(full)
        numel = math.prod(shp) if shp is not None else 1
        if name.endswith("weight_quant") and shp is not None and "norm" not in name:
            n_per_token[name], cost[name] = numel, float(numel)          # stored weights
        elif name in STATE_QUANTS:
            per = numel / args.objective_steps
            n_per_token[name], cost[name] = per, float(per)              # state memory
        else:
            per = numel / args.objective_steps if shp is not None else 1
            n_per_token[name], cost[name] = per, per * ACT_COST          # per-token datapath
    # gamma / constant quantizers: tiny, count as activations

    def objective():
        with torch.no_grad():
            y = layer.run_sequence(x_obj)
        return float((y - y_float).pow(2).sum()) / upd_energy

    t0 = time.time()
    base = objective()
    log(f"objective at 24/16/32 after calibration: {base:.4g} ({-10 * math.log10(base):.1f} dB), "
        f"{time.time() - t0:.2f}s per evaluation, {len(quants)} quantizers")
    base = tune_lsbs(quants, objective, radius=1, log=log)
    log(f"after LSB tuning: {base:.4g} ({-10 * math.log10(base):.1f} dB)")
    start = snapshot(quants)
    json.dump(start, open(os.path.join(args.out, "formats_24_16_32_tuned.json"), "w"), indent=1)

    if args.profile:
        prof = {n: {int(b): tuple(v) for b, v in p.items()} for n, p in json.load(open(args.profile)).items()}
    else:
        worst = 10 ** (-min(args.targets_db) / 10)
        prof = sensitivity_profile(quants, objective, range(32, 1, -1), radius=0,
                                   stop_above=base + 4 * worst, log=log)
        json.dump(prof, open(os.path.join(args.out, "sensitivity_profile.json"), "w"), indent=1)

    bench = Bench(args.model_dir, ["docs/llm/importance_analysis.md", "docs/llm/ONNX_CUSTOM_NODE_EXPORT.md"],
                  args.bench_tokens)
    results = {}
    for target in sorted(args.targets_db):
        restore(quants, start)
        budget = max(10 ** (-target / 10) - base, 0.0)
        allocate_bits(quants, prof, budget, base, cost, log=log)
        e = tune_lsbs(quants, objective, radius=1, log=None)
        summ = summarize(layer, quants, n_per_token)
        summ["objective_db"] = -10 * math.log10(e)
        summ.update(bench.score(lambda x: layer.run_sequence(x)))
        results[f"{target:g}dB"] = summ
        json.dump(results, open(os.path.join(args.out, "tuned_results.json"), "w"), indent=1)
        log(f"target {target} dB: objective {summ['objective_db']:.1f} dB, avg weight bits "
            f"{summ['avg_weight_bits']:.2f}, KL {summ['kl_mean']:.4g}, ppl {summ['perplexity']:.3f}, "
            f"update SQNR {summ['update_sqnr_db']:.1f} dB")


if __name__ == "__main__":
    main()
