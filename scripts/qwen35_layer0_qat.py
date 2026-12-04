#!/usr/bin/env python
"""Layer-wise quantization-aware fine-tuning (distillation) of a fixed-point /
block-scaled Qwen3.5 Gated-DeltaNet layer.

Builds a variant exactly like scripts/qwen35_layer0_formats.py (tuned formats +
swapped quantizers, optionally GPTQ-initialised), then trains the float master
weights of the projections so that the QUANTIZED layer reproduces the FLOAT
layer's update y - x on recurrent segments of the calibration texts
(straight-through gradients through every quantizer). Scores before and after
with the same full-model benchmark (held-out texts).

Usage:
    python scripts/qwen35_layer0_qat.py --model-dir DIR --formats F.json:30dB --experiment "GPTQ W MXINT4" \
        --steps 300 --out results.jsonl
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
from qwen35_layer0_formats import EXPERIMENTS, WEIGHTS, build, memory_bits  # noqa: E402

from models.qwen3_5_gated_deltanet import qwen3_5_embedding, qwen3_5_tokenize  # noqa: E402
from quantizers.manager import QuantizerManager  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--formats", required=True)
    ap.add_argument("--experiment", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--steps", type=int, default=300)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--seq-len", type=int, default=64)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--calib-text", default="docs/llm/qat_brevitas_guide.md")
    ap.add_argument("--calib-tokens", type=int, default=512)
    ap.add_argument("--train-texts", nargs="+",
                    default=["docs/llm/qat_brevitas_guide.md", "docs/llm/BREVITAS_QUANTIZERS_DOCUMENTATION.md"])
    ap.add_argument("--bench-tokens", type=int, default=1024)
    ap.add_argument("--threads", type=int, default=20)
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    torch.manual_seed(0)
    weights_path = sorted(glob.glob(os.path.join(args.model_dir, "*.safetensors")))[0]
    path, _, key = args.formats.partition(":")
    formats = json.load(open(path))
    formats = formats[key]["formats"] if key else formats

    layer = build(args, weights_path, formats, EXPERIMENTS[args.experiment])
    bench = Bench(args.model_dir, ["docs/llm/importance_analysis.md", "docs/llm/ONNX_CUSTOM_NODE_EXPORT.md"],
                  args.bench_tokens)
    with torch.no_grad():
        before = bench.score(lambda x: layer.run_sequence(x))
    print(f"before: KL {before['kl_mean']:.3g} top1 {before['top1_agree']:.4f} upd {before['update_sqnr_db']:.1f} dB",
          flush=True)

    # training data: recurrent segments of the calibration texts, float teacher targets
    emb = qwen3_5_embedding(weights_path)
    ids = torch.cat([qwen3_5_tokenize(args.model_dir, open(p).read()) for p in args.train_texts])
    n_seq = len(ids) // args.seq_len
    x_all = emb[ids[:n_seq * args.seq_len]].reshape(n_seq, args.seq_len, -1)
    mgr = QuantizerManager()
    mgr.disable_quantization()
    with torch.no_grad():
        y_all = torch.cat([layer.run_sequence(x_all[i:i + 64]) for i in range(0, n_seq, 64)])
    mgr.enable_quantization()
    upd_energy = (y_all - x_all).pow(2).mean()

    params = [getattr(layer, n).weight for n in WEIGHTS]
    opt = torch.optim.Adam(params, lr=args.lr)
    # linear warmup over the first 10 % (a full-size first Adam step throws the
    # freshly rounded weights far off), then cosine decay
    import math
    warm = max(1, args.steps // 10)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / warm if s < warm else 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, args.steps - warm))))
    val_idx = torch.arange(0, n_seq, max(1, n_seq // 32))[:32]

    def val_loss():
        with torch.no_grad():
            y = layer.run_sequence(x_all[val_idx])
            return float((y - y_all[val_idx]).pow(2).mean() / upd_energy)

    layer.train()
    t0 = time.time()
    print(f"val loss before {val_loss():.4g}", flush=True)
    for step in range(args.steps):
        idx = torch.randint(0, n_seq, (args.batch,))
        y = layer.run_sequence(x_all[idx])
        loss = (y - y_all[idx]).pow(2).mean() / upd_energy
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
        if step % 25 == 0 or step == args.steps - 1:
            print(f"step {step:4d} loss {loss.item():.4g} val {val_loss():.4g} ({time.time() - t0:.0f}s)", flush=True)
    layer.eval()
    with torch.no_grad():
        after = bench.score(lambda x: layer.run_sequence(x))
    print(f"after:  KL {after['kl_mean']:.3g} top1 {after['top1_agree']:.4f} upd {after['update_sqnr_db']:.1f} dB",
          flush=True)
    r = {"name": args.experiment + f" + QAT {args.steps} steps", "before": before, **after,
         **memory_bits(layer), "steps": args.steps, "lr": args.lr, "seconds": time.time() - t0}
    with open(args.out, "a") as f:
        f.write(json.dumps(r) + "\n")


if __name__ == "__main__":
    main()
