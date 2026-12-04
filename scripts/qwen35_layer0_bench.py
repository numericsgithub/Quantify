#!/usr/bin/env python
"""Benchmark quantized versions of one Qwen3.5 decoder layer inside the full
float model.

Every variant replaces ONLY that layer; the rest of the model stays float.
Metrics on held-out text (vs the float model):
  * update SQNR / cosine of the layer's own contribution (y - x),
  * mean KL(float || variant) of the next-token distribution, top-1 agreement,
  * perplexity.

Reference variants: llama.cpp GGUF files (weights dequantized with the `gguf`
package, activations float -- i.e. weight-only) and MLX affine 4/8-bit
(group 64). Quantify variants are built by `scripts/qwen35_layer0_tune.py`.

Usage:
    python scripts/qwen35_layer0_bench.py --model-dir DIR --gguf Q8_0=file.gguf ... --mlx mlx4=dir --out report.json
"""
from __future__ import annotations

import argparse
import copy
import glob
import json
import math
import os
from typing import Callable, Dict, List, Optional

import numpy as np
import torch
import torch.nn.functional as F

# llama.cpp tensor name -> transformers name (layer-relative), Qwen3.5 linear-attention layer
GGUF_NAMES = {
    "attn_qkv.weight": "linear_attn.in_proj_qkv.weight",
    "attn_gate.weight": "linear_attn.in_proj_z.weight",
    "ssm_alpha.weight": "linear_attn.in_proj_a.weight",
    "ssm_beta.weight": "linear_attn.in_proj_b.weight",
    "ssm_out.weight": "linear_attn.out_proj.weight",
    "ffn_gate.weight": "mlp.gate_proj.weight",
    "ffn_up.weight": "mlp.up_proj.weight",
    "ffn_down.weight": "mlp.down_proj.weight",
}
# bits per weight of the llama.cpp block formats
GGUF_BPW = {"F32": 32, "F16": 16, "BF16": 16, "Q8_0": 8.5, "Q6_K": 6.5625, "Q5_K": 5.5, "Q4_K": 4.5,
            "Q3_K": 3.4375, "Q2_K": 2.625, "IQ3_XXS": 3.0625, "IQ4_XS": 4.25, "IQ4_NL": 4.5,
            "Q4_0": 4.5, "Q4_1": 5.0, "Q5_0": 5.5, "Q5_1": 6.0}


def load_text_ids(model_dir: str, paths: List[str], n: int) -> List[torch.Tensor]:
    from models.qwen3_5_gated_deltanet import qwen3_5_tokenize
    return [qwen3_5_tokenize(model_dir, open(p).read())[:n] for p in paths]


def hf_text_model(model_dir: str):
    from safetensors.torch import load_file
    from transformers.models.qwen3_5.configuration_qwen3_5 import Qwen3_5TextConfig
    from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5TextModel
    from models.qwen3_5_gated_deltanet import qwen3_5_text_prefix
    cfg = json.load(open(os.path.join(model_dir, "config.json")))
    cfg = cfg.get("text_config", cfg)  # multimodal checkpoints nest the text config
    model = Qwen3_5TextModel(Qwen3_5TextConfig(**cfg)).float().eval()
    weights = sorted(glob.glob(os.path.join(model_dir, "*.safetensors")))[0]
    prefix = qwen3_5_text_prefix(weights)
    sd = {k[len(prefix):]: v.float() for k, v in load_file(weights).items() if k.startswith(prefix)}
    missing, _ = model.load_state_dict(sd, strict=False)
    assert not missing, missing[:5]
    return model, sd["embed_tokens.weight"]


def gguf_layer_weights(path: str, layer: int):
    """{transformers name: float tensor}, {name: ggml type} for one layer."""
    from gguf import GGUFReader
    from gguf.quants import dequantize
    r = GGUFReader(path)
    weights, types = {}, {}
    for t in r.tensors:
        prefix = f"blk.{layer}."
        if t.name.startswith(prefix) and t.name[len(prefix):] in GGUF_NAMES:
            name = GGUF_NAMES[t.name[len(prefix):]]
            weights[name] = torch.from_numpy(np.array(dequantize(t.data, t.tensor_type), dtype=np.float32))
            types[name] = t.tensor_type.name
    return weights, types


def mlx_layer_weights(path: str, layer: int, bits: int = 4, group: int = 64):
    """MLX affine quantization: w = scale * q + bias per group along the input dim."""
    from safetensors import safe_open
    out = {}
    prefix = f"language_model.model.layers.{layer}."
    with safe_open(path, "pt") as f:  # "pt": numpy cannot read the bfloat16 scales
        keys = set(f.keys())
        for name in GGUF_NAMES.values():
            base = prefix + name[:-len(".weight")]
            if base + ".scales" not in keys:
                continue
            packed = f.get_tensor(base + ".weight").to(torch.int64).numpy().astype(np.uint32)
            scales = f.get_tensor(base + ".scales").float().numpy()
            biases = f.get_tensor(base + ".biases").float().numpy()
            per = 32 // bits
            q = np.stack([(packed >> (bits * i)) & ((1 << bits) - 1) for i in range(per)], -1)
            q = q.reshape(packed.shape[0], -1).astype(np.float32)
            w = q.reshape(q.shape[0], -1, group) * scales[..., None] + biases[..., None]
            out[name] = torch.from_numpy(w.reshape(q.shape[0], -1))
    return out


class Bench:
    """Float model + held-out sequences; scores a replacement for one layer."""

    def __init__(self, model_dir: str, texts: List[str], n_tokens: int, layer: int = 0):
        self.model, self.embed = hf_text_model(model_dir)
        self.layer = layer
        self.seqs = load_text_ids(model_dir, texts, n_tokens)
        self.ref_logp, self.ref_in, self.ref_out = [], [], []
        for ids in self.seqs:
            cap = {}
            h = self.model.layers[layer].register_forward_hook(
                lambda m, a, kw, o: cap.update(x=kw.get("hidden_states", a[0] if a else None), y=o),
                with_kwargs=True)
            with torch.no_grad():
                self.ref_logp.append(self._logp(ids))
            h.remove()
            self.ref_in.append(cap["x"])
            self.ref_out.append(cap["y"])

    def _logp(self, ids):
        h = self.model(input_ids=ids[None]).last_hidden_state[0]
        return F.log_softmax(h @ self.embed.T, dim=-1)

    def score(self, layer_fn: Callable[[torch.Tensor], torch.Tensor]) -> Dict[str, float]:
        """`layer_fn(x [1, T, H]) -> y [1, T, H]` replaces the layer."""
        kl, top1, nll, n = 0.0, 0.0, 0.0, 0
        err2, upd2, cos_num, cos_a, cos_b = 0.0, 0.0, 0.0, 0.0, 0.0
        for ids, ref_lp, x, y_ref in zip(self.seqs, self.ref_logp, self.ref_in, self.ref_out):
            cache = {}

            def hook(m, a, kw, o):
                xin = kw.get("hidden_states", a[0] if a else None)
                cache["y"] = layer_fn(xin)
                return cache["y"]

            h = self.model.layers[self.layer].register_forward_hook(hook, with_kwargs=True)
            with torch.no_grad():
                lp = self._logp(ids)
            h.remove()
            y = cache["y"]
            du, dr = (y - x).double(), (y_ref - x).double()
            err2 += float((du - dr).pow(2).sum()); upd2 += float(dr.pow(2).sum())
            cos_num += float((du * dr).sum()); cos_a += float(du.pow(2).sum()); cos_b += float(dr.pow(2).sum())
            kl += float((ref_lp.exp() * (ref_lp - lp)).sum())
            top1 += float((ref_lp.argmax(-1) == lp.argmax(-1)).sum())
            nll += float(F.nll_loss(lp[:-1], ids[1:], reduction="sum"))
            n += len(ids)
        n_pred = n - len(self.seqs)
        return {
            "update_sqnr_db": 10 * math.log10(upd2 / max(err2, 1e-300)),
            "update_cosine": cos_num / math.sqrt(cos_a * cos_b),
            "kl_mean": kl / n,
            "top1_agree": top1 / n,
            "perplexity": math.exp(nll / n_pred),
        }

    def float_layer_fn(self, weights: Optional[Dict[str, torch.Tensor]] = None):
        """The transformers layer, optionally with some weights replaced."""
        layer = copy.deepcopy(self.model.layers[self.layer])
        if weights:
            sd = layer.state_dict()
            for k, v in weights.items():
                assert sd[k].shape == v.shape, (k, sd[k].shape, v.shape)
                sd[k] = v
            layer.load_state_dict(sd)

        def fn(x):
            out = layer(x, position_embeddings=None)
            return out[0] if isinstance(out, tuple) else out
        return fn


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--texts", nargs="+", default=["docs/llm/importance_analysis.md",
                                                   "docs/llm/ONNX_CUSTOM_NODE_EXPORT.md"])
    ap.add_argument("--tokens", type=int, default=512)
    ap.add_argument("--layer", type=int, default=0)
    ap.add_argument("--gguf", nargs="*", default=[], help="label=path.gguf")
    ap.add_argument("--mlx", nargs="*", default=[], help="label=path/model.safetensors[:bits]")
    ap.add_argument("--self-quant", nargs="*", default=[],
                    help="llama.cpp block formats (Q8_0, Q5_1, Q5_0, Q4_1, Q4_0) applied to the layer's own "
                         "float weights with gguf-py (for checkpoints without published quantizations)")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    torch.set_num_threads(min(64, os.cpu_count() or 1))
    bench = Bench(args.model_dir, args.texts, args.tokens, args.layer)
    n_w = sum(bench.model.layers[args.layer].state_dict()[k].numel() for k in GGUF_NAMES.values())
    results = {"float": bench.score(bench.float_layer_fn())}
    for spec in args.gguf:
        label, path = spec.split("=", 1)
        w, types = gguf_layer_weights(path, args.layer)
        bpw = sum(GGUF_BPW[types[k]] * w[k].numel() for k in w) / n_w
        r = bench.score(bench.float_layer_fn(w))
        r.update(weight_bits_per_weight=bpw, types=types)
        results[label] = r
        print(label, json.dumps({k: v for k, v in r.items() if k != "types"}), flush=True)
        json.dump(results, open(args.out, "w"), indent=1)
    for qtype in args.self_quant:
        from gguf import GGMLQuantizationType
        from gguf.quants import dequantize, quantize
        sd = bench.model.layers[args.layer].state_dict()
        t = GGMLQuantizationType[qtype]
        w = {k: torch.from_numpy(np.array(dequantize(quantize(sd[k].numpy(), t), t), dtype=np.float32))
             for k in GGUF_NAMES.values()}
        r = bench.score(bench.float_layer_fn(w))
        r.update(weight_bits_per_weight=GGUF_BPW[qtype])
        results[qtype] = r
        print(qtype, json.dumps(r), flush=True)
        json.dump(results, open(args.out, "w"), indent=1)
    for spec in args.mlx:
        label, path = spec.split("=", 1)
        bits = 4
        if ":" in path:
            path, bits = path.rsplit(":", 1)
            bits = int(bits)
        w = mlx_layer_weights(path, args.layer, bits)
        r = bench.score(bench.float_layer_fn(w))
        r.update(weight_bits_per_weight=bits + 2 * 16 / 64)
        results[label] = r
        print(label, json.dumps(r), flush=True)
    json.dump(results, open(args.out, "w"), indent=1)


if __name__ == "__main__":
    main()
