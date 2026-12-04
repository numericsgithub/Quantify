"""
Cut an exported Quantify ONNX graph into smaller standalone pieces, e.g. to
bring up a code generator one piece at a time.

Every cut tensor should be the output of a quantize node, so the format of
everything that crosses a cut is known:

  * piece inputs: an input that comes from an upstream piece gets an exact
    copy of the upstream quantize node right behind it (same attributes), so
    every piece declares the format of each of its inputs itself. The values
    are already on that grid, so the copy changes nothing numerically.
    Inputs of the original graph keep their own quantizers.
  * piece outputs: produced by a quantize node (checked; outputs that only
    reach a quantizer through shape-only ops / Concat are reported with the
    quantizer they inherit their format from).

Each piece gets the reference values of its inputs / outputs from one run of
the full model on its embedded dummy input (Quantify's `dummy_input[...]` /
`dummy_output[...]` metadata), the memory-input marks of the inputs it keeps,
shapes on every tensor, and is checked to reproduce the full model's values
bit-exactly.

    pieces = [Piece("01_norm", inputs=["x"], outputs=[T_xq, T_h]), ...]
    results = split_onnx(model, pieces, out_dir, aliases={T_h: "h", ...})
"""

from __future__ import annotations

import base64
import json
import os
from dataclasses import dataclass, field
from typing import Dict, List, Optional

import numpy as np
import onnx
from onnx import helper

from utils.onnx_export import MEMORY_INPUTS_KEY, _embedded_feeds, annotate_shapes

QUANT_OPS = {("Quantify", op) for op in ("FixedPointQuant", "FloatingPointQuant", "CoefficientQuant", "LNSQuant", "MiniFloatQuant")}
_PASS_THROUGH = {"Reshape", "Squeeze", "Unsqueeze", "Transpose", "Identity", "Split", "Slice", "Concat",
                 "Flatten", "Gather"}


@dataclass
class Piece:
    name: str
    inputs: List[str]
    outputs: List[str]
    description: str = ""
    result: dict = field(default_factory=dict)


def _is_quant(node) -> bool:
    return (node.domain, node.op_type) in QUANT_OPS


def _format(node) -> dict:
    a = {x.name: helper.get_attribute_value(x) for x in node.attribute}
    keys = ("bit_width", "lsb", "signed", "narrow_range", "rounding_mode", "min_value", "max_value")
    out = {k: (v.decode() if isinstance(v, bytes) else v) for k, v in a.items() if k in keys}
    out["quantizer"] = node.name
    return out


def format_of(graph: onnx.GraphProto, tensor: str) -> Optional[dict]:
    """Format of `tensor`: its producing quantize node, or the quantize node it
    inherits from through shape-only ops / Concat (`via` lists those ops).
    None if no quantizer is found (or the Concat inputs disagree)."""
    producer = {o: n for n in graph.node for o in n.output}
    n, via = producer.get(tensor), []
    while n is not None and not _is_quant(n) and not n.domain and n.op_type in _PASS_THROUGH:
        via.append(n.op_type)
        if n.op_type == "Concat":
            fmts = [format_of(graph, i) for i in n.input]
            if not fmts or any(f is None for f in fmts):
                return None
            core = [{k: v for k, v in f.items() if k not in ("quantizer", "via")} for f in fmts]
            if any(c != core[0] for c in core):
                return None
            f = dict(fmts[0])
            f["via"] = via + f.get("via", [])
            return f
        n = producer.get(n.input[0])
    if n is None or not _is_quant(n):
        return None
    f = _format(n)
    if via:
        f["via"] = via
    return f


def _rename(model: onnx.ModelProto, old: str, new: str) -> None:
    g = model.graph
    for n in g.node:
        for i, x in enumerate(n.input):
            if x == old:
                n.input[i] = new
        for i, x in enumerate(n.output):
            if x == old:
                n.output[i] = new
    for vi in list(g.input) + list(g.output) + list(g.value_info):
        if vi.name == old:
            vi.name = new


def _put_metadata(model: onnx.ModelProto, key: str, arr: np.ndarray) -> None:
    for suffix, value in (("", base64.b64encode(arr.tobytes()).decode()), ("_shape", str(list(arr.shape))),
                          ("_dtype", str(arr.dtype))):
        p = model.metadata_props.add()
        p.key, p.value = key + suffix, value


def split_onnx(model: onnx.ModelProto, pieces: List[Piece], out_dir: str,
               aliases: Optional[Dict[str, str]] = None) -> List[Piece]:
    """Write one `<name>.onnx` per piece into `out_dir` plus `manifest.json`;
    returns the pieces with `.result` filled (formats, shapes, check)."""
    from onnx.reference import ReferenceEvaluator
    from utils.onnx_self_contained import embed_self_contained_functions

    aliases = dict(aliases or {})
    model = annotate_shapes(model)
    g = model.graph
    graph_inputs = {i.name for i in g.input}
    producer = {o: n for n in g.node for o in n.output}
    memory = {}
    for p in model.metadata_props:
        if p.key == MEMORY_INPUTS_KEY:
            memory = json.loads(p.value)

    # reference values of every cut tensor from one run of the full model
    feeds = _embedded_feeds(model)
    cut = sorted({t for pc in pieces for t in pc.inputs + pc.outputs})
    probe = onnx.ModelProto()
    probe.CopyFrom(model)
    del probe.graph.output[:]
    probe.graph.output.extend(helper.make_empty_tensor_value_info(t) for t in cut)
    ref = dict(zip(cut, ReferenceEvaluator(probe).run(None, feeds)))
    ref.update(feeds)

    os.makedirs(out_dir, exist_ok=True)
    extractor = onnx.utils.Extractor(model)
    manifest = []
    for pc in pieces:
        sub = extractor.extract_model(pc.inputs, pc.outputs)
        del sub.opset_import[:]
        sub.opset_import.extend(model.opset_import)
        io_info = {"inputs": [], "outputs": []}
        # inputs from upstream pieces: attach a copy of their quantizer
        for t in pc.inputs:
            if t in graph_inputs:
                fmt = format_of(g, next(n.output[0] for n in g.node if t in n.input and _is_quant(n)))
                io_info["inputs"].append((t, fmt))
                continue
            q = producer.get(t)
            if q is None or not _is_quant(q):
                raise ValueError(f"piece {pc.name}: input {t} is not the output of a quantize node")
            qa = f"{t}__piece_in_q"
            for n in sub.graph.node:
                for i, x in enumerate(n.input):
                    if x == t:
                        n.input[i] = qa
            copy = onnx.NodeProto()
            copy.CopyFrom(q)
            del copy.input[:]
            del copy.output[:]
            copy.input.append(t)
            copy.output.append(qa)
            copy.name = f"/piece_input/{aliases.get(t, t)}/FixedPointQuant"
            sub.graph.node.insert(0, copy)
            io_info["inputs"].append((t, _format(q)))
        for t in pc.outputs:
            fmt = format_of(g, t)
            if fmt is None:
                raise ValueError(f"piece {pc.name}: output {t} has no quantized format")
            io_info["outputs"].append((t, fmt))
        # readable names for cut tensors
        for t in pc.inputs + pc.outputs:
            if t in aliases:
                _rename(sub, t, aliases[t])
                _rename(sub, f"{t}__piece_in_q", f"{aliases[t]}_q")
            elif f"{t}__piece_in_q" in {o for n in sub.graph.node for o in n.output}:
                _rename(sub, f"{t}__piece_in_q", f"{t}_q")
        name = lambda t: aliases.get(t, t)  # noqa: E731
        # memory inputs kept, reference I/O
        kept = {i: s for i, s in memory.items() if i in pc.inputs}
        if kept:
            p = sub.metadata_props.add()
            p.key, p.value = MEMORY_INPUTS_KEY, json.dumps(kept)
        for i, t in enumerate(pc.inputs):
            _put_metadata(sub, "dummy_input" if i == 0 else f"dummy_input[{name(t)}]", np.asarray(ref[t]))
        for i, t in enumerate(pc.outputs):
            _put_metadata(sub, "dummy_output" if i == 0 else f"dummy_output[{name(t)}]", np.asarray(ref[t]))
        embed_self_contained_functions(sub)
        sub = annotate_shapes(sub)
        onnx.checker.check_model(sub)
        path = os.path.join(out_dir, pc.name + ".onnx")
        onnx.save(sub, path)
        # check: the piece reproduces the full model's values exactly
        got = ReferenceEvaluator(sub).run(None, {name(t): np.asarray(ref[t]) for t in pc.inputs})
        exact = all(np.array_equal(a, np.asarray(ref[t])) for a, t in zip(got, pc.outputs))
        ops = sorted({(n.domain + "::" if n.domain else "") + n.op_type for n in sub.graph.node
                      if n.op_type != "Constant"})
        pc.result = {
            "file": os.path.basename(path), "description": pc.description, "bit_exact_vs_full_model": exact,
            "inputs": [{"name": name(t), "shape": list(np.asarray(ref[t]).shape), "format": f,
                        **({"memory_of": kept[t]} if t in kept else {})} for t, f in io_info["inputs"]],
            "outputs": [{"name": name(t), "shape": list(np.asarray(ref[t]).shape), "format": f}
                        for t, f in io_info["outputs"]],
            "nodes": len(sub.graph.node), "ops": ops,
        }
        manifest.append(pc.result)
    with open(os.path.join(out_dir, "manifest.json"), "w") as f:
        json.dump(manifest, f, indent=1, default=str)
    return pieces
