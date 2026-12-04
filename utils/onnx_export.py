"""Centralized ONNX export utilities for Brevitas QAT models.

Provides a unified export function that handles:
- Legacy exporter requirement (`dynamo=False`)
- Custom quantizer state reset (FIFO deque cleanup)
- Dummy input/output embedding (metadata or initializer)
- Canonical-graph checks (uniform Quantify::Dense, VALID/TF-SAME padding only,
  graph input straight into the first layer, Quantify activations only) --
  see utils/onnx_canonical.py
- QCDQ vs QONNX routing helpers
"""

from __future__ import annotations

import ast
import base64
import json
import os
import warnings
from typing import Optional

import numpy as np
import onnx
import torch
from onnx import numpy_helper


def reset_quantizer_states() -> None:
    """
    Reset capture states (FIFO deques) for all custom quantizer autograd.Functions.

    This must be called before every ``torch.onnx.export()`` to prevent state
    leakage between runs or notebooks. Uses lazy imports to avoid circular
    dependencies.
    """
    try:
        from quantizers.fixedpoint_per_tensor import FixedPointQuantFn
        FixedPointQuantFn.reset_capture_state()
    except (ImportError, AttributeError):
        pass

    try:
        from quantizers.coefficient_per_tensor_weights import CoefficientQuantFn
        CoefficientQuantFn.reset_capture_state()
    except (ImportError, AttributeError):
        pass


def _freeze_annealing(model: torch.nn.Module) -> dict:
    """Force every quantizer's annealing_alpha to 1.0 (fully quantized, no
    blend) and return a {quantizer: original_alpha_tensor} snapshot so it can
    be restored with `_restore_annealing`.

    Why this is needed: `BaseQuantizer.forward()` only emits a clean
    quantize-only graph when `annealing_alpha == 1.0`. Any alpha < 1.0 (mid
    QAT-anneal) traces through `AnnealingBlendFn.forward`'s
    `(1-alpha)*x + alpha*quantized` arithmetic instead (it has no `symbolic`
    method), which shows up in the exported ONNX graph as a `Mul` (by alpha)
    then an `Add` (of `(1-alpha)*original_float_weight`) right after the
    `FixedPointQuant` node -- i.e. the exported "quantized" weight is
    actually a float/quantized blend, not the real quantized value. See
    docs/llm/pitfalls/brevitas_pitfalls.md.
    """
    from quantizers.base_quantizer import BaseQuantizer

    saved = {}
    for module in model.modules():
        if isinstance(module, BaseQuantizer):
            saved[module] = module.annealing_alpha.clone()
            module.annealing_alpha.fill_(1.0)
    return saved


def _restore_annealing(saved: dict) -> None:
    for module, alpha in saved.items():
        module.annealing_alpha.copy_(alpha)


def _freeze_uncalibrated(model: torch.nn.Module) -> list:
    """Force every NOT-YET-CALIBRATED quantizer (`search_done=False`) to a
    plain float passthrough for the duration of the export, and return the
    list of quantizers touched so `_unfreeze_uncalibrated` can restore them.

    Why this is needed: `export_onnx_with_io` runs the model through two real
    forward passes outside training -- the `torch.onnx.export()` trace, and a
    `model(dummy_input)` call afterward to embed a reference input/output pair
    (see below). Without this guard, either of those forward passes is
    indistinguishable from a real one to `BaseQuantizer.forward()`: a
    quantizer that hasn't been reached by training yet would run its very
    first calibration search against `dummy_input` -- a meaningless,
    arbitrary tensor (a hardcoded `torch.randn(1, 3, 32, 32)` when
    `training_harness/checkpointing.py::CheckpointManager` doesn't have a
    real batch handy) -- and would also have its gating/annealing state
    advanced as if real training had happened. Since checkpoints are commonly
    saved (with an ONNX export alongside) every epoch, this can trigger a
    quantizer's actual production calibration from export noise the very
    first time an export happens to run after that quantizer's gate would
    otherwise have opened -- see pitfall #19 in
    docs/llm/pitfalls/brevitas_pitfalls.md.

    A plain float passthrough is also the MOST ACCURATE representation of
    such a quantizer in the exported graph: it hasn't started quantizing in
    the real (live) model either, so showing a `Quantify::FixedPointQuant`
    node with a bogus, uncalibrated LSB would be actively misleading.
    """
    from quantizers.base_quantizer import BaseQuantizer

    frozen = []
    for module in model.modules():
        if isinstance(module, BaseQuantizer) and not module.search_done_value:
            module.force_passthrough_for_export = True
            frozen.append(module)
    return frozen


def _unfreeze_uncalibrated(frozen: list) -> None:
    for module in frozen:
        module.force_passthrough_for_export = False


def _suppress_lifecycle_logging(model: torch.nn.Module) -> list:
    """Set `suppress_lifecycle_logging=True` on every quantizer for the
    duration of the export, and return the list touched so
    `_unsuppress_lifecycle_logging` can restore them.

    Why this is needed: even an ALREADY-calibrated quantizer that's still
    mid-anneal gets its `annealing_alpha` temporarily forced to 1.0 by
    `_freeze_annealing` above (needed so the exported graph shows a clean
    quantized value instead of a float/quantized blend). Without this guard,
    that forced alpha=1.0 would trip `BaseQuantizer`'s one-shot
    `annealing complete` log flag during the export's forward pass(es) --
    permanently suppressing the real log message once annealing genuinely
    finishes later in training. See pitfall #19 in
    docs/llm/pitfalls/brevitas_pitfalls.md.
    """
    from quantizers.base_quantizer import BaseQuantizer

    touched = []
    for module in model.modules():
        if isinstance(module, BaseQuantizer):
            module.suppress_lifecycle_logging = True
            touched.append(module)
    return touched


def _unsuppress_lifecycle_logging(touched: list) -> None:
    for module in touched:
        module.suppress_lifecycle_logging = False


def _to_float64(model: torch.nn.Module) -> list:
    """Upcast every floating-point parameter/buffer of `model` to float64 in
    place and return `[(tensor, original_dtype)]` for `_restore_dtypes`.

    float32 -> float64 is exact, so this loses nothing; it only makes the
    exported graph (and the embedded reference I/O) compute in float64.
    """
    saved = []
    for t in list(model.parameters()) + list(model.buffers()):
        if t.is_floating_point() and t.dtype != torch.float64:
            saved.append((t, t.dtype))
            t.data = t.data.double()
    return saved


def _restore_dtypes(saved: list) -> None:
    for t, dtype in saved:
        t.data = t.data.to(dtype)


def _inputs_to_float64(dummy_input):
    if isinstance(dummy_input, (tuple, list)):
        return tuple(_inputs_to_float64(t) for t in dummy_input)
    if torch.is_tensor(dummy_input) and dummy_input.is_floating_point():
        return dummy_input.double()
    return dummy_input


def export_onnx_with_io(
    model: torch.nn.Module,
    dummy_input: torch.Tensor,
    filepath: str,
    embed_mode: str = "metadata",
    opset_version: int = 17,
    custom_opsets: Optional[dict] = None,
    dynamo: bool = False,
    reset_states: bool = True,
    freeze_annealing: bool = True,
    self_contained: bool = True,
    canonical_checks: str = "raise",
    memory_inputs: Optional[dict] = None,
    **export_kwargs,
) -> onnx.ModelProto:
    """
    Export a Brevitas QAT model to ONNX with embedded dummy I/O tensors.

    Everything is always exported in float64: the model's floating-point
    parameters/buffers and ``dummy_input`` are upcast (exactly) for the
    export, so the graph inputs/outputs, initializers and the embedded
    reference I/O are float64 (feed float64 arrays to onnxruntime). The live
    model is restored to its original dtypes afterward. Float attributes of
    standard ops (e.g. ``LeakyRelu.alpha``) are float32 by the ONNX spec.

    Parameters
    ----------
    model : torch.nn.Module
        Trained model (will be set to eval mode automatically).
    dummy_input : torch.Tensor
        Example input tensor used for tracing and stored as reference input.
    filepath : str
        Destination path for the exported .onnx file.
    embed_mode : {"metadata", "initializer"}
        How to embed the tensors:
        - "metadata"    : stored as base64 strings in model.metadata_props
                          (no effect on graph execution, safe for any model).
        - "initializer" : stored as named TensorProto initializers inside the
                          graph (visible in Netron, but keep names unique).
    opset_version : int
        ONNX opset version. Defaults to 17.
    custom_opsets : dict, optional
        Custom opset domains and versions (e.g., ``{"Quantify": 1}``).
    dynamo : bool
        Whether to use the modern dynamo exporter. Defaults to False.
        **Must be False** when using custom ``torch.autograd.Function.symbolic``
        nodes (e.g., FixedPointQuant, SiLUQuant).
    reset_states : bool
        If True, calls ``reset_quantizer_states()`` before export to clear
        FIFO deque buffers used by custom quantizer functions.
    freeze_annealing : bool
        If True (default), every quantizer's ``annealing_alpha`` is forced to
        1.0 for the duration of the export (and the reference forward pass
        used for the embedded dummy I/O), then restored to its original
        value afterward -- even if export raises. Without this, a quantizer
        mid-QAT-anneal (``0.0 < annealing_alpha < 1.0``) exports a
        `FixedPointQuant -> Mul -> Add` blend of the float and quantized
        weight instead of a clean quantized value; see `_freeze_annealing`'s
        docstring and docs/llm/pitfalls/brevitas_pitfalls.md.

        Regardless of this flag, every export also always (a) exports a
        not-yet-calibrated quantizer as a plain float passthrough instead of
        calibrating it against `dummy_input`, and (b) isolates the one-shot
        lifecycle log flags (gate opened / calibration / annealing
        started-complete) from the export's own forward passes -- see
        `_freeze_uncalibrated`/`_suppress_lifecycle_logging` and pitfall #19
        in docs/llm/pitfalls/brevitas_pitfalls.md.
    self_contained : bool
        If True (default), embeds an `onnx.FunctionProto` for every
        `Quantify::*` custom node actually present in the exported graph
        (`utils/onnx_self_contained.py`), implementing its exact math with
        only standard ONNX operators. This makes the file loadable and
        runnable with plain `onnxruntime.InferenceSession` -- no custom op
        registration -- while keeping the custom nodes themselves (for
        graph inspection) exactly as before. See pitfall #22 in
        docs/llm/pitfalls/brevitas_pitfalls.md.
    canonical_checks : {"raise", "warn", "off"}
        What to do when the export is not a canonical graph (see
        `utils/onnx_canonical.py`): a Linear not exported as exactly one
        `Quantify::Dense`; a Conv/Pool whose pads are neither VALID nor
        TF-style SAME (or `ceil_mode=1`); a graph input not feeding straight
        into the first compute layer; a plain activation that has a Quantify
        equivalent, unless it produces a model output. "raise" (default)
        raises `NonCanonicalONNXError` listing every violation -- AFTER the
        file has been written, so the offending graph can still be inspected;
        "warn" emits them as warnings; "off" skips the checks. LayerNorm and
        activations without a Quantify equivalent only ever warn.

        Independently of this flag, every `nn.Linear` is always exported as
        `Quantify::Dense` (patched for the duration of the export only; the
        live model is never modified).
    memory_inputs : dict[str, str], optional
        Marks graph inputs that are really recurrent *memory* (e.g. an LSTM's
        hidden/cell state) rather than external data: ``{input_name:
        source_layer}``, where ``source_layer`` names the layer/output the
        state came from (free-form, e.g. ``"lstm.h_n"``). Execution is
        unchanged; the marking is stored in the model's ``metadata_props``
        under ``"quantify.memory_inputs"`` (JSON) and in the graph input's
        ``doc_string``, and read back with `load_memory_inputs`. Requires
        ``dummy_input`` to be a tuple when the model has several inputs and
        ``input_names=[...]`` (forwarded to ``torch.onnx.export``) so the
        names can be matched. Memory inputs are exempt from the "graph input
        must feed straight into a compute layer" canonical check.
    **export_kwargs
        Extra keyword arguments forwarded verbatim to ``torch.onnx.export``.

    Returns
    -----
    onnx.ModelProto
        The loaded-and-augmented ONNX model (also saved to filepath).
    """
    if custom_opsets is None:
        custom_opsets = {"Quantify": 1}
    if canonical_checks not in ("raise", "warn", "off"):
        raise ValueError(
            f"canonical_checks must be 'raise', 'warn' or 'off', got {canonical_checks!r}"
        )

    memory_inputs = dict(memory_inputs or {})
    if memory_inputs:
        known = list(export_kwargs.get("input_names") or [])
        unknown = sorted(set(memory_inputs) - set(known))
        if unknown:
            raise ValueError(
                f"memory_inputs {unknown} not found in input_names={known}; pass "
                f"input_names=[...] naming every graph input"
            )

    from utils.onnx_canonical import (
        NonCanonicalONNXError,
        activation_module_findings,
        check_onnx_graph,
        dense_constants_to_initializers,
        dense_export,
        find_activation_modules,
        record_forward,
    )

    # 0. Reset quantizer capture states to avoid FIFO deque collisions
    if reset_states:
        reset_quantizer_states()

    # Export requires eval mode (stable BN stats, no annealing-step advance --
    # see the `if self.training:` guard in BaseQuantizer.forward()), but the
    # caller's train/eval mode is restored afterward (even if export raises)
    # so a manual `export_onnx_with_io(...)` call mid-training doesn't leave
    # the model silently running in eval mode for whatever forward pass the
    # caller makes next. Harmless when called from the training harness
    # (every epoch starts with `model.train(is_train)` regardless), but a
    # real footgun for any other caller -- see pitfall #19 in
    # docs/llm/pitfalls/brevitas_pitfalls.md.
    was_training = model.training
    model.eval()

    rejected_acts, warn_acts = (
        find_activation_modules(model) if canonical_checks != "off" else ([], [])
    )

    # 1+2. Export via torch.onnx.export, then compute the reference output
    # used for the embedded dummy I/O -- both done with annealing frozen off
    # (see freeze_annealing docs above) so the graph and the reference output
    # agree and neither leaks a Mul/Add blend of the float weight.
    #
    # Both forward passes below (the trace inside torch.onnx.export, and the
    # dummy_output call) are isolated from training: _freeze_uncalibrated
    # stops either one from calibrating a not-yet-reached quantizer against
    # meaningless dummy data, and _suppress_lifecycle_logging stops the
    # forced annealing_alpha=1.0 above from tripping a premature "annealing
    # complete" log for a quantizer that's really still mid-anneal. See
    # pitfall #19 in docs/llm/pitfalls/brevitas_pitfalls.md.
    # Always export in float64 (graph inputs, weights, every intermediate),
    # so float32 rounding in the ONNX graph can't diverge from a bit-exact
    # hardware implementation. The live model's dtypes are restored below.
    saved_dtypes = _to_float64(model)
    dummy_input = _inputs_to_float64(dummy_input)
    saved_annealing = _freeze_annealing(model) if freeze_annealing else {}
    frozen_uncalibrated = _freeze_uncalibrated(model)
    suppressed_logging = _suppress_lifecycle_logging(model)
    if frozen_uncalibrated:
        names = [
            getattr(q, "display_name", getattr(q, "quant_id", repr(id(q))))
            for q in frozen_uncalibrated
        ]
        print(
            f"[onnx_export] {len(frozen_uncalibrated)} quantizer(s) not yet calibrated in "
            f"the live model -- exported as a plain float passthrough (no quantize node) "
            f"rather than calibrating them against dummy_input: {names}"
        )
    try:
        # Every Linear -> one Quantify::Dense node (any input rank, bias
        # always present) -- patched for the trace only, see dense_export.
        with dense_export(model):
            torch.onnx.export(
                model,
                dummy_input,
                filepath,
                opset_version=opset_version,
                do_constant_folding=True,
                custom_opsets=custom_opsets,
                dynamo=dynamo,
                **export_kwargs,
            )

        # The reference forward pass doubles as the canonical checks'
        # probe: which flagged activation modules produce a model output
        # (those may stay plain), and how many Linear calls the graph must
        # contain as Quantify::Dense nodes.
        watched = [m for _, m, _ in rejected_acts + warn_acts]
        with torch.no_grad(), record_forward(model, watched) as fwd_record:
            dummy_output = (
                model(*dummy_input) if isinstance(dummy_input, (tuple, list)) else model(dummy_input)
            )
    finally:
        _restore_dtypes(saved_dtypes)
        _restore_annealing(saved_annealing)
        _unfreeze_uncalibrated(frozen_uncalibrated)
        _unsuppress_lifecycle_logging(suppressed_logging)
        model.train(was_training)

    # Unwrap QuantTensor (Brevitas) if needed
    if hasattr(dummy_output, "value"):
        dummy_output = dummy_output.value

    if isinstance(dummy_input, (tuple, list)):
        extra_inputs = {
            n: t.detach().cpu().numpy()
            for n, t in zip(export_kwargs.get("input_names", [])[1:], dummy_input[1:])
        }
        dummy_input = dummy_input[0]
    else:
        extra_inputs = {}
    # Several outputs (e.g. a recurrent step returning its new state): the
    # first is the reference output, the others are embedded by output name.
    extra_outputs = {}
    if isinstance(dummy_output, (tuple, list)):
        outs = [getattr(t, "value", t) for t in dummy_output]
        names = list(export_kwargs.get("output_names") or [])
        names += [f"output_{i}" for i in range(len(names), len(outs))]
        extra_outputs = {n: t.detach().cpu().numpy() for n, t in zip(names[1:], outs[1:])}
        dummy_output = outs[0]
    dummy_input_np = dummy_input.detach().cpu().numpy()
    dummy_output_np = dummy_output.detach().cpu().numpy()

    # 3. Embed into the ONNX model
    onnx_model = onnx.load(filepath)
    dense_constants_to_initializers(onnx_model)

    if self_contained:
        from utils.onnx_self_contained import embed_self_contained_functions
        embed_self_contained_functions(onnx_model)

    if embed_mode == "metadata":
        _embed_as_metadata(onnx_model, dummy_input_np, dummy_output_np)
        for n, arr in extra_inputs.items():
            _embed_as_metadata_extra(onnx_model, n, arr)
        for n, arr in extra_outputs.items():
            _embed_as_metadata_extra(onnx_model, n, arr, kind="output")
    elif embed_mode == "initializer":
        _embed_as_initializer(onnx_model, dummy_input_np, dummy_output_np)
    else:
        raise ValueError(
            f"embed_mode must be 'metadata' or 'initializer', got '{embed_mode}'"
        )

    if memory_inputs:
        _mark_memory_inputs(onnx_model, memory_inputs)

    if self_contained:
        # every tensor gets a shape (value_info): viewers like Netron label every
        # edge, and consumers (code generators) need no shape inference of their own
        onnx_model = annotate_shapes(onnx_model)

    onnx.save(onnx_model, filepath)

    if canonical_checks != "off":
        violations, warns = activation_module_findings(
            rejected_acts, warn_acts, fwd_record, dummy_output
        )
        graph_violations, graph_warns = check_onnx_graph(
            onnx_model, expected_dense_calls=fwd_record["linear_calls"],
            skip_inputs=set(memory_inputs),
        )
        violations += graph_violations
        warns += graph_warns
        for w in warns:
            warnings.warn(f"[onnx_export] {w}", stacklevel=2)
        if violations:
            msg = (
                f"exported graph {filepath} is not canonical "
                f"({len(violations)} violation(s)):\n  - " + "\n  - ".join(violations)
            )
            if canonical_checks == "raise":
                raise NonCanonicalONNXError(
                    msg + "\n(The file was written for inspection. Pass "
                    "canonical_checks='warn' or 'off' to export anyway.)"
                )
            warnings.warn(f"[onnx_export] {msg}", stacklevel=2)

    return onnx_model


def _embed_as_metadata(
    onnx_model: onnx.ModelProto,
    inp: np.ndarray,
    out: np.ndarray,
) -> None:
    """Store tensors as base64 strings in metadata_props."""
    def _add(key: str, value: str) -> None:
        prop = onnx_model.metadata_props.add()
        prop.key = key
        prop.value = value

    def _encode(arr: np.ndarray) -> str:
        return base64.b64encode(arr.tobytes()).decode("utf-8")

    _add("dummy_input", _encode(inp))
    _add("dummy_input_shape", str(list(inp.shape)))
    _add("dummy_input_dtype", str(inp.dtype))
    _add("dummy_output", _encode(out))
    _add("dummy_output_shape", str(list(out.shape)))
    _add("dummy_output_dtype", str(out.dtype))


def _embed_as_metadata_extra(onnx_model: onnx.ModelProto, name: str, arr: np.ndarray,
                             kind: str = "input") -> None:
    """Reference tensor for an additional (2nd, 3rd, ...) graph input or
    output (`kind`), stored under `dummy_<kind>[<name>]`."""
    for suffix, value in (
        ("", base64.b64encode(arr.tobytes()).decode("utf-8")),
        ("_shape", str(list(arr.shape))),
        ("_dtype", str(arr.dtype)),
    ):
        prop = onnx_model.metadata_props.add()
        prop.key = f"dummy_{kind}[{name}]{suffix}"
        prop.value = value


MEMORY_INPUTS_KEY = "quantify.memory_inputs"


def _mark_memory_inputs(onnx_model: onnx.ModelProto, memory_inputs: dict) -> None:
    """Record `{input: source layer}` in metadata_props and input doc_strings."""
    by_name = {i.name: i for i in onnx_model.graph.input}
    missing = sorted(set(memory_inputs) - by_name.keys())
    if missing:
        raise ValueError(
            f"memory_inputs {missing} are not graph inputs of the exported model "
            f"(inputs: {sorted(by_name)})"
        )
    for name, source in memory_inputs.items():
        by_name[name].doc_string = f"memory (from {source})"
    prop = onnx_model.metadata_props.add()
    prop.key = MEMORY_INPUTS_KEY
    prop.value = json.dumps({n: {"source": str(src)} for n, src in memory_inputs.items()})


def load_memory_inputs(onnx_model_or_path: "str | onnx.ModelProto") -> dict:
    """``{input_name: source_layer}`` for inputs marked via ``memory_inputs=``
    at export; empty if none were marked."""
    m = onnx.load(onnx_model_or_path) if isinstance(onnx_model_or_path, str) else onnx_model_or_path
    for p in m.metadata_props:
        if p.key == MEMORY_INPUTS_KEY:
            return {n: v["source"] for n, v in json.loads(p.value).items()}
    return {}


def _embedded_feeds(onnx_model: onnx.ModelProto) -> Optional[dict]:
    """`{input name: array}` from the embedded reference I/O (first input as
    `dummy_input`, the others as `dummy_input[<name>]`), or None."""
    props = {p.key: p.value for p in onnx_model.metadata_props}
    inits = {i.name for i in onnx_model.graph.initializer}
    names = [i.name for i in onnx_model.graph.input if i.name not in inits]
    feeds = {}
    for i, name in enumerate(names):
        key = "dummy_input" if i == 0 else f"dummy_input[{name}]"
        if key not in props:
            return None
        raw = base64.b64decode(props[key])
        feeds[name] = np.frombuffer(raw, dtype=np.dtype(props[key + "_dtype"])).reshape(
            ast.literal_eval(props[key + "_shape"]))
    return feeds


def annotate_shapes(onnx_model: onnx.ModelProto) -> onnx.ModelProto:
    """Give every tensor in the graph a `value_info` entry with its full shape
    and dtype, so viewers like Netron show a shape on every edge. Standard
    shape inference (through the embedded Quantify functions) first; tensors
    it cannot resolve get their shape from one run of the model on its
    embedded reference input (`onnx.reference.ReferenceEvaluator`). Returns a
    new model; the input is not modified."""
    from onnx.reference import ReferenceEvaluator

    def known(m):
        out = {}
        for vi in list(m.graph.input) + list(m.graph.value_info) + list(m.graph.output):
            t = vi.type.tensor_type
            if t.HasField("shape") and all(d.HasField("dim_value") for d in t.shape.dim):
                out[vi.name] = vi
        return out

    try:
        model = onnx.shape_inference.infer_shapes(onnx_model, data_prop=True)
    except Exception:
        model = onnx.ModelProto()
        model.CopyFrom(onnx_model)
    have = known(model)
    inits = {i.name for i in model.graph.initializer}
    missing = [o for n in model.graph.node for o in n.output if o and o not in have and o not in inits]
    feeds = _embedded_feeds(model) if missing else None
    if missing and feeds is not None:
        probe = onnx.ModelProto()
        probe.CopyFrom(model)
        del probe.graph.output[:]
        for name in missing:
            probe.graph.output.append(onnx.helper.make_empty_tensor_value_info(name))
        values = ReferenceEvaluator(probe).run(None, feeds)
        stale = set(missing)
        keep = [vi for vi in model.graph.value_info if vi.name not in stale]
        del model.graph.value_info[:]
        model.graph.value_info.extend(keep)
        for name, v in zip(missing, values):
            v = np.asarray(v)
            model.graph.value_info.append(onnx.helper.make_tensor_value_info(
                name, onnx.helper.np_dtype_to_tensor_dtype(v.dtype), list(v.shape)))
    return model


def save_for_netron(onnx_path: str, out_dir: str, size_threshold: int = 1024) -> str:
    """Write an inspection copy of an exported model that Netron opens
    quickly: every tensor larger than `size_threshold` bytes -- initializers
    AND tensor attributes (FixedPointQuant's `quantized_ints` holds a full
    integer copy of each weight) -- goes to ONE external `<name>.data` file
    next to it, and the base64 reference I/O (`dummy_*` metadata) is dropped.
    Every tensor gets its shape (`annotate_shapes`), so Netron labels every
    edge. Returns the path of the new `.onnx` (keep the `.data` file beside it)."""
    from onnx import numpy_helper
    from onnx.external_data_helper import convert_model_to_external_data

    model = annotate_shapes(onnx.load(onnx_path))
    # onnx only externalizes tensors stored as raw_data; attributes are
    # written as typed int64_data, so re-encode them first.
    for node in model.graph.node:
        for a in node.attribute:
            if a.type == onnx.AttributeProto.TENSOR and not a.t.HasField("raw_data"):
                a.t.CopyFrom(numpy_helper.from_array(numpy_helper.to_array(a.t), a.t.name or a.name))
    for i, init in enumerate(model.graph.initializer):
        if not init.HasField("raw_data"):
            model.graph.initializer[i].CopyFrom(numpy_helper.from_array(numpy_helper.to_array(init), init.name))
    keep = [p for p in model.metadata_props if not p.key.startswith("dummy")]
    del model.metadata_props[:]
    model.metadata_props.extend(keep)
    os.makedirs(out_dir, exist_ok=True)
    name = os.path.basename(onnx_path)
    convert_model_to_external_data(model, all_tensors_to_one_file=True, location=name + ".data",
                                   size_threshold=size_threshold, convert_attribute=True)
    out = os.path.join(out_dir, name)
    onnx.save_model(model, out)
    return out


def _embed_as_initializer(
    onnx_model: onnx.ModelProto,
    inp: np.ndarray,
    out: np.ndarray,
) -> None:
    """Store tensors as named TensorProto initializers in the graph."""
    onnx_model.graph.initializer.append(
        numpy_helper.from_array(inp, name="dummy_input_ref")
    )
    onnx_model.graph.initializer.append(
        numpy_helper.from_array(out, name="dummy_output_ref")
    )


def load_embedded_io(
    onnx_model_or_path: str | onnx.ModelProto,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Retrieve the dummy input and output previously embedded via
    ``export_onnx_with_io(..., embed_mode='metadata')``.

    Parameters
    ----------
    onnx_model_or_path : str or onnx.ModelProto
        Path to the .onnx file or an already-loaded ModelProto.

    Returns
    -----
    tuple[np.ndarray, np.ndarray]
        (dummy_input, dummy_output)
    """
    if isinstance(onnx_model_or_path, str):
        onnx_model = onnx.load(onnx_model_or_path)
    else:
        onnx_model = onnx_model_or_path

    props = {p.key: p.value for p in onnx_model.metadata_props}

    required = {
        "dummy_input", "dummy_input_shape", "dummy_input_dtype",
        "dummy_output", "dummy_output_shape", "dummy_output_dtype",
    }
    missing = required - props.keys()
    if missing:
        raise KeyError(
            f"The ONNX model is missing metadata keys: {missing}. "
            "Was it exported with embed_mode='metadata'?"
        )

    def _decode(key_data: str, key_shape: str, key_dtype: str) -> np.ndarray:
        raw = base64.b64decode(props[key_data])
        shape = ast.literal_eval(props[key_shape])
        dtype = np.dtype(props[key_dtype])
        return np.frombuffer(raw, dtype=dtype).reshape(shape)

    inp = _decode("dummy_input", "dummy_input_shape", "dummy_input_dtype")
    out = _decode("dummy_output", "dummy_output_shape", "dummy_output_dtype")
    return inp, out


def export_onnx_qcdq(
    model: torch.nn.Module,
    dummy_input: torch.Tensor,
    filepath: str,
    **kwargs,
) -> None:
    """
    Export a Brevitas model to ONNX using the standard QCDQ format.

    Wraps ``brevitas.export.onnx.standard.qcdq.export_onnx_qcdq``.
    QCDQ models use standard ``QuantizeLinear``/``DequantizeLinear`` nodes
    and are compatible with ONNX Runtime, TensorRT, and most INT8 inference stacks.

    Parameters
    ----------
    model : torch.nn.Module
        Trained Brevitas model.
    dummy_input : torch.Tensor
        Example input tensor for tracing.
    filepath : str
        Destination path for the exported .onnx file.
    **kwargs
        Additional arguments forwarded to Brevitas' QCDQ exporter.
    """
    from brevitas.export.onnx.standard.qcdq import export_onnx_qcdq as brevitas_export

    model.eval()
    with torch.no_grad():
        brevitas_export(model, args=dummy_input, export_path=filepath, **kwargs)
