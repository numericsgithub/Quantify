# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Commands

```bash
# Install (editable, with dev extras)
pip install -e ".[dev]"

# Run all tests
pytest tests/ -v

# Run a single test file
pytest tests/test_fixedpoint_per_tensor.py -v

# Set required env var for tests
export QUANT_WORKDIR=/tmp/quanttests
```

## Architecture

### Package Layout

- `quantizers/` — Custom Brevitas quantizers with ONNX export support
- `training_harness/` — End-to-end QAT pipeline (`QATTrainerV2`, `config_v2`, schedulers, checkpointing, logging)
- `models/` — Quantized model definitions (CIFAR-10, MobileNetV1/V2, ResNet, and `qwen3_5_gated_deltanet.py`: a Qwen3.5 Gated DeltaNet decoder layer in fixed point, one token per step with conv window + recurrent state in/out, loadable from a Qwen3.5 checkpoint; `scripts/qwen35_layer0_fixed_point.py` calibrates / evaluates / exports it -- see pitfall #29)
- `utils/` — ONNX export helpers, workspace management, model introspection
- `docs/llm/` — Agent-facing docs: conventions, pitfalls, skills (read these before touching unfamiliar subsystems)

### Quantizer Hierarchy

All custom quantizers inherit from `quantizers/base_quantizer.py:BaseQuantizer`. It handles:
- Calibration state (`search_done` buffer, `force_recalibration` flag)
- Brevitas 4-tuple return contract `(tensor, scale, zero_point, bit_width)`
- ONNX export guards (`torch.onnx.is_in_onnx_export()`)
- Registration with the singleton `QuantizerManager`

`QuantizerManager` (`quantizers/manager.py`) is a **singleton** that coordinates all quantizer instances: global recalibration, quantization annealing, and inference gating. Subclasses plug in via `base_injector.py`, which wires `QuantConv2d`/`QuantLinear` layers to a quantizer at construction time.

Each quantizer logs its own lifecycle milestones once, via `logging.getLogger("quantizers")` at `INFO` level: gate opened (gap-staggered start), calibration completed/re-run, annealing started, annealing complete. Useful for explaining after the fact exactly when a given layer started quantizing — enable with `logging.basicConfig(level=logging.INFO)` (or attach a handler to the `"quantizers"` logger specifically) in your own script/notebook; the harness itself only uses `print()` for its own console output, it doesn't configure logging for you.

`QATTrainerV2` calls `QuantizerManager().update_progress(epoch=..., step=..., global_step=...)` once per batch (three cheap attribute writes, not a quantizer walk), so every lifecycle message above is stamped `[epoch=.. step=.. global_step=..]` — pinpointing exactly when a quantizer's gate opened, calibrated, or finished annealing. The fields are also attached via `extra=` (`record.epoch`/`record.step`/`record.global_step`/`record.event`/`record.quant_id`/`record.display_name`) for a custom `Formatter`/`Filter` doing structured (e.g. JSON) logging. Outside the harness (standalone quantizer use), these show as `epoch=None step=None global_step=None` unless you call `update_progress()` yourself. None of this touches the per-forward-call hot path — the log call only ever fires from a one-shot `if not self._log_*:` branch per quantizer per event.

By default a quantizer's `quant_id` is a generic `quant_N` (assigned by `QuantizerManager.register_quantizer()` at construction time, before it knows where in the model it'll end up). `quantizers/naming.py::assign_descriptive_quant_ids(model)` replaces these with location-based names derived from `model.named_modules()` (e.g. `"quant_25"` → `quant_id="features_3_conv_0_weight"`, `display_name="features.3.conv.0 [weight]"`); lifecycle log messages show `display_name` when set. `QATTrainerV2`'s `_reset_and_register()` (called at the start of `fit()`/QAT activation) calls this automatically — nothing to do for harness users. It's a pure renaming pass (never touches calibration/annealing state), so it's also safe to call by hand on a model built outside the harness.

The `"calibration_completed"`/`"calibration_rerun"` and `"annealing_complete"` lifecycle events additionally carry a rich metrics dict as `record.metrics` (from `utils/quantizer_diagnostics.py::compute_metrics`) — LSB/scale, representable vs. observed min/max, exact clipped/unclipped counts, number of unique quantized codes, a histogram of the float input, the exact per-code quantized-value counts, and SQNR/MAE/MSE. Computed once per event (never on the per-forward-call hot path), and only when the quantizer subclass supports it (`_get_diagnostics_params()` returns non-`None`) — `record.metrics` is `None` on `gate_opened`/`annealing_started`, for a subclass that doesn't support it, or during an ONNX export's isolated forward passes. Pass it to `utils.quantizer_diagnostics.plot_quantizer_metrics(record.metrics)` (one axes) or `plot_quantizer_metrics_grid(...)` (linear + log side by side, the same view `diagnostics_dir`'s on-disk plots use) for a ready-made figure — e.g. from a custom `logging.Handler` on the `"quantizers"` logger, to see exactly how a quantizer's error/clipping/coverage changed between calibration and the end of annealing.

Fixed-point weight/bias calibration maximises distinct codes under a per-role clip ceiling (weights 15%, biases 0%); `FixedPointPerTensorQuantizer(max_clip_pct=...)` (injector kwarg e.g. `weight_max_clip_pct=0.0`) overrides it -- needed for LLM weight matrices, where 15% clipping saturates exactly the outlier weights (pitfall #29).

`CoefficientPerTensorWeightQuant` (`quantizers/coefficient_per_tensor_weights.py`) is the non-uniform, weights-only alternative: each weight snaps to the nearest entry of a coefficient set from a text file (one set per line) scaled by `2^shift`. It has no `bit_width` (the sets define the grid; the returned 4-tuple's width slot is the set size). Calibration, per set, searches only the `SHIFT_SEARCH_RADIUS` (6) shifts either side of the one that covers `max|w|`, picks the lowest SAD, and rejects candidates clipping more than `max_clip_pct` (default = the fixed-point weight ceiling, 15%) of the weights, falling back to the least-clipping one. `clipped_ste` works as for fixed-point (default `"clip"` for both; `"not_clip"` and `"single_direction_clip"` are opt-in). Its ONNX node takes only the weight as input; the coefficient set itself is the node's `coefficients` tensor attribute (next to `chosen_indices`/`quantized_values`), never a graph input or a separate `Constant` node, and it also carries `num_coefficients`, `min_value`, `max_value`. It has no lifecycle `record.metrics` (`_get_diagnostics_params()` is `None`; the diagnostics assume a uniform LSB grid).

`FloatingPointPerTensor{Weight,Activation,Bias}Quant` (`quantizers/floatingpoint_per_tensor.py`, quantizer `FloatingPointPerTensorQuantizer`) model the FloPoCo `FPFloat(wE, wF)` format (`wE+wF+3` bits: exn/sign/exponent/fraction, no subnormals, bias `2^(wE-1)-1`; spec in `~/FLOPOCO_FP_FORMAT.md`). Like the fixed-point quantizer it SEARCHES: give the total width `bit_width` (= wE+wF+3, default 16) and calibration tries every wE in 2..min(10, bit_width-4) (wF = bit_width-3-wE), rejects splits whose rounded values overflow more than the role's ceiling (weight 15%, bias/activation 0%, same as fixed-point) and takes the lowest SAD (none allowed -> least overflow); result in buffer `search_result_exponent_bits`. Pin `exponent_bits` and/or `fraction_bits` to restrict the search; both pinned = fixed format, no calibration. Value = round-to-nearest-even to `wF+1` significand bits with an unbounded exponent, THEN flush `<2^-bias` to a signed zero and handle overflow (`>=2^(emax+1)`). `overflow="saturate"` (default) clamps to `+-max_value`; `overflow="inf"` is the hardware-exact `+-inf`. No scale: tuple is `(q, 1, 0, bit_width)`. Clipped STE masks magnitude overflow only (underflow keeps slope 1). `quantize_floating_point(x, wE, wF, overflow)` is the pure value function (float64 internally). ONNX: one `Quantify::FloatingPointQuant` node (ints `exponent_bits`/`fraction_bits`/`exponent_bias`/`emax`/`overflow_inf`, readability-only `min_value`/`max_value`/`total_bits`), self-contained function embedded (`Log`-based exponent with exact power-of-two correction, since ONNX has no frexp). No lifecycle `record.metrics` (non-uniform grid). Not yet wired into `QuantReLU`& co. (they still build fixed-point quantizers).

`QuantRMSNorm` (`quantizers/rmsnorm.py`) is RMSNorm over the last dim, bit-exact with the FPGA `rmsnorm_serial` (torch port of the TF reference `rmsnorm_tf_fast.py`; `y = x*g/sqrt(mean(x^2)+eps)`, or `x*(1+g)` with `gamma_plus_one`). It owns three fixed-point quantizers -- `input_quant`, `weight_quant` (gamma, `RMSNormGammaQuantizer`: coverage-first, never finer than `2^-(G_W-1)`) and `output_quant` -- whose calibrated LSB/bit-width are the hardware generics (`fixed_point_format()`); any non-fixed-point or missing quantizer raises `TypeError` (at construction and every forward). Input/output are forced signed (`FixedPointPerTensorQuantizer(force_signed=True)`), output narrow-range. If `x` is already quantized upstream (also via reshape/slice), use `QuantRMSNorm(input_quant=None, input_from=<that module>)`: it reuses the upstream quantizer's format instead of quantizing twice (pitfall #30). Once all three are calibrated and fully quantizing (`BaseQuantizer.last_forward_fully_quantized`), the forward value is the exact integer result (`rmsnorm_fixed_point`) with float-RMSNorm gradients (zeroed where the hardware saturated); before that (disabled/gated/annealing/first calibration) it is float RMSNorm -> output quantizer. Exports as one `Quantify::RMSNorm(x, gamma)` node (hardware generics + derived RTL constants as attributes, embedded int64 function body, export needs calibrated quantizers). A plain `nn.RMSNorm` is rejected by the canonical checks. Pitfall #28.

`quantizers/activations.py` provides quantized `QuantReLU`/`QuantReLU6`/`QuantSigmoid`/`QuantTanh`/`QuantSiLU`/`QuantGELU`/`QuantLeakyReLU`/`QuantSoftmax`/`QuantHardSwish`/`QuantHardSigmoid` wrappers. Each exports its nonlinearity as a single `Quantify::<Name>` custom node (`Relu`, `Relu6`, `Sigmoid`, `Tanh`, `SiLU`, `GELU`, `LeakyRelu`, `Softmax`, `HardSwish`, `HardSigmoid`) -- never the native ONNX op, so it can't be confused with an unquantized `nn.ReLU`. Each has BOTH an input and an output fixed-point quantizer by default (quantizing the pre-activation value too, not just the result). Two input-quantizer-specific defaults, both overridable (`input_bit_width=`/`input_max_abs_value=`): (1) an activation with a structurally non-negative output (ReLU, ReLU6, Sigmoid, Softmax, HardSigmoid) doesn't need a sign bit there, so `input_bit_width` defaults to `bit_width + 1` instead (output bit-width unchanged) — Tanh/SiLU/GELU/LeakyReLU/HardSwish get `input_bit_width == bit_width`, no asymmetry; (2) a saturating activation (ReLU6's hard clip to `[0,6]`; HardSigmoid's hard clip at `|x|>=3`; Sigmoid/Tanh's asymptotic saturation) caps its input quantizer's calibrated range by default to its own exact saturation point (ReLU6/Sigmoid -> 6, Tanh/HardSigmoid -> 3 — NOT padded to a power of two; doing so previously cost a full extra bit of resolution for no benefit, see pitfall #23), so one huge pre-activation outlier can't blow up the whole grid at the expense of resolution in the range that actually matters — ReLU/SiLU/GELU/LeakyReLU/HardSwish (no upper saturation point) and Softmax (range depends on relative logit spread, not an absolute magnitude) are never capped this way. See pitfalls #21 and #23 in `docs/llm/pitfalls/brevitas_pitfalls.md`. `python -m utils.activation_lsb_sweep` prints, per activation, a table of which `(lsb, bit_width)` input-quantizer settings the cap allows/rejects.

**Block-scaled, LNS and mini-float quantizers** (branch `block-scaled-quantizers`; research notes in `docs/llm/research/`). `BlockScaledQuantizer(value_quant, scale_quant, block_size, scale_headroom)` (`quantizers/block_scaled.py`) quantizes blocks of `block_size` values along the last axis: per-block scale `max|x_b| * headroom / value_max`, quantized by the SCALE quantizer, elements `x_b / scale` by the VALUE quantizer. Both components are interchangeable: a configured quantizer instance or a spec — `"fixed:B"` (symmetric fixed point on [-1, 1)), `"lns:B:F[:unsigned][:rounding]"`, `"minifloat:E:M[:unsigned]"`, `"pow2:B"` (power-of-two scale = unsigned LNS with F = 0 and ceil rounding; MX E8M0 for B = 8, `pow2:4/5` = short exponent relative to the per-tensor one). MXINT8 = `("fixed:8", "pow2:8", 32)`, MXFP4 = `("minifloat:2:1", "pow2:8", 32)`, NVFP4-like = `("minifloat:2:1", "minifloat:4:3:unsigned", 16)`. `bits_per_element()` includes the scale overhead. Scales are computed from the data at every forward (per token for activations/state). Injectors `BlockScaledActivationQuant`/`BlockScaledWeightQuant` (override `value_quant`/`scale_quant`/`block_size` in a subclass). It exports as its decomposition (Reshape to blocks, ReduceMax|x|, Div, the scale quantizer's node, Div, the value quantizer's node, Mul, Reshape). `LNSPerTensorQuantizer` (`quantizers/lns_per_tensor.py`): `±2^e`, `e` fixed point with F fractional bits, optional sign bit, one code reserved for zero, rounding `log`/`linear`/`ceil`/`floor`, exponent window placed on the data (top on a whole octave by default = power-of-two pre-scaling, Christ et al. 2022); `Quantify::LNSQuant` carries a `frac_table` (2^(r/2^F)) so torch and ONNX produce bit-identical values. `MiniFloatPerTensorQuantizer` (`quantizers/minifloat_per_tensor.py`): OCP-style E/M floats with subnormals, saturating, all codes finite (E4M3 max 480), optional power-of-two shift to the data; `Quantify::MiniFloatQuant`. All three are in the canonical checks' quantize-op set. Evaluation on a Qwen3.5 layer: `scripts/qwen35_layer0_formats.py`.

Public quantizers (re-exported from `quantizers/__init__.py`):
- `FixedPointPerTensorWeightQuant` / `FixedPointPerTensorActivationQuant` / `FixedPointPerTensorBiasQuant`
- `CoefficientPerTensorWeightQuant`
- `QuantRMSNorm` (+ `RMSNormFixedPointFormat`) from `quantizers/rmsnorm.py`
- `BlockScaledQuantizer` / `make_block_scaled` / `BlockScaled{Activation,Weight}Quant`, `LNSPerTensorQuantizer` (+ injectors, `quantize_lns`), `MiniFloatPerTensorQuantizer` (+ injectors, `quantize_minifloat`)
- The quantized activation modules from `quantizers/activations.py` (`QuantReLU` … `QuantHardSigmoid`, see above)

`quantizers/layers.py` (not re-exported, import from there): `QuantConv1d`/`QuantConv2d` (Brevitas subclasses), `MaxPool1d/2d` -- drop-ins that also accept `padding="same"` at ANY stride, exporting one Conv/Pool node with exact TF-SAME pads (PyTorch's symmetric `padding=k//2` is NOT SAME at stride 2 on an even input and is rejected on export). The zoo models in `models/` use them. Also `DenseFn`, the `Quantify::Dense` lowering used by the exporter. Also `QuantAvgPool1d/2d` and `QuantGlobalAvgPool1d/2d`: average pooling implemented as a depthwise `QuantConv` with FROZEN weights `1/prod(kernel)` and zero bias (weights 12 bit, output 10 bit by default, both overridable); they export as an ordinary depthwise `Conv`, never an `AveragePool` (pitfall #26). Use these instead of `nn.AdaptiveAvgPool*d`, which leaves the pooled value unquantized.

### Training Harness Flow

`QATTrainerV2` (`training_harness/trainer_v2.py`) runs these phases:

1. **Float warmup** (`float_warmup_epochs`) — `QuantizerManager().disable_quantization()` first, then full-precision training
2. **QAT activation** — after the warmup budget, or earlier on a `val_loss` plateau: calibration buffers reset, BN frozen, quantizers gated on one by one (`quantization_start_gap`) and annealed 0→1 over `annealing_steps` forward passes
3. **QAT** — fake quantization on; gradients via the STE

Use `TrainerConfigV2` + `QATScheduleConfigV2` (`training_harness/config_v2.py`) to control timing. Do **not** write manual training loops for QAT — the harness manages `QuantizerManager` state transitions that are easy to get wrong (see pitfall #1 in `docs/llm/pitfalls/training_harness_pitfalls.md`).

### ONNX Export

`utils/onnx_export.py:export_onnx_with_io` is the canonical export path. Key constraints:
- Always pass `dynamo=False` — custom quantizers use `torch.autograd.Function.symbolic`, which the dynamo exporter does not support (pitfall #3 in `docs/llm/pitfalls/brevitas_pitfalls.md`).
- Call `reset_quantizer_states()` before every export to flush FIFO deque capture state.
- Custom ONNX nodes land in the `Quantify` domain (e.g., `Quantify::FixedPointQuant`), for graph inspection. They are ALSO directly executable in plain `onnxruntime.InferenceSession` — no custom op registration — because `export_onnx_with_io` embeds an `onnx.FunctionProto` for each `Quantify::*` node actually present (`self_contained=True`, the default), implementing its exact math with only standard ONNX ops (`utils/onnx_self_contained.py`; pitfall #22 in `docs/llm/pitfalls/brevitas_pitfalls.md`). `FixedPointQuant` nodes also carry `min_value`/`max_value` attributes — the actual representable range in the tensor's own units (`integer_min/max * 2**lsb`) — purely for human readability when inspecting the graph (e.g. in Netron); the embedded function body clips on the integer domain via the separate `integer_min`/`integer_max` attributes instead.
- **Canonical graphs** (`canonical_checks="raise"` default; `"warn"`/`"off"` for toy/debug graphs) -- checked in `utils/onnx_canonical.py`, all violations raised together as `NonCanonicalONNXError` after the file is written: (1) every `nn.Linear`/`QuantLinear` exports as exactly one `Quantify::Dense(x, W[out,in], b)` for any input rank, bias always present (zero initializer if `bias=False`), no Gemm/MatMul/runtime-Transpose on a weight -- the Linears are patched for the trace only, the live model is never modified; (2) every Conv/ConvTranspose/MaxPool/AveragePool is VALID or exactly TF-SAME, no `ceil_mode=1`; (3) each graph input feeds straight into a Conv/ConvTranspose/Dense/MatMul/Gemm (only a `FixedPointQuant` in between -- no Unsqueeze/Transpose/Reshape/Gather glue); (4) no plain activation that has a Quantify equivalent (module walk + graph check), except one producing a graph output; LayerNorm/HardTanh/ELU/... without an equivalent only warn; (5) no quantize node fed by another quantize node, directly or through Reshape/Split/Slice/Squeeze/Cast (`[double-quant]`, pitfall #30). See pitfall #24 and `docs/llm/skills/canonical-onnx-export.md`.
- **Always float64**: `export_onnx_with_io` upcasts params/buffers/`dummy_input` for the trace (live model restored), so graph I/O, initializers and the embedded dummy I/O are float64 -- feed float64 arrays. onnxruntime CPU lacks float64 kernels for Conv/Erf/HardSigmoid/..., so run exports with `onnx.reference.ReferenceEvaluator` (see `tests/onnx_run.py`). Pitfall #27 in `docs/llm/pitfalls/brevitas_pitfalls.md`.
- A model returning several outputs (e.g. a recurrent step returning its new state) exports fine: the first output is the embedded reference output, the others are embedded as `dummy_output[<output name>]` metadata (pass `output_names=[...]`). State inputs are marked with `memory_inputs={...}`.
- `freeze_annealing=True` (default) is required if a checkpoint might be mid-QAT-anneal, or the exported graph leaks a `Mul`/`Add` float-weight blend after the quantize node (pitfall #16 in `docs/llm/pitfalls/brevitas_pitfalls.md`).

### Checkpoints

`training_harness/checkpointing.py:CheckpointManager` saves its own wrapper dict (`model_state_dict`/`optimizer_state_dict`/`metrics`/...), not a plain PyTorch checkpoint. It also auto-saves a plain `<name>_state_dict.pt` companion next to every checkpoint (`last.pt` -> `last_state_dict.pt`, etc.) — a bare `OrderedDict[str, Tensor]` with the Brevitas/Quantify quantizer bookkeeping (`*_quant.*` submodule entries: `annealing_alpha`, `search_done`, ...) stripped out via `strip_quantizer_state`, leaving exactly the tensors a non-quantized equivalent model's `state_dict()` would have. Loadable in any vanilla PyTorch script with `model.load_state_dict(torch.load(path))`, no knowledge of this repo's schema or Brevitas required. Use the module-level `export_plain_state_dict(checkpoint_path, output_path=None)` to convert an existing harness checkpoint the same way on demand.

## Key Conventions (`docs/llm/CONVENTIONS.md`)

- Add new packages to `requirements.txt` before importing them.
- New reusable patterns go in `docs/llm/skills/<pattern-name>.md`.
- New pitfalls go in `docs/llm/pitfalls/brevitas_pitfalls.md`.

## Critical Brevitas Pitfalls

Full list in `docs/llm/pitfalls/brevitas_pitfalls.md`. The most surprising ones:

- **No Brevitas `QuantLayerNorm`** — Brevitas only wraps Conv, Linear, BN, and basic activations. Average pooling is Quantify's own `quantizers.layers.QuantAvgPool*d`/`QuantGlobalAvgPool*d` (a frozen depthwise conv, so the pooled value is quantized); a plain `nn.AdaptiveAvgPool2d` leaves it unquantized.
- **`QuantLinear` requires explicit flatten** — it does not reshape `(B, C, 1, 1)` automatically; always call `nn.Flatten()` before it.
- **Bias quantization requires `input_quant`** — `Int8Bias` derives scale from `input_scale * weight_scale`; omitting `input_quant` raises a runtime error.
- **`load_state_dict` with FP checkpoint needs `strict=False`** — quantized models have extra scale/zero-point parameters not present in FP checkpoints.
