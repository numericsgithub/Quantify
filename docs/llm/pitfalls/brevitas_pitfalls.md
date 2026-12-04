# Brevitas Pitfalls & Best Practices

## 1. Hallucinating Non-Existent `Quant*` Layers
**When this happens:** You copy a standard PyTorch architecture and assume every layer has a Brevitas equivalent (e.g., `qnn.QuantGlobalAvgPool2d`, `qnn.QuantLayerNorm`).
**The Problem:** Brevitas only provides quantization wrappers for a specific subset of layers (primarily convolutions, linear layers, batch normalization, and basic activations). Pooling, normalization, and custom ops do not have built-in `Quant*` equivalents.
**How to Prevent It:**
- Verify layer existence in the [Brevitas API docs](https://brevitas.readthedocs.io/) or source before use.
- For unsupported layers, use standard PyTorch implementations (e.g., `nn.AdaptiveAvgPool2d(1)`).
- If you need to quantize activations from unsupported layers, wrap them with `qnn.QuantIdentity` or apply quantization explicitly in `forward()`.

## 2. `QuantLinear` Does Not Auto-Flatten Spatial Dimensions
**When this happens:** You connect a pooling layer (e.g., `AdaptiveAvgPool2d(1)` → shape `(B, C, 1, 1)`) directly to `qnn.QuantLinear`, or you manually miscalculate the flattened feature size.
**The Problem:** `QuantLinear` inherits `nn.Linear`'s strict 2D input requirement `(batch_size, in_features)`. It will not reshape or flatten tensors automatically, causing `RuntimeError: mat1 and mat2 shapes cannot be multiplied`.
**How to Prevent It:**
- Always explicitly flatten before the linear layer: `self.flatten = nn.Flatten()` or `x = x.view(x.size(0), -1)`.
- **Verify flattened dimensions manually or via a dummy pass.** When calculating `in_features` for `QuantLinear` after `Conv2d` + `MaxPool2d`, double-check the spatial reduction formula: `out_size = floor((in_size - kernel + 2*padding) / stride)`. 
- **Pro-tip:** Run a dummy forward pass with `model.eval()` and print `x.shape` right before the linear layer. This catches arithmetic errors (like `16*8*8` vs `16*16*16`) before they cause `RuntimeError` during training or export.
- Remember: quantized layers follow standard PyTorch tensor shape rules; they add no dimension-handling magic.

## 3. Custom ONNX Nodes Require Legacy Exporter (`dynamo=False`)
**When this happens:** You export a model using `torch.onnx.export(model, input, path)` without specifying `dynamo`, or explicitly set `dynamo=True`.
**The Problem:** Your custom quantizer uses `torch.autograd.Function.symbolic` to emit ONNX nodes. This pattern is only supported by the legacy TorchScript-based exporter. Modern `torch.export`-based dynamo tracing does not support `symbolic` methods and will fail with cryptic graph construction errors.
**How to Prevent It:**
- Always explicitly pass `dynamo=False` to `torch.onnx.export()`.
- Pin your PyTorch version if needed (PyTorch 2.9+ deprecates the legacy exporter). If you must use `dynamo=True`, migrate to `torch.export`-compatible custom ops or pre-quantize weights before export.
- **Future-Proofing Note:** The legacy exporter is deprecated. For long-term compatibility, consider migrating to `torch.export`-compatible custom ops or exporting pre-quantized weights as standard ONNX ops.

## 4. Bias Quantization Requires Input Quantization
**When this happens:** You enable `bias_quant=Int8Bias` (or similar) on a `QuantConv2d`/`QuantLinear` without enabling `input_quant`.
**The Problem:** `Int8Bias` assumes bias scale = `input_scale * weight_scale`. Without a quantized input, the layer cannot compute this scale, raising `RuntimeError: QuantLayer is not correctly configured` or `RuntimeError: Input scale required`.
**How to Prevent It:**
- Enable `input_quant` (e.g., `Int8ActPerTensorFloat`) when using `Int8Bias`.
- Alternatively, use bias quantizers with internal scaling like `Int8BiasPerTensorFloatInternalScaling` if you don't want to quantize inputs.

## 5. `load_state_dict` Missing Keys in Quantized Models
**When this happens:** You load a pretrained floating-point `state_dict` into a quantized model using `model.load_state_dict(fp_state_dict)`.
**The Problem:** Quantized layers introduce learned parameters for scales, zero-points, and bit-widths that don't exist in the FP model. PyTorch raises `RuntimeError: Missing key(s) in state_dict`.
**How to Prevent It:**
- Set `config.IGNORE_MISSING_KEYS = True` before loading, or use `strict=False`.
- Brevitas automatically re-initializes scale parameters based on the loaded weights after import.

## 6. `QuantTensor` Validity & Scale Mismatch in Training vs Eval
**When this happens:** You perform element-wise operations (add, cat) on `QuantTensor`s during training and get validity errors or unexpected bit-width expansion.
**The Problem:** During training, activation scales are collected per-batch and differ between tensors. Brevitas allows adding them but marks the result `is_valid=False` and averages scales. In `eval()` mode, scales are fixed (EMA), and mismatched scales will cause errors.
**How to Prevent It:**
- Use `QuantIdentity` to align scales before operations if needed.
- Ensure `model.eval()` before export or inference to stabilize scales.
- Be aware that accumulator bit-widths grow during training (e.g., 8b + 8b → 17b). Output quantization (`output_quant`) is often needed to clamp bit-widths.

## 7. `return_quant_tensor=True` Overhead & Necessity
**When this happens:** You set `return_quant_tensor=True` on every layer unnecessarily.
**The Problem:** It forces Brevitas to maintain and propagate `QuantTensor` metadata through the entire graph, increasing memory and compute overhead. It's only required when downstream layers need quantization metadata (e.g., bias quantization, custom ONNX export, or explicit quantization math).
**How to Prevent It:**
- Keep `return_quant_tensor=False` (default) unless specifically required by the architecture or export target.

## 9. Brevitas `Injector` Subclasses Are Immutable After Definition

**When this happens:** You dynamically create an `Injector` subclass at runtime (e.g., to set `bit_width` or `filepath` from a CLI arg) and then try to set any attribute on the class object itself — including cosmetic ones like `__name__` or `__qualname__`.

**The Problem:** Brevitas injectors inherit from `_dependencies.Injector`, which overrides `__setattr__` to raise `DependencyError: 'Injector' modification is not allowed`. This applies to *any* attribute set on the class after its `class` block is evaluated, not just quantization-specific ones. Example that breaks:

```python
class WeightQuant(FixedPointPerTensorWeightQuant):
    bit_width = bw
WeightQuant.__name__ = "MyQuant"   # ← DependencyError here
```

**How to Prevent It:**
- All injector attributes must be set **inside** the `class` body — never after the `class` statement.
- This includes cosmetic attributes like `__name__`. If you need a descriptive name, embed it directly in the class definition using a string variable before the class block:

```python
# Correct: all attributes set inside the class body
bw = args.weight_bits
class WeightQuant(FixedPointPerTensorWeightQuant):
    bit_width = bw          # ← fine: captured from enclosing scope at class creation time
```

- Never call `setattr()` on an injector class either — it hits the same guard.

## 10. Residual Paths Are Not Quantized Without Explicit `QuantIdentity`

**When this happens:** You build a quantized residual network (ResNet-style) and pass `act_quant` to the blocks, expecting all activations to be quantized.

**The Problem:** Two paths in a residual block produce unquantized tensors unless you explicitly add `QuantIdentity`:

1. **Pre-add main path**: After the last `conv → BN` in each block (before the residual add), the BN output is a plain float. The `QuantReLU` only quantizes the output of the *sum*, not the individual branches.
2. **Downsample skip path**: The `1×1 QuantConv2d → BN` in the downsample branch produces an unquantized tensor. Without a `QuantIdentity` after the BN, the identity branch is float when it reaches the add.

These unquantized tensors are not fake-quantized during QAT, so the simulation does not match the deployed hardware behavior.

**How to Prevent It:**

Add `QuantIdentity` to both paths. In each block, add a `pre_add_quant` module after the last BN:

```python
self.pre_add_quant = qnn.QuantIdentity(act_quant=act_quant) if act_quant else None

# In forward():
out = self.bn2(self.conv2(out))
if self.pre_add_quant is not None:
    out = self.pre_add_quant(out)
```

And append a `QuantIdentity` to the downsample `Sequential` when `act_quant` is set:

```python
ds_modules = [QuantConv2d(...), BatchNorm2d(...)]
if act_quant is not None:
    ds_modules.append(qnn.QuantIdentity(act_quant=act_quant))
downsample = nn.Sequential(*ds_modules)
```

`QuantIdentity` accepts `act_quant` injectors designed for activations. The `FixedPointPerTensorQuantizer` auto-detects signed/unsigned during calibration, so it correctly handles the negative BN outputs on the pre-add path even though `FixedPointPerTensorActivationQuant` defaults to `signed=False`.

Two additional boundary points also require `QuantIdentity`:

- **Network input** (before the first conv): the raw float image must be quantized before entering the stem. Add `self.input_quant = QuantIdentity(act_quant=act_quant)` and call it at the top of `forward()`.
- **`AdaptiveAvgPool2d` output** (before the FC layer): avgpool computes a spatial mean of quantized values, which lands off the quantization grid. Add `self.post_pool_quant = QuantIdentity(act_quant=act_quant)` and call it after avgpool. `MaxPool2d` does *not* need this treatment — selecting a max from quantized values stays on the grid.

The FC output (logits) should intentionally remain unquantized.

## 8. Custom ONNX Nodes Don't Run in ORT
**When this happens:** You export a model with `Quantify::CustomOp` and expect ONNX Runtime to execute it natively.
**The Problem:** ORT only executes standard ONNX ops or registered custom kernels. Unregistered `Quantify::` nodes will cause fallback warnings or runtime errors.
**How to Prevent It:** Use custom nodes for graph inspection/export compatibility only. For ORT deployment, convert to QCDQ (`export_onnx_qcdq`) or implement a custom ORT kernel.

## 9. `model.named_modules()` Order ≠ Forward Execution Order
**When this happens:** You iterate `model.named_modules()` (or `QuantizerManager.quantizers`, which is built from it) assuming the order matches the order layers run in `forward()` — e.g. to greedily search/calibrate quantizers from input to output.
**The Problem:** `named_modules()` walks attribute *declaration* order from `__init__`, not call order from `forward()`. `models/resnet_quant.py`'s `QuantResNet18.__init__` declares `self.input_quant` *after* `self.layer1..layer4`, even though `forward()` calls `input_quant` first. A per-quantizer greedy PTQ search (`examples/find_perfect_lsbs_imagenet_ptq.py`, archived on the `old_examples` branch) that iterates in declaration order ends up searching `input_quant` ~29th out of 30 instead of 1st — every quantizer searched before it gets calibrated against an unoptimized input range, then goes stale the moment `input_quant`'s own search later changes that range. The symptom was a huge, suspicious accuracy swing across one quantizer's LSB sweep — not actually a bug in the sweep itself (sweeping a fixed-bit-width quantizer's LSB sweeps its representable *range*; too narrow a range on the stem input clips the image to near-blank, explaining the swing), but a sign the search order was wrong.
**How to Prevent It:** Use `QuantizerManager.quantizers_in_execution_order()` (`quantizers/manager.py`) instead of relying on `named_modules()`/dict iteration order whenever the order quantizers are processed in matters. It raises `RuntimeError` if called before any forward pass has run (order is undefined until then) and drops Brevitas's internal "ghost" quantizer objects (registered but never reached by `forward()`) by default — pass `include_unreached=True` to keep them.

## 10. A BN-Fused Checkpoint Must Be Loaded Into a BN-Fused Model
**When this happens:** `examples/find_perfect_lsbs_imagenet_ptq.py --fuse-bn` (archived on the `old_examples` branch) folds BatchNorm into the preceding conv/linear (`utils/bn_fusion.py`) before calibrating — the conv gains a bias, the BatchNorm module becomes `nn.Identity()`. The resulting checkpoint's `model_state_dict` reflects that fused structure. A *different* script (`examples/train_imagenet_qat.py`) builds a fresh model with separate, never-fused, randomly-initialized BatchNorm layers and loads that checkpoint via `strict=False`.
**The Problem:** `load_state_dict(strict=False)` doesn't fail — it just silently skips whatever doesn't match: every `bn*.weight/bias/running_mean/running_var` key is "missing" (so those BatchNorm layers stay at their untrained defaults: `weight=1, bias=0, running_mean=0, running_var=1`) and every `conv*.bias` key in the checkpoint is "unexpected" (silently dropped). The model still runs without raising, but inference is essentially random — a 56% PTQ-calibrated accuracy reported moments earlier becomes ~0.1% the instant the checkpoint is loaded somewhere structurally different. `missing_keys`/`unexpected_keys` *are* printed by `_load_ptq_checkpoint`, but a long list of names is easy to skim past and not recognize as catastrophic.
**How to Prevent It:** Whenever a script saves a checkpoint after structurally transforming the model (BN fusion, pruning, layer fusion, etc.), record that fact in the checkpoint's `extra` payload (here: `extra["fuse_bn"]`, set by `find_perfect_lsbs_imagenet_ptq.py` at save time) and have every loader check it and replay the same transform on its own freshly built model *before* `load_state_dict` — see `_load_ptq_checkpoint` in `examples/train_imagenet_qat.py`, which now calls `fuse_bn_into_conv(model)` first when `extra.fuse_bn` is set. Don't rely on the caller remembering to pass a matching flag by hand; detect it from the checkpoint itself. More generally: treat any non-empty `missing_keys`/`unexpected_keys` from a PTQ/pretrained checkpoint load as a signal worth investigating, not just logging — a handful of legitimately-absent keys (e.g. one quantizer role not yet searched) looks very different from dozens of `bn*`/`conv*.bias` keys flipping in lockstep.

## 11. Quantizer Gating and Annealing Are Independent — `preserve_calibrated_quantizers` Only Bypasses One
**When this happens:** Resuming QAT from a PTQ checkpoint via `--init-from-ptq` (`examples/train_imagenet_qat.py`, archived on the `old_examples` branch), which sets `preserve_calibrated_quantizers=True` so already-calibrated quantizers skip the annealing ramp (`annealing_alpha` jumps straight to 1.0 instead of ramping 0→1).
**The Problem:** `BaseQuantizer.forward()` (`quantizers/base_quantizer.py`) checks gating *before* it ever looks at `annealing_alpha`/`search_done`:
```python
if self.inference_counter < self.inference_sequence_id * self.quantizer_manager.quantization_start_gap:
    ...
    perform_quantization = False   # float passthrough regardless of alpha
```
`inference_counter` only increments while `self.training`, once per forward call to that specific quantizer (≈ once per training batch), and is never reset or pre-filled by `_activate_qat()`. So a "preserved" quantizer with `alpha=1.0` from forward-pass 1 still silently runs as float passthrough until its *own* `inference_sequence_id * quantization_start_gap` training-mode forward calls have elapsed — deep/late quantizers in the network (high `inference_sequence_id`) can take many epochs to ever actually start quantizing. The visible `quant_pct` progress metric only checks `annealing_alpha >= 1.0` (`training_harness/trainer_v2.py`), not gating, so it reports e.g. "98% quantized" while a meaningful fraction of the forward pass is still running in float — symptom: train/val loss *and* accuracy moving in the same direction for the first several epochs (the network gradually unlocking quantization layer-by-layer, identical to a from-scratch QAT cascade), then everything freezing once the last quantizer's gate clears.
**How to Prevent It:** Gating (`inference_counter` vs. `sequence_id * gap`) and annealing (`annealing_alpha`) are two separate, independently-controlled mechanisms — bypassing one does not bypass the other. Use `QuantizerManager.skip_gating_for_calibrated_quantizers()` (`quantizers/manager.py`) alongside `set_annealing_for_n_inferences(skip_calibrated=True)` whenever resuming from already-calibrated state — it sets `inference_counter = inference_sequence_id * quantization_start_gap` for every `search_done=True` quantizer so gating is immediately satisfied too. `training_harness/trainer_v2.py::_activate_qat()` now calls it when `preserve_calibrated_quantizers=True`.

## 12. `load_state_dict()` Recreates Quantizer Proxies — Stale References & Orphaned Registry Entries

**When this happens:** You call `model.load_state_dict(checkpoint, strict=False)` on any model containing Brevitas-quantized layers (`QuantConv2d`, `QuantLinear`, `QuantIdentity`, etc.), then either (a) keep using a quantizer object reference you captured *before* the load, or (b) iterate `QuantizerManager().quantizers.values()` afterward expecting it to reflect only the model's current, live quantizers.

**The Problem:** Brevitas's `WeightQuantProxyFromInjector`/`BiasQuantProxyFromInjector`/`ActQuantProxyFromInjector` recreate their underlying `tensor_quant` submodule as a brand-new Python object on every `load_state_dict()` call — even when reloading a model's own `state_dict()` onto itself. Verified directly: capturing `id()` of each `BaseQuantizer` instance before and after a single `load_state_dict()` call shows every one is a different object afterward.

This has two consequences:
1. **Stale references**: any reference to a quantizer captured *before* the load (e.g. cached in a variable, a list, a dict built earlier) silently stops being the object the model actually uses. Reading `search_done`/`search_result_lsb` off that stale reference shows pre-load state forever — it will never reflect what was loaded, and no exception is raised.
2. **Orphaned registry entries**: `BaseQuantizer.__init__` registers itself with the singleton `QuantizerManager` and nothing ever removes a superseded object — so each `load_state_dict()` call leaves the previous generation of quantizer objects sitting in `QuantizerManager().quantizers`, unreachable via `model.named_modules()` but still present in the registry. Empirically confirmed: a 3-quantizer model's registry grows from 3 to 6 entries after one `load_state_dict()` call onto itself. Code that iterates `mgr.quantizers.values()` directly after a load (rather than re-deriving from the model's current module tree) risks operating on dead objects with zero effect on the real model, or double-counting in diagnostics/progress output.

**How to Prevent It:**
- Always re-fetch quantizer references from the model *after* calling `load_state_dict()` — never reuse a reference captured before the call.
- After any `load_state_dict()` call whose result will be used with `QuantizerManager` (calibration search, annealing, diagnostics), call `training_harness/trainer_v2.py::_reset_and_register(model)` (or equivalent: `mgr.reset()` then walk `model.modules()` and re-register) to purge orphans before trusting the registry for anything order- or count-sensitive. This is exactly what `QATTrainerV2.fit()` does early in its sequence — before `_activate_qat()` and before any forward pass — making the production training flow safe; it is an implicit property worth keeping explicit via tests rather than relying on call-order alone.
- Never call `load_state_dict()` more than once per model lifecycle with *partial*, complementary checkpoints (e.g. one containing only weight-quantizer keys, another only activation-quantizer keys) expecting the effects to accumulate — each call recreates every quantizer's proxy from scratch, so a second call silently reverts any buffer absent from its own payload back to a freshly-constructed (uncalibrated) default, wiping the first call's effect. Merge state dicts in Python first (`{**a, **b}`) and call `load_state_dict()` exactly once.
- See `tests/test_quantizer_checkpoint_roundtrip.py` for regression tests covering stale references, registry orphaning, the `_reset_and_register` mitigation, and the double-load wipe failure mode.

## 13. Pretrained Model Fidelity — a Model That "Loads" Can Still Be Silently Wrong

**When this happens:** You wire a `timm` pretrained checkpoint into a hand-written quantized model (`utils/weight_mapping.py`, removed; on the `old_examples` branch) and the load reports success (`Loaded N/N weight tensors`, no skipped keys), but pre-training validation accuracy is far below the checkpoint's published number. `strict=False` and shape-only filtering hide every mismatch that isn't a tensor-shape mismatch. Seen across all four MobileNet loaders; ResNets were unaffected because they load by exact name-match with no architectural reconstruction.

**The Problem:** Four independent, individually-silent ways the reconstructed model can diverge from the checkpoint it loaded — none raises, and weights load "successfully" into all of them:
1. **Phantom randomly-initialised layer.** `QuantInvertedResidual` built the `expand_ratio==1` block *with* an expansion pointwise conv even though torchvision/timm omit it there. The remapper had no weights to fill it, so a Kaiming-random 1×1 conv sat at `features.3.conv.0` scrambling channels → near-random accuracy (~0.001). Fix: omit the expansion conv when `expand_ratio == 1`, matching the reference.
2. **Wrong stride.** The MobileNetV2 `c=32` stage was stride 1 instead of 2 (paper/timm value). Strides don't affect weight *shapes*, so every tensor still loads — the whole network just runs at the wrong spatial resolution and the pretrained BN stats/receptive fields no longer match → ~28% instead of ~72%.
3. **Wrong normalization.** `timm`'s `mobilenetv1_100.ra4_e3600_r224_in1k` was trained with `mean=std=0.5`, not ImageNet stats. The DALI pipeline hard-coded ImageNet mean/std for every model → ~17% instead of ~73%. **Always read the checkpoint's `pretrained_cfg` (HF `config.json`: `mean`, `std`, `crop_pct`, `input_size`) — do not assume ImageNet stats.** Normalization is now per-model via `utils/dali_pipeline.py::norm_for_model()`.
4. **Wrong activation.** Brevitas `QuantReLU` is an *unbounded* ReLU in float mode (and whenever quantization is disabled — i.e. all of float warmup/fine-tuning). MobileNetV1/V2 pretrained weights are trained with **ReLU6**; the missing ceiling cost ~16 pts (V2: 0.56→0.73) and ~9 pts (V1: 0.66→0.75). Use `models/quant_activations.py::QuantReLU6` (clamps input at 6, then `QuantReLU`) — exact ReLU6 in float mode, preserves the *unsigned* activation quantizer for QAT, correct upper-branch gradient for STE.

**How to Prevent It:** After any non-trivial weight remap, **verify the float model numerically against the reference** before trusting it — build the `timm` model and your model, disable quantization (`training_harness/trainer_v2.py::_fully_disable_quantization`), and run both over the val set on the same loader. When the remap and architecture are correct, a quant-disabled model is *numerically identical* to `timm` (both MobileNets now match the reference to 4 decimals: V2 0.7271, V1 0.7514 on full ImageNet val). Anything short of a near-exact match means one of the four failure modes above is present. `Loaded N/N tensors` is necessary but nowhere near sufficient.

## 14. Brevitas Weight Quantizers Don't Support `torch.func` `vmap`/`jacrev` — Even the Built-In Ones

**When this happens:** You try to use `torch.func.vmap`/`torch.func.grad`/`torch.func.jacrev` (e.g. for fast per-sample gradients, as in `importance/engine.py`'s primary path — see `docs/llm/importance_analysis.md`) on *any* model containing a Brevitas `QuantConv2d`/`QuantLinear`/etc., not just ones using Quantify's own custom quantizers.

**The Problem:** Brevitas's weight quantization (including the *default* `Int8WeightPerTensorFloat` injector, with no Quantify code involved at all) goes through a `torch.autograd.Function` internally for the STE rounding step. Any `autograd.Function` used under `torch.func` transforms must implement the `setup_context` staticmethod (see https://pytorch.org/docs/main/notes/extending.func.html); Brevitas's does not. The failure is a `RuntimeError`, not silent wrong output:
```
RuntimeError: In order to use an autograd.Function with functorch transforms
(vmap, grad, jvp, jacrev, ...), it must override the setup_context staticmethod.
```
This means **every** Brevitas-quantized model (Quantify's fixed-point quantizers included) needs a non-`vmap` fallback for any `torch.func`-based analysis — verified empirically on a plain `qnn.QuantConv2d(weight_bit_width=8)` with no custom quantizer at all.

**How to Prevent It:**
- Never assume `vmap`/`jacrev`/`grad` will work on a Brevitas-quantized model without a fallback path; always wrap the attempt in `try/except` and fall back to a plain per-sample loop (regular `backward()` calls work fine — this is standard autograd, exactly what training already exercises).
- If you need per-sample gradients *without* a full per-sample loop and don't need `abs()` of them, remember: summing a batched output column over the batch dimension before calling one plain `.backward()` gives you the exact per-sample gradient in every sample's slot of any *activation* tensor's `.grad` (not a shared parameter's — those only give you the sum) — no `vmap` needed. See `importance/engine.py::_eager_pass`.

## 15. `AdaptiveAvgPool2d(target_size)` Fails ONNX Export Unless `target_size` Evenly Divides the Feature Map

**When this happens:** You use `nn.AdaptiveAvgPool2d(k)` with `k > 1` (e.g. `AdaptiveAvgPool2d(4)`) to pool down to a fixed spatial size before a `Linear` head, then export to ONNX with `utils/onnx_export.py::export_onnx_with_io` (legacy TorchScript exporter, required per pitfall #3).

**The Problem:** PyTorch's legacy ONNX exporter only supports `adaptive_avg_pool2d` when the target output size evenly divides the input feature map size (it lowers to a plain `AveragePool` with a computed stride/kernel, which only works for exact divisors). Training and plain inference work fine either way — the failure only appears at export time, for the specific conv-stride/input-size combination that produces a non-divisible feature map. Concretely: a 28x28 MNIST input through one stride-2 conv gives a 14x14 feature map; `AdaptiveAvgPool2d(4)` (14 is not divisible by 4) raises `SymbolicValueError: Unsupported: ONNX export of operator adaptive_avg_pool2d, output size that are not factor of input size` — while the exact same model trains and runs normally, so this is easy to not notice until export time, potentially several checkpoints into training.

**How to Prevent It:**
- Prefer `nn.AdaptiveAvgPool2d(1)` (global average pool) before the head — it always divides evenly (any size / 1) and is already this repo's documented pattern (CLAUDE.md pitfall #1) for pooling into a quantized `Linear`/`QuantLinear` layer.
- If you need a larger pooled spatial size, pick a target that evenly divides the *actual* feature map size for your specific input resolution and strides, not just a size that looks reasonable — recompute it if you change any conv's stride or the input resolution.
- Since this only fails at export, test `export_onnx_with_io` (or at least trace the model with `torch.onnx.export(..., dynamo=False)`) as part of validating any new architecture, not just a forward pass — see `scripts/train_qat_and_export_onnx.py` for a script that exports every saved training checkpoint, which is exactly when this was caught.

## 16. A Quantizer Mid-Annealing Exports a `Mul`/`Add` Float-Weight Blend Instead of the Quantized Value

**When this happens:** You export to ONNX a checkpoint saved *during* QAT annealing (`BaseQuantizer.annealing_alpha` between 0 and 1 — the ramp `AnnealingBlendFn` uses to blend `(1-alpha)*float_weight + alpha*quantized_weight` as training progresses; see `quantizers/base_quantizer.py`). `QATTrainerV2`'s per-epoch checkpoints can easily land here, especially early in the `[QAT]` phase right after `[qat_sched] Epoch N: fake-quantization ENABLED`.

**The Problem:** `BaseQuantizer.forward()` only emits a clean `quantized`-only graph when `annealing_alpha == 1.0`; for any `alpha < 1.0` it routes through `AnnealingBlendFn.apply(x, quantized, alpha)`. That `autograd.Function` has no `symbolic` method (unlike `FixedPointQuantFn`), so the legacy TorchScript exporter traces straight through its `forward()` arithmetic instead of emitting one clean op. The result: right after the `FixedPointQuant` node, the exported graph gets a `Mul` (by the `alpha` constant) then an `Add` (of a `(1-alpha)*original_float_weight` constant) before the value reaches `Conv`/`Gemm` — i.e. the "quantized" weight actually baked into the ONNX graph is a blend that still contains the raw float weight, not a real quantized value. Verified by forcing `annealing_alpha.fill_(0.5)` on a calibrated quantizer and exporting: the graph shows exactly `FixedPointQuant -> Mul -> Add -> Conv` instead of `FixedPointQuant -> Conv`.

**How to Prevent It:** `utils/onnx_export.py::export_onnx_with_io` now handles this automatically (`freeze_annealing=True` by default, added after this was reported): before tracing, it snapshots every `BaseQuantizer`'s `annealing_alpha`, forces each to `1.0`, exports (and runs the reference forward pass for the embedded dummy I/O) with that frozen state, then restores the original values in a `finally` block — even if export raises (e.g. an uncalibrated quantizer elsewhere in the model). Don't call `torch.onnx.export` directly on a Quantify model that might still be mid-anneal without doing this yourself; use `export_onnx_with_io`. See `tests/test_fixedpoint_onnx_export.py::TestAnnealingFrozenForExport` for the regression tests, including one confirming `freeze_annealing=False` reproduces the original leak.

## 17. "Maximize Unique Quantized Values" Is the Wrong Calibration Objective for Activations — It Clips Outliers

**When this happens:** Weight quantizers calibrate correctly, but activation quantizers destroy accuracy in real (non-synthetic) evaluation, because rare outlier activations get clamped almost to zero while the dense bulk of the distribution is finely resolved.

**The Problem:** `find_optimal_lsb` (`quantizers/fixedpoint_per_tensor.py`) used to select the LSB (step size) that **maximizes the number of unique quantized output values** for both weights and activations, with `prefer_high_lsb=True` for `quantizer_role == "activation"` only breaking *ties* toward a wider range. This objective is structurally biased against outliers: for a typical activation distribution (dense cluster near zero + a handful of rare extreme values), a **narrow/fine** grid resolves the dense bulk into far more distinct codes than a **wide/coarse** grid does — so it wins the "maximize unique count" comparison outright, not just on a tie. The tie-break for activations never fires in this common case, so outliers get clamped to the edge of a much-too-narrow range. Verified empirically: for a batch of `N(0, 0.1)` values plus two `±5.0` outliers quantized to 8 bits, the old objective clamped the outliers to `±0.25` (an error of ~4.75) while resolving the bulk to 256 unique codes.

**How to Prevent It:** For `prefer_high_lsb=True` (activations), `find_optimal_lsb` now uses a **coverage-first** rule instead of maximizing unique-value count: pick the *finest* (lowest) LSB whose representable range still covers the observed `abs_max` without clipping it. This guarantees the full observed range — including outliers — survives calibration, at the cost of coarser resolution on the dense bulk (an explicit, correct tradeoff for activations, where saturating a real outlier corrupts every downstream computation that depends on it, unlike weights where finer resolution of the bulk is usually more valuable). Weight calibration (`prefer_high_lsb=False`) still maximizes unique-value count, ties broken by SAD — but see pitfall #20: it's no longer *unconstrained* while doing so, for the same outlier-clipping reason.

Note this remains a **single-batch** calibration: `search_done` flips to `True` after the very first forward pass that reaches an uncalibrated quantizer (`quantizers/base_quantizer.py`), so whichever batch triggers calibration must itself contain the worst-case outlier for this fix to help — there is no multi-batch min/max aggregation across calibration batches today. If outliers appear only in later calibration batches, they will still be clipped.

## 18. `disable_quantization()` Used To Compute And Discard a Full Quantized Tensor On Every Forward Call

**When this happens:** `QuantizerManager().disable_quantization()` (float warmup, or any code that wants a model to run in plain float) is active, and the model does a forward pass — with the default `quantization_start_gap=0`, on every single one.

**The Problem:** `disable_quantization()` only set `annealing_alpha=0` (and `annealing_alpha_step=0`). It did **not** stop `BaseQuantizer.forward()` from running `_calibrate()` (once) and then `_quantize()` (scale/round/clamp — real, non-trivial compute) on *every* forward call; the gate that's actually supposed to short-circuit `forward()` before any of that (`inference_counter < inference_sequence_id * quantization_start_gap`) never fires here because `quantization_start_gap` defaults to `0`, so `0 < 0` is always `False`. The fully-computed fake-quantized tensor was then thrown away by `AnnealingBlendFn.apply(x, quantized, alpha=0.0)`, which blends 100% back to the original float `x` — so the *output* was correct, but the quantize math ran and was discarded, every call. Measured on a real ~1,700-parameter, 18-quantizer model (RTX 4090, batch=256): plain PyTorch 0.841s/epoch → Brevitas module wrapping only 0.949s → permanently gated (never quantizes) 1.332s → `disable_quantization()` as it worked before this fix 2.316s. That last +0.984s was pure waste with zero effect on the output, and dwarfed any `.item()`-sync cost (pitfall context: this was found while investigating why the sync-reduction work above didn't fix a "GPU slower than CPU" report — the syncs were real but not the dominant cost for a model this small).

**How to Prevent It:** `QuantizerManager` now has a `quantization_globally_disabled` flag (`quantizers/manager.py`), set by `disable_quantization()` / cleared by `enable_quantization()`, that `BaseQuantizer.forward()` checks **first**, before the gating logic — skipping calibration and quantize compute entirely, not just discarding the result. One thing this broke on the first attempt, worth knowing if you add another method that should "really" turn quantization on: `training_harness/trainer_v2.py::_activate_qat()` (the actual QAT-activation code path) calls `QuantizerManager().set_annealing_for_n_inferences(...)` directly and **never** calls `enable_quantization()` — so `set_annealing_for_n_inferences()` also has to clear `quantization_globally_disabled` itself, or a model that started with `disable_quantization()` during float warmup would stay hard-disabled forever, silently never quantizing anything through the rest of training. See `tests/test_quantization_hard_disable.py` for the regression tests, including the specific disable → `set_annealing_for_n_inferences()` (no `enable_quantization()`) sequence.

## 19. Scale-Factor Tracking And ONNX Export Both Used To Silently Bypass `quantization_start_gap`

**When this happens:** QAT is active with a non-trivial `quantization_start_gap` (meant to stagger which quantizer starts quantizing after how many real training forward passes), and either (a) `track_scale_factors=True` (the default in `QATScheduleConfigV2`) runs `collect_scale_factors()` once per epoch, or (b) a checkpoint is saved with its usual ONNX export (`CheckpointManager.save()` → `_export_onnx()`, every epoch by default).

**The Problem:** Two independent code paths ran a *real* forward pass through `BaseQuantizer.forward()` outside the normal, gated training loop, and neither one was isolated from it:

1. **`collect_scale_factors()`** (`training_harness/schedulers.py`) reads each Brevitas proxy's `.scale()` to log it. For a `WeightQuantProxyFromInjector` whose weight hasn't been quantized yet, Brevitas's own `retrieve_attribute()` computes this by calling `self.__call__(weight)` — i.e. it runs the quantizer's `forward()` on the *live model weight*, as a side effect of merely reading a diagnostic. This call happens once per epoch, in eval mode, the moment QAT activates — before any real training batch of the new phase runs. Any quantizer whose staggered gate threshold is `inference_sequence_id * quantization_start_gap == 0` (always true for whichever quantizer is reached *first* in forward order) calibrated, opened its gate, and started annealing on this call — the very instant QAT activated, regardless of the configured gap.
2. **`export_onnx_with_io()`** (`utils/onnx_export.py`) runs two more real forward passes outside training: the `torch.onnx.export()` trace itself, and a `model(dummy_input)` call afterward to embed a reference input/output pair. A not-yet-calibrated quantizer reached by either one calibrated against meaningless dummy data (e.g. the hardcoded `torch.randn(1, 3, 32, 32)` fallback in `CheckpointManager._export_onnx` when no real `dummy_input` is supplied) instead of real training data. Separately, `_freeze_annealing()`'s temporary `annealing_alpha=1.0` (needed so the export shows a clean quantized value, not a float/quantized blend — pitfall #16) could trip the one-shot "annealing complete" log flag for a quantizer that was for real still mid-anneal, permanently suppressing the real completion event later in training.

Both together produce exactly the symptom that's easy to misdiagnose as user error: a quantizer's calibration/gate-open/annealing-started events appear to fire **immediately** when QAT starts, no matter what `quantization_start_gap` is set to — because the first thing to reach that quantizer after activation wasn't a real, gated training batch, it was one of these side-effecting diagnostic/checkpoint calls.

**How to Prevent It:**
- `collect_scale_factors()` now skips any proxy whose underlying `tensor_quant` is a `BaseQuantizer` with `search_done_value == False` instead of calling `.scale()` on it — no scale to report yet, and no side-effecting forward pass either.
- `export_onnx_with_io()` now calls `_freeze_uncalibrated(model)` before tracing: every not-yet-calibrated quantizer gets `force_passthrough_for_export=True`, short-circuiting `BaseQuantizer.forward()` to a plain float passthrough (checked *before* gating/calibration) for the duration of the export, then restored. This is also the more accurate export anyway — a quantizer that hasn't started quantizing in the live model shouldn't show a `Quantify::FixedPointQuant` node with a bogus, uncalibrated LSB.
- `export_onnx_with_io()` also calls `_suppress_lifecycle_logging(model)`, setting `suppress_lifecycle_logging=True` on *every* quantizer (not just uncalibrated ones) for the duration of the export. `BaseQuantizer`'s four one-shot log blocks (gate opened / calibration completed-rerun / annealing started / annealing complete) now check this flag and, when set, skip the block entirely — including not setting the one-shot flag itself — so the real event still logs normally on a later genuine training forward pass instead of being permanently eaten.
- `export_onnx_with_io()` now also restores the model's original `.training` mode in its `finally` block (previously it called `model.eval()` and never restored it) — harmless when called from the training harness (every epoch starts with an explicit `model.train(is_train)` regardless), but a real footgun for any other caller, including a quantizer's own gating-counter increment (`if self.training: inference_counter += 1`) silently going missing for whatever forward pass follows a manual export call.
- See `tests/test_calibration_export_isolation.py` for the regression tests, including an end-to-end repro that interleaves real training batches with `collect_scale_factors()`/`export_onnx_with_io()` calls and asserts the staggered gap is honored to the batch.

## 20. Weight/Bias Calibration's "Maximize Unique Values" Objective Needed a Clipping Ceiling Too

**When this happens:** A weight or bias tensor has a dense bulk near zero plus a handful of large outliers (common for both — e.g. a few large-magnitude filter weights, or a bias channel with one unusually large shift) and `prefer_high_lsb=False` calibration (weights/biases; see pitfall #17) runs.

**The Problem:** The weight-mode objective — maximize the number of unique quantized output values, ties broken by SAD — has no awareness of clipping at all. Exactly like the activation case in pitfall #17, a narrow/fine grid packs far more distinct codes into the dense bulk than a wide/coarse grid does, so it can win the "maximize unique count" comparison outright while clamping a real, meaningful fraction of the outlier values to the grid's edge. Unlike activations (fixed via the separate coverage-first rule), weights legitimately *do* want the bulk resolved as finely as possible — the fix isn't "never clip" (pitfall #17's activation fix would throw away all that resolution for one outlier), it's "don't clip *too much*".

**How to Prevent It:** `find_optimal_lsb` gained a `max_clip_pct` parameter: any candidate LSB whose clipped-value percentage exceeds it is disqualified from the "maximize unique count" selection, regardless of how good its unique-count/SAD would otherwise be. `FixedPointPerTensorQuantizer._calibrate` looks up the ceiling from `_MAX_CLIP_PCT_BY_ROLE` by `quantizer_role`:
- `"weight"` → 15.0 (at most 15% of weight values may be clipped)
- `"bias"` → 0.0 (a bias must never be clipped at all — a clipped bias shifts every output of that channel by a fixed, wrong amount on every single forward pass, unlike a weight's error which at least varies with the input)
- anything else (`"activation"`, `"unknown"`) → `None`, unconstrained — activations keep their own separate coverage-first rule (pitfall #17) untouched, and a standalone quantizer with no role set keeps the pre-existing unconstrained behavior.

"Clipped" means outside the representable `[q_min, q_max]` grid range at the candidate LSB — e.g. for 5 values `[0.1, 0.2, 0.3, 0.8, 1.1]` and a range capped at 0.5, 2 of 5 (40%) clip. The search range (`search_lo`..`search_hi`, centered on the LSB that exactly spans `abs_max` with zero clipping) always includes LSBs coarse enough to clip nothing, so there's always at least one qualifying candidate — `find_optimal_lsb` also keeps a least-clipping fallback in case that assumption were ever violated, rather than silently calibrating against an over-clipping grid.

See `tests/test_clip_ceiling_calibration.py` for the regression tests, including the literal 40%-clipping example above, both the 15%/0% ceilings end-to-end through the real `FixedPointPerTensorQuantizer`/Brevitas injector wiring, and a direct before/after comparison showing the constrained LSB is coarser-or-equal to the old unconstrained one on the same outlier data.

## 21. Activation Input Quantizers Need Their Own Bit-Width and Range Rules — Not Just a Copy of the Output's

**When this happens:** `quantizers/activations.py`'s eight quantized activation modules (`QuantReLU`, `QuantReLU6`, `QuantSigmoid`, `QuantTanh`, `QuantSiLU`, `QuantGELU`, `QuantLeakyReLU`, `QuantSoftmax`) gained a *second* fixed-point quantizer — one on the input (pre-activation value), in addition to the existing output quantizer — matching Quantify's general default of quantizing both sides of a nonlinearity.

**The Problem (two distinct ones, fixed together):**

1. **Wasting a sign bit.** An activation whose output is structurally forced non-negative (ReLU, ReLU6, Sigmoid, Softmax) never needs a sign bit on its *output* quantizer — every bit of `bit_width` goes to magnitude there. If the *input* quantizer naively used the same `bit_width`, it would waste resolution: pre-activation values are typically signed (that's often the whole point of the activation — e.g. ReLU's job is to zero out the negative half), so a plain `bit_width`-bit signed input quantizer has one fewer magnitude bit than the unsigned `bit_width`-bit output quantizer sitting right next to it.
2. **Wasted range from saturating activations.** ReLU6 hard-clips its output to `[0, 6]`; Sigmoid and Tanh saturate asymptotically. If the input quantizer's calibration (coverage-first — pitfall #17) runs against a batch containing even one huge pre-activation outlier (e.g. an unconverged early-training weight producing a stray value of hundreds), it sizes its *entire* representable range to cover that outlier — spending nearly all its resolution on a region the activation itself clips/saturates away immediately afterward, and coarsening resolution in the small, actually-meaningful region near the activation's interesting range. Concretely: an 8-bit ReLU6 input quantizer calibrating against a batch with an outlier at 500 would pick an LSB covering roughly `[-500, 500]`, even though literally nothing beyond `[0, 6]` (give or take some headroom) changes the output at all.

**How to Prevent It:**
- **Bit-width asymmetry**: `input_bit_width` defaults to `bit_width + 1` for activations with a structurally non-negative output (ReLU, ReLU6, Sigmoid, Softmax), and plain `bit_width` for activations whose output can be negative (Tanh, SiLU, GELU, LeakyReLU) — see `_input_bit_width()` in `quantizers/activations.py`. Always overridable via an explicit `input_bit_width=` kwarg.
- **Saturation-aware range cap**: `find_optimal_lsb` gained a `max_abs_value` parameter (`quantizers/fixedpoint_per_tensor.py`) that caps the observed `abs_max` *before* it drives LSB selection — any real input beyond the cap simply gets clipped by the quantizer, which is fine, since the activation was going to clip/saturate it right afterward anyway. `FixedPointPerTensorQuantizer` threads this through from a new `max_abs_value` constructor parameter. Only ReLU6 (saturation point 6), Sigmoid, and Tanh (saturation points 6 and 3 respectively — exactly related, since `sigmoid(x) = (1 + tanh(x/2)) / 2`, so Sigmoid's natural x-scale is double Tanh's) get a default cap: **the raw saturation point itself**, not padded up to any power of two or other multiple — see pitfall #23 for why an earlier version of this cap (padded to the next power of two) was itself a bug. ReLU (no upper bound), SiLU/GELU (grow ~linearly for large positive input, no upper saturation), LeakyReLU (unbounded both directions), and Softmax (useful range depends on the *relative* spread of logits, not an absolute magnitude) are never capped this way.
- Both knobs thread through Brevitas's own `input_`-kwarg-prefix convention for the three activations subclassing Brevitas's built-in `QuantReLU`/`QuantSigmoid`/`QuantTanh` (verified empirically: passing `input_bit_width=`/`input_max_abs_value=` to the Brevitas layer constructor resolves to `FixedPointPerTensorQuantizer(bit_width=..., max_abs_value=...)` on the `input_quant` proxy specifically, leaving `act_quant` untouched) — any constructor parameter Brevitas's dependency-injection system doesn't already know about (i.e. one that was never added to `FixedPointPerTensorQuantizer.__init__`'s signature) is silently dropped rather than raising, which is how this was discovered and verified during implementation.
- `quantizers/naming.py`'s suffix table was missing `.input_quant.fused_activation_quant_proxy.tensor_quant` (only had the un-fused `.input_quant.tensor_quant`) — Brevitas's native dual-quantizer layers (`QuantReLU`/`Sigmoid`/`Tanh` with both `input_quant=` and `act_quant=` set) nest the input proxy's `tensor_quant` the same fused way the output one already did, so without this fix `assign_descriptive_quant_ids` silently fell through to an ugly-but-functional literal-path fallback (role `""`) for every activation's input quantizer instead of `"act_in"`.

**A subtlety found while writing `utils/activation_lsb_sweep.py`'s sanity checks (below):** coverage-first (pitfall #17) sizes the grid using *only* the positive-code count (`n_positive_codes = 2**(bit_width-1)-1` for signed) — it never looks at the one extra negative code two's complement gives you, so whether a given `(lsb, bit_width)` setting counts as "within the cap" must be judged against `max_value` (`integer_max * step`), not `max(|min_value|, |max_value|)`. Also, because coverage-first only guarantees it *covers* the (possibly capped) target — not that the resulting grid stays under the cap — the finest LSB that still covers a cap of 6.0 can have an actual representable max of 7.96875 (one step coarser would stop covering it). That's expected overshoot from power-of-two grid granularity, not a guardrail failure; the real invariant to check is that capping makes calibration against outlier data behave *identically* to calibrating against data whose `abs_max` was the cap all along — see `utils/activation_lsb_sweep.py`'s module docstring and `tests/test_activation_lsb_sweep.py::TestAllowedColumnMatchesRealCalibration`.

**Verification:** `tests/test_activation_io_quantizers.py` was written *before* any of this was implemented and confirmed red (57 failures — no input quantizer existed at all) specifically so the guardrails' absence was demonstrably provable, not just assumed; it then went green after implementation, including explicit "not too strict" tests (`TestGuardrailIsNotTooStrict`) verifying normal in-range data is never clipped by the cap and that ReLU/SiLU/GELU/LeakyReLU/Softmax are never range-constrained at all. `utils/activation_lsb_sweep.py` prints, for any activation and a swept range of LSB settings at a fixed bit-width, a table of `(lsb, msb, bit_width, min_value, max_value, allowed)` — run it directly (`python -m utils.activation_lsb_sweep`) to see exactly which LSB settings each activation's input quantizer would and wouldn't be allowed to select. `tests/test_activation_lsb_sweep.py` turns that same table into regression tests: the cap values themselves (ReLU6/Sigmoid == 6, Tanh == 3 — see pitfall #23 for why these are no longer power-of-two-padded), that `representable_range()` matches the real quantizer's clamp, that every activation's float output stays finite and within its theoretical bounds at the row's representable extremes, and the allowed/rejected equivalence check described above.

## 22. Making Exported ONNX Models Self-Contained: `g.op()`'s Type-Suffix Is NOT the Exported Attribute Name

**When this happens:** Exported `.onnx` files are only useful for graph inspection (pitfall #8) — loading one in plain `onnxruntime.InferenceSession` fails on every `Quantify::*` node, since ORT has no registered kernel for a custom domain op. Making the model genuinely self-contained (loadable and runnable in vanilla ONNX Runtime, zero custom op registration) uses a standard, spec-compliant mechanism: an **ONNX local Function** (`onnx.FunctionProto`) embedded in the model, implementing the custom op's exact math with only standard ONNX operators (Clip, Round, Floor, Sigmoid, Erf, ArgMin, Gather, ...). Any ONNX-Runtime-conformant executor transparently expands and runs a node whose `(domain, op_type)` matches an embedded function — this is part of the ONNX spec, not a Quantify extension. A node's own attributes parameterize the function body via `AttributeProto.ref_attr_name`: a `Constant` node inside the function body declares `ref_attr_name="scale"`, and at each call site that constant takes the value of *that specific node's* own `scale` attribute.

**The Problem:** Building the first function body (for `Quantify::FixedPointQuant`) and testing it against a *real* exported model (not a hand-built one) failed immediately with `ShapeInferenceError: One and only one of the attributes 'value', 'value_*' ... must be specified for a Constant node` — even though the exact same `ref_attr_name` technique worked perfectly in an isolated proof-of-concept model. The cause: **PyTorch's ONNX exporter strips the type-suffix off a `g.op()` kwarg when it writes the actual node attribute.** `g.op("Quantify::FixedPointQuant", x, scale_f=scale_val, ...)` in Python becomes an attribute literally named `scale` (not `scale_f`) on the exported node — the `_f`/`_i`/`_s`/`_t`/`_b` suffix is pure Python-side syntax sugar telling `g.op()` which protobuf field (`f`/`i`/`s`/`t`) to populate, and is discarded from the name once written. A hand-built ONNX graph via `onnx.helper.make_node(..., scale_f=0.5)` does NOT strip it (that path has no such convention at all — the attribute really is named `"scale_f"`), which is exactly why the isolated proof-of-concept (no PyTorch exporter involved) worked while the real export didn't: confirmed by extracting the actual `FixedPointQuant` node from a real exported model and printing its attribute names directly (`scale`, `zero_point`, `lsb`, `bit_width`, `signed`, `narrow_range`, `rounding_mode`, `quantized_ints` — all suffix-free), then reproducing the failure in a minimal graph using that exact node.

**How to Prevent It:**
- Every `ref_attr_name` in a function body (`utils/onnx_self_contained.py`) must be the **stripped** name (`"scale"`, not `"scale_f"`), matching what the real exported node will actually carry — not the `g.op()` kwarg spelling.
- A new attribute added specifically to support this feature can collide with an *existing* attribute after stripping: e.g. a naively-named `rounding_mode_i` (int-encoded rounding mode, needed because ONNX has no string-equality op to dispatch on the existing `rounding_mode_s`) strips to `rounding_mode` — identical to what `rounding_mode_s` already strips to. Both `quantizers/fixedpoint_per_tensor.py`'s new rounding-mode-code attribute and `quantizers/activations.py::GELUFn`'s new approximate-mode-code attribute are therefore named `..._code_i` (`rounding_mode_code_i`/`approximate_code_i`, stripping to `rounding_mode_code`/`approximate_code`) specifically to avoid this collision — not because `_code_i` means anything special, purely to not collide post-stripping with `rounding_mode_s`/`approximate_s`.
- Verify by extracting a real node from a real exported model (`next(n for n in onnx.load(path).graph.node if n.op_type == "...")`) and printing its attribute names directly, rather than trusting the `g.op()` kwarg spelling — this is also exactly how the bug above was root-caused, by bisecting a hand-built minimal repro against the real exported node until they matched.

**A second, unrelated bug this work surfaced:** `quantizers/coefficient_per_tensor_weights.py::CoefficientQuantFn.forward()` cached `quantized.cpu()` (no `.detach()`) for later embedding as a `quantized_values_t` node attribute during ONNX export. Since `quantized` can carry `requires_grad=True` (derived from `x`, typically a weight `Parameter`), embedding it as a `g.op()` tensor attribute hit PyTorch's `!v.requires_grad()` internal assert — a real, pre-existing bug, simply never hit before because nothing had exercised `CoefficientQuantFn`'s ONNX export path with a `requires_grad=True` input end-to-end until this work's self-contained-execution tests did. Fixed by caching `quantized.detach().cpu()` instead — the *real* output used for the STE backward (returned separately, further down in `forward()`) is untouched; only the cached introspection copy is detached.

**Verification:** `tests/test_onnx_self_contained.py` exports a real model for every custom op this project emits (`FixedPointQuant` across all 3 rounding modes and `narrow_range`; all 8 `quantizers/activations.py` modules including both `GELU` approximate variants; `CoefficientQuant`), loads it with raw `onnx.load` + `onnx.checker.check_model`, runs it through `onnxruntime.InferenceSession(providers=["CPUExecutionProvider"])` with zero custom ops registered, and compares against the eager PyTorch output.

## 23. An Activation's Saturation-Aware Input Cap Must Be the Exact Saturation Value, Not Padded to the Next Power of Two

**When this happens:** Inspecting a real exported model node-by-node (`.../conv5_DP/act/input_quant/.../FixedPointQuant`) surfaced a layer where the INPUT quantizer (`lsb=-4`, step 0.0625) was *coarser* than the OUTPUT quantizer (`lsb=-5`, step 0.03125) for the exact same real-valued region `[0, 6]`, on a ReLU6 activation. Since the output can never be finer than what survived the input side, the output quantizer's apparent extra precision was illusory — the whole activation's achievable resolution was silently bottlenecked by the input quantizer, to well under half of what its configured bit-width should deliver.

**The Problem:** Pitfall #21 introduced a saturation-aware `max_abs_value` cap for ReLU6/Sigmoid/Tanh's input quantizer, reasoned at the time to need padding up to **the next power of two at or above** the activation's exact saturation point (ReLU6/Sigmoid's 6.0 → cap 8.0; Tanh's 3.0 → cap 4.0), on the theory that a non-power-of-two cap would "forbid the one LSB setting that actually matches the saturation point tightest." That reasoning was simply wrong. Coverage-first (`prefer_high_lsb=True` — pitfall #17, the correct and *unchanged* calibration rule for activations) already searches for the finest LSB whose representable range still covers whatever `abs_max` (here, the cap) it's handed — power-of-two or not. Padding the cap itself up from 6.0 to 8.0 doesn't unlock a tighter-matching LSB; it just forces that search to cover a *bigger* target, landing one full bit coarser than necessary (`lsb=-4`, `q_max=15.9375` vs. the achievable `lsb=-5`, `q_max=7.96875`) — pure wasted resolution on headroom the activation (ReLU6's hard clip; Sigmoid/Tanh's saturation) throws away immediately afterward regardless.

Note what did *not* need to change: the calibration **algorithm**. This is still activation-role coverage-first, same as every other activation input/output quantizer — weight-style ("maximize unique quantized values," pitfall #17/#20) was considered and explicitly rejected, since it optimizes a fundamentally different objective (density of codes in the bulk of the distribution, tolerating clipping) that has nothing to do with what an *activation* quantizer is for (never clip real signal; only the explicit, deliberate saturation cap is allowed to clip, and only because the activation clips it too). The bug was purely in the cap *value* fed into that unchanged algorithm.

**How to Prevent It:**
- `_input_max_abs_value()` in `quantizers/activations.py` now returns the raw saturation constant (`_RELU6_SATURATION`/`_TANH_SATURATION`/`_SIGMOID_SATURATION`) directly — `_next_pow2_at_least()` was deleted entirely, not worked around.
- When adding a saturation-aware cap for a new activation, use the activation's exact mathematical saturation/clip point as the cap. Do not pad it to a "nicer" number for the fixed-point grid's own sake — coverage-first's search doesn't need that, and padding only costs resolution.
- The general lesson: a guardrail that looks internally self-consistent (the cap mechanism itself worked exactly as designed — it faithfully capped at whatever value it was given) can still be a severe regression if the *value* it was configured with is wrong. Test the guardrail's effect on the thing that actually matters end-to-end, not just the mechanism in isolation (see the next bullet).

**Verification:** `tests/test_activation_input_cap_exactness.py` was written *first*, confirmed red against the pre-fix (power-of-two-padded) behavior (7 of 9 cases failing), then the fix applied, then confirmed green — covering, as separate assumptions: (A1) the calibrated input range tracks the exact saturation point rather than a padded version of it; (A2) the module's cap introduces no hidden padding beyond the documented saturation constant, by comparing against calibrating `find_optimal_lsb` directly with `max_abs_value=<raw saturation constant>`; (A3) **the specific end-to-end check this bug demanded**: feed outlier-containing data through the FULL `input_quant -> activation -> output_quant` pipeline and count the number of *distinct values that survive to the very end* — asserting it's close to what the output quantizer's own bit-width should support, not silently capped far below it by an over-coarse input stage (this is the check that would have caught the original bug; neither of the two existing test files for this feature, `test_activation_io_quantizers.py`/`test_activation_lsb_sweep.py`, had ever looked past the guardrail's own internal self-consistency to the pipeline's actual delivered resolution); (A4) the fix doesn't make the guardrail stricter than before for data that never approaches the saturation point (still just a ceiling, never a replacement for normal calibration). `tests/test_activation_lsb_sweep.py::TestCapValuesMatchExactSaturationPoint` (previously `TestCapValuesAreNextPowerOfTwo`, asserting the now-known-wrong values) was updated to assert the corrected cap values (6.0/6.0/3.0).

## 24. "Runs in onnxruntime" Is Not "Canonical": Rank-Dependent Dense, PyTorch Padding, Input Glue, and Plain Activations

**When this happens:** Downstream tooling (hardware code generators etc.) consumes Quantify's ONNX exports node by node. A survey of 70 real exports showed graphs that ran fine in ORT but were structurally non-canonical in four ways.

**The Problem:**
- **Dense form depended on input rank, not on the layer.** A Linear on a 2-D input lowered to `Gemm(transB=1)`; the same layer on a 3-D input (transformers/LSTMs) lowered to `FixedPointQuant(W) -> Transpose -> MatMul` + a separate `Add`. A bias-less Linear additionally depended on `inject_zero_biases`, which **mutated the live model** (added a real `bias` Parameter that stayed after export).
- **PyTorch symmetric padding is not TF SAME.** `padding=k//2` at stride 2 on an *even* input (e.g. 32x32, k3 s2 -> pads `1,1,1,1`) gives the same output shape as TF SAME (`0,0,1,1`) but every value is shifted by one pixel. `ceil_mode=True` pools and odd cases like k(10,4) s2 pads `5,1,5,1` have the same problem. Brevitas' own `QuantConv2d(padding='same')` at stride > 1 is correct numerically but exports as `Pad -> Conv`.
- **Glue between the graph input and the first layer** (`Unsqueeze`, `Gather -> Transpose`, `Split/Squeeze`, mask logic) — the consumer has to special-case it.
- **Quantify's ReLU/Sigmoid/Tanh/LeakyReLU/Softmax lowered to the native ONNX op**, indistinguishable from an unquantized `nn.ReLU` that slipped through.

**How to Prevent It** (all enforced by `export_onnx_with_io(..., canonical_checks="raise")`, see `utils/onnx_canonical.py`):
- Every `nn.Linear` exports as one `Quantify::Dense(x, W[out,in], b)` via `quantizers/layers.py::DenseFn`. `dense_export` patches instance attributes (`inner_forward_impl` for Brevitas layers, `forward` for plain Linears) **only for the duration of the trace**, so nothing is left on the model; a missing bias is a zero initializer. The function body (Transpose/MatMul/Add) lives in the embedded FunctionProto, never in the graph. A Linear that bypasses its module (`nn.MultiheadAttention` calls `F.linear` on its own weights) is caught by the Gemm / constant-MatMul / weight-Transpose checks plus a Linear-call-count vs. Dense-node-count comparison.
- Use `quantizers.layers.QuantConv1d/2d`, `MaxPool1d/2d` (and `QuantAvgPool1d/2d`) with `padding="same"` (any stride/kernel/dilation) — one node with explicit TF-SAME pads; AvgPool uses `count_include_pad=0`, matching TF/ONNX. The pads check needs shapes, so it runs `onnx.shape_inference` on a copy with the Quantify FunctionProtos embedded (shape inference sees through them).
- Feed the graph input already in the shape the first layer expects.
- Custom-op shims that PyTorch would otherwise lower natively are applied **only while `torch.onnx.is_in_onnx_export()`** (`_export_as` in `quantizers/activations.py`) — training keeps the plain op, its exact gradient, and no extra autograd node. For the Brevitas-based `QuantReLU/QuantSigmoid/QuantTanh`, swapping the `act_impl` class (a subclass of the original, parameter-free) keeps every Brevitas `isinstance` check and the state_dict keys unchanged.

**Gotchas hit while building this:**
- onnxruntime rejects dilation with `auto_pad=SAME_UPPER`, so it can't directly serve as a SAME oracle for dilated convs — expand the kernel with zeros (effective size `(k-1)*d+1`, dilation 1) instead (`tests/test_onnx_canonical_export.py::_ort_same_upper_conv`).
- A zero bias created in `forward()` is traced as a `Constant` node, not an initializer; `dense_constants_to_initializers` converts it so every Dense's W/b look alike.
- `nn.ReLU6` is a subclass of `nn.Hardtanh` — check it first when mapping plain activations to their Quantify replacements.

**Verification:** `tests/test_onnx_canonical_export.py` (Dense 2-D/3-D x bias/no-bias for QuantLinear and nn.Linear, live model unchanged; SAME conv/pool across stride 1/2, odd/even sizes, k 1/3/4/5/7, non-square kernels, dilation, 1-D/2-D, each checked against ORT's own SAME_UPPER; padding/ceil_mode/auto_pad/ConvTranspose violations; Unsqueeze/Reshape/Transpose/Gather input glue; every Quantify activation as its custom node running in ORT; plain activation inside -> raises, at the output -> allowed; LayerNorm -> warning). Running `check_onnx_graph` on the 70 reference exports reproduces the survey: 112 non-SAME pads + 3 `ceil_mode` MaxPools, and the 8 models with input glue.

## 25. A ReLU/ReLU6 Output Quantizer Calibrated Finer Than Its Input Quantizer Has Empty LSBs (and May Clip)

**When this happens:** `QuantReLU`/`QuantReLU6` have independent input and output quantizers. Each calibrates coverage-first (pitfall #17) from its own data. Because ReLU removes the negative half, the output's `abs_max` can be smaller than the input's (which is often set by a large *negative* value), so the output picks a finer LSB.

**The Problem:** ReLU only zeroes values and ReLU6 only clamps, so every output value already lies on the input quantizer's grid. Observed in an exported model: input `lsb=-3` (9-bit signed, ±32) followed by output `lsb=-4` (8-bit unsigned, 0…15.94). Every odd output code is unreachable (an empty LSB), and the output range (15.94) is half the positive range the input let through (31.9), so large activations are clipped for no gain.

**How to Prevent It:** `find_optimal_lsb(min_lsb=...)` is a hard floor on the selected LSB. `FixedPointPerTensorQuantizer(lsb_floor_link=LsbFloorLink)` reads it at calibration time from the sibling input quantizer (only if that one is calibrated). `QuantReLU` and `QuantReLU6` wire it up by default (`match_input_lsb=True`; pass `False` to opt out). The link looks the input quantizer up on every call instead of holding a reference, so it survives `load_state_dict()` proxy recreation (pitfall #12); it holds a plain strong reference to the owning module so `copy.deepcopy` rebinds it. ReLU6's floor is capped at lsb 1 so the clamp point 6 stays a grid point. Activations whose outputs are NOT a subset of the input grid (Sigmoid, Tanh, SiLU, GELU, Softmax, LeakyReLU) are deliberately untouched.

**Known limits:** the rule is applied when the *output* calibrates. It holds for the harness' recalibration path (`reset_calibration_state` resets both, input runs first). It is not re-applied if only the input recalibrates while the output stays calibrated (e.g. `preserve_calibrated` with a half-calibrated pair), and `QuantizerManager.trigger_global_recalibration()` only recalibrates the first quantizer to run (the flag is cleared after one calibration). Tests: `tests/test_relu_output_lsb_floor.py`.

## 26. A Constant Tensor Never Finishes Calibration (`search_done` Stays False) Unless `constant_ok=True`

**When this happens:** A quantizer sees a tensor with a single unique quantized value -- e.g. the frozen all-`1/N` weights or zero bias of `QuantAvgPool*d` (`quantizers/layers.py`).

**The Problem:** `FixedPointPerTensorQuantizer._save_calibration` sets `search_done = num_unique > 1`, a "nothing to calibrate" guard. For a legitimately constant tensor that never becomes true, so the quantizer recalibrates on every forward and, active in eval mode, raises "has not been calibrated".

**How to Prevent It:** `FixedPointPerTensorQuantizer(constant_ok=True)` (injector attribute `constant_ok = True`) accepts one unique value as a finished calibration. `AvgPoolWeightQuant`/`AvgPoolBiasQuant` set it. Default stays `False`. Related: the weight quantizer auto-detects `signed=False` for all-positive weights, so the 12-bit pool weights are an unsigned 12-bit grid (e.g. 1/25 -> lsb -16). Tests: `tests/test_quant_avg_pool.py`.

## 27. ONNX exports are float64 -- onnxruntime CPU can't run all of them

`export_onnx_with_io` always exports in float64 (floating params/buffers and `dummy_input` are upcast exactly for the trace, then restored; the live model is untouched), so the graph can't diverge from bit-exact hardware through float32 rounding. Consequences:

- Feed **float64** arrays to the graph (a float32 feed is an ORT "Unexpected input data type" error). Embedded dummy I/O is float64 too.
- onnxruntime's CPU provider has **no float64 kernels** for Conv, ConvTranspose, Erf, HardSigmoid, ... Run such graphs with `onnx.reference.ReferenceEvaluator` (tests: `tests/onnx_run.py::run_onnx`, ORT first, reference evaluator as fallback).
- Function bodies (`utils/onnx_self_contained.py`) must be dtype-agnostic: float constants go through `_ref_float`/`_fconst` (`CastLike` to `x`). ONNX float *attributes* are float32 by spec, so a value that matters bit-exactly must not travel as one -- `Quantify::HardSigmoid` therefore computes `Clip(x+3,0,6)/6` and ignores its `alpha`/`beta` (`float32(1/6)*x` flipped a rounding tie downstream). `LeakyRelu.alpha` is still a float32 attribute.

## 28. RMSNorm Is a Hardware Integer Datapath, Not "Float RMSNorm + Output Quantizer"

**When this happens:** Normalizing activations (Qwen/Llama-style RMSNorm) in a model that must match the FPGA bit for bit.

**The Problem:** Brevitas has no quantized RMSNorm/LayerNorm; it keeps the norm in float and only rewrites the graph around it (`MergeLnAffine`, `LayerNormToRMS`, rotations). The FPGA `rmsnorm_serial` instead computes `x*g/sqrt(mean(x^2)+eps)` in integers: an exact sum of squares, a floored digit-recurrence sqrt and restoring division (a 34-bit reciprocal mantissa), an exact product, round half to even, symmetric saturation to `+-(2^(OUT_W-1)-1)`. A float RMSNorm followed by a fixed-point output quantizer differs from that in the last LSB(s) (different rounding, no saturation-at-±max semantics, eps quantized differently). The bit-exact model also needs the formats of x, gamma and y -- so the layer has to own all three quantizers.

**How to Prevent It:** Use `quantizers.QuantRMSNorm` (`quantizers/rmsnorm.py`):
- It owns `input_quant`, `weight_quant` (gamma) and `output_quant`; their calibrated LSB/bit-width ARE the hardware generics (`X_FRAC = -lsb`, ...; `fixed_point_format()`). All three must be `FixedPointPerTensorQuantizer`s -- anything else (floating point, coefficient, `None`) raises `TypeError` at construction and at every forward (quantizers can be rebuilt by `load_state_dict`, pitfall #12).
- Input/output are built with `force_signed=True` (the datapath is signed even for all-positive calibration data) and the output with `narrow_range=True` (the hardware never emits the most negative code), so the output quantizer is the identity on the hardware result.
- Bit-exact forward only when input and gamma quantizers returned fully quantized values on this call (`BaseQuantizer.last_forward_fully_quantized`) and the output quantizer is calibrated with `annealing_alpha == 1`. Otherwise (disabled, gated, annealing, first calibration forward) it is the float RMSNorm through the output quantizer -- which is also how the output quantizer calibrates: on the float RMSNorm output.
- Gradients: float RMSNorm (STE), zeroed where the hardware saturated (per the output quantizer's `clipped_ste` mode).
- Gamma uses `RMSNormGammaQuantizer`: coverage-first (no clipping -- a clipped gamma mis-scales its channel on every forward), never finer than `2^-(G_W-1)` (hardware needs `G_FRAC < G_W`), `constant_ok` (a fresh gamma is all ones), and an all-zero gamma (`gamma_plus_one` init) is sized as if `|gamma| = 1`.
- Hardware limits are checked up front: `2*X_W - 1 + clog2(N) <= 62`, `OUT_W <= 31`.
- Export: one `Quantify::RMSNorm(x, gamma)` node carrying the generics plus derived RTL constants (`eext`, `neps`, `cf`, `c_sqn`, `max_magnitude`), between FixedPointQuant nodes. Export requires calibrated quantizers. The embedded function body is the same int64 algorithm; it must not use integer `Div` (the reference evaluator runs it through float64, inexact above 2^53) -- right shifts are `BitShift` on uint64, masks are `Mod`. `RMSNormFn.forward` pauses the TorchScript tracer while computing (the exporter's peephole pass crashes on traced int64 shift code); the node is fully defined by `symbolic()`.

**Verification:** `tests/test_quant_rmsnorm.py` -- golden vectors from the TF reference `rmsnorm_tf_fast.py` (`tests/rmsnorm_tf_golden.json`: RTL defaults, saturation, negative fractional bits, zero rows), an independent big-int reference (isqrt / floor division / RNE), the ONNX function body against the golden vectors, export structure and ONNX == torch.

## 29. LLM Layers: the 15% Weight Clip Ceiling Saturates the Outliers, and 16-Bit Activations Run Out of Range

**When this happens:** Post-training quantization of a transformer / linear-attention layer (e.g. `models/qwen3_5_gated_deltanet.py`, Qwen3.5-0.8B layer 0) with Quantify's default fixed-point quantizers.

**The Problem:** Two defaults that suit small CNNs fail on LLM layers, measured stage by stage (same float inputs, float vs fixed point):
- **Weights.** The weight rule maximises the number of distinct codes and accepts up to 15% clipped weights. On a 6144x1024 projection with outliers that picks a fine grid that saturates the largest weights -- exactly the ones that matter: `in_proj_qkv` had 6.8% error (23 dB) at 12 AND at 16 bits (more bits did not help). With `max_clip_pct=0` the same 16-bit projection is at 84 dB.
- **Activations.** Coverage-first activation quantizers must cover the largest value in the batch; LLM activations have a few huge outliers, so at 16 bits the typical values get a coarse grid (gated output 30 dB, MLP ~19 dB). 24-bit tokens fix it.
- **Wide-range intermediates of a fused nonlinearity.** Quantizing `g = -exp(A_log) * softplus(dt)` (range ~[-1e4, 0]) before `exp(g)` destroys the decay values near 1 that carry the long memory. Quantize only the input and the output of the fused elementwise function (a per-head lookup table in hardware).

**How to Prevent It:** `FixedPointPerTensorQuantizer(max_clip_pct=...)` overrides the role's ceiling (injector kwarg: `QuantLinear(..., weight_max_clip_pct=0.0)`). For LLM layers use `max_clip_pct=0`, 16-bit weights and 24-bit tokens: Qwen3.5-0.8B layer 0 at tokens 24 / weights 16 / state 32 bits reaches 61.5 dB on the layer's update over 256 recurrent tokens and leaves the full model's perplexity unchanged (23.528 -> 23.528); 24/12/32 gives 35 dB, 16/16/24 gives 23 dB (perplexity still within noise). Calibrate a recurrent layer on the inputs of ALL steps of a float run fed as one batch (`run_sequence(collect=True)`), not on the first token -- otherwise the state quantizers calibrate on an all-zero state.

**Fewer bits: tune LSBs and widths per quantizer, against a RECURRENT objective.** `utils/ptq_tuning.py` (`tune_lsbs`, `sensitivity_profile`, `allocate_bits`) with `scripts/qwen35_layer0_tune.py`: LSB tuning alone takes 24/16/32 from 51.4 to 61.7 dB; cost-based allocation then gives (full model, only layer 0 replaced, everything fixed point incl. state) ~10-bit weights / 13-15-bit tokens / 25-bit state at KL 1.6e-4 (better than GGUF Q6_K, weight-only, 2.2e-4) and ~10.8-bit weights at KL 5.9e-5 (= GGUF Q8_0, 6.2e-5). A single-step objective (states taken from the float run) is misleading for a recurrent layer: it scored 40 dB while the real recurrent run reached 16 dB, because it cut exactly the bits whose error accumulates over time (decay gate to 10 bits, state to 20). Score a recurrent layer by running it token by token from zero state (16 x 96-token segments here; batching segments is free). SmoothQuant-style equalization (`smooth_equalize`) hurt this layer (51 -> 21.5 dB at 24/16/32) and is off.

**Verification:** `tests/test_clip_ceiling_calibration.py::test_max_clip_pct_*`, `tests/test_qwen3_5_gated_deltanet.py`, `tests/test_ptq_tuning.py`, `scripts/qwen35_layer0_fixed_point.py`, `scripts/qwen35_layer0_tune.py`, `scripts/qwen35_layer0_bench.py`.

## 30. A Quantizer Directly After Another Quantizer (Double Quantization)

**When this happens:** Composing Quantify layers that bring their own input quantizer (`QuantRMSNorm`, the `Quant*` activations with `input_quant`) behind something that already quantized the value: a `QuantIdentity`, an activation's output quantizer, a residual-add quantizer -- also through `Reshape`/`Split`/`Squeeze` (e.g. q/k slices of a quantized conv output).

**The Problem:** The second quantizer only re-rounds values that are already on a fixed grid: in the best case it is a no-op, otherwise it adds a second rounding / a conflicting format for the same wire. It is never what the hardware does. The first Qwen3.5 layer-0 export had five such chains (`token_quant -> input_layernorm.input_quant`, `conv_act -> q_norm / k_norm input quant`, `core_out_quant -> attn_norm.input_quant`, `residual1_quant -> post_attention_layernorm.input_quant`), and nothing caught it.

**How to Prevent It:**
- `QuantRMSNorm(input_quant=None, input_from=<module that quantized x>)` reuses the upstream quantizer's format (and forces it signed) instead of adding its own; the activations take `input_quant=None`. If nothing else consumes the value, drop the standalone `QuantIdentity` and let the next layer's input quantizer do it.
- The canonical ONNX checks reject it: `[double-quant]` (`utils/onnx_canonical.py::_check_double_quant`) flags any quantize node whose input comes from another quantize node, directly or through shape-only ops. With `canonical_checks="raise"` (default) the export fails.

**Verification:** `tests/test_onnx_canonical_export.py::test_quantizer_after_quantizer_is_rejected`, `tests/test_quant_rmsnorm.py::test_input_from_*`, `tests/test_qwen3_5_gated_deltanet.py` (no `[double-quant]` in the exported step).
