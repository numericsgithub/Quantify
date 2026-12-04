# Hardware mapping of the block-scaled / LNS / minifloat quantizers

How every node the new quantizers export maps to FPGA logic, so that the code
generator can implement the ONNX graphs bit-exactly. Everything here is integer
arithmetic: no floating-point unit is needed anywhere. Reference models with
every pattern in them:

| file | content |
|---|---|
| `~/ckpt_flat/dummy_block_scaled/dummy_block_scaled.onnx` | 12-bit in → Dense 16→64 → MXINT8 activation block → Hadamard Dense 64→64 (±1) → Dense 64→8 with MXINT4 weights → out. From `scripts/export_dummy_block_scaled.py`. Canonical, ONNX == torch bit-exact |
| `~/qwen35_small_layer0_block_scaled/qwen35_layer0_exp46.onnx` | Qwen3.5 Gated-DeltaNet layer 0: GPTQ MXINT6 weights + MXINT8 state + MXINT8 activations. From `scripts/qwen35_layer0_formats.py --only 46 --export DIR` |

## 1. Block-scaled tensor (`BlockScaledQuantizer`)

Exported as its decomposition, over blocks of `block_size` (32) consecutive
values along the last axis:

```
x ─ Reshape[..., n/32, 32] ─┬─ Abs ─ ReduceMax ─ Mul(c) ─ LNSQuant(pow2, ceil) ─ Where(>0) ─┐ s = 2^e
                            └──────────────────── Div ◄──────────────────────────────────────┤
                                                   └─ FixedPointQuant(B, lsb -(B-1)) ─ Mul ◄─┘ ─ Reshape ─ y
```

| ONNX node | hardware |
|---|---|
| `Reshape` | wiring / address generation (32 values per block) |
| `Abs` → `ReduceMax` | `|x|` on each element plus a 31-comparator max tree (5 levels), or a running max over 32 serial cycles |
| `Mul(c)` and `LNSQuant` (pow2, F = 0, `rounding="ceil"`) | **shared exponent**: `e = ceil(log2(max·c))`. `c` is the constant `headroom / sizing_max`, folded into one `Mul`. For `fixed:B` values with headroom 1, `c = 2^B / (2^B − 1)`. With `A` the integer max (LSB `l`) and `p` its leading-one position: `e = l + p + 1 + carry`, where `carry = (A > (2^B − 1)·2^(p+1−B))`. This is a leading-one detector plus one comparator, and nothing else. The result is clamped to the exponent window (`pow2:8` = 8-bit exponent, `pow2:5` = 5-bit exponent relative to the tensor's top). |
| `Where(s > 0, s, 1)` | all-zero block: any exponent works, because every element is 0 anyway |
| `Div(x, 2^e)` | arithmetic shift right by `e` (just re-labels the binary point) |
| `FixedPointQuant` (B bits, LSB `2^-(B-1)`, narrow, round-to-nearest-even) | **element**: round at the shifted position (RNE) and saturate to `±(2^(B−1) − 1)`. Stored as a `B`-bit integer |
| `Mul(v, 2^e)` | not executed. The element stays an integer and `e` is stored next to the block. The consumer applies the shift (see §3). |

Storage per block: `32·B + E` bits (MXINT8: 8.25 b/element; MXINT6 weights:
6.25 b; `pow2:5` exponents: +5/32). Store the exponents in a separate, narrow
memory (LUTRAM, or one BRAM column), so the element memories keep a power-of-two
word width.

Other value components:

| spec | element decode |
|---|---|
| `fixed:B` | integer, used as-is |
| `minifloat:E:M` (MXFP4 = E2M1) | `2^E·2^M`-entry decode table, or `sign · (1.M) << exp` (subnormals: `0.M`). E2M1 decodes to one of 8 magnitudes `{0, .5, 1, 1.5, 2, 3, 4, 6}`, so a 3-bit LUT gives a 4-bit integer `×2` |
| `lns:B:F` | `2^(r/2^F)` table with `2^F` entries (the `frac_table` attribute of `Quantify::LNSQuant`) followed by a shift by the integer part. **Not recommended**: worse than fixed elements at the same bits (research notes) |

Scale component `minifloat:4:3:unsigned` (NVFP4-like E4M3 scale) is a real
multiply per block (4-bit mantissa × product), so prefer `pow2:*` scales. That is
also what MX uses.

## 2. Weights (`BlockScaledWeightQuant` in front of a `Quantify::Dense`)

The decomposition sits on a constant initializer, so it is a **compile-time
constant**: the code generator constant-folds the subgraph (run it once with
the reference evaluator) into `(int elements[out, in], int exponent[out, in/32])`.
No block logic is left at runtime. The canonical check accepts a `Dense` weight
that is a Reshape whose whole input cone is constant (`utils/onnx_canonical.py`,
`_Graph.const_dims`).

## 3. Block dot product (Dense with block weights × block activations)

For one output and the input split into blocks `b` (weights and activations
blocked along the same input axis, both 32):

```
y = Σ_b 2^(e_w,b + e_a,b) · Σ_{i∈b} v_w,i · v_a,i
```

- inner sum: a `B_w × B_a` integer MAC over 32 terms, accumulator `B_w + B_a + 5` bits;
- the block result is shifted left by `e_w,b + e_a,b` (barrel shifter, or align to a fixed accumulator LSB) and added to a wide accumulator;
- with a **per-tensor** activation (input `FixedPointQuant`) only `e_w,b` remains, so the shift is per block of weights.

There are no multipliers by the scales. The extra cost compared to per-tensor
fixed point is one shift and add per 32 MACs.

## 4. Recurrent state (DeltaNet `S`, MXINT8 per row block of 32)

Per token every state block is read, updated (`decay·S + k·δᵀ`) and requantized.
That is a read-modify-write pipeline per 32-element block: decode
(`v << e`) → update in the wide fixed-point format → max tree → new `e`
(leading-one detect) → round/saturate → write elements + exponent. At the target
data rate (1/512) one pipelined block unit is enough.

The **recent-write window** (re-quantize only every W tokens, buffer the W
rank-1 updates `(k, δ)` at activation precision) maps to hardware as
`S_eff = g·S_q + Σ_j g_j·k_j·δ_jᵀ`. It is evaluated through the reads
(`qᵀS_eff = g·qᵀS_q + Σ_j g_j (q·k_j) δ_j`), so no high-precision state is ever
materialised. Memory = `S_q + W·(d_k + d_v)·b_buf`. That is a win only if
`W < d_k·d_v·Δb / ((d_k + d_v)·b_buf)`, i.e. `W ≲ 16` for 128×128 heads with
4 bits saved. On the 3.5M model (32×32 heads) MXINT8 state without a window is
better (33.8 kbit, no loss) than MXINT4 + window 16 (58.4 kbit, KL 1.48e-3).
**Not recommended** for now.

## 5. Walsh-Hadamard rotation (`hadamard_block`, `Quantify::Dense` with ±1 weights)

Block-diagonal `H_32`: as an FWHT a 32-point butterfly network has 5 stages of
add/sub, `+5` bits of growth, and no multipliers. The inverse is folded into the
next projection (`W·H/32`, a shift). It is cheap, but **on Qwen3.5-3.5M it does
not help** (MXINT4 weights KL 3.9e-2 → 4.4e-2, GPTQ MXINT4 1.05e-2 → 1.2e-2,
A MXINT6 5.7e-3 → 7.7e-3): the projections have no large outlier channels,
and the block-32 crest factor is unchanged (2.37). Revisit on bigger checkpoints
that have activation outliers.

## 6. Unchanged pieces

`FixedPointQuant` (round + clip), `Quantify::Dense`, `Quantify::RMSNorm`
(`rmsnorm_serial`) and the activation ops are exactly as before. The block
quantizers only add §1–§3.

## 7. Open points

- `utils/onnx_split.py` cuts only at single-format `FixedPointQuant` tensors. A cut through a
  block-scaled tensor (the DeltaNet state, MXINT8 activations) would need an (elements, exponents)
  interface, so the block-scaled layer (exp 46) is exported whole, not in pieces.
- The activation block decomposition bakes the batch size (1) into its Reshape constants, which is fine
  for the one-token step cell.
