# Quantizing LLMs for memory-bound FPGA inference — research notes (2026-12)

Literature survey (sub-agent, sources below) + our own measurements on Qwen3.5 Gated-DeltaNet layers
(`models/qwen3_5_gated_deltanet.py`). Caveat: several 2025–2026 papers were read as abstracts only
(marked *abstract*); numbers from them are as stated there.

## What we measured ourselves (Qwen3.5-3.5M layer 0, real activations)
- Per-tensor fixed point pays for the crest factor (max/rms): activations 3–53 → 1.6–5.7 bits of headroom;
  weights: per-tensor pow2 is ~1–1.5 bits behind llama.cpp block formats (block-32 real scales).
- Per-tensor LNS: −1..−2 bits on peaky tensors, +1 bit on flat ones.
- **Block-32 shared power-of-two exponent + fixed-point elements**: −3..−4 bits on peaky tensors (state,
  gated/MLP products), ~−1 bit on flat ones; power-of-two vs real scale ≤ 1 bit.
- Block-32 with LNS elements: ~1 bit WORSE than fixed-point elements (in-block crest factor is small).

## Results: formats on Qwen3.5-3.5M layer 0 (branch `block-scaled-quantizers`)
`scripts/qwen35_layer0_formats.py` / `scripts/qwen35_layer0_qat.py`, raw data `qwen35_3.5m_layer0_formats.jsonl`,
`qwen35_3.5m_layer0_qat.jsonl`. Starting point: the tuned per-tensor fixed-point layer (`formats_30dB_v3`);
only the named group is swapped; scored in the full float model on 2 x 1024 held-out tokens (KL of the
next-token distribution vs float, float ppl 13.25). Memory = stored weights + DeltaNet state + conv window
incl. block-scale overhead (activation buffers not counted). Blocks of 32 along the last axis, power-of-two
(E8M0-like, ceil) scales unless noted. All numbers with the final block-scale sizing rule (see below).

| variant | weight bits | memory kbit | KL | top-1 |
|---|---|---|---|---|
| tuned per-tensor fixed point (baseline) | 7.76 | 3332 | 1.33e-3 | 0.976 |
| baseline + GPTQ | 7.76 | 3332 | **8.6e-4** | 0.977 |
| W MXINT8 | 8.26 | 3540 | 9.1e-4 | 0.982 |
| W MXINT6 | 6.26 | 2701 | 2.5e-3 | 0.971 |
| **W MXINT6 + GPTQ** | 6.26 | **2701 (-19 %)** | **1.28e-3** (= baseline) | 0.977 |
| W MXFP6 (E2M3) | 6.26 | 2701 | 3.0e-3 | 0.962 |
| W block-LNS 6b (F=2) | 6.26 | 2701 | 6.2e-3 | 0.945 |
| W MXINT5 | 5.27 | 2282 | 8.5e-3 | 0.928 |
| W MXINT5 + GPTQ (5-bit relative exponent pow2:5: 5.17 b, 2242 kbit, same KL) | 5.27 | 2282 | 2.7e-3 | 0.960 |
| **W MXINT5 + QAT** (600-900 steps, from float weights) | 5.27 | 2282 | **2.0e-3** | 0.967-0.973 |
| W block-LNS 5b (F=1) | 5.27 | 2282 | 2.5e-2 | 0.883 |
| W NVFP4-like (E2M1, E4M3 scale, block 16) | 4.46 | 1941 | 2.1e-2 | 0.905 |
| W MXFP4 (E2M1) | 4.27 | 1862 | 2.8e-2 | 0.891 |
| W MXFP4 + GPTQ | 4.27 | 1862 | 7.2e-3 | 0.936 |
| **W MXFP4 + QAT** (600 steps, from float weights) | 4.27 | **1862 (-44 %)** | **5.2e-3** | 0.950 |
| W MXINT4 / + headroom 0.875 / + GPTQ / + GPTQ + headroom | 4.27 | 1862 | 3.9e-2 / 3.1e-2 / 1.05e-2 / 8.6e-3 | 0.865 / 0.874 / 0.928 / 0.938 |
| W MXINT4 + QAT (600 / 900 steps) | 4.27 | 1862 | 6.9e-3 / 6.8e-3 | 0.941 / 0.948 |
| S MXINT8 (one scale per key row) | - | state 53.2 -> **33.8** | 1.32e-3 (no loss) | 0.974 |
| S MXINT6 | - | state -> 25.6 | 1.46e-3 | 0.971 |
| S MXINT4 | - | state -> 17.4 | 4.3e-3 | 0.958 |
| A MXINT8 (activations not feeding a RMSNorm) | - | - | **1.09e-3** (better than 9-13-bit per tensor) | 0.977 |
| A MXINT6 | - | - | 5.7e-3 | 0.941 |
| **GPTQ W MXINT5 + S MXINT6 + A MXINT8** | 5.27 | **2252 (-32 %)** | 3.0e-3 | 0.962 |
| GPTQ W MXINT4 + S MXINT6 + A MXINT8 | 4.27 | 1833 (-45 %) | 1.05e-2 | 0.928 |

Reference (weights only, float activations, same model): llama.cpp Q8_0 8.5 b KL 5.3e-5, Q5_1 6.0 b 2.8e-3,
Q5_0 5.5 b 3.6e-3, Q4_1 5.0 b 1.2e-2, Q4_0 4.5 b 1.4e-2.

Findings:
- Weights dominate memory (~95 % here). Block scaling alone buys ~0.5-1 bit; the error-compensation /
  training methods buy much more: GPTQ-MXINT6 = baseline quality at -19 % memory; GPTQ/QAT-MXINT5 beats
  llama.cpp Q5_1 (6 b, float activations) fully in fixed point; **QAT-MXFP4 at 4.27 b (KL 5.2e-3) beats
  llama.cpp Q4_0/Q4_1 and approaches Q5_0**.
- QAT works from the FLOAT weights (lr 1e-3 Adam, distillation of the layer update on recurrent 64-token
  segments); starting it from GPTQ weights makes things worse (GPTQ leaves every weight in the middle of its
  rounding interval -- small steps change nothing, large ones throw the compensation away). 600 steps are
  enough here (900 steps with warmup: same result). GPTQ is the better choice when no training budget exists.
- Element type: INT >= FP at 6 bit, FP4 > INT4 at 4 bit (as in Chen et al.), LNS elements clearly worse
  inside blocks. A 5-bit block exponent relative to the per-tensor one (`pow2:5`) costs nothing vs 8 bits.
- State: per-row block scales cut the state from 13 to 8 bit without loss, 6 bit costs little.
- Activations: MXINT8 beats the tuned 9-13-bit per-tensor activations; 6 bit is too coarse.

Pitfall found on the way (fixed, regression-tested): a power-of-two ceil scale sized as
`max / value_max` sits exactly on an octave boundary whenever a block max lies on the top code (always the
case after GPTQ or re-quantization); the slightest increase doubled the block scale and re-rounded all 32
values -- one optimizer step of 2e-6 broke a GPTQ-initialised layer. Ceil-rounded scales are now sized against
the rounding limit of the top code (`value_max + half a step`); round-to-nearest scales (E4M3) keep `value_max`
(otherwise their block maxima clip).

## Formats
- **OCP MX** (Rouhani et al. 2023, arXiv 2310.10537): block 32, E8M0 scale; LLaMA-7B ppl (FP32 9.488):
  MXINT8 9.504, MXFP8 E4M3 9.768, MXFP6 9.628, MXFP4 W/MXFP6 A 11.147, MXFP4/MXFP4 27.2.
- **NVFP4**: E2M1, block 16, E4M3 scale + FP32 per-tensor scale (~4.5 b/value); E4M3 scale far more
  accurate than E8M0 (NVIDIA blog).
- MXFP4's main weakness is the power-of-two scale (arXiv 2603.08713, 2509.23202). Pow2-friendly fixes:
  overflow-aware scaling (map block max into (3.5, 7] instead of (4, 8]), block 16, macro-block scale.
- **INT vs FP elements** (Chen et al., arXiv 2510.25602): crossover crest factors MXINT8/MXFP8 7.55,
  MXINT6/MXFP6 1.96, MXINT4/MXFP4 2.04; measured block-32 crest ≈ 2.96 (2.39 with Hadamard) →
  **INT elements win at 8 bit**, FP wins at 6/4 bit unless a block Hadamard is applied (then NVINT4 > NVFP4).
  Hardware (same throughput): MXINT8 0.63× energy / 0.79× area of MXFP8; NVINT4 0.34× / 0.38×.
- FP4/FP6 elements are small integer codebooks: E2M1·2 ∈ {0,1,2,3,4,6,8,12}, E2M3·8 ≤ 60 → decode LUT + integer DSPs.
- **LNS**: Christ et al. 2022 (see `christ2022_lns_summary.md`): 1–3 bits less than fixed point per tensor
  for CNNs, ~3× fewer LUTs per neuron; LNS inside block formats offers little (our data, BOLD-Q *abstract*).
- Codebooks (QuIP#, AQLM): state of the art ≤ 4 b/weight, but multi-stage decode.

## Outliers
SmoothQuant (fold per-channel scales, free if powers of two), AWQ (~1% salient channels), GPTQ (error
compensation, pairs well with block formats), QuaRot (Hadamard rotations; 6/8 bit lossless with RTN;
an online block-32 FWHT = 5 stages × 32 add/sub, no multipliers). Our layer: SmoothQuant-style folding hurt
(cause not yet isolated).

## FPGA LLM accelerators
FlightLLM (U280/VHK158: mixed 3/4/5-bit weights avg 3.5, INT8 activations, dequant to INT8 at the DSPs,
on-chip activations in URAM), Chen et al. 2024 (W4A8/W8A8), LlamaF (W8 group-wise, A8), TeLLMe (ternary
weights, INT8 activations). Pattern: compact low-bit weights expanded to INT8 near the MAC, per-group scale
as a post-dot-product shift/multiply.

## Recurrent state (Gated DeltaNet) and KV cache
- LeapQuant *abstract* (2609.38166): 8-bit state near-lossless when re-quantizing only at the end of token
  windows + high-precision buffered updates + few outlier compensators.
- STEPQuant *abstract* (2609.38169): ~6-bit state ≈ FP32 with jointly fitted key-row and value-column scales.
- GGA + Pure-Write window *abstract* (2610.39931, Qwen3.5-4B/9B): per-head bit allocation + recent writes
  kept in FP8 window; at equal storage a recent-write window beats more state bits; naive low-bit state →
  repetitive long generations.
- KV cache: KIVI (2-bit, keys per-channel, values per-token, full-precision residual window), KVQuant
  (3-bit, pre-RoPE per-channel keys).

## Calibration
≥ 6 bit with block scales: round-to-nearest is near-lossless; 4 bit: GPTQ, rotations, finer scales; QAT:
learn per-tensor clipping / scale offsets (LSQ-style), not every block scale; ParetoQ: ≥ 3 bit stays close
to the pretrained model (PTQ / light QAT suffices).

## Recommendations for Quantify (implemented on branch `block-scaled-quantizers`)
1. `BlockScaledQuantizer(value_quant, scale_quant, block_size)` with interchangeable components;
   default MXINT-style fixed-point elements (symmetric range) + power-of-two block exponent.
2. Short relative block exponent (`pow2:4`/`pow2:5`: window placed on the data = offset from a per-tensor
   exponent) → 0.13–0.16 b/value overhead at block 32.
3. Overflow-aware scaling (allow mild clipping of the block max).
4. Try FP4/FP6 (E2M1/E2M3) element codebooks vs INT4/6; block Hadamard later.
5. State: 8 bit first; per-row block scales; later a high-precision recent-write window.

## Sources
arXiv 2310.10537 (MX), 2302.08007 (shared microexponents), 2509.23202, 2603.08713 (MXFP4 fixes),
2510.25602 (INT vs FP), 2310.05079, 2404.00456 (QuaRot), 2607.27704 (LightRot), 2211.10438 (SmoothQuant),
2306.00978 (AWQ), 2208.07339 (LLM.int8), 2402.04396 (QuIP#), 2401.06118 (AQLM), 2206.09557 (LUT-GEMM),
2401.03868 (FlightLLM), 2312.15159 (Chen et al. FPGA), 2409.11424 (LlamaF), 2504.16266 / 2510.15926 (TeLLMe),
2609.38166 (LeapQuant), 2609.38169 (STEPQuant), 2610.39931 (GGA/PW), 2503.22879 (Quamba2), 2401.18079 (KVQuant),
2402.02750 (KIVI), 1902.08153 (LSQ), 2407.11062 (EfficientQAT), 2502.02631 (ParetoQ);
NVIDIA NVFP4 blog; AMD Quark two-level docs; PNNL dynamic LNS (MICRO'24).
