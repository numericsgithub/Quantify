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
