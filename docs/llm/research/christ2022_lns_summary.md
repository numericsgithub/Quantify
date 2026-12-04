# Christ, de Dinechin, Pétrot — "Low-precision logarithmic arithmetic for neural network accelerators" (IEEE ASAP 2022, pp. 72–79)

Implementation-oriented summary (PDF in the Quantify root folder). Page numbers are the journal pages.

## Scope
Inference only, no retraining, FPGA (Kintex-7). LNS **storage + multiplication**, but **no LNS addition**:
products are formed in the log domain, converted to **linear fixed point by a table**, summed exactly,
and converted back to log by a table fused with ReLU ("log activations, log weights, accurate linear
sum" — a simplified ELMA, Fig. 1d/2, p.73–74).

## Format (p.74–76, Fig. 4)
- Base 2 (base ≠ 2 would work with the same tables; not exploited).
- All tensors pre-scaled by **a power of two** so that |W| < 1, |X| < 1 → every log is negative →
  the log's sign bit is dropped; the **negated log is stored as an unsigned fixed-point number**:
  `L_A = -round(log2|A|)` (round to nearest in the log domain).
- Weights: L_W + separate sign bit. Activations after ReLU: **no sign bit**. Product: L_P = L_X + L_W
  (exact), sign = weight sign.
- **No zero bit**: the largest code decodes (via the antilog table rounding at ℓ′) to 0 — "the largest
  LNS value is in practice an encoding of 0".
- Fixed-point formats ufix(m, ℓ): m − ℓ + 1 bits; m buys range near 0 (fills the gap above 0), ℓ buys
  resolution (step ratio 2^(2^ℓ)).
- Sweet spots: (m, ℓ) = (2, −1) → **4-bit activations, 5-bit weights** (MNIST); (2, −2) → 5/6 bits (CIFAR-10).
  m = 1 too little range (|x| < 0.0625 → 0), m = 3 hardly better than 2 but more hardware.

## Scaling (p.75, p.77)
Per layer, offline, from the weights: worst-case activation a_max = max(Σ positive W, −Σ negative W)
(≤ 25 in their nets) → divide weights by a small power of two (8, 16, 32) — in the log domain an
additive constant on L_W; biases rescaled too; BN folded into weights first. Alternative: train with ReLU1.

## Arithmetic
- Multiply = fixed-point add of logs (exact, overflow = tiny product).
- Antilog table 2^(−x): input ufix(m+1, ℓ), output sfix(1, ℓ′) incl. weight sign; ℓ′ (linear product
  LSB) matters: too coarse → error, too fine → zeros become small values (ℓ′ = −6/−7 for MNIST).
- Exact linear sum in sfix(2, ℓ′) (compressor trees); fused log(ReLU(·)) table back to the log format.
- Plain tabulation preferred over table+shift (ELMA) or Mitchell approximations on FPGAs.
- Cost model: a 2^p × q table ≈ 2^(p−6)·q LUTs; summation ≈ 0.55 LUT per added bit.

## Results (Table III, p.78)
| benchmark | format | top-1 | LUTs |
|---|---|---|---|
| MNIST float32 | — | 98.03 | — |
| MNIST LNS (2,−1),(1,−6) | 4b act / 5b weight | 97.64 | 12,491 |
| MNIST 6-bit linear | | 97.93 | 36,658 |
| CIFAR-10 float32 | — | 93.74 | — |
| CIFAR-10 LNS (2,−2),(1,−10) | 5b act / 6b weight | 92.33 | 28,652 |
| CIFAR-10 8-bit linear | | 93.55 | 83,522 |

LNS reaches near-float accuracy with **1–3 bits less** than fixed point and ~3× fewer LUTs per neuron (N = 784).

## Taken over into Quantify (`quantizers/lns_per_tensor.py`)
- sign bit optional (`signed=False` for non-negative tensors), zero as a reserved code (`zero_code`),
  log-domain round-to-nearest (`rounding="log"`), power-of-two per-tensor pre-scaling (`integer_offset=True`:
  the exponent window top sits on a whole octave), F fractional exponent bits = −ℓ.
- Not in the paper but added: linear-domain rounding (`"linear"`), `"ceil"` for block scales, clip search.
- Arithmetic side (L_X + L_W, antilog table at ℓ′, exact linear accumulation) is a hardware matter; in
  Quantify a product-precision quantizer could model ℓ′ if needed.
