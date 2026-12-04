"""
Post-training tuning of calibrated fixed-point quantizers: LSB positions and
per-quantizer bit-widths, driven by a model-level objective.

Calibration picks each quantizer's LSB from its own tensor alone
(coverage-first for activations, unique-count for weights). That is rarely
what minimises the error at the model output: an activation grid may clip a
few rare outliers in exchange for finer resolution everywhere else, and some
tensors need far fewer bits than others. These helpers search exactly that,
against any objective you supply (lower is better, e.g. the relative squared
error of a layer's output on a calibration batch):

    quants = fixed_point_quantizers(model)
    tune_lsbs(quants, objective, radius=2)                       # LSB only
    prof = sensitivity_profile(quants, objective, range(16, 3, -1))
    allocate_bits(quants, prof, budget=1e-3, cost={...})         # fewer bits
    tune_lsbs(quants, objective)

`sensitivity_profile` measures, for every quantizer ALONE, the objective at
each candidate bit-width (with the best LSB for that width); `allocate_bits`
then picks the widths that minimise a cost (e.g. bits x elements) subject to
the summed error increase staying within `budget` -- quantization noise of
different tensors is close to additive, so this needs one pass instead of a
joint search. Re-check the result with the real objective.

Changes are made in place through the calibration buffers
(`search_result_lsb`) and `bit_width`, the same mechanism as a PTQ LSB
override (tests/test_ptq_lsb_override.py); export and QuantRMSNorm's hardware
format pick them up. `snapshot()` / `restore()` save and restore formats.
"""

import heapq
from typing import Callable, Dict, Iterable, Optional, Tuple

import torch.nn as nn

from quantizers.fixedpoint_per_tensor import FixedPointPerTensorQuantizer

Objective = Callable[[], float]
Profile = Dict[str, Dict[int, Tuple[float, int]]]  # name -> {bits: (objective, lsb)}


def fixed_point_quantizers(model: nn.Module, skip: Iterable[str] = ()) -> Dict[str, FixedPointPerTensorQuantizer]:
    """Calibrated fixed-point quantizers by short module path (e.g.
    `in_proj_qkv.weight_quant`, `conv_act.input_quant`)."""
    skip = tuple(skip)
    out = {}
    for name, m in model.named_modules():
        if isinstance(m, FixedPointPerTensorQuantizer) and m.search_done_value:
            short = (name.replace(".act_quant.fused_activation_quant_proxy.tensor_quant", "")
                     .replace(".tensor_quant", ""))
            if not any(s in short for s in skip):
                out[short] = m
    return out


def get_format(q: FixedPointPerTensorQuantizer) -> Tuple[int, int]:
    return int(q.bit_width), int(q._lsb_value)


def set_format(q: FixedPointPerTensorQuantizer, bit_width: int, lsb: int) -> None:
    q.bit_width = int(bit_width)
    q.search_result_lsb.fill_(int(lsb))


def snapshot(quants: Dict[str, FixedPointPerTensorQuantizer]) -> Dict[str, Tuple[int, int]]:
    return {n: get_format(q) for n, q in quants.items()}


def restore(quants: Dict[str, FixedPointPerTensorQuantizer], snap: Dict[str, Tuple[int, int]]) -> None:
    for n, (bw, lsb) in snap.items():
        set_format(quants[n], bw, lsb)


def best_lsb(q: FixedPointPerTensorQuantizer, objective: Objective, bit_width: int, center: int,
             radius: int) -> Tuple[int, float]:
    """Best LSB in center +- radius at `bit_width`; leaves q at that format."""
    results = []
    for lsb in range(center - radius, center + radius + 1):
        set_format(q, bit_width, lsb)
        try:
            results.append((objective(), lsb))
        except ValueError:  # a format the consumer rejects (e.g. QuantRMSNorm's hardware limits)
            results.append((float("inf"), lsb))
    e, lsb = min(results)
    set_format(q, bit_width, lsb)
    return lsb, e


def tune_lsbs(quants: Dict[str, FixedPointPerTensorQuantizer], objective: Objective,
              radius: int = 2, sweeps: int = 1, log: Optional[Callable[[str], None]] = None) -> float:
    """Coordinate descent over each quantizer's LSB (bit-width fixed).
    Returns the final objective."""
    current = objective()
    for _ in range(sweeps):
        changed = False
        for name, q in quants.items():
            bw, lsb = get_format(q)
            new_lsb, e = best_lsb(q, objective, bw, lsb, radius)
            if e < current and new_lsb != lsb:
                current, changed = e, True
                if log:
                    log(f"lsb {name}: {lsb} -> {new_lsb}  objective {current:.4g}")
            else:
                set_format(q, bw, lsb)
        if not changed:
            break
    return current


def sensitivity_profile(quants: Dict[str, FixedPointPerTensorQuantizer], objective: Objective,
                        bit_widths: Iterable[int], radius: int = 1, stop_above: Optional[float] = None,
                        log: Optional[Callable[[str], None]] = None) -> Profile:
    """For each quantizer alone (all others unchanged): objective at each bit
    width (descending), with the best LSB near "keep the MSB" for that width.
    Stops a quantizer's sweep once the objective exceeds `stop_above`."""
    bit_widths = sorted(set(bit_widths), reverse=True)
    profile: Profile = {}
    for name, q in quants.items():
        bw0, lsb0 = get_format(q)
        profile[name] = {}
        prev_bw, prev_lsb = bw0, lsb0
        for bw in bit_widths:
            if bw > bw0:
                continue
            # start from the previous width's best LSB, keeping the MSB in place
            lsb, e = best_lsb(q, objective, bw, prev_lsb + (prev_bw - bw), radius)
            profile[name][bw] = (e, lsb)
            prev_bw, prev_lsb = bw, lsb
            if stop_above is not None and e > stop_above:
                break
        set_format(q, bw0, lsb0)
        if log:
            log(f"profile {name}: " + " ".join(f"{b}b:{v[0]:.3g}" for b, v in profile[name].items()))
    return profile


def allocate_bits(quants: Dict[str, FixedPointPerTensorQuantizer], profile: Profile, budget: float,
                  baseline: float, cost: Optional[Dict[str, float]] = None,
                  log: Optional[Callable[[str], None]] = None) -> Dict[str, Tuple[int, int]]:
    """Choose a bit-width per quantizer from `profile` minimising
    sum(cost[name] * bits) such that sum(objective increase over `baseline`)
    <= budget (greedy on cost saved per error added). Applies and returns the
    chosen formats."""
    cost = cost or {n: 1.0 for n in quants}
    choice = {n: max(profile[n]) for n in quants}
    spent = sum(max(0.0, profile[n][choice[n]][0] - baseline) for n in quants)

    def next_step(n):
        lower = [b for b in profile[n] if b < choice[n]]
        if not lower:
            return None
        b = max(lower)
        d_err = max(0.0, profile[n][b][0] - baseline) - max(0.0, profile[n][choice[n]][0] - baseline)
        saved = cost[n] * (choice[n] - b)
        return (-(saved / max(d_err, 1e-30)), n, b, d_err)

    heap = [s for s in (next_step(n) for n in quants) if s]
    heapq.heapify(heap)
    while heap:
        _, n, b, d_err = heapq.heappop(heap)
        if b >= choice[n] or b not in profile[n]:
            continue
        if spent + d_err > budget:
            continue
        spent += d_err
        choice[n] = b
        s = next_step(n)
        if s:
            heapq.heappush(heap, s)
    formats = {}
    for n, b in choice.items():
        formats[n] = (b, profile[n][b][1])
        set_format(quants[n], *formats[n])
    if log:
        log(f"allocated: predicted objective increase {spent:.4g} (budget {budget:.4g})")
    return formats
