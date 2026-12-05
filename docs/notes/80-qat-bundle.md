# Slot 80 — QAT bundle (Muon wd 0 + Quant-Noise) at full scale, then slot 40's finish on the winner

_Status 2026-12-05T07:00Z. Code: branch `exp/80-qat-bundle` (worktree `$HP_WORK/wt/80`). Arms `$HP_WORK/runs/04-qgap/full/arms/b80{qw,w}`;
finish, slope and logs `$HP_WORK/runs/80-bundle/`, `$HP_WORK/runs/80-slope/`. ΔS = s · ΔCE · 487,298,491 / 8 + 2 · ΔC
with real NP2 container bytes. The original slot-80 agent was lost in a crash after submitting the two arms; the lead
scored them; the finish below was run by a continuation agent._

## Answer
* **Quant-Noise is retired at full scale.** Arm A (wd 0 + Quant-Noise) gains −0.00434 bits/token on p2l2x20 but grows
  the container by 62 KB: ΔS −8 KB at s = 0.5, past its kill line (≤ −30 KB). (lead, 2026-12-05)
* **Muon wd 0 in QAT is a gain on its own.** Arm B (b80w): −0.00254 bits/token, container −13.9 KB, ΔS −105 KB (s 0.5)
  / −146 KB (s 0.765) vs p2l2x20. Promoted by the lead (post-hoc choice between two pre-specified arms; margin ≈ 7×
  the run-to-run noise).
* **Slot 40's finish stacks on B:** b80w_fin = b80w + oscillating-code freeze epoch (wd 0) + 07_fp32 epoch 1:
  **1.4090081 bits/token, NP2 3,469,278 B**. The finish adds −0.00217 (86 % of its −0.00252 on p2l2x20) and costs no
  container (+43 B). **vs stk1: ΔCE −0.00219, ΔC −16.1 KB ⇒ ΔS −134 KB at s 0.765, −99 KB at s 0.5.**
* **L1 10 % prefix: −6,741 coded bytes vs stk1; slope 0.734 [0.665, 0.797] vs stk1** (0.620 vs p2l2x20; stk1's own was
  0.512). **Predicted full run −130 KB vs stk1 (band −108…−146)**, S ≈ 92,971,000 with #5 + #2-half (−130 KB vs the
  combined candidate 93,101,006, ≈ −418 KB vs cmix-neif 2.0). Hand-over rule met; the lead runs the full compress.

## 1. The two 20-epoch arms (jobs 18537900 / 18537901; exports 18597661 / 18597662)
| arm | strict CE | ΔCE vs p2l2x20 | NP2 B | ΔC | ΔS s 0.5 | ΔS s 0.765 |
|---|---:|---:|---:|---:|---:|---:|
| p2l2x20 (control) | 1.4137141 | — | 3,483,102 | — | — | — |
| A b80qw: wd 0 + Quant-Noise | 1.4093726 | −0.004342 | 3,545,023 | +61,921 | −8 KB | −78 KB |
| B b80w: wd 0 only | 1.4111736 | −0.002541 | 3,469,235 | −13,867 | −105 KB | −146 KB |

## 2. Finish on B, exactly as stk1 except Muon wd 0 in the freeze epoch
* **Freeze spec** (`freeze_spec.py … 2` over b80w e15–e20): 895,904 codes (9.69 %) flipped ≥ 2 times, vs 1,070,937
  (11.59 %) for p2l2x20. Flip histogram 0/1/2/3/4/5: 7,822,232 / 515,885 / 525,739 / 258,439 / 102,182 / 16,915. **wd 0 ends
  QAT with 16 % fewer oscillating codes.** `runs/80-bundle/freeze/b80w_freeze_k2.{npz,json}`.
* **Freeze epoch** `b80w_frz1` (job 18597792, 2 A100): rx7r resume of b80w's state, epoch 21 at lr mult 0.025, size term
  on, those codes held at their majority value, **Muon wd 0** (stk1: 0.1, because p2l2x20 trained with 0.1; forced via
  cfg `hp_muon_wd` in rx7r_freeze.py, confirmed in the log). CPU check: 0 frozen codes off spec; 294,706 codes changed
  e20 → frz1. No strict eval of this intermediate (budget). The job then failed in my wrapper (HP_PY unset) before
  the fp32 stage; the epoch itself was complete and was reused.
* **fp32 epoch** `b80w_fin` (job 18598098, 4 A100 as stk1): 07_fp32 verbatim (16-epoch plan, lr 1e-7 → ×1e-8, fresh
  optimizer, no size term), stopped after epoch 1; rx3a's in-run full strict eval (the `rx3a.full_eval` that qeval
  calls; how stk1 was scored).

| model | strict CE | NP2 B | ΔS vs stk1 s 0.765 | s 0.512 | s 0.5 |
|---|---:|---:|---:|---:|---:|
| stk1 (p2l2x20 + finish) | 1.4111938 | 3,485,404 | — | — | — |
| b80w (no finish) | 1.4111736 | 3,469,235 | −33.4 KB | −33.0 KB | −33.0 KB |
| **b80w_fin** | **1.4090081** | **3,469,278** | **−134.1 KB** | −100.4 KB | −98.8 KB |

Finish alone (b80w_fin vs b80w): ΔCE −0.0021655, ΔC +43 B ⇒ −100.8 KB (s 0.765), −65.9 KB (s 0.5).

## 3. Reading
* wd 0 and the finish address different things. wd 0 changes where QAT ends (fewer oscillating codes, smaller
  container); the finish ends the remaining oscillation. 86 % of the finish's p2l2x20 gain survives on B, in line with
  B's 84 % share of oscillating codes (895,904 / 1,070,937).
* Freezing cost +2.3 KB of container on p2l2x20 (frozen codes stop following the size term), but ~0 here. Possibly
  because with wd 0 the size term is the only pull towards zero, so the codes it would still move are fewer. Not tested.

## 4. L1 slope (10 % prefix) and prediction
Build 18599028 (exp/24-build@4249601, `-DL1_HARNESS=1 -DL1_DUMP=1 -DFX_WEIGHTS_FNV=0xa6224bb74648885aULL`,
`builds/80-d-b80wfin`), run 18599029 (2 cores, 4:07 h, STOP 49,605,930), analysis 18599033 (`l1_slope.py` /
`l1_slope_report.py` of exp/24-proxy-slope@79851dc) → `$HP_RUNS/80-slope/analysis/fin_vs_{p2l2x20,stk1}.report.txt`.
* Prefix coder output 8,321,332 B: **−6,741 B vs stk1** (18462319), −11,740 B vs p2l2x20 (18398061); Δfxcm ≤ 20 B, ΔPPMd 0.
* Slope (articles, live): **vs stk1 0.734 [0.665, 0.797]** (sub-ranges 0.651 / 0.838 / 0.725); vs p2l2x20 0.620
  [0.587, 0.650]. stk1's gain sat on the hard bytes, where fxcm absorbs most of it (0.512). The extra gain here is spread
  across all transformer-cost bins (slope 0.69–0.87 in each) and passes through better.
* **Prediction vs stk1:** 0.734 · (−0.0021857) · N/8 + 2 · (−16,126) = **−130.0 KB**. CI of s gives −121…−138; slot 24's
  ±0.06 systematic gives −122…−146. Via p2l2x20 the result is the same: −205.4 + 74.0 = −131.4 KB. The one full-run check
  of the method (stk1: −61.2 measured vs −74.0 extrapolated, 83 %) would give −108 KB. **Band −108…−146 KB.**
* **vs the combined candidate** (93,101,006; the release candidate swaps only the container, lead's build 18599079,
  comp9 −16,128 B; #5/b5h additive with stk1 on the prefix): **S ≈ 92,971,000 (92,955,000…92,993,000)**. Full compress
  18599130 is the lead's.

## Compute
GPU: arms ≈ 41 GPU-h (slot 80 agent); finish 1.26 + 5.14 = 6.40 GPU-h (cap 6). CPU (finish): ≈ 17.3 core-h allocated (L1 run 16.5, build 0.4, exports 0.3).
Container handed over: `$HP_WORK/runs/80-bundle/b80w_fin/export/container.np2.c5` (3,469,278 B, sha256 11bcf1d7…, FNV 0xa6224bb74648885aULL).
