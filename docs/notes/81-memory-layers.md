# Slot 81 (fresh explorer, Nov 30; scored Dec 5): product-key memory layers at equal bytes — DEAD

Branch `exp/81-memory-layers@210ca0d` (worktree `$HP_WORK/wt/81`, code `harness/slot81/`), runs and evidence
`$HP_WORK/runs/81-ladder/` (`fit81.json`, `fit81.out`, scoring script `score81.py`). Pre-registration and result in
`board/log.md` (2026-11-30T20:05Z, 2026-12-05T00:10Z). The agent that designed the test was lost in a crash; a takeover
agent scored the finished job against the pre-registered kill line, unchanged. GPU: 2.97 GPU-h (job 18538026,
1 A100 × 2:58 h, berzelius-2026-371).

## Question
The score is bound by container bytes. A product-key memory (Lample et al. 2019) stores key→value slots whose keys are
nearly free (product of two small sub-key sets) and reads only the top-k values per token, so per byte it holds more
slots than an MLP. If one added memory parameter buys more bits/token than one added MLP parameter, swapping MLP bytes
for memory bytes at equal container size lowers S. The literature only compares at equal FLOPs with huge memories;
lit review 41's dismissal does not give a per-parameter number. This test measures that number.

## Design
Slot 33's lr-5e-4 fine-tune ladder: rung parents `ctl.c128` (k40 / k20 / k10), 60-epoch recovery plan stopped at e16,
same seed and data order as `33-ladder/<rung>/ftlr0.0005/ctl`. Two memories, on blocks 5 and 10, read the MLP's input
and add to its output; values start at 0, so the network starts as the parent. 2 heads, top-16 per head,
n_sub = 34 / 40 / 48 (1,156 / 1,600 / 2,304 slots per memory), i.e. 77,040 / 148,176 / 302,400 added parameters =
0.98–1.00× those of slot 33's w15 arm (d_mlp × 1.5, same parent, same plan). Memory parameters in their own AdamW group:
arm **pk** lr × 1, arm **pk4** lr × 4. Reference: w15's Δ(e16) vs ctl, ln-N extrapolated to N = 9,285,596.

Kill line (with the better of pk / pk4 at e16): dead if (a) r_k10 = Δ_pk / Δ_w15 at k10 < 1.0, or (b) the ln-N
extrapolation of Δ_pk is above 1.3 × (−0.0217) = −0.0282 bits/token. Ceiling arithmetic: a swap of x MLP parameters at
gain ratio r gives ΔCE ≈ (r − 1)·slope·x, slope ≈ 0.02–0.07 bits/token per 3.1 M parameters; 0.3 MB of S needs
r ≳ 1.3 for x ≈ 2–3 M.

## Run checks
k40 smoke (40 steps, both arms) passed; all six arms reached e16 with evals at e1/2/4/8/16; no non-finite values;
n_scored equals the control's at every rung; all six watchers state ok, no alarms.

## Result (bits/token, Δ vs ctl at e16)

| arm | k40 | k20 | k10 | ln-N extrapolation ± 2 SE |
|---|---:|---:|---:|---:|
| w15 (slot 33) | −0.00156 | −0.00461 | −0.00891 | −0.02174 ± 0.00247 |
| pk (lr × 1) | −0.00202 | −0.00294 | −0.00541 | −0.01120 ± 0.00371 |
| pk4 (lr × 4) | −0.00380 | −0.00535 | −0.00739 | −0.01367 ± 0.00086 |

Ratio pk4 / w15: 2.44 (k40), 1.16 (k20), **0.83 (k10)**, **0.63 extrapolated**.

* **(a) hit:** r_k10 = 0.83 < 1.0.
* **(b) hit:** −0.0137 > −0.0282; the memory would need about twice its extrapolated gain.

**Trajectory: the gap opens; it does not close.**

| k10, Δ vs ctl | e4 | e8 | e16 |
|---|---:|---:|---:|
| w15 | −0.00032 | −0.00341 | −0.00891 |
| pk4 | −0.00141 | −0.00409 | −0.00739 |
| extrapolated ratio pk4 / w15 | 0.69 | 0.74 | 0.63 |

The memory starts ahead because it is function-preserving: zero values, while w15's new columns cost an early bump.
Width passes it between e8 and e16. From e8 to e16 width gains −0.0055 and the memory −0.0033. Across sizes the picture
is the same: the memory's per-parameter advantage at k40 (2.4×) is gone by k10, and its ln-N slope is half of width's
(−0.0028 vs −0.0057 per unit ln N). The pre-registered worry, that sparse new values are under-trained early and catch
up later, is not what the curves show.

## In S
With the pre-registration's swap arithmetic at r = 0.63: a 2–3 M-parameter swap costs +0.005…+0.025 bits/token =
**−225…−1,181 KB of S (central −633 KB)**. No swap arm was run; the chart row (−633 KB, extrapolated) is this conversion
of a measured ratio.

## Caveats
* One seed per arm. ctl2 − ctl ≤ 0.0001 at k40; k10's ctl2 was stopped. pk4's fit residual is 0.00013.
* Best-of-two selection (pk4) is optimistic.
* lr × 4 beat lr × 1 at every rung, so a higher memory LR is untested. It would need +20 % at k10 and +100 % at full
  scale to pass, against a falling ratio with N.
* Not swept: placement (blocks 5 and 10), top-k 16, 2 heads, value dimension = d_model.
* bf16 only. A survivor would have needed a QAT-retention check; int4 values of a sparse table are an extra unknown,
  not measured.
* The comparison is fine-tune mode (memory added to a trained parent). From scratch, the two arms could rank
  differently (slot 33 §3: width gains more from scratch than when grown).

## Reading
At these sizes, in the train = test regime, a dense MLP column is a better store per parameter than a product-key slot,
and the gap grows with model size. That fits the Physics-of-LMs 3.3 MoE result (less knowledge stored per total
parameter) more than the "≈ 2× slots per byte" argument: cheap keys do not make up for sparse, rarely updated values.
Memory-layer families (PKM, hashed n-gram memory — slot 08's hnm, also negative) are closed for the weight budget.
