# Slot 23 (fresh explorer): non-scalar weight codes (lattice quantisation of the transformer weights)

Branch `exp/23-vector-weights@c3fb659` (worktree `$HP_WORK/wt/23`). Code: `harness/explore23/` (CPU RD measurements),
`harness/gpu/qgap23/` (GPU PTQ screen, a copy of slot 04's `qptq.py` with lattice schemes; **not run**: no GPU jobs by
explorers). Evidence: `$HP_WORK/runs/23/`. CPU jobs 18387619, 18387622, 18387627, 18387632 (about 0.3 core-hours in all).

## What
The container stores each weight as a scalar on a per-row int4 grid (3.23 bits/weight after entropy coding).
Quantising groups of weights jointly on a lattice (D4, E8) has a smaller cell for the same point density
(space-filling gain), so for equal distortion it needs fewer bits. Dequantisation happens at load time, so the
lattice points must be integer vectors that fit the shipped int8 arenas.

What I did not assume: that the high-rate bound (D4 ≈ 0.06, E8 ≈ 0.11 bit/weight) applies at our rate and to these
weights; that a lattice cannot fit the shipped kernels; that MSE is the right distortion (Fisher-weighted error is
reported too).

## How it was measured
* Source: the float recovery parent `runs/l0-train-a/recovery/ende/model.tch` (the parent of slot 04's QAT arms).
  Every quantised matrix, with rows normalised by their RMS. Scale side info is the same for all schemes.
* Rate: a real decodable static order-0 code per tensor. It uses the histogram of integer coordinates, and the last
  coordinate of a lattice vector is coded with the histogram renormalised over the values the lattice allows
  (parity for D4; parity and sum mod 4 for E8 in its integer form 2E8). For scalar codes this equals slot 04's
  order-0 entropy, and my scalar rates reproduce slot 04's `c40-ptq-a/ptq.jsonl` exactly (3.6579 / 3.3728 / 3.1165 /
  2.859 bits/weight).
* Distortion: MSE (equal-rate comparison on each scheme's Pareto frontier), and the Fisher-weighted error with
  slot 04's cached diagonal Fisher (`runs/04-qgap/c40-ptq-a/fisher.pt`).
* Deployable ranges were read from `compressor/src/tf1/opt/qmat.h`. Dense int8 arenas accumulate in int16 with the
  bound chunks × 2 × 255 × |w|. For d_in ≤ 256 that allows |w| ≤ 8 with no change. For the d_in = 192 sites it allows
  |w| ≤ 10, so E8 can be stored as 2E8 with |y| ≤ 10 and the 1/2 folded into the row scale. Sparse nibble arenas
  (mlp.down, prior_embedding) take [-8, 7] if the bias constant changes from 7 to 8.

## Numbers
| test (job) | result |
|---|---|
| synthetic Gaussian check (login node) | D4 0.061, E8 0.106 bit/weight: theory reproduced |
| unclamped, all 9.24 M weights (18387619) | D4 **0.060**, E8 **0.108–0.109** bit/weight at 2.8–4.0 bits/weight (69–70 KB / 124–126 KB of container) |
| deployable D4 (dense ±8, sparse [-8,7]) vs shipped-range scalar ±7, Pareto (18387622) | 0.060 bit/weight at 2.6–3.2 bits/weight = **68–69 KB** (45 dense + 23 sparse); 0.057 at 3.4 bits/weight |
| scalar with the wider ±8 range (control) | +0.000–0.002 bit/weight: the range alone buys nothing (agrees with slot 04) |
| deployable E8, \|y\| ≤ 10, dense sites only (18387627) | 0.107 bit/weight up to 2.8 bits/weight, 0.102 at 3.0 (77 KB); **cannot reach 3.2 bits/weight** for 91 of 136 tensors because the clamp binds; \|y\| ≤ 12–14 keeps 0.104–0.109 but needs wider int16 accumulation |
| Fisher-weighted error at equal m, qptq23 quantisers (18387632) | at ≈ 3.11 bits/weight: urow 920.7 k, d4row 850.8 k (−7.6 %), e8row 831.6 k (−9.7 %, at 3.099 bits/weight); at 2.86 bits/weight: −6.2 % / −10.8 %; at 2.58 bits/weight: −8.0 % / −12.5 % |

Reading: the weights behave like independent heavy-tailed scalars after row scaling. The lattice gain is the
textbook space-filling gain, with no extra gain from dependencies between weights, and it survives the deployable
integer ranges. At the shipped rate (about 3.2 bits/weight), D4 saves about 69 KB of container. E8 is limited by the
±10 range there; at 3.0 bits/weight, E8 on the dense sites plus D4 on the sparse ones saves about 101 KB.
Interpolating slot 04's PTQ curve (urow bits/token against Fisher error), e8row's error at 3.10 bits/weight would
need about 3.20 bits/weight with urow (≈ 0.10 bit/weight, ≈ 115 KB). In PTQ terms that is about −0.06 bits/token at
equal rate (C40, weights only). This is an interpolation, not an evaluation.

## What it implies for S
Gross ceiling at equal distortion: **+137 KB (D4) to +200–230 KB (E8 + D4) of S** (container × 2). This is weak
evidence. It rests on PTQ/MSE, not on a QAT-trained model at equal container bytes. Three things are not measured:
1. Whether QAT keeps the gain. The shipped QAT codes have moved to an effectively coarser grid (odd levels nearly
   empty, slot 04), and nothing yet shows how a rate-penalised QAT behaves on a lattice.
2. The real NP2 coder: its adaptive contexts and bits-back extension would have to code lattice vectors, and the
   order-0 estimates are only good to about ±1.5 % (slot 04).
3. Engine changes: container reader for lattice vectors, nibble bias 8, sparse widening every 8 pairs instead of 9.
   No kernel time change on dense sites.

## What would ship it
QAT with a lattice projection (STE through nearest-D4/E8; both are vectorised in `qptq23.py:_dbox/_e8box`), the C1
size term rewritten for lattice codes, an NP2 coder for lattice vectors, and the loader and nibble changes above.
Several days of work for at most ~0.1–0.2 MB. That is below the award threshold scale, but it is orthogonal to slot
04's step-allocation lever and adds to it.

## Next experiment and GPU request
`harness/gpu/qgap23/` holds the PTQ screen on C40 with the recovery parent. It has 19 points: urow, d4row, e8row,
and slot 04's best Fisher allocation `ftrow a=0.5` with and without a lattice (`lat_ftrow`). It reuses slot 04's
cached Fisher. Estimated **≈ 0.7–1 GPU-h, 1 A100**. Bind and submit as for slot 04:
```bash
cd $HP_WORK/wt/23 && bash harness/gpu/qgap23/bind23.sh 23ptq qgap23/qptq23.sh harness/gpu/qgap23/envs/c40-ptq23-a.env
sbatch -A $HP_ACCOUNT --gpus=1 -t 02:00:00 -J hp-gpu-23-ptq --export=ALL,SLOT=23ptq $HP_REPO/harness/slurm/gpu_slot.sbatch
```
Output: `$HP_WORK/runs/23/c40-ptq23-a/ptq.jsonl`. Kill line: if d4row/e8row do not beat urow by ≥ 0.03 bits/token at
equal bits/weight (C40 PTQ), or if the lattice adds nothing on top of `ftrow`, the family is dead. Only if it passes:
one QAT arm (lattice STE, ~20 GPU-h) against l2x20.

## Update 2026-11-20T21:00Z: PTQ screen result and the prepared retraining arm
* **PTQ screen 18387641** (C40, 9 min, `runs/23/c40-ptq23-a/ptq.jsonl`; the urow control reproduces slot 04 exactly).
  Δ bits/token at equal bits/weight:
  * d4row vs urow: −0.015 / −0.093 / +0.040.
  * e8row vs urow: −0.091 / −0.111 / −0.037.
  * D4 on top of slot 04's ftrow allocation: −0.022 / −0.041.
  * E8 on top of ftrow: +0.256 / +0.041. The ±10 box clips the fine steps the allocation gives sensitive tensors.

  Each point is about as noisy as the effect. **E8 is dropped and D4 narrowly passes** (mean −0.032 against the 0.03 line).
* **D4 inside ±7** (job 18387674): it saves 0.059 bit/weight at ≤ 3.0 bits/weight and 0.050 at 3.2. With ±7 the kernels, the C1
  grids and the NP2 range stay as shipped; only the container must code the parity of each 4-group.
* **Arm** (`exp/23-vector-weights@af09a68`, `harness/gpu/qgap23/`):
  * `lattice_fq.py`: D4 fake quantisation, LSQ straight-through estimator, per-row bf16 scales as upstream, scales
    × 2^-1/4 at the start.
  * `rx7r_lat.py`: upstream rx7r with `fakequant.install` wrapped.
  * `bake_lat.py`: weights baked onto the lattice for strict evaluation, with the parity-aware code rate.
  * `qarm23.sh`: a copy of slot 04's qarm.sh.
  * CPU test on the real QAT model: all 155 quantizers installed, forward equals s·D4, gradients flow.
* **Base:** l2x20. Slot 04's sgn arms sit well behind l2x20 (+640 KB and +1.67 MB proxy), so rate-gradient scales do not
  capture the allocation. Env `envs/full-lat-l2x20.env`, watch reference l2x20, early gate at ref + 0.05 nats.
  Pre-registered: success if dS_proxy_est < −100 KB vs l2x20. About 20 GPU-hours on 2 A100s. Expected value is low:
  the much larger PTQ allocation gain also vanished under QAT in sgn.

## Result 2026-11-21: the D4 QAT arm is negative; family retired
Job 18387720 (`runs/23/full/arms/lat-l2x20/report.json`): strict 1.421462 bits/token (+0.00805 vs l2x20). Codes 3.583 MB after
the parity credit (scalar-pooled 3.857 MB) vs 3.455 MB (+127 KB). ΔS vs l2x20 is +711 KB (s 0.93) / +637 KB (s 0.78), and vs
shipped +699 KB / +550 KB. The arm is worse on CE and on bytes, so the exchange rate does not matter.

Mechanism: in rate-penalised QAT the scalar grid becomes an effective step-2s grid (odd levels empty). The D4 projection's
parity constraint keeps putting coordinates on odd levels, so the codes cost 0.35 bit/weight more before the 0.24-bit parity
credit, and the straight-through estimator is noisier. The space-filling gain measured at equal MSE (PTQ) does not exist in
this regime. Not worth retrying: E8 is clamp-limited, and a D4 arm with a stronger λ would only trade along the same
dominated curve.

If the family were ever reopened, the one variant I have not tested is a lattice built on the coarse grid that QAT already
finds: D4 on the even sublattice (2Z)^4 ∪ (2Z+1)^4-type codes, i.e. a lattice aligned with the size term's step 2s. I expect
little from it.
