# Slot 40 — upstream's final low-LR "fp32" stage, and freezing the oscillating codes

_Status 2026-11-25T01:10Z. Code: branch `exp/40-fp32-finish` (worktree `$HP_WORK/wt/40`), `harness/gpu/fp32fin/`.
Runs: `$HP_WORK/runs/40-fp32/`, `$HP_WORK/runs/40-slope/`. Every number names its job; ΔS uses the slot-24 slope 0.765 and
real NP2 container bytes: ΔS = 0.765 · ΔCE · 487,298,491 / 8 + 2 · ΔC; "extrapolated" = no L1/L3 coder run of that
container (yet)._

## Answer
* **Upstream's 07_fp32 stage works on p2l2x20**, against this slot's own pre-registered prior (|ΔCE| ≤ 0.0003):
  epoch 1 −0.00146 bits/token (−68 KB), epoch 2 −0.00170 (**−79 KB**). The second epoch adds only −0.00024, so one
  epoch is enough. Pre-registered arm, passes its kill line.
* **Freezing the oscillating codes** (post hoc, after the flip count; Nagel et al. 2022) works as well and is
  **replicated**: 1.07 M codes that flipped ≥ 2 times over e15–e20, fixed at their majority value, plus one epoch at
  the final lr: −0.00181 (seed 0) and −0.00187 (other data order). The same epoch without the freeze is *worse*
  (+0.00045, +0.00062), so frozen vs unfrozen is −0.0023 / −0.0025.
* The two partly stack: **stk1 = freeze epoch + 1 fp32-stage epoch: −0.00252 bits/token, container +2.3 KB.**
  At the standard slope 0.765 that is −112.8 KB, but **the L1 check measured this container's own slope at 0.512**
  [0.476, 0.547] (10 % prefix: −4,999 B coded vs p2l2x20). **Re-scored: ΔS ≈ −74 KB (−64…−83), S ≈ 93,178,000
  (−211 KB vs cmix-neif 2.0), extrapolated.** The gain sits on bytes the transformer finds hard, where fxcm absorbs
  most of it. Other arms of this family should be scored with s ≈ 0.5 (f16s2 e2 ≈ −53, frz1 ≈ −52 KB; inference).
* Iterative freezing (adding codes that oscillate during the frozen epochs) does not help (+0.00018, killed); the
  frozen continuation saturates after 2 epochs (frz3 −0.00008 over frz2).
* Averaging the milestones (a18, aema, a15) or majority-voting the codes without training is **worse** (+0.002 to
  +0.003): the last iterate is the best point of the tail.
* More epochs at the floor lr without freezing do not help (ctl1/ctl1s1 +0.0005). The e16→e20 decline was the cosine lr
  decay, not epochs; consistent with slot 04's l2x40.

## 1. What upstream's stage is (CPU reading)
`upstream/cmix-neif-2.0/training/tf/3_train/chain/07_fp32.json` → `reproduce.sh st_fp32` → `tree/rx3a.py` (identical in
neif 3.1 and the lanning copy):
* phase `fp32` (`tft/config.py make_config`, "his cooldown.py"): the same int4 weight / int8 activation quantizers as
  QAT, but fp32 activations and attention, flex attention, gradient checkpointing;
* 16 epochs, lr 1e-7, cosine to ×1e-8, no warm-up; a **fresh** optimizer (no `init_opt`): Muon (0.95, wd 0.1,
  match_rms_adamw) on the block matrices, AdamW (0.95/0.99, wd 0.01) on embeddings, unembedding, value embeddings,
  scalars **and every quantizer scale** (LSQ gradient, so scales train); no scale re-initialisation; **no size term**
  (rx3a has no rate-term path); all weights train;
* the export (`st_export`) reads `t3/fp32/model.tch`: the shipped weights are this stage's output.
Upstream: QAT e96 1.40948 (QAT-phase eval) → after the stage 1.40507. Beehive's version: 1 epoch at lr 3e-6.

## 2. Code flips at the end of p2l2x20's QAT (CPU, `flips.py`)
9,241,392 int4 codes, code = clamp(round(w / bf16(s)), ±qrow):

| milestones | lr mult | changed | share | median latent move (steps) |
|---|---:|---:|---:|---:|
| e10→e11 | 0.51→0.47 | 1,631,538 | 17.65 % | 0.173 |
| e15→e16 | 0.17→0.12 | 907,296 | 9.82 % | 0.086 |
| e18→e19 | 0.049→0.031 | 557,417 | 6.03 % | 0.042 |
| **e19→e20** | 0.031→0.025 | **500,841** | **5.42 %** | 0.034 |
| e15→e20 net | | 958,055 | 10.37 % | 0.094 |

Oscillation signature: the five per-epoch shares e15→e20 sum to ~35 % but the net change is 10.4 %; the flip share
falls 1.8× while the lr falls 4.7×. Flips per code over the five transitions: 0: 81.6 %, 1: 6.7 %, 2: 6.9 %, 3: 3.3 %,
4: 1.3 %, 5: 0.2 %; ≥ 2: 1,070,937 codes (11.6 %, near-dead rows excluded).

**What the fp32 stage changes** (f16s2 e1 vs p2l2x20): only 33,464 codes (0.36 %), median latent move 0.00045 steps
(as the LR integral predicted: 1e-7 is 125× below the final QAT lr), activation scales ≤ 1 %. At that lr only weights
within ~1e-3 steps of a boundary can flip, and they flip in the gradient's direction: an oscillation-free, greedy
settling of the margin. The prior (|ΔCE| ≤ 0.0003) assumed the effect scales with the movement; it does not, because
the movement is concentrated exactly where it matters.

## 3. Results (strict deployed eval, full package, n 487,298,491; p2l2x20 = 1.4137141, 3,483,102 B)
| arm | what | job | strict bits/token | ΔCE | container B | ΔS KB | band KB |
|---|---|---|---:|---:|---:|---:|---|
| f16s2 e1 | 07_fp32, epoch 1 of 16 | 18454312 | 1.4122512 | −0.00146 | 3,482,982 | **−68.4** | −63…−74 |
| f16s2 e2 | 07_fp32, epoch 2 of 16 (pre-registered) | 18454312 | 1.4120100 | −0.00170 | 3,483,154 | **−79.3** | −74…−86 |
| ctl1 | +1 epoch, lr ×0.025, size term on | 18456158 | 1.4141672 | +0.00045 | 3,481,766 | +18.4 | |
| frz1 | ctl1 + 1.07 M oscillating codes frozen | 18456158 | 1.4119056 | −0.00181 | 3,485,393 | **−79.7** | −74…−87 |
| ctl1s1 | ctl1, other epoch order | 18459453 | 1.4143327 | +0.00062 | 3,482,470 | +27.6 | |
| frz1s1 | frz1, other epoch order | 18459453 | 1.4118406 | −0.00187 | 3,485,345 | **−82.8** | −77…−90 |
| frz2 | frz1 + 1 more frozen epoch | 18459453 | 1.4114459 | −0.00227 | 3,487,616 | **−96.7** | −89…−105 |
| **stk1** | frz1 + 07_fp32 epoch 1 | 18459648 | **1.4111938** | **−0.00252** | 3,485,404 | **−112.8** | −104…−122 |

Post-hoc gate (stride 4, 122 M positions, job 18454574): milestones e16 1.42678, e17 1.42511, e18 1.42359, e19 1.42225,
e20 1.42183 (monotone); averages a18 +0.00207, aema +0.00226, a15 +0.00299; majority without training +0.00293. Their
order-0 code bytes are 6–18 KB smaller, net ΔS +65…+124 KB: killed.

## 4. Reading
* QAT ends inside an oscillation. The final noisy lr epochs keep ~5 % of codes flipping back and forth, and the last
  iterate's CE carries ±0.0005 of that noise (ctl1 vs e20). Two ways to end it both pay ~0.0018: stop the oscillating
  codes (freeze) and let the rest re-fit, or drop the lr 125× so that only gradient-directed flips at the margin happen.
* They overlap: on top of the freeze, the fp32 stage adds −0.0007 instead of −0.0015.
* Freezing costs 2–4.5 KB of container per epoch (frozen codes stop following the size term); the fp32 stage is
  container-neutral (no size term, ±0.1 KB).
* "More epochs at the floor lr" is not a lever on its own (ctl1, ctl1s1 both worse). Slot 04's l2x40 (no gain from 40 vs
  20 epochs at matched bytes) is the same finding.

| frz3 | frz2 + 1 more frozen epoch | 18462119 | 1.4113659 | −0.00235 | (order-0 +5.1 KB) | | |
| frzI | frz2 + 1 epoch, k2 + 86,824 iterative codes frozen | 18462119 | 1.4115417 | −0.00217 | (order-0 +5.9 KB) | killed | |

## 5. L1 check of stk1 (slot-24 method; build 18462318, run 18462319, 10 % prefix vs p2l2x20's dump 18398061)
Coder output on 0–49.6 MB: 8,328,073 vs 8,333,072 B (**−4,999 B**); transformer alone −9,447 B; Δfxcm +14.9 B,
ΔPPMd 0. Slope (articles, live bytes) **0.512 [0.476, 0.547]**, flat over 10-MB sub-ranges (0.547/0.497/0.493);
redirects 0.62; prose 0.53, structure 0.46. By the transformer's own cost: bytes > 4 bits carry −20.1 KB of Δtf, while
confident bytes get slightly worse (+9.4 KB). The coder passes on gains on surprising bytes poorly (fxcm best-but-unsure
bins s 0.23–0.38). Slot 24's 0.765 was measured on *worse* models; it overstates this kind of gain by 1.5×.

## 6. Open / next (lead decides GPU and the full compress)
* **L3 full compress of the stk1 container** (`$HP_WORK/runs/40-fp32/stk1/export/container.np2.c5`): ΔS ≈ −74 KB
  after the measured slope, past the −30 KB line.
* Untested: the fp32 stage on frz2 (or on an iterative-freeze result); a freeze threshold other than ≥ 2 flips; the
  freeze applied inside the QAT schedule (progressive freezing at e15+), which would avoid the extra epoch entirely.

## Commands
```bash
cd $HP_WORK/wt/40; source harness/env.sh
# code flips / entropy / averages / freeze spec (CPU, seconds)
$HP_PY -I harness/gpu/fp32fin/flips.py <a.tch> <b.tch> [out.json]
$HP_PY -I harness/gpu/fp32fin/freeze_spec.py <out.npz> <maj.tch> 2 <e15..e20 model.tch>
# fp32 stage (07_fp32 verbatim, stop after STOP epochs of the 16-epoch plan): envs/f16s2.env, envs/stk.env
bash harness/gpu/fp32fin/bind40.sh <slot> fp32fin/fp32fin.sh harness/gpu/fp32fin/envs/<x>.env
# freeze / control continuations via rx7r resume (+ data_seed, per-arm freeze spec): envs/frz.env, rep.env, iter.env
bash harness/gpu/fp32fin/bind40.sh <slot> fp32fin/frz.sh harness/gpu/fp32fin/envs/<x>.env
sbatch -A $HP_ACCOUNT --gpus=<n> -t <hh:mm:ss> -J hp-gpu-40-<x> --export=ALL,SLOT=<slot> $HP_REPO/harness/slurm/gpu_slot.sbatch
# export: sbatch $HP_WORK/wt/04-qgap/harness/gpu/qgap/export/export_arm.sbatch <arm dir> <model.tch> [outsubdir]
```
Best container: `$HP_WORK/runs/40-fp32/stk1/export/container.np2.c5` (3,485,404 B, sha256 9f2a7d60…); its model
`stk1/train/milestones/e0001/model.tch`. GPU used by this slot: 28.3 GPU-h (15 + the lead's +15 extension; 13.6 of it used) (ledger: docs/compute.md).
