# Slot 25 — compute without bytes: looped depth with a function-preserving init

_2026-11-22. Code: branch `exp/25-looped-depth` (worktree `$HP_WORK/wt/25`), `harness/slot25/` (`proxy/` CPU proxy,
`gpu/` the GPU arm). Evidence: `$HP_WORK/runs/25-loop/`. CPU used ≈ 160 core-h. GPU: none yet (one arm written, §5)._

## Answer
* **Extra passes of existing layers buy little, and only at the top of the stack.** In a CPU proxy that has the shipped
  model's depth wiring, a second pass of the top block costs +25 % compute and gains 0.20 % of CE after 6 epochs (still
  growing). A unique copy of a block, at the same compute, gains 0.93 %. Passes lower in the stack are at noise level.
* **Price, transferred to the real model:** ≈ 0.0005–0.0010 bits/token per extra engine hour, i.e. **25–50 KB of S
  per CPU-hour**. That is below the 72 KB/h that link-context rows cost and below the 85 KB/h the chart charges, so a
  loop only pays from hours that are free: the 5.3 h of unused headroom, or row batching.
* **Net from the free headroom:** about 2.7 h (one KDA block, layers 12–13, looped once) → **ΔS ≈ −65…−135 KB**. That
  assumes the bf16 gain survives QAT, and a better parent kept only ~20 % (slot 04). More hours add almost nothing,
  because lower blocks are not worth looping. Together with p2l2x20 that is about −190…−260 KB. **Not on a path to the
  award.**
* A cheap real-scale test is written and CPU-rehearsed: a 4-epoch screen of the top-block loop, matched to the recovery
  run, ≈ 3.5 GPU-h, with a pre-registered kill line (§5).

## 1. Paper ceiling (from the priors, before measuring)
* Engine hours per extra pass come from slot 02's profile and slot 05's site split (`loop25.py cost`): MLP 0.65 h,
  KDA mixer 0.70 h, a whole KDA layer 1.35 h, a whole windowed-attention layer 2.55 h (its attention alone is 1.48 h).
  The 16 layers sum to 26.4 h of the transformer's 26.5 h.
* Slot 10's proxy: running 4 unique blocks twice (2× compute) was worth 1.19× the parameters. So one extra pass in a
  16-layer stack is worth about ln(1 + 0.19/16) = 0.012 of ln N. Slot 08's tying result puts the real model's elasticity
  at β ≥ 0.12 bits/token per ln N at fixed compute (0.083 for halving, not converged). That gives −0.0014…−0.0024
  bits/token per KDA-layer pass, or **50–80 KB/h**. The 5.3 h of headroom would then be worth −270…−450 KB at full QAT
  retention.
* Bytes: 193 numbers per extra sub-layer pass (a depth query + a gate); ≈ 1.5 KB per copy for a block. Negligible.

## 2. Function-preserving insertion (new for this architecture)
Slot 05 wrote that depth growth is not function-preserving under AttnRes. That holds for a whole new block that adds a
*source*. It does not hold for a pass that writes into the **partial sum of an existing block**: its output × g with
g = 0 leaves the partial bit-identical, and nothing reads the op. Each op has its own depth query, a copy of its source
sub-layer's query, and a scalar gate (effective LR ×10 through `gscale`). Its KDA state or KV ring is a separate
instance; the weights are shared.
`loop25.py check` (real model on CPU; the mixer is replaced by a CPU stand-in, everything else is upstream code) shows:
* bit-identity with upstream `arch.py` at g = 0;
* gradients reach the shared weights and the gate;
* the new parameters land in AdamW;
* a variant that checkpoints the extra passes gives identical gradients.

Rehearsals: 18403255, 18403315, 18406104.

## 3. CPU proxy (`proxy/loop_proxy.py`)
**Setup.** Byte transformer: d 128, 8 layers, 4 heads, ReLU² MLP 512, AttnRes replace with blocks of 2 (as shipped),
ctx 256, 16 MB of enwik9, scored in-sample (2 MB) and held-out (1 MB). The base gets 4 epochs. Each arm then
continues 2 or 6 epochs with a recovery-style re-warm (0.1 → 1 over 2 %, cosine to 0.025), from the same base, in the
same data order. Jobs: 18403154–170, 18406100–103. Every retrofit arm was bit-exact at insertion.

| arm (extra compute) | 2 ep Δ in-sample | 6 ep Δ in-sample (held-out) |
|---|---:|---:|
| control | 1.4539 (seed 1: 1.4531) | 1.3824 (1.5605) |
| 2nd pass of block 0-1 / 2-3 / 4-5 (+25 %) | −0.0004 / −0.0004 (seed 1: −0.0000) / −0.0003 | |
| **2nd pass of top block 6-7 (+25 %)** | **−0.0016 (seed 1: −0.0016)** | **−0.0028 (−0.0022)** |
| MLP-only passes, layers 2-5 (+28 %) / mixer-only (+21 %) | −0.0008 / −0.0003 | |
| blocks 2-3 and 4-5 (+49 %) | −0.0006 | |
| plain repeat, gate starts at 1 (not preserving) / gscale 1 | +0.0000 / −0.0001 | |
| **unique copy of block 2-3 (+25 % compute, +24 % params)** | **−0.0041** | **−0.0128 (−0.0067)** |

From scratch (6 epochs): S8 1.4305; **S8 + looped block 2-3: 1.4364 (worse)**; S10 unique: 1.4025.

Readings:
1. Loop vs unique copy at equal compute: **0.09 (2 ep, block 2-3)** and **0.22 (6 ep, top block)**. Slot 10's 1.19×
   (plain residuals, a 4-block cycle) does not reproduce with AttnRes reads. From scratch the loop even hurts.
2. Position matters: only the top block's loop clears noise (σ ≈ 0.0005–0.0008), and it reproduces across data seeds.
   More passes lower in the stack add nothing (+49 % compute: −0.0006).
3. The init is not the bottleneck: the plain repeat starts badly damaged (1.49 → 2.35) and recovers to the same point.
   Retrofitting works; retraining from scratch is not needed (and is worse here).
4. The gap grows with training (−0.0016 → −0.0028 from 2 to 6 epochs), so a short real arm understates it.

## 4. Transfer to the real model and net ΔS
* Relative effect of the top-block loop: 0.20 % of CE after 6 epochs. On the real model (1.405 bits/token), two KDA
  passes cost 2.7 h. Mapping by compute fraction (+12.5 % in a 16-layer stack, against +25 % in the proxy) gives 0.10 %
  = 0.0014 bits/token. Mapping per pass gives 0.20 % = 0.0028. So: **0.0005–0.0010 bits/token per CPU-hour, 25–50 KB/h**
  (ΔS = 0.78·ΔCE·N/8). This is below the paper ceiling of §1 (50–80 KB/h).
* Funded by:
  * the free 5.3 h of headroom: −65…−135 KB;
  * row batching (1.5–2 h, bit-exact): a second loop would go into a lower block, worth ~0 by reading 2;
  * link-context hours (72 KB/h): loses;
  * sepfold's ~5 h: same limit as row batching (no good second block).
* QAT retention is unknown. Parent2's bf16 gain kept ~20 % after QAT; a capacity gain may keep more.
* Chart convention (85 KB/h charged): ≈ −100 + 230 = **+130 KB worse**. Row `25-loop-top2`, −130.

## 5. GPU arm (written, CPU-rehearsed, not submitted)
`harness/slot25/gpu/`:
* `loop25.py`: the install, init, CPU check and cost.
* `rx7q_loop.py`: rx7q with loops; cfg key `loop25`.
* `arm25.sh`: the recovery's own cfg plus init/stop_at/loop25.
* `gate25.py`: early gates G0–G3 against the recovery log; a failed gate touches `train/STOP`.
* `bind25.sh`, `envs/full-t2e4.env` (top KDA block 12–13), `envs/full-k4.env` (blocks 4-5 + 8-9, kept for reference).

The extra passes are activation-checkpointed (`LOOP_CKPT=1`), because the control already uses 36 of 40 GB.
```bash
cd $HP_WORK/wt/25 && source harness/env.sh
bash harness/slot25/gpu/bind25.sh full25-t2 harness/slot25/gpu/envs/full-t2e4.env
sbatch -A $HP_ACCOUNT --gpus=4 -C thin -t 01:45:00 -J hp-gpu-25-t2 --export=ALL,SLOT=full25-t2 $HP_REPO/harness/slurm/gpu_slot.sbatch
```
* **Cost** ≈ 3.5 GPU-h: 4 epochs × 0.6 GPU-h × 1.15, plus the e4 evaluation and staging.
* **Watching:** `watch/ref` = the recovery shim; the watcher sidecar runs in alarm mode. gate25 compares to the control:
  * G0 step-16 |Δloss| ≤ 0.003 nats (function preservation);
  * G1 steps 48–256 ≤ +0.010;
  * G2 epoch 1 ≤ +0.005;
  * G3 e4 ≤ +0.0025 bits.
* **Pre-registered kill line** (ΔCE vs recovery e4 1.4063027):
  * ΔCE(e4) > −0.0005: close the family.
  * ≤ −0.0005: continue the same slot with `STOP_AT=16` (+≈ 9 GPU-h). At e16 (vs 1.3863909), > −0.0015 means close;
    ≤ −0.0025 means a 60-epoch parent and a QAT-20 arm against l2x20 (≈ 40 + 25 GPU-h), then the engine.
* Engine work if it ever passes: `zb_layers` in `model_opt.cpp` becomes an execution list. It needs more AttnRes read
  slots (AR_NQ), extra KDA state instances, and care with the fast-weight head, which reads the MLP codes of layers
  12–15.

## 6. What would change the conclusion
* The real screen at e4 lands at ≤ −0.0015 (≥ 2× the transfer's upper end), i.e. compute is worth more at the real
  scale than in the proxy.
* A different loop form that the proxy did not cover: a loop through the KDA state (re-reading the sequence), or loops
  of the windowed-attention layers. These are more expensive per pass, 2.55 h.

## 7. Outcome of the GPU screen (job 18406953, submitted by the lead) — closed
* t2 (KDA block 12–13 looped once; 2.7 h on the reference machine = 10.2 % of the transformer's 26.5 h, 5.5 % of
  49.2 h; ≈ 3.3 h on our nodes, which run the baseline at 59.9 h): **e4 1.4062615 vs recovery 1.4063027, ΔCE −0.000041**,
  far above the kill line −0.0005. All early gates passed (step-16 Δ +4e-6 nats: insertion is exact on GPU too).
* The loops never really switched on: effective gates 0.08 / 0.05 / 0.13 / 0.01 after 2,179 steps, with no consistent
  gradient sign. Training cost ×1.21 per step. ≈ 3.5 GPU-h.
* Under the chart's 85 KB/h charge: ≈ −228 KB (`25-loop-t2-gpu`). If paid from the free headroom: ≈ 0.
* Family closed. A forced plain repeat (gate 1 at start) was not run; the proxy showed it ends at the same point.
