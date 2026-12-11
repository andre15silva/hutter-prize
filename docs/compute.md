# Compute: how this project uses Berzelius

Source: <https://hpc.pages.naiss.se/user-documentation/berzelius-docs/> (read 2026-11-18) and
`projinfo` / `sinfo` on the login node.

## What is available

| resource | partition / flag | per-GPU share | charge (GPU-h per hour) | use here |
|---|---|---|---:|---|
| A100 40 GB ("thin", EPYC 7742) | `--gpus=N -C thin` | 16 cores, 128 GB | 1 per GPU | transformer training |
| A100 80 GB ("fat", EPYC 7742) | `--gpus=N -C fat` | 16 cores, 256 GB | 2 per GPU | only if RAM/VRAM requires it |
| CPU nodes (EPYC 9534, 128 cores, 1.1 TB) | `-p berzelius-cpu -c N` | ~7.8 GB per core | 1/16 per core | full-length compressor runs, builds, data dumps |
| H200 141 GB (separate "Hopper" system) | log in to `berzelius-hopper` | 14 cores, 256 GB | 1 per GPU | **not reachable from this session** (needs an interactive password + TOTP login) |

* Max wall time 72 h. Node-local NVMe at `/scratch/local`, wiped after each job.
* Building container images must happen on compute nodes; login nodes are for editing and submitting.
* Projects: `berzelius-2026-167` (2500 GPU-h/month, storage `/proj/assert-berzelius`) and
  `berzelius-2026-259` (2000 GPU-h/month, `/proj/superlean`). Both are shared with other group
  members. On 2026-11-18 the trailing-30-day use was 1543 h and 478 h respectively.

## Cost model for this project

| job | resources | cost |
|---|---|---:|
| one full-length compress *or* decompress run (~50 h, 1 pinned core, 4 cores allocated for memory headroom) | CPU partition | ≈ 12.5 GPU-h |
| training-data dump for the transformer (≈ 6 h, 50–64 GB RAM ⇒ 8 cores) | CPU partition | ≈ 3 GPU-h |
| one transformer training epoch on the full package, **measured on A100-40GB** (job 18344762) | A100 | bf16 0.48 · QAT 0.86 · fp32 3.67 GPU-h |
| one strict (deployed-form) evaluation of the full package (scaled from the C40 measurement) | A100 | ≈ 1.4 GPU-h |
| upstream's complete training chain (600 bf16 + 96 QAT + 16 fp32 epochs) | A100 | ≈ 430 GPU-h (not planned as-is) |

Because the allocation is shared, training work is planned around short fine-tunes from published
weights and short comparative runs rather than full retraining from scratch.

## Budget and usage log

Budget set by the project owner (2026-11-19): **about 750 GPU-h per week** across both accounts, a soft limit
(it replaces the self-imposed 150 GPU-h/week of 2026-11-18). CPU-partition jobs count at 1/16 GPU-h per core-hour.
Both accounts are shared allocations (`projinfo`: 2026-259 has 2000 h/month shared with other users, 2026-167 has
2500 h/month); `berzelius-2026-259` has the higher queue priority right now, so jobs default to it and spill over to
2026-167 when 259's queue slows down.

| date | job id | what | account | GPU-h |
|---|---|---|---|---:|
| 2026-11-18 | 18344236 | build container + baseline compressor (8 cores, 9 min) | 2026-167 | < 0.1 |
| 2026-11-18 | 18344295 | full decompress of the published archive (4 cores, ~50 h) | 2026-167 | ~12.5 (running) |
| 2026-11-18 | 18344421 | full compress with our build (4 cores, ~50 h) | 2026-259 | ~12.5 (running) |
| 2026-11-18 | 18344485, 18344531 | probe and full training-package builds (4 / 12 cores) | 2026-259 | ~6 (running) |
| 2026-11-18 | 18344462 | GPU environment check (1 A100, < 1 min) | 2026-259 | < 0.1 |
| 2026-11-18 | 18344582 | probe package C40 (8 cores, 19 min) | 2026-259 | < 0.2 |
| 2026-11-18 | 18344762 | GPU bring-up on C40: evaluations + timing (1 A100, 65 min) | 2026-259 | 1.1 |
| 2026-11-18 | slot 02 jobs | L1 harness builds and partial runs (~40 core-h on 2026-167 by mistake, rest on 259) | both | ~10 (est.) |
| 2026-11-18 | 18345876 | L0 screen of 17 post-hoc weight candidates on C40 (1 A100, ≤ 4 h) | 2026-259 | ≤ 4 |
| 2026-11-18 | 18345877 | train-a, first attempt: rank 0 stalled in the acceptance eval, cancelled after ~1 h | 2026-259 | 4.2 |
| 2026-11-18 | 18347127, 18347148 | stall debugging: 4-GPU strict evals on C40 and on the full package (both passed) | 2026-259 | ~1.3 |
| 2026-11-18 | slot 05 jobs | C40 width pilots (w1280, w1536, p768, control, graft; 1 A100 each) | 2026-259 | 9.7 |
| 2026-11-18 | 18347541 | train-a, second attempt: 60-epoch bf16 recovery run (4 A100, 9.0 h, complete) | 2026-259 | 36.1 |
| 2026-11-18/19 | slot 04 jobs | H3 evals, C40 arm validation, 4 full-package QAT arms (1 A100 each, queued) | 2026-259 | ~26 (est.) |

Queue note (2026-11-18): jobs under `berzelius-2026-259` start within minutes; the same jobs under
`berzelius-2026-167` were estimated to wait 6–20 hours (fair-share priority), so new jobs default to 259.
| 2026-11-19 | 18347610, 18347627/628, 18347925 | slot 04: H3 evals (C40), arm validation, real-parent PTQ decomposition (1 A100 each) | 2026-259 | 1.9 |
| 2026-11-19 | 18347765–768 | slot 04: 5-epoch QAT arms ctl / l0 / l3x / h1q15 (1 A100 each, ~5.5 h) | 2026-259 | 22.1 |
| 2026-11-19 | 18362611 (failed after init), 18362897 | slot 04: shipcont, 5 QAT epochs from the shipped quantised state (1 A100) | 2026-259 | 0.16 + ~5.5 (running) |
| 2026-11-19 | 18362610 | slot 04: l2x20, 20 QAT epochs λ 5.4e-9 (4 A100, queued) | 2026-259 | ~18.7 (est.) |
| 2026-11-19 | 18362619 | slot 04: stride-8 strict curve of l2x20 milestones (1 A100, after l2x20) | 2026-259 | ~0.65 (est.) |
| 2026-11-19 | 18363788–792 | slot 04 long batch: l1x20, l3x20, l2x40, parent2 (60 bf16 ep), p2l2x20 (2 A100 each, queued) | 2026-259 | ~124 (est.) |
| 2026-11-18/19 | 1834761x/23/85/773, 18347912–915, 18362616/625–627/899, 18363793–796 | slot 04: CPU NP2 exports (2–4 cores, ~10 min each) | 2026-259 | < 0.5 |
| 2026-11-19 | 18364376, 18364378 | slot 08 weight-tying pilot (arms t2, u2; 4 A100 each, ≤ 5 h) | 2026-259 | ≤ 40 |
| 2026-11-19 | 18365480, 18365482 | slot 04: shipc-l2x / shipc-l3x, 5 QAT epochs from the shipped state at λ ×2 / ×3 (1 A100 each) | 2026-259 | ~11 (est.) |
| 2026-11-19 | 18365839 | slot 08 hashed n-gram memory pilot (4 A100, ≤ 4 h) | 2026-259 | ≤ 16 |
| 2026-11-19 | 18364376, 18364378 | (actual) slot 08 tying pilot used | 2026-259 | ~35 |
| 2026-11-20 | 18375392 | slot 12 fine-tune recovery test (ship-once tier 3; 4 arms, 1 A100, ≤ 5 h) | 2026-259 | ≤ 5 |
| 2026-11-20 | 18363788–791 (+792 queued) | slot 04 long batch actuals: l1x20 19.5, l3x20 19.5 (2 A100 × 9.7 h); l2x40, parent2 running | 2026-259 | 39 + running |
| 2026-11-20 | 18362610 | slot 04 l2x20 actual (4 A100 × 5.44 h) | 2026-259 | 21.8 |
| 2026-11-20 | 18365480, 18365482 | slot 04 shipc-l2x / shipc-l3x actuals (1 A100 × 5.5 h) | 2026-259 | 11.1 |
| 2026-11-20 | 18375299, 18375408, 18375434 | slot 04 PTQ quantiser screens a/b (C40) + c1_rate_v2s C40 check (1 A100) | 2026-259 | 0.85 |
| 2026-11-20 | 18375678, 18375680, 18375682 | slot 04 rate-aware-scale QAT arms sg025 / sg05 / sg1 (20 ep, 2 A100 each, queued) | 2026-259 | ~58 (est.) |
| 2026-11-20 | 18375302 | slot 04 NP2 K-cap writer test (CPU) | 2026-259 | < 0.1 |
| 2026-11-20 | 18377699 | slot 17 per-document steering inside the network (layers 7, 11; 1 A100, ≤ 3 h) | 2026-259 | ≤ 3 |
| 2026-11-20 | 18375678/680/682 | slot 04 sg025/sg05/sg1 — collapsed (unnormalised scale gradient), cancelled at epoch 16–17 | 2026-259 | 47.3 (wasted) |
| 2026-11-20 | 18378916, 18378918 | slot 04 sgn1 / sgn2: rate-aware scales with LSQ normalisation (20 ep, 2 A100 each) | 2026-259 | ~39 (est.) |
| 2026-11-20 | 18363790 | slot 04 l2x40 actual (2 A100 × 19.1 h) | 2026-259 | 38.3 |
| 2026-11-20 | 18363791 | slot 04 parent2 actual (2 A100 × 15.1 h) | 2026-259 | 30.2 |
| 2026-11-20 | 18382148 | slot 20 attention window 1024 vs recovery control (4 A100, -t 3:15, graceful stop after the epoch-16 eval) | 2026-259 | ≤ 13 |
| 2026-11-20 | 18387641 | slot 23 lattice vs scalar PTQ screen on C40 (19 points, 1 A100, ≤ 2 h) | 2026-259 | ≤ 2 |
| 2026-11-20 | 18387720 | slot 23 D4-lattice QAT arm vs l2x20 (20 ep, 2 A100, ≤ 14 h; watched, early gate ref + 0.05 nats) | 2026-259 | ≤ 28 (~20 expected) |
| 2026-11-20 | 18378916, 18378918 | slot 04 sgn1 / sgn2 actuals (2 A100 × 9.8 / 10.0 h) | 2026-259 | 39.6 |
| 2026-11-20 | 18363792 | slot 04 p2l2x20 actual (2 A100 × 9.7 h) | 2026-259 | 19.5 |
| 2026-11-20 | 18387736, 18387738 | slot 04 p2l15x / p2l26x: parent2 λ bracket (20 ep, 2 A100 each) | 2026-259 | ~39 (est.) |
| 2026-11-21 | 18387736, 18387738 | slot 04 p2l15x / p2l26x actuals (2 A100 × 9.8 h) | 2026-259 | 39.3 |
| 2026-11-20/21 | 18387759–768 | slot 04 engine-loader test: 4 builds + enc/dec L1 runs for shipped, l3x20, p2l2x20 (CPU) | 2026-259 | ~0.4 |
| 2026-11-22 | 18406953 | slot 25 top-block loop screen, 4 epochs vs recovery control (4 A100, ≤ 1:45; kill ΔCE(e4) > −0.0005) | 2026-259 | ≤ 7 (~3.5 expected) |
| 2026-11-22 | 18422961, 18422962, 18422963 | slot 28 size-frontier sweep: MLP prune to 768 / 512, widen to 1536, each to the control's epoch-16 eval (4 A100 each, ≤ 3:30) | 2026-259 | ≤ 42 (~28 expected); **actual 17.6** (p768 1:00, p512 0:54 stopped by e4 gates; w1536 2:31) |
| 2026-11-23 | 18426529 | slot 28 p512 resumed from e5 to the e16 evaluation (pre-registered floor test, rule +0.0615) | 2026-259 | ≈ 6; **actual 6.8** |
| 2026-11-23 | 18437220 | slot 33 throughput test: 7 rung widths alone + 2×4 concurrent, 96 steps each, C40 package (1 A100, ≤ 1 h) | 2026-259 | ≤ 1 |
| 2026-11-23 | 18437234–36 | slot 33 late-binding ladder slots (1 A100, ≤ 6 h each; bound after the throughput test) | 2026-259 | ≤ 18 |
| 2026-11-23 | 18437229, 18437246–48 | slot 33 rung package slicing + loader check (CPU, 4–8 cores, ≤ 15 min each) | 2026-259 | < 0.2 |
| 2026-11-23 | 18437235 | slot 33 slot g2: started with a stale binding (5 k10 trunks waiting for the LR sweep), cancelled after 3 min and resubmitted | 2026-259 | 0.05 |
| 2026-11-23 | 18437342–44 + g2 resubmit | slot 33 late-binding ladder slots g4–g6, g2 (1 A100, ≤ 6 h each) | 2026-259 | ≤ 24 |
| 2026-11-23 | 18437236 | slot 33 slot g3: started with a stale binding (idle wait for the LR sweep), cancelled after 4 min and resubmitted | 2026-259 | 0.07 |
| 2026-11-23 | s33-sw + g3 resubmit | slot 33: LR sweep completion job (1 A100, ≤ 1:40) and g3 (1 A100, ≤ 6 h) | 2026-259 | ≤ 7.7 |
| 2026-11-23 | 18437220 | (actual) slot 33 throughput test: 0:39 × 1 A100 | 2026-259 | 0.65 |
| 2026-11-23 | 18437234 | (actual) slot 33 g1: LR sweep, 3 of 8 arms done, 5 died of CUDA OOM (4 arms/GPU); 0:29 × 1 A100 | 2026-259 | 0.49 |
| 2026-11-23 | 18437345 | slot 33 g2: started before the LR sweep finished (would idle in pickwait), cancelled after ~2 min, resubmitted with --begin 16:15Z | 2026-259 | 0.04 |
| 2026-11-23 | 18437743, 18437357, 18437343 | slot 33 g2/g3/g5 started before the k10 LR sweep finished (idle in pickwait); cancelled after 1–15 min (g5 ran one k40 sweep arm) and resubmitted with --begin 16:15Z | 2026-259 | ~0.3 |
| 2026-11-23 | 18437760 | slot 33 g5: hung 40 min on an empty cooldown set (runner bug: bare `wait` on the watchdog), cancelled 17:51Z; ≈ 1.0 h × 1 A100 | 2026-259 | 1.0 |
| 2026-11-23 | g7 | slot 33 replacement ladder slot (1 A100, ≤ 6 h) | 2026-259 | ≤ 6 |
| 2026-11-23 | 18438489 | slot 33 diagnostic d1: k40 fine-tune/tie arms at lr 5e-4 (1 A100, ≤ 2:15) | 2026-259 | ≤ 2.3 |
| 2026-11-23 | g8, g9 | slot 33 ladder slots after g4/g6 end (1 A100, ≤ 6 h each, begin 20:45Z); usage so far ≈ 20 GPU-h | 2026-259 | ≤ 12 |
| 2026-11-23 | g10 | slot 33: k20 critical path (resume control trunk, cooldown, both fine-tune arm sets; 1 A100, ≤ 6 h) | 2026-259 | ≤ 6 |
| 2026-11-23 | g11, g12 | slot 33: k10 fine-tune arms in parallel (1 A100, ≤ 4 h each); usage at 21:50Z ≈ 37 GPU-h | 2026-259 | ≤ 8 |
| 2026-11-21/23 | 18403024 | (actual) L3 full compress of p2l2x20 (4 cores × 55.2 h on CPU ≈ 221 core-h) | 2026-259 | ≈ 13.8 |
| 2026-11-23 | 18403025 | L3 full decompress of p2l2x20 (4 cores, ~60 h, running) | 2026-259 | ~15 (est.) |
| 2026-11-24 | g13 | slot 33: k10 lr-5e-4 diagnostic arms (1 A100, ≤ 3:30); usage at 00:00Z ≈ 45 GPU-h | 2026-259 | ≤ 3.5 |
| 2026-11-24 | g14 | slot 33: finish the k10 lr-5e-4 tie arm if job 18438776 stops it (1 A100, ≤ 0:50, after 18438776); usage at 02:00Z 53.4 GPU-h | 2026-259 | ≤ 0.8 |
| 2026-11-24 | all slot 33 jobs (18437220 … 18440877) | (actual) slot 33 scaling ladder total, from sacct | 2026-259 | ≈ 55 |
| 2026-11-24 | 18441332–90, 18442090, 18442113–16, 18442704–05 | (actual) slot 34 tokenizer gate, CPU proxy (8 cores per job; 59.3 core-h, of which 26.4 pre-registered gate, 32.9 post hoc incl. 16 core-h lost to a slow-node time-out) | 2026-259 | ≈ 3.7 |
| 2026-11-24 | 18454054 | (actual) slot 38 eval0 ablation map: parent2 + p2l2x20 strict + 3 rung parents, 386 evaluations on the k40 package (4 A100 × 40.5 min) | 2026-259 | 2.7 |
| 2026-11-24 | 18454090 | (actual) slot 38 diagnostic ladder P3 + L15 in prune mode (6 rung arms, 4 A100 × 46 min) | 2026-259 | 3.1 |
| 2026-11-24 | 18457740 | (actual) slot 38 full-scale P3 prune arm to e4, matched to the recovery run (4 A100 × 40.6 min) | 2026-259 | 2.7 |
| 2026-11-24 | 18454574 | (actual) slot 40: stride-4 strict gate of p2l2x20 milestones e16–e20, averages, majority state (2 A100, 55.5 min) | 2026-259 | 1.85 |
| 2026-11-24 | 18454609 | slot 40: arm (b) slot, started unbound and exited (9 s) | 2026-259 | ≈ 0 |
| 2026-11-24 | 18456158 | (actual) slot 40: frz1 + ctl1 (1 epoch each at floor lr) + strict evals (2 A100, 1:45:28) | 2026-259 | 3.52 |
| 2026-11-24 | 18454312 | (actual) slot 40: f16s2, upstream 07_fp32 stage on p2l2x20, 2 of 16 epochs + 2 strict evals (4 A100, 2:19:45) | 2026-259 | 9.32 |
| 2026-11-24 | 18458932/33, 18460095/96 | (actual) slot 40: NP2 exports frz1, ctl1, f16s2 e1/e2 (CPU, 2 cores, ~10 min each) | 2026-259 | ≈ 0.05 |
| 2026-11-24 | 18454881, 18454882, 18456313 | slot 45: wide-dump build (4 cores × 0.15 h) and two L1 runs of p2l2x20 with the wide per-bit dump (2 cores × ≈ 12 h to 75.2 MB, running; 2 cores × 2.3 h to 25.05 MB) | 2026-259 | ≈ 1.8 |
| 2026-11-24 | 18454912, 18455246, 18455903, 18460041, 18460057 (queued), srun | slot 45 analyses: loss map, hindsight mixers (16 cores × 0.5 h cancelled, 16 × 0.9 h, 8 × 1.0 h, 8 × ≈ 2.5 h queued), reports (≈ 50 core-h) | 2026-259 | ≈ 3.1 |
| 2026-11-24 | 18454956, 18455005, 18455214, 18455332 | slot 45 M3a/M3c: qeval45 smoke (failed at load, then ok), 120 + 66 quantisation variants on s33-k40 (1 A100 each: 0.02 + 0.05 + 0.94 + 0.43 h) | 2026-259 | 1.44 |
| 2026-11-24 | 18454933 | (actual) slot 44 smoke: all arms 40 steps on k40 (1 A100, 0:11) | 2026-259 | 0.18 |
| 2026-11-24 | 18455215 | (actual) slot 44 smoke2: selective attention dense vs flex (1 A100, 0:09) | 2026-259 | 0.14 |
| 2026-11-24 | 18455368 | (actual) slot 44 smoke3: flex padded check; cancelled by slot 44 after the check (1 A100, 0:09) | 2026-259 | 0.15 |
| 2026-11-24 | 18454937 | (actual) slot 44 main, exited at once (multi33 "no arms" pipefail bug) (4 A100, 0:01) | 2026-259 | 0.04 |
| 2026-11-24 | 18457305 | (actual) slot 44 ladder: 7 arms × 3 rungs (4 A100, 3:49; k10 sel alone 3.8 h) | 2026-259 | 15.25 |
| 2026-11-24 | 18459453 | (actual) slot 40: frz1s1 + ctl1s1 (seed-1 replicate) + frz2, each 1 epoch + strict eval (2 A100, 2:32:17) | 2026-259 | 5.07 |
| 2026-11-24 | 18459648 | (actual) slot 40: stk1 = 07_fp32 stage epoch 1 from frz1 + strict eval (4 A100, 1:15:12) | 2026-259 | 5.01 |
| 2026-11-24 | 18462086–89 | (actual) slot 40: NP2 exports frz1s1, ctl1s1, frz2, stk1 (CPU) | 2026-259 | ≈ 0.05 |
| 2026-11-24 | 18462318/19 | slot 40: L1 build + 10 % dump run of the stk1 container (CPU, 2 cores, ~8 h) | 2026-259 | ≈ 1 |
| 2026-11-24 | 18462119 | slot 40: iterative freezing frzI vs frz3 (2 A100, ≤ 3 h) | 2026-259 | ≤ 3.4 (est.) |
| 2026-11-24/25 | 18462119 | (actual) slot 40: iterative freezing frzI + control frz3, 1 epoch each + strict evals (2 A100, 1:45:03) | 2026-259 | 3.50 |
| 2026-11-24/25 | 18462318/19 | (actual) slot 40: L1 build (8 min) + 10 % dump run of stk1 (2 cores, 4:37 h ≈ 9.2 core-h) | 2026-259 | ≈ 0.6 |
| 2026-11-25 | — | slot 40 total GPU: 1.85 + 3.52 + 9.32 + 5.07 + 5.01 + 3.50 | 2026-259 | **28.3** |
| 2026-11-25 | 18466353/54/55 | (queued) lead: release build + L3 full compress + decompress of stk1 (4 cores × ≈ 55 h × 2 on CPU ≈ 440 core-h) | 2026-259 | ≈ 28 (est.) |
| 2026-11-24 | 18461198–201 | (actual) slot 46: mixed-precision 5-epoch QAT arms m46ctl / m46a / m46b / m46c (2 A100 × 2:54–2:56 h each) | 2026-259 | 23.4 |
| 2026-11-24/25 | 18461967 | (actual) slot 46: arm m46wd0, Muon wd 0 in QAT (2 A100 × 2:55 h) | 2026-259 | 5.8 |
| 2026-11-24/25 | 18461089–93, 18461138/39, 18466337–49 | slot 46: NP2 writer tests + 13 NP2 exports (CPU, 2 cores × ≈ 10 min) | 2026-259 | ≈ 0.3 |
| 2026-11-24/25 | 18461171/178/179/193/194/195/196 + trained-container runs | slot 46 helper: engine unit tests, builds, prefix enc/dec (CPU, ≈ 6 core-h so far) | 2026-259 | ≈ 0.5 |
| 2026-11-25 | — | slot 46 total GPU | 2026-259 | **29.3** |
| 2026-11-25 | 18466409–18468297 (CPU) | slot 48: transform audit, DQ/ECSQ sweeps and weight files, bits-back prep (≈ 30 small jobs) | 2026-259 | ≈ 0.3 (4.8 core-h) |
| 2026-11-25 | 18466531, 18466560 | slot 48: gradient smoke tests on s33-k40 (1 A100; first one OOM) | 2026-259 | 0.28 |
| 2026-11-25 | 18466604, 18466685, 18466774 | slot 48: PTQ evals DQ vs ECSQ on s33-k40 stride 2 (1 A100; first one cancelled, bug) | 2026-259 | 0.34 |
| 2026-11-25 | 18466661 | slot 48: full-package exact gradient of p2l2x20 (2 A100, 1:56:34) | 2026-259 | 3.89 |
| 2026-11-25 | 18468298 | slot 48: bits-back flip test, full package stride 4 (2 A100, 28:52) | 2026-259 | 0.96 |
| 2026-11-25 | — | slot 48 total GPU | 2026-259 | **5.47** |
| 2026-11-25 | 18469038/39, 18469134/35, 18469287/88, 18469626 | slot 48: dq8 ladder QAT smoke tests (k20 rung; 4 failed at scale init, 1 A100 each) | 2026-259 | 0.78 |
| 2026-11-25 | 18469770–74 | slot 48: dq8 ladder QAT arms (dq8 ×2, ecsq ×2, c1; k20, 3 epochs, 1 A100 each) | 2026-259 | 1.47 |
| 2026-11-25 | — | slot 48 total GPU incl. the QAT ladder | 2026-259 | **7.72** |
| 2026-11-25 | 18466820/28/86 | (actual) slot 47: GPU smokes of the FW-head fine-tune (1 A100, 2/2/4 steps) | 2026-259 | 0.26 |
| 2026-11-25 | 18467071, 18467072 | (actual) slot 47: fwA (CE) / fwB (CE + mix through the FW head), 8 passes over a 24 M-row slice from p2l2x20 (1 A100 each) | 2026-259 | 0.56 + 0.80 |
| 2026-11-25 | 18467832, 18468415 | (actual) slot 47, post hoc controls: fwC (head stop-gradiented), fwA2x (CE at 2× lr) (1 A100 each) | 2026-259 | 0.55 + 0.55 |
| 2026-11-25 | 18466446 … 18469094 | (actual) slot 47 CPU: build, replay screens, verification L1, L1 10 % base/dg1e-6 (4 cores, 6.0 h), exports, L1 of fwA/fwB (2 cores, ≈ 4.9 h each), fwC/fwA2x L1 stopped early; ≈ 60 core-h | 2026-259 | ≈ 3.8 |
| 2026-11-25 | — | slot 47 total GPU: 0.26 + 0.56 + 0.80 + 0.55 + 0.55 | 2026-259 | **2.72** |
| 2026-11-24/25 | 18454655, 18454879, 18456093 | (actual) slot 43: dump build + SEMCACHE dump runs (2 cores; 0.9 h cancelled, 13.2 h to 19.8 %) | 2026-259 | ≈ 1.8 (28.8 core-h) |
| 2026-11-24/25 | 18456217, 18459579, 18460010, 18462918, 18462919 | (actual) slot 43: microbenchmark, early checks, round 1 to 9.9 % (32 cores × 1.1 h), exact run cancelled after the float-p1 fix (32 × 0.8 h) | 2026-259 | ≈ 4.1 (65.2 core-h) |
| 2026-11-25 | 18469231–33, 18472348, 18472382 | (actual) slot 43: final replay round to 19.8 % (14 + 6 cores), exact kNN (8 cores × 3.5 h), exact replay, IVF recall (stopped) | 2026-259 | ≈ 4.6 (74.1 core-h) |
| 2026-11-24/25 | 18454613 … 18454940, 18474159 … 18474163 | (actual) slot 42: 21 compressor builds (4 cores × ≈ 9 min each) | 2026-259 | ≈ 0.75 (12 core-h) |
| 2026-11-24/25 | 18454941, 18454942 | (actual) slot 42: four L1 arms to 29.9 % (8 cores × 20.7 h) + EG2 check to 18 MB (8 × 1.6 h) | 2026-259 | ≈ 11.2 (178.5 core-h) |
| 2026-11-25/26 | 18474224 | (actual) slot 42: half-size layer-12 arms b5h, b5wh to 29.9 % (4 cores × 18.5 h; extra +100 core-h granted by the lead) | 2026-259 | ≈ 4.6 (73.9 core-h) |
| 2026-11-26 | 18483829, 18483830, 18484178 | (actual) slot 42: 25 MB prefix round trip of 42-l1-b5h (encode, decode, decode rerun; 2 cores × ≈ 2 h each) | 2026-259 | ≈ 0.8 (12.5 core-h) |
| 2026-11-25 | 18466519 | (actual) slot 46: 20-epoch arm m46d3x20, p2l2x20 + ±3 MLP-down (2 A100 × 10:10 h) | 2026-259 | 20.3 |
| 2026-11-25 | 18466463–90 | (actual) slot 46 helper: engine runs on trained containers (CPU, ≈ 13.2 core-h) | 2026-259 | ≈ 0.8 |
| 2026-11-25 | 18477468/69/70 | slot 46: export + L1 build + 10 % L1 dump run of m46d3x20 (CPU, ≈ 20 core-h est.) | 2026-259 | ≈ 1.3 (est.) |
| 2026-11-25 | — | slot 46 total GPU: 29.3 + 20.3 | 2026-259 | **49.6** |
| 2026-11-25 | 18472494, 18472616, 18472640 | (actual) slot 49: GLN build (4 cores, 10 min), aborted L1 (10 cores, 1 min), L1 10 % ctl/F4/F6/A4/A6 (10 cores, 6:08) | 2026-259 | ≈ 3.9 (62.2 core-h) |
| 2026-11-25 | 18472579, 18472625, 18472656, 18472657 | (actual) slot 49: sparse-wide MLP kernel timing bench49 (2 cores, ≤ 1.5 min each) | 2026-259 | ≈ 0.01 (0.14 core-h) |
| 2026-11-25 | — | slot 49 total: CPU only, no GPU | 2026-259 | **≈ 3.9 (62.3 core-h)** |
| 2026-11-26 | 18483831/32 | lead: L3 full compress + decompress of the combined candidate stk1 + #5 + #2-half (builds/50-rel-stk1-b5h) | 2026-259 | ≈ 28 (est.) |
| 2026-11-25 | 18477211–15, 18477288/89 | (actual) slot 50: 7 release/L1 builds with the stk1 container and slot 42 switches (4 cores, ≈ 7 min each) | 2026-259 | ≈ 0.2 (3.6 core-h) |
| 2026-11-25 | 18477216, 18477290, 18477457 | (actual) slot 50: interaction L1 runs to 10 % (stk1 + b5wh/b5h, 4 cores 5:37 h; stk1 + #5, 4 cores 5:01 h), freeze spec (19 s) | 2026-259 | ≈ 2.7 (42.6 core-h) |
| 2026-11-25 | — | slot 50 total: CPU 45.7 core-h, no GPU (stkC not trained: m46d3x20 failed its gate) | 2026-259 | **≈ 2.9** |
| 2026-11-30/12-01 | 18537734 | (actual) slot 42: same-node time ratio, 4 concurrent L1 runs (stk1-b5 ×2, stk1-b5h ×2), 8 cores × 15.5 h (timed out at 18.9 %) | 2026-259 | ≈ 7.8 (124 core-h) |
| 2026-12-04 | — | **Accounts 259 and 167 closed (~Dec 1). From Dec 4 all work runs on berzelius-2026-371, owner's cap ≈ 100 GPU-h/month (CPU at 1/16 GPU-h per core-h).** Slot 80 (18537900/01, ≤ 56 GPU-h) and slot 81 (18538026, ≤ 4 h) moved to 371 while pending | 2026-371 | — |
| 2026-12-11 | — | **Budget check (sacct, our job names, since 2026-11-10):** 2026-371 GPU 51.9 GPU-h + CPU 381.9 core-h (≈ 23.9) = **≈ 75.8 of ≈ 100**. By start day: Dec 4 46.4, Dec 5 13.6, Dec 7 5.7, Dec 8 10.0. Dec 4 block leaves the 30-day window ≈ Jan 3 | 2026-371 | — |
