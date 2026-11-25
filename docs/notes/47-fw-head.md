# Slot 47 — the coder's online fast-weight (FW) head: a better rule, and training the transformer through it

_2026-11-25. Branch `exp/47-fw-head` (worktree `$HP_WORK/wt/47`, from `exp/24-build` so every arm can run as an L1
prefix run), code `harness/fwhead/`, runs `$HP_WORK/runs/47-fw-head/`. Ideas 1 and 2 of
`docs/notes/41-litreview/nncompress.md` §(b). Pre-registrations: `board/log.md` 2026-11-25T01:05Z and T03:20Z._

## Answer

**Both ideas are dead, and both were killed at the coder after a proxy said they were alive.**

* **Idea 2 (better online rule): no gain at the coder.** The replay screen found a weak lazy global decay of ΔW
  (dg = 1e-6 per update) worth −0.0002 / −0.0005 / −0.0011 bits/token (A19 cold / B150 cold / B150 chained). That
  misses the pre-registered line on cold A19. The engine itself, over the L1 10 % prefix, says more: the decayed head is
  better alone (−0.0137) and in the static mixture (**−0.00126 bits/token**). **But the coder's output is +176 B
  worse** (8,333,248 vs 8,333,072 B; identical instruction count; extrapolated by FW-update count +2.3 KB).
  * κ floor / schedule arms are flat (±0.00004). Krause's RMS-scaled column decay equals a uniform decay.
* **Idea 1 (train the transformer through the head):**
  * **Step 1 passes by far.** The head keeps 99.9 % of its value with updates batched over 64 rows, 98 % at 1,024, 94 %
    at 4,096, and 50 % at 16,384. It is a slowly varying, page/topic-level correction, not a short-range recency model:
    85 % of its value sits at positions ≥ 1,024 of a document.
  * **The fine-tune through the head (≈ 2.7 GPU-h) gives nothing.** In-sample training sums say B − A = −0.0032 on
    the mixture, but that is a learning-rate effect: plain CE at 2× lr overtakes B by pass 7. At matched main CE, B's
    extra head value is ≈ 0.0001 bits/token, 10× under the kill line. At the coder (L1 over the slice) B is **+1,126 B
    worse** than A.
* **Lesson for the project:** the static 2-way mixture CE(a·p_main + (1−a)·p_fw), used by slot 07 and the
  literature review to value the head, does not predict what the coder gains. Here the proxy moved −0.00126 and the
  coder moved +0.00004. Only L1 runs settle FW-head questions.
* **The tooling is reusable:** fwrep reproduces the engine to 1e-7 bits/token, the FW47 build is output-neutral, and
  fwtorch puts the head inside training.
* Compute: ≈ 60 CPU core-h, 2.7 GPU-h (account 2026-259).

## 1. The head, and the tools

* **The head** (`compressor/src/tf1/opt/model_opt.cpp`, `fw_apply` / `fw_head` / `fw_update`, after ex-girlfriend 1.0):
  per read row, dx = Σ_b ΔW_b h_b over the top-32 relu² codes of MLPs 12–15 (d_mlp 1024), a second head on
  rms_norm(x + dx) (int8 activations, the int4 unembedding, soft cap 15, prior mixing), one NLMS step on ΔW after the
  byte (closed-form CE gradient through the cap, the float unembedding and the RMS norm; per-feature RMS
  preconditioning; κ_t = 1.5e-3 + 4.5e-3/(1 + t/8000)). ΔW starts at 0 and is never reset. Its p_fw is one more input
  of the layer-0 mixer (and of SEMCACHE's end stage); the step is only taken after rows whose transformer row was live.
* **FW47 switches** in the engine (env `FW47`, unset = the baseline arithmetic): κ schedule (`kf`, `k0`, `tau`), lazy
  global decay `dg` (ΔW kept as one scale × stored matrix; a renormalisation pass when the scale falls below 1e-4),
  column decay toward ΔW = 0 at read (`dcm` 1: rate dc·√v_j/msd_b per elapsed update, Krause's RMS-norm prior; `dcm` 2:
  dc per read), and dumps of the head's inputs / p_fw[y] / p_main[y] (`dump`, `lite`; need `-DL1_DUMP=1`).
  Build 18466446 = rev c16942d + the p2l2x20 container.
* **fwrep** (`harness/fwhead/fwrep.cpp`): the head replayed in C++ on row records (engine dumps, or slot 07's GPU
  captures converted by `cap2rec.py`), same switches, plus `--chunk B` (the updates of B rows applied together at the
  chunk end). Static-mixture proxy as slot 07: CE(a·p_main + (1−a)·p_fw), a fitted per slice.
* **Checks.**
  * Output-neutral: the slot-47 build with dumps on gives a per-byte L1 dump byte-identical to slot 24's p2l2x20
    control (18398061) over all 14,531,030 records of a 3 % run (job 18466545).
  * fwrep reproduces the engine: on the engine's own inputs for its first 10^6 FW updates, mean |Δ ln p_fw| 1.3e-4,
    CE 1.3999545 (replay) vs 1.3999544 (engine) bits/token.
  * fwrep reproduces slot 07's Python fwsim on the captures: A19 CE_fw 1.4329044 vs 1.4329067, mix 1.4217228 vs
    1.4217236.

## 2. Idea 2: the online rule (replay screen, CPU)

Captures of slot 07 (shipped model): A19 = 1.92 M scored rows from stream ≈ 19 MB, B150 = 1.91 M from ≈ 150 MB. Cold
= ΔW from 0, first 20 % not scored (the pre-registered proxy); B150c = B150 started from the same arm's A19 end
state, all rows scored. Δ = arm − base of the mixture CE, bits/token. Base value of the head (CE_main − mix):
0.00497 (A19), 0.00498 (B150), 0.00410 (B150c).

| arm | A19 | B150 | B150c |
|---|---:|---:|---:|
| (a) global decay dg 1e-7 | −0.00006 | −0.00011 | −0.00028 |
| dg 3e-7 | −0.00014 | −0.00029 | −0.00066 |
| **dg 1e-6** | **−0.00020** | **−0.00053** | **−0.00113** |
| dg 2e-6 | −0.00005 | −0.00050 | −0.00115 |
| dg 3e-6 | +0.00015 | −0.00033 | −0.00104 |
| dg 1e-5 / 1e-4 | +0.0011 / +0.0033 | +0.0007 / +0.0031 | −0.0002 / +0.0021 |
| (b) column decay, Krause RMS (dcm 1) dc 1e-7 / 3e-7 / 1e-6 / 3e-6 | −0.00006 / −0.00015 / −0.00021 / +0.00007 | −0.00011 / −0.00027 / −0.00051 / −0.00040 | −0.00028 / −0.00063 / −0.00110 / −0.00110 |
| column decay per read (dcm 2) dc 1e-4 / 3e-4 / 1e-3 | 0.00000 / +0.0007 / +0.0018 | −0.00046 / +0.00016 / +0.0013 | −0.00115 / −0.00066 / +0.0004 |
| (c) κ floor 0.75e-3 / 1e-3 / 2e-3 / 3e-3 (today 1.5e-3) | +0.00038 / +0.00017 / −0.00001 / +0.00014 | +0.00039 / +0.00019 / −0.00004 / +0.00010 | +0.00026 / +0.00010 / +0.00003 / +0.00022 |

* **Pre-registered verdict: killed on the replay line** (no arm ≤ −0.0003 on cold A19; best −0.00021).
* κ is at its optimum already (flat within ±0.00004 for 1–2e-3). The per-feature RMS scaling adds nothing over a
  uniform decay (dcm 1 ≈ dg at equal rate).
* The decay's gain grows with the head's history: A19 cold (≤ 2 M updates of history) −0.0002, B150 cold −0.0005,
  B150 chained −0.0011. The engine's head has 20–480 M updates of history, which a 2 M-row replay does not have.
  Hence the post hoc coder check below.
* Strong decay turns the head into a good model on its own (dg 1e-5: CE_fw −0.008…−0.017, below the main model's CE)
  but the mixture gets worse: a fast-forgetting head duplicates the main model's recency information.

### 2.1 At the coder (post hoc, L1 10 % prefix)

Build 47-fw (exp/47-fw-head@c16942d + p2l2x20 container), job 18466737, one core per arm in one job, stop 10 %
(49,605,930 B), same node. Control = arm `base` (FW47 lite dump only); its output equals slot 24's p2l2x20 control
18398061 exactly (8,333,072 B).

| | coder bytes, 10 % | Δ vs base | instructions | FW updates | engine CE main / fw / static mix (a) |
|---|---:|---:|---:|---:|---|
| base | 8,333,072 | — | 1.0000 | 36,581,963 | 1.319152 / 1.330616 / 1.312970 (0.65) |
| dg 1e-6 | 8,333,248 | **+176 B** | 1.0000 | 36,581,963 | 1.319152 / 1.316871 / 1.311707 (0.45) |

Per 10-MB window, Δ = 0 / −13 / −36 / +645 / −420 B (the first 13 MB have no transformer). Extrapolated by FW-update
count: +176 B × 487.3 M / 36.6 M = **+2.3 KB** (no CE→S slope is involved: the coder was measured directly).

* **The verdict holds at the coder: killed.** Engine-side the decay does what the replay said: the head alone
  −0.0137, the static mixture −0.00126 bits/token. Yet the coder gains nothing. The coder mixes p_fw bitwise with
  context-selected weights next to the main transformer row, SEMCACHE, fxcm and PPMd. A head that forgets turns into a
  second copy of the main model's recent-context information, which the mixer already has; the slowly drifting
  correction that a non-decayed head carries is what the coder uses.
* Not measured: κ arms and column-decay arms at the coder (both ≤ the dg arm in the replay).

## 3. Idea 1: training the transformer through the head

### 3.1 Step 1: does the head survive a chunked update? (CPU)

| chunk B (rows) | 16 | 64 | 256 | 1024 | 4096 | 16384 |
|---|---:|---:|---:|---:|---:|---:|
| value kept, A19 | 100.0 % | 99.9 % | 99.6 % | 98.4 % | 93.9 % | 49.5 % |
| value kept, B150 | 100.3 % | 99.9 % | 98.9 % | 98.0 % | 94.7 % | 52.4 % |

**Passes by far** (kill line: < 50 % at B = 64). The pre-registered prediction (0.9 / 0.7 / 0.4 at 16 / 64 / 256)
was wrong: the head is a slowly varying correction, not a short-range recency model. Where the value sits by position
in the document (`posdoc.py`, cold slices): rows 0–64 of a document gain ≈ 10 mbit each (the carry-over from the
previous page), but 85 % of the value lies at positions ≥ 1024, and the per-row value is flat to rising with position.
That answers open question 1 of the review: the head learns slowly drifting (topic / page-level) structure, not
within-document recency that KDA already covers.

### 3.2 Step 2: fine-tune through the head (GPU)

* **Set-up** (`harness/fwhead/rx7r_fw.py` around upstream's rx7r.py, `fwtrain.sbatch`; pre-registered T03:20Z):
  resume p2l2x20's epoch-20 QAT state (Muon/AdamW moments, size term as p2l2x20), then 8 in-order passes over
  documents 3847–9142 (24.0 M rows, stream ≈ 19–41 MB, inside the L1 10 % prefix), lr multiplier constant, 1 A100
  (world 1, A = 8 micro-batches of 131 k tokens per step, 23 steps per pass). The FW head runs on every micro-batch in
  stream order as `fwtorch.run_chain` (chunks of 512 rows, the engine's closed-form update, straight-through codes;
  state carried and detached between micro-batches, reset per pass). Training-time sums are logged for every arm
  (each micro-batch scored before its own step; fixed mixture 0.6 p_main + 0.4 p_fw).
* **Arms:** fwA = CE (lr ×0.1); fwB = CE + 1.0·CE(mix), gradient through the head and its recursion (lr ×0.1);
  post hoc controls fwC = the same mixture term with the head stop-gradiented (gradient only through p_main) and
  fwA2x = CE at lr ×0.2.

| pass 8 (bits/token) | main | fw | mix | head value |
|---|---:|---:|---:|---:|
| fwA (CE) | 1.411483 | 1.428898 | 1.407489 | 0.00399 |
| fwC (CE + mix, head detached) | 1.410347 | 1.426930 | 1.405731 | 0.00462 |
| fwB (CE + mix through the head) | 1.409214 | 1.425570 | 1.404317 | 0.00490 |
| fwA2x (CE, 2× lr) | 1.403752 | 1.420148 | 1.399353 | 0.00440 |

* B − A = −0.0032 on the mixture would pass kill line (2), but B's *main* CE is also 0.0023 better: the extra term
  is extra gradient on the shared features, i.e. a larger effective step on an in-sample slice that every arm is
  memorising (main CE falls 0.027 in 8 passes). The lr-matched control settles it: A2x reaches B's final mixture CE at
  pass 7 and ends 0.005 below it. At equal main CE (≈ 1.4092) B's head value is ≈ 0.0001 above A2x's.
* **Verdict: killed** (line 2: ≈ −0.0001 bits/token at matched main CE, against −0.001 needed). Also, the head's
  value shrinks as the model memorises the slice (A: 0.0071 → 0.0040 over 8 passes): in-sample training absorbs what
  the online learner would add, the review's in-sample caveat, now measured.
**At the coder** (NP2 export → slot-47 build → L1 10 %, base rule; jobs fwA 18467601-03, fwB 18467821-23;
p2l2x20 control 18398061). Containers: p2l2x20 3,483,102 B, fwA 3,580,627 B, fwB 3,621,678 B, fwA2x 3,651,155 B (lr ×4 over p2l2x20's final lr
flipped 11.2 % of the int4 codes of fwA in 184 steps; B's container is a further 41 KB larger than A's, i.e. +82 KB of S).

| bytes (coder) | before the slice, 13.0–19.0 MB | the slice, 19.0–41.5 MB |
|---|---:|---:|
| fwA − p2l2x20 | +3,305 | −18,834 |
| fwB − p2l2x20 | +4,069 | −17,708 |
| **fwB − fwA** | +764 | **+1,126** |

Inside the slice the in-sample fine-tune pays (−18.8 KB), mostly at the slice end (31–41.5 MB: −22 KB; 19–23 MB:
+2.5 KB), i.e. the final model has drifted toward its last steps. B is worse than A over the slice (+0.0004
bits/token); kill line (2) fails at the coder too. fwA2x's L1 was stopped at 18 MB (+2.8 KB vs fwA there) to stay inside
the CPU budget; fwC's L1 was cancelled after 12 min for the same reason.
* **What would revive it:** none of this tests a full-data QAT run with the FW term (20 epochs, ≈ 20 GPU-h). The
  in-sample evidence at matched main CE (≈ −0.0001) and the coder's indifference to a stronger head both say it would
  not pay. Not recommended.


## 4. Compute

Account berzelius-2026-259 throughout (its queue was short).

| what | jobs | resources |
|---|---|---:|
| slot-47 build (FW47 switches, L1 dump) | 18466446 | 0.6 core-h |
| capture → record conversion, replay screens (3 rounds) | 18466458, 18466482/523, 18466660, 18466706 | 5.5 core-h |
| verification / neutrality L1 run (3 %, dumps) | 18466545 | 1.8 core-h |
| L1 10 %: base + dg 1e-6 (4 cores) | 18466737 | 24.2 core-h |
| NP2 exports + L1 builds of the fine-tuned arms (4 each) | 18467601/02, 18467821/22, 18468422/23, 18469092/93 | 3.9 core-h |
| L1 10 % of fwA, fwB (2 cores each); fwC cancelled at 12 min, fwA2x stopped at 18 MB | 18467603, 18467823, 18468424, 18469094 | ≈ 23 core-h |
| interactive analysis (srun) | — | ≈ 0.8 core-h |
| **CPU total** | | **≈ 60 core-h** (cap 80) |
| GPU smokes (2/2/4 steps) | 18466820, 18466828, 18466886 | 0.26 GPU-h |
| fwA, fwB, fwC, fwA2x (1 A100 each, 8 passes) | 18467071, 18467072, 18467832, 18468415 | 0.56 + 0.80 + 0.55 + 0.55 GPU-h |
| **GPU total** | | **2.7 GPU-h** (cap 12) |

## 5. Next

* **Close this family.** The FW head is a slowly varying correction that the coder's mixer already uses well. Neither
  a different forgetting rule, nor κ, nor training the transformer for it moves coded bytes.
* **For anyone valuing a coder-side component with a replay:** check the proxy against one L1 run before trusting it.
  Here a −0.00126 bits/token static-mixture gain became +176 B at the coder. Slot 43's P-tf / P-fin calibration
  against real L1 deltas is the right pattern.
* Untested and cheap if someone wants it: decay inside a *longer* history (a 30 % L1 run), since the replay gain grew
  with history (cold A19 −0.0002 → chained B150 −0.0011). The 10 % run's windows show no trend (−13 / −36 / +645 /
  −420 B), so the prior is ≈ 0.
* The fine-tune protocol (in-sample slice, constant lr ×0.1 of the QAT peak, 8 passes) over-perturbs a converged int4
  model (11 % code flips, +97 KB container). Future ladder-style fine-tunes from p2l2x20 should use p2l2x20's final lr
  (×0.025) and include an lr-matched control from the start.

## 6. Commands

```bash
cd $HP_WORK/wt/47; source harness/env.sh
# engine build (FW47 switches + dumps) and L1 runs, one FW47 string per arm
sbatch -A $HP_ACCOUNT --export=ALL,REV=c16942d,NAME=47-fw,SRC=$PWD/compressor,CONTAINER=<np2>,DEFS="-DL1_HARNESS=1 -DL1_DUMP=1" $HP_WORK/wt/24-build/harness/slurm/ltbuild.sbatch
sbatch -A $HP_ACCOUNT -c 4 --export=ALL,TAG=47-fw-head/l1,BUILD=47-fw,ARMFILE=<label\tFW47>,STOP_PCT=10 harness/fwhead/l1run47.sbatch
python harness/fwhead/l1fw.py <control run dir> <arm run dir>         # coder bytes, FW CE from the lite dump
# replay screen on slot 07's captures (cap2rec.py first: harness/fwhead/conv.sbatch)
sbatch -A $HP_ACCOUNT --export=ALL,ARMS=<arms.json>,OUT=<dir> harness/fwhead/screen.sbatch
# idea 1: fine-tune arms (1 A100 each), then NP2 export -> L1 build -> L1 10 % run
sbatch -A $HP_ACCOUNT --export=ALL,ARMS="fwA:0",P=8,LRM=0.1 harness/fwhead/fwtrain.sbatch
bash harness/fwhead/score_arm.sh fwA
python harness/fwhead/fwpass.py 184 $HP_WORK/runs/47-fw-head/gpu/fw{A,B}/train
```
