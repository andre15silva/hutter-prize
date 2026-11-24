# Slot 33 — a calibrated scaling ladder for from-scratch transformer redesigns (main line)

Claimed 2026-11-23 14:20 UTC. Branch `exp/33-scaling-ladder` (worktree `$HP_WORK/wt/33`), code `harness/slot33/`,
runs `$HP_WORK/runs/33-ladder/`, rung packages `$HP_WORK/pkg/s33-k{10,20,40}`. GPU cap 60 GPU-h (user exception,
account 2026-259), CPU cap 400 core-h.

## Claim
Build a cheap predictor of the full-scale effect of a transformer design change, check it against full-scale results
we already own, and only then use it as the screen for expensive from-scratch redesigns (first: tokenizer/vocabulary).
A failed calibration is a result too and will be reported as one.

## Method (as built)
* **Rungs = the real trainer at reduced width on document samples of the real package.** Every k-th document of the
  full training package (k = 10, 20, 40), with its real dump rows (inputs, predecessors, match channel, flags) and its
  real full-stream PPMd priors (`slice33.py`; checked bit-identical against the source loader on 98 documents per
  rung). Documents, not a contiguous slice: the stream is in readalike order and starts with a 15.3 M-token preamble,
  and the transformer never attends across documents, so a document sample is the unbiased "less data from the same
  distribution".
* **Model:** upstream's rx7q.py with the leader's block unchanged (16 layers, KDA×3 + windowed attention, AttnRes,
  value embeddings, prior embedding and logit mixing, predecessors, match channel); only the width shrinks
  (d = 3·head, d_mlp = 16d/3). Parameters/token kept near the full model's 0.0191: k10 g60 (966 k params / 49.6 M
  scored tokens = 0.0195), k20 g42 (494 k), k40 g30 (267 k). Optimizer batch 2^17 positions (one micro-batch; the
  loader's minimum).
* **Modes.** The full-scale results we own are mostly fine-tunes or prunes of the trained parent, so each target is
  replicated at every rung *in its own mode*: a converged rung parent, then the same operation and the same plan
  (recovery plan: 60-epoch b1 plan, evals at 4/16) against a matched control; the tie in slot 08's damaged-restart
  mode (aligned average of partners, 28-epoch b1 plan). From-scratch arms of the same designs are run as well, so the
  ladder's from-scratch predictions can be compared with its mode-matched ones at each rung.
* Pre-registration of the pass criterion follows below **before** any calibration arm is run.

## What it deliberately does not assume
* That an early-epoch gap ranks or sizes a converged one (slots 25/28/32 say it does not).
* That a rung's optimum learning rate equals the full model's (a sweep is run at two rungs).
* That fine-tune and from-scratch gaps are the same quantity.

## Pre-registration (2026-11-23T14:45Z, before any ladder output exists)
**Calibration targets** (full package, bf16 in-sample bits/token, arm − matched control; values from
board/log.md, docs/notes/08, 20, 28). Each is replicated at every rung in its own mode:

| id | full-scale change | mode | primary point | secondary |
|---|---|---|---|---|
| C1 | w1536: MLP widened ×1.5, function-preserving | recovery plan from the trained parent | e16 **−0.0205** | e4 −0.0054 |
| C2 | p768: Fisher prune to 0.75 of the MLP | same | e4 **+0.0386** | — |
| C3 | p512: Fisher prune to 0.5 | same | e16 **+0.0712** | e4 +0.0820 |
| C4 | window 2048 → 1024 | same | e16 **+0.0080** | e4 +0.0069 |
| C5 | T2 tie (layers l ↔ l+8), aligned-average start, t2 − u2 | 28-epoch b1 plan from the averaged start | e28 **+0.0827** | e8 +0.0697 |

Not targets: slot 10 share-cycle (no full-scale run exists), slot 08 hashed n-gram memory and slot 25 loop (insertion
arms with ≈ 0 results; not rebuilt at rung width for cost). Rung epochs = full-scale epochs (data passes).

**Predictor (primary, the only one judged).** At each rung k ∈ {k40, k20, k10}, G_k = arm − control at the target
epoch (bits/token of the rung's in-sample eval; control = the rung's own matched control, same parent, same plan,
same seed). Fit G = a + b·x by least squares over the three rungs, x = ln(N_ctl,k / 9,285,596) (N = control parameter
count: k40 267,456, k20 493,864, k10 966,076). **Prediction = a** (the fit at x = 0). Band = ± 2 × the fit's standard
error of a, with the per-rung noise taken as the larger of the fit residual and |ctl2 − ctl| at that rung.
Reported but not judged: the top rung's G_k10 unchanged; G scaled by CE_full/CE_k10 (relative gap); a power law in N
when the three G_k share a sign.

**Pass criterion.** PASS if (1) the predicted sign equals the actual sign for all five primary points, and (2) the
prediction is within a factor of 2 of the actual value (ratio in [0.5, 2]) for at least four of the five.
PARTIAL (a ranking tool, not a magnitude tool) if (1) holds and three of five are within a factor of 2.
FAIL otherwise. A FAIL is reported with the diagnosis: which of rung size, epochs, LR transfer or mode explains it.

**Fixed before outputs:** rungs/geometries/packages above; LR per rung by the rule in `plan33.py` (lowest e16 eval of
a 16-epoch cosine sweep over {5e-4, 1e-3, 2e-3, 4e-3} at k40 and k10; k20 = geometric mean); rung parent = the
control trunk (constant LR after 2 % warm-up, 128 epochs) cooled from e128 over 32 epochs (cosine to 0.025); recovery
arms = 60-epoch b1 plan (re-warm 0.1 → 1 over 2 %, cosine to 0.025) stopped after the e16 eval; tie arms = 28-epoch
b1 plan; inits = slot 05's widen (random rows, zero down columns, seed 5) and Fisher prune (128 micro-batches of 2^15
positions), slot 08's T2 aligned average (tied set by name = the full model's). Operational settings (trunk length,
which from-scratch designs, concurrency) may still change for cost; any change is logged before a calibration output
is read. The from-scratch arms (designs ctl, ctl2, w15, p05, t2, win1024 as WSD trunks with cooldowns at 16/32/64/128)
give the ladder's from-scratch predictions; there is no full-scale from-scratch truth to judge them against.

**Kill lines (protocol §7; gate33.py + the watcher sidecar on every arm).** From scratch: train loss ≥ 5.0 nats at
the end of epoch 2, or a rise of > 0.30 nats above the running minimum after epoch 4 → STOP. Function-preserving
fine-tunes (widen, window, ctl2; WATCH_REF = rung control): > control + 0.15 nats after step 64 → STOP. Damaged starts
(prune, tie; own gates): after epoch 2, > control + 1.0 nats or > 0.30 nats above the running minimum → STOP.

## Outcome (2026-11-24T02:50Z)
* **Pre-registered verdict: PASS.** Signs 5/5; within ×2 on 4/5. C1 w1536 −0.0142 vs −0.0205; C2 p768 +0.0357 vs
  +0.0386; C3 p512 +0.0456 vs +0.0712; C4 window +0.0176 vs +0.0080 (×2.2, the miss); C5 tie +0.0912 vs +0.0827.
  Bands ±0.007…±0.029; the secondary e4/e8 points fit poorly (1 of 4 within ×2, 1 sign wrong).
* **Diagnostic (not pre-registered) at the full model's lr 5e-4:** 5/5 primary within ×2 (1.06 / 0.71 / 0.79 / 1.28 /
  1.10) and 4/4 secondary, with noise ≈ 1e-4. This is the recommended setting.
* The top rung alone under-predicts by 1.5–4×, so ln-N extrapolation is required. The window effect exists only at the
  largest rung. From-scratch gaps differ from fine-tune gaps of the same change by up to 2–3× (same sign). For
  from-scratch redesigns the ladder is therefore a sign/order-of-magnitude screen.
* Cost: ≈ 1 GPU-h per design in fine-tune mode; ≈ 10 GPU-h per design per seed from scratch. Used ≈ 55 GPU-h and
  < 1 CPU core-h. Write-up: docs/notes/33-scaling-ladder.md.
