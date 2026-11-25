# Slot 68 (fresh explorer): is the transformer's training still compute-limited? (curriculum / data order / epochs)

Claimed 2026-11-25.

## Approach
The transformer is trained offline for a very long time (hundreds of epochs) on enwik9 itself and then
quantisation-aware retrained. Offline compute is free in S. If the in-sample loss of the shipped (int4) model is
still falling measurably with more training, then anything that buys "effective training" at zero shipped bytes and
zero CPU time is worth S: a better data order / curriculum (loss-prioritised sampling of windows, window-length
schedule), a better LR tail or weight averaging, or simply more epochs. Ceiling arithmetic: if the last doubling of
training bought d bits/token at the shipped model and a share r survives QAT, an effective x2 is worth
d * r * 47 MB (0.01 bits/token = 0.47 MB). d = 0.01, r = 0.7 => 0.33 MB.

## What I deliberately do not assume
* That the parent is trained to convergence, or that its epoch count is S-optimal for the capacity it has.
* That uniform repetition of the stream is the right data order when train and test sets are identical.
* That the training-time view of a token (crop position, preceding context) matches what the coder gives it.

## Falsifying experiment (first, ~0 GPU-h)
Read the existing training logs of the shipped/QAT parent and its FP parent: in-sample loss (strict eval where
available) as a function of epochs; fit the slope per doubling over the last octave; get r from existing
better-parent -> QAT pairs. Kill if d * r * 47 MB < 0.3 MB. Second check: train CE vs strict coder-protocol CE on the
same rows (mismatch gap).

## Untried families (my list, ceiling / falsifier)
* F2 judge-machine time calibration ("only ~5 h unused"): 4-5 extra real hours ~0.3-0.4 MB; read leader's reported
  time/machine vs ours.
* F3 supply side of the 49.2 h: leave-one-component-out L1 runs with timing, KB/h per component; needs ~10 h at
  <=10 KB/h to reach 0.3 MB.
* F4 train/inference context mismatch: gap between train CE and strict CE on same rows x 47 MB/0.01.
* F5 two views: CPU models on raw text, transformer on transformed stream, mixed per byte; ceiling unclear.
* F6 second zero-byte online neural model bought with freed hours; <=40 KB/h, ~0.4 MB at 10 h at best.
* F7 weight averaging / LR tail in the memorisation regime: ~0.1-0.2 MB.

## 2026-11-25T17:58Z — after reading the claims and the log: the load-bearing number is r_train
Slot 67 killed "is the ~700-epoch regime converged?" by reading, on one number: a better bf16 parent survives QAT at
≈ 20 % (slot 04: parent2 vs recovery parent, Δbf16 −0.0027 → Δint4 −0.00053 at matched bytes, i.e. one pair whose
int4 difference is the size of run-to-run noise, 0.0005; 95 % range ≈ 0–55 %). That 20 % also prices every
"spend more offline compute" idea (longer bf16, curriculum, data order) at ≈ 0. Slot 66 measures QAT retention of a
*capacity* change (width); this slot measures retention of a *training-length* change at fixed width, which is the
quantity the training-regime family lives or dies on.

**Doubted number:** r_train ≈ 0.2. **What changes if it is wrong:** at r_train ≈ 1, bf16 training is still worth
s_FP × 47 MB per doubling of epochs (s_FP = full-scale bf16 slope per doubling; upstream b1→b2 and our parent2 put it at
≈ 0.01–0.03), i.e. 0.5–1.4 MB per doubling and ~1–2.5 KB of S per GPU-h for plain extra epochs, and a curriculum /
data-order screen on the ladder becomes worth running. At r_train ≈ 0.2 the whole family is dead for good.

**First measurement (≤ 3.5 GPU-h):** slot 33's cooled from-scratch ctl parents (c16/c32/c64/c128: same trunk, cooled
at 16/32/64/128 epochs) on k40 and k20, each QAT'd with slot 66's exact ladder recipe (c1, 12 epochs, λ per stored bit
as p2l2x20); r_train = ΔCE_int4 / ΔCE_bf16 between adjacent E, plus a bytes-aware S-proxy version. Kill line in
board/log.md before submission.

**The other numbers on my list I would question (not claimed):** F2 "≈ 5 h unused" (time × Geekbench T differs by
machine and ISA; the leader's 49.2 h is on Zen 3 with an AVX2 build; worth something only with a buyer of hours);
F3 "every component buys its hours" (supply side; the landscape's component list suggests all pay ≥ 70 KB/h, so
≤ 0.3 MB unless ~8 h pay ≈ 0).

## 2026-11-25T21:50Z — result: WEAK, family closed below the bar
r_train (c64→c128) 0.74 (k40) / 0.69 (k20), falling ≈ 0.06–0.11 per doubling of epochs; extrapolated to E ≈ 1024: 0.31–0.53
(r_S 0.09–0.52). The QAT gap grows +0.008–0.011 per doubling of epochs and extrapolates to the full model's 0.069. One more
full-scale bf16 doubling ≈ 0.05–0.47 MB for ≈ 500 A100-h. No GPU request. Notes: docs/notes/68-train-frontier.md.
