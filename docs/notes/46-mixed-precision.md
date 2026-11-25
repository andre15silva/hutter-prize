# Slot 46 — mixed-precision QAT (and the lead's wd0 arm): 5-epoch screen

_2026-11-25. Branch `exp/46-mixed-precision` (worktree `$HP_WORK/wt/46` = exp/04-qgap + exp/04-loader), code
`harness/gpu/qgap/` (precision map, NP2 writer `export/np2w.py`, `rx7r_wd.py`) and `compressor/src/tf1/` (engine
loader + wide kernels). Arms `$HP_WORK/runs/04-qgap/full/arms/m46{ctl,a,b,c,wd0}`. Pre-registration: board/log.md
2026-11-24 (two entries, before the GPU jobs). Every number below is a full-package strict fp32 eval (n 487,298,491)
and a real NP2 container exported with np2w.py._

## Answer
* **±15 on the rounding-sensitive groups does not pay at s = 0.5.** Emb + head (A) −7.6 KB, + attention 3/7/11 (B) −1.1 KB
  vs the matched 5-epoch control (s = 0.765: −43 / −58 KB). The CE gains are real (−0.0022 / −0.0035 bits/token) but
  the ±15 rows cost +30 / +53 KB of container.
* **Retention is ≈ 10–13 %, not 28.5 %.** A keeps 13 % and B 9.6 % of slot 45's PTQ +1-bit gain. Slot 04's 12.5 % was right; slot
  45's upper ledger value (−0.5 MB) does not hold.
* **The opposite direction pays: ±3 on the five lowest-loss MLP-down groups.** C − B: +0.0043 bits/token for −123 KB of
  container. CE *losses* are scored at s = 0.765 (lead's rule, see below), which gives ΔS −46 KB (band −29…−60); C vs the
  control is −104 KB. A 20-epoch confirmation (m46d3x20, p2l2x20 + ±3 only) is pre-registered and queued.
* **wd0 (Muon weight decay 0 in QAT): −26 KB at s = 0.5, so it is killed (line −30 KB)**, −48 KB at 0.765. ΔCE −0.00135; the undecayed
  weights cost only +7.4 KB of container, and the byte gap grows slowly over the epochs (+2.9 → +7.4 KB).

## Results (vs m46ctl; ΔS = s·ΔCE·N/8 + 2·ΔC)
| arm | precision map / knob | strict bits/tok | ΔCE | NP2 B | ΔC B | ΔS s=0.5 | ΔS s=0.765 (band 0.71–0.83) | kill (−30 KB at s=0.5) |
|---|---|---:|---:|---:|---:|---:|---:|---|
| m46ctl | p2l2x20 recipe, 5 epochs, ±7 | 1.400632 | — | 4,306,517 | — | — | — | — |
| m46a | emb + head ±15 | 1.398434 | −0.002197 | 4,336,162 | +29,645 | −7.6 KB | −43.1 (−35.7 … −51.8) | **KILL** |
| m46b | A + attention 3/7/11 ±15 | 1.397112 | −0.003520 | 4,359,551 | +53,034 | −1.1 KB | −57.9 (−46.1 … −71.9) | **KILL** |
| m46c | B + MLP-down 4/6/7/11/14 ±3 | 1.401404 | +0.000773 | 4,236,703 | −69,814 | (loss: 0.765 only) | **−103.6** (−100.6 … −106.2) | pass |
| m46c vs m46b | the ±3 part alone | | +0.004292 | | −122,848 | (loss: 0.765 only) | **−45.7** (−28.7 … −60.1) | pass |
| m46wd0 | Muon wd 0 (rx7r: 0.1), ±7 | 1.399282 | −0.001349 | 4,313,964 | +7,447 | −26.2 KB | −48.0 (−43.5 … −53.3) | **KILL** (marginal) |

Scoring rule (lead, 2026-11-25): a CE *gain* is scored at s = 0.765 and at 0.5, because slot 40 measured 0.512 for a
gain concentrated on hard bytes. A CE *loss* is scored at 0.765 only, because slot 24's worse models passed 0.73–0.79
through. The kill line for the gain arms (A, B, wd0) is −30 KB at s = 0.5. Break-even ΔCE at s = 0.5: A −0.00195, B −0.00348, wd0 −0.00049. Noise: the 20-epoch run-to-run spread 0.0005
bits/token is ≈ 15 KB at s = 0.5; no 5-epoch replicate was run. "emb" = embedding.* + value_embeddings.0–3;
prior_embedding stayed ±7 (it is a sparse nibble site).

**Per epoch** (train bits/token and order-0 code bytes from report.json, NP2 bytes where exported):

| epoch | A − ctl train | B − ctl train | C − ctl train | wd0 − ctl train | wd0 − ctl NP2 B | ctl NP2 B |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | −0.0035 | −0.0090 | −0.0012 | −0.0008 | +2,875 | 4,298,364 |
| 2 | −0.0010 | −0.0041 | +0.0009 | −0.0015 | +5,808 | 4,321,917 |
| 3 | −0.0018 | −0.0036 | +0.0010 | −0.0016 | +5,188 | 4,330,537 |
| 4 | −0.0019 | −0.0034 | +0.0010 | −0.0016 | +6,228 | 4,322,020 |
| 5 | −0.0018 | −0.0031 | +0.0011 | −0.0012 | +7,447 | 4,306,517 |

At step 16, B is 0.034 nats/token ahead of the control. QAT has closed most of that by the end of epoch 1, and from
epoch 2 on the gap stays flat. So the 5-epoch gap is probably close to what 20 epochs would keep. That is an extrapolation;
20 epochs were not run.

## Retention (the question slot 45 raised)
r = −ΔCE / G_PTQ, where G_PTQ is slot 45's PTQ +1-bit gain of the same groups:
* A: G 0.01665 (emb including prior_embedding, so an upper value) → r ≥ 0.13.
* B: G ≈ 0.0365 (attention ≈ 0.73 × 0.02725) → r ≈ 0.096.

The pre-registered predictions were A −0.0021 / −0.0047 and B −0.0046 / −0.0104 for 12.5 % / 28.5 %. The measurement
(−0.0022 / −0.0035) sits on the 12.5 % line, or below it. Retention measured at 5 epochs. At 20 epochs the ±7
control closes more of its gap, so r(20) ≤ r(5) is expected. **Slot 45's mixed-precision ledger row should read
≈ −0.05 MB at best, and ≈ 0 at s = 0.5.**

## What C means
* The ±3 groups are the five where rounding hurts least per weight (slot 45: 0.00063–0.00097 bits/token per
  100 k weights).
* Their 983 k weights drop from ±7 to ±3: −123 KB of container for +0.0043 bits/token.
* Scored at 0.765 (a CE loss), the trade gives about −46 KB.
* It is a per-group size-term choice the uniform λ cannot make.
* At 0.765 slot 04's λ series (p2l15x / p2l2x20 / p2l26x, re-ranked by slot 24) already shows that a global λ step does
  not beat p2l2x20. So C's gain is not just "more size pressure".
* (An earlier version of this note said a CE-for-bytes trade pays at s = 0.5 regardless. That is withdrawn: 0.5 is the
  pass-through of hard-byte gains, not of losses.)
* The 5-epoch numbers are far from the converged size term: the control's container is 4.31 MB against p2l2x20's
  3.48 MB. Hence the 20-epoch arm m46d3x20 (pre-registered in board/log.md: kill ΔS > −30 KB vs p2l2x20 at s = 0.765,
  real NP2 bytes; followed by an L1 10 % slope run).

## 20-epoch confirmation: m46d3x20 = p2l2x20 + ±3 on MLP-down L4/6/7/11/14 (KILLED)
* Job 18466519, 2 A100 × 10:10 h = 20.3 GPU-h. Pre-registered kill: ΔS > −30 KB vs p2l2x20 at s = 0.765, real NP2 bytes.
* Strict **1.416230** vs p2l2x20 1.413714: **ΔCE +0.00252**. NP2 **3,424,791 B** vs 3,483,102: **ΔC −58.3 KB**.
* **ΔS = +0.6 KB at s = 0.765** (band −7.8 … +10.6): **killed.** At s = 0.5 it would be −40 KB, but a CE loss is
  scored at 0.765.
* The 5-epoch screen overstated the byte saving about 2×: −123 → −58 KB. At 20 epochs the size term has already
  coarsened the ±7 groups (p2l2x20: 2.78 bits/weight there). The CE cost fell less: +0.0043 → +0.0025.
* **Lesson: 5-epoch screens of anything that interacts with the size term mis-rank bytes.** The 5-epoch control's
  container is 4.31 MB against 3.48 MB at 20 epochs.
* **L1 10 % slope run** (build 18477469, run 18477470, analysis 18481768; vs p2l2x20's dump 18398061):
  * The coder output on the prefix is +7,809 B (transformer alone +10,848).
  * **s = 0.746** (95 % CI 0.717–0.778): prose 0.78, structure 0.66. A spread-out CE loss passes through at ≈ 0.75, as the
    lead's rule assumes.
  * **ΔS = −2.3 KB (CI −6.7 … +2.6): the kill stands.**

## Engine (C++), branch commits aa74ea9, d6135e0, decf447 (helper)
* **Loader.** ENC_INT5W is decoded in weights_io_compressed.cpp, mirroring np2w.py. The 5-bit tree set is reset at
  stream B.
* **Kernels.** Dense d_in=192 sites with max|q| > 7 use a kernel variant that flushes int16 to int32 every 4 chunks
  (4·2·255·15 = 30,600 < 32,767), so the integer dots are exact. The flag fits in the QDense padding.
* **Tables.** Embedding, value-embedding and last/match tables are converted to float at build, so they need no change.
  proj_add is safe at ±15. qsparse4 (prior, mlp.down) stays ±7.
* **Controls.**
  * Unit tests are exact against a scalar reference (jobs 18461171 / 18461193).
  * The p2l2x20 decode dump equals raw.bin.
  * The engine prefix encode (STOP 15,032,100) of p2l2x20 with the new build is byte-identical to slot 04's 18387767
    (build 18461178, enc 18461179).
  * The synthetic ±15 container (13 wide sites) round-trips exactly (18461194/95/96) at unchanged speed (node noise).
  * Single-row kernel: ×1.07–1.22 on the wide sites, ≈ 0.4 µs per token in all.
* **Trained containers:** measured, engine rev aa74ea9, prefix STOP 15,032,100, berzelius-cpu 2 cores (EPYC 9534), helper
  jobs 18466463–90:

  | arm | wide dense sites | enc wall / user s | MaxRSS KB | user instructions (enc) | dec wall / user s | round trip |
  |---|---:|---|---:|---:|---|---|
  | m46ctl | 0 | 2891 / 2825 | 10,225,652 | 19,055.5e9 | – | (loader dump = raw.bin) |
  | m46a | 1 | 2824 / 2751 | 10,227,724 | 19,056.6e9 | – | loader dump = raw.bin |
  | m46b | 13 | 3215 / 3131 | 10,226,348 | 19,053.2e9 | 4207 / 4055 (node222) | **EXACT** |
  | m46c | 13 | 2608 / 2554 | 10,225,444 | 19,052.5e9 | 3645 / 3589 (node222) | **EXACT** |

  * Instruction counts are equal within ±0.02 %. The wall-time spread (±10 %) is node noise.
  * RSS is equal within 2 MB, and the arenas have the same size (8,497,536 B).
  * m46c's five ±3 mlp.down tensors reach the sparse path with max|q| 3. No |q| > 7 tensor reaches a sparse site.
  * **The ±15 path costs no measurable run time or memory.**

## Not done / caveats
* 5-epoch screens unreplicated; the one 20-epoch arm (m46d3x20) is killed. Slot GPU total 49.6 GPU-h (cap 58).
* No arm was compressed end to end: ΔS uses the strict CE with a slope of 0.5 or 0.765.
* GPU: 5 arms × 2 A100 × 2.91–2.94 h = **29.3 GPU-h** (cap 33). CPU: exports and tests ≈ 7 core-h (mine) + engine
  helper ≈ 6 core-h, plus 13.2 core-h for its trained-container runs (≈ 19.3 in all).

## Recommendation
* Drop ±15 (A/B): it does not pay at s = 0.5, and at 0.765 it is marginal (−43 / −58 KB).
* The cheap live direction is coarser grids on the low-loss groups. The next step, for the lead to decide:
  * the lead approved one 20-epoch arm, p2l2x20 + ±3 on the five MLP-down groups (no ±15, no engine change), against
    p2l2x20 (≈ 20 GPU-h). The λ-only arm is skipped, because at 0.765 the λ series already answers that question.
* wd0 sits just under the line (−26 KB at s = 0.5). Its 20-epoch effect should be larger (4× the decay integral),
  but so is its byte cost. Combine it with the winner only if the lead wants a cheap rider; it is not worth an arm of
  its own.
