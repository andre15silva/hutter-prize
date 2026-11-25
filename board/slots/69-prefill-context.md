# Slot 69 (fresh explorer): cheap uncoded context -- batched prefill of inserted transformer rows, and more such rows as the buyer for run time

**Approach.** The leader inserts uncoded context rows into the transformer's input (link context and other classes;
slot 10). Those rows are known before they are needed, so the transformer can process them as a batched prefill
(matrix-matrix, weights reused across rows) instead of row by row (matrix-vector, as a coded row must be). If an
inserted row costs much less than a coded row, (a) the hours spent on today's inserted rows are partly freed, and
(b) inserted context becomes a cheap buyer for any freed or unused hours.

**Load-bearing numbers I doubt** (none is on the re-checked lists):
1. *"An inserted row costs what a coded row costs."* Implicit in slot 10's price (dropping link context frees ~2.5 h
   for ~+180 KB). Redo: time inserted rows vs coded rows in the leader's engine, and time a one-core batched prefill.
   If wrong (prefill 3x cheaper), every inserted-row hour is worth 3x more and ~2/3 of today's inserted-row hours are
   freed.
2. *"Freed hours have no buyer (<= 40 KB/h)."* The 40 KB/h comes from loops, input views and KDA state. Inserted
   link-context rows are a measured buyer at ~72 KB/h at the margin, and the other inserted classes are worth more
   (dropping them was worse). If more inserted context is worth >= 70 KB/h, the ~5 h of unused limit plus any freed
   hours have a buyer.

**Ceiling arithmetic.** Let R = hours on inserted rows today. Prefill at k x speed frees R(1-1/k) h. Add the
unused margin (~3 h usable of 5.3). Spend on more inserted rows at v KB per *row-hour*, which costs 1/k h each:
gain ~= (R(1-1/k) + 3) * k * v_marginal. With R = 3 h, k = 3, v = 40 KB/row-h: (2 + 3) * 3 * 40 = 0.6 MB.
Needs R >= ~2 h and k >= ~2 to reach 0.3 MB.

**What I will deliberately not assume.** That the leader's engine is already efficient for uncoded rows; that the
main line's "no buyer for hours" covers context rows; that bit-exactness with today's engine is required (encoder and
decoder only have to run the same arithmetic; slot 62: engine-vs-network gaps are <= 2e-4 bits/token).

**Falsifying experiment (CPU only, <= 10 % of budget).** (1) Count inserted vs coded rows on the real stream and the
time each takes in the leader's engine (profile on a slice). (2) One-core timing of the engine's layers on a block of
B rows at once vs B single rows. Kill line: if freeable hours + 3 h, times 72 KB/h, is < 0.3 MB (i.e. prefill frees
< ~1 h, or inserted rows are < 1 h today) **and** relaxing the existing insertion caps buys < 40 KB per hour at L1,
the family is dead.

**Untried families (my list, written before reading any claim).**
* B. Article order with retraining (slot 09's greedy order was measured without retraining). Falsifier: bits the
  transformer gains on article starts from the previous article in its context.
* C. Integer-activation inference (int8 x int4 VNNI / LUT GEMV) to shrink the 26.5 h. Risk: judge-machine ISA.
* D. comp9 trains the weights on CPU and stores them once in archive9. Dead on paper (one epoch ~75 h on one core).
* E. Interleaved streams sharing CM state with a batched transformer (re-test slot 19's split cost).
* F. RAM from the temp disk (mmap cold tables) to fund a second SEMCACHE. Ceiling <= 0.17 MB, below bar.
* G. Mixer slack per row vs the best single expert (slot 45's "~0").

## 2026-11-25T19:10Z — first pick killed by reading; second family claimed (this file keeps its name for the timestamp)
**Prefill of inserted rows: dead by reading.** All 55.97 M inserted rows cost ≈ 2.7 h (slot 10), and a block of rows
costs C(n)/n ≈ 0.77–0.79 of single rows (slot 08: attention and KDA are per-row work; batched matmuls are near their
compute floor). Prefill frees ≤ 0.6 h ≈ ≤ 50 KB. The buyer half (new or larger inserted-row classes) is slot 54's,
killed by measurement. Cross-document carry (my B') ranked down by reading: slot 20's fixture puts the first 512
scored rows of a page at 0.948 bits/token against 1.386 overall, so there is no cold-start excess to recover.

## Second family (claimed): attention query heads bought with run time
**Number questioned:** "transformer-side buyers of run time pay ≤ 40 KB/h" (slots 25/53/56; slot 68's F3 calls a
zero-byte buyer above ≈ 70 KB/h "none known"). It was measured on loops, same-weight input views and KDA state, never
on attention. The one trained attention number we have says attention time is worth far more: window 2048 → 1024
retrained cost +0.0080 bits/token for 2.56 h (slot 20), ≈ 140–180 KB/h. And slot 38 found attention query heads the
most valuable units per byte in the model (eval0 104–2,759× break-even; one 24.6 k-param head worth up to 1.1 bits).
The leader runs 3 query heads on one shared KV head (beehive cut KV heads 3 → 1 for time); query-head count was
never varied. Each added query head costs ≈ 24.6 k params (≈ 19 KB of S) and ≈ 0.49 h of run time (one third of a
layer's 1.475 h of windowed attention). 5.3 h of the limit are unspent.

**What changes if the number is wrong:** if heads buy ≥ 70 KB per hour net of their bytes, the unspent 5.3 h are worth
≥ 0.3 MB on their own, and every freed-hours result that died for lack of a buyer (slot 08 batching 1.5–2 h, slot 22
separator folding ≈ 5 h, slot 10 link context) gets a buyer.

**Ceiling arithmetic.** +2 query heads in each of the 4 attention layers (8 head-layers): +196,608 params ≈ +157 KB
of S at 3.2 bits/weight, ≈ +3.9 h (inside 5.3 h). ΔS = 57 KB × (gain in 0.001 bits/token) − 157 KB. Net ≥ 0.3 MB needs
≥ 0.0080 bits/token. Plausible range from slot 38: removing the cheapest head of every attention layer costs +0.137
bits/token strict at eval0; healing 11–25× (slots 05/28/38) leaves ≈ 0.0055–0.0125 retrained. Two added heads per
layer could plausibly be worth 0.004–0.012 ⇒ ΔS ≈ +0.07 … +0.53 MB. Prior against: selective attention (≈ "2× heads"
in its paper) died on the ladder because its gain shrank with size (slot 44).

**What I deliberately do not assume:** that run time has no buyer; that the leader's 3 query heads are S-optimal (the
choice was made with time binding); that eval0 head values say anything about added heads (they do not: measured by
training); that a ladder gain survives QAT (retention is slot 66's question; I report r = 1 and flag it).

**Falsifying experiment (≈ 1.8 GPU-h, ≤ 10 % of budget).** Slot 33's calibrated ladder in slot 44's fine-tune mode:
arm h2 = +2 query heads per attention layer (new q rows random, new o-proj columns zero: function-preserving) on the
k40/k20/k10 rung parents, 16 epochs at lr 5e-4, against slot 33's finished matched control ftlr0.0005/ctl; ln-N fit to
full size (fit44.py's method). Kill line in board/log.md before submission.

Branch `exp/69-attn-heads` (worktree `$HP_WORK/wt/69`, from `exp/44-ladder-arch`), runs `$HP_WORK/runs/69-heads/`.

## Status 2026-11-25T20:58Z — closed (KILLED)
Ladder h2 (+2 query heads per softmax layer): e16 gaps −0.0015 / −0.0021 / −0.0009 (k40/k20/k10), predicted full-scale
ΔCE −0.0003 ± 0.0049 > kill line −0.0040; every rung is below the bytes-only break-even (0.0034). Attention width is no
buyer of run time. GPU ≈ 2.2 GPU-h. Write-up docs/notes/69-attn-heads.md. No family left above the bar on my list.
