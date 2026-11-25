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
