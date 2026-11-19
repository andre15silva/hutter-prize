# Slot 06 — where CPU run time buys the most bytes (lever D)

_Branch `exp/06-cpu-alloc` (from `exp/02-l1-harness`), worktree `$HP_WORK/wt/06-cpu-alloc`. State of
2026-11-19 ~04:30Z. Every number names its job; all jobs on account `berzelius-2026-259`, partition
berzelius-cpu._

**In one paragraph.** On the CPU side the compressor is close to flat: every *marginal* change measured
here is worth between ~25 and ~150 KB of S per CPU-hour, far below the *averages* of the two
high-rate components (BITLSTM ~800 KB/h, SEMCACHE ~520 KB/h, slot-02 final ledger). Giving BITLSTM or
SEMCACHE more work (online learning, more lookups, deeper search, more followers) buys 0–52 KB/h, so
**the ~5 h of slack cannot be spent profitably on the CPU components we have**. The one large pool of
cheap time is the fxcm text model in article text: making it parse-only from the first live
transformer row saves **≈ 12.4–13.0 h for +1.02–1.06 MB of S (≈ 80–85 KB/h; projection)**. That,
plus the slack, is ~18 h that is worth more than ~80 KB/h only if spent on something with a higher
rate — on present evidence that is the transformer (slot 05), not anything on the CPU side.
Memory: every variant is memory-neutral (peak RSS within ±8 MB of the control); SEMCACHE's key ring
is already **full and wrapping at ~9 % of the stream**, so its capacity is memory-bound.

## 1. Knobs (compile-time, default off; the default build is byte-identical to the published comp9)

| switch | what it does | where |
|---|---|---|
| `L1_BITL_ONLINE=1`, `L1_BITL_LR_E7=<lr×1e7>` | the three frozen BITLSTM slot weight sets keep learning online (the head's own buffered TBPTT, 1,024-bit windows, 16 windows per Adam step, clip 1.0); Adam moments allocated (+~2 MB) and reset at each slot switch | `src/bit_head.cpp` |
| `L1_SEM_FLIP`, `L1_SEM_PRE`, `L1_SEM_G`, `L1_SEM_WTMAX` | SEMCACHE: extra buckets per table (3), candidates re-ranked by cosine (128), follower generations (4), bytes a neighbour is followed (24) | `src/semantic_cache.h` |
| `L1_SEM_QP_E3`, `L1_SEM_SP_E3` (slot 02) | lookup / store thresholds on p(transformer top-1), ‰ (990 / 950) | same |
| `L1_SEM_STATS=1` | counts live bytes, lookups, stores; printed to stderr at exit | `src/predictor.cpp` |
| `L1_FXCM_LITE=1` | fxcm text model **parse-only** from the first byte with a live transformer row on (i.e. after the two metadata blocks): `parseByte()` (word decoding, conversion/census/ISBN/num rule state that the coder's end stages read) and the ISBN rule bit still run; no context maps, own mixers, APMs or match model 2; the 531 fxcm columns of the layer-0 row, its final-probability column, the stage-1 column and the adaptive-depth / top-1-path features become the neutral 0 (as slot 02's `L1_FXCM_NEUTRAL=2`) | `src/models/fxcmv1.cpp`, `src/predictor.cpp` |
| `L1_FXCM_LITE=2` | as 1, plus frees the fxcm cmC2 maps and the match hash at the latch (memory probe) | same |
| `L1_MIX_SKIP=1` (with LITE) | the layer-0 bank kernels skip the 8-column blocks [8, 528) that LITE makes exactly 0 | `src/mixer_bank.h` |

Checks: default builds of b1b71d9 (job 18347588) and 1d5b077 (18348334) give comp9 sha256 976bf2d3…
= published. `06-ctl` (`-DL1_HARNESS=1 -DL1_SEM_STATS=1`) reproduces slot 02's control exactly (0 B at
every checkpoint; −6,857 instructions of ~1e14). Encoder/decoder symmetry: every new decision reads only
state both sides have (coded bits, `KtxLive()`, the bit context); **no round trip has been run** for any
variant (L1 runs compress only). `L1_MIX_SKIP` is not bit-identical to LITE alone (−171 B over 10.5 MB):
the mixer TU is built with `-ffp-model=fast`, so the compiler may order the remaining sums differently;
encoder and decoder still run the same machine code.

## 2. Method

* Runs: `harness/slurm/l1run.sbatch` to a stop offset, 2 cores per run (peak RSS ~10.26 GB), scripts
  snapshotted to `$HP_RUNS/06-scripts/harness`. Bytes are exact. Article zone from 19.04 MB; a 10 % run
  covers 30.57 MB of early articles (F_bytes 16.33, F_stream 15.77 to the end of the stream).
* Time: exact user-space instruction delta in the articles × the cycles-per-instruction ratio of the changed
  component group in slot 02's 5 % profile (`$HP_RUNS/02-report/prof5.tsv`; c/i BITLSTM 1.03, SEMCACHE
  1.30, layer-0 mixers 1.22, context-model bank 1.86) × 48.12 h of article time (49.18 h scaled), i.e.
  `harness/bin/l1_ledger.py --profile`. **Instruction counts of one binary reproduce to 4 ppm across
  jobs and nodes** (four slot-02 controls at 4.9 %), so the control of job 18347646 (`06-ctl`) serves
  every job of the round; cycle deltas (estimate A) are printed only as a sanity check (±20 % noise).
* Projection to the full stream = Δ before the articles + Δ in the covered articles × F. **This is a
  projection from the first 6 % of the article text, not a measurement**: effects that grow or fade with
  the stream (caches, online learning) are mis-scaled; see the per-window trends in section 4.
* Memory is the binding constraint next to time (lead, 2026-11-18): peak tree RSS per run in `result.env`.

## 3. Results — round 1 (to 9.9 %, 30.57 MB of articles; control 06-ctl, job 18347646)

Marginal rates (projection; time from instructions; "rate" = KB of S per CPU-hour of the change):

| variant | job | ΔB before articles | ΔB articles | Δinstr art. | Δh (full run) | ΔS projected | rate | peak RSS (KiB) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| 06-ctl | 18347646 | 0 | 0 | 0 | 0 | 0 | — | 10,259,752 |
| BITLSTM online, lr 3e-5 (bitl300) | 18347647 | −486 | −903 | +1.27 % | +0.64 | −15 KB | **23 KB/h** | 10,255,300 |
| BITLSTM online, lr 2e-4 (bitl2000) | 18347647 | −843 | −1,330 | +1.27 % | +0.64 | −22 KB | **34 KB/h** | 10,254,484 |
| BITLSTM online, lr 5e-4 (bitl5000) | 18348580 | −808 | −905 | +1.27 % | +0.64 | −15 KB | 23 KB/h | 10,257,524 |
| BITLSTM online, lr 1.5e-3 (bitl15000) | 18348580 | −14 | +1,140 | +1.27 % | +0.64 | **+18 KB (worse)** | < 0 | 10,260,240 |
| SEMCACHE lookup below 0.999 (semq999) | 18347648 | +11 | +121 | +0.60 % | +0.38 | **+2 KB (worse)** | < 0 | 10,259,140 |
| SEMCACHE store below 0.90 (semsp900) | 18347648 | +145 | +314 | −0.05 % | −0.03 | +5 KB | (saves 0.03 h) | 10,256,904 |
| SEMCACHE 6 probes/table + re-rank 256 (semdeep) | 18347649 | −143 | −1,575 | +0.78 % | +0.49 | −26 KB | **52 KB/h** | 10,258,008 |
| SEMCACHE 7 follower generations, 48 bytes (semfol) | 18347649 | −8 | −84 | +0.04 % | +0.03 | −1.4 KB | ~50 KB/h | 10,261,936 |
| **fxcm parse-only in text (fxlite)** | 18347646 | +11,748 | +64,042 | **−13.73 %** | **−12.39** (cycles, same job: −13.05) | **+1.02–1.06 MB** | **82–85 KB/h** (cycles: 78–81) | 10,252,152 |
| fxlite + layer-0 zero-column skip (fxskip, to 5.9 %) | 18348335 | +11,679 | = fxlite ±0.01 % | −14.88 % (5.9 %) | −12.4 − 0.58 = **≈ −13.0** | = fxlite | ≈ 80 KB/h | 10,258,284 |

Slot 02's final 10 % ledger (`$HP_RUNS/02-report/ledger_*.txt`, jobs 18344741/742/743/924), on the same
basis, for the reverse direction (removing work): BITLSTM 786–813 KB/h, SEMCACHE 512–530, fast-weight
head 161–166, SEMCACHE lookup band 0.95–0.99 **93–96**, adaptive depth tau 7→6 **98–101**, tau 7→5 300–310;
fxcm neutral-2 (model still running) +1.20–1.24 MB.

SEMCACHE counts at 9.9 % (`L1_SEM_STATS`, all runs): 36.58 M live bytes, 23.02 M lookups, **18.76 M
stores > 16.78 M ring entries** — the 1 GiB key ring has wrapped before 10 % of the stream; over the full
stream it holds only the most recent ~10 % of stored states. semq999 adds 5.6 M lookups (+24 %) for
nothing; semsp900 stores 16.76 M (−11 %).

## 4. How stable the deltas are (per 1 % window, articles; `l1_compare.py --at`)

* fxlite: +15.7, +9.4, +10.6, +10.0, +10.0, +8.7 KB per window (5 MB) — steady, slightly falling;
  Δinstr grows from −9 % to −11.8 % of the cumulative count as the cheap metadata part is diluted.
* semdeep: −0.20, −0.21, −0.26, −0.32, −0.32, −0.26 KB per window — steady.
* bitl2000: −0.40, −0.26, −0.26, −0.21, −0.14, −0.10 KB per window — **the gain of online learning
  fades**; the linear projection (−22 KB) is probably an over-estimate. bitl5000: −0.39, −0.22, −0.19,
  −0.12, −0.04, −0.01 (gone by 9 %); bitl15000: −0.07, +0.07, +0.19, +0.21, +0.35, +0.31 (harmful and
  growing). Online steps pull the in-sample offline weights away from their optimum: a short-lived gain
  at small rates, a loss at large ones. **BITLSTM online learning is a negative result** (≤ 35 KB/h,
  probably ≤ 0 over the whole stream).
* semsp900: +124, +80, +54, +50, +22, −1 B per window — **its cost goes to zero exactly where the ring
  starts to wrap** (~9 %); storing less may turn into a gain later (longer reach). Being measured to 20 %
  (job 18353097, section 6).
* Calibration of the 10 % extrapolation (slot 02): SEMCACHE's linear projection over-estimated the
  published full-run value by ~25 % at 10 %. Late zones (calendar block, articles 2, trailing page
  classes; 37 % of the output) are not covered by any run here.

## 5. What it means (judgement)

1. **No CPU-side scale-up clears 150 KB/h, or even 60.** The best measured uses of extra time are
   semdeep (52 KB/h) and BITLSTM online learning (≤ 34 KB/h, fading). Spending the full ~5 h of slack on
   the CPU side would buy well under 0.1 MB. The high averages of BITLSTM and SEMCACHE do not carry over
   to their margins (consistent with upstream's "48 BITLSTM cells ≈ 11 KB").
2. **No CPU-only reallocation is a net win at equal time.** The cheapest hours to free are the lookup
   band 0.95–0.99 (0.32 h for 30 KB) and tau 6 (0.26 h for 26 KB) at ~95–100 KB/h; spent on semdeep they
   return ~30 KB — a net loss of ~25 KB.
3. **The fxcm text model is the one large, cheap pool of time:** ≈ 12.4–13.0 h (25 % of the coder's
   cycles in articles on the profiled node; ~9.5 h if the 10 % profile's lower memory contention is the
   reference: context-model bank 19 % instead of 26 % of cycles) for **+1.02–1.06 MB** (≈ 80–110 KB/h).
   Together with the slack that is **~15–18 h** that pays off if it buys more than ~1.06 MB, i.e. if the
   transformer's marginal rate on the real stream is above ~60–70 KB/h for 18 h (or ~80–110 KB/h for the
   fxcm hours alone). Slot 05's C40 proxy (~1.2 MB/h, not transferable) is far above that; the full-package
   arms will tell. Upstream's own figure for the 2.0 transformer (window 2048 vs 2560: 13 KB for +5.5 %
   instructions) is a warning that not every transformer hour is worth that much.
4. Fast-weight head (161–166 KB/h, 3.3 h) sits at the threshold: keep unless the transformer's rate is
   clearly above ~170 KB/h.
5. Memory: fxlite itself frees nothing (tables stay allocated). **Freeing the fxcm cmC2 maps and match
   hash at the latch (probe `L1_FXCM_LITE=2`, job 18353108, to 4.4 %) dropped the process-tree RSS from
   10.20 GB to 7.40 GB (−2.80 GB) and it stayed at 7.47–7.48 GB for 30 min**; the last sample (~21 MB of
   stream, just after the article start) read 9.13 GB — not explained (the sampler takes one point per
   10 min; the control is flat at 10.20–10.26 GB all run), so the freeable amount is **between ~1.1 and
   2.8 GB**. Compare: SEMCACHE's ring + index are 2.2 GB in all and the ring is full by 9 %. A text-only
   fxcm could therefore roughly double SEMCACHE's memory if SEMCACHE allocated lazily at the first live
   row (it only stores in text) — the one memory-neutral way found to grow a high-rate component.

## 6. Still running / how to read it

| job | what | output | read with |
|---|---|---|---|
| 18353097 | semsp900 and semsp850 to **20 %** (build 18353096), no control needed for bytes | `$HP_RUNS/06-r20-semsp/` | `l1_compare.py --ref $HP_RUNS/02-report/stream_rate.tsv <run> --at 10,12,14,16,18,20` — per-window Δ after the ring wraps: negative = storing less (longer reach) wins |

## 7. Next experiments (judgement)

1. **Pair fxlite with a transformer arm.** The decision is the transformer's rate per extra CPU-hour on the
   real stream; slot 05's full-package arms give the bytes, `harness`'s profile gives ~33 s per added MLP
   unit per layer. If an arm of ~+13 h (≈ +1,000 units per layer at slot 05's price, or more layers) beats
   1.06 MB + its container growth, fxcm leaves the text.
2. A real fxcm-lite build must re-run PGO (the variant carries a +0.30 % instruction penalty in the
   metadata blocks from functions that lost their profile) and should drop the 531 dead columns from the
   layer-0 row rather than skip them; then one L2 run with round trip.
3. SEMCACHE capacity, not search effort, is the open SEMCACHE lever: ring wraps at ~9 %. With fxcm's maps
   freed in text (1.1–2.8 GB, section 5), test SEMCACHE allocated at the first live row with a 2× ring
   (+1 GiB keys, index scaled) to ≥ 20 % — its gain appears only after the first wrap, so a 10 % run
   cannot see it. Read semsp900/850 at 20 % first: if storing less wins after the wrap, reach matters and
   a bigger ring should pay.
4. Do not pursue: more SEMCACHE lookups (q 0.999), more followers, BITLSTM online learning (any lr).

## 8. Jobs and core-hours (CPU, account 2026-259)

| job(s) | purpose | core-h |
|---|---|---:|
| 18347588–595, 18347609 | builds def, ctl, bitl300, bitl2000, semq999, semsp900, semdeep, semfol, fxlite | 8.5 |
| 18347662 | fxskip build — failed (macro around `#pragma`, fixed in 1d5b077) | 0.04 |
| 18348333, 18348334 | builds fxskip, def2 (byte-identity re-check) | 2.2 |
| 18347646 / 647 / 648 / 649 | round-1 runs to 10 % (4 cores each) | 20.0 + 26.3 + 20.4 + 29.4 = 96.1 |
| 18348335 | fxskip to 6 % (2 cores) | 4.6 |
| 18348578, 18348579 + 18348580 | BITLSTM lr round, to 10 % | 2.3 + 23.7 |
| 18353107 + 18353108 | fxcm memory probe, to 4.4 % | 1.2 + 3.0 |
| 18353096 + 18353097 | semsp900/850 to 20 % (running; 4 cores, ≤ 20 h) | 1.2 + ~60 |
| **total** | | **~143 used, ~205 when 18353097 ends (≤ 223 at its time limit)** (budget 300) |
