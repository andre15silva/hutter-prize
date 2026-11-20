# Slot 16 (fresh explorer): memory as a resource — SEMCACHE geometry vs the PPMd pool

## Question
The leader runs at the 10 GiB clamp (peak tree RSS 10.26 GB). Is RAM a binding resource worth reallocating, and
is there a component that would pay for a disk-backed tier?

## Facts found after claiming (source)
* PPMd's heap is a 14,000 MiB sparse file `ppm.page` on the temp disk, paged through a frame pool that takes
  whatever RAM is left under the program's own 10 GiB clamp (`src/models/ppmd.cpp` l.47-50, 169; `ppmd_page.*`).
  Output-neutral: pool RAM buys only time. So the leader already uses the temp disk; my slot text's "the leader does
  not use it" was wrong (corrected in the slot file).
* SEMCACHE's 2.2 GB (key ring 2^24 x 64 B = 1 GiB, bucket index 16 x 2^18 x 15 x 16 B = 960 MiB, positions/bytes/
  history 112 MiB) is carved out of that pool at the first text byte (`ppmd_page::raum`). Any SEMCACHE growth is
  therefore paid in PPMd paging time, automatically, and the run stays at the clamp (measured: all variants 10.21-10.24 GB).
* Bigger CM tables are known flat (~6 KB/GiB, landscape §7.3), so SEMCACHE is the only candidate for a steep margin.

## Measurement (L1, exact bytes)
Code `exp/16-memory-tier@1b2b2ea`: compile-time knobs `L1_SEM_BLOG/M/NLOG` (defaults = shipped; scalar `SemOldest`
for kM != 15), neighbour-age histograms under `L1_SEM_STATS`. Builds 18376265-268, one run job **18376280** (4 builds,
one physical core each, node223, to 19.9 % of the stream = 99,712,930 B). Control reproduces `02-report/stream_rate.tsv`
exactly (199/199 windows). Evidence `$HP_RUNS/16-sem20/<build>/`.

| arm | memory vs shipped | bytes at 9.9 % | bytes at 19.9 % | per 1 % of stream, 15-19.9 % | instructions | full-stream extrapolation (linear) |
|---|---|---:|---:|---:|---:|---:|
| 16-idx2: 30 slots per bucket | +960 MiB | -1,982 | **-5,171** | -400 B | +0.74 % (~+0.36 h) | -31 to -37 KB |
| 16-ring2: key ring 2^25 | +1.09 GiB | -9 | **-884** | -59 B | +0.01 % | -6 to -8 KB |
| 16-ringh: key ring 2^23 | -0.55 GiB | +887 | **+4,507** | +362 B | -0.02 % | +33 KB |

Cycles are not usable: idx2 and ringh both show +11 % cycles against the control although ringh does *fewer*
instructions, i.e. the two cores were slower (node contention). System time (PPMd paging) rose in the arms that take
memory from the pool (ctl 69 s, idx2 258 s, ring2 329 s at 20 %), weak evidence of +0.2-0.4 h over a full run per GiB.

Neighbour ages (control, all 32 selected neighbours / top-1, 58.1 M lookups): the index reaches the whole ring —
top-1 ages are spread over 2^14..2^24 entries with the mode in [2^20, 2^21) (12.0 %); 4.7 % of top-1 neighbours sit
in the oldest octave [2^23, 2^24). With the 2^25 ring, 1.1 % of top-1 neighbours are older than 2^24 entries, and
they buy only ~59 B per 1 % of stream. Doubling the bucket depth moves mass to 2^22-2^24 and pays ~7x more than doubling the ring.

## Reading
* The margin of SEMCACHE memory is ~30-40 KB per GiB (index) and ~5-7 KB per GiB (ring) upward, ~60 KB per GiB
  downward (ring). The shipped geometry sits near the knee; no memory-neutral reshuffle inside SEMCACHE pays
  (ring -> index loses: -0.55 GiB of ring costs 33 KB, +0.55 GiB of index would buy ~18 KB).
* Charged for time (85 KB/h, instructions only): idx2 ~ -0.2 KB net, before its unresolved cache-miss cycles and
  paging; ring2 ~ +5 KB before paging. Taking RAM from CM tables (~6 KB/GiB) instead of the pool does not change this.
* **Family verdict: dead at the margin.** RAM is not a binding resource worth more than ~30 KB/GiB anywhere I can
  find, and a disk tier for SEMCACHE is ruled out on top of that (its re-rank reads 128 random 64 B keys per lookup).
  Ceiling of the whole family: ≲ 40 KB gross, ≈ 0 net.

## What would change the verdict
* A SEMCACHE whose candidate scan is not memory-bound (e.g. 8 B slots: entry id + 32-bit sketch) would give the
  index depth of idx2 at equal memory: at most the idx2 gain (~31-37 KB) minus a coarser pre-rank. Not worth an L2.
* An L1 run of idx2 with `PERF=1` on an uncontended node would price its cycles; only worth it if someone needs
  ~30 KB.

## Core-hours
Builds 4 x 8 cores x ~0.15 h ≈ 4.5; run 8 cores x 16.4 h ≈ 131. Total ≈ 136 of 300.
