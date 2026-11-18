# Slot 02 — L1 harness: exact partial coder runs, time profile, KB-per-hour ledger

_Branch `exp/02-l1-harness` (worktree `$HP_WORK/wt/02-l1`), state of 2026-11-18 ~14:45Z. Two agents
worked on this slot (the first stopped at ~13:00Z); job ids below are on account `berzelius-2026-259`
unless marked (167 = charged to the wrong account by mistake, see `board/log.md` 12:15Z)._

**Status in one paragraph.** D1 holds on every checkpoint covered so far (up to 6.5 % of the stream, the
10 % runs are still running). D2: a measured profile exists (5 % run, cycles+instructions); its headline is
that the transformer takes ~54 % of the coder's time in article text and the context-model bank ~26 %,
which **contradicts the inferred split in `docs/landscape.md` 3.2** (transformer ~16–18 h, rest ~25 h).
D3: byte deltas are exact; time deltas cannot be measured with cycles or seconds on the shared nodes
(noise ±20 % between runs), so time is estimated from exact instruction deltas weighted by the profile's
IPC. The ledger values in section 4 are **preliminary (only 1.5–4 MB of article text so far)**; the
final ones are written by job 18345900 when the 10 % runs end.

## 1. How to use the harness

* Instrumentation is compile-time only, in `compressor/src/l1_harness.h` (+ hooks in `runner.cpp`) and
  behind `#if L1_…` switches that are 0 by default. **The default build of the branch is byte-identical to
  the published `comp9`** (sha256 `976bf2d3…`, jobs 18344507 and 18344636).
* Build a variant: `sbatch -A $HP_ACCOUNT --export=ALL,SRC=$HP_WORK/wt/02-l1/compressor,NAME=02-x,DEFS="-DL1_HARNESS=1 …",REV=<commit>[,DEBUG_ELF=1] harness/slurm/l1build.sbatch`
  (~7 min on 8 cores; `REV` builds a commit, not the live tree; `DEBUG_ELF=1` adds `cmix.debug` for perf
  symbolisation — its code differs from the run image in 2 bytes, addresses identical, checked for 02-l1
  and 02-l1v2).
* Run: `sbatch -A $HP_ACCOUNT -c <2 per build> -t <hh:mm:ss> --export=ALL,TAG=02-x,BUILDS="02-l1v2=ctl 02-a 02-b",STOP_PCT=5[,PERF=1] harness/slurm/l1run.sbatch`.
  Each build runs pinned on its own physical core, from `comp9.unpacked` (no 3 × 50 s unpacking, same coded
  bytes as the packed `comp9`, job 18344586), and stops cleanly at the stop offset. Every run needs
  ~10.3 GB (all tables are touched in the first 20 min) ⇒ 2 cores per run. Put a control in every job.
* Log `l1_progress.tsv`, one line per progress tick (50,107 stream bytes; 10 ticks = one 0.1 % window of
  `stream_rate.tsv`): `pos out_bytes cpu_s wall_s mono_s tag user_s sys_s instr_u cycles_u`. `out_bytes`
  at `pos` = coder output after the stream byte at offset `pos` is coded = the cumulative `output_bytes`
  of `stream_rate.tsv` up to `to_byte = pos`. `instr_u`/`cycles_u` = user-space counters of the coder thread.
* Ablation switches (all default off): `L1_NO_SEMCACHE` (no lookup/store/follower, memory still allocated,
  PPMd unchanged), `L1_SEM_QP_E3=<‰>` / `L1_SEM_SP_E3` (lookup/store thresholds), `L1_ADEPTH_TAU_E3=<milli>`,
  `L1_NO_FW` (fast-weight head abstains, engine never updates it), `L1_NO_BITL` (no correction, no
  training), `L1_FXCM_NEUTRAL=1|2` (layer-0 mixers see a neutral value instead of the 544 fxcm outputs;
  2 = also instead of its final probability; the model still runs — bytes only).
* Tools (standard library Python, `harness/bin/`):
  `l1_compare.py [--ref compressor/doc/stream_rate.tsv] RUN…` (exactness check, byte/cycle/instruction
  deltas per checkpoint, `--zones`); `l1_profile.py RUN DEBUG_ELF --project [--ranges …] [--tsv]` (inside
  the container: needs `llvm-symbolizer-18`); `l1_ledger.py --ref … --profile PROF.tsv CONTROL name=VARIANT@group+group …`.
* Do not let a running job execute a script you are editing (one build died that way); `l1build.sbatch`
  and the report job copy their scripts first.

## 2. D1 — acceptance: exact reproduction of `stream_rate.tsv`

`l1_compare.py --ref compressor/doc/stream_rate.tsv <run>` checks every window end a run covers.
Instrumented, otherwise unmodified builds (state 14:30Z):

| job | build / defines | windows covered | exact |
|---|---|---|---|
| 18344584 (167) | 02-l1, v1 log with `L1_PLUS1`, perf sampling on | 65 (to 32.6 MB, 6.5 %), running to 10 % | 65 / 65 |
| 18344740 | 02-l1v2, perf sampling on | 49 (to 4.9 %), complete | 49 / 49 |
| 18344878 | 02-tfprof (`-DFX2_PROF`, rdtsc timers in the transformer) | 44 (to 4.4 %), complete | 44 / 44 |
| 18344741 / 742 / 743 | 02-l1v2 controls of the ablation jobs | 41 / 40 / 43, running to 10 % | all |
| 18344924 | 02-ctl control | 43, running to 10 % | 43 / 43 |
| 18344583 | 02-l1 test | 2 | 2 / 2 |

Not usable as evidence: 18344585 (two controls) and 18344586 (packed) write v1 logs without `L1_PLUS1`,
which take the count one stream byte early; they differ from the reference by exactly 0 or 1 B, as
expected. **D1 is met over 0–6.5 % of the stream (0 B difference at all 65 window ends); 10 % will be
in `$HP_RUNS/02-report/accept.txt`. Nothing beyond 10 % has been run, so the end of stream (85,417,870 B)
is not yet reproduced by an instrumented build** (the lead's full run 18344421 of the published build
will check the total, not the per-window values).

## 3. D2 — measured time profile of the unmodified coder

**Method.** `perf record -e cycles:u,instructions:u -F 499` on the pinned coder (job 18344740, node224,
to 4.9 %); samples assigned to 0.1 % windows by `CLOCK_MONOTONIC` time stamps of the L1 log; addresses
symbolised with line tables (`cmix.debug`), each inlined-frame chain mapped to a component by the rules in
`l1_profile.py` (innermost specific frame wins; dispatchers' own instructions go to named buckets). The
fxcm text model (one 6,200-line file, inlined frames carry unqualified names) is split by source-line
ranges of `src/models/fxcmv1.cpp` (checked against the file's struct/function boundaries).
Projection: the zones before the articles are measured completely; the article profile and its CPU s/MB
(19.04–24.55 MB, 5.5 MB) stand for the remaining 482 MB; hours scaled so that the total equals the
entry's 49.18 h on its reference machine.

| group | metadata blocks (13.0 MB) | text start + redirects (6.0 MB) | articles 19–24.5 MB | **full run, h (of 49.18)** |
|---|---|---|---|---|
| transformer | 0.4 % | 60.9 % | 54.1 % | **26.5** |
|   int4×int8 dense/sparse matmuls | | | 31.3 % | 15.3 |
|   windowed attention | | | 12.0 % | 5.9 |
|   KDA | | | 7.0 % | 3.4 |
|   depth-mixture rows, norm+quant, head, glue | | | 3.8 % | 1.9 |
| fast-weight head | 0.5 % | 4.6 % | 6.2 % (IPC 0.86) | **3.0** |
| SEMCACHE (lookup/store, readout, key projection) | 0.2 % | 2.2 % | 2.9 % | **1.4** (grows with fill, see below) |
| context-model bank | 65.3 % | 22.5 % | 26.0 % (IPC 0.94) | **12.9** |
|   fxcm: context maps | | | 17.8 % | 8.8 |
|   fxcm: own mixers + APM | | | 5.4 % | 2.7 |
|   fxcm: byte step, bit step, match model 2, rest | | | 1.4 % | 0.7 |
|   cmix match models, direct/indirect/run, word-label, context manager | | | 1.4 % | 0.7 |
| PPMd | 7.3 % | 1.7 % | 2.0 % | **1.0** |
| layer-0 mixers (bank forward/update, input row) | 15.1 % | 4.2 % | 4.3 % | **2.2** |
| final mixer + SSE | 1.4 % | 0.4 % | 0.5 % | **0.25** |
| BITLSTM | 3.4 % | 1.3 % | 1.8 % | **0.9** |
| adaptive depth, end stages, arithmetic coder, floor | 0.6 % | 0.3 % | 0.4 % | **0.2** |
| stream automata, Perceive glue, unclassified | 2.0 % | 0.5 % | 0.3 % | 0.1 |
| libm-like exp/log (own `detmath`), libc — callers unknown | 3.9 % | 1.5 % | 1.5 % | 0.75 |
| CPU time of the zone on this node | 0.45 h (0.033 h/MB) | 0.88 h (0.146 h/MB) | 0.69 h (0.124 h/MB) | 61.3 h on node224 |

The metadata blocks are ~0.36 h of a full run (0.7 %); text start + redirect block ~0.70 h.

**Error, honestly.** (a) Sampling: ~3.6 M samples per event, < 0.05 % abs. per share. (b) Attribution:
~1.5 % (exp/log, libc) cannot be assigned without call stacks; the fxcm line split depends on line
tables (checked by hand, not exhaustively). (c) **Load:** memory-bound parts (IPC < 1: FW head, fxcm
context maps, SSE, mixer forward) take a larger share on a contended node; on these shared nodes the
same instruction stream took 1.26e13–2.22e13 cycles between runs (12.5–20.2 MB, six controls), so the
shares of memory-bound groups could be off by 10–30 % relative for a quiet machine. (d) **Extrapolation
from 5.5 MB of early articles** is the largest unknown: SEMCACHE's instructions per byte rose from −1.1 %
to −2.7 % of the coder within 15–21 MB as its buckets fill; caches/context maps fill over the whole
stream. The 10 % perf run (18344584, articles 19–49.6 MB, cycles only) will show the trend
(`02-report/prof10_ranges.txt`, three article sub-ranges). (e) Cross-check with an independent method:
the transformer's own rdtsc timers (job 18344878, `FX2_PROF`, other node) put the transformer at 43 %
of all coder time over 0–4.4 % (excluding the overlapping "zblock" span); the perf profile gives 43 %
for the same range. Its internal split (matmuls 50 %, attention 29 %, KDA 14 %, rest 6 %) matches the
perf split over 13–22 MB.

**Contradicts `landscape.md` 3.2 (inference b):** transformer 26.5 h measured vs ~15.7 h inferred;
context-model bank + PPMd + mixers + BITLSTM 17.2 h vs ~25 h; SEMCACHE 1.4 h (early articles) vs
upstream's +4.5–5.5 h estimate; fast-weight head 3.0 h (2–3.5 h with load uncertainty) vs +1.0–2.2 h.
The "44 %" of N1 for the transformer is closer to what we measure.

## 4. D3 — KB-per-hour ledger (preliminary)

**Timing noise (why seconds and cycles are not used).** Pairs of runs with identical instruction counts
differ by +9.9 % and +7.7 % in cycles over the metadata blocks within one job (nosem, nofw vs control at
0.9 %); two controls in one job (18344585) by 16 % in CPU s; controls across jobs by up to ×1.76. One
example of what this does: `tau5` showed −49 % cycles against its control, but it skips only work that is
6.6 % of the cycles (mixers, SSE, BITLSTM); its control was the slowest of six controls and `tau5` itself
ran at the speed of the fastest ones. **Time is therefore estimated as (exact Δinstructions) × (cycles
per instruction of the changed component groups in the profile, relative to the coder average)**
(`l1_ledger.py` estimate B). Its error: the IPC of the removed work is assumed equal to the profile's
(±15 % for compute-bound, ±30 % for memory-bound groups), plus the extrapolation of the profile.

**Bytes.** Exact Δ at each checkpoint. Full-stream extrapolation: Δ before the articles (complete) +
Δ in the covered articles × F, F from coded bytes (F_bytes) or stream bytes (F_stream). At 4–4.6 % only
1.5–4 MB of articles are covered and F = 120–500: the numbers below are indicative only. At 10 % F ≈ 16.

Last common window of each job, 14:30Z:

| variant (job) | Δ coded B before articles | Δ B in articles (MB covered) | Δ instr. articles | Δh full run (B) | ΔS full (range) | KB of S per hour |
|---|---|---|---|---|---|---|
| no SEMCACHE (18344741) | +5,981 | +3,921 (2.0) | −2.18 % | −1.4 | +0.95…1.32 MB | 690…960 |
| SEMCACHE lookup below 0.95 (not 0.99) | +241 | +125 (2.0) | −0.39 % | −0.25 | +30…42 KB | 120…170 |
| adaptive depth tau 6 (18344742) | +2,648 | +106 (1.5) | −0.35 % | −0.20 | +37…56 KB | 180…280 |
| adaptive depth tau 5 | +6,860 | +404 (1.5) | −0.67 % | −0.39 | +136…210 KB | 350…540 |
| no fast-weight head (18344743) | +4,502 | +3,857 (4.0) | −3.53 % | −3.5 (profile share: −3.0) | +0.47…0.65 MB | 130…220 |
| no BITLSTM | +23,126 | +4,503 (4.0) | −1.13 % | −0.57 (profile: −0.9) | +0.56…0.78 MB | 620…1,360 |
| fxcm neutral 1 (18344924) | +14,553 | +1,800 (3.5) | −1.06 % | (model still runs) | +0.26…0.39 MB | — |
| fxcm neutral 2 | +175,782 | +11,252 (3.5) | −0.78 % | (model still runs) | +1.7…2.5 MB | see below |

* **fxcm in article text, combined estimate**: neutral-2 costs +3.2 KB per MB of articles; removing fxcm
  from the text (keeping it in the metadata blocks, where it is 65 % of the time and worth ~176 KB) would
  free its ~12.2 h; 1.55…2.3 MB / 12.2 h ⇒ **~130–190 KB per hour**. This is an upper bound on the
  bytes (BITLSTM sees a changed stage-1 row; mixers lose fxcm-derived selector contexts only in a real
  removal, which would cost *more* bytes) and needs code that skips the model, not yet written.
* **SEMCACHE sanity check:** published −743,637 B of coded output (pair of full runs, landscape 4.2).
  Linear extrapolation from 2 MB of early articles gives +0.95…1.32 MB, i.e. **overestimates by 30–80 %**;
  early articles get ~2.0 KB/MB from SEMCACHE against a full-stream average of 1.54 KB/MB. Whether the
  published pair also changed PPMd's memory is not stated in the landscape; our variant keeps it. The 10 %
  numbers (`02-report/ledger_sem.txt`) will tell how fast the bias shrinks; until then every linear
  extrapolation in this table carries at least that ±50 %.
* **Which numbers the trained weights affect.** The transformer reads PPMd and match-model priors only;
  no ablation here changes its inputs. The BITLSTM (trained offline) reads the stage-1 mixer row, raw
  final mixer output and 4 SEMCACHE columns, and is skipped on adaptive-depth-skipped bits: **nosem,
  semq95, tau5/6, nofw and fxn1/2 feed it a distribution it was not trained on**, so their byte costs are
  upper bounds for a re-trained system. nobitl is not affected. SEMCACHE's two end stages are online.
* Rates for orientation: SEMCACHE buys ~530 KB per hour with the published −744 KB and our 1.4 h (~300
  KB/h if its time doubles as the cache fills) — well above the ~146 KB/h of landscape 7.1, which assumed
  5 h; fast-weight head and fxcm in text are at 130–220 KB/h, BITLSTM well above, tau 6 and the lower SEMCACHE threshold are cheap knobs
  (0.2–0.4 h for 30–200 KB). None of this says what an hour buys when given to the transformer.

## 5. How far an L1 checkpoint predicts the full-run delta

Stream order and cost (coded bytes from `stream_rate.tsv`, time from the profile on node224):

| zone | stream MB | coded B (share) | bits/B | in a 10 % run |
|---|---|---|---|---|
| metadata + census metadata blocks | 0–13.02 | 2.52 M (2.9 %) | 1.55 | complete |
| text start + redirect block | 13.02–18.93 | 0.76 M (0.9 %) | 1.03 | complete |
| articles 1 | 18.93–294.23 | 51.0 M (59.7 %) | 1.48 | 19.0–49.6 MB (11 %) at 1.32 bits/B |
| calendar block | 294.2–304.3 | 0.92 M (1.1 %) | 0.73 | no |
| articles 2 | 304.3–463.2 | 25.4 M (29.8 %) | 1.28 | no |
| census, image, `Wikipedia:`, disambiguation pages | 463.2–501.1 | 4.8 M (5.6 %) | 1.02 | no |

* A change that acts only in the metadata blocks is measured completely by 2.6 % (13.02 MB), except for
  state that carries into the text (context maps, adaptive-depth weights); PPMd and the mixer schedules
  restart at the block ends.
* Text-start / redirect effects are complete at 3.8 %.
* Article effects: a 10 % run sees 30.6 MB of 482 MB, early and easier text (1.32 vs 1.48 bits/B in
  articles 1). F_bytes and F_stream differ by < 4 % at 10 % but by 50 % at 4.5 %. Memory-filling
  components (SEMCACHE, context maps, match history) are under-sampled: the SEMCACHE check above is the
  calibration point. **Untested:** the calendar block, articles 2 and the trailing page classes (7 % of
  output), and any effect that changes sign late in the stream.
* Time: the article profile is taken at 19–24.5 MB (10 % run will add 19–49.6 MB); time per MB later in
  the stream is not measured anywhere (the lead's full runs 18344421/18344295 log progress without time).

## 6. Running jobs and expected outputs

| job | what | output | expected end |
|---|---|---|---|
| 18344584 (167) | control 02-l1 to 10 % + perf cycles | `$HP_RUNS/02-base10-perf/02-l1/{l1_progress.tsv,perf_hist.tsv.gz}` | ~17Z |
| 18344585 (167) | two controls to 10 % (v1 log, timing only) | `$HP_RUNS/02-base10/{a,b}` | ~18:30Z |
| 18344741 / 742 / 743 | ctl + nosem + semq95 / ctl + tau6 + tau5 / ctl + nofw + nobitl to 10 % | `$HP_RUNS/02-abl10-{sem,tau,fwbitl}` | ~20–21Z; 742's control runs at 0.22 h/MB and will probably hit the 9 h limit (21:08Z) near 9.5 % — the logs stay valid, the ledger uses the last common window |
| 18344924 | ctl + fxn1 + fxn2 to 10 % | `$HP_RUNS/02-abl10-fxcm` | ~21Z |
| 18345900 | report (afterany of all the above), frozen tool copies | `$HP_RUNS/02-report/{accept,compare_*,prof5,prof10,prof10_ranges,ledger_*}.txt` | after the last |

## 7. Next measurements (judgement)

1. When 18345900 has run: replace the section 4 table with the 10 % ledger and check the SEMCACHE
   extrapolation bias; if per-MB deltas still drift between 19–30, 30–40 and 40–49.6 MB, run the four
   decisive variants (nosem, nofw, fxn2, control) to 20 % — reason: the extrapolation factor, not noise,
   dominates every KB/h figure.
2. A real "fxcm off in text" switch (skip Predict/Perceive of the fxcm model where the transformer is
   live, keep the state the selectors need) — the only way to measure the ~12 h this group costs in
   instructions and its true byte cost; it is the biggest time item after the transformer.
3. Time calibration on a quiet machine (an exclusive node when one frees; nodes are 2 × 64 Zen 4 cores,
   one run per CCD) to turn shares of memory-bound groups into reference-machine hours.
4. Transformer cost per architecture knob (layers, d_mlp, window) from the profile: matmuls 15.3 h,
   attention 5.9 h, KDA 3.4 h on the full run — direction 1 can price a +x % rows change with these.
