# Slot 36 (fresh explorer): the CM stack as a residual learner, run-time-neutral retune of adaptation constants — NEGATIVE

Branch `exp/36-cm-retune` (from `exp/02-l1-harness`, worktree `$HP_WORK/wt/36`), commits 33d061c / 83f888b.
Code: compile-time knobs in `compressor/src/models/fxcmv1.cpp`, `mixer_lr.h`, `mixer_decay.h` (defaults byte-identical:
the `36-ctl` build has the same unpacked-image sha256 as `02-ctl`, 28084ca4…); analysis `harness/explore36/scan_table.py`.
Evidence: `$HP_RUNS/36-scan7/<variant>/l1_progress.tsv`. CPU: builds 11 × ~9 min × 8 cores ≈ 13 core-h, runs ≈ 72 core-h (jobs 18446165–69; total ≈ 85 core-h).

## Hypothesis and what I did not assume
The CPU stack (fxcm = paq8 lineage, cmix mixers) carries adaptation constants chosen for a stack that predicts alone on
small files: an APM rate schedule set by byte position (6 → 7 at 3.7 MB → 8 at 14.7 MB), a fixed-rate state decoder
(CM3 ts rate 18), StateMap1 count limit 1023, the SSCM rate, the global mixer gain and the mixer learning-rate decay steps.
With a transformer that has memorised enwik9, the CPU models only matter where it is wrong, so their optimal learning
dynamics could differ. Not assumed: that the inherited constants are optimal (each measured), that run time is free
(only run-time-neutral constants were moved), that the slice transfers (zones reported separately).

Prior evidence against, found after claiming: neif tuned mixer learning rates with the transformer present
(−33/−46 KB) and reports "mixer lr, clamps, extra rows, Bayesian term: 2–7 KB each at 11 %" (landscape 4.2, 7.3).

## Measurement (L1, exact bytes vs `compressor/doc/stream_rate.tsv`)
One-step perturbations, one at a time. Runs to 34.57 MB of the stream (STOP_PCT=7); four of the five jobs were stopped
by me at 24.6–27.6 MB (after 3.5 h) once the deltas had settled (results are exact at the last window end reached). Zones: metadata
0–13.03 MB (complete), text start to 18.54 MB, articles after that.

| variant | change | Δ metadata B | Δ text start B | Δ articles B (MB) | Δ articles % | full-stream estimate |
|---|---|---:|---:|---:|---:|---:|
| apmm1 | fxcm APM rate −1 (5/6/7) | +1,039 | +63 | −13 (7.5) | −0.001 % | +0.3 KB |
| apmp1 | APM rate +1 (7/8/9) | +483 | +101 | +51 (7.5) | +0.005 % | +3.9 KB |
| cm3r16 | CM3 state-decoder rate 18 → 16 (faster) | −21 | +79 | +63 (8.5) | +0.005 % | +3.6 KB |
| cm3r20 | CM3 rate 18 → 20 (slower) | +42 | +77 | −43 (8.0) | −0.004 % | −2.5 KB |
| sma255 | StateMap1 limit 1023 → 255 | +26 | −36 | −16 (16.0) | −0.001 % | −0.5 KB |
| sscmp1 | SSCM rate +1 | −8 | −21 | −67 (16.0) | −0.003 % | −2.0 KB |
| mxg080 | global mixer gain × 0.8 | +73 | +48 | +60 (8.0) | +0.005 % | +3.7 KB |
| mxg125 | mixer gain × 1.25 | +448 | +261 | +293 (8.5) | +0.024 % | +17.3 KB |
| mxdec08 | lr-decay steps × 0.5 (earlier) | +124 | +142 | +133 (9.0) | +0.010 % | +7.4 KB |
| mxdec32 | lr-decay steps × 2 (later) | +326 | +100 | +37 (6.0) | +0.005 % | +3.4 KB |

Full-stream estimate = Δ metadata + Δ text start + (Δ articles per MB) × 482 MB; it ignores any late-stream sign change.

## Verdict
Pre-registered kill line (a single change ≥ 0.02 % of the slice's article bytes in the good direction, or a greedy
combination ≥ 0.05 %): **not met**. Every constant sits at a flat optimum: both directions of the APM schedule, the CM3
rate and the mixer gain cost bytes or are within ±0.005 %; the best single changes save ≈ 2–3 KB of S, and their sum is
< 10 KB even if additive. The two mixer knobs reproduce neif's own tuning (gain ×1.25 and earlier decay are clearly worse).
The "residual learner" hypothesis is falsified for run-time-neutral constants: the stack's learning dynamics are already
matched to the transformer-present stream, or the CPU stack's share of the coded bits (final 1.311 vs transformer alone
1.357 bits per prose byte in articles 18.9–49.6 MB, slot 09's dump, job 18445921) is too small for its rates to matter.
Family closed; no combination or second round was run (plateau rule: the first attempt already bounds the family
at < 10 KB).

## Other families considered (ceilings, how they were judged)
* Integer inference kernels: taken by slot 08.
* Bits-back on the archive copy of the weights: paper kill here — the size term empties the odd int4 levels (±1 0.07 %,
  ±3 2.7 % of weights, slot 31), so the alternative to a weight is two grid steps away (4× the variance of a one-step
  choice) and costs symbol bits; ≤ ~20–50 KB. Slot 35 measured the same family more carefully (soft-coding ceiling
  55–343 KB before overhead).
* Non-weight program bytes: the packed program is ~0.35 MB and neif already strips an encoder-only section; packer
  and flags ≤ 3 KB (slot 11). Not pursued.
* Semi-static, archive-only tables computed by comp9 (counted once): adaptive coding ≈ two-part MDL; dictionary and
  derived tables already ship once (slot 12). ≤ 0.1 MB, not pursued.
* Recurrent / state-space memory across documents: on other slots' lists, overlaps slot 10's cross-document context.
* Content-category accounting: my first parse of the coded stream failed (word-coded stream, unbalanced brackets);
  the only usable number is the CPU stack's share above.

## What would be next
Nothing in this family. If any CPU-side constant is revisited, it should be one whose effect starts late in the stream
(e.g. a fourth APM step or a fourth mixer-decay step after 50 MB), which a 7 % L1 run cannot see; given the flatness
here, its prior is low and a 20 % run (~20 h × 2 cores per variant) is not worth it.

Table also at `$HP_RUNS/36-scan7/scan_table.tsv`.
