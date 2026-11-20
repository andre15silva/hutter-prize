# Slot 15 (fresh explorer): bit-exact speed-up of the non-transformer CPU time

_Branch `exp/15-cm-speed` (from `exp/02-l1-harness`), worktree `$HP_WORK/wt/15`, commits 18035de, b9ac9db.
2026-11-20. About 140 core-hours on berzelius-cpu (EPYC 9534, Zen 4)._

**Result: negative.** Software prefetching in the text model and the fast-weight head, and changing the PGO
profile, gave no speed-up that stands out from run-to-run noise. Every variant coded byte-identically to its control.
Noise is ±3-6 % between identical runs in one job on these shared nodes. The family is closed under the plateau rule
(four attempts, none strictly better).

## Idea and ceiling
Slot 02's profile puts the fxcm context maps at 17.8 % of cycles in article text (8.8 h of 49.2 h) at IPC 0.89. They
retire 9.1 % of the instructions, while the coder as a whole runs at IPC 1.75. The fast-weight head is 6.2 % of cycles
at IPC 0.86. If every memory stall in those two groups were removed, about 6-7 h would be freed (0.5-1.0 MB at
85-150 KB/h). Prefetching cannot remove stalls whose address is not yet known.

I attributed slot 02's samples to source lines (`02-prof5`, windows 38-48, articles; script in the scratch area,
method as `l1_profile.py`). The stalls sit on the first read of a context-map bucket: `EKMC6::get<1>`
(context_map_compact.h:458/460, 3.4 % of cycles, CPI 1.5) and `get<0>` (1.2 %). In the fast-weight head they sit on
the column gather in `fw_apply` (model_opt.cpp:936/943, 2.9 %, CPI 2.1). The upper bound on what prefetching can
recover is therefore about 3-4 % of article cycles, roughly 1.5-2 h.

## Variants (all behind `#if`, default build unchanged; prefetch helpers are separate noinline functions so the
callers keep their PGO profile)
* `S15_PF14`: at bits 1 and 4, prefetch both candidate buckets of the bit-2/5 lookup for all 58 context maps. Today
  the prefetch for that lookup is issued in the same bit step as the lookup.
* `S15_PEND`: at bit 0, a read-only probe of each context's bit-0 slot. If the run count is 2 (deferred bit
  histories), prefetch the two dependent buckets that `mix()` then updates.
* `S15_FWPF`: at the start of `fw_apply`, prefetch all nnz (≤ 32) gathered dW columns, 12 lines each.

## Measurements (L1, STOP_PCT=5 = 24.55 MB of stream, `PERF=1`; exact bytes; cycles per component from perf)
| job | runs | coded bytes | result |
|---|---|---|---|
| 18376041 (node221) | ctl×2, all×2, pf14, fwpf, pend | all 4,005,223 (identical) | total CPU s: ctl 15,841 / 15,401; all 15,320 / 15,718; pf14 15,275; fwpf 15,609; pend 15,525. fxcm context-map cycles (e12): ctl 7.27 / 6.69; all 6.79 / 7.14; pf14 6.09; pend 6.76. FW-head cycles: ctl 2.10 / 2.09, fwpf 2.05 |
| 18378450 (node224), replication | ctl×3, pf14×3 | all 4,005,223 | CPU s, in pairs by core: pf14 +0.9 %, +1.7 %, +3.1 % slower. fxcm context maps (e12): ctl 5.09 / 5.33 / 5.05; pf14 5.22 / 5.64 / 5.51 (+2.5 to +9 %) |
| 18378427 (node228) | ctl×2, "fresh PGO"×2 | PGO 4,005,394 (+171 B) | instructions +1.78 %, CPU s +5 to +6.5 %; comp9 4,034,012 B (−9,102 B) |

* pf14's −13 % in the first job did not replicate (+6 % mean over three pairs). The combined build shows no
  reduction either. On these nodes the dependent bucket reads cost the same whether the line was requested one bit
  earlier or not.
* Instruction overhead (exact): pf14 +0.41 %, pend +0.45 %, fwpf +0.06 %, all three +0.92 %.
* **The "fresh PGO" build is in fact a build without a usable profile.** The package's profiling recipe
  (`./cmix -c prof_input/input …`) fails with E256 ("run failed") in our build environment. It fails with the
  original input too (jobs 18376049, 18379084, 18379085: all three give the same image 976a6019…). So the measured
  number is the value of the shipped profile: about 5 % of run time (~2.5 h, ≈ −220 KB of S if charged at 85 KB/h,
  partly offset by ~9 KB smaller programs). Weak: two pairs, ±3 % noise. Note that output changes without the
  profile (fast-math code differs), so archive9 depends on the profile.

## Caveats
* The CPU partition is Zen 4 (EPYC 9534, 1 MB L2). The target is Zen 3 (EPYC 7B13, 512 KB L2). Seven runs per node
  plus other tenants drove article IPC to 0.86 (vs 1.75 in slot 02's quieter run), so stalls were inflated. That
  should have favoured prefetching, and it still showed nothing.
* Cycle comparisons were made only within one job, between runs pinned to different cores.

## What it would take / what next
* A fresh profile has to be collected through the real `-e` path (instrumented image + appended blocks, stopped with
  `L1_STOP` after the article zone), because `-c` fails. The expected gain is ≤ 1-2 % (the whole profile is worth
  ~5 %), which is below what these nodes can resolve without ≥ 4 pairs. Not worth it unless someone needs it.
* Pure engineering of the CPU side is close to exhausted. The upstream authors report "engine micro-optimisation:
  repeatedly neutral or slower", and this slot confirms it for prefetching on the remaining stall sites.

## Other families considered (ceilings, status)
* B. memory efficiency of CM tables: dead by existing facts (larger tables −5.5 KB on 100-160 MB, landscape §7); slot 16 owns memory.
* C. explicit long-repeat coding: dead (slot 14: match length ≥ 128 is 6.8 % of bytes, 1.5 % of bits).
* D. recurrent/linear-attention student: windowed attention is 5.9 h. Shrinking the window already costs more than it
  frees (fx2: window 512 worse; beehive 1536→2048 −0.004 bits/token). Needs GPU training; ceiling ≤ 0.3 MB net, on paper.
* E. compression-tuned tokenizer (fewer rows): 1-3 MB on paper, needs full retraining. Close to 08's word units.
* A. integer kernels (slot 08) and F. hidden-state contexts (slot 14 / SEMCACHE) are owned elsewhere.
