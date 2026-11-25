# Slot 54 — fresh explorer: new inserted context rows as a zero-byte buyer of CPU time

Claimed 2026-11-25 (fresh-context round with slots 51-53).

## Approach
The transformer can be fed uncoded context rows (rows it reads but does not predict). Rows cost run time,
never shipped bytes. Slot 10 measured that the existing link-context rows buy ~72 KB of S per CPU-hour and
that the other existing classes are worth more per hour than that. That makes inserted rows the only
measured mechanism that turns hours into bytes without shipping anything, i.e. a candidate *buyer* for the
hours that slots 08/21/22/10 free. This slot looks for NEW row classes (new triggers and new contents),
e.g. recall of the earlier context of a repeated rare word / proper noun whose previous use is outside
the 2048-row window, re-insertion of the page title / section heading when it has scrolled out, template
or table-header recall. Value per hour is measured first without retraining (rows in an existing format),
then with retraining only if that passes.

## What I deliberately do not assume
* That the existing row classes are the right or complete set, or that the 2048 window plus SEMCACHE
  already reaches the useful long-range context.
* That freed hours have no buyer; equally, that rows that help in bits/token help after the coder (I use
  the 0.77 / 0.51 pass-through and, where possible, the coder).
* That "rows" must be the stream's own bytes in order: content, position and trigger are design choices.

## Falsifying experiment (≤ 10 % of budget)
Exact replay of the inserted-row builder on a slice of the real stream, add one new trigger class in an
existing row format, evaluate the existing model (L0 bits on the coded rows; inserted rows counted as
run time at the measured per-row cost). Kill line (also in board/log.md): if the best new class buys
< 25 KB of S per CPU-hour (bits/token converted at 0.47 MB per 0.01 and 0.77 pass-through) and an
oracle version of the same trigger buys < 50 KB/h, the family is dead without retraining.

## Untried families list (private scratch, ceilings back-of-envelope)
* F2 transformer inference kernel rewrite (int8/VNNI, fused), deterministic not bit-exact: frees 8-13 h;
  worth hours x buyer price.
* F3 dictionary code assignment re-learned for the transformer (code hierarchy = clusters): 0.1-0.5 MB.
* F4 zero-byte online-trained second neural model paid by freed hours: <= 0.2 MB.
* F5 parameters comp9 can fit itself cost 1x not 2x (fit on frozen trunk in prefill slack, store only in
  archive9): <= 0.1-0.3 MB.
* F6 self-ensemble over context views (same weights, second pass with retrieved context) on hard tokens:
  0.2-0.6 MB for ~10 h.
* F7 coarse-to-fine order inside an article (headings / link targets first): ~0 by chain rule.
* F8 decoder hints from the cheap batched compressor to let the decoder skip work: <= 0.1 MB.

## Status
* 2026-11-25T11:05Z **killed** (row screen, job 18477231): new title-reminder rows cost 0.12 bits per added row without
  retraining; link-context value decays with chunk age (0.160 → 0.138 → 0.079 bits/row); volume of every derivable class
  ≤ ~0.7 h. No GPU used. Write-up docs/notes/54-context-rows.md. Slot closed.
