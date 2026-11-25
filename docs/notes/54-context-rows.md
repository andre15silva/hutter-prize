# Slot 54 (fresh explorer): new inserted context rows as a zero-byte buyer of hours — negative

_2026-11-25. Code: branch `exp/54-context-rows` (worktree `$HP_WORK/wt/54`), `harness/explore/54/`
(`fx54.py` fixture transforms, `s54_rows.sbatch`, `an54.py`). Evidence: `$HP_WORK/runs/54-rows/18477231/`.
CPU only: one 10-core job of about 15 minutes, about 3 core-hours in total. No GPU._

## 1. Question
Several sources free CPU time: about 5 h unused, slot 22's separator folding about 5 h, and slot 08's batching
1.5–2 h. Nothing has been found that turns those hours into bytes. Fed-but-not-coded rows cost time but never
shipped bytes, and slot 10 measured that every existing class of them pays for its time. Can a **new** class of
rows, or a denser or larger version of an existing one, absorb about 5 h or more at 60 KB/h or better? That is
what a 0.3 MB ceiling needs.

Assumptions I deliberately did not make:
* that the existing row classes are complete;
* that freed hours have no buyer;
* that rows must be the stream's own bytes, in stream order.

## 2. Method
* **Screen.** Slot 03's `row_ce_20`: the shipped weights with deployed numerics (int4 weights, int8 activations and
  KV) and true PPMd priors. It runs on the same 300 C40 documents as slots 03 and 20, using the first 8,192
  original fed rows of each document.
* **Fixtures.** `fx54.py` rebuilds the fixture with upstream's own target, score and prior rules, then edits the
  fed rows:
  * The row in front of an inserted block hands its target to the block's last row, following the package
    convention.
  * p1 and p2 are recomputed.
  * Inserted rows get the stamped prior0.
  * The control fixture is **byte-identical** to slot 03/20's `fx_c40_300x8192.bin` and gives the same
    1.385997 bits/token.
* **Arms.** Every arm keeps the same 1,423,022 scored rows. remdrop loses 34 of them at adjacent blocks, which is
  about 48 bits and negligible.
  * Link context (the `z3` block behind the title, ending in token 213) is cut to its newest chunks: 0, ≤ 64 or
    ≤ 128 rows are kept, against the full ≤ 256.
  * New class: a title reminder `#k<title>\n`, in the existing heading-reminder format, is added at the end of a
    paragraph once ≥ G stream rows have passed since the last reminder (G = 256, 512 or 1,024).
  * Calibration arm: the existing heading reminders are dropped.

## 3. Results (no retraining)
v is the bits of transformer CE per inserted row; a positive v means the rows help. The KB/h column assumes 0.77
pass-through and 175 µs per row. Slot 10's coder timing, about 300 µs per inserted row, would lower it by about 40 %.

| arm | Δ fed rows | Δ bits/token | v (bits/row) | ≈ KB/h |
|---|---:|---:|---:|---:|
| link context dropped | −44,509 | +0.003270 | 0.105 | 207 |
| link context, newest ≤ 64 rows kept | −39,712 | +0.002729 | 0.098 | 194 |
| link context, newest ≤ 128 rows kept | −26,886 | +0.001489 | 0.079 | 156 |
| title reminder every ≥ 256 rows | +38,663 | **+0.003274** | **−0.121** | −239 |
| title reminder every ≥ 512 rows | +18,393 | +0.001604 | −0.124 | −246 |
| title reminder every ≥ 1,024 rows | +7,187 | +0.000639 | −0.127 | −250 |
| existing heading reminders dropped | −22,517 | +0.004977 | 0.315 | 623 |

**Reading.**
1. **A new row class hurts without retraining.** Each added reminder costs 0.12 bits, flat in G: the model reads
   a reminder as a section boundary. The existing reminders, in their trained place, are worth 0.31 bits per row
   when dropped, shift included.
2. **Link-context value decays with the age of the chunk.** The newest 64 rows are worth 0.160 bits/row, the next
   64 rows 0.138, and the oldest ≤ 128 rows 0.079. In bits this agrees with slot 10's L1 drop (≈ +118 KB at 0.77
   here, ≈ +180 KB there).
3. **Volume is the binding limit.**
   * Link context is capped by the number of backlink mentions. The reference figures give +1.5 % tokens at
     budget 512, about 0.4 h, which is ≤ 40–60 KB.
   * Reminders at G = 256 add only +2.6 % rows, about 0.7 h.
   * No derivable class seen here can absorb ≥ 5 h. Slot 25's looped depth buys 25–50 KB/h. Together these
     bound the zero-byte buyers of hours found so far below the bar.

Kill line, pre-registered in `board/log.md`: no new-row arm reaches ≥ 0.015 bits per row at a volume worth
≥ 150 KB. **The kill line is met.**

## 4. What it would take to ship / what I would try next
* **Trained reminder density.** Build a ladder rung package with reminders every ~256 rows, fine-tune from the
  shipped parent, and compare scored CE against an unchanged-package control (≈ 1–2 GPU-h plus package tooling).
  * Optimistic ceiling: about 14 M rows at about 0.15 bits/row ≈ 0.2 MB gross, minus ≈ 60 KB of time.
  * This is a parameter of the leader's design and is below the 0.3 MB bar, so it is not requested.
* **Link-context budget 512 or plain-title mentions, retrained.** Worth ≤ 40–60 KB; not worth a run on its own. It
  could ride along with any future package rebuild.

## 5. Families considered (before reading the main line), with status
| family | ceiling | status |
|---|---|---|
| new inserted context rows (this note) | measured: new rows < 0; extensions ≤ 60 KB | dead |
| transformer kernel rewrite (int8/VNNI) | hours × buyer price; no buyer > 50–70 KB/h | taken (08, 51) |
| dictionary code assignment as a learned hierarchy | — | already done by the leader (slot 22) |
| zero-byte online second neural model | ≤ 0.2 MB | below bar (07/12/47 adjacent) |
| parameters comp9 fits itself, stored once | ≤ 0.1 MB | killed on paper (slot 09) |
| self-ensemble over a second context view | needs a full second pass (≥ 26 h) | dead on time |
| coarse-to-fine order inside an article | ~0 by the chain rule | not run |
| decoder hints from the cheap batched encoder | ≤ 0.1 MB | covered by 13/18 |
