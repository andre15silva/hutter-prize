# Slot 61 (fresh explorer): pinned document head in the network's context

**Status:** claimed 2026-11-25. Direction 2 of this round (what the network sees).

## Approach
The network predicts each row from a bounded window (softmax attention, 2048 rows) plus recurrent state. In a long
article, rows far from the article start no longer see the title, the lead sentence or the current section heading,
which are the most informative rows about what the article is about. Keep a small, exact, zero-byte "document head"
(title, first K rows of the article, current section heading) visible to every row as pinned extra context, and
retrain so the network learns to use it. Costs no weight bytes; costs a few % of attention compute.

## Ceiling arithmetic (to be replaced by measurement)
If ~60 % of the network's rows lie beyond the window from their article start and the head buys 0.5-1 % CE on them:
0.3-0.6 % of 85.6 MB x 0.77 = 0.2-0.45 MB. Below 0.3 MB if the far-row share or the gain is small; the first
measurement is the far-row share itself.

## What I will deliberately not assume
* That the recurrent (KDA) state already carries the title (measure it: splice test).
* That 2048 being optimal for uniform reach (slot 20) says anything about a targeted, document-anchored memory.
* That gains measured without retraining bound the retrained gain from above or below.

## Falsifying experiments (kill lines go in board/log.md before each run)
1. Exact count on the real coder stream: share of network rows (and of their bits) more than W rows from the start
   of their article. Dead if the bits share beyond the window cannot carry 0.3 MB at a 1 % gain.
2. Splice test on the shipped network (no retraining): far rows evaluated with the article head spliced in front of
   the window vs the plain window.
3. Ladder rung retrain (slot 33 tool), both arms, matched compute.

## Untried families (my list, written before reading the main line)
* Exact parser-state features into the network (nesting depth, table column, heading level). Ceiling 0.13-0.33 MB.
* Integer dot-product inference to free transformer hours for the <= 40 KB/h buyers. Ceiling <= 0.5 MB.
* Encoder/decoder asymmetry (teacher-forced encoder spends spare hours on decoder-hour-saving search). <= 0.2 MB.
* Non-left-to-right factorisation (skeleton first, bidirectional infill). +-0.66 MB, low prior.
* Relative-entropy (MIRACLE) coding of weights from a variational posterior. <= 0.5 MB, likely dies as 23/48.
* Stream-position conditioning. < 0.1 MB.
* Dynamic first-occurrence dictionary instead of the shipped one. <= 2 x dictionary bytes.

## Status
* 2026-11-25T15:40Z **killed by reading + measured arithmetic, no compute spent** (board/log.md). (1) Collision: slot 54's
  arm B (title-reminder rows, killed by row screen 18477231) is the same family by another mechanism, and the leader
  already feeds title rows, heading reminders and text-start head lines. (2) Bound from slot 20's reach curves (untrained
  512/1024/1536 and retrained 1024 at 44 % of untrained damage): a power-law fit gives the retrained value of *unlimited*
  reach beyond 2,048 rows in all four softmax layers at ≈ 0.003-0.006 bits/token ≈ 0.15-0.27 MB of S before its run time;
  neif 1.0's trained 2048 -> 2560 point (≈ -33 KB) agrees in scale. A 64-128-row head is a small subset. < 0.3 MB.
* The rest of my list died on reading (see docs/notes/61-doc-head.md). Slot closed; no second family above the bar.
