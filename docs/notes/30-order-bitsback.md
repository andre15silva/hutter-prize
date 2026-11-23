# Slot 30 (fresh explorer): the article order as refundable information — NEGATIVE; interwiki side bound

Branch `exp/30-order-bitsback` (worktree `$HP_WORK/wt/30`, scripts in `harness/explore30/`), evidence
`$HP_WORK/runs/s30/`. All costs are exact final coder costs from slot 09's control dump **18364229** (first 49.6 M
stream bytes, 99 of 99 window ends exact against `stream_rate.tsv`).

## What
enwik9 is a *set* of 243,425 pages: the decompressor recovers the original order by sorting on page id. Any
reordering for better context therefore has to pay for the permutation somewhere (up to log2(n!) = 500,557 B).
Question: how much does the leader pay, and can that payment be refunded (bits-back / ANS set coding: the encoder
draws each next page from a distribution q the decoder can recompute afterwards, so the order carries Σ H(q) bits of
other payload), or cut by a better code?

Deliberately not assumed: that the order is free in the leader; that a good order must be deterministic; that the
archive must be one forward stream; that slot 09's conclusions about *which* order transfer to *how it is paid*.

## Measurements

**1. Where the order is paid (exact).** `partA_cost.py`, job 18426563. The leader codes, in part A of the metadata
block, one line per page in stream order: page id as a delta to its predecessor, then the revision id. The decompressor
sorts by page id, so the delta field is the only carrier of the order in archive9.

| item | bytes |
|---|---:|
| part A, 243,425 lines, whole | 658,968 |
| page-id-delta field (carries the order) | **192,565** |
| rest of part A (revision ids, restrictions) | 466,402 |
| page ids in sorted order (slot 09 typed model, 1.1 bits/page) | ~33,000 |
| **order cost in archive9** | **~160,000** |
| order residual in comp9 (landscape §2, counted once) | 40,694 |

By stream rank: ranks 0–60k (redirect block and early units, mostly id order) 22.7 KB; ranks 60k–180k
(embedding-ordered articles) **148.9 KB** = 9.9 bits/line; ranks 180k–243k (end classes sorted by descending id) 21.0 KB.

**2. The leader is near the bound for its clustering (exact).** In ranks 60k–180k, 105,481 of 120,000 deltas are
negative: the clusters are walked in descending page id, so the in-cluster order is free. Mean log2|gap| is 8.75
bits; the leader pays 10.58 bits per negative delta. A geometric-gap code needs about log2(mean gap) + 1.44 bits, so
the leader is within ~0.4–1 bit/line of the cost of the *partition of page ids into clusters*. Content cannot predict
that partition (page ids are creation numbers). A better id model is worth ≤ ~0.5 bit/line ≈ 7 KB.

**3. Bits-back cannot refund it (computed from exact refunds and slot 09's measured shuffle).**
* The in-cluster order is already free in ids. Randomising it refunds H(q), but the ids then cost about the same
  amount more, so the net is minus the content loss. Slot 09's 64-page block shuffle (job 18365230) cost
  **+0.160 % ± 0.045 %** of article cost ≈ 8.3 bits/page (7,478 pages, 29.9 M stream bytes), against a refund of
  log2(64!)/64 = 4.6 bits/page. Net −3.7 to −8.3 bits/page over ~110k ordered pages: **−51 to −114 KB**.
* Randomising the *cluster membership* of borderline pages refunds ≤ 1 bit per borderline page: ≤ 14 KB even if all
  110k pages were borderline.
* Mechanics checked on paper: a backward similarity chain (page i drawn among the unplaced pages with q ∝ exp(β
  sim(·, page i+1))) is LIFO-consistent with an ANS side stream; the side stream must be a payload whose coding does
  not depend on the order (e.g. the census metadata block coded by its own coder). Feasible, but there is nothing to
  refund.

**Verdict: dead. Total recoverable from the order family ≤ ~20–40 KB** (exact for the costs; judgement for the
bits-back bound, which relies on 09's unretrained shuffle).

## Side measurements (same dump, article zone 18.93–49.6 MB, 5,043,670 B coded)
* **Interwiki block** (`iw_cost.py`, job 18426576): 27,553 interwiki lines cost 43,151 B = **0.86 %** of the zone
  (~0.66 MB over the full stream, extrapolated). The language part `[xxJ` costs 2.54 bits/line. Lines whose foreign
  title equals the page title are already elided by the leader's title-repeat mark and cost 2.63 bits/line. The other
  16,761 lines cost 18.9 bits/line (foreign titles). Raw data (job 18426547): 680,643 interwiki links = 14.26 MB =
  1.43 % of enwik9, 36 % with the foreign title equal to the page title. A typed interwiki model has a ceiling of
  ≲ 50–100 KB. The transformer was trained on these very lines, and SEMCACHE sees similar articles. Not pursued.
* **Cost by byte class** (`classcost.py`, job 18426584): first byte of a dictionary code 20.4 % of bytes / **43.8 %**
  of cost (2.83 bits); code continuation bytes 16.5 % / 22.4 % (1.79); spelled lowercase 11.4 % / 12.9 %; spaces
  21.3 % / 3.3 % (0.205 bits); cap marks `@` 7.3 % / 2.6 %; link brackets 4.3 % / 2.3 %; digits 3.3 % / 3.6 %. The
  final coder is only 2–6 % below the transformer alone in every class. No side-structure hotspot is left.
* Calendar-block join (births/deaths in year/day pages keyed by date against earlier person articles): the leader
  pays ~6.7 bits for a seen link target (slot 14). A date-keyed join saves ≲ 5 bits on ≲ 50k entries ≈ ≲ 30 KB.
  Not measured (the calendar block is beyond the dump).

## What it would take to ship
Nothing worth shipping in this family.

## What I would try next (pointer for the lead; it is in retired slot 12's family, so I did not work on it)
**Lossless conditional coding of comp9's copy of the weights, using enwik9 as side information.** Slot 12 measured
*lossy* variants: comp9 rebuilds or fine-tunes the weights, which loses quality (≤ 52 % recovery). In this variant the
decoder's model is unchanged, bit for bit. Only comp9's copy of the container is coded differently. comp9 decodes its
own weights with the help of gradients that it computes on enwik9. For example, it codes the higher bit-planes first (plain, or predicted the
same way). For the LSB plane, it puts every weight at the midpoint of its two candidates, takes the gradient of the
loss on N tokens, predicts each LSB from sign(g), and codes the true LSB with |g| rank as context. comp9 saves Σ [H(bit) − H(bit | prediction)]. The archive copy stays as it
is. The ceiling is the whole comp9 copy, 3.74 MB. If the prediction is right 70 % of the time on the LSB plane, the
saving is ~0.12 bit × 8.9 M weights ≈ 130 KB. At 85 % it is ~430 KB. Higher planes and OBQ-style sequential updates
could add more. Budget: comp9 has ~5.3 h of spare time (~11 h with teacher-forced batching, slot 12), i.e. one
gradient pass over ~5–20 M rows (slot 12's one-core throughput). Float determinism across machines matters here,
because comp9 must reproduce the gradients the offline encoder used, so the gradient pass must be integer or
deterministic fp. **Cheapest falsifier (CPU, a few core-hours):** decode the container (slot 03's tools) into the
PyTorch model (slot 01/12 code), compute the midpoint gradient for the LSB plane on 1–5 M tokens of the training
package, and measure the agreement and the conditional entropy per tensor. If the agreement is ≤ 55 %, kill it.
