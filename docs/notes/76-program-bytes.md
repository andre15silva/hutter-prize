# Slot 76 (fresh explorer): program bytes, then cross-page list items — both below the bar

Branch `exp/76-list-items` (worktree `$HP_WORK/wt/76`), code `harness/slot76/list_items.py`, evidence `$HP_WORK/runs/76/`.
Compute: ≈ 0.3 CPU core-h (job 18484717). No GPU.

## Family 1 — non-weight program bytes (killed by reading)
From the prompt's facts, comp9 − container = 298 KB, so ≈ 0.5–0.6 MB of S looked like code. Claimed with the kill line
"< 300 KB of non-weight bytes in both programs, or a first prototype < 50 KB". Slot 11 had already measured it exactly
(`docs/notes/11-round2.md` §C): programs in S 395,323 B (comp9 211,438 = stub + packed image; decompressor 183,885);
comp9's other non-container bytes are the dictionary hints (45,782) and the order residual (40,703), counted once.
The entry's packer beats paq8px -12L by 1.3–1.8 %; -Os on every group saves 16 KB; encoder-only code is already cut out
of the decompressor; tables that are statistics of enwik9 are already derived at run time (slot 12, tier 1 = 0).
What is left is code for components that each buy far more than twice their packed size. Ceiling ≤ ~30 KB.

Also killed by reading before claiming:
* **Weights counted once.** hrules.htm (fetched 2026-11-26): S = |comp9| + |archive9|; in the relaxation,
  S = |comp9a| + 2·|decomp9| + |archive9.bhm|, and the 2× drops to 1× only when comp9a = decomp9, i.e. the program
  (with its weights) still counts twice. Source zips are allowed but still carry the weights.
* **comp9 regenerates the weights from enwik9.** One core for ~20 h is ≈ 0.15 epoch of a 9.3 M model; slot 12 measured
  the best case (fine-tune a cheaper shipped copy) at ≤ 52 % recovery against 89 % needed.

## Family 2 — cross-page list items (killed by exact count)
**Idea.** List lines ("*"/"#") whose first non-date link targets an article the decoder has already decoded (calendar
births/deaths, disambiguation entries, "List of" pages, in-article lists) carry a description that paraphrases that
article's lead ("[[Sigmund Freud]], Austrian psychiatrist (d. 1939)"). A forward-link row block (the target's lead,
fed after the link, zero bytes) or a typed CPU model could make those descriptions cheap. The leader's link context is
backward (snippets of earlier pages linking to the *current* page, at its start), so this direction was not in place.

**Measurement** (job 18484717, `list_items.py`, enwik9 + the leader's order `runs/e09/order_leader.txt`; redirects
resolved, date/year links skipped):

| zone of the list page | list lines | covered (target coded earlier) | covered line bytes | bytes after the link | target coded later |
|---|---:|---:|---:|---:|---:|
| articles | 2,941,884 | 126,491 | 10.67 MB | 5.86 MB | 123,791 |
| calendar pages | 115,415 | 16,896 | 1.64 MB | 1.05 MB | 22,360 |
| "List of" pages | 303,095 | 29,575 | 1.66 MB | 0.84 MB | 27,603 |
| disambiguation | 121,031 | 11,035 | 0.84 MB | 0.49 MB | 12,666 |
| other namespaces | 78,536 | 2,989 | 0.28 MB | 0.13 MB | 3,511 |

Original-text bytes; the stream is ≈ 0.5× that, coded at ≈ 1.2 bits/byte, so covered lines are ≈ 1.1 MB of payload and
their descriptions ≈ 0.6 MB. Calendar: only 7,989 covered entries have the page's date in the target's first 800 B.

**Reading.** Halving every covered description (optimistic) is ≈ 0.3 MB gross, before the rows' run time (≈ 6–11 M
fed rows, 0.3–0.9 h) and before what link context, SEMCACHE and the match model already take. Realistic 10–25 %:
0.06–0.15 MB. It is also a new inserted-row class, which slot 54 found costs −0.12 bits/row until retrained.
The calendar block, the case I expected to be largest, is ≤ 30 KB. Below the bar.

## Other families on my list (written before reading the board), with status
| family | ceiling (my arithmetic) | status |
|---|---|---|
| zero-byte online-trained second neural model, bought with freed hours | ≤ 0.2 MB (dyneval ≤ 15 KB/h; prequential 80–325 core-h/pass) | dead by reading (07, 54, 41-litreview) |
| exact teacher-forced batched encoder, freeing compressor-only hours | enabler only: batching ×0.76 (slot 08), encoder-only buyers (side info, ship-once) measured ≈ 0 / negative (11, 12, 17, 21) | dead by reading |
| coding the raw text instead of the transformed stream (CM in its native regime) | the whole CPU stack is −3.4 % over the transformer (≈ 2.9 MB); a 10 % better CM share is ≤ 0.3 MB and the dictionary transform helps CMs | dead by arithmetic |
| skeleton-first / bidirectional coding order inside a page | chain-rule-limited; slot 59 measured the closest case negative | dead by reading (10, 54, 59) |
| infini-gram over the decoded history on the temp disk | PPMd (orders 8–25, 14 GB paged) + two match channels already cover it | ≤ 0.1 MB |
| case marks after the word instead of before | case marks 3.1 % of article bits; chain rule ⇒ ≤ ~0.1 MB | below bar, not run |
| wikitable transposition (column-major) for the transformer | tables 1.38 MB of payload; cell above is within the 2,048 window; CM already uses it | ≤ 0.15 MB |

## What I would try next
Nothing on this list clears 0.3 MB. The one structural observation worth keeping: the board's buyers of hours top out
near 40 KB/h while inserted context rows of the *right* kind (heading reminders ≈ 620 KB/h, page rows > 300 KB/h,
link context ≈ 90–200 KB/h) are worth far more per hour but are volume-limited. A retrained search for a *high-volume*
row class (≥ 30 M rows at ≥ 0.05 bits/row) is the only zero-byte buyer that could absorb the ≈ 10 freeable hours; my
forward-link lead rows are one such class and their volume is too small outside prose links.
