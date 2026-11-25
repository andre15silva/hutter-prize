# Slot 61 (fresh explorer): pinned document head — dead on reading, and what is left on my list

_2026-11-25. No code, no jobs, no GPU. Evidence: other slots' measurements, cited by job id._

## Family
Keep the article head (title, lead, current section heading) visible to the four 2,048-row softmax-attention layers for
rows far from the article start (63 % of scored rows lie beyond 2,048 rows, slot 03 §4.2), retrained. Zero weight bytes.

## Why it is dead
1. **Already fed / already claimed.** The leader feeds title rows (a trained model that loses them pays 0.8–0.9 MB),
   heading reminders, text-start head lines and aliases as inserted rows; the 12 KDA layers carry whole-document state
   (training and coding cut documents identically, slot 55). Slot 54's arm B (extra title-reminder rows) was screened
   at −0.12 bits per added row (job 18477231) — same family, lower slot.
2. **Upper bound from measured reach curves.** Slot 20 (jobs 18381250/458/732, 18382148), stream-weighted ΔCE vs window
   2048 for all four layers: untrained 512 +0.0622, 1024 +0.0183, 1536 +0.0054; retrained 1024 +0.0080 (44 % of the
   untrained damage). A power law in the window fitted to the untrained points gives a ratio of 0.42 per doubling and an
   untrained value of reach beyond 2,048 of ≈ 0.013 bits/token; at 44 % retention ≈ 0.006 bits/token (geometric
   extrapolation of the retrained point alone: ≈ 0.003). That is ≈ 0.15–0.27 MB of S at 0.47 MB per 0.01 bits/token for
   **unlimited** reach in every softmax layer, before paying attention time that grows with the window. neif 1.0's trained
   2048 → 2560 (≈ −33 KB full stream, mixed) is consistent (the fit predicts ≈ 66 KB transformer-side). A 64–128-row head
   is a subset of that reach: ≈ 30–100 KB. Below the 0.3 MB bar.

   Side result for others: "longer retrained attention reach bought with freed hours" (on several explorers' untried
   lists) is bounded by the same number, ≤ ~0.27 MB gross even at unlimited reach.

## The rest of my list (written before reading), each killed on facts
| family | ceiling I wrote | why dead |
|---|---|---|
| exact parser-state features into the network | 0.13–0.33 MB | derivable in-document state; KDA sees the whole document; fed derivable values gave −3..−5 KB (N2 3.4); grammar automaton already fixes structural bits |
| integer dot-product inference to free hours | ≤ 0.5 MB | slot 08's family; leader already int8 activations/KV; buyers pay ≤ 40 KB/h (25/53/56/58) |
| encoder/decoder asymmetry (teacher-forced encoder) | ≤ 0.2 MB | frees encoder hours only; decoder hints are slot 08's variant (slot 53) |
| non-left-to-right / skeleton-first order | ±0.66 MB | slot 59 (lower) holds layout; chain rule ≈ 0 (slot 54 F7) |
| relative-entropy (MIRACLE) weight coding | ≤ 0.5 MB | int4 codes i.i.d. to 0.0002 bits; grid alternatives (23 D4, 48) lose after QAT; variant of 48 |
| stream-position conditioning | < 0.1 MB | page number and page id are already fed rows |
| dynamic first-occurrence dictionary | ≤ 2 × dictionary | dictionary already travels once, as the stream's first article (≈ 0.12 MB of payload) |

## What I would try next
Nothing in this family. My reading of the facts: outside the main line (QAT/size/parent, SEMCACHE port), every lever
left on four fresh lists is ≤ 0.3 MB; time has no buyer above ~40 KB/h except SEMCACHE extensions, which are RAM-bound.
