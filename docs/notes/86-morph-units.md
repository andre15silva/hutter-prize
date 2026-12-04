# Slot 86 (fresh explorer, 2026-12-04, CPU only): morphology-factored word units — DEAD

Branch `exp/86-morph-units@038b0cc` (worktree `$HP_WORK/wt/86`), scripts `harness/explore86/`, evidence `$HP_WORK/runs/86/`.
Log entries 2026-12-04T17:40Z, 18:30Z, 19:20Z and the final one in `board/log.md`. CPU ≈ 36 core-h (account
berzelius-2026-371), no GPU.

## What
The lens was the split between preprocessing and the models. The word transform gives every word form its own
dictionary code, so "govern", "governs", "governed" and "governing" are unrelated units (english.dic positions 14450 /
… / 12011 …; government 1553, governments 3484). The leader's transform has no morphology; the only sub-word rule is
the ≥ 7-letter dictionary prefix for out-of-dictionary words. Weight bytes are the binding resource (slot 83: hours do not
limit S), so the hypothesis was: write an inflected form as code(stem) + one inflection symbol. Every form would then
train its lemma's unit, the model would need less capacity per word, and the extra rows would be paid with free hours.
The transform is a bijection on the stream: the inflection symbols are new and occur nowhere else, and decoding is
apply(stem, rule).

Rule engine `morph.py`. Inflectional rules: s, es, y→ies, ed, e+d, y→ied, doubled consonant+ed, ing, e-drop+ing,
doubled+ing, er, e+r, est, y→iest, y→ier. The stem must be a dictionary word of ≥ 3 letters. Among candidate stems,
the most frequent one is chosen. 12,826 of 54,857 dictionary words factor; with derivational suffixes as well, 16,062.

## Measurements
**(b) Exact count (job 18593480), passed.** Data: slot 24's ship L1 dump, article zone 18.93–149.82 MB, 23.70 MB coded.
* Inflected forms: 4.01 M words, final coder 3.30 MB = **13.9 % of the zone's bits**, 6.6 bits per form. Full stream
  ≈ 11–12 MB. Kill line 5 MB.
* With derivational suffixes: 17.7 %.
* Factoring adds 40 % rows on these words, +2.9 % of all rows (≈ +0.8 h).

**(c) One-sided CPU proxy, killed.** Slot 55's byte transformer, trained in-sample on rows 20 M+ of `ppmd-bytes`.
Both arms cover the same text with equal epochs over the text, so the morph arm takes 2.6 % more steps. No PPMd prior.

| proxy | arm | in-sample Δ total bits vs orig | held-out Δ | Δ on factored words | jobs |
|---|---|---:|---:|---:|---|
| d128 L4 (0.91 M), 4 M rows, 10 ep | stem + inflection | **+0.26 % / +1.10 %** (s1/s2) | +0.45 / +1.34 % | +8.7 % | 18593492/93/95/96 |
| d128 L4 | inflection marker first, then stem | **+0.18 % / +0.39 %** | +0.30 / +0.58 % | +4.8 % | 18593695/96 |
| d256 L6 (4.8 M), 2 M rows, 8 ep, lr 1e-3, clip 1 | stem + inflection | **+0.79 %** | +1.34 % | +13.5 % | 18593494/97 |

Paired noise is ≈ ±0.3–0.5 % (slot 52). Pre-registered kill: morph must be < 0 at d128 and ≤ −0.45 % at d256. Every
arm is worse than the original at both sizes.

## Reading
* The words themselves get more expensive: +5 to +14 %. Rows elsewhere get a little cheaper (−0.9 % at d128, the same
  extra-compute effect as slot 55), which is not enough to make up for it.
* The loss grows with model size (d128 +0.68 % mean, d256 +0.79 %; on the factored words +8.7 % → +13.5 %). A small
  from-scratch proxy should flatter a statistics-sharing design, so this is the direction that kills the family.
* Putting the inflection first (syntax, then lemma) halves the loss but does not reverse it.
* Same pattern as slots 34, 52 and 55. Once a byte-level transformer has seen enough data, a whole-form code is a better
  unit than any composition of shared pieces: letters (55), code rows (34), and now lemma + inflection. The current
  dictionary inventory is close to right for the network.
* Implied S: −0.3 to −0.8 % of transformer bits ⇒ ≈ −0.19 to −0.52 MB at 0.77 pass-through, plus ≈ −0.07 MB for the
  +0.8 h.

## Rest of my list (written before reading; each dead by count or reading)
| family | verdict |
|---|---|
| non-ASCII / script-aware units, HTML entities | enwik9 has 4.38 MB of bytes ≥ 0x80. Slot 85: escapes + payload cost 23.8 KB in a 5 MB zone, ≈ 0.4 MB total in S, so 0.3 MB would need ~75 % off. Dead |
| subword pieces for the out-of-dictionary tail | the 55/70 gap is ≤ 0.2 MB, and this slot shows shared pieces lose to whole units. Dead |
| zero-byte online word-level neural model bought with hours | slots 54/17 (new CPU word contexts ≈ 0), 83 (hours do not limit S). Dead |
| skeleton-first order, bits-back over tokenisations, prose/markup specialist split | 59/10, 11, 10. Dead |
| definitional-article-first order | inside 09/30's order family |
| decoder-side data-driven dequantisation | 12/07 |

## If anyone reopens it
Only a different kind of sharing could change this, one that does not add a row: an input-side feature (the lemma's
embedding added to the form's code embedding) with the output units unchanged. Slot 27 already found that all
embedding-type tables are only 76 KB of the container, and slot 52's prior result suggests PPMd would absorb most of the
gain. I would not spend on it.
