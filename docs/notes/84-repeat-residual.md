# Slot 84 (fresh explorer, CPU only): where the coder still pays for what it has already seen — three families, all dead

Branch `exp/84-repeat-residual` (worktree `$HP_WORK/wt/84`), scripts in `harness/explore84/`. Evidence in `$HP_WORK/runs/84/`.
Data: slot 24's per-byte L1 dump of the shipped build (`runs/24-slope/ship/l1_dump.bin`: for every stream byte of
0–149.8 MB the final, transformer, fxcm and PPMd bits of the coded byte, plus the match channel's byte and length field)
and the rebuilt coder stream (`runs/45-headroom/stream_full.bin`). All numbers below are over the article stream
18.93–149.82 MB (130.9 M bytes, 23.70 MB coded) unless marked as a sample. CPU: job 18593326 (4 cores, < 1 min),
job 18593335 (1 core), a few minutes on the login node. No GPU.

## The lens
Find the bytes on which the whole system pays many bits although the decoder has already seen what they say, and ask
what structural change would remove that cost. "Already seen" has three exact, cheap tests on the dump: bytes inside long
repeats of earlier text, spelled words that occurred before as whole words, and template field values that occurred
before under the same field.

## Families written down before reading the main line (ceilings were guesses then)
| # | family | guess | status |
|---|---|---|---|
| 1 | long repeats coded as (offset, length) references ahead of the models (genome / srep-style dedup) | 0.2–1.5 MB | claimed; fix dead by reading (slots 18, 14), residual measured: dead |
| 2 | first-occurrence and repeated spelled words (recall of earlier spelled runs; language-aware spelling) | 0.2–0.4 MB | measured: ≈ 70 KB, dead |
| 3 | surprise-regime (burst) context for the final mixer | < 0.1 MB | dead by reading (slot 11's byte mix with previous-cost contexts: −0.002 %) |
| 4 | hard-token second model bought with freed hours | 0.3–0.7 MB gross | dead by reading (slots 26, 53: diversity lives in weights, which cost twice) |
| 5 | encoder-chosen parse / bits-back over tokenisations | ≈ 0 | dead by reading (slot 11) |
| 6 | template field values keyed by (template, field) | 0.1–0.3 MB | measured: ≈ 0, dead |
| 7 | mixer-harm audit | small | dead by reading (slot 45) |

## 1. Inside long repeats (claimed family)
`matchcensus.py`: final bits by the dump's match-length field, split into rows where the match byte is right (hit) or
wrong (miss).

| match-length field | bytes | final bits | miss rate | coder bits/byte | h(miss rate) |
|---|---:|---:|---:|---:|---:|
| 0–31 | 81.2 % | 91.6 % | 0.724 | 1.633 | – |
| 32–63 | 9.3 % | 5.5 % | 0.258 | 0.854 | 0.824 |
| 64–127 | 5.3 % | 2.1 % | 0.171 | 0.571 | 0.659 |
| 128–254 | 2.4 % | 0.6 % | 0.105 | 0.379 | 0.485 |
| 255 | 1.7 % | 0.2 % | 0.041 | 0.170 | 0.245 |
| all ≥ 32 | 18.8 % | 8.4 % | 0.194 | 0.651 | 0.710 |

* 86 % of the bits inside long matches are paid on the miss rows: the cost of a repeat is where it ends, not its body
  (hits cost 0.03–0.12 bits).
* A reference code must say where each copy ends. Even with a context-free length code that is h(miss rate) per byte,
  before the offsets and the diverging bytes. The coder pays **less than that in total** in every band from 64 up, and
  in the 32–63 band it pays 0.854 against a reference floor of 0.824 + 0.258 × (≥ 1 bit for the diverging byte).
  References cannot win. The transformer and the leader's match recovery already price where copies diverge.
* Kill line (slot file): residual minus reference cost < 0.3 MB. Residual ≤ 0. **Dead.**

Side checks of the same lens, both reproducing slot 14 §3 on the full range: bytes 16–256 from a page start cost
0.8–1.3 bits/byte against 1.4–1.5 in page bodies (no cold-start excess; `posprof.py`); per-page rates are tight (99 % of
bits in pages ≤ 2.03 bits/byte; `perpage.py`). Bits per byte by cost: half of all bytes cost < 0.1 bit; the 12 % of bytes
that cost ≥ 4 bits carry 58 % of the bits (10 M-byte sample); no heavy tail (bytes > 12 bits: 1.8 % of bits).

## 2. Spelled words seen before (family 2)
`spellrecall.py`: maximal a–z runs of the coder stream (spelled words and suffixes), history from stream byte 0. Coder
cost of a run = final bits of its letters and its terminator. Side model: causal frequency model over earlier runs,
P(w) = c_w / (runs + types). Achievable per-string Bayesian mixture −log2(w 2^−a + (1−w) 2^−b) (slot 14's method).

| | runs | coder bits / run | coder total |
|---|---:|---:|---:|
| seen before | 3,051,321 | 5.19 | 1.98 MB |
| new | 354,309 | 24.65 | 1.09 MB |

* The recall model pays 13.25 bits per seen run. Best fixed-w mixture −19.7 KB (w = 0.02), oracle bound 137 KB, both on
  this 27 % of the article stream: ≈ −70 KB and ≈ 0.5 MB (unreachable) over all of it.
* Refinement with a recency bonus and a weight per bucket of (recall-model bits, run length), hindsight and causal: see §2b.
* New runs (first-occurrence names, foreign words, URL fragments) cost ≈ 3 bits per letter and carry 36 % of spelled-run
  bits. Nothing seen earlier predicts them; the transformer is already the best expert on them (slot 45: tf 1.55–1.67
  bits/byte vs fxcm 1.9–2.0 and PPMd 2.8 on that class).

## 2b. Refinement (job 18593335, `spellrecall2.py`)
Recency bonus (P ∝ c_w + 0.5 if seen in the last 65,536 runs) and a separate weight per bucket of (recall-model bits,
run length). The bucket is a property of the outcome string, so a per-bucket weight is not a valid causal code; it is
used only as an optimistic bound. Summed best savings over buckets on seen runs: **24.6 KB** (hindsight), before the
−log2(1−w) every new run pays (≈ 1.3 KB at w = 0.02). Causal follow-the-leader with my (bad) rule for new runs: +34 KB.
Upper bound over the article stream: ≈ 24 KB × 3.7 ≈ **≤ 90 KB**, against the fixed-w ≈ 70 KB. Still far below 0.3 MB,
before run time and code. Three attempts on this family's estimate (70 → ≤ 90 KB bound) do not reach the bar: closed.

## 3. Template field values seen before (family 6)
`fieldrecall.py`: one-line `| field = value` lines inside `{{…}}`, recall keyed by (template, field) and backed off to
field. 57,701 values, 85.4 KB coded (11.8 bits/value). The 29,823 values seen before cost the coder **1.55 bits** each
(recall model 3.45). Best mixture +296 B (worse), oracle 553 B. **Dead.**

## Reading
Across repeats, words and field values the leader is near-free on everything the decoder has already seen. Its bits are
spent on novelty: where a copy diverges, first-occurrence names (≈ 3 bits/letter), new values, and word choice (the
12 % of bytes above 4 bits). The CPU-side recall lens has no 0.3 MB left; slot 14 reached the same conclusion from link
targets. Novelty is paid only through the transformer's priors, i.e. bytes of weights, which is the main line's lever.

## What I would try next
Nothing in these families. The only nonzero item, a string-level recall expert for spelled words, is ≈ 70 KB before its
run time and code (×2) — below the bar; it could ride along with a final-stage change if one is ever built.
