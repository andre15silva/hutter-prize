# Slot 85 (fresh explorer, 2026-12-04, CPU only): the spelled-word tail and a language-of-origin letter model — DEAD

## What
Words outside the leader's dictionary are spelled letter by letter. Many of the first occurrences are proper names
from other languages. Speech systems (grapheme-to-phoneme) and transliteration systems model such strings with a
**language-of-origin** variable, so the idea was a zero-byte online letter model conditioned on the document's
language class, mixed in on spelled letters. My first pick (explicit COPY(len) references for long repeats, from
version-control and genome delta coding) collided with slot 84 and was withdrawn.

## How it was measured
`harness/explore85/langlet.py` on branch `exp/85-spelled-tail`. Job 18593346, 1 core, 132 s. Result:
`harness/explore85/langlet-18593346.json` (also `$HP_WORK/runs/85-spelled/full.{json,npz}`).
* Data: the coder stream (`runs/45-headroom/stream_full.bin`, checked equal to the dump bytes), slot 09's exact
  per-byte dump (`runs/09-dump10/09-dump/l1_dump.bin`), page table `pkg/neif2-full/pkg/seiten.tsv`.
* Spelled word = maximal run of a–z letters or escaped raw UTF-8 bytes (`0x0C X`), at least 2 symbols. The word type
  comes from the byte in front: case mark (name), dictionary code (suffix), other. Evaluation is on the article zone
  18.93–49.6 MB. All models learn online from byte 0.
* **A**: Witten–Bell interpolated letter model, orders 0–4 inside the word, start symbol typed by word type.
* **B**: Bayesian fixed-share mixture of A and a label-conditional chain backed off to A. The label is an **oracle**:
  k-means (K = 8, 32) of pages by the letter-bigram profile of their spelled words, leaving the current word out. It
  sees the rest of the page, including later words, so B bounds any causal document-level language context from above.
* Stage 2: per-letter linear Bayes mixture (4 weights by position in the word) of the coder's exact probability of the
  true byte with A, or with B. Letter 0 is excluded, because the decoder does not know that a spelled word starts
  there. In a first smoke run, letter 0 was included, and it produced a false gain.

## Numbers (article zone, 5,043.7 KB coded)
| set | words | coder | transformer alone | A (standalone) | B, K=8 (oracle) | B, K=32 |
|---|---:|---:|---:|---:|---:|---:|
| first occurrences | 101,409 | 303.3 KB | 306.0 KB | 446.8 KB | 439.7 KB | 441.1 KB |
| repeats | 546,485 | 341.2 KB | 382.6 KB | 1,071.8 KB | 1,005.3 KB | 991.5 KB |

* **Stage 1 (pre-registered kill line G ≥ 33.9 KB):** G = A − B on first occurrences = **7.1 KB** (K = 8) and 5.7 KB
  (K = 32). That is 2.3 % of the coder's cost on these words. Scaled ×17.7 to S and ×0.5 for pass-through, it is
  ≈ 63 KB (≈ 126 KB without the halving), under the 0.3 MB line. **Dead.** The larger repeat "gain" comes from the
  label acting as a page cache, which the coder already has (the coder is 3× cheaper than A on repeats).
* **Stage 2:** the oracle language class adds **0.00 KB** over A when mixed with the coder (both K). A itself adds
  0.1 KB on first-occurrence letters and loses 0.5 KB on repeats. Slot 17 found this kind of linear screen ~10× less
  sensitive than real mixing. Even ×10, this is ≤ 1 KB in the zone, i.e. ≤ 20 KB of S.
* Why: the transformer is in-sample on these very names. It is 47 % cheaper than a 4th-order letter model on first
  occurrences, and it already conditions on the article's language cues. What a language label tells a weak model,
  the coder already knows.

Side checks:
* Forced UTF-8 escape bytes: the 58,232 escapes after a lead byte cost 0 bits.
* All escapes together cost 8.6 KB of the zone, the escaped payload bytes 15.2 KB.

## Other families on my list (each with a ceiling; dead by reading or by count)
| family | source | verdict |
|---|---|---|
| COPY(len) for long repeats | VCS / genome delta | slot 84 |
| dynamic dictionary for repeated novel words | LZW / XWRT | coder already copies (slot 75's count; 82's completion count ≈ 0) |
| second-order (Kalman / online-Newton) mixer updates | control theory | mixer slack ≈ 0 (slot 45) |
| train-time linear over-parameterisation (RepVGG / ExpandNets) | vision model compression | lit review 41: parent gains survive QAT at ~20 %, and the collapsed layer still needs a full QAT |
| junk-data knowledge-capacity masking | Allen-Zhu, Physics of LMs 3.3 | slot 09 bounds the training effort that can be redirected at ~3 %, ≤ 0.05–0.2 MB |
| data-free warm-up of the CPU learners | zero-shot KD | slot 11 G, slot 83 killed |
| check digits and unit conversions | ECC | ≤ 30 KB (slot 10) |
| Belady-optimal eviction hints for caches | OS caching | memory is worth ≤ 35 KB per GiB (slot 16) |
| bits-back per-document latent | BB-ANS | slot 17's free-bits signal is ~25 bits per document (≤ 0.27 MB ideal). The decoder would also have to run the posterior fit per document, which is impossible in time |

## What it would take to ship
Nothing; dead.

## What I would try next
No CPU-only family on my list reaches 0.3 MB. Every pocket of side structure has now been counted on the exact dump:
spelled words, repeats, metadata, numbers, Unicode, markup and templates. What is left sits in prose and word choice,
which is the transformer's job, so it needs training (GPU).
