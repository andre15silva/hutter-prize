# Slot 85 (fresh explorer, Dec 4, CPU-only): the spelled-word tail — novel names coded with a language-of-origin model

**Collision note.** My first pick (written before reading the slots) was "VCS/genome delta coding: explicit COPY(len)
instructions for long verbatim repeats". Slot 84 (`84-repeat-residual.md`) claimed it the same day; lower slot wins.
While choosing a replacement I read the slot files, slot 30's byte-class table and slot 09's dump format (facts only).

## Approach (family claimed)
Words that are not in the leader's dictionary are spelled letter by letter. Measured on slot 09's exact per-byte dump
(article zone 18.93–49.6 MB, 5,042 KB coded; my script, see `docs/notes/85-spelled-tail.md` when written):

| spelled word (≥ 2 lowercase letters) | occurrences | coder cost | share of zone | bits/word |
|---|---:|---:|---:|---:|
| first occurrence in the file | 93,259 | 281 KB | 5.58 % | 24.1 |
| repeat, last seen > 30 KB earlier | 182,369 | 221 KB | 4.38 % | 9.7 |
| repeat, last seen ≤ 30 KB earlier | 357,090 | 116 KB | 2.30 % | 2.6 |

The CPU models add nothing on first occurrences (transformer alone 24.3 bits/word, final 24.1). Most novel words are
proper names from many languages (Polish, Japanese, Hungarian, Arabic ...). Speech and transliteration systems
(grapheme-to-phoneme, language ID) model such strings with a **language-of-origin** variable: letter statistics
differ sharply between languages, and the language is predictable from the document (a Polish footballer's article
has Polish names). The idea: a zero-byte, online CPU letter model whose context includes an inferred language class
(from the novel words seen so far in the document and the current word's prefix), mixed in on spelled letters.

**Ceiling arithmetic.** First occurrences ≈ 5.6 % of article cost; over the whole stream (share falls as the file
grows) ≈ 3–4 MB; with the far repeats ≈ 6–7 MB. 0.3 MB of S needs ≈ 8–10 % off first occurrences, or ≈ 4–5 % off
the whole tail. Gains on hard bytes pass on at ≈ 0.5 (prompt), so a standalone gain must be ≈ 2× that.

## What I deliberately do not assume
* that the transformer's in-context state already knows the document's language of origin for names;
* that the CPU models' failure to help on novel words (24.3 → 24.1 bits) means no CPU model can;
* that a language variable must be shipped (it can be inferred online from decoded text, zero bytes).

## Falsifying experiment (≤ 10 % of budget, CPU, on the existing dump + stream)
Online letter models over the spelled words of the stream (zero bytes, causal): (A) order-k letter context only;
(B) the same plus an online-inferred language class. Kill line: if (B) − (A) on first-occurrence and far-repeat
letters, extrapolated to the full stream and halved for pass-through, is < 0.3 MB, the family is dead. Only if it
survives: mix (B) into the coder's exact per-byte probability from the dump (linear/Bayesian mix on the true byte,
a lower bound on logistic mixing) and require ≥ 0.3 MB extrapolated.

## Untried families (my list; ceilings in S)
1. Long repeats as COPY(len) references — taken by slot 84.
2. (this) spelled-word tail with a language-of-origin model — optimistic 0.3–0.4 MB, prior low.
3. Dynamic dictionary for repeated novel words (LZW/XWRT): far-repeat letters after the 2nd cost 63 KB/zone; with
   slot 55's 5–6 % spelled-vs-code gap ≤ 0.2 MB. Folded into 2 as a sub-test (whole-word recency cache).
4. Kalman / online-Newton (second-order) mixer updates (control theory): slot 45 measured mixer slack ≈ 0. Dead by reading.
5. Train-time linear over-parameterisation collapsing to the shipped shapes (RepVGG / ExpandNets): zero bytes and time,
   ceiling unknown (0–0.5 MB), GPU-only (ladder ≈ 1 GPU-h).
6. Junk-data knowledge-capacity effect (Allen-Zhu, Physics of LMs 3.3): mask unlearnable tokens in training; slot 09
   bounds redirectable training effort at ~3 % → ≤ 0.05–0.2 MB.
7. Data-free warm-up of the CPU learners on transformer samples: slot 11's cold-start negative (and slot 83). Dead.
8. Check digits / unit conversions (ISBN mod 11, "100 km (62 mi)"): ≤ 30 KB (slot 10 covers derivable numbers).
9. Belady-optimal eviction hints for SEMCACHE / hash tables (OS caching): memory is worth ≤ 35 KB/GiB (slot 16) → ≤ 70 KB.
10. Bits-back coded per-document latent: slot 17 measured ≈ 0 before refunds; ≤ 0.25 MB.

## 2026-12-04T14:35Z — status: KILLED (job 18593346); slot retired
Oracle document-language class gains 7.1 KB on first occurrences (kill line 33.9 KB) and 0.00 KB once mixed with the
coder. The rest of the list is dead by reading. Details: `docs/notes/85-spelled-tail.md`.
