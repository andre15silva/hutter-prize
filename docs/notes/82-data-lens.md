# Slot 82 (fresh explorer, Dec 4, CPU only): the data itself — exact structure left in enwik9 — NEGATIVE

**Question.** Which regularities in enwik9 does no component model explicitly, and could be computed exactly from the
data instead of learned? Everything below is measured on slot 09's exact per-byte dump of the leader's coder
(`runs/09-dump10/09-dump/l1_dump.bin`: final cost of every stream byte, first 49.6 MB of the coder stream). The article
zone 18.93–49.6 MB costs 5,043.7 KB; full-file numbers are zone × 17.7 (S share), which is crude but adequate for
kill lines. Code: branch `exp/82-data-lens`, `harness/slot82/`; outputs `$HP_WORK/runs/82/`.

## 1. First pick (withdrawn): revision metadata relations
revid ↔ timestamp (ids are allocated in time order), user name ↔ id. Slot 09 owns it and measured it: the leader's
`metablock` / `timestamp_algebra` already code the block relationally (1.07–1.12 MB). The leader also has a census block
with ridge/kNN number prediction, a redirect table, ISBN check digits, computed values, comment transforms.
**The data has already been engineered hard upstream.**

## 2. Data-lens screens (all exact, login node, < 1 min each)
| regularity | measurement | ceiling in S |
|---|---|---|
| alphabetically sorted list runs | first 100 MB of enwik9: 54,240 of 218,460 list items in sorted runs ≥ 4 (mean 6.9); Σ log2 n! = 13.8 KB; first-letter saving if the coder ignored order 6.7 KB | ≤ 0.14 MB (full order information); realistic ≪ |
| numeric progressions (k-th number of a line = previous line's +1 / same / constant delta; previous number in line +1) | 84 k hits costing 17.8 KB of the zone (numbers overall 3.6 % of zone bits) | ≤ 0.32 MB if hits became free; ≈ 0.1 MB realistic |
| infobox schema (`Q name M value`) | field names 1.0 KB; values equal to an earlier value of the same field 1.7 KB | ≤ 48 KB |
| completion of previously seen out-of-dictionary words | cost after the prefix becomes unique among seen words: 1.5 KB | ≈ 0 |

Where the bits are (zone): list lines (`*`, `#`) ≈ 24 % of bits, prose paragraphs most of the rest. Out-of-dictionary
("spelled") words: first occurrences 281 KB (24.2 bits/word); repeats at distance ≥ 1 MB still 13.4 bits/word
(101.7 KB), 64 KB–1 MB 8.8 bits/word (83.5 KB), < 64 KB ≈ 2–6 bits/word. All repeat cost sits *before* the unique
prefix point: it is the choice of which earlier word, not spelling.

## 3. Claimed family: zero-byte online trigger (co-occurrence) model for long-range lexical recall
Rosenfeld-style trigger LM learned online from the stream (exact counts, nothing shipped): for each spelled word w,
p_t(w) = Σ_u a_u · c(u→w)/T(u) / Σ_u a_u over the distinct rare tokens u (count ≤ R) in the last W tokens, a_u =
T/(T+1); counts updated causally after each word. Mixed at word level with the coder's exact word probability
2^−cost; mixing weight per evidence bucket fitted on the first half of the zone's 494,001 spelled words, scored on
the second half (247,001 words, 303.5 KB of coder cost). This is optimistic: it treats "a spelled word starts here"
as known, which the coder actually pays for in the first byte.

| W tokens | R (trigger max count) | distinct pairs | held-out saving | ⇒ S |
|---:|---:|---:|---:|---:|
| 200 | 100 | 29 M | 1.05 KB | 0.037 MB |
| 400 | 30 | 44 M | 0.91 KB | 0.032 MB |
| 400 | 300 | 62 M | 1.18 KB | 0.042 MB |
| 1000 | 300 | 136 M | 1.19 KB | 0.042 MB |

Far repeats (≥ 64 KB) gain 1.1 of their 110 KB. Fitted weights stay at 0.01–0.05. A unigram over seen spelled words
gets weight 0. Even a per-word oracle choice between the coder and a 50/50 mixture is only 7.9–9.4 KB held-out
(≈ 0.3 MB, unattainable). **Kill line (pre-registered: < 0.1 MB) hit: dead.** The far-recall cost belongs to words
that are surprising in their context. The leader's article order, SEMCACHE and the transformer already take what
co-occurrence knows. (A first version with a saturated count-min table showed a 4.5 MB "gain" from collisions
breaking normalisation. With exact counts it vanished, so check normalisation before trusting such a number.)

## Reading for the project
At the 0.3 MB bar, the **exact/structural content of enwik9 is exhausted**. Every regularity I could name is either
coded by a dedicated upstream block already (metadata, census, redirects, ISBNs, computed values) or costs < 50 KB.
Or, like long-range recall, the residual is semantic choice that a zero-byte statistical model does not
predict better than the existing stack. Further data-lens explorers should start from this table and slots 09/10/14/30/74/76.

Compute: job 18593325 (1 core, 15 GB, ≈ 1 min), plus login-node analysis; ≈ 0.1 core-h in all.
Next, if anyone continues: the same mixture test with dictionary-coded words as targets (`trig2 ... 1`). By the
pre-registered rule it is not worth it: spelled words, the hardest-recall class, gave 0.04 MB.
