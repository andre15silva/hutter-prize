# Slot 09 (fresh explorer): typed page metadata, then non-census bot families — both negative

Branch `exp/09-metadata-relational` (worktree `$HP_WORK/wt/09`), code in `harness/explore09/`.

## F1 — relational/typed model of the page metadata
**Idea.** Code page id, revision id, timestamp, contributor and minor flag as typed values using cross-field
numeric relations (revid of the same contributor / previous page, timestamp as a function of revid), instead of digits.

**How measured.** Exact adaptive (sequentially decodable) code lengths over all 242,413 parsed pages of enwik9
(1,013 pages with unusual headers not parsed); low bits charged raw, so every figure is an upper bound of that model.
Jobs 18363758 / 18363761 / 18363767, outputs `$HP_WORK/runs/e09/meta{,2,3}_<job>.out`.

| variant | bytes (names excluded) | note |
|---|---:|---|
| v1 independent typed fields | 1,247,411 | revid by 4096-wide windows, ts by interpolation between seen revids |
| v2 revid via selector {old-era interpolation, same contributor's last revid, previous page, window} | **1,218,865** | best |
| v3 timestamps after all revids, revid-sorted, slope forecast | 1,250,386 | worse: revids < 17 M are in page-id order, not time order |
| leader's metadata block (landscape §2) | 1.07–1.12 M | PPMd + CM + BITLSTM on a textual block with ex-girlfriend's forecasts |

Per page (v2): revid value 14.2 bits, timestamp 11.1, contributor choice 9.5, page id 1.1, rest ~4. The revid
value is essentially "when was this page last edited", which nothing in the metadata predicts; the leader's CM is
already ~0.1–0.15 MB better than a fresh typed model. **Ceiling < 100 KB; dropped (weak-moderate: crude models).**

## F7b — bot-written families other than the census pages
**How measured.** Job 18363823 (`bot_families.py`): opening-skeleton clusters (digits, links, capitalised words
masked) and heading+template clusters over 161,084 non-redirect pages (904 MB), census-like pages excluded.
Only 5 skeleton clusters have >= 100 pages (3,683 pages, 5.5 MB raw): year/calendar pages (already a block coded at
0.74 bits/B) and 1,678 county-map image pages (1.46 MB raw, image zone at 0.54 bits/B). **Ceiling < ~60 KB; dropped.**

## Killed on paper
* Weights counted once: both score forms count the weight-carrying program twice; comp9 cannot rebuild weights.
* "Paid once" refits (comp9 fits a parameter group from enwik9, archive carries it once): a transformer pass over the
  stream is 26.5 h against ~5 h of spare compressor time, so only small groups qualify (< ~100 KB).
* Coder precision: the leader already codes with p32 and a floor stage; residual <= ~10 KB.
* Transformer off in side zones: ~10 % of rows (~2.7 h) carry ~5.7 MB of payload; very likely >> 85 KB/h lost.

## What I would try next
The cheap "side-structure" vein (metadata, templates, coder precision) is mined out by two rounds of upstream work;
what remains is prose (≈ 82 % of S), i.e. the transformer's bits per stored byte and per CPU-hour. Of the
families on my list, the one not yet owned by a slot is a complementary training objective: train the transformer
against the *mixed* prediction (add match-model / fxcm priors from a compression trace as extra prior logits, as
PPMd already is), so it stops spending capacity on what the context models already code. First falsifier: on a
trace slice, the share of transformer loss on rows where the match model / fxcm already give p > 0.9 for the true
byte (needs one per-row dump from an L1 run). That is a dump plus a CPU analysis before any GPU request.

---

# Part 2 (2026-11-19/20): where the transformer's loss falls, and the article order

Code: branch `exp/09-l1dump` (from `exp/02-l1-harness`, worktree `$HP_WORK/wt/09-dump`). Compile-time switches, all
off by default: `L1_DUMP` (`compressor/src/l1_dump.h`: one 24-B record per stream byte with the exact final cost from
the coder's interval split, the costs of the same coded bits under the transformer, fxcm-final and PPMd expert
probabilities, the transformer-live flag and the match channel), `L1_SHUF` (block shuffle of the article order,
`L1_ORDER_OUT` / `L1_ORDER_IN` to export / replace the order of the first ordered units). Tools in
`harness/explore09/`: `dump_analysis.py`, `compare_pages.py` (pages matched by content hash between runs,
position-controlled deltas), `alt_order.py`.

## A. Transformer loss on rows the CPU models already predict (lead's question)
Control dump run 18364229 to 49.6 MB (9.9 %), exact at 99 of 99 window ends; dumped final costs sum to the coder
output. Article zone 18.93–49.6 MB (30.68 M bytes, transformer live 99.7 %), job 18367183:

| rows where fxcm or PPMd give the true byte p > | rows | transformer loss share | CE-gradient share |
|---|---:|---:|---:|
| 0.99 | 28.5 % | 0.2 % | 0.4 % |
| 0.9 | 45.5 % | **1.3 %** (0.018 b/tok) | 3.1 % |
| 0.7 | 55.6 % | 3.9 % | 8.3 % |
| 0.5 | 61.9 % | 7.2 % | 14.2 % |

Match channel right with length >= 32: 19 % of rows, 1.4 % of the loss. Mean b/tok: final 1.319, tf 1.364, fxcm
1.762, PPMd 2.386. **A mixture-aware training objective can re-direct at most ~3 % of training effort; ceiling
~0.05–0.2 MB (judgement), loose bound 1.04 MB. No GPU run requested.** The complementarity runs the other way:
6.8 % of rows where the better CPU expert beats the transformer by > 1 bit hold 27.6 % of its loss.

## B. F6 article order
| run | what | final cost vs control, same pages at equal offset |
|---|---|---|
| 18365230 | shuffle inside 64-page blocks (20,000 units) | +0.16 % ± 0.05 % |
| 18365231 | random order of the first 8,000 units | +1.4..1.5 % ± 0.3 % |
| 18367840 | TF-IDF greedy chain (2x the leader's neighbour similarity) | +0.57 % (fit), +0.17 % ± 0.16 % |
| 18367841 | TF-IDF 8-page-window chain | +0.44 % (fit), +0.54 % ± 0.20 % |

The leader's order is worth ~1.4 % of article cost vs random, and simple computable alternatives do not beat it.
PPMd gains with them (−0.2 / −0.5 %), the transformer loses (+0.3..0.5 %): it was trained on packages made in the
leader's order, so a new order needs a retrain to be judged fairly. Ceiling with retraining ≤ ~0.15–0.25 MB.

## Next (judgement)
* Not order, not side structure: the measured slack sits on rows where the transformer is confidently wrong and a
  CPU expert is right (27.6 % of its loss). Whether a causal gate could exploit that beyond the existing final stage
  + BITLSTM is the open question; it needs per-bit expert logits in the dump (not just true-byte costs) to fit an
  offline gate on one half of the prefix and test it on the other — a cheap CPU experiment on the same instrumentation.
