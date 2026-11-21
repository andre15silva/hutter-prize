# Slot 22 (fresh explorer) — separator elision ("sepfold"), plus two families killed on the way

Branch `exp/22-dict-order` (worktree `$HP_WORK/wt/22`), code in `harness/explore22/`. Evidence in `$HP_WORK/runs/22/`.
Log entries 2026-11-20T21:10Z … 2026-11-21T07:30Z in `board/log.md`.

## 1. headcost (killed on arithmetic)
Idea: the vocabulary head is a fixed per-row cost that early exit cannot remove. Exact op count (slot 03's
`tensors.tsv`): head 208 x 192 = 39,936 MACs per row against ~10 M per row in all, so ~0.4 %. Slot 02's profile
bucket that contains it is 1.9 h in all. Ceiling ≤ 15–45 KB. Dead.

## 2. Dictionary code assignment (not new)
Exact cost by code band on slot 09's dump (job 18387647, articles 18.93–49.6 MB): 1-byte codes 14.1 % of the payload,
band 2 (2-byte) 31.6 %, band 3+4 (3-byte, rank ≥ 3920) 20.2 % at 6.98 bits/word, spaces before codes 2.2 %, case marks
3.1 %, spelled letters 12.9 %, other 15.4 %. Upstream `dict_derive.cpp` already orders bands 3+4 by co-occurrence
clustering with hints, and bands 1–2 come from the hand-grouped `english.dic`. Not pursued.

## 3. sepfold: separator elision
**What.** A reversible change to the coder stream: every word start (code lead byte, or case mark 0x40/0x07
directly before a code) implies one preceding space; a new glue token marks the word starts that have none.
The space information moves into the word-start prediction. The rows go away entirely, for the transformer
*and* for every per-bit CPU stage. (Slot 08's word-level units merge code bytes; this keeps the byte alphabet
and removes separator rows.)

**Exact row arithmetic** (job 18387646, the whole stream after the gate): 103.8 M word starts, 80.8 % with a
space directly before. −83.9 M space rows, +19.9 M glue rows, **net −64.0 M rows (−13.1 %)**. Glue contexts are mostly
deterministic ('[' 33 %, newline, '/', quotes, '.', '-', '('). The removed space rows cost 2.21 % of the payload
(0.187 bits/row) in the leader's coder.

**Time (estimate).** Transformer 26.5 h × 64 M / 488–544 M rows = 3.1–3.5 h. Fast-weight head ~0.4 h. Per-bit CPU
stages 18.3 h × 13 % × 0.5–1.0 = 1.2–2.3 h. In all **4.8–6.3 h**, worth 0.41–0.95 MB at 85–150 KB/h, but only if a sink for the
hours exists (2.0 already leaves 5.3 h unused).

**Bits (weak CPU proxy).** A 0.91 M-param causal transformer (d 128, 4 layers, ctx 512), trained in-sample on 8 M article
rows of the real stream, with 1 M held-out rows. Total bits are compared (the two arms have different row counts).
| training | fold vs orig, in-sample | held-out |
|---|---:|---:|
| 10 ep, equal epochs (2 seeds) | +0.40 / +0.61 % | +0.10 / +0.31 % |
| 10 ep, equal steps (2 seeds) | −1.61 / −1.38 % | −1.21 / −0.99 % |
| 30 ep, equal epochs | +0.95 % | +0.43 % |
| 30 ep, equal steps | −0.13 % | +0.01 % |

Offline training compute is free, so equal steps is the fairer comparison. Its advantage fades with training
(−1.5 % → −0.13 %). Best estimate for a converged model: bits-neutral, range −0.5..+1 % of the payload (−0.4..+0.85 MB).

**Implied S.** Time 0.41–0.95 MB, minus bits −0.4..+0.85 MB. Point estimate **+0.3..+0.6 MB saved, low confidence**.
The proxy has no PPMd/match inputs, no CPU models, a tiny model, and no measured seconds per row.

**What shipping needs.** Changes to the dictionary transform's output and inverse (simple), a rebuilt training package
(6.3 h CPU, 245 GiB), a full transformer retrain on the folded stream, the coder's grammar automaton and word-aware
models (fxcm word hashing, word-label model) taught the implied space, and the link-context and inserted rows folded too
(which gives a bit more time back).

**Next experiment.** A GPU L0 pair with the real recipe at reduced length: plain vs folded package, same steps,
20 epochs, about 2 × 10 GPU-h. Kill if folded total bits > +0.7 % of plain. Before that, a cheap CPU check: an L1
build that only *times* the coder on a stream whose transformer rows are switched off for space rows (timing only),
to price seconds per removed row (~10 core-h).
