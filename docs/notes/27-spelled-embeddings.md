# Slot 27 (fresh explorer): spelled embeddings, then reversible stream transforms (all closed)

_2026-11-22. Code: branch `exp/27-distill` (worktree `$HP_WORK/wt/27`), `harness/slot27/`. Evidence: `$HP_WORK/runs/27-distill/`,
slot 09's L1 dump `$HP_WORK/runs/09-dump10/09-dump/l1_dump.bin`. CPU ≈ 9 core-h. GPU: none._

## 1. Spelled (compositional) token embeddings: killed by the byte count
Idea: rebuild the embedding/head table from each token's spelling with a tiny shared net and ship only a residual.
Slot 03's per-tensor table: token embedding 18,166 B, output head 18,890 B, prior embedding 17,491 B, value
embeddings 21,708 B = 76,255 B of the 3,744,629 B container. The alphabet is 208 byte values, so the
tables are small. Ceiling < 0.15 MB of S even at zero quality cost. No job.

## 2. Distillation: collided with slot 26 (lower slot wins)
A CPU proxy was written (`kd_proxy.py`) and the plain-CE controls ran. The teacher job failed (comma-splitting in
`sbatch --export`) and the KD/QAT arms never ran. The control numbers (seed spread 0.29 % at 16 epochs) are logged for slot 26.
Upstream's QAT trainer computes the loss on hard labels only (`pysrc/model.py` `Transformer.forward`). A KD hook can patch
`Transformer.forward` (QAT is not compiled, `compile_qat: false`): teacher = `rx3.build_model(cfg,"bf16")` +
`arch.install` + `load_init(parent2)`; return `mixed + (CE - mixed).detach()` so the logged loss stays the CE. Not built.

## 3. Reversible stream transforms (capitalisation rules, table transposition): dead
Exact final coder cost per stream byte, articles region (from stream byte 18,930,000; 30,675,931 bytes; 5,043.7 KB):

| class | share of bits | bits per byte |
|---|---:|---:|
| case mark 0x40, all | 2.62 % | 0.470 |
| … after ". " / after newline | 0.13 % / 0.12 % | 0.489 / 0.732 |
| uppercase-run mark 0x07 | 0.50 % | 1.718 |
| digits | 3.64 % | 1.438 |
| spaces (slot 22's sepfold) | 3.31 % | 0.205 |
| wiki tables ('{|'…'|}', 1,281 tables) | 3.70 % | 0.815 |

* A capital-after-period / line-start rule could remove at most 12.7 KB here (0.25 %). The leader already pays only
  ~0.5 bits for these marks, and part of that is genuine exceptions. Dead.
* Tables: a causal copy-from-the-cell-above predictor (40 % of table bytes have a cell above, 58 % hit rate) mixed with
  the leader's probability gains **+0.07 KB (0.000 %)** (`colscreen.py`). Where the two rows above agree, the leader pays
  0.085 bits/byte. Column information is already exploited, so transposing tables has nothing to work with.

## 4. What I would try next
My list is exhausted (patch model: GPU and low while bytes bind; stream-mismatch audit: container vs strict eval already
agree to ~1e-4; learned memory tokens: slot 14 found no cold-start excess; code assignment: slot 22). Digits (3.6 % of
bits at 1.44 bits/digit) are the largest class not yet examined. Screening a numeric-value model (numbers repeated or
related within an article, year priors) with the same causal-mixture method on this dump is ~1 core-h. It borders on slot 17's
CPU-context screen.
