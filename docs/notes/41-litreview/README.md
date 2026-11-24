# Deep literature review (2026-11-24): synthesis

Six topic agents, run in parallel, read **343 papers, reports and documents** for this review: 193 in full (method and results), 132 in part and 18 from the abstract only. A shallower first pass is `docs/notes/39-literature.md`. Each topic has its own ranked note (`<topic>.md`) and a per-paper table (`<topic>.tsv`; columns: idea, key number, regime, applies here?, tried by us?, ceiling, cheapest test).

| topic | file | rows (full / partial / abstract) |
|---|---|---|
| A. Low-bit QAT | qat.md | 54 (40 / 14 / 0) |
| B. Weights that are paid for (MDL, entropy-coded and Bayesian weight coding, prequential coding) | weightcoding.md | 59 (34 / 18 / 7) |
| C. Neural and hybrid lossless compression | nncompress.md | 62 (31 / 29 / 2) |
| D. Architectures: loss per stored parameter | arch.md | 53 (12 / 39 / 2) |
| E. Training recipes for long in-sample training | training.md | 56 (39 / 13 / 4) |
| F. Retrieval, caches, CPU inference | retrieval.md | 59 (37 / 19 / 3) |

Exchange rates used throughout:
- 0.01 bits/token ≈ 0.466 MB of S;
- 1 byte of weights = 2 bytes of S;
- the award needs −934 KB against cmix-neif 2.0; our measured best is −137 KB (p2l2x20), so about **−0.8 MB** is still missing.

## Verdict
**No single idea in the literature is worth ≈ 0.8 MB here.** All six topics reach this conclusion independently. The leader's recipe sits at the published frontier on each axis:
- **Context mixing:** a CM bank plus a small in-sample transformer is what every top enwik9 entry uses.
- **Quantisation:** the int4 quantiser is at or past the best published bits-per-weight frontier.
- **Model shape:** the 3:1 KDA/softmax hybrid with AttnRes is at the published architecture optimum.
- **Shipping versus online learning:** pretrained shipped weights beat online/prequential learning by a wide margin for memorisation.

**What the literature does give is about 15 independent, untried pieces worth roughly 0.05–0.3 MB each.** Most act on different parts of the system: the end of QAT, the cache, the fast-weight head, the MLP storage, attention, and the weight coder. A stack is therefore plausible in principle, but it is not additive by default. Reaching −0.8 MB needs most of them to land near their realistic value.

## Ranked programme (merged and deduplicated across topics)
Realistic values are the topic agents' own bands. None is measured yet.

| # | idea | sources (topics) | realistic MB of S | first test (cost) | status |
|---|---|---|---|---|---|
| 1 | **Settle end-of-QAT oscillation.** p2l2x20 still flips 5.4 % of its codes per epoch. Average the latent weights over epochs e16–e20 and re-round, then a short finish to zero flips with the size term on. Optionally, AdaRound-style re-choice of only the oscillating codes, trained on the true loss | A1, A2, E1, 39#1 | 0.1–0.3 | spread of milestone CE (1 GPU-h), then averaging (≈ 1 GPU-h) | **running (slot 40)** |
| 2 | **Bring the ex-girlfriend 2.0 cache gains inside the limits.** (a) Port its in-limit subset: BITLSTM no-reset, wider search, a second cache on layer 12. (b) A compact learned cache index (IVF / multi-index, 4-bit fast-scan codes, re-rank), which frees ≈ 5 GiB per cache instance. (c) Better per-neighbour weighting. (d) Skip lookups when neighbours agree | F1–F3, F6, 37b | (a) 0.08–0.22, (b–d) +0.1–0.3 | (a) L1 partial runs (≈ 200 core-h); (b–d) offline replay of dumped keys (CPU) | **(a) running (slot 42)** |
| 3 | **Train the transformer through the coder's online fast-weight head.** The head's closed-form update runs inside training over chains of documents. Also add forgetting/decay to the head (Titans) and batch its updates | C1, C2, F5 | 0.1–0.35 | CPU replay of the head (≈ 10 core-h), then a 2–4 GPU-h fine-tune | not started |
| 4 | **Sparse-wide MLP at equal stored bytes.** Double the width at 50 % or 4:8 sparsity, with a seeded or learned mask, inside QAT with the size term. Two topics reached this independently | B3, D1 | 0.1–0.4 | CPU timing of an int4 4:8 kernel (must fit ≈ 5 h of headroom), then ladder arms (≈ 1–2 GPU-h each) | not started |
| 5 | **Selective attention in the 4 softmax layers.** Adds no parameters; about equal to 2× the heads at 34 M params | D2 | 0.1–0.3 | ladder fine-tune (≈ 1 GPU-h) | not started |
| 6 | **Separate depth mixture for the value stream, plus value residual** (MUDDFormer, ResFormer); < 10 KB of weights | D3 | 0.05–0.2 | ladder fine-tune (≈ 1 GPU-h) | not started |
| 7 | **Settings of the QAT run itself.** Lower peak LR (every 3/4-bit recipe uses 25–250× below pretraining; ours re-warms to full), a 10× lower LR for the embedding and head, the cooldown shape, and Shampoo instead of Muon for QAT | A3, E2, E5, 39#2 | 0–0.2 combined | one 5-epoch QAT batch sharing a parent2 control (≈ 30 GPU-h) | not started |
| 8 | **Better coding of the int4 weights.** Trellis/dependent quantisation inside QAT (MPEG NNC), and bits-back coding of near-tie codes | B1, B2 | 0.1–0.2 | post-training comparison at matched bytes (CPU and ≈ 2–4 GPU-h) | not started |
| 9 | **Tie only the KDA projections and gates across layer pairs**, keeping the MLPs unique. Break-even is +0.0197 bits/token | D4 | 0–0.4 (≈ 25 % chance) | calibrated ladder tie arms (≈ 1 GPU-h) | not started |
| 10 | **Optimizer memory and regularisation.** AdEMAMix-style slow momentum (each token returns only every ≈ 545 steps), Muon weight-decay retune, sharpness-aware QAT | E3, E4, E6 | 0–0.15 each | ladder fine-tunes (≈ 1 GPU-h each) | not started |
| 11 | **GLN-style mixer gating by sign bits of the transformer state** (the bits already exist for SEMCACHE) | C3 | 0.02–0.08 | coder partial run to 10 % (CPU) | not started |
| 12 | **Train the hidden states to be good cache keys** (TRIME in-batch memory loss during QAT) | F4 | 0–0.29, speculative | after idea 2's replay | not started |

**Ruled out with reasons:** section (c) of each topic note, one line per idea. The main ones:
- MoE, memory/product-key layers, hash n-gram tables;
- byte-level hierarchies, swapping KDA for another mixer;
- ternary/2-bit weights, rotation/Hadamard QAT;
- prequential/online training instead of shipping weights: 80–325 core-h per pass;
- hypernetworks and seed-generated weights;
- distillation variants, grow-and-prune;
- early exit and speculative decoding.

## Order of work
1. **Cheap and already running:**
   - slot 40 (idea 1);
   - slot 42 (idea 2a);
   - slot 38 (depth/head pruning, not from this review).
2. **CPU-only, can run now:**
   - the cache replay (2b–d, 12);
   - the fast-weight-head replay (3);
   - the sparse-kernel timing (4);
   - the weight-coding audits (8).
3. **Ladder screens at ≈ 1 GPU-h each,** using slot 33's calibrated fine-tune mode: ideas 5, 6, 9 and 10.
4. **One 5-epoch QAT batch** with a shared control: ideas 7 and 8, plus 4 if its kernel passes.
5. **Combine all winners into one new QAT run plus the in-limit CPU changes,** then do a full compress and decompress.

Kill lines are in each topic note. A piece dies when its first test shows less than ≈ 20–30 KB.

## Caveats
- **Unchecked numbers.** Most numbers came through a summarising fetch tool. Spot-check the key number of an idea before spending more than ≈ 5 GPU-h on it.
- **Regime transfer.** Most evidence comes from held-out evaluation and larger models. Each topic note marks where the regime differs from ours: a 6–9 M model, in-sample, ≈ 700 epochs, weights entropy-coded and paid twice.
- **Additivity.** The realistic values are not additive by construction. In particular, idea 1 overlaps with 7, idea 4 with 8, and idea 3 with 2.
