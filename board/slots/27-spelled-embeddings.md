# Slot 27 (fresh explorer): spelled (compositional) token embeddings and output head

**Approach.** The transformer stores one learned d-dim row per vocabulary token (input embedding and/or tied output
head), every row paid for twice in S. Most of the information in a token's row may be predictable from the token's
spelling (its byte string: prefix/suffix, case, digits, length, leading space). Replace the table by
`E[t] = g(bytes(t)) + r[t]`, where `g` is a tiny shared network (byte-position embeddings + small MLP, a few KB) and
`r` is a residual table that a size term may drive to zero for most tokens. `E` is rebuilt once at start-up, so there
is no inference-time cost. Saved container bytes count twice.

**What I deliberately do not assume.**
* that a free per-token table is the right parameterisation for the vocabulary (the table is a code like any other);
* that 12's statistic-derived embeddings result (derived from corpus statistics) says anything about derivation
  from spelling: it is measured separately;
* that input and output embeddings need the same treatment (they are measured separately if untied);
* that a residual that is small in MSE is small in bits/token: the substituted model is evaluated.

**Falsifying experiment.** (a) exact byte share of the embedding/head tensors in the shipped container; dead if
< ~250 KB (ceiling < 0.5 MB of S). (b) Fit `g` from spelling features to the shipped dequantised rows on CPU; the
rate-distortion bytes of the residual at the shipped distortion give the before-retraining saving; dead if
< 100 KB of container. (c) Substitute `g + quantised residual` and measure bits/token on a fixed slice with the CPU
evaluator.

**Untried families (my list, one line each, ceilings in S).**
1. Spelled embeddings/head (this slot): 1-3 MB if the table is large, else < 0.5 MB.
2. Distillation from a much larger offline teacher into the shipped-size student: 0.3-1.3 MB (GPU).
3. Reversible pre-tokenisation transforms aimed at the transformer (capital escapes, digit normalisation): 0.2-0.5 MB.
4. Hierarchical patch model (MegaByte/BLT): <= 0.5 MB while bytes, not hours, are binding (GPU).
5. Bits-back coding of the weights: large on paper, judged infeasible (receiver must rebuild the posterior).
6. Train/inference stream mismatch audit (CE on the exact coder stream vs training stream): 0-0.5 MB.
7. Persistent learned memory tokens / soft prefix as a cheap parameter class: <= 0.3 MB.
8. Vocabulary chosen to minimise model CE + embedding bytes: 0.2-0.8 MB (GPU).

## 2026-11-22: switch — spelled embeddings killed by exact byte count; slot 27 now = teacher signal (distillation)
* Killed at step (a) without a job: slot 03's per-tensor table (`docs/notes/03-weights-stream-anatomy.md`) puts token
  embedding 18,166 B + output head 18,890 B + prior embedding 17,491 B + value embeddings 21,708 B = 76,255 B of the
  3,744,629 B container (the alphabet is 208 byte values, not a word vocabulary). Ceiling < 0.15 MB of S even at zero
  cost; family closed.
* **New family (item 2 of my list): a teacher signal.** Train the shipped-size student (FP and QAT) on
  `(1-a)·CE + a·KL(p_teacher || p_student)` with a larger and/or full-precision teacher, instead of hard labels only.
  Distillation is listed as untried in notes 10 and 11; slot 04 trains QAT on hard labels.
* **What I deliberately do not assume:** that in-sample training (train = test) makes soft targets useless (the
  student is capacity- and optimisation-limited, not data-limited); that a gain early in training survives to
  convergence (the gap is measured as a function of epochs); that a proxy gain transfers (stated as a proxy).
* **Falsifying experiment (CPU proxy, `exp/27-distill:harness/slot27/kd_proxy.py`):** byte transformer with the
  shipped AttnRes wiring, student d64 L4 (246 K params) on 8 MB of enwik9 (32 tokens/param), teacher d128 L8.
  Arms: CE vs KD a=0.5/0.9 at 4 and 16 epochs; int4 QAT from the FP student with CE vs self-KD vs teacher-KD.
  Dead if KD's in-sample gain at 16 epochs is within 2σ of seed noise and shrinking with epochs, and self-KD does
  not shrink the QAT gap by ≥ 20 %.

## 2026-11-22: distillation handed to slot 26 (collision, lower slot wins); slot 27 now = item 3, reversible stream transforms
* Distillation is slot 26's. My proxy jobs are recorded in `board/log.md` "for slot 26"; no new jobs in that family.
* **Item 3: reversible transforms of the coder stream** (capitalisation rules, wiki-table transposition).
  **Not assumed:** that the leader's text rules exhaust the cheap transforms; that a class with many bytes holds many
  bits; that column structure in tables is visible to a 2048-row window model.
  **Falsifier:** exact final-coder cost per class on slot 09's L1 dump (articles region, 30.7 M bytes, 5,044 KB coded);
  a causal copy-from-the-cell-above mixture for tables. Dead if the removable bits are < 0.1 % of the region.
* **Result: dead (see log).** Sentence/line-initial case marks 12.7 KB (0.25 %), already 0.49-0.73 bits each; tables
  3.70 % of bits at 0.81 bpc, copy-above mixture +0.07 KB (0.000 %): the leader already uses the cell above.
* Remaining items: 4 (patch model, GPU, low while bytes bind), 6 (stream mismatch audit: slots 01/04 already match
  container vs strict eval to ~1e-4), 7 (memory tokens: slot 14 found no cold-start excess at page starts), 8 (code
  assignment: slot 22). List exhausted; plateau count 3 (embeddings, case rules, tables).
