# Slot 26 (fresh explorer, 2026-11-22): distillation from an unshipped large teacher

**Approach.** Offline compute is unlimited and only the shipped student is paid for in S. So far the shipped
transformer is trained only on the hard labels of enwik9 (plus QAT). Train a much larger teacher on enwik9 (never
shipped) and train / QAT-retrain the shipped-size student against a mix of hard labels and the teacher's soft
distribution. The objective is still the student's code length on enwik9 itself (train set = test set), so the
question is whether soft targets let a capacity-limited student reach a lower CE on the *training data* than
direct CE minimisation does at the same number of steps.

**What I deliberately do not assume.**
* that distillation helps in this regime: the literature gains are for generalisation; here the student is heavily
  over-trained (~1300 tokens/param over 20 epochs) and is scored on its own training data, so KD may only waste
  capacity on matching non-target mass. The proxy must reproduce that regime (tokens/param, many epochs, eval on
  the training data), not a generalisation setting;
* that a bigger teacher is better: the teacher size / temperature / mixing weight are measured, including a
  same-size (self-distillation) teacher;
* that a proxy gain carries over to the int4 student: KD during QAT is a separate arm;
* that the main line's "better parent" already contains this (checked in docs after claiming).

**Falsifying experiment.** CPU proxy on an enwik9 slice: student S (fixed size) trained for N epochs (a) on hard
labels, (b) on hard + teacher soft labels (teacher 4-8x larger, trained to convergence on the same slice), equal
steps and schedule; metric = student CE on the slice it was trained on. Kill if (b) - (a) > -0.5 % CE across two
seeds (noise measured with a second seed of (a)).

**Untried families (my list, ceilings in S).**
1. Distillation from an unshipped large teacher (this slot): 0.7-2.0 MB if 1-3 % CE.
2. Count-once parameters derived by comp9 with teacher-forced batched encoder slack: <= 0.3 MB (is slot 12's family).
3. Relative-entropy (MIRACLE) coding of variational weights (pay KL, not code entropy): 0.4-0.9 MB, low prior.
4. Multi-view ensemble with shared weights (BPE-dropout segmentations, mixed at byte level), paid by CM time: 1-2 MB, low prior.
5. Intra-article reordering / table transposition: 0.1-0.3 MB.
6. Heterogeneous ensemble at fixed bytes (transformer + SSM/gated RNN): ~0.5 MB.
7. Recurrent / linear-attention hybrid layers for memorisation per byte: +-0.5 MB.
8. Tokenizer trained for final code length: ~0.5 MB (overlaps 08).
