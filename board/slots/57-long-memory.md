# Slot 57 (fresh explorer): long-memory training regime

**Approach.** The coder streams 487 M tokens through the transformer; recurrent layers can carry state across
2048-token windows and across documents. Train (fine-tune the parent) with sequences much longer than 2048
(truncated BPTT / carried state across consecutive windows and documents) so the recurrent layers learn to use
memory the streaming coder already provides. Zero shipped bytes, ~zero run time.
Ceiling: 0.004-0.013 bits/token => 0.2-0.6 MB of S.

**Deliberately not assumed.** That training windows match how the coder runs the model; that the softmax window
(2048) bounds useful memory; that documents are independent.

**Falsifying experiment.** (a) L0: shipped model on a stream slice, recurrent state carried vs reset every 2048
tokens. (b) short fine-tune of the parent with long sequences (<= 2 GPU-h), CE on the same slice. Kill if gain
< 0.002 bits/token.

**Untried families (my list).** retrieval rows bought with freed hours; pause/compute rows; skeleton-first
in-article order; numeric representation in the preprocessor (length/magnitude-first numbers); dictionary derived
by comp9; lagged-depth semi-autoregressive transformer (GEMM inference); second word-level neural model.

## 2026-11-25 — withdrawn after reading the slots (collision)
Slot 55 ("stateful-train") claimed the same family first and killed it by reading the trainer (whole documents are
trained as single varlen sequences; state restarts at the same boundaries in training and coding). The across-document
version is slot 10's (cross-document carry, negative). Lower slot wins: slot 57 moves to `board/slots/57-prior-channel.md`.
