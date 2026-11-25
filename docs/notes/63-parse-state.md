# Slot 63 (fresh explorer): exact wikitext parse state as zero-byte transformer inputs — negative

_2026-11-25. Branch `exp/63-parse-state` (worktree `$HP_WORK/wt/63`), code `harness/explore/63/`
(`head63.py`, `feat63.py`, `fit63.py`, `s63_screen.sbatch`). Evidence: `$HP_WORK/runs/63-parse/A19/`.
CPU only: jobs 18481517, 18481536, 18481537 (18481530/531 failed in 5 s on a script bug), about 1.5 core-hours. No GPU._

## Question
The transformer reads one coder-stream byte per row and must infer the markup state it is in (line type, table cell
and the cell above, template parameter, link nesting). A causal parser knows that state exactly and for free. Fed as a
small extra input embedding (~5 KB of S, zero run time), any gain would be net. 0.3 MB of S needs 0.0064 bits/token
at the transformer (0.47 MB per 0.01).

First pick (comp9-derived weights shipped once) collided with slot 12 and was withdrawn (`board/slots/63-asym-derive.md`).

Not assumed: that 12 KDA layers + 2,048-row attention already track the state (column alignment is a known weak
spot of small transformers); that slot 54's null result for CPU column contexts carries over to the network.

## Method (pre-registered kill line in board/log.md: held-out gain < 0.0015 bits/token ⇒ dead)
* **Logits.** Slot 07's capture of the A19 slice (documents 3847–4195, 1,918,387 scored rows, shipped strict model:
  int4 weights, int8 activations) holds the final AttnRes read x, the PPMd prior row and log p(y). `head63.py` rebuilds
  the full 208-way logits on CPU with upstream's own head (`last_activation_to_logits(rms_norm(x), prior)`): mean
  difference to the captured log p(y) 2e-8 nats, 1.3948896 bits/token both.
* **Features** (`feat63.py`), from the coder stream bytes of the same document before each target position (targets from
  `dumpv2.zielspalten`; checked identical to the capture's y): first byte of the current and of the previous line (top 15
  of the slice: `* Q @ [ # M ' ' ' P ! L ...`), column bucket, count of `Q` (the stream's cell/parameter separator) on the
  line, `[` depth, `L`/`N` depth, the byte of the previous line at the same column, and the cell-above byte at the same
  (Q-count, offset in cell).
* **Screen** (`fit63.py`): zero-initialised corrections added to the frozen logits, fitted on one half of the documents
  (parity) and scored on the other, both ways. Arms: `ctl` (MLP on rms_norm(x), no features), `feat` (MLP on
  rms_norm(x) + feature embeddings, plus a linear path), `fonly` (features without x), `lin` (per-feature-value bias
  vectors over the 208 outputs).

## Numbers (held-out gain vs the shipped model, bits/token; positive = better)

| fit | ctl | feat | fonly | lin | feat − ctl |
|---|---:|---:|---:|---:|---:|
| 4 epochs, lr 2e-3 | −0.00023 | −0.00195 | −0.00230 | — | **−0.00172** |
| 1 epoch, lr 2e-3 | +0.00040 | −0.00089 | −0.00088 | +0.00003 | **−0.00129** |
| 1 epoch, lr 5e-4 | +0.00034 | — | — | — | — |

Inside structured rows the bias arm gains +0.00008 (Q-count > 0, 494 k rows) and −0.00005 (cell above defined, 556 k
rows). In-sample, with ~10^5 free parameters, the features add only +0.0006…+0.0010 over `ctl`.

## Verdict
Dead at the kill line, by a wide margin: no state-conditioned correction generalises across documents, and even the
in-sample upper bound with free parameters is a sixth of what 0.3 MB needs. With slot 45's class audit (tables +
templates + markup ≈ 7 % of article bits) the family's ceiling is < 0.05 MB. The shipped network already has the
markup state.

Caveat: a late screen is not early fusion. But the screen sees the final hidden state and the features through an
MLP, and its gain is ≤ 0, so early fusion would need an effect from nothing.

## The rest of my list
| family | status |
|---|---|
| comp9-derived weights shipped once | slot 12 (measured: ≤ 52 % recovery, 89 % needed) |
| small raw-byte neural model mixed in, paid by freed hours | dead by slots 26/53's prices (2× one model ≫ ensemble; a second model's bytes and hours cost more than its −0.85 % mix gain) |
| per-article latent with bits-back refund | slot 17: the real per-document signal is ~1–5 bits per document (< 0.05 %); a refund cannot exceed it |
| semi-static n-gram model computed by comp9, shipped once | ≈ 0 by the two-part vs adaptive code equivalence; slot 11's successor tables cost 2.5–4× what they save |
| bits-back over alternative segmentations | slot 11: non-canonical mass ≈ 3 KB |
| pretraining on external text before the enwik9 QAT | never measured; needs a committee ruling first (docs/community.md §D) and tens of GPU-h |
