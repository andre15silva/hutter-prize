# Slot 79 (fresh explorer): intermediate-layer experts — dead

Branch `exp/79-layer-experts` (worktree `$HP_WORK/wt/79`), code `harness/slot79/`, evidence `$HP_WORK/runs/79/`.
Jobs 18537730, 18537731 (≈ 1.6 core-hours; the void first pair 18484829/18484865 ≈ 1.2 core-hours). No GPU.

## Idea
Use a little run time for more predictions from the same weights: read the residual stream after layer L-1 through
the existing final AttnRes read, norm and head (a zero-byte "logit lens", ≈ head cost per tap), and give these
distributions to the coder's mixer as extra experts. Ceiling guess before measuring: 0.13–0.33 MB.

## Measurement
* `row_lens.cpp` uses slot 13's `HP13_EXIT` hook in mode 2 with every read row flagged: layers ≥ L add nothing to the
  AttnRes sources (zero sources only rescale the depth softmax, which the final rms norm removes), and everything
  below L is the unmodified network. Dumps 208 × fp16 log2 p per scored row. Slot 62's A19 fixture, shipped weights.
* `mix_lens.py`: geometric (log-linear, renormalised) and linear mixtures with weights per gate bin (full-net entropy
  × top-1 agreement), fitted on documents 1–175 and tested on 176–349.

| expert | bits/token alone (all rows) |
|---|---:|
| full network | 1.416288 (= slot 77) |
| truncated after layer 14 (drop 15) | 1.529050 |
| after 13 | 1.794823 |
| after 11 | 2.081460 |
| after 9 | 3.008120 |
| after 7 | 3.139585 |
| PPMd prior | 2.404653 |

Held-out (678,097 rows): full 1.418577; full+prior 1.418578 (geo) / 1.418538 (lin). Adding one lens:
+0.000015..+0.000075 (geo), −0.000003..+0.00036 (lin); all five +0.000066 (geo) / +0.00029 (lin). The kill line was a
gain of 0.0064 bits/token (0.3 MB of S); the best arm gains 0.000003. **Dead.**

## Why
The final read is already a learned softmax over every block's output (AttnRes), so a truncated read holds no
information the final read cannot weight; and the head already mixes in the PPMd prior (plm), so mixing that prior
in again is ≈ 0 too. The per-bit coder mixer could only differ from these mixtures through context gating, and the
gated mixtures here found nothing to gate on.

## Pitfall for others
The transformer row has 208 entries: targets 205–207 occur. A 205-entry analysis renormalises them away and reports
≈ 1.370 instead of 1.416 bits/token.

## Not done / next on my list (all below the bar by reading or other slots)
Token-domain mixing with PPMd before binarisation (the plm head already does it); an attention-guided match model
(≤ 0.1 MB); an encoder-chosen inserted context (slot 78's family); a cross-document state carry (slots 10/55).
