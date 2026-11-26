# Slot 79 (fresh explorer): intermediate-layer experts

## Approach
Use run time differently, at zero weight bytes: read the shipped transformer's intermediate residual streams
through the existing final norm + output head ("logit lens"), giving one extra next-token distribution per tapped
layer for ~0.4 % of the transformer's compute each (head cost). Feed these as additional experts into the coder's
mixer (context-gated logistic / log-linear mixing), so the mixer can fall back on earlier layers where the int4
network's last layers are over-confident or noisy.

## What I deliberately do not assume
* That the final layer's distribution is the best the shipped weights can produce at every position.
* That early-exit results (slot 13, used to save compute) say anything about the value of layers as experts.
* That a tuned lens (extra bytes) is needed; the zero-byte lens is tested first.

## Falsifying experiment (first, cheap)
Dump per-layer logit-lens log-probs of the shipped model on a slice of the real coder stream (GPU eval, < 1 GPU-h,
or CPU). Fit a context-gated mixer (gates: layer entropies, final-layer max prob, token class) on the first half of
the slice and score held-out bits/token on the second half against the final layer alone.
Kill line: held-out gain < 0.0064 bits/token (= 0.3 MB of S at 0.47 MB / 0.01) for the best 0-byte arm.

## Untried families (my list)
* Token-domain (205-way) geometric mixing of the transformer with PPMd token distributions before binarisation.
* Attention-guided match model (CM pointer = argmax of softmax-layer attention).
* Encoder-chosen inserted context (best-of-K earlier article, index sent as side info).
* Cross-document recurrent-state carry in training and coding.
* Multi-word phrase units to cut rows and free hours.
* CM priming on transformer-generated text (dead by reasoning).
