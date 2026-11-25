# Slot 57 (fresh explorer): the CPU -> network prior channel

**Approach.** The transformer resets at every document; the only cross-document statistics it receives are what the
CPU side hands it per row: today the PPMd next-byte distribution (embedded as input and added to the output logits)
and the match channel. Zero-shot, a flat prior costs the shipped model +0.39 bits/token (slot 53), so the network is in
large part a corrector on PPMd. This slot treats the channel itself as the design variable (direction 2: what the CPU
models hand the network): a stronger or richer per-row CPU distribution (better estimator, more contexts, per-order
counts/confidence) costs zero shipped bytes and some CPU hours, and needs retraining.
Ceiling arithmetic: if the trained network passes on a fraction s of a prior improvement dP (bits/token of the prior
alone), the gain is s*dP*0.77*0.466 MB per 0.01 bits/token. dP = 0.1 (a prior ~4 % better than PPMd) and s = 0.15
(after halving the proxy's slope for the real model's size) give 0.27 MB; s = 0.3 gives 0.54 MB. Plausible range
0.1-0.6 MB, before the overlap with the late CPU mixing is measured.

**What I deliberately do not assume.** That PPMd is the right or the strongest thing to feed (it was inherited from
fx2-cmix's LSTM input); that early fusion is worth the same as late mixing (slot 14 saw ~equal for kNN features on a
weak proxy; the PPMd prior is the opposite case); that the network ignores prior quality once it has 2,048 rows of
context; that a gain in the transformer alone survives the coder (late mixer already sees PPMd and fxcm).

**Falsifying experiment (first, cheap, CPU).** Slot 32's CPU replica (729 k params, real C40 coder stream, in-sample),
same seed and data, trained with priors of controlled quality: real PPMd, PPM-C order 5, PPM-C order 2, flat. The
response of trained CE to prior CE between PPM-C o5 and PPMd gives the pass-on slope s. Kill line (board/log.md):
s < 0.15 => a realistic better prior is worth < 0.3 MB => dead.

**Untried families (my list).** retrieval rows bought with freed hours (taken by 54, killed); pause/compute rows;
skeleton-first in-article order (chain rule ~0); numeric representation (digits 3.5 % of bits, < 0.1 MB);
dictionary derived by comp9 (already shipped once); lagged-depth semi-autoregressive transformer (time, no buyer);
second word-level neural model (bytes); a faster attention kernel as a supply of hours (attention is 28 % of
transformer ticks per row, slot 08 profile).

## Status
* 2026-11-25T14:30Z **killed** (pre-registered kill line 2: early fusion keeps 19 % < 25 % of its value after late mixing;
  marginal pass-on of a better prior 0.05 at PPMd's level; best case −0.07 % at proxy scale for ≈ +3.3 h). No GPU used.
  Write-up docs/notes/57-prior-channel.md. Slot closed; no third family above the 0.3 MB bar on my list.
