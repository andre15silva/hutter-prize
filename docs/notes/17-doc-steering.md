# Slot 17 (fresh explorer): encoder-optimised per-document side information — negative at the head

Branch `exp/17-doc-steering` (worktree `$HP_WORK/wt/17`), code and result JSONs in `harness/explore17/`.

## Idea
The compressor knows each whole article before coding it. Let comp9 optimise, per document, a small continuous code
(steering vector / logit bias / temperature / prior-mixing offset) that minimises that document's code length under
the frozen shipped transformer, and send it as side information in archive9 (paid once; the decoder only adds it,
~zero decode time). Net gain = NLL reduction - bits of the code. Different from dynamic evaluation (07: causal, paid in
CPU) and from topic rows / per-window coder settings (10, 11: codebook choices).

## How measured (L0-style, CPU, exact on two real slices)
* Input: slot 07's captures of the frozen strict model in stream order (`runs/07-dyneval/p1/{A19,B150}/capture.capture.npz`:
  final AttnRes read x, target, PPMd prior, strict log p, document id). A19: 349 docs, 1,918,387 scored rows;
  B150: 332 docs, 1,905,542 rows (mean 5.5-5.7 k rows per doc).
* Head re-implemented as in slot 07's `fwsim.py` (float path, no int8 rounding of xn): reproduces the strict bits to
  2.5e-5 relative (A19 2,675,870.7 vs 2,675,938.2 bits).
* Per doc, L-BFGS optimum of: temperature t (1), prior-mixing offset dw (1), both (2), logit bias b (208), final-state
  steering z (192). Two-part code: quantise (step delta x across-doc std), cost = empirical entropy of the quantised
  integers pooled per dimension, gain re-measured at the quantised values. Low-rank: basis = SVD of the even docs'
  optima, coefficients fitted and coded on the odd docs (cross-fitted).
* Jobs 18376973 (test), 18376985 / 18376986 (full, all variants), 18377573 / 18377574 (low rank, no offset).
  Outputs `$HP_WORK/runs/17-steer/head-{A19,B150}-{full,nomean}.json`. ~4 core-h in all.

## Numbers
| variant | oracle gain per doc (free bits) | noise floor k/2 nats | best two-part net (fraction of bits) |
|---|---:|---:|---:|
| temperature (1) | 1.1 / 1.0 bits | 0.72 | -0.007 % / -0.007 % |
| prior-mix offset (1) | 1.1 / 0.9 | 0.72 | -0.007 % / -0.008 % |
| both (2) | 2.3 / 2.0 | 1.44 | -0.020 % / -0.018 % |
| logit bias (208) | 150.7 / 151.1 | 150.1 | -3.3 % / -2.7 % (full); rank 1..8 cross-fit: -0.002 % .. -0.027 % |
| final-state z (192) | 141.2 / 143.7 | 138.5 | -3.4 % / -2.9 % (full); rank 1..8 cross-fit: -0.002 % .. -0.026 % |

(A19 / B150.) The in-sample oracle gain equals the gain that k free parameters get from noise alone (k/2 nats per
doc): the real per-document signal at the head is ~1-5 bits per document of ~7,700 bits (< 0.05 %), and every
quantised code costs more than it saves. Rank-1 cross-fitted codes gain ~0.1 bits per document.
Supporting fact (same captures): the first 16-512 rows of a document are *cheaper* than its steady state
(A19 0.60-1.10 bits/token vs 1.44; B150 0.97-1.48 vs 1.64): the in-sample model identifies the document from its
first rows, so there is no "which document is this" uncertainty left for side information to remove.
First crossfit run (18376985/6) used the mean of the even-doc optima as a free global offset: that offset *hurts*
(-2.4 % / -2.1 % logit bias, -0.2 % z; outlier docs), so those rank rows are reported against the wrong base; the
no-offset rerun (18377573/4) is the valid one.

## Bytes of S
Head-level per-document side info: best net -0.002 % of article bits, i.e. ~0 KB (−1..−2 KB). Dead.

## Not tested (needs GPU) and what I would do next
* Steering inside the network (MLP-down output of block 7 / 11), same two-part protocol:
  `harness/explore17/steer_mid.py` + `steer_mid.sbatch` (1 A100, ≤ 3 h; syntax-checked only, the loader path mirrors
  slot 07's `dyneval.py`). Prior: small (head signal ~0, in-sample model, 07's adaptation gains ~0.002 bits/token).
  Kill if rank-1..16 cross-fitted net < 0.1 % of bits.
* Family switched (plateau rule): see board/log.md.

## Update 2026-11-20 ~09:00Z — mid-network steering (GPU job 18377699): negative, family closed
`steer_mid.py`, 1 A100, 2 h 49 min. z (192) added to the MLP-down output of block 7 or 11, per-document L-BFGS
(15 iterations), documents <= 32,768 rows (A19 346 docs / 1,808,173 scored; B150 325 / 1,576,754). Result JSON
`harness/explore17/steer_mid-18377699.json`.

| site | oracle gain (free bits) vs noise floor k/2 nats | best cross-fitted two-part net (rank 1 / 4 / 16), bits on the odd half |
|---|---|---|
| A19 L7 | 56,074 vs 47,921 (+8,150 = 0.32 % of bits, in-sample) | −74 / −393 / −2,017 |
| A19 L11 | 50,700 vs 47,921 | −108 / −269 / −1,675 |
| B150 L7 | 54,121 vs 45,012 (+9,100 = 0.34 %) | −74 / −417 / −1,716 |
| B150 L11 | 48,027 vs 45,012 | −124 / −464 / −1,789 |

Inside the network there is a little real per-document signal above the noise floor (~25 bits per document at
layer 7, in-sample, with free bits), but no quantised low-rank code recovers it: best net −0.005 % of bits, far
below the 0.1 % kill line. The global mean of the per-doc optima hurts (−0.4..−1.2 %). **Family dead: ~0 KB.**

## Second family: automated screen for new context models (slot 09's dump)
`harness/explore17/cmscreen.c`: per stream byte of slot 09's L1 dump (job 18364229, article zone 18.93–49.6 MB,
30,675,930 bytes), 24 candidate hashed count models (raw order 1–64, '@'-free normalised order 4–48, word,
2-word, skip-word, column contexts) mixed with the leader's final probability of the true byte by a Bayes mixture
of linear weights per bucket (an exact code given the final; a lower bound on what the coder's mixer would get).
* Against the final (job 18377704): every candidate −5..−118 bits (−0.0003 %..0.0000 %), i.e. the mixture's regret.
* Sensitivity check, tf alone as the base (job 18378564): fxcm recovers 0.31 % of tf's bits in this screen, while the
  leader's whole CPU stack is worth 3.3 % in the coder (tf 1.3604 vs final 1.3153 bits/byte): **the linear byte-level
  screen sees ~1/10 of real mixing value.** My count models reach at most 0.002 % even against tf alone.
* Verdict: no generic hashed-context memory adds anything visible next to the final, but the screen is too weak to
  certify < 0.1 % (weak negative). A decisive screen needs per-bit final probabilities (logistic mixing at bit level):
  extend `L1_DUMP` with the final's stretched p per coded bit (~32 B/byte, ~1 GB per 30 MB of stream; one 6-h L1
  prefix run), then screen bit-level candidates with a logistic mixer + SSE. Candidates should be input-specific
  memory (per the lead: static structure is already in the transformer).

## Update 2026-11-20 ~15:45Z — bit-level screen (per-bit dump + logistic mixer), validated against an fxcm ablation
**Dump.** Branch `exp/17-bitdump` @374d6b2 (from `exp/09-l1dump`): `L1_DUMP` also writes one 24-B record per coded bit
from stream offset 18,930,000 (`L1_DUMP_BITS_PATH/_FROM`): position, bit context (partial byte), bit, transformer-live
flag, the coder's final logit, tf and ppmd inputs, and fxcm's TRUE final input (captured before any L1 neutral
override). Builds 18378585 (`17-bd`, `-DL1_HARNESS=1 -DL1_DUMP=1`) and 18378586 (`17-bd-fxn2`, + `-DL1_FXCM_NEUTRAL=2`);
L1 run **18378601** (both builds, to 49,605,930 = 10 %, 5 h 27 min, 2 cores each), results `$HP_RUNS/17-bd10/{17-bd,
17-bd-fxn2}/` (`l1_bits.bin` 5.2 GB each). Checks: the control's per-byte dump is identical to slot 09's (18364229)
in every byte and cost (the instrumentation is output-neutral); per-bit final costs sum to the per-byte ones (±1 bit).

**Exact ablation loss (validation target).** fxcm neutral-2 vs control on the article zone 18.93–49.6 MB (30.68 MB):
+521,405 bits = +65.2 KB = **+1.29 %** (2.12 KB per MB; slot 02 measured 3.2 KB/MB over the first 3.5 MB of
articles, and on our first 2.3 MB it is 3.4 %: the effect falls with the stream).

**Screen** (`harness/explore17/bitscreen.c`): per coded bit, an online logistic mixer over [final logit, candidate
inputs, bias], weight sets selected by bit position x candidate confidence x |final logit| (128 sets), optional
second layer (mixers selected by partial byte and by previous byte), optional APM; "base" = the same stage on the
final logit alone. Costs are exact sequential code lengths.
* Validation (fxcm's true final input added to the neutral-2 final): recovers **122,302–142,295 bits = 0.30–0.35 %**
  of the 1.29 % true loss: **the screen sees ~1/4 of a model's in-coder value** (it cannot reproduce the 544
  fxcm inputs to 24 layer-0 mixers, their selectors, SSE and BITLSTM). On the first 2.3 MB it saw ~1/3.
* Control (re-mixing tf + ppmd, already inside the final): −0.015..−0.018 % (the stage's regret floor).
* Candidates (input-specific memory: raw order 6/12/24/48, '@'-free order 6/12/24, word / 2-word / skip-word, fast
  order 2/3), jobs 18381080/82 (2^22 tables) and **18381117** (2^26 tables, same result):

| candidate set | vs final (control run) | vs control floor | x4 (sensitivity) |
|---|---:|---:|---:|
| raw order 6,12,24,48 | −0.006 % | +0.012 % | ≤ 0.05 % |
| '@'-free order 6,12,24 | −0.004 % | +0.013 % | ≤ 0.05 % |
| word, 2-word, skip-word | −0.008 % | +0.010 % | ≤ 0.04 % |
| fast order 2,3 | −0.034 % | −0.017 % | 0 |
| all eight | −0.027 % | −0.009 % | 0 |

On the neutral-2 run the same word candidates gain +0.03 % (they overlap fxcm). Early in the zone (first 2.3 MB)
the word set showed +0.023 %; it fades as fxcm/PPMd warm up.

**Verdict.** Generic input-specific memory (deep / case-normalised hashed contexts, word contexts, fast local
statistics) adds nothing visible next to the leader's final: even scaled by the screen's 1/4 sensitivity every set is
< 0.05 % (≤ ~40 KB of S before its CPU cost), below the 0.1 % line. Moderate confidence: the screen is validated on
one strong model (fxcm) only; a candidate that the coder could exploit through selectors rather than as an input
would be under-counted more. Plateau rule: linear screen, bit screen (2 configurations), larger tables: no
improvement -> family closed.
**Reusable:** the per-bit dump + screen is a cheap (5-min) proxy for "does a new CPU model add information", with a
measured sensitivity of ~1/4 against an exact L1 ablation; use it with that calibration.
