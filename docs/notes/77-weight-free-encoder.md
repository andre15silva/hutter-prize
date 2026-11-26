# Slot 77 (fresh explorer): a weight-free encoder via decoder-side information (Slepian–Wolf)

Branch `exp/77-weight-free-encoder` (worktree `$HP_WORK/wt/77`, code in `harness/slot77/`). Evidence:
`$HP_WORK/runs/77/`. Jobs 18484735 (row statistics), 18484774 (same + q-ranks of the top-128 p tokens); 2 cores ×
~6 min each, < 0.5 CPU core-hours in all, 0 GPU-h.

## Question
The container is counted twice only because `comp9` must run the transformer to drive the arithmetic coder. In
distributed source coding (Slepian–Wolf) the encoder needs only the *rate*, not the side information: it sends
hash/bin indices of the text and the decoder, which holds the weights, picks the most likely text consistent with them.
If that worked within 0.0615 bits/token (= 3,744,629 B × 8 / 487,298,491) of today's code length, `comp9` could drop
the container: **ceiling 3.74 MB of S**. No slot had priced this (12 and 31 tried to make comp9 *derive* the
weights; this asks whether comp9 needs them at all).

**Not assumed:** that comp9 must simulate the decoder (a lossless guarantee can come from offline verification plus a
shipped correction list); that "weights count twice" is a property of the rules rather than of arithmetic coding.

## Method
`row_dist.cpp` (from slot 03's `row_ce`): the entry's own engine (int4/int8, KV int8) with the shipped 2.0 weights on
slot 62's A19 fixture (349 full-package documents, 1,449,386 fed rows, 1,360,924 scored). Per scored row: rank of the
target under p (transformer) and under q (the row's PPMd prior, which is weight-free: encoder and decoder both have it),
Shannon H(p), Rényi H_1/2(p), and, for the 128 most probable tokens under p, their ranks under q.
The engine reproduces slot 62's CE exactly (1.416288 bits/token), so the rows are the coder's transformer channel.

Two scheme classes were simulated exactly on these rows (`analyse.py`, `analyse2.py`). The bin size M may depend only
on what both sides hold before the token (shape of q: H(q), H_1/2(q), 0.05/0.1-bit buckets, optimal M per bucket); the
decoder takes the most probable token under p inside the received bin; a misdecode is repaired from a correction list
that comp9 must ship (it cannot find misdecodes without the weights) and archive9 must carry, costing c_err bits for
both copies (20, 32 or 50 bits; 20 is generous: a position gap plus the token, twice).
* random binning: uniform hash into M bins (M on a ¼-bit grid);
* q-structured binning: bin = rank_q(x_t) mod M (separates the q-likely competitors that random hashing lets collide).

## Numbers (A19 slice, 1,360,924 scored rows)
| quantity | bits/token |
|---|---:|
| CE under p (today's transformer channel) | 1.4163 |
| Shannon H(p) | 1.4215 |
| **Rényi H_1/2(p) (cutoff rate: bounded sequential-decoding work)** | **2.2890** (+0.873 over CE) |
| CE under q (PPMd prior alone) | 2.6685 |
| E[log2(1 + rank_p)] | 0.691 (72.4 % of targets are p's top token) |
| kill line: CE + 0.0615 | 1.4778 |

| scheme (M from shape of q) | c_err = 20 | c_err = 32 | c_err = 50 |
|---|---:|---:|---:|
| random binning, H(q) × H_1/2(q) buckets (`a19.analysis.json`; also 6.24 at c_err = 80) | — | — | 5.49 |
| q-structured binning, no features | 4.95 | 6.00 | 6.72 |
| q-structured binning, H(q) × H_1/2(q) buckets | **3.38** (misdecode 5.4 %) | 3.89 | 4.40 |
| q-structured, M told the rank under p for free (unrealisable floor of the class) | 1.56 | 1.76 | 2.01 |

The best realisable scheme costs +1.96 bits/token over CE, 32× past the line; it would add ≈ 120 MB of payload to save
3.74 MB. Even the unrealisable oracle is +0.14 to +0.60 bits/token (2–10× past the line). The measured H_1/2 − CE gap
(0.87 bits/token, 14× the line) says no sequential decoder with bounded expected work can do better (Arıkan 1996:
guessing moments ↔ Rényi entropy of order 1/(1+ρ)); joint-typicality decoding at rate ≈ H needs exponential work, and
the decoder has about 5 spare hours against 26.5 h per transformer pass.

Why: 27.6 % of targets are not p's top token, the encoder cannot tell which (q's shape explains little of p's rank), and
every misdecode must be paid for in both programs. The information an encoder needs to drive a near-optimal code is the
predictive distribution itself.

## Verdict
Pre-registered kill line (board/log.md 13:05Z): both (a) H_1/2 − CE > 0.0615 and (b) best weight-free per-token scheme
> CE + 0.0615 bits/token. Measured (a) +0.873, (b) +1.96 (best realisable), +0.14 (unrealisable oracle). **Family dead.**
"Weights count twice" holds for any coder with feasible decoding: together with slot 12 (comp9 derives the weights:
≤ 52 % recovery) and slot 31 (comp9's copy coded with enwik9 as side information: ≤ 2.6 KB), the second copy of the
container is closed from all three sides.

## Rest of my list (all below the bar before compute)
| family | why it dies |
|---|---|
| integer-SIMD transformer decode as an hour supply | slot 08's family; leader already runs int8 activations/KV |
| boosted small second network on the mixture loss | must return > 2× its bytes; an equal-size independent model mixes for only −0.851 % (53) |
| CPU models on raw text, transformer on codes | the whole CM bank + mixers is ≈ 1.4 MB (landscape 7.1); a view change worth 0.3 MB would be +21 % of it |
| numeric relations in page metadata | slot 09's family (and 2.0 already codes revision ids against an interpolation) |
| masking capacity-hungry classes out of the training loss | slot 18: masking costs ≥ 0.045 bits/row even on PPMd-confident rows; freed capacity is worth ≈ 0.016 bits/row-equivalent (28's ×0.5 slope) |
| program bytes / cold-start priors | slots 11/76, 37 |
| jointly trained per-document latents | 17 measured the test-time form ≈ 0; article order already gives the topic; ≤ 0.2 MB |
| retrieval second view | 53 (same-weight view −0.039 %) and 54 (row classes) |

## Next
Nothing in this family. By-products: per-row p/q statistics for the A19 slice (`runs/77/a19.dist.bin`, 32-byte
records; `a19.qranks.u8`) for anyone who needs the shipped model's rank/entropy profile: 72.4 % top-1, H_1/2 = 2.29
bits/token, PPMd prior alone 2.67 bits/token on the same rows.
