# Slot 67 (fresh explorer): the priced objective and where in-sample memorisation sits

_2026-11-25. Code: branch `exp/67-priced-objective` (worktree `$HP_WORK/wt/67`), `harness/explore67/`. Runs:
`$HP_WORK/runs/67/`. Held-out package: `$HP_WORK/pkg/s67-k40p1`._

## Families considered (written before reading the main line), with what happened
| # | family | number questioned | ceiling on paper | outcome |
|---|---|---|---|---|
| 1 (claimed) | size term λ priced at S's rate (container ×2, coder slope 0.77 / 0.51) | size penalty's byte–loss trade | 0.33 MB if λ off 2×, 0.58 MB if 2.6× | **dead by reading** (below) |
| 2 | capacity reallocation: the network memorises in-sample what the CPU side codes free | "share of the 487 M tokens the network must learn" | 0.3 MB only if ≥ ~17 % of memorisation sits on CPU-easy rows | measured (§2) |
| 3 | is the ~700-epoch regime converged? | 700 epochs | 0.2–0.5 MB | dead by reading |
| 4 | int8 (VNNI) kernels to free transformer hours | price of a CPU hour | ≤ 0.4 MB | dead by reading: int8 activations already shipped, inference bandwidth-bound on int4 weights; slot 08's |
| 5 | analysis network only in comp9 (non-causal per-document latents) | weights paid twice | ≈ 0 | dead on paper (text-VAE posterior collapse; slot 17 ≈ 0) |
| 6 | Re-Pair over dictionary codes to cut rows | — | < 0.2 MB | dead on paper (slots 34, 22) |
| 7 | seed-dithered second weight copy as a 0-byte ensemble | — | ≈ 0 | dead on paper (25, 53) |
| 8 | jointly trained per-document cluster code | — | < 0.1 MB | dead on paper (17, 61) |
| 9 | judge-machine time conversion | the 5 h headroom | risk only | slot 64 already noted it |

## 1. The size term's price (claimed family): dead by reading
Pre-registered kill: implied λ within 1.9× of S's price and no re-scored arm better than shipped by > 50 KB.
* Slot 04 swept λ ×1 / ×1.5 / ×2 / ×2.6 / ×3 at full scale (exact NP2 bytes, strict CE). Slot 24 then measured the
  coder slope **on those λ arms** (l3x20 0.768 to 30 % of the stream, p2l26x 0.786, p2l2x20 0.755). Re-ranked at the
  coder the optimum is λ ≈ 5.75e-9; the shipped candidate p2l2x20 uses 5.4e-9 (k ≈ 1.06, ≤ 10 KB left).
* Upstream's λ (2.7e-9) was off by k ≈ 2, but correcting it was worth only ≈ 95–130 KB (l1x20 vs l2x20), ~3× less
  than my exponential rate–distortion model predicted, and the main line already took it (S = 93,251,989).
* The worry that λ-bought capacity lands on hard bytes (slope 0.51) does not apply: the slope was measured on the λ
  arms themselves.

## 3. Epochs: dead by reading
QAT is converged (20 vs 40 epochs no gain at matched bytes; restarting QAT from shipped +51..+200 KB). A better bf16
parent keeps ≈ 20–25 % of its gain through QAT (parent2), so even beehive's e930→e1344 gain (~0.02 b/tok) is ≈ 0.19 MB
for ~300+ GPU-h. Slot 66 measures QAT retention of capacity changes separately.

## 2. Where does in-sample memorisation sit? (measured, killed)
**Question.** Slot 09 bounded a "complementary" objective by the transformer's *loss* share on CPU-easy rows (1.3 %).
A memorising in-sample model can have low loss on repeated material *because* it stored it in weights paid twice, so
loss share is not capacity share. Measure where the in-sample advantage sits instead.

**Method.** Slot 33's from-scratch rung parents (ctl.c16/32/64/128 of k40/k20/k10; 267 k / 494 k / 966 k params,
≈ 0.02 params per token like the full model) on two document sets: s33-k40 (documents ≡ 0 mod 40: in-sample for
every rung, because rungs nest) and a new package s67-k40p1 (documents ≡ 1 mod 40, 4,312 documents, 12.56 M scored
rows: no rung trained on them). Rows binned by the PPMd prior's probability of the target (the network's own CPU
input). `harness/explore67/heldout67.py` (GPU job 18481798, 0.3 GPU-h), `ana67.py`. Per-row sums equal the model's
forward loss to 1.6e-7; k40_c128 reproduces slot 33's eval0 exactly.

**Result (k40 c128; the other 11 models agree within ±0.2 points).**
| PPMd prior p(target) | rows | in-sample bits/row | held-out | advantage/row | PPMd Δ (difficulty) | share of advantage |
|---|---:|---:|---:|---:|---:|---:|
| < 0.1 | 33.3 % | 4.634 | 4.851 | 0.217 | 0.016 | 74.2 % |
| 0.1–0.5 | 20.3 % | 1.501 | 1.599 | 0.098 | 0.001 | 20.3 % |
| 0.5–0.9 | 16.8 % | 0.333 | 0.360 | 0.027 | 0.000 | 4.7 % |
| 0.9–0.99 | 16.4 % | 0.041 | 0.045 | 0.004 | −0.000 | 0.7 % |
| ≥ 0.99 | 13.3 % | 0.004 | 0.004 | 0.001 | 0.000 | 0.1 % |

* Share on p ≥ 0.9 rows: **f = 0.6–0.8 %** in all 12 models, flat in N and in epochs. Pre-registered bound
  U = f · min(M, 2.32 MB) · 0.77 = **10–14 KB** (kill line 0.3 MB). Even uncapped and counting p ≥ 0.5 rows: ≤ 0.29 MB.
* The network does not memorise what PPMd and the match channel already hand it as inputs. Its in-sample capacity
  goes to the rows that are hard for the CPU side, which is where S wants it. **Dead.**

**Side facts for others.**
* In-sample advantage (held − in): 0.065–0.116 bits/token (3.3–6.1 %), growing ≈ +0.016 per doubling of epochs at k40,
  i.e. 4.8–5.4 bits per parameter at c128, falling with N. Slot 28 assumed ~2 bits/param from the C40 pilots. These
  rung models are bf16, so int4 QAT should hold less. Even so, 5 bits is still below the 7.7–8.5 bits a parameter
  must earn, so 28's conclusion stands.
* Held-out documents are readalike neighbours of in-sample ones (≡ 1 vs ≡ 0 mod 40), so the advantage is if anything a
  lower bound on memorisation; the class split is the measured quantity.

## What I would try next
Nothing on my list clears the bar. The three numbers I questioned (λ's price, epoch convergence, the share of rows the
network must learn) all hold. In-sample capacity already sits where the CPU side is weak. One open, cheap thing:
the rising in-sample advantage with epochs (+0.016/doubling at the rungs) says the full model's QAT endpoint is
still capacity-limited rather than exposure-limited, consistent with slot 66's retention question. That is theirs.
