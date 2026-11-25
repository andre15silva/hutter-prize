# Slot 57: the CPU -> network prior channel (fresh explorer)

_2026-11-25. Branch `exp/57-prior-channel@2ac20ce` (worktree `$HP_WORK/wt/57`), code `harness/explore57/`
(`prior_proxy.py` = slot 32/37's CPU replica + `--prior/--prior_row0/--dump`; `ppm_prior.cpp` = slot 52's PPM-C tool +
word/sparse context modes; `latemix.py` = online row-level geometric mixer). Evidence `$HP_WORK/runs/57/` (`*.json`,
`logs/`). CPU ≈ 50 core-h. GPU: none._

## Answer
**Dead.** A better per-row CPU distribution fed into the transformer does not pay: (1) the trained network's response
to prior quality flattens near PPMd (marginal pass-on 0.05 of a prior gain, against 0.27 lower down the curve), and
(2) late mixing of the same CPU information recovers most of what early fusion gives (81–86 % of the whole prior's
value, 87 % of the C5 → P step when the late mixer has the same experts), so a stronger early prior mostly duplicates
what the coder's mixer already gets. Best case at proxy scale: −0.0014 bits/token (−0.07 %) for a prior 1.7 %
better than PPMd, before the ≈ 3 h and several GB of RAM such a prior would cost. Pre-registered kill line 2 met (19 % < 25 %).

First pick (long-memory / stateful training) withdrawn before measuring: slot 55 had it (`board/slots/57-long-memory.md`).

## Method
* Proxy: slot 32's replica unchanged (d 72, m 384, L 8, `[KDA×3, attn]×2`, AttnRes, value embeddings, prior embedding +
  prior-logit mixing, 729,334 params), C40 coder stream positions 16 M .. 22 M (5,999,616 scored rows, T 512), 4 epochs,
  seed 0, lr 2e-3, in-sample. Only the prior input differs between arms.
* Priors (row i = distribution of token i+1, aligned with the real prior; checked: shifted by one row the CE jumps to
  14–17 bits): real PPMd (P); PPM-C order 5 (C5) and order 2 (C2) over the 208 token ids with 16 M rows of history
  (slot 52's tool); flat (F); **P+** = an online geometric mixture of PPMd with PPM-C orders 1/2/3/5/8, a word-context PPM
  (previous 1–3 words + partial word, token 11 = separator) and a sparse-context PPM (jobs 18477821/822, 901–903, 915,
  917; mixture 18478002).
* Late mixing (`latemix.py`): the arm's dumped full output distribution mixed online with CPU experts by a log-linear
  mixer (16 weight sets by tf confidence × agreement, causal in 256-row chunks). Same mixer for every arm. It is much
  weaker than the coder's bitwise mixer + SSE, which would recover even more of the CPU information for the weak-prior
  arms, so the early-fusion advantages below are upper bounds.

## Numbers (in-sample bits/token, 5,999,616 rows)

| arm | prior alone | transformer alone | + late PPMd | + late PPMd & 7 PPM-C | + late P+ prior | job |
|---|---:|---:|---:|---:|---:|---|
| F (flat) | 7.700 | 2.3072 | 2.0161 | 1.9980 | 2.0274 | 18477869 |
| C2 | 3.543 | 2.2788 | 2.0104 | 1.9814 | 2.0233 | 18477871 |
| C5 | 2.769 | 2.0588 | 1.9955 | 1.9604 | 2.0022 | 18477870 |
| P (real PPMd) | 2.3615 | 1.9474 | 1.9470 | 1.9460 | 1.9469 | 18477868 |
| P+ (stronger prior) | 2.3204 | **1.9453** | 1.9457 | 1.9536 | **1.9446** | 18478136 |

Late-mix jobs 18479593–4, 638–9, 667–8, 803–4, 839–846, 18480229–236.

* **Pass-on slope** of prior quality into the trained transformer: C5 → P: 0.1114 / 0.4071 = **0.27** (pre-registered line
  0.15: passes); **P → P+: 0.0021 / 0.0411 = 0.05** (the marginal slope at the operating point); after late mixing
  0.0014 / 0.0411 = 0.034.
* **Early vs late** (pre-registered kill 2: mix(F) − mix(P) < 25 % of tf(F) − tf(P)): with late PPMd 0.069 / 0.360 = **19 %**,
  with late PPMd + 7 PPM-C 0.052 / 0.360 = 14 %. Early fusion keeps under a fifth of its value once the coder mixes the same
  CPU distribution in late. Between C5 and P (a better early prior, not a missing one) the share kept is 0.049 / 0.111 =
  44 % with late PPMd only and 0.014 / 0.111 = 13 % when the late mixer also has the seven PPM-C experts; between P and P+
  it is 0.0014 / 0.0021 ≈ 65 % of an already tiny gain (one seed).
* **Achievable prior gain:** cheap CPU models (PPM-C orders, word and sparse contexts) mixed with PPMd online give only
  dP = 0.041 bits/token (−1.7 %); a static mix with PPM-C o5 gives −0.6 %. A ~4 % better prior would need a real
  bitwise CM evaluated on every node of the byte tree.
* Caveats: one seed (slot 32's seed sd at 8 epochs ≈ 0.006 bits/token; the P vs P+ arms share seed and data order, so their
  difference is less noisy, but 0.002 is still within plausible noise); the proxy's 512-row windows make it lean on the prior
  far more than the real model (whole-document KDA state, 2,048-row attention, 9.3 M parameters), so every real-scale
  number is smaller still.

## Bytes of S
Upper bound from the proxy: −0.0014 / 1.947 = −0.07 % of the transformer-live payload (83.3 MB) ≈ −60 KB gross. Cost: seven
extra count models at ≈ 3 µs per row and model plus the mixer over 544 M rows ≈ 3.3 h (≈ +280 KB at 85 KB/h) and several GB
of RAM for the order-8 and word tables (the order-8 model alone holds 30 M nodes after 22 M rows). **Net ≈ +220 KB (worse);
charted as −220 KB, extrapolated.** Confidence that the family cannot reach 0.3 MB: high (two independent reasons, both
measured in the direction that favours the idea).

## What I would try next
Nothing in this family. The one variant not run is a bitwise CM evaluated on all 207 nodes of the byte tree as the prior
(an lpaq-class prior, dP ≈ 0.25?). It is not worth running: the slope flattens toward the strong-prior end (0.27 → 0.05),
so even 0.05 × 0.25 ≈ 0.012 bits/token in the transformer alone shrinks to ≈ 0.002–0.005 at the coder after 13–44 %
survival for ≈ 2–3 h and ≈ 1 GB, and the coder already late-mixes fxcm,
which is stronger than lpaq. The rest of my list is below the 0.3 MB bar on facts measured by others (digits 3.5 % of bits;
rows-per-byte buyers dead in slots 54/55; pause rows weaker than spelled rows; time has no buyer above ≈ 85 KB/h).
