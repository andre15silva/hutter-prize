# Slot 75 (fresh explorer): the KDA : window-attention layer mix — negative

_2026-11-26. Code: branch `exp/75-layer-mix` (worktree `$HP_WORK/wt/75`, from `exp/69-attn-heads`), `harness/slot75/`
(`s75.py` install, `rx7q_s75.py` wrapper, `test75.py` CPU test, `plan75.py`, `fit75.py`, `gpu/ladder75.sh`,
`gpu/bind75.sh`, `spellrep.py`). Runs: `$HP_WORK/runs/75-mix/<rung>/<arm>`, fit in `runs/75-mix/fit75.json`.
GPU: jobs 18484302 and 18484320 (thin A100, account 2026-259). CPU: login-node tests and screens only (< 0.2 core-h)._

## 1. Question
The leader's 16 layers repeat 3 KDA (linear-attention) layers then 1 window-attention layer. That pattern comes from
`cmix-neif-1.0`, chosen when run time was binding, and this project never varied it. Two exact facts make a swap
(a KDA mixer replaced by a shared-KV window-attention mixer) a candidate trade of bytes for hours:

* **Bytes.** At d = 192 a KDA mixer has 199,747 parameters: q, k, v, o (4 × 192²), three short convolutions, low-rank
  forget and output gates (2 × 24,576), β, and decay/bias vectors. A window mixer with 3 query heads and 1 KV head has
  98,306. A swap removes 101,441 parameters. At the container's mean of 3.180 bits/entry (slot 35), with two copies,
  that is **−80.6 KB of S per swap**.
* **Time.** The 2.0 profile gives windowed attention 1.475 h per layer, KDA 0.283 h per layer, and matmuls 15.3 h for
  9.29 M parameters. A swap at W = 2048 costs about **+1.03 h**. Attention cost ∝ Σ min(position, W) over the 172,458
  documents of the package (543.8 M rows), so the cost relative to W = 2048 is 0.305 at W = 512 and 0.566 at W = 1024.
  A swap at W = 512 is therefore **≈ time-neutral** (+0.45 − 0.28 − 0.17 h).

So four swaps at W = 2048 fit in the 5.3 unspent hours, and up to all twelve fit at W = 512. If a swap cost less than
0.0017 bits/token, it would pay; at ≤ +0.0005 bits/token per four swaps, it would clear the 0.3 MB bar.

## 2. Method (pre-registered, board/log.md 2026-11-26T08:05Z)
* Arms s4w2048 and s4w512: the KDA mixers of layers 1, 5, 9 and 13 are replaced by `pysrc.model.Attention`:
  * 3 query heads and 1 KV head, q/k RMS norm, RoPE, no value embedding;
  * window 2048 or 512 per layer (the flash-attention-2 varlen window is passed per call);
  * q/k/v at the trainer's own init, output projection 0.
  The model therefore starts as the parent with those four KDA mixers ablated: a damaged start (gate kind `damaged`).
* CPU test (`test75.py`, k40 parent, sdpa + reference KDA):
  * the zero-init swap equals the ablated parent to the last bit;
  * parameter accounting is exact;
  * every new tensor gets a finite nonzero gradient, and no parameter is unused;
  * the per-layer window acts. Copy-initialising q/o/k/v from the KDA mixer started worse than zero-init (5916 vs 5625
    nats on the test batch), so zero-init was used.
* Ladder: slot 33's rung parents k40/k20/k10 ctl.c128 and the plan of ftlr0.0005/ctl (lr 5e-4, stop e16, same seed and
  data). The reference is that finished control. Prediction: ln-N OLS through the three rungs at e16 (fit69's method).
  A positive prediction is divided by 0.79, the ladder's measured under-shoot on capacity removal (slot 33, p512).
* Kill line, per 4 swaps: KILL if the corrected prediction is > +0.0047 bits/token for both arms (then even 12
  time-free W = 512 swaps give < 0.3 MB at linear scaling). ALIVE if ≤ +0.0005.

## 3. Results
RESULTS_TABLE

## 4. Before claiming: two families killed cheaply
* **Joint density model of the census record block** (1,449,957 B, ≈ 320 bits per record; the leader codes residuals
  against an online ridge regression plus the 8 nearest places). The bits saved per value are ½·log2 of the
  residual-variance ratio. A 21 % cut needs ≈ 1.5 bits per value over ≈ 45 values, i.e. ≈ 8× lower variance. A 30 %
  variance cut is worth 0.26 bits per value (≈ 3.6 %). Ceiling ≈ 0.04–0.12 MB; dead by arithmetic.
* **Copy codes for repeated spelled words** (`spellrep.py` on slot 09's exact per-byte dump, articles 18.93–22.0 MB):

  | occurrence | cost per occurrence |
  |---|---:|
  | repeat within 4 KB | 1.18 bits in total |
  | repeat within 64 KB | 5.4 bits |
  | farther repeat | 7.5 bits |
  | first occurrence | 21.3 bits |

  The coder already copies, so there is nothing to take.

## 5. Families considered (written before reading the main line)
| family | ceiling | outcome |
|---|---|---|
| integer int8 × int4 inference kernel, hours sold to a buyer | 0.15–0.6 MB | slot 08's; the leader is already int8 |
| non-weight program bytes | 0.1–0.2 MB | slot 11: ≤ 16 KB |
| comp9-derived parameters shipped once | ≤ 0.15 MB | slot 12's |
| backlink / rare-word retrieved context rows | 0.1–0.5 MB | slot 54's (killed) |
| training loss steered away from CM-easy tokens | ≤ 0.2 MB | priced by 09/67 |
| document-level experts at fixed bytes | ≈ 0 | dense beats MoE per parameter |
| architecture family swap at equal bytes | 0.2–0.5 MB | needs a ~40 GPU-h from-scratch ladder |
| prefix/state caching for templated openings | < 1 h freed | no buyer |
| bits-back over equivalent tokenisations | ~3 KB | slot 11 |
| Hadamard rotation before int4 | ≈ 0 | rotation Gaussianises the weights, so entropy-coded rate rises |
| **KDA ↔ window layer mix (this slot)** | 0.3–0.5 MB optimistic | **killed** (§3) |

## 6. Next
NEXT_TEXT
