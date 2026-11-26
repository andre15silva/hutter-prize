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
Gaps are arm − ftlr0.0005/ctl in bits/token, from the rung's in-sample evaluation. Noise (ctl2 − ctl) is ≤ 1.1e-4.

| arm | epoch | k40 (267 k) | k20 (494 k) | k10 (966 k) | ln-N prediction at 9.29 M | corrected (/0.79) |
|---|---:|---:|---:|---:|---:|---:|
| s4w2048 | 4 | +0.0428 | +0.0477 | +0.0382 | +0.0319 ± 0.0378 | |
| s4w2048 | 8 | +0.0350 | +0.0395 | +0.0308 | +0.0251 ± 0.0346 | |
| s4w2048 | **16** | **+0.0289** | **+0.0311** | **+0.0254** | **+0.0202 ± 0.0206** | **+0.0255** |
| s4w512 | 4 | +0.0426 | +0.0467 | +0.0379 | +0.0312 ± 0.0341 | |
| s4w512 | 8 | +0.0347 | +0.0383 | +0.0299 | +0.0231 ± 0.0313 | |
| s4w512 | **16** | **+0.0286** | **+0.0300** | **+0.0242** | **+0.0176 ± 0.0188** | **+0.0222** |

**Verdict: KILLED at the pre-registered line.** The corrected prediction exceeds +0.0047 for both arms (×4–5), and so
does even the largest rung on its own (+0.024).

What this means in S for 4 swaps at r = 1, priced at 46.6 KB per 0.001 bits/token:

| arm | bits cost | bytes saved | net ΔS | hours |
|---|---:|---:|---:|---|
| s4w2048 | +1.19 MB | −0.32 MB | **+0.87 MB worse** | +4.1 h on top |
| s4w512 | +1.03 MB | −0.32 MB | **+0.71 MB worse** | time-neutral |

In attempts.tsv these are −1,216 KB and −713 KB.

Readings:
1. **Healing is slow, and it is the same at every rung.** At k40 the gap is +0.085, +0.055, +0.043, +0.035, +0.029 at e1,
   e2, e4, e8, e16. Four fresh window mixers do not recover in 16 epochs what the four KDA mixers held, even though they
   have half the bytes. A damaged start overstates a fully trained gap. But the ladder is calibrated in this same mode
   (slot 33: the full-scale truths are damaged fine-tunes), and the gap would have to shrink 5× to reach the line.
2. **W = 512 ≈ W = 2048 at every rung** (≤ 0.0011 apart). What the window mixers add is local attention, nothing that
   needs reach. The 2,048-row reach stays with the four existing layers, which is consistent with slot 20.
3. **The KDA mixer is the better use of bytes here, by at least 2× per byte against a shared-KV window mixer.** Together
   with slot 69 (extra query heads), this says attention is no buyer of run time in either direction: neither more of
   it per layer nor more layers of it.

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
This family is closed. Its close variants are covered by the same numbers:
* **Fewer swaps.** Per-swap economics are linear in the count.
* **Shorter windows.** W = 512 is already ≈ W = 2048.
* **The reverse direction (softmax → KDA).** Slot 20 shows the four window layers' reach is worth far more than their
  bytes.

I would not spend GPU on a from-scratch version. Slot 33 shows that from-scratch rung gaps for capacity removal are
2–3× smaller than the fine-tune gaps but have the same sign. Even a 2.5× smaller gap (≈ +0.009) is 2× over the line,
and slot 71 warns that short from-scratch comparisons flatter the smaller design.

My list has no family left above 0.3 MB. Two observations may be useful to the main line:
* The census block's headroom is bounded by the log-variance arithmetic of §4.
* The coder's copying of repeated spelled words is already near-free (1.2 bits per repeat within 4 KB).
