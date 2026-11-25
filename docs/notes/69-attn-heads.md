# Slot 69 (fresh explorer): attention query heads as the buyer of run time — negative

_2026-11-25. Code: branch `exp/69-attn-heads` (worktree `$HP_WORK/wt/69`, from `exp/44-ladder-arch`), `harness/slot69/`
(`s69.py`, `rx7q_s69.py`, `plan69.py`, `test69.py`, `fit69.py`, `gpu/ladder69.sh`, `gpu/bind69.sh`). Runs:
`$HP_WORK/runs/69-heads/<rung>/h2`, fit in `runs/69-heads/fit69.json`. GPU: jobs 18482371 (fat A100, 57 min) and
18482983 (thin A100, 16 min) ≈ 2.2 thin-equivalent GPU-h on 2026-259. CPU: one login-node test (< 0.1 core-h)._

## 1. Question and the number it re-checks
Every "use the run time differently" idea so far died for lack of a buyer: the measured zero-byte transformer-side
buyers (loops 25, same-weight input views 53, KDA state 56) pay ≤ 40 KB per CPU-hour, while the cheapest hour on sale
costs ≈ 70 KB/h (slot 68's F3). That 40 KB/h was never measured on **attention**, the one place where trained evidence
says time is valuable: slot 20's retrained window arm (2048 → 1024: +0.0080 bits/token for 2.56 h) prices attention reach
at ≈ 140–180 KB/h, and slot 38's ablation map ranks attention query heads as the most valuable units per byte in the model
(eval0 104–2,759× their break-even). The leader runs 3 query heads per softmax layer on one shared KV head, a choice made
when time was binding; the query-head count was never varied.

If extra query heads bought ≥ 70 KB per hour net of their bytes, the 5.3 h of the limit that are unspent would be worth
≥ 0.3 MB on their own, and every freed-hours result (slot 08 batching, slot 22 separator folding, slot 10 link context)
would get a buyer.

Assumptions I did not make: that run time has no buyer; that 3 query heads are S-optimal; that eval0 head values predict
the value of *added* heads; that a ladder gain survives QAT (that is slot 66's question; I report r = 1).

## 2. Price of a head (exact arithmetic, no run)
* Bytes: one 64-wide query head on d = 192 adds a 64 × 192 query block and a 192 × 64 output block = 24,576 params.
  At 3.2 bits/weight and two copies: ≈ 19.7 KB of S. Two heads in each of the 4 softmax layers: 196,608 params ≈ 157 KB.
* Time: the fused shared-KV kernel (`attn.cpp`, `attn_impl_shkv`) runs QK scan, exp pass and PV per query head over the
  shared K/V rows. Windowed attention is 5.9 h for 12 head-layers (1.475 h per layer). An added head costs ≈ 0.43–0.49 h
  (one third of a layer less the shared K/V loads; beehive's per-head vs fused kernel difference). 8 head-layers ≈ 3.5–3.9 h,
  inside the 5.3 h unspent.
* Break-even on bytes alone: 157 KB / 46.6 MB per bit/token = **0.0034 bits/token**; ≥ 0.3 MB net needs ≥ 0.0080.

## 3. Method (pre-registered, board/log.md slot 69 entries of 2026-11-25)
* Arm **h2**: +2 query heads in layers 3, 7, 11, 15. New query rows drawn with the trainer's own init (kaiming uniform),
  new output-projection columns 0, same shared K/V head, RoPE, window, value embeddings. Each layer gets its own config
  copy with n_query_heads = 5. Function-preserving at insertion.
* CPU test (`test69.py`, k40 rung parent, sdpa + reference KDA): loss identical to the last bit for k = 1, 2, 3; parameter
  count +k·D·2d per layer; new q rows and o columns get finite nonzero gradients; no unused parameters.
* Ladder: slot 33's calibrated rungs in slot 44's fine-tune mode. Rung parents k40/k20/k10 `scratch/ctl.c128`, plan of
  `ftlr0.0005/ctl` (lr 5e-4, stop e16, same seed and data order), reference = that finished control. Prediction = OLS in
  ln(N/N_full) through the three rungs at e16, read at N_full = 9,285,596 (fit44's method).
* Kill line: predicted ΔCE > −0.0040 bits/token. Alive only if ≤ −0.0080.

## 4. Results
Gaps h2 − ctl, bits/token of the rung's in-sample evaluation (ctl2 − ctl noise ≤ 1.1e-4):

| epoch | k40 (267 k) | k20 (494 k) | k10 (966 k) | ln-N prediction at 9.29 M |
|---:|---:|---:|---:|---:|
| 4 | −0.0008 | −0.0009 | −0.0001 | +0.0008 ± 0.0021 |
| 8 | −0.0010 | −0.0013 | −0.0005 | +0.0003 ± 0.0030 |
| **16** | **−0.0015** | **−0.0021** | **−0.0009** | **−0.0003 ± 0.0049** |

Raw evaluations: k40 1.906778 vs 1.908242, k20 1.809695 vs 1.811823, k10 1.718399 vs 1.719344 (e16).

**Reading.**
1. **Killed at the pre-registered line** (−0.0003 > −0.0040). The heads learn something at every rung (gaps are 10–20×
   noise), but the largest rung keeps less than half of k20's gap at every epoch: the gain shrinks with size, the same
   pattern that killed selective attention (slot 44; its paper equates it with doubling the heads).
2. **No reading saves it.** Even the best single rung (k20, −0.0021) is below the bytes-only break-even (0.0034): two
   extra heads per layer do not pay for their own weights with the run time taken as free. The full-scale point estimate
   is worth ≈ 14 KB of bits against 157 KB of bytes. As a buyer of hours it pays **< 0 KB/h**.
3. Slot 38's very high eval0 values for attention heads measure how much the *trained* network relies on each head, not
   what an added head can learn; eval0 overstates added capacity here by two orders of magnitude.

**What it implies for the number re-checked.** The "≤ 40 KB/h, no buyer" verdict holds for attention width too. The only
measured high-value use of attention time stays the reach that is already bought (1024 → 2048). Freed hours still have
no buyer: this closes the last transformer-side buyer I could find that had positive evidence.

ΔS (attempts.tsv convention: run time charged at 85 KB/h): +14 KB (bits) − 157 KB (bytes) − 3.9 h × 85 KB/h ≈ **−476 KB**;
with the unspent hours taken as free, ≈ −143 KB. r = 1 (not QAT-tested; QAT would only shrink the bits term).

## 5. Families considered (written before reading the main line; outcome)
| family | number questioned / ceiling | outcome |
|---|---|---|
| A. batched prefill of inserted (uncoded) rows, more such rows as the hours' buyer | "an inserted row costs a coded row" | dead by reading: all inserted rows ≈ 2.7 h (slot 10), block cost C(n)/n ≈ 0.77 (slot 08) ⇒ ≤ 0.6 h ≈ ≤ 50 KB; buyer half is slot 54's (killed) |
| B. article order with retraining / cross-document carry | slot 10's tiny CPU proxy (flagged weak) | ranked down by reading: the first 512 scored rows of a page cost 0.948 bits/token vs 1.386 overall (slot 20 fixture): no cold-start excess to recover |
| C. integer-activation inference kernel | the 26.5 h as fixed | slot 08's family; and without a buyer freed hours are worth ≤ 40 KB/h |
| D. comp9 trains weights on CPU, ships them once | "weights paid twice" (re-checked by 64) | dead on paper: one epoch of the 9.3 M model ≈ 75 h on one core |
| E. multistream with adjacent-document round robin and shared CM tables | slot 19's split cost (distant chunks interleaved) | ≤ 4–5 h freed at C(4)/4 ≈ 0.79; needs a buyer — this slot shows none |
| F. temp disk as RAM for a second SEMCACHE | RAM full | ≤ 0.17 MB (slots 16/43), below the bar |
| G. mixer slack per row | slot 45's ≈ 0 | unquantified, likely small; not run |
| H. **attention query heads bought with run time (this slot)** | "transformer-side buyers ≤ 40 KB/h" | **killed** (ladder, above) |

## 6. Next
Not this family: one, two or three added heads are each below the bytes break-even at the rungs, and the trend in N is
toward zero. Closely related variants are dead with it (more KV heads cost more bytes for the same kind of capacity;
extra heads with short windows are cheaper in time but the bytes alone already fail). A KDA→softmax layer swap (same
bytes, ≈ +1.2 h per layer) is the one attention-side variant this does not cover; Kimi Linear's ablation puts the 3:1
ratio near the optimum, and this result suggests attention capacity is not under-supplied at full size, so I rank it
below the bar. My list has no family left above 0.3 MB.
