# Slot 37: zero-byte auxiliary multi-token prediction (fresh explorer)

_2026-11-24. Branch `exp/37-mtp-aux` (worktree `$HP_WORK/wt/37`), code `harness/explore37/mtp_proxy.py` + `run.sbatch`.
Evidence `$HP_WORK/runs/s37/*.json`, logs `$HP_WORK/runs/s37/logs/`. CPU ≈ 105 core-h. GPU: none, and none requested._

## Answer
**Negative in all three regimes. Dead.** Auxiliary heads that predict token t+2 from the state at t are dropped before
shipping, so they cost 0 bytes and 0 run time. They do not lower next-token cross-entropy in-sample on slot 32's CPU replica.
* **Learning regime** (6 M tokens, 8 epochs): the sequential head is ahead by 0.1–0.25 % for the first 2–3 epochs, then
  ends at **+0.04 % / +0.77 %** (seeds 0 / 1). The linear head ends at +0.53 % / +1.13 %.
* **Memorisation regime** (1 M tokens, 48 epochs, same number of steps): +18.5 % (seq) and +24 % (lin). The auxiliary task
  takes capacity that next-token memorisation needs. This is the regime closest to the real model (~700 epochs,
  capacity-bound).
* **Insertion route** (fine-tune slot 32's trained `baseS` for 4 epochs; the only route a ≤ 40 GPU-h request could take):
  +1.35 % (seq) and +2.37 % (lin) against slot 32's paired control.
* **Annealed auxiliary weight** (0.3 → 0 linearly over the run), the curriculum form: also behind the control at every
  logged epoch (numbers below).

## First pick withdrawn
Before reading the repo I picked "cold-start priors for the coder's online learners" (`board/slots/37-cold-start.md`).
Slot 11 had already listed it as its family G and logged a weak negative (gain over the transformer flat from 15 to 49.6 MB).
The lower slot wins, so I switched.

## Method
* Proxy: slot 32's replica unchanged (d 72, 8 layers `[KDA×3, attn]×2`, AttnRes, value embeddings, PPMd prior embedding +
  logit mixing, 729,334 params; the real C40 coder stream and its PPMd prior from stream position 16 M; scored in-sample on
  every position). `--mtp none` reproduces slot 32's script to the printed digit (4-step loss 2.5996 for both), and the
  MTP modules are initialised under a separate RNG, so the trunk init and data order match the paired base exactly.
* `lin`: h = rms(x + A·x) (A zero-init) → shared unembedding, predicts t+2 (Gloeckle et al. 2024, light form).
  `seq`: DeepSeek-V3 module: h = Proj([rms x_t ; rms emb(tok_{t+1})]) + ReLU² MLP → shared unembedding, predicts t+2.
  Auxiliary weight 0.3 (constant, or annealed with `--mtp_anneal 1`). Score = next-token CE only.

## Numbers (in-sample bits/token, final evaluation over all positions)
| regime | arm | seed | final | paired base | Δ | job |
|---|---|---:|---:|---:|---:|---|
| 6 M × 8 ep | lin | 0 | 1.85818 | 1.84832 (s32 base0) | +0.53 % | 18451921 |
| 6 M × 8 ep | lin | 1 | 1.86349 | 1.84273 (s32 base1) | +1.13 % | 18451923 |
| 6 M × 8 ep | seq | 0 | 1.84911 | 1.84832 | +0.04 % | 18451922 |
| 6 M × 8 ep | seq | 1 | 1.85681 | 1.84273 | +0.77 % | 18451924 |
| 1 M × 48 ep | none | 0 | 0.86551 | — | — | 18451925 |
| 1 M × 48 ep | lin | 0 | 1.07631 | 0.86551 | +24.4 % | 18451926 |
| 1 M × 48 ep | seq | 0 | 1.02572 | 0.86551 | +18.5 % | 18451927 |
| insertion, baseS + 4 ep | lin | 4/d10 | 1.84578 | 1.80301 (s32 c_base) | +2.37 % | 18451928 |
| insertion, baseS + 4 ep | seq | 4/d10 | 1.82735 | 1.80301 | +1.35 % | 18451929 |
| insertion, annealed | seq | 4/d10 | 1.81516 | 1.80301 | +0.67 % | 18453142 |
| 1 M × 48 ep, annealed | seq | 0 | see log | 0.86551 | epoch 20: +3.7 % (train bits) | 18453143 |

Seed spread of the base at 8 epochs: sd 0.006 (0.33 %) (slot 32). Paired insertion controls agree to ±0.00005.
Job 18451920 (my own base0 rerun) logged no epoch in 43 min and was cancelled; slot 32's base0/base1 serve as the pairs.

## Bytes of S
None of the arms gains. Taking the insertion route's best arm (seq, +1.35 %) to the real model would cost about
+0.019 bits/token, i.e. **≈ −0.9 MB of S**. The gain that would be needed to justify a GPU run (≥ 0.1 %) is not seen in
any regime. Confidence that MTP cannot help the shipped model: high in the memorisation regime, which is the relevant one.

## What I would try next
Nothing in this family. Annealing does not rescue the auxiliary task, and the early lead in the learning regime is a
learning-speed effect (the same pattern slot 32 found: it shrinks with training). Families still on my list: a numeric-value
expert (≲ 0.1 MB ceiling, digits are 3.5 % of bits at 1.43 bits/byte); test-time views (dead by arithmetic: one KDA pass
costs 26.5 h); absolute file position as an input (dead by slot 17's finding that documents are recognised from their
first rows).
