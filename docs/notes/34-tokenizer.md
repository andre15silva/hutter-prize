# Slot 34 — changing the transformer's unit (tokenizer / vocabulary): gate failed, no-go

_2026-11-24. Code: branch `exp/34-tokenizer` (worktree `$HP_WORK/wt/34`), `harness/slot34/` (`tok_proxy.py`, `summ34.py`,
`vocab_stats.py`, `run.sbatch`). Evidence: `$HP_WORK/runs/34-tok/*.json` (one per arm), `logs/`. CPU 59.3 core-h
(budget 50, overrun explained in §6). GPU: none._

## Answer
**No-go.** The pre-registered gate fails clearly. At equal parameters, a unit of one dictionary code is neutral early in
training. It falls behind today's one-row-per-byte unit as training goes on, and falls further at larger model sizes:
**+1.22 % bits per byte** at the larger pre-registered size after 32 epochs (2 seeds, spread 0.24 %). That converts to
**ΔS ≈ −0.70 MB (worse)**, where the kill line was +0.30 MB. Flat vocabularies are worse still, because of their
table bytes. Post hoc I made five attempts to make the merged unit win (§4). The best is still worse than the byte
model: +0.52 %, ≈ −0.24 MB. No ladder screen was run, and no GPU was used.

## 1. What the coder needs (read in `compressor/`)
After every completed byte the coder calls `Tf1Engine::Step(ppmd_dist, byte)`. It needs three things per byte:
* a 208-float distribution over the next byte (`Tf1Slot::SetProbs`, which the per-bit mixer turns into bit probabilities);
* a per-byte hidden vector (`LastHidden` / `LastKey`), read by BITLSTM and by SEMCACHE's keys;
* the fast-weight row `FwRow`.

PPMd runs per byte in any case. The dictionary codes are prefix-free (lead byte 0x80–0xCF: 1 byte; ≥ 0xD0: 2 bytes, or
3 if the second byte is ≥ 0xD0), and the segmentation is causal. A one-row-per-code model can therefore give exact
byte conditionals in either of two ways:
* **flat head:** marginalise the token softmax over the codes consistent with the bytes seen so far;
* **factorised head:** a global row per unit predicts the first byte, and a cheap local step predicts each
  continuation byte. That step takes the previous bytes of the unit and that byte's own PPMd prior.

The interface is not the obstacle. Two parts of the factorised form were not priced, because the gate failed before
they mattered: the per-byte state it would hand to SEMCACHE, BITLSTM and the fast-weight head, and the rebuild (engine,
package, the full ~500 GPU-h training chain, QAT).

## 2. Paper bounds
* **Freed time is worth 0.** U1 removes 16.9 % of the transformer rows over the full stream (slot 03), about 4.5 h. Slot 28
  showed that parameters are bound by bytes, not by time, and freed hours have no buyer.
* **Context reach is ≤ +0.10 MB.** At equal rows, U1 sees 1.20× the bytes. Slot 20 measured that a retrained window of 1024
  instead of 2048 costs +0.008 bits/token, so 1.2× buys at most ≈ 0.0021 bits/token ≈ 99 KB. This was credited in full.
* **Flat vocabularies are dead on table cost.** Each vocabulary entry costs ≈ 178 B per copy for its input and output
  rows at the shipped ≈ 3.6 bits/param (slot 03: 18,166 + 18,890 B for 208 rows). With value-embedding rows it is
  ≈ 280 B, so 356–564 B of S for two copies. On the C40 stream (job 18441390, 22.0 M bytes, 39,103 distinct
  multi-byte codes):

  | K most frequent codes given their own token | rows removed | table cost in S |
  |---:|---:|---:|
  | 256 | 5.0 % | 0.09–0.14 MB |
  | 1,024 | 8.4 % | 0.37–0.58 MB |
  | 4,096 | 12.5 % | 1.5–2.3 MB |
  | all 39,103 | 16.4 % | 14–22 MB |

  Slot 08's hashed n-gram input tables (2.1 M parameters) also gained nothing, so dedicated input rows are not a
  hidden lever either.
* **Literature.** On the axis that binds here, the evidence favours bytes: at equal parameters, byte-level models
  reach lower bits/byte, while subword models win at equal compute (arXiv 2610.05978). SpaceByte (2404.14408) and BLT
  close the compute gap with patching; they do not close a parameter gap. Our slot 22 sepfold proxy agrees: removing
  13 % of rows helped at equal steps early on, and the gain faded with training.

## 3. The gate measurement (pre-registered 02:38Z; settings fixed 02:50Z)
* **Proxy:** a pure-PyTorch causal RoPE transformer with RMSNorm, ReLU² MLP, PPMd prior embedding, prior-logit head
  and soft cap 15.
  * Data: the real C40 coder stream at positions 16.0–17.0 M with its real per-byte PPMd priors. That is 1,953 windows,
    each with 512 target bytes.
  * Score: in-sample total bits over the same 999,936 bytes in every arm.
  * B = one row per byte.
  * U1 = one global row per code or other byte (0.829 rows per byte; 17.1 % of bytes are continuations). The input
    embedding is E[b1] + g2·E[b2] + g3·E[b3], and the local head is z = h + l·E[previous bytes of the unit] + Pemb(own
    prior), followed by a ReLU² MLP. U1 uses the same output head and the same prior mixing as B.
  * Equal total parameters (U1's body MLP is narrower).
  * Causality self-test: perturbing byte k changes no earlier target, in either arm.
* **Results** (bits per byte; jobs 18441382–89, 18442090):

| size | E | B (s1, s2) | U1 (s1, s2) | r = U1/B − 1 (mean) | seed spread |
|---|---:|---|---|---:|---:|
| S1 d64 (237 k) | 8 | 2.1372, 2.1413 | 2.1396, 2.1405 | +0.03 % | 0.19 % |
| S1 | 32 | 1.8940, 1.8913 | 1.8957, 1.8977 | +0.21 % | 0.14 % |
| S2 d96 (502 k) | 8 | 2.0720, 2.0730 | 2.0780, 2.0727 | +0.14 % | 0.25 % |
| **S2** | **32** | 1.6326, 1.6287 | 1.6516, 1.6494 | **+1.22 %** | 0.24 % |
| S3 d128 (866 k), post hoc | 32 | 1.3233 | 1.3420 | +1.41 % (1 seed) | |

* **Verdict:** the gain does not fade, so no correction for training length was applied. ΔS = −1.22 % × 65.5 MB +
  0.10 MB = **−0.70 MB** at S2; at S1 it is −0.04 MB. FAIL.
* **Where it loses** (S3, E32):
  * continuation bytes: B 2.088 bits, U1 2.355;
  * all other bytes: B 1.165, U1 1.132.

  So the global row of the merged unit does predict first bytes about 2.8 % better. The one-step local head gives back
  about 13 % on the continuation bytes, and the net is a loss. The gap grows with model size (+0.2 / +1.2 / +1.4 %) and
  with training (+0.1 % at E8, +1.2 % at E32). Both trends point the wrong way for a 9.3 M model trained for ~700 epochs.

## 4. Post-hoc attempts to make U1 win (not part of the verdict; S2, E32, seed 1, B = 1.6326)
| arm | bits/byte | r vs B |
|---|---:|---:|
| U1, 1-layer local head (as pre-registered) | 1.6516 | +1.16 % |
| U1, 2-layer local head, equal params (body MLP 335) | 1.6410 | **+0.52 %** (best; ΔS ≈ −0.24 MB) |
| U1, 4-layer local head, equal params (body MLP 287) | 1.6453 | +0.78 % |
| U1, equal rows (617 bytes per window ≈ 512 global rows) | 1.6836 | +3.1 % (confounded: 17 % fewer optimizer steps per epoch) |
| S3 U1 with a 2-layer local head | — | job 18442705 hit its time limit on a slow node at epoch 8; no result |

A heavier local decoder helps up to two layers and then loses, because it takes parameters from the body. No setting
reached parity with B.

## 5. Recommendation
Do not spend the 80 GPU-h ladder screen on a tokenizer or vocabulary change. Today's unit (word-coded bytes: in effect a
55 k vocabulary factorised into ≤ 3 byte steps, each with a full forward pass) is the better parameterisation when
parameters are paid in bytes. The one measured asymmetry is that the global row predicts first bytes 2.8 % better with
fewer rows. A byte-level local *transformer* (a BLT-style patch decoder) is the only design that could exploit it, and
F4 shows that every parameter given to a local decoder is taken from the body. I would not pursue it without a new idea.

## 6. Operational record
* Jobs (CPU, berzelius-cpu, account 2026-259):
  * 18441332: timing;
  * 18441382–89: 8 gate arms;
  * 18441390: code statistics;
  * 18442090: rerun of the straggler 18441383, cancelled at epoch 9 on a slow node;
  * 18442113–16: post-hoc F2, F3 and the S3 pair;
  * 18442704–05: F4, F5.
* **CPU total 59.3 core-h, over the 50 core-h gate budget by 9.3.** 16 core-h went to F5 (8 epochs in 99 min on a slow
  node, then the time limit) and 5.9 to the cancelled straggler. Post-hoc runs account for ≈ 33 core-h of the total.
  The pre-registered verdict itself cost ≈ 26 core-h.
