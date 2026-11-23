# Slot 32 — transformer block design at fixed bytes and time (fresh explorer)

_2026-11-23. Code: branch `exp/32-block-design` (worktree `$HP_WORK/wt/32`), `harness/explore32/blk_proxy.py`,
`run.sbatch`, `summ.py`. Evidence: `$HP_WORK/runs/s32/*.json` (one per arm), `logs/`. CPU ≈ 308 core-h. GPU: none._

## Answer
**Real in a from-scratch CPU proxy, but it is a learning-speed effect, and it does not survive the routes that are
affordable.** A residual, zero-initialised depthwise causal convolution (k = 4) on q/k/v of the four softmax-attention
layers (the KDA layers already have one) lowers in-sample bits/token by 1.49 % at 8 epochs (3 seeds, z ≈ −6). At 16 epochs
the gain is 0.88 %, so it shrinks by about 0.6× per doubling of training. Inserted function-preserving into an already
trained model, it is worth 0.02 % (canon convs: 0.08 %) after 4 more epochs. The real model has had ~700 epochs. The
only route that might keep a gain is retraining from scratch (≥ 150 GPU-h for the bf16 chain alone), and its expected
gain at convergence is small. **No GPU request.**

## What the leader's block already has (checked after claiming)
KDA layers with q/k/v short conv + SiLU and a low-rank sigmoid output gate; QK-norm with gain; ReLU² MLP; value
embeddings on the attention layers; Attention Residuals (replace, block 2); PPMd prior embedding and prior logit mixing;
the two preceding fed tokens and a match channel as inputs (`docs/landscape.md` §1.3). Not present: an output gate on the
softmax-attention layers, short convs in those layers, and canon-style convs on sub-layer inputs. Those are the arms.

## Proxy
* Scaled replica: d 72 (3 heads × 24), 8 layers `[KDA,KDA,KDA,attn] × 2`, MLP 384 ReLU², AttnRes replace / block 2, value
  embeddings, 1 KV head, RoPE, PPMd prior embedding + logit-mixing head, soft cap 15, prev-1/prev-2 token embeddings;
  729,334 params. KDA is a chunked (C = 16) pure-PyTorch delta rule with per-channel decay. It matches the per-step
  recurrence to 2e-16 (float64). Per-step log-decay is clamped at −5 (retention 0.7 %) for numerical safety.
* Data: the real coder stream of the C40 package (`ppmd-bytes.uint8`, 208-symbol alphabet) and its real PPMd prior
  (`ppmd-probs.float16`), positions 16 M–22 M (6 M tokens, PPMd alone 2.36 bits/token), 512-token windows. The score is
  in-sample bits/token over every position (train set = test set). AdamW, lr 2e-3, 2 % warm-up, cosine to 0.025, batch 16.
* Not replicated: inserted rows, the match channel, quantisation and Muon. The real model is also ~13× larger and has had
  ~100× more training.

## Results (bits/token, in-sample)
| arm (8 epochs unless noted) | seeds | mean | Δ vs base |
|---|---:|---:|---:|
| base | 5 | 1.84175 (sd 0.0060) | — |
| base, MLP 352 (−5 % params) | 1 | 1.84251 | within noise |
| head-wise sigmoid gate on softmax-attention output | 2 | 1.83897 | −0.15 % (null) |
| low-rank element-wise gate (KDA form) | 1 | 1.84557 | +0.2 % (null) |
| canon conv on MLP input only | 1 | 1.84360 | −0.1 % (null) |
| canon convs on every sub-layer input | 2 | 1.82440 | −0.94 % |
| KDA-style q/k/v conv + SiLU in softmax layers | 3 | 1.83066 | −0.60 % |
| **residual zero-init q/k/v conv (no SiLU) in softmax layers** | 3 | **1.81430** | **−1.49 %** |
| q/k/v SiLU conv + head gate + canon (combined) | 2 | 1.82804 | −0.74 % (does not add) |
| 16 epochs: base | 2 | 1.73509 | — |
| 16 epochs: KDA-style q/k/v conv | 1 | 1.72683 | −0.48 % |
| 16 epochs: residual q/k/v conv | 1 | 1.71979 | **−0.88 %** |
| insertion into trained baseS + 4 ep: control | 2 orders | 1.80296 (±0.00005) | — |
| insertion: residual q/k/v conv | 1 | 1.80261 | −0.02 % |
| insertion: canon convs | 1 | 1.80162 | −0.08 % |

Jobs: 18426794–801 (round 1), 18427337–46 (round 2, 16-epoch pair), 18427349/50, 18428207–12, 18429097/98.

## Conversion to S (weak)
* Insertion route (fine-tune the real parent; the only one that fits a ≤ 40 GPU-h request): −0.02 % / −0.08 % of 1.405 bits/token
  = 0.0003 / 0.0011 bits/token = +13 / +53 KB gross. The new parameters cost ~20 KB (5 k bf16 params × 2 copies) and
  ~49–98 KB (25 k params, int8/bf16, × 2). **Net ≈ −7 / ≈ 0 KB.**
* From-scratch route: −0.88 % at 16 proxy epochs would be 0.0124 bits/token ≈ 0.58 MB, if it held. It decays by ~0.6×
  per doubling of training. The real model is many doublings further on, which points to < 0.1 MB, at a cost of a full
  retrain of the chain (≥ 150 GPU-h bf16 + QAT). Not worth it on this evidence.

## What would change the verdict
A from-scratch proxy at 32/64 epochs that shows the residual-conv gain flattening (not decaying) above ~0.5 %. That is
~60–120 core-h for a 2-seed pair, or a GPU proxy. If it flattens, the next step is a short real-model from-scratch
pilot (b1-recipe, ~30 GPU-h) against its own control. My expectation is that it keeps decaying.
