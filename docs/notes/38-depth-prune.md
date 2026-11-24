# Slot 38 — depth and head pruning: can removing whole layers or heads pay in S?

_2026-11-24. Code: branch `exp/38-depth-prune` (worktree `$HP_WORK/wt/38`, branched from `exp/33-scaling-ladder`),
`harness/slot38/`. Runs: `$HP_WORK/runs/38-prune/` (`units38.json` prices, `eval0/*.jsonl` ablation maps,
`ladder/<rung>/<arm>` prune arms)._

## Answer
**No. Removing whole layers, AttnRes block pairs, sub-layers or heads does not pay in S. The family is closed
(NEGATIVE).** GPU used: 8.5 GPU-h of the 15.
* **Break-even is exact and small.** One KDA layer saves 441–476 KB of S, so it may cost at most 0.0095–0.0102
  bits/token. An attention layer may cost 0.0080, a KDA head 0.0010 and an attention query head 0.0004.
* **Eval0 (no training): nothing comes close.** Every one of the 104 units and 4 joint removals costs 16.6× its
  break-even or more. The pre-registered gate was 10×. Best per kind: mlp6 16.6×, KDA head H13.1 17.7×, layer L15
  20×, pair P3 22×, KDA 3 → 2 heads in all 12 layers 48×, attention heads ≥ 104×. The bottom of the stack is vital: L0
  costs +3.1 bits/token.
* **The diagnostic ladder** tested whether depth heals far better than width (slot 33's ladder, lr 5e-4, 16 epochs):
  * L15 heals 11×, like width, and is killed: ΔS +0.32 MB.
  * P3 heals more (about 25×), and the ladder left it undecided: −0.08 MB with a ±1 MB band.
* **Full scale settles P3: KILL.** At e4 the gap is +0.0359 bits/token against the matched recovery run; the
  pre-registered kill line was +0.0245. Projected to e16 that is ΔS ≈ +0.37 MB. Per byte of S, cutting a block pair
  costs more than slot 28's MLP-width cut (+0.044 against +0.030 bits/token per MB saved, at e4).
* **The ladder's calibration holds for depth.** The full e4 truth lies inside its band, at 0.70× the prediction: the
  same under-prediction as the MLP prune targets (0.71 / 0.79). Unlike width, the depth gap shrinks with N.

## 1. What "removing" means under AttnRes replace (block 2)
Every sub-layer (mixer, MLP) reads a softmax over the sources [x0, one summary per completed 2-layer block, the
running partial of the current block] and adds its output to the partial. A removed sub-layer neither runs nor emits
(`prune38.py`):
* its depth query is unused; the other queries keep their weights and the softmax renormalises over what exists;
* no zero source is created. A zero source would get logit w·rmsnorm(0) = 0 and take softmax weight, so "emit zeros"
  is not removal when the removed sub-layer is the first emitter of its block;
* a removed AttnRes pair contributes no summary at all.

A removed head is its 64-wide slice of the output-projection input set to zero. In KDA this sits after the per-head
gated RMSNorm, so the other heads are untouched; it equals deleting the head's q/k/v/gate rows and its o-proj columns
(CPU check: max diff 0). The attention layers have 3 query heads and one shared KV head; only query heads are removable.
Check: the patched forward with nothing removed equals arch.py's forward bit for bit (CPU, stand-in mixers; GPU: the
`orig` vs `base` rows of every map).

For training (ladder arms), `rx7q_prune38.py` applies the removal after the parent is loaded and freezes the removed
parameters (requires_grad False), so DDP and both optimizers skip them. Removed heads stay masked, and their tensors
get zero gradients.

## 2. Prices and break-even (exact, `units38.py`)
Cost model: p2l2x20's per-weight code costs from slot 31's `cost.npz`, plus 2 B per int4 row scale and 2 B per non-int4
value. S = 2 × bytes. Break-even dCE* = S / 46,597,918 B per bit/token (0.765 pass-through). Summed over the whole
model this is 2.6 % above the real container, so the savings are slight over-estimates. At a flat 3.2 bits/weight the
break-evens are 5–10 % higher.

| unit | params | S saved | dCE* (bits/token) | S saved − 0.2 MB ⇒ dCE needed to reach the −0.2 MB line |
|---|---:|---:|---:|---:|
| KDA layer (mixer + MLP + 2 depth queries) | 593,347 | 441–476 KB | 0.0095–0.0102 | ≤ 0.0052–0.0059 |
| attention layer (+ its value-embedding table) | 505,218 | 373–381 KB | 0.0080–0.0082 | ≤ 0.0037–0.0039 |
| AttnRes pair (2 layers) | 1.10–1.19 M | 814–948 KB | 0.0175–0.0203 | ≤ 0.013–0.016 |
| KDA mixer alone | 199,939 | 157–165 KB | 0.0034–0.0036 | unreachable |
| attention mixer alone (+ VE) | 111,810 | 82–87 KB | 0.0018 | unreachable |
| MLP alone | 393,408 | 278–316 KB | 0.0060–0.0068 | ≤ 0.0017–0.0025 |
| one KDA head | 58,369 | 45–49 KB | 0.00101 | unreachable |
| one attention query head | 24,576 | 16–19 KB | 0.00039 | unreachable |

Freed CPU time is charged at 0 (no buyer: slots 20/25).

## 3. Eval0 ablation map (job 18454054, 2.7 GPU-h)
k40 rung package: every 40th document of the full package, 12.46 M scored tokens, in-sample for every model here.
* parent2 (bf16 parent of p2l2x20): every document, base 1.335035.
* p2l2x20 strict: the deployed form, from the container; every 2nd micro-batch group, 6.29 M tokens; base 1.417483.

The `orig` (arch.py) and `base` (patched, nothing removed) rows are identical in both models. Ratio = eval0 dCE /
break-even. Gate (pre-registered): ≤ 10×. Evidence `$HP_WORK/runs/38-prune/eval0/*.jsonl`.

**Layers, sub-layers and pairs (parent2 bf16 unless marked)**

| layer | type | whole layer: bf16 / strict | ratio | mixer only | MLP only | pair (bf16) | layer at rung parents k40 / k20 / k10 |
|---:|---|---:|---:|---:|---:|---:|---:|
| 0 | KDA | +3.108 / +2.182 | 305× | +0.241 (70×) | +2.102 (310×) | P0 +1.831 (90×) | +0.597 / +0.635 / +0.495 |
| 1 | KDA | +0.846 / +0.626 | 84× | +0.288 (81×) | +0.646 (98×) |  | +0.191 / +0.200 / +0.593 |
| 2 | KDA | +0.442 / +0.316 | 46× | +0.619 (179×) | +0.484 (78×) | P1 +1.430 (80×) | +0.449 / +0.752 / +0.306 |
| 3 | attn | +1.153 / +0.846 | 141× | +0.216 (119×) | +1.069 (168×) |  | +0.216 / +0.163 / +0.439 |
| 4 | KDA | +0.366 / +0.246 | 38× | +0.399 (112×) | +0.312 (51×) | P2 +0.622 (32×) | +0.440 / +0.117 / +0.652 |
| 5 | KDA | +0.374 / +0.217 | 39× | +0.114 (33×) | +0.329 (53×) |  | +0.173 / +0.210 / +0.251 |
| 6 | KDA | +0.332 / +0.208 | 35× | +0.325 (93×) | +0.099 (17×) | P3 +0.388 (22×) | +0.130 / +0.288 / +0.211 |
| 7 | attn | +0.285 / +0.226 | 36× | +0.096 (52×) | +0.291 (47×) |  | +0.100 / +0.139 / +0.146 |
| 8 | KDA | +0.529 / +0.300 | 53× | +0.491 (139×) | +0.418 (65×) | P4 +0.758 (38×) | +0.136 / +0.162 / +0.157 |
| 9 | KDA | +0.451 / +0.240 | 46× | +0.137 (40×) | +0.277 (43×) |  | +0.128 / +0.198 / +0.237 |
| 10 | KDA | +0.413 / +0.290 | 42× | +0.347 (103×) | +0.206 (32×) | P5 +0.471 (26×) | +0.141 / +0.189 / +0.261 |
| 11 | attn | +0.318 / +0.243 | 39× | +0.143 (77×) | +0.121 (19×) |  | +0.068 / +0.091 / +0.108 |
| 12 | KDA | +0.362 / +0.245 | 36× | +0.177 (51×) | +0.206 (31×) | P6 +0.469 (24×) | +0.073 / +0.228 / +0.200 |
| 13 | KDA | +0.282 / +0.161 | 29× | +0.088 (26×) | +0.179 (28×) |  | +0.118 / +0.207 / +0.195 |
| 14 | KDA | +0.460 / +0.350 | 47× | +0.372 (107×) | +0.114 (18×) | P7 +0.427 (24×) | +0.078 / +0.194 / +0.371 |
| 15 | attn | +0.164 / +0.123 | **20×** | +0.042 (24×) | +0.129 (20×) |  | +0.122 / +0.096 / +0.138 |

**Heads (parent2 bf16, dCE and ratio)**

| layer | head 0 | head 1 | head 2 |
|---:|---:|---:|---:|
| 0 | +0.0452 (46×) | +0.0871 (86×) | +0.0638 (64×) |
| 1 | +0.0814 (78×) | +0.0726 (71×) | +0.0695 (67×) |
| 2 | +0.1521 (146×) | +0.0742 (74×) | +0.3973 (403×) |
| 3 (attn) | +0.8105 (2030×) | +0.2204 (559×) | +0.1907 (543×) |
| 4 | +0.2545 (246×) | +0.0799 (77×) | +0.0824 (79×) |
| 5 | +0.0362 (36×) | +0.0397 (39×) | +0.0231 (23×) |
| 6 | +0.0656 (66×) | +0.1555 (150×) | +0.0434 (42×) |
| 7 (attn) | +0.1259 (358×) | +0.1985 (485×) | +1.1309 (2759×) |
| 8 | +0.0611 (59×) | +0.1095 (104×) | +0.4292 (434×) |
| 9 | +0.0292 (29×) | +0.0610 (60×) | +0.0177 (18×) |
| 10 | +0.0560 (56×) | +0.2136 (218×) | +0.0577 (59×) |
| 11 (attn) | +0.2645 (661×) | +0.4390 (1076×) | +0.6191 (1537×) |
| 12 | +0.0643 (63×) | +0.0457 (46×) | +0.0617 (62×) |
| 13 | +0.0246 (25×) | +0.0176 (18×) | +0.0317 (31×) |
| 14 | +0.2602 (255×) | +0.0380 (38×) | +0.0499 (49×) |
| 15 (attn) | +0.0373 (104×) | +0.0658 (175×) | +0.0454 (123×) |

**Joint removals (pre-registered rule, best members chosen per model)**

| combo | S saved | bf16 dCE (ratio) | strict dCE (ratio) |
|---|---:|---:|---:|
| L13+L15 | 835 KB | +0.425 (23.7×) | +0.315 (17.6×) |
| KH6: best head in the 6 cheapest KDA layers | 280 KB | +0.202 (33.5×) | +0.132 (22.1×) |
| KH12: best head in every KDA layer (KDA 3 → 2 heads) | 565 KB | +0.585 (48.2×) | +0.368 (30.3×) |
| AH4: best query head in every attention layer | 68 KB | +0.730 (499×) | +0.137 (93×) |

**Readings**
* **Nothing passes the gate.** The lowest ratio of any unit is 16.6× (mlp6), against a gate of 10×. Units that can reach −0.2 MB
  at all start at 20× (L15), 22× (P3) and 24× (L13+L15).
* **No layer is near-redundant.** The bottom of the stack is essential: L0 +3.1, mlp0 +2.1, L3 +1.15 bits. The top
  attention layer 15 and the 6–7 pair hurt least. KDA layers cost 0.28–0.53 bits each, 29–53× their break-even.
* **Heads are worse per byte than layers.** The cheapest KDA head (H13.1) is 18×. Attention query heads are 104× or
  more, because one 24.6 k-parameter head is worth up to 1.1 bits. KDA 3 → 2 everywhere is super-additive (+0.585 against
  +0.39 for the sum of its singles).
* **The QAT model is about 0.6× as sensitive** (median, correlation 0.96, rank 0.97). Its best ratios (10.6–10.9×,
  single heads and single MLPs) still miss the gate, and those units cannot reach −0.2 MB in any case.
* **Rung parents.** Damage is 0.32 / 0.44 / 0.57× of parent2's (median at k40 / k20 / k10), growing with N, rank
  correlation 0.71–0.76: the same units are cheap.

## 4. Ladder in prune mode: a diagnostic, not a gate pass (job 18454090, 3.1 GPU-h)
The gate passed nothing. Its 10× rests on how much *width*-pruning damage heals (slots 05/28: 6–11×). Depth is
reported to heal better, so that assumption was tested directly. This was pre-registered as a diagnostic.
* Arms: the two units that need the least recovery to reach −0.2 MB:
  * P3 (layers 6–7, S 814 KB): needs ≥ 29×;
  * L15 (top attention layer, S 376 KB): needs ≥ 43×.
* Setting: slot 33's lr-5e-4 ladder; each arm is the existing matched control (`ftlr0.0005/ctl`, same parent, plan, seed
  and data order) with the units removed. 16 epochs. The ln-N line is read at full size with a ±2 SE band (`fit38.py`).

| arm | epoch | k40 | k20 | k10 | full-size prediction | ΔS (MB) [band] | ΔS with slot 33's prune calibration (/0.75) |
|---|---:|---:|---:|---:|---:|---:|---:|
| L15 | 4 | +0.0314 | +0.0321 | +0.0279 | +0.0225 ± 0.0127 | +0.67 [+0.08, +1.26] | +1.02 |
| L15 | **16** | +0.0252 | +0.0256 | +0.0212 | **+0.0148 ± 0.0120** | **+0.32** [−0.24, +0.87] | +0.55 |
| P3 | 4 | +0.0396 | +0.0422 | +0.0339 | +0.0252 ± 0.0286 | +0.36 [−0.97, +1.70] | +0.75 |
| P3 | **16** | +0.0287 | +0.0304 | +0.0236 | **+0.0158 ± 0.0220** | **−0.08** [−1.10, +0.95] | +0.17 |

* **L15: KILL** (ΔS ≥ 0). Its implied recovery (eval0 +0.164 → +0.0148) is 11×, the same as width pruning.
* **P3: not killed by the task rule**, but undecided. The central value is −78 KB and the band is ±1 MB. The k20 point
  sits above k40, and layer importance differs between the rung parents (rank correlation 0.7), so the per-rung scatter
  is larger than slot 33's seed noise (1e-4). The implied recovery is 25×.
* The depth gap **shrinks** with N (slope −0.003 to −0.004 per e-fold). The MLP-width prune gap grows with N (p075:
  +0.019 / +0.020 / +0.021). Without the extrapolation, the largest rung alone would call both arms clear losses.
* The watcher's hard `loss_vs_ref` rule fired once on k20/P3 (step 80, alarm-only) although the arm had `own_gates`.

## 5. Full-scale discriminator for P3 (job 18457740, 2.7 GPU-h)
Pre-registered (board/log.md 16:10Z) before it ran.
* Arm: warm_bf16 with layers 6–7 removed. Training used the recovery run's own cfg (60-epoch b1 plan, lr 5e-4, seed,
  data order, 4 A100), with only name, out, `_slot38` and stop_at 4 changed (`full38.sh`).
* Kill line: ΔCE(e4) > +0.0245. This is ΔS ≥ 0 at e16, using the rungs' e16/e4 gap ratio of 0.71.

| epoch | train gap, epoch mean (bits) | eval (full package, 487.3 M tokens) |
|---:|---:|---|
| 1 | +0.084 | |
| 2 | +0.043 | |
| 3 | +0.038 | |
| 4 | +0.037 | **1.4421670 vs recovery 1.4063027: ΔCE +0.0359 ⇒ KILL** |

* ΔS: +0.86 MB at e4. Projected to e16 (×0.71): +0.0255 bits/token ⇒ **+0.37 MB** (S saved 0.81 MB, cost 1.19 MB).
* The gap flattens the way slot 28's p768 did (0.059 / 0.048 / 0.041 / 0.038), not toward zero.
* Not measured: QAT retention of the loss (r), and the engine changes a missing pair would need (`zb_layers` / the
  12 + 4 layer split, AttnRes read slots). Neither can rescue a +0.37 MB loss.

## 6. What was not tried, and why it is not worth trying
* **Other layers at full scale.** Every other unit has a larger eval0 ratio than P3 (22×) except L15 (20×) and
  mlp6 (17×). L15 heals only 11× on the ladder. mlp6 saves 278 KB, so it needs dCE ≤ 0.0017 at full scale to reach
  −0.2 MB, i.e. ≥ 58× healing.
* **Heads.** A single head cannot reach −0.2 MB even at zero damage. KDA 3 → 2 everywhere (565 KB) starts at 48×,
  and its damage is super-additive.
* **Longer recovery (e60) or distillation into the pruned net.** Slot 28's width arms and this P3 arm both flatten by
  e4. A 60-epoch arm would cost about 30 GPU-h and needs about 2× more healing than the projected e16 point
  just to break even.

## 7. Operational record
* Jobs (all 4 A100, account 2026-259): 18454054 eval0 map (40.5 min), 18454090 ladder (46.2 min), 18457740 full-P3
  (40.6 min). Total 8.5 GPU-h.
* Watcher: the hard `loss_vs_ref` rule (ref + 0.15 nats) fired once, alarm-only, on the k20/P3 ladder arm (step 80),
  although `watch/own_gates` was set. Protocol §7.1 has own_gates switch off only the step-64/256/E1 gate and the
  persistent-gap rule. In stop mode this rule would kill pre-registered prune arms. That is worth a fix in watch.py.
* Code (`exp/38-depth-prune`):
  * `prune38.py`: removal patch;
  * `ablate38.py`, `specs38.py`, `mkcfg38.py`, `gpu/ablate38.sh`: eval0 maps;
  * `units38.py`: prices;
  * `rx7q_prune38.py`, `plan38.py`, `gpu/ladder38.sh`, `fit38.py`: ladder;
  * `gpu/full38.sh`: full-scale arm;
  * `gpu/bind38.sh`: late binding.
