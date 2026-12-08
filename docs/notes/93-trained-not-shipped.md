# Slot 93 (fresh explorer, round 6): weights as the output of a CPU training run — killed by arithmetic on the real learning curve

_2026-12-08. Branch `exp/93-trained-not-shipped` (worktree `$HP_WORK/wt/93`), `harness/slot93/curve93.py`. Output
`$HP_WORK/runs/93/curve93.out`. CPU: under a minute on the login node. No GPU, no Slurm job._

## The idea
Today's programs ship 3,469,278 B of int4 codes twice (6.94 MB of S). Change what is shipped: ship a small object
(a distilled "teaching set" of B bytes plus a seed), and let comp9 and the decompressor both run the same
deterministic fp32 SGD on it before coding. The weights then cost 2·B, not 2·C, and have no int4 rounding loss.
The online form needs no teaching set: the decompressor trains on the text it has already decoded (NNCP-style).

Is the prize real? Yes, on paper. Slot 67 measured the rung models' in-sample advantage (held-out minus in-sample) at
0.065–0.116 bits/token, +0.016 per doubling of epochs, so ≈ 0.12–0.16 at the full model's ~930 epochs. About 80 % of what
the network adds over its PPMd input is therefore general skill, not memorised enwik9 text. A model with held-out-level
skill regenerated for free would cost ≈ 0.07 bits/token (≈ 3.1 MB) against 6.94 MB of container saved: **≈ −3.5 MB**.
Memorisation alone does not kill the family. Compute and the size of the teaching set do.

## Measurement: upstream beehive's from-scratch run of this exact architecture
`cmix-neif-beehive/training/beehive/records/phase1/log.jsonl.gz`: 9,285,596 parameters, random init, the full package
(593.1 M rows per epoch, 547.6 M scored), constant-LR ×8 trunk to e930, then QAT to the shipped int4 model at
1.2697 package bits/row (strict, deployed). The first epoch is a true held-out curve: every row is seen for the first time.

| epochs | unique rows seen | loss (bits/row, uncooled) |
|---:|---:|---:|
| 0.03 | 17.8 M | 2.390 |
| 0.1 | 59.3 M | 2.192 |
| 0.3 | 177.9 M | 1.973 |
| 0.5 | 296.6 M | 1.864 |
| 1 | 593.1 M | 1.623 |
| 2 | (repeat) | 1.518 |
| 4 | | 1.460 |
| 10 | | 1.402 |
| 930 | | 1.277 → int4 1.2697 after QAT |

**Target.** To save ≥ 0.5 MB, a regenerated model may lose at most (2C − 2B − 0.5 MB)·8 / (s · 547.6 M) bits/row against
1.2697: 0.129 (s = 0.73) / 0.188 (s = 0.5) at B = 0. So it must reach 1.399 / 1.458, or 1.379 / 1.429 with a 0.5 MB set.

**Compute.** One training row-pass costs ≥ 6N = 55.7 MFLOP (attention and KDA not counted), so one epoch is
≥ 3.3·10^16 FLOP: ≥ 48 h on one core at a 192 GFLOP/s fp32 peak, ≈ 96 h at 50 %. The 54.5 h limit leaves ≈ 28 h after
transformer inference (26.5 h), and only if the whole CM stack is dropped (which loses its own contribution). A cooled
model sits ≈ 0.07 below the uncooled trunk (e930 1.277 → 1.270 even after int4). With that credit, the target is first
reached at:

| s | teaching set B | target | epochs (with 0.07 cooling credit) | CPU h at peak / 50 % | × over 28 h |
|---|---:|---:|---:|---:|---:|
| 0.73 | 0 | 1.399 | ~4 | 191 / 382 | 6.8 / 13.7 |
| 0.73 | 0.5 MB | 1.379 | ~5 | 239 / 478 | 8.5 / 17.1 |
| 0.5 | 0 | 1.458 | ~2 | 96 / 191 | 3.4 / 6.8 |
| 0.5 | 0.5 MB | 1.429 | ~3 | 143 / 287 | 5.1 / 10.2 |

These are optimistic in three ways: epochs ≥ 2 of the curve are partly in-sample (memorisation that a set of B bytes
cannot carry), FLOPs ignore attention and KDA, and the CM stack is assumed free to drop. Without the cooling credit,
the s = 0.73 target needs ~20 epochs (34–68× over).

**Data, the binding constraint.** Even all 593 M unique rows seen once only reach 1.62 (held-out), 0.16–0.22 above the
target. A teaching set of ≤ 0.5–1.5 MB must stand in for several passes over ≥ 593 M diverse rows: ≥ 300× compression
of the training data at near-full quality. At equal bytes, real data falls far short. Slot 33's k40 rung trains to
convergence on 12.5 M rows, about 3 MB once coded, and reaches ≈ 2.02 bits/row held-out (slot 67: in-sample 1.908 +
0.116). That is ≈ 0.55 above the target, and 3 MB already costs 6 MB of S. Image dataset distillation, the domain
where it works best, recovers ≈ 75 % of the subset-to-full gap at 1 % of the data and is "lossless" only at ~20 %
(≈ 5×). On discrete text it is weaker, and in every published comparison it loses to sending compressed weights
byte for byte. The same comparison here: the int4 weight line (slot 28, β ≈ 0.124–0.168 per e-fold) prices a 1.5 MB
weight description at +0.10–0.14 bits/token. A 1.5 MB teaching set would have to beat that and also fit the compute
above.

**Online form (no teaching set, train on decoded text).** The first-epoch mean of the same run is the architecture's
prequential code length: **1.853 bits/row, +0.584 vs the shipped 1.2697 = +29.2 MB at s = 0.73** against 6.94 MB saved.
That needs a full pass of training, which alone is ≥ 48 h of CPU. Dead by 4×. Slots 07 and 12 measured the
shipped-init versions.

## Verdict
**Dead.** The pre-registered line in `board/slots/93-trained-not-shipped.md` gave distillation a 100× sample-efficiency
multiplier on compute. Compute alone does not cross that line: the shortfall is 3.4–17× in the generous corners. The
family dies on the data side instead. It needs ≥ 300× compression of the training set at near-full quality, plus a
3–17× step multiplier, and the CM stack would have to go. No result in any domain comes close, and dataset
distillation loses to shipped weights per byte wherever the two have been compared. I am reporting the pre-registered
line as **not met by compute**. The kill rests on the data argument, which uses literature for the distillation
multiplier; it is not a measurement of distillation on this model.

## Side facts for others
* This architecture's from-scratch curve in package bits/row: 2.19 at 59 M rows, 1.86 at 297 M, 1.62 at one epoch,
  1.46 at four epochs. Most of the general skill comes in the first ~4 epochs; the 926 that follow buy ≈ 0.18 bits/row,
  about the size of the memorisation share.
* Prequential (online-trained) cost of this exact model: +0.58 bits/row over the shipped int4 model. That bounds every
  "learn it in the decoder" family (NNCP-style, TTT from scratch) at ≈ +29 MB before compute.
* A free regeneration of general skill would be worth ≈ 3.5 MB. The prize is real, but no decoder can afford it on one
  core.

## Other families on my list (all below the 0.5 MB bar by reading or arithmetic)
1. Rules route to count weights once: dead (slot 76 read hrules: comp9a = decomp9 still 2×).
2. comp9-computable parameter blocks shipped once: comp9 has ≤ 5 spare hours (0.05–0.1 epoch). This is slot 95's family
   in its encoder-trained form; slot 12 covers the decoder side.
4. Shape at fixed bytes (depth ↔ width): today's model is already very deep (d/L = 12, litreview), and slots 71 and 94
   estimate ≤ 0.1–0.15 MB.
5. Hours → bytes ledger: slot 88 projects the current candidate at ≈ 52.1 h, so ≈ 2 h of headroom. Freeable hours
   (sepfold 5 h, speculative batching 2 h, link rows 2.5 h for +180 KB) at ≤ 40 KB/h buyers come to ≤ 0.4 MB
   optimistic. Dead at the bar.
6. Specialists at equal total bytes: duplicated general skill (80 % of the value) kills it (26/53).
7. Compressed long context: ≤ 0.27 MB (61/20).
8. Meta-learned online learner: bounded by the prequential number above and by slots 07/12/47.

## What I would try next
Nothing on this axis. The curve says the network's bytes buy general skill learnt over ~600 M rows and several
epochs. No representation that a decoder must re-derive can be cheaper than the weights while one core does the
deriving.
