# Slot 71 — rows the coder never pays for (dead by reading); the size optimum from scratch vs prune mode (killed)

_2026-11-26. Branch `exp/71-scratch-size` (worktree `$HP_WORK/wt/71`), `harness/slot71/` (plan71.py, fit71.py,
gpu/cool71.sh, gpu/bind71.sh). Runs `$HP_WORK/runs/71-scratch/`. GPU 0.78 GPU-h (job 18483106). CPU ≈ 0._

## 1. Uncoded rows in the training loss — dead by reading
Question: does the trainer put cross-entropy on the 55.97 M inserted context rows (link context, synonyms, page rows…),
which the coder never codes? No. `zctx/zpaket.build_document` gives every inserted position `src = -1`;
`zctx/zploader._make_micro_batch` scores a row only when its target is a body token of the original stream
(`bewerte = (ziel >= schwelle) & ~unterdrueckt`; titles are masked too, they come from the title list), and
`pysrc/model.py:1347` sums CE under that mask. Ceiling 0.

## 2. The size optimum: prune mode vs from scratch — killed
**Number questioned.** Slot 28 closed the size axis on full-scale *prune-mode* gaps (Fisher-pruned copy of a trained
parent, retrained 4–16 epochs: p512 +0.0712 at e16 vs break-even +0.0496). Slot 33 found that at rung scale a
half-MLP model trained *from scratch* loses much less than a pruned one (k40 cooled, E 80: +0.0277 vs +0.0468). If that
held at the full model's training length, ρ = scratch gap / prune gap ≤ 0.6 would make a smaller model worth
≥ 0.3 MB (ρ = 0.4: ≈ −1.0 MB at ×0.5 MLP).

**Measurement.** Cool slot 33's p05 trunks at e0128 with ctl.c128's exact recipe (32 epochs, lr 4e-3 → 0.025×, seed 1,
same data order; only d_mlp differs), E = 160 total, on k40 and k20. Pre-registered kill: gap > +0.0285 (k40).

| rung | E 20 | E 40 | E 80 | E 160 | prune-mode gap |
|---|---:|---:|---:|---:|---:|
| k40 gap (ρ) | +0.0113 (0.24) | +0.0202 (0.43) | +0.0277 (0.59) | **+0.0317 (0.68)** | +0.0468 |
| k20 gap (ρ) | +0.0223 (0.47) | – | – | **+0.0321 (0.68)** | +0.0471 |

**Reading.** The from-scratch gap grows with training on both rungs and has not stopped (k40 +0.004 per doubling
between E 80 and 160); log2-E fits give ρ ≈ 0.87–1.09 by E ≈ 1000, about the full lineage's training. Even frozen at
ρ = 0.68 the arithmetic gives ≈ 0 MB (×0.5) and ≈ −0.1 MB (×0.75). The rung advantage is an under-training effect:
smaller models converge sooner. Slot 28's verdict and slot 66's r = 1 stand.

| ρ | 0.4 | 0.5 | 0.6 | 0.7 | 0.8 | 1.0 |
|---|---:|---:|---:|---:|---:|---:|
| ΔS ×0.5 MLP (MB) | −0.98 | −0.65 | −0.32 | +0.01 | +0.34 | +1.01 |
| ΔS ×0.75 MLP (MB) | −0.56 | −0.41 | −0.26 | −0.11 | +0.04 | +0.34 |

**Not verified.** That rung epochs map 1:1 to full-scale epochs (tokens per parameter per epoch matched, 0.0195 vs 0.0191);
cooled seed noise (paired arms share seed and order).

## 3. Other families considered (all below the bar or taken)
Program bytes beyond slot 11 (395 KB in S; packer beats paq8px; dead by reading); int8 activations (free on the deployed
model, slot 04); retrained softmax reach 4096 paid with hours (≤ 0.28 MB before hours, slot 61 / neif 1.0 2048→2560);
residual width d_model 192 and the 3:1 KDA:softmax mix at fixed bytes (never varied here, but capacity-per-parameter
argues ≤ 0.1–0.2 MB; from-scratch screen ≈ 10 GPU-h); zero-byte online second model (≤ 0.2 MB); dictionary growth and the
time allowance (taken by slot 70).

## What I would try next
Nothing on this axis. If the residual-width / layer-mix question is ever screened, use cooled from-scratch pairs at
E ≥ 160 on two rungs: this slot shows that short from-scratch comparisons flatter the smaller or cheaper design.
