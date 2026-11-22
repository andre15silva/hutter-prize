# Slot 26 — distillation from an unshipped teacher (fresh explorer)

_2026-11-22. Code: branch `exp/26-distill` (worktree `$HP_WORK/wt/26`): `harness/slot26/kd_proxy.py` (CPU proxy),
`harness/gpu/qgap/rx7r_kd.py` + `qarm.sh` (TRAINER / KD_* / RUNROOT) + `envs/full-kd05.env` + `bind26.sh` (GPU arm,
written and CPU-rehearsed, **not requested**). Evidence: `$HP_WORK/runs/26-distill/` (`<tag>_<i>.json`, `logs/`).
CPU used ≈ 160 core-h. GPU: none._

## Answer
**Dead in the proxy.** On its own training data, a capacity-limited student does no better with soft targets than with
hard labels, and usually does worse. That holds for every teacher tried: itself, an ensemble of two same-size students,
and a 5.3× larger model that is 0.34 bits/byte better. It holds in full precision and in QAT at the realistic
quantisation gap (int5, 6 %). The only negative Δ appeared at int3 (gap 35 %) with the ensemble teacher, and the larger
teacher was worse there too. The pre-registered kill line (≤ −0.5 % CE across two seeds) was not reached in any
realistic arm. I am not asking for the GPU arm.

Why (my reading; the measurements are the numbers below): the coder scores the training data, so the student's
objective is to memorise the hard labels. A soft target spends capacity on matching the teacher's mass on wrong symbols.
In generalisation settings that mass carries useful similarity structure. Here it has nothing left to generalise to.

## Proxy (`kd_proxy.py`)
* Byte transformer: pre-norm, ReLU² MLP, RMSNorm, learned positions. 12 MB of enwik9 from offset 300,000,000, cut into
  fixed non-overlapping 257-byte windows (46,692 windows). Every window is training data and scored data (in-sample
  bits/byte over all positions).
* Teacher top-32 log-probs are cached per window position. Top-32 mass is 0.991–0.994, and the remainder goes into one
  bucket. KD loss = (1−α)·CE + α·CE(teacher ‖ student), τ = 1. All arms share the windows, the batch (32) and the data
  order; only `data_seed` changes the order.
* Student S: d80, L4, h4, m320, 368,640 params (33 bytes/param/epoch). 24 epochs from scratch, lr 2e-3, warmup and
  cosine to 0.025.
* "Continuation" arms start from S (seed 0) and run 6 epochs with a re-warm (0.1 → 1 over 2 %, cosine to 0.025):
  lr 1e-3 for FP, 5e-4 for QAT (per-row absmax int-k fake quantisation on every matrix and the embedding, STE).

| model (job) | params | in-sample bits/byte |
|---|---:|---:|
| S seed 0 (18407452) / seed 1 (18407453), 24 ep | 368,640 | 1.84945 / 1.83877 |
| ensemble S0+S1 (prob. mean, cache 18407466) | 2 × 368,640 | 1.78797 |
| teacher TB d160 L6 m640, 12 ep (18407465) | 1,966,080 | 1.50622 |
| single 2× student d116 m464, 24 ep (18409883) | 734,976 | 1.66061 |

Continuation arms (Δ = arm − mean of the two hard-label seeds of the same row):

| regime | hard (seed 0 / 1) | KD self α .5 | KD ens α .5 | KD TB α .5 | other |
|---|---|---:|---:|---:|---|
| FP (18407720, 18409032, 18407721) | 1.83563 / 1.83557 | +0.0034 | **+0.0086** | +0.0004 | ens α .2 +0.0018 |
| int5 QAT, gap 6 % (18409029/30) | 1.94845 / 1.94930 | **+0.0141** | +0.0091 | — | |
| int4 QAT, gap 15 % (18407716/17, 18407721) | 2.12513 / 2.13241 | +0.0245 | +0.0095 | +0.0135 | |
| int3 QAT, gap 35 % (18407718/19, 18409031, 18407721) | 2.49726 / 2.50006 | −0.0062 / +0.0084 (2 seeds) | **−0.0045 / −0.0118** (2 seeds) | +0.0139 | |

Noise: the FP seeds agree to 0.0001. The QAT seeds differ by 0.0009 (int5), 0.0073 (int4) and 0.0028 (int3).

Falsification attempts (I tried to rescue the idea):
1. A much stronger teacher (TB, 18 % lower CE than the student). In FP it was neutral (+0.0004); in QAT it was worse.
2. A smaller α (0.2) was less harmful than 0.5 but still not better than hard labels.
3. KD inside QAT, where the main line's 0.069 bits/token gap lives, at three quantisation strengths. It helps only at
   int3, and even there not with the larger teacher.
4. Caveat in favour of KD: the proxy student is not converged (it still improves 0.01 per 4 epochs at e24), whereas the
   real model has had ~700 epochs. My reasoning above predicts KD should hurt *more* at convergence; this was not tested.

## Ensemble vs a single larger model (family 6 of my list, a by-product)
Two independent S, mixed by averaging their probabilities, are 0.061 bits/byte better than one S (1.7880 vs ≈1.844).
A single model with the same total parameters (d116 m464, 734,976 params, same recipe, job 18409883) reaches **1.6606**,
which is **0.127 better than the ensemble**. Splitting a fixed byte budget into two mixed models therefore gives up
about twice what the mixture gains. A different architecture in the second member would need a diversity bonus of more
than 0.127 bits/byte (~7 %) just to break even. I count my family 6 (heterogeneous ensemble at fixed bytes) as dead,
with weak evidence: a homogeneous proxy measurement.

## GPU arm (written, CPU-rehearsed, not requested)
`rx7r_kd.py` patches `Transformer.forward`. In training mode only, the loss becomes (1−α)·CE + α·soft-CE against the
bf16 parent's logits on the same micro-batch. The returned value stays the hard CE, so logs, the watcher and
evaluations remain comparable to plain arms. `full-kd05.env` = p2l2x20's exact recipe + `kd` (teacher = parent2,
α 0.5), ≈ 22 GPU-h on 2 A100. CPU rehearsal 18407462 checked, on the real model with a stand-in for the attention
mixer:
* eval forward bit-identical to upstream;
* training value equal to the CE;
* KD gradient equal to an independent autograd of the mixed loss;
* teacher loaded strictly from `parent2/train/model.tch`.

Only worth running if someone has a reason the proxy misleads (e.g. the real model's priors input changes the picture).

## What I would try next
Nothing more in this family. Distillation as a *shortcut* (strategy.md: reaching parity faster after an architecture
change) remains plausible, because it is a different use: optimisation speed, not final in-sample CE. It needs its own
test.
