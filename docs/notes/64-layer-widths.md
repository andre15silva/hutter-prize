# Slot 64 — per-layer MLP widths at fixed bytes (fresh explorer)

_2026-11-25. Code: branch `exp/64-layer-widths` (worktree `$HP_WORK/wt/64`, from `exp/38-depth-prune`),
`harness/slot64/`. Runs: `$HP_WORK/runs/64-widths/` (`eval0/` screen A, `full/pg768/` test B)._

## Question
Slot 28 found today's MLP width (d_mlp 1024) to be the S-optimum, with a steep minimum. But d_mlp is one config value:
every one of the 16 MLPs has 1024 units, and all of 28's arms (p512, p768, w1536) scaled every layer by the same
factor. The S-optimal *allocation* of the same 16,384 units over the 16 layers was never measured. A reallocation keeps
the container bytes (per-unit cost is nearly the same in every layer) and the run time (same MACs) and changes only
the bits.

## Arithmetic
Per layer, log-linear: CE = c − Σ b_l ln N_l. At fixed Σ N_l the optimum is N_l ∝ b_l and the gain over uniform is
B · KL(w ‖ uniform), w = b / B, B = Σ b_l = the uniform-width slope (slot 28's prune arms: 0.14–0.20 bits/token per
e-fold after retraining). The log-linear form is the least curved one, so this is an upper bound for a given w.
1 bit/token = 46.6 MB of S (s = 0.765).

## Screen A: eval0 per-layer marginal damage (PASSED)
Job 18481566, 1 A100, 12 min. warm_bf16 (the init of the recovery control and of slot 28's p768), k40 package
(12.46 M tokens), bf16. A removed unit = its down-projection column set to zero (exact deletion). Units chosen by slot
28's full-package Fisher saliency, p768's rule (checked: `uni:256` is exactly p768's removed set).

| layer | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 | 11 | 12 | 13 | 14 | 15 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| −128 units, Δbits ×1e3 | 16.6 | 13.0 | 7.8 | 11.4 | 7.4 | 9.0 | 4.5 | 7.0 | 10.9 | 9.5 | 9.3 | 6.6 | 10.5 | 7.9 | 5.4 | 5.8 |
| −256 units, Δbits ×1e3 | 41.9 | 31.8 | 18.5 | 27.4 | 17.3 | 20.4 | 10.8 | 16.2 | 24.9 | 21.1 | 21.1 | 13.8 | 22.6 | 16.4 | 11.2 | 12.1 |

* Spread of the per-layer slope 3.7× (128) / 3.9× (256). Damages are near-additive (uni:256 = 0.95 × the sum of the 16
  single-layer removals).
* KL(w ‖ uniform) = 0.054 / 0.069 nats ⇒ bound 0.43 / 0.55 MB at B = 0.17 (0.35–0.65 MB over B 0.14–0.20). With
  the engine's d_mlp cap of 1248 the capped optimum keeps 0.37 MB (B = 0.17).
* Prune-only analogue: removing p768's 4,096 units with the saliency allocation costs eval0 +0.2420 vs +0.3103 for
  the uniform set (0.78×). The pre-registered kill (KL < 0.0379 or ratio ≥ 0.95) did not fire.
* The Fisher saliency alone (no job) already gave a 2.9× spread and KL 0.043.

## Test B: does the layer difference survive retraining?
(pending — job 18481569)

## Not verified
* QAT retention of a reallocation (slot 46's per-tensor precision reallocation kept only 10–13 % of its gain).
* Engine/export support for per-layer d_mlp (slot 28: msd divisor and `config.ints[5]`; > 1248 needs a loop change).
