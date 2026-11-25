# Slot 56 (fresh explorer): zero-byte KDA state expansion

_2026-11-25. Code: branch `exp/56-state-expansion` (worktree `$HP_WORK/wt/56`, from `exp/44-ladder-arch`),
`harness/slot56/`. Runs: `$HP_WORK/runs/56-ladder/` (`<rung>/<arm>/`, `jobs/<job>/`, `bench/`, `fit56.json`)._

## Question
Shipped bytes count twice and slot 28 found today's width S-optimal, so run time is the only free currency. Can it buy
transformer quality at a fixed container? This slot grows the memory of the 12 KDA (delta-rule linear-attention) layers
without adding parameters: every head gets a second K-wide state block (state 64 x 64 -> 128 x 64) fed by
parameter-free features of its own normalised key and query, with one zero-initialised scalar gate per head (36 scalars
at full size).

## Arms
* **xd** (multi-timescale duplicate): extra key features = the key itself; extra log-decay = 0.25 x the head's own
  per-channel log-decay (4x longer memory of the same associations).
* **xp** (pairwise product features): phi(x)_i = x_i x_perm(i), re-normalised (fixed random permutation per layer,
  no fixed points); extra log-decay g_i + g_perm(i).
* Expanded call per head: k' = [k^, gam phi(k^)] / sqrt(1 + gam^2), q' = [q^, phi(q^)], g' = [g, g_x], scale = K^-0.5
  (the parent's). gam = 4 x s56_gamma[h], s56_gamma = 0 at insertion => the extra block is never written and the
  function is the parent's; gam has a first-order gradient through q' extra.
* **x0** null path (explicit normalisation / gate, no extra block), run only if the GPU smoke shows a path difference.

## Method (pre-registered, board/log.md 2026-11-25T11:05Z)
Slot 33's calibrated lr-5e-4 fine-tune ladder (k40/k20/k10 rung parents, 60-epoch recovery plan stopped at e16, seed 1,
same data order), reference = slot 33's finished `ftlr0.0005/ctl`. Prediction = OLS line in ln N through the three
rungs read at N_full, ±2 SE (`fit56.py`, fit44's machinery). Kill per arm: predicted ΔCE > −0.004 bits/token or the
k10 gap ≥ 0 at e16. Pass: ≤ −0.0064 (≥ 0.3 MB gross).

## CPU tests (`test56.py`, k40 parent, fla replaced by per-step references emulating fla's bf16 l2norm output)
All pass: general reference = pysrc's `kda_recurrent_reference` to 1e-16; insertion bit-exact for x0 / xd / xp;
gamma gets a first-order gradient at 0; all 36 new scalars get finite gradients; no unused parameters.

## Results — family dead (pre-registered kill fires for both arms)

### GPU smoke (job 18477369, k10 parent, real fla kernels, 131,072 positions)
Explicit path vs plain model: relative loss difference 3.5e-5 (> 2e-5), so the null arm x0@k10 was added automatically.
fwd+bwd 0.214 s plain / 0.281 s xd / 0.412 s xp. gamma gets a gradient at 0 in both arms.

### Ladder (e16 gaps vs slot 33's `ftlr0.0005/ctl`, bits/token; `$HP_WORK/runs/56-ladder/fit56.{out,json}`)
| arm | k40 | k20 | k10 | prediction ± 2 SE | gross ΔS | ΔS with +2.7 h at 85 KB/h | verdict |
|---|---:|---:|---:|---:|---:|---:|---|
| xd | −0.0001 | −0.0001 | −0.0005 | −0.0012 ± 0.0009 | −53 KB | +176 KB | KILL |
| xp | −0.0000 | −0.0005 | −0.0008 | −0.0021 ± 0.0006 | −99 KB | +130 KB | KILL |
| x0 (null path) | | | −0.0004 | | | | path effect |

* The null path alone gives −0.0004 at k10, so net of the code path the state itself buys −0.0001 (xd) / −0.0004 (xp)
  at the top rung. The predictions above are not null-corrected, i.e. generous.
* **The gates barely open** (as slot 25's loop gates): at k10 e16, |4·gamma| ≤ 0.1 for 30 of 36 heads; the open ones sit
  in layers 12–14 (≤ 0.46). With fixed weights the network has no use for more KDA memory.

### Engine cost (CPU job 18477473, `bench/kdabench.cpp` on the shipped `src/tf1/opt/kda.cpp`)
12 layers, distinct states, EPYC 9534, 10k tokens x 5 ABAB repeats: base 23.7 µs/token, extra 13.7 µs/token for the
second 64-row block per head (+57.8 % of KDA time). 1.86 h on this node; scaled by the KDA share on the reference
machine (17.4 % of 26.5 h = 4.6 h vs 3.2 h here) **+2.7 h**. Job 18477375 hung on a taskset line and timed out.

## What this means
* Run time cannot be turned into KDA memory at a useful rate: ≤ 0.1 MB gross for 2.7 h (≤ 37 KB/h), below the
  85 KB/h the chart charges and in line with the other measured buyers (20–26 KB/h). Together with slot 25 (loops) and
  slot 53 (input views), compute at fixed weights keeps measuring ≈ 0 on this model: it is limited by bytes of weights,
  not by token-mixer state or FLOPs.
* Not tried (low prior after the above): a forced-open start (gamma = 1, damaged insertion), learned extra decays,
  4x expansion. Each would need ≥ 3x the measured top-rung effect to reach the bar.

## Cost
3.8 GPU-h (2 A100 x 1:53, account 2026-259), ~0.5 core-h.
