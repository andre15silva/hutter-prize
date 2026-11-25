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

## Results
(pending: GPU job 18477369, engine bench job 18477375)
