# Slot 28 — the size frontier: where is the S-optimal transformer size?

_Status 2026-11-22T23:15Z: pricing done (no GPU), width sweep written, CPU-rehearsed (job 18422941, all checks pass) and
bound; GPU arms not yet submitted. Code: branch `exp/28-size-frontier` (worktree `$HP_WORK/wt/28`):
`harness/slot28/frontier.py` (pricing, standard library), `harness/slot28/gpu/` (arms), outputs in `results/28/`
(points.tsv, slopes.tsv, s_of_n.tsv, mc.json, thresholds.tsv, s_of_n-{light,dark}.svg, report.txt)._

## The question
The data is in-sample (train = test) and the weights are paid twice, so the curve that matters is
S(N) = 2·container(N) + coded_bytes(CE(N)) + programs, with coded_bytes = s·CE·487,298,491/8 and s = 0.765
(slot 24). How far is today's size (9.29 M parameters, d_mlp 1024) from the S-optimum, and can resizing reach the
award?

## Answer before the sweep
* **The cost side is exact.** One MLP unit (in all 16 layers) costs 2,490 B per copy to add (3.20 bits/weight + its
  scale) and saves 2,144–2,368 B to remove (slot 03's saliency re-packs). So **a parameter must earn
  7.7 bits (removal) to 8.5 bits (growth) of transformer-alone code over the stream to pay for its two copies.**
  Memorisation earns at most ~2 bits per parameter (the C40 pilots: 1.5–2.2 bits/param at e60, as the capacity law
  says). **So pure memorisation never pays here, and growth must come from generalisation.**
* **The only full-package measurement of the value of parameters is slot 08's weight tie.** 4.76 M vs 9.29 M unique
  parameters at equal compute: +0.083 bits/token at e28 (+0.070 at e8, still growing). The slope is
  β = −dCE/dlnN = 0.124 per e-fold (0.168 if tied parameters are worth 1.19 untied ones, as slot 10's proxy found).
  On average, the removed parameters earned ≈ 8.9 bits each.
* **Break-even slope at today's size: β* = 0.146 (shrinking) / 0.162 (growing)**, band 0.135–0.174 over s.
  The measured β sits at break-even. **Today's size is at the S-optimum within the resolution of existing data.**
* **Gain from resizing (log-linear, the least curved form, so an upper bound for a given slope).** At β = 0.124 the
  optimum is d_mlp ≈ 792 (7.9 M parameters) and is worth −84 KB beyond p2l2x20 (−216 KB vs shipped). At β = 0.15–0.20
  the optimum is d_mlp 1024–1048 and gains nothing.
* **Award by resizing** (−802 KB beyond p2l2x20, at r = 1):
  * shrinking needs β ≤ 0.080, i.e. 35 % below the tie's e28 value, which is still rising;
  * growing needs β ≥ 0.285, i.e. 1.7–2.3× the tie. Growth is also capped by run time: +46 s per unit and 5.3 h of
    headroom give d_mlp ≤ ~1440, and the engine caps d_mlp at 1248 as built.
* **Monte Carlo** (4,000 draws). β is taken from the tie, with:
  * sharing credit 1–1.19;
  * convergence ×1–1.3;
  * a lognormal transfer factor, σ 0.35, from "tie at a damaged start" to "width of a trained model";
  * curvature α U(0, 0.5), QAT retention of capacity changes r U(0.8, 1.2), s U(0.71, 0.83), unit costs ±5 %, and
    d ≤ 1440.

  Result:
  * β p50 0.165 [p5 0.089, p95 0.306];
  * optimum d* p50 1024 [p5 480, p95 1440];
  * gain p50 −42 KB [p5 −1.10 MB, p75 0];
  * **P(award by resizing) ≈ 9 %**: 2.7 % from shrinking, 6.1 % from growing (the growing share needs engine and
    run-time work);
  * P(gain > 100 KB) 41 %.
* **The decisive unmeasured assumption is r**, the share of a capacity change kept after QAT. Slot 04 measured that a
  *training-state* gain is kept only ~20 % (parent2), and upstream's 0.032-worse uncooled parent cost nothing after
  96 QAT epochs. I assume capacity is different, because QAT cannot add parameters: r ≈ 1 (0.8–1.2). If instead r were
  0.6, shrinking to d ≈ 280 would reach −1.14 MB vs shipped. That is an award, so this assumption must be tested
  whenever a prune arm lands near the line (see the sweep rules).

## 1. Every measured (size, CE) point
Classes: **F** = full 2.0 package, our evaluator (reproduces upstream's 1.40507 to 3·10⁻⁶): comparable with each
other. **D** = upstream 1.0's package D (different stream form and evaluator): comparable only within D.
**C** = C40 probe (first 40 MB, 23.8 M positions, memorisation regime): only within C. **X** = other data.
Full table: `results/28/points.tsv` (35 rows).

| id | class | params | epochs | bf16 CE | strict CE | container B | bits/param |
|---|---|---:|---|---:|---:|---:|---:|
| upstream 2.0 b1 / b2 / b3 | F | 9,285,596 | 100 / 200 / 600 (b3 not cooled) | 1.3475 / 1.3450 / 1.3774 | | | |
| upstream 2.0 shipped | F | 9,285,596 | 600 + QAT 96 + fp32 16 | | 1.405069 | 3,744,629 | 3.23 |
| recovery (control) e0/4/16/32/48/60 | F | 9,285,596 | from de-quantised shipped | 1.408913 / 1.406303 / 1.386391 / 1.367305 / 1.351471 / 1.347660 | | | |
| parent2 | F | 9,285,596 | recovery + 60 cooled | 1.344953 | | | |
| QAT l1x20 / l2x20 / l3x20 (recovery) | F | 9,285,596 | 20, λ 2.7/5.4/8.1e-9 | 1.347660 | 1.40224 / 1.41341 / 1.42630 | 3,985,818 / 3,502,704 / 3,252,482 | 3.43 / 3.02 / 2.80 |
| QAT l2x40 | F | | 40, λ 5.4e-9 | 1.347660 | 1.41710 | 3,430,685 | 2.96 |
| QAT p2l15x / **p2l2x20** / p2l26x (parent2) | F | | 20, λ 4.05/5.4/7.0e-9 | 1.344953 | 1.40748 / **1.41371** / 1.42107 | 3,689,213 / **3,483,102** / 3,321,868 | 3.18 / 3.00 / 2.86 |
| QAT ctl5 / l0-5 (5 ep, λ 2.7e-9 / 0) | F | | 5 | 1.347660 | 1.39852 / 1.39797 | 4,384,454 / 4,418,612 | 3.78 / 3.81 |
| **tie t2 / u2, e8** | F | **4,763,612** / 9,285,596 | 8 from aligned-average start | 1.59434 / 1.52464 | | | |
| **tie t2 / u2, e28** | F | **4,763,612** / 9,285,596 | 28 | 1.53105 / 1.44836 | | | |
| hnm h16 (+2.10 M hashed n-gram params) e16 | F | 11,388,892 | recovery plan | 1.387915 (+0.0015) | | | |
| window 1024 e16 / loop t2 e4 (0 params) | F | 9,285,596 | recovery plan | 1.394422 / 1.406262 | | | |
| upstream 1.0 shipped | D | ≈ 7.8 M (d_mlp 768, older arch) | 1000 + QAT 32 + fp32 6 | | 1.2915 | 3,716,667 | 3.81 |
| beehive e100 / e500 / e930 / e1344 | D | 9,285,596 | from scratch | 1.3242 / 1.2991 / ≈1.2664 / 1.2448 | | | |
| beehive shipped (w1536; w2048) | D | 9,285,596 | 930 + QAT 64 + fp32 1 | | 1.27404 (1.26970) | 3,649,198 | 3.14 |
| beehive matched finish (size term last 21) | D | | | | 1.26051 | 4,374,907 | 3.77 |
| C40 pilots, d_mlp 768 / 1024 / 1280 / 1536, e16 | C | 7.71 / 9.29 / 10.86 / 12.43 M | 16 of 60 | 0.9752 / 0.8831 / 0.8464 / 0.8126 | | | |
| C40 pilots, same, e60 | C | | 60 | 0.6643 / 0.5226 / 0.4215 / 0.3333 | | | |
| fx2-cmix-T 6m | X | 5,868,864 | 320 + QAT 256 | | 1.314 bits/byte | 2,930,652 | 3.99 |

What is *not* there: no full-package width variant was ever trained (slot 05's w1280/p768 arms were never run);
fx2-cmix-T's 8m/10m checkpoints have no results; beehive's e1344 QAT arm has no result.

## 2. Fit and prices
**Training length at fixed N (class F, bf16).** From the de-quantised shipped start: e16 −0.0225, e60 −0.0613,
e120 (parent2) −0.0640. Doubling 60 → 120 epochs buys 0.0027 in bf16, and about 20 % of that survives QAT.
Upstream's 500 further epochs "brought almost no gain". So at this size, training length is saturated.
Beehive (class D, from scratch) still fell 0.022 from e930 to e1344, but that is a from-scratch run, not a fine-tune.

**CE vs N.** Class F has a single N except the tie pair. Class C has a clean four-width family. The width slope there
grows with training: β 0.21 (e8) → 0.33 (e16) → 0.69 (e60), i.e. 0.5 → 1.8 bits of data per marginal parameter.
That is the memorisation regime and not transferable. Slope evidence (`results/28/slopes.tsv`):

| source | regime | β (bits/token per e-fold) |
|---|---|---:|
| tie e28 (raw / ×1.19 credit) | F bf16, equal compute, damaged start | 0.124 / 0.168 |
| tie e8 | same | 0.104 / 0.141 |
| beehive vs 1.0 strict (w1536 / w2048) | D, bundle with arch changes and 3.81 vs 3.14 bits/param | 0.100 / 0.125 |
| C40 width fit e16 / e60 | C, memorisation | 0.33 / 0.69 |
| memorisation floor (1.5–2 bits/param) | theory + C40 | 0.029–0.038 |
| **break-even β*** (remove / add) | s 0.765 | **0.146 / 0.162** |
| award needs (r = 1) | | ≤ 0.080 or ≥ 0.285 |

**S(N) vs cmix-neif 2.0, KB** (negative = better). The p2l2x20 recipe at each width; log-linear CE; strict = bf16
change (r = 1); growth charged 85 KB per extra run-time hour; award line −934. The figure is
`results/28/s_of_n-light.svg`.

| β | 256 | 384 | 512 | 640 | 768 | 896 | **1024** | 1152 | 1280 | 1408 | 1536 | optimum |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| params (M) | 4.57 | 5.35 | 6.14 | 6.93 | 7.71 | 8.50 | 9.29 | 10.07 | 10.86 | 11.64 | 12.43 | |
| 0.080 | −952 | −967 | −900 | −772 | −596 | −380 | −132 | +341 | +837 | +1353 | +1886 | d 336, −972 |
| 0.100 | −291 | −454 | −515 | −499 | −423 | −298 | −132 | +265 | +691 | +1142 | +1614 | d 544, −517 |
| **0.124 (tie)** | +503 | +162 | −52 | −171 | **−215** | −199 | −132 | +174 | +516 | +889 | +1288 | d 792, −216 |
| 0.150 | +1362 | +829 | +449 | +184 | +10 | −91 | −132 | +76 | +327 | +614 | +934 | d 1024, −132 |
| 0.168 (tie ×1.19) | +1958 | +1291 | +796 | +430 | +165 | −17 | −132 | +8 | +196 | +425 | +689 | d 1024, −132 |
| 0.200 | +3016 | +2112 | +1413 | +867 | +442 | +115 | −132 | −114 | −38 | +87 | +254 | d 1048, −134 |
| 0.250 | +4669 | +3396 | +2376 | +1550 | +875 | +321 | −132 | −303 | −402 | −440 | −425 | d 1432, −441 |
| 0.124, r = 0.6 | −1137 | −1111 | −1008 | −849 | −644 | −403 | −132 | +362 | +878 | +1412 | +1962 | d 280, −1139 |

With power-law curvature (α 0.34) every gain is smaller: β 0.124 → d 848, −63 KB beyond p2l2x20.

**Reference lines (exact, s = 0.765, K = 46,597,918 B of S per bit/token).**
* Award at fixed bytes: ΔCE = −0.02004 bits/token vs shipped (s band 0.71–0.83: −0.0216…−0.0185).
* Beyond p2l2x20: −0.01720.
* 1 B of container = 2 B of S = 4.292·10⁻⁸ bits/token. 100 KB of container = 0.00429 bits/token, and
  −0.0047 bits/token = 109.5 KB of container.
* At fixed CE, the award needs −467 KB of container per copy.

**QAT gap with N.** The gap is 0.069 at the shipped size: p2l2x20 1.41371 vs parent2 1.34495. Assumed independent of N at fixed bits/weight. LLM evidence says smaller models
are a little *less* robust, which would push the optimum up; that is not measured here.

## 3. Width sweep (GPU; written, rehearsed, bound — the lead submits)
Arms (`harness/slot28/gpu/envs/`), each = the recovery run's own cfg.json (60-epoch plan, seed, data order, evals at
4/16/32/48) with only init, d_mlp and `stop_at = 16` changed. The recovery run is the matched control (e4 1.4063027,
e16 1.3863909). Init:
* p512, p768: slot 05's Fisher-saliency prune of warm_bf16. The saliency is computed once on the full package and
  shared, so the 512 units are a subset of the 768.
* w1536: function-preserving widen.

Every arm has:
* `watch/ref` = the recovery directory (the watcher reads its top-level log.jsonl), with the watch.py sidecar running;
* `watch/owner`;
* gate28.py sidecar with `--stop`. Widen arms: eval0 must equal the control's to 1e-6, step 16, steps 48–256,
  epoch 1, e4 ≤ +0.0025. Prune arms: eval0 gap ≤ 0.6/1.5 bits, then recovery to 0.6× and 0.35× of it by step 256 /
  epoch 1, and e4 ≤ 1.5× break-even.

A density measurement of the stopped model follows. Rehearsal 18422941 (`results/28/check28-18422941.out`) checked:
* resize and strict CPU load at 512/768/1280/1536, nested prune sets, parameter counts;
* cfg diff = d_mlp/init/name/out/stop_at only;
* gate replays: control vs itself passes, slot 20's worse arm fails, a synthetic prune arm passes/fails as designed;
* the watcher reads the recovery log as reference.

**Pre-registered e16 rules** (bf16 ΔCE = arm − control at e16; s 0.765, r 1; `results/28/thresholds.tsv`):

| arm | params | break-even ΔCE | award ΔCE | tie predicts | KILL if ΔCE(e16) > | AWARD-CAPABLE if ≤ |
|---|---:|---:|---:|---:|---:|---:|
| p512 | 6.14 M | +0.0496 | +0.0324 | +0.051 | +0.0496 | +0.0324 |
| p768 | 7.71 M | +0.0248 | +0.0076 | +0.023 | +0.0248 | +0.0076 |
| w1536 | 12.43 M | −0.0667 | −0.0839 | −0.036 | −0.0242 (×2.75 C40 maturity credited) | −0.0305 |

* **KILL:** stop at e16, no more GPU on that width.
* **SUB-AWARD:** report the optimum; no further GPU from this budget (a ≤ 200 KB resize gain needs ~150 GPU-h plus
  engine work and an L3 to bank; that is the lead's call).
* **AWARD-CAPABLE:** continue the same slot with STOP_AT=32 (≈ 7.5 GPU-h). For a prune arm, also run a matched
  5-epoch QAT retention pair (arm vs control milestone at the same plan epoch, ≈ 13 GPU-h) to measure r before any
  claim.

Prune arms are charged no time saving: freed hours have no buyer (slots 20/25). The prune arms' kill line is the
break-even itself, because on C40 a pruned arm's gap grew after the transient (e16 → e60 ×1.54), and the tie gap grew
too.

**Commands** (from `$HP_REPO`, account 2026-259; the slots are already bound):
```bash
cd $HP_REPO
sbatch -A $HP_ACCOUNT --gpus=4 -C thin -t 03:30:00 -J hp-gpu-28-p768  --export=ALL,SLOT=s28-p768  harness/slurm/gpu_slot.sbatch
sbatch -A $HP_ACCOUNT --gpus=4 -C thin -t 03:30:00 -J hp-gpu-28-p512  --export=ALL,SLOT=s28-p512  harness/slurm/gpu_slot.sbatch
sbatch -A $HP_ACCOUNT --gpus=4 -C fat  -t 03:30:00 -J hp-gpu-28-w1536 --export=ALL,SLOT=s28-w1536 harness/slurm/gpu_slot.sbatch
# if 80-GB nodes are scarce, instead of w1536 (fits 40 GB, inside the run-time headroom):
# sbatch -A $HP_ACCOUNT --gpus=4 -C thin -t 03:30:00 -J hp-gpu-28-w1280 --export=ALL,SLOT=s28-w1280 harness/slurm/gpu_slot.sbatch
```
Estimated cost: about 2.3 h wall each. That is stage 2.5 min, Fisher ~7 min on 1 GPU (prune only), eval0 5 min,
16 epochs × 7 min, two evaluations and density. Total ≈ 9–10 GPU-h per arm, **≈ 28 GPU-h for the three**. Results:
`$HP_WORK/runs/28-size/full/arms/<arm>/{curve.tsv,gate28-final.json,watch/}`.

## 4. Not verified / caveats
* β from the tie comes from a destroyed start (eval0 7.885) and removes attention/KDA as well as MLP parameters.
  The sweep replaces it with the real operation.
* e16 is a ranking proxy. On C40 the width gap at e16 was 36 % (widen) and 65 % (prune) of e60.
* The QAT retention r of capacity changes is assumed, not measured.
* d_mlp ≠ 1024 needs engine changes before any L1/L3:
  * prune: the fast-weight msd divisor and `config.ints[5]`;
  * > 1248: restructure the msd loop.

  The NP2 export at other widths is untested.

## Sweep result (2026-11-23, lead, pre-registered rules applied)
| arm | params | ΔCE vs matched control | implied β | verdict | ≈ ΔS |
|---|---:|---:|---:|---|---:|
| p512 | 6.14 M | +0.0820 (e4; e0 +0.683) | 0.198 | KILL at G4 (0.0744) | +1.51 MB |
| p768 | 7.71 M | +0.0386 (e4; e0 +0.313) | 0.207 | KILL at G4 (0.0372) | +0.64 MB |
| w1536 | 12.43 M | −0.0205 (e16; e4 −0.0054) | 0.070 | KILL at e16 (−0.0242) | +2.15 MB, plus run time |

Break-even slopes are 0.146 (shrink) and 0.162 (grow). Shrinking loses (β ≈ 0.20) and growing loses (β ≈ 0.07):
today's width is the S-optimum, with a steep minimum. The conditional follow-ups (e32, QAT retention r) were not
triggered. GPU: 17.6 GPU-h of ~37 budgeted. Evidence: `$HP_WORK/runs/28-size/full/arms/*/watch/gate28.json`; jobs
18422961–63.

## Slot 28's analysis of the sweep (2026-11-23T03:10Z)
The pre-registered verdicts stand. Two magnitudes in the summary above need correcting.

**1. The prune arms stopped at e5 while their gap was still closing.** Paired train-loss gap by epoch, in bits:
* p768: 0.059 / 0.048 / 0.041 / 0.038 / 0.037;
* p512: 0.137 / 0.104 / 0.089 / 0.082 / 0.078.

Projected e16 ΔCE (`results/28/fit_gap.txt`) and what it means for S beyond p2l2x20:

| arm | no floor | power + floor | exp floor | β | ΔS |
|---|---:|---:|---:|---:|---:|
| p768 | +0.027 | +0.032 | +0.036 | 0.14–0.19 | +0.08…+0.50 MB |
| p512 | +0.055 | +0.068 | +0.075 | 0.13–0.18 | +0.27…+1.20 MB |

**2. w1536's gap was still opening fast at e16:** −0.0054 at e4, −0.0205 at e16. Its β of 0.070 is a lower bound. With
C40's ×2.7 maturity to e60 it would be ≈ 0.19, about the growth break-even. Growth stays excluded by run time
(+6.5 h > 5.3 h), by the engine cap, and by the award gap: even at ×2.7 it reaches −0.056, against −0.084 needed.

**Optimum.** A fit through the three arms (CE quadratic in lnN, d 512–1536) puts it beyond p2l2x20:
* d 912–1024 and 0 to −60 KB at r = 1;
* −6 to −203 KB at r = 0.8.

The minimum is shallow and sits at today's width within ±15 %.

**The award is reachable only in a joint tail.** The prune gap would have to keep decaying with no floor to e60, and
QAT would have to keep ≤ 80 % of the capacity loss. Then d 512 gives −886 KB beyond p2l2x20. Both C40 and the tie
argue against the first condition (≈ 4 % joint, my estimate).

**Cheapest discriminator.** Resume p512 to e16, ≈ 6 GPU-h. If ΔCE(e16) > +0.0615, the size axis is closed. If it is
≤ +0.0615, continue to e32 and run the QAT retention pair.

**Full path, if the tail survived.** About 130 GPU-h (equivalent) plus about 1 week:
* parent at d 512: 60 + 60 bf16 epochs, ≈ 60 GPU-h;
* QAT 20 epochs, ≈ 19 GPU-h;
* NP2 export at d 512 (untested at that width);
* engine: fast-weight msd divisor and `config.ints[5]`;
* loader L1, then L3: 2 × ~50 h on CPU ≈ 25 GPU-h equivalent;
* the tests before it: discriminator 6 + e32 7 + QAT retention pair 13 ≈ 26 GPU-h.

Watcher finding: all three sidecars exited on their first pass (no log.jsonl yet means "idle 30 min"). Fixed on
`exp/28-size-frontier@862a8c6`.
