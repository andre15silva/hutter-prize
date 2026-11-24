# Slot 44 — ladder screen of four untried ideas (lit review 41: ideas 5, 6, 9, 10)

_2026-11-24. Code: branch `exp/44-ladder-arch` (worktree `$HP_WORK/wt/44`), `harness/slot44/`. Runs:
`$HP_WORK/runs/44-ladder/` (`<rung>/<arm>/`, `fit44.out` / `fit44.json` = the table below, `jobs/<job>/`). GPU
≈ 15.8 GPU-h on 2026-259 (cap 20). CPU < 1 core-h (tests on the login node)._

## Answer
| idea | arm | pred. full-scale ΔCE (bits/token, ±2 SE) | ΔS (MB, r = 1) [band] | pre-registered verdict | call |
|---|---|---:|---:|---|---|
| 5 selective attention | sel | +0.0060 ± 0.0066 | +0.29 [−0.02, +0.61] | **KILL** (band misses −0.1 MB) | dead: rung gain shrinks with size |
| 6 V-stream depth read + value residual | vmr | −0.0009 ± 0.0023 | +0.00 [−0.12, +0.12] | not killed (band only) | **null**: every rung gap ≤ 4e-4 |
| 9 KDA-only pair tie | tk vs uk | +0.0287 ± 0.0114 (break-even +0.0191) | +0.45 [−0.08, +0.98] | **KILL** (> +0.016, band misses −0.1 MB) | dead |
| 10a AdEMAMix slow momentum | adm | +0.0471 ± 0.0559 | +2.19 [−0.41, +4.80] | not killed (band only; wrong sign at k10 only) | **harmful at the top rung**: dead as configured |
| 10b Muon wd ×4 (0.4) | wd4 | +0.0742 ± 0.0307 | +3.46 [+2.02, +4.89] | **KILL** | dead |
| 10c Muon wd ×0 | wd0 | **−0.0152 ± 0.0067** | **−0.71 [−1.02, −0.40]** (r = 0.2: −0.14) | **PASS** | **the one live result** |

**Only Muon weight decay 0 deserves a full-scale QAT arm.** Its rung gaps are monotone and grow with size
(−0.0011 / −0.0024 / −0.0064 at e16), and they grow with epochs (k10: −0.0019 e4, −0.0038 e8, −0.0064 e16). wd ×4 is
its mirror image (+0.0063 / +0.0125 / +0.0314), so the lever is real. The size of the full-scale value is the open
question:
* the ln-N fit includes a confound: rung step counts scale with N (110 / 221 / 444 steps per epoch, full 545), and
  weight decay acts per step. A fit on ln(steps) instead, read at the full model's 8,720 steps per 16 epochs, gives
  **−0.0067 (−0.31 MB at r = 1)**. So a realistic band is **−0.3 … −0.7 MB at r = 1**;
* r is unknown. Used inside the QAT run itself (a 20-epoch fine-tune from parent2, the same mode as this ladder),
  r ≈ 1 is plausible. As a bf16-parent change only, slot 04's ≈ 20 % retention gives −0.06 … −0.14 MB;
* no-decay weights also change the int4 code distribution (size term, entropy), which the bf16 ladder cannot see.

## 1. Method (as pre-registered, board/log.md 2026-11-24 13:35Z)
* **Ladder.** Slot 33's calibrated lr-5e-4 fine-tune mode. Rung parents `k40/k20/k10 scratch/ctl.c128` (267 k / 494 k
  / 966 k params). Fine-tune arms = the matched control's config (60-epoch recovery plan, stop at e16, same seed and
  data order) with only `_slot44` changed. The reference is slot 33's finished `ftlr0.0005/ctl`; no new control
  was trained (ctl2 − ctl ≤ 1.1e-4). Tie: slot 33's 28-epoch tie plan from a KDA-only aligned average (`tavgk`), with
  its own untied control uk from the same start. Primary epoch e16 (fine-tune) / e28 (tie). Prediction = OLS line in
  ln(N/N_full) through the three rungs, read at N_full = 9,285,596, ±2 SE (`fit44.py`; it reproduces slot 33's C1,
  −0.0217 ± 0.0025).
* **Conversion.** ΔS = K·r·ΔCE + 2·ΔB + 85 KB/h·ΔT, K = 46,597,918 B per bit/token.
* **Arms** (all function-preserving at insertion except the tie, which is a damaged start by design):
  * **sel:** Leviathan's selective attention in the 4 softmax layers. Logits −= σ_l·F, with
    F[i,k] = Σ_{k<i'<i} relu(head-0 logit[i',k]). No self-masking; the first token of a document is never masked;
    σ_l (4 scalars) starts at 0.
  * **vmr:** a separate AttnRes depth read q_v for each mixer's value projection (15 × d, initialised to q_mix) plus
    a ResFormer value residual: v += λ_l·v_src (layer 3's v for the softmax layers, layer 0's post-conv v for KDA;
    14 scalars, λ = 0).
  * **adm:** AdEMAMix slow EMA on Muon (orthogonalise nesterov + α·m_slow) and AdamW. α = 5; β3 half-life 4 epochs
    in the rung's own steps; α and β3 warm up over 4 epochs.
  * **wd4 / wd0:** Muon wd 0.4 / 0 (base 0.1).
  * **tk:** q/k/v/o + forget-gate and output-gate up/down tied across l ↔ l+8 for l ∈ {0,1,2,4,5,6}. MLPs, the
    softmax layers, convs and beta stay per layer.
* **CPU tests** (`test44.py`, the k40 rung parent on CPU with fla's reference kernels):
  * selective attention equals Leviathan's O(T²) pseudocode to 1e-15, in values and gradients;
  * vmix / vres insertion is bit-identical;
  * every new parameter gets a gradient, with no unused parameter;
  * tieK ties exactly 48 tensors;
  * AdEMAMix with α = 0 equals FastMuon + AdamW, and its state_dict round trip is exact.
* **GPU smoke** on k40: all arms ran 40 steps, and the function-preserving arms equal the control at step 16.

## 2. Rung gaps (arm − reference, bits/token of the rung's in-sample eval)
| arm | epoch | k40 | k20 | k10 | prediction | secondary (e4 / e8, tie e8 / e16) |
|---|---:|---:|---:|---:|---:|---|
| sel | 16 | −0.0067 | −0.0057 | −0.0020 | +0.0060 ± 0.0066 | +0.0044 / +0.0053 |
| vmr | 16 | −0.0000 | +0.0002 | −0.0004 | −0.0009 ± 0.0023 | −0.0005 / +0.0001 |
| adm | 16 | −0.0055 | −0.0065 | +0.0145 | +0.0471 ± 0.0559 | +0.0226 / +0.0349 |
| wd4 | 16 | +0.0063 | +0.0125 | +0.0314 | +0.0742 ± 0.0307 | +0.0188 / +0.0401 |
| wd0 | 16 | −0.0011 | −0.0024 | −0.0064 | −0.0152 ± 0.0067 | −0.0045 / −0.0090 |
| tk − uk | 28 | +0.0226 | +0.0257 | +0.0246 | +0.0287 ± 0.0114 | +0.0480 / +0.0328 |

Raw evals of every arm are in `$HP_WORK/runs/44-ladder/fit44.out`.

## 3. Per idea
### 5. Selective attention — dead
* **Rung gains are real but shrink with size:** −0.0067 → −0.0057 → −0.0020. They are already present at e1
  (k40 −0.0037), so they are not slow learning.
* The ln-N line crosses zero before full size. The step-axis cross-check gives −0.0018 (−0.08 MB). Even read at the
  top rung alone (which the ladder forbids), −0.0020 ≈ −0.09 MB.
* **Likely reason:** the rung heads are 10 / 14 / 20 wide against 64 at full size. Selection helps weak heads, and
  the full model's 64-wide heads with a 1-KV head need it less.
* **Weights:** 4 scalars (8 B).
* **Engine time** (estimated, not built): the F update plus one subtraction per head is ≈ 1–3 % of the 5.9 h of
  windowed attention → +0.06–0.18 h → +5…15 KB.
* **Training cost:** my dense blocked implementation is 9× slower per step on the GPU. The flex score_mod variant
  produced wrong losses and gradients and was dropped (log, smoke3).

### 6. V-stream depth read + value residual — null
* **Every rung gap is within noise** (|G| ≤ 4e-4; ctl2 − ctl = 1.1e-4 at k40), at every epoch.
* The ±0.0023 band (±0.12 MB) is leverage on noise, not a signal. The pre-registered line does not kill it only
  because that band touches −0.1 MB.
* **Costs:** +11.6 KB of S in weights (15 × 192 bf16), plus +0.2–0.5 h of engine time for 16 extra depth reads
  (+17…42 KB).
* **Expected value ≈ 0 or slightly negative.**
* arch.md's own kill line asks for a from-scratch ladder (≈ 40 GPU-h) before a final kill, because insertion misses
  learning-speed effects. With slot 32's finding that such effects vanish on a trained model, I do not recommend it.

### 9. KDA-only pair tie — dead
* **Saving:** 1,179,648 params (12.7 %) = 889,918 B of S (slot 31's per-weight code costs: anchor-side 896,602,
  partner-side 883,234). Break-even ΔCE = **+0.0191**, slightly below arch.md's 0.0197, which used a flat bit rate.
* **Measured:** gaps +0.023 / +0.026 / +0.025 at e28, predicted +0.0287 ± 0.0114. The net is +0.45 MB, worse.
* **Per parameter, sharing KDA hurts more than the all-matrix tie:** T2 costs +0.044 / +0.045 / +0.062 at the same
  rungs for 4.52 M params, while KDA-only costs ~55 % of that for 26 % of the parameters. ALBERT's "sharing attention
  is cheap" prior does not carry to KDA mixers.
* The gap is flat over the rungs and was still +0.033 at e16 → +0.029 at e28, shrinking only slowly.

### 10. Optimizer
* **adm** (α = 5, half-life 4 epochs) **helps the small rungs** (−0.006 at k40/k20) **and hurts k10** (+0.0145).
  * At k10 the loss rises through e8 (1.7205 → 1.7356) before partly recovering.
  * The slow term is too strong for the largest rung (most steps per epoch, longest memory in steps).
  * Pre-registered rule: not killed, but only because its band is ±0.056. The central value is +2.2 MB. **Dead as
    configured**; a weaker α (1–2) would be a new arm, low prior.
* **wd4 is clearly harmful** (+3.5 MB). It mirrors wd0, which confirms that the weight-decay lever is real.
* **wd0** is the one live result (see the Answer section).

## 4. GPU use
| job | what | GPU-h |
|---|---|---:|
| 18454933 | smoke (all arms 40 steps on k40; sel failed to compile) | 0.18 |
| 18455215 | smoke2: sel dense works (9× per step), flex head dim < 16 | 0.14 |
| 18455368 | smoke3: flex padded, wrong loss/grads (cancelled by me after its check) | 0.15 |
| 18454937 | main, exited at once ("no arms": multi33 pipefail bug, fixed) | 0.04 |
| 18457305 | main2: 21 arm-rungs, 4 A100, 3:49 (k10 sel alone took 3.8 h) | 15.25 |
| **total** | | **≈ 15.8** |

## 5. Recommendation to the lead
1. **Full-scale QAT arm: p2l2x20's recipe with Muon wd = 0**, against p2l2x20 itself (same parent2, plan and size
   term). Cost: one QAT run (≈ 36 GPU-h for 20 epochs on 4 A100). A 5-epoch screen in lit-review idea 7's shared-control
   batch is a cheaper first read.
   * Expected: −0.3 … −0.7 MB if the gain carries into QAT at r ≈ 1; −0.06 … −0.14 MB if it only helps the bf16 parent.
   * Also watch the code entropy, since no-decay weights may spread the int4 histogram.
   * If it holds, try wd 0.025 too (the effect is monotone in wd).
2. Close ideas 5, 6 and 9. Close idea 10a as configured.
3. **Fixed bug** in slot 33's `gpu/multi33.sh` (`exp/44-ladder-arch`): its "no arms" check fails on set files over
   ~4 KB under pipefail. Slot 38 and anyone else using it are exposed.
