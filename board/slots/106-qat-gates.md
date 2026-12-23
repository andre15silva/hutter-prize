# Slot 106 — cheap gates for January's QAT programme (J077, J029, J027, J038)

Claimed 2026-12-23 UTC (idea swarm 2, docs/notes/100-idea-swarm-2/README.md §2 item 6; triage.json rows J027, J029,
J038, J077). Branch `exp/106-qat-gates` (worktree `$HP_WORK/wt/106`), code `harness/slot106/`, runs
`$HP_WORK/runs/106-gates/`. Cap 1.5 GPU-h + 8 CPU core-h (account berzelius-2026-371). No full compression runs.

## Question
Which full-scale QAT arms are worth ~30–45 GPU-h in January? Four gates, cheapest first. Pass-through for any S figure:
**ΔS = s·ΔCE·487,298,491/8 + 2·ΔC, s = 0.734** (b80w_fin's measured L1 slope; 0.001 bits/token ≈ 44.7 KB); also at s 0.5.
The full-scale bar for any January arm is pre-registered here: **≤ −60 KB vs the slot 99 model (b80w_frz2_fin)**.

## Kill lines (pre-registered before any job; from the short list, made precise)

**J077 (0 GPU): was the PPMd-prior activation scale optimised?** Read `scale_init` and `k` of the activation
`Quantization` in the recipe; compute the init value (analytic k·mean|p| and the actual value in b80w's step-0 QAT
state `init_q0_model.tch`), its trajectory e1…e20 and in b80w_fin, and compare with the shipped 0.0022736.
**Kill (p → 0.05) if the trained scale sits more than ×1.5 from its init in either direction**
(|ln(s_trained / s_init)| > ln 1.5): QAT chose the clip. If within ×1.5, the lever stays at p 0.1 and its eval-only step
(clip-only / floor-only at the prior site) rides the J038 CPU job.

**J029 (0 GPU): QAT length at wd 0.** From the per-step logs (same seed, same data order, same 20-epoch cosine) of
b80w (wd 0) and p2l2x20 (wd 0.1), plus l2x40 and m46wd0/m46ctl for context: per-epoch mean train bits/token CE_e and C1
proxy C_e (`rate/weight_symbol_entropy_proxy_B`); matched-byte rate **d = OLS slope over e12…e20 of
CE_e + λ·C_e**, λ = 16/(0.734·487,298,491) = 4.47e-8 bits/token per byte. **Kill the length arm unless
d_b80w ≤ 1.5·d_p2l2x20** (both negative = improving; if d_p2l2x20 ≥ 0, survive only if d_b80w < −0.0003/epoch).
If it survives: specify the peak-LR / longer-QAT resume arm for January as I15's Muon-control arm (no separate job).

**J027 step 1 (CPU): effective-LR confound.** Per-tensor Frobenius norms of the slot 44 e16 states, wd0
(`runs/44-ladder/kN/wd0`) vs ctl (`runs/33-ladder/kN/ftlr0.0005/ctl`, same parent, same step 7102), k10 and k20,
Muon-governed matrices; statistic = median per-tensor ratio ‖W_wd0‖/‖W_ctl‖ (also norm-weighted mean and the share of
tensors > 1.3). **Confound live if the median > 1.3 at either rung; dead if ≤ 1.1 at both; else unclear.** Step 2 runs
only if live or unclear.

**J027 step 2 (~0.35 GPU-h): matched cooldowns.** Both e16 states at k10 and k20, 2 epochs, LR from the e16 value to 0
(same schedule for both; each arm keeps its own Muon wd), same data order; re-measure the bf16 gap on the rung's eval
package. **Kill J027 if the pooled gap shrinks by more than 60 %**: 1 − (g10c + g20c)/(g10 + g20) > 0.6, where g are the
uncooled e16 gaps (−0.0064 k10, −0.0024 k20, slot 44) re-read with the same eval.

**J038 (CPU slice instead of ~0.3 GPU-h): activation rounding vs clip.** Zero-shot on b80w_fin, paired on held-out
documents: arm M = every int8 activation quantiser uses s_t = min(s_static, max|x_t|/127) per row (token), so the clip is
unchanged wherever today clips; control = static. Per site: share of rows with max|x_t| < 127·s/4 and share of clipped
entries. **Kill (close the activation family, no training) if M gains < 0.0003 bits/token.** A January QAT resume
(per-row min-scale vs matched static control, kill ΔCE > −0.001) is funded only if M gains ≥ 0.0005; 0.0003–0.0005 is
grey and does not fund it.

## Status
* 2026-12-23: claimed; kill lines pushed before any job.
* 2026-12-23: **J077 read (0 GPU)** and **J027 step 1** (CPU job 18826746, 4 cores, < 1 min): see Results. **J029 read**
  (log parsing on the login node, `harness/slot106/rate106.py` → `runs/106-gates/rate106.json`). J027 step 1 = unclear
  (k10 median 1.298) → step 2 submitted: job 18826810 (1 A100, 4 cooldown arms concurrently, -t 0:50). J038 CPU job
  18826781 (8 cores, 250 k rows, 217,647 scored tokens, 62 batches).
* 2026-12-23: step 2's first job 18826810 ran k20 only (the two k10 arms ran out of memory with 4 arms on a 40 GB A100);
  k10 rerun as job 18826948. J038 replicated on disjoint documents (job 18826879, with per-site arms and a determinism
  repeat), on the slot 99 model (job 18826944) and against rounding-lottery null arms (job 18827064).
* Compute used: GPU 14:18 + 18:00 on 1 A100 = **0.54 GPU-h**; CPU 8 cores × 38 min + 4 × 0.3 min = **5.1 core-h**
  (≈ 0.32 GPU-h eq). Total ≈ 0.86 GPU-h eq of the 1.5 GPU-h + 8 core-h cap.

## Results (details: docs/notes/106-qat-gates.md)
| gate | measured | kill line | verdict |
|---|---|---|---|
| J077 | prior act. scale init 0.000813 → 0.00274 after 1 QAT epoch → 0.00244 (b80w_fin): ×3.0 | > ×1.5 from init | **KILLED** (p 0.05); prior min-scale −0.00004, prior float +0.0014 |
| J029 | late (e12–e20) matched-byte rate b80w −0.00221/ep vs p2l2x20 −0.00252/ep: ratio 0.88 | < 1.5 | **KILLED**; wd-0 lead −0.0048 (e9) → −0.0024 (e20) |
| J027 s1 | median ‖W_wd0‖/‖W_ctl‖ e16: k10 1.298, k20 1.149 | live > 1.3, dead ≤ 1.1 | unclear → step 2 |
| J027 s2 | cooled gap k10 −0.00635 → −0.00304, k20 −0.00236 → −0.00152; pooled shrink 47.6 % | > 60 % | **survives**, but ~half is cooling: central ≈ 20–25 KB ≪ −60 KB bar |
| J038 | zero-shot per-row min-scale: b80w_fin −0.00123 ± 0.00019 / −0.00116 ± 0.00018 (two slices), slot 99 model −0.00105 ± 0.00017; null arms ±0.00025 | < 0.0003 kill, ≥ 0.0005 funds the QAT arm | **PASS** |

**J038 S-equivalent (zero-shot, s 0.734 / 0.5):** slot 99 model −47 KB / −32 KB (all 160 sites); mlp.down + out-proj +
softmax values only −38 / −26 KB. CPU slice and PyTorch reference: not yet an engine/L1 number.

**January programme (recommendation):** (1) J038-A engine per-row min-scale, 0 GPU, L1 check + time cost, bank at
≤ −25 KB L1 and ≤ 0.15 h; (2) J038-B slot 99 finish (frz2 + fp32) redone with min-scale in the training forward,
≈ 9 GPU-h, pass at ≤ −60 KB vs slot 99 and ≥ 0.0003 beyond zero-shot; (3) J027 full-scale trunk not funded (survives
the line, cooled central ≈ 20–25 KB for ≈ 61 GPU-h); (4) J029 and J077 closed.
