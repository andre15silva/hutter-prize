# Slot 109: final report of the 10 %-target idea swarm

## 1. Bottom line

- **No.** The swarm found no route to 10 % (S ≤ 84,050,000). The three judges put the odds at **about 0.3 %** (range 0.1–1 %).
- **Only one idea could plausibly be worth several MB:** a ternary or 2-bit model trained from scratch that gets about 3.6× the effective parameters per container byte of today's int4 (about 7× if pass-through is 0.51). Every measurement in the repo puts that ratio near 1.0. On top of that it would need an AVX2 kernel at least 2.5× faster per weight, a from-scratch rebuild that matches parent2 (never done), 2,000–3,500 A100-h-eq and 6–9 engineer-months.
- **Recommended:** run about 8 cheap gates with kill lines written down in advance at the level 10 % needs. Most are CPU-only. They cost about 40–60 GPU-h over 6–8 weeks, and at most about 130 GPU-h over 90 days. There is an 85–90 % chance they simply close the question, with evidence on record.
- **In parallel,** bank the 92.87 M bundle and keep most of the budget on the 1 % award line, which is 506 KB below our best verified S.

## 2. The three roadmaps, ranked

Judge scores are listed as (judge 1 / 2 / 3). Positive MB means S goes down.

### A. Gate first, then one rebuild (7.5 / 7 / 7.5): ranked first

Every judge put this first. It costs little, writes its kill lines before spending anything, allows only one rebuild and only if a gate passes, and leaves about 50 % of the budget for the award line. If everything works: **8.8 MB, against the 8.82 MB needed. p(10 %) = 0.4 %.**

| step | MB | p | cost |
|---|---:|---:|---|
| B0 bank the existing bundle | 0.09 | 0.9 | 2 coder runs |
| S0 write the route-closure ledger and kill lines | 0 | 1.0 | 0 GPU-h |
| S1 Hopper speed ratio (T100 → I31) | 0 | 0.7 | 0.3–0.4 GPU-h |
| S2 LUT-kernel microbenchmark | 0 | 0.4 | 2–4 core-h |
| S3 low-bit rungs trained from scratch (T040+T008+T039) | 3.5 | 0.05 | 24–36 GPU-h (+60 for k10) |
| S4 variational weights (T086) | 0 | 0.02 | ~4 GPU-h |
| S5 closing screens (T014, T058, T018) | 0 | 0.03 | ~1 GPU-h + 8 core-h |
| S6 stream-memory gate (T076, T103, T026, T027) | 2.0 | 0.04 | ~3 GPU-h + 30 core-h |
| S7 online co-model (T107) | 0 | 0.02 | 3 GPU-h + 5 core-h |
| S8 never-reset memory probe (T024) | 0.2 | 0.03 | 3–5 GPU-h |
| S9 architecture search (T041) | 1.5 | 0.03 | 40–45 GPU-h |
| S10 routed depth as a time source (T005) | 0.5 | 0.3 | ≤ 6 GPU-h |
| S11 re-solve the model size at the new price (T106) | 1.0 | 0.3 | 4–6 GPU-h |
| S12 one bundled from-scratch rebuild | 0 | 0.5 | 600–1,500 A100-h-eq |
| S13 rules contingency (T013), no petition | 3.5 | 0.01 | 0 |

Compute ask, made only if a gate passes: 500–900 Hopper GPU-h, or about 700–1,500 A100-h.

### B. Fund first, one consolidated rebuild (6.5 / 6 / 6.5)

This roadmap has the most honest overlap accounting and is the only one that makes the from-scratch parity run an explicit step (S7). Its weakness is that it asks for the cap raise and the parity run before any supply-side gate has passed. If everything works: **6.5 MB. p(10 %) = 0.7 %.**

| step | MB | p | cost |
|---|---:|---:|---|
| S0 bank the bundle | 0.09 | 0.9 | ~110 core-h |
| S1 raise the cap + Hopper | 0 | 0.55 | 0.3–0.4 GPU-h |
| S2 paper certificates | 0 | 0.95 | 0 GPU-h |
| S3 low-bit, wider at equal bytes | 2.5 | 0.05 | 25–30 GPU-h (+15–40) |
| S4 retrieval instead of memorised capacity | 1.0 | 0.04 | 1–3 GPU-h (+20–30) |
| S5 per-entity tape (T092) | 1.0 | 0.02 | 4–8 GPU-h |
| S6 riders: lexicon (T021) and memory (T024) | 0.4 | 0.05 | ~9 GPU-h |
| S7 from-scratch parity and recipe run | 0.3 | 0.3 | 250–350 A100-h-eq |
| S8 architecture search, narrowed | 0.8 | 0.03 | 40–45 GPU-h |
| S9 consolidated rebuild | 0.9 | 0.5 | 1,500–3,000 A100-h |
| S10 decode-time reallocation | 0.6 | 0.02 | ~6 GPU-h |
| S11 dormant rule and judge-machine options | 0 | 0.01 | 0 |

Compute ask: 2,000–3,500 A100-h-eq over about 12 months.

### C. Moonshot: cheap bits per parameter (3.5 / 4 / 4)

The judges found this roadmap's framing the clearest: ΔS = Kβ·ln r_eff, with Kβ ≈ 6.8 MB per e-fold. But it needs r_eff ≈ 2.8, which every in-repo measurement contradicts, and its 13.2 MB total includes 3.5 MB from a rule change that would re-score the leader too. If everything works: **13.2 MB. p(10 %) = 1.2 %.**

| step | MB | p | cost |
|---|---:|---:|---|
| S0 bank the bundle | 0.09 | 0.9 | 2 coder runs |
| C1 Hopper + cap raise | 0 | 0.6 | 0.4 GPU-h |
| K1 LUT kernel + B-stream bench | 0 | 0.4 | 4–6 core-h |
| S3 precision–size rungs | 0 | 0.06 | 25–35 GPU-h |
| S3b k10 rung + seeds | 0 | 0.4 | 40–60 GPU-h |
| S5 demand curve + full-scale ×3 widen | 0 | 0.4 | ~45–60 GPU-h |
| S6 low-bit carrier rebuild | 7.0 | 0.03 | 1,000–1,600 + 300–500 A100-h-eq |
| S7 routed depth (T005) | 0.6 | 0.25 | ~6 GPU-h gate |
| S8 AMX judge machine (T001) | 0.4 | 0.1 | $10–100 cloud |
| S9 retrieval rider | 0.5 | 0.04 | ~3 GPU-h gate |
| S10 memory rider (T024) | 0.2 | 0.03 | 3–5 GPU-h |
| T2 extended training on Hopper | 0.4 | 0.3 | 600–1,000 A100-h-eq |
| S12 rules contingency | 3.5 | 0.01 | 0 |

Compute ask: 2,000–3,100 A100-h-eq.

## 3. Top 8 bets: cheapest decisive test and kill line

Budget this month: 90.5 of about 100 GPU-h used, so 9.5 left. Until January, only the CPU gates and the Hopper profile can run.

| # | bet | first test (cost) | kill line | fits ~100 GPU-h/month? |
|---|---|---|---|---|
| 1 | **T100: Hopper speed ratio (I31), plus the cap question** | Profile the full b3 model on A100, then run the same 200 steps on H200 (0.3–0.4 GPU-h). | Stop if the ratio is < 1.5 and overhead is < 30 %. Move all training to Hopper if it is ≥ 2. | ✅ Needs a Hopper (TOTP) session opened by the user. Raising the cap on 371 from 100 to about 300/month is a decision, not new money (the group allocation is 2,000/month). |
| 2 | **T039/T008: LUT-kernel microbenchmark** (ternary and 2-bit vs the shipped int4 kernel) | Shapes 192×2770 and 2770×192 at 14 % sparsity, with and without an L3 co-tenant (2–4 core-h, sbatch). | Below 1.5× per weight the family closes. Below 1.8× it becomes a bytes-only question. Alive at ≥ 2.5×. | ✅ CPU only |
| 3 | **T036/T039/T106: paper certificate** | Tabulate the ΔS(m, β, b, pt) grid with decode hours, fit eps_b(b) from the existing full-scale QAT arms, re-run the frontier with copies = 1 (0 GPU-h). | Close dense capacity if no cell that fits the time budget clears +2 MB. | ✅ |
| 4 | **T041 step 0: retention table** (how much a rung prediction keeps at full scale after QAT) | Compare existing rung predictions with their full-scale results: wd0, slots 33, 44, 46 and 68 (0.5 core-h). | If median retention is < 0.25, cancel the architecture search and widen every rung kill line by about 1/retention. | ✅ |
| 5 | **T103 Stage 0: prefix-support bit mass** | Tag rows with non-verbatim prefix support in the slot 09/43 dumps and sum their bits (~3 core-h). | Kill all retrieval ideas if < 4 MB. | ✅ |
| 6 | **T092 pre-screen** | Measure the share of the in-sample advantage in the 32 tokens after a resolved link (0.5 core-h). | Kill if < 25 %. Run the oracle only at ≥ 40 %. | ✅ |
| 7 | **T076: deployment gate for all stream memory** | Exact causal kNN-LM over the full in-sample parent, net of SEMCACHE (~3 GPU-h). | Kill the whole basin (T024, T025, T026, T027, T092, T103) if the gain is < 0.03 bits/token. Alive only at ≥ 0.045. | ✅ |
| 8 | **T040: low-bit models trained from scratch at matched bytes** | Rungs k40 (2 seeds) and k20: int4+λ at N and 2N, ternary at ~2.3N, 2-bit at ~1.6N, plus one equal-N ternary arm (25–35 GPU-h; +40–60 for k10). | Kill if r_eff < 1.1 at k20 with no improvement from k40 to k20, or if harshness h ≥ 1.6–1.7 from scratch. r_eff of 1.2–1.6 is an award-scale result. Call it a 10 % result only at ≥ 2.0–2.5 and rising with N. | ✅ for the rungs (January budget). ❌ the build needs about 1,000–1,600 A100-h-eq for the model plus 300–500 for parity, about 2,000–3,100 with extended training. |

If T076 or T103 shows information beyond SEMCACHE, the next conditional test is T024's frozen-trunk probe (3–5 GPU-h). Kill it if it beats the fast-weight head by < 0.012 bits/token.

## 4. Where 9 MB would have to come from

- **What 9 MB means:** about 0.19 bits/token of transformer cross-entropy at 0.765 pass-through, i.e. 13.5 % of 1.41. At slot 40's 0.51 pass-through it is about 0.29 bits/token.

| source | size | what looks reachable |
|---|---:|---|
| Prose + links | 68.9 MB (80 % of the payload) | Would need a 13 % cut. Mostly word choice, and novel 12-grams carry 93 % of rows. |
| All other content classes | ~17 MB | About 1 MB at most |
| Weights (paid twice) | 6.94 MB of S | −3.5 MB only if bits/param halve at equal CE. Every route tried for that has died. |
| CPU stack (CMs, mixers, SSE) | −2.9 MB for ~20 h | Already within tens of KB of its bound |
| Programs, metadata, markup, repeats | 0.48 MB / ≤0.1 / 4 KB / ≤0.1 | Spent |

- **Capacity is the only lever above 3 MB.** 2× params costs +6.9 MB of weights to gain 2.3–5.4 MB, so today's size is already S-optimal. 9 MB needs 3–5× effective params at ≤ 1–1.5 stored bits/param with bf16-level quality.
- **Time is spent too.** About 1.4 h is spare under our 53.5 h rule, freed hours sell at about 15 KB/h (slot 105), and a 3× model would need about 30 h taken from the CPU stack.
- **Training longer is the weakest lever.** It gives about 0.2 MB per doubling, so 10 % would take about 45 doublings.
- **Outside results:** no system trained only on enwik8/9 comes within 10 % of the leader. NNCP is 19 % worse. The 0.64 bpb target is below Chinchilla-70B zero-shot. eternal-sunshine used about 1,364 GPU-h, about 100× our parameters and roughly 500–600× our decode compute for only 1.6 %.
- **Conclusion:** 10 % needs the effective cost per parameter to change. More of the same does not get there.

## 5. Ideas killed (red team verdicts)

Of 32 deep-triaged ideas, 25 were refuted and 7 survived the red team, but no survivor is worth ≥ 2 MB unconditionally. Steelmen were attempted on 8 refuted ideas, and all 8 conceded.

| idea | revised MB, p | why it died |
|---|---|---|
| T036 free-capacity oracle | 0.1, 0.02 | A positive demand curve cannot be paid for in bytes or hours. A negative one closes routes that are already closed. |
| T100 3–5× trainer rebuild | 0.15, 0.15 | The kernels are already fused (fla KDA, AttnRes, flex). Only the Hopper half survives. |
| T008 ternary at equal bytes | −2.5, 0.08 | Predicted ternary penalty vs int4 is about 0.15 bits/token, and about 79 % of the "parameters" would be zeros. |
| T039 joint S law | 0.8, 0.04 | Bits elasticity (0.17–0.45) is at or above β. Kept only as a closure certificate. |
| T106 re-solve size at half price | 0.2, 0.01 | Depends on a cheaper weight byte, which does not exist. Growth β is about 0.07. |
| T013 count weights once | 3.5, 0.01 | The FAQ rationale forbids it, and it would re-score the leader too. Standing option only; do not petition. |
| T014 seed developed on prefix | −1.5, 0.03 | The gradient carries about 0.004 bits per LSB choice (slot 31). Slot 12 recovered only 34–52 %. |
| T082 int3 + online recovery | −0.5, 0.03 | Recovery is bounded at 0.001–0.007 bits/token (slots 07, 12, 90). |
| T086 variational posterior weights | 0, 0.02 | Relative-entropy coding overhead (0.6–0.7 b/w) is larger than the 0.254 b/w gain. |
| T058 eigenbasis coding | 0.03, 0.025 | Covariance-guided GPTQ already went the wrong way (slot 35, +0.072). |
| T018 closed-form MLP weights | −1.5, 0.04 | Would need the refit MLP to keep 61–78 % of a trained one's value. |
| T001 AMX judge machine | 0.05, 0.04 | No buyer for the freed hours. A loop is worth only 0.09–0.22 of a unique copy (slot 25). |
| T005 routed depth | −0.15, 0.02 | 11 freed hours at about 15 KB/h, against a routing loss of 0.15–0.65 MB. |
| T006 recursive depth | 0, 0.02 | Real-scale loop gave ΔCE −0.000041; looped-from-scratch lost to its control. |
| T002 lockstep multi-stream | 0, 0.03 | Repeats slot 19: split cost about equals the time gained. |
| T003 / T004 hierarchical models | −0.9 / −1, ≤0.05 | They free time, but bytes are the binding constraint. Slot 34's hierarchy penalty grows with size. |
| T026 / T027 / T025 retrieval | 0.1 / −1.2 / −0.12 | A trained reader nets about 5 % beyond post-hoc kNN (slot 14). The whole pool is about SEMCACHE's 0.8 MB. |
| T107 co-model oracle | 0.7, 0.02 | It measures a lower bound, so it cannot close the basin. |
| T047 predicted-sparse MLP | 0.01, 0.08 | Already tested in slot 29: low-rank recall was only 71–86 %. |
| T010 seeded sparse support | −0.2, 0.02 | Slot 60: random structured width behaves like about 0.76× the parameters. |
| T021 online lexicon | 0.2, 0.03 | Slot 81's trained memory reached only 0.63× the value of width. |
| T092 entity tape | 0.05, 0.02 | Needs about 2.8 bits of payload per tape bit. Dense weights manage about 2–2.8. |
| T043 transplant | 0.1, 0.12 | A function-preserving widen keeps only 10–45 % of the from-scratch gain. |
| T037 recoverability audit | 0, 0.02 | Its result cannot change the decision. |

Survived the red team but still small: T040 (1.0, 0.05), T076 (0.3, 0.04), T103 (0.3, 0.05), T041 (0.2, 0.03), T024 (0.05, 0.03), T025, T008.

## 6. Blind spots and honest odds

**Blind spots the judges raised:**
- **The kill priors are correlated.** Most refutations rest on slots 28, 51 and 89. The portfolio is really one question: is the low-bit "harshness" (h ≈ 1.9) caused by warm starts and short training? If it is, about 8 ideas revive together. If not, they all stay dead. Answer that before spending on riders.
- **The rungs cannot resolve r_eff.** Extrapolation error is about ±0.25 in ln r, and the rungs have never been calibrated on precision. Gate on quantities a rung can measure: h and its slope with N, the zero fraction, and kernel speed.
- **Award lines vs 10 % lines.** Most "alive" thresholds in the roadmaps are award-scale. Every gate should carry both.
- **Pass-through is unresolved** (0.765 vs 0.51). One L1 prefix run on an existing capacity pair (about 12 core-h) would price it for every bet.
- **Growth β** has been measured only up to ×1.34, by fine-tuning (about 0.07).
- **From-scratch parity has never been tested.** A 0.01 bits/token recipe gap (about 0.5 MB) would erase most riders.
- **Timing risk on the current candidate:** 52.1 h projected, 95 % interval up to 54.3 h, measured on Zen 2 only. Bank it with a run on a judge-class machine.
- **The target moves.** cmix-neif-3.1 sits upstream unexamined, and the leader has improved about 1.3–1.4 % per entry.
- **Rules wording on cores.** The official text lists multi-core T values, while the Judging Assistant enforces 1 core. A clarifying question would cost nothing.
- **Under-explored areas:** preprocessing of the payload by content class, and encoder-side side information. The judge machine's disk is untested for the retrieval designs.
- **Engineering is unbudgeted.** Each engine change needs a ~55 h round-trip run. A fourth idea swarm would be the wrong next step; a stopping rule is the right one.

**Honest odds:**
- **10 %: about 0.3 % (0.1–1 %).** It needs all of the following at once: h ≤ 1.2 with r_eff ≥ 3 at full scale; growth β ≥ 0.15 that survives QAT; pass-through ≥ 0.7; a kernel ≥ 2.5× per weight; parity within 0.005 bits/token of parent2; and 2,000–3,500 A100-h-eq. If T040 shows h < 1.3 and falling across three rungs, the odds rise to about 3–5 %; only then does the large request make sense.
- **1 % award:** about 30–40 % within a year if the cap rises, or S ≈ 92.3–92.8 M within about 6 months.
- **Day-90 rule:** if neither T040 (r_eff ≥ 1.6 and rising) nor T076 (≥ 0.045 bits/token net) is alive by day 60–90, publish the closure on the README. Then ask only for about 500–1,000 A100-h for an award-scale rebuild with more training epochs.

## 7. Method

- **Grounding briefs:** bit anatomy of S, decode-time compute envelope, scaling evidence, rules envelope, and 30 assumptions ranked by how much rests on them.
- **Generation:** 29 islands (relax-bytes, relax-time, data-costmap, break-1…7 and others) × 3 generations produced **348 raw ideas**.
- **Tried-check:** **29 dropped** as already tried. The rest were **merged into 109**, and **all 109 were screened**.
- **Deep triage on 32 ideas:** a skeptical estimate (MB, p, decode fit, cost), a mechanism check against the repo's notes and slots, a red team, a steelman for those refuted, and a revised estimate. Result: 25 refuted, 7 survived, 8 of 8 steelmen conceded.
- **Synthesis:** 3 roadmaps, then 3 independent judges who ranked them, picked the top bets, and wrote the blind spots and odds.
- **Compute used:** nothing was run on GPU. Inputs were existing notes, slots and logs, plus small reads on the login node.