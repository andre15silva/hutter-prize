# Idea swarm, Dec 2026: triage and GPU short list

72 raw ideas were merged into 36, then estimated, red-teamed and ranked by three judges (EV per GPU-h, path to the award, skeptic). This note is the lead's synthesis. KB means bytes of S, and positive means saved. Container bytes count twice. 0.001 bits/token at the transformer is about 44.7 KB of S at the b80w pass-through of 0.734.

## 1. Bottom line

- **None of these ideas reaches the award on its own, and neither does the whole list.** Expected gain of the short list plus the CPU banking is about 60 KB. If every item hits its central estimate it is about 150 KB, and at every item's high end about 300 KB. The award needs 506 KB more. Realistic S after this round is about 92.90 M (expected), or about 92.81 M if everything works.
- **The only lever with a 0.2 MB central is still a training doubling** (README item 9; slot 68 range 0.05-0.47 MB). Two near-free tests decide its price: I31 (H200 throughput, 0.2 A100-h) and I36 (weight nowcast, 0.2 A100-h). Even a central doubling plus this whole list (about 350 KB) falls short. The award needs a doubling near its high end, or something not on this list.
- **Now (about 24 GPU-h):** run the H200 check, the CPU bank (I34), the KDA gate gauge fix (I08: CPU screen, then a gate-only QAT finish) and frz2 plus fp32 on b80w (I30). That is about 17 GPU-h and leaves about 7 in reserve.
- **January (about 70 GPU-h):** two full-scale QAT-recipe arms (I15), then **one** combined full verification run that banks every winner together (about 15 GPU-h). Put the remainder into the item-9 scaling law, sized by what I31 and I36 show.
- **Timing correction:** the judges' advice to "do a fresh PGO profile first" is out of date. Slot 88 already ran it: cycles 0.984, interval 0.944-1.026, no resolved speed-up. The only untried time source is I27, speculative batching. Its real value is insurance for the existing -428 KB: the 95 % top is 54.29 h against the 54.52 h limit.

## 2. Short list to test on GPU (in order)

### 1. I31: trainer throughput / H200 (enabler, not a byte idea)
- **Mechanism:** The training doubling was closed on price (about 500 A100-h) with today's trainer, which runs at about 1-7 % MFU. KDA is 40 % of a step, and its 20-wide heads are padded to 64. H200 costs the same per GPU-hour and has about 3x the bandwidth. A 2-3x speedup makes every later screen and QAT arm cheaper and brings a doubling within reach.
- **Gain:** 0 KB directly. A doubling is worth 0.05-0.47 MB. The chance that H200 gives at least 1.8x is about 0.4, and the chance a doubling banks before spring is about 0.15.
- **First test:** run the identical 200-step parent2 bf16 recipe on H200, plus one torch.profiler trace on A100.
- **Kill lines:**
  - H200 below 1.8x: keep screens on A100 (move them anyway if it is at least 1.3x).
  - A100 trace shows GPU idle below 10 % and KDA below 45 %: stop the software-speedup route.
- **Cost:** 0.2 A100-h. **Budget:** now. Run it first, because the answer reprices everything after it. **The user must open a Hopper session** (see the memory note on the Hopper login).

### 2. I08: KDA gate bottleneck, exact GL(64) gauge fix (rank cut as upside)
- **Mechanism:** The 24 forget/output gates are 192→64→192 `LowRankCastedLinear` with nothing between up and down. A judge checked this in upstream `model.py`. That gives an exact GL(64) symmetry, which slot 35's census missed (it counted only softmax V/O and the residual). Gauge fixing removes 16.7 % of gate weights at zero function change, a ceiling of about 71 KB of S.
- **Requantisation risk:** re-rounding a co-adapted int4 net is never free (slot 35: GPTQ +0.07 bits/token), so a gate-only QAT finish is required. Prefer the orthonormal (LQ) gauge to the pivoted identity, which keeps int4 row ranges sane.
- **Rank-32 upside:** about 80 KB net if gates are cheap. That is unlikely, because rank 64 = head_dim is Kimi-standard.
- **Gain:** gauge 20-45 KB, p about 0.35-0.45. Rank-32 upside p about 0.15.
- **First test, CPU (about 1 core-h):**
  - input-whitened SVD energy;
  - exact NP2 bytes for the pivoted and the LQ gauge;
  - float rank-32/16 damage on the CPU fla evaluator.
  - Check whether the int8 bottleneck quantiser has a static scale. If it does, the finish is mandatory and must re-fit it.
- **CPU kill:** gauge-fixed NP2 saving below 15 KB per copy (30 KB of S) before any re-rounding loss.
- **Then GPU:** gate-only QAT finish from the slot-80 latent. Include rank 32 only if its float damage is below 3x break-even (break-even 0.0046 bits/token). Score by strict CE plus real NP2 bytes.
- **GPU kill:** net ΔS = 2·ΔC + 44.7 KB per 0.001 ΔCE above -15 KB.
- **Cost:** about 7 A100-h. **Budget:** now.

### 3. I30, reformulated: frz2 then fp32 on b80w
- **Mechanism:** Slot 40 measured frz2 at -0.00046 over frz1 at full scale and lists "the fp32 stage on frz2" as untested (checked in `docs/notes/40-fp32-finish.md` l.100). Run one more frozen epoch, then the fp32 epoch. It is function-preserving and full scale, with no proxy, and a pass is the bankable container. The original recency-audit framing is dropped.
- **Gain:** 5-15 KB, p about 0.45. Overlap with the fp32 stage eats part of it, and each frozen epoch adds about 2-4.5 KB of container.
- **First test:** frz2 (about 1.3 A100-h), then fp32 (about 5.1), compared with b80w_fin.
- **Kill:** ΔCE above -0.0004, or net ΔS above -5 KB after container growth.
- **Cost:** 6.4 A100-h. **Budget:** now.
- **Note:** I08 and I30 each start from b80w and do not compose automatically. If both pass, the January bank needs one more combined finish: gauge finish, then frz2, then fp32 (about 7 A100-h).

### 4. I15: QAT update rule at the wd-0 operating point, full-scale resume
- **Mechanism:** Recipe changes are the only lever that paid big at full scale (wd 0: -146 KB). The 5-epoch and ladder screens mis-transferred in both directions (slots 44, 46, 73, 80), so resume b80w's e20 state instead. Run 2 epochs per arm plus the freeze epoch:
  - Muon control;
  - Adam on latents (per-element steps against the measured 5.4 %/epoch code oscillation).
  - Apply the fp32 epoch to the winner only.
- **Headroom is thin:** recipe spread is at most 0.004 on the frontier (slot 89), the endpoint is path-independent (slot 91), and the finish already takes most of the oscillation (-0.0022).
- **Gain:** 10-45 KB (135 if a wd-0-sized surprise), p about 0.2.
- **Free CPU checks first:**
  - frontier slope on b80w e15-e20;
  - whether beyond-clamp latents' gradients point inward. Kill the unstick arm if fewer than 30 % do.
- **Kill:** the arm must beat the Muon control by at least 0.0008 bits/token at matched NP2 bytes (2x the 0.00043 run-to-run noise) and give ΔS ≤ -20 KB. Replicate before banking (winner's curse).
- **Cost:** about 8 A100-h for 2 arms. **Budget:** January.

### Budget totals

| Window | Item | A100-h |
|---|---|---|
| Now | I31 H200 check plus profiler | 0.2 |
| Now | I36 nowcast bf16 check (wild bet, §4) | 0.2 |
| Now | CPU screens of §3 (about 40 core-h at 1/16) | about 2.5 |
| Now | I30 frz2 + fp32 | 6.4 |
| Now | I08 gate finish (only if the CPU step passes) | about 7 |
| Now | **Total** | **about 16-17 of 24** (about 7 reserve for a replication or I15's control) |
| Jan | I15, two arms | about 8 (less on H200) |
| Jan | Combined finish if I08 and I30 both pass | about 7 |
| Jan | **One** full verification run banking I34 + I11/refit + I08 + I30 (+ I15 winner) | about 15 |
| Jan | I12 5-epoch arm (only if its CPU step survives) | 6 |
| Jan | **Subtotal** | **about 36 of 70**. Remaining about 34 go to item-9 scaling-law runs, sized by I31 and I36 |

## 3. Zero-GPU / CPU-only items (cheap banking)

All of these run as sbatch CPU jobs, never on the login node.

- **I34, the measured-crumbs bank (all three judges ranked it #1).** About 45 KB central, p about 0.7 for the exact items. Run one CPU job of about 1 core-h:
  - (a) recode b80w_fin with Lanning's 8bcddd4 rANS: -14.6 KB per copy measured on 2.0, about 23 KB of S net of the decoder;
  - (b) zero-coverage code stripping, separately for comp9 -e and the decoder: 3-10 KB;
  - (c) slot 74's census-income model re-priced against what `censblock_zahl` actually spends, not uniform: about 16-23 KB.
  - Fold the codes-fixed scale refit (about 7-11 KB, measured) and PRL/IND (3-6 KB) into the next verification run.
  - Drop dictionary growth from the bundle: it needs a package rebuild plus QAT.
- **I11, side-tensor post-hoc diet.** Fisher screen with slot 89's scalegrad machinery, then engine-score on two fixtures (A19, B150), only for families predicted below 0.5x break-even. The KDA conv weights are the one family with room: 5-15 KB. It competes with I34(c) for the same scale bits, so bank one per family.
- **I26, ITQ / mean-centred SimHash.** Recall@32 screen on the existing 43-semdump, 2 core-h or less. The ±1 hyperplanes were never changed (slot 43).
  - Kill if bits are already balanced (|p-0.5| < 0.05) or the recall gain is below +8 points.
  - Mean-centring is a nearly free arm. Central about 8-12 KB.
- **I27, speculative batching, compressor-only step.** Use the true bytes as drafts, check the output is byte-identical, and read in-situ rdtsc timing: 6-10 core-h. If it projects to at least 1.2 h freed, build the decoder side. That is about 12 KB as a buyer, but it is mainly what makes -428 KB safe to submit.
- **I12, step 1 only.** Feature-predicted pass-through π on the existing L1 dumps, priced against the reallocatable int4 gap (about 0.069 bits/token), not full-model β. Never run the lr-1e-7 weighted finish: slot 40 shows it moves 0.36 % of codes.
- **I35, structured-prediction expert, final-mixer/APM only.** Held-out screen on slot 09's dump at byte level, with confidence going to 0 after the first mismatched digit, plus a 75-150 MB slice check. Kill line 30 KB. Lead p is 0.15, because hindsight CPU experts have transferred about 0 (slots 54, 85, 17).
- **I23, FW head on the coder's error.** Log-only cosine of g_own against g_coder, about 5 core-h. Kill if the cosine is above 0.9 on most rows. 2-10 KB.
- **One-read kills** (close by reading, then file): I19 (share of card text already fed), I21 (ORD_V3 residual histogram), I29 (bench_block n=1 with weights cache-resident, if anyone insists).

## 4. Wild bets worth keeping alive

- **I36, weight nowcasting of a constant-LR trunk.** Extrapolate the k40 trunk branch points E16/E32/E64 to E128 per weight in log-E, then do one bf16 strict eval against the real E128. Cost 0.2 A100-h, now.
  - **Promote** if the nowcast closes at least 40 % of the E64→E128 gap. A doubling then costs about 150 A100-h instead of 500, and with I31 it might fit February-March.
- **I17, hindsight donor pointers into the z3 slot.** Targets the largest named pool of novel-text bits: far-back rare words, about 3.3 MB of S. The objections are heavy: 63 % of rows lie beyond the window, the pointer costs 55-110 KB, and only the transformer sees the donor.
  - **Promote** if Stage A (CPU, a few core-h) shows at least 12 bits/page with a 0.3 reduction factor, the full rank cost and words in the first 2,048 rows only.
  - It competes with I20 for the spare hours.
- **I07, seeded weight-code priors.** Information ceiling about 0.74 MB, but CE cost is near break-even and it loses NP2's bits-back credit (about 40 KB).
  - **Promote** if a zero-GPU curvature-weighted RDO (slot 35 soft35/K-FAC) puts the seeded line at least 3 % below the plain line. That model is an optimistic upper bound.
- **I01, top-down feedback (top state of t-1 to the bottom of t).** It is the only effective-depth idea that adds information rather than FLOPs. Zero-gated insertions have never opened at scale (slots 25, 56), and it costs about 0.75 h.
  - **Promote** only if I27 frees time, and an e1 insertion screen with g started small but non-zero (about 1.2 A100-h) shows |g|/RMS ≥ 0.15 and ΔCE ≤ -0.0003.

## 5. Full table (36 triaged ideas, sorted by estimator EV)

Central, p and EV are the estimator's numbers. Lead adjustments are given in the reason column. GPU-h for CPU tests is core-h/16.

| ID | Title | Wild | Central KB | p | EV KB | 1st test A100-h | Red team | Reason |
|---|---|---|---|---|---|---|---|---|
| I34 | Bank: rANS recode, census incomes, scale refit, PRL/IND, dead code | incr | 55 | 0.6 | 33 | 0.1 (CPU) | survives | Exact byte items that stack on b80w_fin; lead 45 KB, p 0.7 |
| I08 | KDA gate GL(64) gauge fix / rank 16-32 | bold | 40 | 0.3 | 12 | 0 CPU, then ~7 | survives | Symmetry verified, missed by slot 35; gauge ~25 KB p ~0.4; rank p ~0.15 |
| I20 | Trained reminders + just-in-time link rows | incr | 35 | 0.25 | 9 | 1.6 | weakened | Needs rebuild + ~30 GPU-h re-QAT, 1.1 of 1.4 h spare; rider only |
| I31 | Trainer throughput / H200 | bold | 40 | 0.18 | 7 | 0.2 | weakened | Enabler for the only 0.2 MB lever; EV understates it |
| I35 | Structured-prediction CPU expert | incr | 28 | 0.25 | 7 | 0.05 | weakened | Hindsight CPU experts transfer ~0; lead p 0.15, 10-15 KB |
| I15 | QAT recipe/update rule at wd 0 | bold | 30 | 0.2 | 6 | 0.3 CPU; ~4/arm | weakened | Only lever that paid at scale; full-scale resume avoids ladder mistransfer |
| I27 | Bit-exact speculative batching | incr | 12 | 0.45 | 5 | ~0.5 (CPU) | weakened | Timing insurance for -428 KB; fresh PGO already null |
| I10 | Seeded input tables | incr | 35 | 0.15 | 5 | 2 | weakened | Only the prior-projection tie to the token embedding is credible (~35 KB); QAT rider |
| I11 | Side-tensor diet | incr | 15 | 0.35 | 5 | 0.3 (CPU) | weakened | Post-hoc, engine-scored; KDA conv only family with room; same bits as I34(c) |
| I12 | Coder-priced (π-weighted) objective | bold | 25 | 0.15 | 4 | 0.15 (CPU) | weakened | π spread real, movable capacity not; CPU step only |
| I17 | Hindsight donor pointers | wild | 25 | 0.15 | 4 | 0.35 | weakened | Big pool, but donor out of window for 63 % of rows; pointer cost |
| I26 | SEMCACHE ITQ / whitened hashing | bold | 12 | 0.3 | 4 | 0.15 (CPU) | weakened | Hyperplanes untried; gating and third key dead |
| I01 | Top-down feedback | wild | 40 | 0.06 | 2 | 2 | weakened | Zero-gated insertions never open (slots 25, 56); +0.75 h |
| I32 | Targeted ±15 retest at 20 ep | incr | 12 | 0.18 | 2 | 2.5 | weakened | Projection at break-even; slot 90 caps continuation from frozen codes |
| I16 | BITLSTM refit + off-zone ensemble | incr | 7 | 0.25 | 2 | 0.5 (CPU) | weakened | Little staleness evidence (pass-through 0.734) |
| I02 | Lagged deep memory (old K/V from final states) | wild | 30 | 0.05 | 2 | 0.3 | weakened | Overlaps L12 cache; vmr null; 55-100 GPU-h to bank |
| I18 | Entity summary-vector memory | wild | 15 | 0.1 | 2 | ~0.3 (CPU) | weakened | Subset of slot 76's full-text version (≤0.15 MB) |
| I25 | Confusion memory on tf top-1/top-2 | incr | 6 | 0.25 | 2 | 0.06-0.8 | weakened | SEMCACHE and TreffCorrect already cover it |
| I36 | Weight nowcasting / loss-proportional sampling | wild | 30 | 0.04 | 1 | 0.2 | weakened | No full-scale trunk; bank ~150 GPU-h; cheap bf16 check |
| I07 | Seeded weight-code priors | wild | 15 | 0.07 | 1 | 0 (CPU RDO) | weakened | Random-position sparsity vs a width-optimal model; loses bits-back |
| I06 | Surprise-gated KDA writes | bold | 10 | 0.1 | 1 | 0.2 (CPU probe) | survives | Information genuinely new, but zero-init gates stay shut (slot 56) |
| I22 | Cross-document KDA carry | wild | 10 | 0.1 | 1 | <0.1 (CPU) | weakened | Slot 10: shuffled control = stream; channels taken |
| I23 | FW head trained on coder error | bold | 5 | 0.2 | 1 | 0.3 (CPU) | survives | E2EGrad exists; capped by mixer bound (slot 45 M2) |
| I13 | Differentiable fusion-surrogate loss | wild | 10 | 0.07 | 1 | 0 | weakened | Slot 47 precedent lost; surrogate sees ~1 % of stream |
| I14 | Co-train with SEMCACHE retrieval | wild | 10 | 0.07 | 1 | 0 (CPU first) | weakened | Learned keys +1.7-3.2 % (slot 74); (b) has no RAM |
| I30 | Recency audit → frz2+fp32 on b80w | bold | 8 | 0.08 | 1 | 6.4 | weakened | Estimate priced the audit; reformulated test is bankable: lead 5-15 KB, p 0.45 |
| I33 | Sepfold retest | wild | 10 | 0.05 | 1 | 0 | refuted | No buyer above 40 KB/h (slot 42); ~60 GPU-h |
| I21 | comp9 side data (order, hints) | bold | 3 | 0.15 | 0 | <0.05 (CPU) | refuted | ORD_V3 already conditions on enwik9; chain +0.17 % (slot 09) |
| I03 | Multi-scale heads / content clocks | bold | 10 | 0.04 | 0 | 0 | refuted | Slots 20/61 cap (b) below its kill line; slot 63 vs (a) |
| I04 | MLP width → extra KDA heads | incr | 10 | 0.04 | 0 | 0 | refuted | Slot 38 × slot 64 arithmetic gives ~0.97x |
| I05 | Per-class AttnRes queries / prior gates | incr | 3 | 0.08 | 0 | 0 (CPU) | weakened | (b) already input-dependent in model.py; (a) at noise |
| I29 | Bitsliced LUT int4 matvec | bold | 5 | 0.04 | 0 | 0 | refuted | 16 % odd levels (slot 89); nibble packing neutral (beehive) |
| I24 | Page-addressed FW-head banks | wild | 2 | 0.08 | 0 | 0.2 (CPU) | weakened | Head is slow global drift (slot 47) |
| I28 | Machine-adaptive run-time budget | wild | 3 | 0.05 | 0 | 0 | refuted | Fails own kill line at 9-12 KB/h; S not reproducible |
| I09 | Seeded MLP-up keys | bold | 5 | 0.03 | 0 | 0 | refuted | Not a memorisation regime (slot 67); r = 0.89 (slot 10) |
| I19 | Training-only entity cards | wild | 0 | 0.04 | 0 | 0 | refuted | Cards are already fed rows; swap costs ~30 KB |

## 6. Dropped as already tried

72 ideas were merged to 36. The dedup log has 10 entries: 8 are merges (the content survives in I05, I08, I11, I14, I15, I16, I26 and I34) and 2 are real drops. Eight more were refuted at triage by existing slots. **10 dropped in total:**

- idx 71, fresh PGO rebuild (time part): slot 88. Cycles 0.984, interval 0.944-1.026, unresolved. Slot 15: the package PGO recipe failed (E256).
- idx 10, int8 BITLSTM sub-arm: slot 11 final-stage. Already at 3-4 mantissa bits, saving ≤10-15 KB.
- I33 sepfold: slots 22, 42 (no buyer).
- I21 comp9 order/hints: ORD_V3 `order_codec.h`, slots 09, 30.
- I03 multi-scale heads: slots 20, 61, 63.
- I04 MLP→KDA heads: slots 38, 64, 69.
- I29 LUT kernel: slot 89 level histogram, beehive BH 3.4, slot 08.
- I28 adaptive budget: slot 42 (9-12 KB/h, 21 % same-node timing spread).
- I09 seeded MLP keys: slots 10 (arm E), 67, 94 #2.
- I19 entity cards: landscape fed rows (55.97 M), slots 26, 37, 68.