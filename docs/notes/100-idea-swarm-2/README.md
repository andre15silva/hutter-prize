# Idea swarm 2: 20 islands × 4 fresh-context generations + 12 revivers (Dec 23, 2026)

**How the ideas were produced.** There were 448 raw ideas: 400 from the islands and 48 from the revivers. 14 were dropped as already tried. The rest were merged into 273 and all 273 were quick-screened. 54 of those went to deep triage with a red team. The top 18 were then checked through two skeptic lenses (limits, transfer), and 4 judges ranked the result: EV per GPU-h, path to the award, skeptic, and novelty.

**Conventions.**
- KB means bytes of S, and positive means saved.
- Weights count twice.
- 0.001 bits/token is about 61 KB of code length, which is about 44.7 KB of S at b80w's 0.734 pass-through.

**Gap arithmetic.** Best verified S is 92,961,110, so the award (S ≤ 92,455,066) needs **506 KB**. The banked rANS recode (−27.6 KB) and slot 99 (frz2 + fp32, about −17 KB, passes narrowly) leave about **460 KB**.

## 1. Bottom line

- **Nothing on this list reaches the award, alone or together.**
  - The cheap, stackable items are worth about 100 KB if every one hits its central estimate.
  - Weighted by probability they are worth about 30–40 KB.
  - The January QAT-recipe gates add perhaps 10–15 KB of expected value.
  - All four judges agree on this.
- **The only lever at the scale of the gap is still more training (J217).** It is blocked by our budget, not by the rules.
  - Account 371 is the PI's 2,000 GPU-h/month group allocation, shared with other projects. The ~100 GPU-h/month cap was the owner's choice (memory note, Dec 4). Changing it, or applying to NAISS/EuroHPC, is the owner's call.
  - Even if the compute arrives, the panel puts the value at about 140 KB for the first doubling and about 290 KB for three (about 1.5–3k A100-h).
  - Three doublings plus every crumb come to about 390 KB, still short. The award needs the first doubling at slot 68's high end, or a family nobody has found.
- **The most valuable cheap action protects the margin we already have (J092).**
  - The candidate's 95 % run-time top is 54.29 h against the 54.52 h limit.
  - It ran with about 9.5 M blocking disk waits on fast local NVMe. At judge persistent-disk latency (0.3–1 ms) that could add 0.8–2.7 h, and nobody has measured how much of that the leader pays too.
  - Asking what disk the Judging Assistant uses costs nothing. A 0.4 GPU-h-eq replay measures the rest.
- **Now (~20 GPU-h before Jan 3):** about 9 GPU-h covers every first test below, CPU crumbs included, and leaves about 11 GPU-h in reserve.
- **January (~70 GPU-h):** one combined full verification run (rANS + slot 99 + CPU winners, about 15 GPU-h eq), plus at most one QAT programme for the gates that pass. A k20 training-law rung is added only if the owner moves on compute.
- **The context resets kept the idea yield flat across generations** (22–24 of each 100 reached deep triage). Generation 4 found three of the novel small items. No new large basin appeared (section 5).

## 2. Short list to test (in order)

### 1. J092 (+ J138 as the fix): judge-disk timing risk on the banked −456 KB
- **Mechanism.** The red team showed the premise was wrong: both slot 80 full runs already ran in a 15.9 GB cgroup that counts page cache. It also found a real risk the premise missed.
  - Those runs read about 100 GB from local NVMe, with 9.3–9.7 M blocking waits.
  - The judge (GCP, Docker working directory, probably persistent disk) may pay 0.3–1 ms per miss, which is 0.8–2.7 h.
  - The hard slack at the 95 % top is 0.23 h.
  - Only the misses beyond the leader's own are new. The leader's 49.3 h already includes its misses. That delta has never been measured.
- **Gain.** 0 KB directly. It protects about 456 KB. P(real overrun) is about 5–10 % (EV judge), so the expected protected value is about 20–45 KB.
- **First test.**
  - *Option B, 0 compute:* the owner asks Wölk, or checks the JA logs, for the disk class of the working directory. If it is local SSD/NVMe, close the risk.
  - *Option A, about 6 core-h ≈ 0.4 GPU-h eq:* a PPMd-only replay over 0–40 % of the PPMd byte stream at `--mem=15900M`.
    - Two pools: the leader's 2 GiB pool, and the candidate's 1 GiB pool plus L12 RSS ballast.
    - True misses counted with `mincore()` before each `pread`.
    - Arms that sleep 0.5 ms and 1 ms per miss.
- **Kill (risk closed).** Extra misses versus the leader × 1 ms ≤ 0.3 h, projected to the full stream.
- **If the projection is ≥ 1 h.**
  - Resize the PPMd heap/pool before any submission.
  - Promote J138: gate the FW head on confident rows, which frees 0.6–1.0 h.
  - J138's first test is a gate arm to 10 % on the slot 80 tree, about 6 core-h. Kill it if the scoped FW-cycle share falls by less than 25 %, if instructions fall by less than 0.9 % (not 1.5 %: the head is memory-bound), or if bytes grow by more than +8 KB.
- **Budget.** Fits now. J138 can ride the pending rANS verification run.

### 2. J008 or J006: calendar day↔year twins (substitutes, at most one banks)
- **Mechanism.** Day pages and year pages list the same dated facts with the key swapped. KalKey codes every year page before any day page.
  - **J008** deletes exact-render second copies and re-renders them in the decoder. It saves the full coder cost of each line, with no pass-through factor, but it is a stream transform. The deleted lines must be re-injected into every CM/match/PPMd/SEMCACHE history, and the memorised continuations of kept lines take about 10–20 KB of damage.
  - **J006** is an additive final-stage CPU expert. Its downside is about 0, its ceiling is lower, and it must feed the 24-input final stage, not layer 0.
- **Gain.** About 20–30 KB, once, at p ≈ 0.3. Zero time, zero weights, stacks with everything.
- **First test.** One sbatch job of about 2 core-h ≈ 0.13 GPU-h, with three parts:
  - slot 76's `list_items.py` with `order_leader.txt`, extended to emit exact-render day↔year and b./d. pairs;
  - J006's analytic bound: 6.7 bits for the name plus the empirical entropy of the year delta, × rank-0 hit rate × 0.6, plus the stream bytes per KalKey group;
  - a cold-slice L1_DUMP over the 10.1 MB calendar block.
- **Kill.** J008 if the dumped cost of the deletable lines minus 11 KB is under 25 KB. J006 if its bound is under 30 KB. Pick one by exact-render share and how hard re-injection looks.
- **Budget.** Now. It banks on the combined verification run.

### 3. J062: layer-0 mixer row cap (10,000 rows, then everything pools)
- **Mechanism.**
  - `mixer.cpp:55-72` gives new contexts their own row only until 10,000 rows exist. After that every new context shares `context_base_`, and rows are never freed. Two judges confirmed this in the code.
  - Nothing in slots 36, 49 or 17 bounds de-pooling.
  - Arm A flushes at the first article byte and clones rows from the trained pooled row, with the cap unchanged and RAM-neutral.
- **What weakens it.** The 72–91 % pooled-share premise is broken. `MetaOff()` is constexpr false, so skipped bits never touch the map, and the real share on non-skipped article bits is unknown.
- **Gain.** About 10–25 KB net of +0.2–0.5 h of row fetches, at p ≈ 0.15–0.24.
- **First test.** Counters (rows per zone; own-row vs pooled hits, counted only where Prime/Mix runs) and arm A, in the same build. Run control and A in one job to about 25 MB. About 10 core-h ≈ 0.6 GPU-h. The pass-through is 1.0 because L1 measures coded bytes directly.
- **Kill.** Pooled share of non-skipped article bits under 10 % in every mixer, or A not ≥ 0.02 % better on 18.9–25 MB. The BITLSTM refit waits until after a 10 % pass.
- **Budget.** Now.

### 4. J126: surprise-aware floor stage for the skip path
- **Mechanism.** 61 % of coded bits skip the mixers. They carry about 0.55 MB of cost, mostly about 230k surprise events, and the skip path has never been bounded (slot 45 covered live bits only). The proposal adds 2–3 causal context bits that should concentrate those errors:
  - tf/PPMd/match agreement count;
  - previous-byte cost;
  - bits since the last >4-bit bit;
  - word start.
- **Gain.** 8–12 KB at p ≈ 0.3. Zero bytes, zero time, stacks fully.
- **First test.** A 1-core sbatch job (about 1 core-h) on the 50–75 MB dump.
  - Skip bits only.
  - Cross-fit on alternate 1 MB blocks.
  - Score against the dumped **final** logit, so the Treff/SEMCACHE end stages, which already use part of this signal, are included.
- **Kill.** The best 2-feature arm saves under 3 % of skip-path cost (about 15 KB).
- **If it passes.** Run an exact prequential C replay with coarsened z bins to expose the dilution regret, then check it on the second slice.
- **Budget.** Now.

### 5. J018: price the hour buyer on today's two-cache stack (enabler)
- **Mechanism.** About ten ideas sell or buy hours: J016, J019, J091, J015, J017, J134, J013, plus the byte value of J138. They were priced with 20–26 KB/h buyers measured before the layer-12 cache. On the real candidate, #1a widening measured only 9–12 KB/h, because it runs in both caches (slot 42, b5wh vs b5h).
- **Gain.** 0 KB directly. It closes or opens the whole hours family in one step. If adaptive-depth tau 7→8 pays, skip-path bits are still being lost, which links to J126.
- **First test.** One L1 job to about 6 % on the slot 80 candidate, about 6 core-h ≈ 0.4 GPU-h. Three arms: control, #1a on the old cache only, and tau 7→8.
- **Kill.** If no buyer reaches ≥ 25 KB/h for ≥ 1 h, mark the S value of J016/J019/J091/J015/J017 as 0 and keep them only as timing insurance.
- **Budget.** Now.

### 6. January QAT-programme gates: J027 + J029 + J038 (+ J077 free check)
- **Mechanism.** These four ideas, together with the I15 QAT update-rule arms already scheduled for January, all move the same QAT endpoint. Slot 91 found that endpoint path-independent at matched bytes, so their gains overlap. Count about 0.6–0.7× of their sum, and run them as one programme.
  - **J027:** Muon wd 0.1 gives a roughly 37-epoch decay memory, so wd 0 would also be applied in the bf16 trunk. There is an unchecked confound: without decay, norms grow and the effective LR falls, so the "gain" may be early cooling that QAT's own cosine recaptures. Its answer also prices J217: if decay explains why doublings retain little, doublings at wd 0 are worth more.
  - **J029:** QAT length and peak LR at wd 0.
  - **J038:** the static int8 activation clip. Does any of the gap sit in rounding rather than in the co-adapted clip?
  - **J077:** was the PPMd-prior activation scale ever optimised, or left at its init?
- **Gain.** Programme central about 30–50 KB if any arm passes, p ≈ 0.2, and the gain must beat the slot 99 finish it replaces. Banking costs about 30–60 GPU-h, which is most of January.
- **First tests, now** (≈ 0.65 GPU-h in total; everything else is zero-GPU):

| Idea | Test | Cost | Kill if |
|---|---|---|---|
| J027 step 1 | Per-tensor weight-norm ratios, wd0 vs ctl, on the slot 44 k10/k20 e16 states | CPU | Norm growth > 1.3x makes the confound live (step 2 then decides) |
| J027 step 2 | Matched 2-epoch cooldowns at k10/k20 | ~0.35 GPU-h | The gap shrinks > 60 % after equal cooldown |
| J029 | Read the per-epoch matched-byte improvement rate (e12–e20) from b80w, p2l2x20, l2x40 and m46 logs | 0 | b80w's late rate is < 1.5x p2l2x20's. If it survives, fold the peak-LR resume into I15 as its Muon-control arm |
| J077 | Compare scale_init with the trained 0.0022736 | 0 | The scale moved substantially toward its trained value (set p to 0.05) |
| J038 | Zero-shot min-scale per-row activations on b80w_fin (qeval45 strict) | ~0.3 GPU-h | Gain < 0.0003 bits/token: close the activation family with no training |

- **Budget.** Gates now, programme in January. Pre-register the full-scale bar as ≤ −60 KB vs slot 99 before spending the ~46 GPU-h of J027.

### 7. J217: training compute is the binding constraint (owner decision)
- **Mechanism.** Offline compute is unpriced under hrules (slot 76 re-read the rules). The only lever at 0.2 MB or more is more epochs (slot 68). Panel numbers:
  - Full-scale retention is about 0.2 (slot 04), pass-through about 0.6.
  - That gives D1 ≈ 135–145 KB, D2 ≈ 80–90 KB, D3 ≈ 50–55 KB.
  - No full-scale constant-LR trunk exists, so a doubling costs about 500 A100-h if parent2 re-warms cleanly and about 1,000 if trained from scratch.
  - Each banked step also needs about 30–40 GPU-h to redo QAT/frz2/fp32 and about 15 for verification.
- **Gain.** 50–300 KB realistic. P(compute arrives and pays) ≈ 0.15. It reaches the award only at slot 68's high end.
- **First step (0 GPU-h).** The owner decides one of:
  - a larger share of 371, which needs no port;
  - a dedicated NAISS Berzelius project;
  - an external application (EuroHPC terms unverified, and Leonardo would need a stack port).
- **Pricing checks.** I36 weight nowcast (0.2 A100-h), and I31 H200 throughput (0.2, still waiting for the owner's Hopper session). Then a **re-warm probe**: parent2 plus its stored optimizer state, about 8 constant-LR epochs, about 5 A100-h. If the loss recovers without a large bump, a doubling costs about 500 A100-h; otherwise about 1,000. Run the probe only once the owner signals willingness to fund at least 500 A100-h; otherwise it buys information with no use.
- **Value law (January, ~10 GPU-h).** The k20 E128→E256 rung plus QAT. k20 is the pessimistic rung and closer to full scale. Kill if Δint4 < 0.6 × 0.0171.
- **Before any long run.** Decide the stream riders (J022, J216, J026) and the J027 recipe. They are nearly free inside a from-scratch run and costly afterwards.

### Budget summary

| Item | Now (GPU-h eq) | January |
|---|---|---|
| 1 J092 replay (option B is free) | 0.4 | J138 only if the risk is confirmed (~0.4 + rides verification) |
| 2 Calendar twins | 0.13 | Banks on the verification run |
| 3 J062 | 0.6 | 10 % arm if it passes (~1.5) |
| 4 J126 | 0.06 | Prefix L1 check (~0.3) |
| 5 J018 | 0.4 | — |
| 6 QAT gates | 0.65 | One programme for survivors, merged with I15 (30–45) |
| 7 J217 | 0.4 (+5 re-warm, conditional) | k20 rung (~10), only after the compute decision |
| CPU crumbs (section 3) | ~1.5 | Ride the verification run |
| Combined full verification run | — | ~15 |
| **Total** | **~4 (≈ 9 with the re-warm probe)** | **~55–70** |

**Overlaps.**
- **Slot 99 / b80w lineage.** Any item that retrains b80w must redo slot 99's frz2 + fp32 finish (about 7 GPU-h). That covers J027, J029, J038, J077, J093, J270 and any architecture change. The rANS recode re-applies cheaply to any new container.
- **CPU items** (2, 3, 4, crumbs) stack on both slot 99 and rANS and should all ride **one** verification run.
- **Substitutes.**
  - J006 and J008: count one.
  - J011 and J167: count about 0.7× of the sum.
  - J138 vs speculative batching (I27): two sources of the same timing insurance.
- **Gating.** J018 gates J016, J019, J091, J015 and J017. J027 feeds J217's pricing.

## 3. Zero-GPU / CPU-only items worth doing

Run these as three sbatch jobs on CPU nodes, not on the login node. Each is decided by an existing dump or a short replay, and each costs zero run time and zero shipped weights unless noted.

**A. Census and metadata job (~2–3 core-h).**
- **J009** (503 leftover census pages, about 8–12 KB). Kill if U < 12 KB or fewer than 200 pages are taken. Count prompt savings only for digits that stay in the text.
- **J163** (typed + leader per-field mixture in the metadata block, about 5–12 KB). Kill if the leader beats typed by more than 10 % on rev_new and timestamp, or if the per-field correlation is above 0.9.
- **J011 + J167** merged (census residual scale and nonlinear predictor, about 1–7 KB). J011 already fails its own kill line on three slices. The only new signal is kNN spread.
- **J001** information bound (MI of revid/timestamp with page text on part-B records). Kill if under 2.5 bits per record.

**B. Existing per-byte dump job (~6–10 core-h).**
- **J090** sort-key title candidates (about 4–8 KB). Kill if under 8 KB extrapolated.
- **J096** far-only recall oracle. Kill arm B if the residual coder bits are under 150 KB. This also prices J134.
- **J234** causal recall + trigger. Kill if the causal saving × 3.7 is under 35 KB.
- **J026** census of first-in-document vs repeat bits on the dictionary-growth candidates.
- **J216** step 0: removable vs added case-mark cost. Stop if under 1.0 MB.
- **J002** anchor-first bound and **J055** page-id partition bound. Both are likely kills.
- **J053** stage 0 and **J122** suffix screen.
- **J037:** no test needed. Slot 89 already closes it (the top 25 % of rows hold 26.5 % of the gap).

**C. Mixer / quantiser replays (~5–8 core-h).**
- **J220** RLS vs diagonal-preconditioned control.
- **J120** evolved online end chain on the wide dumps. Accept only if it reaches ≥ 0.02 % on both slices.
- **J272** graph-hop recall screen.
- **J083** shared-U CPU quantiser test, scored over writers and embeddings as well.
- **J060** gate 2 (ISA packing density, minutes).
- **J204/J165/J156** alignment map (see wild bets).

## 4. Wild bets kept alive

1. **J207, joint entry with an over-limit author.** Zero compute; the owner sends one query that discloses nothing.
   - The only plausible partners are authors who cannot win alone: Landay ex-girlfriend 2.0 at 94.6 h, and Zhao cmix-views at 58 h.
   - **Promote if** someone reports a measured, non-overlapping, in-limit gain of ≥ 300 KB with ≤ 1.4 h net time, and agrees to a split before any recipe is shared.
   - **Deadline:** Jan 31.
2. **KDA redundancy trio J165/J204/J156, decided by one CPU alignment map.**
   - On parent2 activations (about 1 core-h), extend J204's Procrustes fit to three questions:
     - layer-1 → layer-2/3 k/v (J204);
     - W_v and W_o ≈ identity up to conv/norm (J165);
     - W_q/W_k alignment under a shift (J156).
   - **Promote** the one with real redundancy to a k40 pilot with a KH12 calibration arm (about 0.9 GPU-h).
   - Banking costs 50–70 GPU-h. It is worth that only inside a J217 from-scratch run, or in a month with nothing else scheduled.
3. **J024 warm-transfer τ, with the stream riders J022/J216/J026.**
   - Relabel vehicle: an 80-block member shuffle on the 40 MB prefix, about 1.3 GPU-h. It measures last-byte re-keying only, so treat it as a lower bound.
   - **Promote if** τ(1 epoch) ≥ 0.5 and J217 stalls. The riders could then bank by adaptation instead of a from-scratch run.
   - Otherwise they stay free riders on J217, to be decided before it starts.
4. **J134/J096, attention reach beyond 2048.**
   - **Promote only if** the J096 oracle shows ≥ 150 KB of residual far-only coder bits **and** a time source is banked (J138 or I27).
   - Without a time source, J134's +1.24–1.57 h has negative EV against the 54.52 h limit.

## 5. Did the context resets find new basins?

**Per-generation yield (islands only):**

| Generation | Raw | Dropped as tried | Reached deep triage |
|---|---|---|---|
| 1 | 100 | 2 | 24 |
| 2 | 100 | 0 | 22 |
| 3 | 100 | 4 | 23 |
| 4 | 100 | 5 | 23 |

- **Yield did not decay.** Fresh-context generations were as productive as the first at reaching deep triage.
- **"Already tried" drops rose slightly** (2 → 5). Agents told only their island's earlier titles sometimes walked back onto closed project ground.

**Where the short list came from.** Counting generation tags of the 11 short-list ids: g1 5, g2 6, g3 3, **g4 7**.
- Items found by only one generation:
  - **g4:** J092 (judge-disk risk), J126 (skip path), J138 (FW gate). All three came from reading runtime or code details that earlier rounds had not looked at.
  - **g3:** J062 (row cap), found independently by three islands in the same generation.
  - **g2:** J217 (compute).
  - **g1:** J029.
- So later generations were, if anything, slightly **more** productive on short-list material. That material is small (≤ 30 KB) or protective.

**Islands.**
- 16 of 20 islands contributed to the short list. None of data-100M, mdl, trainer or data-500M did (21 deep-triaged ideas between them).
- The EV-ranked top 10 in the basin map (J217, J207, J165, J156, J024, J216, J027, J008, J006, J022) came from rules, container, costmap, backwards, failures, database, preproc, mixer and data-900M. Six of those ten are expensive, low-p items (architecture changes, stream riders, joint entry), and the judges moved them to wild bets or riders.

**Convergence is not value.** The most-converged ideas were obvious, not strong:
- J022 (8 origin tags), J001 (7), J005 (7), J002 (6). Three of these four sit at EV ≤ 1 KB.
- J006 (5) and J027 (5) did survive.

**Revivers (12).**
- Their tags appear on 11 deep-triaged ideas. The ideas whose only origin was a reviver (J134, J272) did not make the short list.
- Their main contribution was co-originating the wd-0 trunk / QAT-length line (J027, J029) and the rider bundle (J022).
- Revivers 1, 7 and 11 produced only screen-level ideas.

**Verdict.** The resets produced new **small** basins:
- the judge timing envelope;
- unbounded skip-path cost;
- a silent capacity limit in the mixer;
- calendar twin structure (partly anticipated by slot 76).

No new basin at the 100 KB+ scale appeared. The one award-scale item, J217, is a resource decision that was already README item 9. The only new part is that the cheapest compute source is internal.

## 6. Full table of deep-triaged ideas (54)

The numbers are triage values. Judge corrections are in the reason column. Origin tags are island:generation.

| id | title | origins | wild | central KB | p | EV | 1st GPU-h | status | reason |
|---|---|---|---|---|---|---|---|---|---|
| J217 | Training doublings from allocation, not the 100 GPU-h cap | rules:g2 | bold | 213 | 0.15 | 32 | 6 | weakened → **#7** | Only lever at gap scale; panel: D1 ~140, 3 doublings ~290 KB; owner's call |
| J207 | Joint multi-author entry | rules:g1 | wild | 433 | 0.03 | 14 | 0 | survives → wild bet | Only Wölk-class partners have ≥ 478 KB; time not additive; outreach is free |
| J165 | Identity W_v/W_o in KDA | container:g3 | wild | 150 | 0.06 | 9 | 0.9 | survives → wild bet | KH12 analogue still 30x break-even after healing; bank ~50 GPU-h |
| J156 | Shared q/k projection in KDA | container:g3 | bold | 133 | 0.06 | 8 | 0.3 | survives → wild bet (map) | Slot 44 per-param price gives about +170 KB net loss; judge p ~0.03 |
| J024 | Warm-transfer coefficient τ | costmap:g4, failures:g2 | bold | 53 | 0.14 | 7 | 1.3 | weakened → wild bet | Enabler for riders; order vehicle confounded; use relabel |
| J216 | Case folded into the dictionary symbol | costmap:g4 | bold | 67 | 0.11 | 7 | 1.5 | weakened → CPU step 0 / rider | Neutral for a perfect model; slot 22-type gain fades with epochs |
| J027 | Muon wd 0 in bf16 trunk + QAT | backwards:g4, hardware:g2, engine:g3, failures:g1, revive-4:g1 | bold | 37 | 0.19 | 7 | 0.4 | weakened → **#6** | Effective-LR confound unchecked; also prices J217; bank ~60 GPU-h |
| J008 | Calendar fact table (delete second rendering) | preproc:g2, database:g1 | wild | 25 | 0.28 | 7 | 0.1 | survives → **#2** | Exact ceiling from dump; re-injection and memorisation damage; substitute of J006 |
| J006 | Calendar join expert | data-900M:g2, mixer:g2, costmap:g1, database:g1, backwards:g4 | bold | 22 | 0.30 | 7 | 0.01 | weakened → **#2** | Additive, downside ~0; ~11 bits per twin at most |
| J022 | One rebuild carrying all stream riders | mixer:g1, backwards:g3, rows:g2, revive-5/9/12:g1, data-100M:g3, costmap:g3 | bold | 65 | 0.09 | 6 | 3 | weakened (limits: refuted) → J217 rider | ~115–120 GPU-h over a month's cap; ~900-literal port |
| J062 | Layer-0 mixer row cap / warm init | mixer:g3, neuro:g3, hardware:g3 | bold | 23 | 0.24 | 6 | 0.4 | survives → **#3** | Cap confirmed in code; MetaOff=false breaks pooled-share premise |
| J038 | Per-row dynamic int8 activation scales | container:g4, backwards:g2, runtime:g3, rows:g2 | bold | 43 | 0.11 | 5 | 0.3 | weakened → **#6** | Clip is co-adapted; zero-shot min-scale separates rounding from clip |
| J138 | FW-head gate on confident rows | engine:g4 | inc | 8 | 0.5 | 4 | 0.8 | survives → **#1 fix** | Insurance 0.6–1.0 h; kill on scoped cycles, not instructions |
| J126 | Skip-path floor-stage contexts | mixer:g4 | inc | 13 | 0.3 | 4 | 0.1 | survives → **#4** | Never bounded; zero bytes and time; partial Treff overlap |
| J134 | Layers 3/11 at 4096, layer 15 at 1024 | revive-3:g1 | bold | 35 | 0.11 | 4 | 3 | weakened → park | +1.24–1.57 h breaks the 95 % top; negative EV without a time source |
| J029 | QAT length / peak LR at wd 0 | literature:g1, failures:g1, revive-6:g1 | bold | 20 | 0.18 | 4 | 0.02 | weakened → **#6** | Zero-GPU log read decides; fold into I15 |
| J204 | Cross-layer K/V reuse in KDA triples | container:g3 | wild | 70 | 0.05 | 4 | 0.05 | weakened → wild bet (map) | Every KDA sharing measured costly; CPU Procrustes kill |
| J234 | CPU near-misses re-tested late in stream | data-900M:g1 | bold | 22 | 0.15 | 3 | 0.15 | weakened → CPU B | "Late stream grows" contradicted by slots 42/43; causal gate first |
| J026 | Dictionary growth into free 3-byte codes | revive-2:g1, data-900M:g4, mdl:g3 | bold | 18 | 0.18 | 3 | 0.3 | weakened → CPU B / rider | Needs rebuild + QAT; first-occurrence base unmeasured |
| J093 | Fake-quantise side tensors in the finish | mdl:g2 | bold | 13 | 0.23 | 3 | 0.5 | weakened → park | lr 1e-7 / frozen epoch cannot move them; competes with scale refit |
| J037 | Prioritised document sampling | neuro:g1, engine:g4, backwards:g1, literature:g3 | bold | 100 | 0.03 | 3 | 0.2 | weakened → dead by reading | Slot 89: gap uniform (26.5 % in top 25 %), below its 0.35 line |
| J272 | Graph-hop SEMCACHE retrieval | revive-2:g1 | wild | 15 | 0.2 | 3 | 0.2 | weakened → CPU C | Stale lists after ring wraps; 1–3 core-h recall screen |
| J009 | 503 leftover census pages into the form | trainer:g3, container:g2, preproc:g1, costmap:g1, backwards:g4 | inc | 10 | 0.3 | 3 | 0.03 | weakened → CPU A | Arm (b) dead; avoid double-counting the prompt term |
| J002 | Anchor-first piped links | data-100M:g4, engine:g1, database:g3, rows:g1, rules:g2, mdl:g4 | bold | 60 | 0.05 | 3 | 0.05 | weakened → CPU bound | Chain rule; reorders lost (slot 86); bank ~78 GPU-h |
| J023 | Re-key codes + transfer by distillation | data-500M:g1, engine:g1, literature:g2, revive-12:g1, revive-10:g1 | wild | 30 | 0.08 | 3 | 1.1 | weakened → park | Slot 52's real-PPMd check has never run and must come first |
| J019 | Price and prune fxcm context maps | revive-3:g1, revive-6:g1 | inc | 10 | 0.25 | 3 | 0.8 | weakened → behind J018 | Buyers 9–12 KB/h; RAM premise fails; about 1 h of insurance |
| J077 | PPMd prior fed as log-probs | runtime:g3, rows:g2 | bold | 25 | 0.1 | 3 | 0.2 | weakened → free check in #6 | Clip scale is LSQ-learned; upstream kept the flag False |
| J016 | Gate fxcm on transformer confidence | mixer:g4, runtime:g1 | bold | 8 | 0.3 | 2 | 2.2 | weakened → behind J018 | 46 % of bytes carry ~0 fxcm value, but buyer pays 9–12 KB/h |
| J073 | Un-gate transformer on metadata block | trainer:g2, competitors:g3 | bold | 15 | 0.15 | 2 | 0.3 | weakened → park | +0.71 h breaks time; learnable content small |
| J270 | Transient 1.25x MLP width inside QAT | failures:g1 | wild | 70 | 0.03 | 2 | 0.6 | weakened → park | New neurons untrained; QAT not short of slack (slot 91) |
| J090 | Extra title-rule sort-key candidates | data-900M:g2, container:g1 | inc | 7 | 0.3 | 2 | 0.08 | survives → CPU B | Small but bounded on both sides; dump-only gate |
| J015 | Compact SEMCACHE storage | competitors:g1, hardware:g1 | inc | 10 | 0.2 | 2 | 0.5 | weakened → park | Time, not RAM, binds every buyer |
| J220 | RLS final mixer | hardware:g3 | bold | 20 | 0.1 | 2 | 0.1 | weakened → CPU C | Mixer is selector-keyed and end-to-end trained; ceiling ~0.1 % of m1 |
| J163 | Field-level two-coder metadata mixture | data-500M:g4 | inc | 13 | 0.15 | 2 | 0.03 | survives → CPU A | Typed coder at parity; 10-min decisive job |
| J055 | Redirects coded right after their target | hardware:g2, rules:g4 | bold | 15 | 0.12 | 2 | 0.05 | weakened → CPU bound | Partition/page-id cost ~90–100 KB likely makes it negative |
| J091 | Code-point drafts for speculative batching | trainer:g3 | wild | 8 | 0.2 | 2 | 0.25 | weakened → behind J018 | Needs unbuilt I27; hours sell at 9–12 KB/h |
| J096 | Landmark rows for far memory | hardware:g4 | bold | 15 | 0.1 | 2 | 6 | weakened → CPU B oracle | A summary vector cannot do exact recall; oracle first |
| J060 | Cold program code to bytecode | costmap:g1, rules:g4, mdl:g3 | wild | 12 | 0.12 | 1 | 0.03 | weakened → CPU gate | x86 CM packer strong; ISA density gate in minutes |
| J219 | Stale BITLSTM sets under b80w | failures:g4 | bold | 7 | 0.2 | 1 | 0.6 | weakened → park | Uniform 0.69–0.87 pass-through is not staleness-like |
| J005 | Dissect and port cmix-views mechanisms | data-500M:g3, mdl:g1, literature:g4, failures:g4, costmap:g3, competitors:g4, competitors:g1 | inc | 11 | 0.12 | 1 | 0.4 | weakened → park | Router/cubic recalibrate FW diversity (5.4 KB/100 MB); GRU over time |
| J120 | LLM-evolved CPU mixing stack | literature:g2 | wild | 10 | 0.12 | 1 | 0.2 | weakened → CPU C | End chain within 0.011 % of hindsight |
| J011 | Heteroscedastic census residual likelihood | rules:g3, mixer:g2 | inc | 7 | 0.15 | 1 | 0.05 | weakened → CPU A (with J167) | Fails own kill line on 3 slices; only kNN spread is new |
| J243 | Rank-1 natural-gradient layer-0 update | hardware:g3 | wild | 10 | 0.1 | 1 | 0.3 | weakened → park | Every conditioning tweak measured is a few KB |
| J167 | Online nonlinear census predictor | runtime:g2 | bold | 8 | 0.1 | 1 | 0.1 | weakened → CPU A (with J011) | Ridge on log features near saturated |
| J053 | Hoist titles into one column | database:g4, rows:g1 | bold | 8 | 0.1 | 1 | 0.15 | weakened → CPU B stage 0 | Pool ~365 KB, not 560; slot 59 sign prior negative |
| J122 | Dictionary article conditioned on own code | backwards:g3 | inc | 5 | 0.15 | 1 | 0.15 | weakened → CPU B | Usage teaches morphology, not spelling |
| J001 | revid/timestamp coded after the page body | data-100M:g1, costmap:g2, competitors:g4, hardware:g4, trainer:g2, mdl:g2, preproc:g3 | bold | 8 | 0.08 | 1 | 0.1 | weakened → CPU A bound | Wrong baseline; sorted part B already near free |
| J083 | Norm gains / residual rotation for the int4 grid | trainer:g1, revive-8:g1 | bold | 8 | 0.07 | 1 | 0.1 | weakened → CPU C | Slot 48 relu² gauge failed; writers pay Gaussianisation |
| J018 | KB-per-hour pricing of CPU components | data-900M:g1, neuro:g2, competitors:g2, literature:g4 | wild | 5 | 0.1 | 1 | 0.4 | weakened → **#5** | Prices the buyer that ~10 ideas depend on |
| J013 | Third SEMCACHE key view | data-100M:g2, literature:g4, failures:g2, hardware:g1 | wild | 4 | 0.05 | 0 | 0.3 | refuted | No RAM; costs the whole 1.4 h spare |
| J017 | Shrink CM tables to fund cache RAM | data-500M:g3, revive-2:g1, hardware:g1, neuro:g3 | inc | 1 | 0.15 | 0 | 1.3 | weakened → dead | No RAM buyer clears the supply price |
| J078 | Large-batch bf16 training | literature:g2, failures:g1 | bold | 0 | 0.02 | 0 | 0 | refuted | Batch already 2^20; overhead ≤ 1.03x |
| J092 | Judge-envelope re-timing | runtime:g4 | bold | 0 | 0.8 | 0 | 0.3 | weakened → **#1** | Premise wrong, but exposes 0.8–2.7 h disk risk vs 0.23 h slack |
| J146 | Ask committee to count the program once | rules:g3 | wild | 0 | 0.01 | 0 | 0 | refuted | Clause is explicit; a re-base would cost us ~14 KB |

**Judge corrections not shown in the columns.**
- J092's and J138's EV is P(fail) × ~430–456 KB, not 0.
- p for J156 ≈ 0.03, J165 ≈ 0.04, J062 ≈ 0.15, J055 < 0.05.
- J134's EV is negative (~20 % P(over limit)).
- J015, J018, J078, J091, J096, J220 and J016 have centrals below the low end of their ranges: ranges are conditional on passing, centrals are not. Do not compare ranges across ideas.

## 7. Screened out

**Counts.**
- 448 raw (400 from islands, 48 from revivers).
- 14 dropped as already tried (11 from islands: 2/0/4/5 by generation).
- 273 merged, all screened. 54 went to deep triage. **219 were screen-only**: 38 killed outright at the screen, 181 ranked below the cut.

**Main reasons for screen kills.**
- Already measured (J043, J105, J112, J175, J176).
- Chain rule or reordering losses (J111, J131, J141, J226).
- Needs a from-scratch retrain at 500+ A100-h (J206, J208, J238, J246).
- No buyer for the hours, or the time limit (J162, J180, J181, J192, J257).
- The int4 gap is weight-side and uniform (J214, J228, J269, J271).

**The 10 most interesting screen-only ideas.**
- **J149: one KG-oracle headroom audit.** A single CPU job (~0.25 GPU-h, p 0.75) that would bound or retire about 10 join/knowledge-graph ideas at once.
- **J033: size-term gradient out of Muon.** `add_grad` feeds p.grad before Muon's polar step, so the elementwise push is mostly lost. Confirmed in code. Needs a wd-0-class surprise to pay.
- **J205: AdamW decay off for embeddings, head and LSQ scales in QAT.** About 5 KB. A free rider on any January QAT; cannot be measured alone.
- **J213: speculative batching with drafts from every CPU source.** Nearly free screen on slot 09's dump. Timing insurance of 0.5–1 h.
- **J255: silent-synapse audit of the CPU stack.** Already found an fxcm mxA learning dead zone (elim jumps to ≥ 1024). Cheap.
- **J119: sigma-delta exact column skipping.** Novelty 8. A 5-minute check on dumped hidden states (P(Δ=0) is probably only 3–8 %).
- **J103: cmix-neif-3.1's lossless context coder on top of rANS.** Probably 2–6 KB per copy. Bundle with the per-family NP2 trees from slot 98.
- **J249: title candidates from page-id-neighbour redirects.** About 9–13 KB gross, cheap CPU test, bankable.
- **J102: anonymous-IP model in metadata part B.** About 7–14 KB, p 0.35, zero time.
- **J075: uncertainty-gated SEMCACHE search width.** About 40–50 KB/h, the only cache buyer near the 40 KB/h bar. It competes with the timing insurance, so check it against J018's buyer price.

**Uncertainty.**
- All KB figures are triage and panel estimates, not measurements. The pass-through assumptions (0.51–0.77) and the full-scale retention of training gains (~0.2, from one pair in slot 04) drive most of the spread.
- The J092 risk rests on an assumed judge disk latency, and the cheapest way to resolve it is to ask.