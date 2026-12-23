# Slot 105: price the run-time hour buyer on today's two-cache stack (idea J018, enabler)

_Branch `exp/105-hour-price` (worktree `$HP_WORK/wt/105`, from `exp/42-eg2-port@99c7288`, compressor = c94d7a2 + the
switch below). Runs `$HP_RUNS/105-hour/`, builds `$HP_WORK/builds/105-*`. CPU only, account berzelius-2026-371,
cap 16 core-h. Source: idea swarm 2 short list #5 (docs/notes/100-idea-swarm-2/README.md, triage.json J018)._

## Question
About ten swarm ideas sell or buy decoder hours (J016, J019, J091, J015, J017, J134, J013, J138's byte value). They
were priced with 20–26 KB/h buyers measured before the layer-12 cache. What does an extra reference hour buy on the
slot 80 candidate (b80w_fin + #5 + #2-half), measured?

## Arms (L1 twins, release recipe `ltbuild.sbatch`, b80w_fin container, defines of the candidate + L1_HARNESS)
* **ctl** = `88-l1-cand` (slot 88's binary, unchanged; 8 earlier runs give exact bytes/instructions to 35.07 MB).
* **W** = #1a search widening (16 buckets/table, re-rank 512) on the **release (old) cache only**, new switch
  `HP105_SEM_WIDE_REL=1` (layer-12 instance keeps 4 buckets / 128). Source c94d7a2 + this branch's patch.
* **T8** = adaptive depth tau 7 → 8 (`-DL1_ADEPTH_TAU_E3=8000`): fewer skipped bits, buys back cascade time.
* **T10** = tau 7 → 10 (`-DL1_ADEPTH_TAU_E3=10000`): added so the ladder shows whether ≥ 1 h exists at the rate
  (slot 02: tau 7→6 freed only ≈ 0.26 h, so tau 8 alone likely buys < 1 h).
* One job, four runs concurrently, each pinned to its own physical core (siblings idle), same node, stop
  **30,064,200 B (6 %)**; per-tick bytes, user instructions and cycles (L1_HARNESS v2).

## Pre-registered conversion and kill line (written before any job)
* Bytes, full stream: ΔS = Δpre + Δart × F_bytes (slot 42's `analyze42.py` factors from `02-report/stream_rate.tsv`,
  article start 19,040,660; central (a), band 0.75·min … 1.25·max of (a),(b)) + 2 × Δcomp9.
* Hours (reference machine): Δh = (ΔI_pre/I_pre) · 1.07 h + (ΔI_art/I_art) · 49.49 h · κ
  (49.49 = 48.12 h of articles × the candidate's exact 1.0285 instruction ratio, slot 88; 1.07 = 1.06 × 1.0099).
  κ: W central 1.145, band [1.0, 1.29] (slot 42's average-CPI … SEMCACHE-CPI convention);
  T arms central 1.0, band [1.0, same-node cycle ratio ÷ instruction ratio of the arm].
* W only, prefix calibration from slot 42's own runs (`#1a|b5` = the old-cache widening, read at 6 % vs its 29.9 %
  result: bytes ×1.367 (−46.6 / −34.1 KB), article instructions ×1.239 (+3.758 % / +3.034 %)); both raw and
  calibrated are reported, the **calibrated** one decides. T arms: raw (no calibrator); per-1 MB-window stability shown.
* Rate = −ΔS / Δh (KB per reference hour), central bytes over central hours.
* **PASS (hours family keeps S value):** some arm has rate ≥ 25 KB/h **and** Δh ≥ 1.0 h (both central).
  Then the follow-up is the swarm's six-group fxcm ablation with its kill line at (buyer rate − 10) KB/h.
* **KILL:** no arm does ⇒ the S value of J016 / J019 / J091 / J015 / J017 is 0 (timing insurance only), and the
  project's hour price is the best measured rate (reported, with its volume).
* Exclusions: a run counts if it reaches the stop (else the last common tick, reported as such). ctl must match
  slot 88's `88-l1-cand` bytes at every common tick (else the node/binary is wrong: stop, no verdict).

## Budget
Builds 3 × ≈ 0.25 core-h; run job `-c 5 --mem 42000M` (billing ≈ 5.3) × ≈ 2.4 h ≈ 13 core-h; limit 2:45 h
(≤ 14.6 core-h). Total ≤ 15.4 core-h.

## Log
* 2026-12-23 ≈ 12:05Z builds (`ltbuild.sbatch`, `-c 2`, 7 min each): `105-l1-w` 18826798 (df63655, comp9 3,768,766 B),
  `105-l1-t8` 18826799 (c94d7a2, 3,768,607 B), `105-l1-t10` 18826800 (c94d7a2, 3,768,580 B); ctl `88-l1-cand`
  3,768,601 B. 0.73 core-h.
* 12:22Z run job **18826942** (node224, cores 118–121, siblings idle, billing 5), TAG `105-hour/p1`, stop 30,064,200.
* 18826942 TIMEOUT at 2:45 (node224 load 100–175; ctl 1.6× slower than slot 88): last common tick 22,548,150 (4.5 %).
  ctl byte-identical to slot 88 at all 482 common ticks.
* **Result: KILL.** W (#1a old cache only) ≈ −32 KB / +2.1 h = **15.6 KB/h** (band 9.7–24.0; as-written calibration
  21.4, band 9–31); tau 8 and tau 10 **lose bytes** (+25 / +78 KB) while adding time: no buyer. Hour price for the
  project: freed hour ≤ 15 KB/h; added hour ≥ 69–85 KB/h while time binds. Note `docs/notes/105-hour-price.md`.
  Compute 14.5 core-h.
