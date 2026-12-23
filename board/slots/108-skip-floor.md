# Slot 108: skip-path floor stage keeps the gate's own probability (slot 104 side finding, §4)

_Branch `exp/108-skip-floor` (worktree `$HP_WORK/wt/108`, from `exp/42-eg2-port@c94d7a2`, the slot 80/88 candidate
source, + the switch below). Runs `$HP_RUNS/108-floor/`, builds `$HP_WORK/builds/108-*`. CPU only, account
berzelius-2026-371, cap 8 core-h, no GPU. Source: `docs/notes/104-skip-path.md` §3–4 (exp/104-skip-path)._

## Question
On bits skipped by adaptive depth (|z| > 7), the deployed floor stage estimates the error probability per 0.25-|z|
cell from counts with a prior at the 16-bit-quantised gate p, which throws away the gate's within-cell probability
and pays count regret. Slot 104 measured offline (dumps, prequential) that keeping the gate's continuous probability
and learning one ratio per side × bit position codes skip bits 0.5–2.3 % cheaper than the deployed floor stage:
≈ 2–10 KB on the full stream, zero time, zero program bytes. Does the C change give that in the real coder?

## Change (switch `HP108_FLOOR=1`, `compressor/src/floor_stage.h`, skip branch of `Stage::P32`/`Update` only)
* qz = 2^32 / (1 + e^|z|) (the gate's error probability, units of 2^-32) from a 1024-entry table (|z| − 7 by 1/64,
  value at the step centre, clamped at the top, ≥ 1), filled in the constructor with integer arithmetic only
  (Q64 recursion t ← t·e^(−1/64), qz = (t − t²) >> 32, no division); no libm in the coder path.
* Cell = side × bit position × metablock (32 cells); state k (u32), E = Σ qz (u64), n (u32).
* err = qz·(k + a)/(E·2^-32 + a), a = 8, in u64 as `((qz·(k + a)) << 16) / ((E + (a << 32)) >> 16)`, clamped [1, 2^31];
  Update: k += (bit ≠ side), E += qz, n += 1; halve k, E, n at n = 2^22.
* Mixer-path cells unchanged (kFMax = 0). P32/Update stay noinline; the switch off compiles the old code exactly.

## Arms (L1 twins, release recipe `harness/slurm/ltbuild.sbatch`, b80w_fin container)
* **ctl** = `88-l1-cand` (slot 88's binary, unchanged; defines `-DL1_HARNESS=1 -DHP42_BITL_NORESET=1
  -DHP42_SEM_L12=1 -DHP42_SEM_L12_HALF=1` + container FNV).
* **F** = `108-l1-f`: the same defines + `-DHP108_FLOOR=1`, source = this branch.
* One job (`harness/slot108/par.sbatch`, `-c 2 --mem 21500M`, limit 2:25), both runs at once, each pinned to its own
  physical core (siblings idle), same node, stop **30,064,200 B (6 %)**.
* Decodability: `harness/slot108/rt.sbatch` — the F binary encodes the real -e path to stream byte 2,505,350
  (≈ 0.5 %), then decodes it as the decompressor (L1_DECODE/L1_DSTOP); decoded bytes must equal the coder input.

## Pre-registered metric and kill line (written before any job)
* Metric: Δ = out_bytes(F) − out_bytes(ctl) at P = 30,064,200 (or, if the job times out, the last common tick P').
* Prefix-scaled 1 KB: θ = 1000 B × out_ctl(P) / 89.19 MB (full coded stream of the candidate ≈ S − comp9);
  at 6 % out_ctl = 4,957,247 B (slot 88) ⇒ **θ = 56 B**.
* **PASS:** Δ ≤ −θ (≥ 56 B smaller at 6 %). Then ride the next verification run (bundle).
* **KILL:** Δ ≥ 0 (no prefix gain).
* In between (−θ < Δ < 0): not a pass; reported with the projection, the lead decides.
* Reported, not decisive: the full-stream projection ΔS = Δpre + Δart × F_bytes (slot 42/105 factors, article start
  19,040,660; band with F_stream), pass-through 1.0 (the coded bytes already include the SEMCACHE/Treff end stages);
  per-1-MB-window deltas; instruction delta (perf counter, same node).
* Exclusions: ctl must match slot 88's `88-l1-cand` bytes at every common tick (else no verdict). The F round trip
  must be EXACT, else no bundling whatever Δ is.

## Budget
Build ≈ 0.25 core-h; twins 2.72 billing × ≤ 2.42 h ≤ 6.6 core-h; round trip 2 × ≤ 0.5 h ≈ 1 core-h. Expected ≈ 7 core-h
(cap 8). If the twins job would push past the cap, it stops at the limit and the last common tick decides.

## Log
* 2026-12-23: pre-registration pushed before any job (0f9bdd8).
* Build 18828891 (0f9bdd8, u128 division): comp9 3,768,885 B = +284 B vs ctl (constructor +151, P32 +135, Update
  +105 B of code). Twins 18828897 and round trip 18828898 cancelled after 2 min (still preprocessing), to measure
  the slimmer version instead: same estimator, u64 only (table without division, denominator >> 16). Metric and
  kill line unchanged.
* Build 18828983 (3a59e26, u64): `108-l1-f2`, comp9 3,768,766 B = **+165 B** vs ctl (code: P32 +110, Update +105,
  constructor +113 B uncompressed). 0.24 core-h (with the first build 0.49).
* Round trip 18828985 (node222) enc to 2,505,350 OK (847,876 coded B); its dec step decoded to the stop (exit 0) but
  `ltrun.sbatch` on this base looks for `.input_decomp.cmix.temp` while the decoder writes `.cmix.temp` (slot 107's
  fix), so it compared nothing. Decode rerun 18829314 (`harness/slot108/dec108.sbatch`, copy of dec107):
  **roundtrip=EXACT** (2,505,351 B, sha256 ae73c465…). Encoder and decoder agree.
* Twins 18828984 (node222, cores 0 and 12, siblings idle) running; TAG `108-floor/p1`.
* Twins 18828984 COMPLETED in 2:22 h; both runs reached the stop. ctl is byte-identical to slot 88's `88-l1-cand`
  at all 601 common ticks.
* **Result: PASS.** At 30,064,200 the arm is **Δ = −84 B** (θ = 56 B; 58 B with the 85.4 MB coded-stream figure).
  * Pre-article +45 B; articles −129 B, at −8 … −15 B per MB in every window.
  * Instructions +0.0017 %. comp9 +165 B.
  * Projection with pass-through 1.0: ΔS ≈ −6.3 KB coded (band −7.8 … −4.2), −5.9 KB with the program.
    A realistic range is −2 … −6 KB if the article gain decays as slot 104 saw.
  * Prefix round trip EXACT.
  * Bundle into the verification run. Note `docs/notes/108-skip-floor.md`.
* Compute: 5.9 core-h, GPU 0.
