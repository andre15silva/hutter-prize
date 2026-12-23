# Slot 107: per-row int8 activation min-scale in the compressor's engine (J038-A)

_Claimed 2026-12-23. Branch `exp/107-engine-minscale` (worktree `$HP_WORK/wt/107`, from `exp/97-crumbs-bank@c3110c5`
= the slot 80 candidate's compressor c94d7a2 + slot 97's guarded patches), code `harness/slot107/`, runs
`$HP_RUNS/107-minscale/`, builds `$HP_WORK/builds/107-*`. CPU only, account berzelius-2026-371, **cap 30 core-h**.
Source: slot 106's J038 gate (exp/106-qat-gates@c9e95db; zero-shot PyTorch min-scale −0.00123 bits/token on b80w_fin,
−0.00105 on the slot 99 model; mlp.down −0.00086 and attention out-proj −0.00033 carry it)._

## Question
Does the gain of `s_t = min(s_static, max|x_t|/127)` per row (token vector, per block) at the int8 activation
quantisers survive in the real engine and coder, at what run-time cost?

## Engine change (compile switch `HP107_MINSCALE`, default 0 = byte-identical program)
In `src/tf1/opt` (model_opt.cpp, qmat_dense.cpp, glue.cpp, attn.cpp), per row: absmax of the float vector that is
quantised, s_t = min(s, absmax/127) (s if absmax = 0), quantise with s_t (same rounding/clamp as today), and multiply
the consuming matvec's output (or the attention weights of that V slot) by ρ = s_t/s. Encoder and decoder run the
same code on the same values, so the coded stream decodes exactly; the container is unchanged (0 B).
* `HP107_MINSCALE=1` (family A): mlp.down input (relu² codes; the fast-weight head reads the same codes with s_t)
  + attention output-projection input (12 KDA + 4 window layers).
* `HP107_MINSCALE=2` (family B): A + softmax values (per-slot V scale folded into the quantised attention weights).
* `HP107_MINSCALE=3` (all practical sites): B + every other matvec input quantiser that is cheap to rescale
  (rms-normed q/k/v/gate/mlp.up/unembedding inputs, gate down inputs, prior, query heads). What is left out is
  listed in the results.

## Steps
1. Implement; default build must give the slot 80 candidate's L1 image byte for byte (comp9 sha256 of `88-l1-cand`).
2. Engine vs reference: `row_ce` (slot 62) built from this tree on a short package slice (whole documents from slot
   106's sample), static vs each variant, per-document bits next to slot 106's PyTorch evaluator (static / min, same
   documents, one document per batch).
3. L1 prefix runs to **35,074,900 B** (7 %, slot 88's stop): b80w_fin container, variants chosen after step 2, plus the
   slot 99 container (b80w_frz2_fin) control and family-A arm; one job, each run on its own physical core.
   Control bytes and instructions for b80w_fin = `88-l1-cand` (deterministic; slot 88/105 runs).
4. Prefix decode of the family-A stream (b80w_fin): must be EXACT.

## Pre-registered conversion and bank line (written before any job)
* Bytes: ΔS = Δpre + Δart × F_bytes (slot 42's `analyze42.py`, article start 19,040,660; central (a); at
  35,074,900 F_bytes = 32.64) + 2 × Δcomp9 (L1 image size difference of the switch, stated as such).
* Hours (reference machine, slot 105's formula): Δh = (ΔI_pre/I_pre)·1.07 h + (ΔI_art/I_art)·49.49 h·κ, κ = 1
  central (user instructions, exact), band up to the same-node cycle ratio ÷ instruction ratio of the slot 99 pair.
* **BANK** (for the next full verification run): ΔS ≤ −25 KB **and** Δh ≤ 0.15 h, prefix decode exact.
  Otherwise **KILL**; if only the family-A variant passes, report it as the bankable one.
* The engine check (step 2) is not a kill line; a variant whose engine ΔCE is less than half the reference's on the
  same documents is investigated before it goes to L1.

## Budget
Builds ≈ 0.3 core-h each; row_ce slice ≈ 1–2 core-h; L1 job 4 runs, `-c 5`, ≈ 3.2 h ≈ 16 core-h; prefix decode
≈ 5 core-h. Total ≤ 30 core-h.

## Log
* 2026-12-23: claimed; pre-registration above pushed before any job.
* 14:15Z check job 18827492 (8 cores): torch arms fine; the row_ce builds lacked the container fingerprint (E207),
  fixed. Rerun on a larger slice: **job 18827528** (8 cores, 17 min), 96 whole documents of slot 106's sample
  (shard 10, ≤ 8,192 rows), 174,881 scored rows, `runs/107-minscale/check2/`.
* Default build is byte-identical: `107-l1-ctl` (job 18827559, rev 421a9c6, HP42 + L1 switches, b80w_fin container)
  comp9 sha256 0586e097…, image 39a70ea6… = slot 88's `88-l1-cand`. (A first build, 18827494, differed by 11 bytes in
  `van_row`: a local pointer in the off-path; the off-path now keeps the original text.) `107-l1-ctl99` (18827560):
  slot 99 container, FNV 0x5602914d9a6f847b (plain FNV-1a-64 of the file, computed by ltbuild.sbatch; it does
  reproduce b80w_fin's 0xa6224bb74648885a).

### Step 2: engine vs PyTorch reference (same 96 documents, `compare107.py`)
| variant | engine Δ bits/token (MS0 1.363310) | PyTorch arm Δ (static 1.363102) | engine − PyTorch |
|---|---:|---:|---:|
| MS1 mlp.down + out-proj | **−0.001039 ± 0.000244** | −0.000968 ± 0.000208 | −0.00007 ± 0.00029 |
| MS2 + softmax V | −0.001068 ± 0.000243 | −0.000873 ± 0.000206 | −0.00020 ± 0.00028 |
| MS3 all but keys | −0.001115 ± 0.000262 | −0.000948 ± 0.000236 | −0.00017 ± 0.00030 |
| (PyTorch, every site) | | −0.001009 ± 0.000210 | |

Engine static vs PyTorch static +0.00021 ± 0.00023 (slot 62: +0.00007). Paired engine increments: MS2 − MS1
−0.000028 ± 0.000102, MS3 − MS1 −0.000076 ± 0.000138 (noise). 98.7 % of rows change by a little (median |Δ| 0.006
bits): per-document Δ correlate weakly (r 0.13–0.24) between engine and PyTorch because both are dominated by
rounding noise; the totals agree. **The engine realises the reference gain.** L1 arms: MS1 (family A) and MS3 (all
practical sites; MS2 dropped: V adds nothing in either evaluator).
* 13:46Z **L1 job 18827705** (node221, cores 2/3/8/9/33, billing 5, limit 3:30): ms1, ms3 (b80w_fin), ctl99, ms1_99
  to 35,074,900, ms1's stream kept for the decode. The node is loaded (load 90–130): at 1.3 h the runs are
  1.26–1.35× slower than slot 88's B1 run of the control, so ms3 may not reach the stop inside the limit.
  **Rule fixed now, before reading any article-section delta:** if a run does not reach the stop, every arm is
  compared at the last common tick that is a multiple of 501,070 (with its own F_bytes), as slot 105's exclusions rule.
  The queued decode (18827766, afterok, limit 3:15) was cancelled: under this load a 35 MB decode would not fit; the
  decode is resubmitted after the job with DSTOP 25,053,500 (6.0 MB of transformer-coded articles).

### Interim (≈ 2 h into job 18827705, P = 21.5 MB): MS1's run time is far over the line
* Article instructions: ms1 **+1.155 %** (ms3 +2.43 %), stable per 1 MB window; same-node cycles ms1_99 vs ctl99
  **+4.6 %**. Δh = 0.58 h at κ = 1 (≈ 2.3 h by cycles) vs the 0.15 h line ⇒ **MS1 and MS3 fail the time line**
  whatever their bytes (ms1 at 21.5 MB: ΔS −48.9 KB, band −61.5…−26.3, F_bytes 264).
* Cause (by construction): min-scale makes small relu² values non-zero, so the sparse mlp.down kernel reads more
  weight columns (more instructions, and more cache misses: cycles rise 4× faster than instructions).
* **New variant MS4 (designed after this interim, so post hoc):** MS1, but the mlp.down codes keep the static
  zero set (an entry that rounds to 0 at s stays 0; the others use s_t), so the sparse kernel reads the same columns.
  Engine check on the same 96 documents (job 18828977, `runs/107-minscale/check3/`): engine **−0.000819 ± 0.000233**
  (MS1 −0.001039; MS4 − MS1 +0.00022 ± 0.00015); PyTorch arm −0.000623 ± 0.000201 (`minz@mlp.down` alone −0.000234,
  `min@mlp.down` alone −0.000694, `min@out-proj` alone +0.00005 ± 0.00025).
* **MS4 pre-registration (before its L1 run):** one run of `107-l1-ms4` (b80w_fin) to **30,064,200** with its stream
  kept, control = slot 88's B1 (exact bytes, instructions); prefix decode of that stream to 21,546,010.
  Same conversion and the same BANK line (ΔS ≤ −25 KB central (a) at P = 30,064,200, F_bytes 48.98, incl. 2 × Δcomp9;
  Δh ≤ 0.15 h at κ = 1; decode exact). MS1/ms1_99 are read at the same P. To stay inside the 30 core-h cap,
  job 18827705 is cancelled once every arm has passed 30,064,200.

### MS5 = MS4 in fused kernels (pre-registered before its L1 run)
* `HP107_MINSCALE=5`: MS4's arithmetic, fused (row max in the mlp.up epilogue, one pass for the relu² codes with the
  static-zero test as a threshold compare, ratio as an fma in the mlp.down / out-proj epilogues).
  Check job 18830144 (`runs/107-minscale/check5/`, 96 documents, 174,881 rows, `perf stat` user instructions):
  MS5 per-row bits **bit-identical to MS4** (`cmp` of rowbits.f32); instructions vs MS0: MS4 **+1.674 %**,
  MS5 **+0.478 %** (cycles too noisy on a shared node to use).
* Run: `107-l1-ms5` (b80w_fin), one arm, -c 2, to **22,047,080** (3.0 MB of articles; the per-1 MB article instruction
  deltas of MS1 were flat at 1.07–1.24 %, so 3 MB fixes the rate). Its bytes must equal MS4's at every common tick.
  Δh = ΔIpre/Ipre · 1.07 h + ΔIart/Iart · 49.49 h at κ = 1 vs B1. ΔS is taken from MS4's run (same bytes).
  BANK as before: ΔS ≤ −25 KB **and** Δh ≤ 0.15 h. Then a prefix decode of the MS5 stream to 10,021,400
  (every min-scale code path runs on every token; the cap does not allow a longer one).

### MS4 / MS5 results (before MS6)
* **MS4** (job 18829043, `runs/107-minscale/p2/ms4`, to 30,064,200): ΔS **−48.8 KB** [band −61.4, −32.2] (dB_pre −404,
  dB_art −1,020, 2 × +757 B program); article instructions **+1.137 %**, pre +0.801 % ⇒ Δh **+0.571 h**. Same bytes as
  MS1 (−49.0 KB): keeping the static zero set costs nothing on the coder (the engine check's −20 % was noise), but the
  unfused arithmetic costs as much as MS1's extra columns. Fails the time line.
* **MS5** (job 18830229, `p3/ms5`, to 22,047,080): output bytes **equal to MS4's at all 441 common ticks** (the last
  row of a stopped run carries the +1 B final flush); article instructions **+0.320 %** (per 1 MB +0.31/+0.31/+0.34),
  pre +0.260 % ⇒ Δh **+0.161 h** at κ = 1: fails the 0.15 h line by 0.011 h. ΔS = MS4's −48.8 KB (program +1,057 B
  instead of +757: −0.6 KB less, ΔS −48.2 KB).
* Row-fixture instructions map onto L1 article instructions with one factor: MS4 1.674 % → 1.137 % (0.679), MS5
  0.478 % → 0.320 % (0.669).

### MS6 (pre-registered before its L1 run)
* `HP107_MINSCALE=6` = MS5 with relu and the static-zero test as one mask on the mlp.up output, y > Y (Y = the largest
  float with fl(Y²) ≤ T, T the largest with fl(T/s) ≤ 0.5; per layer at arena build). Check job 18831698
  (`check6/`): per-row bits **bit-identical to MS5**; row-fixture instructions vs MS0 **+0.356 %** (MS5 +0.478 %).
  Projection with the factor 0.67: articles ≈ +0.24 %, Δh ≈ 0.12 h.
* Run: `107-l1-ms6` (b80w_fin), one arm, **-c 1**, to 22,047,080 (same P as MS5). Its bytes must equal MS5's at every
  tick; Δh as MS5. BANK if Δh ≤ 0.15 h (bytes: MS4's ΔS with MS6's program size). No separate decode: the codes are
  bit-identical to MS5's (every tick's bytes equal), whose stream decode is job 18830230.

### MS6 result and verdict
* **MS6** (job 18831722, `p4/ms6`, -c 1, to 22,047,080): bytes **equal to MS4/MS5 at all 441 common ticks**;
  article instructions **+0.231 %** (per 1 MB +0.22/+0.23/+0.25), pre +0.203 % ⇒ **Δh +0.117 h** (κ = 1; with the
  slot 99 same-node κ band 1.017: +0.119 h). comp9 3,769,777 (+1,176 B).
* ΔS (MS4's run to 30,064,200, MS6's program): **−48.0 KB** central (a), band −60.6 … −31.4, (b) −42.7 KB.
* Prefix decode of the MS5 stream (job 18830230) to 10,021,400: **EXACT** (sha256 8b7caa37…; MS5 = MS6 codes).
* **Verdict: BANK MS6** (ΔS −48.0 KB ≤ −25 KB, Δh 0.117 h ≤ 0.15 h, decode exact). **KILL** MS1 (+0.56 h), MS3
  (+1.20 h); MS4 (+0.57 h) and MS5 (+0.161 h) superseded. MS1 on the slot 99 container: −40.4 KB at +0.56 h.
* Compute: 28.66 core-h of the 30 (20 jobs, sacct), plus ≈ 0.1 core-h of `perf` profiling on the login node.
  The two `check107` jobs with SKIP_TORCH=1 end FAILED only because the final `tail torch.log` has no file; their
  outputs are complete.
