# Slot 108: the skip-path floor stage keeps the gate's own probability (`HP108_FLOOR`): PASS, ≈ −6 KB

_2026-12-23. Branch `exp/108-skip-floor`. Pre-registration: `board/slots/108-skip-floor.md` (commit 0f9bdd8, pushed
before any job). Idea: slot 104's side finding (`docs/notes/104-skip-path.md` §3–4, exp/104-skip-path). Runs are in
`$HP_RUNS/108-floor/{p1,rt}` and builds in `$HP_WORK/builds/108-l1-f2`. Scripts: `harness/slot108/{par.sbatch,
rt.sbatch,dec108.sbatch,analyze108.py}`._

## Answer
* **PASS by the pre-registered line.** At 6 % of the coder stream (P = 30,064,200), the arm codes **84 B less** than
  the candidate: 4,957,163 vs 4,957,247 B. The line was ≥ 56 B (prefix-scaled 1 KB).
* **Decodable.** A prefix round trip with the arm binary (real `-e` path to stream byte 2,505,350, then the
  decompressor path) gives **roundtrip=EXACT**.
* **Cost.** No measurable time: instructions +0.0017 % at P, and cycles on the same node −0.4 % (noise). Program:
  comp9 **+165 B**.
* **Full-stream projection** (not decisive), pass-through 1.0. The coded bytes already include the SEMCACHE/Treff
  end stages, so coder bytes equal S bytes:
  * Coded: **−6.3 KB** (band −7.8 … −4.2).
  * With the program (+2 × 165 B, slot 105's convention): **ΔS ≈ −5.9 KB** (band −7.5 … −3.9).
  * The per-MB article gain shrinks a little along the window, and slot 104 found less gain later in the stream.
    So the honest range is **≈ −2 … −6 KB**, central about −4 to −6.
* **Recommendation: bundle `-DHP108_FLOOR=1` into the next verification run.** It costs zero time, the round trip
  is exact, and the switch is compile-time.

## The change (`compressor/src/floor_stage.h`, only the skip branch of `Stage::P32`/`Update`)
* qz = 2^32/(1 + e^|z|) is the gate's own error probability. It comes from a 1024-entry table: |z| − 7 in steps of
  1/64, valued at the step centre, clamped at |z| = 23, ≥ 1.
  * The constructor fills the table with integer arithmetic only: a Q64 recursion t ← t·e^(−1/64), then
    qz = (t − t²) >> 32. No libm, no division.
  * Entries match the exact formula to < 0.1 % (to < 1 % where qz < 100 units).
* 32 cells (side × bit position × metablock). Each holds k (errors), E = Σ qz and n.
  * err = qz·(k + 8)/(E·2^-32 + 8), in u64 as `((qz·(k+8)) << 16) / ((E + 8·2^32) >> 16)`, clamped to
    [1, 2^31].
  * k, E and n halve at n = 2^22.
  * An empty cell codes with qz itself.
* Mixer-path bits are unchanged (kFMax = 0). P32 and Update stay noinline, so the PGO profiles of Encode/Decode stay
  valid. P32, Update and the Stage constructor themselves lose their profile entries: they move from .text.hot to
  .text, with no measurable instruction change.
* A first version with u128 division cost +284 B of comp9 (build 18828891). Its twins were cancelled after 2 min,
  still in preprocessing. The measured u64 version costs +165 B: code +110 (P32), +105 (Update), +113 (constructor)
  B uncompressed.

## Measurement (job 18828984, node222, cores 0 and 12, siblings idle, 2:22 h, both runs reached the stop)
**ctl check:** at all 601 common ticks, ctl's byte counts are identical to all eight of slot 88's `88-l1-cand` runs.
The one "mismatch" the script reports is the post-flush `f` line at the stop, which is +1 byte by construction.
Instruction counts are within 0.0012 % of slot 88.

| | ctl (88-l1-cand) | F (108-l1-f2) | Δ |
|---|---:|---:|---:|
| coded bytes at 19,040,660 (end of the pre-article block) | | | **+45** |
| coded bytes at 30,064,200 (6 %) | 4,957,247 | 4,957,163 | **−84** |
| article part (19.04–30.06 MB) | | | **−129** |
| user instructions at P | 6.65101e13 | 6.65113e13 | +0.0017 % |
| cycles at P (same node, twins) | 2.8934e13 | 2.8826e13 | −0.38 % |
| peak tree RSS | 10,259,820 kB | 10,255,952 kB | |
| comp9 | 3,768,601 | 3,768,766 | +165 |

* Per 1 MB article window (B): −15 −14 −13 −12 −9 −15 −9 −13 −11 −8 −10. It is negative in every window, at about
  −12 B/MB on average, drifting from −14 to −10.
* Pre-article block, cumulative (B, every 2 MB): +4 +15 +21 +31 +50 +65 +79 +77 +56 → +45 at 19.04 MB.
  * The new estimator loses on the structured head of the stream (0–14 MB).
  * It starts gaining once text-like content appears (14–19 MB).
  * The old per-0.25-|z| cells fit the head's error profile better. Slot 104 only measured article slices.
* Projection (slot 105's `analyze105` factors, `02-report/stream_rate.tsv`):
  * ΔS = Δpre + Δart × F_bytes (48.98) = −6.27 KB.
  * With F_stream (43.73): −5.6 KB.
  * Band (±25 %): −7.84 … −4.20 KB.
  * This assumes the 19–30 MB article rate holds for the whole stream. Slot 104's 50–75 MB slice showed ≈ 4× less
    gain per MB than its 19–25 MB slice: 3.7 vs 15 B/MB, while we measured 12 here. If the rate falls that way,
    the full-stream value is nearer −2 to −3 KB. Both ends are a gain.

### θ footnote
The slot file computed θ with 89.19 MB (S − comp9). `02-report/stream_rate.tsv` puts the full coded stream at
85.4 MB, which is S − 2 × comp9. With 85.4 MB, θ = 58 B instead of 56. The verdict is the same: −84 ≤ −58.

## Decodability (jobs 18828985 + 18829314)
* `rt.sbatch` encode (F binary, real `-e` path, L1_STOP 2,505,350): 847,876 coded B, 241 s of coding.
* Its decode step ran to the stop with exit 0. It could not compare, though: this base's `ltrun.sbatch` expects
  `.input_decomp.cmix.temp`, but the decoder writes `.cmix.temp`. Slot 107 hit the same naming issue.
* Decode rerun with `dec108.sbatch` (copy of slot 107's dec107): decoded 2,505,351 B, sha256 ae73c465…, identical
  to the encoder's coder input, **roundtrip=EXACT**.
* The prefix is the metadata head, where skip bits are frequent (the twins show the arm already differs from ctl
  by 2.5 MB), so it exercises the table and the estimator. The halving at n = 2^22 per cell is probably not
  reached in 2.5 MB. Its code path is three shifts, and the verification run will cover it.

## Compute
Builds 18828891 + 18828983 (2 × 2 cores × 7.2 min = 0.48 core-h); cancelled 18828897/18828898 (0.15); twins 18828984
(2 × 2.37 h = 4.75); round trip 18828985 (0.41); decode 18829314 (0.14). **Total 5.9 core-h ≈ 0.37 GPU-h eq**
(cap 8). GPU 0.

## For the lead
* Bundle: build with `-DHP108_FLOOR=1`. Source: `compressor/src/floor_stage.h` on this branch, a self-contained
  `#if` block, off by default. It applies cleanly on c94d7a2 and touches nothing else.
* A full verification run also checks the round trip over the whole stream, including halving.
* Optional, small: keep the old estimator in the pre-article head. That would recover up to the +45 B lost there,
  ≈ 0.05 KB, so it is not worth a run on its own.
