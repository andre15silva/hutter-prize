# Slot 110: 10 % gates (CPU) — five cheap checks from the 10 %-target idea swarm (slot 109)

_Branch `exp/110-ten-pct-gates` (worktree `$HP_WORK/wt/110`, from `main@b0926e7`). Runs `$HP_RUNS/110-gates/`.
CPU only, account berzelius-2026-371, cap 10 core-h, no GPU. Source: `docs/notes/109-ten-percent-swarm/`
(README §3, triage.json "deep" entries T008, T039, T036, T106, T041, T103, T092). Notes:
`docs/notes/110-ten-pct-gates.md`._

Context: the one live 10 % question is whether low-bit (ternary / 2-bit) models trained from scratch lose much less
than the warm-started int4 tests say (harshness h ≈ 1.9). These gates are the cheap checks that can close parts of
that question, or the weaker stream-memory question, before the January T040 rungs (25–35 GPU-h).

Every gate carries two lines: an **award-scale** line (does it matter for the 1 % award, ≈ 0.5 MB) and a
**10 %-scale** line (could it be part of an ≈ 9 MB route). Written before any job (pushed in the first commit).

## Gate 1 — T039/T008: LUT-kernel microbenchmark (CPU, sbatch, ≈ 2–4 core-h)

* **Kernels.** Reference = the shipped engine kernels of the slot 80 candidate tree (`compressor/src/tf1/opt`,
  included unchanged): mlp.up = `qgemv_i32` on the unpacked int8 G8 arena; mlp.down = `qsparse4_i32` on int4 nibble
  columns with the index list of the nonzero relu² inputs. Low-bit kernels written for this slot (AVX2, one thread):
  2-bit packed decode + `vpmaddubsw` (codes as the unsigned operand, exact correction), a 4-bit-index LUT over
  pairs of weights (2-bit or ternary, exact int16 tables via lo/hi `vpshufb`), a ternary sign-symmetric LUT over
  triples (bitnet.cpp TL2 style, 5 bits / 3 weights), and a 2-bit packed column gather for the sparse down
  projection. Every kernel's int32 outputs are checked equal to a scalar reference on every layer before timing.
* **Shapes.** d_mlp = 2770 (the swarm's 2.7× MLP): up 2770×192 (dense input), down 192×2770 with the inputs 14 %
  nonzero (today's measured density); 16 layers with distinct weights, one token at a time, layers in sequence (the
  in-situ cache regime). d_mlp = 1024 as calibration against slot 49's in-situ numbers.
* **Conditions.** (a) alone; (b) 1 MiB/token of cache pollution (stand-in for the rest of the coder, slot 49);
  (c) (b) plus an L3 co-tenant process on another core of the same L3 domain streaming through 2× the L3 size.
  Configurations are interleaved in rounds on the same tokens; the ratio is taken per round, median reported.
* **Metric.** r = (time of the shipped int4 path) / (time of the best low-bit kernel), per format (2-bit, ternary),
  for the MLP pair (up + down, 16 layers) at equal shape = weights per second ratio. Up and down also reported apart.
  **Verdict uses r_min = the smallest r over the three conditions.**
* **10 %-scale line (swarm):** r_min < 1.5 ⇒ the low-bit-wide family is closed; 1.5 ≤ r_min < 1.8 ⇒ closed as a
  capacity route, alive only as a bytes-only (equal-N) question; 1.8 ≤ r_min < 2.5 ⇒ bytes-only, any width must be
  bought with CPU-stack hours; **r_min ≥ 2.5 ⇒ alive** (a 2.5–3× wider low-bit model can fit the hours).
* **Award-scale line:** r_min ≥ 1.5 keeps a modest-width low-bit model (≈ 1.3–1.5× params at equal hours) alive
  for the award; r_min < 1.5 ⇒ low-bit buys no width at the award scale either (only the equal-N bytes question,
  T040's, remains).

## Gate 2 — T036/T039/T106: paper certificate (0 compute)

* Tabulate ΔS(m, β, b, pass-through) with decode hours: m = parameter multiplier (1–4×), β = 0.07–0.20 bits/token
  per e-fold, b = stored bits/weight (int4 ≈ 3.2 container, 2-bit, ternary ≈ 1.3–1.6), pass-through 0.51 / 0.765;
  hours from slot 28's +46 s per MLP unit divided by gate 1's measured kernel ratio; the low-bit CE penalty
  eps_b(b) fitted from the existing full-scale QAT arms (notes 04/28, 51, 89: l1/l2/l3x20, p2l15x/p2l2x20/p2l26x,
  s51q3, s51t1).
* Frontier rerun with copies = 1 (weights paid once) as a sensitivity check only (rules forbid it, T013).
* **10 %-scale line (swarm):** close dense capacity if **no cell that fits the time budget (≤ 53.5 h rule, today
  52.1 h) clears +2 MB** (ΔS ≤ −2 MB) at copies = 2.
* **Award-scale line:** close dense capacity for the award too if no time-feasible cell clears +0.5 MB at copies = 2.

## Gate 3 — T041 step 0: retention table (0 compute)

* Every past small-rung (or fine-tune / bf16) prediction vs its measured full-scale (post-QAT where available)
  outcome: wd0 (slot 44), slots 33, 44, 46, 68, and any other pairs found in board/slots. Retention = realised /
  predicted gain (same units).
* **10 %-scale line (swarm):** median retention < 0.25 ⇒ the architecture-search route (T041) is cancelled and every
  rung kill line must be widened by ≈ 1/retention.
* **Award-scale line:** median retention < 0.10 ⇒ rung screening is unusable even for award-scale (≈ 0.3–0.5 MB)
  redesigns; 0.10–0.25 ⇒ usable for award-scale screens only with lines widened by 1/retention.

## Gate 4 — T103 stage 0: prefix-support bit mass (CPU, sbatch, ≈ 3 core-h)

* Input: the existing per-stream-byte final-coder dumps (slot 09: first 49.6 MB of the stream, job 18364229;
  slot 43: to 19.8 %, `runs/43-replay/dump`). Rows = words / entities / numbers of the stream. Strictly causal
  inverted index over earlier documents in coding order; keys = rare words, link targets, numbers; top-2 earlier
  neighbour documents by rare-key overlap. A row is tagged "non-verbatim prefix-supported" if its word / entity has
  document frequency < 1e-5 (per the T103 entry; the realised threshold is reported) and appears in those
  neighbours, and it is not inside a match of length ≥ 8. Sum the final-coder bits of tagged rows; extrapolate to
  the full stream by zone.
* **10 %-scale line (swarm):** total < 4 MB ⇒ kill all retrieval ideas (T024/T025/T026/T027/T103 cluster);
  4–8 MB inconclusive (stage 1 meter only); ≥ 8 MB alive (red team's "would change my mind" level).
* **Award-scale line:** total < 1 MB ⇒ retrieval cannot reach 0.5 MB even at 50 % recovery: kill for the award too.

## Gate 5 — T092 pre-screen (≈ 0.5 core-h)

* Share of the in-sample advantage (held-out minus in-sample bits, slot 67's rung pair) that falls in the 32 tokens
  after a resolved link mention.
* **10 %-scale line (swarm):** < 25 % ⇒ kill; ≥ 40 % needed to justify the oracle run (4–8 GPU-h).
* **Award-scale line:** < 20 % ⇒ kill for the award (share × ≈ 0.1 bits/token × 50 % recovery × 46.6 MB < 0.5 MB).
* Feasibility check first: if no per-row in-sample / held-out dump exists and it would need GPU, skip and say so.

## Status (2026-12-24): done. Notes: `docs/notes/110-ten-pct-gates.md`; results `results/110/`
| gate | number | line (10 % / award) | verdict |
|---|---|---|---|
| 1 kernels | r_min 1.28 (2-bit), 1.32 (ternary); lossy int8-table bound 1.58–1.71 | < 1.5 / < 1.5 | **closed** both |
| 2 certificate | best feasible ΔS at measured harshness −0.36 MB (generous corner); −2 MB needs κ ≤ 0.20–0.35, −0.5 MB κ ≤ 0.46–0.92 | no cell ≤ −2 / ≤ −0.5 MB | **closed** both (at measured harshness) |
| 3 retention | decisive slice (rung/bf16 gain → full post-QAT S) median ≈ 0.13–0.15 (wd0 0.17–0.32, QN −0.97, class B 0.13); bf16 losses 0.8–1.4 | < 0.25 / 0.10–0.25 | **T041 cancelled**; award: widen rung lines ≈ 6–8× |
| 4 T103 bit mass | 0.05–0.12 MB full stream at df ≤ 2 (3.4 MB even at df ≤ 100) | < 4 MB / < 1 MB | **closed** both |
| 5 T092 | not run: no per-row in/held dump; needs ≈ 0.1 GPU-h (spec in the note) | < 25 % / < 20 % | **skipped** |

T040 (January, 25–35 GPU-h): do not run as planned. Wide arms are closed by time (gate 1); only an equal-N harshness
pair (≈ 6–10 GPU-h, kill if κ_scratch > 0.7) keeps any award-scale value.
Jobs 18859291, 18859339, 18859359: 0.21 core-h, no GPU.
