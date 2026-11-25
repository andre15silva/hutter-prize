# Slot 68 (fresh explorer): does extra bf16 training survive QAT? (training frontier, curriculum, data order)

Branch `exp/68-train-frontier` (worktree `$HP_WORK/wt/68`), code `harness/slot68/` (arm68.sh = slot 66's arm66.sh@8e8df97
with its own paths and a watcher sidecar; r68.py analysis). Runs `$HP_WORK/runs/68-rtrain/`. GPU 2.76 A100-h (jobs
18482048–53, account 2026-259). CPU ≈ 0.

## What and why
Offline compute is free in S. If the shipped int4 model still improved with more bf16 training, then longer training, a
curriculum or a better data order would be worth bytes at zero shipped cost. The idea was killed by reading
(slot 67, F3) on a single number: a better bf16 parent survives QAT at ≈ 20 % (slot 04: parent2 vs recovery parent,
Δbf16 −0.0027 → Δint4 −0.00053 at matched bytes, the size of run-to-run noise). This slot measures that retention for a
clean training-length change.

## How
Slot 33's from-scratch ctl parents on rungs k40 / k20 (one constant-LR trunk, cooled over 32 epochs at E = 16/32/64/128),
each QAT'd with slot 66's ladder recipe (c1 size term, 12 epochs, λ per stored bit as p2l2x20: k40 2.11e-7, k20 1.07e-7),
baked and evaluated strict in-sample on every scored position. r = ΔCE_int4 / ΔCE_bf16 between adjacent E; r_S = the same
with the int4 side converted at the rung S-proxy (0.765·ΔCE·T/8 + 2·Δbytes). Kill line pre-registered in board/log.md
(2026-11-25T18:00Z).

## Numbers
| rung | E | bf16 | int4 | QAT gap | KT bytes |
|---|---:|---:|---:|---:|---:|
| k40 | 16 | 2.09106 | 2.09012 | −0.0009 | 124,929 |
| k40 | 32 | 2.00822 | 2.01908 | +0.0109 | 125,773 |
| k40 | 64 | 1.94724 | 1.97056 | +0.0233 | 126,476 (slot 66's arm) |
| k40 | 128 | 1.90841 | 1.94194 | +0.0335 | 126,847 |
| k20 | 32 | 1.87351 | 1.89557 | +0.0221 | 227,242 |
| k20 | 64 | 1.83524 | 1.86516 | +0.0299 | 227,922 |
| k20 | 128 | 1.81027 | 1.84805 | +0.0378 | 229,738 |

| pair | k40 r / r_S | k20 r / r_S |
|---|---|---|
| 16→32 | 0.858 / 0.840 | – |
| 32→64 | 0.796 / 0.776 | 0.795 / 0.780 |
| 64→128 | **0.737 / 0.721** | **0.685 / 0.624** |
| line in log2 E at E = 1024 | 0.53 / 0.52 | 0.31 / 0.09 |

Verdict against the pre-registered lines: **weak** (c64→c128 above 0.6 on both rungs, but k20's extrapolation to E = 1024
is below 0.5; not below 0.35 on both rungs). No GPU request.

## Reading
* The QAT gap grows about linearly in log E (+0.011 per doubling at k40, +0.008 at k20). Extra epochs buy mostly memorised
  detail that int4 at ≈ 3.6 bits/weight does not keep. Extrapolated to E ≈ 1024, the rung gaps (0.068 / 0.062) match the full
  model's measured gap (0.069, parent2 → p2l2x20). That supports this picture. Slot 04's ≈ 20 % at full scale is consistent
  with the rung extrapolations (0.09–0.53).
* Value of one more doubling of full-scale bf16 training (≈ 1,000 epochs, ≈ 500 A100-h + a 20-epoch QAT):
  s_FP 0.01–0.02 bits/token × r 0.1–0.5 × 47 MB ≈ 0.05–0.47 MB, central ≈ 0.2 MB, ≈ 0.4 KB of S per GPU-h.
  A curriculum or data-order change would have to be worth more than a doubling of compute to reach 0.3 MB, and the same
  falling r would tax its gain. **Family closed below the bar.**

## Other families considered (all < 0.3 MB on paper; board/log.md 18:20Z and 21:50Z)
* F2 judge machine / ISA ("≈ 5 h unused"): time × T varies by machine, but the matmuls are L3-bandwidth-bound and freed
  hours need a buyer (≤ 40 KB/h): ≈ 0.2 MB at best, and we do not choose the committee's machine.
* F3 supply side of the 49.2 h: every measured component sells hours at ≥ ≈ 70 KB/h (slots 02, 10, 21), and the best
  zero-byte buyer pays ≤ 40 KB/h, so no swap pays.
* F4 train/coder context mismatch: none (slot 55 read the loader; slot 62 measured ≤ 2e-4 bits/token).
* F5 raw-text CM view next to the transformer: the CM side is ≈ 3.3 % of article bits, and new CM views measured ≈ 0 (17, 54).
* F6 second zero-byte online neural model: in the ≤ 40 KB/h buyer class.
* F7 weight averaging / LR tail: slot 40 measured +65…+124 KB.

## What would reopen it
A quantiser that keeps memorised detail (r near 1 at large E) would make training length worth ≈ 0.5–1 MB per doubling.
The rung QAT gap trend (above) is a cheap screen for that: at a fixed rung, the slope of gap vs log E.
