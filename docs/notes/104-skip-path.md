# Slot 104 — skip-path floor contexts (J126): killed; a side lead on the floor stage's prior

Data: slot 45's wide per-bit dumps (p2l2x20 container; `l1_dump.h` with `-DL1_DUMP_WIDE=1`, 96 B per coded bit),
primary slice 50.0–75.16 MB (job 18454882, 177.3 M records), second slice 18.93–25.05 MB (job 18456313, 42.9 M).
Skip bits = flags b0 (adaptive-depth skip) and not b1 (byte-mixer override). Scripts `harness/slot104/skip_screen.py`
(pre-registered screen) and `skip_gate.py` (follow-up diagnostic). Jobs 18826801 (screen, 13.5 min), 18827066
(diagnostic, out of memory at 16 GB, 3 min), 18827076 (diagnostic, 4.8 min). Total ≈ 0.35 CPU core-h, no GPU.
Outputs `$HP_RUNS/104-skip-path/{screen,gate}_*.json`.

## 1. The swarm's numbers, checked

| | 50–75 MB (primary) | 18.9–25 MB | swarm / slot 45 |
|---|---:|---:|---:|
| coded bits in slice | 177.3 M | 42.9 M | |
| skip bits | 85.4 M (**48.2 %**) | 26.4 M (61.5 %) | 61 % |
| skip-path cost | 146,734 bits (**0.391 %** of coded cost) | 40,096 bits (0.613 %) | 0.65 % |
| errors (bit ≠ predicted side) | 11,454 (rate 1.34e-4) | 3,104 (1.18e-4) | 1.1e-4 |
| bits per error | 11.25 | 11.44 | 13.2 |
| errors' share of skip cost | 87.8 % | 88.6 % | ≈ 90 % |

The swarm's 61 % / 0.65 % came from the early slice; later in the stream the skip path codes fewer bits and costs
less. Full-stream skip cost ≈ 0.39–0.61 % of 85.8 MB ≈ **335–525 KB** (not 0.55 MB), with ≈ 220–250 k errors over the
stream (455–507 per MB). The kill line (3 % of skip cost) is therefore **≈ 10–16 KB**.

## 2. Pre-registered screen: contexts on the final's error rate — **killed**

Model: q' = min(q · r_cell, 0.5), q = the dumped final's probability of the other side (so the floor stage and the
SEMCACHE/Treff end stages are included), r_cell = (k + a)/(E + a), 2-fold cross-fit on alternate 1 MB blocks,
a ∈ {2, 8, 32}. Features: agr3 (tf/fxcm/PPMd on the skip side), match (none/agree/disagree), agr4, side-signed tf
bucket, previous-byte cost, coded bits since the last > 4-bit bit, previous-byte class (word start), cost so far in
the byte. base = side × bit position × |final| bin (4).

| | 50–75 MB | 18.9–25 MB |
|---|---:|---:|
| arm0 (base cells only, static recalibration of the final) | −0.312 % | −1.088 % |
| best two-feature arm (base + agr3 + tfs, both slices) | −0.367 % | −1.683 % |
| **G = feature-attributable part (pre-registered metric)** | **0.055 %** (± 0.034, 1-MB blocks) | **0.595 %** (± 0.32) |
| best single feature (base + tfs) | −0.377 % | −1.727 % |
| best arm without base cells | −0.095 % (wst + curc) | −0.40 % (tfs + curc) |
| prequential, best arm / arm0 | −0.314 % / −0.265 % | −1.659 % / −1.111 % |
| kill line | 3 % | 3 % |

**Verdict: kill.** G is 55× below the line on the pre-registered slice and 5× below on the thin early slice. In KB:
G ≈ 0.2–3 KB on the full stream; even the whole best arm including arm0's recalibration is 1.2–9 KB.

Why: the errors are concentrated (tf bucket 2..6 holds 40 % of skip bits but 93 % of errors; 'curc ≥ 0.01 bit'
holds 33 % of bits and 44 % of errors), but the final already knows it. Per feature value, errors / expected errors
(k/E, global 0.93 / 0.98) stays within 0.73–1.28 on every value holding ≥ 1 % of bits except the tf bucket
(0.55–1.65), which is why tf is the only feature that helps at all: the gate's logistic already uses tf, PPMd and fxcm
linearly, and the |z| bins carry the rest. Previous-byte cost, bits since a surprise and word start move k/E by
≤ ±15 % on cells holding a few % of errors — nothing for a context to collect. (Self-removal after surprises, as the
red team predicted: only 1–2 % of skip bits fall within 8 coded bits of a > 4-bit bit.)

## 3. Side finding (diagnostic, not pre-registered): the floor stage's prior loses to the gate's own probability

Costs on skip bits (bits):

| | 50–75 MB | 18.9–25 MB |
|---|---:|---:|
| gate logistic, continuous (`bz`, unquantised) | 146,298 | 39,462 |
| gate at the coder's 16 bits, **no floor stage** (p16 = 1 + 65534 p) | 146,898 | 39,687 |
| floor stage output (pfloor, deployed) | 146,971 (+0.05 % vs no floor) | 40,536 (**+2.1 %** vs no floor) |
| final, after the SEMCACHE/Treff end stages | 146,734 | 40,096 |
| **floor stage with the gate's continuous p as prior** (cells side × bit position, a = 8, prequential from an empty table) | 145,994 (−0.664 % vs pfloor) | 39,180 (−3.345 %) |
| the same, cross-fitted | 145,965 | 39,168 |
| the same with |z| cells of 0.25 / 1.0 / 2.0 (best a, prequential) | 146,100 / 146,009 / 145,985 | 39,285 / 39,221 / 39,182 |

* On skip bits the deployed floor stage is no better than no floor stage at all (+0.05 % and +2.1 %), consistent with
  slot 45's "floor stage ±0" on live bits. Its estimate (k·2^32 + C·f·2^16)/(n + C) per 0.25-|z| cell throws away
  the gate's within-cell probability (f is the 16-bit-quantised gate, which saturates at |z| ≈ 11.1) and then pays
  count regret on cells with few errors; most of the loss is on the error bits.
* Keeping the gate's continuous probability and learning only one ratio per side × bit position recovers it all and
  more. Finer |z| cells only add regret (0.25 steps worst).
* Value, assuming the end stages' own deltas stay as they are (Treff learns on logit(p32) and will re-adapt): −0.50 %
  (primary) to −2.28 % (early) of skip cost vs the final = 740 / 916 bits per slice = 3.7–18.7 B per MB of stream →
  **≈ 2–10 KB on the full stream**, zero bytes, zero time.

## 4. If the lead wants the side finding: exact C change and check (not built)

`floor_stage::Stage::P32` already receives the gate logit z for skip bits. Change only its skip branch:
* qz = error probability of the gate in 2^-32 units from a fixed table (|z| − 7 in 1/64 steps, clamped at the top,
  ≥ 1), so encoder and decoder agree without libm (`exp` in the coder path would be a portability hazard).
* cell = side × bit position (× metablock, as today); state k (errors, u32), E (sum of qz, u64), n.
* err = qz · (k + a) / (E·2^-32 + a), a = 8, computed as (u128)qz · ((k + a) << 32) / (E + (a << 32)), clamped to
  [1, 2^31]; Update: k += (bit != side), E += qz, n += 1, halve k and E at n = 2^22.
* Mixer-path cells unchanged (kFMax = 0 already). Keep P32/Update noinline (PGO note in the header).
* Check: an L1 prefix run (to ~6 %, ≈ 5 core-h) against the current candidate; pass if the coded size drops by ≥ the
  prefix-scaled 1 KB, then ride the next verification run. Kill if the prefix gain is ≤ 0.
