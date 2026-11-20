# Slot 11, round 3: larger offline-trained final-stage networks (BITLSTM and kin) — negative

Lead's request: price an offline-trained bigger final stage (weights count twice, run time at 85 KB/h), falsify on a
slice first, fold in int8 BITLSTM weights. Slot 06 only scaled BITLSTM's *online* learning; nothing here repeats it.

## 1. Price of width (measured time + upstream's measured gain)
* **Forward time per bit**, the entry's own AVX2 kernels (`harness/explore11/bitl_bench.cpp`, copied from
  `src/bit_head.cpp`; job 18375025, EPYC 9534 = Zen 4, one core): 16 cells 272 ns, 24 423, **32 591**, 48 1,022,
  64 1,629 ns. Over the 1,694,239,343 bits BITLSTM sees: 0.13 / 0.20 / **0.28** / 0.48 / 0.77 h. The cost is
  quadratic in cells (8·C² recurrent MACs dominate). 32 → 48 cells: +0.20 h on Zen 4 (≈ +0.24 h on the Zen 3 test
  machine) = **17-21 KB of S** at 85 KB/h for both text zones, ~10-13 KB for text 1 alone.
* **Gain**: upstream measured 48 vs 32 cells in text 1 at -28 KB in training, -11 KB of S after the weights
  (README section 6). With the time: net **0 to +2 KB worse**. 64 cells: +0.49-0.59 h (42-50 KB) plus ~+35 KB of
  weights for an in-sample gain that would have to exceed ~85 KB: dead.
* **int8 / fewer mantissa bits**: the shipped sets already sit at 3-4 mantissa bits (bfloat16 rounded, ~7.4 bits
  per live value after packing). Replaying the shipped text-1 set on the slice below: k4 (shipped) -30,645 B,
  k3 -28,758, k2 -27,115 on 64.0 M bits, i.e. one mantissa bit less costs ~1.9 KB per 64 M bits (tens of KB on the
  zone without re-tuning; upstream's tuned k3 costs 5.4 KB) for ~1.4 KB fewer bytes per copy. int8 with a row scale has
  about the precision of k3-k4: **<= ~3 KB either way. Not worth its L1 run.**

## 2. Slice falsifier for richer inputs (the cheap-in-time direction)
Inputs cost C·inw MACs, far less than the recurrence, so the live question was whether more information helps:
a wider sketch of the transformer state (128 instead of 32 random-projection values), and as references no sketch
and 48 cells.
* **Trace** (job 18375024, ~4 h, 2 cores): upstream `training/tf/1_dump` TRAIN_MODE 5 (`cmix_trace`) on `-e enwik9`
  with `CMIX_BITL_TRACE_AUX_PROJ=128` (its first 32 columns are the shipped sketch: same RNG stream row by row),
  stopped at 95,027,199 records (7 % of the stream). Store (`harness/explore11/bitl/tb_cut.py`, sketch width from
  `HP11_NHID`; job 18376866): text-1 records [30,991,360, 95,026,176) = 64.0 M bits, 0 packing errors.
* **Training** (jobs 18376867-70; upstream `tb_train.py` on CPU, 8 threads, + `--nhid`): first 80 % (51.2 M bits),
  32 epochs, batch 64, lr 3e-3 → 3e-5, seed of the entry; frozen evaluation on the held-out last 20 % (12.8 M bits,
  base 643,380 B):

| head | values | in-sample Δ (51.2 M bits) | **held-out Δ f32 / k4** (12.8 M bits) |
|---|---:|---:|---:|
| 32 cells, sketch 32 (control) | 2,816* | -25,851 B | **-4,702 / -4,674 B** |
| 32 cells, no sketch | 1,792* | -25,606 | -4,690 / -4,670 |
| 32 cells, sketch 128 | 5,888* | -26,865 | **-4,564 / -4,550 (worse)** |
| 48 cells, sketch 32 | 4,224* | -29,712 | -4,727 / -4,712 (+25 B) |
| shipped text-1 set (trained on all of text 1, in-sample here) | | | -5,807 |

(*value counts as printed by upstream's `tb_eval.py`.) The transformer sketch is worth ~12 B on 12.8 M held-out bits
(nothing), a 4x wider one overfits, and 48 cells add 25 B held-out (≈ 3 KB scaled to the 1.66 G text bits) against
17-21 KB of time and ~17 KB of weights. **No larger or richer head pays.** Weak point: the slice heads see 5 % of
the data upstream's sets see, so capacity is judged on little data; the in-sample column shows what more data
could at most turn into (48 cells: -3.9 KB per 51 M bits in-sample ≈ upstream's -28 KB on the full zone).

## 3. Slot 09's fact (rows where a CPU expert beats the transformer by > 1 bit)
Those rows are picked in hindsight. The causal test from slot 09's exact per-byte dump
(`runs/09-dump10/09-dump/l1_dump.bin`, run 18364229): every expert's probability of the coded byte is 2^-cost, so a
Bayesian / fixed-share mixture over {final, transformer, fxcm, PPMd} is an exact, causal code (bitwise it is the
same mixture with weights updated per bit). `harness/explore11/byte_mix.cpp`, job 18376878, 27 settings (learning
rate 0.25-1, share 1e-4-1e-2, global / match-length / previous-cost contexts), articles 15.5-49.6 MB
(34.1 M bytes, final 5,405,593 B): **best -133 B (-0.002 %)**, most settings worse. The final mixer already
extracts what the experts' outputs offer; the 1-bit gap on those rows is not predictable from them.

## Verdict
Family closed. Width is priced out by its quadratic time; richer transformer-state inputs and byte-level
re-mixing of the experts carry no usable information; lower weight precision saves fewer bytes than it costs.
CPU this round: ~50 core-hours (trace 8, trainings 4 x 8 x ~1 h, replays, benchmarks).
