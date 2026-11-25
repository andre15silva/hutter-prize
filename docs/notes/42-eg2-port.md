# Slot 42: Ex-Girlfriend 2.0's in-limit subset on p2l2x20, measured

_2026-11-25. Code `exp/42-eg2-port` (worktree `$HP_WORK/wt/42`; port 84de769 + mixer fix 83147b0 + half-size switch
c94d7a2; scripts `harness/slot42/`). Runs `$HP_RUNS/42-eg2port/{l1,verify}/`. Pre-registration: `board/log.md`
2026-11-24T14:10Z, with the lead's time-base correction at 16:40Z and the half-size arms added at 2026-11-25T03:00Z.
Credit: the three changes are Ryan Landay's, from **Ex-Girlfriend 2.0** (`github.com/rlanday/ex-girlfriend` at
3748576, **GPL-3.0-only**). This note ports and measures them; it doesn't claim them._

## Answer

| change (marginal, stacked) | ΔS full stream, central [band] | time, reference h | peak RSS vs control | kill line (> −20 KB or < 50 KB/h, memory) |
|---|---:|---:|---:|---|
| #5 BITLSTM no reset | **−8.7 KB** [−11.4, −6.4] | 0 (same instructions) | +3 MB | **survives** |
| #1a SEMCACHE search 16 probes / re-rank 512 | −46.6 KB [−62.1, −34.8] | **+1.8 … +2.3** (instructions), 0 paging | +4 MB | **dies**: 20–26 KB/h |
| #2 layer-12 SEMCACHE, release size | −104.6 KB [−139.6, −78.0] | **+3.0 … +3.9** (instructions) **+1.9 … 2.5** (paging) | **+270 MB, above the 10 GiB clamp** | **dies**: 16–20 KB/h, and memory |
| #2-half (ring 2^23, 17 bits), with and without #1a | _pending (job 18474224)_ | | | |

* **Best in-limit combination so far: #5 alone, ΔS ≈ −8.7 KB (band −11.4 … −6.4 KB), 0 h, RSS unchanged.**
  Predicted S of p2l2x20 + #5 ≈ 93,251,989 − 8,700 ≈ **93.243 MB**. It isn't worth an L3 run of its own (below the
  pre-registered −50 KB line); it is free, so it should ride along with the next full run of anything else.
* The bytes came out where slot 37b put them (#5 a little above its −2…−8 KB band, #1a and #2 near their centres).
  The **time** is what kills #1a and #2. Measured on 130.8 MB of articles, the two search changes execute
  **3–5× more instructions** than 37b's 3 MB window (15–18 MB) showed, because the index is nearly empty that early.
  #1a: +3.76 % of article instructions, not +1.19 %. #2: +6.22 %, not +1.29 %. Even at the program's average cycles
  per instruction, both buy fewer than 30 KB per reference hour.
* **The full-size layer-12 cache doesn't fit in memory on p2l2x20.** Its 2.05 GiB pushes the PPMd frame pool to its
  64 MiB floor at about 45 MB of stream. From then on the process tree sits at 10,516,064–10,525,020 kB, which is
  above the program's own clamp of 10,485,760 KiB (10 GiB). The control stays at 10.21–10.26 GB. System time
  (paging) climbs linearly to +2,088 s at 29.9 % (control 192 s). Slot 37b's 18 MB check could not see this.

## 1. The port

* Switches in `compressor/src/hp42_port.h`, all default 0:
  * `HP42_BITL_NORESET` (EG2 #5, `bit_head.cpp`): the state is zeroed only at a weight-set switch.
  * `HP42_SEM_WIDE` (EG2 #1a, `semantic_cache.h`): kFlip 15, kPre 512, kDedupLog 10.
  * `HP42_SEM_L12` (EG2 #2): the key is copied from `zb_layers` (layer 12, read rows only). The cache adds one
    layer-0 input, one final-mixer column and an end stage in series behind the release one (EG2's
    `CmxSem2Correct` order). The seed is EG2's cache 1.
  * `HP42_SEM_L12_HALF`: the layer-12 instance gets ring 2^23 and 17 hash bits.
* **Lean form:** EG2 used script-generated copies of the six Sem* functions. Here both caches run the same functions
  on a state pointer (`Predictor::sp_`, with the key `skey_` and the seed `sseed_`). Release comp9 growth:
  #5 +63 B, #5+#1a +71 B, #5+#1a+#2 +628 B (EG2: +14,567 B with its research code).
* **Control:** all switches off, p2l2x20 container. comp9 sha256 **cdafa56c…** (3,781,037 B) both at
  `exp/24-build@4249601` (job 18454613) and at the port commit (18454742). That is byte-identical to the measured
  p2l2x20.
* **One required fix not in 37b's list:** `Mixer::Mixer` hard-codes 563 / 24 inputs. EG2 had relaxed that check under
  its research switch. The first #2 build aborted in the build helper (E4) until the check accepted 564 / 25.
* **PGO** (the shipped profile; IR-level, functions matched by CFG hash):
  * #5 and #1a lose no profile. bit_head.cpp is not built with PGO at all, and constants don't change the CFG
    hash.
  * #2 loses the profile of `SemByteStart` and `SemUtCorrect` (the state pointer changes their CFG). It also loses
    the small `SemCorrect`, `SemSetInput`, `SemSetStage1` and `SemInit`. These now affect the release cache too. The
    instruction counts include this; slot 15 puts the whole profile at ≈ 5 % of run time, so this part is small.
* **Correctness check against EG2** (job 18454942: shipped neif container, to 18 MB, against slot 37b's EG2
  research-build arms):
  * Absolute bytes differ by a few bytes even between the two controls. Our PGO build and EG2's no-PGO research
    build compile the fast-math code differently (slot 15 saw the same).
  * So arm − control deltas are compared instead:

    | change | ours | EG2 |
    |---|---|---|
    | #5, metadata (0–13 MB) | −785 B | −761 B |
    | #5, 13–18 MB | −45 B | −40 B |
    | #1a, 13–18 MB | −204 B | −212 B |
    | #1a, instructions 15–18 MB | +1.22 % | +1.19 % |

  * #2: +1.27 % vs +1.29 % instructions (the same work). Its 18 MB byte deltas (−59 / +82 B vs +43 / +11 B) are
    within the noise a changed mixer row adds (≈ ±100 B already in the metadata block, where no cache runs). The
    29.9 % run confirms the gain is real (−104.6 KB, close to 37b's −100 KB centre).

## 2. Measurement (job 18454941, node221, EPYC 9534, one pinned core per arm, to 149,819,930 B = 29.9 %)

| arm | coded bytes | Δ vs ctl | instructions (whole) | system s | CPU h (this node) | peak tree RSS kB |
|---|---:|---:|---:|---:|---:|---:|
| ctl | 27,078,202 | 0 | 3.9855e14 | 192 | 17.68 | 10,255,136 |
| b5 (#5) | 27,075,096 | −3,106 | +0.000 % | 162 | 17.50 | 10,257,936 |
| b5w (#5+#1a) | 27,061,388 | −16,814 | +3.50 % | 168 | 16.67 | 10,259,276 |
| b5wl (#5+#1a+#2) | 27,030,753 | −47,449 | +9.55 % | 2,257 | 20.47 | **10,525,020** |

CPU hours on a shared node are noise (b5w used *fewer* CPU hours than ctl while it executed 3.5 % more instructions).
Cycles are recorded (#1a +8.4 %, #2 +24 % in the articles) but not used for the verdict.

**Conversion (as pre-registered).** Each projection is: Δ before the articles (19.04 MB), plus the article Δ scaled to
the full stream. The three scalings are (a) coded bytes, F 3.467; (b) stream bytes, F 3.686; (c) the late-third
rate, ×6.295. Central = mean(a, c); band = 0.75 × min … 1.25 × max; plus 2 × Δcomp9.

| change | Δ pre | Δ articles | of which last third | (a) | (b) | (c) | central [band] KB |
|---|---:|---:|---:|---:|---:|---:|---|
| #5 | −834 | −2,272 | −918 | −8.7 | −9.2 | −8.9 | −8.7 [−11.4, −6.4] |
| #1a | −314 | −13,394 | −5,207 | −46.8 | −49.7 | −46.5 | −46.6 [−62.1, −34.8] |
| #2 | −115 | −30,520 | −11,890 | −105.9 | −112.6 | −105.5 | −104.6 [−139.6, −78.0] |

The per-third gains are flat: the last third (38 % of the covered articles) carries 39–40 % of each change's gain.
So the caches had stopped "paying more as they fill" by 50 MB, and (a) and (c) agree.

**Time** (reference machine 49.18 h, of which 48.12 h are in the articles: lead's correction; `l1_ledger.py`):

| change | Δ instructions, articles (last third) | floor: average CPI | SEMCACHE CPI (1.29×) | paging (Δ system time, extrapolated) | total | KB per hour |
|---|---|---:|---:|---:|---:|---:|
| #1a | +3.76 % (+3.87 %) | +1.82 h | +2.35 h | +0 | **+1.8 … 2.3 h** | 20 … 26 |
| #2 | +6.22 % (+6.37 %) | +3.01 h | +3.89 h | +1.9 … 2.5 h | **+4.9 … 6.4 h** | 16 … 21 |

Paging: Δ system time 2,088 s at 29.9 %, rising by +952 s over the last third (49.6 MB). Extrapolated, that is
6,983 s (linear in the total) to 8,829 s (late rate) for the full run, i.e. 1.9–2.5 h of system time on our node.
This is a floor: I/O wait is not counted (Δ(wall − CPU) +120 s here, on node-local disk).

Against the 5.3 h headroom (49.2 h vs 54.52 h), #1a alone would leave ≈ 3 h of margin. But it buys only 20–26 KB per
hour, under the pre-registered 50 KB/h line (and under the 85 KB/h the board charges). #2 at release size uses all
of the headroom and exceeds the memory clamp.

## 3. Half-size layer-12 cache (added at the lead's request after slot 43's replay)

_Job 18474224 (node225), arms `b5h` (#5 + #2-half) and `b5wh` (#5 + #1a + #2-half), to 29.9 %. Pending._

## 4. Caveats

* The prefix covers 29.9 % of the stream and 130.8 MB of articles. The calendar block, articles 2 and the end classes
  are not covered (as in every L1 read).
* Time is from instruction counts and an assumed CPI. The cycle counts on this shared node say the real cost of the
  SEMCACHE changes is *higher* (memory-bound scans): #2 +24 % cycles against +6 % instructions. The floor is
  therefore optimistic.
* #2's byte gain was measured with the PPMd pool at 64 MiB. A run that kept memory under the clamp would need a
  smaller cache, which is the half-size arm.
