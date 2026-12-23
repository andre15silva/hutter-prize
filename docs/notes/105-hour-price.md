# Slot 105: the price of a decoder hour on the slot 80 candidate (idea J018, enabler)

_2026-12-23. Branch `exp/105-hour-price`; pre-registration `board/slots/105-hour-price.md` (commit df63655, pushed
before any job). Runs `$HP_RUNS/105-hour/p1/` (`analysis.txt`, `cal42.txt`), builds `$HP_WORK/builds/105-l1-{w,t8,t10}`.
Scripts `harness/slot105/{par.sbatch,analyze105.py,cal42.py}`._

## Answer
* **KILL by the pre-registered line.** No buyer reaches ≥ 25 KB/h for ≥ 1 h on today's two-cache stack.
  * **#1a widening on the old (release) cache only: ≈ −32 KB for ≈ +2.1 h, so ≈ 15 KB/h** (band 10–24 KB/h). That is
    the best buyer measured on the candidate.
  * **Raising adaptive depth's tau buys nothing: it loses bytes *and* costs time.** tau 7→8 adds +0.2 h and +2.6 KB of
    coded bytes on the prefix (projected about +25 KB). tau 7→10 adds +0.85 h and +21 KB on the prefix (projected
    about +78 KB). The skip path is **not** losing bits: on bits with 7 < |z| ≤ 10, p_pre codes *better* than the full
    cascade. Slot 02 found tau 7→6 also costs bytes, so tau 7 sits at a byte minimum.
* **Rates for the project from now on:**
  * **An hour freed (seller side, J016/J019/J091/J015/J017/J013/J134): 15 KB/h at best**, and only if #1a-old-only is
    bundled to spend it. Otherwise it is worth 0 in S and counts as timing insurance. With the 15 KB/h buyer, a
    seller nets something only if it frees hours at < 15 KB/h. Every component priced so far costs ≥ 69 KB/h.
  * **An hour added (charge for new ideas):** while the run-time limit binds (candidate 52.1 h, 95 % top 54.29 h vs
    54.52 h), the hour has to come from the cheapest measured seller, i.e. **≥ 69–85 KB/h**. The README's 85 KB/h
    charge stays as the price of an *added* hour. Its use as the value of a *freed* hour is wrong; use 15.
  * So the spread is 15 (buy) vs ≥ 69 (sell). No reallocation of CPU time pays unless a seller below 15 KB/h is found.
* The run timed out at 4.5 % instead of 6 % (busy node, see below). Bytes therefore rest on a short article window
  (3.5 MB). The W verdict holds anyway: it uses a same-tick calibration against slot 42's own runs, and the top of its
  band (24 KB/h) is still under the line. The tau verdict has the wrong *sign*, not a marginal size.

## Measurement (job 18826942, node224, 4 runs at once on cores 118–121, siblings idle)
Stop requested at 30,064,200 B (6 %). The node's load average stayed at 100–175 for the whole job, and the
memory-bound runs shared one CCD. The ctl ran ≈ 1.6× slower than slot 88's runs, so the 2:45 limit hit at
22.7–25.0 MB. Analysis is at the last common tick, **P = 22,548,150 (4.50 %; articles 19.04–22.55 MB)**.
**ctl check:** byte-identical to slot 88's `88-l1-cand` run at all 482 common ticks; instructions within 0.0007 %.
Peak tree RSS 10,255,144–10,256,892 kB for all arms (the clamp).

| arm | Δ coded B pre-article | Δ coded B articles (3.5 MB) | Δinstr pre | Δinstr articles | Δcycles articles (same node) | comp9 Δ |
|---|---:|---:|---:|---:|---:|---:|
| W (#1a old cache only) | −205 | −119 (−37/−35/−34 per MB) | +0.90 % | +2.22 % | +23.2 % | +165 B |
| T8 (tau 8) | +2,518 | +106 (+9/+56/+37) | +0.95 % | +0.39 % | −4.8 % | +6 B |
| T10 (tau 10) | +20,743 | +275 (+61/+131/+73) | +8.55 % | +1.54 % | −4.6 % | −21 B |

(Cycles on this node are contention-dominated: T arms show fewer cycles than ctl while they execute more
instructions. Not used.)

### W: #1a on the old cache only
* As pre-registered (`analyze105.py`, factors of the 6 % calibration applied at 4.5 %): ΔS −33.6 KB, +1.57 h,
  **21.4 KB/h** (band 9–31). Raw: 19.3 KB/h. Not a pass. But the 6 % factors are the wrong ones at 4.5 %.
* **Same-tick calibration (the pre-registered idea, applied at the tick actually reached; `cal42.txt`):**
  * **Instructions.** At P, slot 42's `#1a|b5` (the same old-cache widening on p2l2x20, no layer-12 cache) adds
    +2.262 % of article instructions. Ours adds +2.221 % of a base that is 2.9 % larger, i.e. +2.285 % in the same
    units. That is the **same extra work**. So the full-stream cost is slot 42's measured +3.758 %, which is +3.65 % of
    the candidate's articles: **+1.81 h (κ 1) / 2.07 h (κ 1.145) / 2.33 h (κ 1.29)**. The same-node κ here is 1.21, on a
    noisy node.
  * **Bytes.** At P, our arm gets 0.70 of `#1a|b5`'s article gain (−119 vs −170) and 0.65 of its pre gain (−205 vs −314).
    Scaled from slot 42's full-stream −46.6 KB [−62.1, −34.8], that gives **−32.6 KB** (band −22.6 … −43.5), with
    program +0.3 KB. The layer-12 cache already covers ~30 % of what widening the old search found.
  * **Rate: −32.3 KB / 2.07 h = 15.6 KB/h, band 9.7 … 24.0 KB/h.** Below 25 everywhere.
* Consistent with slot 42's b5wh-vs-b5h (widening in both caches): −41.9 KB for 3.5–4.5 h = 9–12 KB/h. Widening only
  the old cache drops the layer-12 half of the extra work, which raises the rate to ~15, but not to 25.

### T8 / T10: adaptive depth tau 7 → 8 / 10
* T8: ΔS ≈ +24.5 KB (band +13 … +31) for +0.21 h. T10: ΔS ≈ +77.6 KB (+44 … +97) for +0.85 h.
  T8→10: +53 KB for +0.65 h.
* The sign is the same in the metadata block (pre-article: +2.5 / +20.7 KB, exact, no extrapolation) and in every
  1 MB article window. So **running the cascade on more bits makes coding worse**. The cascade on easy bits (|z| > 7)
  is worse than p_pre, or its mixers drift when they train on easy bits.
* **For slot 104 / J126:** the hypothesis "skip-path bits are being lost" is refuted in this direction. If there is
  value near the gate, it lies at *lower* tau (skip more): tau 7→6 cost +26 KB for −0.26 h pre-L12 (slot 02). On
  today's stack that seller is unmeasured and may now be cheaper. It is the one cheap seller worth an L1 check,
  as timing insurance.

## Compute
Builds 18826798/799/800 (3 × 2 cores × 7.3 min = 0.73 core-h) + run 18826942 (billing 5 × 2.76 h = 13.8 core-h)
= **14.5 core-h ≈ 0.91 GPU-h eq.** (cap 16). GPU 0.
