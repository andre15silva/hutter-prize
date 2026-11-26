# Slot 50 — the combined candidate (best transformer container + best in-limit CPU switches)

_Status 2026-11-26T02:45Z: done, handed off (full run launched by the lead: compress 18483831 → decompress 18483832). Branch `exp/50-combined` (worktree `$HP_WORK/wt/50`) = `exp/42-eg2-port@c94d7a2` +
slot 40's GPU harness (`harness/gpu/fp32fin`, output base `OUTB`, `bind50.sh`). Runs `$HP_RUNS/50-combined/`, builds
`$HP_WORK/builds/50-*`. Pre-registration: board/log.md 2026-11-25T10:25Z._

## Answer
* **Combined candidate = stk1 + #5 (HP42_BITL_NORESET) + #2-half (HP42_SEM_L12 + HP42_SEM_L12_HALF).**
  * comp9 `$HP_WORK/builds/50-rel-stk1-b5h/comp9`: **3,784,024 B**, sha256 **ec66fb5c8cdca2ebc2f0b6d74c0fa14a297e25da561940c8dbdc5e8b7538a459**
    (job 18477213, `exp/50-combined`, rev c94d7a2 = `exp/42-eg2-port@c94d7a2` for every compressor path; defines
    `-DHP42_BITL_NORESET=1 -DHP42_SEM_L12=1 -DHP42_SEM_L12_HALF=1 -DFX_WEIGHTS_FNV=0x5121d244ab0f14b2ULL` = slot 42's
    tested b5h defines + the stk1 container's fingerprint; container 3,485,404 B, sha256 9f2a7d60…).
  * comp9 = p2l2x20's 3,781,037 + 2,303 (stk1 container) + 684 (switches), exactly additive.
* **Predicted S = 93,081,000 B, band 93,038,000 … 93,116,000** (−171 KB vs p2l2x20, **−308 KB vs cmix-neif 2.0**
  93,388,956; award line 92,455,066 still 626 KB away):
  * stk1: −74.0 KB [−64, −83] (slot 40: strict CE, real container, own L1 slope 0.512);
  * #5 + #2-half on p2l2x20: −97.1 KB [−71.7, −130.6] (slot 42, 29.9 % L1, pre-registered conversion, program bytes in);
  * interaction on the 10 % prefix: +3.9 % (slightly sub-additive), inside the pre-registered ±25 %, so not applied;
    applying it would give −167.3 KB (S ≈ 93,084,700). Bands added linearly.
* **Time ≈ 51.5 h** on the reference machine (49.2 + #2-half 1.9 … 2.7 h incl. paging; stk1 and #5 add 0
  instructions, measured), ≤ 54.02 h. Same-node cycles of SEMCACHE changes ran 2–4× their instruction share, so this
  is a floor; worst plausible ≈ +4 … 5 h is still near the line, not over 54.52 h by the instruction count.
* **Peak RSS ≈ 9.78 GiB** (clamp-bound; b5h 10,256,712 kB at 29.9 %, PPMd pool ≥ 768 MiB there, projected
  0.45–0.6 GiB at the end, floor 64 MiB).
* Transformer: m46d3x20 failed its gate (ΔS +0.6 KB at s = 0.765, slot 46), so stkC was not trained (no GPU used).
* CPU: b5wl out on memory (pool at its floor, 10.04 GiB) and time (+4.9 … 6.4 h); b5wh out on time (+10.2 %
  instructions ≈ +6.3 h); b5h fits (+1.9 … 2.7 h, RSS unchanged). #1a is excluded because it only comes with b5wh
  or alone (b5w −56 KB < b5h −97 KB).

## Interaction with the container (10 % prefix, 49,605,930 B; bytes exact)

| switches | arm − ctl (p2l2x20) | combo − stk1 | interaction | combo job |
|---|---:|---:|---:|---|
| #5 | −1,250 | −1,255 | −5 (0.4 %) | 18477290 |
| #5 + #2-half | −6,170 | −5,931 | +239 (−3.9 %) | 18477216 |
| #5 + #1a + #2-half | −9,119 | −9,349 | −230 (+2.5 %) | 18477216 |

Instructions combo vs arm: −0.003 … −0.004 % (the container costs no time). Peak RSS of the combos 10,255,144 …
10,259,788 kB.

## Build machinery (verified)
* Release builds use slot 24's recipe (`harness/slurm/ltbuild.sbatch`, clang/lld 18, shipped PGO profile, two-pass
  function order, cmstub packer) at `exp/50-combined` with DEFS = the HP42 switches only and CONTAINER = the chosen NP2
  container (its FNV-1a goes in as `-DFX_WEIGHTS_FNV`).
* Control (job 18477211): rev c94d7a2, no switches, p2l2x20 container → comp9 3,781,037 B, sha256 **cdafa56c…**,
  identical to p2l2x20's shipped comp9. So slot 42's port (including HP42_SEM_L12_HALF) is output-neutral when off.

| build | job | switches | container | comp9 B | sha256 |
|---|---|---|---|---:|---|
| 50-rel-ctl | 18477211 | none | p2l2x20 | 3,781,037 | cdafa56c… |
| 50-rel-stk1-b5wh | 18477212 | #5 #1a #2-half | stk1 | 3,784,102 | d7e95a59… |
| **50-rel-stk1-b5h (hand-off)** | 18477213 | #5 #2-half | stk1 | 3,784,024 | ec66fb5c… |
| 50-rel-stk1-b5 (fallback) | 18477288 | #5 | stk1 | 3,783,403 | ff1c4eb7… |

## Memory (where the high-water mark is)
* The program keeps itself under its own 10 GiB clamp: the PPMd frame pool (≤ 4 GiB, floor 64 MiB) is resized every
  256 model bytes so that RSS stays ≤ 10 GiB − 256 MiB (`models/ppmd_page.cpp` dyn_pruefe), and `raum()` shrinks it
  before SEMCACHE's tables are touched. So RSS sits at the clamp for the whole run as long as the pool is above its
  floor; p2l2x20's full compress peaks at 10,261,788 KiB (9.79 GiB) at ≈ 80 % of the run, the decompress at 10,258,856.
* Full-size layer-12 cache (slot 42's b5wl): the pool reaches its floor between 4.4 h and 6.6 h of the L1 run and RSS
  rises to 10,522,880 KiB (10.04 GiB), with +2,027 s of system time (paging) at 29.4 %. Out on memory.

* Half-size layer-12 cache (b5h): RSS equal to the control's through 29.9 %; the pool (slot 42's memfd read)
  went 1,088 → 768 MiB over 25 → 148 MB of stream. Fits the lead's rule (b).

## Time
Slot 42's 29.9 % read (docs/notes/42-eg2-port.md §3): #2-half +2.94 % of article instructions (+3.00 % in the last
third, so little post-fill growth) = +1.41 h (average CPI) … +1.82 h (SEMCACHE CPI), paging +0.44 … 0.88 h:
**+1.9 … 2.7 h**. #5 and the stk1 container: 0 (instructions measured equal within 0.004 %).

## Compute
CPU 45.7 core-h (≈ 2.9 GPU-h equivalent) on 2026-259: 8 builds (≈ 3.6 core-h), freeze spec (0.02), two 10 % L1 jobs
(18477216 22.5, 18477290 20.1). GPU 0.
