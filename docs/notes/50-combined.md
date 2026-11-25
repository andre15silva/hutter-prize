# Slot 50 — the combined candidate (best transformer container + best in-limit CPU switches)

_Status 2026-11-25 (in progress). Branch `exp/50-combined` (worktree `$HP_WORK/wt/50`) = `exp/42-eg2-port@c94d7a2` +
slot 40's GPU harness (`harness/gpu/fp32fin`, output base `OUTB`, `bind50.sh`). Runs `$HP_RUNS/50-combined/`, builds
`$HP_WORK/builds/50-*`. Pre-registration: board/log.md 2026-11-25T10:25Z._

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
| 50-rel-stk1-b5h | 18477213 | #5 #2-half | stk1 | 3,784,024 | ec66fb5c… |

## Memory (where the high-water mark is)
* The program keeps itself under its own 10 GiB clamp: the PPMd frame pool (≤ 4 GiB, floor 64 MiB) is resized every
  256 model bytes so that RSS stays ≤ 10 GiB − 256 MiB (`models/ppmd_page.cpp` dyn_pruefe), and `raum()` shrinks it
  before SEMCACHE's tables are touched. So RSS sits at the clamp for the whole run as long as the pool is above its
  floor; p2l2x20's full compress peaks at 10,261,788 KiB (9.79 GiB) at ≈ 80 % of the run, the decompress at 10,258,856.
* Full-size layer-12 cache (slot 42's b5wl): the pool reaches its floor between 4.4 h and 6.6 h of the L1 run and RSS
  rises to 10,522,880 KiB (10.04 GiB), with +2,027 s of system time (paging) at 29.4 %. Out on memory.

## Time
_(to be completed with slot 42's 29.9 % reads)_
