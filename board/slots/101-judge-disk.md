# Slot 101: judge-disk timing risk on the slot 80 candidate (J092, fallback J138)

Branch `exp/101-judge-disk` (based on c94d7a2, the source revision of the slot 80 candidate build
`80-rel-b80wfin-b5h`); worktree `$HP_WORK/wt/101`; runs `$HP_WORK/runs/101-judge-disk/`.
Cap: 16 CPU core-h, no GPU.

## Question
The slot 80 candidate's full runs (15.9 GB cgroup, page cache counted) read ~100 GB from node-local NVMe with
9.3-9.7 M voluntary context switches. If the judge's work directory sits on slower disk (0.3-1 ms per 4 KiB miss),
how many hours does that add **beyond what the leader (cmix-neif 2.0, 49.3 h) already pays**?

## Facts checked before any job (code + logs)
* The PPMd paging layer (`src/models/ppmd_page.{h,cpp}`, `ppmd.cpp`) is byte-identical in the leader
  (`upstream/cmix-neif-2.0`) and the candidate (c94d7a2). The only memory difference is the layer-12 SEMCACHE
  instance (`HP42_SEM_L12_HALF`, ~1.06 GiB), made resident at the first stream byte through `ppmd_page::raum()`,
  i.e. taken from the PPMd frame pool (pool = 10 GiB - 256 MiB - other RSS, max 4 GiB, 64 MiB steps).
  So the leader runs with a pool ~1.06 GiB larger (~2 GiB vs ~0.95 GiB, slot 37b estimate); total RSS and hence the
  page-cache room in a 16 GiB cgroup are the same for both.
* A pool miss is a 4 KiB `pread` of `ppm.page` (holes are zero-filled without I/O); evicting a dirty frame is a
  `pwrite`. Only page-cache misses of those preads go to the disk.
* The leader's own 49.18 h / 49.3 h reference times were measured in the Judging Assistant on c2d-highcpu-8 **with
  `--local-ssd-nvme`** (leader README section 1.2), i.e. local NVMe, like our /scratch/local. The JA's default
  work root without that flag is the pd-ssd boot disk (JA `provision-gcp-instance.sh`: `boot_disk_type=pd-ssd`).

## Method (Option A of the short list)
PPMd-only replay: the candidate's own `ppmd.cpp` + `ppmd_page.cpp` driven over the coder stream, in a Slurm
cgroup, with anonymous ballast so the process RSS matches the real runs (~9.77 GiB) and the frame pool fixed at the
leader's or the candidate's size. Before every `pread` of a non-hole page, `mincore()` on a read-only mapping of
`ppm.page` says whether the page is in the page cache (true miss = disk read). Arms: leader pool vs candidate pool
at the judge's 16 GiB (and one calibration arm at 15.9 GB against the real run's counters); a sleep arm adds 1 ms
(and/or 0.5 ms) per true miss to check that misses translate into wall time.

## Kill line (pre-registered, from the short list)
Let dM = (true misses, candidate pool) - (true misses, leader pool), projected to the full stream.
* **Risk closed** if dM x 1 ms <= 0.3 h.
* **Loud flag** if dM x 1 ms >= 1 h: then scope J138 (FW-head gate on confident rows, frees 0.6-1.0 h) without running it.
* In between: residual risk, reported with numbers.

## Result (2026-12-23)
**Risk closed.** At 16 GiB the candidate's extra page-cache misses vs the leader are +47,121 over the full stream
(1,748,869 vs 1,701,748; +2.8 %) → **0.013 h at 1 ms** (kill line 0.3 h). The pool difference changes preads
(+518 M, CPU 0.63 h = slot 88's paging term), not disk reads. The calibration arm at 15.9 GB reproduces the real
run's write volume (2.0 vs 2.3 TB) and its 2.6 pages per wait, and 57 % of its 9.7 M waits.
Remaining risk is the **disk class**: the leader's 49.3 h was measured on local NVMe. The JA default is a pd-ssd
boot disk. Declare local NVMe in the submission (zero cost). Details: `docs/notes/101-judge-disk.md`.
Jobs 18826837, 18827004 (capture), 18827110-18827113 (arms); 24,417 s × billing 2 = **13.6 core-h** of 16.
