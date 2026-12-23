# Slot 101: judge-disk timing risk (J092): extra page-cache misses vs the leader

**Verdict: risk closed by the pre-registered kill line.** At the judge's 16 GiB cgroup, the candidate's PPMd pager
misses the page cache **47,121 times more than the leader's over the whole stream (+2.8 %)**. At 1 ms per miss that
is **0.013 h**, against the 0.3 h kill line. J138 is not needed for this risk.

What is still open is not the delta but the **disk class**. The leader's 49.3 h reference was measured on
**local NVMe** (`--local-ssd-nvme`, leader README section 1.2). The Judging Assistant's default work disk is the
**pd-ssd boot disk**. If we were judged on pd-ssd, our own misses (≈ 1.7-10 M) would cost 0.2-2.7 h that the
leader's anchor time never paid. That risk is not specific to the candidate, and it costs nothing to remove:
declare a local-NVMe work filesystem in the submission, as the leader did (section 5).

## 1. What causes the blocking waits (checked in code and logs before any job)
* The PPMd paging code (`src/models/ppmd_page.{h,cpp}`, `ppmd.cpp`) is **byte-identical** in the leader
  (`upstream/cmix-neif-2.0`) and in the candidate's source (`exp/42-eg2-port@c94d7a2`, build `80-rel-b80wfin-b5h`:
  `-DHP42_BITL_NORESET=1 -DHP42_SEM_L12=1 -DHP42_SEM_L12_HALF=1`).
* PPMd's 14,000 MiB heap lives in the sparse file `ppm.page`. It is paged by the program itself through a frame
  pool in a memfd. A pool miss is one 4 KiB `pread` (pages never written are zero-filled with no I/O). Evicting a
  dirty frame is one `pwrite`. Only the preads that miss the page cache reach the disk.
* The pool takes whatever is left under the program's own 10 GiB clamp: 10 GiB − 256 MiB − other RSS, at most
  4 GiB, in 64 MiB steps. The layer-12 SEMCACHE (~1.06 GiB) is made resident at the first stream byte via
  `ppmd_page::raum()`, so the **leader's pool is ~1.06 GiB larger** at every point of the run. Total RSS, and so
  the page-cache room in a 16 GiB cgroup, is the same for both programs (both sit at the clamp).
* The L12 cache itself is anonymous memory, so it cannot cause page-cache misses. The waits come from the PPMd
  page-ins, and the replay below confirms it (section 3, calibration).

## 2. Method: PPMd-only replay (Option A)
`harness/judge_disk/` on this branch:
* `build.sh` copies the candidate's own `ppmd.cpp` and `ppmd_page.cpp` and patches in two hooks.
  * Before every page-in `pread`, `mincore()` on a read-only mapping of `ppm.page` decides whether the page is a
    true page-cache miss. The pread is timed, and the arm can optionally sleep per miss.
  * Every `pwrite` is timed.
  * The build checks that the patched pager differs from the candidate's only by these hooks.
* `replay.cpp` drives `ppmd_Model` exactly as `PPMD::ByteUpdate` does (MetaSchnitt, ZeileSchnitt, UpdateByte,
  PrepareByte) over the real coder stream.
  * The stream is `archive9.cmix.temp`, 501,062,281 B, sha256 c35d3073…, captured from the candidate's comp9 in
    job 18826837.
  * The two restarts and the warm-up sit at their real stream offsets, found with the `metablock::Grenze` rule:
    end of the metadata block at LF #486,853 (offset 3,743,138), end of the census line at 13,023,913, and end of
    slot 1 at 13,514,275.
  * `.dict` comes from job 18827004.
* The pool follows slot 42's measured trajectory for this build configuration: 1,088 MiB at 25 MB, 960 at 53,
  832 at 74-142, 768 at 148, then linear to 512 MiB at the end.
  * The arm is resized with the pager's own `dyn_setze()` in 64 MiB steps.
  * The leader arm runs the same trajectory + 1,088 MiB.
* Anonymous ballast keeps the process RSS at 10,240,000 KiB (measured peak 10,245,7xx kB; the real runs show
  10,244,696).
* A growing temp file stands in for the transformer's link-context copy of the stream.
* Injected known bytes (author and timestamp lines, census injections) are **not** replayed. This is an
  approximation; section 3 shows the effect on the counts.

## 3. Results (full 501 MB stream; Slurm cgroup v1, page cache charged; node224, local NVMe)

| arm | cgroup | pool (end) | true misses | disk pages read | voluntary switches | preads | data written | wall |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| j16-lead (18827112) | 16 GiB | 1,600 MiB | **1,701,748** | 4,476,808 | 1,842,465 | 408.0 M | 1.09 TB | 1:31:22 |
| j16-cand (18827111) | 16 GiB | 512 MiB | **1,748,869** | 4,446,450 | 1,911,526 | 925.8 M | 1.98 TB | 2:10:25 |
| cal159-cand (18827110) | 15.9 GB (14.81 GiB) | 512 MiB | **5,456,253** | 14,246,621 | 5,527,236 | 925.8 M | 2.00 TB | 2:26:10 |
| cal159-lead (18827113) | 15.9 GB | — | cancelled at 235 MB (budget), 0 misses so far | | | | | |

* **Delta at 16 GiB: +47,121 misses (+2.8 %).** That is 0.007 h at 0.5 ms and **0.013 h at 1 ms**. Disk pages
  read are −30 k (the candidate reads *fewer*), and voluntary switches are +69 k (0.019 h at 1 ms).
* **Why the 1 GiB of pool buys almost nothing:** misses appear only once the heap passes the page-cache room
  (from ≈ 420 MB of the stream on, heap ≈ 6 GB → 7.0 GB at the end). Up to that point both arms have zero misses.
  The pool's contents are largely duplicated in the page cache, because every frame came in through `pread` and
  dirty frames go out through `pwrite`. So the larger pool changes the number of preads (−518 M, which costs CPU,
  see below) but not the number of disk reads.
  The miss curves of the two arms coincide: 152 k vs 157 k at 461 MB, 661 k vs 663 k at 478 MB, 1.260 M vs
  1.286 M at 495 MB.
* **Calibration against the real full runs (same 15.9 GB cgroup):**
  * Writes: the replay gives 2.00 TB vs 2.31 TB for the real compress run. The leader-pool arm gives 1.09 TB vs
    the real leader's ≈ 1.15 TB.
  * At 29.9 % of the stream the replay has written 53.0 M pages, against 53.5 M pages for slot 42's real b5h
    L1 run.
  * Blocking waits: 5.53 M vs 9.73 M in the real run. Disk read volume: 58 GB vs 102 GB.
  * Pages per wait: 2.6 in the replay and 2.56 in the real run, the same signature.
  * So the replay covers the PPMd paging traffic fully and about 57 % of the real blocking waits. The rest fits
    a slightly smaller effective room in the real process (preprocessing files, the link-context temp file and
    its random window reads, THP collapse). Misses are very sensitive to room: 0.44 GiB less room gave 3.1× the
    misses (1.75 M → 5.46 M).
* Mean pread time of a true miss on this NVMe (with three other arms writing to the same disk): 130-158 µs.
  80 % of misses fall in the 64-127 µs bucket.
* **CPU side (not disk):** the leader-to-candidate pool difference costs Δ(user + sys) = 2,257 s = **0.63 h** in
  the replay on EPYC 9534 (518 M more preads and 320 M more pwrites through the page cache). That is slot 88's
  "paging" term. Its pre-registered 0.84 h stays conservative.

## 4. Kill line
Pre-registered: dM × 1 ms ≤ 0.3 h → risk closed; ≥ 1 h → loud, scope J138.
**dM × 1 ms = 0.013 h at 16 GiB → risk closed.** J138 was not scoped beyond the swarm's own first test, because
the trigger was not reached.

Not measured (cap): the leader arm at 15.9 GB, i.e. the delta at a tighter room, closer to a 16 GiB VM that also
holds its OS. If the relative delta stayed at 2.8 %, it would be 0.15 M misses (replay scale) to 0.27 M (real
scale), which is 0.04-0.08 h at 1 ms. The line would be crossed only if the relative delta grew past 11 % of the
real 9.7 M waits. A sleep-per-miss arm was not run either. The process is single-threaded, so each miss blocks
for the device latency, and the arm would cost 1.5-5.5 h of sleep per run.

## 5. The risk that remains: disk class, not candidate vs leader
* The leader's 49.18 h and 49.3 h were measured in the Judging Assistant on c2d-highcpu-8 **with a local NVMe SSD
  as the work directory** (leader README 1.2, launcher flag `--local-ssd-nvme`).
* Without that flag the JA puts the work root on the boot disk, which defaults to **pd-ssd**
  (`provision-gcp-instance.sh`: `boot_disk_type=pd-ssd`). Its README says: "For an entry whose declared storage
  behavior warrants a local NVMe work filesystem, select a machine type and disk explicitly".
* Our 52.1 h projection is anchored on the leader's NVMe time. On pd-ssd (≈ 0.5-1 ms per 4 KiB QD1 read) the
  candidate would pay its **own** misses at the extra latency. The miss count depends on the room the judge VM
  leaves:

  | misses (scale) | +0.4 ms per miss | +0.9 ms per miss |
  |---|---:|---:|
  | 1.75 M (replay, 16 GiB) | 0.19 h | 0.44 h |
  | 5.46 M (replay, 15.9 GB) | 0.61 h | 1.4 h |
  | 9.7 M (real run, 15.9 GB) | 1.1 h | 2.4 h |

  Against the 0.23 h of slack at slot 88's 95 % top, this matters. The leader would suffer the same on pd-ssd,
  but that does not help us.
* **Zero-cost remedy:** in the submission README and `entry.env`, declare the storage behaviour (a ~14 GB sparse
  page file, ≈ 2 TB written, millions of random 4 KiB re-reads) and ask for a local-NVMe work filesystem,
  exactly as the leader documented its run. The lead or owner decides this; nothing was sent anywhere.
* If the owner wants an extra margin anyway, the levers are, in order of cost:
  * J138 (FW-head gate, 0.6-1.0 h, CPU-side);
  * speculative batching (I27);
  * a smaller PPMd text area or heap. Paging cost depends on room, not on the pool.
