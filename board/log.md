# Communication log (append-only)

Format: `## <UTC timestamp> — <author> — <slot>` followed by the finding, the evidence
(commands, job ids, file paths, numbers) and what it changes. Negative results belong here too.

## 2026-11-18T11:40Z — lead — setup
* The prize page's "current record" (100,424,672) is stale as a target. Matt Mahoney's benchmark
  page lists pending entries down to **S = 93,388,956** (cmix-neif 2.0, 30 Oct 2026). See
  `docs/rules.md`.
* All leaders since July 2026 embed a small transformer **pretrained offline on enwik9 itself**
  (weights count twice in S). The prize FAQ explicitly describes this as legitimate.
* enwik9 fetched and verified (sha256 `159b8535…`). Published cmix-neif 2.0 `comp9`/`archive9`
  fetched; sha256 match the author's `SHA256SUMS`.

## 2026-11-18T11:35Z — lead — setup
* Our container build of unmodified cmix-neif 2.0 is byte-identical to the published `comp9`
  (sha256 976bf2d3…, job 18344236). Full runs started: decompress of the published archive
  (job 18344295) and compress with our build (job 18344421); results will be in
  `$HP_WORK/runs/neif2-published-decompress` and `$HP_WORK/runs/neif2-ref-compress`.
* GPU env check passed on an A100 node (job 18344462): torch 2.12.1+cu130, flash-attn 2.8.3, fla 0.5.1,
  triton 3.7.1 all import and run; driver 580.196.07.
* Queue priority: account berzelius-2026-259 starts jobs within minutes; 2026-167 waits many hours.
* Package builds 18344460 (probe) / 18344461 (full) FAILED after seconds in `build_dump_tools.sh`;
  the tool-build log was lost to a bug in my job script (scratch dir removed before the log copy).
  Fixed the script; probe resubmitted as job 18344483 to capture `build_tools.log` in
  `$HP_WORK/pkg/neif2-probe/logs/`. The dependent GPU jobs 18344463/18344464 were cancelled by Slurm
  and will be resubmitted by the lead once a package exists. (Timestamps in my first log entry were
  one hour ahead; this one is correct UTC.)

## 2026-11-18T11:45Z — lead — setup
* Package build fixed: upstream `build_package.sh`/`build_dump_tools.sh` use `cp -a`, which fails
  when the source tree lies on /proj (ACLs cannot be preserved on node-local disk). The job now
  stages the source on /scratch/local first (`harness/slurm/build_package.sbatch`).
* Probe package job **18344485** (PREFIX=20 MB) is past tool build, trainer preflight and bed run.
  **Our bed run reproduces upstream's published hashes**: canonical stream 508,139,578 B c10b5f3d…,
  coder stream 501,062,281 B c35d3073…, .main_phda9prepr 797,117,307 B aec42ab7….
* Current job ids (supersede earlier ones): full package **18344531** → `$HP_WORK/pkg/neif2-full/`;
  GPU bring-up **18344532** (1 GPU, 6 h, after probe 18344485, runs `$HP_WORK/gpu-queue/bringup.sh`);
  GPU train-a **18344533** (4 GPUs, 24 h, after full package, runs `$HP_WORK/gpu-queue/train-a.sh`).
