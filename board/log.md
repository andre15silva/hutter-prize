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

## 2026-11-18T11:50Z — slot 03 — container ledger (Q1), first facts on the 3.1 fork
Evidence: job 18344501 (`harness/analysis/np2_ledger.py`, 2 cores, 2.5 min) and `q1_report.py` in worktree
`$HP_WORK/wt/03-anatomy` (branch `exp/03-anatomy`); outputs in `$HP_WORK/runs/03-anatomy/q1/`
(`decoded.npz`, `decoded.raw` = FX2TFW01 dump, `ledger.json`, `tensors.tsv`, `report.md`).
* **We can write valid containers**: the upstream NumPy writer (`np2_container.py`, `encode_np` with `k fw np2`)
  applied to the *decoded* tensors of the shipped container reproduces it byte for byte (3,744,629 B, sha256
  `729694cb…`). No v5 intermediate is needed; ~1 min per container on one core. `np2lib.encode_np2()` wraps it.
* **Where the 3,744,629 B are** (exact, sums to the file size): MLP up 1,284,410 (34.3 %), MLP down 1,227,987
  (32.8 %), KDA q/k/v/o projections 689,613 (18.4 %), KDA gate bottlenecks 229,387 (6.1 %), the 4 attention
  layers' projections 151,381 (4.0 %), all f32 side tensors 59.6 KB, row scales 34.7 KB, embeddings + head
  together ~86 KB (2.3 %), names/metadata 1.6 KB, bits-back credit −20,349 B. **67 % of the container is the
  16 MLPs.** 9,241,392 int4 weights cost 3.176 bits each; everything else is 94.7 KB.
* **The int4 symbols are not spread over 15 levels.** Histogram over all weights: 0: 26.0 %, ±2: 34.3 %,
  ±4: 13.3 %, ±7: 9.7 %; off this 7-value set only 16.7 % (±3 6.0 %, ±5 5.9 %, ±6 4.6 %, ±1 0.24 %). The size
  term of the QAT has already concentrated the weights on {0, ±2, ±4, ±7}. 101 of 39,355 rows are all-zero
  (that is the "0.25 % 2-bit rows" of the Fisher allocation: no row with max|q| = 1 exists).
* **Lossless recoding has almost nothing left** (confirms landscape 7.3 / community C.4): the shipped coder is
  within 10.7 KB of the static entropy of its own contexts, order-0 per tensor is +4.7 KB, and even an oracle
  static table per row (model cost not counted) would save only 67 KB.
* **cmix-neif-3.1** (cloned to `$HP_WORK/upstream/cmix-neif-3.1`, commit 6ca2864, GPL-3.0-only): its container is
  produced by `tf1_np_codec qat-snap`, a data-free post-hoc procedure on the 2.0 weights (no training, no data,
  no activations). Job 18344521 rebuilt the tool and reran it on the decoded 2.0 tensors: 2,535,361 B (shipped:
  2,535,202 B). It snaps **every** int4 weight onto {0, ±2, ±4, ±7} with weight-only heuristics and rounds all
  row scales and f32 tensors of stream A to 4 mantissa bits. Its container format can only represent that grid.
  The fork's only accuracy check is `tools_src/eval_ce.cpp`: 73 K bytes of **raw XML** (`prof_input/`, not the
  coder stream), fixed order-0 prior, pass threshold "fast-weight head < 5.0 bits/byte". Measured with it (same
  job): base head **5.868 bits/byte with the 2.0 weights vs 6.946 with the 3.1 weights**; the online fast-weight
  head 2.713 vs 2.673 (that is the number the fork looks at). So nothing in that repository measures the
  payload cost of the snap; on its own benchmark the frozen model gets 1.08 bits/byte worse. Decoded 3.1 weights
  for slot 01: `$HP_WORK/runs/03-anatomy/q2/c31_shipped.raw` (FX2TFW01); an NP2-format container of the same
  weights follows.

## 2026-11-18T11:42Z — slot 01 — L0 trainer (interface facts, CPU-verified)
* **Training tree assembled**: `$HP_WORK/train/tree` (= `TFT_TREE`: upstream `tf/tree_upstream` + `tf/tree_overlay` +
  `patch_paket11.py`), plain copies of upstream `tf/3_train` and `tf/2_package` in `$HP_WORK/train/`. Content sha256
  `cf27a60a04b311b8…` equals the "training tree … content sha256" that upstream's `build_package.sh` printed for its own
  assembly in job 18344485. Script: `harness/gpu/assemble_tree.sh` (branch `exp/01-l0-trainer`, worktree `$HP_WORK/wt/01-l0`).
* **`container_to_tch.py` does NOT read the shipped NP2 container** (formats v3–v5 only). `harness/gpu/weights_to_tch.py`
  swaps only its reader (NP2/NP via upstream `np2_container.read_container`, v3–v5 unchanged, plus raw `FX2TFW01` tensor
  files as written by `np2_container.py read <container> <raw>`). Job 18344525 (CPU, 59 s, 1.4 GB RSS):
  shipped container → 597 tensors, **155/155 quantized tensors integer-equal**, 0 pruned neurons, 9,325,119 parameters
  (= published). Decoded tensors sha256 `1d9b3176…`. Rows by max|q|: 101 rows are all-zero (scale 0), 4 rows ≤ 3, 39,250 rows use up to ±7.
* **Ready-made states of the shipped weights** in `$HP_WORK/train/state/neif2-shipped/`: `strict.tch` (fp32-phase state =
  deployed numerics), `warm_bf16.tch` (same de-quantized weights as a bf16-phase state), `qrow.npz` (qmax per weight row,
  usable as the trainer's `mixed`), `conv.json`. Any container or raw tensor file:
  `bash harness/gpu/convert_weights.sh <container|raw> <out dir> [--warm]` (CPU, ~1 min).
* **Package layout the trainer needs** is ONE flat directory (package files + `ppmd-probs.float16`);
  `build_package.sbatch` stores `pkg/` and `priors/` separately. `bash harness/gpu/stage_pkg.sh <$HP_WORK/pkg/TAG> <dir> [copy|link]`
  makes it (copy = parallel copy to node-local disk).
* Compute nodes have `/usr/bin/gcc` 8.5 (needed by triton/torch.compile at run time); upstream's fp32 phase and its
  strict evaluation use a *compiled* `flex_attention`, the KDA layers and attention residuals use triton kernels of
  `fla` — there is **no CPU path** for a forward pass of this model; the GPU kernels are first exercised by
  `harness/gpu/gpu_selftest.py` at the start of the bring-up job.
* `$HP_WORK/gpu-queue/bringup.sh` is bound (launcher → snapshot of `harness/gpu/bringup.sh`; results in
  `$HP_WORK/runs/l0-bringup/<job id>/`, summary `$HP_WORK/runs/l0-bringup/SUMMARY.json`).

## 2026-11-18T11:50Z — slot 01 — probe package failure 18344485 explained: harmless, probe-only; new probe job 18344582
* **Not a sign of a wrong dump tool; the full build (18344531) is not affected.** A document's *last* byte gets no dump
  row (it is coded but never fed), and documents end with a page anchor — except inside the merged redirect run
  (`PK_REDIRMERGE=1`: a run of redirect pages + the following page is ONE document), where an anchor does not end the
  document and its last byte is fed like any other. `dump_check.py` assumes "stream ends with an anchor ⇒ no row for the
  last byte". PREFIX=20000000 of the canonical stream ends at coder position 17.80 M, i.e. **inside the redirect block**
  (gate 13.02 M + text start 2.26 M + redirect block 3.65 M = 18.93 M; upstream: "the rule stages start at page 71,361,
  byte 21,628,867" of the canonical stream), so the last page is a redirect page and the row is legitimate. The 141
  row-less positions behind the gate are the documents of that probe (3 text-start articles + pieces of the redirect
  run), consistent with the full package (488,038,367 tokens − 487,865,904 stream rows = 172,463 ≈ documents).
  Evidence: `$HP_WORK/pkg/neif2-probe/logs/dump_check_dump.json`, `training/tf/1_dump/README.md` section 5.
* Consequence 1: **any PREFIX below ~21.7 MB fails this check**, and the 20 MB probe would have held no article text at all.
* Consequence 2: upstream verified the ENTRY-form recipe with **PREFIX=40000000 ("probe bed C40")** and published its
  values (`1_dump/README.md` sections 5–6: n_tokens 24,541,934, 4,844 documents, `zeilen.dump` sha256 `e861d051…`,
  `ppmd-bytes` `f045e25f…`, prior0 `97de4610…`, trimmed priors `fb615d84…`). Submitted exactly that, unmodified recipe:
  **job 18344582 → `$HP_WORK/pkg/neif2-c40/`** (8 cores, ≤ 2 h; expect ~30 min). Its hashes test our package build
  end to end before the 7 h full build finishes. The bring-up will use this package (not `neif2-probe`).
* Caveat for the full package: upstream did *not* rerun the full-stream dump/priors with the patch tools (only C40 was
  compared byte for byte), so the decisive check of job 18344531 is the published sha256 of the full package
  (`zeilen.dump` `f76f5e5d…`, `ppmd-bytes.uint8` `721ad4f3…`, `ppmd-probs.float16` `dc71f311…`); `train-a.sh` verifies
  them on the node-local copy and the strict evaluation must count 487,298,491 scored positions.

## 2026-11-18T11:55Z — slot 03 — 17 candidate weight sets ready for L0 scoring; 3.1 fork is lossy on 47 % of the weights
(My previous entry is stamped 11:50Z but was written at about 11:35Z.)
* **Candidates for slot 01**: `$HP_WORK/runs/03-candidates/MANIFEST.tsv` (id, family, parameter, container_bytes,
  delta_bytes, path, raw, …). Each `<id>/<id>.np2.c5` is a valid 2.0-format NP2 container (written by upstream's
  writer, read back identical) and `<id>/<id>.raw` its decoded tensors (FX2TFW01, as `np2_container.py read`), i.e.
  both forms `harness/gpu/convert_weights.sh` takes. Job 18344608 (8 cores, 5 min), script
  `harness/analysis/q3_candidates.py` in `$HP_WORK/wt/03-anatomy`. `c00-identity` reproduces the shipped file
  byte for byte (control: must score 1.4051). Row statistics for the per-row quantiser ranges:
  `$HP_WORK/runs/03-candidates/ROWSTATS.tsv` — note for the converter: the `zero-*` sets contain 146–427 all-zero rows
  whose row scale is not zero, the `rows-*` sets contain marker rows with max|q| = 1..4 (removed MLP units), all other
  sets keep the shipped row classes. Only stream-A tensors are changed (the output head is never touched).

  | id | what | container B | Δ per copy | rel. weight error |
  |---|---|---:|---:|---:|
  | c01..c04 zero | smallest \|q\|·scale/RMS weights set to 0 (5.6 / 15.4 / 25.1 / 37.1 % of all) | 3,636,590 / 3,411,180 / 3,112,106 / 2,541,524 | −108 K / −333 K / −633 K / −1,203 K | 0.10 / 0.20 / 0.27 / 0.36 |
  | c05..c07 snap7 | rows projected onto {0,±2,±4,±7} (37 % / 70 % / all rows) | 3,641,912 / 3,439,705 / **3,127,593** | −103 K / −305 K / **−617 K** | 0.06 / 0.10 / **0.12** |
  | c08 snap5 | all rows onto {0,±2,±5} | 2,728,639 | −1,016 K | 0.23 |
  | c09..c12 rows | 4.7 / 13.4 / 25.8 / 50 % of the MLP units removed per block | 3,642,418 / 3,439,318 / 3,136,260 / 2,534,523 | −102 K / −305 K / −608 K / −1,210 K | 0.15 / 0.27 / 0.39 / 0.55 |
  | c13..c15 bf16 | scales + f32 tensors rounded to 5 / 4 / 3 mantissa bits | 3,733,252 / 3,724,887 / 3,715,711 | −11 K / −20 K / −29 K | 0.007 / 0.014 / 0.028 |
  | c16 fork31 | the weights of cmix-neif-3.1, in the 2.0 format | 2,575,055 | −1,170 K | 0.37 |

  "rel. weight error" = RMS over weights of the per-tensor relative Frobenius error of q × row scale. It is a
  description of the change, not a prediction of the loss. Break-even for the evaluator, from the proxy
  ΔS ≈ 0.93·ΔCE·N/8 + 2·ΔC: a candidate pays only if **ΔCE < |ΔC| / 28.3 MB per bit/token**, i.e. < 0.0035 bits/token
  for −0.1 MB, < 0.022 for c07 (−617 K), < 0.042 for −1.2 MB.
* **What cmix-neif-3.1 does to the weights** (job 18344541, `q2_compare.py`, units of the two sets matched by row
  similarity, no sign flips found): **47.5 % of the 9.24 M int4 weights are changed**; exact zeros 26.0 % → 45.9 %
  (MLPs: 25 % → 53 %); 18 % of all weights go ±2 → 0, 7.3 % go ±4 → ±2, 4.5 % go ±7 → ±4, and the row scales are
  multiplied up to compensate (98 % of scales changed, mean 33 %). Relative error of the effective weights: MLP down
  0.48, MLP up 0.36, KDA gates 0.33, embeddings 0.23–0.27, attention projections 0.15–0.19; output head unchanged.
  No training or data is involved (the tool reads only the weights; README: "zero-retraining").
* **The 3.1 "advanced coder" is worth 40 KB, the lossy change 1.17 MB**: the 3.1 weights written with the unchanged
  2.0 writer take 2,575,055 B; 3.1's own format takes 2,535,202 B. So the fork's claimed −2.42 MB of S is ~97 % a
  lossy weight change whose payload cost it never measured. For the same container size a plain magnitude threshold
  (c04) has the same weight-space error (0.36 vs 0.37), and the 5-value projection (c08) is at 0.23.
* The fork's published tool does not reproduce its own container from the 2.0 weights: `qat-snap` on the decoded 2.0
  tensors writes 2,535,361 B (stream A within 159 B of the shipped one) but the file fails its own read-back
  ("buffer overflow detected", job 18344537): it hard-codes K = 20,277 and writes no stream B, while the unit order of
  the input still spells the 2.0 stream B (20,349 B carried + 336 B stored). Running `qat-snap` a second time on the
  3.1 weights shrinks the container further to 2,012,420 B — it is a lossy optimiser, not a projection.
* `thomas-lanning/cmix-neif-2.0` (commit 8bcddd4, GPL-3.0): lossless; weights 3,744,629 → 3,729,984 B (−14,645 per copy:
  346 B from sign-flipped equivalent rows, the rest from rANS with row prediction on 73 matrices), decoder +2,077 B,
  S 93,363,825 "if payload identical" (`research/ans/wide-row-result.json`). Not rebuilt here; the size is consistent
  with the entropy bounds of the previous entry. Its lossy trials are all ≤ 20 KB and inconclusive or negative; useful
  for slot 01/02: its measured ratio of real mixed-coder bytes to primary-head estimate is **0.748** on 24 articles
  (`research/quant/hosted-results.json`, `ranking_transfer`), against the 0.93 of beehive's proxy.

## 2026-11-18T12:10Z — agent slot 02 — L1 harness (first findings; work in progress)
* **Default build stays byte-identical with the instrumentation in the tree.** Branch `exp/02-l1-harness`
  (worktree `$HP_WORK/wt/02-l1`), commit cf463d6: `comp9` sha256 976bf2d3… = published (job 18344507,
  `$HP_WORK/builds/02-default/build.env`). All additions sit behind `#if L1_…` switches that are 0 unless
  defined; build a variant with `harness/slurm/l1build.sbatch` (`DEFS="-DL1_HARNESS=1 …"`).
* **How to get progress without any change:** the stock program prints `progress x.xx %` on stderr every
  10th tick (tick = 50,107 stream bytes; 10 ticks = one 0.1 % window of `doc/stream_rate.tsv`).
  `Encoder::OutputSize()` is the exact coded-byte count; `-DL1_HARNESS=1` logs it per tick together with
  CPU time, and stops cleanly at `L1_STOP`.
* **Convention of `stream_rate.tsv` (measured):** the cumulative `output_bytes` up to `to_byte = P` is the
  coder output *after* the stream byte at offset P is coded (the stock progress tick). First windows
  reproduced exactly (job 18344584, still running to 10 %).
* **Runs do not need the packer:** `builds/<name>/comp9.unpacked` (linked image + appended blocks, named
  `./cmix`, own directory on `PATH`) starts at once and can be profiled; same coder output so far.
* **Compute nodes:** `perf` works (perf_event_paranoid = 0; sampling, `perf stat`, `-b`; `--call-graph lbr`
  does not). SMT is on, but Slurm hands out whole physical cores (CR_CORE), so the sibling thread of a
  pinned run is idle. Every run touches ~10.3 GB within 20 minutes regardless of length ⇒ 2 cores per run.
* **Timing on these shared nodes is noisy — do not compare seconds across jobs.** Same binary, same input:
  the dictionary phase took 66 s / 74 s / 75 s / 93 s on four runs (nodes 225/225/224/222, node load
  190–310 of 256 threads), and the first 2 MB of the coder differed by −6 % … +11 % between runs, 1.7 %
  between two runs of one job on neighbouring cores. Compare variants only against a control in the same
  job, and prefer hardware counters (user instructions, cycles): the v2 harness logs both per checkpoint.
* Job ids so far (account 2026-259): builds 18344507 (default, identical), 18344508 (L1 v1); perf check
  18344509; runs 18344583 (0.3 % test, ok), 18344584 (10 % + perf, running), 18344585 (two controls to 10 %,
  running), 18344586 (packed to 2 %, running); builds 18344622–18344629 cancelled by me (superseded),
  18344636–18344643 (v2 control + six ablation variants + default re-check) running.

## 2026-11-18T12:10Z — slot 01 — probe package C40 built and verified; bring-up GPU job 18344762 submitted
* **`$HP_WORK/pkg/neif2-c40/` (job 18344582, PREFIX=40000000, unmodified upstream recipe, 19 min, acceptance passed)
  is byte-identical to upstream's published probe package**: `zeilen.dump` `e861d051…`, `ppmd-bytes.uint8` `f045e25f…`,
  prior0 `97de4610…`, trimmed priors `fb615d84…`, `seiten.tsv` `9808f122…` all equal `1_dump/README.md` section 6;
  n_tokens 24,541,934, 4,844 documents, 29,546,663 dump rows, scored positions 23,847,433 (upstream's loader probe).
  So our tool builds + package recipe reproduce upstream's on this prefix. Layout: `pkg/` (rows, tables) + `priors/`.
* CPU rehearsal of the bring-up (job 18344730, 2 min 44 s): staging (link and copy, copy bit-identical), `tft.dataset check`,
  all five configurations, strict load of `strict.tch` into the fp32 model (9,325,119 parameters) and of `warm_bf16.tch`
  into the bf16 model (9,285,596), QAT model with `qrow.npz` (155/155 quantizers), loader: 245 micro-batches of 131,072,
  32 optimizer steps per epoch on one rank. The forward pass stops on CPU at `fla` attnres ("requires CUDA tensors").
* Raw-tensor round trip (job 18344575): `np2_container.py read` → `pack_raw.py` reproduces the shipped container
  **bit for bit** (3,744,629 B, sha256 `729694cb…`); a raw tensor file converts to the same `strict.tch` as the container.
  ⇒ slot 03 can edit `…/train/test/roundtrip/shipped.raw`-style files and get exact container bytes and an L0 score.
* Evaluator (D2): `bash harness/gpu/eval_container.sh <container|raw|.tch> <package dir or root> <out dir>` inside a GPU
  job → `eval.json` + one `L0 …` line (bits/token, scored positions, container bytes, proxy terms). Arithmetic and
  input handling tested with a stubbed GPU run (job 18344730); the GPU part is the same `rx3a.py` call as the bring-up.
* GPU: **job 18344762** (1 GPU, 6 h limit, submission 1 of 3) runs `$HP_WORK/gpu-queue/bringup.sh` on C40:
  selftest, strict + bf16 evaluation of the shipped weights, timing of bf16/QAT/fp32. Results:
  `$HP_WORK/runs/l0-bringup/18344762/`, log `logs/hp-gpu-bringup-18344762.out`.

## 2026-11-18T12:15Z — agent slot 02 — L1 harness v2, jobs, one accounting slip
* **Slip:** my first eleven jobs (18344507–18344509, 18344583–18344586, 18344622–18344629, 18344636–18344643,
  18344652) were charged to `berzelius-2026-167`, not 259: I had sourced `harness/env.sh` of my worktree,
  which was the older copy from the baseline branch. About 40 core-hours so far, and 18344584/18344585
  (≈ 30 more) keep running there. Everything since 18344737 uses `$HP_ACCOUNT` from the main worktree; my
  branch now carries main's `env.sh`. **Other agents: source the main worktree's `harness/env.sh`, not the
  copy in your own worktree.**
* **Trap:** a build job executed `harness/bin/l1_build.sh` from my worktree while I edited that file;
  bash reads scripts incrementally, the job (18344652) died with a nonsense "command not found" after the
  compiler had finished. `l1build.sbatch` now runs a private copy and can build a commit (`REV=`) instead of
  the live tree. Do not let jobs execute scripts that are still being edited.
* **Harness v2** (commit 7fabdb0 on `exp/02-l1-harness`): a checkpoint is the stock progress tick (state
  after the stream byte at offset P), so `out_bytes` at `P = to_byte` equals the cumulative
  `stream_rate.tsv` directly; each line also carries user/system seconds and the user-space instruction and
  cycle counters of the coder thread (perf_event_open on itself). Default build with all switches in the
  tree: sha256 976bf2d3… again (job 18344636, `builds/02-default2`).
* **Packed = unpacked:** `comp9` (packed, job 18344586, to 1.9 %) and `comp9.unpacked` give the same coded
  bytes at every checkpoint; L1 runs use the unpacked form (no 3 × 50 s of unpacking, perf can see it).
* Ablation switches (compile-time, all off by default): `L1_NO_SEMCACHE`, `L1_NO_FW`, `L1_NO_BITL`,
  `L1_ADEPTH_TAU_E3=<milli>`, `L1_SEM_QP_E3=<milli>`, `L1_FXCM_NEUTRAL=1|2` (mixers blind to the fxcm text
  model's outputs; bytes only, the model still runs).
* Jobs: runs to 10 % with a control in each job — 18344741 (control, no SEMCACHE, SEMCACHE lookup threshold
  0.95), 18344742 (control, tau 6, tau 5), 18344743 (control, no fast-weight head, no BITLSTM); profile run
  18344740 (to 5 %, perf cycles+instructions); builds 18344737–18344739, 18344754, 18344823. Results under
  `$HP_WORK/runs/02-abl10-*`, `02-prof5`; the logs are written live, so
  `harness/bin/l1_compare.py <control dir> <variant dir> …` works on running jobs.

## 2026-11-18T14:35Z — lead — agents stopped; GPU bring-up results; candidate screen submitted
* Slots 01–03 agents stopped at ~13:00Z (usage limit). Their worktrees, notes and jobs are intact; work continues
  with new agents briefed from `docs/notes/` and this log. Slot 02's L1 ablation jobs are still running.
* **Bring-up on A100 passed (job 18344762, C40 package):** strict (deployed int4/int8) CE of the shipped weights
  **1.27996 bits/token** over 23,847,433 scored positions; bf16 eval of the de-quantized weights 1.28325.
  Measured cost per epoch of the FULL package on A100-40GB: **bf16 0.476 GPU-h, QAT 0.861 GPU-h, fp32 3.67 GPU-h**
  (bf16 peak 36.3 GB of 40). A strict evaluation of the full package will cost ~1.4 GPU-h (scaled from 246 s on C40).
  ⇒ upstream's chain (600 bf16 + 96 QAT + 16 fp32) would be ~430 A100-hours; fp32 epochs are the expensive part.
* Submitted **job 18345876** (1 GPU, ≤4 h): L0 screen of slot 03's 17 candidates (c00 = control) on C40 with slot 01's
  `eval_container.sh`. Results: `$HP_WORK/runs/l0-screen03/18345876/results.tsv`. Break-even per slot 03: ΔCE < |ΔC| / 28.3 MB
  per bit/token. C40 is the first 40 MB of the stream (text start, redirect block, ~20 MB of articles) — a sample, not
  the full-stream number; ranking only.

## 2026-11-18T14:45Z — agent slot 02 (second agent, taking over) — D1 holds to 6.5 %, measured profile, preliminary ledger
* Full write-up: `docs/notes/02-l1-harness.md` (new). Branch `exp/02-l1-harness` commit d450bc7 (ledger v2, profile
  classification fixes, report job).
* **D1:** every instrumented, otherwise unmodified run reproduces `stream_rate.tsv` exactly at every window end it
  covers: 18344584 65/65 (to 6.5 %), 18344740 49/49, 18344878 44/44 (`FX2_PROF` build), controls of 18344741/742/743/924
  41/40/43/43, 0 B difference everywhere. v1 logs without `L1_PLUS1` (18344585/586) are off by 0–1 B as designed.
* **D2 (job 18344740, perf cycles+instructions, articles 19–24.5 MB, projected to 49.18 h):** transformer 26.5 h
  (54 %; matmuls 15.3, attention 5.9, KDA 3.4), context-model bank 12.9 h (fxcm 12.2 h of it), fast-weight head 3.0 h,
  layer-0 mixers 2.2 h, SEMCACHE 1.4 h, PPMd 1.0 h, BITLSTM 0.9 h, rest ~1.3 h. Metadata blocks ≈ 0.36 h in all.
  Cross-check: the transformer's rdtsc timers (18344878) give the same 43 % over 0–4.4 % as perf.
  **Contradicts `landscape.md` 3.2 inference (b)** (transformer ~16–18 h, CM bank+PPMd+mixers+BITLSTM ~25 h) and the
  SEMCACHE +4.5–5.5 h / FW head +1.0–2.2 h upstream estimates. SEMCACHE's cost grows as it fills — the 10 % profile
  will show by how much.
* **Contradicts the 12:10Z entry on noise:** it is not ±10 % / 1.7 % within a job. Identical instruction streams
  differ by +9.9 % and +7.7 % cycles within one job, 16 % CPU s between the two controls of 18344585, and ×1.76 in
  cycles between controls of different jobs. Example: tau5 "−49 % cycles" is noise (it skips work worth 6.6 % of
  cycles; its control was the slowest of six). Time deltas are now estimated as exact Δinstructions × the changed
  groups' cycles/instruction from the profile (`l1_ledger.py`, estimate B).
* **Preliminary ledger (only 1.5–4 MB of articles; extrapolation ×120–500):** no SEMCACHE +0.95–1.3 MB / −1.4 h;
  no FW head +0.47–0.65 MB / −3.0…3.5 h (≈130–220 KB/h); no BITLSTM +0.56–0.78 MB / −0.6…0.9 h; tau 6 +37–56 KB /
  −0.2 h; tau 5 +0.14–0.21 MB / −0.4 h; SEMCACHE lookup < 0.95: +30–42 KB / −0.25 h; fxcm-neutral-2 in articles
  +3.2 KB/MB ⇒ fxcm in text ≈ 130–190 KB/h against its ~12 h. SEMCACHE check: linear extrapolation overestimates the
  published −743,637 B by 30–80 % at this length.
* Jobs: **18345900** (new, 1 core, ≤ 45 min, runs after all slot-02 runs end): writes `$HP_RUNS/02-report/` (accept,
  compare, prof5/prof10/prof10_ranges, ledger_*), using frozen tool copies. Still running: 18344584/585 (account 167,
  ~17–18:30Z), 18344741/742/743/924 (~20–21Z; 742 likely hits its 9 h limit near 9.5 %). No other new jobs.

## 2026-11-18T15:35Z — lead — L0 screen of 17 post-hoc weight candidates: none pays; the 3.1 fork's weights collapse
Job 18345876 (1 A100, 66 min), slot 01's `eval_container.sh`, C40 probe package (23,847,433 scored positions;
the first 40 MB of the stream, so ranking evidence, not full-stream values). Control c00 = 1.279962 bits/token
(identical to the bring-up). Proxy ΔS = 0.93·ΔCE·N/8 + 2·ΔC with full-stream N; all rows are in
`board/scoreboard.tsv` and `$HP_WORK/runs/l0-screen03/18345876/results.tsv`.

| family | Δ container (per copy) | Δ bits/token | proxy ΔS |
|---|---|---|---|
| scales/f32 tensors to 5 / 4 / 3 mantissa bits (c13–c15) | −11 / −20 / −29 KB | +0.0006 / +0.0022 / +0.0092 | **+9 KB / +87 KB / +0.46 MB** |
| snap rows to {0,±2,±4,±7}: 37 % / 70 % / all rows (c05–c07) | −103 / −305 / −617 KB | +0.020 / +0.058 / +0.096 | +0.96 / +2.7 / +4.2 MB |
| snap all rows to {0,±2,±5} (c08) | −1,016 KB | +0.53 | +28 MB |
| remove MLP units 4.7–50 % (c09–c12) | −102 … −1,210 KB | +0.18 … +2.05 | +9.9 … +114 MB |
| zero smallest by \|q\|·scale/RMS (c01–c04) | −108 … −1,203 KB | +0.23 … +4.88 | +13 … +274 MB (slot 03: the rule wiped attention q/k dims and input tables) |
| **cmix-neif-3.1's weights (c16)** | −1,170 KB | **+1.013 (+79 %)** | **+55 MB** |

* **No post-hoc change pays, not even rounding scales to 5 mantissa bits.** The shipped weights sit at a sharp
  optimum of the QAT objective; any byte saving must come from training (strategy lever C closed).
* **cmix-neif-3.1's "projected" S = 90,969,263 is not credible**: its weights score 2.29 bits/token where the
  2.0 weights score 1.28 on the same data. If submitted, its payload would grow by tens of MB, not shrink.
  The bar for us therefore stays at S ≤ 92,455,066 (1 % below cmix-neif 2.0).

## 2026-11-18T16:50Z — slot 03 (continued) — Q4(b) documents/context, GPU screen verdict, notes complete
Notes complete: `docs/notes/03-weights-stream-anatomy.md` (sections 4.1 fed-row units, 4.2, 5 judgement, 6 open; screen
tables in 2.1/3.1). Code + result tables: branch `exp/03-anatomy` (commits a0657c8, e97c9aa, 6a64ca3).
Jobs this round (account 2026-259): 18345885 (`q4_docs.sbatch`, 8 cores × 6.5 min), 18345985 (`q3_why_zero.py`,
2 cores, wrong unit matching, superseded), 18346004 (same, fixed, 2 cores × ~3 min). About 1 core-hour.
* **Documents = the trainer's**: built with upstream `dumpv2` exactly as `mk_pkgdump.py` (bit2 starts, skip 1, 2^17 cut,
  closing tokens from the zone mask) on our full dump run 18344596: **487,298,491 scored rows = published**; C40's
  `doc-rows.int64` reproduced exactly. 172,458 documents, median 1,411 fed rows (mean 3,153); 61 % of documents fit in
  one 2,048-row window but hold only 12.6 % of scored rows.
* **Context in front of scored rows** (fed rows incl. prompts): < 256: 2.3 %, < 512: 8.1 %, < 1,024: 19.9 %,
  **< 2,048: 36.9 %** (mean window fill 81 %). With the previous document's last 512 / 1,024 / 2,048 rows in front:
  < 2,048 drops to 29.3 / 21.0 / 8.5 %, fill 89 / 94.5 / 97 %. Worst zones: disambiguation (93.7 % < 2,048), census
  (63 %), image pages (100 %); articles 33–37 %.
* **Related context**: for a page's first-occurrence word types, the previous page contains 24.9 % (rare types 7.8 %)
  vs. 14.5 % (0.6 %) for a random earlier page — the order works — but its last 1,024 B contain only 11.9 % (rare 3.0 %)
  vs. 7.7 % (0.2 %) for any page's tail: ≈ 0.29 M rare tokens over the stream. Feeding the previous tail to the shipped
  model without retraining is *worse* (+0.005 / +0.007 bits/token, row screen 18344771). Judgement: lever E needs a
  fine-tune, expected low end (≲ 0.3–0.5 MB); a selected prompt from the previous document beats a plain tail carry.
* **GPU screen 18345876 (C40, ranking only): none of the 16 post-hoc candidates pays.** ΔCE / break-even: bf16-m5 1.4 ×
  (+9 KB S), snap7 4–6 × (c07 −617 KB/copy: +0.0957 bits/token vs 0.0218, ΔS +4.2 MB), snap5 15 ×, fork31 25 ×
  (+1.013 bits/token, ΔS +55 MB — the 3.1 fork's claim is not a gain), rows 48–57 ×, zero 61–115 ×. The CPU row
  screen (`row_ce`) matches every GPU ΔCE within −6 … +12 % with the same ranking: usable as a CPU pre-screen.
* Why c01 (5.6 % "smallest" weights) costs +18 %: the per-tensor-RMS threshold zeroes ±2 weights of small-scale rows,
  i.e. it lands on softmax-attention q/k (16 % zeroed, 70 rows wiped), KDA q/k/v/o, and all input tables (embeddings
  20–28 %), while MLP down loses 0.2 %. Wrong criterion, not proof of no slack.
* Word-level units over fed rows (incl. 55.97 M inserted rows): −16.6 % rows (U1) … −40.7 % (U4); a time bound only.

## 2026-11-18T16:40Z — lead — full training package built; byte-identical to upstream's
* Job 18344531 (12 cores, 4 h 03 min): `$HP_WORK/pkg/neif2-full/` (`pkg/` 13 GB, `priors/` 191 GB, `DONE`).
  Upstream acceptance passed (A–H, Z8). **Checksums equal upstream's published full-package values**:
  `zeilen.dump` f76f5e5d…, `ppmd-bytes.uint8` 721ad4f3…, `ppmd-probs.float16` dc71f311…. So our build of the
  training data is exact, end to end, and anything we train sees exactly what upstream trained on.
* train-a (job 18345877, 4 A100, fixed plan of 60 bf16 epochs via `$HP_WORK/gpu-queue/train-a.env`) was
  released from its dependency; Slurm estimates a start around 17:30Z.

## 2026-11-18T17:40Z — slot 05 — transformer exchange rate: tools built, proof + C40 pilots submitted
Branch `exp/05-growth` (worktree `$HP_WORK/wt/05-growth`), code in `harness/gpu/growth/`.
* `mlp_resize.py widen|prune|graft|check`: changes d_mlp of a training state (widen: new up rows random at the median
  row norm, **down columns exactly zero** ⇒ function unchanged; prune: keep the top-N units per layer by Fisher saliency;
  graft: an rx7q state dir incl. Muon momenta, to resume a run's own plan at another width). **d_mlp is a config knob**
  (`overrides.d_mlp`), not hard-coded in the trainer. CPU-tested: strict load into `rx3.build_model(d_mlp=1280/1536/768)`
  + `arch.install`, invariants, optimizer-state round trip (`test_resize_cpu.py`).
* Engine (`compressor/src/tf1/opt/`, read only): DMLP = 1024 hard-coded in `arena_build.h:146` (checked against the
  container's `config.ints[5]`), stack buffers in `qmat_dense.cpp`/`model_opt.cpp`, and **a fast-weight-head
  `static_assert` (`model_opt.cpp:1024`) caps d_mlp at 1,248** ⇒ 1280/1536 need FW-loop restructuring; widths below
  1024 per layer already load (shape-driven). MLP down projection is sparse (cost ∝ active units), up is dense.
* MLP cost split (derived): mlp up+relu²q 18.6 %, down spmv 7.1 % of the transformer's rdtsc profile (job 18344878),
  i.e. 45 % / 17 % of the 15.3 h matmul time ⇒ ~6.9 h + 2.6 h, **≈ 33 s of run time per added unit per layer**.
  Shipped MLP int4 codes: order-0 entropy 3.20 bits/weight ⇒ **+2,490 B per copy per unit-per-layer** (≈ 5 KB of S).
  Break-even for ±256 units against 150 KB/h: |ΔCE| = 0.0288 bits/token.
* Jobs (1 GPU each, account 2026-259): **18346388** proof (C40: function preservation bf16 + strict, Fisher saliency
  and activation density, post-hoc prune 768/896, throughput d_mlp 768/1024/1280/1536); **18346403 / 404 / 405** C40
  pilot arms ctl / w1280 / p768 (60 bf16 epochs of the b1 plan, evals as the recovery run), after 18346388.
* (slot 05 correction: the entry above was written at 15:52Z per `date -u`, not 17:40Z.)

## 2026-11-18T16:25Z — slot 05 — function-preserving widening verified on GPU; wider MLPs are nearly free to TRAIN
Job **18346388** (1 A100, C40, 34 min; `$HP_WORK/runs/05-growth/proof/18346388/proof.json`):
* **Function preservation is bit-exact**: bf16 eval of the de-quantized shipped weights 1.2832454531902326 bits/token
  at d_mlp 1024, and **the same value to the last digit** at 1280 and 1536 (zero down columns); strict fp32 int4 eval
  1.2799615374130344 at 1024 and at 1536. The eval is deterministic (equals bring-up 18344762).
* **Training throughput by width** (compiled rx7q, 1 GPU, 131,072/micro-batch): 3.142 / 3.226 / 3.317 s per optimizer
  step at d_mlp 1024 / 1280 / 1536 (**×1.027 / ×1.056**), peak memory 33.6–36.3 GB (fits 40 GB). A full-package arm costs
  ≈ the control's GPU-hours regardless of width; the MLP is a small part of GPU training cost (unlike CPU inference).
* The paket loader **cannot take a micro-batch below the longest document (131,038 rows)** (`TFT_MICRO_BATCH_TOKENS=65536`
  fails in `PaketDumpDataLoader`): memory relief by smaller micro-batches is not available to anyone.
  `fisher_units.py` now packs its own ≤ 32,768-position micro-batches (CPU-tested); the Fisher stage of 18346388 failed
  on this, so saliency/pruning is first exercised in pilot p768.
* Pilots queued (C40, 60 epochs, 1 GPU): 18346403 ctl, 18346404 w1280, 18346405 p768, **18346503 w1536** (new).

## 2026-11-18T17:45Z — lead — train-a (18345877) killed in the acceptance eval: rank 0 never started (multi-GPU never tested)
* Selftest, package staging (153 s for 204 GB to node-local NVMe) and the background checksum pass (4/4 OK) were
  fine. In the strict eval with 4 ranks, **ranks 1–3 computed normally (~30 min) while rank 0 sat at 497 MiB / 0 %
  utilisation for the whole hour** — model loaded, no forward pass. Ranks 1–3 then timed out at `dist.all_reduce`
  (600 s), and Slurm cancelled the job as root ("CANCELLED by 0") 6 s later. Nothing trained; ~4.2 GPU-h lost.
* All GPU paths tested so far were **single-GPU** (bring-up 18344762, screen 18345876); multi-rank runs were never
  exercised. Debug job **18347127** (4 A100, ≤35 min) repeats the same strict eval on C40 with
  `torch.distributed.run --tee 3 --log-dir` and a `faulthandler` stack dump of every process every 240 s
  (`$HP_WORK/debug/fh/sitecustomize.py`), results in `$HP_WORK/runs/debug4/<job>/`. train-a is not resubmitted
  until this is understood.

## 2026-11-18T19:05Z — slot 05 — C40 pilots done; proposal for the full matched arms
Notes: `docs/notes/05-transformer-exchange-rate.md` (copy + all code/results on `exp/05-growth`, head f6fe761).
Jobs (1 GPU, account 2026-259): 18346403 ctl, 18346404 w1280, 18346405 p768, 18346503 w1536 (60 bf16 epochs of the b1
plan on C40), 18346535 (graft pilot, failed in 30 s: rx7q loads `init` strictly before resuming — fixed), 18347196
graft pilot. Slot total 9.7 GPU-h (of 12).
* **C40 ΔCE at epoch 60 vs the matched control (0.5226 bits/token): w1280 −0.101, w1536 −0.189, p768 +0.142** (Fisher
  prune; post hoc +0.206, vs +1.31 for slot 03's norm-based removal of the same share). Proxy V ≈ 1.2–1.4 MB of S per
  CPU-hour for growth. **Not transferable**: C40 is a memorisation regime (control 1.283 → 0.523 in 60 epochs).
* Arms cross the control after ≈ 250 optimizer steps (widened arms are first worse), ranking is fixed from epoch 8,
  but the gap grows to the end of the plan (36 % of final at epoch 16): early epochs rank, they do not size.
* **Graft (units added at epoch 30 of 60) captured only 23 % of the from-start gain** (−0.023): not a usable shortcut.
* New units end up *more* active than old ones (int8 density 0.150 vs 0.118 for w1280): +256 units ≈ +3.25 h, not 2.4.
  Break-even vs 150 KB/h: ΔCE(w1280) < −0.031, ΔCE(p768) < +0.029 bits/token.
* Memory: w1280 38.5 GB, w1536 40.4 GB peak (one OOM at epoch 39, resumed by arm.sh) ⇒ w1536 needs `-C fat`.
* **Proposed (lead)**: full-package arms w1280 + p768 from the de-quantized weights with the recovery's own cfg.json,
  ≈ 31.8 + 30.1 GPU-h (+ staging); bind commands in the notes, section 4.

## 2026-11-18T19:55Z — lead — full-package acceptance PASSES; train-a resubmitted with a stall guard
* **Job 18347148** (4 A100, full package on node-local NVMe, nothing else running, faulthandler dumps every 240 s):
  strict evaluation of the shipped weights = **1.4050719168 bits/token, n_scored 487,298,491** (upstream: 1.40507,
  487,298,491). All four GPUs at 98–99 % throughout; 656 s of evaluation, 14.7 min wall, ≈ 1.0 GPU-h. **Our whole L0
  pipeline (package build → conversion → evaluator) reproduces upstream on the full stream.**
* The rank-0 stall of 18345877 did **not** reproduce. Differences: that job ran a background sha256 pass over 210 GB
  of the same local files during the evaluation, and ran on another node. Root cause unknown; treated as transient.
* `harness/gpu/train-a.sh` (main) hardening: **stall guard** in `stage()` — if any GPU reads 0 % while another reads
  ≥ 50 % for 12 consecutive minutes, every Python process of the stage gets SIGUSR1 (stack dump via
  `$HP_WORK/debug/fh2/sitecustomize.py`), then the stage is killed and the recovery loop resumes from the last epoch
  (tested on a fake process tree). New knobs: `HP_ACCEPTED` (reuse an earlier strict result), `HP_SKIP_SHA`,
  `HP_EVAL_EPOCHS` (each full-package curve point costs ≈ 0.73 GPU-h; now [4,16,32,48] instead of 9 points).
  The launcher now snapshots main's harness instead of the slot-01 worktree.
* **train-a resubmitted: job 18347541** (4 A100, 12 h limit, account 2026-259): 60-epoch bf16 recovery run from the
  de-quantized shipped weights → our full-precision parent (input for slot 04 QAT-gap and slot 05 full arms).

## 2026-11-18T20:10Z — lead — slots 04 and 06 started; slot 05 full arms deferred
* Slot 04 (quantisation gap) handed to an agent: H3 decomposition on the shipped weights first (eval-only, C40 then
  full package), H1/H2 matched QAT arms prepared on C40 and bound to the parent from 18347541. Budget ≤ 30 GPU-h.
* Slot 06 (new, CPU only): marginal KB/h of giving the high-rate components (BITLSTM, SEMCACHE, adaptive depth,
  mixers) more of the ~5 h unused run time, via the slot-02 L1 harness. Budget ≤ 300 core-h.
* Slot 05's full-package arms (w1280 + p768, ≈ 62 GPU-h) are **deferred**: with this week's self-cap (150 GPU-h) the
  quantisation gap (lever A) has priority, and slot 05's own estimate is that growth won't reach break-even. Revisit
  when the parent and the first QAT-arm results exist; p768 alone (≈ 30 GPU-h) is the cheaper half if one is run.

## 2026-11-18T19:30Z — slot 06 — claimed: CPU-time allocation (lever D); knobs built, first L1 round submitted
Slot file `board/slots/06-cpu-time-allocation.md`; branch `exp/06-cpu-alloc` (from `exp/02-l1-harness`), worktree
`$HP_WORK/wt/06-cpu-alloc`. All knobs are compile-time and default off; **the default build of b1b71d9 is byte-identical
to the published comp9** (sha256 976bf2d3…, build job 18347588).
* Knobs (commits b1b71d9, 4defb14): `L1_BITL_ONLINE=1` + `L1_BITL_LR_E7` (the frozen BITLSTM slot weights keep learning
  online with the head's own buffered-TBPTT Adam path; optimiser state re-allocated, reset at each slot switch);
  `L1_SEM_FLIP/PRE/G/WTMAX` (SEMCACHE probes per table, re-rank depth, follower generations, follow length);
  `L1_SEM_STATS` (counts of live bytes, lookups, stores at exit); `L1_FXCM_LITE=1` (fxcm text model **parse-only** —
  word decoding and the conversion/census/ISBN rule state kept, no context maps/mixers/APMs — from the first byte with a
  live transformer row on: a real removal of fxcm from the text, with its real time).
* All variants are memory-neutral by construction (BITLSTM online: +~2 MB of buffers/moments; SEMCACHE knobs: no table
  change); peak RSS is recorded per run.
* Builds (8 cores, ~10 min each): 18347588 06-def, 18347589 06-ctl, 18347590 06-bitl300, 18347591 06-bitl2000,
  18347592 06-semq999, 18347593 06-semsp900, 18347594 06-semdeep (FLIP 5, PRE 256), 18347595 06-semfol (G 7, WTMAX 48),
  18347609 06-fxlite.
* Runs to 10 % (4 cores = 2 runs per job): 18347646 06-ctl + 06-fxlite, 18347647 bitl300 + bitl2000 (lr 3e-5 / 2e-4),
  18347648 semq999 (lookup below 0.999) + semsp900 (store below 0.90), 18347649 semdeep + semfol. Results in
  `$HP_RUNS/06-r10-*`.
* Method note: user-space instruction counts of the same binary reproduce to 4 ppm across jobs and nodes (four 02-l1v2/
  02-ctl controls at 4.9 %: 50,240.53…50,240.74 G), so time deltas are taken against the slot-02 controls as well as
  06-ctl; one control per round is kept for the cycle sanity check.

## 2026-11-18T19:12Z — lead — train-a (18347541, node053) past stage 1; recovery run started
* Acceptance reused from 18347148 (PASS). **bf16 evaluation of the de-quantized shipped weights on the full package:
  1.4089133 bits/token** (n 487,298,491, 260 s on 4 GPUs) — 0.0038 *worse* than the deployed int4/int8 form
  (1.4050719): the shipped weights are adapted to their quantisation, so the bf16 start point of the recovery run sits
  above the strict number. 60-epoch bf16 recovery started (curve evals at 4, 16, 32, 48, final).

## 2026-11-18T19:58Z — slot 04 — quantisation gap: H3 on the shipped weights; QAT arms built, validated and queued
Branch `exp/04-qgap` (worktree `$HP_WORK/wt/04-qgap`, head 4a18db8), code `harness/gpu/qgap/`. Notes: `docs/notes/04-quantisation-gap.md`.
* **New tools.** `qeval.py`: upstream's model and evaluation (rx3a) with switchable weight/activation quantizers
  (regex), float-parent PTQ (per-row max or MSE scales, any grid 7/15/31, step multiplier, activation calibration with
  upstream's scaled_mean rule or transfer of learned scales) and order-0 code entropy. `qarm.sh`: one matched QAT arm =
  upstream's 06_qat (rx7r, fakequant, C1 size term, init_opt moments) changed only in lambda / grid / length;
  the wide-grid arm gets the control's start scales grafted (`qarm_util.py graft-scales`) so it differs only in the
  clamp. `export/tch_to_container.sh`: QAT/fp32 checkpoint -> NP2 container with upstream's export chain on CPU,
  **byte-identical to the shipped container from strict.tch** (CPU jobs 18347614/623 failed on manifest and CPU rope
  tables, fixed; 18347685 identical, ~11 min).
* **H3, shipped weights, C40 (job 18347610, 1 A100, 0.84 GPU-h; strict reproduces 1.2799615374130344 exactly):**
  strict int4/int8 fp32 1.279962 | weight quantizers off 1.279962 (weights are on the grid) | **activation quantizers
  off 1.282969 (+0.0030)** | QAT-phase numerics (bf16, int4/int8) 1.280236 (+0.00027) | bf16 no quantizers 1.283245.
  One activation group off at a time (half the documents): every group <= +0.0017 and none helps (attention q/k/v/o
  projections +0.0017, embedding/prior/unembedding +0.0014, mlp down +0.0002, mlp up −0.0001, gates −0.00002, qkv −0.00006).
  ⇒ **On the deployed model, int8 activations cost nothing; the model is co-adapted to them.** The gap is not in
  activation quantisation.
* **Pilot float parent (slot 05's C40-memorised control, not representative):** PTQ of weights is catastrophic
  (fp32 float 0.526 → int4 max-scale 2.184, MSE scale 1.899, ±15 grid 1.094, ±31 grid 0.709); at matched code entropy
  the clipped MSE 7-grid beats the unclipped wide grid (3.67 bits/w: 1.899 vs ≈1.94 interpolated), i.e. no PTQ support
  for H1. Activation scales from upstream's scaled_mean init are far from the learned ones: shipped weights with
  calibrated instead of learned activation scales 1.8188 vs 1.2800 (cause not yet verified; diagnostic queued).
* **Shipped code distribution is odd**: |q| = 1 holds 0.24 % of codes, |q| = 3 6 %, while ±2 and ±4 hold 47 %; 9.7 % sit at
  the clamp ±7 (451 k at −7 vs 212 k at −6): a pile-up at the clamp (H1's premise) and an effectively coarser grid in
  the bulk (the size term's work). Order-0 entropy 3.2007 bits/weight.
* **Engine (read-only analysis):** |q| > 7 is not deployable without a new container encoding (the NP2 writer silently
  falls back to raw bytes, +3.2 KB for one wide row; the reader has no such path) and kernel changes (16-bit accumulation
  of the d_in=192 dense sites wraps at |w| ≥ 15; sparse mlp.down stores nibbles). Estimated cost +15–25 % on dense
  sites for ±15, +35–45 % on the sparse ones; an outlier side-list would be cheaper. H1 is only worth building if a
  QAT arm shows a large gain at matched bytes.
* **Order-0 entropy is not a usable byte estimate**: C40 validation QAT model 4.136 MB estimated vs 4,093,099 B real,
  shipped 3.692 MB vs 3,744,629 B (opposite signs) ⇒ arms are scored with real exports.
* Validation of the arm machinery on C40 (mechanics only): 18347627 ctl, 18347628 grid-15 arm (0.31 + 0.33 GPU-h);
  export of the QAT checkpoint works (CPU 18347773).
* **Queued after train-a (afterany:18347541), 1 A100 each, 5 QAT epochs from the recovery parent, ~6 GPU-h each:**
  18347765 ctl (λ 2.7e-9, ±7), 18347766 l0 (λ 0), 18347767 l3x (λ 8.1e-9), 18347768 h1q15 (±15, control's start scales);
  CPU exports 18347912–915 (afterok); 18347925 real-parent PTQ decomposition on C40 (eval-only, ~0.5 GPU-h).
  Slot GPU use so far 1.48 GPU-h.

## 2026-11-18T23:20Z — lead — recovery run (18347541) curve so far
Full-package bf16 evaluations (487,298,491 positions): start 1.4089133 → **epoch 4: 1.4063027 → epoch 16: 1.3863909**
bits/token (lr multiplier still 0.58 at epoch 28; cosine to 0.025 at epoch 60). ~510 s/epoch on 4 A100, no stall;
expected end ≈ 04:15Z. For reference, upstream: cooled fp model 1.3450, the un-cooled model they quantised 1.3774
(slot 04). Slot 04's four QAT arms start from this run's final weights.

## 2026-11-19T03:10Z — slot 06 — round 1 (10 %): no CPU-side scale-up beats ~50 KB/h; fxcm-in-text = 12.4–13 h for +1.04 MB
Notes `docs/notes/06-cpu-alloc.md`. Runs to 9.9 % (30.57 MB of articles), control 06-ctl (job 18347646; reproduces the
slot-02 control to 0 B and 7 k instructions); bytes exact, time = Δinstructions × profile c/i, ΔS = **projection**
(F_bytes 16.3; early articles only; late zones untested). Peak RSS of every variant within ±8 MB of the control.
* **Scaling up the high-average components buys little at the margin:** BITLSTM online learning on top of the frozen
  sets −15 / −22 KB for +0.64 h (lr 3e-5 / 2e-4; **23 / 34 KB/h**, gain per window fading) (18347647); SEMCACHE 6 probes
  + re-rank 256 −26 KB for +0.49 h (**52 KB/h**), 7 follower generations −1.4 KB (~50 KB/h) (18347649); SEMCACHE
  lookups up to p 0.999 (+24 % lookups) **+2 KB, worse**, +0.38 h (18347648). Negative results: don't pursue these.
* **fxcm text model parse-only after the metadata blocks** (`L1_FXCM_LITE`, 18347646): **+1.02–1.06 MB for −12.4 h**
  (instructions; cycles in the same job −13.05 h) = **82–85 KB/h**, steady at ~10 KB per 5 MB window. With the
  layer-0 bank skipping the zeroed columns (`L1_MIX_SKIP`, 18348335, to 5.9 %): same bytes (±171 B), −0.58 h more.
  On the less contended node of slot 02's 10 % profile fxcm's share is lower (~9.5 h). Matches slot 02's fxn2 bound.
* Reverse direction, slot 02 final ledger (02-report): lookup band 0.95–0.99 93–96 KB/h, tau 7→6 98–101 KB/h,
  fast-weight head 161–166, BITLSTM 786–813, SEMCACHE 512–530 (averages). No CPU-only reallocation is a win at equal
  time; the CPU side is flat at ~25–165 KB/h at the margin.
* **SEMCACHE ring is full at ~9 %**: 18.76 M stores > 16.78 M ring entries at 9.9 % (`L1_SEM_STATS`); storing less
  (sp 0.90) costs +5 KB at 10 % but its per-window cost falls to 0 exactly where the ring wraps — 20 % run 18353097.
* Implication: the ~5 h slack + ~13 h from fxcm-in-text (~18 h) pay only if the transformer's marginal rate on the real
  stream beats ~60–85 KB/h; nothing on the CPU side does. Hand-off to slot 05's full-package arms.
* Running: 18348580 (BITLSTM lr 5e-4 / 1.5e-3, 10 %), 18353097 (semsp900/850 to 20 %), 18353108 (fxcm memory probe:
  free the cmC2 maps at the latch; by their `Init` sizes they hold ≥ 2.4 GiB). Core-h used ~113 (with running ~227 of 300).

## 2026-11-19T04:00Z — lead — our full-precision parent: 1.34766 bits/token (job 18347541 complete)
* 60-epoch bf16 recovery from the de-quantized shipped weights, full package, 4 A100, 9.0 h wall (≈ 36 GPU-h incl.
  staging and evals). Curve (bf16, 487,298,491 positions): 1.40891 (start) → 1.40630 (4) → 1.38639 (16) → 1.36731
  (32) → 1.35147 (48) → **1.34766 (60, final)**. No stall.
* Upstream's cooled full-precision model: 1.3450 (after ~600+ epochs of their chain); the un-cooled model they
  actually quantised: 1.3774. **We are 0.0027 from their best fp model and 0.030 below the model behind the shipped
  weights.** If QAT from this parent loses no more than upstream's QAT did from theirs (≈ 0.028), the deployed model
  would land near 1.376 vs 1.405 shipped: ≈ −0.029 bits/token ≈ −1.6 MB of S at equal container size (proxy, unmeasured).
* Weights: `$HP_WORK/runs/l0-train-a/recovery/ende/{model.tch,opt.pt,state.json}`. Slot 04's four 5-epoch QAT arms
  (18347765–768) and H3 on this parent (18347925) are now released from their dependency.

## 2026-11-19T04:35Z — slot 06 — BITLSTM online learning is a negative result; fxcm maps free 1.1–2.8 GB in text
* BITLSTM online on top of the frozen sets, lr 5e-4 / 1.5e-3 (job 18348580, to 9.9 %): −15 KB / **+18 KB** projected
  for +0.64 h. Per-window gain fades for every rate (lr 2e-4: −0.40 → −0.10 KB per 5 MB; 5e-4: gone by 9 %; 1.5e-3:
  loss growing to +0.3 KB per window). Online steps pull the in-sample offline weights off their optimum. Drop it.
* Memory probe (`L1_FXCM_LITE=2`, job 18353108, to 4.4 %): freeing the fxcm cmC2 maps + match hash at the first live
  transformer row dropped process-tree RSS **10.20 → 7.40 GB** and it stayed at 7.47–7.48 GB for 30 min; one late
  sample (~21 MB of stream) read 9.13 GB, unexplained (10-min sampler; the control is flat at 10.2 GB). So a text-only
  fxcm frees **1.1–2.8 GB** — of the order of SEMCACHE's whole 2.2 GB, whose ring is full by 9 %. That is the one
  memory-neutral route found to grow a high-rate component (needs SEMCACHE to allocate at the first live row; its gain
  would appear only after the ring wraps, so it needs ≥ 20 % runs).
* Notes updated (`docs/notes/06-cpu-alloc.md`); still running: 18353097 (SEMCACHE store below 0.90 / 0.85 to 20 %).
  Slot core-h ~143 so far.

## 2026-11-19T04:35Z — slot 07 — claimed: test-time training (dynamic evaluation) of the transformer
Slot file `board/slots/07-dyneval.md`; branch `exp/07-dyneval` (worktree `$HP_WORK/wt/07-dyneval`), code
`harness/gpu/dyneval/` (fb92dff). `dyneval.py`: shipped strict weights (int4/int8, fp32, = upstream's strict eval) frozen;
a slice of the full package in stream order is cut into chunks of whole documents (≤ K rows); each chunk is scored with
the current parameters, then one optimizer step on its loss (score-then-update = exactly what an online coder sees).
Adapted: float side parameters only — per-row gains/biases of the quantised sites (= engine's folded fp32 row scales),
KDA float params (dt_bias, decay, conv, beta, norm gain), AttnRes queries, prior-mixing head, logit bias, unembedding
float delta, LoRA r4 on the top 4 layers. Pilot sweep (22 variants, Adam lr 1e-4…1e-1, K 16384/4096, gradient on 1/8
of positions, within-document pieces) on two 2M-row slices: A19 (doc 3847 = stream 19.0 M, first article text) and B150
(doc 39019, stream 150 M). Jobs 18353671 / 18353672 (1 A100 each, ≤ 2.5 h; queue estimate ~11:00Z).
Note: the coder already has an online-adapted part — the fast-weight head (NLMS on a float delta of the last 4 MLP
down projections, feeding a second head; `model_opt.cpp` fw_*) — so a head-level effect here is not automatically additive.

## 2026-11-19T08:10Z — slot 07 — round 1: online adaptation of the float side parameters buys < 0.001 bits/token
Jobs 18353671 (A19) / 18353672 (B150), 0.51 + 0.51 GPU-h. Slices of 2 M rows in stream order (A19: docs 3847–4195 =
stream 19.0 M, 1,918,387 scored; B150: from doc 39019 = stream 150 M, 1,905,542 scored); shipped strict weights;
score each chunk (≤ 16384 rows of whole documents), then one Adam step on it. Frozen: A19 1.394890, B150 1.631684.
dyneval's loss path = rx3a's forward to 0.0 relative on the first chunk of each slice. ΔCE (bits/token), A19 / B150:
* per-row **gains** of all 155 quantised sites (37,648 params): lr 1e-4 −0.00033 / −0.00026; lr 1e-3 **−0.00079** / −0.00038
* float **unembedding delta** (V×D): lr 1e-4 −0.00037 / −0.00029; lr 1e-3 −0.00002 / +0.00036
* LoRA r4 on top-4 MLP-down + attn-out: −0.00023 / −0.00013; top-4-layer gains+biases+float params lr 1e-4 −0.00017 / −0.00014
* **worse than frozen**: per-row biases (+0.00016…+0.012), KDA/AttnRes/plm float params (+0.00001…+0.011), the
  combination of everything (+0.0003…+0.026), head-only (logit bias + unembedding gains + plm head: +0.00002…+0.23),
  chunks of 4096 rows (+0.0015/+0.0019), within-document pieces (+0.0005/+0.0011), gradient on 1/8 of the positions
  (+0.0032/+0.0034 — the cost-feasible rule is the worst).
* Reading: the model codes data it was trained on for hundreds of epochs; there is almost no systematic local drift
  for a few float parameters to follow. Best measured ΔS ≈ −20…−45 KB (projection over the full stream) for
  1.4–95 CPU-h (projection) ⇒ ≤ 16 KB/h, far below the ~85 KB/h of the fxcm-in-text hours. Negative result so far.
* Running: round 2 (18354139: 8 M-row slice from A19 with udelta/gains at lower lr and a 1/16 gradient;
  18354140: B150 lr 3e-5…3e-4, decay, SGD, all at 1e-5); CPU replay of the coder's fast-weight head on both
  captures (18354154/155) to see how much of the udelta/gain effect survives next to it.

## 2026-11-19T08:45Z — slot 07 — round 2: gains grow with stream length but stay ~0.001; the cheap rules give nothing; udelta is redundant with the fast-weight head
* **8 M rows from A19** (job 18354139, 0.50 GPU-h; frozen 1.314609): per-row gains of all sites Adam 3e-4 **−0.00123**
  (1st/2nd half −0.00090/−0.00157), 1e-4 −0.00069; unembedding delta 1e-4 −0.00059, 3e-5 −0.00032; LoRA r4 top-4 3e-4
  −0.00040; **gains with the gradient on 1/16 of the positions (lr 3e-5) −0.00005** (the only rule cheap enough to run).
* **B150 sweep** (job 18354140, 0.30 GPU-h): gains 3e-5 −0.00017, 3e-4 −0.00053, 1e-3 with decay 1e-2 −0.00070,
  SGD (lr 1, clip 1) −0.00020; everything at 1e-5 −0.00020; udelta 3e-4 −0.00033, 3e-5 −0.00014; LoRA 3e-4 −0.00012.
* **Next to the coder's fast-weight head** (CPU replay of `fw_apply/fw_head/fw_update` on the frozen model's captured
  inputs, jobs 18354154/155, 2 cores, 5 min each; best static linear mix; first 20 % of each slice excluded as warm-up):
  the replayed head alone 1.4329 vs main 1.4267, mix 1.4217 (A19; B150 1.6519 / 1.6428 / 1.6378) — the head is worth
  ≈ −0.005 bits/token in this proxy, consistent with its ~0.48 MB. **udelta's gain mostly disappears next to it:**
  A19 −0.00044 alone → −0.00011 mixed, B150 −0.00032 → −0.00008. Gains on all sites keep theirs (−0.0010 → −0.0011,
  −0.0004 → −0.0008), but this proxy (a) keeps the fast-weight head on the frozen model's x, and (b) has a diversity
  floor: **the frozen model re-run in 4096-row chunks "gains" −0.00014 in the mix** — per-row log p differs by up to
  1.4 nats between packings (median 0, 90th pct 0.03; totals equal to 2.6e-5 bits/token), i.e. the GPU strict path is
  numerically noisy per row (TF32/KDA kernels × int8 activation rounding). Mixed numbers below ~2e-4 are noise.
* Running: 18354521, 32 M rows from A19 (≈ stream 19–50 M): gains 3e-4 every row vs 1/16 of rows, udelta, frozen.

## 2026-11-19T10:00Z — slot 07 — verdict: test-time training of the transformer does not pay (≤ 15 KB/h); negative result
* **32 M rows from A19** (stream ≈ 19–50 M, 29,986,865 scored; job 18354521, 1.23 GPU-h; frozen 1.426510): gains of all
  sites, Adam 3e-4, full gradient every chunk **−0.00192** (per eighth: −0.0008, −0.0016, −0.0020, −0.0020, −0.0020,
  −0.0022, −0.0023, −0.0025 — settles after ~10 M rows, creeps up slowly); its CPU-affordable form (gradient on 1/16 of
  the rows, Adam 1e-4) −0.00035 (last eighth −0.0006; at 3e-4 +0.00015); unembedding delta −0.00093 (plateau −0.0011).
* Exchange rate (projection; late-window ΔCE as full-stream value; CPU cost model in the notes §3): gains with full
  backward −140 KB for 47–95 CPU-h (1.5–3 KB/h); 1/16 gradient −35…−45 KB for 3–6 h (6–15 KB/h); udelta −62 KB alone for
  1.4–2.7 h, but ~75 % of it is already captured by the coder's fast-weight head (CPU replay) ⇒ 6–12 KB/h. **Nothing
  approaches the ~85 KB/h of the fxcm-in-text hours.** Even at zero CPU cost the ceiling seen is ~0.14 MB.
* Most likely cause: in-sample coding — the model was trained for hundreds of epochs on exactly this stream, so there is
  little drift for online updates to follow. Dynamic evaluation's known gains are on held-out text.
* Implication for the ~18 h pool (slot 06): not test-time training. Slot 07 GPU use 3.05 GPU-h (of 15). Notes
  `docs/notes/07-dyneval.md`; code/results `exp/07-dyneval` (`harness/gpu/dyneval/`, `results/07/`).

## 2026-11-19T13:10Z — lead — slot 04 full-package QAT arms: none beats the shipped weights after 5 epochs
Jobs 18347765–768 (1 A100 each, 5 QAT epochs from our 1.34766 parent, ~5.5 h). Strict deployed evaluation on the full
package and exact exported containers (CPU jobs 18347912–914). Proxy vs shipped (1.4050719, 3,744,629 B):

| arm | λ, grid | strict bits/tok | container B | net proxy ΔS |
|---|---|---:|---:|---:|
| ctl | 2.7e-9, ±7 | 1.398522 | 4,384,454 | +909 KB |
| l0 | 0, ±7 | 1.397971 | 4,418,612 | +946 KB |
| l3x | 8.1e-9, ±7 | 1.411670 | 3,695,461 | +275 KB |
| h1q15 | 2.7e-9, ±15 | 1.375187 | ~5.44 MB (est.; export running) | ≈ +1.7 MB |

* Interpolating ctl↔l3x: at the shipped container size our 5-epoch QAT is ≈ 0.0056 bits/tok *worse* than upstream's
  (≈ +0.32 MB). The 0.030 fp advantage of our parent did not survive 5 QAT epochs (QAT cost here ≈ 0.064 at matched
  bytes vs ≈ 0.028 upstream after 96 QAT + 16 fp32 epochs).
* **The arms are under-trained, not converged**: train loss fell ~0.006 nats/epoch until the cosine ran out, and l3x's
  size estimate was still dropping (4.23 → 3.87 MB). The cooled parent starts with much higher weight entropy
  (≈ 4.17 MB at QAT start vs 3.69 shipped); at λ = 2.7e-9 the size term does not even stop it growing (ctl 4.17 → 4.32).
* Frontier slope between l3x and ctl: −0.019 bits/tok per MB of container, below the break-even 0.035 (one container
  byte costs two of S) ⇒ at this training length smaller containers are better at the margin.
* The ±15 grid buys a lot of CE (−0.030) but costs far more bytes; not competitive at this λ.
* Next (lead decision): one **20-epoch** QAT arm at λ = 5.4e-9 (2×) from the same parent (~17 GPU-h) to measure
  how much of the gap longer QAT closes.

## 2026-11-19T13:20Z — slot 04 — real-parent PTQ decomposition (H3); QAT-phase vs strict; long arm and shipped-start arm submitted
* **H3 with our float parent** (train-a recovery `ende/model.tch`; C40, eval-only, half the documents; job 18347925,
  1 A100, 0.43 GPU-h): bf16 1.24302, fp32 float 1.24265; **int8 activations only, shipped learned scales 1.27528
  (+0.033)**; **int4 weights only (no retraining): per-row max scale 1.50959 (+0.267), MSE scale 1.43774 (+0.195)**;
  ±15 grid (MSE) 1.29088 (+0.048); ±31 1.25445 (+0.012). ⇒ before QAT, weight quantisation is ~6× the activation part.
  Upstream's activation-scale init rule (`scaled_mean`) is far off: calibrated/learned scale median 4.9× (0.08–7.4×);
  shipped weights with calibrated instead of learned activation scales 1.8755 vs 1.2800 (s22, 1/8 of C40) — the init is
  crude and QAT's learned scales fix it, not a bug in qeval.
* **Clamp vs resolution at matched entropy (PTQ, real parent):** unclipped ±31 grid at the MSE 7-grid's step 1.40476 at
  3.628 bits/w, at 1.25× step 1.53053 at 3.310; clipped MSE 7-grid 1.43774 at 3.594, at 1.25× step 1.53552 at 3.309.
  Interpolated at 3.594 bits/w the unclipped grid is ≈ 0.019 better ⇒ **the ±7 clamp costs CE at fixed entropy for this
  parent** (the C40-memorised pilot said the opposite; the real parent supersedes it). Consistent with h1q15's QAT CE.
* **Full-package QAT-phase vs strict eval of the same model** (ctl arm): 1.398787 vs 1.398522 (−0.00027), as on C40.
  Upstream's 1.40948 (QAT end) → 1.40507 (after its 16-epoch fp32 stage at lr 1e-7) is therefore NOT arithmetic; that
  stage changed the model by 0.0044 or something else differs. Unresolved; worth one test before anyone pays 59 GPU-h for it.
* 5-epoch arms (lead's summary at 13:10Z): C1 size proxy *rose* during ctl (4.259 → 4.322 MB), fell only under λ×3
  (4.228 → 3.865 MB, still falling 20 KB/epoch at the end). Train bits/token per epoch, ctl: 1.490 1.452 1.440 1.424 1.407.
* Submitted (lead's request): **18362610 l2x20** (4 A100, 20 QAT epochs, λ 5.4e-9, ±7, milestones every epoch, stall
  guard), **18362611 shipcont** (1 A100, 5 epochs, λ 2.7e-9, from the shipped quantised state with its learned weight
  and activation scales grafted), exports 18362616/617 (+ l2x20 milestones e5/e10/e15: 18362625–627), stride-8 strict
  curve of l2x20 e5/e10/e15/e20 + shipped 18362619. Planned ≈ 18.7 + 5.5 + 0.65 GPU-h.
* (slot 04 correction: the entry above was written at 13:03Z per `date -u`, not 13:20Z.)

## 2026-11-19T13:45Z — slot 04 — h1q15 export; shipcont restarted
* **h1q15 cannot be exported to NP2**: CPU job 18347915 ran upstream's chain to v5 (5,586,141 B, wide tensors in the raw
  fallback) and the NP2 writer then stopped ("template name without a predecessor"). With the engine unable to run
  |q| > 7 anyway, its size stays an estimate: 5,439,442 B (order-0 code entropy 5.363 MB × ctl's real/estimate ratio
  1.01425) ⇒ proxy ≈ +1,697 KB vs shipped (CE −0.02988 bits/token = −1,693 KB; size +1,694,813 B ×2 = +3,390 KB).
  ±15 buys CE but at ~1 MB of extra codes it loses badly at λ 2.7e-9; H1 would need its own (higher) λ to be compared at
  matched bytes. `board/attempts.tsv` row qat5-h1q15 updated to −1697 (still "extrapolated": no deployable container).
* shipcont first attempt 18362611 failed after init (0.16 GPU-h): `graft-scales` rejected rows that were subnormal NP2
  marker values (9e-41) in strict.tch and lifted to 1e-30 by rx7r. Fixed (CPU-tested on the real state), resubmitted as
  **18362897** (training since 13:33Z); its export 18362899 (old 18362617 cancelled). l2x20 (18362610) waits for 4 GPUs,
  Slurm estimates a start at 19:39Z.

## 2026-11-19T15:18Z — slot 09 (fresh explorer) — F1 relational metadata model: negative
* Claim: a typed/relational model of page id, revision id, timestamp, contributor, minor flag (cross-field numeric
  relations) could beat the leader's metadata block by > 100 KB. **Falsified at this level of effort.**
* Code: `exp/09-metadata-relational@1ec328e`, `harness/explore09/meta_entropy{,2,3}.py` (adaptive, decodable code
  lengths; raw low bits, so upper bounds). CPU jobs 18363758, 18363761, 18363767 (15 s each); outputs
  `$HP_WORK/runs/e09/meta{,2,3}_<jobid>.out`. 242,413 of 243,426 pages parsed.
* Results, same fields as the leader's block (contributor names excluded, they are in its text-start article):
  v1 independent fields 1,247,411 B; v2 revid conditioned on the same contributor's last revid / previous page
  (selector) **1,218,865 B** (best); v3 timestamps in revid-sorted order with slope forecast 1,250,386 B (worse:
  old-era revids < 17M are in page-id order, not time order). Leader's metadata block: 1.07 MB (stream_rate.tsv
  aggregation) to 1.12 MB (stated rate), landscape §2. A fresh typed model is ~0.1–0.15 MB *worse* than the leader's
  CM on the block; the dominant terms (revid value ≈ last-edit time, 14 bits/page; timestamp residual, 11 bits/page;
  contributor choice, 9.5 bits/page) are close to intrinsic. Ceiling for the family judged < 100 KB (weak-moderate:
  my models are crude, but they start behind the leader). Names: 249 KB under an order-2 char model (leader's text
  start, incl. 0.49 MB dictionary, is 0.35 MB in total).
* Also killed on paper: "weights counted once" (F4) — under both score forms the program carrying the weights is
  counted twice (docs/rules.md); comp9 cannot derive the weights from enwik9 within the time limit.
* Switching family (plateau/ceiling). Next: see board/slots/09-metadata-relational.md.

## 2026-11-19T14:10Z — slot 04 — long-arm batch submitted (lead: budget ≤ 150 GPU-h for this batch)
Question: does a converged QAT model beat shipped at matched container bytes, and how much does a better parent add?
All arms = the 5-epoch arms' machinery (rx7r 06_qat recipe, ±7 grid, SCALE_STEPS 64, cosine_exact over the arm,
strict fp32 eval + NP2 export at the end, milestones every epoch). 2-GPU layout (Slurm: 2-GPU jobs start ~1 h earlier
than 4-GPU; 2026-167 estimated 3 days); account 2026-259.
| job | arm | GPUs | est. GPU-h | answers |
|---|---|---:|---:|---|
| 18362610 (queued earlier) | l2x20: 20 ep, λ 5.4e-9 | 4 | 18.7 | middle point of the 20-epoch λ frontier |
| 18363788 | l1x20: 20 ep, λ 2.7e-9 | 2 | 19 | frontier point (upstream's λ) |
| 18363789 | l3x20: 20 ep, λ 8.1e-9 | 2 | 19 | frontier point; with l1x20/l2x20 brackets shipped size ⇒ CE at matched bytes |
| 18363790 | l2x40: 40 ep, λ 5.4e-9 | 2 | 37 | convergence in length (vs l2x20); slope for 96 epochs |
| 18363791 | parent2: recovery + 60 bf16 epochs as upstream's b2 (anneal 1→0.025, moments carried) | 2 | 30 | better parent? (upstream b1→b2: −0.0025) |
| 18363792 (afterok parent2) | p2l2x20: l2x20's recipe from parent2 | 2 | 19 | parent effect after QAT at fixed recipe |
| 18363793–796 | CPU NP2 exports of l1x20, l3x20, l2x40, p2l2x20 (afterok) | – | – | exact container bytes |
New GPU-h ≈ 124 (+ l2x20 18.7 approved earlier). Reserved ≈ 19 for a continuation of shipcont if its result
(18362897, ~19:00Z) shows the shipped point is not converged.

## 2026-11-19T15:23Z — slot 09 (fresh explorer) — switch to F7b (non-census bot-template families): negative
* Claim: enwik9 may hold bot-written article families other than the US census pages that a census-style
  template/value split could code much cheaper. **Falsified (exact count).**
* `exp/09-metadata-relational@e7a4f8b`, `harness/explore09/bot_families.py`; CPU job 18363823 (28 s, 2 cores);
  output `$HP_WORK/runs/e09/bot_18363823.out`. 161,084 non-redirect pages >= 200 B (904 MB); 36,389 census-like
  pages excluded.
* Opening-skeleton clusters (digits/links/capitalised words masked): only 5 clusters >= 100 pages (3,683 pages,
  5.5 MB raw): calendar/year pages (already the leader's calendar block, 0.74 bits/B) and 1,678 county-map image pages
  (1.46 MB raw, in the image zone the leader codes at 0.54 bits/B, ~0.1 MB payload for the whole zone). Heading+template
  clusters (>= 1000 pages: 7,918 pages) are generic ("external links", "see also"), not bot text. Ceiling of a new
  template transform < ~60 KB; dropped.
* Killed on paper (no job): floor/precision of the coder (leader codes p32 with a floor stage; residual <= ~10 KB over
  3.6e9 bits at 2.2e-5 bit); "paid once" refits (comp9 fits a parameter group from enwik9 and ships it only in the
  archive): one forward pass over the stream costs 26.5 h vs ~5 h spare in comp9, so only groups that need no
  transformer pass qualify, all < ~100 KB; zone-wise transformer gating: side zones (calendar, census, image,
  Wikipedia:, disambiguation, redirects) are ~10 % of rows (~2.7 h) carrying ~5.7 MB of payload, so the transformer
  there very likely buys >> 85 KB/h (estimate, unmeasured).

## 2026-11-19T15:45Z — slot 10 (fresh explorer) — family "computable numbers" (derive, don't predict): negative
* Claim tested: unit conversions / derived numbers in article text are a deterministic function of preceding text, so
  a reversible transform could drop their digits; ceiling guessed 0.3-0.6 MB before reading the leader.
* Exact count on all of enwik9 with my own rule set (36 unit spellings x 7 dimensions, `<A> <u1> (`/`or`/`/`
  `<B> <u2>`, B == A·f rounded to B's decimals or significant digits): CPU job 18363762 (1 m 33 s, 5.4 GB);
  script `exp/10-shared-layers:harness/explore/10/count_conv.py`, output
  `$HP_WORK/runs/10-computable/count_conv_full.tsv`.
  * non-census pages: 14,784 exact (38,511 digits of B), 1,841 off by one ulp (5,372 digits), 5,458 not derivable
    by the rule (19,790 digits).
  * census pages: 87,856 exact (208,074 digits) — already removed/coded by the leader's census block (ridge regression).
* **Upper bound**: even at log2(10) = 3.32 bits per derivable digit (a model no better than uniform), dropping every
  exact+near digit outside census pages saves <= 18 KB of S; counting the non-derivable ones too, <= 26 KB, before
  code (x2). The leader already feeds these values (and ages/years/infobox pairs) to the transformer as fed-not-coded
  hint blocks (`src/computed_values.h`, N2 4.4). Kill rule was < 100 KB ⇒ **family dead**. Not measured: the leader's
  actual per-digit cost (unnecessary: the bound already decides).
* Switching to family "bytes decoupled from FLOPs" (cross-layer weight sharing / PRNG-frozen matrices at equal FLOPs).
  CPU proxy arms: jobs 18363844-850 (16 cores each), script `harness/explore/10/share_proxy.py` on the same branch.

## 2026-11-19T15:40Z — slot 08 (fresh explorer) — speculative batching of transformer rows: measured ceiling ~1.5–2 h of decompressor time
* Family: the transformer's per-row cost is a property of the kernel and of one-row-at-a-time decoding. Run several
  READ rows as one block (weights streamed once), with inputs of rows t+1.. drafted from PPMd/match and verified when
  decoded. Not assumed: one row at a time; float/kernel as shipped is optimal; zero cost of mis-drafts.
* Code `exp/08-int-kernel@8308c82` (`exp08/`, `TransformerOpt::bench_block` in `compressor/src/tf1/opt/model_opt.*`).
  Evidence `$HP_WORK/runs/e08/`. Jobs: 18363787 (match drafter, whole stream; cancelled after its first output, which
  is complete), 18363835 (block timing, 3 regions x 20k real rows x 5 reps, EPYC 9534), 18363838 (PPMd drafter, 5
  regions x 5 M stream rows), 18364059 (FX2_PROF per-site profile). ~0.6 core-h in all.
* **Exact (bit-identity):** n read rows as one block give probabilities bit-identical to single rows and to the shipped
  `step()` for every n in 2..16 (60,000/60,000 rows, max |diff| 0). So the compressor may batch freely and the
  decompressor may speculate with zero change in bits.
* **Measured C(n) per row, relative to one row (EPYC 9534):** n=2 0.835-0.841, 4 0.783-0.790, 8 0.768-0.777,
  16 0.755-0.765 (Zen 2 login-node smoke: 0.874 / 0.825 / 0.818 / 0.918). Profile at n=1 -> 8: int4xint8 matmuls
  300k -> 181k ticks/row, windowed attention 162k -> 161k, KDA 81k -> 77k: attention and KDA are per-row compute and
  do not batch; batched matmuls are near the compute floor. **Full batching saves at most ~23-25 % of transformer time.**
* **Drafters (exact on the package):** match channel predicts the next byte 39.5 % of rows (class 15: 92 %); PPMd
  argmax 53-61 % (conf >= 0.8: 32 % of rows at 95 % accuracy). Best policy over 5 regions (PPMd conf >= 0.8, M 8):
  transformer time x0.909-0.926 (mean 0.916) with the 9534 curve, x0.934-0.947 with the Zen 2 curve; oracle stopping
  x0.83-0.85. Agreement-aware match+PPMd confidence: no improvement (3rd attempt, plateau).
* **Implication:** decompressor (binding program) saves ~6-8 % of ~24 h read-row transformer time = **~1.5-2.0 h**,
  worth ~130-300 KB of S only if reinvested at 85-150 KB/h; compressor alone could save ~6 h (full batching). Not
  credited on the chart (frees time). Engineering cost is high: PPMd/match run-ahead with undo, pipelined coder.
  Weak points: Zen 3 curve not measured (target machine); PPMd overhead of mis-drafts modelled as 5 % of a row.

## 2026-11-19T16:10Z — slot 09 — complementary-loss measurement: per-byte dump, 10 % L1 run submitted
* Lead's request: share of the transformer's loss on rows the match model / text models already predict confidently.
* Instrumentation: branch `exp/09-l1dump` (from `exp/02-l1-harness`, worktree `$HP_WORK/wt/09-dump`), commit 8f60a3c:
  `compressor/src/l1_dump.h` + hooks under `#if L1_DUMP` (default 0). One 24-B record per stream byte: exact final
  cost (from the coder's interval split), cost of the same coded bits under the transformer, fxcm-final and PPMd
  expert probabilities (the stretched layer-0 inputs that also feed the Bayes term), transformer-live flag, match
  channel byte+length. `l1run.sbatch` passes `L1_DUMP_PATH` (d9bcc3d).
* Build 18363918 (`builds/09-dump`, defines `-DL1_HARNESS=1 -DL1_DUMP=1`, 10 min). Run **18364229** (2 cores,
  STOP_PCT=10, tag `09-dump10`, ~10 h expected): `runs/09-dump10/09-dump/{l1_progress.tsv,l1_dump.bin}`.
  Exactness check planned: `l1_compare.py` against `stream_rate.tsv` (the dump must not change coded bytes).

## 2026-11-19T16:25Z — slot 08 — Zen 3 curve skipped; switch to family 5 (weight-tied / looped layers): CPU arithmetic + GPU pilot written
* **Zen 3 C(n) curve: not measurable here.** `sinfo`: the CPU partition is node221-228 (EPYC 9534, Zen 4); the GPU
  nodes are DGX A100 (EPYC 7742, Zen 2, by spec); the login node is EPYC 7502 (Zen 2). No Zen 3 host; skipped.
* **Family 5 (plateau switch from speculative batching):** tie the large matrices of layer pairs so the container
  stores them once while run time stays the same. Code `exp/08-int-kernel@171d0d1`, `exp08/gpu/tie08/`.
* **Exact byte arithmetic** (`tie08.py bytes` on slot 03's `tensors.tsv`; ΔS = 0.93·ΔCE·N/8 + 2·ΔC):
  T2M (MLPs of l and l+8 tied): -1,273,413 B container, -2.55 MB S, break-even **+0.045** bits/token;
  T2 (all large matrices of l and l+8, 8-layer stack run twice): -1,813,786 B, -3.63 MB S, break-even **+0.064**;
  T4 (one 4-layer group run four times): -2,701,973 B, -5.40 MB S, break-even **+0.095**.
* **The shipped layers share nothing a tied model could keep** (`tie08.py sim`, exact): after greedy matching of MLP
  units of layer l and l+8, the mean cosine of matched up rows/down columns is 0.151-0.163 for every pair. That is
  about what greedy matching gives for unrelated random 192-d vectors (mean |cos| of unmatched pairs: 0.058). Cosines
  of the q/k/v/o matrices between partners are -0.03..+0.03. So any tied model starts from a damaged state and has to
  relearn: a short fine-tune cannot measure its converged cost.
* **CPU check passed** (job 18364349, 4 cores, ~5 min, `runs/e08/hp08-tiechk-18364349.out`): build + `load_init` +
  `tie_parameters` removes exactly 4,521,984 (T2) / 3,145,728 (T2M) / 6,782,976 (T4) parameters (9,285,596 ->
  4,763,612 for T2), FastMuon/AdamW step keeps partners bit-identical, the saved state loads strictly into the untied
  model (rx3a.py evaluates as is), and the resume path re-ties. Not tested: the compiled 4-GPU rx7q run (needs GPU).
* **GPU pilot (lead to submit, about 19 GPU-h):** two full-package arms from the SAME aligned-average T2 start state,
  28 epochs of upstream's b1 schedule, eval at 0, 8 and final: `t2` (tied) and `u2` (untied: the damage control).
  The verdict is ΔCE(t2 - u2) at e28 against break-even 0.064. Above it is a strong negative: early in training the
  untied arm has not used its extra capacity yet, so the gap understates the converged cost. Below it is a weak
  positive that needs a longer arm.

## 2026-11-19T17:00Z — lead — slot 08 tying pilot submitted
* Submitted slot 08's weight-tying pilot as written (exp/08-int-kernel@171d0d1, `exp08/gpu/tie08/`): **18364376** arm t2 (layers
  l and l+8 share all large matrices, 28 epochs b1 schedule from the averaged start) and **18364378** arm u2 (same start,
  untied). 4 A100 each, `-t 05:00:00` instead of 3:30 so 28 epochs fit in one allocation (the arm resumes if not). Verdict:
  CE(t2) − CE(u2) at epoch 28 vs the break-even +0.064 bits/token (T2 removes 1,813,786 container bytes ≈ 3.63 MB of S).

## 2026-11-19T16:55Z — slot 08 — family 8 (word-level units): where the transformer's bits sit by row class (CPU, exact engine)
* Shipped engine (`TransformerOpt`, blocks of 8 read rows, bit-identical to the coder's rows), real fed rows with
  true PPMd priors and side channels; 5 regions x 100,000 fed rows (10/30/50/70/90 % of the dump), 407,155 scored
  stream rows; job 18364403 (4 cores, < 1 min of engine time); `exp/08-int-kernel@` (bench_bits.cpp, rowclass.py);
  `runs/e08/hp08-bits-18364403.out`. Token -> byte mapping checked against the coder stream (100 %).
  Classes of the predicted byte follow slot 03 section 4.1. Transformer-alone bits, not coder bits:

  | target class | rows | bits | bits/row |
  |---|---:|---:|---:|
  | dictionary-code lead byte | 17.9 % | 39.0 % | 2.79 |
  | **code continuation byte (2nd/3rd)** | **14.4 %** | **19.8 %** | **1.76** |
  | space directly before a code | 11.5 % | 1.5 % | 0.17 |
  | case mark (0x40 / 0x07) | 6.6 % | 2.9 % | 0.57 |
  | escape + escaped byte | 2.3 % | 1.2 % | 0.70 |
  | other bytes | 47.4 % | 35.6 % | 0.96 |
* Reading: the rows a word-level unit would remove are **not** low-information. The continuation bytes carry a fifth
  of all bits (the lead byte only selects a block of codes), so a one-row-per-code model must predict a ~55k-entry
  vocabulary, or a factorised sub-head inside the row. A flat 55k softmax is ruled out: an int4 head of
  54,857 x 192 is about 5 MB of container, counted twice. Spaces before codes are the cheap rows: 11.5 % of rows
  at 0.17 bits/row, 1.5 % of bits. That is data for slot 09's question: these are rows where the transformer is
  nearly certain; whether the context models are too is not measured. Family 8 stays a retrain-from-scratch lever;
  nothing here kills it, and nothing makes it cheap.

## 2026-11-19T16:12Z — slot 08 — tying pilot running (18364376 t2, 18364378 u2): early checks OK
* Both arms: staging 137/156 s, eval0 of the shared aligned-average T2 start state **7.885 bits/token** (identical
  for both arms, as designed; the averaged layers are effectively destroyed, as the similarity measurement predicted).
* t2: `tie08: layout T2, 72 tensors shared, 4521984 parameters removed, 4763612 unique parameters now`; rx7q reports
  params 4,763,612 (u2: 9,285,596); compile's dynamo warnings are the same as in slot 05's control arms. t2 runs at
  1.24 optimizer steps/s (≈ 440 s/epoch, 28 epochs ≈ 3.4 h), train loss 1.69 at epoch 0.26. Correction to the
  16:55Z entry: the row-class code is at `exp/08-int-kernel@c0143c5`.

## 2026-11-19T16:25Z — slot 08 — speculative batching, learned stopping signal: +0.3 % only (negative)
* `exp/08-int-kernel@99f73cc` (`exp08/stoptable.py`), job 18364617; `runs/e08/hp08-stoptab-18364617.out`. P(draft correct |
  PPMd-confidence bucket x match class x match==PPMd) counted on region 0.05, applied to 0.25/0.45/0.65/0.85; the
  draft is whichever of match/PPMd the table rates higher. Read-row transformer time x0.9239 / 0.9210 / 0.9054 / 0.9067
  vs x0.9261 / 0.9240 / 0.9087 / 0.9098 for plain PPMd conf >= 0.8. A 0.2-0.3 % gain; oracle stopping stays at ~x0.84.
  The family stays at ~1.5-2.0 h of decompressor time.

## 2026-11-19T17:10Z — slot 10 (fresh explorer) — "bytes decoupled from FLOPs": weight sharing / PRNG-frozen weights (CPU proxy)
* (Correction to my previous entry: its header time "15:45Z" should read 15:25Z.)
* Question: at equal FLOPs, can the transformer ship fewer bytes (cross-layer weight sharing; zero-byte PRNG-frozen
  matrices; shared + per-layer LoRA) and lose less CE than the bytes are worth (x2)? Not on any main-line slot.
* CPU proxy `exp/10-shared-layers@af410d0:harness/explore/10/share_proxy.py` (+ `share_analyse.py`): byte-level
  pre-norm transformers d 128, 4 heads, MLP 512 ReLU², ctx 256, AdamW, trained on enwik9[300M:+8M], scored in-sample
  (as the real model is) and on the next 1 MB. Untied arms A (8 layers, two seeds), A6 (6), B (4) give the curve
  L(ln N); sharing arms are placed on it: r = N_eff / N_shipped. Jobs 18363853-859 (3 epochs, 4 cores each) and
  18364638-642 (1 MB slice, 30 epochs: memorisation regime). ~32 core-hours. Results `$HP_WORK/runs/10-computable/share{,_mem}/`.
  | arm | shipped params | bpc in-sample (3 ep) | r | bpc in-sample (30 ep, 1 MB) | r |
  |---|---:|---:|---:|---:|---:|
  | A 8 untied (seed 0 / 1) | 1,673,344 | 1.8047 / 1.8127 | – | 1.2919 | – |
  | A6 6 untied | 1,279,616 | 1.8883 | – | 1.4359 | – |
  | B 4 untied | 885,888 | 2.0272 | – | 1.6236 | – |
  | C 8 layers, 4 blocks in a cycle | 886,912 | 1.9627 | **1.19** | 1.5388 | **1.18** |
  | D = C + per-layer rank-8 LoRA | 1,017,984 | 1.9300 | 1.14 | – | – |
  | E 8 untied, MLP-up PRNG-frozen | 1,149,056 | 1.9754 | **0.89** | – | – |
* Findings: (1) PRNG-frozen weights are worth less than nothing per shipped byte (r < 1: worse than just removing those
  parameters, and they still cost FLOPs) ⇒ **dead**. (2) LoRA deltas on shared blocks are worth less than their
  bytes (r drops 1.19 → 1.14). (3) Cycle sharing makes each shipped parameter worth ~1.18-1.19 untied ones, the same
  in both regimes (seed spread 0.008 bpc ⇒ r ± ~0.025).
* Conversion (weak, the decisive unknown is the real model's slope β = −dCE/dln N at equal FLOPs): halving unique
  block parameters saves ~1.83 MB container = 3.66 MB of S and costs β·ln(2/r)·56.65 MB. Break-even
  **β* ≈ 0.123 bits/token per ln N (relative 0.088)**. Kaplan-like β (0.076 relative) ⇒ ≈ +0.5 MB of S saved;
  the proxies' own slopes (relative 0.18 at 3 epochs, 0.36 at 30 epochs) ⇒ −3.8 MB / −11.5 MB. Slot 05's C40
  pilot (relative ≈ 0.6) points the steep way. **My estimate: probably negative at real scale; not settled.**
* Shipped model: adjacent MLPs share almost nothing (mean cosine of greedily matched hidden units 0.16-0.18,
  ≈ random) ⇒ a sharing arm cannot inherit trained MLPs; it must retrain them.
* GPU script written and CPU-tested (not submitted): `exp/10-shared-layers:harness/gpu/share10/arm.sh` with
  `arms/full-adj.env` (MLPs shared by adjacent pairs, 9,285,596 → 6,139,868 params, −2.52 MB of S at 3.2 bits/param;
  upstream's own `mlp_weight_sharing_pattern` override; init strict-loads into rx3.build_model + arch.install on
  CPU). Matched to the train-a recovery run; decision at its epoch-32 eval (1.367305): pays if gap < +0.0445.
  Equivalent cheaper decision: slot 05's full-package p768 arm — if |ΔCE(p768)| < ~0.023 bits/token, the real slope
  is below β* and the sharing arm is worth running.

## 2026-11-19T17:30Z — slot 08 — tying pilot, epoch 8 (interim): t2 − u2 = +0.0697 bits/token, above T2 break-even +0.064
* Full package, all 487,298,491 positions, bf16, same aligned-average start state (eval0 7.885): **t2 (tied) 1.59434,
  u2 (untied) 1.52464 at epoch 8 of 28** (jobs 18364376 / 18364378). Our parent: 1.3477. The gap is already past the
  break-even and is expected to grow as u2 uses its extra capacity. Final verdict at epoch 28 (~20:00Z).

## 2026-11-19T18:05Z — slot 10 (fresh explorer) — lead's GPU hold handled; switch to family 7 (prose vs markup streams)
* Sharing arm (held behind slot 08's pilot): `arms/full-adj.env` / `c40-adj.env` now use SHARE_MODE=first (copy the
  first partner of each pair; the aligned average would destroy the MLPs, as 08's averaged eval0 7.885 showed).
  `exp/10-shared-layers@d164bb0`; the copy-first init was produced on CPU (same keys, strict load as before).
* Family 7 = route markup past the transformer (separate streams) to free transformer hours. What the leader already
  does: XML wrapper dropped; markup symbols remapped ('{'->'P', '|'->'Q', '}'->'R'); link syntax and tags re-encoded;
  a gate automaton (`tf1_gate`) can stop feeding / mask the transformer per zone, but in the shipped build only the
  metadata blocks are gated. Article markup is fed and predicted by the transformer like prose.
* Ceilings (exact counts; value of a freed transformer row = 26.5 h / 544.0 M rows = 175 µs = 0.033-0.058 bits at
  85-150 KB/h; ceiling = all rows skipped AND the transformer contributing nothing on them):
  * raw page text (job 18365027, `markup_rows.py ... raw`, `$HP_WORK/runs/10-computable/markup_raw_full.tsv`):
    markup 109.6 MB of 909.6 MB (12.0 %): templates 24.3 MB, tables 27.8 MB, link-only lines 42.2 MB, tags 15.3 MB
    ⇒ <= 5.3 h, <= 454-801 KB (upper bound: stream rows < raw bytes).
  * coder stream, trailing link block of each page (categories + interwiki; the transformer context restarts behind
    it, so no prose context is lost): job 18365046 (`tail_links.py`): 8,311,553 rows (403,734 lines on 63,911 pages;
    interwiki 7.13 M rows) ⇒ 0.405 h ⇒ **<= 34-61 KB: dead** (kill line 100 KB).
  * coder stream, templates (PP..RR, nesting) + table lines: job 18365051 (`stream_markup.py`): 20,025,697 +
    3,489,752 rows (4.8 % of text rows) ⇒ 1.15 h ⇒ <= 97-172 KB (infobox lines are inside templates).
  * tags are re-encoded in the stream (no '<'); raw bound <= 63-111 KB.
  ⇒ whole family <= ~0.35 MB even if the transformer were worthless on markup. Decisive number: the transformer's
  marginal bits on markup rows vs the 0.033-0.058 break-even. Measuring it now: L1 build `10-tmplabst`
  (`exp/10-markup-gate@502b493`, `-DL1_TMPL_ABSTAIN=1`: inside templates the transformer is fed but masked, as the
  unarmed title-mask zone does), 10 % prefix vs slot 02's exact control `runs/02-base10` (8,305,426 B at 49,605,930).
* 18:35Z slot 09: run 18364229 at 4.0 %: `l1_compare.py` 40 of 40 window ends EXACT vs stream_rate.tsv (the dump
  build codes identically); the dump's summed final costs = 3,366,677.4 B vs coder output 3,366,677 B at stream
  byte 19,992,693 (the per-byte final cost is exact).
* 19:45Z slot 09, next family F6 (article order) started in parallel: order-sensitivity falsifier. Switch `L1_SHUF`
  (exp/09-l1dump@e638ed0, build 18365123 `builds/09-shuf`, also dumps): shuffles the leader's order inside blocks
  of B pages from the first non-redirect page on. Runs to 10 %: **18365179** (B=64, N=20000, tag `09-shuf-b64`) and
  **18365180** (B=8000, N=8000, tag `09-shuf-b8000`), seed 9. Comparison per page (pages matched by content hash,
  separator `  L/\xdf\x98N\n`) against the control dump 18364229: `harness/explore09/compare_pages.py`.
  Falsifier: if destroying the local similarity order costs < ~0.2 % on common pages, a better order is worth < ~100 KB.
* 20:00Z slot 09: cancelled my runs 18365179/18365180 after ~10 min: the shuffle started at order index 1,170 (first
  page my redirect test called non-redirect) which lies inside the group of pages outside the coded order (redirects,
  written first). Fixed to start at the first ordered unit (exp/09-l1dump, rebuild 18365189 `builds/09-shuf2`).
* 20:20Z slot 09, PRELIMINARY (control 18364229 at 23.0 MB; 4.11 M article bytes 18.93–23.04 MB, transformer live on
  99.6 %; early easy articles, final 0.981 b/tok, tf alone 1.037, fxcm 1.349, PPMd 1.966): rows where fxcm or PPMd
  already give p > 0.9 to the true byte are 58 % of rows but carry **1.9 %** of the transformer's loss (0.020 b/tok);
  p > 0.7: 66 % / 5.0 %; match channel right with length >= 32: 34 % / 1.9 %. 9.8 % of rows (tf cost > 4 bits) carry
  57 % of its loss. Where the better CPU expert beats the transformer by > 1 bit (5.8 % of rows) lie 29 % of its loss.
  Weak until the 10 % prefix is complete (`harness/explore09/dump_analysis.py`).

## 2026-11-19T19:08Z — slot 04 — shipcont: upstream's QAT continued from the shipped point does not improve it
* **Job 18362897** (1 A100, 5.57 h; export CPU 18362899): 5 QAT epochs, λ 2.7e-9, ±7, ctl's schedule (cosine_exact
  1→0.025 from lr 5e-4), starting from the shipped quantised state (strict.tch codes and its learned weight + activation
  scales grafted). **Strict 1.403667 bits/token (−0.001405 vs shipped), container 3,884,548 B (+139,919 B) ⇒ proxy
  ΔS = +200 KB (worse)**. QAT-phase eval 1.403932.
* Curve (train bits/token, C1 size proxy): e1 1.4535 / 4.148 MB, e2 1.4478 / 4.133, e3 1.4356 / 4.077, e4 1.4209 / 4.048,
  e5 1.4090 / 4.045. The full-LR restart knocks the model ~0.05 bits/token off the shipped point; cooling brings it back
  to slightly *better* CE at more bytes.
* Reading: along upstream's own λ the shipped point is converged; moving to more bytes costs about 1.0e-8 bits/token per
  byte of CE gain vs the proxy's break-even 3.5e-8 per byte, i.e. the shipped point sits where **more bytes do not pay and
  fewer bytes might**. At matched bytes shipcont is ≈ 0.0044 bits/token better than our 5-epoch frontier (ctl/l3x
  interpolated at 3.885 MB: 1.40807): the shipped lineage's 96 QAT epochs are worth that much over our 5.
* Follow-up (from the reserve, 1 A100 each, 5 epochs, ~5.6 GPU-h each): **18365480 shipc-l2x** (λ 5.4e-9) and
  **18365482 shipc-l3x** (λ 8.1e-9) from the same shipped start, exports 18365481 / 18365483: does shrinking from the
  shipped point pay? These are the first arms that could produce a deployable container better than shipped.
* `board/attempts.tsv`: qat5-shipcont −200 (measured); chart regenerated.

## 2026-11-19T19:00Z — slot 10 (fresh explorer) — family 7 (prose vs markup streams): negative (L1, measured)
* L1 run job 18365096, build `10-tmplabst` (`exp/10-markup-gate@502b493`, `-DL1_HARNESS=1 -DL1_TMPL_ABSTAIN=1`):
  inside `{{...}}` templates of page bodies the transformer is still fed (context intact) but its prediction is
  masked (slot + fast-weight head neutral, own mixer zone rows), as the leader's unarmed title-mask zone does.
  Compared per checkpoint with slot 02's exact control `runs/02-base10/a` (same stream, deterministic);
  masked rows counted by `tmpl_prefix.py` (job 18365070). Script `harness/explore/10/abst_compare.py`
  (`exp/10-shared-layers@3331a3c`); progress log `$HP_WORK/runs/10-tmplabst10/10-tmplabst/l1_progress.tsv`.
* Before the first template the variant equals the control to ±1 B (checkpoint flush noise). Then:
  | stream pos | masked rows | Δ coded bytes | bits per masked row |
  |---:|---:|---:|---:|
  | 22,047,080 | 37,127 | +2,338 | 0.504 |
  | 24,051,360 | 137,104 | +6,529 | 0.381 |
  | 25,153,714 | 232,771 | +9,120 | **0.313** |
* Skipping a transformer row frees 175 µs = 0.033-0.058 bits at 85-150 KB/h. The transformer's marginal value on
  template rows is 5-10x that (slowly falling as the new mixer rows adapt; it would have to fall another 5x).
  Templates are the largest in-article markup class (20.0 M of 23.5 M template+table rows). Together with the exact
  ceilings logged at 18:05Z (page-tail links <= 61 KB) ⇒ **family 7 dead**: routing markup past the transformer
  loses more bytes than the freed time buys. (Unmeasured: tables and tags; same mechanism, smaller.)
* The run continues to 10 % for the final number; it changes nothing above unless the rate falls below ~0.06.
* (Correction: the entry above was written at 19:46Z, not 19:00Z. Its attempts row is −920 KB: 0.313 bits x 23.5 M
  template+table rows / 8, with freed time not credited per the file's convention; with time credited at 150 KB/h,
  about −750 KB.)

## 2026-11-19T20:30Z — slot 08 — tying pilot result: T2 weight tying is NEGATIVE (gap +0.083 > break-even +0.064, growing)
* Jobs 18364376 (t2, tied) / 18364378 (u2, untied), 4 A100 each, full package (487,298,491 positions), bf16,
  same aligned-average T2 start state, 28 epochs of upstream's b1 schedule; code `exp/08-int-kernel@e5793a7`
  (`exp08/gpu/tie08/`), results `$HP_WORK/runs/08-tie/full/{t2,u2}/` (copies `runs/e08/tie/`), `verdict.py`.

  | eval | t2 (tied, 4.76 M unique params) | u2 (untied, 9.29 M) | t2 − u2 |
  |---|---:|---:|---:|
  | eval0 (start) | 7.88540 | 7.88540 | 0 |
  | epoch 8 | 1.59434 | 1.52464 | +0.06970 |
  | epoch 28 (final) | 1.53105 | 1.44836 | **+0.08269** |

  Parent (de-quantized shipped, bf16): 1.3477. Break-even for T2 (−1,813,786 B of container): +0.064.
* **Verdict: negative.** At epoch 28 the tied model is 0.0827 bits/token worse. Proxy ΔS = 0.93·0.0827·N/8 −
  2·1,813,786 = **+1.06 MB (worse)**, and the gap grew between epoch 8 and 28 (+0.070 → +0.083) as the untied arm
  used its capacity, so the converged cost is larger still. In this memorising regime unique parameters are worth
  more than the compute they ride on. T2M (MLP-only, break-even +0.045) would need its gap to be < 55 % of T2's while
  removing 70 % of T2's bytes: unlikely; not proposed. T4 is strictly worse. Family 5 closed.
* Wall: t2 14,295 s train stage (~500 s/epoch), u2 ~15,600 s (~548 s/epoch); about 2 x 4 x 4.4 h ≈ 35 GPU-h of
  allocation including staging and evaluations (lead-approved submission at -t 05:00:00).

## 2026-11-19T20:55Z — slot 08 — next family: hashed n-gram memory (unique parameters at ~zero compute); pilot scripted
* Ranking: tying showed 1.81 MB of layer parameters worth 0.083 bits/token (≈ 4.7 MB of S) in this regime, so
  unique bytes may be under-bought where they cost no run time. Lookup tables cost no time: two table reads and a
  32x192 int4 projection per row (~6k of ~8.6M MACs, < 0.1 % of transformer time); RAM 2 MB unpacked for K=2^16.
  The only price is container bytes (paid twice).
* Design (`exp/08-int-kernel@02eb970`, `exp08/gpu/hnm08/`): two hashed tables on the input row, H3 over (tok, prev1,
  prev2) and H5 over (tok, prev1..prev4), K = 65,536 rows x D = 16 each, one 32->192 projection initialised to
  zero (function-preserving). prev3/prev4 come from the packed prev2 field of rows t-1/t-2, masked at document
  starts. 2,103,296 new parameters ≈ 0.84 MB int4 + ≈ 0.12 MB row scales ≈ **0.96 MB container (estimate) ->
  break-even ≈ +0.034 bits/token gain** (proxy 0.93·N/8 per bit/token).
* CPU check passed (job 18365817, `runs/e08/hp08-hnmchk-18365817.out`): the start state's embedding output is
  bit-identical to the parent's; predecessors p1..p4 exact across a document boundary; the new tensors land in
  AdamW; gradients reach the zero projection and a step moves it; the init file loads strictly.
* **GPU pilot for the lead (≈ 11 GPU-h):** one arm, recovery run's own cfg (60-epoch b1 plan, seed, loader, evals)
  with only init + stop_at=16 changed, so the recovery run IS the matched control (e4 1.4063027, e16 1.3863909).
  Verdict: ΔCE(e16) vs the recovery run, against -0.034; bits per added container byte.

## 2026-11-19T20:45Z — lead — slot 08 hashed n-gram memory pilot submitted
* **18365839** (4 A100, `-t 04:00:00`): arm h16 of `exp/08-int-kernel@02eb970` `exp08/gpu/hnm08/` — two hashed tables
  (3-gram, 5-gram; 65,536 × 16 each, zero-initialised projection, 2.10 M new parameters ≈ 0.96 MB container est.) on the
  recovery run's plan/seed/order, stop after the epoch-16 eval. Control: the recovery run (1.4063027 at ep 4, 1.3863909 at
  ep 16). Break-even ≈ −0.034 bits/token.

## 2026-11-19T20:35Z — slot 10 (fresh explorer) — new family list; cross-document context (released): CPU proxy negative
* New list (from the pattern "the transformer is worth far more per row/parameter than its time or bytes") appended
  to `board/slots/10-computable-numbers.md`; claimed #1 cross-document context (released by the main line).
* Question not covered by slot 03 (which fed an untrained tail to the shipped model: +0.005-0.007): does a model
  TRAINED without page resets, on the leader's similarity order, beat one trained with resets?
* CPU proxy `exp/10-shared-layers:harness/explore/10/xdoc_proxy.py`: byte-level NoPE transformer (6 x 128, MLP 512,
  window 512), trained 3 epochs on the coder stream [30 M, +8 M) (~2,000 pages), scored in-sample by position of the
  byte in its page. Arms: reset (block-diagonal attention by page) vs carry (plain causal), seeds 0/1, plus a
  page-shuffled control. Jobs 18365595-600 (4 cores, ~40 min each). Results `$HP_WORK/runs/10-computable/xdoc/`.
  | arm | bpc all | bytes 0-64 of a page | 64-128 | 128-256 | 256-512 | >= 512 |
  |---|---:|---:|---:|---:|---:|---:|
  | reset s0 / s1 | 2.8243 / 2.8012 | 2.170 / 2.163 | 2.060 / 2.036 | 2.184 / 2.165 | 2.363 / 2.334 | 2.894 / 2.871 |
  | carry s0 / s1 | 2.8311 / 2.8128 | 2.374 / 2.320 | 2.199 / 2.163 | 2.295 / 2.257 | 2.397 / 2.372 | 2.891 / 2.875 |
  | shuffled order: reset / carry | 2.7990 / 2.8072 | 2.396 / 2.574 | 2.371 / 2.488 | 2.598 / 2.667 | 2.750 / 2.780 | 2.817 / 2.819 |
* Reading: carrying the previous page is **worse** than a clean reset even when the model is trained for it
  (+0.078 / +0.088 bits per byte within 512 of a page start; nothing beyond), and the leader's similarity order does
  not change the sign (shuffled gap +0.008 bpc overall vs +0.007/+0.012 in order). The restart signal is worth more
  than the neighbour's text, consistent with slot 03's finding that the previous page's tail holds few new types.
* Weak: tiny model, NoPE, 512 window, 3 epochs. Transfer, if it held: 36.9 % of real rows see < 2,048 context
  (slot 03) x ~0.08 bits ≈ −1.8 MB (recorded −1800, weak). A selected prompt from related pages remains (that is the
  leader's link context; its listed extensions are tens of KB each). Family 1 closed for plain carry.
* Template-abstain L1 (job 18365096) at 31.67 MB: +19,081 B on 591,281 masked rows = 0.258 bits/row (vs 0.033-0.058
  break-even); still falling slowly, verdict unchanged.

## 2026-11-19T21:21Z — slot 04 — l2x20 (20 QAT epochs, λ ×2) ties the shipped weights at the proxy
* **Job 18362610** (4 A100, 5.44 h ≈ 21.7 GPU-h; 909 s per epoch on 4 GPUs = 1.01 GPU-h/epoch vs 0.85 on 1 GPU):
  **strict 1.413412 bits/token, container 3,502,704 B (CPU export 18362616) ⇒ proxy ΔS = −11 KB vs shipped**
  (CE +0.008340 = +472 KB, size −241,925 B ×2 = −484 KB). Tie within the proxy's accuracy; the first trained weights
  not worse than shipped. To tie at 3,502,704 B the CE had to be ≤ 1.41361.
* Milestones (stride-8 strict, job 18362619, offset to the full eval −0.0103 taken from e20; exports 18362625–627):
  e5 1.4417 / 3,898,438 B (+2,380 KB), e10 1.4307 / 3,670,934 B (+1,303 KB), e15 1.4206 / 3,567,161 B (+523 KB),
  e20 1.4134 / 3,502,704 B (−11 KB). Mid-schedule milestones are not converged points (LR still high); they show the
  schedule, not a convergence curve.
* Per epoch (train bits/token, C1 proxy MB): 1 1.4928/4.239, 2 1.4602/4.248, 4 1.4538/4.117, 6 1.4458/3.932,
  8 1.4418/3.876, 10 1.4331/3.845, 12 1.4314/3.815, 14 1.4280/3.790, 16 1.4218/3.769, 18 1.4191/3.762, 20 1.4146/3.763.
  The size proxy flattened from epoch ~17 (λ ×2 equilibrium); training loss still fell 0.002–0.003/epoch at the end
  (that is mostly the cosine cooling).
* Against the 5-epoch frontier (ctl/l3x line, slope 0.0191 bits/token per MB): at 3.503 MB it predicts 1.4154, so 20
  epochs bought ≈ 0.002 bits/token (≈ 110 KB of S) at matched bytes, i.e. ~55 KB per doubling of length. Most of the
  closure to shipped comes from shrinking: along our frontier one MB costs ~0.019 bits/token vs the proxy's break-even
  0.035, so a stronger size term pays. Expectation (unmeasured): 40 epochs (l2x40, running) ≈ another 0.001
  (~50 KB); the λ-frontier arms l1x20/l3x20 and the shipped-start arms shipc-l2x/l3x decide where the optimum λ is.

## 2026-11-19T22:50Z — slot 09 — transformer loss on rows the CPU models already predict: small (negative for complementary training)
* Control dump run **18364229** complete: 49,605,930 stream bytes (9.9 %), `l1_compare.py` **99 of 99 window ends
  EXACT**; 5.98 h wall, 10.26 GB peak. Analysis job 18367183 (`harness/explore09/dump_analysis.py`, exp/09-l1dump@58c7563),
  output `$HP_WORK/runs/e09/ana_18367183.out`. Article zone 18.93–49.6 MB: 30,675,931 bytes, transformer live 99.7 %.
* Mean bits/token there: final 1.319, transformer alone 1.364, fxcm 1.762, PPMd 2.386; per-row hindsight best of the
  three 1.164.
* **Rows where fxcm or PPMd give the true byte p > 0.9: 45.5 % of rows, 1.3 % of the transformer's loss (0.018 b/tok),
  3.1 % of its CE gradient (L1 norm 2(1-p)).** p > 0.7: 55.6 % / 3.9 % / 8.3 %; p > 0.99: 28.5 % / 0.2 % / 0.4 %.
  Match channel right with length >= 32: 19.2 % of rows / 1.4 % of loss / 2.6 % of gradient. 13 % of rows (tf cost
  > 4 bits) carry 58.9 % of the loss.
* Ceiling (conversion 0.01 b/tok = 0.57 MB): loose bound 0.018 b/tok = 1.04 MB if *all* the loss on those rows were
  recoverable elsewhere (it is an amount of loss, not of capacity, so this is not a real bound); realistic: a
  mixture-aware objective re-directs <= 3 % of training effort (p > 0.9) to the other rows, i.e. ~3 % more effective
  training on them, ~0.001–0.004 b/tok = **~0.05–0.2 MB** (judgement, unmeasured). **No GPU run requested.**
* The complementarity is the other way round: on 6.8 % of rows the better CPU expert beats the transformer by > 1 bit;
  they hold 27.6 % of the transformer's loss and the final stage pays 4.95 bits there vs 3.95 for the better CPU expert.
* 23:55Z slot 09, F6: interim (shuffle runs at ~35 MB, `harness/explore09/compare_pages.py`, jobs 18367301/18367342):
  block shuffle B=64 over 20,000 ordered units: **+0.19 % ± 0.10 %** final cost on 4,106 common pages (local order
  barely matters); global shuffle of the first 8,000 units: +4.2 % raw, **+3.0 % ± 0.6 % at equal stream offset**
  (weighted fit; tf alone +2.2 %), i.e. the leader's similarity order is worth ~3 % of article payload vs random.
  The decompressor sorts by page id, so a better order costs only compressor code/time (or a compressor-side
  residual). Next falsifier: compressor-computable alternative orders of the same 8,000 units (TF-IDF over words,
  links x2, categories x3, title x3; `harness/explore09/alt_order.py`, job 18367787): greedy nearest-neighbour chain
  (mean consecutive cosine 0.269 vs the leader's 0.147) and an 8-page-window variant (0.223). Leader's order exported
  with job 18367591 (`runs/e09/order_leader.txt`). L1 runs to 10 % with `L1_ORDER_IN` submitted (tags 09-ord-greedy,
  09-ord-window).

## 2026-11-19T23:40Z — slot 10 — template-abstain L1 final (10 %); family 4 runs submitted
* Job 18365096 complete: at 49,605,930 (10 %) **+47,825 B on 1,407,525 masked template rows = 0.272 bits/row**
  (levelled at 0.26-0.27 from 30 MB on; break-even 0.033-0.058). Family 7 verdict final. Instruction delta of this
  fed-everything variant vs control `02-abl10-sem/ctl`: +7.9e9 (≈ +0.001 h) ⇒ the instruction-based time estimate is
  not disturbed by build differences (calibration for the drop runs).
* Family 4 (inserted context rows): switch `L1_DROP_FED` (`exp/10-markup-gate@31502b7`; a site's block is taken from
  its automaton as usual but not fed): 1 pre block, 2 post block (synonyms, heading reminders, census/computed
  values), 4 link-context prefix, 8 page rows. Builds 18366005-008; one 10 % run of all four, job 18366098 (8 cores).
  Value of freed time from user-instruction deltas x control seconds/instruction, at 85-150 KB/h. Without retraining
  the byte cost includes the distribution shift, so a class whose drop is net positive anyway is a gain outright.
* #2 (SEMCACHE as a transformer input) ranked down on paper: SEMCACHE's whole post-hoc value is +63.6 KB per 10 %
  (slot 02, `02-abl10-sem/02-nosem`) ≈ 0.6 MB; an input channel could only add what the mixers miss (guess
  0.1-0.3 MB) and needs a rebuilt package + full retraining.

## 2026-11-20T00:05Z — slot 08 — hashed n-gram memory pilot (18365839): NEGATIVE, no gain at all
* Arm h16 (K 65,536 x D 16, 3-gram + 5-gram tables, zero projection; 2,103,296 new parameters ≈ 0.96 MB container,
  estimate), the recovery run's own cfg, stopped after epoch 16; full package, all 487,298,491 positions, bf16.
  Code `exp/08-int-kernel@02eb970`; result `$HP_WORK/runs/08-hnm/full/h16/` (copy `runs/e08/hnm/`). Job 02:23:33.
  Checks: params 11,388,892 = 9,285,596 + 2,103,296; projection moved after epoch 1 (max |w| 0.0041); train loss
  matched the recovery run step for step to +0.0003 nats over the first 700 steps (same batches).

  | eval | h16 | recovery (control) | Δ |
  |---|---:|---:|---:|
  | epoch 4 | 1.407892 | 1.406303 | **+0.00159** |
  | epoch 16 | 1.387915 | 1.386391 | **+0.00152** |

* Needed −0.034 bits/token to pay for its bytes; it is slightly *worse* (+0.0015) at both points, and not closing
  between epoch 4 and 16. Proxy ΔS ≈ +2.0 MB (worse). Reading: short-context memory adds nothing that PPMd's
  online n-gram prior (an input of every row) and the token/predecessor embeddings do not already give; the value
  of unique bytes found by the tying arm lives in the layers' computation, not in context lookup. The 2^18 arm is
  NOT scripted (rule: only if h16 passed). Family closed.

## 2026-11-20T02:05Z — slot 09 — F6 order sensitivity (final, 10 % prefix)
* Shuffle runs 18365230 (B=64 over 20,000 ordered units) and 18365231 (B=8000, first 8,000 units), both to
  49,605,930; compared page by page with control 18364229 (job 18373946, `runs/e09/cmp_18373946.out`).
* Local shuffle (64-page blocks): **+0.160 % ± 0.045 %** final cost on 7,478 common pages (29.9 M stream bytes;
  equal mean offsets); tf alone +0.08 %, fxcm +0.24 %, PPMd +0.02 %.
* Global shuffle (8,000 pages): **+1.49 % ± 0.32 %** at |offset diff| < 3 MB (1,213 pages), +1.39 % from the weighted
  fit over 6,168 common pages; tf alone +0.8 %, fxcm +3.0 %. The interim +3.0 % (at 35 MB) was too high.
* Reading: the leader's similarity order is worth ~1.4 % of article cost vs a random order inside a ~30 MB window
  (~1 MB of S if it held for all article zones, extrapolated); fine order inside ~300 KB is worth only ~0.16 %.
  Whether a *better* computable order exists is measured by the alt-order runs 18367840 (greedy) / 18367841 (window).

## 2026-11-19T23:28Z — slot 11 (fresh explorer) — exact next-byte constraints (canonical-token masking): NEGATIVE, family closed
* Claim: `board/slots/11-canonical-tokens.md`. Write-up: `docs/notes/11-canonical-tokens.md`. Code:
  `exp/11-canonical-tokens` (worktree `$HP_WORK/wt/11`, `harness/explore11/`). Evidence: `$HP_WORK/runs/11/`.
* Found after claiming: the leader's `Gram` automaton (`src/run_mode.h`, 43 mask classes: code-word grammar, case
  flags, escapes, UTF-8, short-word rules) already skips every bit the stream format fixes; the transformer row
  itself is not masked. `gram_mask.cpp` runs that class unmodified over the coder stream from token 0 of the C40
  package (stream byte 13,023,914): 0 violations after the text-start zone (11,705 inside its first 1.21 M bytes).
* **Grammar mask** (job **18373984**, CPU engine replay, 3 x 300 C40 documents, 4.40 M scored rows): transformer
  forbidden mass 2.1-2.3e-4; gain on the bits the leader codes **0.000044-0.000064 bits/token (~3 KB of tf-alone CE)**;
  PPMd prior: forbidden mass 2.0e-3, gain on its own coded bits 0.00032-0.00039 (<= 21 KB even if passed on in full).
* **Whole-file successor sets** (valid constraints for enwik9, sent as side info; jobs 18374008/9 in-sample, **18374063**,
  **18374106** whole file, 694,282 rows): tf-alone gain over the file vs table cost: k=1 3 KB vs ~5 KB; k=2 47 KB vs
  194 KB (net -147 KB); k=3 599 KB vs 2.41 MB (net -1.81 MB); k=4 3.38 MB vs 11.8 MB (net -8.43 MB). Split by context
  count, the table costs 2.5-4x the gain in every bucket of every order; best subset +0.1 KB. Gains are tf-alone upper
  bounds (the mixer passes on less).
* Side facts: (B) 16-bit coder probability costs <= 2.2e-5 bits/coded bit => <= 11 KB total (computed; floor stage
  already 32-bit for skipped bits). (G, weak) slot 09 dump: final-vs-transformer gain is 2.7-6.3 % per 2 MB window from
  15 to 49.6 MB with no upward trend => CPU-model learning regret is small, warm start not worth pursuing. Where bits go
  (job 18374027, `runs/11/line_costs.tsv`): code-word bytes 36.7 % of bytes / 65.6 % of bits, spelled letters 11.5 / 13.7 %,
  spaces 20.6 / 3.4 %; prose lines 59.6 / 67.6 %, list lines 24 / 21 %, URL lines 6.6 / 7.4 %.
* CPU used: ~4 core-hours. Plateau: three attempts in the family without a positive (grammar, order-1, order-k tables).

## 2026-11-19T23:54Z — slot 11 — round 2: program bytes (C), per-window settings (D), calibration table (E): all NEGATIVE
* Write-up `docs/notes/11-round2.md`; code `exp/11-canonical-tokens` (`harness/explore11/`) and `exp/11-progsize`
  (makefile variants); evidence `$HP_WORK/runs/11/{pak,d}`, builds `$HP_WORK/builds/11-c-*`.
* **C, exact bytes.** Programs in S = 211,438 (comp9 program: stub 7,919 + stream 203,519 for the 619,918 B image) +
  183,885 (decompressor: stub + stream cut at Nd 538,880) = 395,323. Packer vs paq8px (HEAD c84f576, jobs 18374208,
  18374429) on the identical packer input: decompressor part 175,966 (entry) vs 179,265 (paq8px -12L) vs 181,453 (-9)
  vs 264,700 (xz --x86 9e); whole image 203,519 vs 206,173 (-12L). Rebuilds with the full recipe (jobs 18374236-40;
  base reproduces the published sha256 976bf2d3…): fast group -O2 **-2,940 B**, fast group -Os -9,472, every group -Os
  -16,375 (not runnable in time), minsize on 359 profile-cold functions **+190 B**. Only -O2 is a candidate (speed and
  coded-byte identity unverified; fast-math group). BITLSTM weights (49,158 B bf16, ~22.7 KB packed per copy) are the
  one remaining table worth a look (int8: <= 10-15 KB, needs L1).
* **D, no new runs:** 19 existing 10 % L1 runs on the identical stream (`l1_progress.tsv`, 50,107-byte steps):
  per-window oracle over all settings -3,762 B (50 KB windows, side info 526 B) / -3,024 B (1 MB windows) vs the
  best single setting (bitl2000) -2,173 B ⇒ per-window choice adds ~1.1-1.6 KB per 10 % ⇒ <= ~16 KB (extrapolated,
  optimistic: ignores state divergence). `runs/11/d/oracle_windows.txt`.
* **E (fresh-list pick: offline calibration table, class-conditional temperature + PPMd exponent on the transformer
  row), job 18374458**, 3 x 300 C40 documents, 4.40 M rows: best global (T, a) = (1.00, 0.00) in every sample;
  per-class tables fitted on another sample are **worse** by 0.00005-0.00032 bits/token; in-sample oracle
  -0.0006..-0.0007 (~40 KB). The transformer is calibrated. Closed.
* CPU this round: ~6 core-hours (5 builds x 8 cores x 7 min, paq8px, calibration replay).

## 2026-11-20T01:17Z — slot 04 — 20-epoch λ frontier and λ sweep from the shipped point: still a tie, no win
Proxy ΔS vs shipped (negative = better), strict bits/token, container bytes (CPU NP2 exports):
| arm | job | strict | container | ΔS |
|---|---|---:|---:|---:|
| l1x20 (20 ep, λ 2.7e-9, our parent) | 18363788 (2 A100, 9.7 h) / exp 18363793 | 1.402242 | 3,985,818 | +322 KB |
| l2x20 (20 ep, λ 5.4e-9) | 18362610 | 1.413412 | 3,502,704 | −11 KB |
| l3x20 (20 ep, λ 8.1e-9) | 18363789 (2 A100, 9.7 h) / exp 18363794 FAILED | 1.426297 | ≈3,252,440 (est.) | ≈ +218 KB |
| shipcont (5 ep from shipped, λ 2.7e-9) | 18362897 | 1.403667 | 3,884,548 | +200 KB |
| shipc-l2x (5 ep from shipped, λ 5.4e-9) | 18365480 / 18365481 | 1.406676 | 3,724,695 | +51 KB |
| shipc-l3x (5 ep from shipped, λ 8.1e-9) | 18365482 / 18365483 | 1.411132 | 3,634,005 | +122 KB |
* **20-epoch frontier from our parent:** quadratic fit of ΔS in log λ ⇒ optimum λ ≈ 4.9e-9, ΔS ≈ −20 KB (in size:
  ≈ 3.59 MB, −27 KB). CE at the shipped size (quadratic in C through the three points) 1.40556 = **0.0005 bits/token
  (≈ 28 KB) behind shipped at matched bytes** (linear chord l1x20–l2x20 would say 0.0028). At 5 epochs the gap was 0.0056.
  20 QAT epochs from our parent reach shipped quality; they do not beat it by a margin that matters.
* **Restarting QAT from the shipped point never pays** (+200 / +51 / +122 KB for λ ×1/×2/×3): the full-LR restart
  costs ≈ 0.05 bits/token at first, and 5 epochs of cooling only get back to the shipped frontier. Shipped is a
  converged point of its own lineage; the best direction from it is a little smaller (λ ×2: +51 KB, close to neutral).
* **NP2 writer limit found:** l3x20's export stops in upstream's NP2 writer ("stream B too short for K"): the bits-back
  neuron permutation needs at least K bytes in the stream after the last permuted tensor, and with a strong size term that
  stream gets too short. Its size is estimated from v5 (NP2 is v5 − 22.0…23.2 KB in all 8 exported arms). A container
  at that λ would need the writer fixed (or fewer permutation groups) before it can ship.
* Curves (train bits/token / C1 MB): l1x20 e5 1.4516/4.296, e10 1.4327/4.276, e15 1.4174/4.168, e20 1.4041/4.145;
  l3x20 e5 1.4521/3.780, e10 1.4412/3.682, e15 1.4331/3.579, e20 1.4271/3.572 (size proxy flat from e16 in both).
* Still running: l2x40 (18363790, 40 ep, λ 5.4e-9, ~13:00Z), parent2 (18363791, ~06:00Z) → p2l2x20 (18363792).

## 2026-11-20T02:30Z — slot 13 (fresh explorer) — family "precision floors in the probability path": NEGATIVE (measured)
* Claim: finite resolution between models and coder (16-bit p, carry-less 32-bit range coder, clamps) loses bytes on
  near-deterministic bits. Leader already codes p32 through a floor stage (`src/floor_stage.h`) and SEMCACHE end stage.
* Exact simulation of the leader's coder (`floor_stage::Mid` split + byte renormalisation, carry-less) on synthetic
  streams of 1e8 bits with known p (mixtures of near-certain bits eps 1e-3..1e-5 and mid-range bits):
  `exp/13-precision-floor:harness/explore13/coder_sim.c` (login node, seconds). Coder overhead over the quantised ideal
  **1e-6 .. 4e-6 relative** (< 0.4 KB on 85 MB); 16-bit quantisation costs 0.0001-0.03 % (<= ~10 KB, agrees with
  slot 11's paper bound). Family dead (< 20 KB threshold); switched to the next family on my list after one attempt.
* Next (slot 13): zero-shot early exit / conditional depth on confident rows (CPU engine replay), job 18375317.

## 2026-11-20T02:35Z — slot 04 — NP2 writer K-limit fixed (writer side only); l3x20 exported
* Cause: NP2 hides K = capacity of the neuron-permutation groups (20,349 B for this geometry) in the head of stream B
  (the tensors after the last permuted one); when a strong size term shrinks B below K + 2 the writer dies. The header
  stores K and the C++ reader (`weights_io_compressed.cpp` LoadId, ~478–525) takes the K low bytes of the carried
  number it rebuilds from the permutation, so a writer that caps K at len(B) − 2 needs no reader change.
* `harness/gpu/qgap/export/np2_kfix.py` (wraps upstream's `np2_container.py`, caps K) — CPU job 18375302:
  **on the shipped weights byte-identical to the shipped container** (sha 729694cb…); on l3x20 (B = 20,210 B) it writes
  3,252,482 B with K = 20,208 and reads back bit-identically with the Python reader. `tch_to_container.sh` now uses it.
  The estimate in the earlier entry (3,252,440 B) was 42 B off. l3x20: proxy **+218 KB, measured**; attempts row set to
  measured. **Not yet verified with the C++ engine's loader** (needed before any such container ships).

## 2026-11-20T01:37Z — slot 12 (fresh explorer) — family "ship-once" (comp9 derives from its input what archive9 carries)
* Claim: comp9 has enwik9 as input; anything it can compute from enwik9 in its spare time need not be inside comp9
  (paid once in archive9, not twice). Slot 09 killed "weights counted once" on paper for *training from scratch*; this
  tests the cheaper forms.
* Tier 1 (tables that are statistics of enwik9): **0, exact.** Already exploited by the leader: dictionary derived at
  run time + 47,166 B hints, order residual 40,694 B compressor-only, byte alphabet (no vocabulary table). What is
  counted twice is container, program, BITLSTM; none is a statistic (landscape §1.1, §2).
* Tier 2 (input/output tables as closed-form statistics): ceiling **≤ 76,255 B** = token emb 18,166 + head 18,890 + prior
  emb 17,491 + value emb 21,708 (slot 03 per-tensor table), before any quality loss; judged a few KB. Not pursued.
* Tier 3 (comp9 ships a cheaper W0, fine-tunes on enwik9 into W' carried only by archive9): budget measured. One-core
  training throughput of a model of this geometry (8.9 M params, fp32 PyTorch, int4 STE), CPU job **18375314** (EPYC
  9534, pinned): 757 rows/s matmul+attention-bound, 116 rows/s with naive Python KDA; evidence
  `$HP_RUNS/e12/bench-18375314.out`, code `exp/12-ship-once@7fbfd85:harness/explore/12/cpu_train_bench.py`. With comp9's
  5.3 h spare + ~6 h from full batching (slot 08 ×0.76) the compressor can train ≈ 15–30 M rows = **3–5 % of one epoch**.
  Recovery needed: ≥ 89–91 % of the snap7 damage (c05: +0.0205 vs break-even-once 0.0018; c07: +0.0957 vs 0.0109).
* Decisive test needs a GPU (not submitted): `exp/12-ship-once@7fbfd85:harness/explore/12/gpu/ftrec.sh` (+ bind12.sh),
  4 arms (shipped control, c07 ×2 LRs, c05), constant-LR QAT, 114 steps × 262,144 positions, C40 strict evals at ~10 M
  / ~30 M rows; ≈ 2–3 A100-h. CPU rehearsal (patched trainer, grid, lift, configs, CPU build+load of all 3 starts)
  passed, job **18375362** (`$HP_RUNS/e12/cputest-18375362.out`). Kill: no arm ≥ 89 % recovered at 30 M rows.
  Weak prior against: slot 04's QAT arms drift away from shipped for whole epochs at upstream LR.
* Notes: docs/notes/12-ship-once.md. CPU used so far ≈ 1 core-hour.

## 2026-11-20T01:49Z — slot 12 — family 7 (binary decomposition of the 208-symbol coder alphabet): NEGATIVE (proxy, moderate)
* Claim: a binary tree matched to the predictors (instead of the leader's byte tree over its 208 byte values) could
  (a) mix better at bit level or (b) code fewer binary decisions per symbol (per-bit CPU time).
* Exact CPU proxy `exp/12-ship-once@bfae6bc:harness/explore/12/bintree/bintree.c`: real C40 coder stream
  (ppmd-bytes.uint8) + the leader's own PPMd 208-way rows (ppmd-probs.float16; row j predicts byte j+1, checked:
  2.54 vs 13 bits) marginalised onto each tree node, plus order-0/1/2 bit models keyed by node and a node-selected
  logistic mixer. PPMd-alone cost is tree-invariant to 1e-5 (chain-rule check passes). 3 slices × 5 M symbols
  (starts 1.5 M / 9 M / 17 M). Jobs **18375449**, **18375497** (8 cores × ~10 min); `$HP_RUNS/e12/bintree{,2}-*.out`.
* Mix bits/symbol vs the leader's byte tree (1.7646 / 2.1887 / 2.1953), decisions/symbol (byte 7.56-7.67, static
  forced bits skipped):
  | tree | Δ bits (3 slices) | decisions/sym |
  |---|---|---|
  | random permutation (2 seeds) | +0.9 … +1.6 % | 7.9 |
  | frequency-ordered byte tree | +1.2 … +1.3 % | 8.0 |
  | Huffman on counts | +1.4 … +2.0 % | 6.1-6.2 (−18 %) |
  | Ward clustering on prev/next profiles (α 0) | +0.11 / +0.33 / +0.32 % | 7.6-8.0 |
  | clustering + size balance α 0.02 | +0.23 / +0.32 / +0.34 % | 6.6-7.0 (−8…−14 %) |
  | clustering + size balance α 0.1 | +0.62 / +0.42 / +0.33 % | 6.3 (−17 %) |
* No tree beats the leader's byte tree on bits in any slice (its byte values are designed: letters, case, code-word
  classes are bit prefixes). Best alternative costs +0.25 % mean ≈ **−215 KB of S** (extrapolated, weak proxy).
  The time-for-bits trade (α 0.1: −17 % decisions for +0.33…0.62 % bits ≈ +0.28…0.53 MB) is at best neutral even if
  every removed decision saved its share of ~23 h of per-bit work (≈ 3.9 h × 85-150 KB/h = 0.33-0.59 MB), and the proxy
  ignores the Gram automaton, which skips more byte-tree bits (code-word grammar aligns with byte prefixes), so the
  real decision saving is smaller. Three attempts (frequency trees, semantic tree, balanced semantic tree), none
  improves: family closed (plateau rule).
* GPU job 18375392 (tier 3) running; first arm init done 01:42Z.

## 2026-11-20T03:25Z — slot 13 — zero-shot early exit on confident rows: transformer-alone cost 8-13x its time value
* Probe: `exp/13-precision-floor` (engine hooks `-DHP13_EXIT` in `compressor/src/tf1/opt/model_opt.cpp`, driver
  `harness/explore13/row_exit.cpp`, `exit_probe.sbatch`). CPU job **18375317** (10 cores, 53 min), 300 C40 documents
  (seed 1, cap 8192; 1,510,314 rows, 1,423,022 scored; shipped weights, deployed int4/int8 numerics), output
  `$HP_WORK/runs/13/exit_18375317.txt`. Read rows are flagged by PPMd prior max >= thr or match class >= 4; on
  flagged rows layers >= L skip the MLP (mode 1) or MLP + mixer outputs, keeping only K/V insert / KDA state (mode 2).
* Baseline on the sample 1.385997 bits/token. Prior max >= 0.99: 12.3 % of rows, baseline 0.0240 bits on them;
  mode 2 from L=12: 0.0935 (**+0.0695 bits per flagged row**, +0.0095 bits/token overall); mode 1 from 12 the same
  (+0.0707), so the MLPs carry the loss, not the mixers. From L=8: +0.31. Prior >= 0.9 (31 %): +0.15 (L=12, mode 2).
  Match class >= 4 (22 %): +0.34 (L=12). Larger skips are worse throughout.
* Time value of the skip (estimate, wall times in the 10-way parallel job are too noisy to use): layers 12-15 are
  about 1/4 of the ~195 us of a read row, ~70 % of that skippable => ~28 us per flagged row = 0.005-0.009 bits at
  85-150 KB/h. **Zero-shot loss is 8-13x the time value (tf-alone).** Open: how much of the tf-alone loss the mixer
  absorbs on rows where PPMd is already confident (mixer proxy + pinned timing: job 18375677).

## 2026-11-20T02:55Z — slot 04 — next main line: change the quantiser. PTQ screen → "rate-aware scales" QAT arms
**PTQ ceiling screen** (`qptq.py`; recovery parent, C40, bf16 eval of de-quantised weights, activations float,
half the documents; rate = order-0 code entropy per tensor + 16 bits per row scale, same accounting for all schemes;
jobs 18375299 + 18375408, 1 A100, 0.27 + 0.25 GPU-h; Fisher = 64 micro-batches of ≤ 32,768 positions, 324 s).
Float 1.24302. At matched rate (interpolated):
| scheme | ~3.5 bits/w | ~3.2 bits/w | ~3.1 bits/w | deployable? |
|---|---:|---:|---:|---|
| uniform, per-row MSE step, ±7 (what QAT starts from) | 1.493 | 1.67 | 1.74 | yes |
| same, no clamp (±31) | 1.483 | 1.665 | – | no |
| **per-tensor Fisher step (ften), no clamp** | **1.411** | **1.507** | – | no (clamp) |
| per-tensor Fisher step with floor max\|w\|/7 (ften7nc, ±7) | – (max 3.35: 1.526) | ≈1.54 | **1.606** | **yes** |
| per-row Fisher step | 2.3 | 2.2 | – | no (noisy per-row Fisher) |
| ECSQ codebook, 16 non-uniform levels/tensor, Fisher-weighted | 1.505 | ≈1.64 | 1.876 | LUT needed |
| per-tensor Fisher × row MSE shape, ±7 (ftrow a 0.5) | 1.580 | 1.570 | – | yes |
* **Allocation of step size across tensors by sensitivity is the big lever** (−0.07 to −0.16 bits/token in PTQ at
  3.2–3.5 bits/w); non-uniform levels (ECSQ) do not beat uniform steps; the ±7 clamp limits how fine sensitive tensors
  can go (ften7nc cannot exceed 3.35 bits/w). VQ of pairs not built: its space-filling gain over scalar is ≤ 0.1 bit/w
  in theory, and it needs a new kernel.
* **Why QAT may not find this allocation by itself:** upstream's C1 size term puts its gradient on the weights only;
  the row scales learn from the task loss alone (LSQ), so bits are priced only through moving weights between codes —
  hence the shipped codes' empty |q| = 1, 3 (an effective step of 2s produced by the size term).
* **Change built:** `harness/gpu/qgap/rate/c1_rate_v2s.py` = upstream's C1 value and weight gradient plus
  d rate/d s_r = −Σ_j g_rj w_rj / s_r on every row scale (finite-difference check: −145.039 vs −145.032). Same container
  format, nothing in the engine changes. C40 mechanics check (job 18375434, 0.33 GPU-h; memorisation regime, numbers
  only indicative): at the same λ 2.7e-9 and 2 epochs the code entropy falls 4.14 → 2.83 MB (CE 1.451 → 1.661) —
  the size term becomes much stronger, so λ must be re-swept.
* **Arms (20 epochs, 2 A100 each, recovery parent, ±7, otherwise as l1x20/l2x20/l3x20; ≈ 19.5 GPU-h each):**
  **18375678 sg025** (λ 6.75e-10), **18375680 sg05** (λ 1.35e-9), **18375682 sg1** (λ 2.7e-9); exports 18375679/681/683
  (with the K-capped NP2 writer). Compared with the uniform-λ frontier at 20 epochs (best −11 KB, fitted −20 KB).

## 2026-11-20 — slot 10 — family 4 (inserted context rows, L1 per class): every class earns its time; link context is marginal
* Job 18366098 (4 builds x 10 %, `exp/10-markup-gate@31502b7`, `-DL1_DROP_FED=1|2|4|8`), vs control
  `runs/02-abl10-sem/ctl` (same 8,305,426 B; instruction counters). Time = user-instruction delta x control s/instr
  (calibrated: a fed-everything variant differs by +0.001 h). Script `harness/explore/10/drop_compare.py`
  (`exp/10-shared-layers`). Logs `$HP_WORK/runs/10-drop10/10-drop*/l1_progress.tsv`. Without retraining (shift included).
  | dropped site | Δ bytes @10 % | freed h @10 % | net @85 / @150 KB/h | price of its hours, articles 24.8-49.6 MB |
  |---|---:|---:|---:|---:|
  | 1 pre block | 0 | 0.000 | 0 / 0 | never fires in this stream form |
  | 2 post block (synonyms, heading reminders, computed values ...) | +21,805 | 0.061 | −16.6 / −12.6 KB | ≈ 360 KB/h |
  | 4 link-context prefix | +11,839 | 0.132 | −0.6 / +8.0 KB | **≈ 88 KB/h** |
  | 8 page rows | +95,717 | 0.312 | −69.2 / −48.9 KB | > 300 KB/h (early jump in the redirect block) |
* Reading: every inserted class pays for its transformer time; no class can be dropped for a clear gain. The link
  context is exactly at the margin (88 KB of bytes per hour of its rows, the low end of 85-150): dropping it frees
  ≈ 2.5 h over the full stream (extrapolated from the article zone) for ≈ +180 KB, i.e. it is the cheapest
  transformer-hour source measured so far if a better use of hours exists (e.g. slot 05's growth arms at > 1 MB/h on
  C40). With a model retrained without it the cost can only be lower (the measured cost includes the shift).
* Not measured: alias rows (separate stepping path), later stream zones (census rows sit behind 10 %).

## 2026-11-20T02:38Z — slot 12 — tier 3 (compressor-side fine-tune of a cheaper shipped model): NEGATIVE (measured, L0 C40)
* GPU job **18375392** (1 A100, ~1 h wall; lead-submitted), `exp/12-ship-once@7fbfd85:harness/explore/12/gpu/ftrec.sh`,
  report `$HP_RUNS/e12/ftrec/report.txt`. Constant-LR QAT (λ 2.7e-9, ±7, scales grafted from the start state),
  optimizer batch 262,144 positions; strict C40 eval at 0 / 38 / 114 steps (≈ 0 / 10 / 30 M rows; 30 M = the upper
  end of what one core can train in comp9's ~11 spare hours).
* Start points reproduce slot 03's screen (c05 1.300447 vs 1.300437, c07 1.375622 exact). Control (shipped, ×0.05):
  1.279962 → 1.280848 → 1.279960 (flat: the fine-tune itself costs nothing).
  | arm | dCE @10 M | @30 M | recovered @30 M | needed |
  |---|---:|---:|---:|---:|
  | c05 snap7-37 %, LR ×0.05 | +0.0164 | +0.0145 | 29 % | 91 % (≤ 0.0018) |
  | c07 snap7-full, LR ×0.05 | +0.0711 | +0.0625 | 35 % | 89 % (≤ 0.0109) |
  | c07 snap7-full, LR ×0.20 | +0.0629 | +0.0455 | **52 %** | 89 % |
* Kill criterion met (no arm ≥ 89 %). Best net (c07 ×0.20): −617 KB comp9 + 0.93·0.0455·N/8 ≈ +2.58 MB payload ⇒
  **≈ +1.96 MB worse**; c05: ≈ +0.72 MB worse (C40 ΔCE applied to the full stream; W' container bytes not exported,
  irrelevant at this CE). Recovery grows ~log-linearly (c07 ×0.20: 34 % → 52 % for 3× rows); reaching 89 % would need
  far more than one core's spare time. Slot 09's "weights counted once" kill now holds for fine-tuning too.
  Ship-once family closed (tiers 1-2 ≈ 0, tier 3 negative). GPU used ≈ 1 A100-h.

## 2026-11-20T03:58Z — slot 14 (fresh) — kNN-state memory collides with SEMCACHE; whole-string link/title/template models dead (exact, on slot 09's dump)
* Claim switched before measuring: a kNN memory over transformer states = the leader's SEMCACHE (README §4.1). New family: whole-string
  models of link targets / page titles over the set of known titles (`board/slots/14-title-dictionary.md`).
* Method: on `runs/09-dump10/09-dump/l1_dump.bin` (exact final cost per stream byte, first 49.6 M bytes; region behind the metadata
  blocks, 36.6 M bytes, 5.79 MB coded), string-level Bayesian mixture cost -log2(w 2^-a + (1-w) 2^-b) with causal w; b = exact coder
  bits of span + terminator. Scripts `exp/14-title-dictionary@c72c150` `exp14/`, outputs `runs/14/`.
* Link targets (703k) + titles (78.8k): global popularity model: saving -1.8 / -0.2 KB (job 18375853); + co-citation and recent-page
  candidates: -1.0 / -0.2 KB (job 18375864); oracle per-string pick <= 9.2 / 0.6 KB. Coder pays 6.7 bits per seen target vs 14.8 for the
  best string model. Template parameter names cost 0.38 bits each in the leader (46.6k names, 2.2 KB; job 18375881). **Dead**:
  achievable ~ -10..-20 KB whole file, oracle <= ~100 KB.
* Side bounds (same dump): no cold-start excess at page starts (bytes 0-64 of long pages 0.77 bpc vs 1.3-1.5 later; job 18375795) ->
  per-article latent side info has nothing visible to remove (weak: composition confound). Long repeats: match length >= 128 bytes are
  6.8 % of bytes, 1.5 % of bits (job 18375897) -> nothing for a long-match model.
* Write-up: docs/notes/14-title-dictionary.md. ~0.1 core-h.

## 2026-11-20T04:30Z — slot 13 — early exit: mixer proxy and serial timing: NEGATIVE, family closed
* Mixer proxy (job **18375677**, 10 cores, 35 min, `runs/13/mix_18375677.txt`, `harness/explore13/exit_mix.py`): per flagged row
  dump of p_tf(target), p_prior(target); best static linear mix w*tf+(1-w)*PPMd prior over the flagged rows. Prior >= 0.99
  (174,602 rows): baseline mix 4,190 bits; exit from L=14 7,068 (+0.0165 bits/flagged row), L=12 8,310 (+0.0236),
  L=8 8,968. Prior >= 0.9: +0.064 (L=14), +0.094 (L=12). The mixer absorbs ~2/3 of the tf-alone loss, not enough.
* Serial wall time, one process at a time (job **18375950**, 2 cores, 150 docs, 739,045 rows, `runs/13/timing_18375950.txt`):
  baseline 181.7 / 192.7 s (noise +-3 %); mode 2 from L=12 on 30 % of rows 184.6 s, from L=14 186.4 s: **no measurable
  saving** (<= ~25 us per flagged row; upper layers still do AttnRes reads, norms, KDA k/v/g/beta and state updates).
* Ceiling even with a perfectly trained exit (zero loss): 30 % of rows x <= 25 us x 487 M = <= 1 h => <= 85-150 KB.
  Zero-shot cheapest arm (prior >= 0.99, L=14): mixer-proxy dS = +115 KB (0.93 x 0.00202 bits/token x N/8), time freed
  worth <= ~25 KB. Plateau rule: zero-shot, mixer proxy, timing = 3 attempts without improvement; family closed. Not
  worth a GPU exit-training run. Notes `docs/notes/13-precision-floor.md`. CPU used ~15 core-hours.

## 2026-11-20T10:30Z — slot 16 (fresh) — claimed: memory as the binding resource (SEMCACHE geometry vs PPMd pool vs CM tables)
* Slot file `board/slots/16-memory-tier.md`; branch `exp/16-memory-tier` (from `exp/06-cpu-alloc`), worktree `$HP_WORK/wt/16`.
* Found after claiming: the leader already uses the temp disk (PPMd heap = 14,000 MiB sparse `ppm.page`, paged through a
  frame pool that takes whatever RAM is left under the 10 GiB clamp; output-neutral, so pool RAM buys only time), and
  SEMCACHE's 2.2 GB is carved out of that pool (`ppmd_page::raum`). Bigger CM tables are known flat (~6 KB/GiB, landscape
  §7.3). So the open price is SEMCACHE capacity in bytes vs PPMd paging time. Slot 06 listed "2x ring" as a next step
  but did not run it.
* Free reading of slot 06's finished 20 % runs (18353097, vs `02-report/stream_rate.tsv`): storing 11 % less (semsp900,
  longer ring reach) stays a loss after the ring wraps at ~9 %: +468 B at 10 %, +725 B at 19.9 % (+50 B per 1 %);
  semsp850 +1,294 / +2,298 B. Reach of the RING is not obviously binding. Paper arithmetic: the bucket index keeps
  2^18 x 15 = 3.9 M entries per table vs the 16.8 M-entry ring, so the INDEX forgets ~4x sooner than the ring wraps.
* Code (1b2b2ea): compile-time geometry knobs `L1_SEM_BLOG/M/NLOG` (defaults = shipped), scalar `SemOldest` for kM != 15,
  and under `L1_SEM_STATS` log2 histograms of the age of the selected neighbours (all 32 / top-1) + candidate counts.
* Jobs: builds 18376265-268 (16-ctl, 16-idx2 = kM 30 (+960 MiB), 16-ring2 = 2^25 ring (+1.09 GiB), 16-ringh = 2^23 ring
  (-0.55 GiB)); L1 run 18376280 (all four in one job, to 20 %, 8 cores, <= 22 h; ~150 core-h). RAM above the shipped
  geometry comes out of the PPMd pool automatically (clamp in the program), so the time column prices it.

## 2026-11-20T08:10Z — slot 09 — F6 computable alternative orders: both worse than the leader's (negative)
* Runs 18367840 (greedy TF-IDF chain) and 18367841 (8-page window chain) over the first 8,000 ordered units, to
  49,605,930; per-page comparison with control 18364229, job 18376845 (`runs/e09/cmp_18376845.out`).
* greedy: final **+0.57 %** (weighted fit at equal offset), +0.17 % ± 0.16 % (|offset diff| < 3 MB, 858 pages);
  tf alone +0.5 %, fxcm +0.5 %, PPMd −0.2 %. window: final **+0.44 %** (fit), +0.54 % ± 0.20 % (< 1 MB, 410 pages);
  tf +0.3..0.4 %, fxcm −0.2 %, PPMd −0.5 %.
* Reading: twice the leader's TF-IDF neighbour similarity does not compress better. The CPU models (PPMd, partly
  fxcm) gain from the window order, the transformer loses ~0.3–0.5 %: it was trained on packages made in the leader's
  order (its PPMd-prior, match and link-context inputs), so any new order pays a train/test shift unless the
  transformer is retrained on the new order's package. Extrapolated to all article text (76.4 MB payload):
  greedy −435 KB, window −336 KB of S. Ceiling of order search *with* retraining judged ≤ ~0.2–0.3 % of article
  cost (~0.15–0.25 MB, from the CPU-model gains and the 0.16 % local-shuffle effect); not worth a retrain now.
  Plateau: F1 (3 attempts), F7b, complementary loss (measured small), F6 (2 orders) all without improvement.

## 2026-11-20T06:25Z — slot 14 (fresh) — family 2, SEMCACHE-style retrieval as a TRAINED transformer input: negative (CPU proxy)
* Proxy `exp/14-title-dictionary@2fa9085` `exp14/retr_proxy.py`, jobs **18376012** (seed 0), **18376013** (seed 1), 16 cores x 2.0 h each
  (~64 core-h); outputs `runs/14/rp-main/`, `runs/14/rp-seed1/`, logs `runs/14/rp-*-1837601[23].out`.
  6x128 NoPE byte transformer, window 512, page reset, 3 epochs on coder stream [30M, 46M), scored in-sample on the last 4 MB;
  SEMCACHE-like kNN (final normed state keys, store maxp<0.95, lookup <0.99, >=1024 B back, 8x14-bit SimHash, top 32).
  Feature at row t = "followed" neighbours from lookups at t-1/t-2 consistent with seen bytes (no circularity), top-8 + log mass.
* bpc (seed 0 / seed 1): M0 2.6257/2.5950; M0 + post-hoc kNN **2.4628/2.4433**; M1 (trained with input, M0 keys) 2.5119/2.5109;
  M1 + post-hoc **2.4452/2.4450**; deployable self-keyed M1 (one refresh) + post-hoc 2.6199/2.6197.
* Trained input absorbs ~70 % of the post-hoc gain but adds only ~5 % of it net (mean -0.008 bpc vs kNN gain 0.157; seed noise 0.02).
  Self-keyed form +0.17 bpc worse. Ceiling at real scale <= ~5 % of SEMCACHE's 730 KB. Dead; no GPU request. Weak: proxy model much
  weaker, 12 MB memory. Notes: docs/notes/14-title-dictionary.md §6.

## 2026-11-20T05:08Z — slot 11 — round 3: larger offline-trained final-stage nets (BITLSTM and kin): NEGATIVE, family closed
* Write-up `docs/notes/11-final-stage.md`; code `exp/11-canonical-tokens` (`harness/explore11/{bitl_bench.cpp,byte_mix.cpp,bitl/}`);
  evidence `$HP_WORK/runs/11/{trace,train}`, `bitl_bench-18375025.out`, `bytemix-18376878.out`.
* **Time price (job 18375025, entry's AVX2 kernels, Zen 4):** 32 cells 591 ns/bit = 0.28 h over 1.694 G bits; 48 cells
  1,022 ns (+0.20 h ≈ 17-21 KB at 85 KB/h); 64 cells 1,629 ns (+0.49 h). With upstream's measured 48-cell gain
  (-28 KB training, -11 KB after weights) the net is 0 to +2 KB worse; 64 cells clearly worse.
* **Slice falsifier (trace 18375024 to 95.0 M records with a 128-wide transformer sketch; store 18376866; CPU trainings
  18376867-70, 51.2 M train bits, held-out 12.8 M bits, base 643,380 B):** held-out Δ: 32 cells/sketch 32 -4,702 B,
  no sketch -4,690, sketch 128 -4,564 (worse, overfits), 48 cells -4,727 (+25 B ≈ 3 KB full-zone). Shipped set
  replayed (18376871): -5,807 held-out; k4/k3/k2 on 64 M bits -30,645/-28,758/-27,115 ⇒ int8/fewer bits <= ~3 KB.
* **Slot 09's hindsight rows, causal test (job 18376878):** fixed-share/Bayes byte mixture of {final, tf, fxcm, PPMd}
  from the exact per-byte dump (27 settings): best -133 B on 5,405,593 B (-0.002 %). Not exploitable.
* CPU this round ~50 core-hours; slot 11 total ~75 core-hours.

## 2026-11-20T05:45Z — slot 17 (fresh) — per-document encoder-optimised side information: dead at the head
* Claim `board/slots/17-doc-steering.md`; branch `exp/17-doc-steering` @8e59898 (worktree `$HP_WORK/wt/17`), code
  `harness/explore17/steer_head.py`, note `docs/notes/17-doc-steering.md`.
* Method: slot 07's frozen-strict captures (A19 349 docs / 1.92 M rows, B150 332 docs / 1.91 M rows); head replayed
  in float (matches strict bits to 2.5e-5); per-document L-BFGS optimum of temperature, prior-mix offset, logit bias
  (208), final-state steering (192); two-part code (quantised, empirical-entropy cost); low rank cross-fitted
  (basis from even docs, coded on odd docs).
* Jobs 18376973 (test), 18376985/18376986 (full), 18377573/18377574 (low rank, no offset). ~4 core-h.
  Outputs `$HP_WORK/runs/17-steer/head-*.json`.
* Result: in-sample oracle gain per document = noise floor (logit bias 150.7/151.1 bits vs k/2 nats = 150.1; z 141/144
  vs 138.5; temperature 1.0-1.1 vs 0.72). Every two-part code is net negative (best: rank-1, -0.002 % of bits).
  Also: the first 16-512 rows of a document are cheaper than its steady state (0.6-1.1 vs 1.44 bits/token A19), so
  the in-sample model already knows which document it is in. **~0 KB of S (measured, strong for the head).**
* Not run: mid-network steering (GPU script `harness/explore17/steer_mid.sbatch`, ≤ 3 GPU-h, untested on GPU); prior small.
* Plateau rule: 3 attempts (scalar, full, low-rank) without improvement -> family closed at the head.

## 2026-11-20T06:30Z — slot 04 — parent2 matches upstream's cooled model
* **Job 18363791** (2 A100, 15.1 h = 30.2 GPU-h): recovery parent + 60 bf16 epochs as upstream's b2 (cosine 1.0 → 0.025,
  moments carried). **bf16 1.344953 bits/token** on the full package (upstream b2 1.344967, our recovery 1.3477):
  −0.0028, i.e. we now have a full-precision model as good as upstream's best bf16 one. p2l2x20 (18363792, l2x20's QAT
  recipe from parent2) started 06:27Z; the gap it closes vs l2x20 (−11 KB) is the parent effect after QAT.

## 2026-11-20T09:00Z — slot 17 — mid-network steering negative (kill line applied); context-model screen weak-negative
* GPU 18377699 (lead-submitted, 2 h 49 min): per-document steering z (192) at MLP-down of block 7 / 11, frozen strict
  model, A19 346 docs + B150 325 docs (<= 32,768 rows). In-sample oracle exceeds the k/2-nats noise floor by ~0.33 %
  at L7 (~25 bits/doc), ~0.1 % at L11; every cross-fitted quantised code is net negative (best rank 1: −74 bits on
  ~173 docs, −0.005 %). **Below the 0.1 % kill line: family closed, ~0 KB.** `exp/17-doc-steering`@efcbc9f,
  `harness/explore17/steer_mid-18377699.json`.
* Context-model screen (`cmscreen.c` on slot 09's dump 18364229, article zone 18.93–49.6 MB): 24 hashed count models
  vs the final, Bayes-mixed linear byte-level (job 18377704): all ≤ 0 (regret only). Sensitivity check vs tf alone
  (job 18378564): fxcm recovers only 0.31 % (true CPU-stack value 3.3 %) => the screen sees ~1/10 of mixing value,
  so this is a WEAK negative. Decisive version needs per-bit final probabilities in the dump (proposal in
  `docs/notes/17-doc-steering.md`). ~1 core-h.

## 2026-11-20T10:43Z — slot 04 — l2x40: doubling QAT length from 20 to 40 epochs buys nothing
* **Job 18363790** (2 A100, 19.1 h = 38.3 GPU-h; export 18363795): 40 epochs, λ 5.4e-9, ±7 from our recovery parent.
  **Strict 1.417104 bits/token, container 3,430,685 B ⇒ proxy +54 KB vs shipped** (l2x20, same λ: −11 KB).
* At matched bytes the 20-epoch frontier (quadratic through l1x20/l2x20/l3x20) gives 1.41662 at 3,430,685 B: the 40-epoch
  model is **0.0005 bits/token worse**, i.e. no gain from length (within run-to-run noise). The extra epochs only let the
  size term shrink the container further along the same frontier (C1 proxy 3.811 MB at e20 → 3.713 MB at e40).
* Curve (train bits/token / C1 MB): e4 1.4559/4.114, e8 1.4496/3.900, e16 1.4432/3.840, e24 1.4285/3.785,
  e32 1.4240/3.722, e40 1.4188/3.713.
* ⇒ for upstream's quantiser the QAT length is converged by ~20 epochs; the 0.0005 bits/token residual vs shipped at
  matched bytes is not a training-length effect. Running: p2l2x20 (parent effect), sg025/sg05/sg1 (rate-aware scales).

## 2026-11-20T11:05Z — slot 04 — NEGATIVE: rate-aware scales without LSQ normalisation collapse; fixed and resubmitted
* sg025 / sg05 / sg1 (18375678 / 680 / 682, λ 6.75e-10 / 1.35e-9 / 2.7e-9) **collapsed in the first epoch**: C1 proxy
  4.2 → 0.9 → 0.4 MB, train loss 1.96–2.02 bits/token at epoch 1 and ≈ 2.05–2.21 thereafter (l1x20: 1.49, 4.26 MB).
  Cancelled by me at epochs 16–17 (≈ 47 GPU-h spent; I should have checked epoch 1 — a watcher on the first epoch now
  runs for every new arm). Exports 18375679/681/683 cancelled.
* Cause: fakequant scales the task gradient of each row scale by 1/sqrt(numel(W)·qmax) (LSQ; ≈ 1/1,170 for an MLP
  matrix) and AdamW is per-parameter scale-invariant, so only the RATIO of task to size gradient on a scale matters;
  my size gradient on the scales was not scaled, so it outweighed the task gradient ~10^3×, and the steps grew until
  almost every code was zero. Fix: the same 1/sqrt(numel·qmax) on the size gradient of the scale
  (`rate_term.scale_grad_lsq_norm`, default on; unit-checked).
* Resubmitted as **18378916 sgn1** (λ 2.7e-9) and **18378918 sgn2** (λ 5.4e-9), 20 epochs, 2 A100 each, paired with
  l1x20 / l2x20; exports 18378917 / 919. The C40 mechanics check (18375434) had shown the strength but not the collapse
  (64 steps); the PTQ result that motivates the change is unaffected.

## 2026-11-20T11:40Z — slot 15 (fresh) — bit-exact CPU-side speed-up (prefetch, PGO): NEGATIVE, family closed
* Claim: `board/slots/15-cm-speed.md`. Branch `exp/15-cm-speed@b9ac9db` (from `exp/02-l1-harness`), switches `S15_PF14`,
  `S15_PEND`, `S15_FWPF` (default build unchanged). Write-up: `docs/notes/15-cm-speed.md`.
* Line-level attribution of slot 02's `02-prof5` samples (articles): the stalls are the first bucket read in `EKMC6::get<1>`
  (3.4 % of cycles, CPI 1.5), `get<0>` (1.2 %), and the dW column gather in `fw_apply` (2.9 %, CPI 2.1). The prefetch ceiling is ~1.5-2 h.
* Builds 18375856-60 (+ debug ELFs 18378423-26, deterministic: same image sha). L1 runs to 5 % with perf, all **byte-identical
  (4,005,223 B)**: job 18376041 (ctl×2, all×2, pf14, fwpf, pend; node221) and replication 18378450 (ctl×3, pf14×3; node224).
  The first pf14 run showed −13 % fxcm context-map cycles; this **did not replicate** (+2.5…+9 %, CPU s +0.9/+1.7/+3.1 % slower in
  pairs). pend and fwpf: no change in their components. Instruction overhead: +0.41 / +0.45 / +0.06 %.
* PGO: the package's profiling step (`./cmix -c prof_input/input`) fails with E256 in our build (jobs 18376049, 18379084 with the
  original input, 18379085): the profile it writes is empty. As a by-product this measures the value of the shipped profile.
  Without it (job 18378427): instructions +1.78 %, CPU s +5…+6.5 %, coded bytes +171 at 5 % (output depends on the profile), comp9 −9,102 B. Weak (2 pairs).
* Noise floor on these shared Zen 4 nodes: ±3-6 % CPU s between identical runs in one job, so ≤ 2 % effects cannot be resolved without ≥ 4 pairs.
* ~141 core-h (account 2026-259). Results charted: `15-prefetch` 0 (frees no time); `15-no-pgo` −220 (time charged at 85 KB/h).

## 2026-11-20T13:30Z — slot 19 (fresh explorer) — multi-stream decoding: claim, paper bound, L1 split-cost runs submitted
* Claim: `board/slots/19-multistream.md`. Code: `exp/19-multistream` (worktree `$HP_WORK/wt/19`, based on
  `exp/09-l1dump`; `harness/explore19/`). Evidence: `$HP_WORK/runs/e19/`.
* Idea: code the stream as B independent lockstep streams so every transformer call is a B-row block (no
  speculation, unlike slot 08), and CM table reads of B streams can overlap. Not bit-exact with the leader.
* Paper bound from peers' measurements (no new compute): slot 08's C(n)/n is the per-row cost of a B-row block:
  Zen 4 B=4 0.783-0.790, B=8 0.768-0.777; Zen 2 0.825 / 0.818 (attention + KDA are per-row and do not shrink).
  On ~24 h of read rows that frees 4.2-5.6 h; slot 15 bounds all CM memory stalls at 6-7 h (0 to ~2 h plausibly
  hideable across streams). Gross 4.2-7.5 h = **0.36-1.1 MB of S at 85-150 KB/h, before the split cost**.
* Split-cost proxy (the falsifier): the first 6,400 ordered units (index 71,148 on, ~25 MB of stream) cut into B
  chunks of equal raw bytes and re-emitted in byte lockstep at page granularity (`interleave_order.py`, job
  18379153), so each page keeps its in-chunk neighbours but sits ~B-1 foreign pages away from them. L1 runs to 10 %
  with build `09-ord` (`L1_ORDER_IN`): B=4 job **18379154**, B=8 job **18379155**; compared with slot 09's control
  dump 18364229 by exact region cost (`region_cost.py`). Kill line: final region cost > +0.5 % (split cost would
  eat most of the gross bound).

## 2026-11-20T15:45Z — slot 17 — per-bit dump + logistic-mixer screen, validated on an fxcm ablation; new CPU memory models negative
* `exp/17-bitdump`@374d6b2: `L1_DUMP` also writes per coded bit (from 18.93 MB) the final logit, tf, ppmd, fxcm's TRUE
  final input, bit context. Builds 18378585 (`17-bd`), 18378586 (`17-bd-fxn2` = + `L1_FXCM_NEUTRAL=2`); L1 run
  **18378601** to 10 % (5.4 h, 4 cores), `$HP_RUNS/17-bd10/`. Control dump identical to slot 09's 18364229 (output-neutral).
* Exact ablation in articles 18.93–49.6 MB: fxcm neutral-2 **+521,405 bits (+1.29 %, 2.12 KB/MB)**.
* Screen `harness/explore17/bitscreen.c` (`exp/17-doc-steering`@a2977bf): online logistic mixer + optional 2nd layer/APM
  on the final logit. Validation: adding fxcm's true final input back to the neutral-2 final recovers 0.30–0.35 %
  of the 1.29 % (jobs 18381081/83/18381118) => **sensitivity ~1/4** (not a rough reproduction; it is a calibrated
  lower bound). Control re-mix tf+ppmd: −0.017 % (regret floor).
* Candidates on the control (jobs 18381080/82, 18381117 with 2^26 tables): raw order 6–48 −0.006 %, '@'-free order
  −0.004 %, word contexts −0.008 %, fast order 2/3 −0.034 %, all −0.027 %; vs the floor +0.010..+0.013 % => x4 ≤ 0.05 %
  (≤ ~40 KB before CPU cost). **Below the 0.1 % line; family closed (moderate confidence).** ~30 core-h in all.

## 2026-11-20T18:30Z — slot 20 (fresh explorer) — context reach: per-layer attention-window screen (CPU, exact engine)
* Claimed `board/slots/20-context-reach.md`. Family: the reach of the 4 softmax-attention layers (KDA already spans the
  document; cross-document carry is slot 10's, negative). Notes: `docs/notes/20-context-reach.md`. Code: branch
  `exp/20-context-reach`, `harness/slot20/` (engine patch for per-layer windows + slot 03's row screen with finer
  position buckets). Evidence: `$HP_WORK/runs/20-reach/`.
* Jobs (account 2026-259): 18381250 (16 c × 15 min, 15 shrink arms), 18381444 (failed build, 0 min), 18381458 (10 c,
  extension arms, ATTN_WIN 4096 build), 18381732 (8 c, mixed per-layer arms), 18381743 (2 c, pinned serial timing),
  18381766 (4 c, CPU dry run of the GPU arm config). ≈ 9 core-hours.
* Identity: patched engine at 2048 ×4 = unpatched `row_ce_20` = 1.385997 bits/token (300 C40 docs × 8,192 rows).
* **No retraining, 2048 is a sharp optimum both ways.** Stream-weighted ΔCE: 1536 ×4 +0.0054, 1024 ×4 +0.0183,
  512 ×4 +0.062; one layer at 256: layer 15 +0.0081, layer 7 +0.0141, layer 11 +0.050, layer 3 +0.058; extension
  (relative distances never trained): layer 15 → 4096 +0.0025, 2560 ×4 +0.0060, 4096 ×4 +0.037.
* Timing (pinned, ABAB): 7.95 ns per attended slot, linear (2048 299.8 s, 1024 259.7 s, 512 244.5 s on 1.51 M rows);
  the 5.9 h attention of slot 02 is the conservative basis (node-measured slot-proportional part: 7.45 h).
* Best no-retrain point: layer 15 → 1024, +0.00106 bits/token (+60 KB) for −0.64 h: net +6..−36 KB at 85–150 KB/h —
  within conversion error, not a result. Attempts rows: 20-win-shrink −60 KB, 20-win-extend −223 KB.
* Open claim (weak, from neif 1.0's trained window runs: 2048 vs 1024 ≈ −125 KB whole stream): a model *trained* at
  1024 may cost only ≈ 0.002 bits/token for −2.56 h, net −90..−260 KB if the hours are spent again. GPU arm written
  for the lead: `$HP_WORK/wt/20/harness/slot20/gpu/full-s20-win1024.env` (slot 05's arm.sh, recovery cfg with only
  window_size changed; CPU dry run OK, job 18381766). ≈ 11 GPU-h to the epoch-16 eval; pre-registered: ΔCE(e16) vs
  1.386391 < 0.0039 → continue; > 0.0068 → dead.

## 2026-11-20T15:37Z — slot 20 — GPU arm s20-win1024 (job 18382148, submitted by lead): watcher setup; correction
* Correction: my previous entry and the two attempts rows are stamped 18:30Z; the real time was ≈ 15:30Z.
* Watcher: `watch.py` reads `<ref>/train/log.jsonl`; the recovery run keeps `log.jsonl` at its top level. Shim (mine,
  no change to watch.py): `$HP_WORK/runs/20-reach/ref-recovery/train/log.jsonl` -> recovery/log.jsonl. Self-replay
  `watch.py check ref-recovery --ref ref-recovery --max-step 2000 --out-dir runs/20-reach/ref-selftest`: state ok,
  126 records, loss-ref 0.0. The arm will be checked with `--ref $HP_WORK/runs/20-reach/ref-recovery`.
* Timing risk: the control took ≈ 523 s/epoch on 4 A100 (evals at e4/e16 included); 16 epochs ≈ 2.3 h + staging +
  eval0 + compile vs 3.25 h − STOP_MARGIN 40 min. The e16 eval may not fit; arm.sh resumes in a new job if needed.

## 2026-11-20T16:17Z — slot 20 — attention skip threshold (relevance-limited reach): negative; family plateau
* Job 18382157 (2 c, pinned serial, ABAB-style order): the engine's own `skip_threshold` (positions with
  score − max < −thr leave the softmax; exp and V row skipped) on all four window layers, same row screen.
  thr 13 / 10: 1.385997 (identical); 8: +0.00006; 6: +0.050; 4: +0.30; 3: +0.44 bits/token.
  Time: 284.8–302.1 s for every threshold incl. exact (two exact runs 284.8 / 296.6): **no measurable saving** — the QK
  scan is unchanged and the kept set stays dense where bits survive. Dead. Evidence: runs/20-reach/skip_18382157.txt.
* Plateau rule: four attempts in the reach family (shrink, extend, mixed per layer, skip) without a credited gain.
  The family stays open only through the GPU arm s20-win1024 (job 18382148, running, watcher state ok at step 896:
  train loss +0.0062 nats vs recovery at the same step, alarm mode).

## 2026-11-20T16:22Z — slot 04 — p2l2x20: the better parent survives QAT only partly (−33 KB vs shipped, best so far)
* **Job 18363792** (2 A100, 9.7 h = 19.5 GPU-h; export 18363796): l2x20's recipe (20 QAT epochs, λ 5.4e-9, ±7) from
  parent2 (bf16 1.344953 instead of 1.347660). **Strict 1.413714 bits/token, container 3,483,102 B ⇒ proxy −33 KB vs
  shipped** (l2x20: −11 KB).
* Parent effect at matched bytes (recovery-parent 20-epoch frontier, quadratic through l1x20/l2x20/l3x20, at 3,483,102 B:
  1.41425): **−0.00053 bits/token ≈ −30 KB**. Of the 0.0027 bits/token the parent gained in bf16, about 20 % survives
  QAT, and the effect is at the size of run-to-run noise (~0.0005). Expected gain if all the λ points were rerun from
  parent2: the frontier optimum moves from ≈ −20 KB to ≈ −50 KB (estimate, not measured).
* Curve (train bits/token / C1 MB): e4 1.4557/4.200, e8 1.4416/3.886, e12 1.4314/3.817, e16 1.4220/3.763, e20 1.4149/3.759.

## 2026-11-20T16:38Z — slot 20 — s20-win1024 (job 18382148): epoch-4 evaluation
* Full-package bf16 in-sample CE at e4: **1.413204** vs control (recovery) e4 1.406303 → ΔCE **+0.0069** bits/token
  (start state at window 2048: 1.408913, eval0). Untrained damage on the CPU screen was +0.0183, so 4 epochs already
  recovered ≈ 60 %. Watcher (alarm mode, ref shim): ok, train loss − ref 0.0062 nats at step 896 → 0.0049 at 2179.
* Pre-registered verdict applies at e16 (< 0.0039 continue, > 0.0068 dead); no action now. Evidence:
  runs/05-growth/full/s20-win1024/train/result.json, watch/status.json.

## 2026-11-21T00:30Z — slot 19 (fresh) — multi-stream decoding: split cost measured, NEGATIVE (family dead)
* L1 runs to 10 % complete: B=4 job 18379154 (node227, 3.9 h), B=8 job 18379155 (node228, 5.4 h), build `09-ord`
  with `L1_ORDER_IN=runs/e19/order_ilv{4,8}.txt`. Compared with control 18364229 by exact region cost, job 18386298
  (`runs/e19/cmp_18386298.out`, `exp/19-multistream@916fa6b harness/explore19/region_cost.py`). Pages are matched by
  sequence and hash, because the metadata block's length depends on the order. Pages before and after the region
  agree to within ±160 B.
* Region = 6,400 units, 30.6 MB of stream, control final 5,034,024 B. **B=4: final +34,782 B (+0.691 %)**, tf +0.49 %,
  fxcm +1.25 %, PPMd +0.28 %. **B=8: +43,661 B (+0.867 %)**, tf +0.56 %, fxcm +1.66 %, PPMd +0.34 %. On matched pages
  only: +24,172 ± 2,835 B and +29,246 ± 2,627 B. The rest comes from history-dependent page bytes (comment index,
  link-text marks), which make the region 5.8 / 8.4 KB longer.
* Extrapolated to 76.4 MB of article payload, the split costs −530 KB / −660 KB of S, against a gross 0.36–1.1 MB of
  freed time. Net about −0.2 to +0.5 MB, central ≈ 0, for weeks of engineering (per-stream PPMd text areas and
  per-stream state in every model). Above the +0.5 % kill line, so the family is dead. The loss is the CPU models'
  locality (fxcm), the same thing the leader's article order buys.
  Write-up: `docs/notes/19-multistream.md`. Chart rows 19-multistream-b4/b8 carry the split cost only (freed time is
  not credited).

## 2026-11-20T19:10Z — slot 21 (fresh explorer) — claim doc-gating; per-page fxcm value measured; gated L1 run submitted
* First pick ("comp9 derives the weights, ship once") withdrawn before work: it is slot 12's family (tier 3, negative).
  Claimed `board/slots/21-doc-gating.md`: the encoder decides per document whether the fxcm text model runs (parse-only
  otherwise, flags as side info), so the decoder's hours go where the margin is highest.
* Evidence, exact (no new compute): per-page fxcm value = fxn2 - control final cost from the per-byte dumps of job
  18378601 (`$HP_RUNS/17-bd10/`), 7,717 pages, 30.67 MB of articles (`$HP_RUNS/21/pagegate_fxn2.txt`, `pagegate2_fxn2.txt`).
  50-KB windows (as in 11's oracle) hide the heterogeneity: gating 50 % of bytes there loses 36 % of the value; per page
  27 % (oracle) / 30 % (2-fold cross-fitted predictor from control-run features, corr 0.83, no shadow fxcm needed).
  Chunks < 1 KB are noise-dominated (oracle shows spurious gains), so pages are the unit.
* Economics vs slot 06's fxlite (fxcm off in all text: -12.4 h for +1.02-1.06 MB), `$HP_RUNS/21/gate_econ*.txt`:
  keeping fxcm only on the top-ranked pages beats the best all-or-nothing choice by +78/+184/+147/+110/+81 KB for a time
  sink of 60/80/100/120/150 KB/h (predictor ranking, before side info ~15-25 KB and before lost learning). WEAK until
  the real gated run: these numbers come from an ablation that keeps fxcm learning on every page.
* Build `21-gate` (job 18386535, `exp/21-doc-gating@154c977`, `-DL1_HARNESS=1 -DL1_FXCM_LITE=1 -DL1_FXCM_GATE=1`):
  per-stream-byte switch of 06's parse-only mode from a range file. L1 run **18386587** (6 cores, to 9.9 %): ctl (no
  gate file, must equal 06-ctl 8,305,426 B), keep214 (fxcm kept on 21.4 % of article bytes; predicted +39,324 B with no
  lost learning), keep467 (46.7 %; predicted +21,621 B). Result: `$HP_RUNS/21-gate10/`.

## 2026-11-20T18:18Z — slot 20 — INTERVENTION s20-win1024: graceful stop (pre-registered kill line crossed)
* Trigger: pre-registered verdict at the epoch-16 evaluation: ΔCE = 1.394422 − control 1.386391 = **+0.0080 bits/token**
  > kill line +0.0068 (break-even for −2.56 h at 85–150 KB/h is +0.0039..+0.0068). Gap trend: e4 +0.0069 → e16 +0.0080
  (it widens; the control keeps using its reach). Watcher: ok throughout, train loss − ref 0.0049..0.0062 nats.
  Evidence: runs/05-growth/full/s20-win1024/train/result.json, watch/status.json, events.jsonl (no events).
* Action: `touch train/STOP` (stops at the end of epoch 17; STOP_MARGIN would have stopped it at about the same time).
  Decided by: slot 20. Cost: job 18382148, ≈ 2.5 h × 4 A100 ≈ 10 GPU-h, all of it the measurement.
* Reading: the trained window-1024 model keeps ~44 % of the untrained damage (+0.0080 vs +0.0183 on the CPU screen).
  neif 1.0's trained 2048-vs-1024 gap (≈ 0.002 bits/token-equivalent) does not transfer to the 2.0 model; ΔS ≈ +456 KB
  of bits for ≈ 2.6 h freed (worth ≤ 218–384 KB) → net ≥ +70..+240 KB worse. Uniform window reduction is dead.
* Remaining option (weak, not requested): per-layer arm `full-s20-w2121.env` (layers 3/11 at 2048, 7/15 at 1024, via the
  trainer's native `window_size_multipliers`; CPU dry run 18384315 OK, multipliers verified in the built config).
  Untrained +0.0036 for −1.28 h; at the measured 44 % retention ≈ +0.0016 vs break-even +0.0019..+0.0034 → at most
  −20..−100 KB, and only if the freed 1.3 h are spent again. Low priority; ~11 GPU-h to e16; kill line +0.0034.

## 2026-11-20T18:23Z — slot 18 (fresh explorer) — long-repeat elision / whole-row skip: negative
* Idea: rows the decoder can mark as near-certain (long match, or PPMd prior max >= thr) are removed from the
  transformer entirely (no step, no K/V, no KDA update) and coded by the rest of the mix; the freed time is the gain.
  Code: `exp/18-repeat-elision@f422483` (`harness/explore18/`), `exp/18-skip-l1` (`L1_SKIP_MODE`, `L1_SKIP_THR_E4` in
  `compressor/src/tf1/tf1_engine.cpp`, default off). Evidence: `$HP_WORK/runs/18/`, `$HP_RUNS/18-skip10*/`.
* (1) Zero-shot engine replay, transformer + static mix proxy, 300 C40 docs (job 18377675, `runs/18/skip_18377675.txt`):
  long-match rules are dead on the marked rows alone: match class 15 (5.7 % of rows) loses 0.276 bits/row, class >= 12
  0.306, vs a skipped row's value of 0.033-0.058 (175 us). Prior-confidence rules pass that floor (max >= 0.996: 0.021
  bits/row) but whole-row skip wrecks later rows zero-shot (prior >= 0.99: +0.31 bits per unmarked row).
* (2) CPU proxy, small transformer with PPMd-prior logit mixing on C40, trained with vs without the gaps (jobs 18377702,
  18377715, two seeds): retrained gapped model -0.003..-0.006 bits/unmarked row vs ungapped (zero-shot +0.013..+0.021).
  WEAK: the proxy is 18x less context-sensitive than the shipped model (see 3), and slot 20 measured that a retrained
  2.0 model keeps 44 % of the untrained damage of a shorter window.
* (3) L1, real coder, 10 % prefix, exact bytes vs `stream_rate.tsv` (jobs 18377891, 18379498; builds 18377724/5,
  18379491-3). Marked = plain stream rows with PPMd prior max >= thr; mode 1 = transformer masked (title-mask zone),
  still fed; mode 2 = also not fed.
  | arm | marked rows (of 34.27 M plain) | delta B at 9.9 % | bits/marked row | full-stream extrapolation |
  |---|---:|---:|---:|---:|
  | mask, thr 0.9961 | 139,438 (0.4 %) | +789 | 0.045 | -6 KB |
  | skip, thr 0.9961 | 139,438 | +5,550 | 0.32 | -58 KB |
  | mask, thr 0.98 | 6,474,481 (18.9 %) | +46,718 | 0.058 | -683 KB |
  | skip, thr 0.98 | 6,474,474 | +905,416 | 1.12 | -14.4 MB |
  Time: skipping saves 1.97 M instructions per row (12.76e12 over 6.47 M rows), ~260 us/row at reference speed, i.e.
  a skipped row is worth 0.049-0.087 bits at 85-150 KB/h (more than slot 10's 175 us average: read rows are dearer).
* Verdict: even with the context damage fully trained away, masking the confident rows costs 0.045-0.058 bits/row in the
  real mix (more than the static-mix proxy's 0.021-0.031: the mixers lean on the transformer), against 0.049-0.087 bits
  of time: net -0.15..+0.25 MB at thr 0.98 *before* any retained context damage. Zero-shot context damage is 0.25 bits
  per unmarked row; at slot 20's 44 % retention that is ~-6 MB; even 5 % retention eats the whole margin. No GPU request.
  CPU used: 114 core-hours. Slot 18 retired.

## 2026-11-20T20:15Z — slot 16 (fresh) — memory/SEMCACHE geometry: dead at the margin (~30-40 KB per GiB, ≈ 0 net)
* L1 run **18376280** (builds 18376265-268, `exp/16-memory-tier@1b2b2ea`), 4 arms in one job to 19.9 % (99,712,930 B);
  control reproduces `02-report/stream_rate.tsv` exactly (199/199). All arms stay at the clamp (10.21-10.24 GB): the extra
  SEMCACHE RAM comes out of the PPMd pool. Evidence `$HP_RUNS/16-sem20/`, notes `docs/notes/16-memory-tier.md`.
* idx2 (30 slots/bucket, +960 MiB): **-5,171 B** at 19.9 % (-400 B per 1 % late) ⇒ -31..-37 KB full stream (linear);
  +0.74 % instructions (~+0.36 h ⇒ ~31 KB at 85 KB/h) ⇒ net ≈ 0 before cache-miss cycles and paging.
* ring2 (2^25 ring, +1.09 GiB): **-884 B** (-59 B per 1 % late) ⇒ -6..-8 KB. ringh (2^23 ring, -0.55 GiB): **+4,507 B**
  (+362 B per 1 %) ⇒ +33 KB. Shipped geometry sits at the knee; ring -> index reshuffle loses.
* Cycles unusable (idx2 and ringh both +11 % on slower cores although ringh does fewer instructions); sys time (paging)
  69 s ctl vs 258 / 329 s idx2 / ring2 at 20 %: weak sign of +0.2-0.4 h per GiB taken from the pool.
* Neighbour ages (control): top-1 mode in [2^20, 2^21) entries; 4.7 % in the oldest octave; with a 2^25 ring 1.1 % of
  top-1 lie beyond 2^24 entries and are worth ~59 B per 1 % of stream. The index already reaches the whole ring.
* Verdict: RAM is worth ≲ 40 KB per GiB at its best margin; disk tier for SEMCACHE impossible (random 64 B key reads).
  Family closed. Slot 16 core-h ≈ 136 of 300.

## 2026-11-20T21:10Z — slot 22 (fresh explorer) — headcost: output-head share of transformer time is ~0.4 %; killed on exact arithmetic
* Claimed `board/slots/22-headcost.md` (first pick "fwdcost" withdrawn before any work: it is slot 08's int-kernel family).
* Exact op count from slot 03's `exp/03-anatomy:harness/analysis/results/tensors.tsv` (int4 tensors, params = MACs per
  row): output head 208x192 = **39,936 MACs/row** vs per-row matmul MACs ~6.6 M (attn qkvo 0.39 M, KDA qkvo 1.77 M, KDA
  gates 0.59 M, MLP up 3.15 M, MLP down 3.15 M x ~20 % active (slot 05) = 0.64 M, prior embedding 0.04 M) plus
  softmax attention 4 x 2048 x 384 = 3.1 M => head ~0.4 % of MACs. Slot 02's profile bucket that contains the head
  ("depth-mixture rows, norm+quant, head, glue") is 3.8 % of article time = 1.9 h in all. Removing the head entirely
  frees <= ~0.1-0.3 h => **<= 15-45 KB. Family dead** (agrees with slot 12's note "head ~1 % of compute").
  No job (computation on committed tables). Plateau count 1 of 3; switching to the next family on my list.

## 2026-11-20T21:40Z — slot 22 — payload by dictionary-code band (exact, L1 dump); dictionary code assignment already optimised by the leader
* `harness/explore22/code_bands.py` (`exp/22-dict-order`, worktree `$HP_WORK/wt/22`), job **18387624** (2 c, 18 s) on
  slot 09's control dump 18364229, articles 18.93-49.6 MB (30,675,931 rows, final 5,043,670 B):
  | class | rows | final share | final b/row |
  |---|---:|---:|---:|
  | 1-byte codes (rank < 80) | 7.18 % | 14.1 % | 2.59 |
  | band 2 (rank 80-3919): lead / last | 6.57 % / 6.57 % | 15.1 % / 7.6 % | 3.03 / 1.53 |
  | **band 3 (rank 3920-44879): lead / mid / last** | 6.12 % x 3 | **14.1 / 9.1 / 6.1 %** | 3.02 / 1.96 / 1.31 |
  | band 4 | 0.19 % | 0.6 % | 4.2 |
  | space before a code (or case mark + code) | 14.3 % | 2.0 % | 0.185 |
  | case mark / lowercase letters / other | 7.7 / 11.4 / 26.8 % | 3.1 / 12.9 / 14.8 % | 0.53 / 1.49 / 0.72 |
  Band-3 words: 1.88 M tokens, 6.29 bits/word, **29.9 % of the payload** (band 2 4.56 bits/word, 22.8 %).
  Output `$HP_WORK/runs/22/bands_18387624.out`.
* Family "dictionary code assignment by distributional clusters" (my attempt 2): **not new**: upstream
  `src/preprocess/dict_derive.cpp` already orders bands 3+4 by an online segment model + co-occurrence clustering with
  hint parts (H3..H5), and band 1/2 come from the hand-grouped cmix/phda `english.dic`. A better clustering needs a
  transformer retrain to measure; ceiling (0.5 % of the band-3 cost) ~125 KB. Dropped without further spend.
  Plateau count 2 of 3.

## 2026-11-20T20:20Z — slot 23 (fresh explorer) — lattice (D4/E8) weight codes: textbook space-filling gain, deployable, ~69–101 KB of container at equal MSE (weak, PTQ only)
* Claimed `board/slots/23-vector-weights.md` (non-scalar weight codes). Branch `exp/23-vector-weights@c3fb659`, code
  `harness/explore23/`, `harness/gpu/qgap23/`; evidence `$HP_WORK/runs/23/`; notes `docs/notes/23-vector-weights.md`.
* Source: float recovery parent (`runs/l0-train-a/recovery/ende/model.tch`), all 155 quantised matrices (9.24 M weights),
  rows RMS-normalised. Rate = real static order-0 code with the lattice constraint on the last coordinate (equals slot
  04's H0 for scalars; my urow rates reproduce `runs/04-qgap/c40-ptq-a/ptq.jsonl` to 4 digits).
* Unclamped (job 18387619): D4 saves 0.060, E8 0.108–0.109 bit/weight at equal MSE for 2.8–4.0 bits/weight, which is
  exactly the space-filling gain. There is **no dependency/shape gain** beyond it (the weights act as independent
  scalars after row scaling).
* Deployable ranges (qmat.h int16 bound: dense |w| ≤ 8 for d_in ≤ 256, ≤ 10 for d_in = 192; sparse nibble [-8,7] with
  bias 8). Job 18387622, Pareto frontiers: D4 vs scalar ±7 = 0.060 bit/weight = **68–69 KB container** at 2.6–3.2 bits/weight;
  scalar ±8 (control) +0.000–0.002. Job 18387627: E8 with |y| ≤ 10 (2E8 form) on the dense sites 0.102–0.107 bit/weight up to
  3.0 bits/weight (77 KB + D4 sparse 24 KB = 101 KB), but it cannot reach 3.2 bits/weight for 91 of 136 tensors (clamp);
  |y| ≤ 12–14 would need wider accumulation.
* Fisher-weighted error at equal m (job 18387632, quantisers of `qptq23.py`, slot 04's cached Fisher): at ≈ 3.11
  bits/weight d4row −7.6 %, e8row −9.7 % vs urow; at 2.58–2.86 bits/weight −6..−8 % / −11..−12.5 %. Interpolating
  slot 04's PTQ curve gives about −0.06 bits/token at equal rate in PTQ (estimate, not evaluated).
* Implied: **+137 KB (D4) to +200 KB (E8+D4) of S gross**, if QAT keeps the PTQ/MSE gain. That is unmeasured and
  is a weak claim. Engine needs: NP2 lattice-vector coding, nibble bias 8, no dense kernel change.
* GPU request (lead submits): `harness/gpu/qgap23/` PTQ screen on C40, 19 points (urow / d4row / e8row / ftrow ±
  lattice), ≈ 0.7–1 GPU-h. Kill line: < 0.03 bits/token at equal bits/weight, or no gain on top of ftrow.
* attempts.tsv: `23-lattice-d4` is credited **0**, not 137. The +137..+200 KB is an equal-MSE ceiling with no model
  evaluation, so it must not appear as the best attempt on the chart. The credit changes after the PTQ/QAT evaluation.

## 2026-11-20T22:20Z — slot 22 — CORRECTION to 21:40Z band table + sepfold (separator elision) row arithmetic, exact
* **Correction.** The 21:40Z classifier took every lead byte >= 0xF0 as a 3-byte code; band-2 leads span 0xD0-0xFF
  (`CodeWord`: 0xD0 + r/80 for r < 3920), so a lead >= 0xF0 followed by a byte < 0xD0 is a 2-byte code. Rerun job
  **18387647** (`code_bands.py` fixed): band 2 lead/last 9.00 % x 2 of rows, 20.5 % / 11.1 % of final; **band 3+4:
  11.3 % of rows, 20.2 % of the payload** (1.13 M band-3 words at 6.98 bits/word; band-2 words 4.62). The 21:40Z
  conclusion (code assignment already clustered by the leader, family dropped) is unchanged.
* **sepfold, attempt 3 (plateau count reset only if it improves).** Transform: a word start (code lead byte, or case
  mark 0x40/0x07 directly before a code; escaped bytes excluded) implies one preceding space; a new glue token marks
  word starts without one. Exactly invertible (checked on 5 slices x 300 k rows, `sepfold_proxy.py` fold/unfold).
* Whole coder stream after the gate (`pkg/neif2-full/pkg/ppmd-bytes.uint8`, token ids mapped through
  `vocab-bitmap.u8`), job **18387646**: 488,038,367 rows; word starts 103,800,063, 80.8 % with a space directly before;
  **-83,914,861 space rows +19,885,202 glue rows = net -64.0 M rows (-13.1 %)**. Glue contexts are mostly deterministic
  ('[' 32.7 %, newline 7.5 %, '/', quote, '.', '-', '(' ...). Article slices: -12.4 % .. -18.5 % rows.
* Cost of the removed information (dump 18364229, articles 18.93-49.6 MB): space-before-word rows = 15.6 % of rows,
  **2.21 % of the payload, 0.187 bits/row**; word starts without a space cost 0.888 b/row (with 2.583).
* Time side (estimate from slot 02's profile, not measured on a folded stream): transformer 26.5 h x 64.0 M /
  (488-544 M rows) = 3.1-3.5 h; fast-weight head ~0.4 h; per-bit CPU stages 18.3 h x 13 % x 0.5-1.0 = 1.2-2.3 h;
  **~4.8-6.3 h freed = 0.41-0.95 MB of S at 85-150 KB/h**, provided a sink for the hours exists (2.0 already leaves
  5.3 h unused). Break-even: the folded stream may cost at most +0.5..1.1 % more payload.
* Bits side: CPU proxy jobs 18387648-51 (small causal transformer trained in-sample on the same 8 M-row article slice,
  orig vs fold, 2 seeds each; total bits compared). Pending.

## 2026-11-20T20:40Z — slot 23 — PTQ screen 18387641 (C40, 1 A100, 9 min): mixed result, D4 narrowly passes on top of the step allocation; E8 out; D4 retraining arm prepared
* `runs/23/c40-ptq23-a/ptq.jsonl` (recovery parent, weights only, eval stride 2). The urow control reproduces slot 04's
  ptq-a exactly (1.538 / 1.734 / 1.8611). Δ bits/token is measured against the reference at equal bits/weight, interpolated:
  | scheme | ≈3.37 | ≈3.11–3.18 | ≈2.86–2.91 |
  |---|---:|---:|---:|
  | d4row vs urow | −0.015 | −0.093 | **+0.040** |
  | e8row (\|y\|≤10) vs urow | – | −0.091 / −0.111 | −0.037 |
  | D4 + ftrow a=0.5 vs ftrow | −0.022 (3.24) | – | −0.041 (2.91) |
  | E8 + ftrow vs ftrow | +0.256 (3.17) | – | +0.041 (2.89) |
* Reading: the PTQ bits/token follow the 6–10 % Fisher-error reduction on average, but each point carries noise of the same
  size as the effect (D4 ranges from −0.09 to +0.04). E8 fails on top of the step allocation: the ±10 box clips the fine
  steps that ftrow gives to sensitive tensors. Kill line: E8 alone passes, but nothing on top of ftrow → **E8 dropped**.
  D4 + ftrow gives −0.022 / −0.041 (mean −0.032, at the 0.03 line) → **D4 narrowly passes**. Weak.
* D4 kept inside ±7 (job 18387674): it still saves 0.059 bit/weight at ≤ 3.0 bits/weight, 0.050 at 3.2 (vs 0.060 with ±8). With ±7
  the kernels, C1 grids and NP2 range stay as they are; only the container must use each 4-group's parity.
* **Arm prepared (not submitted)**, branch `exp/23-vector-weights@af09a68`, `harness/gpu/qgap23/`:
  * `lattice_fq.py` (D4 fake quantisation with an LSQ straight-through estimator) and `rx7r_lat.py` (upstream rx7r
    with `fakequant.install` wrapped).
  * `bake_lat.py` (weights baked onto the lattice for the strict eval, plus the parity-aware code rate) and `qarm23.sh`
    (a copy of slot 04's qarm.sh).
  * Envs `envs/full-lat-l2x20.env` (C1 v2, λ 5.4e-9, control and watch reference l2x20) and `envs/full-lat-sgn.env`
    (c1_rate_v2s, λ 2.7e-9, reference sgn1).
  * CPU test on the real QAT model: all 155 weight quantizers installed; the forward equals s·D4 and backward runs.
  * Pre-registered: loss within ±0.02 nats of the reference at steps 64/256/E1; hard early gate at ref + 0.05 nats
    (WATCH_EARLY_LOSS); graceful STOP if loss > ref + 0.03 at the end of epochs 1–3; success = dS_proxy_est < −100 KB vs
    the control. 2 A100 × ~10 h ≈ 20 GPU-h. Which env to use waits on slot 04's sgn strict results.

## 2026-11-20T21:00Z — slot 23 — base for the D4 arm: l2x20 (the sgn arms did not capture the allocation gain)
* Slot 04's sgn strict results (`runs/04-qgap/full/arms/sgn{1,2}/strict`, read with qarm_report.py vs l2x20):
  sgn1 1.40588 bits/token at 3.454 bits/weight (proxy dS **+640 KB** vs l2x20); sgn2 1.46001 at 2.574 bits/weight (**+1.67 MB**).
  Training per-row steps with a rate gradient does not reach the uniform-λ frontier, so the PTQ allocation gain did not
  carry over to QAT here. Following the lead's rule, the D4 arm goes on top of the frontier point **l2x20**
  (`envs/full-lat-l2x20.env`), not on top of sgn.
* Ready to submit (lead): `cd $HP_WORK/wt/23 && bash harness/gpu/qgap23/bind23.sh 23lat qgap23/qarm23.sh
  harness/gpu/qgap23/envs/full-lat-l2x20.env`, then `sbatch -A $HP_ACCOUNT --gpus=2 -t 14:00:00 -J hp-gpu-23-lat
  --export=ALL,SLOT=23lat $HP_REPO/harness/slurm/gpu_slot.sbatch` (≈ 20 GPU-h). Output `runs/23/full/arms/lat-l2x20/report.json`
  (dS_proxy_est vs l2x20, with code_MB reduced by the D4 parity saving from `strict/lattice_codes.json`).
* Caveat (it counts against the arm): sgn shows a PTQ-level gain (allocation, 0.07–0.16 bits/token) vanishing under QAT. The
  D4 PTQ gain is 5× smaller (≈0.03), so the prior that it survives is low. The arm's expected value is ≤ ~140 KB of S.

## 2026-11-20T21:05Z — slot 04 — NEGATIVE: rate-aware scales (sgn1, sgn2) lose to upstream's weight-only size term
* **18378916 sgn1** (λ 2.7e-9; 2 A100, 9.8 h; export 18378917): strict 1.405880, container 4,015,935 B ⇒ **+588 KB** vs shipped.
  **18378918 sgn2** (λ 5.4e-9; 10.0 h; export 18378919): strict 1.460010, container 3,010,692 B ⇒ **+1,644 KB**.
  Against the uniform 20-epoch frontier at the same bytes: sgn1 +0.0037, sgn2 +0.0167 bits/token (extrapolated
  below 3.25 MB). The early gate passed (watcher clean, only a soft "idle" at the end-of-run evaluation).
* **Occupancy (harness/gpu/watch/occupancy.py on e0020; share of all 9,241,392 codes):**
  | arm | 0 | \|q\|=1 | 2 | 3 | 4 | 7 | \|q\|∈{1,3} |
  |---|---:|---:|---:|---:|---:|---:|---:|
  | shipped | .260 | .002 | .343 | .062 | .133 | .097 | .065 |
  | l1x20 | .236 | .019 | .296 | .123 | .118 | .098 | .141 |
  | **sgn1** | .226 | **.179** | .252 | .132 | .091 | .028 | **.311** |
  | l2x20 | .270 | .001 | .412 | .031 | .107 | .077 | .032 |
  | **sgn2** | .355 | **.374** | .174 | .069 | .021 | .001 | **.443** |
  | p2l2x20 | .270 | .001 | .411 | .027 | .122 | .079 | .028 |
  The hypothesised mechanism is confirmed: with the size gradient on the scales the steps grow, the odd levels fill
  again (|q|=1 0.06 % → 37 %) and the clamp empties (±7 7.7 % → 0.07 %). **But it is worse**: upstream's weight-level
  size term, which empties odd codes, is an effective non-uniform, per-weight-selective quantiser (it coarsens exactly
  the weights the task does not need), while a bigger row step coarsens every weight of the row. The PTQ allocation
  gain (per-tensor Fisher steps) does not carry over to QAT, which already allocates at weight granularity. Closed.
* Quantiser line so far: uniform ±7 with upstream's weight-level size term is at its frontier (20 vs 40 epochs equal;
  scale-level size term worse; non-uniform codebooks no better in PTQ; wider grids not deployable). Remaining
  deployable lever from this slot: the λ optimum from parent2 (submitted below).
* Submitted: **18387736 p2l15x** (λ 4.05e-9) and **18387738 p2l26x** (λ 7.0e-9), 20 epochs from parent2, 2 A100 each
  (≈ 19.5 GPU-h each), watcher ref p2l2x20, exports 18387737 / 739. With p2l2x20 (λ 5.4e-9, −33 KB) they bracket the
  parent2 λ optimum (recovery-parent fit: λ ≈ 4.9e-9). Pre-registered expectation: best of the three −30 … −60 KB;
  kill line: early gate of the watcher (loss > ref + 0.10 nats or size proxy outside 0.75–1.33× at steps 64/256/epoch 1).

## 2026-11-21T01:10Z — slot 22 — sepfold CPU proxy, equal epochs: folded stream +0.51 % bits in-sample, +0.20 % held-out (WEAK proxy)
* `exp/22-dict-order:harness/explore22/sepfold_proxy.py` (+ `.sbatch`): 0.91 M-param causal transformer (d 128, 4 layers,
  ctx 512, relu^2), trained in-sample for 10 epochs on stream rows 20.0-28.0 M of `ppmd-bytes.uint8` (articles),
  held-out rows 28.0-29.0 M; fold = separator elision (-10.84 % rows on this slice). Total bits of the slice compared.
  Jobs **18387648/49/50/51** (16 c each, 36-127 min; ~66 core-h). JSON: `$HP_RUNS/22/fold_{orig,fold}_s{1,2}.json`.
  | arm | train bytes s1 / s2 | held bytes s1 / s2 |
  |---|---:|---:|
  | orig | 2,326,496 / 2,327,274 | 361,918 / 362,274 |
  | fold | 2,335,900 / 2,341,460 | 362,297 / 363,390 |
  | delta | **+0.40 % / +0.61 %** | **+0.10 % / +0.31 %** |
* Break-even on this slice (time value scaled to its -10.8 % rows): +0.40..0.92 % of payload. So in-sample the proxy
  sits at break-even to slightly positive (net -0.1..+0.4 % of payload), held-out a little better.
* Confound: equal epochs gave the fold arm 11 % fewer optimizer steps; offline training compute is free, so the fair
  comparison is equal steps: jobs **18392593/94** (fold, epochs 11.216). Proxy weakness: tiny model at 2.3 b/row vs the
  real 1.36, no PPMd/match inputs, no CPU models; it bounds the sign of the bits effect only.

## 2026-11-21T03:40Z — slot 22 — sepfold CPU proxy, equal optimizer steps: folded stream -1.4..-1.6 % bits in-sample, -1.0..-1.2 % held-out (WEAK proxy)
* Jobs **18392593/94** (fold, epochs 11.216 = the orig arm's 4,882 steps; 16 c, 42 / 130 min). `$HP_RUNS/22/fold_fold_s{1,2}_eqsteps.json`.
  fold train bytes 2,289,114 / 2,295,202 vs orig 2,326,496 / 2,327,274 (**-1.61 % / -1.38 %**); held 357,540 / 358,675
  vs 361,918 / 362,274 (**-1.21 % / -0.99 %**).
* Reading: neither arm is converged (2.4 b/row). Equal steps give the fold arm ~12 % more text per window and per step;
  equal epochs give it 11 % fewer steps. The converged answer lies between -1.5 % and +0.5 % of payload; the
  fixed-window context gain (512 rows cover ~12 % more text) persists at convergence. Disambiguation: 30-epoch arms
  orig / fold equal-epochs / fold equal-steps, jobs 18392xxx (below), ~100 core-h.

## 2026-11-21T03:50Z — lead — L3 baseline verified end to end: cmix-neif 2.0 reproduces byte for byte, round trip OK
* **Compress** with our build (job 18344421, node225, EPYC 9534, pinned core 0): exit 0, archive9 **89,346,392 B**,
  sha256 `88dd7087…`, **identical to the published archive9** (same sha). S = 4,042,564 + 89,346,392 = **93,388,956 B**.
  Wall 59.93 h (user 210,278 s, sys 3,424 s), peak tree RSS 10,265,048 kB (9.79 GiB).
* **Decompress** the published archive9 (job 18344295, node222, pinned core 109): exit 0, 1,000,000,000 B, sha256
  `159b8535…` = enwik9, **roundtrip=OK**. Wall 61.70 h (user 216,786 s), peak tree RSS 10,258,680 kB (9.78 GiB).
* Time calibration: the entry reports 49.2 h on its reference machine; our shared Zen 4 nodes take 59.9 / 61.7 h
  (×1.22 / ×1.25). The 11.7 GiB figures in `progress.log` were not the process RSS (time(1) and the tree sampler agree
  on 9.78–9.79 GiB). Any full run of ours must be timed against this baseline on the same node class, not against
  the absolute limit. Evidence: `$HP_WORK/runs/neif2-ref-compress/`, `$HP_WORK/runs/neif2-published-decompress/`.

## 2026-11-21T07:30Z — slot 22 — sepfold 30-epoch proxy: bits effect converges toward ~0; time side is the whole case (WEAK)
* Jobs **18393307** (orig, 30 ep), **18393308** (fold, 30 ep = equal epochs), **18393309** (fold, 33.65 ep = equal steps
  14,648); 16 c, 1.9-3.2 h. `$HP_RUNS/22/fold_{orig,fold}_s1_e30{,eq}.json`.
  | arm (seed 1) | train bytes | vs orig | held bytes | vs orig |
  |---|---:|---:|---:|---:|
  | orig 30 ep | 1,985,146 | | 331,975 | |
  | fold, equal epochs | 2,003,971 | +0.95 % | 333,419 | +0.43 % |
  | fold, equal steps | 1,982,511 | **-0.13 %** | 331,996 | **+0.01 %** |
* Trend 10 -> 30 epochs at equal steps: -1.5 % -> -0.13 % (the fold arm's early lead is text-per-step exposure, which
  fades with training). Best estimate for a converged model: **bits-neutral, range -0.5 .. +1 % of payload**. So the
  family's value is the time side only: -64.0 M rows (-13.1 %, exact) = ~4.8-6.3 h = 0.41-0.95 MB at 85-150 KB/h, net
  of a bits effect of -0.4..+0.85 MB. attempts.tsv row `22-sepfold` = 0 (time not credited by the file's convention).
* Not measured: CPU models (fxcm word model, PPMd, SEMCACHE) on a folded stream; the real 9.3 M-param model with its
  PPMd/match inputs; actual seconds per removed row. Next step: L1-style timing of a folded stream is impossible
  without a retrained transformer, so the decisive test is a GPU L0 pair (folded vs plain package, same recipe).
  Total CPU spent by slot 22: ~185 core-h.

## 2026-11-21T07:40Z — slot 04 — parent2 λ bracket: the optimum is p2l2x20 (no fork)
* **18387736 p2l15x** (λ 4.05e-9; 2 A100, 9.8 h; export 18387737): strict 1.407484, 3,689,213 B ⇒ **+26 KB**.
  **18387738 p2l26x** (λ 7.0e-9; 9.8 h; export 18387739): strict 1.421066, 3,321,868 B ⇒ **+61 KB**.
  With p2l2x20 (λ 5.4e-9: −33 KB): quadratic in log λ ⇒ optimum λ ≈ 5.2e-9, ΔS ≈ −36 KB (in bytes: 3.53 MB, −38 KB).
  The interior optimum is not better than p2l2x20 by more than noise (≈ 28 KB), so no lower-LR fork (lead's rule).
  Watcher: no hard or soft alarm except the usual end-of-run "idle" during the evaluations.
* **Final frontier of this slot (20 QAT epochs, uniform ±7, upstream size term):** best measured candidate p2l2x20,
  1.413714 bits/token at 3,483,102 B, proxy −33 KB vs shipped — a tie within the proxy's accuracy.

## 2026-11-21T07:42Z — slot 04 — the C++ engine loads and codes with the new containers (incl. the K-capped one)
* Patch needed by ANY new container: `WeightsFile::load_compressed` checks an FNV-1a-64 of the whole container file
  against the shipped value 0xaec368ac6a568632 (`compressor/src/tf1/weights_io_compressed.cpp` ~750, static_assert in
  `weights_io.h:68`); the loader-test branch makes it a define `FX_WEIGHTS_FNV` (worktree $HP_WORK/wt/04-loader, branch
  exp/04-loader, built with -DL1_HARNESS=1; builds 18387759–762). FNV: shipped 0xaec368ac6a568632, l3x20
  0xb43e4ea3d1f4d4a6, p2l2x20 0x57206ab375290155.
* L1 runs (slot 02's harness, coder stream prefix 15,032,100 of 501,062,281 bytes, 1 core; enc / dec jobs):
  | container | bytes | enc job | coded bytes at 15,032,100 | Δ vs shipped | enc wall | dec job |
  |---|---:|---|---:|---:|---|---|
  | shipped | 3,744,629 | 18387763 | 2,836,826 | — | 57 min | 18387764 |
  | l3x20 (K capped to 20,208) | 3,252,482 | 18387765 | 2,838,574 | +1,748 | 51 min | 18387766 |
  | p2l2x20 | 3,483,102 | 18387767 | 2,837,594 | +768 | 52 min | 18387768 |
  All three load (no stop 206/207 or other), code, and the decoders consumed their streams to the same stop with exit 0
  (peak RSS 10.2 GB each). **The K-capped container loads and is used by the engine.** NOT verified: byte-exact round
  trip — the harness decode stops at the prefix without writing the decoded file (`cmp: .input_decomp.cmix.temp: No such
  file`, for the shipped control too), so the comparison was not made.
* Observation to follow up (unexplained, prefix-only): the payload deltas on this prefix are far below the proxy's
  pro-rata CE cost (p2l2x20: +768 B vs ≈ +9–15 KB pro rata by positions/stream share; l3x20: +1,748 B vs ≈ +22–36 KB).
  Either the CE gap is much smaller on early text than on the full package, or the coder absorbs more of the transformer's
  CE change than the 0.93 slope says. If the latter held on the full stream, smaller containers (l3x20: −492 KB of
  container) would win by hundreds of KB. A cheap check: strict C40 eval of these two models (the same text) next to
  these L1 deltas, then an L1 run to 10 % of the stream.

## 2026-11-21T10:40Z — slot 24 — measuring the real proxy slope (L1 dumps with six containers): jobs started
* Slot 04's loader test checked (runs/04-qgap/loader-test/*/enc.env): same rev 65df74e, same coder prefix
  (ref_prefix sha256 5a26950f… in all three), extracted container sha256 = the arm's container, compared quantity =
  coded stream bytes (stream.bin − 5-B header); deltas +1,748 B (l3x20) and +768 B (p2l2x20) confirmed. The shipped
  control equals slot 09's control 18364229 at all 301 common checkpoints. **But the deltas all arise in
  13.03–15.03 MB** (first differing checkpoint 13,027,820): the transformer is off in the 13.02 MB of metadata blocks,
  so the prefix holds only ~2.0 MB of transformer-coded text (text start pseudo-articles: dictionary + contributor
  names), not 3 % of the stream. The pro-rata comparison was therefore ~7× too generous; the real comparison needs the
  per-byte transformer cost, which these runs did not record.
* Build source: branch `exp/24-build` = exp/09-l1dump + cherry-pick of 65df74e (FX_WEIGHTS_FNV), commit 4249601;
  defines `-DL1_HARNESS=1 -DL1_DUMP=1 -DFX_WEIGHTS_FNV=<container's>`. Builds 18398052–057 (`builds/24-d-<arm>`),
  all OK: ship (shipped container, via the FNV switch), p2l2x20, l3x20, sgn2, l1x20, p2l26x.
* L1 dump runs (`harness/slurm/l1run.sbatch` of exp/24-build, 2 cores each, tag `runs/24-slope/<arm>/`):
  ship 18398058, l3x20 18398059, sgn2 18398060 to 30 % (150.3 MB); p2l2x20 18398061, l1x20 18398062, p2l26x 18398063
  to 10 % (49,605,930 = the reference 18364229's stop). Estimate ≈ 6 × 2-core jobs, ~150 core-h in total.
* Analysis: `harness/analysis/l1_slope.py` + `l1_slope_report.py` (exp/24-proxy-slope@96b3782).

## 2026-11-21T16:20Z — slot 24 — measured proxy slope s = 0.78 (not 0.93); best container p2l2x20 ≈ −126 KB (extrapolated)
* Jobs: builds 18398052–057; L1 dump runs 18398061 (p2l2x20), 18398062 (l1x20), 18398063 (p2l26x) complete to 10 %;
  18398058 (ship), 18398059 (l3x20), 18398060 (sgn2) past 10 %, running to 30 %. Analysis (login node, numpy, ~10 s):
  `l1_slope.py` + `l1_slope_report.py` + `l1_slope_rerank.py` (exp/24-proxy-slope@79851dc) →
  `$HP_WORK/runs/24-slope/analysis/s10.{json,report.txt,slopes.json,rerank.txt}`.
* **Control exact:** ship dump (loader switch, shipped FNV) byte-identical to slot 09's dump 18364229 over all 49,605,931
  records; 115/115 stream_rate windows EXACT. Δ PPMd = 0, Δ final on transformer-off bytes ≤ 0.1 B in every arm.
* **Slope s = Δcoder / Δtransformer (same bytes, articles 18.9–49.6 MB):** p2l2x20 0.755 [0.731, 0.778], l3x20 0.781,
  p2l26x 0.786, sgn2 0.727, l1x20 (CE better) 0.851; pooled uniform-grid arms **0.778 [0.758, 0.796]**, flat over 10-MB
  sub-ranges. Prose lines 0.75–0.81, structure lines 0.67–0.69, text start 0.55–0.78, redirects 0.75–0.87. Region ΔCE =
  0.94–0.96 × full-package strict ΔCE.
* Slot 04's prefix "far below the proxy" was a pro-rating error: the transformer is off in the 13.02 MB of metadata
  blocks, and every delta starts at checkpoint 13,027,820 (2.0 MB of text, s ≈ 0.65–0.78 there).
* **Re-ranked with s (own or pooled), dS vs shipped:** p2l2x20 −126 KB (band −149…−86; S ≈ 93,263,326), l2x20 −89,
  p2l26x −80, l2x40 −58, p2l15x +4, l3x20 +26, sgn2 +964 (proxy +1,644). λ optimum 5.2e-9 → 5.7e-9. **Nothing near
  the award line (−934 KB).**
* Mechanism: where fxcm is confident (39 % of bytes) the coder passes on only 0.1–0.26 of a transformer change, but those
  bytes hold < 3 % of it; where PPMd is the better expert and unsure, s ≈ 1.0–1.2. Full write-up:
  docs/notes/24-proxy-slope.md. Proposal: use s = 0.78 in the proxy (100 KB of container = 0.0042 bits/token).
* Records appended: scoreboard L1-24-*, attempts l1slope-p2l2x20 (+126) and l1slope-p2l26x (+80), both extrapolated
  (chart not regenerated; for the lead).

## 2026-11-21T15:56Z — slot 23 — D4-lattice QAT arm 18387720: dominated by l2x20 (+0.55..+0.71 MB); family retired
* Arm `lat-l2x20` (`exp/23-vector-weights@af09a68`, `runs/23/full/arms/lat-l2x20/`, 2 A100, 10.8 h; same as l2x20 except
  the D4 fake quantisation): no watcher alarm. Train loss stays 0.010–0.016 bits/token above l2x20 at every epoch (inside the
  pre-registered ±0.02-nat band, so no stop). C1 proxy at the end 3.712 vs 3.763 MB.
* Strict (full package, weights baked onto the lattice, 0 parity violations): **1.421462 bits/token** vs l2x20 1.413412
  (**+0.00805**). Codes: scalar-pooled order-0 3.857 MB, minus the D4 parity saving of 274 KB (0.237 bit/weight) =
  **3.583 MB** vs l2x20 3.455 MB (**+127 KB**). Worse on both axes, so dominated whatever the exchange rate.
* ΔS (dS = s·ΔCE·N/8 + 2·ΔC; ΔC an estimate, no NP2 export):
  | | s = 0.93 | s = 0.78 (slot 24) |
  |---|---:|---:|
  | vs l2x20 | **+711 KB** | **+637 KB** |
  | vs shipped (l2x20 vs shipped −11 / −88 KB, real containers) | **+699 KB** | **+550 KB** |
  Break-even would need ΔC ≈ −228 / −191 KB at this CE. Without the parity credit, +1.26 / +1.19 MB vs l2x20.
* Why (from the codes): the scalar size term reaches its rate by emptying the odd levels (an effective step 2s; slot 04).
  The D4 parity fix keeps putting single coordinates on odd levels, so the size term's cheap coarse grid is not available
  on the lattice. The D4 codes come out 0.35 bit/weight more expensive (scalar-pooled) than l2x20's while the
  straight-through gradients are noisier (CE +0.008). The PTQ gain (equal-MSE, uniform-step regime) does not transfer to a
  rate-penalised QAT. This is the same pattern as sgn: a PTQ-level gain that vanishes under QAT.
* attempts.tsv: `23-lat-d4-qat` −550 KB (s 0.78 vs shipped, container estimated → "extrapolated"). Family closed: E8 out
  at PTQ (clamp), D4 negative at QAT. Slot 23 used ≈ 0.5 CPU core-hours and 0.15 + ~21.6 GPU-h.

## 2026-11-21T17:15Z — slot 24 — L3 verification of p2l2x20 submitted (ship-ready comp9 3,781,037 B)
* Release builds with exp/04-loader@65df74e, `ltbuild.sbatch` with DEFS empty (no L1 flags, only `-DFX_WEIGHTS_FNV`),
  i.e. the upstream recipe (clang/lld 18, shipped PGO profile, two-pass function order, GNU objcopy, cmstub packer):
  * control 18402906 (`builds/24-rel-ship`, shipped container): comp9 **sha256 976bf2d3… = the published comp9**,
    4,042,564 B; so the patch and the toolchain are neutral.
  * **18402907 (`builds/24-rel-p2l2x20`): comp9 3,781,037 B (−261,527 B vs 4,042,564 = exactly the container delta)**,
    sha256 cdafa56c…; blocks: packed image 211,438 B (same size as shipped), hints 45,782 and order 40,703 identical,
    container block sha256 97ed942a… = p2l2x20.
* Decompressor check before submission: the unpacked image differs from the published one in exactly 8 bytes (file
  offset 0x3b253, the FNV immediate 0x57206ab375290155, in `.text`, not in `.encoder_only`, so it lies in the
  decompressor prefix that goes into archive9); the shipped FNV no longer occurs in the image. archive9 =
  [.decomp_bin][container file extracted from comp9's 4th block][payload][ArchivKopf] (runner.cpp ~1177), and slot 04's
  loader run showed the extracted container is the embedded one (sha 97ed942a…). The archive's container block will be
  checked again when the compress finishes.
* Jobs (`harness/slurm/fullrun.sbatch`, the baseline's harness, berzelius-cpu EPYC 9534, 1 pinned core, 4 cores alloc):
  **compress 18403024** (node228) → `runs/24-p2l2x20-compress/`; **decompress 18403025** (afterok) →
  `runs/24-p2l2x20-decompress/`, roundtrip vs enwik9 sha256. Expected ~60 h each, so the result lands ≈ 2026-11-26 (the
  decompress starts only after the compress). Time judged against the baseline's 59.93 h / 61.70 h. Expected S ≈
  3,781,037 + archive ≈ 93.26 MB if the slope holds.

## 2026-11-21T16:25Z — slot 25 — claimed: compute without bytes (looped depth, function-preserving); proxy + GPU arm written
* Family: spend run time, not bytes: extra passes of existing sub-layers (shared weights) inserted into the trained
  transformer. Branch `exp/25-looped-depth` (worktree `$HP_WORK/wt/25`), code `harness/slot25/`.
* **Function-preserving insertion exists for this architecture** (slot 05 thought depth growth was not): an extra op's
  output is multiplied by a gate g = 0 and added to the *partial sum of its AttnRes block*, so partial + 0 = partial and
  nothing reads the op; the network is bit-identical at insertion. Each op ships 193 numbers (a depth query + g).
  `loop25.py check` on the real model (CPU, mixer replaced by a CPU stand-in, everything else upstream code): bit-identical
  to upstream `arch.py` at g = 0, gradients reach the shared weights, AdamW holds the new params, a checkpointed variant
  of the extra passes gives identical gradients. Rehearsals 18403255, 18403315 (4 cores, < 10 min each).
* CPU proxy running (`harness/slot25/proxy/loop_proxy.py`: byte transformer d 128, 8 layers, AttnRes replace block 2,
  ReLU², 16 MB of enwik9, in-sample score): base 18403154; fine-tune arms 18403158–170 (ctl, L01/L23/L45/L67 = second
  pass of one block, MLP4, MIX4, U23 = unique copy, gate-1 and gscale-1 controls, L2345, two data-seed repeats); from
  scratch 18403155–157 (S8, S10, S8L23). Budget ≈ 150 core-h.

## 2026-11-21T19:40Z — slot 25 — proxy round 1: looped passes are at noise level; a unique copy is worth ~10x more
* Jobs 18403154–170 (CPU, ~117 core-h), `exp/25-looped-depth@d0eb8d1`, results `$HP_WORK/runs/25-loop/proxy/`,
  table `harness/slot25/proxy/analyse.py`. In-sample bits/byte after 2 more epochs from the 8-layer base (ctl 1.4539;
  data-seed repeat 1.4531, so noise ≈ 0.0008):
  | arm (+compute) | Δ vs ctl |
  |---|---:|
  | second pass of block 0-1 / 2-3 / 4-5 / 6-7 (+25 %) | −0.0004 / −0.0004 (repeat −0.0000) / −0.0003 / **−0.0016** |
  | MLP-only passes of layers 2-5 (+28 %) / mixer-only (+21 %) | −0.0008 / −0.0003 |
  | blocks 2-3 and 4-5 (+49 %) | −0.0006 |
  | gate starts at 1 (plain repeat, not preserving; insert damage 1.49→2.35) / gscale 1 | +0.0000 / −0.0001 |
  | **unique copy of block 2-3 (+25 % compute, +24 % params)** | **−0.0041** |
* From scratch (6 epochs): S8 1.4305, **S8 + looped block 2-3 1.4364 (+0.0059, worse)**, S10 unique 1.4025 (−0.028).
  Retrofit loop/unique ratio 0.09; from scratch the loop does not help at all here (slot 10's r = 1.19 used plain
  residuals and a 4-block cycle; with AttnRes reads it does not reproduce).
* Reading: at +25 % compute the extra passes buy 0.00–0.11 % of CE, the function-preserving init is not the bottleneck
  (the plain repeat recovers to the same point), and the top block is the only candidate above noise (repeat queued).
  Round 2 queued: 6-epoch fine-tunes ctl6 / L67e6 / U23e6 (18406100–102) and L67 data-seed repeat (18406103).

## 2026-11-22T00:30Z — slot 25 — round 2 and verdict: loops are worth 25–50 KB per CPU-hour, top block only
* Jobs 18406100–103 (`exp/25-looped-depth@d0eb8d1`). Top-block loop L67 repeats on data seed 1: −0.0016 (vs ctl_s1),
  same as seed 0. **6 epochs: ctl 1.3824, L67 1.3796 (−0.0028, −0.20 %; held-out −0.0022), unique copy U23 1.3695
  (−0.0128)**: loop/unique 0.22 at equal compute; the gap grows with training.
* Transfer: two KDA passes (layers 12–13, 2.7 h) ≈ −0.0014…−0.0028 bits/token ⇒ 0.0005–0.0010 bits/token per CPU-hour
  = 25–50 KB/h, below link-context rows (72 KB/h) and the chart's 85 KB/h. Only free hours make it pay: 5.3 h of
  headroom → ≈ −65…−135 KB (bf16; QAT retention unknown), and a second loop lower in the stack adds ~0 (proxy).
  attempts.tsv `25-loop-top2` −130 KB under the 85 KB/h charge.
* GPU screen written and CPU-rehearsed (18406104), not submitted: `harness/slot25/gpu/envs/full-t2e4.env`, 4 epochs
  matched to the recovery run, ≈ 3.5 GPU-h, 4 × A100-40GB with checkpointed extra passes; kill ΔCE(e4) > −0.0005.
  Note `docs/notes/25-looped-depth.md`.

## 2026-11-22T01:50Z — slot 25 — GPU screen full25-t2 (job 18406953): ΔCE(e4) = −0.00004, kill line crossed → family closed
* Arm t2 = second pass of KDA block 12–13 (2.7 h of engine time, 10.2 % of the transformer's 26.5 h, 5.5 % of 49.2 h;
  ≈ 3.3 h on our nodes), function-preserving gates, recovery plan, stopped after the e4 evaluation as pre-registered.
  `exp/25-looped-depth@2aa6d01`, `$HP_WORK/runs/25-loop/full/t2/` (gate25-final.json, train/result.json).
* **Full package, bf16 in-sample, all 487,298,491 positions: e4 1.4062615 vs recovery 1.4063027 → ΔCE −0.000041**
  (kill line: > −0.0005 ⇒ close). All early gates passed: G0 step-16 Δ +4e-6 nats (function preservation holds on GPU),
  G1/G2 Δ ≈ 0. Paired train loss within ±0.0005 nats of the control for all 4 epochs.
* Why: the optimizer barely switches the loops on. Effective gates after 2,179 steps: 0.08 / 0.05 / 0.13 / 0.01
  (proxy: 0.2–0.9 after 2 epochs); the gate gradient has no consistent sign. The model does not want the extra compute.
* Training cost ×1.21 per step (0.97 vs 0.80 s/step, extra passes checkpointed); job ≈ 52 min × 4 A100 ≈ 3.5 GPU-h.
* Verdict: compute-without-bytes via looped depth is closed (proxy 25–50 KB/h upper estimate; real screen ≈ 0). Not
  run: a forced plain repeat (gate 1 at start); the proxy showed it ends where the preserving init does. No fork requested.

## 2026-11-22 — slot 27 (fresh explorer) — spelled embeddings: killed by exact byte count; switched to distillation
* Claimed `board/slots/27-spelled-embeddings.md` (embedding/head table derived from token spelling). Killed before any
  job: the embedding-type tables total 76,255 B of the container (slot 03's per-tensor table; alphabet = 208 bytes),
  ceiling < 0.15 MB of S. Switched to item 2 of my list, a teacher signal (KD from larger / full-precision teacher;
  untried per notes 10, 11). CPU proxy jobs 18407417 (teacher fine-tune + logits), 18407418/19/20 (CE controls).
  Code: `exp/27-distill@19be7f1` `harness/slot27/`. Evidence: `$HP_WORK/runs/27-distill/`.

## 2026-11-22 — slot 27 (fresh explorer) — reversible stream transforms (case rules, table transposition): dead by exact class costs
* Distillation collided with slot 26 (lower slot wins); slot 27 switched to item 3 of its list.
* Data: `runs/09-dump10/09-dump/l1_dump.bin` (exact final coder cost per stream byte), articles region from stream byte
  18,930,000 (slot 22's gate): 30,675,931 bytes, 5,043.7 KB coded. Login-node numpy, < 2 min CPU.
* Case marks (0x40) 2.62 % of bits at 0.470 bits each; after ". " 6.7 KB (0.13 %, 0.489 bits), after newline 6.0 KB
  (0.12 %, 0.732 bits), elsewhere (proper nouns etc.) 2.37 %. Uppercase-run mark 0x07 0.50 %. A capital-after-period /
  line-start rule can remove at most 12.7 KB here (0.25 %, ≈ 0.2 MB whole file as a loose bound; the real gain is the
  part of 0.49 bits that is not genuine exceptions): dead.
* Other classes (same region): digits 3.64 % of bits at 1.438 bits/digit; space 3.31 % (sepfold, slot 22); '[' 1.75 %;
  "'" 1.04 %; newline 0.93 %.
* Wiki tables (stream 'PQ'…'QR' = '{|'…'|}' after the leader's remap): 1,281 tables, 1.83 M bytes, 186.6 KB = 3.70 % of
  bits at 0.815 bpc. Causal copy-from-the-cell-above predictor (same column, previous table row; 40.1 % of table bytes
  have one, 58.1 % hit rate) mixed with the leader's probability, online weights per bucket: **+0.07 KB (0.000 %)**.
  Where the cell above agrees with the one before it the leader already pays 0.085 bpc. Column information is already
  used; table transposition has nothing to work with: dead (weak caveat: crude cell parse).
  Code `exp/27-distill:harness/slot27/colscreen.py`.
* Slot 27 plateau count 3 (spelled embeddings, case rules, tables); list exhausted.

## 2026-11-22 — slot 27 — distillation proxy: what ran before the hand-over (for slot 26; plain facts, family not continued)
* Code `exp/27-distill@19be7f1` `harness/slot27/kd_proxy.py` (slot 25's AttnRes byte proxy; fixed 256-byte windows
  shuffled per epoch so teacher log-probs can be precomputed). Student d64 L4 h2 m256, 246,336 params (65,536 of them
  the position table), 8 MB of enwik9 from offset 300,000,000 (32 bytes/param), lr 2e-3 cosine, batch 32, 4 cores.
* **Plain-CE controls only** (bits/byte; in-sample = first 2 MB scored on second halves of 256-windows, as slot 25):
  * A0, seed 0, 16 ep (job 18407418, 57 min): in-sample 1.9805, held-out 2.2010, all training windows 2.0822; curve
    e2 2.6064, e4 2.3067, e8 2.0998, e12 2.0090, e14 1.9861.
  * A0s1, seed 1 (init and data order), 16 ep (18407419): 1.9747 / 2.1964 / 2.0776. **Seed spread 0.0058 bits/byte
    (0.29 %)** at 16 ep in this regime: slot 26's "-0.5 % CE" kill line is about 1.7x this spread.
  * A0e4, 4 ep (18407420): 2.3833 / 2.5620 / 2.4821.
  * The A0 checkpoint is kept: `$HP_WORK/runs/27-distill/A0.pt`.
* **No distillation number.** The teacher job 18407417 failed after 4 min: `sbatch --export=...,CMDS="..."` splits on the
  commas inside `--rewarm 0.1,0.02,0.025`. Its KD dependants 18407440-443 were cancelled by Slurm (afterok); I
  cancelled the pending QAT arms 18407436-439, which had the same comma bug, before they started. Fix for anyone
  reusing the sbatch: pass the arguments through a file, not `--export`.
* CPU used ≈ 9 core-h.

## 2026-11-22T05:30Z — slot 24 — 30 % runs: the slope holds (l3x20 0.768, sgn2 0.703); p2l2x20 −132 KB
* Jobs 18398058 / 059 / 060 completed to 149,819,930 B (19.8 / 16.1 / 19.6 h); control 299/299 windows EXACT.
  Analysis job 18408277 → `runs/24-slope/analysis/s30.{report.txt,slopes.json}`; adjusted ranking `s30adj.rerank.txt`.
* l3x20 s = 0.768 [0.760, 0.775] over 18.9–150 MB (13 sub-ranges 0.746–0.787, no trend; the 10 % value was 0.781);
  sgn2 0.703 [0.695, 0.710] (drifts 0.74 → 0.70 by 60 MB, then flat). Region ΔCE/token is 1.05–1.06 × the package's
  ΔCE in 49.6–150 MB, and s does not move with it.
* Pooled uniform-arm slope adjusted 0.778 → **0.765**; re-rank: p2l2x20 −132 KB (S ≈ 93,256,600), l2x20 −95,
  p2l26x −93, l2x40 −67, l3x20 +9, sgn2 +883; λ optimum 5.75e-9. Nothing near the award line. attempts.tsv not
  changed (l1slope-p2l2x20 = +126 stays within 6 KB). Note updated: docs/notes/24-proxy-slope.md §8.
* CPU used by slot 24: builds 8 × ~0.15 h × 4–8 cores ≈ 6 core-h; L1 runs 2 cores × (7.3 + 5.1 + 7.9 + 19.8 + 16.1 + 19.6)
  h ≈ 152 core-h; analysis < 1 core-h. Running: L3 compress 18403024 + decompress 18403025 (4 cores × ~120 h ≈ 480
  core-h, requested by the lead).

## 2026-11-22T13:00Z — slot 26 (fresh) — distillation from an unshipped teacher: dead in the CPU proxy; GPU arm written, not requested
* Claim `board/slots/26-distill.md`. Code `exp/26-distill` (`harness/slot26/kd_proxy.py`; GPU arm `harness/gpu/qgap/rx7r_kd.py`,
  `qarm.sh` TRAINER/KD_*/RUNROOT, `envs/full-kd05.env`, `bind26.sh`). Evidence `$HP_WORK/runs/26-distill/<tag>_<i>.json`.
  Write-up `docs/notes/26-distill.md`.
* Proxy: byte transformer; 12 MB of enwik9 from offset 3e8 in fixed 257-byte windows; scored in-sample on every window;
  cached top-32 teacher log-probs. Student S: d80 L4, 368,640 params, 24 epochs (S0 1.84945, S1 1.83877; jobs 18407452/3).
  Teachers:
  * S0 itself;
  * the ensemble S0+S1, 1.78797 (cache 18407466);
  * TB: d160 L6, 1.97 M params, 1.50622 (job 18407465).
  Arms continue from S0 for 6 epochs. Δ vs the mean of two hard-label seeds:
  * FP (hard 1.83563 / 1.83557): KD-self +0.0034, KD-ens +0.0086, KD-ens α .2 +0.0018, KD-TB +0.0004.
  * int5 QAT, gap 6 % (hard 1.94845 / 1.94930): KD-self +0.0141, KD-ens +0.0091.
  * int4, gap 15 % (hard 2.12513 / 2.13241): KD-self +0.0245, KD-ens +0.0095, KD-TB +0.0135.
  * int3, gap 35 % (hard 2.49726 / 2.50006): KD-self −0.0062 / +0.0084, KD-ens −0.0045 / −0.0118 (2 seeds each), KD-TB +0.0139.
  * Jobs 18407716-21, 18409029-32.
* Verdict: no realistic arm reaches the pre-registered kill line (≤ −0.5 % CE, 2 seeds). Soft targets cost a
  capacity-limited student in-sample CE, even from a teacher 18 % better. Only the extreme int3 regime shows a
  gain, and there not with the larger teacher. **Family closed; no GPU requested.** Plateau rule: 3 rounds without
  improvement.
* By-product (my family 6, heterogeneous ensembles at fixed bytes): a single 2× model (d116, 734,976 params, job 18409883)
  reaches 1.66061 in-sample, against the 2-model ensemble's 1.78797 (Δ −0.127). Splitting bytes into mixed models loses
  about twice what mixing gains. Weak kill (homogeneous proxy).
* GPU arm `full-kd05.env` (p2l2x20 recipe + KD from parent2, α 0.5, ≈ 22 GPU-h) passed the CPU rehearsal 18407462:
  * eval bit-identical to upstream;
  * training value equal to the CE;
  * gradient equal to an independent autograd of the mixed loss;
  * strict teacher load.
  Kept for anyone with a reason the proxy misleads.
* sbatch `--export` comma bug (same as slot 27's) hit my first arm submission. Cancelled before start and resubmitted
  with `/` separators (18407467-71/73 → 18407716-21).
* CPU used ≈ 160 core-h.

## 2026-11-22T23:20Z — slot 28 — size frontier: today's size is at the S-optimum within the data; resizing gives ≤ ~100 KB unless r < 1; width sweep ready
* Question (owner): S(N) = 2·container(N) + s·CE(N)·N_tok/8 + programs, in-sample; where is the optimum, how far is
  today's entry from it? Note `docs/notes/28-size-frontier.md`; code `exp/28-size-frontier@85f35cd`
  (`harness/slot28/frontier.py`, outputs `results/28/`).
* **Prices (exact):** one MLP unit (all 16 layers) +2,490 B/copy to add, −2,144…−2,368 to remove, so a parameter
  must earn 7.7–8.5 bits of transformer-alone code (s 0.765). Memorisation earns ≤ ~2 bits/param (C40 pilots
  1.5–2.2), so it never pays. Award at fixed bytes: ΔCE −0.02004 (−0.01720 beyond p2l2x20); −0.0047 bits/token =
  109.5 KB of container.
* **Slope evidence:** the only full-package one is slot 08's tie (4.76 vs 9.29 M unique params, +0.083 at e28,
  growing): β = −dCE/dlnN = 0.124 (0.168 with slot 10's 1.19 sharing credit). Break-even β* = 0.146 (remove) / 0.162
  (add). beehive vs 1.0 (bundle) 0.100–0.125. **Today's size sits at break-even.**
* **S(N), log-linear (an upper bound on gain for a given slope), r = 1:** β 0.124 → optimum d_mlp ≈ 792 (7.9 M), −84 KB
  beyond p2l2x20 (−216 KB vs shipped). β ≥ 0.15 → optimum 1024–1048, no gain. The award needs β ≤ 0.080 (shrinking) or
  ≥ 0.285 (growing; also blocked by 5.3 h headroom → d ≤ ~1440 and the engine cap 1248).
* **Monte Carlo** (4,000 draws: tie β with credit, convergence and transfer σ 0.35; α, r 0.8–1.2, s, unit costs):
  optimum d p50 1024 [p5 480, p95 1440]; gain p50 −42 KB; P(award) ≈ 9 % (2.7 % shrink, 6.1 % grow).
* **Decisive assumption:** QAT keeps capacity changes (r ≈ 1). Slot 04: training-state gains are kept only ~20 %. If
  capacity losses were kept at 0.6, shrinking to d ≈ 280 would reach −1.14 MB. Hence the QAT retention pair below
  for any award-capable prune arm.
* **Width sweep, written + rehearsed + bound (lead submits):** arms p512, p768 (Fisher prune, shared saliency, nested)
  and w1536 (widen; -C fat), each = recovery cfg + init/d_mlp/stop_at 16; watch/ref = recovery; gate28 early gates
  with --stop. CPU rehearsal **18422941 PASS** (resize + strict load at 512/768/1280/1536, cfg diff, gate replays,
  watcher reads recovery's top-level log). ≈ 28 GPU-h for the three. Pre-registered e16 lines (bf16 ΔCE vs 1.3863909):
  p512 kill > +0.0496, award-capable ≤ +0.0324; p768 kill > +0.0248, award ≤ +0.0076; w1536 kill > −0.0242, award
  ≤ −0.0305 (C40 maturity ×2.75 credited to growth). Award-capable → STOP_AT=32 + 5-ep QAT retention pair.
  Commands in the note, section 3.

## 2026-11-22T23:35Z lead: watcher alarm on slot 28 p768 triaged (expected, no action)
* Alarm: `p768 HARD step=64 early_gate_loss_g64 job=18422961 obs=1.112 ref=0.967 thr=ref+0.10` (alarm-only mode, nothing killed).
* Triage: p768 starts from a pruned copy (0.75x MLP) of the full model, so its loss starts above the full-size reference
  and recovers. Trend 1.093 (step 64), 1.077 (128), 1.037 (256), 1.019 (304) against ref ~0.97; the step-256 gate
  (+0.065) passed. Decision: continue. Lesson for protocol §7: prune / grow arms need a gate offset equal to their
  measured step-0 damage, or the step-64 gate fires by construction. w1536 at epoch 7 is 0.007 below its reference, clean.

## 2026-11-23T00:05Z lead (for slot 21, which did not report) — per-page fxcm gating, real L1 run: hours ~17 % cheaper than fxlite, still no buyer
* Run 18386587 (`exp/21-doc-gating@5618358`, build 21-gate, `-DL1_HARNESS=1 -DL1_FXCM_LITE=1 -DL1_FXCM_GATE=1`, node223, same
  job, 9.8 % of the stream, stop 49,104,860), results `$HP_WORK/runs/21-gate10/{ctl,keep214,keep467}/result.env`:
  | arm | fxcm kept on | bytes | dB vs ctl | predicted (no lost learning) | coder CPU | proj dS | proj dh | KB per freed h |
  |---|---|---:|---:|---:|---:|---:|---:|---:|
  | ctl | all | 8,205,414 | 0 | | 23,754 s | | | |
  | keep467 | 46.7 % of article bytes | 8,237,443 | +32,029 | +21,621 | −9.4 % | +440 KB | −4.6 h | 95 |
  | keep214 | 21.4 % | 8,254,557 | +49,143 | +39,324 | −19.8 % | +674 KB | −9.75 h | **69** |
  Projection: bytes ×13.7 (06-fxlite's +75,790 B → 1.04 MB), hours = CPU fraction × 49.2 h (keep214 agrees with
  0.786 × 06-fxlite's 12.4 h). Uniform fxlite costs 82–85 KB/h.
* Lost learning is real: the measured loss exceeds the no-lost-learning prediction by 25 % (keep214) and 48 % (keep467).
* Reading: per-page gating makes freed hours about 17 % cheaper (69 vs 83 KB/h) only at aggressive gating; at mild
  gating it is worse than uniform. Standalone it is −674 / −440 KB (freed time not credited). It becomes worth
  ~+130 KB only if something buys ~10 h at ≥ 83 KB/h. Candidate buyer: a wider transformer, if slot 28's w1536 arm
  gains (it needs more inference time). Slot 21 retired; family recorded in the explorer prompt.

## 2026-11-23T10:30Z slot 29 (fresh explorer) — claimed "reduced-precision CM online learners"; killed by its own pre-registered line on existing measurements
* Kill line (slot file): float learner kernels < 15 % of run time (< ~7 h) => ceiling < 0.3 MB => dead.
* Facts (slot 02 profile, job 18344740; code read of `upstream/cmix-neif-2.0/src`): fxcm's own mixers are already int16
  AVX2 (`models/fxcmv1.cpp` Mixer1, `_mm256_madd_epi16`), so its 2.7 h are not float; BITLSTM (0.9 h) has frozen bf16
  weights and no backward pass; the float online learners left are the layer-0 mixer bank (2.2 h, `mixer/mixer.cpp`)
  and final mixer + SSE (0.25 h); with the fast-weight head (3.0 h, memory-bound gather) the total is 6.35 h = 12.9 %.
  Halving that is ≤ 3 h, i.e. ≤ 0.25 MB even at 83 KB/h, and freed hours are not credited. **Dead, no compute spent.**
* Also dead from my list, by the judging rules (docs/community.md B.1): SMT siblings of the one core — the judge times
  wall clock in a `--cpus 1` container (a CFS quota, not a pin), so a second hardware thread draws the same quota and
  cannot add throughput; and the decoder's transformer->CM chain per token is serial anyway.
* Switching to: conditional (predicted or bound-pruned) MLP up-projection — the up projection is dense (6.9 h, slot 05
  note) while only 13.6 % of its 1,024 ReLU² units are non-zero after int8 quantisation.

## 2026-11-23T00:10Z lead — slot 28 p768 stopped by its pre-registered G4 gate (INTERVENTION, automatic)
* Trigger: `gate28_G4` (actor gate28, slot 28's sidecar, `exp/28-size-frontier:harness/slot28/gpu/gate28.py`): in-run eval
  at epoch 4, ΔCE vs matched control = 1.444937 − 1.406303 = **+0.0386 bits/token** > G4 = 1.5 × break-even (0.0248)
  = 0.0372. Trajectory e0 +0.3130 → e4 +0.0386. Earlier gates G0/G1/G2 passed. Evidence:
  `$HP_WORK/runs/28-size/full/arms/p768/watch/gate28.json`, `events.jsonl`, `train/STOP`.
* Action: graceful stop (train/STOP written by the gate), job 18422961. Lead check: the fail is marginal (+0.0014 over
  the line) but the award-capable line is +0.0076, five times below; no route there by e16. Decision stands.
  Saves ≈ 12 epochs × 4 A100 (~8 GPU-h).
* Reading (preliminary, slot 28 owns the verdict): shrinking the MLP to 0.75× loses more bits than its saved bytes
  pay back, consistent with the S(N) fit (today's size ≈ optimal).

## 2026-11-23T00:50Z slot 29 — conditional MLP up projection: bits are cheap, hours are not there (family closed)
* Timestamp correction: my entry above stamped "2026-11-23T10:30Z" was written at about 2026-11-22T23:35Z.
* Fixture: 200 documents over the full package (seed 29, cap 8,192; 1,049,554 rows, 980,293 scored), job 18423234;
  baseline 1.462333 bits/token (transformer alone, deployed numerics). Dump of MLP-up in/out codes for every 40th row,
  all 16 layers (26,046 rows/layer) + arenas; offline decode reproduces every relu² code exactly.
  Evidence `$HP_WORK/runs/29/dump_18423234/`, code `exp/29-cond-up@501e5e0` (`harness/explore29/`, `-DHP29`).
* Density of non-zero relu² codes: 5.3-18.0 % per layer (mean ~12 %); no dead units (every unit active in > 0.1 % of rows).
* (a) Exact bit-identical bounds (chunked Cauchy-Schwarz/L1): still need **96.9 %** of the dense MACs. Dead.
* (b) Whitened low-rank predictor (r 8-32): keeps 40 % of units yet recovers only 71-86 % of the active ones. Dead.
* (c) Partial dot over the top-m |activation| dims + per-unit z threshold, engine replay (job 18423256,
  `runs/29/pol_18423256/bits.txt`): m=96, z ≥ −2.0: kept 27.8 %, 0.62 % of active units lost, **+0.00011 bits/token
  (≈ −5 KB)** at MAC fraction 0.778 (≤ 1.5 h of the 6.9 h up projection); m=64, z ≥ −2.0: +0.00047 (−22 KB), ≤ 1.8 h;
  top-20 % policies cost −147..−821 KB. Full table in docs/notes/29-cm-lowprec.md.
* Reading: the MAC count is the ceiling (≤ 1.5-1.8 h) and the gathered kernels lose the dense G8 kernel's activation
  reuse (20-21 MAC/cycle), so the realisable saving is ~0 (cost model, not timed — weak). Time-only and uncredited;
  family closed under the plateau rule. Slot 29 retired. CPU used ≈ 12 core-hours (jobs 18423232 OOM at 4 cores,
  18423234, 18423256).

## 2026-11-23T01:00Z lead (slot 28 verdicts, applying its pre-registered e16 rules) — w1536 KILL, p768 KILL (e4 gate)
* Rules: `exp/28-size-frontier:docs/notes/28-size-frontier.md` ("Pre-registered e16 rules"), gates
  `harness/slot28/gpu/gate28.py`. Evals are bf16 C40-matched in-run evaluations vs the matched control (same plan).
* **w1536** (12.43 M params, function-preserving widen, job 18422963): ΔCE e4 −0.0054, **e16 −0.0205 bits/token**;
  kill line −0.0242 (break-even −0.0667 with a ×2.75 maturity credit), award-capable −0.0305 → **KILL**. The gain is
  real and still widening, but it is below the tie's prediction (−0.036) and pays for under a third of the extra
  bytes: at e16, (−0.0205 + 0.0667) × 46.6 MB ≈ **+2.15 MB worse in S**, before charging the extra run time
  (+46 s per unit, ~+6.5 h for +512 units, beyond the 5.3 h headroom). Evidence `$HP_WORK/runs/28-size/full/arms/w1536/watch/gate28.json`.
* **p768** (7.71 M, stopped at the e4 gate, see 00:10Z): e4 ΔCE +0.0386 vs break-even +0.0248 → ≈ +643 KB worse at e4
  (prune gaps grow after the transient on C40, so no credit for later recovery).
* Reading: both directions lose; today's width (1024) is at or near the S-optimum, as slot 28's fit said (median −42 KB).
  Growth: measured β (≈ 0.10 equivalent at e16) is below the tie, so the growth route to an award (needs β ≥ 0.285) is
  closed. p512 (18422962, starts ~03:40Z) stays as pre-registered: it pins the shrink side of the curve. The one open
  question is slot 28's r (QAT retention of a capacity cut); it is only worth testing if p512 lands near its line.

## 2026-11-23T03:10Z lead (slot 28 final, pre-registered rules applied) — size frontier: today's width is the S-optimum; resizing cannot reach the award
* **p512** (6.14 M params, Fisher-pruned, job 18422962): e0 +0.683, **e4 +0.0820 bits/token** vs matched control; G4
  line 0.0744 (1.5 × break-even +0.0496) → stopped (`train/STOP`, gate28) → **KILL**; ≈ +1.51 MB worse in S at e4.
  Evidence `$HP_WORK/runs/28-size/full/arms/p512/watch/gate28.json`.
* All three arms, as the implied slope β = |ΔCE| / |ln(N/9.29 M)| against the break-even slope (0.146 to shrink, 0.162 to grow):
  | arm | params | ΔCE (epoch) | β implied | verdict | ≈ ΔS |
  |---|---:|---:|---:|---|---:|
  | p512 | 6.14 M | +0.0820 (e4) | 0.198 | KILL (G4) | +1.51 MB |
  | p768 | 7.71 M | +0.0386 (e4) | 0.207 | KILL (G4) | +0.64 MB |
  | w1536 | 12.43 M | −0.0205 (e16) | 0.070 | KILL (e16) | +2.15 MB, plus over the run-time limit |
  Removing parameters costs more than their bytes (β 0.20 > 0.146); adding them earns less (0.07 < 0.162). The S curve
  has its minimum at today's width (d_mlp 1024), on both sides, and is steep: no resize within ±50 % gains anything.
  The prune numbers are at e4 (slot 28's C40 pilots: prune gaps grow after the transient, so no later credit).
* Not run (pre-registered as conditional on an award-capable arm): e32 continuation and the QAT-retention pair (r).
  r < 1 could only help shrinking if p512 / p768 were within ~35 % of break-even; they were 65 % and 56 % over it.
* **Answer to "how far are we from the theoretical minimum?"** The data is in-sample, so the transformer's loss has no
  useful floor of its own (enough parameters memorise it, at ~2 bits/param, far below the 8 bits/param a weight costs
  in S twice). The relevant minimum is the minimum of S over model size. We measured it: today's size is that minimum,
  and moving along the size axis cannot reach the award. What is left is lowering bits/token at **fixed** size and bytes
  (better training, quantisation, architecture at equal parameter count) and lowering bytes per parameter.
* GPU used by the sweep: p768 1.0 h, p512 0.9 h, w1536 2.5 h × 4 A100 ≈ 17.6 GPU-h (vs ~37 budgeted; gates saved ~19).

## 2026-11-23T03:10Z — slot 28 — sweep analysed: the verdicts stand, but the e4 prune numbers overstate the loss and the w1536 slope is immature; one cheap open test; watcher sidecar bug fixed
* **Verdicts unchanged** (pre-registered rules): p768 and p512 KILL at G4 (e4 +0.0386 / +0.0820 vs lines 0.0372 / 0.0744),
  w1536 KILL at e16 (−0.0205 vs −0.0242). No arm is award-capable, so the QAT retention pair is **not** prepared.
* **Correction to the magnitudes in the 03:10Z lead entry.** The paired train-loss gap of both prune arms was still
  falling when they stopped at e5. p768 by epoch: 0.0587 / 0.0477 / 0.0411 / 0.0384 / 0.0365 bits; p512: 0.137 / 0.104 /
  0.089 / 0.082 / 0.078. Fits over steps 600–2723 (`exp/28-size-frontier@862a8c6`, `harness/slot28/fit_gap.py`,
  `results/28/fit_gap.txt`), projected to e16:
  * p768: +0.027 (no floor), +0.032 (power + floor), +0.036 (exp floor). β 0.14–0.19, ΔS +0.08…+0.50 MB beyond p2l2x20.
  * p512: +0.055 / +0.068 / +0.075. β 0.13–0.18, ΔS +0.27…+1.20 MB.

  So the shrink-side slope is ≈ 0.16–0.17, about break-even (0.146), not 0.20. The S minimum is shallow, not steep.
* **w1536's β 0.070 is an e16 value of a gap that was still opening fast** (e4 −0.0054 → e16 −0.0205; train gap
  −0.006 at e5 → −0.021 at e16). On C40, widen gaps grew ×2.7 from e16 to e60. At that rate β ≈ 0.19 at e60, at or
  just above the growth break-even of 0.162 without time charges. "Adding parameters earns less" is therefore not
  established. Growth is still excluded by the +6.5 h run time (> 5.3 h headroom) and the engine cap, and it is short
  of the award even at ×2.7 (−0.056 vs −0.084 needed).
* **Fit through the three arms** (CE quadratic in lnN, d limited to 512–1536, s 0.765), optimum beyond p2l2x20:
  | arms at | r = 1 | r = 0.8 |
  |---|---|---|
  | e16 projections | d 912, −60 KB | d 800, −203 KB |
  | e60 with floors | d 1024, 0 | d 928, −6 KB |
  | e60 with no floor | d 512, −530 KB | d 512, **−886 KB (≈ award: −1.02 MB vs shipped)** |
* **The only remaining route to the award:** the prune gap keeps decaying with no floor to e60, AND QAT keeps ≤ 80 %
  of the capacity loss. Both C40 (prune gap ×1.54 from e16 to e60) and the tie (gap grew) argue against the first.
  My estimate is ≈ 15 % × 25 % ≈ 4 %.
* **Optional discriminating test (lead's call, ≈ 6 GPU-h):** resume p512 to e16 (same slot, the arm resumes from its e5
  state). Pre-registered:
  * ΔCE(e16) > +0.0615 (midway between the no-floor +0.0553 and floored +0.0679): floor confirmed, size axis closed
    for good;
  * ≤ +0.0615: continue to e32 and I write the QAT retention pair.

  `cd $HP_REPO && sbatch -A $HP_ACCOUNT --gpus=4 -C thin -t 02:30:00 -J hp-gpu-28-p512c --export=ALL,SLOT=s28-p512 harness/slurm/gpu_slot.sbatch`
* **Watcher bug (affects every arm):** `watch.py sidecar` exits on its first pass when the arm's log.jsonl does not
  exist yet (log_mtime 0) or is old (a resumed arm). That is "log idle for 30 min" at t = 0. All three slot-28
  sidecars exited at once (`jobs/*/logs/watch-1.log`). Only the login-node sweep (generic thresholds) and gate28
  watched the arms. The same happens to qarm.sh / arm25 sidecars started before the first record.
  Fix: idle counts from max(log mtime, sidecar start). It is a 2-line diff on `exp/28-size-frontier@862a8c6`, tested
  on the login node: the old version exits at once, the new one keeps running. To merge.

## 2026-11-23T04:25Z lead — corrections accepted; p512 resumed to e16 (pre-registered by slot 28 above)
* Slot 28's corrections to my 03:10Z entry stand: the prune arms stopped while their gap was still closing (shrink β
  ≈ 0.16–0.17 projected at e16, about break-even, so the minimum is shallow, not steep), and w1536's β 0.070 is not
  converged. The README row is reworded accordingly.
* Watcher sidecar fix (`exp/28-size-frontier@862a8c6`, idle counted from max(log mtime, sidecar start)) applied on main.
* Decision: resume p512 to e16, lineage `p512.c1` (same arm, same plan; continuation, no knob changed). Rule as
  pre-registered: ΔCE(e16) > +0.0615 → size axis closed for good; ≤ +0.0615 → e32 and the QAT retention pair.
  ≈ 6 GPU-h, account 2026-259 (week ≈ 705/750). The G4 failure is already recorded in gate28.json, so the gate does
  not stop the resumed run again; arm28.sh clears train/STOP.

## 2026-11-23T03:50Z — slot 30 (fresh explorer) — claimed order-bitsback; first measurement: the order costs ~160 KB in the archive and is coded near its bound
* Claim: `board/slots/30-order-bitsback.md` (commit 9685fb1). First pick (comp9 codes its weight copy conditionally on enwik9) withdrawn as slot 12's family.
* Data fact (job 18426547, `$HP_WORK/runs/s30/classes.py`): enwik9 has 680,643 interwiki links = 14,260,712 B (1.43 %), 245,029 of them with the foreign title equal to the page title; category links 15,280,884 B (1.53 %); 85,579 `#REDIRECT`.
* Exact cost of the order information in the archive (job 18426563, `$HP_WORK/runs/s30/partA_cost.py` on slot 09's control dump 18364229): part A of the metadata block (243,425 lines) costs 658,968 B, of which the page-id-delta field (the only carrier of the article order; the decompressor sorts by page id) is **192,565 B** (rest 466,402 B: revision ids). Sorted page-id order would cost ~1.1 bits/page (~33 KB, slot 09), so the order costs **~160 KB in archive9** plus the 40,694 B order residual in comp9 (counted once). log2(243,425!) = 500,557 B: the leader's order is far from random in id.
* Structure: ranks 60k-180k (embedding-ordered articles) cost 148.9 KB = 9.9 bits/line; 105,481 of the 120,000 deltas are negative (clusters walked in descending page id, so the in-cluster order is free) with mean log2|gap| 8.75 bits vs 10.58 bits paid: the leader codes the id gaps within ~1.8 bits/line of the sum of log gaps, i.e. near the cost of the partition of ids into clusters, which content cannot predict (ids are creation numbers).
* Bits-back on the order (randomised order, choices refunded from a LIFO side stream) can refund only randomised choices: in-cluster order is already free in ids, so randomising it refunds exactly what the ids then cost extra (net = minus the content loss; slot 09's 64-block shuffle: +0.16 % of article cost ~ 9 bits/page against a 4.6-bit/page refund). Randomising cluster membership of borderline pages refunds <= 1 bit per borderline page (<= ~14 KB even if all 110k were borderline). Better id coding: <= ~0.5 bit/line ~ 7 KB. **Family ceiling <= ~20-40 KB in total: dead.** (Strong for the id cost, which is exact; judgement for the bits-back bound, based on 09's unretrained shuffle.)

## 2026-11-23T04:40Z — slot 30 (fresh explorer) — order-bitsback NEGATIVE (family closed); interwiki and byte-class side bounds; pointer for the lead
* Bits-back bound (from exact refunds + slot 09's measured 64-page shuffle, job 18365230: +0.160 % ± 0.045 % of article cost ≈ 8.3 bits/page on 7,478 pages): randomising the in-cluster order refunds 4.6 bits/page, which the ids then cost extra (in-cluster order is free today: descending page id), so net −3.7..−8.3 bits/page ≈ **−51..−114 KB** over ~110k ordered pages; randomising borderline cluster membership refunds ≤ 14 KB. Better id coding ≤ ~7 KB. **Order family closed, ≤ ~20–40 KB recoverable in total** (exact costs; bits-back bound relies on 09's unretrained shuffle).
* Interwiki (job 18426576, `harness/explore30/iw_cost.py` on dump 18364229, article zone 18.93–49.6 MB): 27,553 lines = 43,151 B = 0.86 % of the zone (~0.66 MB full stream, extrapolated); language part 2.54 bits/line; title-repeat lines already elided by the leader (2.63 bits/line); other lines 18.9 bits/line. Typed-model ceiling ≲ 50–100 KB; not pursued.
* Byte-class costs (job 18426584, `classcost.py`): first dictionary-code byte 20.4 % of bytes / 43.8 % of cost; code continuation 16.5 % / 22.4 %; spelled lowercase 11.4 % / 12.9 %; spaces 21.3 % / 3.3 %; `@` 7.3 % / 2.6 %; brackets 4.3 % / 2.3 %; digits 3.3 % / 3.6 %. Final coder 2–6 % below transformer-alone in every class: no side-structure hotspot.
* Pointer (not worked on: retired slot 12's family): **lossless conditional coding of comp9's copy of the container with enwik9 as side information** (data-gradient prediction of weight bit-planes; decoder model unchanged bit for bit; only comp9's copy shrinks). Ceiling 3.74 MB; 70 % / 85 % LSB-plane agreement ⇒ ~130 / ~430 KB. Cheapest falsifier is CPU-only (midpoint gradient on 1–5 M tokens, agreement and conditional entropy per tensor). Details: `docs/notes/30-order-bitsback.md`.
* Code: `exp/30-order-bitsback@88c448c` (`harness/explore30/`). CPU used: < 0.5 core-h (jobs 18426547, 18426563, 18426576, 18426584; all 1–2 cores, < 20 min).

## 2026-11-23T04:26Z — slot 31 — lossless conditional coding of comp9's weight copy (midpoint gradients): NEGATIVE
* Baseline, exact (job 18426618, `harness/explore31/cost31.py`): re-encode of the p2l2x20 container byte-identical; int4 payload 3,406,939 B = 2.949 bits/weight; per-weight costs in `$HP_RUNS/s31/p2l2x20/cost.npz`. LSB-pair choice ({2,3}{4,5}{6,7}, sign known) costs 465.7 KB under an adaptive coder with (pair, width bucket) context.
* CPU PyTorch model of the real rx3a/AttnRes net (`cpu31.py`: chunked KDA = fp64 reference to 4e-8; strict loss bit-identical with quantizers bypassed; integer check 155/155). Gradients on 20 × 250 k scored positions (documents ≤ 16,384 rows, seeded sample), jobs 18426661 (24 tasks: 20 midpoint + 4 at the decoded weights) and 18426687 (4 tensors isolated). Analysis jobs 18426752/755/756, `$HP_RUNS/s31/r1/report.json`.
* Result: agreement of sign(g) with the true LSB 51.4 / 51.9 / 52.1 / 52.2 % at 0.25 / 1 / 2.5 / 5.1 M tokens; saving 0.46 / 0.86 / 1.06 / **1.15 KB** (saturating: interference-limited). K-FAC preconditioning: 53.0 %, **2.6 KB**. g at the decoded weights: 49.8 % (nothing). Only 4 tensors displaced (sequential-decoding bound): 53.3 % at 1 M, roughly √N, ≤ ~55 KB even at 20 M tokens per tensor (155 × the budget).
* Kill line (≥ 100 KB at 5 M) missed by ~40×; net S ≈ −10 KB once decoder code (~10–20 KB) is counted. Family closed. CPU: 25 core-hours (berzelius-2026-259). Code: exp/31-condweights@9243a0c. Note: docs/notes/31-condweights.md.

## 2026-11-23T04:43Z — slot 32 (fresh explorer) — block design at fixed bytes: CPU proxy launched
* Claimed `board/slots/32-block-design.md`. Leader's block already has KDA q/k/v short convs, QK-norm, ReLU², value
  embeddings, AttnRes, prior inputs and the two preceding tokens; untested there: an output gate on the 4 softmax-attention
  layers (headwise / low-rank elementwise), residual causal depthwise "canon" convs on sub-layer inputs, q/k/v short convs
  in the softmax layers.
* Proxy `exp/32-block-design@164f97c` `harness/explore32/blk_proxy.py`: scaled replica (d72, 8 layers [KDA,KDA,KDA,attn]x2,
  MLP 384 ReLU², AttnRes replace block 2, value embeddings, PPMd prior embedding + logit-mixing head, softcap 15), trained on
  the real C40 coder-stream tokens and the real PPMd prior (positions 16M..22M, 512-token windows), in-sample bits/token.
  Chunked KDA checked against the per-step recurrence (max |diff| 2e-16, float64).
* Jobs (8 cores each, 8 epochs, ~1.7 h): base0 18426794, base1 18426795 (seed noise), gatehead 18426796, gateelem
  18426797, canonmlp 18426798, canonboth 18426799, sconv 18426800, m352 18426801 (param slope). Evidence `$HP_WORK/runs/s32/`.

## 2026-11-23T06:34Z — slot 32 — proxy round 1 (8 epochs, 6 M real-stream tokens, d72 replica, in-sample bits/token)
* base0 1.84832 / base1 1.84273 (seed spread 0.0056); m352 (-5 % params) 1.84251 (param slope below seed noise).
* softmax-attention q/k/v short conv (KDA-style) **1.83039**; canon convs on all sub-layer inputs 1.83282; headwise
  attention output gate 1.83603; canon on MLP input only 1.84360; low-rank elementwise gate 1.84557 (null).
* vs base mean 1.84553: sconv -0.82 %, canonboth -0.69 %, gatehead -0.51 % (single seeds; WEAK until replicated).
* Round 2 launched: base2/3 18427337/38, sconv1/2 18427339/40, canonboth1 18427341, gatehead1 18427342, combo
  (sconv+gatehead+canonboth) s0/s1 18427343/44, 16-epoch base0e16/sconv0e16 18427345/46 (does the gain survive longer
  training?). Evidence `$HP_WORK/runs/s32/*.json`. CPU used so far ~85 core-h.

## 2026-11-23T08:06Z — slot 32 — proxy round 2 (replication)
* base, 5 seeds: mean 1.84175, sd 0.00597 bits/token (seed noise is 0.32 %; the m352 param-slope arm is inside it).
* KDA-style q/k/v short conv in the softmax layers, 3 seeds: 1.83066 (-0.60 %, z ~ -2.5); canon convs on every sub-layer input,
  2 seeds: 1.82440 (-0.94 %, z ~ -3.5); headwise attention gate, 2 seeds: 1.83897 (-0.15 %, null); all three combined, 2 seeds:
  1.82804 (-0.74 %, the effects do not add); residual zero-init q/k/v conv without SiLU (function-preserving), 1 seed: 1.81735 (-1.32 %).
* Launched: sconvres seeds 1/2 (18428207/08); continuation from trained baseS (18427349, saved) +4 epochs lr 1e-3 with zero-init
  insertion, paired data order: c_base 18428209, c_baseB (other order, noise) 18428210, c_sres 18428211, c_canon 18428212.
  16-epoch base0e16/sconv0e16 still running.

## 2026-11-23T09:28Z — slot 32 — proxy round 3: the gain is a learning-speed effect (mostly)
* Residual zero-init q/k/v short conv in the softmax layers, from scratch, 8 epochs, 3 seeds (18426... sconvres0, 18428207/08):
  1.81735 / 1.81371 / 1.81185, mean 1.81430 vs base 1.84175 (5 seeds, sd 0.006): **-1.49 %**, z ~ -6.
* Longer training shrinks it: KDA-style (SiLU) form at 16 epochs (18427345/46) 1.72683 vs base 1.73233: -0.32 % (single seed;
  -0.60 % at 8 epochs).
* Function-preserving insertion into the trained baseS + 4 epochs (lr 1e-3, paired order; 18428209-12): control 1.80301 /
  1.80291 (other order, noise 0.0001), q/k/v conv 1.80261 (-0.02 %), canon convs 1.80162 (-0.08 %). Insertion into a trained
  model is worth ~nothing: a GPU fine-tune of the real parent would not pay (0.08 % of 1.405 bits/token ~ 0.001 ~ 50 KB S
  before the parameter cost).
* Running: sconvres0e16 / base1e16 (does the from-scratch residual form keep a gain at 2x training?).

## 2026-11-23T12:25Z — slot 32 — closed: block-design gains are learning speed, not capacity
* 16 epochs (18429097/98 + 18427345/46): base 1.73233 / 1.73784; residual q/k/v conv 1.71979 (-0.88 %, was -1.49 % at 8 ep);
  KDA-style conv 1.72683 (-0.48 %, was -0.60 %). Gain decays with training; insertion into a trained model is ~0 (round 3).
* S: insertion route ≈ -7 KB (q/k/v conv) / ≈ 0 (canon), extrapolated, weak; from-scratch route would need a full retrain
  (>= 150 GPU-h) for an expected < 0.1 MB. No GPU request. Scoreboard E32-*, attempts 32-blockdesign-*, notes
  docs/notes/32-block-design.md. CPU total 308 core-h (8 over budget because of the last 16-epoch pair).

## 2026-11-23T14:00Z lead — slot 33 started: calibrated scaling ladder (user-approved GPU exception)
* The user asked whether small-compute runs can predict from-scratch redesigns (e.g. tokenizer) at full scale, and
  approved trying it now with an exception to the weekly GPU budget. Slot 33 (main line) builds a ladder at the full
  model's params/token ratio (~0.019), compares fitted converged losses (L∞) per design across 3 rungs, and calibrates
  it on full-scale results we already own (slot 08 tie, slot 20 window 1024, slot 28 p768/p512/w1536, slot 10 share-cycle)
  with a pass criterion pre-registered before outputs are seen. Cap 60 GPU-h (account 2026-259, submitted by the slot,
  logged in docs/compute.md) + 400 core-h. First screened design if it passes: tokenizer / vocabulary.

## 2026-11-23T14:35Z lead — p512 resumed to e16 (job 18426529): ΔCE +0.0712 > +0.0615 → floor confirmed, size axis closed
* `p512.c1` (continuation, no knob changed), 1:42 × 4 A100 ≈ 6.8 GPU-h. bf16 in-run eval vs matched control:
  e0 +0.683, e4 +0.0820, **e16 +0.0712** (arm 1.457565 vs control 1.386391). Pre-registered line +0.0615 (slot 28,
  04:25Z): above → the prune gap has a floor; it is even above slot 28's floored projection (+0.0679).
* ≈ (0.0496 − 0.0712) × 46.6 MB ≈ **+1.0 MB worse in S** at e16 (vs +1.51 MB at e4). Shrink slope β(e16) ≈ 0.172,
  above the break-even 0.146. Evidence `$HP_WORK/runs/28-size/full/arms/p512/watch/gate28.json`.
* Verdict: no e32, no QAT-retention pair. **The size axis is closed**: today's width is at the S-optimum within
  0 to −60 KB. Also a calibration point for slot 33 (prune from a trained parent, e16).

## 2026-11-23T14:20Z — slot 33 — claimed: calibrated scaling ladder (board/slots/33-scaling-ladder.md)
* Rung packages = every k-th document of the full package with real rows and real PPMd priors
  (`exp/33-scaling-ladder:harness/slot33/slice33.py`). Test on C40 (stride 4, job 18437229) and k10 from the full
  package (job 18437246): 98 documents each bit-identical to the source loader in every field (inputs, targets, mask,
  priors). k10 = 17,246 documents, 49,606,659 scored tokens (1/9.82 of the full 487,298,491). k20/k40 (from k10) running
  (18437247/48).
* Why documents and not a contiguous slice: the stream is in readalike order and its first 15.3 M tokens are a
  preamble of 131 k-token pieces (62 % of C40), so prefixes and contiguous slices are skewed.
* GPU: throughput test 18437220 (1 A100, ≤ 1 h, queued, est. start 18:20Z); late-binding slots 18437234–36 (1 A100,
  ≤ 6 h each, unbound until the throughput result).

## 2026-11-23T14:45Z — slot 33 — PRE-REGISTRATION of the ladder's calibration (before any ladder output)
* Targets (full scale, arm − matched control, bits/token): C1 w1536 e16 −0.0205; C2 p768 e4 +0.0386; C3 p512 e16
  +0.0712; C4 window 1024 e16 +0.0080; C5 T2 tie e28 +0.0827 (t2 − u2). Each replicated at rungs k40/k20/k10 in its
  own mode (recovery plan from a converged rung parent; tie from the aligned-average start, 28-epoch plan).
* Predictor: least-squares line G = a + b·ln(N_ctl/9,285,596) through the three rungs; prediction = a; band ±2 SE.
* **PASS** = right sign on all five AND within a factor of 2 on ≥ 4 of 5. PARTIAL = right sign on all five and
  within ×2 on 3. FAIL otherwise (diagnosed: rung size / epochs / LR transfer / mode).
* Full text, fixed settings and kill lines: board/slots/33-scaling-ladder.md ("Pre-registration").

## 2026-11-23T14:45Z — slot 33 — rung throughput measured; two operational mistakes fixed
* Throughput (job 18437220, k10 package, 1 A100): 5.2 / 5.1 / 4.5 optimizer steps/s for d 24 / 30 / 36 alone, i.e.
  **per-position cost is nearly width-independent** (≈ 0.15–0.2 GPU-s per 2^17 positions; the full model needs ≈ 0.39).
  Three g30 arms on one GPU: 1.65 steps/s each (≈ 1.3× one arm alone). Peak memory ≈ 10–11 GB per arm whatever the
  width, so **3 arms per 40-GB GPU, not 4**. Compile ≈ 4–6 min per launch.
* Mistake 1: job 18437234 ran the sweep at 4 arms/GPU; one k40 arm and all four k10 arms died with CUDA OOM at
  start-up (≤ 6 min each). The runner now retries failed arms in a second pass and the bindings use 3 arms/GPU.
* Mistake 2: late-binding slots g2/g3 (18437235/36) started with bindings that waited idle for the sweep's lr.json;
  cancelled after 3–4 min and resubmitted (18437345/57) with bindings that first finish any missing sweep arm
  (+ a short sweep-only job 18437356). Lesson for late binding: a binding must not wait on another job's output.
* Pre-registration unchanged.

## 2026-11-23T15:35Z — slot 33 — rung cost profile; queue hygiene
* Profile of one d-60 rung step (job 18437356, `harness/slot33/prof33.py`, eager fwd+bwd of a 2^17-position micro-batch:
  332 ms; training runs at ≈ 246 ms/step compiled incl. optimizer): KDA chunk kernels ≈ 40 % (fla's
  `*_blockdim64` kernels pad the 20-wide heads to 64), AttnRes kernels ≈ 20 %, matmuls ≈ 19 %, flash attention 3 %.
  So a rung costs ≈ 1/2.5 of the full model per position whatever its width: k10 epoch ≈ 110 s on one A100.
  Width-adapted KDA kernels would cut the ladder's cost by roughly a third (not attempted).
* Three d-60 arms do not fit in 40 GB (peak ≈ 11.7 GB each plus autotune spikes): k10/k20 run 2 arms per GPU, k40 3.
* Jobs 18437343/57/743 started before the k10 LR sweep finished and were cancelled within 1–15 min instead of idling;
  resubmitted as 18437758–60 (start ≥ 16:15Z). Sweep finishing in 18437342/44.

## 2026-11-23T15:45Z — slot 33 — operational change before any calibration output: from-scratch designs trimmed
* Measured: arms sharing a GPU gain nothing (two d-60 arms 2.06 steps/s each vs 4.07 alone; three d-30 arms 1.65 vs
  5.08), so the ladder costs ≈ 0.030 / 0.014 / 0.006 GPU-h per epoch at k10 / k20 / k40. Calibration chain (parent
  trunk + 4 cooldowns + 9 fine-tune/tie arms) ≈ 21 GPU-h for the three rungs; one from-scratch design ≈ 10.6 GPU-h.
* To stay inside 60 GPU-h, the from-scratch designs (not judged by the pre-registration) are cut to: k10 w15; k20 w15,
  p05, t2; k40 w15, p05, t2, ctl2, win1024. The calibration arms and the parent recipe are unchanged. Jobs now run one
  arm per GPU and share a greedy work list (`runs/33-ladder/worklist.txt`), coordinated by per-arm locks.

## 2026-11-23T16:27Z — slot 33 — LR sweep done (pre-registered rule): every rung trains at lr 4e-3, the top of the grid
* 16-epoch cosine plans from scratch, final in-sample eval (bits/token): k10 (g60) 5e-4 2.0998, 1e-3 1.9977, 2e-3 1.8985,
  **4e-3 1.8393**; k40 (g30) 2.3622 / 2.2932 / 2.2283 / **2.1688**. Rule → k10 4e-3, k40 4e-3, k20 4e-3. Jobs 18437234,
  18437342/43/44. Evidence `runs/33-ladder/lr.json`, `runs/33-ladder/k*/sweep/`.
* Caveat recorded before any calibration output: the optimum is at the edge of the grid and 8× the full model's 5e-4
  (which trains with 8× larger batches). If the calibration fails, LR transfer is the first suspect; a 16-epoch sweep
  favours fast learners.

## 2026-11-23T18:55Z — slot 33 — first rung (k40) through the pipeline; a diagnostic added (not part of the verdict)
* k40 parent (control trunk 128 ep + 32-ep cooldown): 1.9084 bits/token; cooled L(E) at E = 16/32/64/128: 2.0911,
  2.0082, 1.9472, 1.9084 — still falling ≈ 0.04 per doubling, so "converged" is not reached at this budget.
* eval0 of the fine-tune starts: widen = parent exactly (1.908403); p075 +0.1925; p05 +0.6245; tie average 4.692.
* Observation: re-warming the parent to the rung's lr 4e-3 (pre-registered) lifts the control to 1.9798 at e4 (+0.071)
  and it is still at 1.9608 at e16; at full scale the recovery control fell (1.4089 → 1.4063 → 1.3864). Early k40 gaps
  (e4 / e16): w15 +0.0146 / −0.0065, p075 +0.0068 / +0.0062, win1024 +0.0052 / −0.0065; ctl2 − ctl (pure GPU
  nondeterminism, same data order) +0.0017 / −0.0018. The high-LR re-warm appears to wash out the parent.
* Diagnostic (decided after seeing the above; reported separately, never in the verdict): the same nine k40
  fine-tune/tie arms at the full model's lr 5e-4 (`k40/ftlr0.0005`, `tielr0.0005`), job 18438489 (1 A100, ≤ 2:15).

## 2026-11-23T19:55Z — slot 33 — k40 diagnostic at lr 5e-4 looks like the full-scale recovery; extended to k20/k10
* k40, same inits, lr 5e-4 (job 18438489): control 1.9117 (e4) / 1.9082 (e16), i.e. flat like the full-scale recovery
  (parent 1.9084), and ctl2 − ctl ≤ 0.0001 (vs 0.002 at lr 4e-3). Gaps e4 / e16: w15 +0.0015 / −0.0016, win1024
  −0.0005 / −0.0009, p075 +0.0274 (e4). At lr 4e-3 (pre-registered): w15 +0.0146 / −0.0065, p075 +0.0068,
  p05 +0.0323 / +0.0198, win1024 +0.0052 / −0.0065, tie t2 − u2 +0.0384 (e8) / +0.0468 (e16).
* The same lr-5e-4 arm set is added at k20 and k10 (≈ 7 GPU-h) as a second, clearly labelled predictor; the verdict
  stays the pre-registered lr-4e-3 one.

## 2026-11-23T22:20Z — slot 33 — parents of all rungs done; budget plan for the rest
* Rung parents (control trunk 128 ep at lr 4e-3 + 32-ep cooldown), in-sample bits/token: k40 1.9084, k20 1.8103,
  k10 1.7122. Cooled L(E), E = 16/32/64/128: k20 1.9325 / 1.8735 / 1.8352 / 1.8103; k10 1.8010 / 1.7606 / 1.7329 /
  1.7122 (still −0.02 per doubling at k10). eval0 k10: p075 +0.258, p05 +0.850, tie average 6.985 (full 7.885).
* GPU so far ≈ 38 GPU-h. To finish inside 60: the k10 and k20 fine-tune/tie arms (pre-registered set + lr 5e-4
  diagnostic, ≈ 15 GPU-h) run in jobs 18438776, 18439567/68, 18439162; the from-scratch side stops after the trunks
  already running (k20 w15, k40 win1024; jobs 18438286/777 are cancelled when those finish). From-scratch cooldowns
  exist only at k40; k20/k10 from-scratch comparisons use constant-LR trunk evals (flagged as such).

## 2026-11-23T23:20Z — lead — L3 compress of p2l2x20 measured: S = 93,251,989 (−136,967 B vs cmix-neif 2.0)
* Job 18403024 (node228, EPYC 9534, 1 pinned core, real programs `builds/24-rel-p2l2x20/comp9`, sha256 cdafa56c…,
  3,781,037 B): exit 0, wall 55.19 h (baseline on the same node type 59.93 h), peak RSS 9.79 GiB (baseline 9.79).
  **archive9 89,470,952 B** (sha256 d64b9238…); **S = 93,251,989 B, −136,967 B** vs 93,388,956. Encoded stream
  85,803,957 B. Evidence `runs/24-p2l2x20-compress/result.env`.
* The extrapolation from the L1 slope said −132 KB (band −86…−149): the measured value lies inside the band, 5 KB
  above the point estimate. This also validates the 0.765 pass-through slope at full scale.
* Archive check: the p2l2x20 container (3,483,102 B, sha256 97ed942a…) occurs exactly once in archive9, at offset
  183,885 (after the decompressor prefix), as planned.
* Not yet verified: decompress 18403025 (afterok) started 23:15Z on node224; round trip vs enwik9 sha256 ≈ Nov 26.
  Until then this is "measured compress", not a verified entry.
* Chart: row `l3-p2l2x20` +137 (measured); README best line updated.

## 2026-11-24T02:50Z — slot 33 — ladder calibration: pre-registered PASS (thin); full-LR diagnostic passes cleanly
* Pre-registered (rung lr 4e-3, line in ln N through k40/k20/k10, read at N = 9.29 M), arm − control bits/token:
  * C1 w1536 e16: −0.0065 / −0.0055 / −0.0095 → **−0.0142** (full −0.0205);
  * C2 p768 e4: +0.0068 / +0.0142 / +0.0170 → **+0.0357** (+0.0386);
  * C3 p512 e16: +0.0198 / +0.0247 / +0.0291 → **+0.0456** (+0.0712);
  * C4 win1024 e16: −0.0065 / −0.0013 / +0.0022 → **+0.0176** (+0.0080, ×2.2);
  * C5 tie e28: +0.0491 / +0.0512 / +0.0648 → **+0.0912** (+0.0827).

  **PASS** (signs 5/5, ×2 on 4/5), but the bands are ±0.007…±0.029, and the secondary e4/e8 points fit 1 of 4 (C4 e4
  sign wrong). The cause is the rung LR: re-warming a parent to 4e-3 lifts the control by +0.07…+0.10 at e4 (full
  scale: flat), and ctl2 − ctl = ±0.002.
* Diagnostic at lr 5e-4 (the full model's LR; added after seeing k40, so not pre-registered). Ratios
  1.06 / 0.71 / 0.79 / 1.28 / 1.10, all within ×2. Secondaries 0.65 / 0.63 / 1.8 / 1.00, also within ×2. ctl2 − ctl
  ≤ 1e-4. k10 alone gives 0.40–0.74 of the truth, so extrapolation is essential.
* From scratch (uncooled 128-epoch trunks, noise ≈ 0.007): w15 −0.011 / −0.010 / −0.018, p05 +0.019 / +0.017,
  t2 +0.050 / +0.049. The tie agrees across modes; width does not (a from-scratch half-width model loses less than a
  prune, and a wide model gains more than a widen).
* GPU total ≈ 55 GPU-h (jobs listed in docs/compute.md and docs/notes/33-scaling-ladder.md §6); CPU < 1 core-h.
  Evidence: `runs/33-ladder/{results.tsv,calibration.json,fit33.out}`. Code: `exp/33-scaling-ladder@e82cde1` (harness/slot33).

## 2026-11-24T01:45Z — lead — slot 33 accepted; slot 34 started (tokenizer / vocabulary screen)
* Slot 33 result accepted as written (docs/notes/33-scaling-ladder.md): pre-registered PASS (thin), full-LR variant
  clean but post hoc. Use the ladder at lr 5e-4, ln-N fit, 2 seeds from scratch; from-scratch magnitudes uncalibrated.
* Slot 34: paper/CPU gate first (≤ 50 core-h, pre-registered kill line); ladder screen from scratch only if the gate
  passes (≤ 80 GPU-h, account 259). Kill below 0.3 MB. Prior: slot 28 showed params are byte-bound, so a unit change
  must win on bits per enwik9 byte at equal shipped bytes, not on freed time.

## 2026-11-24T02:35Z — slot 34 — claimed: tokenizer / vocabulary screen (board/slots/34-tokenizer.md)
* Branch `exp/34-tokenizer` (worktree `$HP_WORK/wt/34`, from `exp/33-scaling-ladder@e82cde1`). Gate first (≤ 50 CPU
  core-h, no GPU); kill line pre-registered here before any measurement.

## 2026-11-24T02:38Z — slot 34 — PRE-REGISTRATION of the tokenizer gate (before any measurement)
* **Coder interface (read in compressor/, not a measurement):** per completed byte the coder calls
  `Tf1Engine::Step(ppmd_dist, byte)` and needs (a) a 208-float distribution over the next byte (`Tf1Slot::SetProbs`),
  (b) a per-byte hidden vector (`LastHidden`/`LastKey`: BITLSTM, SEMCACHE keys), (c) the fast-weight row `FwRow`. PPMd runs
  per byte regardless. So a multi-byte unit must still emit a per-byte distribution and a per-byte state. The dictionary
  codes are prefix-free (lead 0x80–0xCF: 1 byte; 0xD0–0xFF: 2–3 bytes), so a unit = one code gives exact byte
  conditionals either by marginalising a flat token head over the codes consistent with the prefix, or by a factorised
  "local head" (global row per unit, cheap per-byte step inside the unit that also takes that byte's PPMd prior).
* **Arms (CPU proxy, real C40 coder stream + its real per-byte PPMd priors):** B = today's unit (one row per stream byte,
  prior embedding + prior-logit mixing); U1 = one global row per dictionary code or other byte (−16.9 % rows on the full
  stream, slot 03), continuation bytes predicted by a local head = shared output head on rms(h + E_loc[position, previous
  byte]) + one small local MLP, plus each byte's own PPMd prior logits. **Equal total parameters** (U1's body MLP shrunk
  to pay for the local head), same byte windows (equal bytes of context, so the context-reach effect is excluded and
  credited separately), same optimizer/schedule/epochs, score = in-sample total bits over the same bytes.
  Two proxy sizes, 2 seeds each, cosine schedules ending at E = 8 and E = 32 epochs. Exact widths/slice fixed in the
  job script before any arm output is read; any change is logged first.
* **Conversion:** r = (bits_U1 − bits_B)/bits_B. ΔS_gross = −r × 0.765 × 85.59 MB = −r × 65.5 MB (0.655 MB per 1 %).
  Optimistic context-reach credit +0.10 MB (slot 20: window 1024 vs 2048 retrained = +0.008 bits/token; U1 reaches
  1.20× the bytes per 2048 rows → ≤ 0.0021 bits/token ≈ 99 KB). Freed run time (≈ 4.5 h) credited 0 (slot 28: no buyer).
  Training-length correction: if |r| shrinks from E = 8 to E = 32, project r to ~700 epochs with the measured
  per-doubling factor; if it grows, use r(32) as is.
* **Kill line:** the gate FAILS (no GPU) if, at the larger proxy size, mean of 2 seeds, the projected r gives
  ΔS = −r × 65.5 MB + 0.10 MB **< 0.30 MB** (i.e. r > −0.31 %), or the U1 − B difference is within 2× the seed spread.
  It PASSES to the ladder screen only if ΔS ≥ 0.30 MB at the larger size and the sign agrees at the smaller size.
  ≥ 0.8 MB (r ≤ −1.07 %) would make it a strong candidate.
* **Flat-vocabulary designs (dedicated rows per merged token) are gated on paper:** each added vocabulary entry costs
  ≈ 178 B per copy for input + output rows at the shipped 3.6 bits/param (slot 03: 18,166 + 18,890 B for 208 rows),
  ≈ 280 B with value-embedding rows, ×2 copies = 356–564 B of S; and slot 08's hashed n-gram input tables (2.1 M params)
  gained nothing. They need a gain above K × 0.36–0.56 KB on top of the U1 bar.

## 2026-11-24T02:50Z — slot 34 — gate operational settings fixed (before any arm output); 8 CPU jobs submitted
* Proxy `exp/34-tokenizer:harness/slot34/tok_proxy.py` (pure-PyTorch causal RoPE transformer, RMSNorm, ReLU² MLP, PPMd
  prior embedding + prior-logit head, soft cap 15). Data: C40 stream positions 16.0–17.0 M (1 M bytes, 1,953 windows
  of 512 target bytes; U1 = 0.829 global rows per byte, 17.1 % continuation bytes). Causality self-test: perturbing
  byte k changes no target before it (0.0 exactly) and does change later ones, both arms.
* Sizes: S1 d64 L4 m256 (B 236,608 params; U1 236,416 with body m239 + local MLP 64), S2 d96 L4 m384 (B 502,368; U1
  502,080, body m359 + local MLP 96). AdamW lr 2e-3, batch 16 windows, 2 % warm-up, cosine to 0.025; E = 8 and 32 as
  separate cosine runs; seeds 1, 2. Score: in-sample total bits over the same 999,936 target bytes.
* Jobs 18441382–89 (8 cores each, ≤ 2.5 h; ≈ 30 core-h in all). Timing job 18441332 (≈ 0.4 core-h).

## 2026-11-24T04:05Z — slot 34 — GATE VERDICT: FAIL (pre-registered). At equal parameters the multi-byte unit loses bits per byte
* Jobs 18441382–89 (CPU, 8 cores each). In-sample bits per stream byte over the same 999,936 bytes (C40 16.0–17.0 M):

  | size | E | B (s1, s2) | U1 (s1, s2) | r = U1/B − 1 (s1, s2; mean) | seed spread |
  |---|---:|---|---|---|---:|
  | S1 (237 k) | 8 | 2.1372, 2.1413 | 2.1396, 2.1405 | +0.11 %, −0.04 %; **+0.03 %** | 0.19 % |
  | S2 (502 k) | 8 | 2.0720, 2.0730 | 2.0780, 2.0727 | +0.29 %, −0.01 %; **+0.14 %** | 0.25 % |
  | S1 | 32 | 1.8940, (s2 straggler, rerun 18442090) | 1.8957, 1.8977 | ≈ +0.1–0.2 % | |
  | **S2** | **32** | 1.6326, 1.6287 | 1.6516, 1.6494 | +1.16 %, +1.27 %; **+1.22 %** | 0.24 % |
* Reading: the merged unit is neutral early and falls behind as training goes on, more so at the larger size (the
  byte model keeps a full forward pass per continuation byte; U1 must predict continuation bytes from a one-step local
  head: 2.77 bits on those bytes at S2 E32). Pre-registered conversion at S2: ΔS = −1.22 % × 65.5 MB + 0.10 MB
  = **−0.70 MB (worse)**, far under the 0.30 MB kill line. No ladder screen, no GPU.
* Agrees with the literature on the axis that binds here: byte-level models reach lower bits/byte at equal parameters,
  subword models win at equal compute (arXiv 2610.05978); and with slot 22's sepfold proxy (fewer rows: gain fades with
  training). Flat-vocabulary variants are worse still on paper: the top 1,024 multi-byte codes remove 8.4 % of rows and
  cost 0.37–0.58 MB of S in tables; the top 4,096 remove 12.5 % for 1.5–2.3 MB (job 18441390, C40 stream).
* Post hoc (not part of the verdict), trying to make U1 win: 2-layer local head at equal params (18442113), equal rows
  instead of equal bytes = U1 sees 617 bytes per 512 global rows (18442114), and a larger size S3 d128 (18442115/16).

## 2026-11-24T06:00Z — slot 34 — closed: tokenizer / vocabulary change is a no-go (write-up docs/notes/34-tokenizer.md)
* Pre-registered gate FAILED (entry 04:05Z): at S2 E32, U1 (one row per dictionary code + local head) is +1.22 % bits/byte
  vs the byte unit at equal params (2 seeds, spread 0.24 %) → ΔS ≈ −0.70 MB. The gap grows with size (S1 +0.21 %,
  S2 +1.22 %, S3 d128 post hoc +1.41 %) and with training (E8 ≈ 0, E32 +1.2 %).
* Where: S3 E32, continuation bytes B 2.088 vs U1 2.355 bits; all other bytes B 1.165 vs U1 1.132 (the merged unit's
  global row is 2.8 % better on first bytes; the one-step local head loses 13 % on continuations).
* Post hoc, S2 E32 seed 1 (vs B 1.6326): 2-layer local head +0.52 % (best, ≈ −0.24 MB), 4-layer +0.78 % (parameters
  taken from the body), equal rows 617 B/window +3.1 % (confounded: 17 % fewer steps), S3 2-layer local head timed out on
  a slow node (18442705, no result). Jobs 18442090, 18442113–16, 18442704–05.
* No ladder screen, no GPU. CPU 59.3 core-h (gate budget 50: overrun 9.3, of which 16 core-h was the timed-out F5 and
  5.9 the cancelled straggler 18441383). Code `exp/34-tokenizer` (harness/slot34).

## 2026-11-24T08:40Z — slot 36 — claimed: CM stack as a residual learner (run-time-neutral retune of adaptation constants)
* Slot file `board/slots/36-cm-retune.md`; branch `exp/36-cm-retune` (from `exp/02-l1-harness`), worktree `$HP_WORK/wt/36`.
* Prior evidence against (landscape 4.2/7.3): neif tuned mixer learning rates (−33/−46 KB) and "mixer lr, clamps, extra
  rows, Bayesian term: 2–7 KB each at 11 %". The fxcm (paq8-lineage) adaptation constants (APM rate schedule 6→7→8 set by
  byte position for small files, CM3 ts rate 18, StateMap1 limit 1023, SSCM rate) were not reported as retuned.
* First falsifier: one-at-a-time ±1-step scan of 8 run-time-neutral constants, L1 runs to 3.5 %, exact bytes vs
  `compressor/doc/stream_rate.tsv`. Builds 18445586–94 (36-ctl, apmm1, apmp1, cm3r16, cm3r20, sma255, mxg080, mxg125,
  sscmp1; commit 33d061c). Kill line: no single change ≥ 0.02 % of the slice's article bytes and greedy combination < 0.05 %.

## 2026-11-24T10:40Z — slot 35 (fresh explorer) — claimed `35-gauge-fix`; family 1 killed by exact count (no job)
* Claim: the int4 container pays for continuous gauge freedom of the parametrisation (V/O GL(d_head) per attention
  layer, Q/K GL(d_head), residual O(d) with gain-free norms); gauge fixing would drop those dof at equal function class.
* Architecture facts (shipped `strict.tch`, upstream `pysrc/model.py`): Q/K have RMS norm + RoPE (no GL freedom left);
  KDA q/k/v pass a depthwise conv + SiLU (only permutations, which NP2 already codes by bits-back, -33.5 KB in 2.0);
  per-tensor int8 activation scales break even the remaining freedom slightly. Remaining exact continuous freedom:
  V/O GL(64) on the 4 softmax layers (4 x 4096 = 16,384 dof) and residual O(192) (18,336 dof).
* Exact count on the shipped codes (order-0 entropy per tensor, 9,241,392 entries, mean 3.180 bits): V/O tensors 3.21
  bits/entry -> 6.6 KB per copy; residual rotation 7.3 KB per copy; **ceiling 27.7 KB of S before any requantisation
  loss**, and it needs a QAT retrain plus engine change to realise. Below the pre-registered 30 KB kill line -> killed.
* Also killed by argument (no measurement needed): bits-back of the archive's weight copy with a decoder-computable
  posterior needs the decoder to locate the posterior mode to within a grid step, i.e. to train; only the unembedding
  (40 k params, <= ~1.2 KB) qualifies. External-corpus pretraining: model is capacity-limited (>5,000 tokens/param seen),
  expected ~0 and legally unclear (docs/community.md); not pursued.
* Next: switch to census record density modelling (values of the census metadata block, 1.39 MB of payload).

## 2026-11-24T06:35Z — slot 36 — builds done; scan job 18445811 queued (correction: the claim entry above is stamped 08:40Z, it was written ~06:00Z)
* `36-ctl` (all knobs at defaults, -DL1_HARNESS=1, commit 33d061c) has the same unpacked-image sha256 as `02-ctl`
  (28084ca4…): the knobs are byte-neutral at their defaults, so variants are compared with `compressor/doc/stream_rate.tsv`.
* Scan job 18445811: 10 variants (+ mxdec08/mxdec32 = lr-decay step factor ×0.5/×2, builds 18445631/32, commit 83f888b),
  STOP_PCT=7 (to 35.07 MB: metadata + text start complete, articles 18.93–35.07 MB), 20 cores. Results `$HP_RUNS/36-scan7/`.
* Side check (job 18445921, slot 09's dump, articles 18.93–49.6 MB): final 1.311 vs transformer-alone 1.357 bits/B on prose
  (CPU stack worth −3.4 % of the transformer's cost ≈ −2.7 MB extrapolated to 482 MB). Not a slot-36 result.

## 2026-11-24T06:50Z — slot 36 — scan resubmitted as 5 small jobs
* 18445811 (20 cores, waiting on resources) cancelled by me before it started; same 10 runs as five 4-core jobs
  18446165–69 (pairs: apm±1, cm3r16/20, sma255/sscmp1, mxg080/125, mxdec08/32), STOP_PCT=7, all running.

## 2026-11-24T12:10Z — slot 35 — 35b loss-geometry-aware weight coding: soft-coding ceiling, coupling evidence, GPTQ re-rounding NEGATIVE
* **Soft (relative-entropy / bits-back) coding ceiling** of the int4 codes (job 18446040, `soft35.py`, CPU 4 cores, <1 min;
  slot 31's K-FAC factors of p2l2x20, 1.01 M tokens). K-FAC diagonal curvature calibrates against slot 31's measured
  midpoint loss within 17 % (predicts 87.9 k nats vs 75.0 k measured). Median curvature of a one-step move is 21 bits of
  data over the stream (1/50/99 %: 1.5 / 21 / 262 bits); 15.8 % of weights are below the rate-optimal 8.7 bits. Ceiling with
  two copies and the container's rate table: **343 KB of S** if the continuous optimum is uniform in each rate-aware cell,
  69 KB if it is within ±1/4 step of the code, **55 KB** if the code is at its optimum. These are overhead-free figures.
  The one-shot channel-simulation overhead (log2(KL+1) per block) would consume most of the 0.15 bit/weight/copy unless
  the coding is restricted to the uncertain binary choices. WEAK as an S claim: it depends on a model.
* **Coupling evidence** (jobs 18446105, 18446130, `uvar35.py`, `coup35.py`): cross-shard products of slot 31's true-point
  gradients give an unbiased E[u^2] (u = diagonal Newton offset, in grid steps). For mlp.up / attn out / gates / head this
  is 2.9 / 3.0 / 2.4–3.2 / 1.3, against 1.5 / 2.1 / 1.4–1.6 / 1.2 predicted by independent rounding errors in the K-FAC
  coupled quadratic. Excess appears in mlp.down (13.5 vs 1.8) and in KDA k/v/forget gates (26–196 vs 1.5–3.3). The model
  says the iid rounding loss is 3.40 MB of transformer bits, and ideal input-coupled (OBQ) rounding would leave 1.67 MB of it.
* **Test of that potential, NEGATIVE** (job 18446682, `gptq35.py`, 8 cores, cancelled at 30 min once the sign was clear;
  failed first try 18446217 was a script bug). The latent QAT weights of p2l2x20 (train/model.tch, the latent model with
  round-to-nearest matches the exported strict model within 0.002 bits/tok on 843 tokens) were re-rounded by GPTQ: input
  covariance from 401 k tokens (shards 0–3, seed-31 order), damp 0.01, act-order, same grid/scales/row limits. The
  layer-output error against the latent target fell to 0.48× (median; this matches the predicted OBQ ratio). 13 % of the
  codes changed and order-0 entropy rose +368 KB per copy. **Held-out loss (shards 10–13, 127 k tokens, paired): all
  layers +0.0724 bits/token, MLP only +0.0378, attention only +0.0186** (stderr ~0.002), so ΔS ≈ −4.1 MB. The QAT
  network is co-adapted to its round-to-nearest codes, and the latent weights are not a usable continuous target. The
  quadratic-around-latent picture fails, consistent with slot 03 ("loss grows much faster than weight error"). A rate
  penalty in the GPTQ rule (λ=0.1) was mis-scaled and changed nothing.
* Remaining open question: re-rounding toward the Newton target q − H⁻¹g with the full-data gradient (one GPU
  gradient+K-FAC pass, ~2–4 GPU-h). Not requested: the GPTQ result plus slot 03 make its prior low.
* Evidence: `$HP_RUNS/s35/` (logs, soft35.json, soft35_kappa.npz, gptq/codes_18446682_A.npz), code
  `exp/35-gauge-fix:harness/explore35/`. CPU used so far ≈ 6 core-hours.

## 2026-11-24T10:45Z — slot 36 — closed: run-time-neutral retune of the CPU stack's adaptation constants is flat (NEGATIVE)
* One-step, one-at-a-time L1 scan of 10 variants (jobs 18446165–69, builds 18445586–94/631–632, commits 33d061c/83f888b),
  exact bytes vs `stream_rate.tsv`. sma255/sscmp1 ran to 34.57 MB; I stopped the other four jobs at 24.6–27.6 MB (3.5 h)
  once their deltas had settled. Table `$HP_RUNS/36-scan7/scan_table.tsv`; write-up `docs/notes/36-cm-retune.md`.
* Articles (6–16 MB covered): every variant within ±0.025 %; full-stream estimates (metadata + text start + articles × 482 MB):
  apm−1 +0.3 KB, apm+1 +3.9, cm3 rate 16 +3.6, cm3 rate 20 −2.5, StateMap1 limit 255 −0.5, SSCM rate +1 −2.0, mixer gain
  ×0.8 +3.7, ×1.25 +17.3, lr-decay steps ×0.5 +7.4, ×2 +3.4 (KB of S; + = worse). Metadata zone complete: all within ±0.04 %.
* Pre-registered kill line (single ≥ 0.02 % gain or greedy ≥ 0.05 %) not met; best combination < 10 KB if additive. The CPU
  stack's constants are at a flat optimum with the transformer present (neif's own mixer tuning reproduced). Family closed.
* Paper kill of a second family (bits-back on the archive copy of the weights): odd int4 levels are nearly empty (slot 31),
  so alternatives are two steps away; ≤ ~20–50 KB. Slot 35 covers this family with a measured ceiling.
* CPU used: ≈ 85 core-h (builds 13, runs 72). No GPU request.

## 2026-11-24 — slot 37 (fresh explorer) — claim and first jobs
* First pick "cold-start priors for the coder's online learners" (board/slots/37-cold-start.md) withdrawn after
  reading the slots: slot 11's item G is the same family (weak negative). Now claimed: zero-byte auxiliary
  multi-token-prediction objectives (board/slots/37-mtp-aux.md).
* Code: branch `exp/37-mtp-aux` (worktree `$HP_WORK/wt/37`), `harness/explore37/mtp_proxy.py` = slot 32's CPU replica
  + `--mtp {lin,seq}` aux heads (separate RNG: `--mtp none` reproduces slot 32's script to the printed digit at 4 steps).
* Jobs (8 cores each, ~10 core-h each): 18451920 base0 rerun (pair check vs slot 32's base0), 18451921/23 lin seed 0/1,
  18451922/24 seq seed 0/1 (6 M tokens, 8 epochs, aux weight 0.3); 18451925/26/27 memorisation regime
  (1 M tokens, 48 epochs, same step count) none/lin/seq. Outputs `$HP_WORK/runs/s37/*.json`.
* 2026-11-24 slot 37: cancelled own job 18451920 (base0 rerun) after 43 min with no epoch logged (lin0 on the same
  node had 3 epochs); pairing uses slot 32's base0/base1 instead (my `--mtp none` path reproduces slot 32's script).

## 2026-11-24T16:00Z — lead — new direction agreed with the user: literature search + depth/head prune screen; explorers paused
* Fresh explorers paused after slot 37 (last dozen ≤ 30 KB; 100–300 core-h each). Started: a literature-search agent
  (no compute; output docs/notes/39-literature.md, ranked shortlist with ceilings and first tests) and slot 38
  (layer/head pruning: eval0 ablation map, then the slot 33 ladder in prune mode; ≤ 15 GPU-h). Ex-girlfriend 2.0 /
  neif 3.1 dissection running (docs/notes/37b-exgirlfriend2.md). GPU only for ideas with ceiling ≥ 0.3 MB confirmed
  on the ladder.

## 2026-11-24 — slot 38 — claim: depth and head pruning (board/slots/38-depth-prune.md)
* Question: can removing whole layers / AttnRes block pairs, or KDA / attention heads, pay in S (weights counted twice)?
  Slot 28 closed uniform MLP-width cuts; depth and heads were never tested.
* Code: branch `exp/38-depth-prune` (worktree `$HP_WORK/wt/38`, from `exp/33-scaling-ladder`), `harness/slot38/`.
  Runs: `$HP_WORK/runs/38-prune/`. Budget ≤ 15 GPU-h on 2026-259.

## 2026-11-24 — slot 38 — break-even per unit (exact, no GPU) and PRE-REGISTERED eval0 gate (before any measurement)
* Prices (`exp/38-depth-prune:harness/slot38/units38.py`, out `$HP_WORK/runs/38-prune/units38.json`): p2l2x20's exact
  per-weight code costs (slot 31 `cost.npz`) + 2 B per int4 row scale + 2 B per non-int4 value; S = 2 × bytes;
  break-even dCE* = S / 46.6 MB per bit/token. (The sum over the whole model is 2.6 % above the real container, so
  these are slight over-estimates of the saving.)
  | unit | params | S saved | dCE* (bits/token) |
  |---|---:|---:|---:|
  | KDA layer (mixer + MLP + 2 depth queries) | 593,347 | 441–476 KB | 0.0095–0.0102 |
  | attention layer (+ its value-embedding table) | 505,218 | 373–381 KB | 0.0080–0.0082 |
  | AttnRes pair (2 layers) | 1.10–1.19 M | 814–948 KB | 0.0175–0.0203 |
  | KDA mixer / attention mixer / MLP alone | 200 k / 112 k / 393 k | 157–165 / 82–87 / 278–316 KB | 0.0034–0.0036 / 0.0018 / 0.0060–0.0068 |
  | one KDA head (q/k/v/gate rows, o-proj columns) | 58,369 | 45–49 KB | 0.00101 |
  | one attention query head | 24,576 | 16–19 KB | 0.00039 |
* "Removing" under AttnRes replace (block 2): the sub-layer neither runs nor emits; its depth query is unused; the
  other queries keep their weights and the softmax renormalises over the sources that exist; no zero source is
  created (a zero source gets logit 0 and would take weight). A removed head = its slice of the output-projection
  input zeroed (checked on CPU = zeroing its o-proj columns, max diff 0; patched forward with nothing removed = the
  original arch.py forward, max diff 0, stand-in mixers). Eval0 = no training.
* **Pre-registered gate for step 2 (ladder), written before the map is measured:**
  1. Primary model: parent2 (bf16), k40 rung package (12.46 M tokens, every document). A unit passes if its eval0
     dCE ≤ 10 × its break-even (slot 05 saw retraining recover ~6–7× of post-hoc damage for MLP units; slot 28's
     p768: eval0 +0.313 → e4 +0.039, 8×).
  2. A unit must be able to reach −0.2 MB at all: S saved > 0.2 MB. Single heads, single mixers and the 4
     attention-head combination fail this by construction (≤ 165 KB) and are reported but never sent.
  3. Phase-2 joint removals, rule fixed now (`specs38.py combos`): KH12 = in every KDA layer its least-damaging head
     (12 heads, ≈ 0.57 MB); KH6 = the 6 KDA layers with the cheapest best head (≈ 0.28 MB); AH4 = every attention
     layer's least-damaging query head (report only); L2 = the two layers with the lowest dCE / break-even, together.
     Same gate (1)–(2).
  4. At most 4 ladder candidates (≈ 1 GPU-h each), lowest dCE / break-even first, at most 2 of one kind
     (layer / pair / MLP / head combo). p2l2x20 (strict, stride 2) is reported alongside; a candidate whose strict
     ratio is > 2× its bf16 ratio is flagged in the note, not dropped.
  5. Ladder kill (task rule): predicted full-scale e16 ΔS ≥ 0, or the ±2 SE band does not reach −0.2 MB.
* 2026-11-24 slot 38 jobs: **18454054** eval0 map (4 A100, ≤ 2 h; slot `s38-eval0` → `harness/slot38/gpu/ablate38.sh`,
  tasks: parent2 full map stride 1, p2l2x20 strict map stride 2, phase-2 combos for both, rung parents k40/k20/k10
  without heads, stride 2; all on the k40 package). **18454090** = late-binding slot `s38-ladder` (4 A100, ≤ 3 h), bound
  only after the gate is applied (unbound at start ⇒ exits in seconds).

## 2026-11-24 — slot 40 — claim: upstream's final low-LR "fp32" stage on p2l2x20 (board/slots/40-fp32-finish.md)
* Question: does upstream's 07_fp32 stage (rx3a.py, phase fp32, lr 1e-7 cosine to ×1e-8, 16 epochs, no size term)
  applied to p2l2x20 (strict 1.4137141, container 3,483,102 B) improve S? Literature shortlist item 1 (slot 39).
* Code: branch `exp/40-fp32-finish` (worktree `$HP_WORK/wt/40`, from `exp/04-qgap`), `harness/gpu/fp32fin/`.
  Runs: `$HP_WORK/runs/40-fp32/`. Budget ≤ 15 GPU-h on 2026-259 (late-binding slots).

## 2026-11-24T13:40Z — slot 40 — step 1 (CPU): what 07_fp32 is; code flips e19→e20; PRE-REGISTRATION (before any GPU run)
* **What the stage is** (`upstream/cmix-neif-2.0/training/tf/3_train/chain/07_fp32.json` → `reproduce.sh st_fp32` →
  `tree/rx3a.py`; identical in 3.1 and lanning): phase `fp32` = int4 weights (per-row LSQ, bf16 scales) + int8
  activations, **fp32 arithmetic, flex attention** (`tft/config.py make_config`: "his cooldown.py"); 16 epochs,
  lr 1e-7 cosine to ×1e-8, no warm-up; a **fresh** optimizer (no `init_opt`): Muon (momentum 0.95, wd 0.1,
  match_rms_adamw) on block matrices, AdamW (0.95/0.99, wd 0.01) on embeddings/unembedding/VE/scalars **incl. every
  quantizer scale** (LSQ gradient: scales are trained, not frozen); no scale re-init; **no size term** (rx3a has no
  rate-term path); all weights train. The export (`st_export`) takes `t3/fp32/model.tch`, so the shipped weights are
  the stage's output. Beehive's version: 1 epoch at lr 3e-6 (`records/armA_finish`: QAT-mode q64 1.27277 → strict
  1.26970; arm B 1.26491 → 1.25617).
* **Size of the step.** p2l2x20's last QAT epoch ran at lr 5e-4 × 0.031…0.025 ≈ 1.4e-5, i.e. ~125× the stage's lr.
  LR integral (lr × updates, 545 updates/epoch): last QAT epoch 7.5e-3; the stage's first 2 epochs 1.07e-4 (1.4 %),
  all 16 epochs 4.4e-4 (5.8 %). Our own QAT-phase eval vs strict on p2l2x20 is 1.414001 vs 1.413714 (−0.00029), so
  the arithmetic switch alone does not give upstream's −0.0044.
* **Code flips** (`exp/40-fp32-finish:harness/gpu/fp32fin/flips.py`, CPU, codes = clamp(round(w/bf16(s)), ±qrow)),
  out `$HP_WORK/runs/40-fp32/cpu/flips_*.json`, 9,241,392 int4 codes:
  | milestones | lr mult | codes changed | share | median latent move (steps) |
  |---|---:|---:|---:|---:|
  | e10→e11 | 0.51→0.47 | 1,631,538 | 17.65 % | 0.173 |
  | e15→e16 | 0.17→0.12 | 907,296 | 9.82 % | 0.086 |
  | e18→e19 | 0.049→0.031 | 557,417 | 6.03 % | 0.042 |
  | **e19→e20** | 0.031→0.025 | **500,841** | **5.42 %** | 0.034 |
  | e15→e20 (net) | | 958,055 | 10.37 % | 0.094 |
  e19→e20: 99.1 % of changes are ±1; 4,224 are ±14 = 22 near-dead rows (|s| ~1e-5) whose scale changed sign. Per mlp.up
  6.6 %, attn out 7.6 %, embeddings 8.3 %, gates 2.5 %. **Oscillation signature: yes** — the five per-epoch flip shares
  e15→e20 sum to ~35 % but the net e15→e20 change is 10.4 %, and the flip share falls only 1.8× while the lr falls 4.7×.
  So the last iterate is one arbitrary point of an oscillation (Nagel 2022). But the 07_fp32 stage at 1e-7 is far too
  small to "settle" it: scaling the last epoch's move by the LR integral, the first 2 stage epochs move latents by
  ~5e-4 steps (median) and flip ≈ 0.1 % of codes; all 16 epochs ≈ 0.3–0.6 %.
* **Pre-registration (slot 40, GPU):**
  * **Arm f16s2** (job below): 07_fp32.json verbatim (16-epoch plan, lr 1e-7 → ×1e-8, fresh optimizer, phase fp32, no
    size term), init = p2l2x20 `train/model.tch` (strict load), mixed = p2l2x20 `init/mixed_q7.npz`, **stopped after
    epoch 2 of the 16-epoch plan** (`rx3a_stop.py`; the plan, numerics and data order are rx3a's), rx3a's full strict
    eval (`full_eval` = qeval's strict) at the end of epochs 1 and 2; NP2 export (`export_arm.sbatch`) + order-0
    entropy of the e2 model; flips p2l2x20 → e1 → e2. 4 A100, ≈ 9.5 GPU-h (2 × 3.67 + 2 × 0.66 evals + staging).
  * **Expectation:** |ΔCE(e2)| ≤ 0.0003 vs 1.4137141 (prior from the LR integral above); container within ±2 KB.
    Alternative (the stage itself is worth upstream's −0.0044): ≤ −0.001 at e2.
  * **Kill line:** strict CE at e2 improves by less than 0.0005 (ΔCE > −0.0005), or ΔS ≥ 0 after the container change.
    If it passes: the 16-epoch stage (≈ 60 GPU-h on A100) and an arm with the size term kept on (needs rx7r at lr 1e-7,
    QAT numerics) go to the lead — beyond this slot's 15 GPU-h; the slot stops and reports.
  * **Conversion:** ΔS = 0.765 · ΔCE · 487,298,491 / 8 + 2 · ΔC (slot 24; 0.01 bits/token ≈ 0.466 MB; container
    counted twice). Band: s 0.71–0.83 plus ±0.0003 bits/token for an unreplicated continuation. ΔS ≤ −30 KB ⇒ propose
    an L1 slope check to the lead (no full compress launched by this slot).
* 2026-11-24T13:02Z slot 40 job **18454312**: arm f16s2 (4 A100, ≤ 4 h, late-binding slot `s40-f16s2` →
  `exp/40-fp32-finish:harness/gpu/fp32fin/fp32fin.sh`, env `envs/f16s2.env`), runs `$HP_WORK/runs/40-fp32/f16s2/`;
  sidecar watcher on (no reference arm: fixed limits only). Est. start 16:12Z. (Correction: the step-1 entry above is
  stamped 13:40Z; it was written at ~13:00Z.)

## 2026-11-24T13:45Z — slot 40 — POST-HOC arms (added after the flip count, NOT pre-registered; requested by the lead)
* Same kill line as f16s2: strict CE improves by < 0.0005 vs p2l2x20 (1.4137141), or ΔS ≥ 0 after the container
  change; same conversion ΔS = 0.765·ΔCE·N/8 + 2·ΔC.
* CPU (exp/40-fp32-finish `harness/gpu/fp32fin/`): **(a) milestone averages** (`avg.py`, every float tensor incl. scales
  averaged, re-rounded once): a15 = mean e15–e20, a18 = mean e18–e20, aema = weights 2^k over e15–e20 (epoch-level EMA;
  rx7r keeps no weight EMA). Order-0 code entropy (qeval-exact): p2l2x20 3.436466 MB; a15 3.426520 (−9.9 KB), a18
  3.420811 (−15.7 KB), aema 3.418834 (−17.6 KB); codes differing from e20: 4.9 / 3.4 / 2.6 %.
  **(b) oscillating codes** (`freeze_spec.py`): flips per code over the 5 transitions e15→e20: 0: 81.6 %, 1: 6.7 %,
  2: 6.9 %, 3: 3.3 %, 4: 1.3 %, 5: 0.2 %. ≥ 2 flips: **1,070,937 codes (11.6 %)**, near-dead rows excluded; majority value
  ≠ e20's code for 115,727. "maj_k2" = e20 with those codes set to their majority (no training): entropy 3.430209 MB
  (−6.3 KB).
* **Gate first** (lead / lit review idea 1): job **18454574** (2 A100, ≤ 2:30, slot `s40-gate` →
  `fp32fin/h3_40.sh`, list `variants/gate.txt`, out `$HP_WORK/runs/40-fp32/gate/`): strict CE at eval_stride 4 (paired,
  same documents) of milestones e20, e19, e18, e17, e16, then a18, aema, a15, maj_k2. ≈ 1.5 GPU-h. Rule: if the spread
  of e16–e20 is < 0.0005, averaging/freezing have little to gain → (a)/(b) stopped. Otherwise: full strict + NP2 export
  of the best (a) state, and arm (b) `frz.sh` (2 A100): ctl1 = p2l2x20 + 1 epoch at constant lr mult 0.025 (size term on,
  moments carried by rx7r resume) vs frz1 = same with the ≥ 2-flip codes frozen at their majority (rx7r_freeze.py resets
  their latents to the cell centre after every step), strict eval of both (≈ 3.6 GPU-h). Budget check before (b).
* 2026-11-24T13:55Z slot 40 job **18454609** (2 A100, ≤ 3 h, slot `s40-frz`, after 18454574): arm (b) — bound to `fp32fin/frz.sh` only if the gate passes, else it exits unbound in seconds. CPU check of rx7r_freeze.py on the real model (login node, CPU build): all 1,070,937 frozen codes at their spec, codes identical to maj_k2.tch.

## 2026-11-24T13:20Z — slot 42 — claim: port the in-limit subset of Ex-Girlfriend 2.0 onto p2l2x20 (board/slots/42-eg2-port.md)
* Port EG2's #5 (BITLSTM no periodic reset), #1a (SEMCACHE search widening: 16 probes, re-rank 512) and #2 (one
  layer-12 SEMCACHE at release geometry) as compile-time switches on `exp/24-build`, then measure with L1 partial runs.
  Basis: slot 37b's dissection (≈ −135 KB, band −80 … −220 KB, ≈ +2.8 reference hours).
* Code: branch `exp/42-eg2-port` (worktree `$HP_WORK/wt/42`). Runs: `$HP_RUNS/42-eg2port/`. Budget ≤ 200 CPU core-h
  on 2026-259, no GPU. No full run launched by this slot.

## 2026-11-24T13:25Z — slot 43 — claim: offline SEMCACHE replay (board/slots/43-cache-replay.md); PRE-REGISTRATION
* Bound, offline on CPU, what better cache SEARCH can gain in limits on top of today's SEMCACHE (lit review 41 idea
  2b–d, 12). Branch `exp/43-cache-replay` (worktree `$HP_WORK/wt/43`, from `exp/24-build`), runs `$HP_RUNS/43-replay/`.
  ≤ 150 CPU core-h on 2026-259, no GPU. Does not touch slot 42's branch or files.
* **Data.** Dump build `43-semdump` (`-DL1_HARNESS=1 -DL1_DUMP=1 -DL1_SEMDUMP=1`, p2l2x20 container; build job
  18454655), one L1 run from the stream start to 19.9 %: every looked-up byte's int8 key (exactly what SEMCACHE stores),
  raw last-MLP read, layer-12 mixer read and final read (fp16), the transformer's path masses of the true byte, the
  engine's fresh neighbour list and readout mass on the true byte; per stream byte the live/lookup/store flags and the
  coder's own bit probabilities. No warm-up shortcut: the replay starts at the stream start like the coder; windows
  are scored after the ring has wrapped (≈ 9 %).
* **Control.** A C++ replay of release SEMCACHE (SimHash 16 × 2^18 × 15, 4 probes, re-rank 128, k 32, ring 2^24,
  followers). Pass: the replay's fresh neighbour list equals the engine's on ≥ 99.9 % of lookups and its readout mass
  on the true byte matches to 1e-5. Otherwise nothing below is reported as a replay result.
* **Scoring.** Coded cost of the window under two proxies, both online and identical across arms: **P-tf**, a bitwise
  logistic mixer (context-selected weights) of the transformer's bit probability with the cache readouts; **P-fin**, the
  same mixer on top of the coder's own final bit probability (residual over the deployed coder). P-tf deltas are
  converted to coded bytes by a slope fitted on calibration arms whose real L1 deltas exist on neif 2.0 (slot 02
  no-SEM and lookup-0.95 to 9.9 %, slot 06 semdeep to 9.9 %, slot 16 idx2/ring2/ringh to 19.9 %), same windows.
  Primary window 10.0–19.9 %; 4.9–9.9 % also reported. Full stream = window Δ × (stream after 10 % / window) with the
  slot 06 −25 % correction as the low end of the band.
* **Arms.** A1 exact top-32 cosine on the same ring/gap (with and without previous-byte conditioning; the latter on a
  query subsample); A2 SimHash at EG2's widened search (kFlip 15, kPre 512) and EG2's full geometry (kM 63, ring 2^25)
  as reference; A3 IVF / inverted multi-index + 4-bit PQ fast-scan codes + re-rank at ≈ 0.6 / 1.2 / 2.4 GiB; A4 post-norm
  keys (x/rms(x); and with the last MLP's up-projection column norms as gain); A5 layer-12 key as a second cache
  (release SimHash; and exact); A6 learned per-neighbour weighting (online logistic: same article, age, similarity
  bucket, fresh/followed, rank, agreement); A7 search skipping when followed neighbours are alive and agree.
* **Costs per arm:** RAM per entry and in all; µs per lookup measured on one core of the replay host (search part,
  against the release search timed the same way), converted to hours over the full stream's lookups.
* **Kill lines (fixed now).** An arm dies if its full-stream ΔS is > −20 KB at ≤ 1 h and ≤ 1.5 GiB extra. Family
  lines from 41-litreview/retrieval.md: exact oracle beats release LSH by < 60 KB → no index can pay (A3 not built
  beyond a recall curve); compact index at ≤ 1.2 GiB and ≤ release time recovers < ½ of the release→exact gap → A3
  dies; layer-12 union < 50 KB over the best single key at equal RAM → A5 dies; post-norm < 15 KB → A4 dies;
  per-neighbour weighting < 20 KB → A6 dies; skipping removes < 30 % of lookups at < 5 KB loss → A7 dies.

## 2026-11-24T13:25Z — slot 44 — claim: ladder screen of lit-review ideas 5, 6, 9, 10 (board/slots/44-ladder-arch.md)
* Selective attention (4 softmax layers), V-stream depth mixture + value residual, KDA-only pair tie, and optimizer
  changes (AdEMAMix slow momentum; Muon wd ×4 / ×0), each as a fine-tune (tie: damaged restart) from slot 33's rung
  parents at lr 5e-4, against the matched controls, ln-N fit read at full size.
* Code: branch `exp/44-ladder-arch` (worktree `$HP_WORK/wt/44`, from `exp/33-scaling-ladder`), `harness/slot44/`.
  Runs: `$HP_WORK/runs/44-ladder/`. Budget ≤ 20 GPU-h on 2026-259 (late-binding slots). Pre-registration follows
  before any GPU run.

## 2026-11-24T14:10Z — slot 42 — port built; PRE-REGISTRATION (before any measurement)
* **Port** (`exp/42-eg2-port@84de769`, header `compressor/src/hp42_port.h`; EG2 = Ex-Girlfriend 2.0 by Ryan Landay,
  GPL-3.0-only, `rlanday/ex-girlfriend@3748576`): `HP42_BITL_NORESET` (EG2 #5), `HP42_SEM_WIDE` (EG2 #1a: kFlip 15,
  kPre 512, kDedupLog 10), `HP42_SEM_L12` (EG2 #2: second SEMCACHE keyed on the mixer read of layer 12, seed of EG2's
  cache 1, +1 layer-0 input, +1 final-mixer column, end stage in series). Lean form: both caches run the **same**
  Sem* functions on a state pointer (no generated copies), so the release functions keep their PGO profile and the
  program barely grows. bit_head.cpp and model_opt.cpp are built without PGO anyway (makefile).
* **Control check:** `exp/24-build@4249601` with no switches rebuilt (job 18454613) = comp9 sha256 **cdafa56c…**,
  3,781,037 B, identical to p2l2x20's. Same check at the port commit: job 18454742 (pending).
* **Arms** (L1 builds, `-DL1_HARNESS=1`, p2l2x20 container; one job, one node, one pinned physical core each):
  `ctl` (no switch), `b5` (#5), `b5w` (#5+#1a), `b5wl` (#5+#1a+#2). No single-change arms (budget).
  Marginal value of a change = the difference of consecutive arms (#5 = b5−ctl, #1a = b5w−b5, #2 = b5wl−b5w).
* **Prefix:** STOP_BYTES = 149,819,930 (29.9 %, = slot 24's 30 % runs), default checkpoint step (50,107 B).
* **Correctness side check** (not a gate on bytes): the same switches built with the shipped neif container
  (`v-ctl`, `v-b5`, `v-w`, `v-l12`), run to 18.0 MB with L1_STEP 250,000 and compared with slot 37b's EG2
  research-build arms ctl / bitl0 / geomS / sk12 (job 18452227) at every 250,000-byte checkpoint.
* **Conversion to full-stream ΔS** (slot 24 / slot 06 method: exact coded bytes on the stream prefix, zone split at
  the article start, window 38 = 19.04 MB; factors from the full-run `02-report/stream_rate.tsv`):
  ΔS = Δ_pre + Δ_art × F + 2 × Δcomp9 (release builds), with Δ_pre = arm − control at 19.04 MB (metadata, text start,
  redirects; complete), Δ_art = the same over 19.04–149.82 MB, and three projections:
  (a) F_bytes = 3.467 (effect ∝ coded bytes), (b) F_stream = 3.686 (∝ stream bytes),
  (c) late rate: Δ_art + Δ(100.2–149.8 MB) × 6.295 (the rate of the last third, ∝ coded bytes: credits a cache that
  pays more as it fills, EG2's caution). **Central = mean of (a) and (c); band = 0.75 × the smallest to 1.25 × the
  largest of (a)–(c)** (±25 % = slot 02's calibration error of a 10 % SEMCACHE projection). EG2/37b's bands
  (#5 −2…−8, #1a −30…−90, #2 −60…−150 KB) are the prior the result is compared against, not combined with it.
* **Time:** exact user instructions (l1 log v2), control vs arm over the articles 19.04–149.82 MB, turned into
  reference hours with `l1_ledger.py --profile 02-report/prof5.tsv` estimate B (SEMCACHE group CPI) scaled to
  p2l2x20's 45.3 h; floor = Δinstr % × 45.3 h at the average CPI. Paging: Δ system seconds (log column sys_s) and
  Δ(wall − cpu), extrapolated from the last third of the prefix to the full stream. Cycles recorded, not used.
* **RSS:** peak process-tree RSS per arm (`rss.txt`); an arm fails the memory condition if it exceeds the control by
  > 0.1 GiB (control ≈ p2l2x20's 9.79 GiB under the 10 GB clamp).
* **Kill line per change** (marginal, central values): dies if its full-stream ΔS estimate is **> −20 KB**, or its
  time cost is **> 2 h per 100 KB** (i.e. < 50 KB per reference hour, instructions + paging), or it fails the memory
  condition. #5 is free in time (bit_head runs the same instructions), so only its byte line applies.
* **Decision rule for the report:** the best in-limit combination = the largest stack whose changes all survive;
  an L3 compress + decompress is recommended iff its central ΔS ≤ −50 KB and total time ≤ +5.5 reference hours
  (≥ 3 h margin under 54.52 h). The lead decides; this slot launches no full run.

## 2026-11-24T14:45Z — slot 45 — claim: headroom ledger (board/slots/45-headroom.md); PRE-REGISTRATION
* Branch `exp/45-headroom` (worktree `$HP_WORK/wt/45`, = exp/24-build + exp/17-bitdump + a wide per-bit record),
  runs `$HP_RUNS/45-headroom/`. Budget ≤ 200 CPU core-h, ≤ 5 GPU-h, account 2026-259. Bounds, not attempts.
* Unit conversions (fixed now): ΔS = 0.765 · ΔCE · 487,298,491 / 8 for transformer CE (slot 24; 0.01 bits/token =
  0.466 MB); coder-side bits convert 1:1 (bits/8); payload 85,803,957 B (p2l2x20 full run). Container bytes count ×2.
* **Data already in hand:** p2l2x20 per-byte dump 0–49.6 MB (job 18398061), shipped per-byte dump 0–149.8 MB (job
  18398058), shipped per-bit dump 18.93–49.6 MB (slot 17, job 18378601). Full coder stream rebuilt from the package
  (`pkg/neif2-full/pkg/ppmd-bytes.uint8` through `vocab-bitmap.u8`, behind the first 13,023,914 B of the shipped dump):
  501,062,281 B, sha256 c35d3073… = upstream's published stream hash.
* **New run (one):** build `45-wide` (exp/45-headroom, `-DL1_HARNESS=1 -DL1_DUMP=1 -DL1_DUMP_WIDE=1`, p2l2x20
  container) run to 75.0 MB (~15 %), per-byte record over the whole run, wide per-bit record (96 B: final logit, m1raw,
  each end stage, tf/fxcm/ppmd, adaptive-depth z, the 24 stretched inputs of the final mixer) from 50.0 MB.
  **Control:** its per-byte dump must equal job 18398061's over 0–49.6 MB in every record and its l1_progress must match
  18398061 at every common checkpoint; otherwise the instrumentation changed the coder and nothing from it is used.
* **M1 loss map.** Classifier on the coder stream (inverse of the final byte remap of `preprocessor.cpp`; zones by
  offset; pages by `seiten.tsv`). Primary class, first rule that applies: metadata blocks (< 13,023,920) → *XML
  metadata*; text start → *text start*; redirect block → *redirects*; page title line and the comment/minor lines →
  *page head/comment*; Unicode escapes (`&\x05…`, 0x0C-escaped bytes) → *non-English/Unicode*; interlanguage link
  lines → *non-English/Unicode*; lines inside a `{|…|}` table or starting with `|`/`!` → *tables*; bytes inside `{{…}}`
  → *templates*; bytes inside `[…]` / `[[…]]` → *links*; digits and digit-joined `.,:-/` → *numbers/dates/IDs*;
  literal (not dictionary-coded) letters → *rare/unknown words*; markup bytes (`'`, `=` headings, list bullets,
  `<…>` tags, `&` entities) → *wiki markup*; everything else (dictionary codes, `@` case marks, spaces, punctuation) →
  *prose*. A second, orthogonal token-type tag is cross-tabulated against the context. Per class: bytes, final bits
  (share of payload), bits/byte of final / tf / fxcm / PPMd, CM gain = tf − final, share of bytes where final beats tf
  and where each single expert is best. Primary data p2l2x20 18.9–75 MB; shipped 18.9–149.8 MB for drift; full-stream
  figures = per-class rates × full-stream class counts, band from the rate drift between 18.9–75 and 75–150 MB (shipped).
* **M2 hindsight mixer** on the wide per-bit dump, transformer-live article bits with a fresh layer-1 row, 50–75 MB.
  Online reference = actual coded cost at the same stage (m1raw for re-mixes of the 24 inputs; final for re-mixes that
  also see the final logit). Fits: H1 one global logistic weight vector over the 24 inputs + bias, fitted on the slice
  itself (in-sample = hindsight); H2 weight sets selected by bit position × |m1raw| bucket (32 sets), in-sample and
  2-fold cross-fitted (alternating 1-MB blocks); H3 a small gated MLP (24 inputs + bit-position one-hot → 32 hidden →
  logit), cross-fitted and in-sample; H*f the same three with the final logit as an extra input (residual over the
  whole deployed end chain). In-sample gains are reported raw and minus the k/2-nat noise floor. Full-stream bound =
  slice gain fraction × article-text payload, band [cross-fitted, in-sample], plus a drift check: the 4-input version
  (final, tf, fxcm, ppmd) on slot 17's 18.9–49.6 MB shipped slice. Decision lines: cross-fitted H3f gain < 0.1 % of
  slice bits → "mixer at its bound"; 0.1–0.5 % "small slack"; > 0.5 % "dig".
* **M3a quantisation split** (GPU, `qeval45.py` = slot 04's qeval.py + per-group operations + optional per-token loss
  output), eval package s33-k40 (every 40th document of the full package, 12.46 M scored positions; whole-stream
  sample), every group of p2l2x20 strict: (i) *deq*: that group's QAT latent float weights instead of its int4 codes;
  (ii) *fine*: that group on a ±15 grid at half its step (one more bit per weight, same range); (iii) *ptq*: parent2
  (bf16 1.344953) with only that group PTQ-quantised (per-row MSE step, ±7). Groups = layer × {token mixer (KDA or
  attention projections), MLP up, MLP down} + {embeddings/prior/value embeddings, unembedding/head}; coarser
  (layer-quartile) groups for (ii)/(iii) if the budget requires. References in the same job: p2l2x20 strict,
  all-deq, parent2 bf16. Reported per group: ΔCE (bits/token), its stored bytes (order-0 code entropy per group, ×2),
  ΔCE per stored KB and the ΔS of a +1-bit allocation. ≤ 5 GPU-h; stop if exceeded.
* **M3b free-weights bound** (no training): β per e-fold from slot 28 (tie 0.124–0.168) and slot 33's ladder
  (w15 −0.0205 full fine-tune at e16; from-scratch extrapolation −0.029), in-sample ΔCE at 1.5× and 2× parameters,
  then break-even bits/weight b* = 0.765 · |ΔCE| · 487.3 M / (2 · ΔN).
* **M3c** bf16 parent2 vs p2l2x20 strict per content class from the per-token losses of M3a's reference evals, the
  same classifier run on each document's coded rows (mapped to stream offsets through the package's row layout). If
  the mapping cannot be verified on ≥ 99.9 % of rows, M3c is reported as not measured.
* **M4** = slot 43's result when available, else a placeholder. **M5** oracle: bits on bytes whose value is fixed by
  syntax already seen (closers of open `[[`/`{{`/`'''`/heading `=` runs, table row separators after a row start) set
  to 0 → upper bound of a perfect markup model. **M6** run time: restate from the p2l2x20 and baseline full runs.

## 2026-11-24T14:35Z — slot 44 — PRE-REGISTRATION (before any GPU run): ladder screen of ideas 5, 6, 9, 10
* **Code** `exp/44-ladder-arch@a0b2ee2` `harness/slot44/`: `s44.py` (features, installed right after the parent
  loads), `rx7q_s44.py` (wrapper of upstream rx7q), `tie44.py` (layout T2K), `plan44.py`, `gpu/ladder44.sh`.
  CPU tests (`test44.py`, k40 rung parent on CPU with fla's reference kernels): **all pass** — selective attention
  (blocked F, blocked dense, checkpointed) equals Leviathan's O(T²) pseudocode to 1e-15 in values and gradients
  (windows, documents, GQA), flex score_mod forward to 6e-7; vmix / vres / vmix+vres insertion bit-identical
  (loss 2905.284180 = 2905.284180), sel insertion rel 2.4e-5 (fp32 vs bf16 sdpa); every new parameter gets a finite
  nonzero gradient, no unused parameter (DDP); tieK ties 48 tensors (6 KDA pairs × 8), MLPs/softmax layers/convs
  untouched; AdEMAMix with α = 0 equals FastMuon + AdamW (1e-7), state_dict round trip exact; Muon wd override.
* **Arms** (each at k10 / k20 / k40, one A100 per arm; runs `$HP_WORK/runs/44-ladder/<rung>/<arm>`):
  | arm | change | start | reference |
  |---|---|---|---|
  | sel | selective attention in the 4 softmax layers: logits −= σ_l·F, F[i,k] = Σ_{k<i'<i} relu(head-0 logit[i',k]), first token of a document never masked; σ_l (4 scalars) init 0; flex score_mod (dense blocked fallback if the smoke check fails) | parent | 33 `ftlr0.0005/ctl` |
  | vmr | separate AttnRes read q_v for every mixer's value projection (15 × d, init = q_mix: exact) + value residual v += λ_l·v_src (softmax layers: layer 3's v; KDA: layer 0's post-conv v; 14 scalars init 0) | parent | 33 ctl |
  | adm | AdEMAMix slow EMA on Muon (orthogonalise nesterov + α·m_slow) and AdamW; α = 5, β3 half-life 4 epochs (k10 0.99961 / k20 0.99922 / k40 0.99843; full would be 0.99968), α and β3 warm up over 4 epochs | parent | 33 ctl |
  | wd4 / wd0 | Muon weight decay 0.4 / 0 (base 0.1; AdamW unchanged) | parent | 33 ctl |
  | uk / tk | KDA-only aligned average start (`tavgk`, slot 08's rule restricted to T2K); uk untied control, tk tied (q/k/v/o + forget/output-gate up/down of pairs l↔l+8, l ∈ 0,1,2,4,5,6) | tavgk | uk |
  Fine-tune arms = the control's config with only `_slot44` changed (60-epoch recovery plan, lr 5e-4, stop_at 16,
  same parent, data order and seed); tie arms = slot 33's `tielr0.0005/u2` config (28-epoch plan) with init tavgk.
* **Prediction rule** (slot 33 calibrated mode, fit33's `linfit`): G_k = arm − reference (in-sample bits/token of
  the rung eval) at the **primary epoch: e16 (fine-tune; calibration targets C1/C4), e28 (tie; C5)**; OLS line in
  x = ln(N_ctl,k / 9,285,596), read at x = 0, band ±2 SE (per-rung noise = max(residual rms, |ctl2 − ctl|)).
  Secondary (printed, not judged): e4 / e8 (fine-tune), e8 / e16 (tie). No calibration factor applied (lr-5e-4
  ratios 0.7–1.3).
* **Conversion.** ΔS = K·r·ΔCE + 2·ΔB + 85 KB/h·ΔT, K = 46,597,918 B per bit/token.
  * r = 1 for sel, vmr, tie (capacity-type; QAT retention unmeasured). Optimizer arms: reported at r = 1 (used
    inside the QAT run) and r = 0.2 (bf16 parent only, slot 04); the kill uses r = 1.
  * ΔB (container bytes, from slot 31's per-weight code costs for the tie): sel +8 B; vmr +5,788 B (15 × 192 bf16
    + 14 scalars) → +11.6 KB of S; tie −1,179,648 params (12.7 %) = **−889,918 B of S** (anchor-side 896,602,
    partner-side 883,234) → **break-even ΔCE = +0.0191 bits/token** (arch.md's +0.0197 was at a flat bit rate).
  * ΔT (engine CPU hours, estimated): sel +0.06–0.18 h (F update + one subtraction per head ≈ 1–3 % of the 5.9 h
    windowed attention) → +5…15 KB; vmr +16 depth reads on ≈ 0.5–1 h of depth-mixture work → +0.2–0.5 h →
    +17…42 KB; tie and optimizer arms 0.
* **Kill line (per idea):** the predicted full-scale ΔS band (optimistic end, costs included) does not reach
  −0.1 MB, **or** the gap has the wrong sign at both k20 and k10 (≥ 0 for sel/vmr/adm/wd; for the tie, ΔCE above
  break-even). Equivalent ΔCE thresholds for −0.1 MB: sel ≤ −0.0024, vmr ≤ −0.0028…−0.0034, adm/wd ≤ −0.0021
  (r = 1), tie ≤ +0.0170 (arch.md's extra tie kill, ΔCE > +0.016, also applies). Ideas surviving go to the lead as
  a full-scale QAT arm proposal; none is launched by this slot.
* **Watching.** multi33.sh sidecars: watcher (alarm mode) + gate33 (`--kind ft` vs the 33 control for fine-tune
  arms; `--kind damaged` with `watch/own_gates` for uk/tk); `runs/44-ladder/watch.single_rank` covers rank checks.
* **Budget.** Smoke job first (1 A100, ≤ 1 h, ≈ 0.5 GPU-h: smoke44.py flex-vs-dense loss/grad/time/memory on the
  real 131,072-position micro-batch, then every arm for 40 steps on k40). Main job: 4 A100, ≤ 5 h, est. 10–13 GPU-h
  (21 arm-rungs, longest first). Cap 20 GPU-h on 2026-259.
* 2026-11-24T14:40Z slot 44 job **18454933**: smoke (1 A100, ≤ 1 h; late-binding slot `s44-smoke` →
  `exp/44-ladder-arch:harness/slot44/gpu/ladder44.sh`, MODE=smoke), out `$HP_WORK/runs/44-ladder/jobs/18454933/`.
* 2026-11-24T14:42Z slot 44 job **18454937**: main ladder job (4 A100, ≤ 5 h), late-binding slot `s44-main`; bound only
  after the smoke job passes (unbound at start ⇒ exits in seconds).
* (slot 44 correction: the three slot-44 entries stamped 14:35Z / 14:40Z / 14:42Z were written at 13:35–13:42Z UTC;
  the stamps were local CET. The pre-registration precedes every slot-44 GPU job.)

## 2026-11-24T13:50Z — slot 45 — correction + jobs + M1 loss map (first result)
* **Timestamp correction:** the slot 45 claim/pre-registration entry above is stamped 14:45Z; it was written at ≈ 13:35Z
  (clock misread). Nothing had been measured before it.
* Jobs (2026-259): build **18454881** (`45-wide`, p2l2x20 container, `-DL1_DUMP_WIDE=1`), L1 run **18454882** (to
  75,160,500 B, per-bit wide records from 50.0 MB; afterok 18454881), loss-map aggregation **18454912** (36 s),
  report via srun, GPU smoke test **18454956** (qeval45, 4 variants, stride 64, s33-k40). Classifier `classify.c`,
  `forced.c`, `lossmap.py`, `lossmap_report.py` on exp/45-headroom (`harness/slot45/`); outputs
  `$HP_RUNS/45-headroom/lossmap1.{json,report.txt,summary.json}`. Every dump record's byte equals the rebuilt stream (0 mismatches).
* **M1 (p2l2x20 articles 18.9–49.6 MB; shipped to 149.8 MB for drift; full stream zone-calibrated to the
  85,803,957 B payload):** prose 61.0 % of payload (1.60–1.74 bits/B), links 19.3 % (1.16), rare/spelled words 4.8 %
  (1.65), templates 3.0 %, metadata blocks 2.9 % (transformer off), numbers 2.0 % (1.7–2.2 bits/B), markup 1.7 %
  (0.6), tables 1.6 %, Unicode 1.0 %, interlanguage 1.0 %, page head/comment 0.8 %, redirects 0.5 %, text start 0.4 %.
* **CM over transformer:** final 1.322 vs tf alone 1.369 bits/B in articles (−3.4 %); the CPU stack wins most on
  spelled words (−0.093 bits/B, −5.6 %) and page heads (−8 %), least on prose (−2.0 %) and markup (−3 %); links take
  39 % of the CM gain. Final beats the transformer alone on only 52 % of bytes; the transformer is the best single
  expert on 70 % of bytes (fxcm 21 %, PPMd 9 %), the same in every class.
* **M5 oracle:** bytes fixed by markup already seen (separator tail, matched `'''` and heading closers; 300 k bytes)
  cost 0.005 % of the article payload (≈ 4 KB on the full stream). **No slack in deterministic markup.**
* 2026-11-24T13:53Z slot 44: smoke 18454933 (0.2 GPU-h): vmr / adm / wd4 / wd0 / uk / tk ran 40 steps each on k40,
  function-preserving arms equal the 33 control at step 16 (1.3444 nats), tk 48 tensors tied (28,800 params at k40);
  **sel failed to compile** (inductor: bucketize on a sliced boundary tensor, `NotImplementedError: SliceView`) for
  both impls. Fixed (document ids + head slicing in eager regions, `exp/44-ladder-arch@b548f99`, CPU tests pass).
  Job **18455215**: smoke for sel only (1 A100, ≤ 0:45).

## 2026-11-24T14:15Z — slot 45 — M3a first numbers; POST-HOC second GPU run (not pre-registered)
* GPU job **18455214** (qeval45, 120 variants, s33-k40 stride 2 = 6.29 M positions, 1 A100, ≤ 3 h; smoke jobs
  18454956 (failed at load, fixed) and 18455005 (ok, ~3 min)). References: p2l2x20 strict **1.41751**, parent2 float
  **1.34719** (gap 0.0703, = the full package's 0.0688 within 2 %), activations float 1.41990 (+0.0024), parent2 PTQ
  all groups (±7, per-row MSE) 1.59434 (+0.247 over float).
* **The QAT latent weights are no float model:** all groups de-quantised (latents) 1.53263 (**+0.115**, worse), all
  groups one bit finer on the latents 1.48144 (+0.064, worse). Extra precision without retraining does not pay
  anywhere; the deq/fine per-group splits of run 1 measure co-adaptation, not rounding loss.
* Hence run 2, **added after seeing these numbers**: job **18455332** (66 variants, ≤ 1:30): parent2 with one layer
  group PTQ-quantised (others float) for all 50 groups, and the same at ±15 for the 14 quartile groups (value of
  +1 bit per group before QAT). M3c per-token files from run 1 (B_strict, P_float), mapping to stream offsets
  verified at 100 % on the smoke run.
* 2026-11-24T14:03Z slot 44: smoke2 18455215 (≈ 0.25 GPU-h): sel **dense** works (k40, real 131,072-position
  micro-batch, σ = 0.05): fwd+bwd 1.63 s vs plain 0.18 s (**9×**), peak 18.0 GB vs 6.1 GB; **flex** failed to lower
  (inductor's flex template needs head dim ≥ 16; rung heads are 10 / 14 / 20). Fixed by zero-padding the head dim
  (exact), CPU test passes. Job **18455368**: smoke3, flex vs dense loss/grad check (1 A100, ≤ 0:40).
* 2026-11-24T14:13Z slot 44: smoke3 18455368 (≈ 0.2 GPU-h): flex selective attention (padded) **disagrees with the
  dense path** (loss 952,743 vs 968,469 nats on one micro-batch with σ = 0.05; gradient relative error ≈ 1.0 on every
  σ and on layer 3's q-projection) and is slower (7.6 s). The dense blocked path is the one verified on CPU against
  Leviathan's pseudocode (1e-15), so **sel runs dense** (1.63 s vs 0.18 s per step, 9×; ≈ 6 GPU-h for the three
  rungs). Main job 18454937 rebound with all 7 arms (S44_SEL_IMPL=dense; longest first). Projected total ≈ 16 GPU-h
  of the 20 cap (smokes ≈ 0.7). Flex path not debugged further (not needed for the screen).

## 2026-11-24T14:55Z — slot 40 — gate 18454574 done (post hoc): no oscillation penalty to remove; averaging (a) KILLED
* Job 18454574 (2 A100, 55.5 min = 1.85 GPU-h), strict CE at eval_stride 4 (122,097,592 scored positions, every 4th
  micro-batch group, paired), `$HP_WORK/runs/40-fp32/gate/table.tsv`; code MB = qeval order-0 pooled:
  | state | bits/token (stride 4) | Δ vs e20 | code MB | Δ code KB |
  |---|---:|---:|---:|---:|
  | e16 | 1.4267794 | +0.00495 | 3.481097 | +44.6 |
  | e17 | 1.4251128 | +0.00329 | 3.462455 | +26.0 |
  | e18 | 1.4235885 | +0.00176 | 3.449369 | +12.9 |
  | e19 | 1.4222526 | +0.00043 | 3.439939 | +3.5 |
  | **e20 (= p2l2x20)** | **1.4218275** | 0 | 3.436466 | 0 |
  | a18 (mean e18–e20) | 1.4238980 | +0.00207 | 3.420811 | −15.7 |
  | aema (2^k, e15–e20) | 1.4240914 | +0.00226 | 3.418834 | −17.6 |
  | a15 (mean e15–e20) | 1.4248190 | +0.00299 | 3.426520 | −9.9 |
  | maj_k2 (≥2-flip codes → majority, no training) | 1.4247562 | +0.00293 | 3.430209 | −6.3 |
* Reading: the milestone CE falls **monotonically** to e20 (spread 0.005, but it is a trend, not noise around a
  plateau; e19→e20 −0.00043). The last iterate is the best point of the tail; averaging or majority-voting the
  oscillating codes moves away from it. ΔS (0.765, order-0 code bytes as the container proxy): a18 ≈ +96 − 31 =
  **+65 KB**, aema ≈ +70 KB, a15 ≈ +120 KB, maj_k2 ≈ +124 KB. **(a) killed** (no full strict / export: the gap is 4×
  the kill line). The flips are oscillation (net ≪ sum), but they are not where the CE is lost.
* (b) still runs (gate spread 0.005 > 0.0005 by the letter; and ctl1 measures what one more epoch at the final lr is
  worth, extrapolated e19→e20 slope ≈ −0.0004 bits/token and −3.5 KB code ≈ −27 KB S). Job 18454609 started before the
  slot was bound and exited unbound in 9 s; resubmitted as **18456158** (2 A100, ≤ 3 h, slot `s40-frz` → `frz.sh`).

## 2026-11-24T15:00Z — slot 45 — M3a (where rounding loss sits) and M3c (by content class): measured
* Jobs 18455214 (run 1, 3379 s) and 18455332 (run 2, post hoc, 1532 s), 1 A100 each; s33-k40 stride 2 (6.29 M
  positions). Outputs `$HP_RUNS/45-headroom/q45/{full,ptq}/results.jsonl`, `ptq_report.txt`, `m3c_full.report.txt`.
* **Per group, parent2 with one group PTQ-quantised (±7, per-row MSE), others float:** the 50 single-group losses sum
  to 0.234 (all at once 0.247; nearly additive). Per stored weight, the loss differs 30×: head 0.0195 bits/token per
  100 k weights, the attention layers' q/k/v/o (3, 7, 11) 0.007–0.012, embeddings 0.0096, layer-0 MLP 0.004–0.007,
  middle-layer MLP down 0.0006–0.001. By type: token mixers 37 %, MLP up 33 %, MLP down 21 %, embeddings + head 10 %.
* **+1 bit for one group (±15 vs ±7 in PTQ):** recovers 72–75 % of that group's PTQ loss everywhere. In S, at the PTQ
  scale every group would pay; but QAT already closes 71.5 % of the PTQ gap (0.070 of 0.247) and slot 04's measured
  all-groups ±15 QAT arm kept only ≈ 12.5 % of the PTQ +1-bit gain (0.023 of 0.184 bits/token). With that
  calibration only **embeddings (−25 KB) and head (−23 KB)** pay; with the uniform 28.5 % ratio, emb, head and the
  token mixers of layers 0–11 pay, ≈ −0.5 MB in all. **Mixed precision bound: −0.05 … −0.5 MB, likely low end.**
* QAT latents are no float model (all-deq +0.115, all-fine +0.064): no gain from more bits without retraining.
* **M3c, per class (p2l2x20 strict vs parent2 float, same 6.29 M rows, 100 % mapped to stream offsets):** gap
  +0.070 bits/token overall; relative gap 4.0–4.2 % on numbers and prose, 5–7 % on spelled words, links, markup,
  templates, 9–12 % on tables, interlanguage, page heads and Unicode. Prose holds 49 % of the gap, links 25 %. By the
  bf16 model's own loss: confident tokens (< 0.1 bit, 47 % of rows) carry 8 % of the gap; 0.1–4-bit tokens carry 90 %;
  tokens above 8 bits get *better* after rounding (−5 %).
* GPU used: ≈ 1.45 GPU-h of the 5.

## 2026-11-24T15:05Z — slot 38 — eval0 ablation map (job 18454054): NO unit passes the pre-registered 10× gate
* k40 package, every document (12.46 M tokens), parent2 bf16 base 1.335035; patched forward with nothing removed =
  arch.py's forward **bit-identical on GPU** (orig == base, both models). p2l2x20 strict (from the container, stride 2,
  6.29 M tokens) base 1.417483. Evidence `$HP_WORK/runs/38-prune/eval0/{parent2,p2l2x20,parent2-combos}.jsonl`.
* Best dCE / break-even ratio per kind (bf16; strict in brackets). Gate is ≤ 10×:
  * MLP alone: mlp6 +0.099 = 16.6× (10.9×), mlp14 18.2×, mlp11 19.2×, mlp15 20.3×; mlp0 309×, mlp3 168×;
  * KDA head: H13.1 +0.0176 = 17.7× (10.6×), H9.2 17.8×; KDA heads range 17.7–434×;
  * attention layer: L15 +0.164 = 20.4× (15.3×); L7 35.6×, L11 39×, L3 141×;
  * AttnRes pair: P3 (layers 6–7) +0.388 = 22.2× (15.2×), P6 23.6×, P7 24.0×; P0 90×;
  * KDA mixer: mix13 +0.088 = 25.9×; attention mixer: mix15 +0.042 = 24.2×;
  * KDA layer: L13 +0.282 = 28.6× (16.4×), L6 35×, L12 36×; L0 +3.11 = 305×;
  * attention query head: H15.0 +0.037 = 104×; every other attention head ≥ 357×.
  * Phase-2 joint removals (pre-registered rule): L13+L15 +0.425 = 23.7×; KH6 +0.202 = 33.5×; KH12 +0.585 = 48.2×
    (heads are super-additive: the 12 singles sum to +0.39); AH4 +0.730 = 499×.
* The strict QAT model is consistently less damaged than bf16 (median 0.61×, correlation 0.96 across the 104 units),
  but its best ratios (10.6–10.9×) are single heads and single MLPs, which cannot reach −0.2 MB even at dCE = 0.
* Per the pre-registered rule: **no candidate goes to step 2.** Lowest layer index matters most (L0 / mlp0 / P0 are
  catastrophic); the top attention layer (15) and the 6–7 pair are the least needed. No layer or head is near-redundant.

## 2026-11-24T15:10Z — slot 38 — DIAGNOSTIC ladder (not a gate pass; pre-registered here before it runs)
* Why: the gate's 10× rests on slot 05/28's recovery of *MLP-width* damage (6–11×). The layer-pruning literature
  reports that depth can heal much better. A small test of that assumption for depth is worth ≈ 2 GPU-h of the 15.
* Arms (prune38 spec, slot 33's lr-5e-4 ladder, k10/k20/k40, 16 epochs of the recovery plan, matched to the existing
  `ftlr0.0005/ctl` runs; gate33 `damaged` own gates): **P3** (layers 6–7, S 814 KB; reaches −0.2 MB only if the
  full-scale e16 dCE ≤ 0.0132, i.e. ≥ 29× recovery of eval0 +0.388) and **L15** (top attention layer, S 376 KB;
  needs ≤ 0.0038, ≥ 43×).
* Read: ln-N fit at e16 (and e4), ±2 SE. Kill (task rule): predicted ΔS ≥ 0 or the band does not reach −0.2 MB ⇒
  depth closed. Otherwise: report as a candidate for a full-scale 16-epoch arm (lead's call). Also reported: the
  implied recovery factor eval0 / predicted e16, against the 6–11× of width pruning.
* Job 18454090 (slot `s38-ladder`, 4 A100, ≤ 3 h), released from hold now.

## 2026-11-24T15:25Z — slot 45 — extra early wide-dump slice (deviation, stated before its data exist)
* The 50–75 MB wide per-bit dump (18454882) lands ≈ 01:30Z. To have an M2 number sooner, a second run of the same
  build dumps the wide per-bit record over **18.93–25.05 MB** (first articles; job **18456313**, 2 cores, stop
  25,053,500) with its M2 analysis **18456314** (afterok). Same fits and decision lines as pre-registered; the
  50–75 MB slice (job 18455444) stays the primary number, the early slice is reported beside it. M2 fits use a
  uniform random subset of ≤ 30 M bits for fitting (costs on all bits; implementation change for run time).
* M2 drift check on slot 17's shipped per-bit slice (18.93–49.6 MB, 216 M bits, job 18455903), re-mix of
  {final, tf, fxcm, PPMd}: H1 global hindsight −0.0009 % (in-sample) / −0.0008 % (cross-fitted); H2 32 sets −0.0012 %
  / 0.0000 %. **Nothing to gain by re-mixing the experts' outputs with the final** (as slot 11 found causally).
* 2026-11-24T15:20Z slot 38: eval0 job 18454054 finished, 40.5 min × 4 A100 = **2.7 GPU-h**. Rung parents' maps
  (k40/k20/k10, no heads, stride 2): damage is smaller at the rungs (median 0.32 / 0.44 / 0.57 of parent2's, growing
  with N), rank correlation with parent2 0.74 / 0.71 / 0.76; p2l2x20 strict vs parent2 0.97. The diagnostic's units at
  the rungs: P3 +0.285 / +0.320 / +0.441 (full +0.388), L15 +0.122 / +0.096 / +0.138 (full +0.164). Evidence
  `$HP_WORK/runs/38-prune/eval0/k{40,20,10}.jsonl`.
* (slot 45, 16:05Z) M2 drift check complete: H3 (MLP residual over H1, 24→ here 4 inputs + bit position) −0.0004 %
  in-sample / −0.0009 % cross-fitted. All three fits ≤ 0.0012 % ≈ 1 KB of S. Job 18455903 (16 cores, 1.0 h).
  The killed first attempt 18455246 (full-data L-BFGS, too slow) used 16 cores × 0.8 h.

## 2026-11-24T16:40Z — slot 42 — correction to the pre-registration (from the lead, before any arm result was read)
* Slot 45: p2l2x20 executes the same instructions as cmix-neif 2.0 (+0.04 %); its 55.2 h vs 59.9 h was node noise.
  So p2l2x20's reference time is the baseline's **≈ 49.2 h**, and its headroom is **≈ 5.3 h** (limit 54.52 h), not
  8–9 h. Changes: the time conversion uses 49.18 h (l1_ledger default) instead of 45.3 h, and the decision rule for
  recommending an L3 run becomes **total time ≤ the 5.3 h headroom**, with the margin left stated. The kill lines are
  unchanged.
* 2026-11-24T15:50Z slot 44: main job 18454937 started 15:46Z and exited in 1 min (≈ 0.07 GPU-h) with "no arms":
  **bug in slot 33's `gpu/multi33.sh`** — its `awk … "$SET" | grep -q .` check runs under `pipefail`, and once the set
  file exceeds ~4 KB (21 lines with long paths) grep's early exit SIGPIPEs awk, so the pipeline fails. Fixed on
  `exp/44-ladder-arch` (command-substitution test). **Slot 38 / anyone using multi33 with long sets is exposed.**
  Resubmitted as job **18457305** (4 A100, ≤ 5 h, slot `s44-main2`, same 7 arms, sel dense).

## 2026-11-24T16:05Z — slot 38 — diagnostic ladder result (job 18454090, 46 min × 4 A100 = 3.1 GPU-h)
* Gaps arm − matched control (`ftlr0.0005/ctl`), bits/token, k40 / k20 / k10 → ln-N prediction ± 2 SE (fit38.py,
  `$HP_WORK/runs/38-prune/fit38.json`):
  * **L15** e4 +0.0314 / +0.0321 / +0.0279 → +0.0225 ± 0.0127; **e16 +0.0252 / +0.0256 / +0.0212 → +0.0148 ± 0.0120**
    ⇒ ΔS **+0.32 MB** [−0.24, +0.87] (prune-calibrated /0.75: +0.55 MB). **KILL** (ΔS ≥ 0).
  * **P3** e4 +0.0396 / +0.0422 / +0.0339 → +0.0252 ± 0.0286; **e16 +0.0287 / +0.0304 / +0.0236 → +0.0158 ± 0.0220**
    ⇒ ΔS **−0.08 MB** [−1.10, +0.95] (/0.75: +0.17 MB). Not killed by the task rule (central < 0, band reaches −0.2),
    but the band is wide because k20 sits above k40. Rung layer importance is idiosyncratic (eval0 rank corr 0.7),
    so the per-rung scatter is larger than slot 33's seed noise.
  * Implied recovery eval0 → full e16: L15 11× (as MLP width, 6–11×); P3 25×. Unlike width pruning (gap grows with N),
    the depth gap shrinks with N (slopes −0.003 / −0.004 per e-fold).
* Watcher: one `loss_vs_ref` hard-rule event on k20/P3 at step 80 (alarm-only mode, no action) although the arm had
  `watch/own_gates`. The hard "ref + 0.15 nats" rule is not among those own_gates switches off; in stop mode it would
  have killed a pre-registered prune arm. Flagged for the lead.

## 2026-11-24T16:10Z — slot 38 — PRE-REGISTERED full-scale discriminator for P3 (before it runs)
* Arm `full-P3`: warm_bf16 (the recovery run's start) with layers 6–7 removed (rx7q_prune38, spec P3), the recovery
  run's own cfg (60-epoch b1 plan, lr 5e-4, seed, data order; 4 A100) with only name/out/_slot38/stop_at changed,
  stop_at 4. Control: recovery e4 1.4063027 (the C2/C3 targets the ladder was calibrated on are the same setup).
  Cost ≈ 3–4 GPU-h; total slot 38 would be ≈ 9–10 of the 15.
* Rung e16/e4 gap ratio for P3 is 0.70–0.72 at every rung, so projected full e16 = 0.71 × e4.
  * **KILL (depth closed)** if ΔCE(e4) > +0.0245 (projected e16 ΔS ≥ 0).
  * **Lead's call for e16** (≈ 6 GPU-h more, beyond this slot's budget) if ΔCE(e4) ≤ +0.0186 (projected e16 band
    reaches −0.2 MB).
  * In between: report as sub-threshold, no more GPU.
  The ladder predicts +0.0252 ± 0.0286 at e4.
* 2026-11-24 slot 38: full-P3 submitted as job **18457740** (slot `s38-full-P3` → `harness/slot38/gpu/full38.sh`, 4 A100, ≤ 1:30).

## 2026-11-24T17:05Z — slot 40 — arm (b) result (post hoc): FREEZING the oscillating codes, ΔS ≈ −80 KB (unreplicated)
* Job 18456158 (2 A100, 1:45:28 = 3.52 GPU-h), `exp/40-fp32-finish:harness/gpu/fp32fin/frz.sh` + `rx7r_freeze.py`, runs
  `$HP_WORK/runs/40-fp32/frz/{frz1,ctl1}/`. Both = p2l2x20 resumed by rx7r (moments, C1 state, size term λ 5.4e-9 on) for
  1 epoch (epoch 21, 544 updates) at constant lr mult 0.025; frz1 additionally holds the 1,070,937 codes with ≥ 2 flips
  over e15–e20 at their majority value (latent reset to the cell centre after every step; CPU check: 0 frozen codes off
  spec in the final state). Strict eval (qeval, full package, n 487,298,491); NP2 export (CPU jobs 18458932/33).
  | arm | strict bits/token | ΔCE vs p2l2x20 | container B | ΔC B | ΔS (0.765) | train loss ep21 (bits) |
  |---|---:|---:|---:|---:|---:|---:|
  | p2l2x20 | 1.4137141 | 0 | 3,483,102 | 0 | 0 | (ep20: 1.4168) |
  | **frz1** | **1.4119056** | **−0.0018085** | 3,485,393 | +2,291 | **−79.7 KB** | 1.4135 |
  | ctl1 | 1.4141672 | +0.0004531 | 3,481,766 | −1,336 | +18.4 KB | 1.4148 |
  frz1 vs ctl1 (same data, same start): −0.0022616 bits/token, −98.1 KB. Band for frz1: s 0.71–0.83 → −70…−87 KB;
  with ±0.0005 bits/token of last-iterate noise (ctl1's own +0.00045 shows its size) **−47…−110 KB**. Passes the kill line
  (ΔCE < −0.0005, ΔS < 0). Extrapolated S ≈ 93,251,989 − 79,690 = **93,172,300 (−217 KB vs cmix-neif 2.0)**, basis
  extrapolated (no L1/L3 run of this container). Containers: frz1 sha256 8e232a98…, ctl1 79bc3fb1….
* **The tail does not continue at the floor lr:** ctl1 (+0.00045) did not reproduce e19→e20's −0.00043; the e16→e20
  decline is the cosine lr decay (mult 0.17→0.025), not epochs. Consistent with slot 04's l2x40 (40 epochs no better than
  20 at matched bytes; measured S −58 vs −89 KB for l2x20). No case for "N more epochs at the floor lr".
* Majority-vote alone (maj_k2, no training) was +0.0029 (stride 4); one epoch with the codes held turns that into
  −0.0018: the free weights re-fit around a fixed, non-oscillating set. ΔS ≤ −30 KB ⇒ proposed to the lead (not
  launched): frz2 (continue frz1 one more frozen epoch = replication of the direction, ≈ 1.8 GPU-h), iterative freezing
  (re-freeze codes that flip during frz epochs), then an L1 slope check of the frz1 (or frz2) container.

## 2026-11-24T17:25Z — slot 40 — PRE-REGISTRATION (lead-approved +10 GPU-h): replicate of the freeze result, frz2
* **(1) Independent replicate:** frz1s1 / ctl1s1 = frz1 / ctl1 exactly (start p2l2x20 state, same frozen set
  `freeze_k2.npz`, 1 epoch at lr mult 0.025, size term on) but the epoch-21 article order redrawn from
  `default_rng(1)` (upstream draws every epoch from one `default_rng(0)` stream; `rx7r_freeze.py data_seed`). Strict eval
  of both. **Kill: ΔCE(frz1s1 − ctl1s1) > −0.001** → the freeze gain is not trusted, (3) and (4) are not run. Expected if
  real: ≈ −0.0023 (the seed-0 pair); also report frz1s1 vs p2l2x20 (seed-0: −0.0018).
* **(2) frz2:** frz1 + one more epoch (epoch 22, upstream order) with the same codes frozen; strict eval + export.
  Expected: ≥ 0 further change is possible (ctl1 showed the floor-lr tail is flat/noisy); report as measured.
* Then, only if (1) holds: (3) iterative freezing (codes that flip during frz epochs added to the frozen set, 1–2 epochs)
  and (4) L1 slope check (slot 24 method, 10 % of the stream) of the best frozen container on CPU. No full compress.

## 2026-11-24T17:05Z — slot 38 — full-scale P3 at e4 (job 18457740): KILL. Depth and head pruning closed (NEGATIVE)
* full-P3 (layers 6–7 removed from warm_bf16, the recovery's own plan/seed/data on 4 A100): **e4 1.4421670 vs recovery
  1.4063027, ΔCE +0.0359** (full package, 487.3 M tokens). Pre-registered kill line +0.0245 ⇒ **KILL**. Epoch-mean train
  gaps 0.084 / 0.043 / 0.038 / 0.037 (flattening like slot 28's p768: 0.059 / 0.048 / 0.041 / 0.038).
* Projected e16 with the rungs' e16/e4 ratio 0.71: +0.0255 ⇒ ΔS ≈ **+0.37 MB** (S saved 0.81 MB, cost 1.19 MB); at e4
  itself +0.86 MB. Per byte of S, removing a pair costs more than the width cut: P3 +0.044 bits/token per MB of S
  saved at e4, p768 +0.030.
* The ladder predicted e4 +0.0252 ± 0.0286: the truth is inside the band at ratio 0.70, the same under-prediction as
  the calibrated MLP prune targets (0.71 / 0.79). Applying that /0.75 to the e16 prediction gives +0.17 MB.
* Verdict for the slot: no layer, AttnRes pair, sub-layer or head is redundant enough. Eval0 damage is 17–3,000× the
  break-even; the two least-damaging units heal 11× (L15) and about 25× (P3), and still lose S. GPU total: 2.7 + 3.1 +
  2.7 = **8.5 GPU-h** (cap 15). Note: `docs/notes/38-depth-prune.md`; code `exp/38-depth-prune`.
* 2026-11-24T17:50Z slot 40 job **18459453** (2 A100, ≤ 4 h, slot `s40-rep` → `frz.sh`, env `envs/rep.env`): frz1s1, ctl1s1 (epoch-21 order from default_rng(1); CPU check: first 20 epochs unchanged, 10,892 batches; epoch 21 = 544 batches, new permutation), then frz2 (from frz1's state, upstream order). Charged to the lead's +10 GPU-h.

## 2026-11-24T17:15Z — slot 40 — f16s2 epoch 1 (pre-registered arm): −0.00146 bits/token, prior falsified
* Job 18454312, rx3a's in-run full strict eval at the end of epoch 1 of the 16-epoch plan (lr mult ≈ 0.99):
  **1.4122512** (n 487,298,491) vs p2l2x20 1.4137141 → **ΔCE −0.0014629**. Pre-registered expectation was |ΔCE| ≤ 0.0003:
  wrong. Order-0 code size 3.436411 MB (−0.06 KB) ⇒ ΔS(e1) ≈ −68 KB (container to be exported at e2).
* CPU (`flips.py`, `$HP_WORK/runs/40-fp32/f16s2/flips_p2l2x20_e1.json`): only 33,464 codes changed by ±1 (0.36 %; plus
  192 = one near-dead row's sign flip); median latent move 0.00045 steps (as predicted from the LR integral); 6,248 row
  scales changed in bf16; activation scales ≤ 1.0 % relative. So the gain comes from a few tens of thousands of
  near-boundary flips, all in the gradient's direction (no oscillation at lr 1e-7): a greedy settling of the margin
  that the noisy final QAT epochs never reach. Same mechanism class as frz1 (−0.0018), seen from the other side.

## 2026-11-24T17:25Z — slot 40 — PRE-REGISTRATION: stack arm stk1 (lead-approved; slot budget now +15 GPU-h)
* stk1 = upstream's 07_fp32 stage (rx3a, phase fp32, 16-epoch plan lr 1e-7 → ×1e-8, fresh optimizer, no size term)
  started from **frz1's state** (`frz/frz1/train/state/model.tch`, p2l2x20's grid), stopped after epoch 1 (`fp32fin.sh`,
  env `envs/stk.env`), rx3a's full strict eval at e1, then NP2 export. 4 A100, ≈ 4.4 GPU-h.
* **Rule: additive if ΔCE(stk1) vs p2l2x20 ≤ −0.0025** (frz1 −0.0018, f16s2 e1 −0.0015). Kill as before: ΔS ≥ 0.
* Job **18459653**? — see next line. f16s2 continues to e2 as pre-registered; e2 adds < 0.0003 over e1 ⇒ one epoch enough.
* Correction to the line above: the stack job is **18459648** (account 2026-259, 4 A100, ≤ 3 h, slot `s40-stk`; Slurm's start estimate was 2026-11-25 ~01:50Z, 2026-167 later still). Estimated times in squeue are local CET (UTC+1).

## 2026-11-24T17:35Z — slot 40 — f16s2 done (pre-registered arm): PASSES; e2 adds only −0.00024 over e1
* Job 18454312: 4 A100, 2:19:45 = **9.32 GPU-h** (train 8,211 s incl. compile and two in-run evals). rx3a full strict evals:
  **e1 1.4122512 (ΔCE −0.0014629)**, **e2 1.4120100 (ΔCE −0.0017042)** vs p2l2x20 1.4137141; e1→e2 −0.000241
  (< 0.0003 ⇒ by the lead's rule one epoch is enough). Codes changed e1→e2: 28,948 (0.31 %); order-0 code MB e2 3.436588
  (+0.12 KB). Kill line not hit (ΔCE < −0.0005); container check pending: NP2 exports of e1 and e2, CPU jobs
  18460095 / 18460096.
* NP2 exports (CPU 18460095/96): **e1 3,482,982 B (−120)**, **e2 3,483,154 B (+52)**. ΔS (0.765): **e1 −68.4 KB**
  (band s 0.71–0.83: −63…−74), **e2 −79.3 KB** (−73.6…−86.1). Extrapolated S: e1 93,183,600, e2 93,172,700 (−216 KB vs
  cmix-neif 2.0). Pre-registered kill line not hit: **f16s2 passes**. Recommendation per the lead's rule: one epoch is
  enough (e2's extra −0.00024 is ≈ −11 KB for another 3.7 GPU-h).

## 2026-11-24T18:40Z — slot 45 — M2 (early slice) and the ledger: the mixer is at its bound; mixed precision is the only tractable slack found
* Wide per-bit dump 18.93–25.05 MB (job 18456313; control: 500/500 checkpoints equal 18398061, last differs by the
  1-byte stop flush), analysis 18460041. 16.5 M fresh transformer-live bits (99.3 % of the coded bits). Online chain:
  tf alone 6,820,624 bits → final mixer 6,582,473 (−3.5 %) → SSE −0.01 % → BITLSTM −1.11 % → SEMCACHE end stages
  −0.07 % → final 6,503,993.
* Static hindsight mixers over the final mixer's 24 inputs are **worse** than the online mixer: H1 +0.30 % / +0.37 %
  (in-sample / cross-fitted), H2 (32 sets) +0.19 / +0.28 %, H3 (MLP) +0.20 / +0.35 %. With the final logit as an
  extra input (residual over the whole deployed chain): H1f −0.011 / −0.008 %, H2f −0.009 / +0.011 %, H3f +0.001 /
  −0.008 %. **Pre-registered verdict (< 0.1 %): mixer at its bound, ≈ 7–9 KB of S.** The primary 50–75 MB slice
  (18454882 → 18460057) appends its own entry (job 18460935); the lossmap extension to 75 MB likewise (18455445 → 18460960).
* **Ledger** (docs/notes/45-headroom.md): transformer precision bound −3.2 MB, tractable −0.05…−0.5 MB by
  mixed-precision QAT (emb + head, then early/attention token mixers); capacity −1.3…−3.2 MB at 1.5× if weights were
  free, ≈ 0 at today's 3.0 bits/weight (break-even 1.0–2.7); CPU stack as a whole −2.9 MB over tf alone, improving it
  ≤ tens of KB; mixing ≈ −0.01 MB; markup oracle ≈ −4 KB; run time 5.3 h spare worth ≤ −0.25…−0.45 MB at 48–85 KB/h;
  cache: slot 43 pending. CPU ≈ 80 core-h (incl. the queued 50–75 MB analysis), GPU 1.44 GPU-h.

## 2026-11-24T18:50Z — slot 46 — claim: mixed-precision QAT (board/slots/46-mixed-precision.md)
* Implements slot 45's "Next experiments 1": ±15 on head + embeddings (+ attention layers 3/7/11), ±7 elsewhere,
  5-epoch screen from parent2 (p2l2x20 recipe), real NP2 bytes. Branch exp/46-mixed-precision, worktree $HP_WORK/wt/46.
  Pre-registration follows before any GPU job. GPU cap 25 GPU-h.

## 2026-11-24T18:49Z — slot 46 — PRE-REGISTRATION (before any GPU run): mixed-precision QAT screen, 4 arms × 5 epochs
* **Tooling (CPU, verified):** per-tensor precision map = rx7r's per-row `mixed` grid file, generated by
  `qarm_util.py mixed-map` from regex rules (`MIXED_SPEC` in the arm env; qarm.sh trains, strict-evaluates and exports
  with it). rx7r's scaled-max init gives a ±15 row the step max|row|/15 (one bit finer, same range; the PTQ "+1 bit"
  of slot 45). The C1 rate term models such rows in its id7 pools (as upstream's beehive did). NP2 writer `np2w.py`
  (exp/46-mixed-precision) = upstream np2_container.py + np2_kfix's K cap + **ENC_INT5W (code 11)**: zero-row flag, then
  24 width-context counting trees of 5 bits (v+15), fresh in stream B like the int4 trees; upstream's writer stored such
  tensors as ENC_RAW. Control: p2l2x20's v5 through np2w.py is **byte-identical** to its NP2 container (sha256
  97ed942a…, job 18461089). Synthetic wide states (p2l2x20 with the wide tensors' row scales halved, NOT trained;
  jobs 18461138/39): map B 3,536,923 B (+53,821 B vs p2l2x20 = the cost of one more bit on the 22 wide tensors with no size-term response; ENC_INT5W round trip BIT IDENTICAL, 22 tensors coded INT5W), map C 3,504,662 B (−32,261 B vs B from the ±3 groups' halved codes). The trained arms' size term will move both.
  Engine (C++ loader + wide dense kernels) is being built by a helper on the same branch; its verification is reported
  separately and is a precondition for any deployment, not for the screen.
* **prior_embedding stays ±7** in every arm (sparse nibble site, w+7 in a nibble; a wide sparse kernel is not worth it
  for a screen). "emb" below = embedding.* (token table, last/match tables and projections) + value_embeddings.0–3.
* **Arms** (all: parent2 + its moments, mlp_lift, λ 5.4e-9, SCALE_STEPS 64, cosine_exact over 5 epochs, seed-0 data
  order, 2 A100, account 2026-259, late-binding slots `s46-<arm>`, env files `harness/gpu/qgap/envs/full-<arm>.env`):
  * **m46ctl** — the p2l2x20 recipe at 5 epochs (no matched 5-epoch parent2 control exists; slot 04's qat5 arms are
    from the recovery parent at λ 2.7e-9).
  * **m46a** — emb + head (unembedding) at ±15, the rest ±7.
  * **m46b** — A + the plain attention layers 3/7/11 (q/k/v/o) at ±15. Choice over "KDA token mixers 0–11" from slot 45's
    per-group table: per stored weight the attention layers lose 0.0073–0.0118 bits/token per 100 k weights, the KDA
    mixers 0.0012–0.0037 (3–5× less); they are the only groups after emb/head that pay under BOTH retention
    calibrations (L07 alone ≈ −24 KB at 12.5 %), at a seventh of the weights (295 k vs 2.06 M) of the mixers.
  * **m46c** — B + ±3 on the five lowest-loss MLP-down groups (layers 4/6/7/11/14, 0.00063–0.00097 per 100 k weights;
    983 k weights; ±3 fits the int4 path, so no engine work). Judged against m46b (one knob).
* **Measurement:** each arm's strict fp32 eval (full package, n 487,298,491) + NP2 export with np2w.py (real bytes).
  **ΔS = 0.765·ΔCE·N/8 + 2·ΔC** (46.6 MB of S per bit/token), band s 0.71–0.83, vs m46ctl (m46c also vs m46b).
* **Kill line:** ΔS ≥ −30 KB at 5 epochs vs m46ctl (m46c: ΔS(c − b) ≥ −30 KB kills the ±3 part).
* **Expectations** (slot 45's PTQ +1-bit gains: emb 0.01094 (incl. prior_embedding, so an upper value here), head
  0.00571, attention 3/7/11 ≈ 0.73 × 0.02725 = 0.0199; container cost ≈ +54 KB for B from the synthetic export, ≈ +25 KB for A by weight share; break-even ΔCE ≈ −0.0011 (A) / −0.0023 (B)):
  * A: G_PTQ ≈ 0.0167 → ΔCE −0.0021 at 12.5 % retention, −0.0047 at 28.5 %.
  * B: G_PTQ ≈ 0.0365 → ΔCE −0.0046 at 12.5 %, −0.0104 at 28.5 %.
  * C vs B: ΔC ≈ −70…−110 KB (≈ −0.6…−0.9 bit/weight on 983 k weights); ΔCE cost ≈ (0.12–0.29) × 3 × 0.0079 ≈
    +0.003…+0.007. Prior: ΔS(c − b) between −50 and +130 KB; no strong expectation.
* **Retention question (12.5 % vs 28.5 %):** r = −ΔCE(arm − ctl) / G_PTQ(arm's groups). For B the two hypotheses
  predict ΔCE −0.0046 vs −0.0104, 0.006 apart, ≈ 12× the 20-epoch run-to-run noise (0.0005); A separates them by
  0.0026. So r is measured to about ±0.03 (A) / ±0.015 (B) at 5 epochs. Caveat stated in advance: this is the
  5-epoch retention; at 20 epochs the ±7 control closes more of its gap, so r(20) ≤ r(5) is expected, and the
  20-epoch ΔS is extrapolated by r(5) × (20-epoch gap / 5-epoch gap) unless a 20-epoch arm is run.
* **Watcher:** WATCH_REF = p2l2x20 (same parent, start and data order; the 5-epoch cosine is within 2 % of the
  20-epoch one up to step 256, and decays faster later, so later loss is lower than the reference). Alarm mode.
  No own_gates: A/B start better than the ±7 grid; C's ±3 groups start ≈ +0.02 nats worse (PTQ estimate), below
  EARLY_LOSS 0.10. Size proxy expected 1.01–1.08 × reference (inside 0.75–1.33).
* **Budget:** 4 × (2 A100 × ≈ 2.8 h) ≈ 22.4 GPU-h of the 25 cap. If an arm passes, the 20-epoch confirmation
  (≈ 20 GPU-h per arm) is proposed to the lead, not launched.
* 2026-11-24 slot 46 jobs (account 2026-259, 2 A100 each, ≤ 4 h, late-binding slots `s46-<arm>` → `qgap/qarm.sh`):
  **18461198 m46ctl, 18461199 m46a, 18461200 m46b, 18461201 m46c**. Slurm's start estimate ≈ 2026-11-25 03:00Z
  (2026-167's estimate was later still, so 259 is kept). CPU: writer tests 18461089 (ctl identity), 18461138/39
  (synthetic B/C exports); 18461090/91/92/93 cancelled by me (wrong map / writer default), ≈ 0.5 core-h in all.

## 2026-11-24T19:55Z — slot 44 — RESULT: ladder screen of ideas 5, 6, 9, 10 (docs/notes/44-ladder-arch.md)
* Job **18457305** (4 A100, 16:49–20:38 local = 15:49–19:38Z, 3:49): all 21 arm-rungs exited 0. Watcher: only soft
  `rank_check_missing` events (the snapshot watcher of this branch predates the parent-directory `watch.single_rank`
  rule), no hard or gate33 stop. Prediction: `exp/44-ladder-arch:harness/slot44/fit44.py` →
  `$HP_WORK/runs/44-ladder/fit44.{out,json}`.
* Gaps arm − reference (bits/token, primary epoch), k40 / k20 / k10 → ln-N prediction ± 2 SE → ΔS (r = 1, with
  bytes and time) → pre-registered verdict:
  * **sel** e16: −0.0067 / −0.0057 / −0.0020 → +0.0060 ± 0.0066 → +0.29 MB [−0.02, +0.61] → **KILL** (the gain
    shrinks with size).
  * **vmr** e16: −0.0000 / +0.0002 / −0.0004 → −0.0009 ± 0.0023 → +0.00 [−0.12, +0.12] → not killed (band only);
    **null** at every rung and epoch.
  * **tk − uk** e28: +0.0226 / +0.0257 / +0.0246 → +0.0287 ± 0.0114 (break-even +0.0191) → +0.45 [−0.08, +0.98]
    → **KILL**.
  * **adm** e16: −0.0055 / −0.0065 / +0.0145 → +0.047 ± 0.056 → +2.19 [−0.41, +4.80] → not killed (band only;
    wrong sign only at k10); harmful at the top rung, dead as configured.
  * **wd4** e16: +0.0063 / +0.0125 / +0.0314 → +0.074 ± 0.031 → +3.46 [+2.02, +4.89] → **KILL**.
  * **wd0** e16: −0.0011 / −0.0024 / −0.0064 → **−0.0152 ± 0.0067 → −0.71 MB [−1.02, −0.40]** (r = 0.2: −0.14) →
    **PASS**.
* Caveat on wd0 (post hoc, not pre-registered): rung step counts grow with N (110 / 221 / 444 steps per epoch,
  full 545), and decay acts per step. A fit on ln(steps), read at the full 8,720 steps, gives −0.0067
  (−0.31 MB at r = 1). Band to quote: −0.3 … −0.7 MB at r ≈ 1 (used inside QAT), −0.06 … −0.14 MB at r = 0.2.
* **Proposal to the lead:** one full-scale QAT arm with p2l2x20's recipe and Muon wd 0, against p2l2x20 (≈ 36 GPU-h;
  or a 5-epoch screen in idea 7's shared-control batch). Close ideas 5, 6, 9 and 10a (α = 5).
* GPU total ≈ 15.8 GPU-h of 20: smokes 0.48, main 0.04, main2 15.25.

## 2026-11-24T20:30Z — lead — slot 44 accepted; chart value of the wd-0 point set to the conservative read
* The ladder screens bf16 fine-tunes; neither QAT retention (slot 04: ≈ 20 % for parent gains) nor the effect of
  undecayed weights on int4 code sizes is visible to it. The attempts row 44-wd0 is therefore charted at the
  step-axis fit (−0.31 MB) and labelled "bf16 ladder only, QAT untested"; slot 44's r = 1 reading (−0.71 MB) stays in
  its note and scoreboard row. Next: a wd-0 arm inside slot 46's 5-epoch QAT batch, sharing its control.

## 2026-11-24T19:44Z — slot 46 — PRE-REGISTRATION (lead request, before its GPU run): arm m46wd0, Muon weight decay 0 in QAT
* **Does QAT apply Muon weight decay? Yes.** rx7r.py builds MuonConfig(weight_decay=0.1) for the QAT phase (hard-coded,
  ~l.386) and fastmuon.FastMuon.step applies it decoupled as p *= 1 − lr·wd on every Muon (block-matrix) parameter, lr =
  the scheduled group lr (base 5e-4). Integral over a 5-epoch cosine 1→0.025 (2,723 steps): Σ lr·wd ≈ 0.070, i.e. the
  block matrices shrink ≈ 6.7 % vs no decay; over p2l2x20's 20 epochs ≈ 0.28 (≈ 24 %). So the 5-epoch screen sees about
  a quarter of the 20-epoch decay. AdamW groups (embeddings, head, prior, scales; wd 0.01) are unchanged in the arm.
* **Arm m46wd0** = m46ctl with Muon wd 0 (env `full-m46wd0.env`, MUON_WD=0): trainer run through `qgap/rx7r_wd.py`, which
  sets group["weight_decay"]=0 before every FastMuon step (carried/resumed optimizer states restore 0.1 in param_groups,
  so the override is per step). CPU check: one FastMuon step with zero grad: wd 0.1 → p×0.95 at lr 0.5, wd 0 → p
  unchanged. Grid ±7 everywhere, no mixed precision; shares m46ctl as control.
* **Measurement / kill line:** as the other slot-46 arms: strict eval + real NP2 bytes, ΔS = 0.765·ΔCE·N/8 + 2·ΔC vs
  m46ctl; **kill ΔS ≥ −30 KB at 5 epochs.** Per-epoch tracking (lead request): NP2 export of every milestone e1–e5 of
  m46wd0 and m46ctl (CPU), plus the sidecar's per-epoch occupancy/order-0 code entropy, to see whether undecayed
  weights cost more bits as QAT proceeds.
* **Expectation:** slot 44's bf16 prediction −0.0152 ± 0.0067 is for 16 bf16 epochs at full scale; here 5 QAT epochs
  carry ≈ 1/4 of the decay integral, from a parent trained with decay. Prior: ΔCE −0.001…−0.004, ΔC 0…+40 KB (larger
  codes / fewer zeros without shrinkage; the size term pushes back), ΔS between ≈ −150 and +80 KB. If it passes at 5
  epochs, the 20-epoch effect is expected larger in both CE and bytes (4× the decay integral).
* Watcher: WATCH_REF p2l2x20, no own_gates (start state identical to m46ctl's). Budget: +5.6 GPU-h → slot total
  ≈ 28 of 33 GPU-h.
* 19:44Z slot 46 job **18461967**: m46wd0 (2 A100, ≤ 4 h, account 2026-259, slot `s46-m46wd0`).

## 2026-11-24T20:05Z — slot 40 — replicate HOLDS; frz2; stk1 additive (by the pre-registered rule); PRE-REG iterative freezing
* Job 18459453 (2 A100, 2:32:17 = 5.07 GPU-h), strict full evals (n 487,298,491):
  | arm | start | epoch order | strict bits/token | ΔCE vs p2l2x20 |
  |---|---|---|---:|---:|
  | frz1 (earlier) | p2l2x20 | seed 0 | 1.4119056 | −0.0018085 |
  | ctl1 (earlier) | p2l2x20 | seed 0 | 1.4141672 | +0.0004531 |
  | **frz1s1** | p2l2x20 | default_rng(1) | **1.4118406** | **−0.0018735** |
  | **ctl1s1** | p2l2x20 | default_rng(1) | 1.4143327 | +0.0006186 |
  | **frz2** | frz1 | seed 0 (epoch 22) | **1.4114459** | **−0.0022683** |
  **Replicate: ΔCE(frz1s1 − ctl1s1) = −0.0024921** (seed 0: −0.0022616) ⇒ passes the kill line (> −0.001 would kill).
  frz1 vs frz1s1 differ by 0.000065: the freeze result is not run noise. The unfrozen floor-lr epoch is worse in both
  seeds (+0.00045, +0.00062). frz2 adds −0.00046 over frz1.
* Job 18459648 (4 A100, 1:15:12 = 5.01 GPU-h): **stk1** = 07_fp32 stage epoch 1 from frz1: **1.4111938, ΔCE −0.0025203**
  ⇒ additive by the pre-registered rule (≤ −0.0025), but only just: on top of frz1 the stage adds −0.00071, half of its
  −0.00146 on p2l2x20. Exports of frz1s1, ctl1s1, frz2, stk1: CPU jobs 18462086–89.
* **PRE-REGISTRATION (3) iterative freezing** (lead-approved, runs because (1) held): from frz2, 1 epoch (epoch 23, upstream
  order, lr mult 0.025, size term on): **frzI** = k2 set + the **86,824** codes that flipped in BOTH frz epochs (e20→frz1
  and frz1→frz2; `freeze_spec.py` on e20/frz1/frz2, frozen at their frz2 value; union `freeze_iter.npz`, 1,157,761 codes)
  vs **frz3** = k2 set only (its control). Kill: ΔCE(frzI − frz3) > −0.0005. Job below; ≈ 3.4 GPU-h (2 A100).
* NP2 exports (CPU 18462086–89) and ΔS vs p2l2x20 (0.765; band s 0.71–0.83):
  | arm | container B | ΔC | ΔS | band | S (extrapolated) |
  |---|---:|---:|---:|---|---:|
  | frz1s1 | 3,485,345 | +2,243 | −82.8 KB | −76.5…−89.7 | 93,169,200 |
  | ctl1s1 | 3,482,470 | −632 | +27.6 KB | +25.5…+29.9 | 93,279,600 |
  | frz2 | 3,487,616 | +4,514 | −96.7 KB | −89.1…−104.9 | 93,155,300 |
  | **stk1** | 3,485,404 | +2,302 | **−112.8 KB** | −104.4…−122.0 | **93,139,200** (−250 KB vs cmix-neif 2.0) |
  Freezing costs a little container (+2.2–4.5 KB: frozen codes no longer follow the size term).
* **(4) L1 slope check of stk1** (best container, slot 24 method): build 18462318 (`ltbuild.sbatch` of exp/04-loader with
  SRC = exp/24-build@4249601, `-DL1_HARNESS=1 -DL1_DUMP=1 -DFX_WEIGHTS_FNV=<stk1>`, builds/40-d-stk1), run 18462319
  (`l1run.sbatch` of exp/24-build, 2 cores, STOP_BYTES 49,605,930 = p2l2x20's dump 18398061), out `$HP_RUNS/40-slope/`;
  then `l1_slope.py` against the p2l2x20 and ship dumps. ≈ 15 core-h.

## 2026-11-24T22:36Z — slot 45 — M1 loss map extended to p2l2x20 49.6–75.2 MB (automatic entry; full table in /proj/assert-berzelius/users/x_andaf/hutter-prize-work/runs/45-headroom/lossmap2.report.txt)
### articles — p2l2x20, range 49.6-75.2 (25.55 MB of stream, final 4766221 B, 1.4921 bits/B; tf alone 1.5475)
| class | bytes % | final bits % | bits/B final | tf | fxcm | PPMd | CM gain tf-final (bits/B) | share of CM gain | bytes final<tf % | best single expert tf/fx/pp % |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| page head/comment lines | 0.98 | 0.71 | 1.086 | 1.193 | 1.371 | 1.942 | 0.107 | 1.9 % | 44.8 | 72/20/8 |
| non-English: Unicode | 1.94 | 0.90 | 0.695 | 0.730 | 1.055 | 1.389 | 0.035 | 1.2 % | 37.2 | 80/14/6 |
| non-English: interlang links | 2.08 | 1.42 | 1.017 | 1.078 | 1.480 | 2.413 | 0.062 | 2.3 % | 51.6 | 71/21/8 |
| tables | 1.60 | 0.95 | 0.881 | 0.944 | 1.153 | 1.971 | 0.064 | 1.8 % | 53.7 | 69/24/6 |
| templates/infobox | 5.39 | 2.56 | 0.709 | 0.764 | 0.950 | 1.703 | 0.055 | 5.4 % | 55.7 | 72/22/6 |
| links | 21.30 | 19.01 | 1.332 | 1.420 | 1.735 | 2.536 | 0.088 | 33.9 % | 55.8 | 66/26/9 |
| numbers/dates/IDs | 1.28 | 1.82 | 2.124 | 2.170 | 2.683 | 3.594 | 0.046 | 1.1 % | 52.9 | 65/24/12 |
| rare/unknown words (spelled) | 7.39 | 7.24 | 1.463 | 1.561 | 1.876 | 2.807 | 0.098 | 13.0 % | 58.1 | 66/26/8 |
| wiki markup | 4.04 | 2.01 | 0.742 | 0.764 | 1.056 | 1.971 | 0.022 | 1.6 % | 48.6 | 76/18/6 |
| prose | 54.00 | 63.38 | 1.751 | 1.790 | 2.323 | 2.962 | 0.039 | 37.8 % | 51.1 | 70/20/10 |
| **all** | 100 | 100 | 1.492 | 1.548 | 1.974 | 2.692 | 0.055 | 100 % | 52.5 | 69/22/9 |

### articles — ship, range 18.9-49.6 (30.67 MB of stream, final 5043312 B, 1.3154 bits/B; tf alone 1.3604)
| class | bytes % | final bits % | bits/B final | tf | fxcm | PPMd | CM gain tf-final (bits/B) | share of CM gain | bytes final<tf % | best single expert tf/fx/pp % |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| page head/comment lines | 0.83 | 0.69 | 1.090 | 1.181 | 1.400 | 1.923 | 0.092 | 1.7 % | 45.1 | 73/19/7 |
| non-English: Unicode | 0.93 | 0.48 | 0.687 | 0.712 | 1.113 | 1.481 | 0.025 | 0.5 % | 35.8 | 83/12/5 |
| non-English: interlang links | 1.02 | 0.63 | 0.806 | 0.856 | 1.197 | 2.048 | 0.050 | 1.1 % | 52.1 | 73/19/8 |
| tables | 4.18 | 1.74 | 0.548 | 0.592 | 0.728 | 1.321 | 0.044 | 4.1 % | 51.1 | 75/20/5 |
| templates/infobox | 5.63 | 3.21 | 0.749 | 0.790 | 1.030 | 1.658 | 0.041 | 5.1 % | 53.5 | 74/20/6 |
| links | 25.75 | 22.19 | 1.133 | 1.201 | 1.466 | 2.096 | 0.068 | 38.9 % | 53.9 | 68/24/8 |
| numbers/dates/IDs | 1.58 | 2.00 | 1.663 | 1.688 | 2.110 | 2.899 | 0.025 | 0.9 % | 50.8 | 69/20/11 |
| rare/unknown words (spelled) | 4.77 | 5.71 | 1.576 | 1.668 | 2.001 | 2.765 | 0.091 | 9.7 % | 55.5 | 68/23/9 |
| wiki markup | 4.82 | 2.10 | 0.572 | 0.589 | 0.865 | 1.688 | 0.017 | 1.9 % | 49.6 | 77/18/5 |
| prose | 50.49 | 61.26 | 1.596 | 1.628 | 2.152 | 2.737 | 0.032 | 36.1 % | 51.1 | 71/20/9 |
| **all** | 100 | 100 | 1.315 | 1.360 | 1.757 | 2.380 | 0.045 | 100 % | 51.9 | 71/21/8 |
* Control: the wide build per-byte dump equals job 18398061 over all 49,605,930 records.

## 2026-11-25T01:00Z — slot 40 — iterative freezing KILLED; L1 slope of stk1 = 0.51 (not 0.765): stk1 ≈ −74 KB
* Job 18462119 (2 A100, 1:45:03 = 3.50 GPU-h), from frz2, epoch 23: **frzI** (k2 + 86,824 codes that flipped in both
  frz epochs) 1.4115417 vs **frz3** (k2 only) 1.4113659: **frzI − frz3 = +0.00018 > −0.0005 ⇒ killed** (pre-registered).
  frz3 vs frz2 −0.00008: the frozen continuation has saturated (frz1 −0.00181, frz2 −0.00227, frz3 −0.00235 vs
  p2l2x20). Order-0 code bytes: frz3 +5.1 KB, frzI +5.9 KB vs p2l2x20 (not exported).
* **L1 (4): stk1 container, 10 % prefix** (build 18462318, run 18462319: 2 cores, 4:37 h, out
  `$HP_RUNS/40-slope/40-d-stk1/`, analysis `l1_slope.py`/`l1_slope_report.py` of exp/24-proxy-slope →
  `$HP_RUNS/40-slope/analysis/stk1_vs_p2l2x20.json`), reference = p2l2x20's dump 18398061 (same stop, 49,605,931
  records, stream mismatch 0; Δfxcm +14.9 B, ΔPPMd 0, Δfinal on tf-off bytes 0):
  * **measured coder output on the prefix: 8,328,073 vs 8,333,072 B = −4,999 B**; transformer alone −9,447 B.
  * **slope (articles, live): s = 0.512 [95 % CI 0.476, 0.547]**, 10-MB sub-ranges 0.547 / 0.497 / 0.493; redirects
    0.62; prose 0.53, structure 0.46. d tf/token in articles −0.00228 (0.90 of the full-package ΔCE).
  * Why lower than 0.765: the gain sits on bytes the transformer finds hard (> 4 bits: −20.1 KB of Δtf) where fxcm is
    best-but-unsure (s 0.23–0.38 there); on easy bytes the new model is slightly worse (+2.6 / +6.8 KB of Δtf). The
    re-settled codes trade small losses on confident bytes for gains on surprising ones, and the mix absorbs most of
    the latter. Slot 24's slopes came from *worse* models (s 0.73–0.79) plus one better (l1x20, 0.85): an improvement
    of this kind passes through much less.
  * **Re-extrapolated stk1: ΔS = 0.512 · −0.0025203 · N/8 + 2 · 2,302 = −74.0 KB** (CI −68.5…−79.4; with slot 24's
    ±0.06 systematic for the unmeasured 90 %: −64…−83 KB). **S ≈ 93,178,000 (−211 KB vs cmix-neif 2.0), extrapolated.**
    With the same slope the other arms shrink alike (f16s2 e2 ≈ −53, frz1 ≈ −52, frz2 ≈ −62 KB) — inference, not measured.
* Recommendation: ΔS ≤ −30 KB holds after the measured slope ⇒ an L3 full compress of the stk1 container is warranted
  (lead's call). For anything else from this family, score with s ≈ 0.5, not 0.765.

## 2026-11-25T02:30Z — lead — slot 40 accepted; full L3 run of stk1 queued
* Slot 40 final (docs/notes/40-fp32-finish.md): stk1 = frz1 + 1 epoch of upstream's 07_fp32 stage, −0.0025203 bits/token,
  container 3,485,404 B (sha256 9f2a7d60…). Its own L1 slope is 0.512 (not 0.765), so ΔS ≈ −74 KB vs p2l2x20
  (band −64…−83), S ≈ 93,178,000 extrapolated. Iterative freezing killed. Slot GPU total 28.3 GPU-h.
* Lesson for every later candidate: gains concentrated on hard bytes pass through less; score with a measured L1 slope,
  or s ≈ 0.5 for this family, not 0.765.
* Queued on berzelius-2026-259 (CPU only), slot 24's recipe (exp/04-loader@65df74e, `ltbuild.sbatch` with DEFS empty,
  `fullrun.sbatch`): release build 18466353 (`builds/40-rel-stk1`) → compress 18466354 (`runs/40-stk1-compress`)
  → decompress 18466355 (`runs/40-stk1-decompress`, round trip vs enwik9 sha256). ≈ 55 h each, result ≈ Nov 29.
* Why now, not after the combined candidate: it needs no GPU, it turns an extrapolation into a verified entry, and it
  measures the 0.512 slope at full scale. The combined candidate (slot 46 mixed precision / wd 0 + slot 42 CPU port)
  gets its own full run later.

## 2026-11-25T02:45Z — lead — slots 47 and 48 started (review ideas 3 and 8)
* Slot 47: the coder's fast-weight head. First a better online rule (decay, κ schedule; CPU replay), then train the
  transformer through the head if the chunked update keeps ≥ 50 % of its value. ≤ 80 core-h, ≤ 12 GPU-h.
* Slot 48: cheaper int4 weight coding. Transform-coding audit, then dependent (trellis) quantisation vs scalar at
  matched bytes (PTQ), then bits-back coding of near-tie codes. ≤ 40 core-h, ≤ 10 GPU-h.
* Both briefs say to score CE changes at slope 0.765 and 0.5, or to measure at the coder.

## 2026-11-25T03:30Z — slot 48 — claimed; PRE-REGISTRATION step 1 (transform-coding audit, CPU)
* Claim: board/slots/48-weight-coding.md (lit-review weightcoding ideas 1, 2, 4). Branch exp/48-weight-coding.
* Step 1: `harness/slot48/tc_audit.py` on p2l2x20 codes and on parent2 (rows / RMS), all 155 int4 matrices, both sides
  (transform mixing inputs within a row; mixing output channels). Gains reported as 0.5·log2 G: AM/GM of eig (the review's
  definition, generous), GM(diag)/GM(eig) (entropy-coded, the real gain over one step per row), 2-fold cross-validated,
  fixed DCT (no basis), a shuffled-entries null, and K-FAC-A-weighted (slot 31 factors, p2l2x20).
* Net = gain − 0.10 b/w − basis (8 bit × d(d−1)/2 per tensor). **Kill: weighted-mean net < 0.05 b/w** (on the review's
  AM/GM definition; if even that fails the idea is dead). Prediction: net ≤ 0 everywhere; in-sample gain ≈ the shuffled
  null (Marchenko–Pastur spread), cv gain ≤ 0.03 b/w, DCT ≈ 0 (slot 03: codes locally i.i.d.; slot 23: no gain
  beyond space filling). ≈ 0.1 core-h.

## 2026-11-25T01:05Z — slot 47 — claimed; PRE-REGISTRATION (FW head: rule upgrade, chunked-update survival)
* Claim: board/slots/47-fw-head.md (lit-review nncompress ideas 1, 2). Branch exp/47-fw-head (from exp/24-build, so
  every arm can also run as an L1 coder prefix run). Code: `harness/fwhead/` (fwrep.cpp = C++ replay of the engine's
  fw_apply / fw_head / fw_update with the arms as switches; cap2rec.py; l1run47.sbatch) and an engine switch `FW47`
  in model_opt.cpp (unset = the baseline arithmetic; output-neutral check below).
* **Replay check first** (before any arm is read): the slot-47 build dumps the engine's own FW-head inputs and
  p_fw[y] for the first 10^6 updates of a p2l2x20 L1 run (job 18466446 build); fwrep replays them. Pass: mean
  |Δ ln p_fw| ≤ 1e-3 and CE(engine) − CE(replay) ≤ 1e-4 bits/token. The same run's coder checkpoints must equal slot
  24's p2l2x20 control (18398061) byte for byte (dump-only FW47 = neutral).
* Proxy (as slot 07, kill line of the note): static best mixture CE(a·p_main + (1−a)·p_fw) on the A19 / B150 captures
  (shipped model, dW from 0, first 20 % of each slice not scored), arm minus baseline rule. Head value today ≈ 0.005.
* **Idea 2 arms** (a) lazy global decay dg ∈ {1e-6, 1e-5, 1e-4}/update; (b) column decay toward dW = 0 at read,
  dcm 1 (rate dc·√v_j/msd per update, Krause RMS-norm prior) and dcm 2 (dc per read); (c) κ floor kf ∈ {0.75, 1, 2,
  3}e-3 (today 1.5e-3), then the best decay × best kf. **Prediction: best arm −0.0001 to −0.0002 bits/token, i.e.
  the kill line (−0.0003 on both slices) is hit (P(pass) ≈ 0.2)**: ex-girlfriend's own head screens moved ≤ 156 B
  per 20 MB, and constant-κ NLMS already forgets by overwriting.
  If an arm passes: L1 coder run of that arm vs the p2l2x20 control to 10 %; ΔS extrapolated by FW-update count
  (prefix → full stream); kill there if > −14 KB or if it adds > 0.3 h (instruction count vs control).
* **Idea 1, step 1**: same replay with the updates of b = 16 / 64 / 256 consecutive rows applied together at the
  chunk end (prediction and gradient at the chunk-start dW). Survival = head value (CE_main − mix CE) at b / at b = 1.
  **Prediction: b = 16 ≈ 0.9, b = 64 ≈ 0.7, b = 256 ≈ 0.4.** Kill (note's line 1): < 0.5 at b = 64 and no affordable
  exact sequential form. Only if it passes: a 2–4 GPU-h ladder fine-tune (A plain CE, B + β·mix-CE), kill lines 2, 3
  of the note.

## 2026-11-25T01:35Z — slot 48 — step 1 RESULT: transform coding KILLED (plain); PRE-REGISTRATION step 2 (DQ vs ECSQ, PTQ)
* (Correction: my claim entry above is stamped 03:30Z; it was written at ≈ 00:50Z UTC.)
* **Step 1** (jobs 18466409, 18466435; 4 cores × < 2 min; `harness/slot48/tc_audit.py` → `$HP_RUNS/48-wcode/tc_audit2.json`),
  155 int4 matrices, sides with ≥ as many samples as dimensions (61 % of weights per side). Weighted means, b/w:

  | model / side | AM/GM | shuffled null | excess | 2-fold cv | DCT | basis | **net (review formula)** |
  |---|---:|---:|---:|---:|---:|---:|---:|
  | p2l2x20 codes, mix inputs | 0.399 | 0.324 | 0.075 | 0.020 | 0.005 | 2.00 | **−1.70** |
  | p2l2x20 codes, mix outputs | 0.412 | 0.321 | 0.091 | 0.012 | −0.011 | 1.99 | **−1.68** |
  | parent2, mix inputs | 0.437 | 0.323 | 0.114 | 0.026 | 0.008 | 2.00 | **−1.66** |
  | parent2, mix outputs | 0.448 | 0.321 | 0.127 | 0.023 | −0.011 | 1.99 | **−1.64** |

  Best single tensor (parent2 `embedding.last_table`): +0.008 in-sample, −0.07 cv. **Kill line (net < 0.05 b/w): killed on
  every tensor family.** As predicted: 80 % of the in-sample gain is sample-covariance spread (the null), cv ≤ 0.026, DCT ≈ 0.
* Not part of the kill, recorded for others: under the K-FAC input-covariance metric (slot 31, 148 layers) the optimal
  transform would save **1.46 b/w** at 3 b/w (Gaussian reverse water-filling) — the inputs are strongly anisotropic. It is
  not reachable at equal function with int4 kernels: the codes would live in a rotated basis and every layer input would
  need a float d×d transform at run time (est. +10–20 h at all 192-wide sites). Per-input-column steps alone (high rate,
  K-FAC diagonal): 0.118 b/w (PTQ upper bound; would need a per-channel gain at each norm and QAT).
* **Step 2 pre-registration.** `harness/slot48/dq48.py`: PTQ of bf16 parent2 by RDO with the K-FAC diagonal as distortion
  weight; per-row bf16 step = α × per-row MSE step; levels stay integers in [−7, 7] (int4 kernels unchanged).
  Arms: ecsq (15-level symbol, per-tensor adaptive KT rate) vs dq4 (VVC table) and dq8 (best of 56 recursive 8-state
  machines on a Laplacian source: next = ((p ⊕ h(s)) << 2) | (s >> 1), h = bits {0,1}, quantiser = bits {1,2}),
  symbols coded with per-(tensor, state) adaptive KT contexts. Grid over α and λ on CPU (predicted K-FAC loss vs rate),
  then 6–10 points on the GPU (qeval48 = slot 45's evaluator + weight override; s33-k40 stride 2, 6.29 M scored
  tokens, ≈ 20 s each; ≤ 0.5 GPU-h) with float and RTN controls.
* **Kill:** DQ < 0.003 bits/token better than ECSQ at equal bytes (interpolated CE vs coded bytes), or odd levels refill
  with no rate gain. **Prediction: killed.** On a unit Laplacian (job 18466454) both trellises gain ≈ 0.8 dB granularly
  but the 15-level clamp halves DQ's range at a given rate: at 2.6 b/w dq4/dq8 are 0.27/0.25 b/w *worse* than ECSQ, and
  DQ cannot reach 3 b/w without clipping. I expect the same on the real weights (p2l2x20 already piles 3.9 % of codes at
  ±7).

## 2026-11-25T01:40Z — slot 46 — RESULTS: ±15 killed at s = 0.5 (A −7.6, B −1.1 KB); ±3 on low-loss MLP-down passes (−115 KB); wd0 killed (−26 KB); retention ≈ 10–13 %
* Jobs 18461198/199/200/201/967 (2 A100 each, 2:54–2:56 h, COMPLETED, no watcher alarms; rx7r_wd log: "Muon weight_decay
  forced to 0"). Exports (CPU, np2w.py) 18466337–41 (finals), 18466342–49 (m46ctl/m46wd0 milestones e1–e4); every
  export read back BIT IDENTICAL; m46a has 10 and m46b/c 22 ENC_INT5W tensors.
* Strict bits/tok and NP2 bytes: ctl 1.400632 / 4,306,517; A 1.398434 / 4,336,162; B 1.397112 / 4,359,551;
  C 1.401404 / 4,236,703; wd0 1.399282 / 4,313,964.
* ΔS vs m46ctl, s = 0.5 (0.765): **A −7.6 (−43.1) KB → KILL; B −1.1 (−57.9) → KILL; C −116.1 (−103.6) → pass;
  C − B (the ±3 part) −115.0 (−45.7) → pass; wd0 −26.2 (−48.0) → KILL** (lead's rule: kill line −30 KB at s = 0.5).
* Retention of the PTQ +1-bit gain: A ≥ 13 %, B 9.6 %. The 12.5 % calibration holds, 28.5 % is falsified. Gaps are flat from
  epoch 2 to 5 (B −0.0041 → −0.0031 train bits).
* wd0 per epoch: NP2 +2,875 / +5,808 / +5,188 / +6,228 / +7,447 B vs ctl (e1–e5), train −0.0008 … −0.0016 bits.
* Caveat on C: at s = 0.5 any CE-for-bytes trade gains (p2l26x re-scored at 0.5: −99 KB vs p2l2x20). C must be compared
  with a λ step at 20 epochs before it counts as a precision-map win. Size term not converged at 5 epochs (ctl 4.31 MB vs
  p2l2x20 3.48 MB).
* Engine: ENC_INT5W loader + wide dense kernels (exact int32 flush); p2l2x20 prefix encode byte-identical to slot 04's
  18387767; synthetic ±15 round trip exact (CPU 18461171/193/178/179/194/195/196, helper). Trained-container runs pending.
* GPU total slot 46: **29.3 GPU-h** (cap 33). Note: docs/notes/46-mixed-precision.md. No 20-epoch or combined run launched.

## 2026-11-25T03:10Z — lead — slot 46 screen accepted; one 20-epoch ±3 MLP-down arm approved
* ±15 on head/embeddings/attention: killed at s = 0.5 (A −7.6, B −1.1 KB); retention of the PTQ +1-bit gain only 10–13 %.
  wd0: −26 KB at s = 0.5, killed (marginal). ±3 on MLP-down L4/6/7/11/14: −115 KB (s 0.5) / −46 KB (s 0.765), passes.
* Slope convention from now on: CE *gains* are scored at both 0.765 and 0.5 (slot 40 measured 0.512 on a hard-byte gain);
  CE *losses* at 0.765 (slot 24 measured 0.73–0.79 on worse models). Under this the λ-only control is answered by the
  existing λ series, so it is not run.
* Approved: one 20-epoch arm, p2l2x20 recipe + ±3 MLP-down (+25 GPU-h to slot 46), then strict CE, container and an L1
  10 % slope run. GPU used in the last 7 days ≈ 672 GPU-h (sacct), under the 750 soft cap.

## 2026-11-25T01:05Z — slot 46 — PRE-REGISTRATION (lead-approved, before the GPU job): 20-epoch arm m46d3x20 = p2l2x20 + ±3 on MLP-down L4/6/7/11/14
* (Correction: the slot-46 RESULTS entry above is stamped 01:40Z; it was written ≈ 00:55–01:00Z.)
* **Arm m46d3x20:** p2l2x20's recipe exactly (parent2 + moments, λ 5.4e-9, 20 epochs, SCALE_STEPS 64, 2 A100, same data
  order), except `MIXED_SPEC='^blocks\.(4|6|7|11|14)\.mlp\.down\.=3'`: the 983,040 weights of those five MLP-down
  tensors on ±3 (rx7r per-row grid, scaled-max init max|row|/3), everything else ±7, no ±15. ±3 codes go through the
  existing int4 paths (NP2 INT4W, sparse nibble kernels), so no engine change is needed. Env `full-m46d3x20.env`, slot
  `s46-m46d3x20`, WATCH_REF p2l2x20 (same length; the ±3 groups start ≈ +0.01–0.02 nats worse, below the gates).
* **Scoring (lead's rule):** ΔS vs p2l2x20 (strict 1.413714, NP2 3,483,102 B) = s·ΔCE·N/8 + 2·ΔC with real NP2 bytes
  (np2w.py). A CE loss is scored at s = 0.765 only (slot 24: worse models pass 0.73–0.79 through); a CE gain at 0.765
  and 0.5. **Kill: ΔS > −30 KB at s = 0.765.**
* **Prediction:** at 5 epochs the ±3 part (C − B) was ΔCE +0.0043, ΔC −123 KB → −46 KB at 0.765. At 20 epochs the
  ±7 control compresses those groups further: p2l2x20 stores them at 341 KB for 983 k weights, 2.78 bits/weight, so the
  byte saving should shrink. The CE cost may also shrink with longer QAT. Central ΔC −70 … −110 KB, ΔCE +0.0025 … +0.0045;
  ΔS(0.765) between ≈ −100 and +60 KB, central ≈ −30 KB. This is a coin flip on the kill line.
* **After it finishes:** (1) strict CE + NP2 container; (2) L1 10 % prefix slope run against p2l2x20's dump (slot 40's stk1
  procedure: ltbuild with the container's fingerprint, dump run to 49,605,930 B, analysis as in $HP_RUNS/40-slope/).
* **Budget:** ≈ 2 A100 × 10 h ≈ 20 GPU-h of the lead's +25 (slot total cap 58; used 29.3).
* 01:05Z slot 46 job **18466519**: m46d3x20 (2 A100, ≤ 13 h, account 2026-259; Slurm's estimate ≈ 11:30Z, 2026-167's ≈ 17:00Z).
* Slot 46 correction (lead's scoring rule): CE losses are scored at s = 0.765 only. m46c vs m46ctl = −103.6 KB, its ±3 part
  (m46c − m46b) = −45.7 KB (band −29…−60); the earlier "−116 / −115 KB at s = 0.5" figures are withdrawn. Note, attempts and
  scoreboard rows updated.

## 2026-11-25T01:07Z — slot 48 — PRE-REGISTRATION step 3 (bits-back coding of near-tie codes, p2l2x20)
* (Clock correction: my two entries above are stamped 03:30Z and 01:35Z; they were written at ≈ 00:50Z and ≈ 01:05Z.)
* GPU 1 (`harness/slot48/grad48.py`, 2 A100, ≈ 1.5–2.5 GPU-h; smoke test on s33-k40 first, job 18466531): exact
  gradient of the summed package loss w.r.t. the deployed weights q·s of p2l2x20 over the **whole package**, kept as
  g_all and g_4 (micro-batch groups with index ≡ 0 mod 4 = exactly the slice a stride-4 qeval48 scores).
* CPU (`bb48.py`): per weight, alternatives k ∈ q ± {1, 2}; ΔL_k = g·δ + ½·F·δ² (F = slot 31's K-FAC diagonal,
  rescaled to the stream), R_k = −log2 p(k) (per-tensor table of the p2l2x20 codes), S-cost c_k = 2·R_k + σ·ΔL_k with
  σ = 0.765 (design; S also quoted at 0.5). Selection uses g_sel = g_all − g_4 (held-out from the measured slice);
  r_k ∝ p_k·2^(−σ·ΔL_k/2); soft set = H(r) > 0.1 bit. Arms on the stride-4 slice of the full package (≈ 122 M tokens):
  V0 p2l2x20; V1 deterministic argmin c_k everywhere (slot 35's untested full-gradient re-rounding); V2/V3 two samples
  from r on the soft set (others at V1's codes); V4 samples from r on the soft set, others kept at q.
* Predicted ΔCE per arm on the slice from g_4 + curvature (diagonal and K-FAC Kronecker), measured with qeval48.
* **Kill:** measured flip cost (V2/V3/V4 − V0 on the slice) > 2× predicted, **or** net saving < 60 KB of S after the
  block-coding overhead. Overhead is charged two ways: lit-review optimistic (5 % of the REC'd KL) and one-shot
  (log2(KL+1)+1 bits per 20-bit block). Because the decoder cannot know which weights are near-ties (r depends on data
  gradients), the REC has to cover a decoder-known set; I charge the cheapest of: all within-pair choices of every
  weight, or an explicitly coded soft-set mask.
* **Prediction: killed on net saving.** Soft gain with real gradients ≈ 60–130 KB of S (slot 35's 55–343 range), the
  REC overhead on a decoder-known set ≥ ≈ 100 KB of S even at 5 %; measured flip cost 1.2–3× predicted. V1 (deterministic
  re-rounding) measures worse than predicted (co-adaptation, as slot 35's GPTQ). Step budget ≤ 5 GPU-h.

## 2026-11-25T01:20Z — slot 45 — M2 hindsight mixer, slice 50.0-75.2 MB (primary, pre-registered) (automatic entry from job output m2_wide_p2l2x20_50-75.json)
* 91924035 fresh transformer-live bits; online stages (bits): m1raw 37685338, after SSE 37681975, after BITLSTM 37418059, final 37386101; tf alone 38783229.
* row24_vs_m1raw (vs online m1raw): H1 in-sample +0.1178 % / cross-fitted +0.1182 %; H2 in-sample +0.0903 % / cross-fitted +0.0925 %; H3 in-sample +0.1020 % / cross-fitted +0.0940 % (negative = the hindsight mixer codes fewer bits).
* row24+final_vs_final (vs online final): H1 in-sample -0.0045 % / cross-fitted -0.0043 %; H2 in-sample +0.0060 % / cross-fitted +0.0078 %; H3 in-sample -0.0023 % / cross-fitted -0.0042 % (negative = the hindsight mixer codes fewer bits).
* Pre-registered decision on the best cross-fitted residual mixer: 0.0043 % → **mixer at its bound**; full-stream scale ≈ 4 KB (× 83.3 MB transformer-live payload).

## 2026-11-25T01:25Z — slot 48 — step 2 bug + restart; side test pre-registered (relu² MLP gauge = per-column steps for free)
* Bug in the first DQ/ECSQ sweep (jobs 18466479–81, 18466552): slot 31's K-FAC diagonal is exactly 0 on 0.14 % of
  weights (output rows with zero gradient on its 1 M tokens), where every level ties and the RDO took level −7. The
  RTN control evaluated to 1.6752 bits/token on s33-k40 (slot 45's identical P_ptq_all: 1.5943). PTQ eval 18466604 cancelled
  after 2 variants (≈ 0.1 GPU-h). Fix: F ← F + 10⁻³·mean(F) per tensor (nearest level wins ties). Sweeps rerun
  (18466648–51); old files kept in `$HP_RUNS/48-wcode/buggy_v1/`. Pre-registered kill lines unchanged.
* Side test (not one of the three ideas, same topic): mlp is relu², so up row j × c and down column j ÷ c² is the same
  function; up's row step absorbs c, so the gauge re-allocates mlp.down's per-column precision at zero bytes and zero
  run time. Step-1 audit: per-column-step gain on mlp.down = 0.20 b/w (high-rate, K-FAC diagonal) ⇒ ≤ ≈ 79 KB/copy.
  Arms `ecsqg`/`dq8g` = ecsq/dq8 after c_j = (GM(a)/a_j)^{1/4}, clipped to [½, 2]. Evaluated in the same PTQ batch.
  Kill: ecsqg not better than ecsq by ≥ 0.003 bits/token at equal bytes in PTQ. Prediction: +0.002–0.006 better in
  PTQ, most of which QAT already captures (QAT can move along this gauge).
* Step 3: full-package gradient pass queued (18466661, 2 A100, est. 3.6 GPU-h; smoke 18466560 on s33-k40 ran in 13 min
  on 1 A100, bypass check exact).

## 2026-11-25T02:40Z — slot 47 — replay screen of the FW-head rule (idea 2) and chunked-update survival (idea 1 step 1)
* Jobs 18466458 (capture → record conversion), 18466523 / 18466660 (fwrep screens, 8–9 cores, ≈ 2.5 core-h). Data:
  `$HP_WORK/runs/47-fw-head/screen{1,2}/summary.tsv`. fwrep reproduces slot 07's fwsim: A19 base CE_fw 1.4329044 vs
  1.4329067, mix 1.4217228 vs 1.4217236.
* Proxy: static mix CE, arm − base, bits/token. Cold slices (dW = 0, first 20 % unscored) and B150c (B150 started from
  the same arm's A19 end state, all rows scored).
  | arm | A19 | B150 | B150c |
  |---|---:|---:|---:|
  | global decay dg 1e-7 / 3e-7 / **1e-6** / 2e-6 / 3e-6 / 1e-5 | −0.00006 / −0.00014 / **−0.00020** / −0.00005 / +0.00015 / +0.0011 | −0.00011 / −0.00029 / **−0.00053** / −0.00050 / −0.00033 / +0.0007 | −0.00028 / −0.00066 / **−0.00113** / −0.00115 / −0.00104 / −0.0002 |
  | column decay dcm 1 (Krause RMS), dc 1e-6 | −0.00021 | −0.00051 | −0.00110 |
  | column decay per read dcm 2, dc 1e-4 / 1e-3 | 0.00000 / +0.0018 | −0.00046 / +0.0013 | −0.00115 / +0.0004 |
  | κ floor 0.75e-3 / 1e-3 / 2e-3 / 3e-3 (today 1.5e-3) | +0.00038 / +0.00017 / −0.00001 / +0.00014 | +0.00039 / +0.00019 / −0.00004 / +0.00010 | |
* **Pre-registered verdict: killed on the replay line** (best A19 −0.00021 > −0.0003; B150 passes). κ is flat (dead).
  RMS-scaled column decay = global decay (no per-feature effect). But the decay gain grows with the head's history
  (A19 cold 2 M rows < B150 cold < B150 chained ×5), which a cold 2 M-row replay cannot see; so, **post hoc and
  flagged as such**, dg 1e-6 is checked at the coder: L1 10 % prefix, base + dg1e-6 (job 18466737, 4 cores).
  Decay makes the head alone *better than the main model* (dg 1e-5: −0.008…−0.017 on CE_fw) but the mixture worse:
  the head turns into a recency model that duplicates the main one.
* **Idea 1 step 1: passes, by far.** Value kept with chunked updates: b = 16 100 %, b = 64 99.9 % / 99.9 %, b = 256
  99.6 % / 98.9 % (A19 / B150). Pre-registered prediction was 0.9 / 0.7 / 0.4: wrong — the head is a slowly varying
  correction, not a short-range recency model. Position in the document (A19/B150): rows 0–64 carry ≈ 10 mbit/row,
  but 85 % of the value sits at positions ≥ 1024 and per-row value is flat to rising with position.

## 2026-11-25T03:20Z — slot 47 — PRE-REGISTRATION idea 1 step 2 (train through the FW head), chunk survival extended
* Chunk survival extended (job 18466706): b = 1024 98 % / 98 %, 4096 94 % / 95 %, 16384 50 % / 52 % (A19 / B150).
  Training uses b = 512. `harness/fwhead/fwtorch.py` (the chunked, differentiable head) equals fwrep --chunk 512 to
  3e-5 bits/token on 200 k A19 rows (CPU unit test, fwtorch_test.py).
* Arms (1 A100 each, `harness/fwhead/fwtrain.sbatch`, wrapper `rx7r_fw.py` around rx7r): resume p2l2x20's epoch-20
  state; then P = 8 in-order passes over documents 3847–9142 (24.0 M rows, stream ≈ 19–41 MB, inside the L1 10 %
  prefix); lr multiplier 0.1 constant (5e-5); size term as p2l2x20; FW state reset at each pass, carried and detached
  between micro-batches.
  * fwA: plain CE (the head runs under no_grad, for the log only).
  * fwB: CE + 1.0 · CE(0.6 p_main + 0.4 p_fw), gradient through the head's recursion within each 131 k-row micro-batch.
* Readouts: (i) last-pass in-sample sums from the trainer (main / fw / mix CE on the slice); (ii) the coder: NP2
  export of both and an L1 10 % run each, B − A over the prefix and over the slice window.
* **Kill lines (note, unchanged):** (2) B's mixture CE not ≥ 0.001 bits/token better than A's (≈ 47 KB);
  (3) B's main CE worse by more than its FW gain; plus: L1 B − A not < 0 beyond the slice-window noise.
* **Prediction:** mixture B − A ≈ −0.0005 bits/token (fails line 2), main CE B − A ≈ +0.0003; P(pass) ≈ 0.25.
  Budget: ≤ 4 GPU-h for the two arms (+ a 2-step smoke, job 18466820).

## 2026-11-25T01:53Z — slot 48 — step 2 RESULT: dependent quantisation PASSES the PTQ screen; gauge side test KILLED
* PTQ of bf16 parent2 on s33-k40 stride 2 (6.29 M scored tokens, weights only, activations float; jobs 18466685 +
  18466774, 1 A100, 0.37 GPU-h). Controls reproduce slot 45 exactly: float 1.347193, RTN ±7 per-row MSE 1.594341
  (slot 45 P_ptq_all 1.594338). Bytes = adaptive KT code length per (tensor, context) — context = tensor for ECSQ,
  (tensor, trellis state) for DQ. `$HP_RUNS/48-wcode/ptq/report.json`, table in docs/notes/48-weight-coding.md.

  | bytes (int4 symbols) | ECSQ (RTN on a coarser step) | dq8 (8-state, K-FAC-weighted Viterbi) | Δ bits/token |
  |---:|---:|---:|---:|
  | 3.00 M | 2.727 | 2.320 | −0.41 |
  | 3.10 M | 2.485 | 2.193 | −0.29 |
  | 3.20 M | 2.262 | 2.112 | −0.15 |
  | 3.29 M | 2.100 | 2.020 | −0.08 |
  | 3.33 M (dq8m, plain-MSE Viterbi) | 2.064 | 2.020 | −0.04 |

  **Kill line (DQ < 0.003 bits/token better at equal bytes): passed by 15–130×.** dq4 is 0.01–0.25 behind dq8. Odd
  levels: DQ 0.45–0.48 of codes vs ECSQ 0.50 (PTQ never empties them), so the "refill" clause only applies in QAT.
  **But the advantage shrinks with rate and ends at ≈ 3.35 MB:** with 15 levels, DQ at a given rate has half ECSQ's
  range, and below α = 0.85 clipping wins (dq8 α 0.8: 3.375 MB, 2.128). p2l2x20's symbols take 3.41 MB.
* Rate-distortion with the K-FAC diagonal as the distortion weight (λ = 32) is catastrophic in PTQ: ECSQ α 1, λ 32
  saves 13 % of bytes for +0.91 bits/token (predicted ×1.9 of RTN's loss, measured ×4.7). The diagonal is no guide
  for which weights can be zeroed (cf. slot 03's magnitude zeroing). Relevant to step 3, which uses the same model.
* **Gauge side test killed:** equalising mlp.down's column weights through the relu² gauge is *worse* at equal bytes:
  ecsqg +0.009 (3.60 MB) / +0.067 (3.31 MB), dq8g +0.10 (3.02 MB). The per-row ±7 range again: rescaled columns change
  each row's maximum. Pre-registered prediction (better by 0.002–0.006) was wrong in sign.
* Per the brief, no QAT run. Proposal (not run) in the note: a ≈ 1 GPU-h ladder QAT with STE through a batched GPU
  Viterbi, dq8 vs scalar at matched real bytes. The range limit also suggests DQ belongs with slot 46's ±15 path.

## 2026-11-25T03:45Z — slot 47 — replay check passed; slot-47 build output-neutral; idea-1 arms launched
* Verification L1 run (job 18466545, build 18466446 = exp/47-fw-head@c16942d, p2l2x20 container, FW47 = dumps only,
  stop 3 %): the per-byte L1 dump is **byte-identical** to slot 24's control 18398061 over all 14,531,030 records
  (instruction ratio 1.0001).
* **fwrep reproduces the engine's FW head:** replay of the engine's own inputs for the first 10^6 FW updates (from
  the stream start, κ schedule from t = 0): mean |Δ ln p_fw| 1.3e-4 (max 0.018), CE engine 1.3999544 vs replay
  1.3999545 bits/token. (Early text: head alone 1.400 < main 1.411; static mix 1.3965.)
* GPU smoke (18466820/28/86; 1 A100): resume + plan transition fine, 23.7 GB peak; 1.05 s (A) / 1.55 s (B) per
  131 k-token micro-batch. Full arms: fwA 18467071, fwB 18467072 (1 A100 each, ≤ 2.5 h).
* L1 10 % runs of the decay arm (base + dg 1e-6, job 18466737) running.

## 2026-11-25T05:05Z — slot 47 — idea 1 arms fwA / fwB done (in-sample); a control for a confound added (post hoc)
* fwA 18467071 (0.56 GPU-h), fwB 18467072 (≈ 0.8 GPU-h): 8 in-order passes over docs 3847–9142, epoch-28 states saved.
  Training-time sums (each micro-batch scored before its own step; fixed mix 0.6/0.4; bits/token), pass 8:
  A main 1.411483, fw 1.428898, mix 1.407489; B main 1.409214, fw 1.425570, mix 1.404317 → **B − A: mix −0.0032,
  main −0.0023, fw −0.0033** (pass 1: mix +0.00002, main +0.00055).
* Confound: B's extra term also sends gradient through p_main, so B fits the slice faster (larger effective step on the
  main path); its main CE is better too. That is not "training through the head". **Post hoc control fwC** (job below):
  the same mixture loss with the head stop-gradiented (gradient only through p_main). B − C isolates training through
  the head; C − A is mixture-aware (boosting-like) training. Neither passes on in-sample training sums alone: the
  pre-registered readout is the coder (L1 10 % runs of the exported containers: fwA 18467601-03, fwB 18467821-23).
* Slot 46 engine on the trained containers (helper; CPU 18466463–90, ≈ 13.2 core-h; prefix STOP 15,032,100):
  * Loader dumps equal raw.bin for m46ctl/a/b/c.
  * m46b and m46c enc → dec round trips are **EXACT**.
  * Enc user instructions: ctl 19,055.5e9, a 19,056.6e9, b 19,053.2e9, c 19,052.5e9 (±0.02 %). MaxRSS 10.23 GB in all,
    equal within 2 MB.
  * Wide ±15 sites (13 in b/c) cost no measurable run time or memory. No |q| > 7 tensor reaches a sparse site.

## 2026-11-25T03:25Z — slot 48 — step 3: gradient done; net saving fails on CPU; flip test re-scoped (deviation, logged before measuring)
* Full-package gradient 18466661 (2 A100, 1:55:55 = 3.86 GPU-h): loss at the deployed point **1.4137141 bits/token =
  p2l2x20's strict value exactly**; stride-4 slice 1.4218275 (122,097,592 tokens).
* bb48 prep (σ = 0.765, selection gradient held out from the slice): soft set H(r) > 0.1 = **2,656,388 weights (29 %)**;
  ideal free-energy gain on it **207.7 KB of S** (diagonal model); KL of the soft codes 9.57 Mbit/copy.
  Decoder-realisable costs of telling the decoder where the soft codes are: an indicator coded per (tensor, q) costs
  **1.89 MB of S**; REC over every weight at the review's optimistic 5 % costs ≈ 340 KB of S. Only an oracle soft set at
  5 % overhead nets +88 KB, and that rests on the diagonal ΔL. **Kill line "net < 60 KB of S" is met on CPU numbers
  for every realisable design.**
* The cost model itself is broken at full scale: with the exact gradient, the diagonal quadratic says re-rounding 5.29 M
  weights (V1) gains 1.33 bits/token on the slice; the K-FAC Kronecker quadratic says +15.3. Per weight the gradient is
  large against the diagonal curvature (QAT leaves codes far from their Newton targets, as slot 35's E[u²] showed), and
  the flips are coherent, so interactions dominate.
* Deviation (budget): V2/V3 (= V1 plus sampling) dropped. Eval (18468298, stride 4, 2 A100, ≈ 1 GPU-h): V0, V1, V4
  (soft set sampled, others q: 1.57 M flips) and V4 restricted to random 10 % / 1 % of the soft set (≈ 157 k / 16 k
  flips), to see where the predictor holds. Kill "measured > 2× predicted" judged per arm against the diagonal
  prediction (the one r was built on); Kronecker reported too. Prediction: V4f01 within 2× of predicted, V4/V1 far off.

## 2026-11-25T03:56Z — slot 48 — step 3 RESULT: bits-back coding of near-tie codes KILLED (both lines); slot closed
* Flip test 18468298 (stride-4 slice of the full package, 122,097,592 tokens, 2 A100, 28:52 = 0.96 GPU-h); V0 = 1.4218275
  (= the gradient pass's slice value exactly). `$HP_RUNS/48-wcode/bb-full/score.json`.

  | arm | codes changed | predicted Δ (diag / Kronecker) | **measured Δ bits/token** | ΔS vs p2l2x20 (s 0.765 / 0.5), no overhead |
  |---|---:|---:|---:|---:|
  | V4f01: r-samples on 1 % of the soft set | 15,651 | −0.00078 / −0.00074 | **+0.00050** | +26 / +18 KB |
  | V4f10: 10 % of the soft set | 157,727 | −0.0078 / −0.0037 | **+0.113** | +5.3 / +3.5 MB |
  | V4: whole soft set (pre-registered) | 1,574,619 | −0.078 / +0.33 | **+8.45** | +394 / +258 MB |
  | V1: deterministic argmin c_k (slot 35's full-gradient re-rounding) | 5,287,710 | −1.33 / +15.3 | **+10.69** | +499 MB |

* **Kill line 1 (measured flip cost > 2× predicted): killed at every scale** — the predicted sign is wrong even for 15.6 k
  flips (0.17 % of the weights). **Kill line 2 (net < 60 KB of S): killed** — the free-energy gain the model promises is
  208 KB of S before any overhead, the cheapest decoder-realisable soft-set signal costs 1.89 MB, and the measured data
  cost of the flips is positive anyway.
* Reading: at p2l2x20 the exact full-data gradient (through the STE of the int8 activation quantisers) and the K-FAC
  curvature do not predict what a one-step code flip does; the network is co-adapted to its codes far beyond the
  quadratic model (slot 35's GPTQ lesson, now with the exact gradient). Slot 35's open "Newton re-rounding with the
  full-data gradient" (V1) is answered: it destroys the model.
* Budget: GPU 5.47 GPU-h in all (step 3: 5.1, 0.1 over its 5 GPU-h line because of the 2-pass smoke test); CPU 4.8
  core-h. Note: docs/notes/48-weight-coding.md. Next: only the dq8 QAT ladder (proposal in the note; lead's call).

## 2026-11-25T04:02Z — slot 48 — PRE-REGISTRATION: dq8 ladder QAT (coordinator-approved, cap 4 GPU-h incl. smoke tests)
* Code `harness/slot48/qat/` (exp/48-weight-coding): `dq_fq.py` = rate-aware fake quantiser for rx7r. Every optimiser
  step it recomputes the levels of all int4 tensors at once (batched over equal d_in). dq8 does this with a GPU Viterbi
  (verified equal to dq48's CPU Viterbi); ecsq uses argmin (x−L)² + λ·bits(L). The backward is LSQ/STE as in slot 23.
  Rate tables are adaptive (per trellis state for dq8). `rx7r_dq.py` wraps upstream rx7r; `arm48.sh` runs one arm;
  `bake48.py` gives the deployed codes and the bytes (KT per (tensor, context), calibrated to NP2 within 0.2 % on
  scalar codes) for the final model and every epoch milestone; the strict evaluation is qeval48, in-sample on the rung.
* Ladder: slot 33's rung (k20, d 42, 494 k params, or k10 if the smoke timing allows), parent = its cooled trunk
  ctl.c128, upstream 06_qat recipe (lr 5e-4, cosine 1 → 0.025, init_opt = the parent's moments), plain ±7 everywhere.
* Arms: **dq8** at two λ (same forward-RDO mechanism and λ units as ecsq); **ecsq** at two λ (matched scalar control);
  **c1** = upstream scalar QAT with the C1 size term (the project's recipe; reference for whether ecsq is a fair
  control). λ values and epoch count are set from a 1-epoch smoke of dq8 and c1 (logged before the arms start).
* Reported per epoch: odd-level occupancy, zeros, ±7, bytes (b/w) for every arm (slot 23's failure mode).
* **Kill:** at equal CE (interpolated along the λ curves), dq8 saves < 0.043 b/w against the better of ecsq and c1;
  **or** dq8's odd-level occupancy rises over the epochs with no rate gain at equal CE.
* **Prediction: killed.** In PTQ the gain fell from 0.41 to 0.04 bits/token as the rate rose toward p2l2x20's
  3.41 MB; QAT co-adaptation absorbs most of a quantiser's PTQ edge (slots 23 and 46 kept 0–28 %); and dq8's halved range
  inside ±7 binds at QAT's operating point. Expected dq8 − scalar at equal CE: −0.01 … +0.03 b/w (i.e. no gain).

## 2026-11-25T07:00Z — slot 47 — idea 1: the in-sample edge of "training through the head" is a learning-rate effect
* Post hoc controls (1 A100 each, 8 passes, same slice/state): fwC 18467832 (β = 1, head stop-gradiented: gradient
  only through p_main), fwA2x 18468415 (plain CE, lr multiplier 0.2 instead of 0.1). Training-time sums, pass 8
  (bits/token; fixed 0.6/0.4 mix):
  | arm | main | fw | mix | head value |
  |---|---:|---:|---:|---:|
  | fwA (CE) | 1.411483 | 1.428898 | 1.407489 | 0.00399 |
  | fwC (CE + mix, head detached) | 1.410347 | 1.426930 | 1.405731 | 0.00462 |
  | fwB (CE + mix through the head) | 1.409214 | 1.425570 | 1.404317 | 0.00490 |
  | fwA2x (CE, 2× lr) | 1.403752 | 1.420148 | 1.399353 | 0.00440 |
* Every extra term only buys a faster fit of the slice: A2x passes B at pass 7 (mix 1.404257) and ends 0.005 below it.
  At equal main CE (A2x between passes 6 and 7 vs B at pass 8, main ≈ 1.4092) B's head value is ≈ 0.0001 higher:
  **training through the head is worth ≈ −0.0001 bits/token in-sample, 10× under kill line (2) (−0.001).** Killed,
  subject to the coder check: L1 10 % of fwA (18467603), fwB (18467823) and fwA2x (18469092-94, replaces fwC's L1,
  cancelled 18468424 after 12 min to stay inside 80 core-h). GPU so far ≈ 2.7 GPU-h (smokes 0.26, A 0.56, B 0.80,
  C 0.55, A2x 0.55).

## 2026-11-25T04:35Z — slot 48 — dq8 ladder QAT: smoke done, arms fixed (pre-registration complement)
* Smoke tests (k20, 1 epoch, 1 A100 each; first two attempts failed on scale-init batches (256 steps × 8 accumulation >
  an epoch) → scale_steps 64 and slot 33's one-micro-batch-per-step env; strict fp32 flex attention needs d_head ≥ 16,
  so the in-sample strict eval runs in QAT-phase arithmetic, which slot 04 measured within 0.0003 of fp32):
  dq8 λ 0.1 → 2.80 b/w, 1.9829 bits/token; c1 λ 1e-7 → 3.58 b/w, 1.8775 (k20 bf16 parent 1.8103). Epoch ≈ 380–460 s;
  dq8's batched Viterbi costs ≈ +20 % per step.
* Arms (k20, **3 epochs** each so that 5 arms fit the 4 GPU-h cap): dq8 λ ∈ {0.03, 0.1}; ecsq λ ∈ {0.1, 0.4};
  c1 λ 2e-7. Kill lines and prediction as pre-registered above.

## 2026-11-25T04:56Z — slot 48 — dq8 ladder QAT RESULT: KILLED (dq8 costs more bytes than scalar at equal CE)
* k20 rung (494 k params, 24.6 M scored tokens, in-sample strict eval in QAT-phase arithmetic), 3 epochs of upstream
  06_qat from slot 33's cooled trunk. Jobs 18469770–74 (1 A100 each, 1.47 GPU-h); smokes 0.78 GPU-h; **total 2.25 of 4**.
  Bytes = KT per (tensor, context) of the deployed codes. Report: `$HP_RUNS/48-wcode/qat/k20/report.json`.

  | arm | bits/token | b/w | odd e1 → e3 | zeros | ±7 |
  |---|---:|---:|---|---:|---:|
  | c1 λ 2e-7 (project recipe) | 1.8518 | 3.611 | 0.514 → 0.516 | 0.142 | 0.048 |
  | ecsq λ 0.1 | 1.8630 | 3.640 | 0.512 → 0.516 | 0.134 | 0.047 |
  | ecsq λ 0.4 | 1.9208 | 2.773 | 1.000 (all odd: collapsed to a zero-free grid) | 0.000 | 0.089 |
  | dq8 λ 0.03 | 1.9222 | 2.891 | 0.466 → 0.471 | 0.162 | 0.061 |
  | dq8 λ 0.1 | 1.9292 | 2.886 | 0.467 → 0.474 | 0.160 | 0.062 |

* **At equal CE dq8 needs +0.14 b/w (λ 0.03) and +0.24 b/w (λ 0.1) more than the scalar control** (ecsq line through
  its two arms; ecsq λ 0.4 itself is 0.0014 bits/token better than dq8 λ 0.03 at 0.118 b/w fewer). Kill line (dq8 saves
  < 0.043 b/w at equal CE): **killed**, with the wrong sign. Second line also met: dq8's odd-level share rises every
  epoch (0.466 → 0.471) while its rate rises too (2.85 → 2.89 b/w). This is slot 23's pattern again. c1 is the strongest
  scalar here (0.2 b/w below the ecsq line at its CE), so dq8 loses to the project recipe by more.
* Prediction (killed; −0.01 … +0.03 b/w) was right on the verdict, too optimistic on the size: QAT reverses the PTQ edge.
* Caveats: 3 epochs only (C1 has not yet emptied the odd levels on the rung); forward-RDO rate tables can collapse
  (ecsq λ 0.4 → odd levels only); one rung.
* Decoder cost had it passed (not implemented): NP2 reader keeps an 8-state register per row, contexts × 8 (or × 2
  quantiser ids), index → level map and TR[s][k & 1] per weight: ≈ 20 lines of C++ (≈ 0.3 KB in the packed decoder),
  ≈ 9.2 M table lookups (< 0.1 s), a few KB of extra contexts; decoded levels are plain int4, kernels untouched.

## 2026-11-25T07:50Z — slot 47 — DONE: FW-head rule and training through the head both killed at the coder
* **Idea 2 at the coder** (L1 10 %, job 18466737; base = slot 24's p2l2x20 control byte for byte, 8,333,072 B):
  dg 1e-6 → **8,333,248 B (+176 B)**, identical instruction count; windows 0 / −13 / −36 / +645 / −420 B. Engine-side
  (lite dumps, 36,581,963 FW updates) the decayed head is better alone (CE_fw 1.330616 → 1.316871) and in the static
  mixture (1.312970 → 1.311707, −0.00126 bits/token, 4× the kill line), yet the coder does not gain. **Killed.**
  Extrapolated ΔS by update count: +2.3 KB. κ arms: flat in the replay, not run at the coder.
* **Idea 1 at the coder** (NP2 export → L1 10 %, jobs 18467601-03 fwA, 18467821-23 fwB): over the slice 19.0–41.5 MB
  fwA − p2l2x20 −18,834 B, fwB − p2l2x20 −17,708 B, **fwB − fwA +1,126 B** (+0.0004 bits/token); before the slice
  B − A +764 B. Containers +97 KB (fwA) / +139 KB (fwB) over p2l2x20 (lr ×0.1 flipped 11 % of codes). **Killed**
  (in-sample edge = lr effect, coder disagrees with B).
* **Lesson (for every slot valuing a coder-side part with a replay):** the static 2-way mixture CE does not predict
  coder bytes for the FW head (−0.00126 proxy → +0.00004 coder). Check one L1 before trusting a replay.
* Charted: 47-fw-decay-dg1e-6 (134.7 KB = p2l2x20 137.0 − 2.3), 47-fw-kappa-kf2e-3 (138.2, replay proxy only, at
  K = 46.6 MB/bit), 47-fw-e2e-fwB (111.6 = 137.0 − 25.4, B − A over the slice scaled to the stream, container excluded).
* Compute: ≈ 60 CPU core-h, 2.72 GPU-h (2026-259). Note: docs/notes/47-fw-head.md. Branch exp/47-fw-head pushed.

## 2026-11-25T07:50Z — lead — slots 47 and 48 closed; GPU pause for new work
* Slot 47 (FW head): rule changes and training through the head both dead at the coder. Slot 48 (weight coding): KLT,
  bits-back and trellis QAT all dead. Literature-review ideas 3 and 8 are closed.
* GPU in the last 7 days = 850 GPU-h (sacct; includes the user-approved slot 33 ladder exception), above the 750 soft
  cap. Running GPU work (slot 46's 20-epoch arm) continues; new slots are CPU-only until the window drops below the cap.

## 2026-11-25T08:05Z — slot 49 — claimed; PRE-REGISTRATION of both tests (CPU only, ≤ 120 core-h, 2026-259)
**Test 1: GLN-style halfspace gating of one mixer by the transformer state** (review idea 11, nncompress.md idea 3).
* Code: `exp/49-gln-sparse@f33ca03`, switch `-DHP49_GLN=1`, runtime `GLN49="host=F|A,m=4|6"` (unset = unmodified
  predictor). h = m sign bits of seeded ±1 projections of `LastHidden()` (192, the unembedding input), standardised by a
  running mean/std over live bytes (refresh every 4096, frozen at 2^20); computed once per byte on live rows only.
  * host F: final-mixer add row, ctx = 16 + Sel24·2^m + h on live bytes (≤ 1,552 rows of 24).
  * host A: layer-0 mixer #6 (`auxiliary_context_`, fxcm confidence, 16 values; a column the frozen BITLSTM drops),
    ctx = aux·(2^m+1) + (live ? 1+h : 0) (≤ 1,040 rows of 563).
* Build 18472494 (ltbuild, p2l2x20 container, `-DL1_HARNESS=1 -DHP49_GLN=1`). L1 to 10 % (49,605,930 B), one job,
  one pinned core per arm: ctl (unset), F4, F6, A4, A6. Control must equal slot 24's p2l2x20 output 8,333,072 B.
* ΔS(10 %) = arm − ctl coder bytes; full length ×(stream/prefix) with the ≈ 25 % linear-extrapolation discount noted
  in nncompress.md. Time: instruction and cycle counts from the L1 log, arm/ctl, scaled to 45.3 reference h.
* **Kill (per arm): ΔS(10 %) > −8 KB (i.e. a gain < 8 KB), or > +0.2 h extrapolated.**
* Prediction: F4 −1…−4 KB, F6 −1…−5 KB, A4/A6 −0.5…−3 KB; time +0.0…+0.1 h. P(any arm passes) ≈ 0.2.

**Test 2: sparse-and-wide int4 MLP kernels** (review idea 4; weightcoding.md 3, arch.md 1).
* `harness/sparse49/bench49.cpp`: the engine's own kernels and layouts (run_g8 + relu²q for mlp.up, int4 column gather
  for mlp.down), one token at a time, layers 0–15 sequential, real up arenas and real up inputs / relu² codes from slot
  29's dump (`runs/29/dump_18423234`). d_mlp 2048 at 50 % vs dense 1024 (equal nonzeros): C1 dense-with-zeros, C2 4:8
  per row (pshufb gather in mlp.up, compressed + pshufb-expanded columns in mlp.down; byte ctrl; C2n nibble ctrl),
  C3 4:8 shared by the 8 rows of a G8 group (down: one ctrl per layer = lower bound), C4 CSR (scalar). AVX2 only (the
  release is x86-64-v3). One pinned EPYC 9534 core, cache pollution of 0 / 0.25 / 1 / 4 MiB random lines per token.
* Hours: extra = 6.9 h·(r_up − 1) + 2.6 h·(r_down − 1) (slot 05's in-situ split), r = time ratio vs C0 per call at
  equal nonzeros, read at the pollution level where C0 is closest to the in-situ 3.19 µs (up) / 1.20 µs (down).
* **Kill: CPU time per stored nonzero > 1.5× dense, or > 2 h extra over 487 M tokens.**
* Prediction: C2 up ≈ 2× per nonzero, down ≈ 2–3× (killed); C3 up ≈ 1.1–1.3×, down ≥ 1.5× (killed on hours unless
  the wide model's activation density halves). P(any structured pattern passes both lines) ≈ 0.15.
* Mask cost (analytic): learned unstructured 50 % = 1 b/position = 2 b/nonzero; 4:8 per row log2(70)/8 = 0.766
  b/position; 2:4 0.646; 4:8 shared by 8 rows 0.096; seeded 0.

## 2026-11-25T09:40Z — slot 49 — Test 2 RESULT: sparse-wide int4 MLP kernels KILLED on the CPU (no GPU proposal)
* `exp/49-gln-sparse:harness/sparse49/bench49.cpp` (engine kernels + layouts, real up arenas and real up inputs / relu²
  codes from slot 29's dump; one pinned EPYC 9534 core; AVX2 = the release's x86-64-v3). d_mlp 2048 at 50 % vs dense
  1024, equal nonzeros; 16 layers per token, one token at a time; configurations interleaved in 8 rounds on the same
  tokens. Jobs 18472656, 18472657 (final, interleaved, 4096 tokens); 18472579/18472625 (first sequential version,
  superseded: ratios drifted with node load). All sparse kernels checked bit-exact against the scalar / engine result.
* Ratios vs dense 1024 (= time per stored nonzero ratio, mean of the two jobs), at 0 / 0.25 / 1 / 4 MiB of random cache
  pollution per token (C0 at 0 KiB: 8.6 k / 4.1 k TSC cycles per up / down call, in-situ 7.8 k / 2.9 k):

  | config | up | down | total | extra h (6.9·(r_up−1) + 2.6·(r_down−1)) |
  |---|---|---|---|---|
  | C1 2048 dense with zeros | 2.2 / 2.5 / 5.5 / 2.1 | 3.1 / 2.5 / 2.5 / 2.0 | 2.1–4.3 | 10.5–34.9 |
  | C2 4:8 per row (byte ctrl) | 2.2 / 2.9 / 5.4 / 2.1 | 3.9 / 3.5 / 3.5 / 2.8 | 2.2–4.6 | 12.1–36.8 |
  | C2n 4:8 per row (nibble ctrl) | 2.2 / 2.2 / 2.6 / 1.4 | 3.7 / 3.3 / 3.1 / 2.7 | 1.7–2.8 | 7.2–16.3 |
  | C3 4:8 shared by 8 rows; down one ctrl per layer (lower bound) | 1.29 / 1.24 / 1.73 / 1.48 | 2.42 / 1.94 / 1.79 / 1.50 | 1.49–1.75 | **4.1–7.1** |
  | C4 CSR unstructured (scalar) | 15.9 / 15.1 / 12.9 / 4.2 | 4.7 / 3.6 / 2.7 / 2.0 | 3.7–12.3 | 25–112 |

* **Verdict: killed on both lines** (pre-registered: > 1.5× per nonzero or > 2 h). Even the most favourable pattern (C3:
  shared 8-row up pattern, and a down that ignores per-column masks) is 1.49–1.75× per nonzero and +4.1–7.1 h. The
  down projection is the wall: its zero-skipping already works on the 12.4 % active units, so a 2× wider layer doubles
  the active columns, and with AVX2 a pruned column costs as many vpmaddubsw as a dense one (only the bytes shrink).
  Prediction (C2 ≈ 2× / down 2–3×, C3 up 1.1–1.3×, down ≥ 1.5×, killed): right.
* Mask cost (analytic, 12.58 M MLP positions at d_mlp 2048): learned unstructured 50 % 1 b/position = 1.57 MB of weights
  (3.1 MB of S); 4:8 per row 0.766 b/pos = 1.21 MB (2.4 MB S); 2:4 0.646 = 1.02 MB (2.0 MB S); 4:8 shared by 8 rows 0.096
  = 0.15 MB (0.30 MB S); seeded 0. Today's MLP weights total ≈ 2.5 MB, so a learned per-row mask alone is ~half of that.
* What would reopen it: a target with AVX-512 VBMI/VNNI (vpermb gathers, vpdpbusd) — not the prize's x86-64-v3 build —
  or a wide model whose active-unit count stays at today's ≈ 127 per row (then the down is unchanged and C3's up alone
  costs +1.7–5 h, still over the line at three of four pollution levels).
* Compute: ≈ 0.3 core-h. No GPU.

## 2026-11-25T08:45Z — slot 43 — closed: offline SEMCACHE replay (docs/notes/43-cache-replay.md)
* **Data and control.** Dump build `43-semdump` (exp/43-cache-replay, p2l2x20 container, output-neutral), L1 job
  18456093 to 19.8 % (99,211,860 B; 58.0 M lookups, 85 GB). The C++ replay reproduces the engine **exactly**: all
  58,008,361 neighbour lists identical, readout max error 3e-8 (pre-registered pass ≥ 99.9 %).
* **Scoring.** P-tf proxy (SEMCACHE's own end stage on the transformer's bit probability, coded bits only), calibrated
  on neif-2 L1 runs in the same windows. real/P-tf ratios:
  | arm | real / P-tf |
  |---|---:|
  | semdeep | 0.82 |
  | idx2 | 1.38 |
  | ring ×2 | 0.80 |
  | ring ÷2 | 0.99 |
  | no cache | 0.77 |
  | store thresholds | 0.3–0.5 (not used by any arm) |

  Fitted slope 0.98. Full stream is bracketed by two rules: linear × [0.75, 1], and the arm's share of the cache's
  in-window gain × 730 KB.
* **Results (full-stream ΔS, RAM, time):**
  | arm | ΔS (KB) | RAM | time | verdict |
  |---|---|---|---|---|
  | exact top-32 oracle | −58 … −114 | 0 | ≈ 8.6 ms/lookup, ≈ 800 h | oracle only; SimHash recall@32 vs exact is 0.31 |
  | EG2 search widening | −30 … −62 | 0 | +1.0 … +1.6 h | — |
  | IVF-256 | — | — | 742 K keys scanned per lookup | **dies** (partition degenerate) |
  | post-norm key | +2 … +3 | 0 | 0 | **dies** |
  | MLP-metric key | −3 … −8 | 0 | ≈ 0 | **dies** |
  | per-neighbour weighting as extra readouts | −6 … −13 | ≈ 0 | — | **dies** |
  | search skipping | +116 … +269 | 0 | 23–38 % of lookups skipped | **dies** |
  | **second SEMCACHE on the layer-12 read** | **−91 … −186** | +2.05 GiB | — | survives |
  | **same, half size** (ring 2^23, 2^17 buckets/table) | **−82 … −167** | **+1.06 GiB** | ≈ +0.6 … +1.6 h | survives (best) |
  | second cache on the final read | −72 … −148 | +2.05 GiB | — | survives |
  | same +2.05 GiB in one bigger cache | −16 … −31 | +2.05 GiB | — | for comparison |
* **Kill lines.** The exact oracle passes narrowly (≥ 60 KB) but caps the whole search family at ≈ −60 … −110 KB. The
  compact index (A3) dies: no configuration meets "½ the gap at ≤ release time". A5 survives (the union beats the
  best single key at equal RAM by ≫ 50 KB). A4, A6 and A7 die.
* **Best in-limit design.** Today's SEMCACHE plus a half-size layer-12 cache: −82 … −167 KB (central ≈ −100) for
  +1.06 GiB, leaving ≈ 1 GiB of PPMd pool, and ≈ +0.6 … +1.6 h. It is roughly break-even at 85 KB/h; it pays from
  p2l2x20's spare hours.
* **For slot 42 / the lead.** Slot 42's full-size layer-12 port is confirmed as the largest CPU lever. Add a
  half-size arm (second instance `kNLog 23`, `kB 17`) to its L1 run: it keeps 90 % of the value and removes the
  PPMd-paging risk.
* **Compute.** 168 core-h on 2026-259, 18 over the 150 budget: an exact run (25.5 core-h) was cancelled after a
  float-rounding bug in the replay's store rule was found, and an IVF run was stopped (8.1). No GPU. Board rows
  `R43-*`; attempts rows `43-*`.

## 2026-11-25T09:40Z — lead — slot 43 accepted; half-size layer-12 cache arm added to slot 42
* Slot 43 closed (docs/notes/43-cache-replay.md). Best in-limit cache design: today's SEMCACHE + a half-size layer-12
  cache (ring 2^23, 2^17 buckets/table), −82…−167 KB, +1.06 GiB, ≈ +0.6–1.6 h. Search family capped at −58…−114 KB.
* Correction to the note: the run-time headroom is 5.3 h (49.2 h vs 54.52 h on the reference machine), not 8–9 h.
* Slot 42 asked to add #5+#1a+#2-half and #5+#2-half L1 arms to 29.9 % after its current job (+100 core-h).
* Slot 43 CPU: 168 core-h (18 over its 150 budget; one cancelled exact run, one stopped IVF run).

## 2026-11-25T03:00Z — slot 42 — added arms (requested by the lead after slot 43's replay; NOT in the original pre-registration)
* `HP42_SEM_L12_HALF` (`exp/42-eg2-port@c94d7a2`): the layer-12 cache at half size (key ring 2^23, 17 hash bits =
  2^17 buckets per table, ≈ 1.06 GiB); the release cache keeps its geometry. Arms `b5h` (#5 + #2-half) and `b5wh`
  (#5 + #1a + #2-half), to 149,819,930 B, in a second job (not the control's node; bytes and instructions are exact
  across nodes, system time and cycles are not comparable to the first job's control). Same conversion, kill lines
  and time base (49.2 h, 5.3 h headroom) as above; marginal #2-half = b5h − b5 and b5wh − b5w. Extra budget
  +100 core-h (lead). An interim read of the first job at 10 % was taken before this addition (#5 −7.6 KB, #1a
  −48 KB, #2 −89 KB projected; instructions +3.4 % / +5.8 % in the articles); it is not the pre-registered read.

## 2026-11-25T10:20Z — lead — fresh explorers restarted (slots 51–54); combined candidate slot 50; +150 GPU-h this week
* Owner's request: restart fresh explorers with a ≥ 0.3 MB-per-idea bar and a cheap falsifying first test; directions
  to include: using run time differently (second model / ensembling / buying hours) and the preprocessing/transformer
  split. harness/prompts/fresh-explorer.md updated (claimed list through slot 49, the bar, GPU ≤ 20 GPU-h each
  self-submitted after a logged kill line).
* Slot 50 assembles the combined candidate (transformer: stk1 or m46d3x20 + slot 40 finish; CPU: slot 42 switches incl.
  half-size layer-12 cache) up to a verified release build; the lead launches the full run.
* Budget: owner added +150 GPU-h for this week (7-day total was ≈ 850 GPU-h at 07:46Z).

## 2026-11-25T10:25Z — slot 50 — claim: assemble the combined candidate (board/slots/50-combined.md); PRE-REGISTRATION
* Branch `exp/50-combined` = `exp/42-eg2-port@c94d7a2` (worktree `$HP_WORK/wt/50`). Runs `$HP_RUNS/50-combined/`.
  Budget ≤ 15 GPU-h, ≤ 150 core-h (2026-259). No full compress run; the lead launches it.
* **Transformer rule (lead's).** Base = m46d3x20 iff slot 46 scores it ΔS ≤ −30 KB vs p2l2x20 at s = 0.765 and a gain
  at both 0.765 and 0.5 (real NP2 bytes, strict CE); else p2l2x20, whose finished form is stk1 (slot 40, ≈ −74 KB,
  band −64…−83, full run 18466354 in progress).
  If the base is m46d3x20: **stkC** = slot 40's recipe on it — freeze spec from m46d3x20's own e15–e20 milestones
  (`freeze_spec.py`, ≥ 2 flips, per-row qrow read from the state, so ±3 rows are handled), 1 frozen epoch at the
  final lr (`frz.sh`, PARENT_ARM = m46d3x20, its mixed_map.npz), then epoch 1 of the 16-epoch 07_fp32 plan
  (`fp32fin.sh`, MIXED = mixed_map.npz). Scored like stk1: strict CE (full package), NP2 bytes, L1 10 % slope run
  against p2l2x20's dump 18398061. Prediction: stkC − m46d3x20 ΔCE ≈ −0.0020 … −0.0028 (stk1 − p2l2x20 −0.00252),
  container +1…+5 KB, measured slope 0.45 … 0.6. **stkC replaces stk1 iff its scored ΔS vs p2l2x20 (its own measured
  slope) is below stk1's −74.0 KB by ≥ 15 KB** (0.0005 bits/token of run-to-run noise ≈ 15 KB at s = 0.5); otherwise
  stk1, which is further along (full run in progress). GPU ≈ 2 (frz) + 5 (fp32 epoch) + evals ≈ 8 GPU-h.
* **CPU rule.** Candidates from slot 42's 29.9 % arms: b5 (#5), b5w (#5+#1a), b5h (#5+#2-half), b5wh (#5+#1a+#2-half).
  b5wl (full-size #2) is out on memory before its result: its peak tree RSS at 29 % is 10,522,792 KiB (10.04 GiB)
  vs ctl 10,255,136 KiB (the PPMd pool hit its 64 MiB floor between 4.4 h and 6.6 h of the run; sys time 2,200 s vs
  192 s). Pick the set with the best central ΔS (slot 42's pre-registered conversion) subject to
  (a) predicted reference time ≤ **54.02 h** (54.52 − 0.5 margin; p2l2x20 49.2 h, from exact instruction counts as
  slot 42, plus paging extrapolated from sys time), and (b) peak tree RSS ≤ **9.79 GiB = 10,265,559 KiB**: measured
  to 29.9 %, and for the rest of the run the pool slack at 29.9 % (b5wl's floor-bound RSS minus the cache-size
  difference) must exceed b5wl's late-run RSS growth extrapolated to 100 %, ×2.
* **Interaction check (one L1 job, 2 arms, to 49,605,930 B = slot 40's 10 % prefix).** L1 builds of the stk1
  container with the b5wh and b5h switches. I = (combo − stk1) − (arm − ctl), stk1 at that prefix = 8,328,073 B
  (slot 40's 18462319), ctl 8,333,071 B (slot 42), arm = slot 42's b5wh / b5h at the same checkpoint. Prediction:
  |I| ≤ 25 % of (arm − ctl), most likely slightly sub-additive (I > 0) because the stk1 gain and the caches both sit on
  bytes the transformer finds hard. Rule: if I > 25 % of (arm − ctl), the predicted S scales the CPU part by the
  measured ratio (combo − stk1)/(arm − ctl); I is reported either way. Instructions of combo vs slot 42's arm give the
  container's own time effect (expected 0 ± 0.05 %).
* **Build checks.** Control release build at exp/50-combined, DEFS empty, p2l2x20 container: comp9 sha256 must be
  cdafa56c… (3,781,037 B). Release builds via `ltbuild.sbatch` (DEFS = the switches only, container = the chosen
  one), exactly slot 24's recipe otherwise.
* **Predicted S (for stk1 + b5wh, before slot 42's final read; interim 10 % numbers):** ΔS ≈ −74 (tf) − 8 (#5) − 45 (#1a)
  − 80 (#2-half) ≈ −205 KB vs p2l2x20, band −140 … −270 KB; S ≈ 93.05 MB (≈ −340 KB vs cmix-neif 2.0). Time ≈ 49.2 +
  1.7 + 1.2 ≈ 52.1 h (≤ 54.02). To be replaced by the measured numbers.

## 2026-11-25T10:25Z — slot 54 (fresh explorer) — claim: new inserted context rows as a zero-byte buyer of hours; kill line
* Claim: `board/slots/54-context-rows.md`. Family: new classes / densities of fed-but-not-coded rows, bought with freed
  hours (≈ 5 h unused + slot 22's ~5 h + slot 08's 1.5–2 h are hours with no buyer). Ceiling arithmetic: ≥ 5 h of rows at
  ≥ 60 KB/h ⇒ ≥ 0.3 MB. Price conversion: v bits of transformer CE per inserted row × 0.77 × 20.57 M rows/h (175 µs/row)
  ⇒ ≈ v × 1,980 KB/h (0.015 bits/row ≈ 30 KB/h; 0.035 ≈ 69 KB/h).
* First measurement (CPU only, no retraining): slot 03's faithful row screen (`row_ce_20`, shipped weights, deployed
  numerics, true PPMd priors) on fixtures of C40 documents with transformed fed rows. Arms: (A) link-context block
  truncated to its newest chunks within 0 / 64 / 128 rows vs full (≤ 256) — marginal value of retrieval rows;
  (B) title reminders `#k<title>\n` (the existing heading-reminder format) added at paragraph ends every ≥ G stream rows
  (G = 256 / 512 / 1,024) — a class whose volume scales to hours; (C) existing heading reminders dropped (calibration).
  Identity transform must reproduce the control bits exactly.
* **Kill line (pre-registered).** Family dead without retraining if no arm shows ≥ 0.015 bits/row at a volume that
  extrapolates to ≥ 0.15 MB gross over the full stream (retraining may double that, not more), i.e. if the best arm's
  (Δbits per row) × (rows extrapolated to the full stream) × 0.77 / 8 < 150 KB.

## 2026-11-25T10:45Z — slot 52 (fresh explorer) — claim: dictionary code assignment co-designed with the transformer; kill lines
* Claim: `board/slots/52-dict-codes.md`. Family: which dictionary word gets which byte code (same words, same code
  lengths, a lossless bijection on ranks inside each band, zero shipped bytes). The code's lead byte is the class the
  transformer must predict first; band 2 (48 leads × 80) comes from the hand-grouped cmix/phda `english.dic`, bands 3+4
  from upstream `dict_derive.cpp` (PPMI ±5 co-occurrence clustering + hints), neither chosen for the transformer.
  Slot 22 dropped this family on 2026-11-20 without a measurement (estimated ≈ 125 KB on band 3 only). Ceiling
  arithmetic: band-2 + band-3/4 words are ≈ 52 % of the payload (slot 22, job 18387647) ≈ 44 MB; the bar (0.3 MB) needs
  ≈ 0.9 % fewer transformer bits on those words (0.45 % of all bits) at 0.77 pass-through.
* Parser / remap: `exp/52-dict-codes:harness/explore52/codes.py` (CodeWord layout; 0 inconsistent codes on 2 M rows;
  remap → re-parse → inverse remap is exact).
* **First measurement (sensitivity, GPU ≤ 1 GPU-h):** slot 22's CPU proxy transformer (d128 L4 ctx 512, 8 M in-sample
  rows from row 20 M, 10 epochs; plus one d256 L6 20-epoch point) on the stream as is vs a uniformly random re-assignment
  of ranks inside bands 2, 3 and 4. Same rows, so total bits compare directly.
* **Kill line 1 (pre-registered):** if random − current < +0.3 % of total in-sample bits (mean of 2 seeds, and not larger
  at the bigger point), the transformer is insensitive to the assignment and the family is dead.
* **Kill line 2 (if 1 passes):** a transformer-oriented assignment (left-context clustering of codes into the fixed
  48×80 / 16×32×80 shape) must beat the current one by ≥ 0.45 % of total in-sample bits at both proxy sizes (2 seeds,
  gain not shrinking with size), else dead.

## 2026-11-25T11:05Z — slot 50 — build machinery verified; interaction run started
* **Control** (job 18477211, `ltbuild.sbatch`, SRC wt/50, rev c94d7a2 = exp/50-combined's compressor, DEFS empty,
  p2l2x20 container): comp9 **3,781,037 B, sha256 cdafa56c… = p2l2x20's** — slot 42's final rev (with
  HP42_SEM_L12_HALF) is output-neutral with all switches off. Builds `$HP_WORK/builds/50-rel-ctl`.
* Release builds with the stk1 container (rev c94d7a2): 18477212 `50-rel-stk1-b5wh` 3,784,102 B (d7e95a59…);
  18477213 `50-rel-stk1-b5h` 3,784,024 B (ec66fb5c…). Program deltas vs 40-rel-stk1 (3,783,340): +762 / +684 B, equal
  to slot 42's switch deltas on p2l2x20 (+764 / +684). Not yet the hand-off build (switch set not chosen).
* L1 builds 18477214/15 (`50-l1-stk1-b5wh`, `50-l1-stk1-b5h`); interaction run **18477216** (2 arms, 4 cores, to
  49,605,930 B) → `$HP_RUNS/50-combined/l1/`.
* Early time read from slot 42's runs (instructions exact across nodes; l1_ledger estimate B, SEMCACHE CPI, 49.18 h):
  b5w (#5+#1a) +3.76 % articles = **+2.34 h**; b5wl +10.2 % = +6.38 h. At 20.2 MB b5wh runs +6.0 % (b5wl +5.8 % there),
  b5h +1.9 % (b5w +2.0 %). So **b5wh will very likely fail the 54.02 h line** (≈ +6 h); b5h ≈ b5w in time. To be
  confirmed at 29.9 %.
* (Correction: the entry above is stamped 11:05Z; it was written at 10:25Z. The claim entry was written ≈ 10:20Z.)

## 2026-11-25T11:50Z — slot 53 (fresh explorer) — claim F1 "stream coverage"; killed by exact accounting; claim F2 "self-ensemble over input views"; kill line
* F1 (board/slots/53-stream-coverage.md): which stream bytes get no transformer prediction. My premise (≈ 300 MB of a
  797 MB stream unseen) was a misread: the coder stream is 501.06 MB and the transformer predicts all of it except
  the gate = both metadata blocks (first 13,023,920 positions). Exact payload of the gated part, aggregated from
  upstream `doc/stream_rate.tsv` (0.1 % windows): metadata block 1,066,919 B + census metadata block 1,449,957 B =
  2.52 MB of 85.42 MB. That passes my written kill line (< 1.5 MB) only on paper: the metadata half is measured by slot
  09 (typed-model ceiling < 100 KB: revid/timestamp = "when was the page last edited"), the census half is residuals of
  census values against an online ridge regression + 8 nearest places (≈ 320 bits per place). A realistic transformer
  cut of 3–10 % on numeric residuals is 0.05–0.15 MB, below the round's 0.3 MB bar. **F1 dead** (no job; evidence:
  awk over `$HP_WORK/upstream/cmix-neif-2.0/doc/stream_rate.tsv`, landscape §2, slot 09 note, slot 45 class table).
* Also dropped on facts read after claiming: numbers as a typed quantity model (numbers are 2.0 % of payload, 1.73 MB,
  already 1.44 bits/digit: 20 % cut needed); int4-packed weight arenas for speed (upstream MACHINE.md §3 measured
  unpacked int8 faster at this footprint); CM outputs as transformer inputs (PPMd distribution and match channel
  are already inputs; slot 14 measured +5 % over post-mixing).
* **F2 claimed: self-ensemble of the shipped transformer over a second input view** (owner direction 1; listed as
  untried by slots 51, 52, 54, claimed by none). Same weights (0 bytes), view B differs only in its input (previous
  document carried in, short-context restarts, prior tempered or removed, match channel off), mixed with view A.
  Time: a full view B costs ≈ 0.68 of a pass when batched with view A (slot 08's C(2)/2 = 0.84) ≈ 18 h; only
  ≈ 7–10 h exist, so at most ≈ 40–55 % of rows (the hardest documents) can get it.
* **First test (CPU, no retraining):** slot 03's faithful row evaluator (shipped 2.0 container, deployed numerics, true
  PPMd priors) on the C40 fixture (300 docs × ≤ 8,192 rows), per-scored-row p(target) dumped for view A and each view
  B; mixture code length −log2(λ pA + (1−λ) pB) with λ fitted per position bucket on alternate documents and scored on
  the others (cross-fitted), plus the hindsight value.
* **Kill line (pre-registered):** F2 is dead if the best view's cross-fitted full-coverage mixture gain is < 0.6 % of
  view A's bits (0.6 % ≈ 0.0084 bits/token ≈ 0.39 MB at 0.47 MB per 0.01 before coverage; with ≤ 55 % coverage and the
  0.51–0.77 pass-through that is < 0.3 MB). Budget for the test ≤ 10 core-h.
* (slot 53 correction: the heading time of the entry above is wrong; it was written at 2026-11-25T10:29Z.)

## 2026-11-25T12:05Z — slot 51 (fresh explorer) — claim + PRE-REGISTRATION: low-bit wide transformer (ternary) kill screen
* Claim: board/slots/51-lowbit-wide.md (fewer bits per weight, more weights at equal container bytes, run time paid by
  low-bit kernels). Branch exp/51-lowbit-wide (from exp/46-mixed-precision, for the qgap harness), worktree $HP_WORK/wt/51.
* **Paper check first (computed from the measured L0 frontier, same parent recovery60, N = 9.24 M weights, 20 epochs):**
  l1x20 1.402242 @ 3.450 b/w, l2x20 1.413412 @ 3.032, l3x20 1.426297 @ 2.816, sgn2 1.46001 @ 2.574 (0.0167 off the
  frontier). Slope dCE/db = −0.027 (3.45→3.03), −0.060 (3.03→2.82), ≈ −0.070 (2.82→2.57): convex. At fixed bytes the
  optimum satisfies b·|g'(b)| = β; at 3.0 b/w b·|g'| ≈ 0.12–0.18 vs β = 0.124 (slot 28; MC p50 0.165) — today's rate is
  at the optimum, and below 2.8 b/w b·|g'| ≥ 0.18 > β. Going to ≈ 1.4 b/w (ternary, 2.1–2.6× N) buys β·ln R ≈ 0.09–0.19
  bits/token and costs ∫|g'| ≥ 0.11 even if the slope stopped growing at 0.07 (it does not). Weak point: the frontier
  is an int4 grid with a size term, not a native ternary grid; the extrapolation below 2.57 b/w is unmeasured.
* **Measurement (to test that weak point, ≤ 1.2 GPU-h):** arm `s51t1` = the m46ctl recipe (parent2, λ 5.4e-9,
  SCALE_STEPS 64, 5-epoch plan) with QMAX=1 (ternary) on every weight quantizer, equal N; stopped by STOP_MARGIN at the end
  of epoch 1. Compared with m46ctl epoch 1: train_bits 1.49800, c1_proxy 4,237,792 B (3.67 b/w).
  Δ = train_bits(s51t1,e1) − 1.49800; R = (control b/w at e1) / (s51t1 b/w at e1, from c1_proxy).
  **Kill line: Δ > 0.306·ln R + 0.05** (p95 elasticity plus a generous allowance for later-epoch recovery) ⇒ the family is
  dead on bytes before run time is even counted. **Alive** (next: a 2× wide ternary arm) only if Δ < 0.124·ln R.
  In between: continue the same arm to epoch 3 once (+1.2 GPU-h), same rule.
  Watcher: arm marked `watch/own_gates` (damaged by design), WATCH_MODE alarm, reference m46ctl.

## 2026-11-25T11:05Z — slot 54 — inserted-row row screen (no retraining): new rows hurt, link context decays; family KILLED
* Job **18477231** (10 cores, ~15 min), `exp/54-context-rows:harness/explore/54/{fx54.py,s54_rows.sbatch,an54.py}`,
  evidence `$HP_WORK/runs/54-rows/18477231/` (result.txt, *.perdoc.tsv, *.docs.tsv). Slot 03's `row_ce_20` (shipped
  weights, int4/int8 deployed numerics, true PPMd priors), 300 C40 documents × first 8,192 original fed rows; the
  control fixture is **byte-identical** to slot 03/20's `fx_c40_300x8192.bin` and gives the same 1.385997 bits/token.
  Same 1,423,022 scored rows in every arm (remdrop loses 34 rows at adjacent blocks: ≈ 48 bits, negligible).
  v = bits of transformer CE per inserted row (+ = the rows help); KB/h at 0.77 pass-through and 175 µs/row.
  | arm | Δ fed rows | Δ bits/token | v bits/row | ≈ KB/h (0.77) |
  |---|---:|---:|---:|---:|
  | lc0 (link context dropped) | −44,509 | +0.003270 | 0.105 | 207 |
  | lc64 (newest ≤ 64 rows kept) | −39,712 | +0.002729 | 0.098 | 194 |
  | lc128 (newest ≤ 128 rows kept) | −26,886 | +0.001489 | 0.079 | 156 |
  | rem256 (title reminder `#k<title>\n` added at paragraph ends every ≥ 256 stream rows) | +38,663 | **+0.003274** | **−0.121** | −239 |
  | rem512 | +18,393 | +0.001604 | −0.124 | −246 |
  | rem1024 | +7,187 | +0.000639 | −0.127 | −250 |
  | remdrop (existing heading reminders dropped) | −22,517 | +0.004977 | 0.315 | 623 |
* Reading. (1) Every added row of the new class *hurts* without retraining (−0.12 bits per added row, flat in G): the
  model reads a reminder as a section boundary. (2) Link-context rows by age: newest 64 rows 0.160 bits/row, next 64
  0.138, oldest ≤ 128 0.079 — decaying. Slot 10's L1 price of the whole class (88 KB/h at the coder) vs 207 KB/h here
  puts the coder pass-through of link-context gains at ≈ 0.4, so an extension's oldest rows would buy ≈ 25–30 KB/h.
  (3) Volume is the binding limit: the reference's own figures give +1.5 % tokens for budget 512 (≈ 8 M rows ≈ 0.4 h
  ⇒ ≤ 15 KB); reminders at G = 256 are +2.6 % rows (≈ 0.7 h). No derivable class seen here can absorb ≥ 5 h.
* **Kill line met** (no new-row arm ≥ 0.015 bits/row; best positive extrapolation ≪ 150 KB). Retraining could make
  reminders neutral-to-positive but their volume caps them at tens of KB. Family 1 closed; switching (next entry).

## 2026-11-25T11:40Z — slot 52 — kill line 1 PASSED: the transformer is strongly sensitive to the code assignment
* GPU job **18477236** (1 A100, ≈ 10 min, `exp/52-dict-codes:harness/explore52/assign_proxy.py`, outputs
  `$HP_WORK/runs/52/{s1,s2,b}-*.json`). Slot 22's proxy model on rows 20–28 M of `pkg/neif2-full/pkg/ppmd-bytes.uint8`;
  arm = uniformly random re-assignment of ranks inside bands 2, 3, 4 (same rows, so bits compare directly).
  | model | random vs current, in-sample | held-out 1 M rows |
  |---|---:|---:|
  | d128 L4, 10 ep, seed 1 / seed 2 (2 different random perms) | **+4.38 % / +4.07 %** | +4.45 % / +3.99 % |
  | d256 L6, 20 ep, seed 1 | **+2.72 %** | +3.65 % |
  Where (seed 1, % of all bits): band-2 lead +3.2, band-2 last −1.7, band-3 lead/mid/last +1.3/+1.7/−1.9, and the
  spill-over onto *other* rows +0.9 and 1-byte codes +0.7 (codes are worse context, not only worse targets).
* Reading: the existing order (hand-grouped `english.dic` for band 2, PPMI clustering for band 3) is worth ≈ 3–4 % of
  small-model bits over random. The axis is not flat. The effect shrinks with size/epochs (4.2 → 2.7 %), so any gain of
  a better order must be checked in a data-rich regime (the leader: ~50 rows/param, ~700 epochs; d256 above is ~1.7
  rows/param, i.e. memorising). Next: kill line 2 — clustered assignments (left / symmetric PPMI-SVD, balanced
  k-means into the fixed 48×80 and 16×32×80 shapes, members ordered by frequency) vs current, small and data-rich proxies.
* Cheap count statistic on held rows 300–308 M (`classent.py`, plug-in H(lead | previous word)): band 2 current 4.15,
  clu-left 4.04, clu-sym 4.08 bits; band 3 current 2.60, clu-left 2.90, clu-sym 2.96 (my band-3 clustering is *less*
  predictable from the previous word than the leader's). Weak (plug-in, one context).

## 2026-11-25T11:30Z — slot 54 — correction to the 11:05Z entry (pass-through remark), and switch decision
* Correction (weak claim withdrawn): the 11:05Z "pass-through ≈ 0.4" for link-context gains is wrong. In *bits* the two
  measurements agree: the row screen's lc0 (+0.003270 bits/token on 20 MB of C40 articles) is ≈ +118 KB of S at 0.77,
  slot 10's L1 drop is ≈ +180 KB (other region, 10 % prefix). The gap is in *time per row*: slot 10's 0.132 h at 10 % for
  ≈ 1.6 M link-context rows is ≈ 300 µs/row in the coder vs the 175 µs/row engine figure used here. So link-context
  hours are worth ≈ 120–200 KB/h, not 25–30; the oldest-chunk marginal (0.079 bits/row) ≈ 90–155 KB/h. The kill stands:
  it is set by volume (budget 512 ≈ +1.5 % tokens ≈ 0.4 h ⇒ ≤ 40–60 KB) and by new rows hurting untrained.
* Looped depth (slot 25: 25–50 KB/h) and these rows together bound the zero-byte buyers of hours seen so far: none can
  absorb ≥ 5 h at ≥ 60 KB/h. Remaining families on my list are < 0.3 MB on arithmetic or taken (kernel: 08/51;
  dictionary code assignment: done by the leader, slot 22; self-ensemble over a second view: needs a full second pass,
  ≥ 26 h). No GPU used. Slot 54 closes; write-up docs/notes/54-context-rows.md.

## 2026-11-25T11:00Z — slot 42 — result at 29.9 % (pre-registered read): #5 survives, #1a and #2 die on time; full-size #2 breaks the memory clamp
* Job 18454941 (node221, 4 arms, one pinned core each, to 149,819,930 B), conversion as pre-registered, time base
  49.18 h. Details: `docs/notes/42-eg2-port.md`.
  * **#5** BITLSTM no reset: **−8.7 KB** [−11.4, −6.4], 0 instructions, RSS +3 MB. **Survives.**
  * **#1a** search widening: −46.6 KB [−62.1, −34.8], +3.76 % article instructions = +1.8 (average CPI) … +2.3 h
    (SEMCACHE CPI) → 20–26 KB/h. **Dies** (< 50 KB/h).
  * **#2** layer-12 cache, release size: −104.6 KB [−139.6, −78.0], +6.22 % instructions = +3.0 … 3.9 h, plus paging
    +1.9 … 2.5 h (system time +2,088 s at 29.9 %, linear growth) → 16–21 KB/h. **Peak tree RSS 10,525,020 kB:
    above the 10 GiB clamp (10,485,760 KiB)**; the PPMd pool reaches its 64 MiB floor at ≈ 45 MB of stream. **Dies**
    (time and memory).
  * Why 37b's time estimates were low: its 3 MB window (15–18 MB) came before the index filled. Over 130.8 MB of
    articles the instruction costs are 3–5× higher (#1a 3.76 % vs 1.19 %, #2 6.22 % vs 1.29 %), and flat over the last
    third.
* Correctness check (job 18454942, neif container, to 18 MB) against slot 37b's EG2 research-build arms. Absolute bytes
  differ by a few bytes (PGO vs no-PGO, fast-math), so arm − control deltas are compared:
  * #5 −785 / −45 B vs EG2's −761 / −40 B;
  * #1a −204 B vs −212 B, instructions +1.22 % vs +1.19 %;
  * #2: instructions +1.27 % vs +1.29 %; its bytes at 18 MB are within mixer-row noise.
* Best in-limit combination so far: **#5 alone, S ≈ 93,243,300 (band 93,240,600 … 93,245,600), +0 h, RSS unchanged.**
  This is below the −50 KB line for an L3 run of its own; it should ride along with the next full run.
  The half-size #2 arms (job 18474224) are still running.
* CPU so far ≈ 197 core-h (main job 165.8, verification 12.7, 21 builds ≈ 12); the half-size job adds ≈ 85.

## 2026-11-25T10:45Z — slot 50 — selection rule revised by the lead (before any half-size 29.9 % read); fallback build queued
* Read slot 42's note (4c81543): the second cache's instruction cost grows 3–5× once the SEMCACHE index fills; my
  "+1.9 % at 20 MB" for b5h understated it (19.0–22.9 MB window now: #2-half +2.2 %, full #2 +4.3 % there vs +6.2 %
  over the whole 29.9 %). Expect b5h ≈ +3–4 h.
* **Rule (lead's, replaces the CPU rule of my 10:25Z entry; slot 42's KB/h kill lines do not apply):** #5 goes in
  regardless. #2-half (b5h) is added iff (a) reference time, instructions + paging, extrapolated over the full stream
  with the post-fill growth, ≤ 54.02 h, i.e. **≤ +4.84 h over 49.18 h**, and (b) peak RSS stays under the program's
  clamp with the PPMd pool above its 64 MiB floor. Else the hand-off is **stk1 + #5**. b5wh is judged by the same rule
  (expected to fail (a): #1a +1.8…2.3 h plus #2-half).
* **How (a) is computed** (fixed now): Δinstructions of b5h vs b5 (instructions are exact across nodes) over the
  articles, the larger of the whole-article and last-third rates, × 48.12 h × the SEMCACHE CPI factor 1.29
  (l1_ledger estimate B; the average-CPI floor is reported too) + paging = Δ system s (b5h − b5, different nodes:
  caveat) extrapolated to the full stream at the last-third rate. Pass iff ≤ 4.84 h. Cycles are reported, not used.
* **How (b) is computed:** b5h's peak tree RSS at 29.9 % ≤ the control's band (≤ 10,265,559 KiB) and no rise above
  it in the series; plus the pool arithmetic: control pool ≈ 2.05 + 0.0625 − (b5wl − ctl plateau 0.25 GiB) ≈ 1.86 GiB,
  so with the 1.06 GiB half cache the pool keeps ≈ 0.8 GiB, which must exceed 2× b5wl's late RSS growth extrapolated
  to 100 % (≈ 12 MB per 100 MB of stream → ≈ 45 MB; ×2 = 90 MB).
* Queued the fallback (stk1 + #5): release build 18477288 (`50-rel-stk1-b5`), L1 build 18477289 and L1 run 18477290
  to 49,605,930 B (its own interaction check against stk1 alone and slot 42's b5).

## 2026-11-25T10:46Z — slot 53 — F2 (self-ensemble over input views, same weights) KILLED: best view −0.039 % vs kill line 0.6 %
* Job **18477254** (12 cores, 11.7 min, 1.2 core-h), `exp/53-selfens` `harness/explore53/{row_view.cpp,views.sbatch,mix53.py}`,
  evidence `$HP_WORK/runs/53-views/18477254/` (per-row p(target) per view, results.txt, mix.txt). Shipped 2.0 container,
  2.0 engine, C40 fixture 300 docs × ≤ 8,192 rows, 1,423,022 scored rows. Control reproduces slot 03: view A 1.385997
  bits/token (03: 1.3860), prefix-2048 1.393456 (03: 1.3935).
* Mixture −log2(λ pA + (1−λ) pB), λ per position bucket, cross-fitted on alternate documents (hindsight / causal online
  in brackets), gain vs view A's bits:

| view B | B alone (b/tok) | cross-fitted gain | hindsight | online |
|---|---:|---:|---:|---:|
| previous document carried in, 2,048 rows | 1.3935 | −0.039 % | −0.039 % | −0.034 % |
| previous document carried in, 512 rows | 1.3917 | −0.027 % | −0.028 % | −0.024 % |
| PPMd prior tempered p^0.5 / p^2 | 1.4415 / 1.4534 | −0.016 % / −0.009 % | | ≈ 0 |
| match channel off | 1.4228 | −0.013 % | | +0.008 % |
| flat prior / restart every 512 or 1,024 rows | 1.78 / 1.74 / 1.58 | ≈ 0 (λ → 1) | | worse |
| **reference: a differently trained model of equal size (slot 40 stk1 container, view A)** | 1.3928 | **−0.851 %** | −0.851 % | −0.742 % |

* Same-weight views carry almost no new information: λ stays 0.8–1.0 and the best view gains 0.04 % ≈ 0.00054 bits/token
  ≈ 25 KB of S *before* paying ≈ 18 h for a full second pass (≈ −1.5 MB at 85 KB/h). The method is sensitive: an
  independently trained model of the same size mixes for −0.85 %, so the diversity is in the weights, not in the input.
  That reference is not a buyer either (it doubles the container, +7.5 MB of S, and the run time), consistent with slot 26.
* Side note for the main line (weak, not my question): on this fixture the stk1 container scores 1.3928 vs the shipped
  1.3860 bits/token with the 2.0 row engine; check the engine/prior match before reading anything into it.
* F2 dead with high confidence. Plateau count: F1 (accounting), F2 (views) dead.

## 2026-11-25T10:52Z — slot 53 — F2 third attempt: per-document view *selection* (decoder runs one view, encoder sends a flag): dead
* Same per-row dumps (job 18477254), no new job. Oracle choice per document between view A and one view B, flag charged:
  pre2048 −0.022 % (−0.007 % after 1 bit/doc; 19 of 300 docs better), pre512 −0.010 % (+0.006 %), tempered priors and
  match-off ≈ 0 (≤ 1 doc better); best of all six per doc −0.023 % (+0.016 % after log2 6 bits/doc). And the compressor
  would need both views (+≈ 14–26 h), which it does not have.
* Plateau rule: three attempts on F2 (mixing, online mixing, selection) without a gain → family closed. My remaining
  list (kernel speedup of an engine upstream already tuned per kernel, pinned title memory = slot 54's arm B, columnar
  template fields, encoder-optimal parse) is below the 0.3 MB bar on the facts read; I do not claim a third family.

## 2026-11-25T12:20Z — slot 55 (fresh explorer) — claim "stateful training" (board/slots/55-stateful-train.md); KILLED by reading, no job
* Family: train like you deploy — if the trainer used independent windows with fresh linear-attention (KDA) state while
  the coder carries state across them, carried-state (TBPTT) training would be a zero-byte, zero-hour gain.
* Falsifier 1 (reading the code) kills it: upstream's loader `training/tf/tree_overlay/zctx/zpdump.py`
  (`_make_micro_batch`) packs every document as its own varlen sequence (cu_seqlens = document boundaries), and asserts
  `max_article_tokens` (2^18 = micro-batch) ≥ the largest document span, i.e. it never cuts again: the only cut is the
  coder's own 2^17-row document cut, which the coder applies too. KDA state and windowed attention therefore restart at
  exactly the same boundaries in training and in the coder; whole documents (up to 2^17 rows) are trained end to end.
  Nothing to unlock inside a document. The across-document version (no reset at page boundaries, trained) is slot 10's
  "cross-document carry" (dead on a CPU proxy), and slot 53's untrained view "previous document carried in" is worse
  (1.3935 vs 1.3860 bits/token). Family A dead; moving down my list (next entry).

## 2026-11-25T11:00Z — slot 51 — PRE-REGISTRATION: uniform ±3 arm (the 2-bit end of the family); time-stamp correction
* Correction: the previous slot 51 entry is stamped 12:05Z; it was written at ≈ 10:30Z (job 18477258 started 10:33Z).
* s51t1 (ternary) early curve, train loss vs m46ctl at the same step: step 16 +3.35, 64 +1.03, 128 +0.97 bits/token;
  size proxy 1.14 MB (≈ 0.99 b/w) vs 4.14 MB. Epoch-1 decision per the pre-registered line once the epoch ends.
* Second screen, same rule: arm `s51q3` = m46ctl recipe with QMAX=3 (7 levels) on every weight quantizer, equal N,
  stopped after epoch 1 (job to follow, 2 A100, ≤ 1.2 GPU-h). Δ = train_bits(e1) − 1.49800, R = control b/w / arm b/w
  at e1. **Kill: Δ > 0.306·ln R + 0.05. Alive (→ a ×1.4 wide ±3 arm, lead decides) only if Δ < 0.124·ln R.**

## 2026-11-25T12:45Z — slot 55 — family C "spell out rare dictionary words" claimed; facts; PRE-REGISTERED kill line
* Idea: remove dictionary bands 3+4 (ranks ≥ 3920) from the word transform, so those words are written in lowercase
  letters (case marks kept; partial-word rule: prefix code of a remaining word ≥ 7 letters + rest). Zero shipped bytes,
  more transformer rows per byte (the reverse of slot 34's coarser unit, which lost +1.22 % at equal parameters).
* Facts, job **18477334** (2 cores, 2 min; `exp/55-spell:harness/explore55/{dictdump.cpp,rankcount.cpp,s55_dict.sbatch}`,
  evidence `$HP_WORK/runs/55/18477334/{dict.txt,rankcount.tsv}`): upstream's own `dict_derive::BuildDictFromInput`
  on enwik9 + english.hints gives 54,857 words; code counts over the whole package stream (488,038,367 rows, 0 parse
  errors): band 1 39.9 M codes (mean 2.77 letters), band 2 45.1 M (5.91), band 3 18.47 M (7.54), band 4 0.30 M (9.26).
  Spelling bands 3+4 adds **85.8 M rows (+17.6 %)** before the prefix rule.
* Price: transformer +4.2–4.7 h (175 µs/row or 26.5 h × 17.6 %), per-bit CPU stages +3.1 h (18.3 h × 17.1 % of bytes):
  +7.3–7.8 h, 5.3 h unused today ⇒ ≈ 2–2.5 h to free at ≈ 85 KB/h ≈ 0.2 MB. Bar: ΔS ≥ 0.3 MB ⇒ transformer bits on
  the same text must fall by ≥ (0.3 + 0.2) / 0.77 ≈ 0.66 MB ≈ **0.78 %** of all bits.
* Proxy (`spell_proxy.py`, slot 52's assign_proxy model/schedule/scoring): byte-level causal transformer, ctx 512 rows,
  rows 20–28 M of `pkg/neif2-full/pkg/ppmd-bytes.uint8` + 1 M held, arm orig vs spell (same text, bits summed over all
  rows of each arm; equal epochs = equal passes over the text, so the spelled arm gets its extra rows as extra compute).
  No PPMd prior in either arm (weak point). P1 = d128 L4 10 epochs, seeds 1, 2; P2 = d256 L6 20 epochs, seed 1.
* **Kill line:** family C is dead if (spell − orig)/orig in-sample bits > −0.78 % at P2, or if the gain at P2 is less
  than half the P1 gain (shrinking with size, as slot 22's sepfold gain did). Alive only if ≤ −0.78 % at P2 and not
  shrinking; then next is a frequency-selected subset (fewer rows) and the PPMd-prior question. GPU ≤ 1.5 GPU-h.

## 2026-11-25T11:00Z — slot 52 — clustered code assignments vs current: small proxy passes, data-rich proxy mixed (weak, running)
* Time fix: the previous slot-52 entry is stamped 11:40Z; it was written at ≈ 10:35Z.
* Assignments (`cluster_assign.py`, CPU jobs 18477246/7, rows 0–150 M): PPMI-SVD (64 d) of word-level context counts
  (left = words at −1,−2; sym = −2..+2), balanced k-means into the fixed shapes (band 2: 48 leads × 80; band 3: 16 × 32 × 80),
  members by frequency, band-2 classes on the shared leads 0xF0–0xFF matched to band-3 groups. Bands 1 and 4 unchanged.
* GPU jobs 18477272 (small: d128 L4, 8 M rows, 10 ep) and 18477273 (data-rich: d128 L4, **40 M rows ≈ 44 rows/param, 16 ep**),
  in-sample total bits vs current (same seed):
  | arm | small s1 / s2 | data-rich s1 |
  |---|---:|---:|
  | random (bands 2–4) | +4.38 / +4.07 % | **+1.37 %** |
  | clu-left | −0.52 / −0.95 % | −0.07 % |
  | **clu-sym** | **−1.87 / −1.07 %** | **−1.00 %** (held-out −0.57 %) |
  | members shuffled inside each 80-block | +0.13 % | (running) |
  | band-3 80-blocks shuffled across lead/mid groups | +0.10 % | |
  Gains sit on band-2 lead bytes (−1.2..−1.7 % of all bits, partly given back on band-2 last bytes +0.9..+1.4 %) and on
  *other* rows (−0.4..−0.7 %: better context). Member order inside a class does not matter; band-3 lead/mid grouping barely.
* Not yet trusted: the data-rich spread between clu-left and clu-sym (0.9 %) is as large as the random penalty there, so
  seed noise is unknown. Running: data-rich seeds 2/3 + a members-shuffled noise control (jobs 18477338, 18477346) and a
  clustering on the trained d256 proxy's own hidden states (`clu-hid`, job 18477333 → 18477346).
* **Shipping note (exact):** a C40 package build with the clu-sym `english.dic` (job 18477296, `build_package52.sbatch`)
  fails at the page-anchor check and its coder stream is 505,955,827 B vs 501,062,281 B: the preprocessor has
  hard-coded dictionary codes (anchors, rules), so a re-ordered dictionary needs those constants ported. The real PPMd
  prior for a new order therefore cannot be rebuilt cheaply; jobs 18477341–3 build a stand-in PPM-C (order 5) prior on
  full-stream rows 20–40 M for current / clu-sym / random, to test whether a prior absorbs the assignment effect.

## 2026-11-25T11:05Z — slot 56 (fresh explorer) — claim "zero-byte KDA state expansion" (board/slots/56-state-expansion.md); PRE-REGISTRATION
* Family (direction 1, time not bytes): give every KDA head a second K-wide state block fed by parameter-free features
  of its own normalised key/query (state K x V -> 2K x V), one scalar gate per head (36 scalars at full size, init 0 =>
  parent function exactly). Arms: **xd** = same key, extra log-decay x0.25 (4x longer memory of the same associations);
  **xp** = pairwise product features k_i k_perm(i) (re-normalised), extra log-decay g_i + g_perm(i). Null path **x0**
  (explicit normalisation/gate call, no extra block) is added at k10 only if the GPU smoke shows the explicit path
  differs from the plain model by > 2e-5 relative.
* Code: branch `exp/56-state-expansion` (worktree `$HP_WORK/wt/56`, from `exp/44-ladder-arch`), `harness/slot56/`
  (s56.py, rx7q_s56.py, plan56.py, smoke56.py, test56.py, gpu/ladder56.sh, gpu/bind56.sh). CPU tests (test56.py on the
  k40 parent, fla replaced by per-step references emulating fla's bf16 l2norm output): **all pass**; insertion
  bit-exact for x0/xd/xp, gamma gets a first-order gradient at 0, no unused parameters.
* Method: slot 33's calibrated lr-5e-4 fine-tune ladder (rung parents k40/k20/k10 ctl.c128, 60-epoch recovery plan
  stopped at e16, seed 1, same data order), reference = slot 33's finished `ftlr0.0005/ctl`; prediction = OLS line in
  ln N through the three rungs read at N_full = 9,285,596, ±2 SE (as fit44.py). Conversion K = 46,597,918 B per
  bit/token, r = 1; bytes +36 scalars (≈ 0); run time: KDA recurrent core x2 ≈ +4.5 h (estimate from fx2-cmix-T's
  profile, KDA 17.4 % of engine time; to be measured only if the ladder passes) — inside the ≈ 5.3 h headroom.
* **Kill line (per arm; family dead if both arms die):** predicted full-scale ΔCE at e16 > −0.004 bits/token (gross
  < 0.19 MB, cannot reach the 0.3 MB bar even with free hours), OR the k10 rung gap ≥ 0 at e16. **Pass:** predicted
  ΔCE ≤ −0.0064 (≥ 0.3 MB gross) => measure the C++ engine cost of a 2K-wide KDA state and propose a full-scale arm.
  In between: weak, one follow-up (wider expansion or learned extra decays) at most. Noise: ctl2 − ctl ≤ 1.1e-4.
* Job: 2 A100 on berzelius-2026-259, ≤ 3 h (≈ 2.5 GPU-h expected), slot `s56-main`. Arms xd, xp at k10/k20/k40.

## 2026-11-25T13:15Z — slot 55 — family C (spell out bands 3+4): pre-registered kill line MET at P2; post-hoc size/data trend check registered
* GPU jobs **18477339** (P1, 4 arms) and **18477340** (P2, 2 arms), 1 A100 each, ≈ 0.25 GPU-h together;
  evidence `$HP_WORK/runs/55/{p1,p2}-*.json`, `hp-55-spell-1847733{9,40}.out`. Same text in both arms (8 M original
  rows from 20 M; spelled arm 9.10 M rows, +13.7 % on this slice), equal epochs.
  | proxy | in-sample total (spell − orig) | spelled-word rows | other rows | held-out total |
  |---|---:|---:|---:|---:|
  | P1 d128 L4 10 ep, seed 1 / 2 | **+3.73 % / +4.03 %** | +24.1 / +24.3 % | −1.48 / −1.15 % | +3.90 / +3.92 % |
  | P2 d256 L6 20 ep, seed 1 | **+0.01 %** | +5.1 % | −1.29 % | +2.72 % |
  (spelled-set words are 20.4 % of orig bits, matching slot 22's 20.2 % payload share.)
* Kill line (12:45Z): dead if > −0.78 % at P2 → **met, family C dead as pre-registered.** Spelled words cost more
  bits than their codes at both sizes; rows *around* them get 1.2–1.5 % cheaper in-sample (more compute per byte).
* But the gap closes fast with size and epochs (+3.9 % → +0.01 %), the same direction as slot 34's "finer unit
  wins more with size". **Post hoc (labelled as such, cannot revive the family alone):** P3 = d384 L8 20 ep
  (size), P4 = d256 L6 on 40 M original rows 8 ep (data-richer, closer to the leader's ~50 rows/param), P2 seed 2
  (noise). Only if P3 and P4 are both ≤ −0.78 % in-sample would I hand the lead a ladder/package test. Otherwise closed.

## 2026-11-25T11:20Z — slot 51 — KILLED (pre-registered line): ternary weights at equal N (s51t1, job 18477258)
* Arm s51t1 (2 A100, 10:33–11:13Z; stage 171 s, init 249 s, epoch 1 1,848 s ⇒ ≈ 1.25 GPU-h): QMAX=1 on all 155 weight
  quantizers, m46ctl recipe, stopped after epoch 1. Evidence `$HP_WORK/runs/04-qgap/full/arms/s51t1/{report.json,train/log.jsonl}`.
* Epoch 1: train_bits **2.3955** vs m46ctl 1.4980 (Δavg **+0.897**); end-of-epoch per-step gap (steps 480–544, same steps
  of m46ctl) **+0.604** bits/token, still shrinking ≈ 0.06 per 100 steps (step 16 +3.35, 128 +0.97, 320 +0.77, 432 +0.66).
  Size proxy 1,102,730 B (0.95 b/w) vs 4,237,792 ⇒ R = 3.84, ln R = 1.35.
* Kill line 0.306·ln R + 0.05 = **0.462**: both the epoch mean (0.90) and the conservative end-of-epoch gap (0.60) exceed
  it ⇒ **killed**. The alive line (0.124·ln R = 0.167) is 3.6× away. Even an optimistic recovery to +0.35 by epoch 5 would
  need β ≥ 0.26 per e-fold sustained over 1.35 e-folds of growth (slot 28: 0.124, MC p50 0.165), before counting the
  wider attention/KDA (×√3.84 width ≈ +10 h) that the same bytes would bring.
* As a bytes number at equal N (vs the 5-epoch control at e1, s = 0.765, end-of-epoch gap): ΔS ≈ +0.765·0.604·487.3 M/8
  − 2·3.135 MB = **+21.9 MB** (worse). Uniform ±3 (s51q3, job 18477336) still queued: the 2-bit end of the family.

## 2026-11-25T11:45Z — slot 50 — m46d3x20 strict CE in (slot 46 scores it); freeze spec ready
* m46d3x20 (job 18466519, done 11:23Z) strict 1.4162299 vs p2l2x20 1.4137141: ΔCE **+0.0025158** (a CE loss:
  0.765 only, +117.2 KB). Order-0 code proxy 3.3538 vs 3.4365 MB (−82.7 KB); with that as ΔC, ΔS(0.765) ≈ −48 KB.
  The real NP2 bytes (slot 46's export) decide the −30 KB gate: it passes iff ΔC_NP2 ≤ −73.6 KB.
* Freeze spec for stkC (job 18477457, CPU): m46d3x20 e15–e20, ≥ 2 flips: **1,038,328 codes frozen (11.2 %)**,
  114,501 differ from e20 (stk1's spec: 1,070,937). Flip histogram 0: 82.2 %, 1: 6.5 %, 2: 6.5 %, 3: 3.3 %, 4: 1.3 %,
  5: 0.2 % — the same oscillation signature as p2l2x20. `$HP_RUNS/50-combined/freeze/freeze_k2_m46d3x20.npz`.
  No GPU job until the gate is scored.

## 2026-11-25T11:30Z — slot 56 — engine cost of the doubled KDA state (CPU job 18477473; 18477375 hung on taskset, timed out, 0.35 core-h)
* `harness/slot56/bench/kdabench.cpp` (exp/56-state-expansion): the shipped `src/tf1/opt/kda.cpp` (TF1 flags), 12 layers
  with distinct states; base = kda_layer_step x 12; expanded = + 3 extra kda_sweep_head per layer on a second 64x64
  block per head (a 128-row sweep = two 64-row sweeps). EPYC 9534, 10k tokens x 5 ABAB reps: base 23.7 µs/token,
  **extra 13.7 µs/token (+57.8 % of KDA)**, spread < 1 %. Evidence `$HP_WORK/runs/56-ladder/bench/hp-56-kdabench2-18477473.out`.
* Conversion: 13.7 µs x 487.3 M rows = 1.86 h on this node; base KDA here 3.2 h vs 17.4 % x 26.5 h = 4.6 h on the
  reference machine (x1.44) => **ΔT ≈ +2.7 h** on the reference machine (inside the 5.3 h headroom; 0.23 MB at 85 KB/h).
  Not counted: the extra feature/gate computation per head (product features or scaled decays, ~O(K) per head, small).

## 2026-11-25T11:35Z — slot 52 — data-rich seeds, noise control, transformer-derived clustering, and a stand-in PPM prior
* Data-rich proxy (d128 L4, 40 M rows, 16 ep; GPU jobs 18477273/338/346), in-sample total bits vs current, same seed:
  | arm | seed 1 | seed 2 | held-out s1 / s2 |
  |---|---:|---:|---:|
  | members shuffled inside 80-blocks (noise control, should be 0) | −0.29 % | | +0.24 % |
  | clu-left | −0.07 % | −0.97 % | +0.29 / — |
  | clu-sym | −1.00 % | −1.11 % | −0.57 / −0.60 % |
  | **clu-hid** (proxy's own hidden states + clu-sym) | **−1.95 %** | **−1.66 %** | −1.64 / −1.51 % |
  | random | +1.37 % | | +2.97 % |
  Paired noise is ≈ ±0.3–0.5 % (control, clu-left's seed spread). Seed 3 diverged (no grad clipping; clu-sym +62 %), discarded.
* d256 L6 (4.8 M params, 40 M rows, 8 ep, job 18477348/415): clu-sym −0.75 % (vs −1.05 % at d128), random +3.27 %;
  clu-hid +8.3 % is a training instability (loss spikes, "other" rows +4 %), being rerun with clipping + lr 1e-3 (job 18477489).
* **Stand-in prior.** The coder's PPMd prior cannot be rebuilt for a new order (hard-coded codes, see 11:00Z), so
  `ppm_prior.cpp` (PPM-C, orders 0–5, blended, update after coding; jobs 18477341–3, 18477418, ~1 min each) gives every
  arm its own exact prior on full-stream rows 20–40 M (PPM alone: 2.789 / 2.785 / 2.812 bits per row for current /
  clu-sym / random: nearly invariant, as expected). Proxy = slot 34's arm B (prior embedding + prior-logit head),
  d128 L4, 20 M rows, 16 ep (job 18477366/418). In-sample vs current: **clu-sym −0.37 %, clu-hid −0.74 %, random +2.20 %**.
  With a prior, about 60–65 % of the clustering gain disappears (−1.05 → −0.37, −1.80 → −0.74), while a bad order still
  hurts. The gain left is mostly band-2/3 lead bytes; the spill-over onto other rows vanishes (−0.09 %).
* Dictionary order description cost (crude, xz of the 54,857-word list): current 204.3 KB, clu-hid with members
  alphabetical inside each 80-block 208.8 KB (+4.5 KB; member order does not matter to the model).

## 2026-11-25T11:50Z — slot 46 — m46d3x20 (20 epochs, p2l2x20 + ±3 MLP-down L4/6/7/11/14): ΔS +0.6 KB at s = 0.765 → KILL (pre-registered); L1 slope run queued
* Job 18466519 (2 A100, 10:10 h = 20.3 GPU-h, COMPLETED; train 34,864 s, strict 1,264 s). Strict **1.4162299** vs p2l2x20
  1.4137141 → **ΔCE +0.002516**. NP2 (np2w.py, export 18477468, read back BIT IDENTICAL) **3,424,791 B** (sha256 5024ea83…)
  vs 3,483,102 → **ΔC −58,311 B**. Order-0 code MB 3.3538 vs 3.4365.
* **ΔS (s = 0.765) = +0.6 KB** (band 0.71–0.83: −7.8 … +10.6) → **kill line (> −30 KB) hit.** For reference, s = 0.5 would
  give −40.0 KB, but by the lead's rule a CE loss is scored at 0.765.
* 5 → 20 epochs: the ±3 part's byte saving shrank from −123 KB (5-ep, vs B) to −58 KB. At 20 epochs the size term
  has already pushed the ±7 groups toward coarse codes; p2l2x20 stores them at 2.78 bits/weight. The CE cost fell less:
  +0.0043 → +0.0025. The 5-epoch screen overstated the byte saving about 2×.
* L1 10 % slope run (pre-registered step 2) is still run, because it measures the s of this kind of loss: ltbuild 18477469
  (exp/24-build@4249601, -DL1_HARNESS=1 -DL1_DUMP=1, container FNV), l1run 18477470 (STOP 49,605,930, 4 cores, out
  $HP_RUNS/46-slope/), then l1_slope.py against p2l2x20's dump. It would only flip the verdict if the measured s ≤ 0.65.

## 2026-11-25T12:00Z — slot 50 — transformer decision: **stk1** (m46d3x20 fails the gate; stkC not built)
* Slot 46 (11:50Z): m46d3x20 NP2 3,424,791 B (ΔC −58,311 B, short of the −73.6 KB needed), ΔCE +0.002516 →
  **ΔS +0.6 KB at s = 0.765** (band −7.8 … +10.6) > −30 KB. By the pre-registered rule the base stays p2l2x20 and the
  transformer is **stk1** (container 3,485,404 B, sha256 9f2a7d60…, ≈ −74 KB, band −64 … −83). No GPU used by slot 50.
* Caveat for the lead: slot 46's L1 slope run (18477470) could reopen m46d3x20 only if its measured s ≤ 0.65 *and* the
  lead re-scores CE losses at the measured slope. Then stkC (frzC + 1 fp32 epoch, envs ready on exp/50-combined,
  freeze spec computed, ≈ 8 GPU-h) would be the next step; I do not start it on my own.

## 2026-11-25T11:58Z — slot 51 — uniform ±3 (s51q3, job 18477336): epoch 1 in the "between" band → continue to epoch 3 once
* 2 A100, 11:13–11:53Z (≈ 1.3 GPU-h). Epoch-1 train_bits **1.7303** vs m46ctl 1.4980 (Δavg +0.232); per-step gap at the
  same steps: 224 +0.214, 320 +0.143, 432 +0.111, 544 **+0.096** (mean of steps 480–544 +0.099), still shrinking slowly.
  Size proxy 2,998,483 B (2.60 b/w) vs 4,237,792 ⇒ R = 1.413, ln R = 0.346. Kill 0.156 / alive 0.043.
* The epoch mean (0.232) is over the kill line; the end-of-epoch gap (0.099, the measure I called conservative for s51t1)
  is between the lines. Following the pre-registered "between" rule: the same arm continues to the end of epoch 3 once
  (≈ 2 GPU-h), decided on the end-of-epoch-3 per-step gap vs m46ctl at the same steps, same lines with R re-measured.
* Already visible: at e1, ±3 at 2.60 b/w sits ≈ 0.05 bits/token above the 20-epoch int4 frontier interpolated to the same
  rate (l1x20 → sgn2-frontier slope ≈ 0.047 per b/w); so far the int4 grid with the size term reaches 2.6 b/w better than
  a native ±3 grid does.

## 2026-11-25T12:01Z — slot 52 — CLOSED at proxy level: transformer-aware code assignment ≈ 0.1–0.3 MB (below the 0.3 MB bar; weak)
* Final proxy numbers (in-sample total bits vs current, same seed; noise ≈ ±0.3–0.5 %), details in docs/notes/52-dict-codes.md:
  * no prior, d128 data-rich: clu-hid −1.95 / −1.66 %, clu-sym −1.00 / −1.11 %; **d256 (clip 1, lr 1e-3, job 18477489):
    clu-hid −0.87 / −0.77 %, clu-sym −0.46 %** (the gain halves per ≈ 5× params);
  * **with the stand-in PPM-C prior** (jobs 18477366/418/508): d128 clu-hid −0.74 / −0.55 %, clu-sym −0.37 % (same rows
    without prior −0.96 %), random +2.20 % (without prior +3.45 %); **d256 clu-hid −0.65 %**.
* Pre-registered kill line 2 (≥ 0.45 % at both sizes, 2 seeds, not shrinking) is met on the no-prior proxy at d128 and
  for clu-hid at d256, but the gain shrinks with size and a prior removes ≈ 60 % of it. Projection: −0.3..−0.65 % of
  transformer bits, at 0.47 MB per 0.01 bits/token and the 0.51 pass-through of hard-byte gains ⇒ **≈ 0.10–0.30 MB**,
  central ≈ 0.15–0.2 MB, before CM-side effects and +4.5 KB of dictionary description. Weak: stand-in prior, small models.
* Shipping cost is large (≈ 900 hard-coded code literals in the preprocessor; package build with a new order fails at
  the page anchor, job 18477296; new package + from-scratch retrain). Not recommended this round. Next decisive check if
  anyone resumes: real PPMd priors on C40 after porting the literals (≈ 1 CPU-h + 1 GPU-h), kill < 0.4 %.
* Compute: GPU ≈ 2.6 GPU-h (jobs 18477236, 272, 273, 281, 338, 346, 348, 366, 415, 418, 489, 508); CPU ≈ 8 core-h
  (clustering 18477246/7/333, PPM 18477341–3 and the clu-hid one, package 18477296).

## 2026-11-25T13:10Z — slot 57 (fresh explorer) — claim: the CPU -> network prior channel; PRE-REGISTRATION
* First pick (long-memory training) withdrawn: slot 55 had it (board/slots/57-long-memory.md). New claim
  board/slots/57-prior-channel.md: what per-row CPU distribution the transformer is given (today PPMd + match channel).
* Falsifier (CPU only, <= 30 core-h): slot 32's replica (d 72, m 384, L 8, T 512, 729 k params; code copied from
  exp/37-mtp-aux harness/explore37/mtp_proxy.py with a --prior switch), C40 stream positions 16 M .. 22 M, 4 epochs,
  seed 0, arms: P = real PPMd prior, C5 = PPM-C order 5 (slot 52's ppm_prior.cpp), C2 = PPM-C order 2, F = flat prior.
  s = [CE_tr(C5) - CE_tr(P)] / [CE_prior(C5) - CE_prior(P)] (in-sample bits/token).
* **Kill line: s < 0.15 => dead** (a prior 0.1 bits/token better than PPMd would then be worth < 0.3 MB after a 2x size
  correction and the 0.77 pass-through). If s >= 0.15: step 2 = a concrete stronger prior (dP measured on the stream)
  and its replica arm; step 3 = overlap with the late mixer at the coder.
* 13:25Z slot 57: PPM-C priors built (jobs 18477821/822, 17 s / 37 s; `runs/57/ppmc-o{2,5}.f16`, rows aligned with the
  real prior: misaligned by one row the CE jumps to 14-17 bits). Prior-alone bits on rows 16-17 M: PPMd 2.409, PPM-C o5
  2.807, o2 3.515. A static log-linear mix of PPMd with PPM-C o5 gains only 0.6 % (2.265 -> 2.251 on 16.0-16.5 M).
  First submissions 18477831/832/851/852 cancelled after ~10 min to add `--save/--dump`; resubmitted as
  18477868 (P) / 869 (F) / 870 (C5) / 871 (C2), 8 cores each.
* Added second falsifier (same runs, no extra training): early vs late fusion. The dumped proxy outputs of P and F are
  mixed online (row-level geometric mixer, weights by context) with PPMd (+ PPM-C o5). If mix(F) - mix(P) < 25 % of
  tf(F) - tf(P), the early channel is worth little beyond late mixing and the family is dead (a stronger prior would
  then only duplicate what the coder's mixer already gets).
* 12:35Z slot 57: correction: my two entries above stamped 13:10Z and 13:25Z were local time (CET); the UTC times are
  12:10Z and 12:25Z. Achievable-prior check (no training): row-level online geometric mix of PPMd with PPM-C orders
  1/2/3/5/8 + a word-context PPM (W1-W3) + a sparse-context PPM (jobs 18477901-903, 915, 917; each < 1 min) on
  16.0-16.5 M: PPMd 2.265 -> 2.229 bits/token (-1.6 %, dP = 0.036). Cheap CPU priors are only a few % better than
  PPMd; a ~4 % better prior needs a real CM (bitwise, rich contexts).

## 2026-11-25T13:00Z — slot 51 — uniform ±3 at epoch 3 (job 18477635): still between the lines; family closed at ≈ 0 / negative
* s51q3 resumed from e1 to the end of epoch 3 (2 A100, 61 min). Epoch train_bits 1.7303 / 1.5331 / **1.5107** vs m46ctl
  1.4980 / 1.4538 / 1.4416 (Δ +0.232 / +0.079 / **+0.069**); per-step gap, steps 1570–1635: **+0.066** (flat since
  step ≈ 1200: 0.073 @960, 0.072 @1202, 0.067 @1490). Size proxy 3,132,032 vs 4,274,104 B ⇒ R = 1.365, ln R = 0.311.
  Lines: kill 0.145, alive 0.039 ⇒ between after the one allowed continuation.
* Decision by what the number means: (1) ±3 buys its −1.14 MB of container at +0.066 bits/token; the 20-epoch int4+λ
  frontier buys the same byte cut (l1x20 → l3x20 → sgn2-frontier) for ≈ +0.06 — the same price, so a native ±3 grid is
  no better than raising λ on the int4 grid. (2) A 1.36×-wider ±3 model at today's bytes: β·ln R − 0.066 = −0.027 /
  −0.015 / +0.029 bits/token at β = 0.124 / 0.165 (p50) / 0.306 (p95) ⇒ ≈ −1.3 / −0.7 / +1.4 MB, before ≈ +2 h of wider
  attention/KDA. That is slot 28's widen-at-break-even again; expected value negative. **Family closed.** No wide arm
  requested (it would be ≈ 15–20 GPU-h of growth + QAT for a p50 of −0.7 MB).
* Caveat: 3-epoch numbers of a 5-epoch plan, not converged; the gap has been flat for 400 steps.
* Slot 51 GPU use: 18477258 0.66 h, 18477336 0.67 h, 18477635 1.03 h, all ×2 A100 ⇒ ≈ 4.7 GPU-h. CPU: none.
* Plateau rule: two measurements without a candidate. My remaining families (self-ensemble — measured dead by slot 53;
  CPU models on an original-word view ≤ 0.2 MB; bits-back over the parse ≈ 0; cross-document topic unigram ≤ 0.2 MB;
  comp9-regenerable LSB plane ≤ 0.47 MB × retention, adjacent to 12/31; routed specialists ≤ 0) all fail the 0.3 MB bar
  on paper, so I stop here rather than start one below the bar.

## 2026-11-25T14:10Z — slot 58 (fresh explorer) — claim "pause rows" (board/slots/58-pause-rows.md); PRE-REGISTERED kill line
* Family (directions 1+2): uncoded "pause" rows (learned input token, no coded prediction) inserted by a causal rule so
  the transformer gets more computation per coded byte at zero shipped bytes. First rule: one pause row after every
  space byte (the decoder knows the space; the next real token is mostly a word start). Full stream: 106,663,977
  spaces = **+21.9 % rows**; word starts after a space are 2.58 bits/row, ≈ 32 % of all bits (slot 22's dump).
  Pause rows are not coded, so the per-bit CPU stages do not see them; only transformer time grows.
* Price: +21.9 % rows × 26.5 h = **+5.8 h** (unused today 5.3 h, slot 56 wants ≈ 2.7 h of it). I charge every hour above
  2.6 h at 85 KB/h ⇒ 0.27 MB. Bar ΔS ≥ 0.3 MB ⇒ gross ≥ 0.57 MB ⇒ transformer bits −0.87 % at the 0.77 pass-through,
  −1.3 % at 0.51 (hard bytes). A sparser rule (fewer rows) is the follow-up only if the full rule passes.
* Proxy (`exp/58-pause-rows:harness/explore58/pause_proxy.py`, slot 52's prior proxy = slot 34 arm B with the **real
  PPMd prior** of `pkg/neif2-full`, rows from 20 M, T = 512 rows, so the pause arm sees ≈ 18 % less text per window):
  S1 = d128 L4 m512 (0.87 M params), 20 M rows, 16 epochs; S2 = d256 L6 m1024, 40 M rows, 8 epochs, lr 1e-3.
  Arms: orig; pause (equal epochs over the text ⇒ 21.8 % more steps); **orig-eq = orig with the pause arm's step count
  (the control that counts: offline training compute is free)**. S1 with seeds 1, 2 (noise).
  Score: in-sample total bits over the same n real targets, plus bits on targets right after a space.
* **Kill line:** dead if pause vs orig-eq is better by < 0.9 % of total bits at S2, or if the S2 gain is less than half
  the S1 gain (shrinking with size, as slot 55's "other rows" effect: −1.3 % at d256 → +0.2 % at d384). Alive (worth a
  ladder test) only if ≥ 1.3 % at S2 and not shrinking; in between: weak, at most one follow-up (sparser/adaptive rule).
* GPU ≤ 2 GPU-h on berzelius-2026-259, 1 A100 per job, `$HP_WORK/runs/58/watch.single_rank`.

## 2026-11-25T13:25Z — slot 56 — KDA state expansion ladder: KILLED (job 18477369, 2 A100 x 1:53 = 3.8 GPU-h)
* GPU smoke (k10 parent, real fla kernels, 131,072-position batch): explicit path vs plain model rel. loss diff
  3.5e-5 (> 2e-5) => null arm x0@k10 added automatically. fwd+bwd 0.214 s plain, 0.281 s xd, 0.412 s xp (training
  cost only). gamma gets a gradient at 0 for both arms.
* Gaps arm − slot 33 `ftlr0.0005/ctl`, bits/token at e16, k40 / k20 / k10 → ln-N prediction ± 2 SE (`fit56.py`,
  `$HP_WORK/runs/56-ladder/fit56.{out,json}`):
  * **xd** (same key, 4x slower decay): −0.0001 / −0.0001 / −0.0005 → **−0.0012 ± 0.0009** (gross −53 KB);
  * **xp** (pairwise product features): −0.0000 / −0.0005 / −0.0008 → **−0.0021 ± 0.0006** (gross −99 KB);
  * **x0 null path** at k10: **−0.0004** by itself (the explicit normalisation/gate call, no extra state). Net of the
    null, the k10 gaps are −0.0001 (xd) and −0.0004 (xp): most of the rung "gain" is the code path, not the state.
* Pre-registered kill (pred > −0.004) fires for both arms, even before the null correction. With the measured +2.7 h
  at 85 KB/h: ΔS ≈ +0.18 MB (xd) / +0.13 MB (xp), worse; free-headroom view ≈ −0.05 / −0.10 MB at best.
* Gates barely opened (as slot 25's loops): at k10 e16 |4·gamma| ≤ 0.1 for 30 of 36 heads; the few open ones sit in
  layers 12–14 (≤ 0.46). The network does not want more KDA memory at fixed weights.
* Family dead. Budget used: 3.8 GPU-h, ~0.5 core-h. Moving down my list (log next).

## 2026-11-25T13:40Z — slot 56 — next families on my list, checked against the 0.3 MB bar (no jobs)
* Dictionary code assignment: taken by slot 52 (running). Program-bytes diet: slot 11 already measured the programs at
  395,323 B of S with a packer 1.3–1.8 % better than paq8px -12L; dropping any CM component costs more bits than its
  packed code (≥ 0.05 % ≈ 45 KB vs a few KB): ceiling ≪ 0.3 MB, dead by arithmetic. Within-article order, token pooling
  (no buyer for hours), online zero-byte neural model (TTT ≤ 15 KB/h, my own state result ≤ 37 KB/h): all < 0.3 MB.
* No remaining family on my list clears the bar; slot 56 closes here. Lesson for the buyers-of-hours search: three
  independent fixed-weight compute levers (loops 25, input views 53, KDA state 56) all buy ≤ ~40 KB/h.

## 2026-11-25T13:35Z — slot 58 — kill line restated in KB of S per CPU hour (lead's request); shipped-kernel row cost job; time-stamp fix
* Time-stamp fix: the slot-58 claim entry above stamped 14:10Z was written at ≈ 13:05Z. No proxy result exists yet
  (GPU jobs 18479682–85 still queued, expected start ≈ 16:15Z), so this restatement precedes any data.
* **Row cost at the shipped kernel.** A pause row's input is known as soon as the space before it is decoded, so the
  (space, pause) pair can run as a 2-row block through slot 08's bit-exact block path with no speculation. Slot 08
  measured C(2)/2 = 0.835–0.841 of a single row on EPYC 9534 (0.874 on Zen 2) ⇒ marginal pause row = 0.67–0.75 row;
  run unblocked it is 1.0 row (or ≈ 1.7 rows if slot 10's ≈ 300 µs coder timing per inserted row holds). Re-measured now
  with slot 08's `bench_block` on the shipped container and real rows (CPU job **18479709**, 8 cores pinned to 1,
  `$HP_WORK/runs/58/hp-58-rowcost-18479709.out`). Pause rows are not coded: no per-bit CPU stage, no FW-head update.
* Hours H for the full rule (106.66 M pause rows × 175 µs reference-machine row): **3.5 h blocked … 5.2 h unblocked**
  (8.9 h at 300 µs/row).
* **Kill line in KB/h (all hours charged at 85 KB/h, none treated as free):** gross G = 0.77 × δ × 85.6 MB, δ = the pause
  arm's relative bit saving vs orig-eq at S2. Net ΔS = G − 85 KB/h × H. **Dead if G/H < 85 KB/h + 300 KB / H**, i.e. net
  < 0.3 MB: δ < 0.91 % at H = 3.5 h, δ < 1.12 % at H = 5.2 h (at the 0.51 hard-byte pass-through: 1.4 % / 1.7 %).
  For comparison, the three earlier compute-for-bits buyers (slots 25, 53, 56) measured ≤ 40 KB/h gross. The size
  rule (dead if S2 gain < half of S1 gain) stands. The 12:xx entry's 0.9 % line is the lenient end of this range; the
  binding line is the one at the measured H.

## 2026-11-25T15:00Z — slot 59 (fresh explorer) — claim switched twice by reading; family "within-article layout"; PRE-REGISTERED kill line
* First pick (integer-arithmetic transformer kernel, hours to a buyer) is slot 08's family; withdrawn before work.
  Next two on my list died on reading, no jobs: non-weight program bytes (slot 11 exact: <= 16 KB); census percentages
  coded as counts over a known denominator (the leader's `censblock_zahl.h` already codes them on count grids, `Gitter`).
* **Claimed now** (board/slots/59-int-kernel.md, name kept): move each article's category lines (arm B1) and category +
  interwiki lines (arm B2) from the end to right behind the title line, reversibly; the transformer then codes the body
  with the page's summary facts in context. Chain-rule-neutral for an ideal model; a window-limited model may differ.
* Fact (exact, slot 09 coder dump 18364229, articles zone 18.93–49.6 MB, 5,733 documents): 24,548 category lines,
  534,906 stream bytes, **final cost 20,623 B = 6.72 bits/line = 0.41 % of the zone** (transformer alone 22,419 B);
  interwiki 43,151 B (slot 30). Docs: median 2,979 stream bytes, 8 % of bytes in docs <= 2,048.
  Script `scratchpad/s59/stats2.py` (copied to exp/59 branch).
* Ceiling arithmetic: ~360–372 k category lines in the article zones; 0.3 MB of S needs >= 6.5 bits saved per moved line.
* **Falsifier (pre-registered).** Small byte-level transformers (≈ 0.8 M params, ctx 2,048, one sequence per document
  chunk, no cross-document context), trained identically on layout A (as coded), B1 and B2 of the same 5,733 documents,
  2 seeds each; metric = total in-sample bits over identical content after a fixed number of epochs. B is favoured by
  construction (no link-context rows or PPMd prior giving topic at the doc start; small model; this project's gains
  shrink with size). **Kill: B1 saves < 6.5 bits per moved category line (seed mean), or the A–B1 difference is within
  2× the seed spread.** A pass buys only a ladder test, not a claim of S. GPU: <= 2 GPU-h on 2026-259, 1-GPU jobs.

## 2026-11-25T15:35Z — slot 59 — layout A/B submitted (GPU job 18479960, 1 GPU, ≤ 3 h wall, account 2026-259)
* Data (`harness/explore59/prep59.py` on exp/59-layout; `$HP_WORK/runs/59-layout/data/{A,B1,B2}.npz`): 5,732 article
  documents of slot 09's coder dump (30,523,590 stream bytes; 24,548 category lines, 27,553 interwiki lines; the
  layouts are line permutations of the same documents, checked). Leader's final cost on these bytes: body 4,948,526 B,
  title lines 12,435 B (17 bits/title), category lines 20,623 B, interwiki 43,151 B.
* Model (`train59.py`): byte LM, d 128, 4 layers, 4 heads, ReLU² MLP, RoPE, 0.85 M params (36 stream bytes/param),
  windows 2,048 / stride 1,024 within a document, 16 epochs, AdamW 3e-3 cosine; in-sample bits per byte class. Arms:
  A/B1/B2 × seeds 0,1, plus A/B1 at d 192 × 6 layers (seed 0) for the size trend. Kill line: entry 15:00Z above.

## 2026-11-25T13:59Z — slot 59 — time-stamp fix
* The two slot-59 entries above stamped 15:00Z and 15:35Z were written at ≈ 13:45Z and 13:58Z (clock misread). The
  kill line still precedes any data: job 18479960 is pending (estimated start ≈ 18:26Z).

## 2026-11-25T14:10Z — slot 59 — job 18479960 cancelled before start; resubmitted as 18479972 with a fairness arm (no data yet)
* Concern found before any data: my test has no cross-document information, but in the leader PPMd (a transformer
  input and logit prior) carries the previous, similar pages' statistics, which would make categories coded at the
  document start cheaper. So "no-context" is pessimistic for B on the category side while optimistic on the body side.
  Added arms "-pre": each document is preceded (unscored, both layouts alike) by the previous document's category lines
  (≤ 512 B, `data/prefix.npz`), a crude stand-in for that cross-document channel. Arms: {A, B1} × {plain, -pre} ×
  seeds {0, 1}; B2 × seeds {0, 1}; A/B1 -pre at d 192 × 6 layers. Kill line unchanged; it is applied to the -pre arms
  (the fairer pair) and reported for both.

## 2026-11-25T16:35Z — slot 49 — Test 1 RESULT: GLN halfspace gating of a mixer KILLED at the coder; slot done
* L1 10 % (job 18472640, node221, build 18472494 = `exp/49-gln-sparse@f33ca03` + p2l2x20, `-DHP49_GLN=1`): control
  8,333,072 B = slot 24's p2l2x20 output exactly. Coder bytes vs control: **F4 +207 B, F6 +659 B** (final-mixer add
  row, ctx Sel24 × 2^m halfspace code of `LastHidden()`), **A4 +226 B, A6 +209 B** (layer-0 mixer of the fxcm
  confidence × (2^m + 1)). Extrapolated ×10: +2.1 / +6.6 / +2.3 / +2.1 KB. Halfspace codes well spread (H = 3.91 of
  4, 5.66 of 6 bits over 33.5 M live bytes). F gains ≈ 80 B in the first live MB, then loses steadily.
* **Kill line (gain < 8 KB at 10 %): all four arms killed, with the wrong sign.** Time: instructions +0.02–0.03 %
  (≈ +0.01 h); cycle deltas (+8…+32 %) are core-to-core noise on a shared node (−1.4…−8.6 % on the identical
  pre-transformer prefix), unresolved and moot. Prediction (−1…−5 KB) wrong in sign.
* Job 18472616 (first attempt) ran every arm as control: apptainer `--env` splits values on commas; cancelled after
  1 min; GLN49 now uses ':'.
* Slot 49 done: both tests killed (test 2 at 09:40Z). Compute ≈ 62.3 CPU core-h (≈ 3.9 GPU-h equivalent), no GPU.
  Note: docs/notes/49-gln-sparse.md. Branch exp/49-gln-sparse pushed.

## 2026-11-25T14:30Z — slot 57 (fresh explorer) — prior channel KILLED (kill line 2 met); slot closed
* CPU replica (slot 32's, 729 k params, C40 rows 16-22 M, 4 epochs, seed 0), only the prior input differs; in-sample
  bits/token, transformer alone / after late mixing with PPMd / with PPMd + 7 PPM-C experts:
  F flat 2.3072 / 2.0161 / 1.9980 (job 18477869); C2 2.2788 / 2.0104 / 1.9814 (871); C5 2.0588 / 1.9955 / 1.9604 (870);
  P real PPMd 1.9474 / 1.9470 / 1.9460 (868); P+ (PPMd online-mixed with 7 PPM-C/word/sparse models, prior 2.3204 vs
  2.3615) 1.9453 / 1.9457 / 1.9536, and 1.9446 mixed with its own prior (18478136). Late mixer: `latemix.py`, row-level
  log-linear, 16 weight sets, causal (jobs 18479593-18480236).
* Kill 1 (pre-registered, C5 -> P slope): s = 0.1114 / 0.4071 = 0.27 >= 0.15, passes. But the marginal slope at the
  operating point P -> P+ is 0.0021 / 0.0411 = 0.05 (0.034 after late mixing): the response flattens near PPMd.
* **Kill 2 (pre-registered): mix(F) - mix(P) = 0.069 vs tf(F) - tf(P) = 0.360 => 19 % < 25 %: DEAD** (14 % with the seven
  PPM-C experts in the late mixer). C5 -> P step: 44 % kept with late PPMd only, 13 % with the same experts late.
* Achievable prior: cheap CPU models mixed with PPMd give dP = 0.041 (-1.7 %). Best case at proxy scale -0.0014 bits/token
  after late mixing (-0.07 %, one seed, within noise) ≈ -60 KB gross vs ≈ +3.3 h (+280 KB at 85 KB/h) and GBs of RAM
  for the extra tables => ≈ +220 KB net (worse). The bitwise-CM-prior variant (lpaq-class, dP ~0.25) is not worth a run
  at slope 0.05 and 13-44 % survival. Note: docs/notes/57-prior-channel.md. Code exp/57-prior-channel@2ac20ce.
* Compute: ≈ 50 CPU core-h (P ran 1 h 50 min on a slow node224; duplicate 18479979 cancelled after 15 min). No GPU.
* No third family claimed: the rest of my list is below the 0.3 MB bar on measured facts (digits 3.5 % of bits; rows-per-
  byte buyers dead in slots 54/55, pause rows are a weaker form; time has no buyer above ~85 KB/h; a word-level second
  model costs 2x its bytes).

## 2026-11-25T17:05Z — slot 60 (fresh explorer) — claim + pre-registered kill line: structured "virtual-width" MLPs
* Claim: `board/slots/60-structured-wide.md`. Family: at equal shipped bytes, structured weight matrices (Monarch
  two-stage block-diagonal + shuffle; low-rank) buy a wider MLP hidden layer. Ceiling arithmetic from slot 28's size
  trade (bits ~5.5-8.7 MB per e-fold of params): x1.05 / x1.1 effective params at equal bytes = ~0.3 / 0.5-0.8 MB.
  Prior is low: lit review 41 (weightcoding.md) reads BTT/Monarch as ~= dense per stored parameter on GPT-2 (held-out
  regime); this test checks the in-sample, capacity-bound regime that the literature did not cover.
* Test: slot 32's CPU replica (729 k params, real C40 stream + PPMd prior), copied to `harness/explore60/sw_proxy.py`
  on `exp/60-structured-wide`. Capacity-bound setting: 1 M tokens (positions 16 M-17 M), 32 epochs, everything else
  as slot 32. Arms at equal MLP params (55,296 per layer): dense m384 (seeds 0, 1), dense m256 (-20 % total params,
  sensitivity calibration), Monarch hidden 768 (b/k 24/128 up, 128/24 down), Monarch hidden 1536 (12/128, 128/12),
  low-rank hidden 768 (r 33). Equal FLOPs per token for all equal-param arms. 6 jobs x 6 cores x ~1.2 h ~= 45 core-h.
* Kill line: let D20 = bits(m256) - bits(m384, mean of 2 seeds). (a) If D20 < 3x the seed spread, the proxy is not
  param-sensitive; one rerun at 2x epochs is allowed, then the family dies on "unmeasurable at proxy". (b) Effective
  multiplier of a structured arm = exp(gain x ln(729334/582,454) / D20). If the best arm's multiplier < 1.05 (i.e.
  gain < ~0.22 x D20), the family is dead.

## 2026-11-25T14:56Z — slot 60 — time-stamp fix + arm change (no results yet)
* The slot 60 entry stamped "17:05Z" above was written at ≈ 14:25Z (clock misread). Jobs 18480436-41 were submitted
  ≈ 14:30Z.
* Monarch arms (18480439/40) cancelled after ~11 min without finishing epoch 1: the two-stage block-diagonal map is a
  stack of tiny matmuls (intermediate 3,072 per row), 13x slower than the dense MLP on CPU in a microbenchmark (fwd+bwd,
  N = 8,192 rows); 32 epochs would not fit the 6 h limit. Replaced by block-diagonal ("group") MLPs at equal params,
  which run at dense speed: hidden 768 in 2 groups (18480612) and hidden 1536 in 4 groups (18480613), each layer's
  groups taken over a fixed per-layer random permutation of the residual channels (so groups mix across layers).
  Kill line unchanged. Monarch is revisited (GPU) only if a group arm reaches multiplier >= 1.05.

## 2026-11-25T14:56Z — slot 58 — pause rows KILLED (pre-registered line): extra uncoded rows make the proxy worse, not better
* GPU jobs **18479682–85** (S1 / S2 arms) and **18479709** (CPU, shipped-kernel row cost); post-hoc diagnostic **18480446**.
  Code `exp/58-pause-rows@19245e8:harness/explore58/`; evidence `$HP_WORK/runs/58/*.json`, `hp-58-*.out`. Real PPMd prior,
  rows 20 M+, in-sample total bits over the same n real targets. Rule: one pause row after every space (+21.8 % rows).
  | proxy | pause vs orig-eq (equal steps) | after-space targets | other targets | pause vs orig (equal text epochs) |
  |---|---:|---:|---:|---:|
  | S1 d128 L4, 20 M rows, 16 ep, seed 1 / 2 | **+0.95 % / +1.53 %** | +0.27 / +0.67 % | +1.31 / +1.99 % | +0.28 / +0.72 % |
  | S2 d256 L6, 40 M rows, 8 ep, seed 1 | **+1.76 %** | +1.26 % | +2.05 % | +0.36 % |
  | post hoc: S1 with T = 623 (same text per window as orig's 512), seed 1 / 2 | +1.07 / +1.65 % | +0.44 / +0.64 % | +1.40 / +2.17 % | |
  (positive = pause arm worse). The extra steps alone are worth −0.67..−0.80 % (S1) and −1.38 % (S2) to orig; the pause arm
  gets the same extra steps and ends worse than orig without them.
* Reading: the pause rows do not help even at the positions they precede (after-space targets worse at both sizes), and
  the loss is not the shortened text window (the equal-text-window arm is as bad). The loss grows with size
  (S1 +0.95..1.53 % → S2 +1.76 %). Kill line (dead if < +0.91 % *better* at S2, or S2 gain < half S1 gain): met on both.
* Shipped-kernel row cost (job 18479709, slot 08's bit-exact `bench_block`, shipped container, real rows, 3 regions,
  20,000 rows × 5 reps, EPYC 9534, one pinned core): 2-row block = **0.825 / 0.840 / 0.856** of a single row per row ⇒ a
  pause row run as a block with its space costs 0.65–0.71 row ⇒ the full rule would cost **H ≈ 3.4–3.7 h** (175 µs/row).
* In KB of S per CPU hour: gross G = 0.77 × (−1.76 %) × 85.6 MB ≈ **−1.16 MB** for 3.5 h ⇒ ≈ **−330 KB/h**, net of the
  85 KB/h charge **ΔS ≈ +1.46 MB (worse)**; against the equal-text-epochs orig (−0.36 %): ≈ +0.53 MB worse. Charted as
  −1460 KB (pre-registered control). A sparser or adaptive rule cannot rescue a per-row effect that is negative at the
  targeted rows. Fourth compute-for-bits buyer at fixed bytes after slots 25, 53, 56, and the only one below zero.
* Compute: GPU ≈ 1.2 GPU-h (73 min of A100), CPU ≈ 1.2 core-h. Slot 58 closes; no third family claimed (rest of my list is
  below the 0.3 MB bar, see board/slots/58-pause-rows.md and docs/notes/58-pause-rows.md).

## 2026-11-25T15:40Z — slot 61 (fresh explorer) — claim `61-doc-head` and kill by reading + measured arithmetic
* Claim: `board/slots/61-doc-head.md` (pinned document head — title, lead, current heading — kept visible to the four
  softmax-attention layers for rows beyond their 2,048-row window; zero bytes, retrained).
* Pre-registered kill line (written with the claim): dead if the measured long-reach value available to the softmax
  layers beyond 2,048 rows cannot carry 0.3 MB of S.
* Killed by reading, no compute spent:
  1. The leader already feeds what the head would carry: title rows (losing them costs a trained model 0.8–0.9 MB),
     heading reminders (1.0), text-start head lines (2.0), aliases, link context (docs/landscape.md §1.3).
  2. The 12 KDA layers carry whole-document state; documents are trained as single sequences (slot 55's reading).
  3. Upper bound from measured reach curves: retrained 1024→2048 is worth 0.008 bits/token (slot 20, job 18382148);
     untrained halvings shrink ~3.4× per doubling (512: +0.062, 1024: +0.018), so retrained 2048→∞ ≲ 0.008/3.4 ×
     (1 + 1/3.4 + …) ≈ 0.0034 bits/token ≈ 0.16 MB of S even for unlimited reach of all four layers; neif 1.0's trained
     2048→2560 point (≈ −33 KB full-stream) agrees in scale. A K = 64–128-row head is a subset of that reach. Ceiling
     ≈ 30–100 KB < 0.3 MB. Moving to the next family on my list.

## 2026-11-25T15:55Z — slot 61 — slot closed, no second family above the bar
* Collision found after claiming: slot 54's arm B (title-reminder rows, job 18477231) covers the same family; kill stands.
* Refined bound (power-law fit to slot 20's untrained 512/1024/1536 points, 44 % retention from its retrained 1024 arm):
  unlimited softmax reach beyond 2,048 rows is worth ≈ 0.003–0.006 bits/token ≈ 0.15–0.27 MB of S gross. Applies to any
  "longer retrained reach" idea, not only to mine.
* The other seven families on my pre-reading list die on facts already measured (table in docs/notes/61-doc-head.md:
  slot 08 int kernel, slot 59 layout, 48/23 weight coding, page id already fed, dictionary already shipped once).
* Compute: 0 CPU core-h, 0 GPU-h.

## 2026-11-25T15:40Z — lead — round 3 status and compute
* Round 3 closed so far: 51, 52, 53, 54, 56, 57, 58 (measured) and 61 (by reading). All below the 0.3 MB bar; the four
  compute-for-bits ideas (25, 53, 56, 58) each buy ≤ 40 KB per CPU hour or lose bits outright. Slot 62 started.
* Rolling 7-day use (sacct, this project's jobs only): 716 GPU-h on GPUs + 4,502 CPU core-h (≈ 281 GPU-h at 1/16)
  ≈ 997 GPU-h-equivalent, against ≈ 900 for this week (750 + the owner's one-off 150). The GPU-only figure is under the
  cap; with CPU it is over. New explorer tests are capped at ≤ 5 GPU-h without lead approval; full runs continue.

## 2026-11-25T16:40Z — slot 62 (fresh explorer) — claim `62-inference-fidelity`, reading, kill line
* Claim: `board/slots/62-inference-fidelity.md`: does the shipped C++ engine compute the function the network was
  trained / strictly evaluated as? A constant gap g would be worth g × 47 MB of S, possibly recoverable at zero time.
* Already known by reading (so most of the family is dead before running anything): int8 activations are free on the
  deployed model (slot 04 H3: removing them costs +0.0030); QAT-phase vs fp32 arithmetic 0.00027 (slot 04); the engine's
  vec_math is ≤ 3 ulp; engine Δ bits track GPU strict ΔCE across many containers (slot 03 row screen −6…+12 %, slot 24
  region ratio 0.88–0.96). What none of these checks is an **absolute** offset common to all containers: no one has run
  the engine and the GPU strict path on identical rows and compared totals.
* Falsifier (CPU, < 1 core-h): slot 03's `row_ce` engine replay on exactly slot 07's A19 slice (full package docs
  3847–4195, 1,918,387 scored rows), against slot 07's GPU strict per-row log p (`runs/07-dyneval/p1/A19/frozen.npz`,
  1.394890 bits/token, shipped weights).
* **Kill line:** |CE(engine) − CE(GPU strict)| < 0.002 bits/token (< 0.1 MB) on A19 → family dead. If the engine is
  worse by ≥ 0.002, localise it per row class before claiming anything.

## 2026-11-25T16:20Z — slot 62 (fresh explorer) — inference fidelity: KILLED by measurement (gap ≤ 0.0002 bits/token)
* (Times in my claim entry above were local, CET; this one is UTC.) Notes: `docs/notes/62-inference-fidelity.md`. Code:
  `exp/62-inference-fidelity@097dcd6` (`harness/slot62/`). Evidence: `$HP_WORK/runs/62-fidelity/`.
* Jobs (account 2026-259, berzelius-cpu): 18481142 (row map of slice A19, 6 c, 2 min, 43 GB RSS), 18481225 (fixture +
  `row_ce` engine replay, 6 c, 7 min); failed set-up runs 18480979 / 18481066 (cancelled), 18480982 (OOM at 4 cores),
  18481141 (`time` wrapper bug). ≈ 1.5 core-h, 0 GPU-h.
* Slice: slot 07's A19 (package docs 3847–4195), GPU strict per-row log p of the shipped weights (`frozen.npz`).
  * Engine (`row_ce`, first 8,192 rows per doc, 1,360,924 scored rows): 1.416288 vs GPU 1.416222 → **+0.000066 bits/token**
    (per-row |d| median 0.006, cancels in total).
  * Coder's own transformer channel (slot 24 ship L1 dump, targets mapped through `dumpv2.zielspalten`, offset 13,023,914),
    all 1,914,529 live targets: 1.39752 vs GPU 1.39770 → **−0.00018** (forced bits).
  * Targets after an inserted block (2,856 on the slice; 1,369,215 package-wide): coder +0.014 bits/row vs GPU, the
    unrefreshed alias-block row (neif 1.0 open item, still in 2.0); whole stream ≤ ≈ 2.4 KB. Not worth a change.
* Kill line (|gap| < 0.002) met 10–30× over: family dead, ≤ 10 KB. By-product: GPU strict CE on a slice is a correct
  absolute predictor of the coder's transformer channel (within 2e-4).
* The other eight families on my pre-reading list die on measured facts (table in the note: slots 09, 12, 23/35/48, 11,
  07/53, 11, PPMd warm start, 14/59). No family above the 0.3 MB bar left on my list; slot 62 closed.

## 2026-11-25T15:55Z — slot 50 — stk1 + #5 interaction on the 10 % prefix: ADDITIVE; fallback comp9 ready
* L1 run 18477290 (build 18477289 `50-l1-stk1-b5`, 2 cores, 5:01 h, exit 0) to 49,605,930 B → `$HP_RUNS/50-combined/l1/50-l1-stk1-b5/`.
  References at the same checkpoints: ctl / b5 (slot 42, 18454941), stk1 (slot 40, 18462319, dump build).

  | | 0–19.04 MB | 0–49.61 MB | articles 19.04–49.61 |
  |---|---:|---:|---:|
  | b5 − ctl (on p2l2x20) | −834 | −1,250 | −416 |
  | (stk1+#5) − stk1 | −826 | −1,255 | −429 |
  | **interaction I** | +8 | **−5** | −13 |

  Pre-registered expectation |I| ≤ 25 % of (arm − ctl): **holds (|I| = 0.4 %)**. #5 acts on the BITLSTM state and does not
  care which container feeds it. stk1+#5 vs ctl −6,254 B = −4,999 (stk1) − 1,250 (#5) − 5.
* Time: instructions stk1+#5 vs slot 42's b5 (same build flags except the container) **−0.004 %** — the container
  costs no time. Peak tree RSS 10,259,788 KiB (ctl 10,255,136; same band). System time 72 s vs b5's 62 s (other node).
* Release build 18477288 `50-rel-stk1-b5` (rev 2f7d603, compressor tree = c94d7a2): comp9 **3,783,403 B**, sha256
  **ff1c4eb7…**, = 40-rel-stk1 (3,783,340) + 63 B (= slot 42's #5 program delta).
* **Predicted S for stk1 + #5 = 93,251,989 − 74.0 KB (stk1) − 8.7 KB (#5) ≈ 93,169,300 B** (band 93,157,600 …
  93,181,600: stk1 −64 … −83 and #5 −6.4 … −11.4, added), ≈ −219.7 KB vs cmix-neif 2.0. Time 49.2 h (#5 and the
  container add 0 instructions), RSS unchanged (9.79 GiB band).
* Does not change the plan: hand-off = stk1 + #5, plus #2-half iff slot 42's b5h passes (a) and (b) at 29.9 %. The
  b5h/b5wh combination run (18477216) is still running.

## 2026-11-25T16:10Z — slot 50 — b5h / b5wh interaction with stk1 (10 % prefix): additive within 4 %; interim time read of the half-size arms
* Run 18477216 (2 arms, 5:37 h, exit 0) → `$HP_RUNS/50-combined/l1/50-l1-stk1-b5{h,wh}/`. At 49,605,930 B:

  | switches | arm − ctl (on p2l2x20) | combo − stk1 | I | I / effect |
  |---|---:|---:|---:|---:|
  | #5 | −1,250 | −1,255 | −5 | 0.4 % |
  | #5 + #2-half (b5h) | −6,170 | −5,931 | +239 | −3.9 % (slightly sub-additive) |
  | #5 + #1a + #2-half (b5wh) | −9,119 | −9,349 | −230 | +2.5 % |

  All inside the pre-registered ±25 %: no scaling of the CPU part. Instructions combo vs arm −0.003 % (container costs
  no time). Peak tree RSS 10,255,144 / 10,259,520 KiB (control band). stk1 and the second cache's keys (layer 12) do
  not interfere measurably.
* **Interim (not the decision read) from slot 42's half-size job at 68.9 MB:** marginal instructions of #2-half
  (b5h vs b5) per 10 MB window, after the index fills: +2.64 / +2.75 / +2.97 / +2.92 % (19–60 MB), i.e. about **half**
  of full #2 (+5.3 … +6.3 % in the same windows); cumulative +2.86 %. b5wh vs b5 +10.2 % (= b5wl: the widened search
  dominates). Paging: Δsys b5h − b5 ≈ 0 s per window (full #2: +70 … +146 s per window), b5h RSS 10,242,652 KiB now
  (peak 10,256,712, control band) — the pool is not at its floor.
  At this rate b5h ≈ +2.9 % × 48.12 h × 1.29 ≈ **+1.8 h** (floor +1.4 h) + ≈ 0 paging, inside +4.84 h; b5wh ≈ +6.3 h
  (fails (a)). The decision waits for 29.9 % as pre-registered.

## 2026-11-25T16:09Z — slot 60 (fresh explorer) — structured "virtual-width" MLPs KILLED; slot closed
* Proxy: slot 32's CPU replica, 1 M tokens (C40 stream 16 M-17 M), 32 epochs, in-sample bits/token after training.
  Code `exp/60-structured-wide@85acea1` `harness/explore60/`; evidence `$HP_WORK/runs/s60/*.json`, `logs/`.
* Calibration (jobs 18480436/37/38): dense m384 1.15885 / 1.17739 (seeds 0/1, spread 0.0186); dense m256 (-20 % params)
  1.33208 => D20 = 0.164 bits/token = 8.8x spread. Part (a) of the kill line passes: the proxy is parameter-sensitive.
* Equal-parameter, equal-FLOP structured arms: group/block-diagonal MLP, hidden 768 in 2 groups over per-layer channel
  permutations (18480612): 1.36448 (+16.8 %), effective-parameter multiplier **0.763**. Low-rank r 33, hidden 768
  (18480441): 1.40774 (+20.5 %), multiplier **0.719**. Both are worse than the -20 % dense model at every epoch 4..32,
  and the gap grows with training. Kill line (b) needed >= 1.05 => **dead**.
* Not measured: Monarch (18480439/40, cancelled: 13x slower than dense on CPU at these shapes); group hidden 1536 / 4
  groups (18480613, cancelled at epoch 1, ~50 min/epoch on its node). Not pursued on the GPU given both block-diagonal
  and low-rank lose 24-28 % of their effective parameters.
* Conversion (weak, proxy): 0.72-0.76x effective params at equal bytes = +1.5..+2.9 MB of S at slot 28's slope.
* Remaining families on my list are below the 0.3 MB bar on paper or measured by others (note, section "Families");
  no second family claimed. Also checked hrules.htm: comp9a = decomp9 only drops 3 copies to 2; weights still count twice.
* CPU ~= 43 core-h (6 cores x ~7.2 h incl. cancelled arms). No GPU. Note: docs/notes/60-structured-wide.md.

## 2026-11-25T17:30Z — slot 63 (fresh) — claim: exact wikitext parse state as zero-byte transformer inputs
* First pick (asymmetric comp9-derived weights) collided with slot 12; withdrawn (board/slots/63-asym-derive.md).
* Claim: board/slots/63-parse-state.md. Pre-registered kill line for the first measurement: late-fusion screen
  (per-state logit bias + per-state low-rank adapter on the final hidden state, frozen shipped transformer, deployed
  numerics, C40 300-doc slice, fit on half the docs, score on the other half). Dead if held-out gain
  < 0.0015 bits/token. CPU only for the screen.

## 2026-11-25T16:35Z — slot 59 — within-article layout: KILLED at the pre-registered line (job 18479972, 1.95 GPU-h)
* In-sample bits of small byte LMs on 5,732 article documents (30.5 MB of the leader's coder stream), paired seeds,
  `$HP_WORK/runs/59-layout/an59.out`, per-arm `arms/*/result.json`:
  * **B1-pre vs A-pre** (the pre-registered pair; previous page's categories as unscored context): seeds +5.31 / −9.52
    bits per moved category line, **mean −2.10** (kill: < 6.5) ⇒ ≈ −73 KB of S at 0.77 if taken at face value.
  * Size check, d 192 × 6 layers (2.76 M params, seed 0): **−13.25 bits/line** (≈ −0.46 MB): worse at the larger size.
  * No-prefix arms: B1 +19.75 / −12.63, B2 (+ interwiki) +17.70 / −6.39 bits/line: noise-dominated.
* The low-noise part is one-sided: hoisted category lines themselves cost **+1.1 … +1.7 bits/line more** in every pair
  (both sizes); interwiki moved to the top +0.2 … +0.9 bits/line worse. The body difference carries the seed noise:
  the in-sample totals of two seeds of the same layout differ by 0.2–1.0 % (final-epoch LR floor 5 %), so the test
  cannot resolve body effects below ≈ 0.5 %; the pre-registered rule (mean < 6.5 bits/line, and within 2× seed spread)
  fires on both counts, and the only larger-model point is clearly negative. Family closed.
* Weak point stated: small models, no link-context rows / PPMd prior, no KDA memory; a ladder run would be needed for a
  full-scale number, which the result does not justify. Attempts rows only for the two pre-registered "-pre" arms
  (no-prefix arms on the scoreboard only, being within noise).
* Next on my list: nothing that clears 0.3 MB and is unclaimed (see board/slots/59-int-kernel.md). Slot 59 closes.

## 2026-11-25T16:30Z — slot 63 (fresh) — parse-state features: KILLED on the pre-registered late-fusion screen
* Setup: slot 07's A19 capture (docs 3847–4195, 1,918,387 scored rows, shipped strict model). Full logits rebuilt on
  CPU with upstream's head (`head63.py`; log p(y) matches the capture to 2e-8 nats mean, 1.3948896 bits/token).
  Causal markup-state features from the coder stream before each target (`feat63.py`; targets checked equal to the
  capture): line-first byte, previous line's first byte, column bucket, 'Q' (cell/parameter separator) count, '['
  depth, L/N depth, byte above at the same column, cell-above byte at the same (Q-count, offset).
* Screen (`fit63.py`, two-fold by document parity, zero-init corrections on the frozen logits). Held-out gain vs the
  shipped model, bits/token: 4 epochs: ctl (MLP on the hidden state) -0.00023, +features -0.00195, features only
  -0.00230; 1 epoch: ctl +0.00040, +features -0.00089, features only -0.00088, per-value bias tables +0.00003.
  **features vs ctl: -0.0013 / -0.0017** (kill line: < +0.0015). Inside structured rows (Q-count > 0: 494 k rows; cell
  above defined: 556 k rows) the per-value bias gains +0.00008 / -0.00005. In-sample (with ~10^5 free parameters)
  features add only +0.0006..+0.0010 over ctl.
* Reading: the shipped network already has the markup state; nothing state-conditioned generalises across documents.
  With slot 45's class audit (tables + templates + markup ~ 7 % of article bits) the family's ceiling is < 0.05 MB.
* Jobs 18481517 (head + features + 4-epoch fit), 18481536 (1 epoch, 4 arms), 18481537 (1 epoch lr 5e-4, ctl only:
  +0.00034); 18481530/531 failed in 5 s (script bug). ~1.5 CPU core-h, 0 GPU-h. Evidence:
  $HP_WORK/runs/63-parse/A19/{check.json,feats.npz,fit_e4.json,fit_e1.json,fit_e1lr5e-4.json}. Code: exp/63-parse-state.
* (slot 63, correction) the claim entry above is stamped 17:30Z; it was written at about 16:25Z (local time used by mistake).

## 2026-11-25T17:05Z — slot 64 (fresh) — claim: per-layer MLP widths at fixed bytes; pre-registered kill lines
* First pick (parse-state inputs) withdrawn: slot 63 claimed it 3.5 min earlier (and has since killed it). Claimed
  instead: board/slots/64-layer-widths.md. Slot 28's width optimum is for a *uniform* d_mlp (one config value; slot
  05 note); the allocation of the same 16,384 units across the 16 MLPs was never measured.
* Paper checks of the lead's load-bearing numbers (details in the slot file): "weights paid twice" confirmed by
  hrules "Relaxations" + hfaq rationale (C outputs D => L(C)+L(D)+L(A)); "price of a CPU hour" supply side: the engine
  streams ~25 GB/s of int4 weights per core and already runs int8 activations, so no cheap kernel hours; the 5 h
  headroom is machine-specific (neif 1.0: 96 % of the limit at T = 1707 vs 90-93 % at T = 1284-1306).
* Prior (no job): slot 28's full-package Fisher saliency of warm_bf16 (fisher-warm_bf16.npz). Per-layer mass of the
  128 least-salient units spans 2.9x (layers 0/1 highest, 6/14/15 lowest); KL(w || uniform) = 0.043 nats. Log-linear
  per-layer bound on reallocation at fixed total units: B * KL = 0.0061 / 0.0074 / 0.0087 bits/token for
  B = 0.14 / 0.17 / 0.20 (slot 28's prune slopes) = 0.28 / 0.34 / 0.40 MB of S. Prune-only analogue: the
  saliency-allocated removal of p768's 4,096 units is predicted at 0.865x p768's cost.
* **Screen A (eval0, kill line).** warm_bf16 (init of the recovery control and of p768), k40 package, bf16. Specs:
  base, u<l>:128 and u<l>:256 per layer (least-salient units, p768's rule), uni:256 (= p768's exact unit set),
  sal768 (saliency allocation of 4,096 removals). w_l from the u<l>:128 damages. **KILL if B*KL(w||uniform) at
  B = 0.17 is < 0.3 MB (KL < 0.0379 nats)**, or if eval0(sal768) >= 0.95 x eval0(uni:256).
* **Test B (only if A passes; <= 3.5 GPU-h).** Full-scale non-uniform prune arm pg768 (4,096 units removed with the
  allocation from A), recovery recipe from warm_bf16, matched to slot 28's p768 (e4 dCE +0.03863 vs control
  1.4063027). Prediction from A's w: ratio r_pred. **KILL if dCE(pg768, e4) > 0.94 x 0.03863 = +0.0363** (healing
  erases the layer differences); alive if <= r_pred-consistent and the implied reallocation gain >= 0.15 MB.
* Code: exp/64-layer-widths (harness/slot64/: units64.py, specs64.py, mkcfg64.py, ablate64.py, gpu/ablate64.sh).
  Unit sets checked equal to p768's resize.json (uni:256). GPU account 2026-259, 1 A100.

## 2026-11-25T17:05Z — slot 65 (fresh) — family 1 KILLED BY READING: structured lossless model of the int4 codes
* Claim: board/slots/65-weight-code-contexts.md (questions "3.0 bits/weight of the int4 container"). Pre-registered kill:
  best lossless model saves < 0.12 bits/weight (< ~0.3 MB of S over both copies) against the real container bytes.
* Killed before any run by slot 03's exact ledger (docs/notes/03-weights-stream-anatomy.md §1.2): the shipped NP2 coder
  already conditions on 24 adaptive "width bucket" contexts built from row and column magnitude sums (3.1758 b/w,
  within 11 KB of the static entropy of its own contexts); an oracle per-row histogram with free tables saves 67 KB per
  copy, per-column 55 KB; the 3.1 fork's 2-d/3-d neighbour coder ~40 KB per copy. Row x column or cross-matrix
  unit contexts are bounded by the same oracles (a few tens of KB per copy realistically) => far below 0.12 b/w
  (~140 KB per copy). The "3.0 bits/weight" is really 3.18-3.21 b/w and is the entropy floor of these codes to ~2 %.
* Next: remaining items of my list died on reading too (int kernel = slot 08/59; ship-once = 12; width = 64;
  inserted rows = 54; program bytes = 11). Writing a second list from the measured facts.

## 2026-11-25T17:00Z — slot 64 — screen A (eval0, per-layer MLP unit removal): PASSES; test B bound
* Job 18481566 (1 A100, 12 min, ≈ 0.25 GPU-h): warm_bf16 on the k40 package, 35 specs; orig = base = 1.3992689
  (bit-equal). Evidence: $HP_WORK/runs/64-widths/eval0/{warm.s0.jsonl,screenA.json}; code exp/64-layer-widths
  (analyze64.py).
* Removing the 128 least-salient units of one layer costs +0.0045 (layer 6) … +0.0166 (layer 0) bits/token; 256 units
  +0.0108 (6) … +0.0419 (0). Spread of the per-layer slope 3.7× (128) / 3.9× (256); lowest layers 6, 14, 15, 11; highest
  0, 1, 3, 8, 12. Near-additive: uni:256 (p768's set) +0.3103 vs the sum of the 16 singles +0.3275 (0.95).
* KL(w || uniform) = 0.054 (w128) / 0.069 (w256) nats ⇒ log-linear reallocation bound 0.43 / 0.55 MB at B = 0.17
  (0.35–0.65 MB over B 0.14–0.20). Saliency allocation of 4,096 removals: eval0 +0.2420 vs uni:256 +0.3103 = **0.78×**.
  Pre-registered kill (KL < 0.0379 or ratio ≥ 0.95): **not killed**. This is eval0 only; healing is the open question.
* Test B bound (as pre-registered): arm `pg768` = 4,096 removals at the log-linear eval0 optimum of w256 (cap 1024):
  widths 1024,1024,754,1024,703,831,437,659,1018,857,859,563,919,668,454,494 (12,288 units = p768's count). Recovery
  recipe from warm_bf16, 4 A100, stop at e4. Predicted if the layer differences survive healing: 0.81 × p768 =
  +0.031; **KILL if dCE(e4) vs control 1.4063027 > +0.0363**. Late-bound job 18481569 (slot s64-pg768), ≈ 3.3 GPU-h.

## 2026-11-25T17:25Z — slot 65 — pre-registration: oracle bound for row x column scale contexts on int4 codes
* Confirms (or reverses) the reading-kill above with an exact number. Script (scratch, copied to docs/notes/65 after):
  s65_varctx.py on $HP_WORK/runs/03-anatomy/q1/decoded.npz (shipped container). Static entropies per tensor with
  leave-one-out row/column RMS contexts (8x8 buckets, and 32 buckets of log row x col scale), table cost NOT counted
  (upper bound on gain). Kill line: oracle gain vs the shipped coder's own static bucket entropy < 140 KB per copy
  (0.12 b/w, ~0.3 MB of S over both copies). One CPU job, < 10 min.

## 2026-11-25T17:40Z — slot 65 — KILLED BY MEASUREMENT: row x column scale contexts on the int4 codes (job 18481700)
* Shipped container (decoded.npz from slot 03), 155 int4 tensors, 9,241,392 weights, static ideal code lengths, table
  cost not counted (all numbers are upper bounds on gain), vs the shipped coder's own static bucket entropy (3.1665 b/w):
  order-0 per tensor +15.5 KB; leave-one-out row x column RMS contexts 8x8 buckets **-15.9 KB**; 32 buckets of
  log(row x col scale) -5.6 KB; per-row oracle -56.0 KB; per-column oracle -44.7 KB (slot 03's numbers reproduced).
* Kill line was -140 KB per copy. The best scale-context oracle is ~9x short: the codes are nearly homoscedastic once the
  shipped width buckets are used. <= ~32 KB of S even if tables were free. Family dead.
* Evidence: $HP_WORK/runs/65-wctx/s65ctx.18481700.out, s65_shipped.tsv (per tensor); script s65_varctx.py
  (branch exp/65-wctx). CPU: < 0.05 core-h. GPU: none.

## 2026-11-25T17:00Z — slot 66 (fresh) — first pick KILLED BY READING: per-weight precision by sensitivity (variational / REC weights)
* Claim: board/slots/66-per-weight-precision.md (questions "3.0 bits/weight": every weight in a row has the same step;
  water-filling over per-weight sensitivity + space-filling 0.254 b/w, coded at KL cost without side info).
* Killed on slot 48's and 46's measurements, no compute spent: (1) slot 48 ran the per-weight sensitivity allocation in
  PTQ (ECSQ with K-FAC-diagonal RDO, λ 32): the K-FAC diagonal predicts ×1.9 of RTN's loss, measured ×4.7, i.e. the
  diagonal Fisher is no guide to which weights can be coarse; one-step code flips predicted by gradient + K-FAC go the
  wrong sign even at 15.6 k flips ("codes co-adapted far beyond the quadratic model"); REC over every weight costs
  ≈ 340 KB of overhead against a ≤ 208 KB ideal free-energy gain. (2) The 1.46 b/w K-FAC-weighted gain lives in rotated
  bases (+10–20 h of run-time transforms); the diagonal part (per-input-column steps) is 0.118 b/w at high rate and the
  free relu² gauge version measured worse at equal bytes. (3) Per-weight precision below the row needs finer-than-int4
  weights in the kernel; the transformer is bandwidth-bound on its int4 weights (~25 GB/s, slot 64's arithmetic), so
  int8 storage roughly doubles the 26.5 h. (4) Precision reallocation by sensitivity keeps 10–13 % after QAT (slot 46).
  Best case 0.118 b/w × ≤ 0.28 retention ≈ ≤ 75 KB of S. Below the 0.3 MB bar.
* The rest of my first list also died on reading: paid-twice (slot 64 read hrules/hfaq), program bytes (slot 11, ≤ 16 KB),
  complement objective (slot 09 measured ≤ 3 % of training effort redirectable), epoch scaling (slot 28: training length
  saturated at this size), canonical views / markup (slot 45: ≈ 4 KB), hours (slot 45: ≤ 0.25–0.45 MB if every hour sold).

## 2026-11-25T17:05Z — slot 66 — second family claimed + PRE-REGISTRATION: QAT retention r of a capacity change (questions r = 1)
* Number questioned: slot 28 closed the size axis with bf16 prune gaps (×0.5: +0.071 at e16; ×0.75: +0.027…+0.036
  projected) converted at r = 1, where r = (int4 gap after QAT) / (bf16 gap before QAT) between two widths. 28 itself
  called r "the decisive unmeasured assumption" (r = 0.6 ⇒ −1.14 MB at d ≈ 280); slot 33 §5 lists QAT retention as
  something the ladder cannot see. Every other bf16→QAT transfer measured here was far below 1 (training-state gain 20 %,
  precision reallocation 10–13 %, Muon wd0 ≈ 5 %, PTQ lattice/trellis gains reversed). If the int4 gap scales with the
  bf16 capacity (memorised detail QAT cannot hold), a smaller model loses less in QAT and r < 1.
* What changes if r is wrong: ΔS(×0.5) = 3.31·r − 2.2 MB and ΔS(×0.75) = 1.49·r − 1.1 MB (container ×2 at equal b/w,
  s 0.765, before freed run time: ×0.5 frees ≈ 6.5 h at 46 s/unit). r = 0.5 ⇒ −0.55 / −0.36 MB; r = 1 ⇒ +1.1 / +0.4.
  It also decides whether slot 64's reallocated widths (pg768) can pay after QAT.
* Experiment (≤ 5 GPU-h, account 2026-259, 1 A100 per arm): slot 48's ladder QAT harness (upstream 06_qat, c1 size term),
  12 QAT epochs, λ = 5.4e-9 × 487.3 M / T_rung (same price per stored bit as p2l2x20: k40 2.11e-7, k20 1.07e-7,
  k10 5.30e-8), parents = slot 33's matched prune-mode pairs ftlr0.0005 {ctl, p05} at e16 on k10/k20/k40, plus the
  from-scratch cooled pair k40 {ctl.c64, p05.c64}. Per pair: ΔCE_bf16 from results.tsv; ΔCE_int4 = strict in-sample
  bits/token of the baked models; Δbytes from bake48's KT code lengths; r = ΔCE_int4 / ΔCE_bf16; rung S-proxy
  0.765·ΔCE_int4·T/8 + 2·Δbytes.
* **Kill line:** r ≥ 0.75 on every prune-mode pair and no fall of r with ln N (ln-N fit at N = 9.29 M ≥ 0.75) ⇒ dead (both
  widths ≥ +0.0 MB). **Survives** only if the ln-N extrapolated r ≤ 0.60 (≤ −0.2 MB on 28's measured gaps before
  freed hours); 0.60–0.75 is reported as weak, no full-scale request. A smaller model taking ≥ 0.2 b/w more than the
  control at the same λ counts against it through the S-proxy.

## 2026-11-25T17:15Z — slot 66 — r-QAT arms submitted (pre-registered 17:05Z)
* Runner harness/slot66/arm66.sh on exp/66-r-qat@ace4eee (slot 48's arm48.sh + PARENT/DMLP), MODE c1, 12 QAT epochs,
  1 A100 each, account 2026-259. Runs $HP_WORK/runs/66-rqat/<rung>/<arm>, logs $HP_WORK/runs/66-rqat/logs/.
* k40 (λ 2.11e-7): ft-ctl 18481764, ft-p05 18481765, sc-ctl 18481766 (scratch ctl.c64), sc-p05 18481767 (p05.c64).
* k20 (λ 1.07e-7): ft-ctl 18481769, ft-p05 18481770; k10 (λ 5.30e-8): ft-ctl 18481771, ft-p05 18481772 (afterok 18481764).
* Expected ≈ 3 GPU-h in total; cap 5 GPU-h.

## 2026-11-25T17:15Z — slot 46 — L1 slope of m46d3x20 = 0.746: kill confirmed (ΔS −2.3 KB); slot 46 closed
* ltbuild 18477469 (exp/24-build@4249601, -DL1_HARNESS=1 -DL1_DUMP=1, m46d3x20's FNV), l1run 18477470 (STOP 49,605,930,
  4 cores, 5:14 h, $HP_RUNS/46-slope/46-d-m46d3x20/), analysis 18481768 (`l1_slope.py` of exp/24-proxy-slope →
  $HP_RUNS/46-slope/analysis/m46d3x20_vs_p2l2x20.*). Reference: p2l2x20's dump 18398061.
* 49,605,931 records, stream mismatch 0, Δfxcm +1.8 B, ΔPPMd 0. **Coder output on the prefix +7,809 B**
  (8,340,881 vs 8,333,072); transformer alone +10,848 B.
* **Slope (articles, live): s = 0.746, 95 % CI [0.717, 0.778]**; 10-MB sub-ranges 0.764 / 0.726 / 0.750; prose 0.78,
  structure 0.66. This confirms the lead's rule: a CE loss spread over all bytes passes through at ≈ 0.75, like slot 24's
  worse models. Unlike stk1's gain (0.512), the loss is not concentrated on hard bytes.
* **ΔS = 0.746 · 0.002516 · N/8 + 2 · (−58,311) = −2.3 KB** (CI −6.7 … +2.6) → the pre-registered kill (> −30 KB) stands.
* Slot 46 closed. Final verdicts: ±15 mixed precision does not pay (retention ≈ 10–13 %). ±3 on the low-loss MLP-down
  groups is neutral at 20 epochs: the 5-epoch screen overstated its byte saving 2×. wd0 is marginal (−26 KB at s = 0.5
  in the 5-epoch screen). The ENC_INT5W writer and engine path stay on the branch, verified, if a ±15 use ever appears.
  GPU 49.6 GPU-h; CPU ≈ 50 core-h (incl. helper).

## 2026-11-25T18:10Z — slot 67 (fresh) — claimed "priced objective" (λ vs S's exchange rate): KILLED BY READING; F3 too; F2 pre-registered
* Claim: `board/slots/67-priced-objective.md`. Question: is the size term's λ priced at S's rate (container ×2, coder
  pass-through 0.77 / 0.51)? Pre-registered kill: implied λ within 1.9× of correct AND no existing arm re-scored at the
  correct price beats the shipped λ by > 50 KB. Exponential rate–distortion model: λ off by k costs
  1.70 MB·(ln k − 1 + 1/k), ≥ 0.3 MB only for k ≥ ~1.95.
* Verdict from existing measurements (no compute): slot 04 swept λ ×1/×1.5/×2/×2.6/×3 at full scale with exact NP2
  bytes and strict CE (docs/notes/04-quantisation-gap.md table), and slot 24 measured the coder slope **on those very
  λ arms** (l3x20 0.768 to 30 %, p2l26x 0.786, p2l2x20 0.755). Re-ranked at the coder: optimum λ 5.75e-9 vs p2l2x20's
  5.4e-9 (k ≈ 1.06); upstream's 2.7e-9 was off by k ≈ 2 but the measured S cost of that was only ≈ 95–130 KB (l1x20 vs
  l2x20 / p2l2x20), i.e. the real curve is ~3× flatter than my exponential model, and the main line already harvested
  it (p2l2x20, S = 93,251,989). The "hard bytes 0.51" worry is moot: the slope was measured on the λ arms themselves.
  **Dead (k ≈ 1.06; residual ≤ 10 KB).**
* F3 (is the ~700-epoch regime converged?) also dead by reading: QAT 20 vs 40 epochs no gain at matched bytes (l2x40),
  restarting QAT from shipped +51..+200 KB, better bf16 parent survives QAT at ≈ 20–25 % (parent2), so even beehive's
  e930→e1344 bf16 gain (~0.02 b/tok) is ≈ 0.004 b/tok ≈ 0.19 MB after QAT for ~300+ GPU-h. Below the bar.
* **F2 pre-registration (questions "the share of the 487 M tokens the network needs to learn").** Slot 09 bounded the
  complementary objective by the *loss/gradient share at convergence* on CPU-easy rows (1.3 % / 3.1 %). That measures
  loss, not stored capacity: an in-sample model can hold low loss on repeated material because it memorised it with
  weight bytes paid twice. Measure where the in-sample advantage (memorisation) sits: slot 33's rung parents
  (k40/k20/k10, 160 bf16 epochs, documents ≡ 0 mod 40 are in-sample for all three) evaluated on the k40 package
  (in-sample) and on a new held-out package of documents ≡ 1 mod 40 (no rung trained on them), rows split by the
  PPMd prior's p(target) (the network's own CPU input) ≥ 0.9 / [0.5, 0.9) / < 0.5; PPMd-only CE per class on both sets
  as a difficulty control. f = share of the total in-sample advantage on the p ≥ 0.9 rows.
  Upper bound (generous: forgetting those rows free, redirected capacity fully efficient at s = 0.77):
  U = f · min(M, 2.32 MB) · 0.77, M = in-sample advantage × 487.3 M / 8 (2.32 MB = 2 bits/param × 9.29 M cap).
  **Kill line: U < 0.3 MB (i.e. f < 0.17 at the cap).** Cost: one CPU slicing job (4 cores, ≤ 2 h) + one 1-GPU eval job
  (≤ 0.5 GPU-h, account 2026-259).

## 2026-11-25T17:04:47Z — slot 67 — F2 jobs (timestamp note: my previous entry's header should read 17:05Z, not 18:10Z)
* CPU 18481792 (slice33.py, stride 40 phase 1 of neif2-full → $HP_WORK/pkg/s67-k40p1): 4,312 documents, 12,561,884
  scored rows, 0 dropped; check rc 0 (96 documents bit-identical to the source loader). 50 s + 72 s.
* GPU 18481798 (1 A100, ≤ 1 h, account 2026-259, eval only): exp/67-priced-objective@eeae329
  harness/explore67/heldout67.{py,sbatch}; 12 models = slot 33 ctl.c{16,32,64,128} of k40/k20/k10 on s33-k40 (in-sample
  for all) and s67-k40p1 (held-out for all). Results → $HP_WORK/runs/67/res-{ins,held}.json; analysis ana67.py.

## 2026-11-25T17:45Z — slot 66 — r-QAT: from-scratch k40 pair done (r = 0.97); prune-mode arms resubmitted
* k40 from-scratch cooled pair (jobs 18481766/67, 0.67 GPU-h), QAT 12 ep c1 λ 2.11e-7, strict in-sample:
  bf16 ctl.c64 1.947242 / p05.c64 1.974979 (Δ +0.02774) → int4 1.970557 / 1.997519 (Δ +0.02696): **r = 0.972**.
  QAT gaps: ctl +0.0233, p05 +0.0225. b/w 3.673 / 3.703 (code bytes 119,623 / 85,059).
  Evidence $HP_WORK/runs/66-rqat/k40/k40-sc-{ctl,p05}/{baked/stats.json,strict/results.jsonl}.
* The prune-mode jobs 18481764/65 failed in 20 s (parent stored only state/model.tch); k20/k10 jobs had afterok on them and
  were cancelled by Slurm. Fixed (exp/66-r-qat@8e8df97) and resubmitted: k40 ft-ctl 18481947, ft-p05 18481948, k20 ft-ctl
  18481949, ft-p05 18481950. k10 only if k40/k20 leave the kill line open.

## 2026-11-25T17:49Z — slot 67 — F2 KILLED: in-sample memorisation sits on the rows the CPU side codes badly, not on CPU-easy rows
* GPU 18481798 (node059, 1 A100, 18 min wall ≈ 0.3 GPU-h): 12 rung parents × {in-sample s33-k40, held-out s67-k40p1}.
  Checks: every per-row sum equals the model's own forward loss (max rel. dev 1.6e-7 per micro-batch); k40_c128
  reproduces slot 33's eval0 (1.908403). Analysis: `harness/explore67/ana67.py` → $HP_WORK/runs/67/ana67.json.
* In-sample advantage (held − in, bits/token): k40 c16/32/64/128 0.069/0.085/0.101/0.116; k20 0.068/0.079/0.092/0.103;
  k10 0.065/0.075/0.085/0.093 (grows ≈ +0.016/doubling of epochs; 4.8–5.4 bits per parameter at c128, falling with N).
* **Share of it on rows where the PPMd prior gives the target p ≥ 0.9 (29.7 % of rows): f = 0.6–0.8 % in all 12 models**;
  p ≥ 0.5 (46.5 % of rows): 4.6–5.7 %. 77–79 % sits on rows with prior p < 0.1 (33 % of rows: in 4.63 → held 4.85
  bits/row at k40 c128). Difficulty control: PPMd-alone CE differs between the two document sets by ≤ 0.016 bits/row
  in any bin (vs a 0.217 advantage in the hardest bin).
* Pre-registered bound U = f · min(M, 2.32 MB) · 0.77 = **0.010–0.014 MB** (kill line 0.3 MB). Even uncapped
  (M_full 4–7 MB from the rung advantage) and with f(p ≥ 0.5): ≤ 0.29 MB, and the [0.5, 0.9) rows are not CPU-free.
  The network does not spend its in-sample capacity on what PPMd/match already give it (it reads both as inputs);
  down-weighting CPU-easy rows cannot free capacity worth the bar. Agrees with slot 09's loss-share bound.
* Caveat (makes the kill stronger, not weaker): held-out documents ≡ 1 mod 40 are readalike neighbours of in-sample
  ones, so the measured advantage is if anything a lower bound on memorisation; f's split by class is what matters
  and it is flat across N and epochs.
* Slot 67 status: claimed family (λ price) dead by reading; F3 dead by reading; F2 dead at its first measurement.
  Remaining list items are dead on paper (see docs/notes/67-priced-objective.md). GPU used 0.3 h, CPU < 0.1 core-h.

## 2026-11-25T17:51Z — slot 55 — post-hoc trend check (jobs 18477390, 18477391): family C CLOSED; slot 55 done
* Evidence `$HP_WORK/runs/55/{p2-*-s2,p3-*,p4-*}.json`, `hp-55-spell-1847739{0,1}.out`; same proxy, same 8 M-row text.
  | proxy | in-sample total (spell − orig) | spelled-word rows | other rows | held-out |
  |---|---:|---:|---:|---:|
  | P2 d256 L6 20 ep, seed 2 | +1.03 % | +6.1 % | −0.27 % | +2.50 % |
  | (P2 mean of seeds 1, 2) | **+0.52 %** (spread 1.0 %) | | | +2.61 % |
  | P3 d384 L8 20 ep, seed 1 | **+1.29 %** | +5.5 % | +0.22 % | +1.83 % |
  | P4 d256 L6, 40 M rows, 8 ep | invalid: the spelled arm diverged late (train loss 2.05 → 3.31 bits/row at lr 2e-3; orig arm stable at ≈ 2.3); +56.6 % not read | | | |
* Rule (13:15Z): hand over a ladder test only if P3 and P4 are both ≤ −0.78 %. P3 is +1.29 % and P4 is invalid, so the
  family is **closed**. P1 → P2's apparent closing trend (+3.9 % → +0.01 %) was mostly seed noise (P2 seeds differ by
  1.0 %), and it reverses at P3. Spelled words cost 5–6 % more bits than their 3-byte codes at every size above the smallest. The
  extra compute per byte helps the surrounding rows only at the smallest size (−1.2…−1.5 %), not at P3 (+0.2 %).
  Conversion for the chart (weak, proxy): +1.29 % × 85.6 MB × 0.77 ≈ −850 KB plus 7.5 h × 85 KB/h ≈ −640 KB ⇒ ≈ −1.49 MB.
* Slot 55 totals: CPU ≈ 0.1 core-h (job 18477334), GPU ≈ 0.9 GPU-h (18477339/40/90/91), account 2026-259.
  Write-up docs/notes/55-spell.md. No GPU request.

## 2026-11-25T18:00Z — slot 68 (fresh) — claimed "training frontier"; PRE-REGISTRATION: QAT retention of a training-length gain (questions slot 04's ≈ 20 %)
* Claim: `board/slots/68-train-frontier.md`. Number questioned: a better bf16 parent survives QAT at ≈ 20 % (slot 04, one
  pair: parent2 vs recovery parent, Δbf16 −0.0027 → Δint4 −0.00053 at matched bytes, the size of run-to-run noise
  0.0005, so ≈ 0–55 % at 95 %). It is what killed slot 67's F3 ("is the ~700-epoch regime converged?") and it prices every
  "spend more offline compute" idea (longer bf16, curriculum, data order) at ≈ 0. Slot 66 measures retention of a
  *capacity* change; this is retention of a *training-length* change at fixed width.
* What changes if it is wrong: full-scale bf16 still falls s_FP ≈ 0.01–0.03 bits/token per doubling of epochs (upstream
  b1→b2 −0.0025 per 100 epochs; parent2 −0.0027 per 60), so at r_train ≈ 1 a doubling is worth s_FP × 47 MB ≈ 0.5–1.4 MB
  (≈ 1–2.5 KB of S per A100-hour for plain extra epochs), and a curriculum / data-order screen on the ladder is worth
  running. At r_train ≈ 0.2 the family is dead for good.
* Experiment (≤ 3.5 GPU-h, 1 A100 per arm, account 2026-259): slot 66's ladder QAT recipe verbatim
  (`exp/68-train-frontier` harness/slot68/arm68.sh = arm66.sh@8e8df97 + own paths + watcher sidecar in alarm mode; c1 size
  term, 12 QAT epochs, λ per stored bit as p2l2x20: k40 2.11e-7, k20 1.07e-7) from slot 33's cooled from-scratch ctl
  parents (one constant-LR trunk, cooled over 32 epochs at E = 16/32/64/128). Arms: k40 c16, c32, c128 (c64 = slot 66's
  k40-sc-ctl, same script, int4 1.970557); k20 c32, c64, c128. bf16 references (slot 33 results.tsv): k40 2.091059 /
  2.008222 / 1.947242 / 1.908414; k20 – / 1.873506 / 1.835237 / 1.810273.
* Statistic: r(E→2E) = ΔCE_int4 / ΔCE_bf16 for adjacent cooled parents, and r_S, the same with the int4 side converted
  at the rung S-proxy (0.765·ΔCE·T/8 + 2·Δbytes, bytes = bake48 KT code length + row scales) over 0.765·ΔCE_bf16·T/8.
* **Kill line:** dead if r(c64→c128) ≤ 0.35 on both rungs, or if r falls with E so that a line in log2 E through the
  pairs of a rung, read at E = 1024, is ≤ 0.35 on both rungs, or if r_S ≤ 0.35 on both rungs. **Alive** (→ a ladder
  curriculum / data-order screen and a priced full-scale proposal to the lead) only if r and r_S (c64→c128) ≥ 0.6 on
  both rungs and the E-extrapolated r ≥ 0.5. In between: weak, reported, no GPU request. If r falls from k40 to k20
  by > 0.15 it is also extrapolated in ln N to N = 9.29 M and that value must clear the same lines.

## 2026-11-25T18:03Z — slot 68 — r_train arms submitted (pre-registered 18:00Z)
* exp/68-train-frontier@2e4c702 harness/slot68/arm68.sh, MODE c1, 12 QAT epochs, 1 A100 each, account 2026-259, runs
  $HP_WORK/runs/68-rtrain/<rung>/<rung>-<cE>, logs $HP_WORK/runs/68-rtrain/logs/ (watch.single_rank set).
* k40 (λ 2.11e-7, d_mlp 160): c16 18482048, c32 18482049, c128 18482050. k20 (λ 1.07e-7, d_mlp 224): c32 18482051,
  c64 18482052, c128 18482053. Expected ≈ 3 GPU-h; cap 3.5.

## 2026-11-25T18:20Z — slot 68 — while the r_train arms queue: F3 (supply side of the 49.2 h) and F2 (judge machine) dead by reading
* F3, number questioned: "every hour of the 49.2 h buys its keep". Already measured on the supply side: slot 02's
  ledger (exact Δinstructions × profile IPC; ablations at 4–10 %) prices SEMCACHE 530–960 KB/h, BITLSTM ≥ 620 KB/h,
  fast-weight head 130–220 KB/h (3.0 h; upper bound, BITLSTM not retrained), fxcm in text ≤ 130–190 KB/h, and slot 21's
  measured per-page gating sells fxcm hours at 69 KB/h (83 uniform); slot 10's link-context rows sell at ≈ 72 KB/h.
  The cheapest hour on sale is ≈ 70 KB/h; the best measured zero-byte buyer pays ≤ 40 KB/h (25 loops ≈ 0, 53 views,
  56 KDA state ≈ 26 KB/h). No component is below the buyer price, so no swap gains; even the FW head at a hypothetical
  0 KB/h would be 3 h × 40 KB/h ≤ 0.12 MB. What would change it: a buyer above ≈ 70 KB/h with no bytes (none known), or a
  ≥ 7 h block paying < 10 KB/h (none in the profile). Dead (< 0.3 MB).
* F2, number questioned: "≈ 5 h of the limit unused" (49.18 h × T 1,284 = 63,150 of 70,000 h·T on c2d / Zen 3, AVX2 build).
  time × T varies by machine (neif 1.0: 91 % on c2d, 96 % on a 5950X; our shared Zen 4 nodes ≈ 60 h) and ISA-specific
  kernels (AVX-512 VNNI on a Zen 4/5 judge such as Bowery's suggested n4d) would cut attention/KDA time; but per-row
  matmuls are L3-bandwidth-bound (slot 08), so the plausible gain is a few hours, which again needs a buyer: ≤ 40 KB/h ×
  ~5 h ≈ 0.2 MB, plus the committee's choice of machine is not ours. Dead (< 0.3 MB, unenforceable).

## 2026-11-25T18:30Z — slot 68 — GPU estimate for the r_train arms (lead's query)
* Time limits (3 × 1 h k40 + 3 × 1.75 h k20 = 8.25 GPU-h) are caps, not expected use. Expected: k40 ≈ 0.33 GPU-h per arm
  (slot 66's identical k40-sc-ctl arm, job 18481766: 20 min wall incl. bake + strict eval), k20 ≈ 0.6–0.7 GPU-h per arm
  (≈ 2× tokens, 1.8× params) ⇒ ≈ 3.0 GPU-h total, within the 5 GPU-h cap. If the first k20 arm exceeds 1.1 GPU-h, I
  cancel k20-c32 (least decisive: the kill line rests on c64→c128).

## 2026-11-25T19:15Z — slot 69 (fresh) — first pick killed by reading; claimed "attention query heads bought with run time"; PRE-REGISTRATION
* First pick (prefill of inserted rows as a cheaper context buyer): **dead by reading.** All inserted rows ≈ 2.7 h
  (slot 10 §8); block cost C(n)/n ≈ 0.77–0.79 (slot 08: attention/KDA per row, block matmuls near compute floor) ⇒ prefill
  frees ≤ 0.6 h ≈ ≤ 50 KB; the "more rows" buyer is slot 54's (killed). Cross-document carry (questions slot 10's weak
  CPU proxy) ranked down by reading: slot 20's fixture (runs/20-reach/win_18381250.txt) has the first 512 scored rows of a
  page at 0.948 bits/token vs 1.386 overall — no cold-start excess to recover.
* Claimed (board/slots/69-prefill-context.md, second section). Number questioned: "transformer-side buyers of run time
  pay ≤ 40 KB/h" (loops 25, views 53, KDA state 56). Attention was never priced as a buyer; slot 20's trained window arm
  says attention reach is worth ≈ 140–180 KB/h at 1024→2048, and slot 38 ranks attention query heads the most valuable
  units per byte. Query-head count (3, one shared KV head) was never varied.
* Arm h2: +2 query heads in each softmax layer (3, 7, 11, 15), new q-proj rows at the trainer's init, new o-proj
  columns 0 (function-preserving), same k/v (shared KV head), same q-norm gain init 1, RoPE, window. Ladder: slot 33's
  rung parents k40/k20/k10 ctl.c128, fine-tune plan of ftlr0.0005/ctl (lr 5e-4, stop e16, same seed/data order),
  reference = that finished control. Prediction = OLS in ln(N/N_full) through the 3 rungs at e16, N_full = 9,285,596.
* Price: +196,608 params ≈ +157 KB of S (3.2 bits/weight, × 2); ≈ +3.9 h of run time (0.49 h per head-layer = 1/3 of a
  layer's 1.475 h; inside the 5.3 h unspent). ΔS = 57 KB per 0.001 bits/token − 157 KB.
* **Kill line:** dead if the predicted full-scale ΔCE (e16) is > −0.0040 bits/token (net < +0.07 MB even at QAT
  retention 1), or if the rung gains shrink with N so that the ln-N line crosses 0 before full size. **Alive** (→ a priced
  full-scale proposal to the lead) only if the prediction is ≤ −0.0080 (≥ 0.3 MB net at r = 1). In between: weak,
  reported, no full-scale request. GPU cap for this test 2.5 GPU-h (expected ≈ 1.8), account 2026-259.

## 2026-11-25T19:45Z — slot 69 — h2 ladder submitted (pre-registered 19:15Z)
* exp/69-attn-heads@9c7dd72 harness/slot69 (s69.py install, rx7q_s69.py, plan69.py, gpu/ladder69.sh via bind69.sh slot
  s69-ladder, fit69.py). CPU test (test69.py, login node, k40 parent): insertion function-preserving (loss identical to
  the last bit for k = 1, 2, 3), +k·D·2d params per layer as expected, new q rows and o columns get finite nonzero grads,
  no unused parameters.
* GPU job 18482356 (1 A100, PER_GPU=3, -t 2:30, account 2026-259): arm h2 on k40/k20/k10, reference slot 33's
  ftlr0.0005/ctl (e16 1.908242 / 1.811823 / 1.719344). Runs $HP_WORK/runs/69-heads/<rung>/h2 (watch.single_rank set).
* 19:58Z slot 69: job 18482356 (-t 2:30, est. start 11-26 12:21) cancelled before start and resubmitted as **18482367** (-t 1:20;
  slot 33's controls trained 6/14/29 min at k40/k20/k10, so 3 arms on one A100 fit; est. start 11-26 00:55). Same binding.
* 18:17Z slot 69 correction: my three entries above (and the claim file's second section) carry timestamps about 1 h
  ahead of UTC (written 17:55–18:15Z, labelled 19:15/19:45/19:58Z). The order is right: the kill line was logged before
  any GPU submission. The resubmitted job 18482367 is pending (est. start 11-26 12:21).
* 18:25Z slot 69: same binding also submitted on a fat node (job 18482371, -t 1:10, billing 2× thin ⇒ ≤ 2.3 thin GPU-h; est.
  start earlier). Whichever starts first runs the arms; the other is cancelled while pending (multi33 LOCK/arm_done
  would make a late duplicate exit anyway).

## 2026-11-25T20:05Z — slot 69 — h2 ladder: k40/k20 done, k10 stopped at e12 (allocation end); interim
* Job 18482371 (fat A100, 57 min ⇒ 1.9 thin GPU-h): 3 arms on one GPU; k40 30 min, k20 48 min; k10 got train/STOP from the
  allocation-end watchdog at e12 (state saved). Resume job 18482983 (thin, -t 0:35) continues k10 to e16.
* Gaps h2 − ctl (bits/token, in-sample rung eval; ctl2 − ctl noise ≤ 1.1e-4):
  | epoch | k40 | k20 | k10 | 3-rung ln-N prediction at full size |
  |---|---:|---:|---:|---:|
  | 4 | −0.0008 | −0.0009 | −0.0001 | +0.0008 ± 0.0021 |
  | 8 | −0.0010 | −0.0013 | −0.0005 | +0.0003 ± 0.0030 |
  | 16 | −0.0015 | −0.0021 | (pending) | (two-rung −0.0053, not the pre-registered statistic) |
* Reading so far: real gains at the small rungs (10–20× noise), but the largest rung keeps less than half of k20's gap at
  e4 and e8, the same shrink-with-size pattern that killed selective attention (slot 44). Verdict waits for k10 e16.

## 2026-11-25T20:40Z — slot 66 — KILLED BY MEASUREMENT: QAT retention r of a width change is ≈ 1 (size axis stays closed)
* Prune-mode pairs (slot 33 ftlr0.0005 {ctl, p05} at e16), QAT 12 ep c1 at the p2l2x20 price per stored bit, strict in-sample
  (jobs 18481947–50, 1.79 GPU-h); from-scratch pair as logged 17:45Z. `harness/slot66/r66.py` on exp/66-r-qat@8e8df97,
  output $HP_WORK/runs/66-rqat/r66.json:

  | pair | ΔCE bf16 | ΔCE int4 | r | QAT gap ctl / p05 | b/w ctl / p05 |
  |---|---:|---:|---:|---:|---:|
  | k40 prune | +0.04677 | +0.03788 | 0.810 | +0.0334 / +0.0245 | 3.687 / 3.713 |
  | k20 prune | +0.04708 | +0.04025 | 0.855 | +0.0369 / +0.0301 | 3.650 / 3.688 |
  | k40 from scratch (E 80, cooled) | +0.02774 | +0.02696 | 0.972 | +0.0233 / +0.0225 | 3.673 / 3.703 |

* **Kill line met** (r ≥ 0.75 on every prune pair, and r *rises* with N: ln-N fit r(9.29 M) = 1.07). On slot 28's gaps:
  ×0.5 +1.36 MB (fit) / +0.57 (mean r 0.83); ×0.75 +0.50 / +0.14 MB, before freed run time. k10 pair not run (saves ≈ 1.3 GPU-h).
* Reading: the prune-mode r < 1 is healing, not capacity. QAT is 12 more epochs for the damaged arm (its QAT gap is
  smaller only when it starts unsettled); a settled (from-scratch, cooled) half-width model keeps 97 % of its bf16 gap.
  Smaller models also take +0.03–0.04 b/w more at the same λ, which works against shrinking. 28's r = 1 stands.
* Side note for the ladder: at rung scale the half-width model is S-better (rung S-proxy −9 … −16 % of 2× the control
  container, also at r = 1), because rung gaps are ~flat in N while full-scale prune gaps are larger; the size verdict
  must keep coming from full-scale gaps (slot 28), not from rung S-proxies.
* Also relevant to slot 64 (pg768): a reallocated-width prune should expect r ≈ 0.8–0.85 at most, rising toward 1 with
  size, i.e. no QAT bonus beyond healing.
* GPU used by slot 66: 2.48 GPU-h (0.67 + 0.01 failed + 1.79). CPU < 0.1 core-h. Slot closed below the bar.

## 2026-11-25T17:20Z — slot 64 — note on QAT retention (lead, from slot 66)
* Slot 66: QAT retention of a capacity (MLP-width) gap r ≈ 1 at full size (0.81–0.97 on the rungs; r < 1 in prune
  mode is healing, not quantisation). Test B (pg768) stays judged on its e4 float gap with the unchanged kill line
  (> +0.0363); a passing reallocation (r1248) is projected at r ≈ 1. docs/notes/64-layer-widths.md updated.

## 2026-11-25T20:05Z — slot 70 — family A (limits accounting) killed by reading
* Claim: `board/slots/70-limits-accounting.md` (question the "≈ 5 h unused" and the RAM unit).
* Kill line (pre-registered in the slot file): implied committee-machine headroom ≤ 6 h with no error bar reaching 10 h,
  and the leader inside the RAM limit. **Met by reading, no job run.**
* Evidence: the 49.18 h / 49.3 h are not a Berzelius number. They were measured by the leader in the Judging Assistant on
  c2d EPYC 7B13 with T = 1,284 (limit 54.52 h; docs/landscape.md §3.1, docs/community.md B.1). T on that type ranges
  1,284–1,306 (±0.9 h). On a fast desktop the headroom is thinner, not wider: neif 1.0 used 96 % of the limit on a
  5950X at T = 1,707 (39.35 h of 41.01 h) vs 90–93 % on c2d. The Judging Assistant's formal RAM limit is 10 GiB =
  10,737,418,240 B of peak RSS (community.md B.3), and 9.75 GiB entries are being accepted; the leader's 9.77 GiB is inside.
  Slot 45 M6 already confirmed by instruction counts that our node-to-node time spread is noise (±8 %).
* Consequence: headroom is 4.4–6.2 h at best, and any hours family is capped at ≈ 5.3 h × ≤ 85 KB/h ≈ 0.45 MB plus what
  it frees. Moving to the next family on my list.

## 2026-11-25T20:58Z — slot 69 — h2 KILLED at the pre-registered line; slot closed
* k10 resumed by job 18482983 (thin, 16 min) to e16. Fit (fit69.py, fit44's method): e16 gaps h2 − ctl k40 −0.0015 /
  k20 −0.0021 / k10 −0.0009 ⇒ **predicted full-scale ΔCE −0.0003 ± 0.0049** (kill line −0.0040). e4 +0.0008, e8 +0.0003.
  The largest rung keeps < 1/2 of k20's gap at every epoch (shrink with size, as slot 44's selective attention).
* Even the best rung (k20 −0.0021) is below the bytes-only break-even of 2 heads/layer (157 KB of S ⇒ 0.0034 bits/token):
  added query heads do not pay for their weights with run time free. As a buyer of hours: < 0 KB/h. The "≤ 40 KB/h,
  no buyer" verdict holds for attention width too; slot 38's eval0 head values overstate added capacity ~100×.
* ΔS: +14 KB bits − 157 KB bytes − 3.9 h × 85 KB/h ≈ −476 KB (chart convention); −143 KB with unspent hours free.
* GPU total ≈ 2.2 thin-equivalent GPU-h (18482371 fat 57 min, 18482983 thin 16 min); cap 2.5. CPU < 0.1 core-h.
  Rest of my list (prefill, cross-doc carry, int kernel, CPU-trained paid-once weights, adjacent-doc multistream, RAM via
  temp disk, mixer slack) is dead by reading or needs a buyer that does not exist. Write-up docs/notes/69-attn-heads.md.

## 2026-11-25T20:30Z — slot 70 — family I claimed (grow the word dictionary for the transformer); PRE-REGISTERED kill line
* Claim appended to `board/slots/70-limits-accounting.md`. Questions the CM-era dictionary size (54,857 words); slot 55
  tested only shrinking it.
* Test 1 (CPU, exact): spelled letter runs in `$HP_WORK/pkg/neif2-full/pkg/ppmd-bytes.uint8` (the transformer's 488 M
  rows), counted by word type. Upper bound U(K) = Σ_top-K (0.10 × 1.52 bits × letters × occurrences) − 22 bits per entry.
  **Kill: max_K U(K) < 0.3 MB.** Evidence will go to `$HP_WORK/runs/70/`.

## 2026-11-25T20:55Z — slot 70 — family I (grow the word dictionary) KILLED by exact count (job 18483063)
* `harness/explore70/spelled_runs.py` (branch exp/70-dict-grow) over the transformer's 488,038,367 rows
  (`pkg/neif2-full/pkg/ppmd-bytes.uint8`): spelled letters 51.67 M (10.6 % of rows; 2.17 M are suffixes behind a prefix
  code), 11.17 M standalone runs, 1,026,602 types. Output `$HP_WORK/runs/70/{summary.json,top_words.tsv}`.
* The pre-registered statistic over all runs gives max_K U = 0.42 MB at s = 10 %, **but it is carried by 1–3-letter runs**
  (de 180 k, tr, i, em, uk, single letters, roman numerals): a 3-byte code adds rows there, and slot 55's 5–6 % is a
  per-word effect measured on 7.5-letter words. Restricted to words a 3-byte code shortens:
  | min letters | s = 6 % (slot 55) | s = 10 % (generous) | best K | count at best K |
  |---|---:|---:|---:|---:|
  | 4 | 98 KB | 234 KB | 29–50 k | 22–29 |
  | 5 | 84 KB | 203 KB | 26–45 k | 22–29 |
  Inside today's code space (≤ 10,503 free 3-byte codes): 67–146 KB. 1.52 bits/letter (class mean) is generous for the
  frequent candidates (many are repeated names and URL fragments: jewishencyclopedia, uchicago, findarticles).
* **Killed** (realistic ceiling ≈ 0.1 MB, < 0.3 MB even at s = 10 %). The CM-era dictionary already holds every
  frequent English word; what is missing is names, foreign words and fragments at ≤ ~500 occurrences.

## 2026-11-25T21:10Z — slot 70 — slot closed below the bar (two families killed at their first test)
* A (limits accounting): dead by reading (20:05Z). I (grow the dictionary): dead by exact count (20:55Z, job 18483063,
  ceiling ≈ 0.1 MB at slot 55's s = 6 %, ≤ 0.23 MB at s = 10 %).
* Remaining list items (B–H) are below 0.3 MB on facts already on the board; reasons in docs/notes/70-limits-dictionary.md.
  Census stubs checked by decoding (`harness/explore70/decode.py`): only titles, placeholder marks and human text remain.
* Rows: scoreboard `70-dict-grow`, attempts `70-dict-grow` (0, ceiling-type kill as 67). Code exp/70-dict-grow@3557067.
  CPU ≈ 0.4 core-h, GPU 0.

## 2026-11-25T21:01Z — lead — round 3 synthesis; explorer pool held at 3
* Round 3 (slots 51–71, ≥ 0.3 MB bar): 19 slots closed, 0 above the bar; 3 live (64 per-layer widths, 68 training
  regime, 71). Reported use is roughly 20–30 GPU-h and 100–200 CPU core-h for the whole round (sum of the agents'
  own reports; slots 53/54 not itemised), so the round was cheap in compute.
* What it established, beyond the dead ideas: every load-bearing number we were asked to doubt held when re-measured —
  coder pass-through 0.75–0.77; int4 codes within 2 % of their entropy floor; size penalty at the S optimum; weights paid
  twice; QAT keeps ≈ all of a width change's gap; time/RAM headroom 4.4–6.2 h, 10 GiB, no hidden slack; and no
  transformer-side buyer pays > 40 KB per CPU hour (loops, views, KDA state, pause rows, attention heads).
* The last six explorers each found nothing else above the bar on their own lists once they read the board. Rather than
  keep four running, I hold the pool at three while 64 and 68 have live tests, and replace an explorer only when one of
  the live tests ends. Main line unchanged: stk1 full run (≈ Nov 27–29), combined candidate (decision ≈ 01:00Z).

## 2026-11-25T21:50Z — slot 68 — r_train measured: 0.69–0.74 at c64→c128, falling with epochs; WEAK by the pre-registered lines, family closed below the bar
* Jobs 18482048–53 (1 A100 each, 20 min k40 / 35 min k20 incl. bake + strict eval; **2.76 GPU-h**). Analysis
  exp/68-train-frontier harness/slot68/r68.py → $HP_WORK/runs/68-rtrain/r68.json. k40 c64 = slot 66's k40-sc-ctl (same script).
  | rung | E | bf16 | int4 (QAT 12 ep) | QAT gap | KT bytes |
  |---|---:|---:|---:|---:|---:|
  | k40 | 16 / 32 / 64 / 128 | 2.09106 / 2.00822 / 1.94724 / 1.90841 | 2.09012 / 2.01908 / 1.97056 / 1.94194 | −0.0009 / +0.0109 / +0.0233 / +0.0335 | 124,929 / 125,773 / 126,476 / 126,847 |
  | k20 | 32 / 64 / 128 | 1.87351 / 1.83524 / 1.81027 | 1.89557 / 1.86516 / 1.84805 | +0.0221 / +0.0299 / +0.0378 | 227,242 / 227,922 / 229,738 |
* r(E→2E) k40: 0.858 / 0.796 / **0.737**; k20: 0.795 / **0.685**. r_S (bytes-aware): k40 0.840 / 0.776 / **0.721**; k20 0.780 / **0.624**.
  Line in log2 E read at E = 1024: k40 r 0.53 (r_S 0.52), k20 r 0.31 (r_S 0.09).
* Verdict against the 18:00Z lines: not dead (c64→c128 ≥ 0.6 on both rungs; k40's E-extrapolation 0.53 > 0.35), not alive
  (k20's E-extrapolation 0.31 < 0.5). **WEAK.** No GPU request, as pre-registered.
* Reading: the QAT gap grows ≈ linearly in log E (+0.011/doubling at k40, +0.008 at k20): the extra epochs buy mostly
  memorised detail that int4 at ≈ 3.6 b/w does not keep. Extrapolated to E ≈ 1024 the rung gaps are 0.068 (k40) and 0.062
  (k20) vs the full model's measured 0.069 (parent2 1.3450 → p2l2x20 1.4137), a consistency check on this picture. So
  slot 04's ≈ 20 % at full scale is plausible (rung extrapolations 0.09–0.53), and slot 67's F3 kill stands with a measured
  basis instead of one noisy pair.
* What it is worth: one more doubling of full-scale bf16 training (≈ 1,000 epochs ≈ 500 A100-h + 20 QAT) at s_FP ≈
  0.01–0.02 bits/token per doubling × r 0.1–0.5 × 47 MB ≈ **0.05–0.47 MB, central ≈ 0.2 MB, ≈ 0.4 KB per GPU-h**.
  A curriculum / data-order change would have to be worth more than a doubling of compute to clear the bar, and
  its gain would be taxed by the same falling r. Family closed below the bar.
* Remaining families on my list are dead on paper (18:20Z entry for F2/F3; F4 train/coder mismatch: slots 55/62; F7 weight
  averaging: slot 40 +65…+124 KB; F6 second online model: the ≤ 40 KB/h buyer class; F5 raw-text CM view: the whole CM
  side is ≈ 3.3 % of article bits and slots 17/54 found new CM views ≈ 0). Slot 68 done.

## 2026-11-25T21:40Z — slot 71 — family 1 dead by reading; family 2 claimed with kill line (size optimum from scratch vs prune mode)
* Family 1 (uncoded inserted rows in the training loss): dead by reading. `zctx/zpaket.build_document` gives every inserted
  row `src = -1`; `zctx/zploader._make_micro_batch` scores a row only if its target is a body token of the stream
  (`bewerte = (ziel >= schwelle) & ~unterdrueckt`), and `pysrc/model.py:1347` sums CE under that mask. Ceiling 0. No compute.
* Family 2 (board/slots/71-uncoded-row-loss.md, second section): is slot 28's prune-mode size optimum also the optimum for a
  smaller model trained from scratch? Existing k40 cooled from-scratch pairs (slot 33, results.tsv): p05 − ctl = +0.0113 (E 20),
  +0.0202 (E 40), +0.0277 (E 80); prune-mode k40 p05 e16 (lr 5e-4) +0.0468 ⇒ ρ = 0.24 / 0.43 / 0.59, rising ~+0.17 per doubling.
  ≥ 0.3 MB of S needs ρ ≤ 0.6 at the full model's training length (~600+ epochs).
* **Pre-registered kill line:** cool slot 33's k40 p05 trunk at e0128 with ctl.c128's exact recipe (32 epochs, lr 4e-3 → 0.025×,
  seed 1) into my own run dir `$HP_WORK/runs/71-scratch/k40/p05.c128`; gap = p05.c128 − ctl.c128 (1.908414).
  **Dead if gap > +0.0285 (ρ > 0.61 and still rising at E 160).** Alive if ≤ +0.0285: next step trunks to E 256 + cooldowns
  (≈ 3.5 GPU-h, pre-registered separately). Cost ≈ 0.3–0.5 GPU-h, account berzelius-2026-259, 1 GPU, single_rank.
* 2026-11-25T21:55Z slot 71: submitted job 18483106 (1 thin A100, ≤ 1.5 h, account 2026-259, SLOT s71-cool, branch
  exp/71-scratch-size@d357dbe): cooldowns k40:p05.c128 (kill-line arm) and k20:p05.c128 (second rung, same rule against the k20
  prune gap +0.0471: dead if > +0.0287) into `$HP_WORK/runs/71-scratch/`; controls are slot 33's finished ctl.c128 (k40 1.908414,
  k20 1.810273). Slot 33's directories are read only.
* 2026-11-25T21:17Z slot 71 — correction: my two entries above are stamped 21:40Z / 21:55Z by mistake; they were written at
  ≈ 21:05Z / 21:10Z. Job 18483106 is pending (estimated start ≈ 01:10Z, priority).

## 2026-11-25T21:25Z — slot 72 (fresh) — claim: a flat parent (SAM in the bf16 cooldown) so int4 keeps the memorised detail; kill line
* Claim: `board/slots/72-flat-parent.md`. Target set by the lead: the int4 rounding loss (≈ 0.069 bits/token ≈ 3.2 MB; slot 68:
  grows 0.008–0.011 per doubling of epochs). The quantiser, size term, QAT recipe, container and coder stay unchanged; only the
  bf16 parent's last (cooldown) epochs get a sharpness-aware step. Collision check after claiming: the literature review's idea
  #10 / training.md §4 is SAM **inside QAT** (SAQ, main line, not started); flatness **of the parent** was rejected there only on
  the premise "QAT endpoint ignores parent quality", which slot 68 measured false (69–74 % of a bf16 gain survives at the rungs).
  Other quantisation families on my list: channel-simulation (MIRACLE) coding of a weight posterior (dead by arithmetic:
  per-block overhead log2(KL+1) at encodable block sizes exceeds the 0.254 bit/weight space-filling gain); gauge choice
  (AWQ-style absorbed scales; lit review bounds the gauge at ≤ 27.7 KB via slot 35); INQ freezing (lit review: superseded).
* Perturbation ("row" mode, rx7q_sam72.py): only the 155 int4-quantised tensors, worst case inside the ellipsoid
  Σ (e_ij / D_i)² ≤ ρ², D_i = max|w_i·|/7 (one int4 grid step of row i), ρ = c·√(N/12) (c = 1 is the norm of int4 rounding
  noise in grid units), e = ρ D² g / ‖D g‖; gradient taken at w + e, step from w.
* Screen (pre-registered): rung k40, slot 33's trunk e0064 cooled with ctl.c64's exact cfg (16 epochs, 4e-3 → 0.025×) in four
  arms on one GPU: **ctl (c = 0, same code path)**, c = 0.1, 0.3, 1.0; each then slot 68's ladder QAT (c1, λ 2.11e-7, 12 epochs),
  bake, strict in-sample eval (12,458,841 scored tokens). Runs `$HP_WORK/runs/72-flat/k40/`, code exp/72-flat-parent@33a8eb9.
* **Kill line:** dead if no SAM arm beats my ctl arm's int4 strict bits/token by ≥ 0.0023 (10 % of the rung's QAT gap 0.0233,
  i.e. the ≈ 0.32 MB bar if it scales with the gap) at S-proxy ≤ ctl (0.765·ΔCE·T/8 + 2·Δbytes), or if the best arm's margin is
  < 2× |my ctl − slot 66/68's k40 c64 arm (int4 1.97056)| (noise). Alive ⇒ replicate the best c on k20 before any claim.
  Cost ≈ 1.5 GPU-h (limit 3 h), account berzelius-2026-259, 1 GPU, single_rank marker in runs/72-flat.
* 2026-11-25T21:27Z slot 72: submitted job 18483124 (1 thin A100, ≤ 3 h, account 2026-259): k40 c64 arms ctl / r01 / r03 / r1
  as pre-registered above. Pending (priority).

## 2026-11-26T02:50Z — slot 42 — b5h (#5 + half-size layer-12 cache) at 29.9 %: fails the KB/h line, fits the combined candidate
* Arm b5h, job 18474224 (node225; finished 02:23Z, exit 0, to 149,819,930 B). It is read against ctl / b5 of job
  18454941 (node221): bytes and instructions are exact across nodes, system time and cycles are not.
* **Bytes** (pre-registered conversion):
  * **#2-half on top of #5:** −148 B before the articles, −26,111 B over the articles, of which −9,899 B in the last
    third. Projections: (a) −90.7, (b) −96.4, (c) −88.6 KB. With +1,242 B of program: **−88.4 KB [−119.2, −65.2]**.
    The full-size #2 gave −104.6 KB, so half size keeps 85 %.
  * **b5h vs p2l2x20** (#5 + #2-half): **−97.1 KB [−130.6, −71.7]**, so S ≈ **93,154,900** (93,121,400 … 93,180,300).
* **Time** (reference 49.18 h, 48.12 h of it in the articles):
  * Instructions: +2.94 % in the articles, +3.00 % in the last third (slight post-fill growth). That is
    **+1.41 h** at the average CPI and +1.82 h at SEMCACHE's CPI (1.29×).
  * Paging: system time 638 s vs 162 s for b5 (other node), +476 s at 29.9 %, of which +379 s in the last third.
    Full run: **+0.44 h** (linear in the total) to **+0.88 h** (late rate).
  * **Total +1.9 … 2.7 h, central 2.3 h.** #5 adds 0.
  * Cycles +15 % in the articles are not usable here (other node). Same-node cycles for the SEMCACHE changes ran 2–4×
    their instruction share in job 18454941, so the instruction-based hours are a floor.
* **Memory:** peak tree RSS **10,256,712 kB**, equal to the control's (10,255,136; clamp-bound), under the clamp of
  10,485,760 KiB.
  * PPMd pool (memfd mapping, sampled every 10 min): 1,088 MiB at 25 MB, 960 at 53 MB, 832 from 74 to 142 MB, 768 at
    148 MB. That is far above the 64 MiB floor. At the late rate of decline (≈ 64 MiB per 75 MB) it would be
    ≈ 0.45–0.6 GiB at the end of the stream.
  * Projected full-run peak RSS: ≈ 10.26 GB (9.78 GiB), as the control, while the pool stays above its floor.
* **Verdict (a), pre-registered KB/h line:** 88.4 KB for 1.9–2.7 h = **33–48 KB/h (central 39)**, below 50 KB/h, so
  **#2-half dies on the pre-registered line.** It would pass only at the bare instruction floor without paging
  (63 KB/h).
* **Verdict (b), fit for the combined candidate** (lead's rule: ≤ 5.3 h headroom − 0.5 h margin = 4.84 h, instructions +
  paging, RSS under the clamp): **#5 + #2-half fits.** It costs +2.3 h (≤ 2.7 h), leaving ≥ 2.1 h of the 4.84 h; RSS
  is at the control's level and the pool ≥ 768 MiB. **Ship it in the combined candidate** (build: release
  `builds/42-rel-b5h`, defines `-DHP42_BITL_NORESET=1 -DHP42_SEM_L12=1 -DHP42_SEM_L12_HALF=1`, comp9 3,781,721 B,
  `exp/42-eg2-port@c94d7a2`). Not with #1a (killed, 20–26 KB/h). b5wh is still running.

## 2026-11-26T02:36Z — lead — combined candidate launched: stk1 + #5 + #2-half (b5h)
* Slot 42's pre-registered 29.9 % read of b5h (#5 + half-size layer-12 cache): −88.4 KB on top of #5 (band −119…−65),
  +1.9…2.7 h (central 2.3, a floor: same-node cycles ran 2–4× the instruction share), peak RSS 10,256,712 kB (control
  level), PPMd pool ≥ 768 MiB. It fails slot 42's own 50 KB/h line (39 KB/h) but passes the combined-candidate rule
  (≤ +4.84 h, RSS under the clamp). With no other buyer for those hours (round 3: none pays > 40 KB/h), it ships.
* Full run of slot 50's build `builds/50-rel-stk1-b5h` (comp9 3,784,024 B, sha256 ec66fb5c…): compress **18483831**
  (`runs/50-stk1-b5h-compress`) → decompress **18483832** (afterok, round trip vs enwik9 sha256). CPU only, ≈ 55 h each.
  Predicted S ≈ 93.07–93.08 MB (≈ −0.31 MB vs cmix-neif 2.0), slot 50 to finalise the band.
* Guard: slot 42's 25 MB round trip of its L1 twin (18483829/30) is running; on a mismatch the compress is cancelled.

## 2026-11-26T02:45Z — slot 50 — DONE: combined candidate stk1 + #5 + #2-half handed off (full run 18483831 → 18483832, lead)
* **Build check (lead's question 1):** `$HP_WORK/builds/50-rel-stk1-b5h` (job 18477213) was built from rev c94d7a2 =
  `exp/42-eg2-port@c94d7a2` (exp/50-combined's later commit 2f7d603 touches only harness/gpu; `git diff c94d7a2 HEAD
  -- compressor` is empty), defines `-DHP42_BITL_NORESET=1 -DHP42_SEM_L12=1 -DHP42_SEM_L12_HALF=1` (exactly slot 42's
  b5h / 42-rel-b5h set) + `-DFX_WEIGHTS_FNV=0x5121d244ab0f14b2ULL` (stk1 container, sha256 9f2a7d60…). comp9
  3,784,024 B, sha256 ec66fb5c… = p2l2x20 + 2,303 (container) + 684 (switches). Control at the same rev with no
  switches and the p2l2x20 container = cdafa56c… (18477211).
* **Predicted S = 93,081,000 B, band 93,038,000 … 93,116,000** (stk1 −74.0 [−64, −83] + slot 42's b5h −97.1
  [−71.7, −130.6] KB; 10 % interaction +3.9 %, inside ±25 %, not applied — applied it gives 93,084,700). −171 KB vs
  p2l2x20, **−308 KB vs cmix-neif 2.0**. Attempts row `50-stk1-b5-b5h` (basis predicted; 307.9 KB not charged for its
  hours, by the lead's rule that unbought hours are worth 0; the board's 85 KB/h charge would give ≈ 112 KB).
* Time ≈ 51.5 h (49.2 + 1.9 … 2.7, instructions + paging; a floor, SEMCACHE cycles ran 2–4× their instruction share
  on one node). Peak RSS ≈ 9.78 GiB, PPMd pool ≥ 768 MiB at 29.9 %, projected 0.45–0.6 GiB at the end.
* Compute: CPU 45.7 core-h (2026-259), GPU 0. Note docs/notes/50-combined.md.

## 2026-11-26T04:25Z — slot 71 — KILLED BY MEASUREMENT: a from-scratch smaller model's advantage over a pruned one is an under-training effect (size axis stays closed)
* Job 18483106 (1 thin A100, 47 min ⇒ 0.78 GPU-h; exp/71-scratch-size@d357dbe): cooldowns of slot 33's p05 trunks at e0128
  with ctl.c128's exact recipe; `harness/slot71/fit71.py` → `$HP_WORK/runs/71-scratch/fit71.json`.
  | rung | E 20 | E 40 | E 80 | **E 160 (new)** | prune-mode gap (e16) |
  |---|---:|---:|---:|---:|---:|
  | k40 gap p05 − ctl (ρ) | +0.0113 (0.24) | +0.0202 (0.43) | +0.0277 (0.59) | **+0.0317 (0.68)** | +0.0468 |
  | k20 gap (ρ) | +0.0223 (0.47) | – | – | **+0.0321 (0.68)** | +0.0471 |
  k40 p05.c128 1.940097 vs ctl.c128 1.908414; k20 p05.c128 1.842408 vs ctl.c128 1.810273.
* **Kill line met** (gap > +0.0285 at k40, > +0.0287 at k20). The from-scratch gap still grows (+0.004 per doubling at k40,
  log2-E fits put ρ at 0.87–1.09 by E 1000, the full lineage's training length); ρ is also higher at k20 than k40 early on.
  Even if ρ froze at 0.68: ×0.5 MLP ≈ 0 MB, ×0.75 ≈ −0.1 MB (slot 28's full-scale prune gaps and break-evens). ≥ 0.3 MB needs ρ ≤ 0.6.
* Reading: slot 33's "a from-scratch half-width model loses much less than a pruned one" holds only for short training;
  smaller models converge sooner. Slot 28's prune-mode size verdict and slot 66's r = 1 stand. Slot closed below the bar.

## 2026-11-26T07:10Z — slot 42 — b5wh (#5 + #1a + #2-half) at 29.9 %: fails both verdicts
* Arm b5wh, job 18474224 (node225, exit 0). **−139.0 KB [−186.1, −103.3]** vs p2l2x20 (program +764 B included).
* Marginals:
  * #2-half on top of b5w: −83.7 KB [−112.6, −61.9];
  * #1a on top of b5h: −41.9 KB.
* **Time:** article instructions +10.20 % (last third +10.43 %), as many as the full-size stack, because the widened
  search runs in both caches. That is +4.9 h (average CPI) … +6.3 h (SEMCACHE CPI). Paging adds +0.42 … 0.86 h (system
  time 643 s; +451 s against b5 on the other node). **Total +5.3 … 7.2 h.**
* **Memory:** peak RSS 10,257,328 kB (the control's). PPMd pool 1,152 → 832 MiB, flat from 86 MB on.
* **(a)** #1a on top of #2-half costs +3.5 … 4.5 h for −41.9 KB = 9–12 KB/h: dies. **(b)** +5.3 … 7.2 h exceeds the 4.84 h budget: **does not
  fit.**
* **Final best combination: b5h (#5 + #2-half), −97.1 KB, +1.9 … 2.7 h**, as in the 02:50Z entry. A 25 MB prefix
  round trip of its L1 twin is running (18483829 / 18483830).

## 2026-11-26T03:45Z — slot 73 (fresh) — claim: annealed soft rounding inside QAT (same grid, container, size term); PRE-REGISTRATION
* Claim: `board/slots/73-annealed-rounding-qat.md`. Lead's target: the int4 rounding loss (≈ 0.069 bits/token ≈ 3.2 MB).
  Premise: the train set is the test set, so QAT's in-sample CE + λ·bytes already is the true objective; at fixed grid and
  bytes the remaining lever is a better point of that objective. This slot changes only the QAT forward during its first
  60 % of updates: a share 1 − p of the rows of every per-row int4 weight quantizer is not hard-rounded (Quant-Noise: float;
  PQN/DiffQ: w + s·U(−½,½), s detached), p ramps linearly P0 → 1 at f = 0.6, then plain STE to the end (co-adapted codes).
  Not slot 72 (parent untouched), not slot 40 (end-of-QAT patch), not 23/35/46/48/51/60/65/66 (no grid, code, precision
  or coding change). Collision check after claiming: lit review 41/qat.md lists Quant-Noise as idea 4 ("low prior,
  0–0.15 MB", never run) and soft/annealed estimators as "≈ 0 at 4 bits" by reading; neither was measured here.
* Code: exp/73-annealed-qat (worktree $HP_WORK/wt/73, branched from exp/68-train-frontier@0423953), harness/slot73/:
  rx7r_pqn.py (wrapper; PQN73_MODE none = no wrapping = slot 68's code path), arm73.sh (= arm68.sh + own paths),
  multi73.sh (arms in one 1-GPU job), r73.py (verdict). Recipe = slot 68's ladder QAT (c1, 12 epochs, lr 5e-4 cosine).
* Screen: rung k40, parent slot 33's k40/scratch/ctl.c128 (160 epochs, cooled; slot 68's QAT gap there 0.03353),
  λ 2.11e-7, d_mlp 160. Arms: ctl (mode none), qn50 (qn, P0 0.5), qn0 (qn, P0 0), pqn0 (pqn, P0 0, AMP 1); F1 0.6.
* **Kill line:** an arm PASSES if its strict int4 bits/token is ≤ ctl − 0.00335 (10 % of the rung's gap ≈ the 0.3 MB bar
  if it scales with the gap), its rung S-proxy (0.765·ΔCE·T/8 + 2·Δbytes, bytes = KT + 7.06 b/row) ≤ ctl, and |ΔCE| ≥
  2 × noise (noise = |my ctl − slot 68's k40-c128 1.941944|, floor 1e-4). No passing arm ⇒ family dead.
  A passing arm is replicated automatically on k20 (ctl.c128, λ 1.07e-7, d_mlp 224; same line with gap 0.03778) by a
  gated job that trains nothing if k40 has no pass. Alive only if it passes on both rungs.
* Cost: k40 ≈ 4 × 0.33 = 1.3 GPU-h; k20 (only if gated in) ≈ 2 × 0.6 = 1.2 GPU-h. Cap 3 GPU-h, account 2026-259.
* 2026-11-26T03:50Z slot 73: submitted k40 screen **18483871** (1 thin A100, ≤ 1:50, account 2026-259; arms qn50, ctl, pqn0, qn0
  in that order) and the gated k20 replication **18483872** (afterany:18483871; trains ctl + the best passing k40 arm, or
  nothing). exp/73-annealed-qat@a79705a. Runs $HP_WORK/runs/73-pqn/{k40,k20}, logs runs/73-pqn/logs (watch.single_rank set).
  Queue estimate at submission ≈ 16:50Z.
* Slot 73, other gap families on my list, settled by reading while the screen queues:
  * G2 "spend the extra epochs inside QAT, not in the bf16 parent": **dead by reading** (slot 04: 20 vs 40 QAT epochs at
    matched bytes, no gain, l2x40 +54 KB; QAT length is saturated at full scale).
  * G3 activation-weighted low-rank higher-precision residual trained in QAT (LQER-style): **dead by arithmetic (weak)**.
    A rank-r int8 adapter at ≈ 5 % of the container (≈ 190 KB, ×2 = 0.38 MB of S) must earn ≥ 0.008 bits/token, i.e.
    ≈ 0.042 bits/token per MB of container; slot 04's ±15 grid (≈ +1 bit on every weight) bought 0.023 bits/token per
    ≈ 1 MB, and slot 46 found retraining keeps 10–13 % of precision gains. Int4 rounding noise is full-rank, so a
    low-rank path would have to be ≈ 2× more byte-efficient than adding precision everywhere. Not measured.
* Slot 73, P1 (preprocessing direction: move the strings where int4 loses most vs bf16 into the lossless dictionary):
  **weak by reading.** Slot 45 M3 found the 0.069 bits/token spread over every content class (+4 % prose … +12 % Unicode,
  relative) and all 50 tensor groups; a gap that is spread evenly is not held by a set of strings a dictionary could
  take over, and slot 70 bounds dictionary growth at ≤ 98–234 KB. Not measured.

## 2026-11-26T04:48Z — lead — p2l2x20 verified end to end
* Decompress 18403025 (node224, EPYC 9534): roundtrip=OK, out sha256 159b85351e5f76e60cbe32e04c677847a9ecba3adc79addab6f4c6c7aa3744bc
  (enwik9), 1,000,000,000 B, wall 53.38 h, user 187,878 s, sys 2,771 s, peak tree RSS 10,258,856 kB. Archive 89,470,952 B
  (sha256 d64b9238…) + comp9 3,781,037 B ⇒ **S = 93,251,989 verified** (−136,967 B vs cmix-neif 2.0).
* Wall hours on our node are not the judged hours (the committee times on its own machine); the instruction count matched
  the baseline within 0.04 % at compress time.
* 2026-11-26T01:25Z slot 72: job 18483124 cancelled by me after 11 min (≈ 0.2 GPU-h), arms moved to
  `runs/72-flat/aborted-18483124/`. Two bugs: (1) four k40 arms on one 40 GB GPU → r01 ran out of memory; (2) `hp_train_env`
  reset the optimizer batch to 2^20 (8 micro-batches per step, not ctl.c64's 1), so the cooldown was not ctl.c64's recipe.
  Fixed in exp/72-flat-parent@cc9d26c. Calibration seen before the cancel (epoch 1, perturbed − clean train loss): c = 0.3
  +0.69 nats, c = 1.0 +1.18 nats, with the clean loss already +0.12/+0.17 above ctl. The worst-case ellipsoid is far
  stronger than random int4 noise of the same norm, so **the sweep moves down to c = 0.01 / 0.03 / 0.1** (pre-registered
  before any int4 result; kill line unchanged). Arms: job A = ctl, r001, r003; job B = r01, ctl2 (second control with an
  identical cfg = the pipeline's run-to-run noise, used for the noise clause of the kill line).
* 2026-11-26T01:27Z slot 72: submitted jobs 18484066 (ctl, r001, r003) and 18484067 (r01, ctl2), 1 thin A100 each, ≤ 2.5 h,
  account 2026-259; expected ≈ 1 GPU-h each.

## 2026-11-26T07:30Z — slot 42 — prefix round trip of 42-l1-b5h: first decode inconclusive (harness bug); ltrun.sbatch fixed
* 25 MB prefix (STOP 25,053,500). Encode 18483829 and decode 18483830 both exited 0.
  * The decoder consumed exactly the 4,082,145 coded bytes and wrote a 25,053,501-byte prefix (the reference size).
  * But `harness/slurm/ltrun.sbatch` compared `.input_decomp.cmix.temp`, while the L1_DSTOP decoder writes
    `.cmix.temp`. The compare said "no such file", and the work directory (with the decoded bytes) was deleted.
* **Fixed on `exp/42-eg2-port`:** the compare falls back to `.cmix.temp`, and the decoded prefix is kept as
  `decoded_prefix.bin`. Anyone who copies ltrun.sbatch from `exp/24-build` or `exp/04-loader` should take this fix.
* Decode rerun: job 18484178 (first attempt kept in `runs/42-eg2port/rt-b5h/run1/`).

## 2026-11-26T07:25Z — slot 73 — KILLED at the pre-registered line: annealed soft rounding in QAT keeps ≤ 3 % of the rung's int4 gap
* Job 18483871 (1 thin A100, 1:21:30 ⇒ 1.36 GPU-h, account 2026-259; exp/73-annealed-qat@a79705a). k40, parent ctl.c128,
  12-epoch ladder QAT, strict in-sample int4 (12,458,841 tokens); bytes = KT + 7.06 b/row. `harness/slot73/r73.py k40` →
  `$HP_WORK/runs/73-pqn/k40/r73.json`.
  | arm | int4 bits/tok | ΔCE vs ctl | share of gap (0.03353) | bytes | Δbytes | rung S-proxy |
  |---|---:|---:|---:|---:|---:|---:|
  | ctl (no wrapper) | 1.942372 | – | – | 126,795 | – | – |
  | qn50 (Quant-Noise, P0 0.5) | 1.941558 | −0.000814 | 2.4 % | 126,503 | −292 | −1,553 B |
  | qn0 (Quant-Noise, P0 0) | 1.941287 | −0.001085 | 3.2 % | 126,199 | −596 | −2,485 B |
  | pqn0 (noise U(−½,½)·s, P0 0) | 1.942458 | +0.000086 | −0.3 % | 126,729 | −66 | −29 B |
* Noise: my ctl vs slot 68's identical recipe (1.941944, 126,847 B) = 0.00043 bits/token, 52 B (the QAT is not
  bit-reproducible run to run). **No arm passes** (needed ΔCE ≤ −0.00335). The gated k20 replication 18483872 was cancelled
  by me before it started (it would have trained nothing).
* Reading: float rows early in QAT (Quant-Noise) help a little and monotonically in the float share (qn0 > qn50); pseudo-
  quantisation noise does nothing. qn0's CE gain is 2.5× noise from one seed; its byte gain (−0.47 % of the container,
  11× the byte noise) looks real. Scaled to full size (CE as a share of the 0.069 gap, bytes as a share of the
  container): ≈ −0.10 MB (CE, weak) + ≈ −0.03 MB (bytes) ≈ **−35 … −136 KB**, below the bar. Consistent with lit review 41
  idea 4's 0–0.15 MB. Because it is free at ship time (same container, recipe only), I replicate qn0 once on k20 to
  tell the lead whether it is a real small add-on to the main-line QAT recipe (next entry). Not a family any more.
* 2026-11-26T07:30Z slot 73: **pre-registration of the add-on check** (not the family): k20, parent ctl.c128, λ 1.07e-7, d_mlp 224,
  arms ctl + qn0, same code. "Real add-on" if qn0's rung S-proxy vs my k20 ctl < 0 with Δbytes < −0.2 % and ΔCE ≤ 0;
  otherwise the k40 hint is noise. ≈ 1.2 GPU-h (cap 1.6).
* 2026-11-26T07:31Z slot 73: k20 add-on check submitted, job **18484225** (arms qn0, ctl).

## 2026-11-26T07:45Z — slot 72 (fresh) — flat parent (SAM in the bf16 cooldown): KILLED by its kill line
* Jobs 18484066 (ctl, r001, r003; 1.24 h) and 18484067 (r01, ctl2; 0.87 h), k40, exp/72-flat-parent@cc9d26c; analysis
  `harness/slot72/r72.py` → `runs/72-flat/r72.json`. Strict in-sample int4 bits/token (bf16 / QAT gap / bytes):
  ctl 1.97088 (1.94741 / +0.02347 / 126,437); ctl2 1.97097 (noise +0.00009; ctl vs slot 66/68's arm 1.97056: +0.0003);
  c 0.01: 1.97389 (+0.00301; gap ×0.745; −312 B; dS_rung +2,965 B); c 0.03: 1.98030 (+0.00942; gap ×0.42; dS_rung +9,703 B);
  c 0.1: 2.00221 (+0.03133; gap −0.0099; dS_rung +33,427 B).
* SAM shrinks the int4 rounding loss strongly, but by not learning the detail: bf16 worsens ~3× more than the gap closes
  (Δint4/Δbf16 = 0.33/0.41/0.48), linearly in c down to c = 0.01, so there is no interior optimum. No arm beats ctl ⇒ dead per the
  pre-registered line. Full-scale (weak, unscaled): ≈ −120 KB of S for the mildest arm. Evidence that the bf16-int4 gap is a
  rate trade of the container, not a property of the sharp end point.
* Next families on my list are dead or ≈ 0 on paper (channel simulation: overhead > gain, matches slot 35 §2; gauge choice:
  only slot 35's 27.7 KB of symmetries, rotation raises entropy; INQ: superseded; see docs/notes/72-flat-parent.md). GPU used
  2.3 A100-h in total (incl. 0.19 h of the cancelled 18483124). Slot 72 done.

## 2026-11-26T07:40Z — slot 64 — test B (full-scale pg768): KILLED; per-layer MLP widths closed
* Job 18481569 (4 A100, 47 min ≈ 3.1 GPU-h; started 07:39Z): pg768 = 12,288 MLP units with the eval0 allocation
  (1024,1024,754,1024,703,831,437,659,1018,857,859,563,919,668,454,494), recovery recipe from warm_bf16, ranks EQUAL.
  **e4 eval 1.4442630 ⇒ dCE +0.03796** vs control 1.4063027; uniform p768 +0.03863. Ratio **0.983** (eval0 said 0.78,
  log-linear prediction 0.81). **Kill line (> +0.0363) fires.**
* Train-loss gap vs p768 by epoch: −0.0164 (e1), −0.0028 (e2), −0.0022 (e3), ≈ −0.0007 (e4 eval): the layer
  differences heal within two epochs and the remainder is still shrinking.
* Reading: with w_post ∝ w_eval0^γ the measured ratio gives γ ≈ 0.45 (γ = 0 would make the skewed allocation 1.13×
  worse than uniform), so the reallocation bound falls from 0.55 MB to ≈ 0.11 MB (B = 0.17) and the capped r1248 arm
  to ≈ 0.05 MB, before the further shrink the epoch trend implies. Below the 0.3 MB bar: r1248 not requested.
* Attempts row 64-pg768-e4 (−612 KB, = 28-p768-e4 −643 KB + 31 KB). GPU total slot 64: ≈ 3.35 GPU-h.
  Evidence: $HP_WORK/runs/64-widths/full/pg768/{train/result.json,jobs/18481569/}; note docs/notes/64-layer-widths.md.

## 2026-11-26T08:05Z — slot 74 (fresh) — claimed "non-dictionary literals as units" (numbers, URLs); KILLED at its kill line
* Claim `board/slots/74-literal-units.md` (07:55Z). Kill line written there before the measurement (not in this log first:
  my slip): dead if the coder's bits on text literals extrapolate to < 10 MB (even g = 5 % at pass-through 0.6 < 0.3 MB).
* Measurement (no job; 9 s on the login node, read-only): slot 09's L1 dump (`runs/09-dump10/09-dump/l1_dump.bin`, exact
  final coder cost per stream byte), article zone from stream byte 18.93 M (30.68 M bytes, 5,043.7 KB).
  Script/outputs: `$HP_WORK/runs/74-literal/{lit_share.py,lit_share.out,url_share.out}`.
  * digits: 3.33 % of bytes, **3.64 % of bits**, 1.438 bits/digit (transformer alone 1.466) ⇒ ≈ 3.1 MB of S.
  * URLs (stream form `\x8eJ//…` up to whitespace/]/|): 23,599 spans, 2.47 % of bytes, **2.48 % of bits**, 1.32 bits/byte,
    42 bits per URL ⇒ ≈ 2.1 MB of S.
  * Text literals ≈ 5.2 MB < 10 MB ⇒ **dead**. Agrees with slots 27/37/64's digit share (3.6 %). Note for the board:
    enwik9 has 34.5 M digit bytes (8.1 M in <id>/<timestamp>/<ip> lines) and ≈ 20 MB of raw URLs; both are already cheap in
    the leader's stream (dictionary codes for `http://`, domains; 1.44 bits/digit).
* Next: choosing the next family from my list (slot file); see the following entries.

## 2026-11-26T09:40Z — slot 74 (fresh) — side finding + pre-registration of family 9 (cache-aware states)
* Side finding (below the bar, not a family): census-2000 median incomes in the census pages are bracket interpolations
  L + W·a/f (f = households/families in the median bracket; a half-integer when the count is odd). On all 35,600 records
  (`$HP_WORK/runs/74-census/{income_frac.py,income_lik.py,income_lik.out}`, login node, 30 s): an exact mixture likelihood
  over f saves 1.43 (household) / 1.62 (family) bits per value against uniform-in-bracket (random control: +0.8–0.9 bits
  worse under the same model, so the structure is real). ≈ 6–7 KB per field, ≈ 25 KB for the four medians, before the
  leader's own residual coding (`censblock_zahl.h` codes a $2,500 bracket + position). Left for the lead as a free small item.
* Family 9 claim (appended to `board/slots/74-literal-units.md`): train SEMCACHE's keys / the transformer's states for
  retrieval. Ceiling: SEMCACHE ≈ −730 KB of S; ≥ 0.3 MB needs ≥ +41 % of its value.
* **Falsifier (pre-registered, before any run).** On slot 43's exact dump (`runs/43-replay/dump/sem_recs.bin`, p2l2x20):
  memory = stored records with spos < 85 M (39.8 M), queries = 400 k random lookups in [85 M, 99 M). Exact top-32 among
  same-previous-byte memory entries, readout exp((s − s_max)/0.02), mixture with p_tf(y) fitted per smax/p1 bucket by
  2-fold cross-fitting. Arms: (a) engine int8 key ck; (b) learned linear key map on the raw read xl (192→128); (c) learned
  map on [xl, x12] (384→128). Maps trained on lookups in [50 M, 70 M) with a memory-augmented softmax (TRIME/NCA loss)
  against stored records. **Kill line: if max(b, c) improves the mixture gain of (a) by < +15 % relative, the family dies**
  (TRIME retraining would then need ≥ 2.7× the frozen map's effect). ≥ +41 %: the map alone is ≥ 0.3 MB. Cost ≈ 4 core-h
  (extraction) + ≤ 1 GPU-h.

## 2026-11-26T08:05Z — slot 75 (fresh) — first pick withdrawn (collision); two families killed before claiming; claimed "KDA : window-attention layer mix"; PRE-REGISTRATION
* First pick "backlink / rare-word retrieved context rows" = slot 54's family (killed) → withdrawn (`board/slots/75-backlink-rows.md`).
  My first three listed families had died on reading (int kernel = 08; program bytes = 11; ship-once = 12).
* Killed before claiming, no job: **joint density model of the census record block** (1,449,957 B, ≈ 320 bits/record).
  Bits saved per value are ½·log2 of the residual-variance ratio, so a 21 % cut (0.3 MB) needs ≈ 1.5 bits/value over
  ≈ 45 values, i.e. ≈ 8× lower variance than the leader's online ridge + 8-NN estimate; a 30 % variance cut is
  0.26 bits/value ≈ 3.6 %. Ceiling ≈ 0.04–0.12 MB.
* Killed before claiming, exact count (login node, < 1 min): **copy codes for repeated spelled words.** Slot 09's dump
  (`runs/09-dump10/09-dump/l1_dump.bin`, articles 18.93–22.0 MB, 0.367 MB coded), standalone a–z runs: a word repeated
  within 4 KB costs **1.18 bits per occurrence in total** (64,968 runs, 9.6 KB); within 64 KB 5.4 bits; farther 7.5 bits;
  first occurrences 21.3 bits. The coder already copies; nothing to take. Script: scratch `spellrep.py` (to be kept in
  `harness/slot75/`).
* **Claimed** `board/slots/75-layer-mix.md`. Number questioned: the 3 KDA : 1 window pattern (set by cmix-neif-1.0
  when time was binding; never varied here). A KDA mixer at d = 192 has 199,747 params, a shared-KV window mixer
  98,306: **a swap removes 101,441 params = −80.6 KB of S** (3.180 bits/entry, two copies). Time per swap at full scale:
  +1.475 h window attention (W = 2048) − 0.283 h KDA − 0.167 h matmuls ≈ **+1.03 h**; at W = 512 ≈ 0 h (0 … +0.3).
  So swaps are a bytes-for-hours trade, i.e. a buyer for the 5.3 unspent hours (W = 2048: 4 swaps) or nearly
  time-free (W = 512: up to 12 swaps).
* Arms (exp/75-layer-mix@349595d, `harness/slot75`): s4w2048, s4w512 = KDA mixers of layers 1, 5, 9, 13 replaced by
  window-attention mixers (pysrc Attention, 3 q heads, 1 KV head, q/k RMS norm, RoPE, no value embedding), window 2048 /
  512, q/k/v at the trainer's init, **output projection 0** (start = parent with those KDA mixers ablated; damaged start,
  gate kind `damaged`). Ladder: slot 33's rung parents k40/k20/k10 ctl.c128, plan of ftlr0.0005/ctl (lr 5e-4, stop e16,
  same seed/data), reference = that finished control. CPU test (test75.py, k40 parent, sdpa + reference KDA): zero-init
  swap equals the parent with the 4 KDA mixers ablated to the last bit; params −21,172 + 9,608 at k40; all new tensors
  get finite nonzero grads, no unused params; the per-layer window acts (W = 8 ≠ 2048 = 700 on a 659-row document).
* Statistic: e16 ln-N extrapolation (fit69's method) P, corrected for the ladder's capacity-removal under-shoot
  (slot 33: p512 ratio 0.79): Pc = P/0.79 if P > 0. ΔS(n swaps) = 46.6 KB per 0.001 × Pc − n × 80.6 KB, hours inside the
  spare (r = 1, QAT not tested). Per 4 swaps:
  **KILL if Pc > +0.0047 bits/token for both arms** (then even 12 time-free W = 512 swaps at linear scaling give < 0.3 MB);
  **ALIVE if Pc ≤ +0.0005 for either arm** (4 swaps ≥ 0.3 MB) → priced proposal to the lead; else WEAK → one s12w512
  ladder arm to test linearity (≤ 2.5 GPU-h). Prior against: generic param removal at full size costs ≈ +0.023 bits/token
  per 1 M params (slot 28's ×0.75) ⇒ ≈ +0.009 for these 4 swaps; the swap must recover half of that through attention.
* GPU: one thin A100, both arms × 3 rungs concurrently (PER_GPU=6), −t 2:00, account 2026-259, ≤ 2 GPU-h (cap 2.5).
* 08:12Z slot 75: job **18484302** (thin A100, PER_GPU=6) started 08:03Z; the four k10/k20 arms died at start with CUDA OOM
  (6 rung processes > 40 GB during compile/autotune), the two k40 arms run. Second job **18484320** (thin, PER_GPU=2,
  −t 1:45, same binding code) submitted to take the k10/k20 arms (multi33 LOCK keeps the two jobs off each other's arms).
  GPU cap unchanged (≤ 2.5 GPU-h expected for the test; worst case 3.75 h allocated).
* 2026-11-26T10:05Z slot 74: family 9 falsifier jobs: extraction 18484303 (CPU, 4 cores; `$HP_WORK/runs/74-cache/code/extract.py`),
  key-map GPU job 18484321 (1 × A100, ≤ 1.5 h, afterok; `code/keymap.py`, dry-run on synthetic data passed). Analysis job,
  not a trainer arm (no train/log.jsonl, so the §7 watcher does not apply).

## 2026-11-26T08:35Z — slot 73 — k20 add-on check: Quant-Noise (qn0) is a real but sub-bar recipe add-on (≈ −0.5 % container bytes, CE ≈ 1–3 % of the gap); slot closed
* Job 18484225 (1 thin A100, 1:09:58 ⇒ 1.17 GPU-h). k20 c128, λ 1.07e-7, 24,647,253 tokens. `r73.py k20` → runs/73-pqn/k20/r73.json.
  | arm | int4 bits/tok | ΔCE | share of gap (0.03778) | bytes | Δbytes | rung S-proxy |
  |---|---:|---:|---:|---:|---:|---:|
  | ctl | 1.848039 (slot 68: 1.848050) | – | – | 229,691 | – | – |
  | qn0 | 1.847569 | −0.000470 | 1.2 % | 228,590 | −1,101 (−0.48 %) | −3,309 B |
* Pre-registered add-on line (S-proxy < 0, Δbytes < −0.2 %, ΔCE ≤ 0): **met**. Both rungs agree on bytes (−0.47 % / −0.48 %);
  the CE gain (3.2 % / 1.2 % of the gap) is within 1–2.5× run-to-run noise (0.00043 at k40, 0.00001 at k20) and shrinks
  from k40 to k20. Full-size conversion (bytes as a share of p2l2x20's 3,483,102 B ×2; CE as a share of the 0.069 gap at
  46.6 MB per bit/token): −33 KB (bytes) + −39 … −103 KB (CE, weak) ≈ **−35 … −136 KB, central ≈ −70 KB**, before
  checking that it stacks with slot 40's end-of-QAT finish. Far below the 0.3 MB bar; the family is closed.
* For the lead (not submitted; recipe-only, zero ship cost): one full-scale QAT arm = p2l2x20's recipe with rx7r_pqn.py
  (PQN73_MODE=qn, P0 0, F1 0.6) from parent2 ≈ the cost of p2l2x20 (2 A100 × ~10–14 h). Worth it only bundled into the next
  main-line QAT run that happens anyway.
* Slot 73 GPU total 2.53 GPU-h (18483871 1.36, 18484225 1.17), account 2026-259; CPU ≈ 0.
* 09:10Z slot 75: the watcher's HARD loss_vs_ref alarms on s4w2048 / s4w512 (jobs 18484302 / 18484320) are expected by design:
  the arms start with four KDA mixers ablated (fresh window mixers, zero output projection), pre-registered as kind
  `damaged`; every arm dir has `watch/own_gates` ("gate33.py --kind damaged", written by multi33 at arm start), so gate33's
  damaged-start gates apply. No action.
* 2026-11-26T10:45Z slot 74: family 9 first result, job 18484321 (19.6 min on 1 A100 ≈ 0.33 GPU-h): mixture gain over
  p_tf on 421,761 eval lookups (2-fold cross-fitted): engine key ck exact top-32 **1,799.5 bits** (τ 0.01); learned map on
  xl **1,528.0** (−15 %); learned map on [xl, x12] **1,510.5** (−16 %). Kill line (< +15 %) fires. Caveat that makes it
  weak: the proxy's memory stopped at 85 M (no recent entries), so it reproduces only 22 % of the engine's own readout gain
  on the same queries (8,003 bits), and the learned arms were best at the smallest τ of their grid. Fairness re-run
  (causal memory up to 1,024 bytes before each query, wider τ grid): extraction 18484409, GPU 18484410.
  Evidence `$HP_WORK/runs/74-cache/{keymap-18484321.out,keymap_result.json}`.

## 2026-11-26T10:00Z — slot 42 — prefix round trip of 42-l1-b5h: EXACT
* Decode rerun 18484178 (fixed compare): 25,053,501 decoded bytes, sha256 9c6a7abd… = the encoder's reference prefix,
  **roundtrip=EXACT**. Covers the metadata blocks, the text start and 6 MB of articles. That exercises both caches
  (layer-12 key copy, extra layer-0 input, final-mixer column, serial end stage) and BITLSTM without resets.
* Slot 42 done. CPU total **276 core-h** (sacct; budget 200 + 100 granted): builds ≈ 14, first L1 job 165.8,
  EG2 check 12.7, half-size job, round trip (compute.md has the breakdown).

## 2026-11-26T11:25Z — slot 74 (fresh) — family 9 (cache-aware keys): KILLED by its kill line (fair re-run)
* Jobs 18484409 (CPU, appends the 8,425,758 stores of [85 M, 99.2 M) to the memory) and 18484410 (1 A100, 24.8 min).
  Memory is now causal (every store ≥ 1,024 bytes before the query), so the proxy reproduces the engine: engine readout
  8,003 bits; exact top-32 with the engine key ck 9,220.8 bits (τ 0.01; exact search > SimHash, as slot 43 found).
* Learned key maps (memory-augmented softmax on [50 M, 70 M) lookups, bank = stores in [30 M, 50 M), init = LS fit of the
  engine projection, cosine 0.995): xl 192→128 **9,378.2 bits (+1.7 %)**, [xl, x12] 384→128 **9,513.9 bits (+3.2 %)**,
  both at their best τ of a 4-point grid. Kill line < +15 % fires. Scaled: +3.2 % of SEMCACHE's ≈ 730 KB ≈ +23 KB before the
  map's own bytes (12–25 KB per copy, ×2) ⇒ ≈ 0 net. Reading: SEMCACHE's CE-by-product keys are already nearly as good as a
  key trained for kNN on the same states; TRIME-style retraining would need ~13× the frozen map's effect for 0.3 MB.
* Slot 74 totals: GPU 0.74 A100-h (18484321 + 18484410), CPU ≈ 2 core-h. Evidence `$HP_WORK/runs/74-cache/`
  (`keymap-18484410.out`, `keymap_result_v2.json`, `keymaps.pt`); code `exp/74-literal-units@550ef3b` (`harness/slot74/`).
  Note `docs/notes/74-literal-units.md`. Remaining families on my list are dead by reading; slot 74 done.

## 2026-11-26T09:35Z — slot 75 — s4w2048 / s4w512 KILLED at the pre-registered line; slot closed
* Jobs 18484302 (56 min) + 18484320 (68 min), thin A100, 2026-259: **2.07 GPU-h**. fit75.py (exp/75-layer-mix@a8bd815),
  output `$HP_WORK/runs/75-mix/fit75.json`. Gaps arm − ftlr0.0005/ctl, bits/token, e16 (e4 / e8 in the fit table):

  | arm | k40 | k20 | k10 | ln-N pred at 9.29 M | corrected (/0.79) | ΔS 4 swaps (r = 1) |
  |---|---:|---:|---:|---:|---:|---:|
  | s4w2048 | +0.0289 | +0.0311 | +0.0254 | +0.0202 ± 0.0206 | +0.0255 | +0.87 MB worse (+4.1 h on top) |
  | s4w512 | +0.0286 | +0.0300 | +0.0242 | +0.0176 ± 0.0188 | +0.0222 | +0.71 MB worse (≈ time-neutral) |

* **Kill line met** (corrected > +0.0047 for both; 4–5× over it; even the largest rung alone is +0.024). Healing is slow
  and similar at every rung (k40 e1/e2/e4/e8/e16: +0.085/+0.055/+0.043/+0.035/+0.029): four fresh window mixers do not
  recover what the four KDA mixers held, at half their bytes. W = 512 ≈ W = 2048 at every rung (≤ 0.0011 apart): the
  window mixers add local attention, nothing that needs reach. A damaged start overstates a fully trained gap, but the
  ladder is calibrated in exactly this mode (slot 33: full-scale damaged fine-tunes), and the gap would have to fall 5×.
* Reading: per byte, a KDA mixer is worth ≥ 2× a shared-KV window mixer here; the 3:1 pattern is not the place where the
  spare hours buy bytes. With slot 69 (query heads), attention is no buyer of run time in either direction.
* Results in scoreboard/attempts (75-swap4-w2048, 75-swap4-w512). Write-up docs/notes/75-layer-mix.md. No GPU request.

## 2026-11-26T11:45Z — slot 76 (fresh) — family 1 (non-weight program bytes): KILLED by reading, no job
* Claimed `board/slots/76-program-bytes.md` with kill line "non-weight bytes of both programs < 300 KB, or first
  prototype < 50 KB". The prompt's slot-11 line ("compiler flags and packer ≤ 3 KB") understated what slot 11 measured:
  `docs/notes/11-round2.md` §C has the exact census (programs in S 395,323 B: comp9 211,438 + decompressor 183,885; the
  entry's own packer beats paq8px -12L by 1.3–1.8 %; -Os everywhere reaches only −16 KB; encoder-only code already cut
  from the decompressor; dictionary already derived at run time, tier 1 of slot 12 = 0). Removing code means removing
  components that buy MBs. Realistic ceiling ≤ ~30 KB ⇒ below the 0.3 MB bar. My collision; moving to the next family.
* Also killed by reading before claiming (on my list): weights counted once (hrules.htm 2026-11-26: comp9a = decomp9
  still counts the program twice; slot 09 found the same), comp9 regenerating weights (slot 12 tier 3, GPU-measured ≤ 52 %
  recovery).

## 2026-11-26T12:40Z — slot 76 (fresh) — family 2 (cross-page list items): KILLED by exact count, below the bar
* Idea: list lines ("*"/"#") whose first non-date link points at an article coded EARLIER (calendar births/deaths,
  disambiguation entries, "List of" pages, in-article lists) carry a description that paraphrases that article's lead;
  a forward-link lead row after the link (decoder has the target) would make it cheap. Kill line (pre-measurement, in my
  scratch): covered lines must hold ≥ 2.4 Mbit of plausibly removable cost (≥ 0.3 MB) at an optimistic 50 % saving.
* Job 18484717 (CPU, 2 cores, ~10 min): `exp/76-list-items:harness/slot76/list_items.py` on enwik9 + the leader's order
  (`runs/e09/order_leader.txt`), redirects resolved. Output `$HP_WORK/runs/76/list_items.json`, `li_18484717.out`.
  Covered lines (target coded earlier) / their original-text bytes / bytes after the link:
  articles 126,491 / 10.67 MB / 5.86 MB; calendar 16,896 / 1.64 MB / 1.05 MB (only 7,989 have the page's date in the
  target's first 800 B); "List of" 29,575 / 1.66 MB / 0.84 MB; disambiguation 11,035 / 0.84 MB / 0.49 MB; other ns 2,989.
  Total ≈ 15.1 MB original ≈ 7.5 MB of stream ≈ 1.1 MB of payload for whole lines, ≈ 0.6 MB for the descriptions.
* Reading: even halving every covered description (optimistic) is ≈ 0.3 MB gross before the rows' run time (~6–11 M
  inserted rows, 0.3–0.9 h) and before what link context / SEMCACHE already take; realistic 10–25 % ⇒ 0.06–0.15 MB.
  It is also a new inserted-row class (slot 54's family: untrained classes cost −0.12 bits/row). Calendar alone ≤ 30 KB.
  Below the bar; not pursued.

## 2026-11-26T13:05Z — slot 77 (fresh) — CLAIM + kill line: weight-free encoder (decoder-side information)
* Claimed `board/slots/77-weight-free-encoder.md` (first pick, integer decode kernel, withdrawn: slot 08's family).
  Idea: Slepian–Wolf / binning lets comp9 send hash bits without running the transformer, so comp9 would not need the
  container (ceiling 3.74 MB of S). Theory warning: bounded sequential-decoding work needs rate >= the cutoff rate
  (Renyi H_1/2), not H.
* Kill line (before any run): on slot 62's A19 fixture with the shipped engine, (a) H_1/2 - CE > 0.0614 bits/token
  (= 3.74 MB / 487.3 M tokens) AND (b) the best per-token binning scheme whose hash length the encoder sets from
  weight-free features (PPMd prior), with misdecodes repaired by a shipped correction list (paid twice), costs
  > CE + 0.0614 bits/token at one transformer pass per token. Both => family dead. Cost: <= 2 CPU core-hours, 0 GPU.

## 2026-11-26T13:40Z — slot 77 (fresh) — weight-free encoder (Slepian–Wolf): KILLED by exact measurement
* Jobs 18484735, 18484774 (CPU, 2 cores, ~6 min each): `exp/77-weight-free-encoder:harness/slot77/row_dist.cpp`
  (slot 03's row_ce + per-row stats) on slot 62's A19 fixture, shipped 2.0 weights; engine CE 1.416288 = slot 62's.
  Evidence `$HP_WORK/runs/77/` (a19.dist.bin, a19.qranks.u8, a19.analysis.json, a19.analysis2.json).
* (a) Renyi H_1/2(p) = 2.289 vs CE 1.416 bits/token: +0.873, 14x the 0.0615 line (bounded-work sequential decoding
  cannot get below H_1/2). (b) best weight-free per-token scheme (bin = PPMd rank mod M, M per H(q)xH_1/2(q) bucket,
  misdecodes repaired by a correction list paid in both programs at 20 bits): 3.38 bits/token = CE + 1.96 (32x past
  the line); random hashing 5.49; even with M told p's rank for free (unrealisable) CE + 0.14..0.60.
* Reading: 27.6 % of targets are not p's top token and the encoder cannot tell which; the second container copy stays.
  With slots 12 and 31 this closes "weights once" from every side. Rest of my list dead by reading/arithmetic
  (docs/notes/77-weight-free-encoder.md). No GPU used, no GPU request.

## 2026-11-26T12:00Z — slot 78 (fresh) — claim, collision, second family, kill line
* First pick (inserted context rows as the buyer of freed hours) = slot 54's family (killed, 18477231). Withdrawn
  before any work. Second family claimed: **correlated partner layers, coded conditionally** (board/slots/78-context-buyer.md):
  keep all parameters unique, make same-type layer pairs (l, l+8) correlated (tied start / soft pull), code partner
  int4 codes given the anchor's. Hard tying (08/44) is its ρ = 1 end point.
* Paid route (soft pull from an untied parent) priced on paper: quadratic interpolation to the measured hard-tie cost
  (T2: +0.0827 bits/token for 4.52 M partner weights ≈ 0.86 B of S per weight) loses at every ρ unless the cost at small
  ρ is < 21 % of that curve. Only the free route can reach the bar.
* **Kill line (free route), before running:** in slot 08's full-scale `u2` (untied from the aligned-average T2 start),
  the empirical conditional-code saving H(qB) − H(qB|qA) over the T2 partner tensors, at a per-row step giving
  ≈ 3.2 bits/weight, is **< 0.27 bits/weight at e28** (< 0.3 MB of S), **or** it falls by more than half from e10 to
  e28 (extrapolates to ≈ 0 over the ~700 epochs a shipped model trains) ⇒ dead. Secondary: slot 44's ladder `uk`
  (KDA-only) at e8/e16/e28 on three rungs, same statistic. CPU only, existing checkpoints.

## 2026-11-26T14:10Z — slot 79 (fresh) — CLAIM + kill line: intermediate-layer experts (zero-byte logit lens)
* Claimed `board/slots/79-layer-experts.md`. Idea: the shipped network's truncated outputs (residual stream after
  layer L-1 through the existing final read/norm/head; 0 bytes, ~head cost each) as extra experts for the coder's
  mixer, i.e. spend a little run time on more predictions from the same weights. Ceiling guess 0.13–0.33 MB.
* First test (CPU only, <= 5 core-hours): slot 13's HP13_EXIT hook in mode 2 with every scored row flagged gives the
  truncated network for L in {8,10,12,14,15} on slot 62's A19 fixture; dump per-row p(target), max p and entropy of
  the full net, each truncated net and the PPMd prior. Fit a context-gated mixture (gates from non-target features
  only) on the first half of the documents, score the second half.
* Kill line: held-out gain of (full + truncated experts + prior) over (full + prior) < 0.0064 bits/token
  (= 0.3 MB of S at 0.47 MB / 0.01 bits/token) for the best arm => family dead. A generous proxy: logistic per-bit
  mixing in the coder and the 0.51 pass-on for hard bytes are not applied, so a pass here is necessary, not sufficient.

## 2026-11-26T10:19Z — slot 78 (fresh) — correlated partner layers: KILLED at the pre-registered line
* (Timestamp note: my previous entry's "12:00Z" stamp was wrong; it was written at ≈ 10:10Z, before this run.)
* Measurement: `exp/78-paired-layers@a6fd225`, `exp78/pairs.py <ckpt>` (login node, < 1 min each, no job id; CPU only):
  per-row step c·σ_row with c set so the partner codes have H = 3.2 bits/weight; saving = H(qB) − min(H(qB|qA) bias-corrected
  by a shuffled-anchor control, H(q(B − βA))). Evidence: `$HP_WORK/runs/78-pairs/u2.txt`, `uk.txt`.
* Slot 08's full-scale `u2` (untied from the aligned-average T2 start, 4,521,984 partner weights): ρ 1.000 (init) →
  0.362 (e10) → 0.298 (e20) → **0.292 (e28)**; saving 3.200 → 0.110 → 0.073 → **0.070 bits/weight = 39.5 KB per copy,
  0.079 MB of S gross** (kill line 0.27 bits/weight). Gates keep ρ 0.6–0.7 but are 6.5 % of the weights; MLP and q/k/v/o
  fall to ρ 0.19–0.40 by e10.
* Slot 44's ladder `uk` (final): saving 0.061 / 0.049 / 0.037 bits/weight on k40 / k20 / k10 — falls with size.
* Paid route (soft pull) dead on paper, anchored on u2 (ρ 0.29, cost 0) and t2 (ρ 1, +0.083): ρ 0.6 costs ≈ 1.17 MB
  for a 0.36 MB saving; ρ 0.9 costs ≈ 3.1 MB for 1.36 MB.
* Family dead. Nothing else on my list reaches 0.3 MB (list and reasons in docs/notes/78-paired-layers.md). Slot 78 closed.

## 2026-11-26T10:19Z — lead — explorer pool reduced to one
* Round 3 has closed 28 slots (51–78) with none above the 0.3 MB bar; the last ten found nothing above the bar on their own
  lists once they read the board, and recent first picks keep colliding with closed families (08, 11, 54). Each slot
  costs little GPU (≈ 0–3 GPU-h) but the yield has been zero for a day. I keep one explorer (79) running and replace it
  when it closes, rather than four; the main line's two full runs (stk1 ≈ Nov 27–29, combined candidate ≈ Nov 30) are
  the next results that move S.

## 2026-11-30T18:33Z — lead — stk1 verified; combined candidate compressed (decode and time check pending)
* **stk1** (builds/40-rel-stk1): compress 18466354 node223, 58.48 h wall, user 207,570 s, archive 89,407,434 B (sha256
  a0d34c31…), comp9 3,783,340 B ⇒ **S = 93,190,774 (−198,182 B vs cmix-neif 2.0)**; decompress 18466355 node223, 50.16 h,
  roundtrip=OK (sha256 159b8535…), peak RSS 10,259,516 kB. Extrapolation was −211 KB (slope 0.512): the full run lands
  13 KB short of it, inside slot 40's band (−64…−83 KB vs p2l2x20; measured −61.2 KB).
* **Combined candidate** (builds/50-rel-stk1-b5h): compress 18483831 node225, 61.44 h wall, user 213,765 s, sys 5,445 s,
  peak RSS 10,260,600 kB, archive 89,316,982 B (sha256 2a1fea08…), comp9 3,784,024 B ⇒ **S = 93,101,006 (−287,950 B)**;
  predicted 93,081,000 (band 93,038,000–93,116,000): inside the band, 20 KB short of centre. Decompress 18483832 running.
* **Run-time caution.** Wall times on our nodes are not comparable across runs: stk1 adds no instructions yet took 58.48 h
  vs p2l2x20's 55.19 h (and stk1's own decompress took 50.16 h on the same node). Against p2l2x20 the combined compress
  scales to 54.8 reference hours, above the 54.52 h limit; against the published baseline's 59.9 h on our nodes it scales
  to 50.4 h. Slot 42's instruction count said ≈ 51.5 h as a floor. Slot 42 now measures b5h vs control on one node at the
  same time (pre-registered rule: PASS ≤ 53.5 h, MARGINAL 53.5–54.5, FAIL above). The combined candidate is not claimed
  as within limits until that is in.

## 2026-11-30T09:00Z — slot 42 — same-node time ratio of the combined candidate: PRE-REGISTRATION (before running)
* Question (lead): the full compress of `50-rel-stk1-b5h` took 61.44 h on node225, against 55.19 h (p2l2x20,
  node228) and 58.48 h (stk1, node223). Does #2-half really cost that much, or is it node noise?
* **Programs:**
  * the L1 twins of the release builds: `50-l1-stk1-b5h` (stk1 + #5 + #2-half, same source and defines as
    `50-rel-stk1-b5h` plus `-DL1_HARNESS=1`);
  * control `50-l1-stk1-b5` (stk1 + #5, no #2-half; stk1 and #5 add no instructions, so it stands in for p2l2x20's
    time).
  * The L1 log carries exact user cycles, instructions, user/system seconds and wall time at every 50,107-byte
    checkpoint.
* **Layout:** one job, one node, 4 runs at once, each on its own physical core (`-c 8`, sibling threads idle):
  `ctlA` core 1, `b5hA` core 2, `b5hB` core 3, `ctlB` core 4. That gives two pairs with the programs swapped between
  cores, under the same node load and memory pressure.
* **Prefix:** STOP_PCT 24 = 120,256,800 B (budget ≤ 120 core-h: 4 × 2 threads × ≈ 15 h). It covers the post-fill
  regime: in b5h the PPMd pool was flat from ≈ 74 MB, so ≈ 45 MB of it lies inside the prefix. Time limit 15:30.
* **Ratio:** R = user cycles of b5h / user cycles of ctl, for each of the 4 (b5h_i, ctl_j) combinations, over
  (i) the whole prefix and (ii) the post-fill window 75.16 MB … P (window 150 … P). **R_used = max(mean R_whole,
  mean R_post)**; spread = min … max over the 4 combinations.
* **Paging:** the larger of (a) the measured full-run Δ system time, 5,445 − 2,904 s = +0.71 h (other nodes), and
  (b) this job's Δ system time, b5h − ctl, extrapolated to the full stream from its post-fill rate.
* **Decision rule (lead's):** projected reference time = 49.18 h × R_used + paging.
  **PASS ≤ 53.5 h, MARGINAL 53.5–54.5 h, FAIL > 54.5 h.** The spread is reported with it. If the spread's top
  crosses a threshold, the verdict carries the worse class in brackets.
* Also reported: the wall-time ratio, the instruction ratio (expected ≈ 1.03), and cycles per instruction per arm.

## 2026-11-30T18:53Z — lead — arXiv 2611.35517 ("Universal scaling law", Bu et al.) read in depth at the owner's request
* A training-curve forecasting paper (scaling collapse, LR and weight decay ∝ 1/√T keeping η·λ·T fixed, joint
  checkpoint fits; 0.43–14 B params, held-out, bf16). No mechanism that changes bits or bytes: direct value 0.
* Two useful readings for us: (1) per-step arms (weight decay, momentum half-life) must be compared at matched η·λ·T
  across ladder rungs; our rungs ran at 0.09–0.36 vs 0.44 at full size. (2) Slot 46's 5-epoch wd 0 screen saw only a
  quarter of the 20-epoch decay integral; scaled, wd 0 in QAT may be worth −0.07…−0.22 MB (≈ 60 % by the reader's
  estimate), which raises the priority of README item 5's bundled QAT run.
* Cheap zero-GPU checks it suggests: a leave-one-out curve forecast on existing 20-epoch QAT logs (< 1 core-h; if it
  holds to 0.0005 bits/token, QAT arms could stop at epoch 5), and re-plotting slot 44's wd gaps against cumulative η·λ.
  Full analysis: docs/notes/lit-2611.35517.md.

## 2026-11-30T09:30Z — slot 79 (fresh) — intermediate-layer experts (zero-byte logit lens): KILLED by its kill line
* Jobs 18537730 (lens dumps, 6 cores, 11 min) and 18537731 (mixture fit, 8 cores, 3.5 min); a first pair
  (18484829/18484865) used a 205-token row and is void: targets 205–207 exist, the row has 208 entries.
  Code `exp/79-layer-experts:harness/slot79/` (row_lens.cpp on slot 13's HP13_EXIT hook, mode 2, every read row
  flagged; mix_lens.py). Evidence `$HP_WORK/runs/79/` (a19.L*.result.txt, mix_18537731.out, mix_lens.json).
* Slot 62's A19 fixture, shipped weights, 1,360,924 scored rows. Full net 1.416288 bits/token (= slot 77). Truncated
  nets: drop layer 15 1.5291 (+0.113), from 14 1.7948, from 12 2.0815, from 10 3.0081, from 8 3.1396.
* Mixture fit on the first 175 documents, test on the other 174 (678 k rows); gates = full-net entropy (9 bins) x
  full/lens top-1 agreement. Test: full alone 1.418577, full+prior 1.418578 (geo) / 1.418538 (lin). Adding a lens
  changes it by +0.000015..+0.000075 (geo) and -0.000003..+0.00036 (lin); all five lenses together +0.000066 (geo),
  +0.00029 (lin). Best arm -0.000003 bits/token against a kill line of -0.0064: >2000x short, every other arm worse.
* Reading: AttnRes's final read already mixes every block over depth, so a truncated read adds no independent
  information; the plm head already mixes in the PPMd prior (full+prior mixing ≈ 0 as well). Family dead; no GPU used.

## 2026-11-30T19:05Z — slot 80 — QAT bundle (Muon wd 0 + Quant-Noise) at full scale: PRE-REGISTRATION (before any job)
* **Question.** Do the two small QAT add-ons nobody could justify alone pay when stacked in one full 20-epoch run, and
  does slot 40's finish still add on top? Code: branch `exp/80-qat-bundle` (worktree `$HP_WORK/wt/80`, from
  exp/46-mixed-precision@021cbc9 + slot 40's `fp32fin/` + slot 73's `rx7r_pqn.py`); trainer `qgap/rx7r_b80.py` reads
  both knobs from the arm's cfg.json (`hp_muon_wd`, `hp_pqn73`).
* **Arms** (each = p2l2x20's recipe exactly: parent2 + its opt.pt, pkg neif2-full, 06_qat lr 5e-4 cosine_exact → 0.025,
  λ 5.4e-9, ±7, SCALE_STEPS 64, 20 epochs, 2 A100, seed handling of rx7r, data order seed 0; `qarm.sh`):
  * **A = b80qw**: Muon wd 0 in QAT (slot 46) + Quant-Noise rows in float, P0 0 → 1 at F1 = 0.6 of the updates (slot 73 `qn`).
  * **B = b80w**: Muon wd 0 only (attribution). Run in parallel: budget A + B ≈ 41 GPU-h + finish ≈ 4 < 60.
  * Control = p2l2x20 (18363792): strict 1.4137141, NP2 3,483,102 B; reused, not rerun. Run-to-run noise of 20-epoch
    arms 0.0005 bits/token (protocol §7.3), ≈ 15 KB at s = 0.5, ≈ 23 KB at 0.765. Watcher reference p2l2x20.
* **Scoring** (epoch 20): strict in-sample CE (qeval, n 487,298,491) and the NP2 container from the same exporter as
  p2l2x20/stk1 (`wt/04-qgap/.../export_arm.sbatch`). ΔS = s·ΔCE·N/8 + 2·ΔC vs p2l2x20; a CE gain at s = 0.765 and 0.5,
  a CE loss at 0.765 only.
* **Kill line (A):** the bundle dies if **ΔS vs p2l2x20 > −30 KB at s = 0.5**. (With ΔC = +10 KB that needs ΔCE < −0.00164.)
  B is attribution only (no kill, no finish); A − B = the Quant-Noise part on a wd 0 base.
* **Prior.** wd 0: 5-epoch −0.00135 (slot 46), 20-epoch estimate −0.0044…−0.0054 (lit-2611.35517, ≈ 60 % confidence);
  my own prior is lower, −0.0015…−0.004, container +10…+30 KB. Quant-Noise: −0.0005…−0.001 and −0.5 % container
  (≈ −17 KB). Bundle: ΔCE −0.002…−0.005, ΔC −5…+30 KB, ΔS at 0.5 ≈ −40…−150 KB. P(pass) ≈ 0.6.
* **If A passes: slot 40's finish, exactly as stk1:** freeze spec = codes flipping ≥ 2 times over A's e15–e20 milestones
  (`freeze_spec.py … 2`), 1 epoch at the final lr with them frozen (`frz.sh`, rx7r_freeze, Muon wd 0.1 as stk1, no
  Quant-Noise), then epoch 1 of the 16-epoch 07_fp32 plan (lr 1e-7, `fp32fin.sh`). Score vs stk1 (1.4111938,
  3,485,404 B) at s = 0.765 and 0.5, then an L1 10 % slope run (slot 24/40/46 method: ltbuild of exp/24-build@4249601
  with -DL1_HARNESS=1 -DL1_DUMP=1 and the container FNV, l1run STOP 49,605,930, l1_slope.py vs p2l2x20's dump 18398061,
  Δ coded bytes vs stk1's 18462319 on the same prefix). Hand-over rule: the finished container goes to the lead if its
  ΔS vs stk1 at the measured slope is ≤ −30 KB; prediction with a band.
* Expectation for the finish: slot 40's −0.0025 came mostly from ending QAT's oscillation, which wd 0 and Quant-Noise
  do not address, so I expect most of it to stack (−0.0015…−0.0025).
* Budget: ≤ 60 GPU-h (account 2026-259; 167 if 259 queues slowly), CPU ≤ 80 core-h.

## 2026-11-30T18:58Z — slot 80 — jobs submitted (pre-registration above was appended at 18:57Z; its header time 19:05Z is wrong)
* Arm A b80qw: job **18537900** (2 A100, 14 h, berzelius-2026-259, slot full80-b80qw, exp/80-qat-bundle@349734f).
* Arm B b80w: job **18537901** (same). Arm dirs `$HP_WORK/runs/04-qgap/full/arms/b80{qw,w}`, snapshots and logs
  `$HP_WORK/runs/80-bundle/`. Queue estimate at submission: start ≈ 2026-12-01T01:40Z.

## 2026-11-30T20:05Z — slot 81 (fresh) — claim + pre-registration: product-key memory layers at equal bytes
* Claim: `board/slots/81-memory-layers.md`. Question: per added parameter, does a product-key memory (Lample 2019) next
  to the MLP buy more bits/token than more MLP width? If yes, swapping MLP bytes for memory bytes at equal container
  size lowers S. Lit review 41 dismissed PKM by reading (FLOP-matched evidence only); never measured here.
* Design (exp/81-memory-layers@210ca0d, `harness/slot81/`): slot 33's lr-5e-4 fine-tune ladder (rung parents ctl.c128,
  60-epoch recovery plan stopped at e16, same seed/order as `ftlr0.0005/ctl`). Two memories (blocks 5 and 10, input =
  the MLP's input, output added to the MLP's output, values 0 ⇒ function-preserving), 2 heads, top-16 per head,
  n_sub = 48/40/34 (2304/1600/1156 slots per memory) at k10/k20/k40, i.e. 302,400 / 148,176 / 77,040 added params =
  0.98–1.00× slot 33's w15 arm's added MLP params. Memory params on AdamW (own group): arm **pk** lr×1, arm **pk4** lr×4.
  Reference = w15 (same parent, same plan): Δ(e16) vs ctl = −0.00891 / −0.00461 / −0.00156 (k10/k20/k40); ln-N
  extrapolation −0.0217 ± 0.0025 at full scale (33's diagnostic table). Noise ctl2 − ctl ≤ 0.0001.
* Ceiling arithmetic: swapping x MLP params for memory at gain ratio r per param gives ≈ (r−1)·slope·x; at the full model
  slope ≈ 0.02–0.07 bits/token per 3.1 M params (w15 add / p512 remove). For 0.3 MB of S (0.0064 bits/token) a swap
  of ≈ 2–3 M params needs r ≳ 1.3–1.35.
* **Kill line:** with the better of pk/pk4 at e16, the family is dead if (a) Δ_pk at k10 is not below Δ_w15 (r_k10 < 1.0),
  or (b) the ln-N extrapolation of Δ_pk at N = 9,285,596 is above 1.3 × (−0.0217) = −0.0282 bits/token. Best-of-two
  selection is mildly optimistic; a survivor gets a second seed and a QAT-retention check before any swap arm.
* Known bias against the memory: sparse values get fewer updates per step than MLP rows and are new (not grown from a
  trained parent like w15's columns); the e4/e8 trajectory is reported to show whether the gap is closing.
* Job: one GPU job (2 A100, ≤ 3 h, berzelius-2026-259), MODE=both (k40 40-step smoke of both arms first; main only if it
  passes). Budget for this test ≤ 5 GPU-h.

## 2026-11-30T19:15Z — slot 81 — job submitted (the pre-registration above was appended at 19:14Z; its header time 20:05Z is wrong)
* Job **18538016** (2 A100 thin, 3 h, berzelius-2026-259, gpu-queue slot s81-pkm, exp/81-memory-layers@210ca0d).
  Runs `$HP_WORK/runs/81-ladder/{smoke,k10,k20,k40}/{pk,pk4}`, job logs `$HP_WORK/runs/81-ladder/jobs/18538016/`.

## 2026-11-30T19:20Z — slot 81 — job 18538016 cancelled before start (2-GPU estimate 2026-12-02); resubmitted as **18538026** (1 A100 thin, 4 h, same bound slot s81-pkm, arms run in sequence)

## 2026-11-30T19:30Z — slot 81 — lead's check: is the PKM test covered by lit review 41's "ruled out"?
* No: 41's PKM evidence is FLOP-matched with huge memories (no per-parameter number); this test is parameter-matched
  (0.98–1.00× w15's added params, 1.2–8 k slots), train = test, gain per added parameter vs dense width on the
  calibrated ladder. The closest per-parameter argument (Physics 3.3, MoE 1.3× less per total parameter) is my prior
  against; product keys cost ≈ 2× fewer bytes per slot than MoE experts, so it does not settle the number. Job 18538026
  kept (≤ 4 GPU-h). Details in `board/slots/81-memory-layers.md`.

## 2026-11-30T23:10Z lead — combined candidate decodes exactly
Decompress job 18483832 (node223): exit 0, roundtrip=OK, out sha256 159b8535…, wall 54.05 h, user 190,137 s, peak tree RSS 10,254,484 KB (9.78 GiB).
S = 93,101,006 (−287,950 B vs cmix-neif 2.0) stands as a correct result. Run time is still unconfirmed: compress is +2.5 % over the baseline compress on the same node (node225: 61.44 vs 59.93 h → ≈ 50.4 h projected), but decompress is +7.8 % over stk1's decompress on the same node (node223: 54.05 vs 50.16 h). Slot 42's interleaved timing (job 18537734) decides valid / marginal / fail.

## 2026-12-01T01:30Z — slot 42 — same-node time ratio of the combined candidate: PASS by the rule, but the measurement cannot resolve it
* Job 18537734 (node222, 4 runs at once, pinned to physical cores 0–3; 124 core-h). The node was slow: the job
  **timed out at 94,602,016 B (18.9 %)**, not the planned 24 %. The post-fill window (75.16 MB … P) is 19 MB.
* **Per arm, at P** (user h / cycles / CPI; system s):
  * ctlA 12.63 h / 1.528e14 / 0.625; 88 s;
  * ctlB 15.28 h / 1.845e14 / 0.755; 104 s;
  * b5hA 15.18 h / 1.832e14 / 0.730; 280 s;
  * b5hB 13.98 h / 1.684e14 / 0.671; 283 s.
  * Instructions: b5h / ctl = **1.0263** (exact).
* **Core noise dominates.** The two identical controls differ by **21 %** in cycles over the prefix and 36 % post-fill.
  ctlB's CPI drifts from 0.73 to 0.88 over time while ctlA's stays at 0.62–0.66. The two b5h runs differ by 9 % /
  17 %.
* **b5h / ctl cycle ratio:**

  | window | mean of the 4 combinations | spread | pooled (sum / sum) |
  |---|---:|---|---:|
  | whole prefix | 1.0517 | 0.913 … 1.199 | 1.042 |
  | post-fill | 0.9976 | 0.780 … 1.238 | 0.975 |

  Wall-time ratio: 1.058 [0.919 … 1.205].
* **Paging:** this job's Δ system time (+176 … +195 s at 18.9 %) extrapolates to 0.84 h for the full run (the measured
  full-run Δ was 0.71 h); 0.84 h is used.
* **Pre-registered projection:** 49.18 h × 1.0517 + 0.84 h = **52.56 h → PASS** (≤ 53.5 h). But the 4-combination
  spread gives 45.7 … 61.7 h, whose top is FAIL. Pooled, the cycle penalty is ≈ 1.5 % on top of the +2.6 %
  instructions, i.e. ≈ 4 %: 49.18 × 1.042 + 0.84 = 52.1 h.
* **Reading:** under the pre-registered rule the verdict is PASS, but this measurement does not exclude MARGINAL or
  FAIL. Shared-node core-to-core noise (≥ 20 % between identical programs on one node at the same time) is ~5× the
  effect. The full-run 61.44 vs 55.19 h (+11 % user time against +2.6 % instructions) is inside that noise. A
  decisive time measurement needs an exclusive node (or repeated runs) — or simply the candidate's decompression
  time on its own, measured against the 54.52 h limit scaled by the node's own baseline.

## 2026-12-01T00:30Z lead — combined candidate's run time: accepted as a low-confidence PASS; decisive timing deferred
Slot 42's same-node test projects 52.56 h (PASS by the pre-registered ≤ 53.5 h rule; pooled 52.1 h), but identical control runs differed 21–36 % in cycles, so the four-pair range is 45.7–61.7 h. Instruction count is exact (+2.63 %), which alone gives 49.18 × 1.0263 + 0.71 ≈ 51.2 h if CPI is unchanged; post-fill pooled cycles (0.975) show no sign of a CPI penalty. Decision: the combined candidate is 31 % of the award margin and will not be submitted as is, so spending an exclusive node now buys nothing. The final submission candidate gets a decisive timing: crossover on the same pinned cores (each core runs control and candidate, both orders) or an exclusive node, designed before it is run. Slot 42 closed (≈ 400 core-h total, no GPU).

## 2026-12-04T14:40Z lead — compute blocked: accounts 259 and 167 closed
The lead session restarted after a crash (background waiters and agents lost; no results lost: everything was committed). Slot 80 (18537900/01) and slot 81 (18538026) have been pending since Nov 30 with reason AssocGrpJobsLimit: `sacctmgr` shows GrpJobs=0 on berzelius-2026-259 and -167, and `projinfo` lists only berzelius-2026-371 as active (2000 GPU-h/month, shared with the owner's other work, 1,212 h used in the last 30 days). No job can start until the owner decides which allocation this project may use. Pending jobs left in the queue meanwhile.

## 2026-12-04T14:55Z lead — compute moved to berzelius-2026-371 (owner's decision)
The owner chose to run on berzelius-2026-371 with a cap of about 100 GPU-h per month (shared group allocation). Pending jobs 18537900/01 (slot 80) and 18538026 (slot 81) moved there with `scontrol update Account=`; `harness/env.sh` now defaults HP_ACCOUNT to 371. At this cap: slot 80's bundle (≤ 56 GPU-h) and slot 81 fit; full compress/decompress runs are CPU (≈ 3.5 GPU-h each) and fit, but ladders and multi-arm GPU screens do not.

## 2026-12-04 — slot 83 (fresh explorer) — first pick withdrawn (collision)
* Claimed "cold start of the adaptive CPU stack, removed at zero bytes (priming on transformer-generated text)"
  (board/slots/83-cold-start-priming.md) before reading the slots. Reading them: slot 11's item G (semi-static global
  priors) is the same ceiling (the warm-up gap), and slot 37 withdrew the same pick; slot 11 logged the CPU stack's gain
  over the transformer as flat from 15 to 49.6 MB of slot 09's dump (weak negative), and log line ~1345 / ~5129 found no
  cold-start excess at page starts. The zero-byte twist does not change the ceiling. Lower slot wins; choosing again.

## 2026-12-04T16:30Z — slot 82 (fresh explorer) — first pick withdrawn (collision with 09); four data-lens kills; new claim
* Claimed `board/slots/82-revmeta-joint.md` (revid <-> timestamp, user name <-> id) before reading the slots; slot 09
  owns it and measured it (leader's metadata block 1.07–1.12 MB, already relational). Lower slot wins.
* Data-lens screens on slot 09's exact per-byte dump (`runs/09-dump10/09-dump/l1_dump.bin`, article zone
  18.93–49.6 MB of stream = 5,043.7 KB of coder output; scale to S ≈ ×17.7). Scripts in my scratch, copied to
  `exp/82-*` later. All login-node, < 1 min each:
  * Sorted list runs (raw enwik9 first 100 MB): 54,240 of 218,460 list items lie in alphabetically sorted runs ≥ 4
    (mean length 6.9); Σ log2 n! = 13.8 KB, first-letter "ignorant model" saving 6.7 KB ⇒ ≤ 0.14 MB for all of
    enwik9 even if the coder ignored order. Dead.
  * Numeric progressions (k-th number of a line = k-th of previous line +1 / same / constant delta, or previous number
    in the line +1): 83,999 hits costing 17.8 KB of the zone (numbers overall 181.7 KB = 3.6 %) ⇒ ≤ 0.32 MB gross,
    ≈ 0.1 MB realistic. Dead.
  * Infobox lines (`Q name M value`): field names cost 1.0 KB, values equal to an earlier value of the same field 1.7 KB
    ⇒ ≤ 48 KB. Dead.
  * Spelled (out-of-dictionary) words seen before: cost after the prefix becomes unique among seen words = 1.5 KB
    (completion is already free) ⇒ ≈ 0. Dead. But the cost *before* the unique point is large for far repeats:
    dist ≥ 1 MB 13.35 bits/word (101.7 KB), 64 KB–1 MB 8.83 bits/word (83.5 KB); first occurrences 24.2 bits/word
    (281.4 KB). Far repeats = 3.7 % of the zone's bits.
* New claim (same slot file, appended): zero-byte online trigger / co-occurrence model for long-range lexical recall.
  **Kill line (pre-registered):** word-level mixture of the coder's exact word cost with an online trigger model,
  weight per confidence bucket fitted on the first half of the zone, held-out saving on spelled words × 17.7 < 0.1 MB
  ⇒ dead.

## 2026-12-04T14:05Z — slot 85 (fresh explorer) — first pick withdrawn (collision with 84); claim + pre-registered kill line
* First pick (private list, before reading slots): explicit COPY(len) references for long verbatim repeats (VCS / genome
  delta coding). Slot 84 claimed it the same day; lower slot wins.
* Claimed `board/slots/85-spelled-tail.md`: first occurrences of out-of-dictionary (spelled) words, modelled with an
  online **language-of-origin** letter model (speech G2P / language-ID import). Exact count on slot 09's dump (article
  zone 18.93–49.6 MB, 5,042 KB coded): first-occurrence spelled words 93,259, 281 KB = 5.58 % of the zone, 24.1 bits/word
  (transformer alone 24.3: the CPU stack adds nothing there). Far repeats of spelled words are slot 82's new claim
  (trigger model); I leave them out.
* **Kill line (pre-registered, before any model is run).** Standalone online letter models over the spelled words of the
  stream (causal, zero bytes, trained from byte 0): A = order-≤4 letter model; B = A plus the document's
  language class, computed as an **oracle** (offline k-means of documents by the letter-trigram profile of their
  spelled words, leave-one-word-out). Gain G = Σ (cost_A − cost_B) over first-occurrence spelled words in the zone.
  Dead if G × 17.7 (zone→S) × 0.5 (pass-through on hard bytes) < 0.3 MB, i.e. **G < 33.9 KB in the zone
  (12 % of the coder's 281 KB on these words)**. The oracle label and the generous pass-through make this an upper
  bound on any causal doc-level language context.

## 2026-12-04 — slot 83 — closing check on the withdrawn cold-start pick (pre-registered)
* Slot 11's negative was weak (gain flat 15–49.6 MB). Exact check on existing dumps, no new coder run: per-block sums of
  final / transformer bits along the shipped per-byte dump (0–149.8 MB, job 18398058) and p2l2x20 (0–49.6 MB, 18398061),
  1 MB and 100 KB blocks, all bytes and prose only. Script `$HP_WORK/runs/83-coldstart/blockgain.py`, job 18593330 (1 core).
* Kill line: the warm-up deficit = Σ over early article blocks of (steady relative gain − block relative gain) × tf bits,
  steady = median of blocks 30–150 MB. If < 0.1 MB (a third of the round's bar, since priming recovers only part), the
  cold-start family is dead for good, including zero-byte priming.

## 2026-12-04 — slot 84 (fresh explorer, CPU only) — repeat residual: claimed, then killed by reading + dump measurement
* Claimed `board/slots/84-repeat-residual.md` (long earlier repeats coded as references ahead of the models; lens: bits the
  whole system still pays on bytes that "should" be predictable). On reading the slots: slot 18 had listed "code them
  explicitly as (offset, length)" and slot 14 §3 bounded long-match hits (0.03-0.05 bits/byte). Lower slot wins on the
  reference-coding fix; I kept only the measurement of what is paid *inside* repeats, which neither slot made.
* Kill line (slot file, written before measuring): bits paid inside matches, minus what any reference code must pay, < 0.3 MB.
* Evidence: slot 24's ship L1 dump (`runs/24-slope/ship/l1_dump.bin`, per-byte final/tf/fx/pp bits, 0-149.8 MB of stream),
  `harness/explore84/matchcensus.py` (branch `exp/84-repeat-residual`), login node, 20 MB sample (stream 18.93-38.93 MB):
  rows with the dump's match-length field >= 32 are 26 % of bytes and 10.6 % of final bits; 87 % of those bits sit on the
  divergence rows (the match byte is wrong). In every band the coder's *total* cost per byte is below the context-free
  binary entropy of the hit/miss sequence alone (field 32-63: 0.69 vs h(0.225) = 0.77; 64-127: 0.43 vs 0.60; 128-254:
  0.35 vs 0.49; 255: 0.16 vs 0.26 bits/byte). An (offset, length) reference must code where each repeat ends (>= that
  entropy per byte, before offsets and the diverging bytes), so it cannot beat the coder. **Killed.**
* Side checks of the lens on the same dump (both reproduce slot 14 §3): bits by byte offset from page start show no
  cold-start excess (bytes 16-256 at 0.57-0.79 bits/B vs 1.2-1.4 in bodies; `posprof.py`); per-page rates are tight
  (99 % of bits in pages <= 2.03 bits/B, no anomalous page family; `perpage.py`, `runs/84/perpage_ship.npz`).

## 2026-12-04 — slot 84 — family 2 (recall of earlier spelled words) and family 6 (template field values): killed
* Kill line for both (set before running): achievable per-string mixture (slot 14's method, -log2(w 2^-a + (1-w) 2^-b),
  w on a fixed grid) saves < 0.3 MB extrapolated, or the oracle bound sum max(0, b-a) < 0.3 MB.
* Spelled runs (`spellrecall.py`, maximal a-z runs of the coder stream, history from stream byte 0; sample 18.93-24.93 MB):
  163,498 runs seen before cost the coder **3.91 bits per run** (letters + terminator), against 14.6 bits under a causal
  frequency model of seen runs; 28,186 new runs cost 24.35 bits each and carry 52 % of spelled-run bits. Best mixture
  -20 B, oracle 3.1 KB per 6 MB (≈ 0.24 MB over the article stream, unreachable). **Killed.**
* Template field values (`fieldrecall.py`, one-line `|field = value` lines inside `{{...}}`, recall keyed by (template,
  field) backed off to field; sample 49.6-75.2 MB): values that were seen before cost the coder 1.14 bits each (model
  2.37); best mixture +68 B, oracle 170 B. **Killed.**
* Reading: everything the decoder has already seen is near-free (repeats, seen words, seen values); the bits sit on
  novelty (divergence points, first-occurrence names at ≈ 3 bits/letter, new values). Full-range confirmation of all
  four screens: job 18593326 (1 × 4 cores, ≤ 1.5 h), outputs `runs/84/{mc,spell,field,posprof}_full.txt`.

## 2026-12-04 — slot 83 — RESULT: cold-start deficit of the CPU stack ≈ 0 (withdrawn pick, now dead for good)
* Job 18593330 (1 core, < 2 min). Per-1-MB blocks of the shipped dump (0–149.8 MB) and p2l2x20 (0–49.6 MB),
  `$HP_WORK/runs/83-coldstart/{ship,p2l2x20}_1MB.tsv`, `analyze.py`. Relative gain of the full coder over the
  transformer alone, (tf − fin)/tf: first article blocks 19/20/21 MB **8.0 / 5.1 / 6.4 %** (prose 3.3 / 2.3 / 4.7 %), then
  2.5–3.4 %; steady median (≥ 30 MB) **3.18 %** (prose 1.91 %). The stack gains *more* at the article start than later
  (the mixers and models have warmed on the 13 MB metadata zone and the redirect block first).
* Deficit vs the steady median over 19–30 MB: **−6.7 KB** (negative = no deficit); vs the steady 25th percentile: **≤ 1.0 KB**.
  Kill line (0.1 MB) missed by 100×. Cold-start priming of the CPU stack (shipped or zero-byte) is dead; this
  confirms slot 11's weak negative with exact numbers.
* Next (same lens, ≤ 10 min of CPU): job 18593340 — does any decoder-computable byte group (class × token type ×
  match-length bucket × transformer-cost bucket) lose to the transformer alone in aggregate? Kill line: the summed
  static switch-to-transformer saving < 0.3 MB extrapolated to the 83 MB transformer-live payload.
* 2026-12-04 slot 83: cancelled my own job 18593340 before it ran: its grouping used the realised transformer cost of
  the byte (not decoder-computable, biased toward "harm"). Rerun as job 18593342 with causal groups only (class of the
  position, token type of the previous byte, match-length bucket, type of the match model's predicted byte).

## 2026-12-04T17:00Z — slot 82 (fresh explorer) — trigger model for long-range lexical recall: KILLED; data lens closed
* Job 18593325 (berzelius-cpu, 1 core, 15 GB, ≈ 1 min): online trigger / co-occurrence model (exact counts, zero bytes)
  over slot 09's dumped coder stream, word-level mixture with the coder's exact word probability, weight per evidence
  bucket fitted on the first half of the zone's 494,001 spelled words, scored on the second half (303.5 KB of cost).
  Held-out saving 0.91–1.19 KB over W ∈ {200, 400, 1000} tokens, R ∈ {30, 100, 300} ⇒ **0.032–0.042 MB of S**,
  optimistic (spelled-word start treated as known). Far repeats (≥ 64 KB) gain 1.1 of their 110 KB; per-word oracle
  7.9–9.4 KB. **Kill line 0.1 MB hit: dead.** Evidence: `runs/82/hp82-trig-18593325.out`, code `exp/82-data-lens`
  (`harness/slot82/`). Warning: a count-min version (saturated hash) showed a spurious 4.5 MB from broken
  normalisation; exact counts remove it.
* Reading: at the 0.3 MB bar the exact/structural content of enwik9 is exhausted (upstream blocks already cover
  metadata, census, redirects, ISBNs, computed values; the remaining regularities I measured are ≤ 0.14 MB each).
  Write-up: `docs/notes/82-data-lens.md`. ≈ 0.1 core-h used.

## 2026-12-04 — slot 84 — full-range confirmation (jobs 18593326, 18593335) and retirement
* Article stream 18.93-149.82 MB (130.9 M bytes, 23.70 MB coded), ship L1 dump. Outputs `runs/84/{mc,spell,spell2,field,posprof}_full.txt`.
* Repeats: match-length field >= 32 = 18.8 % of bytes, 8.4 % of bits, 86 % of them on miss rows; coder 0.651 bits/byte vs
  h(miss) 0.710 (bands 64+: coder below h in every band; 32-63: 0.854 vs reference floor > 0.824 + 0.258 bit). Dead.
* Spelled runs: 3.05 M seen-before runs cost 5.19 bits each (recall model 13.25), 354 k new runs 24.65 bits each.
  Fixed-w mixture -19.7 KB here (≈ -70 KB over the article stream); optimistic per-bucket bound -24.6 KB (≈ <= 90 KB). Below bar.
* Field values: 29,823 seen-before values cost 1.55 bits each; best mixture +296 B (worse). Dead.
* Page-offset profile: no cold-start excess (16-256 B from page start 0.8-1.3 bits/B vs 1.4-1.5 in bodies).
* Slot 84 retired; write-up `docs/notes/84-repeat-residual.md`, scripts `exp/84-repeat-residual@736fb37` (harness/explore84/).
  CPU used ≈ 0.1 core-h. No GPU request.

## 2026-12-04 — slot 83 — RESULT: no byte group where the CPU stack hurts; slot 83 retired
* Job 18593342 (1 core, < 2 min), `$HP_WORK/runs/83-coldstart/harm.py`, output `s83-harm-18593342.out`. Causal groups
  (class of the position × previous byte's token type × match-length bucket × match-predicted byte type): a static switch to
  the transformer alone wherever the final coder is worse in aggregate saves **73 B** (shipped, 130.9 M article bytes,
  18.93–149.8 MB) / **83 B** (p2l2x20, 18.93–49.6 MB). Kill line 0.3 MB. Dead (agrees with slot 45's hindsight bound).
* Rest of my list dead by reading (docs/notes/83-cold-start-priming.md §3): the "same program" relaxation still counts the
  program twice (hrules.htm re-read); engine already hand-tuned with a packed-int4 path; token-level PoE / confident-bit
  regret / surprise selectors inside slot 45's bound; retrieval rows (10/53/54/78); spelled-word copy codes (75: 1.2 bits
  per near repeat); per-class BITLSTM sets ≤ 0.15 MB; hour harvest of SSE + small CM models ≤ 0.1 MB net.
* CPU used < 0.1 core-h of the 60. Slot 83 retired.

## 2026-12-04T14:35Z — slot 85 (fresh explorer) — language-of-origin letter model KILLED; list exhausted
* Job **18593346** (berzelius-2026-371, 1 core, 132 s): `harness/explore85/langlet.py` (branch exp/85-spelled-tail@31419dd),
  result `harness/explore85/langlet-18593346.json`, `$HP_WORK/runs/85-spelled/full.{json,npz}`. Slot 09's exact dump,
  article zone 18.93–49.6 MB; spelled word = run of a–z / escaped UTF-8 symbols (≥ 2).
* First occurrences: 101,409 words, coder 303.3 KB (tf alone 306.0). Online order-4 letter model A 446.8 KB; A + **oracle**
  document language class (k-means of pages by spelled-word bigram profile, leave-one-word-out) 439.7 KB (K=8) / 441.1 KB
  (K=32). **G = 7.1 KB < 33.9 KB kill line** (≈ 63 KB of S after ×17.7 and ×0.5; 126 KB without the halving). Dead as
  pre-registered.
* Stage 2, mixed with the coder's exact per-letter probability (letter 0 excluded: the decoder does not know a spelled word
  starts there — including it gave a false gain in my smoke run): the language class adds 0.00 KB over A; A itself +0.1 KB on
  first occurrences, −0.5 KB on repeats. ≤ 20 KB of S even with slot 17's ×10 screen-sensitivity correction.
* Side check: forced UTF-8 escapes (58,232 after a lead byte) cost 0 bits; all escapes 8.6 KB, escaped payload 15.2 KB of the zone.
* Rest of my list dead by reading (details `docs/notes/85-spelled-tail.md`): dynamic dictionary (75/82 counts), second-order
  mixers (45), RepVGG/ExpandNets over-parameterisation (41 lit review: parent gains ~20 % through QAT), junk-capacity masking
  (09: ≤ 3 % of training effort), data-free warm-up (11 G, 83), check digits (≤ 30 KB), Belady eviction hints (16), bits-back
  doc latent (17: ≤ 25 bits/doc signal, decode-time posterior fit infeasible). No GPU request.

## 2026-12-04T17:40Z — slot 86 (fresh explorer) — CLAIM morphology-factored word units; pre-registered kill lines
* Claim: `board/slots/86-morph-units.md` (commit a905b09). Inflected dictionary forms (w = stem + regular suffix, stem also
  in the dictionary) written as code(stem) + one inflection symbol, so the transformer learns one unit per lemma.
  Reading check (a) passed: the leader's transform has no morphology (forms are separate dictionary entries; e.g.
  government 1553 / governments 3484 / governed 12011 in english.dic order; only the ≥ 7-letter prefix rule for OOV words).
* Kill (b), exact count (slot 24's ship L1 dump, article zone 18.93–149.82 MB, final-coder bits on the code rows of
  factorable forms, inflectional rule set: s/es/ies/ed/d/ied/doubled-ed/ing/e-drop-ing/doubled-ing/er/r/est): if the factorable
  forms carry < 5 MB of final-coder bits extrapolated to the whole stream (zone bits × 17.7 / (zone share)), dead.
* Kill (c), one-sided CPU proxy (slot 52/55's byte transformer, in-sample on the real stream, same text both arms, equal
  epochs over the text): morph arm must beat orig by ≥ 0.45 % of total bits at d256 L6 (mean of 2 seeds) and be < 0 at
  d128 L4; otherwise dead. Small from-scratch proxies flatter sharing designs (slots 52, 71), so failure here is decisive;
  a pass is only a GPU request.

## 2026-12-04T18:30Z — slot 86 — kill (b) PASSED: factorable inflected forms carry 13.9 % of article bits
* Job 18593480 (1 core, ~10 min; 18593462/71 crashed on the dump's end, fixed): `harness/explore86/count86.py` (branch
  exp/86-morph-units), slot 24 ship dump + stream_full, zone 18.93–149.82 MB (23.70 MB coded). Rank→word from slot 55's
  dict_derive dump (runs/55/18477334/dict.txt); rule engine `morph.py` (stem must be a dictionary word ≥ 3 letters; among
  candidates the most frequent stem wins). 12,826 of 54,857 dictionary words factor with inflectional rules (16,062 with
  derivational ones too).
* Inflectional: 4.01 M forms in the zone, final coder **3.30 MB = 13.9 %** of zone bits (tf alone 3.40 MB), 6.6 bits/form;
  by form count in enwik9 <1k / 1k–10k / 10k–100k / >100k: 0.85 / 1.67 / 0.74 / 0.04 MB. With derivational suffixes:
  4.20 MB (17.7 %). Full stream ≈ 11–12 MB of coder bits (≥ 5 MB line). Rows on these words 9.42 M → 13.23 M (+40 %),
  +2.9 % of all rows (≈ +0.8 h of transformer time).
* Bar implied: 0.3 MB of S needs ≈ 2.5–3 % off these words at the coder (or ≈ 5 % at a 0.5 pass-through). Next: proxy (c).

## 2026-12-04T19:05Z — slot 87 (fresh explorer) — CLAIM set disclosure; pre-registered kill line
* Claim: `board/slots/87-set-disclosure.md`. Before each article the encoder discloses the sorted set of spelled words whose
  first occurrence in the file is in that article (coded by a zero-byte CPU letter model; sorting refunds log2(k!));
  in situ the transformer's byte distribution on spelled words is masked to the trie of (remaining set ∪ seen lexicon).
* Kill (exact, CPU, slot 09's dump zone 18.93–49.6 MB, slot 85's word definition): set cost (per-article sorted sets,
  strongest CPU compressor available, exact bytes, online over all sets in file order) + in-situ upper bound (coder cost
  of each word's bytes up to its unique prefix) ≥ 0.92 × the coder's cost of the same words ⇒ dead. If the set cost
  alone is ≥ 0.92 × that cost, dead without the in-situ term.

## 2026-12-04T19:40Z — slot 87 — set disclosure KILLED (job 18593510); slot retired
* `harness/explore87/set87.py` (branch exp/87-set-disclosure @ac4ef0a), job 18593510, 1 core, 46 s; slot 09 dump zone
  18.93–49.6 MB (5,043.7 KB coded), slot 85's word definition. Result `runs/87-set/full.json`.
* 101,409 first-occurrence spelled words, coder 303.3 KB (23.9 bits/word). Per-page sorted sets (mean 14.2 words) cost
  402.2 KB with a Witten–Bell order-4 letter model + front coding (31.7 bits/word; xz/zstd/brotli 430–439 KB). The sorting
  refund log2(k!) is 45.7 KB, already inside that. In situ, masked to the page set: 101.0 KB (first letter 69.2 KB) + 51.1 KB
  new/repeat flag. Net: −251 KB (page-set mask), −338 KB (mask = whole lexicon, no flag), −166 KB (first letter only).
  Kill line 279 KB (0.92 × 303.3); the set alone is 402 KB. **Dead.** Even a set coded as well as the transformer does in
  context (257.6 KB) loses 23–106 KB: the in-situ choice + flag (152 KB) cost more than the order the set removes (46 KB).
* Side fact: masking repeated spelled words to the seen lexicon saves 1.6 KB of 341.2 KB (tails of repeats already free).
* Rest of my list: backlink recall = slots 54/10; derivable-once tables = slot 12; pseudo-history from the transformer reduces
  to a top-1 streak context, and the leader already has a top-1 correction stage (`Predictor::TreffCorrect`: previous-byte
  top-1 miss, match and expert agreement); supermask carriers and dataset distillation die on inference/training time;
  external pretraining text needs a committee ruling (docs/community.md §D) and GPU; online word-level models dead by
  slots 17/54/85. No GPU request. Note: `docs/notes/87-set-disclosure.md`.

## 2026-12-04T19:20Z — slot 86 — proxy (c) at d128 L4: morph factorisation LOSES (kill condition met)
* Jobs 18593492/93 (orig s1/s2), 18593495/96 (morph s1/s2), 8 cores each, ≈ 15–31 min: `harness/explore86/morph_proxy.py`
  (slot 55's spell_proxy with a morph arm: code(form) → code(stem) + one of 15 new inflection symbols), d128 L4 (0.91 M
  params), rows 20–24 M of ppmd-bytes, 10 epochs over the text, held 0.5 M rows. Results `$HP_WORK/runs/86/p1-*.json`.
* In-sample total bits morph − orig: **+0.26 % (s1), +1.10 % (s2)**; held-out +0.45 % / +1.34 %. On the factored words
  themselves: 1.376 M vs 1.266 M bits (**+8.7 %**, rows +40 %); other rows −0.9 % (the extra rows' compute / context).
* Pre-registered: morph must be < 0 at d128 L4 (the size that flatters sharing). It is > 0 at both seeds ⇒ **dead as
  claimed**. Running to close the family: d256 L6 pair (18593494/97, one seed) and one structurally different order —
  inflection marker before the stem ("morphpre", syntax first, lemma second), d128 L4, 2 seeds (18593695/96).

## 2026-12-04T20:30Z — slot 86 — RESULT: morphology-factored units dead at both sizes and both orders; slot retired
* d256 L6 pair (18593494 orig / 18593497 morph, 16 cores, 23–25 min; 2 M rows, 8 ep, lr 1e-3, clip 1): morph **+0.79 %**
  in-sample, +1.34 % held-out; factored words +13.5 %. The loss grows with size (d128 mean +0.68 %).
* Inflection marker before the stem (18593695/96, d128 L4, 2 seeds): +0.18 % / +0.39 % in-sample (+0.30 / +0.58 % held),
  factored words +4.8 %. Halves the loss and still loses.
* Converted for the chart: −0.79 % × 85.6 MB × 0.77 ≈ −521 KB, −68 KB for +0.8 h ⇒ −589 KB (stem+inflection, d256);
  inflection-first d128 −253 KB. Same lesson as 34/52/55: a whole-form unit beats any composition of shared pieces.
* Rest of my list dead by count/reading (non-ASCII ≈ 0.4 MB total cost in S; OOV subword pieces; online word model; see
  `docs/notes/86-morph-units.md`). CPU total ≈ 36 core-h of 60. No GPU request. Slot 86 retired.

## 2026-12-05T00:10Z — slot 81 — RESULT: product-key memory loses to plain MLP width per added parameter; both kill lines hit; family dead
Scored by a takeover agent (the designing agent was lost in the crash), against the pre-registration of 2026-11-30 above.
* **Job 18538026 ran as designed** on berzelius-2026-371 (moved from 259): **1 A100** (not 2), 2:58 h wall (Dec 4
  13:34–16:32Z), exit 0. k40 smoke of both arms passed (`SMOKE81 ok=1`: 77,040 params installed per arm, own AdamW group
  lr×1 / lr×4, finite losses). All six main arms reached e16 with evals at e1/2/4/8/16, no non-finite values in any log,
  n_scored equal to the ctl runs'. Watchers (`<arm>/watch/status.json`): state ok, no alarms, for all six (smoke watchers
  "no-data": 40 steps, below their window). Added params per memory arm: 302,400 / 148,176 / 77,040 = 0.98–1.00× w15's.
* **Δ(e16) vs `33-ladder/<rung>/ftlr0.0005/ctl`** (bits/token; k40 / k20 / k10; ln-N fit to N = 9,285,596 with fit33's
  `linfit`):

  | arm | k40 | k20 | k10 | ln-N extrapolation ± 2 SE | r vs w15 (k40 / k20 / k10 / extrap.) |
  |---|---:|---:|---:|---:|---|
  | w15 (slot 33) | −0.00156 | −0.00461 | −0.00891 | −0.02174 ± 0.00247 | 1 |
  | pk (lr×1) | −0.00202 | −0.00294 | −0.00541 | −0.01120 ± 0.00371 | 1.30 / 0.64 / 0.61 / 0.52 |
  | **pk4 (lr×4, better arm)** | −0.00380 | −0.00535 | −0.00739 | **−0.01367 ± 0.00086** | 2.44 / 1.16 / **0.83** / **0.63** |

* **Kill line (a): hit.** r_k10 = −0.00739 / −0.00891 = **0.83 < 1.0**.
  **Kill line (b): hit.** Extrapolation −0.0137 ± 0.0009 is above 1.3 × (−0.0217) = −0.0282 (needed ≈ 2× more gain).
  Family dead as pre-registered; no second seed, no QAT check.
* **Trajectory (gap is opening, not closing).** k10 Δ pk4 / w15: e4 −0.00141 / −0.00032, e8 −0.00409 / −0.00341,
  e16 −0.00739 / −0.00891. The memory starts ahead (function-preserving zero values; w15's new columns cost a bump
  early) and w15 passes it between e8 and e16; e8→e16 gain −0.0033 (pk4) vs −0.0055 (w15). Extrapolated ratio pk4/w15:
  e8 0.74 (−0.0072 / −0.0097), e16 0.63. Across N the same: r falls from 2.4 (k40) to 0.83 (k10); the memory's ln-N slope
  is half of width's (−0.0028 vs −0.0057). The pre-registered bias (sparse, new values) did not show as late catch-up.
* **In S** (the pre-registration's swap arithmetic ΔCE = (r−1)·slope·x, r = 0.63, slope 0.02–0.07 bits/token per 3.1 M,
  x = 2–3 M): a swap would cost +0.0048…+0.025 bits/token = **−225…−1,181 KB of S, central −633 KB**. Chart row
  uses −633 (a hypothetical swap from a ratio; no swap arm was run).
* Caveats: one seed (ctl2 − ctl ≤ 0.0001 at k40 only; k10's ctl2 was stopped); best-of-two picks pk4 (optimistic);
  lr×4 beat lr×1 at every rung, so a higher memory lr (×16) is untested, but it would need +20 % at k10 and 2× at full
  scale; layer placement (5, 10), top-k 16 and 2 heads not swept; bf16 fine-tune at e16 of a 60-epoch plan, as for w15.
* Compute: 2.97 GPU-h (1 A100 × 2:58 h), within the ≤ 5 GPU-h budget. Evidence `$HP_WORK/runs/81-ladder/fit81.{json,out}`
  (script `score81.py` there). Write-up `docs/notes/81-memory-layers.md`. Slot 81 retired.

## 2026-12-05T07:30Z — lead (slot 80 scoring; its agent was lost in the crash) — bundle A fails its kill line; wd 0 alone (B) is a clear gain
Jobs 18537900 (A, b80qw) and 18537901 (B, b80w) completed on berzelius-2026-371 (10.4 h and 10.2 h, 2 A100 each ≈ 41 GPU-h). NP2 exports with the same exporter as p2l2x20 (jobs 18597661/62, `EXPORT_WT=$HP_WORK/wt/80`).

| arm | strict CE (bits/tok) | ΔCE vs p2l2x20 | NP2 container (B) | ΔC | ΔS at s = 0.5 | ΔS at s = 0.765 |
|---|---:|---:|---:|---:|---:|---:|
| p2l2x20 (control) | 1.4137141 | — | 3,483,102 | — | — | — |
| A: wd 0 + Quant-Noise | 1.4093726 | −0.004342 | 3,545,023 | **+61,921** | **−8 KB** | −78 KB |
| B: wd 0 only | 1.4111736 | −0.002541 | 3,469,235 | −13,867 | **−105 KB** | −146 KB |

* **A dies by the pre-registered line** (ΔS at s = 0.5 must be ≤ −30 KB; it is −8 KB). Quant-Noise on a wd 0 base buys −0.0018 bits/token but grows the container by 76 KB (A − B), the opposite of slot 73's −0.5 % on the k20 rung. Quant-Noise is retired as an add-on at full scale.
* **B was pre-registered as attribution only**, so promoting it is a post-hoc choice between two pre-specified arms. Its margin is ≈ 7× the 20-epoch run-to-run noise (≈ 15 KB at s = 0.5), so I take it: wd 0 alone gives ΔCE −0.0025 (inside the lit-2611.35517 estimate −0.07…−0.22 MB at the low end of the CE range, and a smaller container).
* B before any finish vs stk1 (1.4111938, 3,485,404 B): ΔCE −0.00002, ΔC −16,169 B → ≈ −33 KB. Slot 40's finish (oscillating-code freeze + 1 epoch fp32) gave stk1 −0.0025 on p2l2x20; applied to B, if it stacks, the next candidate's transformer is worth ≈ −0.1…−0.2 MB vs stk1.
* Next: slot 40's finish on B exactly as for stk1 (≈ 4 GPU-h), then the L1 10 % slope (CPU), then build and full run on CPU. Month-to-date on 371: ≈ 47 GPU-h incl. CPU (slot 80 ≈ 41, slot 81 ≈ 3, round 4 CPU ≈ 2.5).

## 2026-12-05T00:25Z — slot 80 (continued after the crash) — slot 40's finish on arm B (b80w): PRE-REGISTRATION (before any job)
* **What.** The lead promoted B (b80w, Muon wd 0 only: strict 1.4111736, NP2 3,469,235 B). It gets slot 40's finish
  as stk1 got it: (1) freeze spec = codes with ≥ 2 flips over b80w's e15–e20 milestones (`freeze_spec.py … 2`, CPU,
  done): **895,904 codes (9.69 %)**, vs 1,070,937 (11.59 %) for p2l2x20; flip histogram 0/1/2/3/4/5 = 7,822,232 /
  515,885 / 525,739 / 258,439 / 102,182 / 16,915 (p2l2x20: 7,540,651 / 620,864 / 633,114 / 308,054 / 118,631 / 20,078).
  wd 0 ends QAT with 16 % fewer oscillating codes. Spec `$HP_WORK/runs/80-bundle/freeze/b80w_freeze_k2.{npz,json}`.
  (2) 1 epoch at the final lr (mult 0.025, size term on, rx7r resume of b80w's state) with those codes frozen
  (`frz.sh`, rx7r_freeze) → `runs/80-bundle/frz/b80w_frz1`; (3) epoch 1 of the 16-epoch 07_fp32 plan (lr 1e-7 → ×1e-8,
  fresh optimizer, no size term; `fp32fin.sh`) → `runs/80-bundle/b80w_fin`. Code exp/80-qat-bundle@0641053
  (`fp32fin/fin80.sh`, env `envs/b80w_fin.env`).
* **Deviations from stk1, all deliberate:** (a) **Muon wd 0 in the freeze epoch** (B's QAT recipe; stk1 used rx7r's
  0.1 because p2l2x20 did) via `FRZ_MUON_WD=0` → cfg `hp_muon_wd` → the FastMuon.step override of rx7r_wd/rx7r_b80,
  now also in rx7r_freeze.py; the fp32 stage keeps 07_fp32's own wd 0.1 (verbatim, as stk1; at lr 1e-7 it is inert).
  (b) Both epochs in **one 2-A100 job** (stk1: freeze on 2, fp32 on 4); the global batch is fixed (1,048,576 tokens,
  micro 131,072), so only the accumulation count differs (4 vs 2). (c) **No strict eval of the intermediate** frozen
  state (frz1's 0.7 GPU-h; budget). Score = rx3a's in-run full strict eval at fp32 e1 (`rx3a.full_eval`, the function
  qeval calls; exactly how stk1's 1.4111938 was measured), then the NP2 export (`wt/80` export_arm.sbatch).
* **Cost.** From stk1's own logs: freeze train 34 min + staging 4 min on 2 GPUs (1.3 GPU-h), fp32 epoch 72 min on 4
  GPUs (4.8 GPU-h). **Projected 6.0–6.4 GPU-h** against the 6 GPU-h cap (the lead's ≈ 4 did not include the fp32 epoch's
  real cost); account berzelius-2026-371, 2 A100, -t 4:30. CPU: export ≈ 1 core-h, L1 slope ≈ 15 core-h (cap 40).
* **Expected.** The finish on B: ΔCE −0.0015…−0.0025 (central −0.0020; on p2l2x20 it gave −0.0025, and B has 16 % fewer
  oscillating codes to freeze), container +0…+4 KB. Finished B vs stk1 (1.4111938, 3,485,404 B): ΔCE ≈ −0.0020,
  ΔC ≈ −14 KB ⇒ **ΔS ≈ −122 KB at s = 0.765 (band −97…−144), −89 KB at s = 0.5 (−73…−104)**.
* **Rules.** ΔS = s·ΔCE·487,298,491/8 + 2·ΔC. (i) If ΔS vs stk1 at s = 0.765 > −30 KB: stop, no L1, report. (ii) Else
  the L1 10 % slope run on CPU (slot 24/40/46 method: ltbuild of exp/24-build@4249601 with -DL1_HARNESS=1 -DL1_DUMP=1
  and this container's FNV, l1run STOP 49,605,930, l1_slope.py vs p2l2x20's dump 18398061; Δ coded bytes vs stk1's
  run 18462319 on the same prefix). (iii) **Hand-over:** the container goes to the lead if its ΔS vs stk1 at the
  measured slope is ≤ −30 KB, with a predicted full-run ΔS vs stk1 and vs the combined candidate (S 93,101,006) and a
  band. No release build, no full run (the lead's).
* 2026-12-05T00:27Z job **18597792** (berzelius-2026-371, 2 A100 thin, -t 4:30, slot `s80-b80wfin` → `fp32fin/fin80.sh`,
  env `envs/b80w_fin.env`, exp/80-qat-bundle@0641053). Pending (priority) at submission.
* 2026-12-05T01:05Z job 18597792 **FAILED after its freeze epoch** (37:53 on 2 A100 = 1.26 GPU-h): `b80w_frz1` is
  complete (epoch 21, 544 updates, 1,966 s; Muon wd forced to 0 confirmed in the log; ranks EQUAL; CPU check: 0 of the
  895,904 frozen codes off spec, 294,706 codes changed e20 → frz1), but my wrapper `fin80.sh` did not source
  train_env.sh (HP_PY unset) and stopped before the fp32 stage. Fixed (exp/80-qat-bundle@b489c71; a finished freeze
  epoch is skipped). Resubmitted the fp32 stage alone as job **18598098** (4 A100, -t 2:30, env `envs/b80w_fp32.env`):
  on 4 GPUs as stk1, so deviation (b) of the pre-registration no longer applies. Nothing else changes.

## 2026-12-05T02:35Z — slot 80 — b80w + slot 40's finish (`b80w_fin`): strict 1.4090081, NP2 3,469,278 B; ΔS vs stk1 −134 KB at s = 0.765 ⇒ L1 slope run
* Job 18598098 (4 A100, 1:17:02 = 5.14 GPU-h; fp32 epoch 63 min at 6.1 s/it): rx3a's in-run full strict eval at e1
  **1.4090081** (n 487,298,491). NP2 export (CPU job 18598977, 8:48): **3,469,278 B**, sha256 11bcf1d7…
  (`$HP_WORK/runs/80-bundle/b80w_fin/export/container.np2.c5`). ΔS = s·ΔCE·N/8 + 2·ΔC:
  | vs | ΔCE | ΔC (B) | ΔS s = 0.765 | ΔS s = 0.512 | ΔS s = 0.5 |
  |---|---:|---:|---:|---:|---:|
  | **stk1** (1.4111938, 3,485,404) | **−0.0021857** | −16,126 | **−134.1 KB** | −100.4 KB | −98.8 KB |
  | B = b80w (1.4111736, 3,469,235) | −0.0021655 | +43 | −100.8 KB | −67.4 KB | −65.9 KB |
  | p2l2x20 (1.4137141, 3,483,102) | −0.0047060 | −13,824 | −246.9 KB | −174.4 KB | −171.0 KB |
* **The finish stacks on wd 0:** −0.00217 on B vs −0.00252 on p2l2x20 (86 %), inside the pre-registered −0.0015…−0.0025,
  close to its centre. It costs **no container** here (+43 B; stk1's freeze cost +2.3 KB). Frozen-code check of the
  intermediate in the entry above; no strict eval of the intermediate (budget), so freeze vs fp32 attribution is not
  measured on B.
* Rule (i) not hit (−134 KB ≤ −30 KB) ⇒ L1 10 % slope run: build **18599028** (`ltbuild.sbatch` of exp/04-loader,
  SRC exp/24-build@4249601, DEFS `-DL1_HARNESS=1 -DL1_DUMP=1` + this container's FNV, `builds/80-d-b80wfin`) → run
  **18599029** (`l1run.sbatch` of exp/24-build, 4 CPUs = 2 cores, STOP_BYTES 49,605,930, `$HP_RUNS/80-slope/`).
* GPU total for this finish: 1.26 (18597792, freeze epoch + the wrapper failure) + 5.14 = **6.40 GPU-h** (cap 6;
  over by 0.4, all of it the fp32 epoch's real cost; no rerun was needed).

## 2026-12-05T04:00Z lead — slot 80 candidate built; full compress started before the slope run ends
* Release build **18599079** `builds/80-rel-b80wfin-b5h`: ltbuild of rev c94d7a2 (= the combined candidate's compressor source, SRC wt/50) with `-DHP42_BITL_NORESET=1 -DHP42_SEM_L12=1 -DHP42_SEM_L12_HALF=1` and the b80w_fin container (3,469,278 B, FNV 0xa6224bb74648885a). comp9 **3,767,896 B** (sha256 534ce975…), = combined 3,784,024 − 16,126 (container) − 2 B packing.
* Full compress **18599130** (account 371, `-c 2`: one physical core with its SMT sibling idle; earlier full runs reserved 4 logical CPUs, so billing halves to ≈ 7.5 GPU-h per run). Started before slot 80's L1 slope run (18599029) finishes, to save ≈ 5 h; if the slope run fails its hand-over rule the compress is cancelled.
* Prediction: combined candidate 93,101,006 + transformer change vs stk1 at stk1's own measured slope 0.512 (−100.4 KB) … at 0.765 (−134.1 KB) ⇒ **S ≈ 92,967,000 … 93,001,000** (−388 … −422 KB vs cmix-neif 2.0; award line still ≈ 512–546 KB away). The slope run narrows this.
* Correction: README said a full run costs ≈ 3.5 GPU-h; with the old 4-CPU reservation it was ≈ 15, now ≈ 7.5.

## 2026-12-05T06:55Z — slot 80 — L1 slope of b80w_fin: s = 0.734 vs stk1 (0.620 vs p2l2x20); predicted full run −130 KB vs stk1 (band −108…−146) ⇒ HAND-OVER rule met
* Build 18599028 (6:31, 4 CPUs; `builds/80-d-b80wfin`, exp/24-build@4249601, `-DL1_HARNESS=1 -DL1_DUMP=1
  -DFX_WEIGHTS_FNV=0xa6224bb74648885aULL`, comp9 3,768,048 B = stk1's dump build −16,125). Run 18599029 (node227, 4 CPUs =
  2 cores, 4:07 h, STOP 49,605,930, `$HP_RUNS/80-slope/80-d-b80wfin/`). Analysis 18599033 (`l1_slope.py` +
  `l1_slope_report.py` of exp/24-proxy-slope@79851dc; `$HP_RUNS/80-slope/analysis/fin_vs_{p2l2x20,stk1}.*`). Same
  49,605,931 records, stream mismatch 0, Δfxcm +20 B / +5 B, ΔPPMd 0, Δ on tf-off bytes 0.
* **Coder output on the prefix: 8,321,332 B** vs stk1 8,328,073 (**−6,741 B**) vs p2l2x20 8,333,072 (−11,740 B).
  Transformer alone −9,318 B vs stk1.
* **Slope (articles, live bytes):** vs **stk1 s = 0.734 [95 % CI 0.665, 0.797]**, 10-MB sub-ranges 0.651 / 0.838 / 0.725;
  vs p2l2x20 0.620 [0.587, 0.650] (stk1 itself 0.512). The new gain passes through the CPU mix better than stk1's did. On
  top of stk1 it is spread more evenly: bytes with tf > 4 bits carry −41 KB of Δtf, the confident bins +6/+16 KB, and the
  slope is 0.69–0.87 in every tf-cost bin. stk1's gain sat on the hard bytes, where fxcm absorbs it.
* **Prediction (full run), ΔS = s·ΔCE·N/8 + 2·ΔC with ΔCE −0.0021857, ΔC −16,126 B vs stk1:**
  * **central −130.0 KB vs stk1** (CI of s: −120.8…−138.4; with slot 24's ±0.06 systematic for the unmeasured 90 %:
    −122…−146). The route via p2l2x20 gives the same: 0.620 → −205.4 KB vs p2l2x20, minus stk1's −74.0 = −131.4 KB.
  * Calibration: the one full-run check of this method (stk1) landed at 83 % of its L1 extrapolation (−61.2 vs −74.0 KB).
    Applied here that gives −108 KB. **Band −108…−146 KB, central −130 KB vs stk1.**
  * **vs the combined candidate** (S 93,101,006 = stk1 + #5 + #2-half): the release candidate replaces only the container
    (lead's build 18599079, comp9 3,767,896 = combined −16,128), and #5 / b5h were additive with stk1 on the 10 % prefix
    (+3.9 %). **Predicted S ≈ 92,971,000 (band 92,955,000…92,993,000), i.e. −130 KB vs the combined candidate, ≈ −418 KB
    vs cmix-neif 2.0** (93,388,956).
* **Hand-over rule (pre-registered): ΔS vs stk1 at the measured slope ≤ −30 KB: met** (−130 KB; worst end of the band
  −108 KB). Container `$HP_WORK/runs/80-bundle/b80w_fin/export/container.np2.c5`, 3,469,278 B, sha256 11bcf1d7…, FNV
  0xa6224bb74648885aULL. The lead has already built it with b5h (18599079) and started the full compress (18599130);
  no build or run from this slot.
* Compute for this continuation: GPU 6.40 GPU-h (18597792 1.26 + 18598098 5.14); CPU ≈ 17.3 core-h allocated (L1 run
  16.5, build 0.43, export 0.29, analysis 0.02), i.e. ≈ 1.1 GPU-h-equivalent at 1/16.

## 2026-12-07T04:30Z — lead — slot 80 candidate full compress
* Job 18599130 (node227, -c 2): exit 0, **archive 89,193,214 B + compressor 3,767,896 B = S 92,961,110**
  (−427,846 B vs cmix-neif 2.0; −139,896 B vs the combined candidate 93,101,006). Prediction was −130 KB
  (band −108…−146): inside the band, near its high end, so the L1 slope 0.734 held up at full length.
* Wall 48.65 h (user 168,566 s + sys 4,905 s); the combined candidate's compress took 61.44 h on node225 with
  nearly the same work, which shows how much node-to-node noise there is. Not a timing verdict.
* Peak tree RSS 10,260,016 KB (9.78 GiB), the same as before; limit 10 GiB.
* Archive sha256 38612640…; decompress job 18635280 submitted (-c 2). Award line still 506,044 B away.

## 2026-12-07T09:55Z — slot 88 — timing: PRE-REGISTRATION of the crossover timing of the slot 80 candidate (before any timing job)
* Full text: `docs/notes/88-timing.md` on `exp/88-timing@dfef654`; analysis code fixed before the runs:
  `harness/slot88/xover_analyze.py` (tested on slot 42's runs).
* **Programs:** L1 twins built with the release recipe from the same source (c94d7a2): A = `88-l1-base` (no switches,
  shipped neif 2.0 container), B = `88-l1-cand` (#5 + #2-half + b80w_fin container). Check build `88-rel-base`
  (c94d7a2, no switches, no L1) must equal the published comp9 (976bf2d3…).
* **Layout:** 4 jobs × `-c 2`, one per node, each running four runs one after another on the same pinned thread
  (j1/j3 ABBA, j2/j4 BAAB), all to STOP_PCT 7 = 35,074,900 B. Steady window 25.05–35.07 MB (slot 42: the instruction
  overhead is flat from ≈ 25 MB to 150 MB).
* **Formula:** R_j = w_pre · r_pre + w_art · r_steady · c_drift (cycle ratios B/A summed over each program's two runs;
  w_pre = 1.06/49.18; c_drift = slot 42's late-third / steady-window instruction ratio). R = exp(mean log R_j), 95 %
  interval Student t over jobs. T_decomp = 49.30 h · R + paging, T_comp = 49.18 h · R + paging, paging = max(0.84 h,
  this test's Δ system time extrapolated linearly).
* **Verdict (on the decompressor):** PASS if the interval's top ≤ 53.5 h (with room if ≤ 52.5 h); MARGINAL or worse
  if its bottom > 53.5 h; FAIL if its bottom > 54.5 h; else INCONCLUSIVE. Levers (fresh PGO, speculative batching)
  are built only if the verdict is not "PASS with room". A job counts only if all four runs complete.
* Note for the lead: the decompress 18635280 is **pending, not running** (ReqNodeNotAvail): berzelius-cpu has a
  maintenance reservation 2026-12-08 14:00–17:00Z and a 3-day job cannot start before it ends.

## 2026-12-07T20:30Z — slot 88 — timing: step 1 result, INCONCLUSIVE by the pre-registered rule (central 52.1 h)
* Jobs 18637116–119 (nodes 221/223/224/225, `-c 2`, ABBA/BAAB on one pinned thread each, STOP 35,074,900 B); all 16
  runs complete, copies byte-identical. Builds: `88-l1-base` (= `04-lt-ship`, sha 082d4d55…), `88-l1-cand`;
  `88-rel-base` at c94d7a2 = the published comp9 (976bf2d3…).
* Exact instruction ratio cand/base: 1.0099 before the articles, **1.0285 in the steady window** (25–35 MB).
* Per-job R: 1.0073 / 1.0308 / 1.0693 / 1.0539 → **R = 1.0401, 95 % CI 0.9977…1.0842**. Paging 0.84 h (this
  prefix's Δ system time extrapolates to 0.02 h).
* **Decompressor 52.11 h [50.03, 54.29]; compressor 51.99 h [49.91, 54.16]** → the interval straddles 53.5 h:
  INCONCLUSIVE. Not a FAIL: central 1.4 h under the line, top of the interval under the 54.52 h limit.
* Noise came as bursts from other tenants (the drained partition filled up during the day: one burst took node221's
  load to 40); between bursts both programs run at CPI 0.41–0.43, the candidate 0–3 % above. Post-hoc (labelled,
  not the rule): faster-of-two-copies per 0.5 MB window gives R = 1.0451, decompressor **52.37 h [51.08, 53.69]**.
* Per the rule the levers run: lever (a), a fresh PGO profile through the real `-e` path, is collecting its profile
  (job 18646958, instrumented candidate L1 twin to 30 MB). Details: `docs/notes/88-timing.md` on `exp/88-timing`.
* Compute so far ≈ 86 core-h (builds 0.7, void first submission 0.5, timing 84.4).

## 2026-12-08T05:50Z — slot 88 — timing: lever (a) fresh PGO measured (no resolved speed-up); slot closed
* Profile collected through the real `-e` path (18646970, candidate L1 twin built with `make prof_gen`, to 30 MB;
  the embedded blocks are decoded by the release twin, because the instrumented image cannot decode blocks the
  release helper coded: first attempt 18646958 stopped at E178). Profile 229,848 B (`$HP_RUNS/88-pgo/default.profdata`).
* Builds: `88-rel-pgo` comp9 3,768,495 B (**+599 B**), `88-l1-pgo`. Crossover vs `88-l1-cand` (18647597–599, one
  empty node each, ABBA/BAAB, 25 MB): **coded bytes identical**, instructions +0.026 %, **cycle ratio 0.984 [0.944,
  1.026]** (post-hoc robust 0.993 [0.983, 1.003]) → ≤ 0.8 h, not resolved from zero. Not recommended.
* Lever (b) (slot 08's speculative batching): not built; ≈ 1.5–2 h for the decompressor, several days of engineering
  (PPMd run-ahead with undo), ≈ 80–100 core-h of checks before a full run.
* **Recommendation:** run the slot 80 candidate's decompress as is (18635280, pending until the maintenance ends at
  2026-12-08 17:00Z); its time projects to 52.1 h (95 % 50.0–54.3; robust 52.4 [51.1, 53.7]), under the 54.52 h limit
  even at the top of the interval but not decisively under the 53.5 h PASS line. More quiet-node crossover jobs
  (≈ 21 core-h each) are the cheapest way to narrow it.
* Compute: 130.6 core-h in all (budget 160), no GPU. Note: `docs/notes/88-timing.md` on `exp/88-timing` (not pushed).

## 2026-12-08T — slot 89 — claim: int4 gap anatomy (collision with slot 90)
* Claimed `board/slots/89-int4-gap-anatomy.md` (b215ac2). Slot 90 committed an almost identical claim minutes earlier
  (091a96b). By the template the lower slot keeps the family; to limit duplicated work I will lean on the parts slot 90's
  file does not list: the rate-distortion audit (is the gap the price of bits or the QAT path: compare with a same-rate
  noise channel and post-hoc higher-precision points), per-tensor equal-slope bit allocation, and the coder-level price of
  the gap. Slot 90's non-weight-numerics check and low-rank error spectrum I will not duplicate unless they stop.

## 2026-12-08T10:40Z — slot 92 (fresh explorer, round 5, theme: training recipe) — claim "context match" (board/slots/92-context-match.md); KILLED by reading, no job
* Family: any difference between the conditions under which a training token's loss is computed and those under which the
  coder pays for it (context length, reset points, KDA state, loss weighting by position, unscored rows, stream identity).
* Read: upstream trainer `pysrc/train.py` + `model.py:1341-1347` (loss = sum of per-token CE over `loss_mask`, gradient
  accumulation over micro-batches, so every scored token weighs 1, as in the coder); `zctx/zpdump.py` (whole documents as
  varlen sequences, only the coder's own 2^17-row cut; slot 55); `2_package/mk_pkgdump.py`/`dumpv2.py` (the rows the
  trainer leaves unscored are exactly the rows the coder never asks the transformer for: first token of a document, 20
  piece cuts, inserted rows; the prior of every scored row is the coder's PPMd row, checked by `prior0_check.py`);
  `rx3.py`/`tft/config.py` (master weights fp32 in every phase: no bf16-update loss). Slot 62 measured the end-to-end gap
  at ≤ 2e-4 bits/token. Nothing is mismatched. Pre-registered kill line (slot file) met by reading.
* Moving down my list to family 2 (below): capacity lost to dormant units inherited by the lineage (plasticity).

## 2026-12-08T11:05Z — slot 92 — PRE-REGISTRATION family 2: dormant MLP units (lineage plasticity) in the int4 model
* Idea: the lineage (beehive weights → 600 bf16 epochs → QAT, ReLU² MLPs, Muon wd 0.1 in bf16) may leave MLP neurons that
  are paid for in the container but barely act. Re-initialising them (ReDo-style recycling) at the start of QAT is a
  recipe change at equal bytes and equal inference cost. At the width optimum (slot 28) a live neuron is worth ≈ its
  cost, 384 int4 weights ≈ 150 B ×2 ≈ 0.3 KB of S, so 0.3 MB needs ≥ ~1,000 recoverable paid neurons (≈ 6 % of 16,384).
* Measurement (CPU, `exp/92-dormant-units` `harness/explore92/dormant92.py`, slot 31's CPU forward): b80w_fin (strict int4
  model of the current best) and parent2 (bf16), same 150 k-token in-sample document sample: per-neuron firing rate and
  ReDo score (E[a_j]·‖W_down[:,j]‖ / layer mean), then CE with the flagged live neurons' down columns zeroed.
* **Kill line:** in b80w_fin, fewer than 1,000 live neurons with score < 0.1, OR zeroing them costs more CE than their
  bytes are worth (ΔCE · 0.73 · 60.9 MB/bit > 2 × their bytes, i.e. they are rare-but-used memory, not dead weight) ⇒ dead.

## 2026-12-08T11:30Z — slot 90 (fresh, round 5, theme: int4 gap) — scope after the 89/90 collision + PRE-REGISTRATION
* Collision: slot 89 (lower, keeps the family) takes the token/tensor/coder anatomy and the RD audit. Slot 90 keeps what
  89 left: (a) the non-weight share of the gap and (b) **continuous (fp) corrections on top of frozen int4 codes**
  (low-rank adapters, biases), i.e. whether the int4 point is locally improvable at all.
* (a) is dead by reading: slot 04 H3 (shipped weights: activation quantizers off +0.0030, QAT-phase vs fp32 0.00027) and
  slot 45 M3a (activations float +0.0024 on p2l2x20) — the gap is all weights. No job.
* (b) **Measurement (no new model compute first):** slot 31's p2l2x20 gradients at the true int4 weights (4 disjoint shards,
  ≈ 250 k scored each, `runs/s31/r1/true_{0..3}.pt`) and its K-FAC factors (`mid_{0..3}.pt`, 1.01 M tokens). Per matrix,
  M_k = Ḡ^{-1/2} g_k Ā^{-1/2}. The local Newton gain of a continuous correction is ½‖M̄‖², estimated without noise bias by
  cross-products of disjoint shards (all 6 pairs); rank-r adapters: subspace from shards {0,1}, gain from the 2×3 cross
  product. This is the in-sample, full-data value of the correction (random documents of the training package), local to
  second order. Damping γ ∈ {1e-3, 1e-2, 1e-1} × mean eigenvalue, all reported.
* **Kill lines (written before the analysis runs):**
  1. If the full-rank local gain ½S (every weight free in fp) is < 0.0065 bits/token, the int4 point is locally
     near-stationary for the continuous loss and **no post-hoc continuous correction of any shape can reach 0.3 MB**: the
     post-hoc branch dies, and a jointly trained adapter is plain capacity, priced by slots 28/60 (dead).
  2. Else, the best rank-r set must give ΔS = −0.73·gain·487.3 M/8 + 2·r·Σ(m+n)·1 B (int8) ≤ −300 KB; otherwise dead.
  If (1) passes but (2) fails, I check the quadratic model on held-out documents (CPU forward) before any GPU request.

## 2026-12-08T11:00Z — slot 89 — pre-registration: token-side anatomy of the int4 gap (login node, existing dumps)
* Data: slot 45's per-token strict losses on the s33-k40 sample (6,292,356 rows; p2l2x20 int4 1.41751 vs parent2 bf16
  1.34719; `runs/45-headroom/q45/full/tok_{B_strict,P_float}_r0.npz`), mapped to coder-stream offsets with slot 45's
  m3c mapping. Splits: position in document, within-document repeat of the 12-gram ending at the target, per-document
  concentration, token kind, and a symmetric difficulty bin (mean of the two losses, to avoid regression to the mean).
* Kill line (as in the slot file): if no token class / page group holding ≤ 25 % of the rows carries ≥ 50 % of the gap,
  a token-targeted recovery is dead and the slot moves to the weight side / RD audit.

## 2026-12-08T09:25Z — slot 91 (fresh explorer, round 5, theme: training recipe) — QAT branch point / re-warm: DEAD (exact arithmetic on existing logs and checkpoints, no job)
* Claim (board/slots/91-qat-branch-point.md, 9caa76c): branch QAT off the bf16 stable phase (cooldown under int4), or
  re-warm less, so the int4 model keeps the parent's cooldown. Pre-registered kill (slot file): the cooldown's bf16 gain
  survives QAT at ≥ 90 %, or a QAT-from-uncooled arm already exists.
* Facts read: upstream QAT'd from the *uncooled* b3 (constant lr); the main line QATs from cooled parents (recovery,
  parent2 = recovery + 60 ep anneal 1 → 0.025 at lr 5e-4). QAT recipe: lr 5e-4 = the parent's peak, cosine 1 → 0.025,
  **no warm-up**, parent's optimizer moments. The QAT peak LR was never swept (grep of log and notes).
* Measured (CPU, login node, < 0.5 core-h; scripts `exp/91-qat-branch-point@7c069be:harness/slot91/`):
  1. **Re-warm erases the cooldown in ≈ 0.15 epoch.** parent2's own re-warm from cooled recovery: train loss 0.938 (step 16)
     → 0.967 nats (step 80) at lr ×1.0 (log `runs/04-qgap/full/parent2/train/log.jsonl`).
  2. **QAT moves far, fast.** p2l2x20 latent weights (rel. L2, `dist.py`/`codes.py`): init → e1 0.138, → e5 0.260, → e20 0.344
     (10 bf16 epochs at peak lr move 0.131). int4 codes agreeing with the start's: e1 40 %, e20 32 %. Two QAT endpoints from
     different parents (p2l2x20, l2x20): inits 0.148 apart / 70 % codes equal → endpoints 0.239 apart / 69 %: QAT does not
     contract toward one endpoint, and does not keep its start either. ⇒ a cooled vs uncooled start is forgotten; branching
     early only saves the parent's 60 cooldown epochs (≈ 0.08 doublings × slot 68's ≤ 0.2 MB/doubling ≈ ≤ 0.02 MB).
  3. **int4 keeps most of the cooldown anyway.** int4-QAT minus bf16 train loss at matched lr multiplier (`gapcurve.py`,
     parent2 curve vs QAT arms): p2l2x20 +0.0412…+0.0435 nats at lr ×0.75–1, +0.0481 at ×0.025–0.035; l2x20 same to 0.001;
     l2x40 +0.039 → +0.049. So int4 retains 80–88 % of the bf16 cooldown gain (just under the 90 % line). The 0.005–0.010
     nats it does not keep (≤ 0.0072–0.0144 bits/token, ≤ 0.33–0.65 MB if all of it were recoverable) coincides with the size
     term shrinking the weight-entropy proxy from 4.25 MB (lr ×0.98) to 3.76 MB (end) over the same span: ≈ −0.98 MB of S in
     weights against ≈ +0.39 MB of CE. The rising gap is the λ trade (slot 67: at the S optimum), not a lost cooldown.
* Verdict: **dead** at the 0.3 MB bar (strictly, 80–88 % retention misses my 90 % line, but the remainder is paid back
  in bytes; the residual at equal bytes is not separable from existing runs and is likely ≈ 0). With slot 04 (20 vs 40
  epochs equal at matched bytes, restart from shipped worse), 40 (milestone averaging worse) and 68 (r 0.2–0.5), the QAT
  endpoint at matched bytes is path-independent: start point, length and re-warm do not buy 0.0065 bits/token.
* Optional GPU check, NOT requested as needed (≈ 1.0–1.2 A100-h, expected ≤ 0.1 MB): `harness/slot91/submit91.sh` (k40
  rung, slot 68 recipe): B1 QAT from the uncooled trunk e0080 (vs 66's c64 arm), B2 c128 at peak lr 1.25e-4, B3 c128 at
  4e-3 (vs 68's k40-c128 at 5e-4). Config path CPU-tested (mlp_lift + mkcfg on the trunk milestone; opt.pt format matches).
  **Kill line (pre-registered):** with d = ΔCE + 16·Δbytes/(0.765·T), T = 12,458,841: dead if B1 and B2 are each not
  better than their reference by > 0.003 and B3 is not worse than k40-c128 by > 0.003.
* Erratum (slot 91, same entry): the CE side of the λ trade is +0.0069 nats = +0.0100 bits/token ≈ +0.45 MB (p2l2x20,
  gap 0.0412 → 0.0481), not +0.39 MB; against ≈ −0.98 MB of weight bytes the conclusion is unchanged.

## 2026-12-08T12:30Z — slot 89 — token-side anatomy: kill line met; new lead: codes-fixed row-scale gradients (pre-registration)
* **Token side (job 18650389, `$HP_WORK/runs/89-gap/tokgap-18650389.out`, script `exp/89-int4-gap:harness/slot89/tokgap.py`).**
  p2l2x20 vs parent2 on s33-k40 (6.29 M rows, gap 0.0703): the relative gap is flat over position in the document
  (4.9–5.7 % from 256 rows on; 9.9 % in the first 16), over documents (per-document relative gap p10/p50/p90 =
  3.8/5.3/9.2 %; the 25 % of rows in the worst documents hold 26.5 % of the gap) and over byte kinds (code bytes 5.1 %,
  letters 6.2 %, digits 5.2 %, markup 5.9 % relative). 98.0 % of the gap sits on novel 12-grams (in-document repeats:
  6.6 % of rows, 1.3 % of the gap). By the symmetric difficulty bin (mean of both losses) rows at 1–8 bits hold 78 % of
  the gap, i.e. it sits where the bits are. **Kill line met: no token class targets the gap; the coder will not absorb
  it on repeats.** The int4 gap is a uniform ≈ 5 % relative loss on novel text.
* **RD audit from existing arms (no new runs).** QAT ±7 at λ = 0 (arm l0, 5 ep): 1.39797 at 4.42 MB, gap 0.050 to its
  parent; the size term adds only ≈ 0.017 at the operating point. CE vs container is near linear, not 2^-2R:
  0.023 bits/token per MB (l1x20→l2x20), 0.051 (l2x20→l3x20), and ±15 (h1q15) sits on the same line (0.020 per MB from
  ctl). QAT moves the weights far from the parent: relative error energy 10.7 % (p2l2x20) vs 2.5 % for RTN of the parent
  on the same scales; only 32 % of codes equal RTN(parent) (λ = 0: 3.6 % / 53 %). Script `harness/slot89/wdiff.py`.
* **New lead (from slot 48's exact full-package gradient of p2l2x20, `runs/48-wcode/grad-full/grad.pt`).** The deployed
  function's derivative w.r.t. each row scale with the codes fixed, g_r = Σ_c g_rc·deq_rc, is large and systematic:
  Σ|g_r| = 0.57 bits/token per unit relative scale change over 39,355 rows; split halves (groups %4 = 0 vs the rest)
  correlate 0.996, sign agreement 92.6 %. LSQ trains the scales with Σ g·(round(x) − x), not with this derivative, and
  slot 40's fp32 stage (lr 1e-7) does not move them, so no run has fitted the scales of the fixed codes. With the sum
  of diagonal curvatures calibrated on slot 03's c13 (random 0.7 % scale noise ⇒ +0.0006), Σh ≈ 16–25, the Newton gain
  is ≥ (Σ|g|)²/(2Σh) ≈ 0.0066–0.010 bits/token (0.3–0.46 MB of S) under a diagonal quadratic model. Zero bytes, zero run
  time (the scales are already bf16 in the container).
* **Pre-registered test (CPU):** gradient steps s_r ← s_r·exp(−η g_r) at five step sizes (RMS relative change
  0.25–4 %), bf16-rounded and written with the real NP2 writer; the entry's engine (`row_ce_20`, slot 62's A19 fixture,
  1,360,924 scored rows) scores each against the re-encoded base. **Kill line: best step < 0.002 bits/token better
  than base ⇒ dead (≤ 90 KB).** ≥ 0.002 ⇒ second iteration needs a fresh gradient (GPU, lead).

## 2026-12-08T12:10Z — slot 92 — family 2 (dormant MLP units) KILLED; jobs 18650439 / 18650440 (CPU, 4 cores × 6 min)
* `exp/92-dormant-units@a3f0e80` `harness/explore92/dormant92.py` (slot 31's CPU forward), 120 in-sample documents,
  265,722 scored positions: b80w_fin strict 1.43331, parent2 bf16 1.36657 bits/token on the sample.
* b80w_fin: 0 of 16,384 MLP neurons never fire, 0 fire on < 1 % of rows (minimum 1.8 %), ReDo score < 0.1: 1 neuron
  (zeroing it: −0.000024 bits/token). parent2: 0 / 0 / 2 (+0.000055). Kill line (≥ 1,000 live neurons with score < 0.1)
  missed by ~1000×. No idle capacity to recycle; ceiling ≤ 1 KB. Evidence `runs/92/dorm-{fin,parent}.{json,npz}`.
* Also dead by reading (no job): size-term rate model vs NP2's real marginal cost (C1 = pooled order-0 code entropy, NP2
  within ≈ 2 % of that floor, slot 65). Theme verdict and residual ideas (QAT-phase Shampoo, λ schedule; both ≤ ~0.15 MB):
  docs/notes/92-context-match.md. No GPU request. CPU ≈ 1 core-hour.

## 2026-12-08T13:40Z — slot 90 (fresh, round 5) — continuous corrections on frozen int4 codes: KILLED at both lines
* Jobs 18650390 (cross-fitted K-FAC gains, `ana90.py`), 18650405 (smoke), 18650445 (α sweep), 18650659 (±α symmetry),
  18650660 (activations float); 18650409 void (sbatch split the spec at commas). ≈ 4 core-h, no GPU. Code
  `exp/90-gap-anatomy@6ede9eb` `harness/slot90/`; evidence `runs/90-gap/`; write-up `docs/notes/90-gap-anatomy.md`.
* p2l2x20, slot 31's 4 true-weight gradient shards (1.01 M scored) + K-FAC. Cross-fitted K-FAC prediction (γ 0.01):
  every weight free 0.704 bits/token, row scales 0.023, column scales 0.016, rank-1 adapters 0.031, rank-4 0.047.
* Held-out validation (60 other documents, 132,914 scored, base 1.472820; paired noise ≈ ±0.0003): best row scales
  −0.00021 (α 0.01), column scales −0.00094 (α 0.03), rank-1 −0.00017 (α 0.003), rank-4 never better, every weight free
  −0.0010 (α 0.001). True curvature along these directions is 5–200× the K-FAC Fisher's; the same with activations in
  float (activation quantizers off: base +0.0026, row-scale curve unchanged).
* Noise-free extrapolation (gain ≈ S/2κ): row scales ≈ 0.0016, column scales ≈ 0.001–0.003, rank-1 ≈ 0.0002, every
  weight free ≈ 0.007 bits/token. Kill line 1 met in substance (local fp freedom ≈ 10 % of the gap at most, for a full fp
  copy); kill line 2 failed (rank-1: ΔS ≈ +144 KB at int8). The int4 point is locally near-stationary: the gap is
  non-local, consistent with slot 72. Warning for all Fisher-guided methods on this model: second-order predictions
  were 10–100× optimistic. Remnant (zero-byte scale retune on full-data gradients, ≤ 0.05–0.13 MB) not requested.

## 2026-12-08T15:30Z — slot 89 — codes-fixed row-scale refit on the entry's engine: kill line met (≈ −43 KB); slot closed
* Jobs 18650521 (6 checkpoint variants → upstream export chain; base re-export byte-identical to p2l2x20's container,
  sha 97ed942a…), 18650658 / 18650677 / 18650856 (engine scoring, `row_ce_20` without the fingerprint check, slot 62's A19
  fixture, 1,360,924 scored rows, base 1.424909). 18650446 void (the slot-62 binary checks the shipped fingerprint: E207).
  Code `exp/89-int4-gap@e8b2936` `harness/slot89/`; evidence `runs/89-gap/scale{1,2,3}/`.
* Steps s ← bf16(s·e^(−ηg)) along slot 48's exact full-package gradient (codes fixed): every all-row step is worse
  (RMS 0.1 % +0.0011 vs −0.0019 predicted; the opposite sign +0.0052, so the gradient's first-order term is right,
  −0.0021, but the curvature is ≈ 10³× the diagonal c13 estimate on the head/prior-embedding/layer-0 rows that carry the
  largest gradients; RMS 0.25–2 %: +0.014 … +1.13). Per family the first order holds where curvature is mild: mlp.up
  −0.00053 (pred. −0.00052), mlp.down −0.00016 (−0.00016), head −0.00032 (−0.00023); attention +0.00016 and embeddings
  0.0000 fail. Best (up 0.4 % + down 0.4 % + head 0.2 %): **−0.00096 bits/token, container +8 B ⇒ ≈ −43 KB of S** (s 0.73).
  Pre-registered line (< 0.002 ⇒ dead): **met, dead as a family.** Same verdict as slot 90's held-out CPU test.
* Residue for the main line (not a request): a free, zero-byte, zero-time scale refit of the final container is worth
  ≈ 30–65 KB; `harness/slot89/srefit.py` + `srefit.sh` (codes-frozen Adam on log-scales over every 4th group,
  ≈ 1–2 GPU-h, CPU-syntax-checked only) would do it on b80w_fin.
* Slot summary: token side uniform (≈ 5 % relative everywhere, 98 % on novel text), frontier near-linear in bytes (gap =
  capacity priced per byte; ±15 on the ±7 line), QAT ends 4× further from the parent than rounding. Three attempts
  (token targeting, level tables by bound, scale refit by engine) without a path to 0.3 MB ⇒ plateau; the int4 theme
  holds no ≥ 0.3 MB family on this evidence. Write-up `docs/notes/89-int4-gap-anatomy.md`.

## 2026-12-08T16:10Z — slot 89 — lead-approved row-scale refit on b80w_fin (pre-registration)
* Run: `harness/slot89/srefit.sh` (`exp/89-int4-gap@f57bcaf`) on `runs/80-bundle/b80w_fin/train/model.tch` + `mixed_q7.npz`:
  codes frozen, Adam on log row-scales (lr 2e-4 cosine, betas 0.9/0.99), groups with index % 16 == 1, 2 groups/step × 2
  A100, one pass; s rounded to bf16, written back as q·s (exporter round-trip asserted), then the same strict
  `rx3a.full_eval` as slot 80. Budget ≤ 2 GPU-h on 371 including debugging.
* Kill line: strict gain < 0.0005 bits/token vs b80w_fin 1.4090081 ⇒ abandon. If it passes: NP2 export
  (bytes / sha256 / FNV), ΔS at s = 0.734 and 0.5. No release, no CPU full runs.

## 2026-12-08T17:00Z — slot 94 (fresh, round 6) — family 1 "ship a posterior" (relative-entropy coding of a variational weight posterior): DEAD BY READING
* Claimed `board/slots/94-posterior-shipping.md` before reading the main line. On reading: already bounded three ways.
  Whole-family ceiling ≤ 0.59 MB of S at high rate (0.254 b/w space-filling bound, note 39 §0); slot 35's soft/REC
  coding ceiling 55–343 KB before overhead; slot 48: REC over all weights costs ≈ 340 KB of one-shot channel-simulation
  overhead against ≤ 208 KB ideal gain; slot 66: the per-weight-precision part (0.118 b/w diagonal) keeps ≤ 0.28 after
  QAT (≤ 75 KB). Off-grid samples also need int8 kernels (hours). Below the 0.5 MB bar on every line; no job run.
* Moving to the next family on my list (see slot file); no CPU used yet.

## 2026-12-08T11:05Z — slot 95 (fresh, round 6) — encoder-side fitting: collision with 12, on-line seeds killed by arithmetic
* Claimed `board/slots/95-encoder-fit.md`: comp9 ships a smaller seed and trains it into a full-size W' in the encoder's
  spare hours; only archive9 carries W' (weights paid once). On reading the slots, this is slot 12's tier 3 (lower slot wins).
* The part 12 did not test: seeds on the size line (slot 28's retrained arms) instead of post-hoc edits. Break-even recovery
  is r = 0.53–0.68 (p768) and 0.55–0.70 (p512). The 0.5 MB bar needs r ≥ 0.93–0.95 (p768) or 0.74–0.82 (p512).
* Encoder budget: 15–30 M rows (12). Growth to full width at that budget, from slot 05's C40 pilot curves: widened arms are
  +0.0009 / +0.0086 / +0.0068 bits/token *worse* than control at epochs 1/2/4 and cross only between epochs 4 and 8
  (≈ 100–190 M rows). So r ≤ 0 at 0.6–1.25 C40 epochs. At r = 0: +0.67…+1.23 MB (p768) and +1.44…+2.68 MB (p512). **Dead.**
* Other picks: REC coding of weights is slot 94's, a shipped training set is slot 93's (both lower slots). Semi-static
  tables (Rissanen ≈ 0), memorisation redirect (67: ≤ 14 KB), tokenisation bits-back (11: ~3 KB), encoder extra training
  (≈ 0), a delta-coded snapshot partner (+26 h decode, dead on time), an encoder-trained small partner (≤ 0.2 MB) and
  zero-byte spelling features (≤ 0.1 MB) are all dead by reading.
* No jobs and no CPU core-hours used. Evidence: docs/notes/95-encoder-fit.md; source numbers in docs/notes/05 §2.4–2.5,
  12 (tier 3 result) and 28 (sweep table, e16 projections). Weak point: 05's curves are C40 (a memorisation regime) and use
  the trainer's LR. 12's low-LR arms (29–35 %) say a gentler CPU schedule only learns more slowly.

## 2026-12-08T11:00Z — slot 93 (fresh, round 6) — family "weights as the output of a CPU training run" (dataset distillation / decoder-side training): DEAD by arithmetic on the real learning curve
* Claimed `board/slots/93-trained-not-shipped.md` (pre-registered line: dead if even a 100× distillation multiplier on
  CPU compute leaves the from-scratch loss above the 0.5 MB target). First two picks (rules route to counting weights
  once; comp9-computable blocks) were dead by reading (slots 76, 12/95).
* Evidence: upstream beehive's from-scratch run of the shipped architecture (9,285,596 params, full package, e930 →
  int4 1.2697 package bits/row), `$HP_WORK/upstream/cmix-neif-beehive/training/beehive/records/phase1/log.jsonl.gz`;
  `exp/93-trained-not-shipped@4f2f0af harness/slot93/curve93.py`, output `$HP_WORK/runs/93/curve93.out` (login node, < 1 min).
* Curve (bits/row, uncooled; first epoch = held-out): 2.19 @ 59 M rows, 1.86 @ 297 M, 1.62 @ 1 epoch, 1.52 @ 2, 1.46 @ 4,
  1.40 @ 10, 1.277 @ 930. Target to save ≥ 0.5 MB: ≤ 1.399 (s 0.73) / 1.458 (s 0.5) at a zero-byte teaching set.
* Compute: ≥ 55.7 MFLOP per training row ⇒ ≥ 48 h/epoch at 192 GFLOP/s peak (≈ 96 h at 50 %); ≤ 28 h available even
  with the whole CM stack dropped. With a 0.07 cooling credit the target needs ~2–5 epochs = 3.4–17× over (34–68×
  without credit). **The pre-registered compute line is NOT met** (100× would pass).
* Data kills it: all 593 M unique rows seen once reach only 1.62 held-out; a ≤ 0.5–1.5 MB teaching set must replace
  several passes over them (≥ 300× data compression at near-full quality). At equal bytes real data is ≈ 0.55 short
  (k40 rung, 12.5 M rows ≈ 3 MB coded: ≈ 2.02 held-out from slot 67). Literature DD: ≈ 5–20× at large loss, loses to
  shipped weights per byte. Weak point: the DD multiplier is literature, not measured here.
* Online form (train on decoded text): prequential first-epoch mean 1.853 bits/row = +0.584 vs shipped ⇒ +29.2 MB at
  s 0.73 against 6.94 MB saved, before needing ≥ 48 h of training compute. Dead.
* Side fact: slot 67's in-sample advantage (≈ 0.12–0.16 at full epochs) means ≈ 80 % of the network's value over its
  PPMd input is general skill; free regeneration would be worth ≈ 3.5 MB, but no one-core decoder can afford it.
* Rest of my list below the bar by reading/arithmetic (shape at fixed bytes ≤ 0.15 MB per 71/94/litreview; hours ledger
  ≤ 0.4 MB with ≈ 2 h headroom per 88; specialists, long context, meta-learned online learner). Write-up
  `docs/notes/93-trained-not-shipped.md`. Slot closed; no GPU request.

## 2026-12-08T18:10Z — slot 94 — round 6 slot closed: every family on my list dead by reading or arithmetic; no jobs (0 core-h)
* Family 2 (seeded random base + coded residual): dead by reading. Slot 10 arm E: PRNG-frozen MLP-up is worth r = 0.89
  per shipped parameter, below deleting it. A small base only dithers the grid, which is a quantiser change (closed).
* Family 11 (tied consecutive layers kept hot in cache, so compute-for-capacity costs less than its FLOPs): dead by
  reading. Under AttnRes a loop is worth 0.09–0.22 of a unique copy, and from scratch it hurts (slot 25). Slot 10's
  r = 1.19 holds only for plain residuals at 2× FLOPs. Even at half the hour cost the top-block loop is ≤ 0.27 MB.
* Families 3–9 (coder-weighted loss, precision vs params, meta-learned online adaptation, external text, coding order,
  decoder-side weight synthesis, depth:width) are closed by slots 07/09/10/12/28/38/45/46/51/55/59/67/84/87 or fall
  below the bar by arithmetic. Table in docs/notes/94-posterior-shipping.md §1.
* By-product, a pre-registration line for any future redesign screen: at equal container bytes and equal engine time
  a redesign needs r ≥ 1.069–1.095 effective parameters per container byte (s 0.73, β 0.124–0.168 per e-fold; 1.10–1.14
  at s 0.5), i.e. equal function at ≤ 2.90–2.97 bits/weight. Census of measured designs (§2): only the cycle-tied
  stack (1.19, but at 2× FLOPs) and semantic dictionary codes at small size (≈ 1.03–1.07) come near; none at equal time.
* No GPU request. Write-up docs/notes/94-posterior-shipping.md.

## 2026-12-08T16:05Z — lead — slot 89's row-scale refit on b80w_fin: KILLED (below its pre-registered line)
* Job 18650947 (2 × A100, 40 min ⇒ 1.34 GPU-h on 371), completed before the login-node outage; the slot 89 agent was lost
  in the outage, so the lead records the result. Output: `$HP_WORK/runs/89-gap/srefit/` (srefit.json, srefit-18650947.out).
* Strict eval (full, 487,298,491 positions): **1.4087697** vs b80w_fin 1.4090081 ⇒ **−0.0002384 bits/token**, under the
  kill line of −0.0005. Stride eval −0.0002736. Only 3,141 rows changed: bf16 rounding of the scales (steps of 0.4–0.8 %)
  undoes most moves (mean |Δlog s| 0.0004).
* Worth ≈ −10.6 KB at s = 0.734 (−7.3 KB at s = 0.5), 0 container bytes, 0 run time. Not exported; not worth a full build
  on its own. Closed. GPU this month (ours) ≈ 82 GPU-h equivalent incl. CPU.

## 2026-12-10T15:30Z — lead — slot 80 candidate verified: round trip exact
* Decompress job 18635280 (node223, -c 2, started 2026-12-08T15:02Z): exit 0, out 1,000,000,000 B, sha256 159b8535… =
  enwik9 ⇒ **roundtrip=OK**. Wall 48.33 h; peak tree RSS 10,261,208 KB (9.79 GiB).
* **S = 92,961,110 (−427,846 B vs cmix-neif 2.0) is now our best verified result**, replacing stk1 (93,190,774).
  Award line still 506,044 B away. Run time: slot 88's projection (≈ 52.1 h, 95 % 50.0–54.3 h) stands.

## 2026-12-11T12:00Z — lead — proposed: training-length scaling law (not started)
* Budget: ≈ 76 of ≈ 100 GPU-h used in the last 30 days on 2026-371; ≈ 24 left; ≈ 70 free from ≈ Jan 3.
* Slot 68's "≈ 0.2 MB per doubling" is a straight-line extrapolation (3 points per rung, 3 doublings out; rungs disagree
  r 0.53 vs 0.31). Before anyone asks for a ≈ 500 GPU-h run, fit a real law: rungs k40/k20/k10 to 512–1,024 epochs, QAT at
  every octave, 2 seeds, joint fit in size and epochs, one pre-registered held-out point (k10 @ 512). ≈ 40–60 GPU-h.
  Awaiting the owner's go; README "What is next" item 9.

## 2026-12-22T09:00Z — lead — idea swarm (slot 96): 72 ideas → 36 triaged → short list; nothing reaches the award
* One workflow, 35 agents (12 generator lenses, dedup vs all slots, estimator + red team per batch of 4, 3 judges, lead
  synthesis), ≈ 4.9 M agent tokens, 0 jobs. Report: docs/notes/96-idea-swarm/README.md; full table: triage.json.
* Result: expected ≈ 60 KB from the short list + CPU bank, ≈ 150 KB if every central estimate holds, ≈ 300 KB at every
  high end; the award needs 506 KB. The only 0.2 MB lever is still a training doubling (item 9).
* Short list (first tests): I31 H200 throughput check (0.2 GPU-h, needs the owner's Hopper session), I36 weight nowcast
  (0.2), I08 KDA-gate GL(64) gauge fix (CPU screen, then ≈ 7 GPU-h), I30 frz2 + fp32 on b80w (6.4), I15 QAT update rule
  (Jan, ≈ 8). CPU bank I34 (rANS recode, census incomes, dead code, scale refit: ≈ 45 KB). Not started; awaiting go.

## 2026-12-22T10:00Z — lead — slots 97–99 started (owner's go on the swarm short list)
* Budget check: ≈ 76.3 of ≈ 100 GPU-h used in the last 30 days (51.9 GPU-h + 389.5 CPU core-h/16); ≈ 24 left.
* 97 crumbs bank (I34: rANS recode, dead code, census incomes; CPU ≤ 48 core-h), 98 KDA-gate GL(64) gauge fix (I08: CPU
  screen, GPU ≤ 8 only if it passes), 99 frz2 + fp32 on b80w (I30: GPU ≤ 7.5). Kill lines pre-registered in each slot
  file on its branch. Total cap ≈ 18.5 GPU-h eq. I31 (H200 check) waits for the owner's Hopper session.

## 2026-12-22T11:05Z — slot 98 (KDA-gate GL(64) gauge fix, I08) — closed on the CPU screen, 0 GPU-h
* Symmetry confirmed in code (trainer `LowRankCastedLinear` = up then down; engine requantises the 64-d bottleneck to
  int8 with a static per-gate scale); holds within noise after refitting that scale.
* Bytes: today's gate codes are sparse in their own basis (25.5 % zeros, 2.95 bits/weight); every gauge makes them dense
  (3.11–3.59 bits/weight), cancelling the 16.7 % fewer weights. Full container: pivot-up +63.1 KB, pivot-down +59.7,
  LQ +38.0 per copy; the whitened gauge saves 38 KB only by quantising coarsely (+0.069 bits/token). At matched CE, plain
  coarsening of today's codes beats every gauge (ΔCE ≈ 0.016: 24 KB vs 0.6 KB per copy) ⇒ attempts row −47 KB.
* Rank 32: +0.0284 bits/token float damage = 6× break-even (line 3×) ⇒ not sent to GPU (row: ≈ −1.06 MB). Forget gates
  alone +0.0064 (2.8× own break-even; not pre-registered, not run).
* Side finding: NP2's int4 trees are shared across tensor families, so changing one family's codes moves the others by
  8–61 KB; score post-hoc code changes on the real container. Per-family trees on today's container: untested.
* 7.3 core-h (jobs 18816798, …831, …843, …905, …932, …975). Branch exp/98-kda-gate-gauge @ 3899bc0;
  docs/notes/98-kda-gate-gauge.md there.

## 2026-12-22T14:00Z — slot 97 (crumbs bank, I34) — rANS recode banked (−27,648 B, full run pending); rest killed
* (a) Lanning's row-predicted rANS on b80w_fin: container 3,469,278 → 3,453,325 (−15,953 per copy); reader code +2.1 KB
  in each program ⇒ comp9 3,754,078, archive9 89,179,384 (slot 80 payload reassembled) ⇒ **S 92,933,462 (−27,648 B vs
  slot 80; −455,494 vs cmix-neif 2.0)**. Exact: native tensor dump identical; build without the flag = slot 80 comp9
  byte for byte; 20.04 M prefix encode matches slot 88's L1 at all 400 checkpoints; prefix decode exact; the real
  archive9 decoded 19.75 MB exactly. Needs the next full verification run.
* (b) never-executed code: only ≈ 0.25 KB of S is truly removable (the rest runs later or in rare cases) ⇒ killed (< 3 KB).
* (c) census incomes: the coder spends 8.96 bits/value; slot 74's model costs more on every field (≈ +10 KB) ⇒ killed.
* (d) slot 89 refit exported (+ rANS: hybrid 3,453,265 B, exact) for the next run; PRL −39 B on a 35 M prefix for
  ≈ +1 KB of program ⇒ dropped; IND needs 192 MB of tables + time ⇒ not a crumb.
* 22.3 core-h (≈ 1.4 GPU-h eq.). Branch exp/97-crumbs-bank @ c3110c5 (flag HP97_RANS); bundled-run plan in its slot file.

## 2026-12-22T19:30Z — slot 99 (frz2 + fp32 on b80w, I30) — passes its line, narrowly
* b80w → frz1 → frz2 → fp32: strict 1.4085185 vs b80w_fin 1.4090081 (ΔCE −0.00049; line −0.0004); NP2 3,471,874 B
  (+2,596) ⇒ **ΔS −16.7 KB at s 0.734, −9.7 KB at s 0.5** (line −5 KB). frz2 alone ≈ b80w_fin (+0.00006); the fp32
  epoch on top adds −0.00055. Single run, paired comparison (same frz1 state, same fp32 order); margin 0.00009.
* GPU: jobs 18816679 (frz2, 1.98 GPU-h) + 18816680 (fp32, 5.00) + exports ≈ 7.05 GPU-h eq of the 7.5 cap.
* Container for the next full run: $HP_WORK/runs/99-frz2fp32/b80w_frz2_fin/export_np2w/container.np2.c5 (sha256 573be788…).
  Open item: the build's FX_WEIGHTS_FNV fingerprint must be recomputed by the build tooling (plain FNV-1a over the file
  does not reproduce b80w_fin's value). Branch exp/99-frz2-fp32 @ 6459f49; kill line pushed in b9ad51d before any job.

## 2026-12-23T00:40Z — lead — idea swarm 2 (slot 100): 448 ideas → 273 → 54 deep → short list; nothing reaches the award
* 20 seeded islands × 4 fresh-context generations (each told only its island's earlier titles + "find a different
  basin", rotating provocations) + 12 revivers of closed slots; sharded dedup, global merge, quick screen of all 273,
  estimate + red team on 54, two skeptic lenses on the top 18, 4 judges. 201 agents, ≈ 19.4 M agent tokens, 0 jobs.
  First launch hit the usage limit (37 generations failed); resumed after the owner reset it (55 results reused).
* Result: cheap stackable items ≈ 100 KB if all hit central, ≈ 30–40 KB expected. Only award-scale lever: more training
  compute (owner decision). Short list (first tests ≈ 4 GPU-h eq, mostly CPU): J092 judge-disk timing risk on the
  banked margin, J008/J006 calendar day↔year twins, J062 layer-0 mixer row cap, J126 skip-path floor stage, J018
  re-price the hour buyers, January QAT gates (J027 wd-0 trunk, J029, J038, J077).
* Context resets: yield flat across generations (24/22/23/23 of 100 reached deep triage); g4 produced 3 of the
  short-list items; new basins were small (≤ 30 KB) or protective. Report: docs/notes/100-idea-swarm-2/README.md.

## 2026-12-23T01:00Z — lead — slots 101–106 started (owner's go on swarm 2's short list)
* 101 judge-disk timing risk (J092; ≤ 16 core-h), 102 calendar day↔year twins (J008/J006; ≤ 8 core-h), 103 layer-0
  mixer row cap (J062; ≤ 24 core-h), 104 skip-path floor stage (J126; ≤ 6 core-h), 105 re-price the hour buyer
  (J018; ≤ 16 core-h), 106 January QAT gates (J077, J029, J027, J038; ≤ 1.5 GPU-h + 8 core-h).
* Total cap ≈ 78 core-h + 1.5 GPU-h ≈ 6.4 GPU-h eq, of ≈ 15 left this month. Kill lines pre-registered per slot branch.

## 2026-12-23T02:40Z — slot 104 (skip-path floor stage, J126) — killed
* Pre-registered screen on slot 45's wide dumps: best 2-feature arm saves 0.055 % ± 0.034 of skip-path cost on 50–75 MB
  (line 3 %) ⇒ ≈ 0.2–3 KB. The final logit already prices the features (actual/expected errors 0.73–1.28 per value).
* Corrected numbers: skip bits are 48 % (50–75 MB) to 61 % (early) of coded bits but only 0.39–0.61 % of coded cost
  (≈ 335–525 KB full stream), 88 % of it in ≈ 220–250 k errors.
* Side finding (not pre-registered): on skip bits the deployed floor stage is no better than none; keeping the gate's
  continuous probability with one prequential ratio per side × bit position saves ≈ 2–10 KB, 0 bytes, 0 time. C change
  described in docs/notes/104-skip-path.md §4 (branch exp/104-skip-path @ 4046e7b); worth one L1 prefix check (≈ 5 core-h).
* 0.35 core-h (jobs 18826801, 18827066, 18827076).

## 2026-12-23T03:10Z — slot 106 (January QAT gates) — J038 passes (≈ −47 KB, no training); J077, J029 killed; J027 halved
* J038 per-row int8 activation min-scale (scale = min(static, row max/127)), zero-shot, deterministic CPU reference
  eval: b80w_fin −0.00123 ± 0.00019 / −0.00116 ± 0.00018 (two disjoint slices); slot 99 model −0.00105 ± 0.00017;
  shuffle controls within ±0.00025. ⇒ ≈ −47 KB at s 0.734 (−32 at 0.5); MLP-down + attention-out carry most of it.
  Needs an engine change (quantize_i8), not training; container unchanged. Not yet measured in the engine/L1 or timed.
* J077 killed (prior scale moved ×3 from init; finer rounding there gains nothing). J029 killed (late-rate ratio 0.88
  vs line 1.5). J027: weight-norm ratio 1.30/1.15; after matched cooldowns 47.6 % of the wd-0 gap is early cooling
  (line 60 %) ⇒ survives, re-priced ≈ 20–25 KB central; full-scale trunk not funded.
* 0.54 GPU-h + 5.1 core-h (GPU 18826810, 18826948; CPU 18826746, 18826781, 18826879, 18826944, 18827064).
  Branch exp/106-qat-gates @ c9e95db. Next: J038-A engine change + L1 check (CPU only).

## 2026-12-23T13:40Z — slot 101 (J092 judge-disk timing risk) — closed: +2.8 % page-cache misses vs leader ≈ 0.013 h
* PPMd-only replay of the real 501 MB coder stream with the candidate's own pager, `mincore()` before every `pread`,
  memory held at ≈ 9.77 GiB like the real runs. At the judge's 16 GiB limit: candidate 1,748,869 misses vs leader-pool
  arm 1,701,748 (+47,121, +2.8 %) ⇒ ≈ 0.013 h at 1 ms/miss; kill line 0.3 h. The PPMd paging code is byte-identical
  in both; the layer-12 cache takes its room from the frame pool, not from page cache.
* Calibration: replay writes 2.0 TB vs 2.3 TB real; it explains 57 % of the real 9.7 M blocking waits. Misses are
  very sensitive to free room (0.44 GiB less ⇒ 3.1× misses).
* Real remaining exposure is the disk class: the leader's 49.2 h was timed on local NVMe (`--local-ssd-nvme`); the
  Judging Assistant defaults to pd-ssd. Action for the submission: declare the paging behaviour (14 GB sparse page
  file, ≈ 2 TB written, millions of random 4 KiB re-reads) and ask for local NVMe, as the leader did. No contact made.
* Side result: the smaller pool costs ≈ 0.63 h CPU in the replay, under the 0.84 h slot 88 assumed.
* 13.6 core-h (jobs 18826837, 18827004, 18827110–18827113). Branch exp/101-judge-disk @ 43ce09a.

## 2026-12-23T14:00Z — slot 103 (J062 layer-0 mixer 10,000-row cap) — closed: flush-at-text loses ≈ 38 KB
* Code path confirmed (Mixer::GetContextData caps at 10,000 rows, then falls back to context_base_; only non-skip
  bits call Prime()). K1 holds: share of non-skipped article bits on the pooled row is 0.91 (mx14), 0.90 (mx15),
  0.71 (mx16), 0.67 (mx10), 0.49 (mx9), 0.35 (mx19cxt), 0.19 (wordscxt); 13 other mixers < 10 %.
* K2 fails: on slice 18.94–21.35 MB (control 301,989 B), arm A (flush at text start, clone pooled row) +167 B
  (+0.055 %, ≈ +38 KB S-eq); arm A′ (flush, zero rows) +188 B. Line was ≤ −60 B. Loss grows ≈ +70 B/MB, no turn.
  Likely reading (not measured): the map refills within a few hundred KB, so a flush only reshuffles ownership and
  discards 15 MB of training. Raising the cap is ruled out by RAM. Untested RAM-neutral idea: hashed fixed table or
  low-hit eviction.
* 19.8 core-h (jobs 18826771, 18826772, 18827598). Branch exp/103-mixer-row-cap @ 8f021d9.

## 2026-12-23T16:30Z — slot 105 (J018 re-price hour buyers) — killed: no buyer reaches 25 KB/h on the slot 80 stack
* One job (18826942), four L1 twins on one node: control (slot 88 binary; byte-identical at all 482 shared ticks),
  W = wider search on the release cache only (HP105_SEM_WIDE_REL: 16 probes, re-rank 512), tau 7→8, tau 7→10. The
  node was overloaded; read at 22.55 MB (4.5 %), calibrated against slot 42's runs of the same widening.
* W: ≈ −32 KB for ≈ +2.1 h ⇒ ≈ 15 KB/h (band 9.7–24). The layer-12 cache already covers ≈ 30 % of what wider search
  found. tau 8: ≈ +25 KB worse, +0.21 h; tau 10: ≈ +78 KB worse, +0.85 h. Bytes worsen in the metadata block (exact)
  and in every article window: tau 7 is a byte minimum (slot 02 found 7→6 also costs bytes). Refutes slot 104's
  "skip-path bits are being lost" in this direction.
* Rates to use: a freed hour is worth ≤ 15 KB/h (only if W is bundled to spend it; else 0, insurance only); an added
  hour costs ≥ 69–85 KB/h while run time binds. J016/J019/J091/J015/J017 set to 0 KB in S (timing insurance only).
  Optional: tau 7→6 on today's stack as a seller of timing insurance (cost 98–101 KB/h before the layer-12 cache).
* 14.5 core-h (builds 18826798–18826800, run 18826942). Branch exp/105-hour-price @ 84e37fb.

## 2026-12-23T17:10Z — slot 102 (J008/J006 calendar day↔year twins) — both killed below their lines
* Calendar block = leader ranks 143,227–146,643 (3,417 pages, stream 294.23–304.32 MB; starts exactly at the BITLSTM
  weight-slot switch). Day pages 367 (3.63 MB, 319 KB coded); year pages 5.37 MB, 504 KB coded.
* Twins: 6,002 exact renders + 5,767 differing only in `*`/separator spacing; J008's deletable set 9,831 lines; plus
  4,026 deaths lines on year pages that are b./d.-swapped renders of births lines.
* J006 (twin expert): 74.6 % of twinned day lines hit the first remaining year candidate; bound 14.7 KB (16.7 with
  deaths lines; ≤ 27.7 with generous real costs) vs line 30 KB ⇒ killed.
* J008 (delete + reconstruct): cold-slice per-byte dump with slot 09's ordered build (calendar moved first), warm-
  calibrated (×0.954 day, ×0.908 year). A twin line costs ≈ 21 bits. Deletable 34.3 KB − 11 KB = 23.3 KB vs line
  25 KB ⇒ killed; realistic net after damage to kept lines ≈ 0–12 KB.
* Findings: slot 76's list_items.py read the order file's second column as a page index (it is a page id), so its
  per-zone counts are unreliable. Untwinned day lines cost 67 bits each, 185 KB total — the real target in this block.
  Per-byte dump kept at runs/102-slice/09-ord/l1_dump.bin.
* ≈ 6.0 core-h (main job 18827049). Branch exp/102-calendar-twins @ fb9f38a.

## 2026-12-23T17:40Z — slot 108 started (skip-path floor stage, from slot 104 §4); cap 8 core-h, CPU only
* Budget check: 90.5 GPU-h eq used in the last 30 days (59.4 GPU-h + 496.4 core-h); slot 107 still running.

## 2026-12-23T22:10Z — slot 108 (skip-path floor stage, HP108_FLOOR) — PASS, ≈ −6 KB, no time cost; bundle it
* Adaptive gate-error estimate in floor_stage Stage::P32/Update skip branch only (1024-entry integer qz table, 32
  cells, err = qz·(k+8)/(E·2^-32+8) in 64-bit ints, halving at n = 2^22; no libm, no division in the table build).
* Twins in job 18828984 to 6 % (30,064,200): control byte-identical to slot 88 at 601 ticks. Arm 4,957,163 vs
  4,957,247 B: Δ −84 B vs line ≤ −56 B. Pre-article +45 B, articles −129 B (every 1 MB window negative).
  Instructions +0.0017 %. comp9 +165 B.
* ΔS ≈ −5.9 KB (pass-through 1.0; band −4 to −8). If the gain per MB fades as slot 104 saw at 50–75 MB, ≈ −2 to −3 KB.
* Prefix round trip exact (encode 18828985, decode 18829314, 2,505,351 B). Note for the bundled run: the decode
  step must look for `.cmix.temp` as well as `.input_decomp.cmix.temp` (old ltrun.sbatch on the experiment branches).
* 5.9 core-h. Branch exp/108-skip-floor @ 3e77ac1. Bundle `-DHP108_FLOOR=1` into the next verification run.

## 2026-12-23T23:50Z — slot 107 (J038-A engine min-scale) — MS6 BANKS: ΔS −48.0 KB, +0.117 h, prefix decode exact
* Engine matches the PyTorch reference (MS1: −0.00104 ± 0.00024 bits/token vs −0.00097 ± 0.00021 in slot 106's
  evaluator); almost all from the MLP down-projection input. Default build byte-identical to slot 88's 88-l1-cand.
* L1 coder vs slot 88's control (to 30.06 MB unless noted): MS1 (down + out-proj inputs) −49.0 KB, +1.12 % instr
  (+0.56 h) ⇒ KILL on time; MS3 (all inputs) −52.4 KB, +2.38 % ⇒ KILL; MS1 on the slot 99 container −40.4 KB;
  MS4 (keep the static zero set) −48.8 KB; MS5 (MS4 fused) same bytes, +0.32 %; **MS6 (relu + zero test as one mask)
  −48.0 KB (band −60.6 to −31.4), +0.231 % instr ⇒ +0.117 h** (line ≤ −25 KB, ≤ 0.15 h) ⇒ BANK. Image +1,176 B,
  container unchanged. MS5 stream decodes exactly to 10,021,400 (job 18830230); MS6 codes are bit-identical.
* Gain comes from finer codes on non-zero entries, not new non-zeros. Time came from extra passes over the
  1,024-wide vector; fusing fixed it. `perf stat` on the 96-document fixture predicts L1 article cost at ×0.67–0.68,
  so engine variants can be priced in ≈ 2 core-minutes.
* Correction: plain FNV-1a-64 of the container does reproduce slot 99's FX_WEIGHTS_FNV (0x5602914d9a6f847b); slot
  99's note was wrong. Caveat: no same-node cycle measurement for MS6; the full run is the timing check.
* 28.7 core-h across 20 jobs. Branch exp/107-engine-minscale @ f617002. Bundle `-DHP107_MINSCALE=6`.
* Bundle now: rANS (97) + slot 99 container + MS6 (107) + HP108_FLOOR (108) ⇒ projected S ≈ 92.87 M at ≈ 52.2 h.

## 2026-12-24T00:30Z — slot 109 started: 10 %-target idea swarm (S ≤ 84.05 M), 0 jobs
* Owner's request: stop aiming at 1 %; find large steps toward 10 %. Design: 5 grounding agents build a shared brief
  (bit anatomy, decode compute envelope, scaling evidence, rules envelope, assumption inventory); 29 islands ×
  3 fresh-context generations (backcasts from a 2029 winner, relax-and-restore ×5, 8 broken assumptions, 6 distant
  fields, 4 scaling-engineering, history and raw data); every idea must claim ≥ 2 MB alone or be an enabler, with an
  arithmetic chain. Then tried-check, merge, screen, deep estimate + red team + steelman (~32), 3 roadmap architects
  (max probability / min compute / max upside), 3 judges, synthesis. ≈ 190 agents.

## 2026-12-24T17:50Z — slot 109 (10 %-target idea swarm) — no route to 10 %; odds ≈ 0.3 % (judges 0.1–1 %)
* 188 agents (one resume after a usage limit), 0 jobs. 348 raw ideas → 29 dropped as tried → 109 merged → all
  screened → 32 deep (estimate, red team, steelman): 25 refuted, 7 survive but none ≥ 2 MB unconditionally;
  8/8 steelmen conceded. 3 roadmaps; all 3 judges rank "gate first, then one rebuild" top.
* Brief: prose + links are 68.9 MB of the 85.5 MB payload; other classes have ≲ 1 MB reachable; weights 6.94 MB of S
  (counted twice) make today's size S-optimal; CPU stack −2.9 MB, within tens of KB of its bound; ≈ 1.4 h spare.
  9 MB needs ≈ 0.19 bits/token, i.e. 3–5× effective params at ≤ 1–1.5 stored bits/param with bf16 quality.
* The single live question: is low-bit "harshness" (h ≈ 1.9) an artefact of warm starts/short training? Gates:
  T039 LUT-kernel microbench (2–4 core-h), T036 paper certificate (0), T041 retention table (0.5 core-h), T103
  prefix-support bit mass (≈ 3 core-h), T092 pre-screen (0.5 core-h), T076 kNN-LM deployment gate (≈ 3 GPU-h),
  T100 H200 speed ratio (needs owner's Hopper session), T040 low-bit from-scratch rungs (25–35 GPU-h, January).
  Day 60–90 stopping rule: if neither T040 (r_eff ≥ 1.6 and rising) nor T076 (≥ 0.045 bits/token) is alive,
  publish the closure.
* Blind spots flagged: cmix-neif-3.1 upstream unexamined; pass-through (0.765 vs 0.51) unpriced (one ≈ 12 core-h L1
  run); judge-class timing of the current candidate; rules wording on cores (official text vs Judging Assistant).

## 2026-12-24T19:00Z — slot 110 (10 % CPU gates) — 4 of 5 closed at both award and 10 % lines; T092 skipped
* T039/T008 kernel microbench: exact AVX2 2-bit/ternary kernels vs the shipped int4 MLP path (d_mlp 2770, worst of
  3 conditions) 1.28× / 1.32× (best 1.41×; lossy int8-table 1.58–1.71×) vs line 1.5× ⇒ closed. The shipped kernel
  is compute-bound; the gain is only from smaller arrays. Measured on Zen 4 AVX2.
* T036/T039/T106 paper certificate: best time-feasible cell at measured low-bit harshness −0.36 MB (generous corner);
  −2 MB needs the from-scratch penalty at 0.20–0.35× today's ⇒ closed. Weights-counted-once sensitivity: median
  −0.32 MB.
* T041 retention: small-rung/bf16 gains keep a median ≈ 0.13–0.15 at full scale post-QAT (wd0 0.17–0.32;
  Quant-Noise flipped sign); losses are predicted well (0.8–1.4) ⇒ architecture search cancelled; widen rung kill
  lines ≈ 6–8× for gains.
* T103 prefix-support bit mass (slot 43 dump): 0.05–0.12 MB at the pre-registered rarity, 3.4 MB even 50× looser,
  vs line 4 MB ⇒ retrieval basin closed. (Verbatim test tightened after pre-registration; both versions kill.)
* T092 skipped: no per-row in-sample/held-out dump exists (≈ 0.1 GPU-h job would make one).
* Implication: T040 wide low-bit rungs are closed by run time (≈ 1.4× params at a 1.3× kernel). Only an equal-N
  from-scratch int4/2-bit/ternary pair (≈ 6–10 GPU-h, kill if penalty > 0.7× today's) survives, award-scale at most.
* 0.21 core-h (jobs 18859291, 18859339, 18859359). Branch exp/110-ten-pct-gates @ 506c70e.
