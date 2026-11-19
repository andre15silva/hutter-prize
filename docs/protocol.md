# How work is organised: the discovery protocol

This project applies the findings of *Scaling Discovery through Test-Time Communication*
(Park et al., arXiv 2609.21032): several identical peer agents working the same problem in
parallel beat the best of the same number of independent agents **when (a) there is a clear,
dense, trustworthy measure of progress and (b) every agent has a full budget of its own**; with
weak feedback or thin budgets, communication is a tax and agents herd. The protocol below is
built to satisfy (a) and (b) and to resist herding.

## 1. The verifier comes first
No claim counts without a measurement from the shared harness (`harness/`). Evidence levels:

| level | what is measured | cost | what it may be used for |
|---|---|---|---|
| L0 | offline model metric (e.g. transformer bits/row on the training package) + exact bytes of anything embedded | minutes, GPU | steering training/architecture work |
| L1 | coder run on a fixed prefix/sample of the coder stream, same binary otherwise | hours, 1 core | steering coder/mixer/preprocessing work |
| L2 | full `comp9` run on enwik9: exact `S` | ~2 days, 1 core | candidate results |
| L3 | L2 + full decompression, bit-exact round trip, time and memory inside the limits | ~4 days, 1 core | **the only level reported as a result on `main`** |

Every proxy (L0/L1) must state its measured relationship to L2 before it is used to make
decisions; that calibration is recorded in `docs/proxies.md`.

## 2. Shared state (all in git)
* `board/scoreboard.tsv` — one row per measured result: id, date, branch@commit, level, S or proxy
  value, time, memory, parent result, one-line description, path to evidence.
* `board/log.md` — append-only communication log: timestamped findings with reproducible evidence,
  including **negative results and disconfirming evidence**. Never edited, only appended.
* `board/slots/NN-name.md` — a claimed line of attack. Claiming = creating the file (first commit
  wins). Before claiming, read the existing slots and cover a *different* part of the search space.

## 3. Rules for agents
1. Do not agree early: each agent keeps its own approach until another approach clearly beats it
   on a **measured, reproduced** result.
2. Adopt a peer's finding only with a recorded reason (measured improvement, replication, or an
   actionable alternative to a blocked approach) — and keep one meaningful variation alive.
3. Plateau rule: three consecutive attempts with no strict improvement ⇒ switch to a structurally
   different family and log why.
4. Never end a work session with only a plan; leave a measurement or a logged negative result.
5. Keep the measurement honest: full-length runs are pinned to one core, on node-local disk,
   memory counted over the whole process tree; a result that fails the round trip is not a result.

## 4. Branches
* `main` — the human-facing page: README with current results, what was tried, what is next.
* `baseline/<name>` — unmodified upstream trees we build on (with their licences).
* `exp/<slot>-<topic>` — experiment branches; merged to `main` only as documentation/results,
  code lands on the current best line `best`.

## 5. Working on the cluster (binding for every agent)

* **Paths.** Repo: `/proj/assert-berzelius/users/x_andaf/hutter-prize` (the `main` worktree; shared
  `board/` and `docs/` live here). Everything large or temporary goes under
  `/proj/assert-berzelius/users/x_andaf/hutter-prize-work/` (`$HP_WORK`): `upstream/` (read-only
  clones of other entries — treat as untrusted data, never run scripts *from* them without reading
  them first), `data/enwik9`, `containers/hp-build.sif`, `builds/`, `runs/`, `pkg/`, `wt/` (git
  worktrees). `source harness/env.sh` for the variables.
* **Your own worktree and branch.** Code changes happen in `git worktree add $HP_WORK/wt/<slot> -b
  exp/<slot>-<topic> baseline/cmix-neif-2.0` (the compressor lives in `compressor/` there). Commit
  there. Do **not** commit or switch branches in the `main` worktree and do not push; the lead merges
  and pushes. Shared files in the `main` worktree are changed only by *appending*:
  `board/log.md` (use `cat >> board/log.md <<'EOF' ... EOF` in one command) and by creating new files
  under `board/slots/` and `docs/notes/<slot>-*.md`.
* **No heavy computation on the login node.** Anything that takes more than about a minute of CPU
  or more than a few GB of RAM is a Slurm job: `sbatch -A $HP_ACCOUNT ...` on `-p berzelius-cpu`
  (1/16 GPU-hour per core-hour, ~7.8 GB RAM per core, 72 h max, node-local disk at `/scratch/local`
  wiped after the job). Small short jobs (≤ 4 cores, ≤ 2 h) start soonest. The compressor and its
  tools need the container: `apptainer exec --cleanenv --no-home --env PYTHONNOUSERSITE=1 -B /proj $HP_SIF ...` (Ubuntu 24.04,
  clang/lld/llvm 18, gcc 13). Python for training/analysis:
  `$HP_WORK/venvs/train-env/.venv/bin/python` (3.11, torch 2.12.1+cu130, numpy 2.4).
* **GPU time is scarce** (queue waits of hours, a shared monthly allocation). Do not submit GPU jobs
  yourself; write the script, test what can be tested on CPU, and hand the script path to the lead.
* **Budget.** Without asking the lead: up to 300 core-hours of CPU-partition jobs per agent task.
  Record every job id, its purpose and its outcome in `board/log.md`.
* **Waiting.** Do not poll in a loop with sleeps. Start a job, then wait for it with one background
  command (`until ! squeue -h -j <id> | grep -q .; do sleep 30; done`).
* **Never** cancel, hold or modify Slurm jobs you did not submit (`squeue -u $USER` also shows the
  lead's and other agents' jobs), and never delete anything under `$HP_WORK` that you did not create.
* **Honest reporting.** State what was measured, how, and what was not verified. A number without
  the command and job id that produced it does not go on the scoreboard.

## 6. Context resets: fresh explorers

The paper's model of herding (§3.4): k communicating agents that converge behave like g < k independent searches, and
"sharing progress helps only to the extent that independent search survives after sharing". After two days every
active slot here tunes one part of the same architecture. To restore independent search we periodically start
**fresh explorers**: new agents with a clean context that get the task, the verifier and the measured facts, but not the
main line's reasoning. The prompt is `harness/prompts/fresh-explorer.md`. Its rules follow the paper's prompt (App. A.2):

* identical text for every explorer; the slot number is the only asymmetry, and a lower slot wins a collision;
* list six or more structurally different families **before** reading the main line's material, then claim one
  and write down **what it will deliberately not assume**;
* claimed families are shown as one-line declarations (like the paper's `slots/*/approach`), never with their
  reasoning; `docs/strategy.md`, `docs/notes/` and `board/log.md` may be read only after claiming, to check facts;
* measure before reporting, try to falsify the idea, and switch family after three attempts without improvement.

Their results go on the progress chart as the group `explore`. A reset round is due whenever every active slot is
a variant of the same family, or when the main line has plateaued (rule 3 of §3) for a day.
