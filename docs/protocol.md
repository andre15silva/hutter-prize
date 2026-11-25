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

## 7. Watching and steering GPU runs

**Why.** The first rate-aware-scale arms (sg025/sg05/sg1, jobs 18375678/680/682) collapsed in epoch 1 and were caught
at epochs 16–17, which cost 47 GPU-h. The trainer had shown the collapse almost at once. Its `train/log.jsonl` (one record
per 16 steps, about every 50 s) put sg025 next to its reference l1x20 like this:

| step (time) | train loss, nats | size proxy (`rate/weight_symbol_entropy_proxy_B`) |
|---|---|---|
| 64 (≈ 3 min) | 1.275 vs 1.050 | 2.50 vs 4.11 MB |
| 256 (≈ 13 min) | 1.354 vs 1.022 | 1.49 vs 4.23 MB |

A script comparing each run with its reference would have stopped it within 15 minutes, for under 1 GPU-h. Monitoring
here is therefore mostly a cheap deterministic script. Language models only triage alarms, and only the lead and slot
agents make decisions.

**Reference: reactive optimizers.** OPAL (Bai et al., arXiv 2610.33826, `xingjianbai.com/reactive-optimizers`) puts an
LLM agent in the loop:
* the agent rewrites the optimizer's update code (`updater.py`) and its own statistics probe (`analysis.py`) about
  50–200 times per run, while training continues;
* it reports clear gains on untuned, long runs (Goldfish Amharic 83.48 → 81.11 bits/sentence; LightningDiT FID 2.18 → 1.83);
* gains are small on heavily tuned, short recipes (modded-nanogpt), and the authors note a loss of reproducibility.

Our recipe is upstream's tuned chain, our runs are short (20 epochs of ~27 min), and every result must be reproducible
from git. We therefore take OPAL's **signals and decision log**, and make an intervention a **fork at an epoch
boundary**, never a hot edit inside a running process. An OPAL-style per-step optimizer agent is a possible experiment
family of its own. It is not part of the monitoring.

### 7.1 Signals
Read from `train/log.jsonl` (per 16 steps), the train log (`EPOCH`, `rank check`, `STATE saved`, errors), and the
per-epoch milestone `train/milestones/eNNNN/`:

| signal | source | what it catches |
|---|---|---|
| `train/loss`, compared with the reference run at the same step | jsonl | divergence, collapse, a bad init or start state |
| size proxy `rate/weight_symbol_entropy_proxy_B` (and `rate/rate_bits`), compared with the reference | jsonl | size-term runaway (the sg collapse), or a dead size term |
| `rate/scale_grad_norm`, and its ratio to the task-gradient norm when logged | jsonl | an unnormalised or exploding gradient term |
| NaN / inf in any field; `rank check ... -> EQUAL` missing | jsonl, train log | numerical failure; DDP ranks out of sync |
| `steps_per_s` against the arm's own median | jsonl | a slow node or I/O stall (alarm only) |
| log age (no new record for `IDLE_MIN`) | file mtime | a hung trainer (the arm launcher already restarts it) |
| code-occupancy histogram per quantised tensor (share of codes at 0, ±1 … ±qmax) and the share of dead rows | milestone `model.tch`, one CPU pass per epoch | collapse to zero, unused levels, saturation at ±qmax |
| C40 strict evaluation where the arm schedules one | `eval-*/result.json` | the real objective, as a lagging check |

Every arm declares a **reference run** (`WATCH_REF`, a finished arm with the same parent and length, e.g. l1x20 for
sgn1) and its expected direction: "smaller and a little worse" is normal for a larger λ. A brand-new arm with no
reference runs the fixed limits only. An arm that starts damaged by design (pruned or grown from the parent) fires the
generic early gate by construction; it must carry its own pre-registered gates calibrated on its step-0 damage (as slot
28's `gate28.py`) and mark itself with `<arm>/watch/own_gates`, which turns the generic loss-vs-reference rules (hard loss gap, step-64/256/E1 gate, persistent loss gap, weight-entropy proxy ratio) off for it; NaN, idle,
proxy and scale rules stay on. Single-GPU arms print no DDP rank check; mark them `<arm>/watch/single_rank` (or a
file `watch.single_rank` in a parent directory, as slot 33's ladder tree) so the rank-check-missing rule is off.

### 7.2 Who checks, and how often
* **Watcher script** (`harness/gpu/watch/watch.py`, standard library plus numpy; no language model). It runs in two ways:
  * as a sidecar started by the arm launcher next to the trainer, reading the jsonl about every 60 s;
  * as a login-node sweep every 10 min over `$HP_WORK/gpu-queue/*.running`, which covers jobs launched without the sidecar.

  It writes `runs/<arm>/watch/status.json` (latest values and ratios to the reference) and appends events to
  `runs/<arm>/watch/events.jsonl` and to the shared `$HP_WORK/watch/alarms.log`.
* **Early gate.** A tighter rule set applies at steps 64, 256 and at the end of epoch 1 (the sg collapse would have
  tripped all three). Most bad configurations show themselves there, and stopping costs least there.
* **Per epoch.** When `STATE saved` appears, the sidecar runs the occupancy histogram on the milestone (CPU, about 1 min) and
  appends it to `runs/<arm>/watch/occupancy.tsv`.
* **The lead** keeps one background `Monitor` on `alarms.log`, so an alarm wakes the lead within minutes instead of
  at job end. The lead forwards each alarm to the owning slot agent. If that agent is not running, the lead starts a
  **triage subagent** on a cheaper model (Haiku for "summarise the curves against the reference"; Sonnet if a fork
  config is needed). The subagent gets `status.json`, the event, and the last 200 jsonl records. It recommends; it does
  not act. Fable is never used for this.
* **The slot agent** owns the arm's science. It decides soft alarms, and it proposes forks to the lead, who submits
  them, as with all GPU jobs (§5).

### 7.3 Interventions and guardrails
| level | trigger (defaults; an arm may tighten them in its env) | action | who decides |
|---|---|---|---|
| **hard stop** | NaN / inf; ranks unequal; loss > reference + 0.15 nats at the same step after step 64; size proxy < 0.6 × or > 1.5 × reference; `scale_grad_norm` > 10 × its step-64 value | the watcher runs `scancel` on the arm's own job and records it (milestones are kept, so nothing is lost) | automatic |
| **graceful stop** | a soft alarm still standing after its persistence window (loss > reference + 0.05 nats for 3 epochs, or occupancy at 0 above 90 % in any large tensor) | `touch train/STOP`: the trainer stops at the next epoch end | slot agent or lead |
| **rollback / fork** | a stopped arm whose cause is understood | a new arm `<arm>.fN` started from milestone `eK` with **one** changed knob (learning-rate multiplier, λ, a normalisation or bug fix) | slot agent proposes, lead submits |
| **continue** | anything else | none; the alarm is acknowledged in the event log | slot agent |

Guardrails:
1. **No in-place edits.** A running process is never given a new configuration or new code. Changing a knob always
   means a new arm directory, a new config and a new resume signature, so every result maps to exactly one config
   history.
2. **One knob per fork.** Each fork names the trigger it answers. An arm has at most two forks. After that the arm is
   closed, and a new design is a new arm.
3. **Pre-registration.** Before a fork is submitted, its log entry (§7.4) states the hypothesis, the expected curve,
   and the kill line.
4. **Budget.** Each fork is charged to the arm in `docs/compute.md`, and so is the abandoned part of its parent (as
   "stopped at eK, X GPU-h"). Hard stops count too.
5. **Honest selection.** Every fork's final number is reported, not only the best one. Run-to-run noise on our 20-epoch
   arms is about 0.0005 bits/token (l2x40 vs the l*x20 frontier). A forked result counts as a gain only if it beats
   its unforked control by more than twice that, or if it is reproduced.
6. **Watcher bugs fail safe.** The watcher may only `scancel` jobs whose launcher registered it (the arm writes
   `watch/owner`). It never cancels other agents' jobs (§5). A new rule runs in alarm-only mode on one arm before it
   may stop jobs.

### 7.4 Logging
* **Machine record.** `runs/<arm>/watch/events.jsonl` has one line per alarm or action: UTC time, job, step, epoch,
  rule, observed value, reference value, threshold, action, and actor (`watcher`, `slot NN`, `lead`). Forks append
  `{"fork_of": "<arm>", "from": "eK", "cfg_diff": {...}}` to the child's `watch/lineage.json`.
* **`board/log.md`.** One entry per intervention (not per alarm), in this template:
  ```
  ## <UTC> — slot NN — INTERVENTION <arm>: <hard stop | graceful stop | fork | continue>
  * Trigger: <rule> at step S / epoch E: <signal> = <value> vs reference <ref arm> <value> (threshold <t>). Evidence: runs/<arm>/watch/events.jsonl
  * Action: <scancel job | STOP | fork <arm>.fN from eK, cfg diff {...}, job J>. Decided by: <watcher | slot NN | lead>.
  * Cost: <GPU-h spent on the abandoned part>; pre-registered expectation and kill line for the fork: <...>.
  ```
* **Results.** Scoreboard and `attempts.tsv` ids carry the lineage: `qat20-sgn1.f1` plus a variant note
  `from sgn1@e3, lr×0.5`. A forked arm is never reported under its parent's name.
* **Reproduction.** The forked arm's directory holds its own config, its start milestone path and checksum, and
  `lineage.json`. Re-running it needs only the parent's milestone, which is kept until the result is on the scoreboard.
