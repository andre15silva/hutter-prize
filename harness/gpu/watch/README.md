# GPU run watcher (docs/protocol.md section 7)

Deterministic, no language model. `watch.py` is Python 3.6 standard library only (runs on the login node).
`occupancy.py` needs the train venv (`$HP_WORK/venvs/train-env/.venv/bin/python`).

    watch.py check   <arm_dir> [--ref <ref_arm_dir>] [--mode alarm|enforce] [--max-step N]
    watch.py sweep   [--root $HP_WORK/runs]        # every arm with a watch/ref file and a log.jsonl younger than 2 h
    watch.py sidecar <arm_dir> --ref <ref> --interval 60   # exits when log.jsonl is idle for 30 min

`<arm_dir>` holds `train/log.jsonl`, `jobs/*/logs/train-*.log`, `train/milestones/`. The reference is read from
`--ref` or `<arm>/watch/ref` (one line: the reference arm dir). Reference values are linearly interpolated at the
arm's step; loss and size proxy are averaged over the last `WATCH_SMOOTH`=3 records.

Output in `<arm>/watch/`: `status.json` (latest values, ratios, alarms, thresholds), `events.jsonl` (new events only;
same rule is not re-raised at the same step, nor within `WATCH_REPEAT_STEPS`=544 steps), and the shared
`$HP_WORK/watch/alarms.log` (one line per event; the lead's Monitor tails it). Event fields: utc, job, step, epoch,
rule, level, observed, reference, threshold, action, actor. Exit code of `check` is 2 when a hard alarm stands.

`--max-step N` replays the history up to step N (every 4th record) and writes to `<arm>/watch/replay/` only; it never
touches alarms.log or cancels anything.

## Modes
* `alarm` (default, the only mode in use): never cancels.
* `enforce`: a hard alarm runs `scancel` on the job ids listed in `<arm>/watch/owner` (whitespace separated), and
  nothing else; without an `owner` file it refuses. A new rule must run in alarm mode on one arm first (guardrail 6).

## Rules (defaults = section 7.3; override with `WATCH_<NAME>`)
Hard: `nan_inf`; `rank_unequal`; `loss_vs_ref` (> ref + `LOSS_HARD`=0.15 after step `LOSS_AFTER`=64);
`proxy_ratio` (outside [`PROXY_LO`=0.6, `PROXY_HI`=1.5] x ref); `scale_grad_blowup` (> `SCALEGRAD_X`=10 x its step-64
value). Early gate at steps 64, 256 and the first record of epoch 1, hard, tighter: loss > ref + `EARLY_LOSS`=0.10,
proxy ratio outside [`EARLY_PROXY_LO`=0.75, `EARLY_PROXY_HI`=1.33].
Soft: `loss_persist` (> ref + `LOSS_SOFT`=0.05 at each of the last `LOSS_SOFT_EPOCHS`=3 epoch starts);
`occupancy_zero` (share_0 > `OCC0`=0.9 in a tensor with >= `OCC_MIN_ELEMS`=1e6 weights, from the newest
`watch/occupancy-eNNNN.tsv`); `slow` (steps/s < `SPS_FRAC`=0.5 x median); `idle` (no log record for `IDLE_MIN`=20 min,
live arms only, not with a `DONE` file); `rank_check_missing` (no rank check line by step 2000).
Graceful stop (`touch train/STOP`) is not automated: it is decided by the slot agent or lead.
Without a reference only nan_inf, rank, scale_grad, slow, idle and occupancy rules run.

## Occupancy
    $HP_WORK/venvs/train-env/.venv/bin/python occupancy.py <milestone_dir|model.tch> [--out f.tsv]
TSV per quantised tensor: share of codes at 0, +-1 ... +-qmax, and share of all-zero rows. Codes are derived as
clamp(round(weight / scale), -qrow, qrow) from `<m>.weight`, `<m>.quantize_weight.scale` and `.qrow` (default 7), as in
qgap/qeval.py (not verified bit-exact against the trainer's forward). The sidecar runs it per `STATE saved epoch n`
when `WATCH_OCC_PY` is set to the venv python (`WATCH_OCCUPANCY=0` disables).
