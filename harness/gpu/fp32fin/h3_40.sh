#!/bin/bash
# Slot 40 (copy of slot 04 qgap/h3.sh, results under runs/40-fp32/$TAG): a list of decomposed evaluations (qeval.py) in one GPU job, resumable (a variant with a result is skipped).
# Bound with  bash harness/gpu/qgap/bind04.sh <slot> qgap/h3.sh <env file>; the env file sets:
#   TAG       directory name: results go to $HP_WORK/runs/04-qgap/$TAG/<variant>/result.json
#   PKGROOT   package root ($HP_WORK/pkg/neif2-c40 | $HP_WORK/pkg/neif2-full)
#   VARIANTS  variant list, relative to harness/gpu/qgap/ (snapshot): lines "<name> | <python statements on c>",
#             applied to chain/00_start_arch.json + window 2048 + out/name; '#' lines are comments. Placeholders:
#             @S@ = shipped strict state, @W@ = shipped de-quantized bf16 state, @Q@ = shipped qrow.npz, @P@ = $PARENT
#   PARENT    optional float parent state (.tch of the bf16 phase)
#   NGPU      ranks (default: all visible GPUs); STAGE copy|link (default copy to node-local disk)
set -x
set -uo pipefail
HPG="${HPG:?run through the launcher}"
source "$HPG/train_env.sh"
JOB="${SLURM_JOB_ID:-manual$$}"
: "${TAG:?}" "${PKGROOT:?}" "${VARIANTS:?}"
STATE="$HP_TRAIN/state/neif2-shipped"
PARENT="${PARENT:-}"
A="$HP_WORK/runs/40-fp32/$TAG"; RUN="$A/jobs/$JOB"
source "$HPG/qgap/lib.sh"
mkdir -p "$RUN/logs"
date -u +%FT%TZ; hostname; nvidia-smi; cat "$HPG/../VERSION" 2>/dev/null
NGPU="${NGPU:-$(nvidia-smi -L 2>/dev/null | grep -c '^GPU')}"; [ "${NGPU:-0}" -ge 1 ] || NGPU=1
LOCAL="/scratch/local/hp-04-$JOB"; mkdir -p "$LOCAL" 2>/dev/null || { LOCAL="/dev/shm/hp-04-$JOB"; mkdir -p "$LOCAL"; }
trap 'rm -rf "$LOCAL"' EXIT
export HP_CACHE_DIR="$LOCAL/cache"
hp_train_env "$LOCAL/pkg"
if [ -n "$PARENT" ] && [ ! -s "$PARENT" ]; then echo "parent $PARENT missing" | tee -a "$RUN/stages.txt"; exit 6; fi
[ -e "$PKGROOT/DONE" ] || { echo "package $PKGROOT has no DONE file" | tee -a "$RUN/stages.txt"; exit 5; }
if [ "${STAGE:-copy}" = copy ]; then
  STAGE_STREAMS=12 hp_stage stage 120m bash "$HPG/stage_pkg.sh" "$PKGROOT" "$LOCAL/pkg" copy \
    || hp_stage stage-link 5m bash "$HPG/stage_pkg.sh" "$PKGROOT" "$LOCAL/pkg" link || exit 5
else
  hp_stage stage-link 5m bash "$HPG/stage_pkg.sh" "$PKGROOT" "$LOCAL/pkg" link || exit 5
fi
cp "$HPG/fp32fin/$VARIANTS" "$RUN/variants.txt"
grep -v '^\s*#' "$HPG/fp32fin/$VARIANTS" | grep -v '^\s*$' | while IFS= read -r line; do
  name="$(echo "${line%%|*}" | xargs)"; stm="${line#*|}"
  stm="${stm//@S@/$STATE/strict.tch}"; stm="${stm//@W@/$STATE/warm_bf16.tch}"; stm="${stm//@Q@/$STATE/qrow.npz}"
  stm="${stm//@P@/$PARENT}"
  O="$A/$name"
  if [ -s "$O/result.json" ]; then echo "skip $name (done)"; continue; fi
  rm -rf "$O.tmp"; mkdir -p "$O.tmp"
  hp_cfg "$HP_T3/chain/00_start_arch.json" "$O.tmp/cfg.json" \
    'c["overrides"]["window_size"]=2048; c["eval"]=True; c["epochs"]=0; c["name"]="q04_'"$name"'"; c["out"]="'"$O.tmp"'"; '"$stm"
  if hp_stage "$name" 60m bash "$HPG/trun.sh" "$NGPU" "$HPG/qgap/qeval.py" "$O.tmp/cfg.json" < /dev/null \
     && [ -s "$O.tmp/result.json" ]; then
    cp "$RUN/logs/$name.log" "$O.tmp/qeval.log"; rm -rf "$O"; mv "$O.tmp" "$O"
  fi
done
"$HP_PY" "$HPG/qgap/h3_table.py" "$A" > "$A/table.tsv" 2> "$RUN/logs/table.log"; cat "$A/table.tsv"
cat "$RUN/stages.txt"
