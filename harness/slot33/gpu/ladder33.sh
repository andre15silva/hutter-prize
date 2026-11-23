#!/bin/bash
# Slot 33: one GPU job of the ladder = a sequence of steps (env STEPS, space separated), run by the bound launcher
# (bind33.sh) with HPG / L33 = snapshots of harness/gpu and harness/slot33.
#   tput                      throughput test (runs/33-ladder/tput/set-*.txt)
#   sweep                     learning-rate sweep (plan33.py sweep)
#   pick                      lr.json from the sweep (pre-registered rule in plan33.py)
#   pickwait:<min>            retry pick every minute up to <min> (sweep arms may be finishing in another job)
#   waitlr:<min>              wait up to <min> minutes for lr.json (written by another job's pick)
#   trunk:<rung>:<d1,d2,..>   from-scratch constant-LR trunks (tied design t2 gets its tied random init here)
#   cool:<rung>:<d1,..>       cooldown branches from the trunk milestones that exist
#   ft:<rung>                 prep (widen / Fisher + prune / tie average / eval0 of every init) + calibration arms
# Env: STEPS, PKGS (packages to stage: names of $HP_WORK/pkg/s33-<name>, e.g. "k40 k10"), PER_GPU, STOP_MARGIN.
set -uo pipefail
HPG="${HPG:?run through the bound launcher}"; L33="${L33:?}"
source "$HPG/train_env.sh"
JOB="${SLURM_JOB_ID:-manual$$}"
export RUN="$HP_WORK/runs/33-ladder/jobs/$JOB"; mkdir -p "$RUN/logs"
hp_t_end() {
  local E=""
  if [ -n "${SLURM_JOB_ID:-}" ]; then E="$(squeue -h -j "$SLURM_JOB_ID" -o %e 2>/dev/null | head -1)"; [ -n "$E" ] && E="$(date -d "$E" +%s 2>/dev/null || true)"; fi
  [ -n "$E" ] && echo "$E" || echo $(( $(date +%s) + ${HP_SLOT_HOURS:-2} * 3600 ))
}
export T_END="$(hp_t_end)"
date -u +%FT%TZ; hostname; nvidia-smi --query-gpu=index,name,memory.total --format=csv; cat "$HPG/../VERSION" 2>/dev/null
echo "job $JOB steps [$STEPS] pkgs [${PKGS:-}] ends $(date -u -d "@$T_END" +%FT%TZ)" | tee -a "$RUN/stages.txt"
export LOCAL="/scratch/local/hp-33-$JOB"; mkdir -p "$LOCAL" 2>/dev/null || { LOCAL="/dev/shm/hp-33-$JOB"; mkdir -p "$LOCAL"; }
trap 'rm -rf "$LOCAL"' EXIT
hp_train_env "$LOCAL/pkg"
# ladder batch: one micro-batch of 2^17 positions per optimizer step on one GPU (the loader's minimum: it must hold
# the longest document, 131,038 rows); the full model uses 2^20 per step on 4 GPUs
export TFT_OPTIMIZER_BATCH_TOKENS="${OPT_BATCH:-131072}" TFT_MICRO_BATCH_TOKENS="${MICRO_BATCH:-131072}"
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 NUMEXPR_NUM_THREADS=2
for p in ${PKGS:-k10}; do
  t0=$(date +%s)
  STAGE_STREAMS=8 bash "$HPG/stage_pkg.sh" "$HP_WORK/pkg/s33-$p" "$LOCAL/$p" copy > "$RUN/logs/stage-$p.log" 2>&1 \
    || { echo "staging $p failed" | tee -a "$RUN/stages.txt"; tail "$RUN/logs/stage-$p.log"; exit 5; }
  echo "STAGE $p wall_s=$(( $(date +%s) - t0 ))" | tee -a "$RUN/stages.txt"
done
nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader,nounits -l 15 > "$RUN/logs/gpu.csv" 2>/dev/null & SMI=$!
P33="$HP_PY $L33/plan33.py"
left() { echo $(( T_END - $(date +%s) )); }

prep_ft() {   # prep_ft <rung>: init files of the calibration arms from the rung parent (idempotent)
  local rung=$1 js par I dm geom lr pk
  js="$($P33 paths "$rung")" || return 1
  par=$(echo "$js" | "$HP_PY" -c 'import json,sys;print(json.load(sys.stdin)["parent"])')
  I=$(echo "$js" | "$HP_PY" -c 'import json,sys;print(json.load(sys.stdin)["init"])')
  dm=$(echo "$js" | "$HP_PY" -c 'import json,sys;print(json.load(sys.stdin)["d_mlp"])')
  geom=$(echo "$js" | "$HP_PY" -c 'import json,sys;print(json.load(sys.stdin)["geom"])')
  pk="$LOCAL/$rung"
  [ -s "$par" ] || { echo "PREP $rung: no parent $par" | tee -a "$RUN/stages.txt"; return 1; }
  mkdir -p "$I"
  if [ -s "$I/PREP.LOCK" ] && [ "$(cat "$I/PREP.LOCK")" != "$JOB" ] && squeue -h -j "$(cat "$I/PREP.LOCK")" -t RUNNING 2>/dev/null | grep -q .; then
    if [ ! -e "$I/PREP.DONE" ]; then echo "PREP $rung: being prepared by job $(cat "$I/PREP.LOCK")" | tee -a "$RUN/stages.txt"; return 1; fi
  fi
  [ -e "$I/PREP.DONE" ] && { echo "PREP $rung already done" >> "$RUN/stages.txt"; return 0; }
  echo "$JOB" > "$I/PREP.LOCK"
  local R="$HP_PY $L33/growth/mlp_resize.py"
  local d15=$(( dm * 3 / 2 )) d075=$(( dm * 3 / 4 )) d05=$(( dm / 2 ))
  [ -s "$I/w15.tch" ] || { $R widen "$par" "$I/w15.tmp" --d-new $d15 --seed 5 --init random --scale 1 --meta "$I/w15.json" > "$I/w15.log" 2>&1 && mv "$I/w15.tmp" "$I/w15.tch"; }
  [ -s "$I/w15b.tch" ] || { $R widen "$par" "$I/w15b.tmp" --d-new $d15 --seed 6 --init random --scale 1 --meta "$I/w15b.json" > "$I/w15b.log" 2>&1 && mv "$I/w15b.tmp" "$I/w15b.tch"; }
  if [ ! -s "$I/fisher.npz" ]; then
    "$HP_PY" "$L33/rung.py" mk "$I/fisher.json" --geom "$geom" --name s33_fisher --out "$I/fisher.npz" --init "$par" \
      --set 'c["n_micro"]=128; c["positions"]=32768'
    ( export PKG="$pk" TFT_DATA_DIR="$pk" PK_DUMP_DIR="$pk" CUDA_VISIBLE_DEVICES=0 HP_PORT=$(( 20000 + JOB % 1000 * 32 + 31 ));
      timeout 40m bash "$HPG/trun.sh" 1 "$L33/growth/fisher_units.py" "$I/fisher.json" ) > "$I/fisher.log" 2>&1
  fi
  [ -s "$I/fisher.npz" ] || { echo "PREP $rung: Fisher failed" | tee -a "$RUN/stages.txt"; tail -5 "$I/fisher.log"; return 1; }
  for x in "p075 $d075" "p05 $d05"; do set -- $x
    [ -s "$I/$1.tch" ] || { $R prune "$par" "$I/$1.tmp" --d-new $2 --saliency "$I/fisher.npz" --meta "$I/$1.json" > "$I/$1.log" 2>&1 && mv "$I/$1.tmp" "$I/$1.tch"; }
  done
  [ -s "$I/tavg.tch" ] || { "$HP_PY" "$L33/tie33.py" init "$par" "$I/tavg.tmp" --layout T2 > "$I/tavg.log" 2>&1 && mv "$I/tavg.tmp" "$I/tavg.tch" && mv "$I/tavg.tmp.json" "$I/tavg.json"; }
  for f in w15 p075 p05; do $R check "$par" "$I/$f.tch" --meta "$I/$f.json" > "$I/$f.check.json" 2>&1 || echo "PREP $rung: check $f FAILED" | tee -a "$RUN/stages.txt"; done
  # eval0 of every start state (bf16, full in-sample eval of the rung package)
  local f mm
  for f in parent w15 p075 p05 tavg; do
    [ -s "$I/eval0-$f/result.json" ] && continue
    case $f in parent) src="$par"; mm=1 ;; w15) src="$I/w15.tch"; mm=1.5 ;; p075) src="$I/p075.tch"; mm=0.75 ;; p05) src="$I/p05.tch"; mm=0.5 ;; tavg) src="$I/tavg.tch"; mm=1 ;; esac
    "$HP_PY" "$L33/rung.py" mk "$I/eval0-$f.json" --geom "$geom" --mlp-mult $mm --name s33_eval0_$f --out "$I/eval0-$f" --init "$src" --epochs 0 \
      --set 'c["eval"]=True; c["phase"]="bf16"; c.pop("rewarm", None)'
    ( export PKG="$pk" TFT_DATA_DIR="$pk" PK_DUMP_DIR="$pk" CUDA_VISIBLE_DEVICES=0 HP_PORT=$(( 20000 + JOB % 1000 * 32 + 30 ));
      timeout 30m bash "$HPG/trun.sh" 1 rx3a.py "$I/eval0-$f.json" ) > "$I/eval0-$f.log" 2>&1
    grep -h '"bits_per_tok"' "$I/eval0-$f/result.json" 2>/dev/null | head -1 | sed "s|^|PREP $rung eval0 $f |" | tee -a "$RUN/stages.txt"
  done
  for f in w15 p075 p05 tavg; do [ -s "$I/$f.tch" ] || { echo "PREP $rung: $f missing" | tee -a "$RUN/stages.txt"; return 1; }; done
  touch "$I/PREP.DONE"
  echo "PREP $rung done" | tee -a "$RUN/stages.txt"
}

# arms per GPU by rung (peak memory: three d-60 arms do not fit in 40 GB): k10/k20 2, k40 3; sweep 2
pergpu() { case "$1" in k40) echo "${PER_GPU_K40:-3}" ;; k20) echo "${PER_GPU_K20:-2}" ;; *) echo "${PER_GPU_K10:-2}" ;; esac; }
for st in $STEPS; do
  [ "$(left)" -gt 1200 ] || { echo "no time left for $st" | tee -a "$RUN/stages.txt"; break; }
  IFS=: read -r kind a b <<< "$st"
  case "$kind" in
    tput)
      for s in solo:1 x4:4; do SET="$HP_WORK/runs/33-ladder/tput/set-${s%%:*}.txt" PER_GPU="${s##*:}" bash "$L33/gpu/multi33.sh"; done ;;
    sweep)
      S=$($P33 sweep) && SET="$S" PER_GPU=$(pergpu k10) bash "$L33/gpu/multi33.sh" ;;
    pick)
      $P33 pick 2>&1 | tee -a "$RUN/stages.txt" ;;
    pickwait)   # pickwait:<min>: retry 'pick' every minute (other jobs may still be finishing sweep arms)
      n=0; until [ -s "$HP_WORK/runs/33-ladder/lr.json" ] || $P33 pick >> "$RUN/logs/pick.log" 2>&1 || [ $n -ge ${a:-60} ]; do sleep 60; n=$(( n + 1 )); done
      [ -s "$HP_WORK/runs/33-ladder/lr.json" ] && cat "$HP_WORK/runs/33-ladder/lr.json" | tee -a "$RUN/stages.txt" ;;
    waitlr)
      n=0; until [ -s "$HP_WORK/runs/33-ladder/lr.json" ] || [ $n -ge $(( ${a:-60} * 2 )) ]; do sleep 30; n=$(( n + 1 )); done
      [ -s "$HP_WORK/runs/33-ladder/lr.json" ] || { echo "no lr.json after $a min" | tee -a "$RUN/stages.txt"; break; } ;;
    trunk)
      S=$($P33 trunk "$a" ${b//,/ }) || { echo "plan trunk $a failed" | tee -a "$RUN/stages.txt"; continue; }
      if [[ ",$b," == *",t2,"* ]]; then
        T2="$HP_WORK/runs/33-ladder/$a/scratch/t2"; mkdir -p "$T2/init"
        [ -s "$T2/init/tied_scratch.tch" ] || "$HP_PY" "$L33/tie33.py" scratch "$T2/cfg.src.json" "$T2/init/tied_scratch.tch" --layout T2 --seed 1 \
          > "$T2/init/tied_scratch.log" 2>&1 || { echo "tied scratch init failed" | tee -a "$RUN/stages.txt"; tail -3 "$T2/init/tied_scratch.log"; }
      fi
      SET="$S" PER_GPU=$(pergpu "$a") bash "$L33/gpu/multi33.sh" ;;
    cool)
      S=$($P33 cool "$a" ${b//,/ }) && SET="$S" PER_GPU=$(pergpu "$a") bash "$L33/gpu/multi33.sh" ;;
    ft)         # ft:<rung>[:<lr>]  (an lr makes the diagnostic variant <rung>/ftlr<lr>, tielr<lr>; same inits)
      prep_ft "$a" && S=$($P33 ft "$a" ${b:-}) && SET="$S" PER_GPU=$(pergpu "$a") bash "$L33/gpu/multi33.sh" ;;
    waitprep)   # waitprep:<rung>:<min>: wait until another job has prepared the rung's fine-tune inits
      n=0; until [ -e "$HP_WORK/runs/33-ladder/$a/ft/init/PREP.DONE" ] || [ $n -ge $(( ${b:-60} * 2 )) ]; do sleep 30; n=$(( n + 1 )); done ;;
    prof)       # prof:<rung>:<geom>: profile fwd+bwd of one rung model (prof33.py), eager and compiled
      "$HP_PY" "$L33/rung.py" mk "$RUN/prof-$b.json" --geom "$b" --name s33_prof --out "$RUN/prof-$b"
      ( export PKG="$LOCAL/$a" TFT_DATA_DIR="$LOCAL/$a" PK_DUMP_DIR="$LOCAL/$a" CUDA_VISIBLE_DEVICES=0; cd "$HP_T3/tree" && \
        timeout 20m "$HP_PY" "$L33/prof33.py" "$RUN/prof-$b.json" 12 ) > "$RUN/logs/prof-$a-$b.log" 2>&1
      grep -h "per micro-batch" "$RUN/logs/prof-$a-$b.log" | tee -a "$RUN/stages.txt" ;;
    *) echo "unknown step $st" | tee -a "$RUN/stages.txt" ;;
  esac
done
kill "$SMI" 2>/dev/null
echo "job $JOB finished $(date -u +%FT%TZ)" | tee -a "$RUN/stages.txt"
cat "$RUN/stages.txt"
