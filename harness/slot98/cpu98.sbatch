#!/bin/bash
#SBATCH -A berzelius-2026-371
#SBATCH -J hp98-gate
#SBATCH -p berzelius-cpu
#SBATCH -n 1
#SBATCH -c 12
#SBATCH -t 02:30:00
#SBATCH -o /proj/assert-berzelius/users/x_andaf/hutter-prize-work/runs/98-gate/logs/cpu98-%j.out
# cpu98.sbatch <out dir> [ctokens etokens nbytesworkers]: slot 98 CPU screen on b80w_fin
#   1. stats98.py --phase prep  (gate input covariances, SVD energy, all variants -> variants.npz)
#   2. bytes98.py workers (exact NP2 bytes per variant, in the background inside this job) + stats98.py --phase eval
set -euo pipefail
OUT="${1:?out dir}"; CT="${2:-60000}"; ET="${3:-100000}"; NW="${4:-4}"
source /proj/assert-berzelius/users/x_andaf/hutter-prize/harness/gpu/train_env.sh
hp_train_env $HP_RUNS/s31/pkg
TH=$(( ${SLURM_CPUS_PER_TASK:-12} - NW ))
export OMP_NUM_THREADS=$TH MKL_NUM_THREADS=$TH
H=/proj/assert-berzelius/users/x_andaf/hutter-prize-work/wt/98/harness/slot98
B=$HP_RUNS/80-bundle/b80w_fin
mkdir -p "$OUT"
cd $HP_T3/tree
COMMON=(--cfg $B/export/work/cfg.json --state $B/train/milestones/e0001/model.tch
        --qrow $HP_RUNS/04-qgap/full/arms/b80w/init/mixed_q7.npz --out "$OUT" --threads $TH)
if [ ! -s "$OUT/variants.npz" ]; then
  $HP_PY $H/stats98.py --phase prep "${COMMON[@]}" --ctokens $CT ${PREP_ARGS:-} 2>&1 | grep --line-buffered -v -i -E "warning|raw_cnt"
fi
VS=$($HP_PY -c 'import json,sys; m=json.load(open(sys.argv[1]))["meta"]["variants"]; print(" ".join(["base"]+[v for v,i in m.items() if i.get("kind")=="requant"]))' "$OUT/prep.json")
[ -n "${BVARS:-}" ] && VS="$BVARS"   # debug: a subset of the byte variants
read -ra VA <<< "$VS"
pids=()
for ((w=0; w<NW; w++)); do
  sub=()
  for ((i=w; i<${#VA[@]}; i+=NW)); do sub+=("${VA[$i]}"); done
  OMP_NUM_THREADS=1 $HP_PY $H/bytes98.py "$OUT/variants.npz" $B/export/work/v5.c5 "$OUT/bytes.jsonl" "${sub[@]}" \
    > "$OUT/bytes-w$w.log" 2>&1 &
  pids+=($!)
done
$HP_PY $H/stats98.py --phase eval "${COMMON[@]}" --etokens $ET 2>&1 | grep --line-buffered -v -i -E "warning|raw_cnt"
for p in "${pids[@]}"; do wait $p || echo "bytes worker $p failed"; done
echo "bytes:"; cat "$OUT/bytes.jsonl"
