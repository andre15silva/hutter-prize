#!/bin/bash
#SBATCH -J hp-110-kern
#SBATCH -p berzelius-cpu
#SBATCH -n 1
#SBATCH -c 4
#SBATCH -t 00:45:00
#SBATCH -o /proj/assert-berzelius/users/x_andaf/hutter-prize-work/runs/110-gates/logs/%x-%j.out
# Slot 110 gate 1: low-bit (ternary / 2-bit) AVX2 kernels vs the shipped int4 MLP path, one pinned core.
#   sbatch -A $HP_ACCOUNT harness/slot110/bench110.sbatch      (env: NS, TOKENS, ROUNDS)
set -uo pipefail
source "${HP_REPO:-/proj/assert-berzelius/users/x_andaf/hutter-prize}/harness/env.sh"
WT=$HP_WORK/wt/110
B=$WT/harness/slot110/bench110
OUT=$HP_WORK/runs/110-gates/kern/$SLURM_JOB_ID; mkdir -p "$OUT"
NS="${NS:-2770 1024}"; TOKENS="${TOKENS:-384}"; ROUNDS="${ROUNDS:-21}"
CPUS=$(taskset -cp $$ | sed 's/.*: //')
expand() { python3 -c "import sys
out=[]
for part in sys.argv[1].split(','):
    a,_,b=part.partition('-'); out+=list(range(int(a),int(b or a)+1))
print(' '.join(map(str,out)))" "$1"; }
LIST=$(expand "$CPUS")
CPU=$(echo $LIST | cut -d' ' -f1)
SIB=$(cat /sys/devices/system/cpu/cpu$CPU/topology/thread_siblings_list)
L3=$(cat /sys/devices/system/cpu/cpu$CPU/cache/index3/shared_cpu_list)
L3SIZE=$(cat /sys/devices/system/cpu/cpu$CPU/cache/index3/size)
SIBL=" $(expand "$SIB") "; L3L=" $(expand "$L3") "
CO=""
for c in $LIST; do
  [[ "$SIBL" == *" $c "* ]] && continue
  [[ "$L3L" == *" $c "* ]] && { CO=$c; break; }
done
{ echo "job=$SLURM_JOB_ID"; echo "node=$(hostname)"; echo "cpu_model=$(lscpu | sed -n 's/^Model name: *//p')";
  echo "allocated=$CPUS"; echo "bench_cpu=$CPU"; echo "smt_siblings=$SIB"; echo "l3_shared=$L3"; echo "l3_size=$L3SIZE";
  echo "cotenant_cpu=${CO:-none}"; echo "bench_sha256=$(sha256sum $B | cut -d' ' -f1)"; echo "src_git=$(git -C $WT rev-parse HEAD)";
  echo "tokens=$TOKENS"; echo "rounds=$ROUNDS"; echo "ns=$NS"; } | tee "$OUT/run.env"
AX="apptainer exec --cleanenv --no-home -B /proj $HP_SIF"
for n in $NS; do taskset -c $CPU $AX $B check $n 8 | tee -a "$OUT/check.txt"; done
grep -q "mismatches=0" "$OUT/check.txt" || { echo "CHECK FAILED"; exit 3; }
L3MIB=$(( $(echo $L3SIZE | tr -dc 0-9) / 1024 * 2 )); [ "$L3MIB" -lt 16 ] && L3MIB=64
for n in $NS; do
  for cond in clean poll cot; do
    pk=0; [ $cond != clean ] && pk=1024
    COPID=""
    if [ $cond = cot ]; then
      if [ -z "$CO" ]; then echo "no co-tenant core sharing L3 in the allocation: skip cot"; continue; fi
      taskset -c $CO $AX $B cotenant $L3MIB & COPID=$!
      sleep 2
    fi
    echo "== N=$n cond=$cond pollute_kib=$pk cotenant=${COPID:+cpu$CO:${L3MIB}MiB} $(date -u +%FT%TZ)"
    taskset -c $CPU $AX $B time $n $TOKENS $ROUNDS $pk all > "$OUT/time_${n}_${cond}.tsv" 2> "$OUT/time_${n}_${cond}.err"
    echo "rc=$?"
    if [ -n "$COPID" ]; then kill $COPID; pkill -f "bench110 cotenant" ; wait $COPID 2>/dev/null; fi
  done
done
python3 $WT/harness/slot110/ana110.py "$OUT" | tee "$OUT/summary.txt"
echo "done $(date -u +%FT%TZ)"
