#!/bin/bash
#SBATCH -J hp-33-slice
#SBATCH -p berzelius-cpu
#SBATCH -n 1
#SBATCH -c 4
#SBATCH -t 02:00:00
#SBATCH -o logs/%x-%j.out
# slice33.sbatch <src root> <dst root> <stride> [phase]: make a rung package and check it against the source loader
set -uo pipefail
source /proj/assert-berzelius/users/x_andaf/hutter-prize/harness/gpu/train_env.sh
L33=${L33:-$HP_WORK/wt/33/harness/slot33}
export TMPDIR=/scratch/local/s33-$SLURM_JOB_ID; mkdir -p $TMPDIR
echo "start $(date -u +%FT%TZ) $(hostname) $*"
t0=$(date +%s)
$HP_PY $L33/slice33.py make "$1" "$2" --stride "$3" --phase "${4:-0}" || exit 1
echo "make wall_s=$(( $(date +%s) - t0 ))"
t0=$(date +%s)
$HP_PY $L33/slice33.py check "$1" "$2" --stride "$3" --phase "${4:-0}" --docs 96 --tmp $TMPDIR/chk; rc=$?
echo "check rc=$rc wall_s=$(( $(date +%s) - t0 ))"
ls -la "$2/pkg" "$2/priors"
rm -rf $TMPDIR
exit $rc
