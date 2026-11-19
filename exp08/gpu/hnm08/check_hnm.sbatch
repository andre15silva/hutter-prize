#!/bin/bash
#SBATCH -J hp08-hnmchk
#SBATCH -p berzelius-cpu
#SBATCH -n 1
#SBATCH -c 4
#SBATCH -t 00:30:00
#SBATCH -o /proj/assert-berzelius/users/x_andaf/hutter-prize-work/wt/08/exp08/logs/%x-%j.out
set -uo pipefail
D=/proj/assert-berzelius/users/x_andaf/hutter-prize-work/wt/08/exp08/gpu
source $D/train_env.sh
hp_train_env /scratch/local/pkgdummy 2>/dev/null || true
cd $HP_T3/tree
"$HP_PY" -c "import ast; ast.parse(open('$D/hnm08/rx7q_hnm.py').read()); print('wrapper parses')"
"$HP_PY" $D/hnm08/hnm08.py check /scratch/local/hnmchk --k 65536 --d 16
