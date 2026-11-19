#!/bin/bash
#SBATCH -J hp08-tiechk
#SBATCH -p berzelius-cpu
#SBATCH -n 1
#SBATCH -c 4
#SBATCH -t 00:40:00
#SBATCH -o /proj/assert-berzelius/users/x_andaf/hutter-prize-work/wt/08/exp08/logs/%x-%j.out
set -uo pipefail
D=/proj/assert-berzelius/users/x_andaf/hutter-prize-work/wt/08/exp08/gpu
source $D/train_env.sh
hp_train_env /scratch/local/pkgdummy 2>/dev/null || true
cd $HP_T3/tree
"$HP_PY" -c "import ast,sys; ast.parse(open('$D/tie08/rx7q_tie.py').read()); print('wrapper parses')"
bash -n $D/tie08/arm08.sh && echo "arm08 syntax ok"
"$HP_PY" $D/tie08/tie08.py check /scratch/local/tie08chk
