#!/bin/bash
#SBATCH -J hp11-lines
#SBATCH -p berzelius-cpu
#SBATCH -c 1
#SBATCH -t 01:00:00
/proj/assert-berzelius/users/x_andaf/hutter-prize-work/venvs/train-env/.venv/bin/python -I /proj/assert-berzelius/users/x_andaf/hutter-prize-work/wt/11/harness/explore11/line_costs.py /proj/assert-berzelius/users/x_andaf/hutter-prize-work/upstream/cmix-neif-2.0/dictionary/english.dic /proj/assert-berzelius/users/x_andaf/hutter-prize-work/runs/03-anatomy/bed/censpruef_strom.bin /proj/assert-berzelius/users/x_andaf/hutter-prize-work/runs/09-dump10/09-dump/l1_dump.bin 15523914 /proj/assert-berzelius/users/x_andaf/hutter-prize-work/runs/11/line_costs.tsv
