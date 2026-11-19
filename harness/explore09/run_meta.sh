#!/bin/bash
#SBATCH -J e09-meta3
#SBATCH -A berzelius-2026-259
#SBATCH -p berzelius-cpu
#SBATCH -c 1
#SBATCH --mem=7G
#SBATCH -t 00:40:00
#SBATCH -o /proj/assert-berzelius/users/x_andaf/hutter-prize-work/runs/e09/meta3_%j.out
/proj/assert-berzelius/users/x_andaf/hutter-prize-work/venvs/train-env/.venv/bin/python /proj/assert-berzelius/users/x_andaf/hutter-prize-work/wt/09/harness/explore09/meta_entropy3.py /proj/assert-berzelius/users/x_andaf/hutter-prize-work/data/enwik9
