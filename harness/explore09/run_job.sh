#!/bin/bash
#SBATCH -J e09-bot
#SBATCH -A berzelius-2026-259
#SBATCH -p berzelius-cpu
#SBATCH -c 2
#SBATCH --mem=14G
#SBATCH -t 00:40:00
#SBATCH -o /proj/assert-berzelius/users/x_andaf/hutter-prize-work/runs/e09/bot_%j.out
/proj/assert-berzelius/users/x_andaf/hutter-prize-work/venvs/train-env/.venv/bin/python /proj/assert-berzelius/users/x_andaf/hutter-prize-work/wt/09/harness/explore09/bot_families.py /proj/assert-berzelius/users/x_andaf/hutter-prize-work/data/enwik9
