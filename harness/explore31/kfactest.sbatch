#!/bin/bash
#SBATCH -J hp31-kft
#SBATCH -p berzelius-cpu
#SBATCH -n 1
#SBATCH -c 8
#SBATCH -t 00:30:00
#SBATCH -o /proj/assert-berzelius/users/x_andaf/hutter-prize-work/runs/s31/kfactest-%j.out
source /proj/assert-berzelius/users/x_andaf/hutter-prize/harness/gpu/train_env.sh
hp_train_env $HP_RUNS/s31/pkg
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
S=$HP_RUNS/s31/p2l2x20/state
cd $HP_T3/tree
G=$HP_WORK/wt/31/harness/explore31/grad31.py
A="--state $S/strict.tch --qrow $S/qrow.npz --cfg $S/arch.json --mode mid --threads 4 --tokens-per-shard 3000 --kfac"
$HP_PY $G $A --ckpt-above 0 --out $HP_RUNS/s31/test/kf_ck.pt 2>&1 | grep --line-buffered -v Warn | grep --line-buffered "times\|done\|Error\|error" &
$HP_PY $G $A --ckpt-above 1000000 --out $HP_RUNS/s31/test/kf_nock.pt 2>&1 | grep --line-buffered -v Warn | grep --line-buffered "times\|done\|Error\|error"
wait
$HP_PY - <<'PY'
import torch
a=torch.load("/proj/assert-berzelius/users/x_andaf/hutter-prize-work/runs/s31/test/kf_ck.pt",weights_only=False)
b=torch.load("/proj/assert-berzelius/users/x_andaf/hutter-prize-work/runs/s31/test/kf_nock.pt",weights_only=False)
print("n_scored", a["n_scored"], b["n_scored"], "loss", a["loss_nats"], b["loss_nats"])
print("A layers", len(a["kfacA"]), len(b["kfacA"]), "G layers", len(a["kfacG"]), len(b["kfacG"]))
md=max(((a["grad"][n]-b["grad"][n]).abs().max()/b["grad"][n].abs().max().clamp_min(1e-30)).item() for n in b["grad"])
print("max rel grad diff ckpt vs no ckpt", md)
for k in ("kfacA","kfacG"):
    md=max(((a[k][n]-b[k][n]).abs().max()/b[k][n].abs().max()).item() for n in b[k])
    print(k, "max rel diff", md)
PY
