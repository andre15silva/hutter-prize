#!/bin/bash
R="apptainer exec --cleanenv --no-home -B /proj /proj/assert-berzelius/users/x_andaf/hutter-prize-work/containers/hp-build.sif"
K="$R /proj/assert-berzelius/users/x_andaf/hutter-prize-work/runs/43-replay/r20/knn_v4b.bin dir=/proj/assert-berzelius/users/x_andaf/hutter-prize-work/runs/43-replay/dump key=ck cond=1 qfrom=47600000 qto=99211861 qstep=64"
export OMP_NUM_THREADS=8
$K out=/proj/assert-berzelius/users/x_andaf/hutter-prize-work/runs/43-replay/r20/nb_engine64.bin mode=engine
$K out=/proj/assert-berzelius/users/x_andaf/hutter-prize-work/runs/43-replay/r20/nb_ivf256_p16_flat.bin ivf=256 nprobe=16
$K out=/proj/assert-berzelius/users/x_andaf/hutter-prize-work/runs/43-replay/r20/nb_ivf256_p16_pq.bin ivf=256 nprobe=16 pq=4 rr=512
$K out=/proj/assert-berzelius/users/x_andaf/hutter-prize-work/runs/43-replay/r20/nb_ivf256_p64_pq.bin ivf=256 nprobe=64 pq=4 rr=512
$R /proj/assert-berzelius/users/x_andaf/hutter-prize-work/runs/43-replay/r20/recall.bin /proj/assert-berzelius/users/x_andaf/hutter-prize-work/runs/43-replay/r20/knn_ck_s4.bin /proj/assert-berzelius/users/x_andaf/hutter-prize-work/runs/43-replay/r20/nb_engine64.bin /proj/assert-berzelius/users/x_andaf/hutter-prize-work/runs/43-replay/r20/nb_ivf256_p16_flat.bin /proj/assert-berzelius/users/x_andaf/hutter-prize-work/runs/43-replay/r20/nb_ivf256_p16_pq.bin /proj/assert-berzelius/users/x_andaf/hutter-prize-work/runs/43-replay/r20/nb_ivf256_p64_pq.bin > /proj/assert-berzelius/users/x_andaf/hutter-prize-work/runs/43-replay/r20/recall.txt
cat /proj/assert-berzelius/users/x_andaf/hutter-prize-work/runs/43-replay/r20/recall.txt; grep -h mean_scanned /proj/assert-berzelius/users/x_andaf/hutter-prize-work/runs/43-replay/r20/nb_*.bin.env
