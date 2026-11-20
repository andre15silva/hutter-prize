#!/bin/bash
#SBATCH -J hp11-bstore
#SBATCH -p berzelius-cpu
#SBATCH -c 2
#SBATCH -t 01:00:00
# Slot 11: packed pk1 store (128-wide sketch) of the text-1 part of the prefix trace.  r0 = 30,991,360 (text 1, upstream
# bitl/README.md), r1 = last full 1,024-bit window in the trace.
source /proj/assert-berzelius/users/x_andaf/hutter-prize/harness/env.sh
PY=$HP_WORK/venvs/train-env/.venv/bin/python; B=$HP_WORK/wt/11/harness/explore11/bitl; T=$HP_WORK/runs/11/trace
export HP11_NHID=128
N=$(( ($(stat -c %s $T/spur.bin) - 20) / 164 )); NK=$(( ($(stat -c %s $T/kanal.bin) - 28) / 532 ))
R0=30991360; R1=$(( R0 + ( (N < NK*8 ? N : NK*8) - R0 ) / 1024 * 1024 ))
echo "records $N channel rows $NK -> store [$R0, $R1)"
S=$T/store; rm -rf $S
$PY -I $B/tb_cut.py init $S $R0 $R1
$PY -I $B/tb_cut.py file $S spur $T/spur.bin 0 $R0 $R1 | tail -1
$PY -I $B/tb_cut.py file $S kanal $T/kanal.bin 0 $((R0/8)) $(( (R1-1)/8 + 1 )) | tail -1
cat $S/meta.txt
