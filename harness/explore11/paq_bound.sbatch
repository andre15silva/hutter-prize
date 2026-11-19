#!/bin/bash
#SBATCH -J hp11-paq
#SBATCH -p berzelius-cpu
#SBATCH -c 4
#SBATCH -t 01:30:00
# Slot 11 family C: strong general-purpose CM (paq8px, upstream HEAD, built from source) on the exact packer input
# of cmix-neif 2.0 (619,918 B image; first 538,880 B = decompressor part Nd), vs the entry's own packer.
set -uo pipefail
source /proj/assert-berzelius/users/x_andaf/hutter-prize/harness/env.sh
R=$HP_WORK/runs/11/pak; X=$HP_WORK/runs/11/ext/paq8px
W=/scratch/local/hp11p-$SLURM_JOB_ID; mkdir -p $W/b; trap 'rm -rf $W' EXIT
cp -r $X $W/src
run() { apptainer exec --cleanenv --no-home -B /proj -B $W "$HP_SIF" "$@"; }
cd $W/src/build && run bash -c 'gcc -c -DNDEBUG -I../zlib/ -O2 ../zlib/adler32.c ../zlib/crc32.c ../zlib/deflate.c ../zlib/gzlib.c ../zlib/inffast.c ../zlib/inflate.c ../zlib/inftrees.c ../zlib/trees.c ../zlib/zutil.c && g++ -DNDEBUG -I../zlib/ -O2 -fno-fast-math -ffp-contract=off -fexceptions -include unistd.h -fno-rtti -std=gnu++17 *.o ../src/file/*.cpp ../src/filter/*.cpp ../src/model/*.cpp ../src/text/*.cpp ../src/lstm/*.cpp ../src/*.cpp -o '$W'/paq8px -lpthread' 2>&1 | grep -i " error" | head
ls -l $W/paq8px || exit 1
cd $W
for f in img.dec img.elf; do
  for lv in 9 12 12L; do
    cp $R/$f $W/$f.$lv
    ( run ./paq8px -$lv $W/$f.$lv $W/$f.$lv.paq8px > /dev/null 2>&1; echo "$f paq8px -$lv $(stat -c %s $W/$f.$lv.paq8px 2>/dev/null)" ) &
  done
done
wait
