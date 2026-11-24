#!/usr/bin/env python3
"""Slot 42: compare our port's L1 logs (shipped neif container, L1_STEP=250000) with
the CMX logs of Ex-Girlfriend 2.0's research build (slot 37b, job 18452227).

  verify_eg2.py OURS_DIR=EG2_DIR [...]       (pairs: v-ctl=ctl v-b5=bitl0 v-w=geomS v-l12=sk12)

Prints, per pair, the coded bytes at every common 250,000-byte checkpoint and the
first position where they differ; and the deltas (arm - control) on both sides."""
import sys

def ours(d):
    r = {}
    for l in open(d + '/l1_progress.tsv'):
        if l[0] == '#': continue
        f = l.split('\t'); r[int(f[0])] = int(f[1])
    return r

def eg2(d):
    r = {}
    for l in open(d + '/stderr.log'):
        if l.startswith('CMX '):
            f = l.split(); r[int(f[1])] = int(f[2])
    return r

pairs = [a.split('=') for a in sys.argv[1:]]
data = [(o, e, ours(o), eg2(e)) for o, e in pairs]
for o, e, A, B in data:
    common = sorted(set(A) & set(B) - {0})
    diff = [p for p in common if A[p] != B[p]]
    last = common[-1] if common else None
    print(f'{o} vs {e}: {len(common)} common checkpoints, last {last}: ours {A.get(last)} eg2 {B.get(last)};'
          f' first difference at {diff[0] if diff else None} ({len(diff)} differ)')
if len(data) > 1:
    _, _, A0, B0 = data[0]
    for o, e, A, B in data[1:]:
        common = sorted(set(A) & set(B) & set(A0) & set(B0) - {0})
        for p in [x for x in common if x % 2000000 == 0] + [common[-1]]:
            print(f'  {o}: at {p}: delta ours {A[p]-A0[p]:+d}  delta eg2 {B[p]-B0[p]:+d}')
