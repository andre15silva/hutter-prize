#!/usr/bin/env python3
"""Reduce `perf script -F comm,time,ip,period,dso` to a small histogram.

usage: perf script ... | l1_perf_reduce.py l1_progress.tsv <main binary path> > hist.tsv

Every sample is assigned to the 0.1 % window (10 checkpoints of the L1 log)
that was being coded when it was taken; the L1 log carries the absolute
CLOCK_MONOTONIC time of each checkpoint and perf was started with
`-k CLOCK_MONOTONIC`.  Samples before the first checkpoint (dictionary,
preprocessing, start of the model) get window -1.

Output rows: window <TAB> key <TAB> samples <TAB> period_sum
  key = hexadecimal address for samples in the main binary (it is linked
        non-PIE, so the address identifies the instruction), otherwise
        "dso:<basename>".
Only the Python standard library is used (runs with the node's python3).
"""
import bisect
import os
import sys


def main():
    log, main_bin = sys.argv[1], os.path.basename(sys.argv[2])
    cps = []
    with open(log) as f:
        for line in f:
            if line.startswith('#'):
                continue
            p = line.rstrip('\n').split('\t')
            if p[5] in ('c', 's', 'e'):
                cps.append(float(p[4]))
    # window w covers checkpoints [10w, 10w+10)
    starts = cps[::10]
    hist = {}
    for line in sys.stdin:
        # "<comm> <time>: <period> <ip> (<dso>)"; comm may contain blanks
        try:
            head, rest = line.rsplit(':', 1) if line.count(':') == 1 else line.split(': ', 1)
            t = float(head.split()[-1])
            f = rest.split()
            period = int(f[0])
            ip = f[1]
            dso = f[2].strip('()') if len(f) > 2 else '?'
        except (ValueError, IndexError):
            continue
        w = bisect.bisect_right(starts, t) - 1
        base = os.path.basename(dso)
        key = ip if base == main_bin or base.startswith('memfd:') else 'dso:' + base
        k = (w, key)
        v = hist.get(k)
        if v is None:
            hist[k] = [1, period]
        else:
            v[0] += 1
            v[1] += period
    out = sys.stdout
    out.write('# window\tkey\tsamples\tperiod\n')
    for (w, key), (n, per) in sorted(hist.items()):
        out.write('%d\t%s\t%d\t%d\n' % (w, key, n, per))


if __name__ == '__main__':
    main()
