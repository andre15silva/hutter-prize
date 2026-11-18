#!/usr/bin/env python3
"""Reduce `perf script -F comm,time,event,ip,period,dso` to a small histogram.

usage: perf script ... | l1_perf_reduce.py l1_progress.tsv <main binary path> > hist.tsv

Every sample is assigned to the 0.1 % window (10 checkpoints of the L1 log)
that was being coded when it was taken; the L1 log carries the absolute
CLOCK_MONOTONIC time of each checkpoint and perf was started with
`-k CLOCK_MONOTONIC`.  Samples before the first checkpoint (dictionary,
preprocessing, start of the model) get window -1.

Output rows: window <TAB> event <TAB> key <TAB> samples <TAB> period_sum
  event = cycles or instructions (the ":u" is dropped)
  key   = hexadecimal address for samples in the main binary (it is linked
          non-PIE, so the address identifies the instruction), otherwise
          "dso:<basename>".
Only the Python standard library is used (runs with the node's python3).
"""
import bisect
import os
import re
import sys


# the event field is optional (older job scripts sampled cycles only)
LINE = re.compile(r'^\s*.*?\s(\d+\.\d+):\s+(\d+)\s+(?:(\S+?):\s+)?([0-9a-f]+)\s+\((.*)\)\s*$')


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
    bad = 0
    for line in sys.stdin:
        m = LINE.match(line)
        if not m:
            bad += 1
            continue
        t = float(m.group(1))
        period = int(m.group(2))
        event = (m.group(3) or 'cycles').split(':')[0]
        ip = m.group(4)
        dso = m.group(5)
        w = bisect.bisect_right(starts, t) - 1
        base = os.path.basename(dso.replace(' (deleted)', ''))
        key = ip if base == main_bin or base.startswith('memfd:') else 'dso:' + base
        k = (w, event, key)
        v = hist.get(k)
        if v is None:
            hist[k] = [1, period]
        else:
            v[0] += 1
            v[1] += period
    out = sys.stdout
    out.write('# window\tevent\tkey\tsamples\tperiod\n')
    if bad:
        out.write('# unparsed lines: %d\n' % bad)
    for (w, event, key), (n, per) in sorted(hist.items()):
        out.write('%d\t%s\t%s\t%d\t%d\n' % (w, event, key, n, per))


if __name__ == '__main__':
    main()
