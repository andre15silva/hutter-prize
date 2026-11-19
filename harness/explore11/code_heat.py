#!/usr/bin/env python3
"""Slot 11 family C: code bytes of the shipped image split by PGO entry count (default.profdata of the entry).
  python3 code_heat.py <llvm-profdata show --all-functions --counts output> <cmix.debug> [list_out]
"""
import re, subprocess, sys, collections
t = open(sys.argv[1]).read()
ent = {}
for m in re.finditer(r'\n  (\S+):\n    Hash: \S+\n    Counters: \d+\n    Block counts: \[(\d+)', t):
    n = m.group(1).split(';')[-1]
    ent[n] = max(ent.get(n, 0), int(m.group(2)))
print('profiled functions', len(ent), 'zero-entry', sum(1 for v in ent.values() if v == 0))
nm = subprocess.run(['nm', '-S', sys.argv[2]], stdout=subprocess.PIPE, universal_newlines=True).stdout
ENC = (0x286900, 0x286900 + 0x13c8e)
tot = collections.Counter(); cnt = collections.Counter(); rows = []
for l in nm.splitlines():
    p = l.split()
    if len(p) != 4 or p[2] not in 'tTwW':
        continue
    a = int(p[0], 16); s = int(p[1], 16); name = p[3]
    enc = ENC[0] <= a < ENC[1]
    c = ent.get(name)
    k = ('enc' if enc else 'dec') + '/' + ('absent' if c is None else ('zero' if c == 0 else ('1-100' if c <= 100 else 'hot')))
    tot[k] += s; cnt[k] += 1; rows.append((s, k, name, c))
for k in sorted(tot):
    print('%-12s %5d functions %8d B' % (k, cnt[k], tot[k]))
rows.sort(reverse=True)
for r in [r for r in rows if r[1].startswith('dec/') and r[1] != 'dec/hot'][:30]:
    print(r)
if len(sys.argv) > 3:
    with open(sys.argv[3], 'w') as f:
        for s, k, name, c in rows:
            f.write('%d\t%s\t%s\t%s\n' % (s, k, name, c))
