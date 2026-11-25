#!/usr/bin/env python3
"""l1cmp.py <control l1_progress.tsv> <arm l1_progress.tsv> [...]: coder output bytes at common checkpoints
(stream position -> output bytes), arm minus control; the instruction count of the last common checkpoint (time proxy)."""
import sys


def load(p):
    d = {}
    for line in open(p):
        if line.startswith("#"):
            continue
        f = line.rstrip("\n").split("\t")
        d[int(f[0])] = (int(f[1]), int(f[-2]) if len(f) > 9 else 0)
    return d


def main():
    c = load(sys.argv[1])
    for p in sys.argv[2:]:
        a = load(p)
        com = sorted(set(c) & set(a))
        if not com:
            print(p, "no common checkpoint")
            continue
        diff = [(k, a[k][0] - c[k][0]) for k in com]
        first = next((k for k, d in diff if d != 0), None)
        last = com[-1]
        print("%s: %d common checkpoints up to %d; first difference at %s; delta at last %+d B (control %d); "
              "instructions ratio %.4f" % (p, len(com), last, first, diff[-1][1], c[last][0],
                                           a[last][1] / c[last][1] if c[last][1] else float("nan")))


if __name__ == "__main__":
    main()
