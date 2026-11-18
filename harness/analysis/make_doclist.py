#!/usr/bin/env python3
"""Sample pages of the coder stream for the CPU screen (stream_ce).

  python -I make_doclist.py <censpruef_strom.bin> <out.txt> [n_docs=300] [max_len=4096] [seed=1]

Pages are found by the page anchor; only pages behind the redirect block are used.  A page is
drawn with probability proportional to its length (so the sample follows the bytes of the
stream), without replacement, and contributes its first max_len bytes.  Output lines:
"<offset> <length>", in stream order.
"""
import sys

import numpy as np

ANCHOR = bytes.fromhex("20204c2fdf984e0a")
N_REDIRECT = 71148


def main() -> None:
    path, out = sys.argv[1:3]
    n_docs = int(sys.argv[3]) if len(sys.argv) > 3 else 300
    max_len = int(sys.argv[4]) if len(sys.argv) > 4 else 4096
    seed = int(sys.argv[5]) if len(sys.argv) > 5 else 1
    b = np.fromfile(path, dtype=np.uint8)
    m = b[:-7] == ANCHOR[0]
    for k in range(1, 8):
        m &= b[k:b.size - 7 + k] == ANCHOR[k]
    anchors = np.flatnonzero(m)
    starts = anchors[:-1] + 8          # pages 1..N-1
    ends = anchors[1:] + 8
    starts, ends = starts[N_REDIRECT:], ends[N_REDIRECT:]
    L = (ends - starts).astype(np.float64)
    rng = np.random.default_rng(seed)
    pick = np.sort(rng.choice(starts.size, size=n_docs, replace=False, p=L / L.sum()))
    tot = 0
    with open(out, "w") as f:
        for i in pick:
            l = int(min(ends[i] - starts[i], max_len))
            f.write("%d %d\n" % (starts[i], l))
            tot += l
    print("%d pages, %d bytes -> %s" % (n_docs, tot, out))


if __name__ == "__main__":
    main()
