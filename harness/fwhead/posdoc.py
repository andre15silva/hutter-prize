#!/usr/bin/env python3
"""posdoc.py <screen dir> [arm ...]: where the FW head's value sits, by position inside the document (slot 47,
open question 1 of docs/notes/41-litreview/nncompress.md). Per slice (cold runs, rows >= 20 %), per position bin:
share of rows and the head value per row, CE(main) - CE(a p_main + (1-a) p_fw) with the slice's fitted a."""
import json
import os
import sys

import numpy as np

C = os.path.join(os.environ["HP_WORK"], "runs/47-fw-head/cap")
BINS = [0, 64, 256, 1024, 4096, 16384, 1 << 40]


def main():
    sd = sys.argv[1]
    arms = sys.argv[2:] or ["base"]
    for s in ("A19", "B150"):
        rec = np.memmap("%s/%s.rec" % (C, s), np.uint8, "r").reshape(-1, 2048)
        n = rec.shape[0]
        pm = np.ascontiguousarray(rec[:, 16:20]).view(np.float32).reshape(-1).astype(np.float64)
        doc = np.load("%s/%s.rec.doc.npy" % (C, s))
        start = np.r_[True, doc[1:] != doc[:-1]]
        idx = np.arange(n)
        first = np.maximum.accumulate(np.where(start, idx, 0))
        pos = idx - first
        w0 = int(0.2 * n)
        for arm in arms:
            js = json.load(open(os.path.join(sd, "%s.%s.json" % (arm, s))))
            a = js["mix_a"]
            pf = np.exp(np.fromfile(os.path.join(sd, "%s.%s.lpf" % (arm, s)), np.float32).astype(np.float64))
            gain = (np.log2(a * pm + (1 - a) * pf) - np.log2(pm))[w0:]
            p = pos[w0:]
            print("%s %s a=%.3f total value %.6f bits/token over %d rows" % (s, arm, a, gain.mean(), len(gain)))
            for lo, hi in zip(BINS[:-1], BINS[1:]):
                m = (p >= lo) & (p < hi)
                if m.any():
                    print("  pos %6d-%-8s rows %5.1f %%  value/row %+.5f  share of value %5.1f %%" % (
                        lo, hi if hi < 1 << 40 else "end", 100 * m.mean(), gain[m].mean(), 100 * gain[m].sum() / gain.sum()))


if __name__ == "__main__":
    main()
