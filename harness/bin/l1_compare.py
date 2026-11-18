#!/usr/bin/env python3
"""Compare L1 runs (checkpoint logs written by builds with -DL1_HARNESS=1).

  l1_compare.py RUN [RUN ...]            table of byte and time deltas against the first run
  l1_compare.py --ref TSV RUN [RUN ...]  also check every run against a stream_rate.tsv
                                         (compressor/doc/stream_rate.tsv of the baseline)

RUN is a directory holding l1_progress.tsv, or the file itself; "name=path"
gives it a label.  Checkpoints are compared at equal stream offsets, so the
runs must share one stream (same preprocessing).  Runs with a different stream
are compared with --by-fraction (offsets as shares of each run's own stream
length; the lengths are in the log headers) - then the interval columns are
only approximately the same text.

Columns per checkpoint, for the first run A and every other run X:
  out_A        cumulative coded bytes of A at the offset
  dX           out_X - out_A, cumulative (negative = X is smaller)
  dX_iv        the same difference over the last interval only
  cpu_A        CPU seconds of A since the coder started
  dt%          (cpu_X - cpu_A) / cpu_A, cumulative: seconds are only comparable
               between runs of ONE job (same node, same time), and even
               there to about 2 %
  dcyc%        the same for user-space cycles (v2 logs; independent of the
               clock frequency, not of cache contention); dcyc_iv% over the
               last interval only
  dins%        the same for user-space instructions (v2 logs; independent of
               the machine load - the exact measure of work removed or added)

Options:
  --at LIST    offsets in percent of the stream (default: 1,2,2.6,3.8,5,7.5,10,15,20,30,...
               as far as all runs reach, plus the last common checkpoint)
  --all        every 0.1 % window instead
  --tsv FILE   write the full per-window table as TSV
  --zones      print the per-zone summary (baseline stream form only)

Exit code 1 if --ref was given and a run does not reproduce it exactly.
Only the standard library is used.
"""
import argparse
import os
import sys

BASE_STREAM = 501062281
WIN = 501070
# Zones of the baseline stream (cmix-neif 2.0), in stream bytes.  The first two
# boundaries are exact (training/tf/1_dump/README.md: gate ends at 13,023,920
# coded bytes incl. the 6-byte header; page 0 starts at 15,282,101); the others
# are the sizes printed in doc/stream_layout.svg and are good to about 0.05 MB.
ZONES = [
    ("metadata block", 0, 3_740_000),
    ("census metadata block", 3_740_000, 13_023_914),
    ("text start", 13_023_914, 15_282_095),
    ("redirect block", 15_282_095, 18_930_000),
    ("articles 1", 18_930_000, 294_230_000),
    ("calendar block", 294_230_000, 304_330_000),
    ("articles 2", 304_330_000, 463_230_000),
    ("census pages", 463_230_000, 484_930_000),
    ("image pages", 484_930_000, 487_620_000),
    ("Wikipedia: pages", 487_620_000, 496_770_000),
    ("disambiguation pages", 496_770_000, 501_062_281),
]


class Run:
    """cp[pos] = (out, cpu, wall, instr, cycles): state after the stream byte at offset pos is coded
    (the progress tick of the stock program, the convention of stream_rate.tsv).

    Logs of harness v1 recorded the state BEFORE that byte (tag c) and, with
    L1_PLUS1=1, also after it (tag a at pos+1).  With the a lines a v1 log is
    converted exactly; without them its byte counts can be one byte low at a
    checkpoint (exact=False)."""

    def __init__(self, spec):
        if '=' in spec and not os.path.exists(spec):
            self.name, path = spec.split('=', 1)
        else:
            path = spec
            self.name = os.path.basename(os.path.normpath(spec))
        if os.path.isdir(path):
            path = os.path.join(path, 'l1_progress.tsv')
        self.path = path
        self.stream = None
        self.version = 1
        self.exact = True
        self.end = None
        c_lines, a_lines = {}, {}
        with open(path) as f:
            for line in f:
                if line.startswith('#'):
                    for tok in line.split():
                        if tok.startswith('stream_bytes='):
                            self.stream = int(tok.split('=')[1])
                        if tok in ('v1', 'v2'):
                            self.version = int(tok[1])
                    continue
                p = line.rstrip('\n').split('\t')
                if len(p) < 6:
                    continue
                pos, out, cpu, wall, tag = int(p[0]), int(p[1]), float(p[2]), float(p[3]), p[5]
                ins = int(p[8]) if len(p) > 9 else 0
                cyc = int(p[9]) if len(p) > 9 else 0
                if tag in ('c', 's'):
                    c_lines[pos] = (out, cpu, wall, ins, cyc)
                elif tag == 'a':
                    a_lines[pos] = (out, cpu, wall, ins, cyc)
                elif tag == 'e':
                    self.end = (pos, out, cpu, wall, ins, cyc)
        if self.version >= 2:
            self.cp = c_lines
            if self.end:
                self.cp[self.end[0]] = self.end[1:]
        elif a_lines:
            self.cp = {pos - 1: v for pos, v in a_lines.items()}
        else:
            self.cp = c_lines
            self.exact = False
        self.pos = sorted(self.cp)
        self.last = self.pos[-1] if self.pos else 0


def check_ref(run, ref_path):
    """Cumulative output of the reference at every window end against the log."""
    rows = []
    with open(ref_path) as f:
        for line in f:
            if line.startswith('#') or line.startswith('from_byte'):
                continue
            a, b, n, _ = line.split('\t')
            rows.append((int(a), int(b), int(n)))
    total = sum(r[2] for r in rows)
    cum = 0
    ok = bad = 0
    first_bad = None
    maxdev = 0
    for a, b, n in rows:
        cum += n
        v = run.cp.get(b)
        if v is None:
            continue
        if v[0] == cum:
            ok += 1
        else:
            bad += 1
            maxdev = max(maxdev, abs(v[0] - cum))
            if first_bad is None:
                first_bad = (b, cum, v[0])
    return (ok, bad, first_bad, maxdev), total, len(rows)


def fmt_int(v):
    return f"{v:,}"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('runs', nargs='+')
    ap.add_argument('--ref')
    ap.add_argument('--at')
    ap.add_argument('--all', action='store_true')
    ap.add_argument('--tsv')
    ap.add_argument('--zones', action='store_true')
    ap.add_argument('--by-fraction', action='store_true')
    a = ap.parse_args()
    runs = [Run(r) for r in a.runs]
    rc = 0

    if a.ref:
        for r in runs:
            (ok, bad, fb, md), total, nrows = check_ref(r, a.ref)
            print(f"[ref] {r.name}: harness v{r.version}, stream {r.stream}, last checkpoint {r.last} "
                  f"({100.0 * r.last / (r.stream or BASE_STREAM):.2f} %); reference: {nrows} windows, {total:,} B")
            s = f"[ref]   {ok} of {ok + bad} window ends covered by the run reproduce the reference exactly"
            if bad:
                s += f"; first difference at to_byte {fb[0]}: reference {fb[1]}, run {fb[2]}; largest |difference| {md} B"
            print(s)
            if not r.exact:
                print("[ref]   note: v1 log without L1_PLUS1 - counts are taken one stream byte early, "
                      "differences of 1 B are expected")
            if r.end:
                print(f"[ref]   end of stream: {r.end[1]:,} B coded (reference total {total:,})")
            good = ok > 0 and bad == 0
            print(f"[ref]   => {'EXACT' if good else 'NOT REPRODUCED'}")
            if not good:
                rc = 1

    A = runs[0]
    if a.by_fraction:
        def key(r, frac):
            # nearest checkpoint of r to this share of its own stream
            target = frac * (r.stream or BASE_STREAM)
            return min(r.pos, key=lambda p: abs(p - target))
    common = [p for p in A.pos if all(p in r.cp for r in runs)] if not a.by_fraction else None
    if not a.by_fraction and not common:
        print("no common checkpoints (different streams? use --by-fraction)", file=sys.stderr)
        return 2

    if a.by_fraction:
        lastfrac = min(r.last / (r.stream or BASE_STREAM) for r in runs)
        fr = [f for f in ([float(x) / 100 for x in a.at.split(',')] if a.at else
                          [.01, .02, .026, .038, .05, .075, .10, .15, .20, .30, .40, .50, .60, .70, .80, .90, 1.0])
              if f <= lastfrac + 1e-9]
        if not fr or abs(fr[-1] - lastfrac) > 1e-6:
            fr.append(lastfrac)
        points = [[key(r, f) for r in runs] for f in fr]
        labels = [f"{100 * f:.2f}%" for f in fr]
    else:
        last = common[-1]
        if a.all:
            sel = [p for p in common if p % WIN == 0 or p == last]
        else:
            pct = [float(x) for x in a.at.split(',')] if a.at else \
                [1, 2, 2.6, 3.8, 5, 7.5, 10, 15, 20, 30, 40, 50, 60, 70, 80, 90, 100]
            sel = []
            for q in pct:
                target = int(q / 100 * BASE_STREAM / WIN + 1e-9) * WIN
                if q >= 100:
                    target = A.stream or BASE_STREAM
                if target in A.cp and target <= last and all(target in r.cp for r in runs):
                    sel.append(target)
            if last not in sel:
                sel.append(last)
        points = [[p] * len(runs) for p in sel]
        labels = [f"{100.0 * p / (A.stream or BASE_STREAM):.2f}%" for p in sel]

    def pct(x, a):
        return f"{100.0 * (x - a) / a:+.2f}" if a > 0 else ""
    hdr = ["at", "stream_pos", f"out[{A.name}]", f"cpu_s[{A.name}]"]
    for r in runs[1:]:
        hdr += [f"d[{r.name}]", "d_iv", "dt%", "dcyc%", "dcyc_iv%", "dins%"]
    rows = []
    prev = None
    for lab, pts in zip(labels, points):
        va = A.cp[pts[0]]
        row = [lab, fmt_int(pts[0]), fmt_int(va[0]), f"{va[1]:.0f}"]
        cur = [va]
        for r, p in zip(runs[1:], pts[1:]):
            v = r.cp[p]
            cur.append(v)
            d = v[0] - va[0]
            if prev:
                pv, pa = prev[len(cur) - 1], prev[0]
                div = (v[0] - pv[0]) - (va[0] - pa[0])
                cyc_iv = pct(v[4] - pv[4], va[4] - pa[4])
            else:
                div, cyc_iv = d, pct(v[4], va[4])
            row += [f"{d:+,}", f"{div:+,}", pct(v[1], va[1]), pct(v[4], va[4]), cyc_iv, pct(v[3], va[3])]
        rows.append(row)
        prev = cur
    w = [max(len(h), *(len(r[i]) for r in rows)) for i, h in enumerate(hdr)]
    print("  ".join(h.rjust(w[i]) for i, h in enumerate(hdr)))
    for r in rows:
        print("  ".join(c.rjust(w[i]) for i, c in enumerate(r)))

    if a.zones and not a.by_fraction:
        print()
        print("per zone (boundaries rounded to checkpoints; baseline stream form):")
        zh = ["zone", "MB", f"bytes[{A.name}]", "bits/B", f"cpu_h[{A.name}]", "h/MB", "Gcyc/MB", "Ginstr/MB", "IPC"] + \
             [x for r in runs[1:] for x in (f"d[{r.name}]", "dt%", "dcyc%", "dins%")]
        zr = []
        step = A.pos[1] - A.pos[0] if len(A.pos) > 1 else WIN
        for name, lo, hi in ZONES:
            lo_c = min(common, key=lambda p: abs(p - lo))
            hi_c = min(common, key=lambda p: abs(p - hi))
            if hi > common[-1] + step:
                hi_c = common[-1]
            if hi_c <= lo_c:
                continue
            da = [A.cp[hi_c][k] - A.cp[lo_c][k] for k in range(5)]
            mb = (hi_c - lo_c) / 1e6
            row = [name + ("" if hi <= common[-1] + step else " (part)"), f"{mb:.2f}", fmt_int(da[0]),
                   f"{8 * da[0] / (hi_c - lo_c):.4f}", f"{da[1] / 3600:.3f}", f"{da[1] / 3600 / mb:.4f}",
                   f"{da[4] / 1e9 / mb:.1f}", f"{da[3] / 1e9 / mb:.1f}", f"{da[3] / da[4]:.2f}" if da[4] else ""]
            for r in runs[1:]:
                dx = [r.cp[hi_c][k] - r.cp[lo_c][k] for k in range(5)]
                row += [f"{dx[0] - da[0]:+,}", pct(dx[1], da[1]), pct(dx[4], da[4]), pct(dx[3], da[3])]
            zr.append(row)
        w = [max(len(h), *(len(r[i]) for r in zr)) for i, h in enumerate(zh)]
        print("  ".join(h.rjust(w[i]) for i, h in enumerate(zh)))
        for r in zr:
            print("  ".join(c.rjust(w[i]) for i, c in enumerate(r)))

    if a.tsv and not a.by_fraction:
        with open(a.tsv, 'w') as f:
            f.write("pos\t" + "\t".join(f"out_{r.name}\tcpu_{r.name}\tinstr_{r.name}\tcycles_{r.name}" for r in runs) + "\n")
            for p in common:
                if p % WIN and p != common[-1]:
                    continue
                f.write(str(p) + "\t" + "\t".join(f"{r.cp[p][0]}\t{r.cp[p][1]:.3f}\t{r.cp[p][3]}\t{r.cp[p][4]}" for r in runs) + "\n")
    return rc


if __name__ == '__main__':
    sys.exit(main())
