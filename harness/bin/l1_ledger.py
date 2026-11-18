#!/usr/bin/env python3
"""KB-per-hour ledger from L1 runs: variant against a control of the SAME job.

  l1_ledger.py --ref compressor/doc/stream_rate.tsv [--profile PROF.tsv] \
      CONTROL name=VARIANT[@group+group...] [...]

CONTROL / VARIANT: directories with l1_progress.tsv of harness v2 (they carry
user-space cycle and instruction counters).  All runs must share the stream.
@groups (optional) names the component groups of the profile (l1_profile.py
--tsv, same group names) that the variant changes; they set the IPC used to
turn the exact instruction difference into time (estimate B below).

For each variant, at the last common checkpoint P (or --at):
  dB_pre    coded bytes, variant - control, before the articles start (stream
            offset 19.04 MB = window 38: both metadata blocks, text start,
            redirect block; complete in any run past 3.8 %)
  dB_art    the same from there to P
  dins%     user-space instructions, variant vs control, over [articles, P]
            (exact: does not depend on the node's load)
  dcyc%     user-space cycles, same interval (measured; on the shared nodes
            this carries +-10 % or more of noise between runs of ONE job)

Extrapolation of bytes (stated assumptions, see docs/notes/02-l1-harness.md):
  dS        = dB_pre + dB_art x F, F = F_bytes (effect proportional to the coded
              bytes of the rest of the stream, from stream_rate.tsv) or F_stream
              (proportional to stream bytes).  A range, not an error bar:
              effects that grow with what has been seen (caches, learning) lie
              above it.
Time, on the reference machine of the entry (--full-hours, 49.18 h), split
into h_pre / h_art by the profile (or by this control's cycles without one):
  A  dh_cyc  = dcyc% x h_art + dcyc%_pre x h_pre         (measured, noisy)
  B  dh_ins  = dins% x (c_G / i_G) x h_art + the same before the articles,
               c_G, i_G = cycle and instruction shares of the changed groups
               in the profile: the instructions removed are assumed to run at
               the IPC those groups have in the unmodified coder.  Exact up to
               that assumption (cache interference between components is not
               captured).
  KB/h      = dS / -dh  for a variant that REMOVES or cheapens something:
              KB of S the removed work bought per hour it cost.  Printed for
              estimate B (A in brackets when |dh_cyc| is not drowned in noise).
Only the standard library is used.
"""
import argparse
import os
import sys
from collections import defaultdict

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from l1_compare import Run, BASE_STREAM, WIN  # noqa: E402

ART_WIN = 38          # articles start: stream 19.04 MB (window 38 of stream_rate.tsv)
PRE_RANGES = ('metadata block', 'census metadata block', 'text start', 'redirect block')


def load_profile(path):
    """-> {range: {group: [cycles, instr]}}, {range: cpu_s}"""
    prof = defaultdict(lambda: defaultdict(lambda: [0, 0]))
    cpu = defaultdict(float)
    with open(path) as f:
        next(f)
        for line in f:
            rng, grp, comp, cyc, share, cpu_s, ins, mb = line.rstrip('\n').split('\t')
            prof[rng][grp][0] += int(cyc)
            prof[rng][grp][1] += int(ins)
            cpu[rng] += float(cpu_s)
    return prof, cpu


def ratio(prof, ranges, groups):
    """c_G / i_G over the given ranges: cycles share / instruction share."""
    cg = ig = ct = it = 0
    for r in ranges:
        for g, (c, i) in prof.get(r, {}).items():
            ct += c; it += i
            if g in groups:
                cg += c; ig += i
    if not (cg and ig and ct and it):
        return None, 0.0
    return (cg / ct) / (ig / it), cg / ct


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('control'); ap.add_argument('variants', nargs='+')
    ap.add_argument('--ref', required=True)
    ap.add_argument('--profile')
    ap.add_argument('--full-hours', type=float, default=49.18)
    ap.add_argument('--at', type=float, help='checkpoint in percent of the stream (default: last common)')
    a = ap.parse_args()
    C = Run(a.control)
    specs = []
    for v in a.variants:
        groups = []
        if '@' in v:
            v, g = v.split('@', 1)
            groups = g.split('+')
        specs.append((Run(v), groups))
    # window ends only (stream_rate.tsv has one row per 0.1 % window)
    common = [p for p in C.pos if p % WIN == 0 and all(p in v.cp for v, _ in specs)]
    P = common[-1]
    if a.at:
        t = int(a.at / 100 * BASE_STREAM / WIN + 1e-9) * WIN
        P = max(p for p in common if p <= t)
    art0 = ART_WIN * WIN
    if art0 not in C.cp or P <= art0:
        print("the runs do not reach past the articles start", file=sys.stderr)
        return 2
    cum = 0
    ref = {}
    with open(a.ref) as f:
        for line in f:
            if line[0] in '#f':
                continue
            x, b, n, _ = line.split('\t')
            cum += int(n)
            ref[int(b)] = cum
    total = cum
    N = max(ref)
    f_bytes = (total - ref[art0]) / (ref[P] - ref[art0])
    f_stream = (N - art0) / (P - art0)
    c0, c1 = C.cp[art0], C.cp[P]
    prof = None
    if a.profile:
        prof, pcpu = load_profile(a.profile)
        # time split from the profile run: cpu before the articles, cpu per MB of articles
        art_ranges = [r for r in pcpu if r not in PRE_RANGES]
        pre_s = sum(pcpu[r] for r in PRE_RANGES if r in pcpu)
        art_s = sum(pcpu[r] for r in art_ranges)
        # the profile's article range length in MB
        art_mb = None
        with open(a.profile) as f:
            next(f)
            for line in f:
                p = line.split('\t')
                if p[0] in art_ranges:
                    art_mb = float(p[7]); break
        h_rest = art_s / art_mb * (N - art0) / 1e6
        h_pre = a.full_hours * pre_s / (pre_s + h_rest)
        split_src = f"profile {a.profile} (articles {art_mb:.2f} MB)"
    else:
        cyc_text_full = (c1[4] - c0[4]) / (P - art0) * (N - art0)
        h_pre = a.full_hours * c0[4] / (c0[4] + cyc_text_full)
        split_src = "this control's cycles"
    h_art = a.full_hours - h_pre
    print(f"control {C.name}: checkpoint {P:,} ({100.0 * P / N:.2f} %); articles from {art0:,} "
          f"({100.0 * art0 / N:.2f} %), {(P - art0) / 1e6:.2f} MB of articles covered")
    print(f"  control: {c1[0]:,} B coded; {(c1[1] - c0[1]) / 3600 / ((P - art0) / 1e6):.4f} CPU h/MB in the "
          f"articles (this node, this load)")
    print(f"  bytes: F_bytes {f_bytes:.2f}, F_stream {f_stream:.2f}")
    print(f"  time: {a.full_hours:.2f} h = {h_pre:.2f} h before the articles + {h_art:.2f} h behind ({split_src})")
    hdr = ["variant", "dB_pre", "dB_art", "dins%", "dcyc%", "dcyc%_pre", "c/i",
           "dS(F_bytes)", "dS(F_stream)", "dh_ins", "dh_cyc", "KB/h (B)", "KB/h (A)"]
    rows = []
    for v, groups in specs:
        v0, v1 = v.cp[art0], v.cp[P]
        db_pre = v0[0] - c0[0]
        db_art = (v1[0] - v0[0]) - (c1[0] - c0[0])

        def rel(k):
            d = c1[k] - c0[k]
            return ((v1[k] - v0[k]) - d) / d if d else 0.0
        dins, dcyc = rel(3), rel(4)
        dcyc_pre = (v0[4] - c0[4]) / c0[4] if c0[4] else 0.0
        dins_pre = (v0[3] - c0[3]) / c0[3] if c0[3] else 0.0
        ds_b = db_pre + db_art * f_bytes
        ds_s = db_pre + db_art * f_stream
        dh_cyc = dcyc * h_art + dcyc_pre * h_pre
        ci = ""
        dh_ins = None
        if prof is not None and groups:
            r_art, _ = ratio(prof, art_ranges, groups)
            r_pre, _ = ratio(prof, PRE_RANGES, groups)
            if r_art:
                dh_ins = dins * r_art * h_art + dins_pre * (r_pre or r_art) * h_pre
                ci = f"{r_art:.2f}"
        elif not groups:
            dh_ins = dins * h_art + dins_pre * h_pre      # IPC of the whole coder
            ci = "1 (all)"

        def kbh(dh):
            if dh is None or abs(dh) < 1e-3:
                return "n/a"
            k1, k2 = sorted((ds_b / 1000 / -dh, ds_s / 1000 / -dh))
            return f"{k1:.0f} .. {k2:.0f}"
        rows.append([v.name, f"{db_pre:+,}", f"{db_art:+,}", f"{100 * dins:+.3f}", f"{100 * dcyc:+.2f}",
                     f"{100 * dcyc_pre:+.2f}", ci, f"{ds_b:+,.0f}", f"{ds_s:+,.0f}",
                     f"{dh_ins:+.3f}" if dh_ins is not None else "", f"{dh_cyc:+.2f}", kbh(dh_ins), kbh(dh_cyc)])
    w = [max(len(h), *(len(r[i]) for r in rows)) for i, h in enumerate(hdr)]
    print("  ".join(h.rjust(w[i]) for i, h in enumerate(hdr)))
    for r in rows:
        print("  ".join(c.rjust(w[i]) for i, c in enumerate(r)))


if __name__ == '__main__':
    sys.exit(main())
