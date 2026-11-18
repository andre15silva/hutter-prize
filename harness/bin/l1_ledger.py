#!/usr/bin/env python3
"""KB-per-hour ledger from L1 runs: variant against a control of the SAME job.

  l1_ledger.py --ref compressor/doc/stream_rate.tsv CONTROL name=VARIANT [name=VARIANT ...]

CONTROL / VARIANT: directories with l1_progress.tsv of harness v2 (they carry
user-space cycle and instruction counters).  All runs must share the stream.

For each variant, at the last common checkpoint P:
  dB_meta   coded bytes, variant - control, up to the start of the articles
            (stream offset 18.94 MB: both metadata blocks, text start,
            redirect block - these zones are complete in any run past 3.8 %)
  dB_text   the same from there to P
  dcyc%     user cycles, variant vs control, over [articles start, P] (and
            dins% for instructions, dt% for CPU seconds)
Extrapolation to the full stream (stated assumptions, see docs/notes/02-l1-harness.md):
  dS_full   = dB_meta + dB_text x F.  F is given for two models of how an
              effect spreads over the text: proportional to the coded bytes
              (F_bytes, from stream_rate.tsv) and proportional to the stream
              bytes (F_stream).  The pair is a range, not an error bar: effects
              that depend on how much has been seen (caches, learning speed)
              can leave it on either side.
  dh_full   = dcyc% x (hours of the full run spent behind the articles start)
              + dcyc%_meta x (hours before it).  Hours are those of the
              reference machine of the entry (49.18 h in all), split by this
              control's cycles per MB; --full-hours changes the total.
  KB/h      = -dS_full / dh_full for a component that was REMOVED in the
              variant: KB of S the component buys per hour it costs.  A
              negative value means the component costs both bytes and time.
Only the standard library is used.
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from l1_compare import Run, BASE_STREAM, WIN  # noqa: E402

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('control'); ap.add_argument('variants', nargs='+')
    ap.add_argument('--ref', required=True)
    ap.add_argument('--full-hours', type=float, default=49.18)
    ap.add_argument('--at', type=float, help='checkpoint in percent of the stream (default: last common)')
    a = ap.parse_args()
    C = Run(a.control)
    V = [Run(v) for v in a.variants]
    common = [p for p in C.pos if all(p in v.cp for v in V)]
    P = common[-1]
    if a.at:
        t = int(a.at / 100 * BASE_STREAM / WIN + 1e-9) * WIN
        P = max(p for p in common if p <= t)
    art0 = min(common, key=lambda p: abs(p - 38 * WIN))
    # reference: coded bytes per window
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
    # full-run hours before / behind the articles start, by this control's cycles per MB
    cyc_meta = c0[4]
    cyc_text_full = (c1[4] - c0[4]) / (P - art0) * (N - art0)
    h_meta = a.full_hours * cyc_meta / (cyc_meta + cyc_text_full)
    h_text = a.full_hours - h_meta
    print(f"control {C.name}: checkpoint {P} ({100.0 * P / N:.2f} %), articles start at {art0} "
          f"({100.0 * art0 / N:.2f} %)")
    print(f"  control out {c1[0]:,} B; text part {c1[0] - c0[0]:,} B over {(P - art0) / 1e6:.2f} MB; "
          f"control CPU {c1[1] / 3600:.3f} h, {(c1[1] - c0[1]) / 3600 / ((P - art0) / 1e6):.4f} h/MB in the text part "
          f"(this node, this load)")
    print(f"  extrapolation factors text part -> full stream: F_bytes {f_bytes:.2f}, F_stream {f_stream:.2f}")
    print(f"  full run on the reference machine: {a.full_hours:.2f} h = {h_meta:.2f} h before the articles + "
          f"{h_text:.2f} h behind (split by the control's cycles; assumes the cycles per MB of this text part "
          f"hold for the rest of the stream)")
    hdr = ["variant", "dB_meta", "dB_text", "dins%", "dcyc%", "dt%", "dcyc%_meta",
           "dS_full(F_bytes)", "dS_full(F_stream)", "dh_full", "KB/h (range)"]
    rows = []
    for v in V:
        v0, v1 = v.cp[art0], v.cp[P]
        db_meta = v0[0] - c0[0]
        db_text = (v1[0] - v0[0]) - (c1[0] - c0[0])
        def rel(k):
            d = c1[k] - c0[k]
            return ((v1[k] - v0[k]) - d) / d if d else 0.0
        dins, dcyc, dt = rel(3), rel(4), rel(1)
        dcyc_meta = (v0[4] - c0[4]) / c0[4] if c0[4] else 0.0
        ds_b = db_meta + db_text * f_bytes
        ds_s = db_meta + db_text * f_stream
        dh = dcyc * h_text + dcyc_meta * h_meta
        if abs(dh) > 1e-6:
            # the variant removes the component: bytes it buys = +dS, hours it costs = -dh
            k1, k2 = sorted((ds_b / 1000 / -dh, ds_s / 1000 / -dh))
            kb = f"{k1:.0f} .. {k2:.0f}"
        else:
            kb = "n/a (no time change)"
        rows.append([v.name, f"{db_meta:+,}", f"{db_text:+,}", f"{100 * dins:+.2f}", f"{100 * dcyc:+.2f}",
                     f"{100 * dt:+.2f}", f"{100 * dcyc_meta:+.2f}", f"{ds_b:+,.0f}", f"{ds_s:+,.0f}",
                     f"{dh:+.2f}", kb])
    w = [max(len(h), *(len(r[i]) for r in rows)) for i, h in enumerate(hdr)]
    print("  ".join(h.rjust(w[i]) for i, h in enumerate(hdr)))
    for r in rows:
        print("  ".join(c.rjust(w[i]) for i, c in enumerate(r)))


if __name__ == '__main__':
    main()
