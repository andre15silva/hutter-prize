#!/usr/bin/env python3
"""Progress chart for README.md: every attempt as a dot, time on x, S saved vs cmix-neif 2.0 on y.

Reads board/attempts.tsv, writes docs/img/progress-light.svg and docs/img/progress-dark.svg.
Standard library only. Usage: python3 harness/analysis/plot_progress.py [repo_root]
"""
import csv
import datetime as dt
import math
import os
import sys

ROOT = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(__file__), "..", "..")
THRESHOLD_KB = 933.890  # 93,388,956 - 92,455,066: what an award needs
Y_MIN, Y_MAX = -2.0, 1.15  # MB shown; anything lower is drawn as "off scale"

GROUPS = [  # fixed categorical order (reference palette slots 1-3; validated all-pairs in both modes)
    ("qat", "Retraining the transformer", "#2a78d6", "#3987e5"),
    ("posthoc", "Editing shipped weights", "#eb6834", "#d95926"),
    ("runtime", "Spending run time", "#1baf7a", "#199e70"),
    ("explore", "Fresh-context explorers", "#eda100", "#c98500"),
]
THEMES = {
    "light": dict(surface="#fcfcfb", text="#0b0b0b", text2="#52514e", muted="#8a8984", grid="#e6e5e0", axis="#bdbcb6"),
    "dark": dict(surface="#1a1a19", text="#f0efec", text2="#c3c2b7", muted="#8f8e88", grid="#2e2e2c", axis="#55544f"),
}
W, H = 880, 470
ML, MR, MT, MB = 64, 24, 92, 46  # plot margins


def load():
    rows = []
    with open(os.path.join(ROOT, "board", "attempts.tsv")) as f:
        lines = [l for l in f if not l.startswith("#")]
    for r in csv.DictReader(lines, delimiter="\t"):
        r["t"] = dt.datetime.strptime(r["time_utc"], "%Y-%m-%dT%H:%MZ")
        r["mb"] = float(r["saved_kb"]) / 1000.0
        rows.append(r)
    return rows


def esc(s):
    return s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def render(rows, mode):
    th = THEMES[mode]
    col = {g: (lc if mode == "light" else dc) for g, _, lc, dc in GROUPS}
    t0 = min(r["t"] for r in rows).replace(hour=12, minute=0) - dt.timedelta(hours=6)
    t1 = max(r["t"] for r in rows) + dt.timedelta(hours=8)
    span = (t1 - t0).total_seconds()
    pw, ph = W - ML - MR, H - MT - MB
    X = lambda t: ML + pw * (t - t0).total_seconds() / span
    Y = lambda mb: MT + ph * (Y_MAX - mb) / (Y_MAX - Y_MIN)
    font = "font-family=\"-apple-system,BlinkMacSystemFont,'Segoe UI',Helvetica,Arial,sans-serif\""
    o = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}" {font}>',
         f'<rect width="{W}" height="{H}" rx="8" fill="{th["surface"]}"/>']
    # legend (one row) + basis key
    lx = ML
    for g, name, *_ in GROUPS:
        o.append(f'<circle cx="{lx + 5}" cy="22" r="5" fill="{col[g]}"/>')
        o.append(f'<text x="{lx + 15}" y="26" font-size="12.5" fill="{th["text"]}">{esc(name)}</text>')
        lx += 22 + 7.0 * len(name)
    o.append(f'<circle cx="{ML + 5}" cy="46" r="4.5" fill="{th["text2"]}"/>'
             f'<text x="{ML + 15}" y="50" font-size="12" fill="{th["text2"]}">measured on the full data</text>'
             f'<circle cx="{ML + 185}" cy="46" r="4" fill="{th["surface"]}" stroke="{th["text2"]}" stroke-width="1.6"/>'
             f'<text x="{ML + 195}" y="50" font-size="12" fill="{th["text2"]}">extrapolated from a slice of the data</text>')
    o.append(f'<text x="{ML}" y="72" font-size="11.5" fill="{th["muted"]}">Run time is charged at 85 KB per extra CPU-hour. '
             f'Higher is better; above the dashed line would win the prize.</text>')
    # y grid + labels
    v = math.ceil(Y_MIN * 2) / 2
    while v <= Y_MAX + 1e-9:
        y = Y(v)
        o.append(f'<line x1="{ML}" x2="{W - MR}" y1="{y:.1f}" y2="{y:.1f}" stroke="{th["grid"]}" stroke-width="1"/>')
        lab = "0" if abs(v) < 1e-9 else f"{v:+.1f}".replace("-", "−")
        o.append(f'<text x="{ML - 8}" y="{y + 4:.1f}" font-size="11" text-anchor="end" fill="{th["text2"]}">{lab}</text>')
        v += 0.5
    o.append(f'<text transform="translate(16,{MT + ph / 2:.0f}) rotate(-90)" font-size="11.5" text-anchor="middle" '
             f'fill="{th["text2"]}">S saved vs cmix-neif 2.0 (MB)</text>')
    # x ticks: every 12 h while they fit, then daily at midnight (date only)
    step_h = 12 if span / 3600 / 12 * 80 < pw else 24
    t = t0.replace(minute=0, hour=(t0.hour // step_h) * step_h) + dt.timedelta(hours=step_h)
    while t < t1:
        x = X(t)
        o.append(f'<line x1="{x:.1f}" x2="{x:.1f}" y1="{MT + ph}" y2="{MT + ph + 5}" stroke="{th["axis"]}"/>')
        lab = t.strftime("%b %d") + ("" if step_h == 24 else t.strftime(" %H:%M"))
        o.append(f'<text x="{x:.1f}" y="{MT + ph + 19}" font-size="11" text-anchor="middle" fill="{th["text2"]}">{lab}</text>')
        t += dt.timedelta(hours=step_h)
    o.append(f'<line x1="{ML}" x2="{W - MR}" y1="{MT + ph}" y2="{MT + ph}" stroke="{th["axis"]}"/>')
    # reference lines
    y0, yt = Y(0), Y(THRESHOLD_KB / 1000)
    o.append(f'<line x1="{ML}" x2="{W - MR}" y1="{y0:.1f}" y2="{y0:.1f}" stroke="{th["text2"]}" stroke-width="1.5"/>')
    o.append(f'<text x="{ML + 4}" y="{y0 - 6:.1f}" font-size="11.5" text-anchor="start" fill="{th["text2"]}">'
             f'cmix-neif 2.0, best entry (93,388,956 B)</text>')  # left: new bests land on the right end of this line
    o.append(f'<line x1="{ML}" x2="{W - MR}" y1="{yt:.1f}" y2="{yt:.1f}" stroke="{th["text"]}" stroke-width="1.5" stroke-dasharray="6 4"/>')
    o.append(f'<text x="{W - MR - 4}" y="{yt - 6:.1f}" font-size="11.5" text-anchor="end" fill="{th["text"]}">'
             f'award threshold: −1 % (S ≤ 92,455,066 B)</text>')
    # points: spread rows that share a time stamp so they do not sit on top of each other
    by_t = {}
    for r in rows:
        by_t.setdefault((r["time_utc"], r["group"]), []).append(r)
    off = []
    for (_, g), rs in by_t.items():
        rs.sort(key=lambda r: -r["mb"])
        n = len(rs)
        vis = [r for r in rs if r["mb"] >= Y_MIN]
        for i, r in enumerate(vis):
            x = X(r["t"]) + (i - (len(vis) - 1) / 2) * 7
            y = Y(r["mb"])
            if r["basis"] == "measured":
                o.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="5" fill="{col[g]}" stroke="{th["surface"]}" stroke-width="2">'
                         f'<title>{esc(r["id"])}: {r["mb"] * 1000:+,.0f} KB (measured)</title></circle>')
            else:
                o.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="4.2" fill="{th["surface"]}" stroke="{col[g]}" stroke-width="1.8">'
                         f'<title>{esc(r["id"])}: {r["mb"] * 1000:+,.0f} KB (extrapolated)</title></circle>')
            if r["label"]:  # a leading "<" puts the label left of the dot, "^" above it
                if r["label"].startswith("^"):
                    o.append(f'<text x="{x:.1f}" y="{y - 10:.1f}" font-size="11" text-anchor="middle" '
                             f'fill="{th["text"]}">{esc(r["label"][1:])}</text>')
                else:
                    left = r["label"].startswith("<")
                    lab = r["label"].lstrip("<")
                    o.append(f'<text x="{x + (-9 if left else 9):.1f}" y="{y + 4:.1f}" font-size="11" '
                             f'text-anchor="{"end" if left else "start"}" fill="{th["text"]}">{esc(lab)}</text>')
    # off-scale rows: one marker per group and cluster of nearby times (within 6 h); markers whose labels would
    # overlap are shifted right (the triangle stays at its time)
    marks = []
    for g, *_ in GROUPS:
        below = sorted((r for r in rows if r["group"] == g and r["mb"] < Y_MIN), key=lambda r: r["t"])
        clusters = []
        for r in below:
            if clusters and (r["t"] - clusters[-1][-1]["t"]) <= dt.timedelta(hours=6):
                clusters[-1].append(r)
            else:
                clusters.append([r])
        for c in clusters:
            worst = min(r["mb"] for r in c)
            worst_s = (f"{worst:,.0f}" if worst <= -10 else f"{worst:.1f}").replace("-", "−")
            lab = f"{worst_s} MB" if len(c) == 1 else f"{len(c)}, to {worst_s} MB"
            marks.append((X(c[0]["t"] + (c[-1]["t"] - c[0]["t"]) / 2), g, lab))
    yb = Y(Y_MIN) - 4
    marks.sort()
    for i, (x, g, lab) in enumerate(marks):
        o.append(f'<path d="M{x - 5:.1f},{yb - 7:.1f} L{x + 5:.1f},{yb - 7:.1f} L{x:.1f},{yb:.1f} Z" fill="{col[g]}"/>')
        nxt = marks[i + 1][0] - 7 if i + 1 < len(marks) else W - MR
        if x + 9 + 5.8 * len(lab) < nxt:  # label only if it fits before the next marker (all values are in the TSV)
            o.append(f'<text x="{x + 9:.1f}" y="{yb - 1:.1f}" font-size="10.5" fill="{th["text2"]}">{esc(lab)}</text>')
    o.append("</svg>")
    return "\n".join(o)


def main():
    rows = load()
    out = os.path.join(ROOT, "docs", "img")
    os.makedirs(out, exist_ok=True)
    for mode in THEMES:
        with open(os.path.join(out, f"progress-{mode}.svg"), "w") as f:
            f.write(render(rows, mode))
    best = max(rows, key=lambda r: r["mb"])
    print(f"{len(rows)} attempts; best: {best['id']} {best['mb'] * 1000:+.1f} KB")


if __name__ == "__main__":
    main()
