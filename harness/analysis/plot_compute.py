#!/usr/bin/env python3
"""Companion to plot_progress.py: the same attempts against four x axes in a 2 x 2 grid (1200 x 675, 16:9).

(a) calendar time, (b) cumulative GPU-hours (A100-h + CPU core-h / 16), (c) cumulative LLM tokens of all agents,
(d) number of experiments. Each panel: every attempt as a small dot (blue = measured on all of enwik9, grey ring =
estimated), the best measured result so far as a step line, and the award line. Below -300 KB dots are clamped.
Reads board/attempts.tsv and board/compute_series.tsv (make it with compute_series.py); writes
docs/img/progress-compute-{light,dark}.svg (+ .png via ImageMagick if available).
"""
import bisect, csv, datetime as dt, os, shutil, subprocess, sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from plot_progress import ROOT, THEMES, THRESHOLD_KB, BASE_S, FONT, load, esc, kb, tw  # noqa: E402

W, H = 1200, 675
Y_MIN, Y_MAX = -300.0, 1000.0


def series():
    with open(os.path.join(ROOT, "board", "compute_series.tsv")) as f:
        rows = list(csv.DictReader((l for l in f if not l.startswith("#")), delimiter="\t"))
    ts = [dt.datetime.strptime(r["hour_utc"], "%Y-%m-%dT%H:00Z") for r in rows]
    return ts, {k: [float(r[k]) for r in rows] for k in ("gpu_eq_h", "gpu_h", "cpu_core_h", "tokens")}


def at(ts, vals, t):  # cumulative value at time t (linear within the hour)
    i = bisect.bisect_right(ts, t) - 1
    if i < 0:
        return 0.0
    if i + 1 >= len(ts):
        return vals[-1]
    f = (t - ts[i]).total_seconds() / 3600
    return vals[i] + f * (vals[i + 1] - vals[i])


def render(rows, mode):
    th = THEMES[mode]
    ts, S = series()
    rows = sorted(rows, key=lambda r: r["t"])
    for i, r in enumerate(rows):
        r["n"] = i + 1
    t0 = min(r["t"] for r in rows) - dt.timedelta(hours=20)
    t_end = ts[-1]
    days = lambda t: (t - t0).total_seconds() / 86400
    panels = [
        ("Calendar time", lambda r: days(r["t"]), days(t_end), "days",
         [(days(dt.datetime(2026, 11, 18) + dt.timedelta(days=7 * k)),
           (dt.datetime(2026, 11, 18) + dt.timedelta(days=7 * k)).strftime("%b %-d")) for k in range(4)]),
        ("GPU-hours (A100; CPU core-h ÷ 16)", lambda r: at(ts, S["gpu_eq_h"], r["t"]), S["gpu_eq_h"][-1], "",
         [(v, f"{v:,}") for v in (0, 250, 500, 750, 1000)]),
        ("LLM tokens of all agents", lambda r: at(ts, S["tokens"], r["t"]), S["tokens"][-1], "",
         [(v * 1e9, f"{v} B" if v else "0") for v in (0, 1, 2, 3)]),
        ("Experiments", lambda r: r["n"], len(rows), "", [(v, str(v)) for v in (0, 50, 100, 150, 200, 250)]),
    ]
    o = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}" {FONT}>',
         f'<rect width="{W}" height="{H}" rx="10" fill="{th["surface"]}"/>']

    def text(x, y, s, size, fill, anchor="start", weight=None):
        w = f' font-weight="{weight}"' if weight else ""
        o.append(f'<text x="{x:.1f}" y="{y:.1f}" font-size="{size}" text-anchor="{anchor}" fill="{fill}"{w}>{esc(s)}</text>')

    gq, gg, cc, tk = S["gpu_eq_h"][-1], S["gpu_h"][-1], S["cpu_core_h"][-1], S["tokens"][-1]
    text(28, 46, f"What {len(rows)} AI-agent experiments on the Hutter Prize cost", 29, th["text"], weight="700")
    text(28, 78, f"KB saved vs cmix-neif 2.0 ({BASE_S:,} B); blue line = best measured so far. Totals: "
         f"{gg:,.0f} A100-h + {cc:,.0f} CPU core-h (≈ {gq:,.0f} GPU-h), {tk / 1e9:.1f} B tokens.", 16.5, th["text2"])
    # panel geometry
    ML, MR, GX = 86, 24, 70
    pw = (W - ML - MR - GX) / 2
    tops, ph = (138, 410), 190
    for k, (name, fx, xmax, unit, ticks) in enumerate(panels):
        px0 = ML + (k % 2) * (pw + GX)
        py0 = tops[k // 2]
        px1, py1 = px0 + pw, py0 + ph
        xm = xmax * 1.04
        X = lambda v: px0 + pw * v / xm
        Y = lambda v: py0 + ph * (Y_MAX - max(v, Y_MIN)) / (Y_MAX - Y_MIN)
        text(px0, py0 - 14, f"({'abcd'[k]}) {name}", 16, th["text"], weight="600")
        for v in (0, 500):
            o.append(f'<line x1="{px0}" x2="{px1}" y1="{Y(v):.1f}" y2="{Y(v):.1f}" stroke="{th["grid" if v else "text2"]}" '
                     f'stroke-width="{1 if v else 1.2}"/>')
        for v in (0, 500, THRESHOLD_KB):
            text(px0 - 8, Y(v) + 5, kb(v) if v else "0", 14, th["text2" if v != THRESHOLD_KB else "text"], "end")
        o.append(f'<line x1="{px0}" x2="{px1}" y1="{Y(THRESHOLD_KB):.1f}" y2="{Y(THRESHOLD_KB):.1f}" stroke="{th["text"]}" '
                 f'stroke-width="1.5" stroke-dasharray="6 4"/>')
        o.append(f'<line x1="{px0}" x2="{px1}" y1="{py1}" y2="{py1}" stroke="{th["axis"]}"/>')
        for v, s in ticks:
            if v <= xm:
                o.append(f'<line x1="{X(v):.1f}" x2="{X(v):.1f}" y1="{py1}" y2="{py1 + 5}" stroke="{th["axis"]}"/>')
                text(X(v), py1 + 21, s, 14, th["text2"], "middle")
        # dots: estimated first, measured on top
        for r in sorted(rows, key=lambda r: r["basis"] == "measured"):
            x, y = X(fx(r)), Y(r["kb"])
            if r["basis"] == "measured":
                o.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="3.6" fill="{th["accent"]}" stroke="{th["surface"]}" '
                         f'stroke-width="1"/>')
            else:
                o.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="2.6" fill="none" stroke="{th["ring"]}" stroke-width="1.1"/>')
        # best measured so far
        best, d = 0.0, f"M{X(0):.1f},{Y(0):.1f}"
        for r in rows:
            if r["basis"] == "measured" and r["kb"] > best:
                best = r["kb"]
                d += f" H{X(fx(r)):.1f} V{Y(best):.1f}"
        d += f" H{X(xmax):.1f}"
        o.append(f'<path d="{d}" fill="none" stroke="{th["accent"]}" stroke-width="2.6" stroke-linejoin="round"/>')
        o.append(f'<circle cx="{X(xmax):.1f}" cy="{Y(best):.1f}" r="4" fill="{th["accent"]}"/>')
        if k == 0:
            text(px0 + 6, Y(THRESHOLD_KB) - 8, "award line (+934 KB)", 14, th["text"])
            text(X(xmax) - 6, Y(best) - 12, f"best {kb(best)} KB", 15, th["text"], "end", "700")
    text(28, H - 14, "Blue dots: measured on all of enwik9. Grey rings: estimated from a slice. Below −300 KB: on the bottom "
         "edge. Tokens: every agent's transcript (95 % cache reads).", 13, th["muted"])
    o.append("</svg>")
    return "\n".join(o)


def main():
    rows = load()
    out = os.path.join(ROOT, "docs", "img")
    for mode in THEMES:
        p = os.path.join(out, f"progress-compute-{mode}.svg")
        with open(p, "w") as f:
            f.write(render(rows, mode))
        if shutil.which("convert"):
            subprocess.run(["convert", "-density", "192", p, p[:-4] + ".png"], check=False)
    print("wrote docs/img/progress-compute-{light,dark}")


if __name__ == "__main__":
    main()
