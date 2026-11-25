#!/usr/bin/env python3
"""Progress chart for README.md: KB of S saved vs cmix-neif 2.0 for every attempt, in two panels on one y axis.

Left, "over time": every attempt by when its result came in, and a step line for the best measured result so far.
Right, "by area": the same attempts as one strip per group (family), with counts.
Fill encodes trust: filled = measured on the full data, hollow = extrapolated from a slice, dashed hollow = any other
basis (e.g. "predicted"). Below -500 KB the axis is clamped to a floor band (counted per group, not to scale).

Labels: a label starting with "^" (above the dot) or "<" (left of it) is drawn where it fits without overlapping
anything, cut to ~48 characters, with a leader line if it has to move up. A label without a prefix is drawn right of
its dot only if it is short (<= 48 characters) and fits; longer ones are notes and are not drawn. The best measured
result is labelled automatically. Unknown groups get a strip named by their key; unknown basis values draw as dashed rings.

Reads board/attempts.tsv, writes docs/img/progress-light.svg and docs/img/progress-dark.svg.
Standard library only. Usage: python3 harness/analysis/plot_progress.py [repo_root]
"""
import csv
import datetime as dt
import os
import sys
import zlib

ROOT = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(__file__), "..", "..")
THRESHOLD_KB = 933.890  # 93,388,956 - 92,455,066: what an award needs
Y_MIN, Y_MAX = -500.0, 1000.0  # KB shown to scale; anything lower sits in the floor band
LABEL_MAX = 48

GROUPS = [  # fixed order; short names wrap onto two lines under each strip
    ("qat", "Retraining", "transformer"),
    ("posthoc", "Editing", "weights"),
    ("runtime", "Spending", "run time"),
    ("explore", "Fresh", "explorers"),
]
THEMES = {  # accent = measured (reference palette slot 1); ring = extrapolated (de-emphasis grey)
    "light": dict(surface="#fcfcfb", text="#0b0b0b", text2="#52514e", muted="#8a8984", grid="#e6e5e0",
                  axis="#c3c2b7", band="#f3f2ee", accent="#2a78d6", ring="#8a8984"),
    "dark": dict(surface="#1a1a19", text="#f0efec", text2="#c3c2b7", muted="#8f8e88", grid="#2e2e2c",
                 axis="#55544f", band="#232322", accent="#3987e5", ring="#8f8e88"),
}
W, H = 880, 560
ML, MT = 62, 78                 # left margin (tick labels), top of plot
SX1, STRIP_W = 868, 67          # right edge of the by-area strips; minimum strip width (region grows with groups)
PY1 = 430                       # bottom of the to-scale region (Y_MIN)
FY0, FY1 = PY1 + 8, PY1 + 34    # floor band
FONT = "font-family=\"-apple-system,BlinkMacSystemFont,'Segoe UI',Helvetica,Arial,sans-serif\""


def load():
    rows = []
    with open(os.path.join(ROOT, "board", "attempts.tsv")) as f:
        lines = [l for l in f if not l.startswith("#")]
    for r in csv.DictReader(lines, delimiter="\t"):
        if not r.get("time_utc"):
            continue
        r["t"] = dt.datetime.strptime(r["time_utc"].strip(), "%Y-%m-%dT%H:%MZ")
        r["kb"] = float(r["saved_kb"])
        r["basis"] = (r.get("basis") or "extrapolated").strip()
        r["label"] = (r.get("label") or "").strip()
        r["group"] = r["group"].strip()
        rows.append(r)
    return rows


def esc(s):
    return s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def kb(v, sign=True):
    s = f"{v:+,.0f}" if sign else f"{v:,.0f}"
    return s.replace("-", "−")


def tw(s, size):  # rough text width for a sans face
    return 0.56 * size * len(s)


def jitter(key, amp):  # deterministic, in [-amp, amp]
    return ((zlib.crc32(key.encode()) % 1000) / 999 - 0.5) * 2 * amp


def cut(s):
    if len(s) <= LABEL_MAX:
        return s
    s = s[:LABEL_MAX - 1]
    return s[:s.rfind(" ")].rstrip(" ,;:(") + "…" if " " in s else s + "…"


class Boxes:
    def __init__(self):
        self.b = []

    def free(self, x0, y0, x1, y1):
        return all(x1 < a0 or x0 > a1 or y1 < b0 or y0 > b1 for a0, b0, a1, b1 in self.b)

    def add(self, x0, y0, x1, y1):
        self.b.append((x0, y0, x1, y1))


def render(rows, mode):
    th = THEMES[mode]
    groups = [g for g in GROUPS]
    for r in rows:
        if r["group"] not in [g[0] for g in groups]:
            groups.append((r["group"], r["group"], ""))
    sx0 = SX1 - STRIP_W * max(4, len(groups))
    px1 = sx0 - 18  # right edge of the time panel
    t0 = min(r["t"] for r in rows).replace(hour=12, minute=0) - dt.timedelta(hours=6)
    t1 = max(r["t"] for r in rows) + dt.timedelta(hours=6)
    span = (t1 - t0).total_seconds()
    X = lambda t: ML + (px1 - ML) * (t - t0).total_seconds() / span
    Y = lambda v: MT + (PY1 - MT) * (Y_MAX - v) / (Y_MAX - Y_MIN)
    floor_y = (FY0 + FY1) / 2
    o = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}" {FONT}>',
         f'<rect width="{W}" height="{H}" rx="8" fill="{th["surface"]}"/>']
    boxes = Boxes()

    def dot(x, y, r, title, r0=4.0):
        if r["basis"] == "measured":
            return (f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{r0 + 0.5}" fill="{th["accent"]}" stroke="{th["surface"]}" '
                    f'stroke-width="1.5"><title>{esc(title)}</title></circle>')
        dash = '' if r["basis"] == "extrapolated" else ' stroke-dasharray="2 1.6"'
        return (f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{r0 - 0.6}" fill="none" stroke="{th["ring"]}" '
                f'stroke-width="1.4"{dash}><title>{esc(title)}</title></circle>')

    def title(r):
        return f'{r["id"]} ({r["group"]}): {kb(r["kb"])} KB, {r["basis"]}' + (f' - {r["label"].lstrip("^<")}' if r["label"] else "")

    # --- header: legend (trust) and what the axis means
    bases = sorted({r["basis"] for r in rows} - {"measured", "extrapolated"})
    lx, ly = ML, 22
    items = [("measured", "measured on the full data"), ("extrapolated", "extrapolated from a slice")]
    items += [(b, b) for b in bases]
    for b, text in items:
        o.append(dot(lx + 5, ly - 4, dict(basis=b), "", r0=4.5).replace("<title></title>", ""))
        o.append(f'<text x="{lx + 15}" y="{ly}" font-size="12.5" fill="{th["text"]}">{esc(text)}</text>')
        lx += 30 + tw(text, 12.5)
    o.append(f'<line x1="{lx}" x2="{lx + 18}" y1="{ly - 4}" y2="{ly - 4}" stroke="{th["accent"]}" stroke-width="2"/>'
             f'<text x="{lx + 24}" y="{ly}" font-size="12.5" fill="{th["text"]}">best measured so far</text>')
    o.append(f'<text x="{ML}" y="{ly + 22}" font-size="12" fill="{th["text2"]}">KB of S saved vs cmix-neif 2.0 '
             f'(93,388,956 B). Higher is better; run time is charged at 85 KB per extra CPU-hour.</text>')
    o.append(f'<text x="{ML}" y="{MT - 10}" font-size="12" font-weight="600" fill="{th["text2"]}">Over time</text>')
    o.append(f'<text x="{sx0}" y="{MT - 10}" font-size="12" font-weight="600" fill="{th["text2"]}">By area</text>')

    # --- grid, axes, reference lines (span both panels: one y axis)
    for v in (-250, 250, 500, 750):
        y = Y(v)
        o.append(f'<line x1="{ML}" x2="{SX1}" y1="{y:.1f}" y2="{y:.1f}" stroke="{th["grid"]}" stroke-width="1"/>')
        o.append(f'<text x="{ML - 8}" y="{y + 4:.1f}" font-size="11" text-anchor="end" fill="{th["text2"]}">{kb(v)}</text>')
    o.append(f'<rect x="{ML}" y="{FY0}" width="{SX1 - ML}" height="{FY1 - FY0}" fill="{th["band"]}"/>')
    o.append(f'<line x1="{ML}" x2="{SX1}" y1="{PY1}" y2="{PY1}" stroke="{th["axis"]}" stroke-width="1"/>')
    o.append(f'<text x="{ML - 8}" y="{PY1 + 4}" font-size="11" text-anchor="end" fill="{th["text2"]}">−500</text>')
    o.append(f'<text x="{ML - 8}" y="{floor_y + 4:.1f}" font-size="11" text-anchor="end" fill="{th["text2"]}">&lt; −500</text>')
    y0, ya = Y(0), Y(THRESHOLD_KB)
    o.append(f'<line x1="{ML}" x2="{SX1}" y1="{y0:.1f}" y2="{y0:.1f}" stroke="{th["text2"]}" stroke-width="1.2"/>')
    o.append(f'<text x="{ML - 8}" y="{y0 + 4:.1f}" font-size="11" text-anchor="end" fill="{th["text"]}">0</text>')
    o.append(f'<line x1="{ML}" x2="{SX1}" y1="{ya:.1f}" y2="{ya:.1f}" stroke="{th["text"]}" stroke-width="1.5" '
             f'stroke-dasharray="6 4"/>')
    o.append(f'<text x="{ML - 8}" y="{ya + 4:.1f}" font-size="11" text-anchor="end" fill="{th["text"]}">{kb(THRESHOLD_KB)}</text>')
    t = f'Award threshold: S ≤ 92,455,066 B ({kb(THRESHOLD_KB)} KB)'
    o.append(f'<text x="{ML + 4}" y="{ya - 7:.1f}" font-size="12" fill="{th["text"]}">{t}</text>')
    boxes.add(ML, ya - 20, ML + 8 + tw(t, 12), ya - 3)
    # x ticks (time panel): daily at midnight
    o.append(f'<line x1="{ML}" x2="{px1}" y1="{FY1}" y2="{FY1}" stroke="{th["axis"]}"/>')
    d = t0.replace(hour=0, minute=0) + dt.timedelta(days=1)
    while d < t1:
        x = X(d)
        o.append(f'<line x1="{x:.1f}" x2="{x:.1f}" y1="{FY1}" y2="{FY1 + 5}" stroke="{th["axis"]}"/>')
        o.append(f'<text x="{x:.1f}" y="{FY1 + 19}" font-size="11" text-anchor="middle" fill="{th["text2"]}">'
                 f'{d.strftime("%b")} {d.day}</text>')
        d += dt.timedelta(days=1)

    # --- time panel: attempts (rows sharing a time stamp are spread 3.5 px apart)
    by_t = {}
    for r in rows:
        by_t.setdefault(r["time_utc"], []).append(r)
    pos = {}
    for rs in by_t.values():
        rs.sort(key=lambda r: -r["kb"])
        for i, r in enumerate(rs):
            x = X(r["t"]) + (i - (len(rs) - 1) / 2) * 3.5
            y = Y(r["kb"]) if r["kb"] >= Y_MIN else floor_y + jitter(r["id"], 7)
            pos[r["id"]] = (x, y)
    for r in sorted(rows, key=lambda r: r["basis"] == "measured"):  # measured on top
        x, y = pos[r["id"]]
        o.append(dot(x, y, r, title(r)))
        boxes.add(x - 4, y - 4, x + 4, y + 4)

    # best measured so far: a step line from the baseline (0) to the right edge
    best, pts = 0.0, [(X(t0), 0.0)]
    tip = None
    for r in sorted((r for r in rows if r["basis"] == "measured"), key=lambda r: r["t"]):
        if r["kb"] > best:
            pts.append((pos[r["id"]][0], r["kb"]))
            best, tip = r["kb"], r
    path = f"M{pts[0][0]:.1f},{Y(pts[0][1]):.1f}"
    for (xa, va), (xb, vb) in zip(pts, pts[1:]):
        path += f" H{xb:.1f} V{Y(vb):.1f}"
    path += f" H{px1:.1f}"
    o.append(f'<path d="{path}" fill="none" stroke="{th["accent"]}" stroke-width="2" stroke-linejoin="round"/>')
    for x, v in pts[1:]:
        o.append(f'<circle cx="{x:.1f}" cy="{Y(v):.1f}" r="5" fill="{th["accent"]}" stroke="{th["surface"]}" stroke-width="2"/>')
    if tip:
        x, y = pos[tip["id"]][0], Y(best)
        s1 = f"Best measured: {kb(best)} KB"
        s2 = f"{tip['id']}, full compression run"
        wd = max(tw(s1, 12.5), tw(s2, 11))
        o.append(f'<text x="{x - 8:.1f}" y="{y - 26:.1f}" font-size="12.5" font-weight="600" text-anchor="end" '
                 f'fill="{th["text"]}">{esc(s1)}</text>')
        o.append(f'<text x="{x - 8:.1f}" y="{y - 12:.1f}" font-size="11" text-anchor="end" fill="{th["text2"]}">{esc(s2)}</text>')
        boxes.add(x - 10 - wd, y - 38, x - 6, y - 8)
        # gap to the award, at the right edge of the time panel
        if best < THRESHOLD_KB:
            bx = px1 - 6
            o.append(f'<path d="M{bx - 4},{ya + 2:.1f} H{bx} V{y - 2:.1f} H{bx - 4}" fill="none" stroke="{th["text2"]}" '
                     f'stroke-width="1"/>')
            gm = (ya + y) / 2
            s1, s2 = f"{kb(THRESHOLD_KB - best, False)} KB", "still to find"
            o.append(f'<text x="{bx - 8}" y="{gm - 2:.1f}" font-size="13" font-weight="600" text-anchor="end" '
                     f'fill="{th["text"]}">{s1}</text>')
            o.append(f'<text x="{bx - 8}" y="{gm + 13:.1f}" font-size="11" text-anchor="end" fill="{th["text2"]}">{s2}</text>')
            boxes.add(bx - 12 - tw(s2, 11), gm - 16, bx, gm + 16)

    # labels: curated ("^" above, "<" left; may float up with a leader line), then short plain ones (right of
    # the dot, no leader); a label that would overlap anything is dropped
    def place(r, cands, leader):
        x, y = pos[r["id"]]
        s = esc(cut(r["label"].lstrip("^<").strip()))
        w = tw(s, 11)
        ink = th["text2"] if r["kb"] >= 0 else th["muted"]
        for anchor, tx, ty in cands:
            x0 = tx - (w / 2 if anchor == "middle" else w if anchor == "end" else 0)
            long = leader and ty < y - 12
            if x0 >= ML and x0 + w <= px1 - 4 and ty - 11 >= MT and boxes.free(x0 - 2, ty - 11, x0 + w + 2, ty + 3) \
                    and (not long or boxes.free(x - 1, ty + 4, x + 1, y - 14)):
                if long:
                    boxes.add(x - 1, ty + 4, x + 1, y - 6)
                    o.append(f'<line x1="{x:.1f}" x2="{x:.1f}" y1="{y - 5:.1f}" y2="{ty + 3:.1f}" stroke="{th["muted"]}" '
                             f'stroke-width="0.8"/>')
                o.append(f'<text x="{tx:.1f}" y="{ty:.1f}" font-size="11" text-anchor="{anchor}" fill="{ink}">{s}</text>')
                boxes.add(x0, ty - 10, x0 + w, ty + 2)
                return

    vis = [r for r in rows if r["label"] and r is not tip and r["kb"] >= Y_MIN]
    for r in sorted((r for r in vis if r["label"][0] in "^<"), key=lambda r: r["t"], reverse=True):  # newest first
        x, y = pos[r["id"]]
        near = [("middle", x, y - 9), ("end", x - 7, y - 9), ("start", x + 7, y - 9), ("end", x - 7, y + 4)]
        if r["label"][0] == "<":
            near = [near[3], near[1], near[0], near[2]]
        up = [(a, x + dx, y - 9 - 14 * k) for k in range(1, 16) for a, dx in (("end", 4), ("start", -4), ("middle", 0))]
        place(r, near + up if r["kb"] >= 0 else near, r["kb"] >= 0)  # only results above 0 may float up
    for r in sorted((r for r in vis if r["label"][0] not in "^<" and len(r["label"]) <= LABEL_MAX), key=lambda r: -r["kb"]):
        x, y = pos[r["id"]]
        place(r, [("start", x + 7, y + 4), ("end", x - 7, y + 4), ("middle", x, y - 9)], False)

    # --- by-area strips: same y axis; dots packed sideways around the strip centre
    sw = (SX1 - sx0) / len(groups)
    for k, (g, n1, n2) in enumerate(groups):
        rs = [r for r in rows if r["group"] == g]
        cx = sx0 + sw * (k + 0.5)
        if k:
            o.append(f'<line x1="{sx0 + sw * k:.1f}" x2="{sx0 + sw * k:.1f}" y1="{MT}" y2="{FY1}" stroke="{th["grid"]}"/>')
        placed = []
        half = sw / 2 - 5
        for r in sorted((r for r in rs if r["kb"] >= Y_MIN), key=lambda r: (r["basis"] != "measured", -r["kb"])):
            y = Y(r["kb"])
            x = cx
            for j in range(40):
                dx = ((j + 1) // 2) * 6.2 * (1 if j % 2 else -1)
                if abs(dx) > half:
                    x = cx + jitter(r["id"], half)
                    break
                if all((cx + dx - a) ** 2 + (y - b) ** 2 >= 6.0 ** 2 for a, b in placed):
                    x = cx + dx
                    break
            placed.append((x, y))
            o.append(dot(x, y, r, title(r), r0=3.6))
        nb = sum(r["kb"] < Y_MIN for r in rs)
        if nb:
            o.append(f'<text x="{cx:.1f}" y="{floor_y + 4:.1f}" font-size="11" text-anchor="middle" '
                     f'fill="{th["text2"]}">{nb} below</text>')
        npos = sum(r["kb"] > 0 for r in rs)
        o.append(f'<text x="{cx:.1f}" y="{FY1 + 17}" font-size="11" text-anchor="middle" fill="{th["text"]}">{esc(n1)}</text>')
        if n2:
            o.append(f'<text x="{cx:.1f}" y="{FY1 + 31}" font-size="11" text-anchor="middle" fill="{th["text"]}">{esc(n2)}</text>')
        o.append(f'<text x="{cx:.1f}" y="{FY1 + 47}" font-size="10.5" text-anchor="middle" fill="{th["text2"]}">'
                 f'{len(rs)} tried</text>')
        o.append(f'<text x="{cx:.1f}" y="{FY1 + 61}" font-size="10.5" text-anchor="middle" fill="{th["text2"]}">'
                 f'{npos} above 0</text>')

    # --- footer
    o.append(f'<text x="{ML}" y="{H - 14}" font-size="11" fill="{th["muted"]}">{len(rows)} attempts. '
             f'Results below −500 KB are clamped into the shaded band. Every row: board/attempts.tsv</text>')
    o.append("</svg>")
    return "\n".join(o)


def main():
    rows = load()
    out = os.path.join(ROOT, "docs", "img")
    os.makedirs(out, exist_ok=True)
    for mode in THEMES:
        with open(os.path.join(out, f"progress-{mode}.svg"), "w") as f:
            f.write(render(rows, mode))
    meas = [r for r in rows if r["basis"] == "measured"]
    best = max(meas or rows, key=lambda r: r["kb"])
    print(f"{len(rows)} attempts; best measured: {best['id']} {best['kb']:+.1f} KB")


if __name__ == "__main__":
    main()
