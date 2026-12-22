#!/usr/bin/env python3
"""Progress chart for README.md (also posted as a standalone image): KB of S saved vs cmix-neif 2.0 for every attempt,
in two panels on one y axis. Sized 1200 x 675 (16:9) with large type so it stays readable as a phone-sized image.

Left, "over time": every attempt by when its result came in, and a step line for the best measured result so far.
Right, "by area": the same attempts as one strip per group (family), with counts.
Fill encodes trust: filled = measured on the full data, hollow = estimated (extrapolated from a slice, predicted or
superseded; non-extrapolated estimates are dashed). Below -500 KB the axis is clamped to a floor band.

Labels: only the record steps of the best-measured line are labelled, with their `label` text from attempts.tsv (plain
English, a leading "^"/"<" is ignored); the newest record is the headline. Other rows' labels are kept as notes only.

Reads board/attempts.tsv, writes docs/img/progress-{light,dark}.svg (and .png if ImageMagick `convert` is available).
Standard library only. Usage: python3 harness/analysis/plot_progress.py [repo_root]
"""
import csv
import datetime as dt
import os
import shutil
import subprocess
import sys
import zlib

ROOT = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(__file__), "..", "..")
THRESHOLD_KB = 933.890  # 93,388,956 - 92,455,066: what an award needs
BASE_S, BEST_NOTE = 93_388_956, "as of Dec 11, 2026"
Y_MIN, Y_MAX = -500.0, 1000.0  # KB shown to scale; anything lower sits in the floor band

GROUPS = [  # fixed order; two-line names under each strip
    ("qat", "Retrain the", "transformer"),
    ("posthoc", "Edit the", "weights"),
    ("runtime", "Spend more", "CPU time"),
    ("explore", "Fresh-eyes", "explorers"),
]
THEMES = {  # accent = measured (reference palette slot 1); ring = estimated (de-emphasis grey)
    "light": dict(surface="#fcfcfb", text="#0b0b0b", text2="#52514e", muted="#8a8984", grid="#e6e5e0",
                  axis="#c3c2b7", band="#f3f2ee", accent="#2a78d6", ring="#a3a29c"),
    "dark": dict(surface="#1a1a19", text="#f0efec", text2="#c3c2b7", muted="#8f8e88", grid="#2e2e2c",
                 axis="#55544f", band="#232322", accent="#3987e5", ring="#7c7b76"),
}
W, H = 1200, 675
ML, MT = 78, 150                # left margin (tick labels), top of plot
SX1, STRIP_W = 1176, 96         # right edge of the by-area strips; strip width
PY1 = 540                       # bottom of the to-scale region (Y_MIN)
FY0, FY1 = PY1 + 8, PY1 + 36    # floor band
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


class Boxes:
    def __init__(self):
        self.b = []

    def free(self, x0, y0, x1, y1):
        return all(x1 < a0 or x0 > a1 or y1 < b0 or y0 > b1 for a0, b0, a1, b1 in self.b)

    def add(self, x0, y0, x1, y1):
        self.b.append((x0, y0, x1, y1))


def render(rows, mode):
    th = THEMES[mode]
    groups = list(GROUPS)
    for r in rows:
        if r["group"] not in [g[0] for g in groups]:
            groups.append((r["group"], r["group"], ""))
    sx0 = SX1 - STRIP_W * len(groups)
    px1 = sx0 - 24  # right edge of the time panel
    t0 = min(r["t"] for r in rows) - dt.timedelta(hours=20)
    t1 = max(r["t"] for r in rows) + dt.timedelta(hours=18)
    span = (t1 - t0).total_seconds()
    X = lambda t: ML + (px1 - ML) * (t - t0).total_seconds() / span
    Y = lambda v: MT + (PY1 - MT) * (Y_MAX - v) / (Y_MAX - Y_MIN)
    floor_y = (FY0 + FY1) / 2
    o = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}" {FONT}>',
         f'<rect width="{W}" height="{H}" rx="10" fill="{th["surface"]}"/>']
    boxes = Boxes()

    def dot(x, y, r, title, r0=5.0):
        if r["basis"] == "measured":
            return (f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{r0 + 0.8}" fill="{th["accent"]}" stroke="{th["surface"]}" '
                    f'stroke-width="1.6"><title>{esc(title)}</title></circle>')
        dash = '' if r["basis"] == "extrapolated" else ' stroke-dasharray="2.2 1.8"'
        return (f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{r0 - 0.8}" fill="none" stroke="{th["ring"]}" '
                f'stroke-width="1.5"{dash}><title>{esc(title)}</title></circle>')

    def title(r):
        return f'{r["id"]} ({r["group"]}): {kb(r["kb"])} KB, {r["basis"]}' + (f' - {r["label"].lstrip("^<")}' if r["label"] else "")

    def text(x, y, s, size, fill, anchor="start", weight=None):
        w = f' font-weight="{weight}"' if weight else ""
        o.append(f'<text x="{x:.1f}" y="{y:.1f}" font-size="{size}" text-anchor="{anchor}" fill="{fill}"{w}>{esc(s)}</text>')

    # --- title, subtitle, legend
    nmeas = sum(r["basis"] == "measured" for r in rows)
    text(ML - 50, 46, f"{len(rows)} experiments by a swarm of AI agents on the Hutter Prize (enwik9)", 29, th["text"],
         weight="700")
    text(ML - 50, 78, f"KB saved vs cmix-neif 2.0 ({BASE_S:,} B), the best entry so far and the code we started from. "
         "Higher is better.", 17, th["text2"])
    lx, ly = ML - 50, 113
    for b, s in (("measured", "measured on all of enwik9"), ("extrapolated", "estimated from a slice")):
        o.append(dot(lx + 6, ly - 5, dict(basis=b), "", r0=6).replace("<title></title>", ""))
        text(lx + 18, ly, s, 16, th["text"])
        lx += 40 + tw(s, 16)
    o.append(f'<line x1="{lx}" x2="{lx + 22}" y1="{ly - 5}" y2="{ly - 5}" stroke="{th["accent"]}" stroke-width="3"/>')
    text(lx + 30, ly, "best measured so far", 16, th["text"])
    text(sx0, MT - 12, "By area", 15, th["text2"], weight="600")
    text(ML, MT - 12, "Over time", 15, th["text2"], weight="600")

    # --- grid, axes, reference lines (span both panels: one y axis)
    for v in (-250, 250, 500, 750):
        y = Y(v)
        o.append(f'<line x1="{ML}" x2="{SX1}" y1="{y:.1f}" y2="{y:.1f}" stroke="{th["grid"]}" stroke-width="1"/>')
        text(ML - 10, y + 5, kb(v), 15, th["text2"], "end")
    o.append(f'<rect x="{ML}" y="{FY0}" width="{SX1 - ML}" height="{FY1 - FY0}" fill="{th["band"]}"/>')
    o.append(f'<line x1="{ML}" x2="{SX1}" y1="{PY1}" y2="{PY1}" stroke="{th["axis"]}" stroke-width="1"/>')
    text(ML - 10, PY1 + 5, "−500", 15, th["text2"], "end")
    text(ML - 10, floor_y + 5, "worse", 14, th["muted"], "end")
    y0, ya = Y(0), Y(THRESHOLD_KB)
    o.append(f'<line x1="{ML}" x2="{SX1}" y1="{y0:.1f}" y2="{y0:.1f}" stroke="{th["text2"]}" stroke-width="1.3"/>')
    text(ML - 10, y0 + 5, "0", 15, th["text"], "end")
    o.append(f'<line x1="{ML}" x2="{SX1}" y1="{ya:.1f}" y2="{ya:.1f}" stroke="{th["text"]}" stroke-width="1.8" '
             f'stroke-dasharray="7 5"/>')
    text(ML - 10, ya + 5, kb(THRESHOLD_KB), 15, th["text"], "end")
    s = f"Prize award line: 1 % better than cmix-neif 2.0 ({kb(THRESHOLD_KB)} KB)"
    text(ML + 6, ya - 9, s, 16, th["text"])
    boxes.add(ML, ya - 26, ML + 10 + tw(s, 16), ya - 3)
    # x ticks (time panel): weekly from the first day
    o.append(f'<line x1="{ML}" x2="{px1}" y1="{FY1}" y2="{FY1}" stroke="{th["axis"]}"/>')
    d = t0.replace(hour=0, minute=0) + dt.timedelta(days=1)
    while d < t1:
        x = X(d)
        o.append(f'<line x1="{x:.1f}" x2="{x:.1f}" y1="{FY1}" y2="{FY1 + 6}" stroke="{th["axis"]}"/>')
        text(x, FY1 + 24, f'{d.strftime("%b")} {d.day}', 15, th["text2"], "middle")
        d += dt.timedelta(days=7)

    # --- time panel: attempts (rows sharing a time stamp are spread 4 px apart)
    by_t = {}
    for r in rows:
        by_t.setdefault(r["time_utc"], []).append(r)
    pos = {}
    for rs in by_t.values():
        rs.sort(key=lambda r: -r["kb"])
        for i, r in enumerate(rs):
            x = X(r["t"]) + (i - (len(rs) - 1) / 2) * 4.0
            y = Y(r["kb"]) if r["kb"] >= Y_MIN else floor_y + jitter(r["id"], 8)
            pos[r["id"]] = (x, y)
    for r in sorted(rows, key=lambda r: r["basis"] == "measured"):  # measured on top
        x, y = pos[r["id"]]
        o.append(dot(x, y, r, title(r)))
        boxes.add(x - 5, y - 5, x + 5, y + 5)

    # best measured so far: a step line from the baseline (0) to the right edge
    best, pts, recs = 0.0, [(X(t0), 0.0)], []
    for r in sorted((r for r in rows if r["basis"] == "measured"), key=lambda r: r["t"]):
        if r["kb"] > best:
            pts.append((pos[r["id"]][0], r["kb"]))
            best = r["kb"]
            recs.append(r)
    tip = recs[-1] if recs else None
    path = f"M{pts[0][0]:.1f},{Y(pts[0][1]):.1f}"
    for (xa, va), (xb, vb) in zip(pts, pts[1:]):
        path += f" H{xb:.1f} V{Y(vb):.1f}"
    path += f" H{px1:.1f}"
    o.append(f'<path d="{path}" fill="none" stroke="{th["accent"]}" stroke-width="3" stroke-linejoin="round"/>')
    for x, v in pts[1:]:
        o.append(f'<circle cx="{x:.1f}" cy="{Y(v):.1f}" r="6.5" fill="{th["accent"]}" stroke="{th["surface"]}" stroke-width="2"/>')
    if tip:
        x, y = pos[tip["id"]][0], Y(best)
        ratio = 1e9 / (BASE_S - best * 1000)
        s1 = f"Best: {kb(best)} KB"
        s2 = tip["label"].lstrip("^<").strip() or "full compression run"
        s3 = f"S = {BASE_S - round(best * 1000):,} B, ratio {ratio:.2f}×, exact round trip"
        text(x - 12, y - 50, s1, 21, th["text"], "end", "700")
        text(x - 12, y - 28, s2, 15, th["text2"], "end")
        text(x - 12, y - 10, s3, 15, th["text2"], "end")
        wd = max(tw(s1, 21), tw(s2, 15), tw(s3, 15))
        boxes.add(x - 14 - wd, y - 70, x - 8, y - 4)
        # gap to the award, at the right edge of the time panel
        if best < THRESHOLD_KB:
            bx = px1 - 4
            o.append(f'<path d="M{bx - 5},{ya + 2:.1f} H{bx} V{y - 2:.1f} H{bx - 5}" fill="none" stroke="{th["text2"]}" '
                     f'stroke-width="1.3"/>')
            gm = ya + 30
            text(bx - 10, gm + 2, f"{kb(THRESHOLD_KB - best, False)} KB", 19, th["text"], "end", "700")
            text(bx - 10, gm + 21, "still to find", 15, th["text2"], "end")
            boxes.add(bx - 14 - tw("still to find", 15), gm - 18, bx, gm + 26)

    # earlier record steps: their plain-English label, placed near the dot (may float up with a leader line)
    def place(r):
        x, y = pos[r["id"]]
        s = r["label"].lstrip("^<").strip()
        w = tw(s, 15)
        near = [("end", x - 10, y + 5), ("start", x + 10, y + 5), ("middle", x, y - 12), ("start", x + 10, y + 26),
                ("start", x + 10, y + 46)]
        up = [(a, x + dx, y - 12 - 19 * k) for k in range(1, 14) for a, dx in (("start", -4), ("end", 4), ("middle", 0))]
        for anchor, tx, ty in near + up:
            x0 = tx - (w / 2 if anchor == "middle" else w if anchor == "end" else 0)
            long = ty < y - 14
            if x0 >= ML and x0 + w <= px1 - 4 and ty - 14 >= MT and boxes.free(x0 - 2, ty - 14, x0 + w + 2, ty + 4) \
                    and (not long or boxes.free(x - 1, ty + 6, x + 1, y - 16)):
                if long:
                    boxes.add(x - 1, ty + 6, x + 1, y - 8)
                    o.append(f'<line x1="{x:.1f}" x2="{x:.1f}" y1="{y - 8:.1f}" y2="{ty + 5:.1f}" stroke="{th["muted"]}" '
                             f'stroke-width="1"/>')
                text(tx, ty, s, 15, th["text2"], anchor)
                boxes.add(x0, ty - 13, x0 + w, ty + 3)
                return

    for r in reversed(recs[:-1]):
        if r["label"]:
            place(r)

    # --- by-area strips: same y axis; dots packed sideways around the strip centre
    sw = (SX1 - sx0) / len(groups)
    for k, (g, n1, n2) in enumerate(groups):
        rs = [r for r in rows if r["group"] == g]
        cx = sx0 + sw * (k + 0.5)
        if k:
            o.append(f'<line x1="{sx0 + sw * k:.1f}" x2="{sx0 + sw * k:.1f}" y1="{MT}" y2="{FY1}" stroke="{th["grid"]}"/>')
        placed = []
        half = sw / 2 - 6
        for r in sorted((r for r in rs if r["kb"] >= Y_MIN), key=lambda r: (r["basis"] != "measured", -r["kb"])):
            y = Y(r["kb"])
            x = cx
            for j in range(40):
                dx = ((j + 1) // 2) * 7.0 * (1 if j % 2 else -1)
                if abs(dx) > half:
                    x = cx + jitter(r["id"], half)
                    break
                if all((cx + dx - a) ** 2 + (y - b) ** 2 >= 7.0 ** 2 for a, b in placed):
                    x = cx + dx
                    break
            placed.append((x, y))
            o.append(dot(x, y, r, title(r), r0=4.3))
        nb = sum(r["kb"] < Y_MIN for r in rs)
        if nb:
            text(cx, floor_y + 5, f"{nb} below", 14, th["text2"], "middle")
        npos = sum(r["kb"] > 0 for r in rs)
        text(cx, FY1 + 22, n1, 15, th["text"], "middle")
        if n2:
            text(cx, FY1 + 40, n2, 15, th["text"], "middle")
        text(cx, FY1 + 60, f"{npos} of {len(rs)} > 0", 14, th["text2"], "middle")

    # --- footer
    tlast = max(r["t"] for r in rows)
    text(ML - 50, H - 16, f"Each dot is one experiment designed, run and scored by Claude Code agents, Nov 18 – {tlast:%b} {tlast.day}, "
         f"2026; {nmeas} measured on all of enwik9. Self-measured on our cluster; not yet submitted.", 14, th["muted"])
    o.append("</svg>")
    return "\n".join(o)


def main():
    rows = load()
    out = os.path.join(ROOT, "docs", "img")
    os.makedirs(out, exist_ok=True)
    for mode in THEMES:
        with open(os.path.join(out, f"progress-{mode}.svg"), "w") as f:
            f.write(render(rows, mode))
        if shutil.which("convert"):  # 2x PNG for posting; best effort
            svg = os.path.join(out, f"progress-{mode}.svg")
            subprocess.run(["convert", "-density", "192", svg, svg[:-4] + ".png"], check=False)
    meas = [r for r in rows if r["basis"] == "measured"]
    best = max(meas or rows, key=lambda r: r["kb"])
    print(f"{len(rows)} attempts; best measured: {best['id']} {best['kb']:+.1f} KB")


if __name__ == "__main__":
    main()
