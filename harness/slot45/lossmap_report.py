#!/usr/bin/env python3
"""Slot 45 M1/M5 report from lossmap.py's JSON (+ M5 from the dumps and forced.c's flags).

lossmap_report.py LOSSMAP.json STREAM_RATE.tsv FORCED.u8 label=DUMP ... > report.txt ; writes LOSSMAP.summary.json
"""
import json
import sys

import numpy as np

DT = np.dtype([('pos', '<u4'), ('c', 'u1'), ('fl', 'u1'), ('mb', 'u1'), ('ml', 'u1'),
               ('fin', '<f4'), ('tf', '<f4'), ('fx', '<f4'), ('pp', '<f4')])
PAYLOAD_P2 = 85_803_957
NICE = {"meta": "XML metadata (blocks)", "textstart": "text start (dict, names, census tmpl)", "redirect": "redirects",
        "pagehead": "page head/comment lines", "unicode": "non-English: Unicode", "interlang": "non-English: interlang links",
        "table": "tables", "template": "templates/infobox", "link": "links", "number": "numbers/dates/IDs",
        "rareword": "rare/unknown words (spelled)", "markup": "wiki markup", "prose": "prose"}


def A(x):
    return np.array(x)


def main():
    lm = json.load(open(sys.argv[1]))
    rates = [ln.split() for ln in open(sys.argv[2]) if ln[0].isdigit()]
    forced = np.memmap(sys.argv[3], np.uint8, mode="r")
    dumps = dict(a.split("=", 1) for a in sys.argv[4:])
    P, T, Z = lm["prim"], lm["tok"], lm["zones"]
    zb = lm["zone_bounds"]
    out = {}

    def table(lab, rng, zsel=None, title=""):
        R = lm["dumps"][lab][rng]
        g = {k: A(v) for k, v in R.items() if isinstance(v, list) and k != "span"}
        if zsel is not None:
            g = {k: v[zsel] for k, v in g.items()}
        else:
            g = {k: v.sum(0) for k, v in g.items()}
        n, fin, tf, fx, pp = (g[k].sum(-1) for k in ("n", "fin", "tf", "fx", "pp"))
        win = g["win_n"].sum(-1)
        btf, bfx, bpp = (g[k].sum(-1) for k in ("best_tf", "best_fx", "best_pp"))
        N, F, TF = n.sum(), fin.sum(), tf.sum()
        print("\n### %s — %s, range %s (%.2f MB of stream, final %.0f B, %.4f bits/B; tf alone %.4f)" % (
            title, lab, rng, N / 1e6, F / 8, F / N, TF / N))
        print("| class | bytes % | final bits % | bits/B final | tf | fxcm | PPMd | CM gain tf-final (bits/B) | share of CM gain"
              " | bytes final<tf % | best single expert tf/fx/pp % |")
        print("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|")
        rows = {}
        for i, p in enumerate(P):
            if n[i] < 1:
                continue
            gain = tf[i] - fin[i]
            rows[p] = dict(bytes=n[i], fin=fin[i], tf=tf[i], fx=fx[i], pp=pp[i])
            print("| %s | %.2f | %.2f | %.3f | %.3f | %.3f | %.3f | %.3f | %.1f %% | %.1f | %.0f/%.0f/%.0f |" % (
                NICE[p], 100 * n[i] / N, 100 * fin[i] / F, fin[i] / n[i], tf[i] / n[i], fx[i] / n[i], pp[i] / n[i],
                gain / n[i], 100 * gain / max(TF - F, 1), 100 * win[i] / n[i], 100 * btf[i] / n[i], 100 * bfx[i] / n[i],
                100 * bpp[i] / n[i]))
        print("| **all** | 100 | 100 | %.3f | %.3f | %.3f | %.3f | %.3f | 100 %% | %.1f | %.0f/%.0f/%.0f |" % (
            F / N, TF / N, fx.sum() / N, pp.sum() / N, (TF - F) / N, 100 * win.sum() / N, 100 * btf.sum() / N,
            100 * bfx.sum() / N, 100 * bpp.sum() / N))
        # token type x class (final bits share)
        return rows, g

    # ---- M1 main table: p2l2x20 articles 18.9-49.6 (and 49.6-75.2 when present)
    art = Z.index("articles1")
    for lab in dumps:
        for rng in lm["dumps"][lab]:
            if rng in ("0-13.0", "13.0-18.9") or lm["dumps"][lab][rng]["span"][1] - lm["dumps"][lab][rng]["span"][0] < 1e6:
                continue
            rows, g = table(lab, rng, art, "articles")
            out.setdefault(lab, {})[rng] = {k: {kk: float(vv) for kk, vv in v.items()} for k, v in rows.items()}
    # head zones (exact, complete)
    for lab in dumps:
        R = lm["dumps"][lab]["0-13.0"]; R2 = lm["dumps"][lab]["13.0-18.9"]
        for nm, RR in (("metadata blocks 0-13.0", R), ("text start + redirects 13.0-18.9", R2)):
            n = A(RR["n"]).sum(); f = A(RR["fin"]).sum(); t = A(RR["tf"]).sum()
            print("\n%s %s: %.2f MB stream, final %.0f B (%.3f bits/B), tf %.3f bits/B" % (lab, nm, n / 1e6, f / 8, f / n, t / n))

    # ---- token type x class matrix, p2l2x20 articles 18.9-49.6
    lab0 = list(dumps)[0]
    g = {k: A(v)[art] for k, v in lm["dumps"][lab0]["18.9-49.6"].items() if isinstance(v, list) and k != "span"}
    F = g["fin"].sum()
    print("\n### token type x context, share of final bits (%%), %s articles 18.9-49.6" % lab0)
    print("| class | " + " | ".join(T) + " |")
    print("|---|" + "---:|" * len(T))
    for i, p in enumerate(P):
        if g["n"][i].sum() < 1:
            continue
        print("| %s | " % NICE[p] + " | ".join("%.2f" % (100 * g["fin"][i, j] / F) for j in range(len(T))) + " |")
    print("| bits/B by token type | " + " | ".join("%.2f" % (g["fin"][:, j].sum() / max(g["n"][:, j].sum(), 1))
                                               for j in range(len(T))) + " |")

    # ---- drift of per-class rates (ship)
    if "ship" in lm["dumps"]:
        print("\n### drift: shipped model, final bits/B per class by range (articles 1)")
        rngs = [r for r in ("18.9-49.6", "49.6-75.2", "75.2-149.8") if r in lm["dumps"]["ship"]]
        print("| class | " + " | ".join(rngs) + " |\n|---|" + "---:|" * len(rngs))
        for i, p in enumerate(P):
            vals = []
            for r in rngs:
                gg = {k: A(v)[art] for k, v in lm["dumps"]["ship"][r].items() if isinstance(v, list) and k != "span"}
                nn = gg["n"][i].sum()
                vals.append("%.3f" % (gg["fin"][i].sum() / nn) if nn > 0 else "-")
            print("| %s | %s |" % (NICE[p], " | ".join(vals)))

    # ---- full-stream extrapolation: per-zone totals from stream_rate.tsv (baseline), split by class with
    # measured relative rates (articles1 rates for zones without dumps), scaled to the p2l2x20 payload
    fc = A(lm["full_counts"])        # zone x prim x tok
    win = np.array([[int(r[0]), int(r[1]), int(r[2])] for r in rates], dtype=np.int64)
    zone_out = np.zeros(len(Z))
    for a0, b0, ob in win:
        # split a window across zones by stream bytes
        for z in range(len(Z)):
            lo, hi = max(a0, zb[z]), min(b0, zb[z + 1])
            if hi > lo:
                zone_out[z] += ob * (hi - lo) / (b0 - a0)
    print("\nzone payload from stream_rate.tsv (baseline), MB: " + ", ".join("%s %.2f" % (Z[z], zone_out[z] / 1e6) for z in range(len(Z))))
    # measured per-class rates per zone (pooled over all p2l2x20 ranges; fallback ship; fallback articles1)
    def rates_for(lab):
        n = np.zeros((len(Z), len(P))); f = np.zeros((len(Z), len(P)))
        for r, R in lm["dumps"][lab].items():
            n += A(R["n"]).sum(-1); f += A(R["fin"]).sum(-1)
        return n, f
    n2, f2 = rates_for(lab0)
    ns, fs = rates_for("ship") if "ship" in lm["dumps"] else (n2, f2)
    rate = np.where(n2 > 1e5, f2 / np.maximum(n2, 1), np.where(ns > 1e5, fs / np.maximum(ns, 1), np.nan))
    for z in range(len(Z)):
        for i in range(len(P)):
            if np.isnan(rate[z, i]):
                rate[z, i] = rate[art, i] if not np.isnan(rate[art, i]) else np.nanmean(rate[art])
    cnt = fc.sum(-1)
    est = cnt * rate                                     # bits, before calibration
    cal = np.zeros_like(est)
    for z in range(len(Z)):
        tot = est[z].sum()
        cal[z] = est[z] * (zone_out[z] * 8 / tot) if tot > 0 else 0
    cal *= PAYLOAD_P2 * 8 / cal.sum()
    raw = est * (PAYLOAD_P2 * 8 / est.sum())
    print("\n### full stream, p2l2x20 payload %d B split by class (zone-calibrated; raw = class rates x counts)" % PAYLOAD_P2)
    print("| class | stream MB | payload MB (calibrated) | share | bits/B | raw MB |")
    print("|---|---:|---:|---:|---:|---:|")
    full = {}
    for i, p in enumerate(P):
        c = cnt[:, i].sum(); b = cal[:, i].sum()
        full[p] = {"stream_B": float(c), "payload_B": float(b / 8), "raw_B": float(raw[:, i].sum() / 8)}
        print("| %s | %.2f | %.3f | %.1f %% | %.3f | %.3f |" % (NICE[p], c / 1e6, b / 8e6, 100 * b / cal.sum(), b / max(c, 1),
                                                          raw[:, i].sum() / 8e6))
    out["full_stream"] = full
    out["zone_payload_baseline"] = dict(zip(Z, zone_out.tolist()))

    # ---- M5: bits on syntax-fixed bytes (forced.c) in the dumped article ranges
    print("\n### M5: final / tf bits on bytes fixed by markup already seen (perfect markup model would code them at 0)")
    print("| dump | range | sep tail B (bytes) | quote closer B (bytes) | heading closer B (bytes) | share of range final |")
    print("|---|---|---|---|---|---:|")
    m5 = {}
    for lab, path in dumps.items():
        d = np.memmap(path, DT, mode="r")
        for rng, a, b in (("18.9-49.6", 18_932_799, 49_605_930), ("49.6-75.2", 49_605_930, 75_160_500)):
            if len(d) < b:
                continue
            r = np.array(d[a:b]); fl = np.array(forced[a:b])
            cells = []; tot = 0
            for k in (1, 2, 3):
                m = fl == k
                cells.append("%.0f (%d), tf %.0f" % (r["fin"][m].sum() / 8, m.sum(), r["tf"][m].sum() / 8))
                tot += r["fin"][m].sum()
            share = tot / r["fin"].sum()
            m5[lab + ":" + rng] = {"bits": float(tot), "share": float(share)}
            print("| %s | %s | %s | %.4f %% |" % (lab, rng, " | ".join(cells), 100 * share))
    out["m5"] = m5
    json.dump(out, open(sys.argv[1].replace(".json", ".summary.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
