#!/usr/bin/env python3
"""Join MANIFEST.tsv with the CPU screen (stream_ce RESULT lines) into one Markdown table / TSV.

  python -I q3_screen_table.py <MANIFEST.tsv> <cpu_screen.txt> [<out.tsv>]
"""
import re
import sys

man, scr = sys.argv[1:3]
res = {}
for l in open(scr):
    m = re.match(r"(\S+) engine=(\S+) RESULT (.*)", l)
    kv = dict(x.split("=", 1) for x in m.group(3).split() if "=" in x) if m else {}
    bpb = kv.get("bits_per_byte", kv.get("bits_per_token"))
    if not m or bpb is None:
        print("unparsed: " + l.strip()[:200], file=sys.stderr)
        continue
    pos = dict((k, float(v.split(":")[1])) for k, v in kv.items() if re.match(r"p\d", k))
    res[m.group(1)] = dict(engine=m.group(2), prefix=int(kv.get("prefix", 0)), docs=int(kv["docs"]), scored=int(kv["scored"]), bpb=float(bpb), pos=pos)
base = res["c00-identity"]["bpb"]
lines = [l.rstrip("\n").split("\t") for l in open(man)]
hdr, rows = lines[0], [dict(zip(lines[0], r)) for r in lines[1:]]
out = []
for d in rows:
    r = res.get(d["id"])
    dc = int(d["delta_bytes"])
    be = -dc / 28.3e6          # allowed loss in bits per token at break-even (proxy of docs/strategy.md)
    out.append((d["id"], d["family"], d["parameter"], int(d["container_bytes"]), dc, float(d["rel_w"]), float(d["changed"]),
                r["bpb"] if r else float("nan"), (r["bpb"] - base) if r else float("nan"), be))
for o in out:
    print("| %s | %s | %s | %s | %s | %.3f | %.1f %% | %.4f | %+.4f | %.4f |" % (o[0], o[1], o[2], f"{o[3]:,}", f"{o[4]:+,}", o[5], 100 * o[6], o[7], o[8], o[9]))
print()
for k in sorted(res):
    if k not in {d["id"] for d in rows}:
        r = res[k]
        print("%s (engine %s, prefix %d): %.4f bits/byte (%+.4f); by position %s" % (k, r["engine"], r["prefix"], r["bpb"], r["bpb"] - base,
              ", ".join("%s %.4f" % kv for kv in r["pos"].items())))
r = res["c00-identity"]
print("c00-identity by position: " + ", ".join("%s %.4f" % kv for kv in r["pos"].items()))
if len(sys.argv) > 3:
    with open(sys.argv[3], "w") as f:
        f.write("id\tfamily\tparameter\tcontainer_bytes\tdelta_bytes\trel_w\tchanged\tscreen_bits_per_byte\tscreen_delta\tbreak_even_bits_per_token\n")
        for o in out:
            f.write("%s\t%s\t%s\t%d\t%d\t%.5f\t%.5f\t%.6f\t%.6f\t%.6f\n" % o)
