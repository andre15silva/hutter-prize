#!/usr/bin/env python3
"""specs38.py: spec lists for ablate38.py.

    specs38.py map <out.txt> [--no-heads]          base, every layer, mixer, MLP, AttnRes pair (and every head)
    specs38.py combos <map.jsonl> <units.json> <out.txt>
        phase-2 joint removals, rule pre-registered in board/log.md (slot 38, before measuring):
          KH12  in every KDA layer the head with the lowest eval0 dCE of that layer, all 12 removed together
          KH6   the same for the 6 KDA layers whose best head has the lowest dCE
          AH4   in every attention layer its lowest-dCE query head, all 4 together
          L2    the two single layers with the lowest dCE / break-even ratio, together
    specs38.py table <map.jsonl> <units.json>      dCE vs base, break-even, ratio, sorted per unit kind
"""
import json
import sys

NL = 16
ATTN = {3, 7, 11, 15}


def cmd_map(out, heads=True):
    s = ["base"] + ["L%d" % l for l in range(NL)] + ["P%d" % p for p in range(NL // 2)]
    s += ["mix%d" % l for l in range(NL)] + ["mlp%d" % l for l in range(NL)]
    if heads:
        s += ["H%d.%d" % (l, h) for l in range(NL) for h in range(3)]
    open(out, "w").write("\n".join(s) + "\n")


def load(mapf):
    r = {}
    for line in open(mapf):
        try:
            x = json.loads(line)
        except ValueError:
            continue
        r[x["spec"]] = x["bits_per_tok"]
    if "base" not in r:          # combos files: shard 0 evaluates "orig" (== "base", checked in every map)
        r["base"] = r["orig"]
    return {k: v - r["base"] for k, v in r.items()}, r


def be_of(units, spec):
    return sum(units[t]["be_dce"] for t in spec.split("+"))


def cmd_combos(mapf, unitsf, out):
    d, _ = load(mapf)
    U = json.load(open(unitsf))["units"]
    best = {}
    for l in range(NL):
        hs = [("H%d.%d" % (l, h), d["H%d.%d" % (l, h)]) for h in range(3) if "H%d.%d" % (l, h) in d]
        if hs:
            best[l] = min(hs, key=lambda x: x[1])
    kda = sorted([l for l in best if l not in ATTN], key=lambda l: best[l][1])
    s = []
    if len(kda) == 12:
        s.append("+".join(best[l][0] for l in sorted(kda)))
        s.append("+".join(best[l][0] for l in sorted(kda[:6])))
    at = [l for l in sorted(best) if l in ATTN]
    if len(at) == 4:
        s.append("+".join(best[l][0] for l in at))
    ls = sorted([l for l in range(NL) if "L%d" % l in d], key=lambda l: d["L%d" % l] / U["L%d" % l]["be_dce"])
    if len(ls) >= 2:
        s.append("L%d+L%d" % tuple(sorted(ls[:2])))
    open(out, "w").write("\n".join(s) + "\n")
    print("\n".join(s))


def cmd_table(mapf, unitsf):
    d, r = load(mapf)
    U = json.load(open(unitsf))["units"]
    print("base %.6f  orig %s" % (r["base"], ("%.6f" % r["orig"]) if "orig" in r else "-"))
    rows = []
    for k, v in d.items():
        if k in ("base", "orig"):
            continue
        be = be_of(U, k)
        kind = U[k]["kind"] if k in U else "combo"
        rows.append((kind, k, v, be, v / be))
    for kind, k, v, be, ratio in sorted(rows, key=lambda x: (x[0], x[4])):
        print("%-12s %-60s %+9.5f  be %.5f  ratio %7.2f" % (kind, k[:60], v, be, ratio))


def main():
    a = sys.argv[1:]
    if a[0] == "map":
        cmd_map(a[1], "--no-heads" not in a)
    elif a[0] == "combos":
        cmd_combos(a[1], a[2], a[3])
    elif a[0] == "table":
        cmd_table(a[1], a[2])
    else:
        raise SystemExit(__doc__)


if __name__ == "__main__":
    main()
