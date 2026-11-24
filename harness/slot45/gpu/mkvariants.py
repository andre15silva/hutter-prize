#!/usr/bin/env python3
"""Slot 45 M3a variant lists (pre-registered 2026-11-24T14:45Z). mkvariants.py full|smoke OUT.json"""
import json
import sys

EMB = r"^(embedding\.|value_embeddings\.|prior_embedding\.)"
HEAD = r"^unembedding\."


def layer(l, t):
    return r"^blocks\.%d\.%s\." % (l, {"mix": "attention", "up": "mlp\\.up", "down": "mlp\\.down"}[t])


def groups():
    g = [("emb", EMB), ("head", HEAD)]
    for l in range(16):
        for t in ("mix", "up", "down"):
            g.append(("L%02d%s" % (l, t), layer(l, t)))
    return g


def quartiles():
    g = [("emb", EMB), ("head", HEAD)]
    for qi in range(4):
        ls = "|".join(str(4 * qi + j) for j in range(4))
        for t in ("mix", "up", "down"):
            sub = {"mix": "attention", "up": "mlp\\.up", "down": "mlp\\.down"}[t]
            g.append(("Q%d%s" % (qi, t), r"^blocks\.(%s)\.%s\." % (ls, sub)))
    return g


def main():
    mode, out = sys.argv[1], sys.argv[2]
    v = []
    if mode == "smoke":
        v = [{"name": "B_strict", "dump": True},
             {"name": "B_deq_L00mix", "ops": [{"pat": layer(0, "mix"), "op": "off"}]},
             {"name": "B_fine_L00up", "ops": [{"pat": layer(0, "up"), "op": "fine"}]},
             {"name": "P_float", "state": "parent", "ops": [{"pat": ".", "op": "off"}], "aq_off": True, "dump": True}]
    elif mode == "full":
        v.append({"name": "B_strict", "dump": True})
        v.append({"name": "P_float", "state": "parent", "ops": [{"pat": ".", "op": "off"}], "aq_off": True,
                  "dump": True})
        v.append({"name": "B_alldeq", "ops": [{"pat": ".", "op": "off"}]})
        v.append({"name": "B_allfine", "ops": [{"pat": ".", "op": "fine"}]})
        v.append({"name": "B_aqoff", "aq_off": True})
        v.append({"name": "P_ptq_all", "state": "parent", "aq_off": True})
        for n, p in groups():
            v.append({"name": "B_deq_" + n, "ops": [{"pat": p, "op": "off"}]})
        for n, p in groups():
            v.append({"name": "B_fine_" + n, "ops": [{"pat": p, "op": "fine"}]})
        for n, p in quartiles():
            # parent2 with ONLY this group quantised (every other weight quantizer off), activations float
            v.append({"name": "P_ptq_" + n, "state": "parent", "aq_off": True,
                      "ops": [{"pat": "^(?!%s)" % p.lstrip("^"), "op": "off"}]})
    if mode == "ptq":
        v.append({"name": "P_float", "state": "parent", "ops": [{"pat": ".", "op": "off"}], "aq_off": True})
        # second run (added after seeing run 1: QAT latents are not a usable float model, B_alldeq +0.115):
        # parent2 PTQ per layer group, and the value of +1 bit per group in PTQ (q 15 vs 7, others float)
        for n, p in groups():
            v.append({"name": "P_ptq_" + n, "state": "parent", "aq_off": True,
                      "ops": [{"pat": "^(?!%s)" % p.lstrip("^"), "op": "off"}]})
        for n, p in quartiles():
            v.append({"name": "P_q15_" + n, "state": "parent", "aq_off": True,
                      "ops": [{"pat": "^(?!%s)" % p.lstrip("^"), "op": "off"}, {"pat": p, "op": "grid", "q": 15}]})
        v.append({"name": "P_q15_all", "state": "parent", "aq_off": True, "ops": [{"pat": ".", "op": "grid", "q": 15}]})
    json.dump(v, open(out, "w"), indent=1)
    print(len(v), "variants ->", out)


if __name__ == "__main__":
    main()
