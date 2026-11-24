#!/usr/bin/env python3
"""plan38.py: slot 38's ladder arms in prune mode (slot 33's ladder, lr-5e-4 diagnostic setting).

    plan38.py set <out.txt> <wrapper.py> <name>=<spec> [<name>=<spec> ...]

Every arm = slot 33's matched control at the same rung (runs/33-ladder/<rung>/ftlr0.0005/ctl/cfg.src.json: the rung
parent ctl.c128, 60-epoch recovery plan at lr 5e-4, stop_at 16, evals 1/2/4/8/16, seed 1) with only name, out and
"_slot38": {"spec"} changed; the removal itself is applied by rx7q_prune38.py after loading the parent. The
control's own finished run is the reference (same init, data order and plan), so no new control is trained.
Arms: $HP_WORK/runs/38-prune/ladder/<rung>/<name>. Set lines (gpu/multi33.sh format), k10 first (longest):
    <arm> <cfg> <wrapper> <ctl arm> damaged PKGNAME=<rung>
"""
import json
import os
import sys

W = os.environ["HP_WORK"]
ROOT = os.path.join(W, "runs", "38-prune", "ladder")
CTL = os.path.join(W, "runs", "33-ladder", "%s", "ftlr0.0005", "ctl")
RUNGS = ["k10", "k20", "k40"]


def arm_cfg(rung, name, spec):
    c = json.load(open(os.path.join(CTL % rung, "cfg.src.json")))
    arm = os.path.join(ROOT, rung, name)
    c["name"] = "s38_%s_%s" % (rung, name)
    c["out"] = os.path.join(arm, "train")
    c["_slot38"] = {"spec": spec, "control": CTL % rung}
    os.makedirs(arm, exist_ok=True)
    p = os.path.join(arm, "cfg.src.json")
    if os.path.exists(p) and json.load(open(p)) != c:
        raise SystemExit("refusing to change existing config %s" % p)
    json.dump(c, open(p, "w"), indent=1)
    return arm, p


def main():
    a = sys.argv[1:]
    if not a or a[0] != "set":
        raise SystemExit(__doc__)
    out, wrapper, pairs = a[1], a[2], a[3:]
    lines = []
    for rung in RUNGS:
        for kv in pairs:
            name, spec = kv.split("=", 1)
            arm, cfg = arm_cfg(rung, name, spec)
            lines.append("%s %s %s %s damaged PKGNAME=%s" % (arm, cfg, wrapper, CTL % rung, rung))
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    open(out, "w").write("\n".join(lines) + "\n")
    print(out)


if __name__ == "__main__":
    main()
