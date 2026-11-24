#!/usr/bin/env python3
"""plan44.py: slot 44's ladder arms (slot 33's ladder, lr-5e-4 setting) and their set file for gpu/multi33.sh.

    plan44.py inits                       CPU: the KDA-only tied starts <ROOT>/<rung>/init/tavgk.tch (tie44.py init)
    plan44.py set <out.txt> <wrapper> <arm> [<arm> ...]    configs + set lines (longest first), arms from ARMS
    plan44.py smoke <out.txt> <wrapper> <arm> [...]        k40 only, 40 optimizer steps each, under <ROOT>/smoke

Fine-tune arms = slot 33's matched control (runs/33-ladder/<rung>/ftlr0.0005/ctl/cfg.src.json: rung parent
ctl.c128, 60-epoch recovery plan at lr 5e-4, stop_at 16, evals 1/2/4/8/16, seed 1) with only name, out and
"_slot44" changed; the control's own finished run is the reference (same init, data order and plan).
Tie arms = slot 33's tie arm config (runs/33-ladder/<rung>/tielr0.0005/u2/cfg.src.json: 28-epoch plan, evals
2/4/8/16 + final) with the init replaced by the KDA-only aligned average tavgk.tch: uk (untied control) and tk
(tieK), both new. Arms: $HP_WORK/runs/44-ladder/<rung>/<arm>.
"""
import json
import math
import os
import subprocess
import sys

W = os.environ["HP_WORK"]
ROOT = os.path.join(W, "runs", "44-ladder")
L33 = os.path.join(W, "runs", "33-ladder")
RUNGS = ["k10", "k20", "k40"]
SPE = {"k10": 7102 / 16, "k20": 3537 / 16, "k40": 1767 / 16, "full": 545.0}   # optimizer steps per epoch
HERE = os.path.dirname(os.path.abspath(__file__))


def adm(rung, alpha=5.0, half_life_ep=4.0, warm_ep=4.0):
    n = half_life_ep * SPE[rung]
    return {"adm_alpha": alpha, "adm_beta3": 0.5 ** (1.0 / n), "adm_warm": int(round(warm_ep * SPE[rung])),
            "adm_half_life_epochs": half_life_ep, "adm_warm_epochs": warm_ep}


# name: (mode, spec, extra keys (function of rung) or None)
ARMS = {
    "sel": ("ft", "sel", lambda r: {"sel_impl": os.environ.get("S44_SEL_IMPL", "flex"), "sel_C": 256, "sel_G": 16}),
    "vmr": ("ft", "vmix,vres", None),
    "adm": ("ft", "adm", adm),
    "wd4": ("ft", "wd", lambda r: {"muon_wd": 0.4}),
    "wd0": ("ft", "wd", lambda r: {"muon_wd": 0.0}),
    "uk": ("tie", "", None),
    "tk": ("tie", "tieK", None),
}
# rough cost order (epochs x rung size) for longest-first scheduling
COST = {"k10": 4.0, "k20": 2.0, "k40": 1.0}


def tavgk(rung):
    return os.path.join(ROOT, rung, "init", "tavgk.tch")


def cmd_inits():
    for r in RUNGS:
        out = tavgk(r)
        if os.path.exists(out):
            print("exists", out)
            continue
        os.makedirs(os.path.dirname(out), exist_ok=True)
        par = os.path.join(L33, r, "scratch", "ctl.c128", "train", "model.tch")
        subprocess.check_call([sys.executable, os.path.join(HERE, "tie44.py"), "init", par, out + ".tmp"],
                              stdout=open(out + ".log", "w"))
        os.rename(out + ".tmp", out)
        os.rename(out + ".tmp.json", out + ".json")
        print("wrote", out)


def arm_cfg(rung, name, root=ROOT):
    mode, spec, extra = ARMS[name]
    src = os.path.join(L33, rung, "ftlr0.0005" if mode == "ft" else "tielr0.0005", "ctl" if mode == "ft" else "u2",
                       "cfg.src.json")
    c = json.load(open(src))
    arm = os.path.join(root, rung, name)
    c["name"] = "s44_%s_%s" % (rung, name)
    c["out"] = os.path.join(arm, "train")
    s = {"spec": spec, "base_cfg": src}
    if extra:
        s.update(extra(rung))
    if mode == "tie":
        c["init"] = tavgk(rung)
        assert os.path.exists(c["init"]), "run 'plan44.py inits' first"
    c["_slot44"] = s
    os.makedirs(arm, exist_ok=True)
    p = os.path.join(arm, "cfg.src.json")
    if root == ROOT and os.path.exists(p) and json.load(open(p)) != c:
        raise SystemExit("refusing to change existing config %s" % p)
    json.dump(c, open(p, "w"), indent=1)
    ref = os.path.join(L33, rung, "ftlr0.0005", "ctl") if mode == "ft" else \
        (os.path.join(ROOT, rung, "uk") if name != "uk" else "-")
    kind = "ft" if mode == "ft" else "damaged"
    epochs = 16 if mode == "ft" else 28
    return arm, p, ref, kind, epochs


def cmd_smoke(out, wrapper, names, steps=40):
    """k40 only, every arm for `steps` optimizer steps (rx7q stop_step: no state, no eval) under <ROOT>/smoke"""
    lines = []
    for n in names:
        arm, cfg, ref, kind, ep = arm_cfg("k40", n, root=os.path.join(ROOT, "smoke"))
        c = json.load(open(cfg))
        c.update(stop_step=steps, eval_epochs=[])
        json.dump(c, open(cfg, "w"), indent=1)
        ref = ref.replace(ROOT, os.path.join(ROOT, "smoke")) if ref.startswith(ROOT) else ref
        lines.append("%s %s %s %s %s PKGNAME=k40" % (arm, cfg, wrapper, ref, kind))
    open(out, "w").write("\n".join(lines) + "\n")
    print(out)


def cmd_set(out, wrapper, names):
    rows = []
    for r in RUNGS:
        for n in names:
            arm, cfg, ref, kind, ep = arm_cfg(r, n)
            w = ep * COST[r] * (2.5 if n == "sel" else 1.0)
            rows.append((w, "%s %s %s %s %s PKGNAME=%s" % (arm, cfg, wrapper, ref, kind, r)))
    rows.sort(key=lambda x: -x[0])
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    open(out, "w").write("\n".join(x[1] for x in rows) + "\n")
    print(out)


def main():
    a = sys.argv[1:]
    if a and a[0] == "inits":
        cmd_inits()
    elif a and a[0] == "smoke":
        cmd_smoke(a[1], a[2], a[3:])
    elif a and a[0] == "set":
        cmd_set(a[1], a[2], a[3:])
    else:
        raise SystemExit(__doc__)


if __name__ == "__main__":
    main()
