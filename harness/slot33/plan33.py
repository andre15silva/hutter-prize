#!/usr/bin/env python3
"""plan33.py: the ladder's arms (configs + set files for gpu/multi33.sh). Paths under $HP_WORK/runs/33-ladder.

    plan33.py sweep                         learning-rate sweep (16-epoch cosine plans from scratch) at k40 and k10
    plan33.py pick                          choose each rung's learning rate from the sweep (rule below) -> lr.json
    plan33.py trunk <rung> [design ...]     from-scratch constant-LR trunks (WSD), milestones every 16 epochs
    plan33.py cool  <rung> [design ...]     cooldown branches from the trunk milestones K in COOL_AT (length K/4)
    plan33.py ft    <rung>                  mode-matched calibration arms from the rung parent (inits must exist)
    plan33.py paths <rung>                  print the paths the prep step needs (parent, init dir, geometry)

Every command writes <ROOT>/sets/<name>.txt (one line per arm: arm cfg script ref kind [KEY=VAL]).

Rungs (package, geometry): k40 = s33-k40 / g30, k20 = s33-k20 / g42, k10 = s33-k10 / g60.
LR rule (pre-registered 2026-11-23, before any sweep output): per swept rung, the learning rate with the lowest
final (epoch-16) in-sample eval; k20 takes the geometric mean of the k40 and k10 choices.
"""
import json
import math
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import rung as R  # noqa: E402

W = os.environ["HP_WORK"]
ROOT = os.path.join(W, "runs", "33-ladder")
RUNGS = {"k40": ("s33-k40", "g30"), "k20": ("s33-k20", "g42"), "k10": ("s33-k10", "g60")}
SWEEP = {"k10": [5e-4, 1e-3, 2e-3, 4e-3], "k40": [5e-4, 1e-3, 2e-3, 4e-3]}   # k10 first: its arms are the long ones
TRUNK_E = 128
COOL_AT = [16, 32, 64, 128]
DESIGNS = {   # from-scratch designs: (mlp_mult, statements on c, script, env)
    "ctl": (1.0, "", "rx7q.py", ""),
    "ctl2": (1.0, "", "rx7q.py", ""),          # second seed of the control
    "w15": (1.5, "", "rx7q.py", ""),
    "p075": (0.75, "", "rx7q.py", ""),
    "p05": (0.5, "", "rx7q.py", ""),
    "t2": (1.0, "", "@L33/rx7q_tie33.py", "TIE08_LAYOUT=T2"),
    "win1024": (1.0, 'c["overrides"]["window_size"]=1024', "rx7q.py", ""),
}


def tmpl(name):
    t3 = os.environ.get("HP_T3") or os.path.join(W, "train", "3_train")
    return json.load(open(os.path.join(t3, "chain", name)))


def write_cfg(path, c):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    if os.path.exists(path):
        old = json.load(open(path))
        if old != c:
            raise SystemExit("refusing to change existing config %s" % path)
        return
    json.dump(c, open(path, "w"), indent=1)


def base_cfg(rung, name, out, lr, mlp_mult=1.0, seed=1, template="01_b1_bf16.json"):
    c = tmpl(template)
    geom = RUNGS[rung][1]
    c["overrides"].update(R.geom_overrides(geom, mlp_mult))
    c.update(name=name, out=out, lr=lr, seed=seed, init=None, init_strict=True, state_every=1, keep_every=1000,
             eval_every=0, eval_epochs=[], log_every=16)
    c["_slot33"] = {"rung": rung, "geom": geom, "mlp_mult": mlp_mult, "pkg": RUNGS[rung][0]}
    return c


def pkgenv(rung):
    return "PKGNAME=" + rung


def lr_of(rung):
    p = os.path.join(ROOT, "lr.json")
    if not os.path.exists(p):
        raise SystemExit("no lr.json: run the sweep and 'pick' first")
    return json.load(open(p))[rung]


def emit(name, lines):
    os.makedirs(os.path.join(ROOT, "sets"), exist_ok=True)
    p = os.path.join(ROOT, "sets", name + ".txt")
    with open(p, "w") as f:
        f.write("\n".join(lines) + "\n")
    print(p)
    return p


def cmd_sweep():
    lines = []
    for rung, lrs in SWEEP.items():
        for lr in lrs:
            tag = "lr%g" % lr
            arm = os.path.join(ROOT, rung, "sweep", tag)
            c = base_cfg(rung, "s33_%s_sweep_%s" % (rung, tag), arm + "/train", lr)
            c["epochs"] = 16
            c["eval_epochs"] = [4, 8]
            write_cfg(arm + "/cfg.src.json", c)
            lines.append("%s %s rx7q.py - scratch %s" % (arm, arm + "/cfg.src.json", pkgenv(rung)))
    emit("sweep", lines)


def final_bits(arm):
    p = os.path.join(arm, "train", "result.json")
    if not os.path.exists(p):
        return None
    r = json.load(open(p))
    fin = [e for e in r.get("evals", []) if e.get("tag") == "final"]
    return fin[-1]["bits_per_tok"] if fin else None


def cmd_pick():
    out, table = {}, {}
    for rung, lrs in SWEEP.items():
        vals = {}
        for lr in lrs:
            b = final_bits(os.path.join(ROOT, rung, "sweep", "lr%g" % lr))
            if b is not None and math.isfinite(b):
                vals[lr] = b
        if len(vals) < len(lrs):
            raise SystemExit("sweep at %s incomplete: %s" % (rung, vals))
        out[rung] = min(vals, key=vals.get)
        table[rung] = {"%g" % k: v for k, v in vals.items()}
    out["k20"] = math.exp(0.5 * (math.log(out["k40"]) + math.log(out["k10"])))
    json.dump({**out, "sweep": table}, open(os.path.join(ROOT, "lr.json"), "w"), indent=1)
    print(json.dumps(out))


def trunk_arm(rung, d):
    return os.path.join(ROOT, rung, "scratch", d)


def cmd_trunk(rung, designs):
    lr = lr_of(rung)
    lines = []
    for d in designs:
        mm, st, sc, env = DESIGNS[d]
        arm = trunk_arm(rung, d)
        seed = 2 if d == "ctl2" else 1
        c = base_cfg(rung, "s33_%s_%s" % (rung, d), arm + "/train", lr, mm, seed)
        c["epochs"] = TRUNK_E
        c["rewarm"] = {"start": 0.1, "peak": 1.0, "frac": 0.02, "final": 1.0}     # constant LR after warm-up (WSD)
        c["keep_every"] = 16
        c["eval_epochs"] = [1, 2, 4, 8, 16, 32, 64, 96]
        if st:
            exec(st)
        if d == "t2":
            c["init"] = os.path.join(arm, "init", "tied_scratch.tch")   # made by the prep step (tie33.py scratch)
        write_cfg(arm + "/cfg.src.json", c)
        kind = "scratch"
        lines.append(("%s %s %s - %s %s %s" % (arm, arm + "/cfg.src.json", sc, kind, pkgenv(rung), env)).strip())
    emit("trunk-%s-%s" % (rung, "-".join(designs)), lines)


def cmd_cool(rung, designs):
    lr = lr_of(rung)
    lines = []
    for d in designs:
        mm, st, sc, env = DESIGNS[d]
        tr = trunk_arm(rung, d)
        for K in COOL_AT:
            ms = os.path.join(tr, "train", "milestones", "e%04d" % K)
            if not os.path.exists(os.path.join(ms, "model.tch")):
                print("skip %s c%d: no milestone yet" % (d, K), file=sys.stderr)
                continue
            arm = os.path.join(ROOT, rung, "scratch", "%s.c%d" % (d, K))
            c = base_cfg(rung, "s33_%s_%s_c%d" % (rung, d, K), arm + "/train", lr, mm, 2 if d == "ctl2" else 1,
                         template="02_b2_bf16.json")
            c["epochs"] = max(K // 4, 2)
            c["init"] = os.path.join(ms, "model.tch")
            c["init_opt"] = os.path.join(ms, "opt.pt")
            c["anneal"] = {"from_mult": 1.0, "to_mult": 0.025}
            c["eval_epochs"] = []
            if st:
                exec(st)
            write_cfg(arm + "/cfg.src.json", c)
            lines.append(("%s %s %s %s scratch %s %s" % (arm, arm + "/cfg.src.json", sc, tr, pkgenv(rung), env)).strip())
    emit("cool-%s-%s" % (rung, "-".join(designs)), lines)


def parent_of(rung):
    return os.path.join(ROOT, rung, "scratch", "ctl.c%d" % COOL_AT[-1], "train", "model.tch")


def cmd_paths(rung):
    print(json.dumps({"parent": parent_of(rung), "init": os.path.join(ROOT, rung, "ft", "init"),
                      "geom": RUNGS[rung][1], "d_mlp": R.geom_overrides(RUNGS[rung][1])["d_mlp"], "lr": lr_of(rung)}))


def cmd_ft(rung, lr_override=None):
    lr = lr_of(rung) if lr_override is None else float(lr_override)
    sfx = "" if lr_override is None else "lr%g" % lr      # diagnostic variant: same inits, another learning rate
    par = parent_of(rung)
    I = os.path.join(ROOT, rung, "ft", "init")
    lines = []
    FT, TIE = "ft" + sfx, "tie" + sfx
    ctl = os.path.join(ROOT, rung, FT, "ctl")
    arms = [  # name, init, mlp_mult, statements, kind, ref, seed
        ("ctl", par, 1.0, "", "ft", "-", 1),
        ("ctl2", par, 1.0, "", "ft", ctl, 2),
        ("w15", os.path.join(I, "w15.tch"), 1.5, "", "ft", ctl, 1),
        ("win1024", par, 1.0, 'c["overrides"]["window_size"]=1024', "ft", ctl, 1),
        ("p075", os.path.join(I, "p075.tch"), 0.75, "", "damaged", ctl, 1),
        ("p05", os.path.join(I, "p05.tch"), 0.5, "", "damaged", ctl, 1),
        ("w15b", os.path.join(I, "w15b.tch"), 1.5, "", "ft", ctl, 1),   # noise probe: new units drawn with seed 6
    ]
    for name, init, mm, st, kind, ref, seed in arms:
        arm = os.path.join(ROOT, rung, FT, name)
        c = base_cfg(rung, "s33_%s_%s_%s" % (rung, FT, name), arm + "/train", lr, mm, seed)
        c.update(epochs=60, stop_at=16, eval_epochs=[1, 2, 4, 8, 16], init=init)
        if st:
            exec(st)
        write_cfg(arm + "/cfg.src.json", c)
        lines.append("%s %s rx7q.py %s %s %s" % (arm, arm + "/cfg.src.json", ref, kind, pkgenv(rung)))
    u2 = os.path.join(ROOT, rung, TIE, "u2")
    for name, sc, env, ref in (("u2", "rx7q.py", "", "-"), ("t2", "@L33/rx7q_tie33.py", "TIE08_LAYOUT=T2", u2)):
        arm = os.path.join(ROOT, rung, TIE, name)
        c = base_cfg(rung, "s33_%s_%s_%s" % (rung, TIE, name), arm + "/train", lr, 1.0, 1)
        c.update(epochs=28, eval_epochs=[2, 4, 8, 16], init=os.path.join(I, "tavg.tch"))
        write_cfg(arm + "/cfg.src.json", c)
        lines.append(("%s %s %s %s damaged %s %s" % (arm, arm + "/cfg.src.json", sc, ref, pkgenv(rung), env)).strip())
    emit("%s-%s" % (FT, rung), lines)


def main():
    a = sys.argv[1:]
    if a[0] == "sweep":
        cmd_sweep()
    elif a[0] == "pick":
        cmd_pick()
    elif a[0] == "trunk":
        cmd_trunk(a[1], a[2:] or ["ctl"])
    elif a[0] == "cool":
        cmd_cool(a[1], a[2:] or ["ctl"])
    elif a[0] == "ft":
        cmd_ft(a[1], a[2] if len(a) > 2 else None)
    elif a[0] == "paths":
        cmd_paths(a[1])
    else:
        raise SystemExit(__doc__)


if __name__ == "__main__":
    main()
