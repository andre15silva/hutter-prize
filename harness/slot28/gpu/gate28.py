#!/usr/bin/env python3
"""gate28.py: pre-registered early gates and the e16 verdict of a slot-28 width arm against its matched control (the
recovery run: same plan, seed, data order, so the train loss is a paired comparison at equal steps). Stdlib only.
Adapted from slot 25's gate25.py; the gates depend on how the arm starts (GATE_KIND):

  widen  function-preserving start (new down columns exactly zero): the arm IS the control at step 0.
         G0  eval0 == control eval0 (1.408913) within 1e-6 bits/token            (bug in the resize)
         G1  step 16 record: |Delta| <= GATE_G1 nats (default 0.005)            (bug, or new units switched on too hard)
         G2  steps 48..256: mean Delta <= GATE_G2 nats (default +0.010)          (the switch-on transient, slot 05 C40)
         G3  epoch 1 (steps 400..544): mean Delta <= GATE_G3 nats (default +0.006)
         G4  in-run evaluation epoch 4: Delta <= GATE_G4 bits (default +0.0025)
  prune  starts damaged (units removed after training), recovers:
         G0  eval0 gap (bits) <= GATE_G0 (768: 0.6, 512: 1.5)                    (Fisher/prune broken)
         G1  steps 48..256: mean Delta <= GATE_G1REL x eval0 gap (in nats; default 0.6)   (it recovers)
         G2  epoch 1 (steps 400..544): mean Delta <= min(GATE_G2REL x eval0 gap, GATE_G2ABS) nats
         G4  in-run evaluation epoch 4: Delta <= GATE_G4 bits (default 1.5 x break-even: no route back below it by e16)
Delta = arm - control, train loss in nats per scored token, averaged over the log records in the window.
A failed gate writes <arm>/watch/gate28.json and an event line in <arm>/watch/events.jsonl and $HP_WORK/watch/alarms.log,
and with --stop touches <arm>/train/STOP (graceful stop at the next epoch end; the state is kept).
The e16 verdict (GATE_KILL / GATE_AWARD lines from the env file, bits/token at the epoch-16 evaluation) is REPORTED in
gate28.json ("verdict"), not enforced: the arm stops at e16 by stop_at anyway.

  gate28.py check   <arm_dir> --ref-log <recovery log.jsonl> --ref-result <recovery result.json> [--stop] [--dry]
  gate28.py sidecar <arm_dir> ... --interval 60   (runs check until the arm's log is idle for 30 min or DONE exists)
"""
import argparse
import json
import math
import os
import sys
import time

LN2 = math.log(2.0)
CTL_EVAL0 = 1.4089133197174766   # control start state (de-quantised shipped weights), runs/l0-train-a/eval-bf16-start (4 ranks)


def envf(name, default):
    v = os.environ.get(name)
    return float(v) if v not in (None, "") else default


def read_log(p):
    out = {}
    try:
        with open(p) as f:
            for line in f:
                try:
                    r = json.loads(line)
                except ValueError:
                    continue
                if "train/loss" in r and "step" in r:
                    out[int(r["step"])] = float(r["train/loss"])
    except OSError:
        pass
    return out


def evals(p):
    try:
        return {int(e["epoch"]): float(e["bits_per_tok"]) for e in json.load(open(p)).get("evals", []) if "epoch" in e}
    except (OSError, ValueError):
        return {}


def eval0(arm):
    try:
        return float(json.load(open(os.path.join(arm, "eval0", "result.json")))["evals"][-1]["bits_per_tok"])
    except (OSError, ValueError, KeyError, IndexError):
        return None


def window(arm, ref, s0, s1):
    steps = [s for s in arm if s0 <= s <= s1 and s in ref]
    need = [s for s in ref if s0 <= s <= s1]
    if not need or len(steps) < len(need):
        return None, len(steps), len(need)
    return sum(arm[s] - ref[s] for s in steps) / len(steps), len(steps), len(need)


def check(a):
    kind = os.environ.get("GATE_KIND", a.kind or "widen")
    lg, ref = read_log(os.path.join(a.arm, "train", "log.jsonl")), read_log(a.ref_log)
    st = {"utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "kind": kind, "gates": {}, "failed": []}
    e0 = eval0(a.arm)
    gap0 = None if e0 is None else e0 - CTL_EVAL0

    def put(name, val, thr, ok, unit, **kw):
        st["gates"][name] = dict(status="pass" if ok else "FAIL", delta=round(val, 6), threshold=round(thr, 6), unit=unit, **kw)
        if not ok:
            st["failed"].append(name)

    if kind == "widen":
        if e0 is None:
            st["gates"]["G0"] = {"status": "pending"}
        else:
            put("G0", gap0, 1e-6, abs(gap0) <= 1e-6, "bits")
        wins = [("G1", 16, 16, envf("GATE_G1", 0.005), True), ("G2", 48, 256, envf("GATE_G2", 0.010), False),
                ("G3", 400, 544, envf("GATE_G3", 0.006), False)]
    else:
        if e0 is None:
            st["gates"]["G0"] = {"status": "pending"}
            wins = []
        else:
            put("G0", gap0, envf("GATE_G0", 0.6), gap0 <= envf("GATE_G0", 0.6), "bits")
            g0n = max(gap0, 0.0) * LN2
            wins = [("G1", 48, 256, envf("GATE_G1REL", 0.6) * g0n, False),
                    ("G2", 400, 544, min(envf("GATE_G2REL", 0.35) * g0n, envf("GATE_G2ABS", 0.15)), False)]
    for name, s0, s1, thr, absval in wins:
        d, have, need = window(lg, ref, s0, s1)
        if d is None:
            st["gates"][name] = {"status": "pending", "have": have, "need": need}
            continue
        put(name, d, thr, (abs(d) <= thr) if absval else (d <= thr), "nats", records=have)
    ea, er = evals(os.path.join(a.arm, "train", "result.json")), evals(a.ref_result)
    g4 = envf("GATE_G4", 0.0025)
    if 4 in ea and 4 in er:
        d = ea[4] - er[4]
        put("G4", d, g4, d <= g4, "bits")
    else:
        st["gates"]["G4"] = {"status": "pending"}
    st["evals"] = {str(k): {"arm": v, "control": er.get(k), "delta": (v - er[k]) if k in er else None}
                   for k, v in sorted(ea.items())}
    if e0 is not None:
        st["evals"]["0"] = {"arm": e0, "control": CTL_EVAL0, "delta": gap0}
    # e16 verdict, pre-registered in the env file (reported only)
    kill, award = os.environ.get("GATE_KILL"), os.environ.get("GATE_AWARD")
    if 16 in ea and 16 in er and kill not in (None, "") and award not in (None, ""):
        d = ea[16] - er[16]
        kill, award = float(kill), float(award)
        if d > kill:
            v = "KILL: dCE(e16) %+.5f > kill line %+.5f" % (d, kill)
        elif d <= award:
            v = "AWARD-CAPABLE: dCE(e16) %+.5f <= %+.5f: continue (STOP_AT=32) and run the QAT retention pair" % (d, award)
        else:
            v = "SUB-AWARD: %+.5f < dCE(e16) %+.5f <= %+.5f: report the S-optimum, no further GPU from the sweep budget" % (award, d, kill)
        st["verdict"] = v
    if a.dry:
        print(json.dumps(st), flush=True)
        return 2 if st["failed"] else 0
    wd = os.path.join(a.arm, "watch")
    os.makedirs(wd, exist_ok=True)
    prev = {}
    try:
        prev = json.load(open(os.path.join(wd, "gate28.json")))
    except (OSError, ValueError):
        pass
    json.dump(st, open(os.path.join(wd, "gate28.json"), "w"), indent=1)
    for g in [g for g in st["failed"] if g not in prev.get("failed", [])]:
        ev = {"utc": st["utc"], "job": os.environ.get("SLURM_JOB_ID", ""), "rule": "gate28_" + g, "level": "hard",
              "observed": st["gates"][g], "action": "STOP" if a.stop else "none", "actor": "gate28"}
        line = json.dumps(ev)
        open(os.path.join(wd, "events.jsonl"), "a").write(line + "\n")
        alarms = os.path.join(os.environ.get("HP_WORK", "/proj/assert-berzelius/users/x_andaf/hutter-prize-work"),
                              "watch", "alarms.log")
        try:
            open(alarms, "a").write("%s %s %s\n" % (os.path.basename(a.arm.rstrip("/")), g, line))
        except OSError:
            pass
        if a.stop:
            os.makedirs(os.path.join(a.arm, "train"), exist_ok=True)
            open(os.path.join(a.arm, "train", "STOP"), "a").close()
    print(json.dumps(st), flush=True)
    return 2 if st["failed"] else 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["check", "sidecar"])
    ap.add_argument("arm")
    ap.add_argument("--ref-log", required=True)
    ap.add_argument("--ref-result", required=True)
    ap.add_argument("--kind", choices=["widen", "prune"], help="default: $GATE_KIND or widen")
    ap.add_argument("--stop", action="store_true")
    ap.add_argument("--dry", action="store_true", help="print the gate state only; write no file, no event, no STOP")
    ap.add_argument("--interval", type=int, default=60)
    a = ap.parse_args()
    if a.cmd == "check":
        sys.exit(check(a))
    lp = os.path.join(a.arm, "train", "log.jsonl")
    t_start = time.time()
    while True:
        check(a)
        age = time.time() - (os.path.getmtime(lp) if os.path.exists(lp) else t_start)
        if (age > 1800 and time.time() - t_start > 1800) or os.path.exists(os.path.join(a.arm, "DONE")):
            break
        time.sleep(a.interval)


if __name__ == "__main__":
    main()
