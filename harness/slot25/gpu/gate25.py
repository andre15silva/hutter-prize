#!/usr/bin/env python3
"""gate25.py: pre-registered early gates of a slot-25 loop arm against its matched control (the recovery run; same
data order, same plan, so the train loss is a paired comparison at equal steps). Standard library only.

  gate25.py check   <arm_dir> --ref-log <recovery log.jsonl> --ref-result <recovery result.json> [--stop] [--dry]
  gate25.py sidecar <arm_dir> ... --interval 60          (runs check until the arm's log is idle for 30 min)

Gates (train loss in nats per scored token, averaged over the log records in the window; Delta = arm - control):
  G0 function preservation: record at step 16          |Delta| <= 0.003      (a bug in the init or the patch)
  G1 steps 48..256                                      mean Delta <= +0.010
  G2 epoch 1 (steps 400..544)                           mean Delta <= +0.005
  G3 in-run evaluation, epoch 4                         Delta bits/token <= +0.0025 (allows the transient of newly switched-on capacity, slot 05)
A failed gate writes <arm>/watch/gate25.json + an event line in <arm>/watch/events.jsonl and $HP_WORK/watch/alarms.log,
and with --stop touches <arm>/train/STOP (graceful stop at the next epoch end; state is kept).
The epoch-16 verdict (kill line in the arm's env file) is reported, not enforced.
"""
import argparse, json, os, sys, time

GATES = [("G0", 16, 16, 0.003, True), ("G1", 48, 256, 0.010, False), ("G2", 400, 544, 0.005, False)]
G3_EPOCH, G3_MAX = 4, 0.0025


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


def check(a):
    arm, ref = read_log(os.path.join(a.arm, "train", "log.jsonl")), read_log(a.ref_log)
    st = {"utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "gates": {}, "failed": []}
    for name, s0, s1, thr, absval in GATES:
        steps = [s for s in arm if s0 <= s <= s1 and s in ref]
        need = [s for s in ref if s0 <= s <= s1]
        if not need or len(steps) < len(need):
            st["gates"][name] = {"status": "pending", "have": len(steps), "need": len(need)}
            continue
        d = sum(arm[s] - ref[s] for s in steps) / len(steps)
        ok = (abs(d) <= thr) if absval else (d <= thr)
        st["gates"][name] = {"status": "pass" if ok else "FAIL", "delta_nats": round(d, 6), "threshold": thr,
                             "records": len(steps)}
        if not ok:
            st["failed"].append(name)
    ea, er = evals(os.path.join(a.arm, "train", "result.json")), evals(a.ref_result)
    if G3_EPOCH in ea and G3_EPOCH in er:
        d = ea[G3_EPOCH] - er[G3_EPOCH]
        ok = d <= G3_MAX
        st["gates"]["G3"] = {"status": "pass" if ok else "FAIL", "delta_bits": round(d, 6), "threshold": G3_MAX}
        if not ok:
            st["failed"].append("G3")
    else:
        st["gates"]["G3"] = {"status": "pending"}
    st["evals"] = {str(k): {"arm": v, "control": er.get(k), "delta": (v - er[k]) if k in er else None}
                   for k, v in sorted(ea.items())}
    if a.dry:   # replay / test: print only, write nothing
        print(json.dumps(st), flush=True)
        return 2 if st["failed"] else 0
    wd = os.path.join(a.arm, "watch")
    os.makedirs(wd, exist_ok=True)
    prev = {}
    try:
        prev = json.load(open(os.path.join(wd, "gate25.json")))
    except (OSError, ValueError):
        pass
    json.dump(st, open(os.path.join(wd, "gate25.json"), "w"), indent=1)
    new = [g for g in st["failed"] if g not in prev.get("failed", [])]
    for g in new:
        ev = {"utc": st["utc"], "job": os.environ.get("SLURM_JOB_ID", ""), "rule": "gate25_" + g, "level": "hard",
              "observed": st["gates"][g], "action": "STOP" if a.stop else "none", "actor": "gate25"}
        line = json.dumps(ev)
        open(os.path.join(wd, "events.jsonl"), "a").write(line + "\n")
        alarms = os.path.join(os.environ.get("HP_WORK", "/proj/assert-berzelius/users/x_andaf/hutter-prize-work"),
                              "watch", "alarms.log")
        try:
            open(alarms, "a").write("%s %s %s\n" % (os.path.basename(a.arm.rstrip("/")), g, line))
        except OSError:
            pass
        if a.stop:
            open(os.path.join(a.arm, "train", "STOP"), "a").close()
    print(json.dumps(st), flush=True)
    return 2 if st["failed"] else 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["check", "sidecar"])
    ap.add_argument("arm")
    ap.add_argument("--ref-log", required=True)
    ap.add_argument("--ref-result", required=True)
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
        if age > 1800 or os.path.exists(os.path.join(a.arm, "DONE")):
            break
        time.sleep(a.interval)


if __name__ == "__main__":
    main()
