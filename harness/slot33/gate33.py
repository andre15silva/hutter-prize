#!/usr/bin/env python3
"""gate33.py: slot 33's pre-registered kill lines for ladder arms (stdlib only). Runs as a sidecar next to the
watcher (harness/gpu/watch/watch.py, which keeps NaN / idle / rank rules for every arm).

    gate33.py sidecar <arm> --kind scratch|ft|damaged [--ref <ref arm>] [--interval 60]
    gate33.py check   <arm> --kind ... [--ref ...]

Kill lines (docs/notes/33-scaling-ladder.md, pre-registered 2026-11-23):
  scratch : at the end of epoch 2 the train loss must be below 5.0 nats (uniform over 208 symbols is 5.34); after
            epoch 4, the smoothed train loss must not rise more than 0.30 nats above its running minimum.
  ft      : (function-preserving start, WATCH_REF = rung control) the smoothed train loss must stay within
            +0.15 nats of the control at the same step after step 64 (as the watcher's hard rule).
  damaged : (prune / tie starts, own gates) after epoch 2, the smoothed train loss must stay below the control's
            loss at the same step + 1.0 nats, and must not rise more than 0.30 nats above its own running minimum.
A failed line touches <arm>/train/STOP (the trainer saves its state and stops at the next epoch end) and appends an
event to <arm>/watch/events.jsonl and $HP_WORK/watch/alarms.log.
"""
import argparse
import json
import math
import os
import sys
import time


def read(path):
    out = []
    try:
        with open(path) as f:
            for line in f:
                try:
                    r = json.loads(line)
                except ValueError:
                    continue
                if isinstance(r, dict) and "step" in r and "train/loss" in r:
                    out.append(r)
    except IOError:
        pass
    return out


def smooth(recs, k=3):
    s = []
    for i in range(len(recs)):
        w = recs[max(0, i - k + 1): i + 1]
        s.append(sum(r["train/loss"] for r in w) / len(w))
    return s


def at_step(recs, step):
    best = None
    for r in recs:
        if r["step"] <= step:
            best = r
    return best


def check(arm, kind, ref):
    recs = read(os.path.join(arm, "train", "log.jsonl"))
    if not recs:
        return None
    sm = smooth(recs)
    last, ep = sm[-1], recs[-1].get("epoch") or 0
    if any(not math.isfinite(r["train/loss"]) for r in recs):
        return ("nonfinite", ep, None, None)
    runmin = min(sm)
    if kind == "scratch":
        e2 = [i for i, r in enumerate(recs) if (r.get("epoch") or 0) >= 2.0]
        if e2 and sm[e2[0]] > 5.0:
            return ("scratch_e2_above_5nats", ep, sm[e2[0]], 5.0)
        if ep >= 4 and last > runmin + 0.30:
            return ("rise_above_min", ep, last, runmin + 0.30)
    rrecs = read(os.path.join(ref, "train", "log.jsonl")) if ref else []
    if kind == "ft" and rrecs and recs[-1]["step"] > 64:
        rr = at_step(rrecs, recs[-1]["step"])
        if rr is not None:
            rs = smooth(rrecs[: rrecs.index(rr) + 1])[-1]
            if last > rs + 0.15:
                return ("ft_above_ref", ep, last, rs + 0.15)
    if kind == "damaged" and ep >= 2:
        if rrecs:
            rr = at_step(rrecs, recs[-1]["step"])
            if rr is not None:
                rs = smooth(rrecs[: rrecs.index(rr) + 1])[-1]
                if last > rs + 1.0:
                    return ("damaged_above_ref", ep, last, rs + 1.0)
        if last > runmin + 0.30:
            return ("rise_above_min", ep, last, runmin + 0.30)
    return None


def act(arm, ev, kind):
    rule, ep, obs, thr = ev
    os.makedirs(os.path.join(arm, "train"), exist_ok=True)
    open(os.path.join(arm, "train", "STOP"), "a").close()
    rec = {"utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "arm": arm, "rule": "gate33/" + rule,
           "kind": kind, "epoch": ep, "observed": obs, "threshold": thr, "action": "STOP", "actor": "gate33"}
    os.makedirs(os.path.join(arm, "watch"), exist_ok=True)
    with open(os.path.join(arm, "watch", "events.jsonl"), "a") as f:
        f.write(json.dumps(rec) + "\n")
    try:
        d = os.path.join(os.environ.get("HP_WORK", ""), "watch")
        os.makedirs(d, exist_ok=True)
        with open(os.path.join(d, "alarms.log"), "a") as f:
            f.write(json.dumps(rec) + "\n")
    except OSError:
        pass
    print(json.dumps(rec), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["sidecar", "check"])
    ap.add_argument("arm")
    ap.add_argument("--kind", required=True, choices=["scratch", "ft", "damaged"])
    ap.add_argument("--ref", default="")
    ap.add_argument("--interval", type=int, default=60)
    a = ap.parse_args()
    ref = a.ref if a.ref and a.ref != "-" else ""
    if a.mode == "check":
        print(json.dumps(check(a.arm, a.kind, ref)))
        return
    while True:
        ev = check(a.arm, a.kind, ref)
        if ev is not None:
            act(a.arm, ev, a.kind)
            return
        time.sleep(a.interval)


if __name__ == "__main__":
    main()
