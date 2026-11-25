#!/usr/bin/env python3
"""Deterministic watcher for GPU training arms (docs/protocol.md section 7). Python 3.6, stdlib only.

  watch.py check   <arm_dir> [--ref <ref_arm_dir>] [--mode alarm|enforce] [--max-step N] [--out-dir D] [--quiet]
  watch.py sweep   [--root DIR] [--mode alarm|enforce]
  watch.py sidecar <arm_dir> [--ref <ref_arm_dir>] [--interval 60] [--mode alarm|enforce]

<arm_dir> is the arm directory holding train/log.jsonl, jobs/<id>/logs/train-*.log, train/milestones/.
Defaults of every threshold are those of section 7.3 (early gate: tighter, see EARLY_* below); override
with WATCH_<NAME> environment variables (e.g. WATCH_LOSS_HARD=0.2).
"""
import argparse
import glob
import json
import math
import os
import re
import subprocess
import sys
import time
from datetime import datetime

HERE = os.path.dirname(os.path.abspath(__file__))


def env_f(name, default):
    v = os.environ.get("WATCH_" + name)
    return float(v) if v not in (None, "") else float(default)


def thresholds():
    return {
        "LOSS_HARD": env_f("LOSS_HARD", 0.15),            # nats over reference, after step LOSS_AFTER
        "LOSS_AFTER": env_f("LOSS_AFTER", 64),
        "PROXY_LO": env_f("PROXY_LO", 0.6),               # size proxy / reference
        "PROXY_HI": env_f("PROXY_HI", 1.5),
        "SCALEGRAD_X": env_f("SCALEGRAD_X", 10),          # x the step-64 value
        "SCALEGRAD_REF_STEP": env_f("SCALEGRAD_REF_STEP", 64),
        "LOSS_SOFT": env_f("LOSS_SOFT", 0.05),            # nats over reference ...
        "LOSS_SOFT_EPOCHS": env_f("LOSS_SOFT_EPOCHS", 3),  # ... at each of the last N epoch ends
        "OCC0": env_f("OCC0", 0.9),                       # share of codes at 0 in a large tensor
        "OCC_MIN_ELEMS": env_f("OCC_MIN_ELEMS", 1000000),
        "SPS_FRAC": env_f("SPS_FRAC", 0.5),               # steps/s vs own median
        "IDLE_MIN": env_f("IDLE_MIN", 20),
        "SMOOTH": env_f("SMOOTH", 3),                     # records averaged for loss / proxy comparisons
        "REPEAT_STEPS": env_f("REPEAT_STEPS", 544),       # do not re-raise a rule within this many steps
        "RANK_MISSING_STEP": env_f("RANK_MISSING_STEP", 2000),
        # early gate (steps 64, 256, end of epoch 1): tighter than the continuous rules
        "EARLY_LOSS": env_f("EARLY_LOSS", 0.10),
        "EARLY_PROXY_LO": env_f("EARLY_PROXY_LO", 0.75),
        "EARLY_PROXY_HI": env_f("EARLY_PROXY_HI", 1.33),
    }


# ------------------------------------------------------------------ data access
def log_path(d):
    """<d>/train/log.jsonl (qarm / growth arms) or <d>/log.jsonl (train-a runs such as the recovery control)."""
    p = os.path.join(d, "train", "log.jsonl")
    return p if os.path.exists(p) or not os.path.exists(os.path.join(d, "log.jsonl")) else os.path.join(d, "log.jsonl")


def log_segments(path):
    """A resumed trainer continues in log.s<step>.jsonl next to log.jsonl: all segments, oldest first."""
    segs = glob.glob(os.path.join(os.path.dirname(path), "log.s*.jsonl"))
    segs.sort(key=lambda p: int(re.sub(r"\D", "", os.path.basename(p)) or 0))
    return [path] + segs


def log_mtime_path(path):
    ts = [os.path.getmtime(p) for p in log_segments(path) if os.path.exists(p)]
    return max(ts) if ts else os.path.getmtime(path)  # raises OSError when there is no log at all


def read_jsonl(path, max_step=None):
    bystep = {}
    for seg in log_segments(path):
        for r in _read_one(seg, max_step):
            bystep[r["step"]] = r  # a later segment wins (it re-logs steps after the resume point)
    return sorted(bystep.values(), key=lambda r: r["step"])


def _read_one(path, max_step=None):
    recs = []
    try:
        f = open(path)
    except IOError:
        return recs
    with f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                r = json.loads(line)
            except ValueError:
                continue  # partial last line while the trainer writes
            if not isinstance(r, dict) or "step" not in r:
                continue
            if max_step is not None and r["step"] > max_step:
                continue
            recs.append(r)
    recs.sort(key=lambda r: r["step"])
    return recs


def num(r, key):
    v = r.get(key)
    if isinstance(v, (int, float)) and not isinstance(v, bool):
        return float(v)
    return None


def interp(recs, step, key):
    """linear interpolation of key at step; None outside the reference's range or when missing"""
    pts = [(r["step"], num(r, key)) for r in recs if num(r, key) is not None and math.isfinite(num(r, key))]
    if not pts or step < pts[0][0] or step > pts[-1][0]:
        return None
    lo = pts[0]
    for p in pts:
        if p[0] >= step:
            if p[0] == lo[0] or p[0] == step:
                return p[1]
            return lo[1] + (p[1] - lo[1]) * (step - lo[0]) / float(p[0] - lo[0])
        lo = p
    return None


def smooth_at(recs, idx, key, k):
    vals = [num(r, key) for r in recs[max(0, idx - k + 1): idx + 1]]
    vals = [v for v in vals if v is not None and math.isfinite(v)]
    return sum(vals) / len(vals) if vals else None


def smooth_ref(ref, recs, idx, key, k):
    """mean of the reference interpolated at the same steps as the arm's last k records"""
    vals = [interp(ref, r["step"], key) for r in recs[max(0, idx - k + 1): idx + 1]]
    vals = [v for v in vals if v is not None]
    return sum(vals) / len(vals) if vals else None


def train_log_lines(arm, max_step=None):
    out = []
    for p in sorted(glob.glob(os.path.join(arm, "jobs", "*", "logs", "train-*.log"))):
        try:
            with open(p, errors="replace") as f:
                out.extend(f.read().splitlines())
        except IOError:
            pass
    return out


def latest_job(arm):
    owner = os.path.join(arm, "watch", "owner")
    jobs = sorted(glob.glob(os.path.join(arm, "jobs", "*")), key=os.path.getmtime)
    return os.path.basename(jobs[-1]) if jobs else None


def owner_jobs(arm):
    try:
        with open(os.path.join(arm, "watch", "owner")) as f:
            return [t for t in re.split(r"\s+", f.read().strip()) if t.isdigit()]
    except IOError:
        return []


# ------------------------------------------------------------------ rules
class Alarm(object):
    def __init__(self, rule, level, step, epoch, observed, reference, threshold, note=""):
        self.rule, self.level, self.step, self.epoch = rule, level, step, epoch
        self.observed, self.reference, self.threshold, self.note = observed, reference, threshold, note

    def as_dict(self):
        return {"rule": self.rule, "level": self.level, "step": self.step, "epoch": self.epoch,
                "observed": self.observed, "reference": self.reference, "threshold": self.threshold, "note": self.note}


def single_rank(arm):
    """Single-GPU arms print no DDP rank check. Marked by <arm>/watch/single_rank or a file
    `watch.single_rank` in any parent directory (e.g. a whole ladder tree)."""
    if os.path.exists(os.path.join(arm, "watch", "single_rank")):
        return True
    d = os.path.abspath(arm)
    while True:
        if os.path.exists(os.path.join(d, "watch.single_rank")):
            return True
        p = os.path.dirname(d)
        if p == d:
            return False
        d = p


def evaluate(arm, ref, T, max_step=None, now=None, replay=False):
    recs = read_jsonl(log_path(arm), max_step)
    refrecs = read_jsonl(log_path(ref)) if ref else []
    alarms = []
    status = {"arm": arm, "ref": ref, "n_records": len(recs)}
    if not recs:
        status["state"] = "no-data"
        return status, alarms
    last = recs[-1]
    step, epoch = last["step"], last.get("epoch")
    status.update({"step": step, "epoch": epoch})
    K = int(T["SMOOTH"])
    A = lambda *a, **k: alarms.append(Alarm(*a, **k))

    # NaN / inf in any numeric field (any record)
    for r in recs:
        bad = [k for k, v in r.items() if isinstance(v, float) and not math.isfinite(v)]
        bad += [k for k, v in r.items() if isinstance(v, str) and v.lower() in ("nan", "inf", "-inf")]
        if bad:
            A("nan_inf", "hard", r["step"], r.get("epoch"), bad[0], None, "finite")
            break

    # rank check lines
    lines = train_log_lines(arm)
    n_rank = n_unequal = 0
    first_bad = None
    for ln in lines:
        m = re.match(r"rank check step (\d+)", ln)
        if not m:
            continue
        if max_step is not None and int(m.group(1)) > max_step:
            continue
        n_rank += 1
        if "-> EQUAL" not in ln:
            n_unequal += 1
            first_bad = first_bad or (int(m.group(1)), ln.strip()[:160])
    if n_unequal:
        A("rank_unequal", "hard", first_bad[0], None, first_bad[1], "EQUAL", "all EQUAL")
    elif n_rank == 0 and step >= T["RANK_MISSING_STEP"] and lines and not single_rank(arm):
        A("rank_check_missing", "soft", step, epoch, "no rank check line", "EQUAL", "present by step %d" % T["RANK_MISSING_STEP"])
    status["rank_checks"] = {"n": n_rank, "unequal": n_unequal}

    # comparison with the reference
    i = len(recs) - 1
    loss = smooth_at(recs, i, "train/loss", K)
    proxy = smooth_at(recs, i, "rate/weight_symbol_entropy_proxy_B", K)
    rloss = smooth_ref(refrecs, recs, i, "train/loss", K) if refrecs else None
    rproxy = smooth_ref(refrecs, recs, i, "rate/weight_symbol_entropy_proxy_B", K) if refrecs else None
    status.update({"loss": loss, "ref_loss": rloss, "proxy_B": proxy, "ref_proxy_B": rproxy,
                   "loss_minus_ref": (loss - rloss) if loss is not None and rloss is not None else None,
                   "proxy_ratio": (proxy / rproxy) if proxy is not None and rproxy else None,
                   "rate_bits": num(last, "rate/rate_bits"),
                   "scale_grad_norm": num(last, "rate/scale_grad_norm")})
    own_gates = os.path.exists(os.path.join(arm, "watch", "own_gates"))  # arms damaged by design carry their own gates
    if not own_gates and status["loss_minus_ref"] is not None and step > T["LOSS_AFTER"] and status["loss_minus_ref"] > T["LOSS_HARD"]:
        A("loss_vs_ref", "hard", step, epoch, round(loss, 5), round(rloss, 5), "ref + %.3f" % T["LOSS_HARD"])
    pr = status["proxy_ratio"]
    if not own_gates and pr is not None and (pr < T["PROXY_LO"] or pr > T["PROXY_HI"]):
        A("proxy_ratio", "hard", step, epoch, round(proxy, 1), round(rproxy, 1),
          "ratio in [%.2f, %.2f], observed %.3f" % (T["PROXY_LO"], T["PROXY_HI"], pr))

    # scale grad blow-up relative to its step-64 value
    sg = [(r["step"], num(r, "rate/scale_grad_norm")) for r in recs if num(r, "rate/scale_grad_norm") is not None]
    if sg:
        base = min(sg, key=lambda p: abs(p[0] - T["SCALEGRAD_REF_STEP"]))
        status["scale_grad_step64"] = base[1]
        if step > base[0] and sg[-1][1] is not None and base[1] and sg[-1][1] > T["SCALEGRAD_X"] * base[1]:
            A("scale_grad_blowup", "hard", step, epoch, round(sg[-1][1], 4), round(base[1], 4), "%.0f x step-%d value" % (T["SCALEGRAD_X"], base[0]))

    # early gate: tighter limits at step 64, 256 and the end of epoch 1 (first record with epoch >= 1).
    # Skipped for arms that start damaged by design (pruned / grown) and carry their own pre-registered gates:
    # marked by <arm>/watch/own_gates (one line naming the gate script).
    own_gates = os.path.exists(os.path.join(arm, "watch", "own_gates"))
    if refrecs and not own_gates:
        gates = [("g64", 64), ("g256", 256)]
        e1 = [r for r in recs if (r.get("epoch") or 0) >= 1.0]
        if e1:
            gates.append(("gE1", e1[0]["step"]))
        for name, gs in gates:
            idx = [j for j, r in enumerate(recs) if r["step"] >= gs]
            if not idx:
                continue
            j = idx[0]
            gl, gp = smooth_at(recs, j, "train/loss", K), smooth_at(recs, j, "rate/weight_symbol_entropy_proxy_B", K)
            rl, rp = smooth_ref(refrecs, recs, j, "train/loss", K), smooth_ref(refrecs, recs, j, "rate/weight_symbol_entropy_proxy_B", K)
            st = recs[j]["step"]
            if gl is not None and rl is not None and gl - rl > T["EARLY_LOSS"]:
                A("early_gate_loss_" + name, "hard", st, recs[j].get("epoch"), round(gl, 5), round(rl, 5), "ref + %.3f" % T["EARLY_LOSS"])
            if gp is not None and rp and not (T["EARLY_PROXY_LO"] <= gp / rp <= T["EARLY_PROXY_HI"]):
                A("early_gate_proxy_" + name, "hard", st, recs[j].get("epoch"), round(gp, 1), round(rp, 1),
                  "ratio in [%.2f, %.2f], observed %.3f" % (T["EARLY_PROXY_LO"], T["EARLY_PROXY_HI"], gp / rp))

    # soft: loss above reference + LOSS_SOFT at each of the last N epoch ends (not for own-gated arms either)
    if refrecs and not own_gates:
        n = int(T["LOSS_SOFT_EPOCHS"])
        top = int(math.floor(epoch + 1e-9)) if epoch is not None else 0
        if top >= n:
            diffs = []
            for e in range(top - n + 1, top + 1):
                idx = [j for j, r in enumerate(recs) if (r.get("epoch") or 0) >= e - 1e-9]
                if not idx:
                    break
                j = idx[0]
                a, b = smooth_at(recs, j, "train/loss", K), smooth_ref(refrecs, recs, j, "train/loss", K)
                if a is None or b is None:
                    break
                diffs.append(a - b)
            if len(diffs) == n and min(diffs) > T["LOSS_SOFT"]:
                A("loss_persist", "soft", step, epoch, round(min(diffs), 5), None, "ref + %.3f for %d epochs" % (T["LOSS_SOFT"], n))

    # soft: steps/s well below the arm's own median
    sps = [num(r, "steps_per_s") for r in recs[1:] if num(r, "steps_per_s")]
    if len(sps) >= 10:
        med = sorted(sps)[len(sps) // 2]
        cur = sum(sps[-3:]) / len(sps[-3:])
        status["steps_per_s"] = {"recent": cur, "median": med}
        if cur < T["SPS_FRAC"] * med:
            A("slow", "soft", step, epoch, round(cur, 4), round(med, 4), "%.2f x median" % T["SPS_FRAC"])

    # soft: occupancy (latest watch/occupancy-eNNNN.tsv)
    occs = sorted(glob.glob(os.path.join(arm, "watch", "occupancy-e*.tsv")))
    if occs and not replay:
        try:
            with open(occs[-1]) as f:
                rows = [l.rstrip("\n").split("\t") for l in f]
            hdr = rows[0]
            worst = None
            for r in rows[1:]:
                d = dict(zip(hdr, r))
                if float(d["rows"]) * float(d["cols"]) >= T["OCC_MIN_ELEMS"]:
                    s0 = float(d["share_0"])
                    if worst is None or s0 > worst[1]:
                        worst = (d["tensor"], s0)
            status["occupancy"] = {"file": os.path.basename(occs[-1]), "max_share0_large": worst}
            if worst and worst[1] > T["OCC0"]:
                A("occupancy_zero", "soft", step, epoch, "%s share_0=%.3f" % worst, None, "share_0 <= %.2f" % T["OCC0"])
        except (IOError, ValueError, KeyError):
            pass

    # soft: idle log (live arms only)
    planned = None  # training finished (the job then runs its evaluation without writing the jsonl): not idle
    try:
        with open(os.path.join(arm, "cfg.json")) as f:
            c = json.load(f)
            planned = float(c.get("stop_at") or c.get("epochs") or 0) or None  # stop_at: arm ends early by design
    except (IOError, ValueError):
        pass
    finished = planned is not None and epoch is not None and epoch >= planned - 1e-3
    stopped = any(os.path.exists(os.path.join(arm, x)) for x in ("DONE", "STOP", os.path.join("train", "STOP")))
    if not replay and now is not None and not finished and not stopped:
        # a job that claimed the arm (jobs/<id>) after the last log write is resuming it (load + compile): count from the claim
        claims = [os.path.getmtime(p) for p in glob.glob(os.path.join(arm, "jobs", "*")) + glob.glob(os.path.join(arm, "LOCK"))]
        age = (now - max([log_mtime_path(log_path(arm))] + claims)) / 60.0
        status["log_age_min"] = round(age, 1)
        if age > T["IDLE_MIN"] and age < 120:
            A("idle", "soft", step, epoch, round(age, 1), None, "%.0f min" % T["IDLE_MIN"])

    hard = [a for a in alarms if a.level == "hard"]
    status["state"] = "HARD" if hard else ("soft" if alarms else "ok")
    status["alarms"] = [a.as_dict() for a in alarms]
    return status, alarms


# ------------------------------------------------------------------ output
def utc():
    return datetime.utcnow().strftime("%Y-%m-%dT%H:%M:%SZ")


def hp_work():
    w = os.environ.get("HP_WORK")
    if w:
        return w
    return os.path.abspath(os.path.join(HERE, "..", "..", "..", "..", "hutter-prize-work"))


def load_events(path):
    ev = []
    try:
        with open(path) as f:
            for l in f:
                try:
                    ev.append(json.loads(l))
                except ValueError:
                    pass
    except IOError:
        pass
    return ev


def atomic_write(path, text):
    tmp = path + ".tmp%d" % os.getpid()
    with open(tmp, "w") as f:
        f.write(text)
    os.rename(tmp, path)


def do_check(arm, ref, mode="alarm", max_step=None, out_dir=None, quiet=False, T=None, write_shared=True):
    T = T or thresholds()
    arm = os.path.abspath(arm)
    ref = os.path.abspath(ref) if ref else None
    if ref is None:
        try:
            with open(os.path.join(arm, "watch", "ref")) as f:
                ref = f.read().strip() or None
        except IOError:
            pass
    replay = max_step is not None
    status, alarms = evaluate(arm, ref, T, max_step, now=time.time(), replay=replay)
    if replay:
        # replay: walk through the history (every 4th record) as the live watcher would have, keep the union
        steps = [r["step"] for r in read_jsonl(log_path(arm), max_step)]
        union = {}
        for s in steps[:-1:4]:
            for a in evaluate(arm, ref, T, s, replay=True)[1]:
                union.setdefault((a.rule, a.step), a)
        for a in alarms:
            union.setdefault((a.rule, a.step), a)
        alarms = sorted(union.values(), key=lambda a: (a.step, a.rule))
        status["alarms"] = [a.as_dict() for a in alarms]
        status["state"] = "HARD" if any(a.level == "hard" for a in alarms) else ("soft" if alarms else "ok")
    wdir = out_dir or os.path.join(arm, "watch", "replay" if replay else "")
    os.makedirs(wdir, exist_ok=True)
    job = latest_job(arm)
    jobs = owner_jobs(arm)
    status["mode"] = mode
    status["checked_utc"] = utc()
    status["job"] = job
    status["thresholds"] = T
    ev_path = os.path.join(wdir, "events.jsonl")
    old = load_events(ev_path)
    seen = set((e.get("rule"), e.get("step")) for e in old)
    last_step = {}
    for e in old:
        last_step[e.get("rule")] = max(last_step.get(e.get("rule"), -10 ** 9), e.get("step") or 0)
    new = []
    for a in alarms:
        if (a.rule, a.step) in seen:
            continue
        if a.step - last_step.get(a.rule, -10 ** 9) < T["REPEAT_STEPS"] and a.rule in last_step:
            continue
        action = "none"
        if a.level == "hard":
            if mode == "enforce" and not replay:
                if jobs:
                    res = []
                    for j in jobs:
                        rc = subprocess.call(["scancel", j])
                        res.append("scancel %s rc=%d" % (j, rc))
                    action = "; ".join(res)
                else:
                    action = "none (no watch/owner: refuses to cancel)"
            else:
                action = "alarm-only (would scancel %s)" % (",".join(jobs) if jobs else "nothing: no owner")
        e = {"utc": utc(), "job": job, "step": a.step, "epoch": a.epoch, "rule": a.rule, "level": a.level,
             "observed": a.observed, "reference": a.reference, "threshold": a.threshold, "action": action,
             "actor": "watcher"}
        if a.note:
            e["note"] = a.note
        new.append(e)
    if new:
        with open(ev_path, "a") as f:
            for e in new:
                f.write(json.dumps(e) + "\n")
        if write_shared and not replay and out_dir is None:
            d = os.path.join(hp_work(), "watch")
            os.makedirs(d, exist_ok=True)
            with open(os.path.join(d, "alarms.log"), "a") as f:
                for e in new:
                    f.write("%s %s %s step=%s %s %s obs=%s ref=%s thr=%s action=%s\n" % (
                        e["utc"], os.path.basename(arm), e["level"].upper(), e["step"], e["rule"], "job=%s" % e["job"],
                        e["observed"], e["reference"], e["threshold"], e["action"]))
    status["new_events"] = len(new)
    atomic_write(os.path.join(wdir, "status.json"), json.dumps(status, indent=1, sort_keys=True) + "\n")
    if not quiet:
        fmt = lambda v: "n/a" if v is None else "%.4f" % v
        print("%s: state=%s step=%s epoch=%s loss-ref=%s proxy_ratio=%s new_events=%d" % (
            os.path.basename(arm), status["state"], status.get("step"), fmt(status.get("epoch")),
            fmt(status.get("loss_minus_ref")), fmt(status.get("proxy_ratio")), len(new)))
        for a in alarms:
            print("  %-5s %-22s step=%s obs=%s ref=%s thr=%s" % (a.level, a.rule, a.step, a.observed, a.reference, a.threshold))
    return status, alarms


def log_mtime(arm):
    try:
        return log_mtime_path(log_path(arm))
    except OSError:
        return 0


def do_sweep(root, mode):
    pat = os.path.join(root, "*", "full", "arms", "*", "watch", "ref")
    found = glob.glob(os.path.join(root, "*", "*", "arms", "*", "watch", "ref")) + glob.glob(os.path.join(root, "*", "arms", "*", "watch", "ref"))
    n = 0
    for refp in sorted(set(found)):
        arm = os.path.dirname(os.path.dirname(refp))
        if time.time() - log_mtime(arm) > 2 * 3600:
            continue
        try:
            do_check(arm, None, mode)
            n += 1
        except Exception as ex:  # a watcher bug must never take the sweep down
            sys.stderr.write("sweep: %s failed: %r\n" % (arm, ex))
    print("sweep: %d arms checked" % n)


def saved_epochs(arm):
    s = set()
    for ln in train_log_lines(arm):
        m = re.match(r"STATE saved epoch (\d+)", ln)
        if m:
            s.add(int(m.group(1)))
    return s


def do_sidecar(arm, ref, interval, mode):
    arm = os.path.abspath(arm)
    py = os.environ.get("WATCH_OCC_PY", "")
    done_occ = set()
    t_start = time.time()   # a fresh arm has no log yet, a resumed one an old log: idle counts from the later of the two
    while True:
        do_check(arm, ref, mode)
        if py and os.environ.get("WATCH_OCCUPANCY", "1") == "1":
            for e in sorted(saved_epochs(arm) - done_occ):
                ms = os.path.join(arm, "train", "milestones", "e%04d" % e)
                if os.path.exists(os.path.join(ms, "model.tch")):
                    out = os.path.join(arm, "watch", "occupancy-e%04d.tsv" % e)
                    subprocess.call([py, os.path.join(HERE, "occupancy.py"), ms, "--out", out])
                done_occ.add(e)
        if time.time() - max(log_mtime(arm), t_start) > 30 * 60:
            print("sidecar: log idle for 30 min, exiting")
            return
        time.sleep(interval)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd")
    for name in ("check", "sidecar"):
        p = sub.add_parser(name)
        p.add_argument("arm")
        p.add_argument("--ref")
        p.add_argument("--mode", choices=["alarm", "enforce"], default="alarm")
        if name == "check":
            p.add_argument("--max-step", type=int)
            p.add_argument("--out-dir")
            p.add_argument("--quiet", action="store_true")
        else:
            p.add_argument("--interval", type=float, default=60)
    p = sub.add_parser("sweep")
    p.add_argument("--root", default=os.path.join(hp_work(), "runs"))
    p.add_argument("--mode", choices=["alarm", "enforce"], default="alarm")
    a = ap.parse_args()
    if a.cmd == "check":
        st, al = do_check(a.arm, a.ref, a.mode, a.max_step, a.out_dir, a.quiet)
        sys.exit(2 if st["state"] == "HARD" else 0)
    elif a.cmd == "sweep":
        do_sweep(a.root, a.mode)
    elif a.cmd == "sidecar":
        do_sidecar(a.arm, a.ref, a.interval, a.mode)
    else:
        ap.print_help()


if __name__ == "__main__":
    main()
