#!/usr/bin/env python3
"""collect33.py [--out results.tsv]: every evaluation of every ladder arm in one table.

Rows: rung, mode (sweep | scratch | ft | tie | eval0), arm, epoch, bits_per_tok, n_scored, params, source.
Reads <ROOT>/<rung>/<mode>/<arm>/train/result.json (rx7q: in-run evals + the final one at the end of the plan) and
<ROOT>/<rung>/ft/init/eval0-<x>/result.json (rx3a eval-only of each fine-tune start state, epoch 0).
Also writes epoch-mean train losses from log.jsonl (bits) as mode 'train' rows, for curves.
"""
import argparse
import glob
import json
import math
import os

W = os.environ["HP_WORK"]
ROOT = os.path.join(W, "runs", "33-ladder")


def rows():
    out = []
    for res in sorted(glob.glob(os.path.join(ROOT, "k*", "*", "*", "train", "result.json"))):
        arm_dir = os.path.dirname(os.path.dirname(res))
        rung, mode, arm = arm_dir[len(ROOT) + 1:].split(os.sep)[:3]
        r = json.load(open(res))
        cfg = r.get("config") or {}
        plan = cfg.get("epochs")
        evs = list(r.get("evals", []))
        # rx7q starts a fresh result.json on resume: recover earlier in-run evals from every job's train log
        have = {e.get("epoch") for e in evs if e.get("tag") != "final"}
        for lg in sorted(glob.glob(os.path.join(arm_dir, "jobs", "*", "logs", "train-*.log"))):
            for line in open(lg, errors="replace"):
                if line.startswith("EVAL "):
                    try:
                        e = json.loads(line[5:])
                    except ValueError:
                        continue
                    if e.get("tag") != "final" and e.get("epoch") not in have:
                        evs.append(e)
                        have.add(e.get("epoch"))
        for e in evs:
            ep = e.get("epoch")
            if e.get("tag") == "final":
                ep = plan
            out.append(dict(rung=rung, mode=mode, arm=arm, epoch=ep, bits=e["bits_per_tok"], n=e.get("n_scored"),
                            params=r.get("params"), src=res, tag=e.get("tag", "")))
        lj = os.path.join(arm_dir, "train", "log.jsonl")
        if os.path.exists(lj):
            acc = {}
            for line in open(lj):
                try:
                    x = json.loads(line)
                except ValueError:
                    continue
                if "train/loss" not in x:
                    continue
                ep = int(math.ceil(x["epoch"] - 1e-9))
                s = acc.setdefault(ep, [0.0, 0])
                s[0] += x["train/loss"]
                s[1] += 1
            for ep, (s, n) in sorted(acc.items()):
                out.append(dict(rung=rung, mode="train:" + mode, arm=arm, epoch=ep, bits=s / n / math.log(2), n=n,
                                params=r.get("params"), src=lj, tag="epoch-mean"))
    for res in sorted(glob.glob(os.path.join(ROOT, "k*", "ft", "init", "eval0-*", "result.json"))):
        rung = res[len(ROOT) + 1:].split(os.sep)[0]
        arm = os.path.basename(os.path.dirname(res))[len("eval0-"):]
        r = json.load(open(res))
        e = r["evals"][-1]
        out.append(dict(rung=rung, mode="eval0", arm=arm, epoch=0, bits=e["bits_per_tok"], n=e.get("n_scored"),
                        params=r.get("params"), src=res, tag="eval0"))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(ROOT, "results.tsv"))
    a = ap.parse_args()
    R = rows()
    with open(a.out, "w") as f:
        f.write("rung\tmode\tarm\tepoch\tbits_per_tok\tn_scored\tparams\ttag\tsource\n")
        for r in R:
            f.write("%s\t%s\t%s\t%s\t%.6f\t%s\t%s\t%s\t%s\n" % (r["rung"], r["mode"], r["arm"], r["epoch"], r["bits"],
                                                              r["n"], r["params"], r["tag"], r["src"]))
    print("%d rows -> %s" % (len(R), a.out))


if __name__ == "__main__":
    main()
