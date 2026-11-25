#!/usr/bin/env python3
"""screen.py <armfile.json> <outdir> [jobs]: run fwrep for every arm on the A19 and B150 capture records
(cold start: dW = 0, first 20 % not scored, as slot 07), plus B150 chained from the same arm's A19 end state
(all rows scored). Writes <outdir>/<arm>.<slice>.json and a summary table <outdir>/summary.tsv with the mixture
CE change against the arm named "base" (bits/token; negative = better).

armfile: {"arm name": ["--dg", "1e-5", ...], ...}"""
import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

H = os.path.dirname(os.path.abspath(__file__))
C = os.path.join(os.environ["HP_WORK"], "runs/47-fw-head/cap")
SL = {"A19": 21000000, "B150": 150000000}


def run(args, out):
    if os.path.exists(out) and os.path.getsize(out) > 0:
        return json.load(open(out))
    r = subprocess.run([os.path.join(H, "fwrep")] + args, capture_output=True, text=True, check=True)
    js = json.loads(r.stdout.strip().splitlines()[-1])
    js["args"] = args
    json.dump(js, open(out, "w"))
    return js


def arm_job(name, extra, od):
    res = {}
    for s, t0 in SL.items():
        st = os.path.join(od, "%s.%s.state" % (name, s)) if s == "A19" else None
        args = ["--rows", "%s/%s.rec" % (C, s), "--params", "%s/ship.params" % C, "--t0", str(t0), "--warm", "0.2",
                "--out", os.path.join(od, "%s.%s.lpf" % (name, s))] + extra
        if st:
            args += ["--save-state", st]
        res[s] = run(args, os.path.join(od, "%s.%s.json" % (name, s)))
    st = os.path.join(od, "%s.A19.state" % name)
    args = ["--rows", "%s/B150.rec" % C, "--params", "%s/ship.params" % C, "--t0", str(SL["B150"]), "--warm", "0",
            "--load-state", st, "--out", os.path.join(od, "%s.B150c.lpf" % name)] + extra
    res["B150c"] = run(args, os.path.join(od, "%s.B150c.json" % name))
    return name, res


def main():
    arms = json.load(open(sys.argv[1]))
    od = sys.argv[2]
    os.makedirs(od, exist_ok=True)
    jobs = int(sys.argv[3]) if len(sys.argv) > 3 else os.cpu_count()
    with ThreadPoolExecutor(jobs) as ex:
        out = dict(ex.map(lambda kv: arm_job(kv[0], kv[1], od), arms.items()))
    base = out.get("base")
    with open(os.path.join(od, "summary.tsv"), "w") as f:
        f.write("arm\tslice\tce_main\tce_fw\tmix_ce\tmix_a\tvalue\td_mix_vs_base\td_fw_vs_base\n")
        for name, res in out.items():
            for s, js in res.items():
                value = js["ce_main"] - js["mix_ce"]
                dm = js["mix_ce"] - base[s]["mix_ce"] if base else float("nan")
                df = js["ce_fw"] - base[s]["ce_fw"] if base else float("nan")
                f.write("%s\t%s\t%.6f\t%.6f\t%.6f\t%.4f\t%.6f\t%+.6f\t%+.6f\n" % (
                    name, s, js["ce_main"], js["ce_fw"], js["mix_ce"], js["mix_a"], value, dm, df))
    print(open(os.path.join(od, "summary.tsv")).read())


if __name__ == "__main__":
    main()
