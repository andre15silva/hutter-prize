#!/usr/bin/env python3
"""norms106.py (slot 106): J077 prior-activation-scale trajectory + J027 step 1 weight-norm ratios (CPU, read-only)."""
import json, math, os, sys
import numpy as np
import torch

R = "/proj/assert-berzelius/users/x_andaf/hutter-prize-work/runs"
OUT = R + "/106-gates"


def load(p):
    sd = torch.load(p, map_location="cpu", weights_only=False)
    for k in ("model", "state_dict", "model_state_dict"):
        if isinstance(sd, dict) and k in sd and isinstance(sd[k], dict):
            sd = sd[k]
    return {k.replace("_orig_mod.", "").replace("module.", ""): v for k, v in sd.items() if torch.is_tensor(v)}


res = {}
# ---------- J077 ----------
print("== J077: activation scales", flush=True)
B = R + "/04-qgap/full/arms/b80w/train"
P = R + "/04-qgap/full/arms/p2l2x20/train"
paths = [("b80w q0", B + "/init_q0_model.tch")] + [("b80w e%d" % e, B + "/milestones/e%04d/model.tch" % e)
                                                   for e in (1, 2, 4, 8, 12, 16, 20)]
paths += [("b80w_fin", R + "/80-bundle/b80w_fin/train/model.tch"),
          ("p2l2x20 q0", P + "/init_q0_model.tch"), ("p2l2x20 e20", P + "/milestones/e0020/model.tch")]
j077 = {}
first = True
for name, p in paths:
    if not os.path.exists(p):
        print("missing", name, p)
        continue
    sd = load(p)
    acts = {k: v for k, v in sd.items() if "quantize_activation" in k and k.endswith("scale")}
    if first:
        print("n activation scales:", len(acts))
        for k in sorted(acts)[:6]:
            print("  ", k, tuple(acts[k].shape))
        pk = [k for k in sd if "prior_embedding" in k]
        print("prior_embedding keys:", pk)
        first = False
    pe = {k: float(v.float().flatten()[0]) for k, v in acts.items() if "prior_embedding" in k}
    allv = np.array([float(v.float().flatten()[0]) for v in acts.values()])
    j077[name] = dict(prior=pe, all=dict(zip(sorted(acts), [float(acts[k].float().flatten()[0]) for k in sorted(acts)])))
    print("%-12s prior %s   all-sites median %.5g" % (name, pe, float(np.median(allv))), flush=True)
res["j077"] = j077
# per-site ratio trained/init for all activation sites (b80w)
if "b80w q0" in j077 and "b80w e20" in j077:
    q0, e20 = j077["b80w q0"]["all"], j077["b80w e20"]["all"]
    r = np.array([e20[k] / q0[k] for k in q0 if q0[k] != 0])
    print("b80w all sites e20/q0: median %.3f, q10 %.3f, q90 %.3f, share |ln r|>ln1.5: %.2f" % (
        np.median(r), np.quantile(r, .1), np.quantile(r, .9), float(np.mean(np.abs(np.log(r)) > math.log(1.5)))))
    res["j077_allsite_ratio"] = dict(median=float(np.median(r)), q10=float(np.quantile(r, .1)), q90=float(np.quantile(r, .9)))

# ---------- J027 step 1 ----------
print("\n== J027 step 1: weight norms at e16 (wd0 vs ctl)", flush=True)
j027 = {}
for rung in ("k10", "k20"):
    w = load(R + "/44-ladder/%s/wd0/train/state/model.tch" % rung)
    c = load(R + "/33-ladder/%s/ftlr0.0005/ctl/train/state/model.tch" % rung)
    par = load(R + "/33-ladder/%s/scratch/ctl.c128/train/model.tch" % rung)
    rows = []
    for k in sorted(w):
        if k not in c or w[k].ndim != 2:
            continue
        muon = k.startswith("blocks.")
        nw, nc = float(w[k].float().norm()), float(c[k].float().norm())
        npar = float(par[k].float().norm()) if k in par else float("nan")
        rows.append(dict(k=k, muon=muon, n=int(w[k].numel()), wd0=nw, ctl=nc, parent=npar, ratio=nw / nc if nc else float("nan")))
    mu = [r for r in rows if r["muon"]]
    rat = np.array([r["ratio"] for r in mu])
    wsum = np.array([r["ctl"] ** 2 for r in mu])
    sw = float(np.sqrt(sum(r["wd0"] ** 2 for r in mu) / sum(r["ctl"] ** 2 for r in mu)))
    gw = np.array([r["wd0"] / r["parent"] for r in mu])
    gc = np.array([r["ctl"] / r["parent"] for r in mu])
    summ = dict(n_muon=len(mu), median=float(np.median(rat)), q10=float(np.quantile(rat, .1)), q90=float(np.quantile(rat, .9)),
                min=float(rat.min()), max=float(rat.max()), share_gt_1p3=float(np.mean(rat > 1.3)),
                share_gt_1p1=float(np.mean(rat > 1.1)), global_ratio=sw,
                wd0_vs_parent_median=float(np.median(gw)), ctl_vs_parent_median=float(np.median(gc)))
    adam = [r for r in rows if not r["muon"]]
    summ["adamw_2d_ratios"] = {r["k"]: r["ratio"] for r in adam}
    j027[rung] = dict(summary=summ, rows=rows)
    print(rung, json.dumps({k: v for k, v in summ.items() if k != "adamw_2d_ratios"}), flush=True)
    print("  adamw 2-D:", {k: round(v, 3) for k, v in summ["adamw_2d_ratios"].items()})
    # by tensor type
    typ = {}
    for r in mu:
        t = ".".join(p for p in r["k"].split(".")[2:] if not p.isdigit())
        typ.setdefault(t, []).append(r["ratio"])
    for t, v in sorted(typ.items()):
        print("   %-50s n %2d median %.3f" % (t, len(v), float(np.median(v))))
res["j027"] = j027
json.dump(res, open(OUT + "/norms106.json", "w"), indent=1)
print("wrote", OUT + "/norms106.json")
