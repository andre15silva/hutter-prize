#!/usr/bin/env python3
"""cool106_cfg.py (slot 106, J027 step 2): configs of the matched 2-epoch cooldowns of the slot 44 e16 states.

For rung in k10, k20 and arm in wd0, ctl: init = the arm's e16 state (model + Muon/AdamW moments), 2 epochs,
cosine LR multiplier from the e16 value (read from the arm's last log record) to 0, same seed / data order for both
arms, each arm keeps its own Muon wd (wd0: 0 via rx7q_s44 _slot44; ctl: rx7q default 0.1). Eval after e1 and at the end.
"""
import json, os
R = "/proj/assert-berzelius/users/x_andaf/hutter-prize-work/runs"
OUT = R + "/106-gates/cool"
SRC = {"wd0": R + "/44-ladder/%s/wd0", "ctl": R + "/33-ladder/%s/ftlr0.0005/ctl"}
lines = []
for rung in ("k10", "k20"):
    for arm in ("wd0", "ctl"):
        src = SRC[arm] % rung
        c = json.load(open(src + "/cfg.json"))
        last = json.loads(open(src + "/train/log.jsonl").readlines()[-1])
        st = json.load(open(src + "/train/state/state.json"))
        assert st["epoch"] == 16 and abs(last["epoch"] - 16) < 1e-9, (src, st["epoch"], last["epoch"])
        m16 = float(last["optim/lr_multiplier"])
        for k in ("rewarm", "stop_at", "init_strict"):
            c.pop(k, None)
        d = "%s/%s_%s" % (OUT, rung, arm)
        c.update(name="s106_cool_%s_%s" % (rung, arm), out=d + "/train", epochs=2,
                 init=src + "/train/state/model.tch", init_strict=True,
                 init_opt=src + "/train/state/opt.pt", init_opt_phase="bf16", init_opt_arch=c.get("arch"),
                 anneal={"from_mult": m16, "to_mult": 0.0}, eval_epochs=[1], eval_every=0, state_every=1,
                 keep_every=1000, resume="auto")
        if arm == "ctl":
            c.pop("_slot44", None)
        else:
            assert c["_slot44"]["muon_wd"] == 0.0
        c["_slot106"] = {"src": src, "src_state_sha256": st["sha256_model.tch"], "m16": m16}
        os.makedirs(d, exist_ok=True)
        json.dump(c, open(d + "/cfg.json", "w"), indent=1)
        lines.append("%s %s %s" % (d, rung, arm))
        print(d, "m16 %.5f" % m16, "muon_wd", c.get("_slot44", {}).get("muon_wd", "default 0.1"))
open(OUT + "/arms.txt", "w").write("\n".join(lines) + "\n")
