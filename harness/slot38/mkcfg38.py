#!/usr/bin/env python3
"""mkcfg38.py: evaluation configs (rx3a keys) for the ablation map.

    mkcfg38.py parent2  <out.json>     bf16 parent of p2l2x20 (runs/04-qgap/full/parent2)
    mkcfg38.py p2l2x20  <out.json>     strict deployed form of the p2l2x20 container (slot 31's strict.tch + qrow)
    mkcfg38.py rung <k40|k20|k10> <out.json>   slot 33's rung parent (ctl.c128), bf16
"""
import json
import os
import sys

W = os.environ["HP_WORK"]
GEOM = {"k40": "g30", "k20": "g42", "k10": "g60"}


def base():
    c = json.load(open(os.path.join(W, "runs/s31/p2l2x20/state/arch.json")))
    c.pop("_hp_edit", None)
    c.update(epochs=0, eval=True, init_strict=True)
    assert c["overrides"]["window_size"] == 2048
    return c


def main():
    a = sys.argv[1:]
    c = base()
    if a[0] == "parent2":
        c.update(name="s38_parent2", phase="bf16", init=os.path.join(W, "runs/04-qgap/full/parent2/train/model.tch"))
        out = a[1]
    elif a[0] == "p2l2x20":
        s = os.path.join(W, "runs/s31/p2l2x20/state")
        c.update(name="s38_p2l2x20", phase="fp32", init=os.path.join(s, "strict.tch"), mixed=os.path.join(s, "qrow.npz"))
        out = a[1]
    elif a[0] == "rung":
        sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "slot33"))
        import rung as R
        c["overrides"].update(R.geom_overrides(GEOM[a[1]]))
        c.update(name="s38_%s" % a[1], phase="bf16",
                 init=os.path.join(W, "runs/33-ladder/%s/scratch/ctl.c128/train/model.tch" % a[1]))
        out = a[2]
    else:
        raise SystemExit(__doc__)
    c["out"] = os.path.dirname(os.path.abspath(out))
    assert os.path.exists(c["init"]), c["init"]
    json.dump(c, open(out, "w"), indent=1)
    print(out)


if __name__ == "__main__":
    main()
