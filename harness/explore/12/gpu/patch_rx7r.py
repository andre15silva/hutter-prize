#!/usr/bin/env python3
"""patch_rx7r.py <rx7r.py in> <rx7r_s12.py out>: slot 12's copy of upstream's rx7r.py with two additions, nothing else:
  * cfg "save_steps": [n, ...]  -> rank 0 saves model_s<n>.tch in out/ after optimizer step n (QAT-phase state dict)
  * at "stop_step" the model is saved as out/model.tch before returning (upstream returns without saving)
Purpose: a short, fixed-row-budget fine-tune (the budget a compressor could spend on one CPU core) with checkpoints."""
import sys

src = open(sys.argv[1]).read()
a = "        step += 1\n        win_steps += 1\n"
assert src.count(a) == 1, "anchor 1"
src = src.replace(a, a + "        if main_p and step in set(int(x) for x in cfgj.get(\"save_steps\", [])):\n"
                         "            torch.save(raw.state_dict(), os.path.join(out, \"model_s%d.tch\" % step))\n"
                         "            print(\"S12 saved model_s%d.tch\" % step, flush=True)\n")
b = "                print(\"STOP_STEP reached at step %d\" % step, flush=True)\n"
assert src.count(b) == 1, "anchor 2"
src = src.replace(b, b + "                torch.save(raw.state_dict(), os.path.join(out, \"model.tch\"))\n")
open(sys.argv[2], "w").write(src)
print("patched", sys.argv[1], "->", sys.argv[2])
