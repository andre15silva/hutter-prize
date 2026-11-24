"""Slot 34 gate summary: r = (bits_U1 - bits_B)/bits_B per size and epoch budget, the pre-registered projection to
~700 epochs and the implied S (dS = -r * 65.5 MB + 0.10 MB context credit; positive = saving)."""
import glob, json, math, os, sys
import numpy as np
R = sys.argv[1] if len(sys.argv) > 1 else "/proj/assert-berzelius/users/x_andaf/hutter-prize-work/runs/34-tok"
res = {}
for f in glob.glob(os.path.join(R, "S*-*-s*-e*.json")):
    sz, arm, s, e = os.path.basename(f)[:-5].split("-")
    j = json.load(open(f))
    res[(sz, arm, int(s[1:]), int(e[1:]))] = j
print("size E | B bits/byte (s1,s2) | U1 bits/byte (s1,s2) | r per seed | r mean | seed spread B,U1 | U1 cont bits/byte")
out = {}
for sz in ("S1", "S2"):
    for E in (8, 32):
        b = [res[(sz, "B", s, E)]["final_bits"] for s in (1, 2) if (sz, "B", s, E) in res]
        u = [res[(sz, "U1", s, E)]["final_bits"] for s in (1, 2) if (sz, "U1", s, E) in res]
        if len(b) < 2 or len(u) < 2:
            continue
        rs = [(u[i] - b[i]) / b[i] for i in range(2)]
        r = (np.mean(u) - np.mean(b)) / np.mean(b)
        sp = max(abs(b[0] - b[1]) / np.mean(b), abs(u[0] - u[1]) / np.mean(u))
        cb = [res[(sz, "U1", s, E)].get("cont_bits_per_byte", float("nan")) for s in (1, 2)]
        out[(sz, E)] = dict(r=r, spread=sp)
        print(f"{sz} {E:2d} | {b[0]:.4f} {b[1]:.4f} | {u[0]:.4f} {u[1]:.4f} | {rs[0]*100:+.2f}% {rs[1]*100:+.2f}% | "
              f"{r*100:+.2f}% | {sp*100:.2f}% | {cb[0]:.3f} {cb[1]:.3f}")
for sz in ("S1", "S2"):
    if (sz, 8) in out and (sz, 32) in out:
        r8, r32 = out[(sz, 8)]["r"], out[(sz, 32)]["r"]
        if r32 < 0 and r8 < 0 and abs(r32) < abs(r8):
            f = math.sqrt(r32 / r8)                         # per doubling (2 doublings 8 -> 32)
            rp = r32 * f ** math.log2(700 / 32)
            how = f"gain fading x{f:.2f}/doubling -> projected r(700) {rp*100:+.3f}%"
        else:
            rp = r32
            how = "no fading correction (r32 used as is)"
        dS = -rp * 65.5 + 0.10
        print(f"{sz}: r8 {r8*100:+.2f}% r32 {r32*100:+.2f}% ; {how}; dS = {dS:+.2f} MB (kill < 0.30)")
