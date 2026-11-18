#!/usr/bin/env python3
"""Q3: container size versus weight distortion for post-hoc (no data, no retraining) changes of
the shipped weights, and candidate weight sets for the evaluator.

  python -I q3_candidates.py <upstream 2.0 root> <q1/decoded.npz> <out dir> [--procs N] [--extra id=raw ...]

Families (all act on the decoded tensors; the unit order is re-derived by the writer):
  zero   zero the weights with the smallest |q| x row scale / RMS of their tensor, over all int4
         tensors; parameter = fraction of all int4 weights newly set to zero
  snap7  project rows onto the 7 values {0, +-2, +-4, +-7} that already hold 83 % of the weights
         (nearest value; ties 1 -> 0|2 and 3 -> 2|4 alternate so that the row's sum of squares
         is kept); parameter = fraction of rows projected, rows with the smallest relative
         change first
  snap5  the same with the best 5-value set {0, +-a, +-b} (least squared change over all weights)
  rows   remove MLP units: in every block the fraction of units with the smallest
         ||up row|| x ||down column|| (effective weights); the down column is zeroed and the up
         row is replaced by a marker row (one small entry, distinct per unit, so that the unit
         order stays readable); parameter = fraction of the 16,384 units
  bf16   round the mantissa of all row scales and of the bf16-valued f32 tensors (not the group
         keys, not the activation scales) from 7 to m bits; parameter = m
Sizes on the curves are estimates (static entropy under the shipped coder's contexts, calibrated
against the real writer on the candidates); every candidate is written with the real writer.

Outputs: <out>/curves.tsv, <out>/MANIFEST.tsv, <out>/<id>/<id>.np2.c5 and <id>.raw.
"""
import os
import sys
import time
from multiprocessing import Pool

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import np2lib  # noqa: E402

SHIPPED = 3744629
TARGETS = [-100_000, -300_000, -600_000, -1_200_000]


class Net:
    """the int4 tensors of a weight set with their row scales"""

    def __init__(self, npc, es) -> None:
        self.npc, self.es = npc, es
        self.ix = np2lib.index(es)
        # Only tensors of stream A are modified and measured.  Stream B (the tensors behind the
        # last one a unit group touches: output head, q_final, RoPE, config; 20.7 KB) is carried
        # almost entirely by the unit orders (K = 20,349 B of its 20,685 B), so shrinking it
        # saves nothing and upstream's writer stops when it gets shorter than K.
        gs = npc.np_groups(es, True, True)
        self.last_a = max(max([g.key] + [t for v in (g.rows_at, g.elem_at, g.cols_at) for t, _ in v]) for g in gs)
        self.q = [i for i, e in enumerate(es) if e.name.endswith(".weight.q") and i <= self.last_a]
        self.scale_i = {i: self.ix[es[i].name[:-2] + ".scale"] for i in self.q}

    def scale(self, i) -> np.ndarray:
        return np2lib.bf16_to_f32(self.es[self.scale_i[i]].a).astype(np.float64)

    def w(self, i) -> np.ndarray:
        return self.es[i].m2().astype(np.float64) * self.scale(i)[:, None]

    def n_int4(self) -> int:
        return sum(self.es[i].a.size for i in self.q)

    def est_int4_bytes(self) -> float:
        est = np2lib.Int4Estimator()
        for i in self.q:
            est.add(self.es[i].m2())
        return est.bytes()


def distortion(base: Net, mod: Net) -> dict:
    se = sw = 0.0
    rels = []
    ns = []
    changed = zeros = 0
    for i in base.q:
        a, b = base.w(i), mod.w(i)
        e2, w2 = float(((b - a) ** 2).sum()), float((a ** 2).sum())
        se += e2
        sw += w2
        rels.append(e2 / max(w2, 1e-300))
        ns.append(a.size)
        changed += int((base.es[i].a != mod.es[i].a).sum())
        zeros += int((mod.es[i].a == 0).sum())
    rels, ns = np.array(rels), np.array(ns, dtype=np.float64)
    n = ns.sum()
    return dict(rel_w=float(np.sqrt((rels * ns).sum() / n)), rel_max=float(np.sqrt(rels.max())), changed=changed / n, zeros=zeros / n)


# ---------------------------------------------------------------- families
class Zero:
    name = "zero"

    def __init__(self, base: Net) -> None:
        mags = []
        for i in base.q:
            w = np.abs(base.w(i))
            rms = np.sqrt((w ** 2).mean()) or 1.0
            mags.append((w / rms).reshape(-1))
        self.mags = mags
        allm = np.concatenate(mags)
        self.sorted = np.sort(allm[allm > 0])
        self.n = allm.size

    def apply(self, base: Net, f: float) -> list:
        k = int(round(f * self.n))
        es = np2lib.clone(base.npc, base.es)
        if k <= 0:
            return es
        thr = self.sorted[min(k, self.sorted.size) - 1]
        for i, m in zip(base.q, self.mags):
            a = es[i].a.reshape(-1)
            a[(m <= thr)] = 0
        return es


def project(q2: np.ndarray, levels: list) -> np.ndarray:
    """nearest magnitude in `levels` (sorted, with 0); a tie between lo and hi alternates along
    the row in the ratio that keeps the sum of squares: share up = (v^2 - lo^2) / (hi^2 - lo^2)"""
    a = np.abs(q2).astype(np.int64)
    out = np.zeros_like(a)
    lv = np.array(levels)
    for v in range(1, 8):
        m = a == v
        if not m.any():
            continue
        d = np.abs(lv - v)
        best = np.flatnonzero(d == d.min())
        if len(best) == 1:
            out[m] = lv[best[0]]
            continue
        lo, hi = int(lv[best[0]]), int(lv[best[1]])
        num, den = v * v - lo * lo, hi * hi - lo * lo
        k = np.cumsum(m, axis=1) - 1
        up = ((k + 1) * num) // den > (k * num) // den
        out[m & up] = hi
        out[m & ~up] = lo
    return (np.sign(q2) * out).astype(q2.dtype)


class Snap:
    def __init__(self, base: Net, levels: list, name: str) -> None:
        self.name, self.levels = name, levels
        self.proj = {}
        rel, key = [], []
        for i in base.q:
            q2 = base.es[i].m2()
            p = project(q2, levels)
            self.proj[i] = p
            e = ((p.astype(np.int64) - q2) ** 2).sum(axis=1)
            w = (q2.astype(np.int64) ** 2).sum(axis=1)
            r = np.where(w > 0, e / np.maximum(w, 1), 0.0)
            rel.append(r)
            key += [(i, j) for j in range(q2.shape[0])]
        self.rel = np.concatenate(rel)
        self.order = np.argsort(self.rel, kind="stable")
        self.key = key
        self.nrows = len(key)

    def apply(self, base: Net, f: float) -> list:
        es = np2lib.clone(base.npc, base.es)
        k = int(round(f * self.nrows))
        sel = {}
        for o in self.order[:k]:
            i, j = self.key[o]
            sel.setdefault(i, []).append(j)
        for i, rows in sel.items():
            m = es[i].m2()
            m[rows] = self.proj[i][rows]
        return es


def best_levels(base: Net, n_mag: int) -> list:
    """the n_mag non-zero magnitudes with the least squared change of all int4 weights"""
    hist = np.zeros(8, dtype=np.int64)
    for i in base.q:
        hist += np.bincount(np.abs(base.es[i].a.reshape(-1)).astype(np.int64), minlength=8)
    from itertools import combinations
    best = None
    for c in combinations(range(1, 8), n_mag):
        lv = np.array((0,) + c)
        cost = sum(hist[v] * (np.abs(lv - v).min() ** 2) for v in range(8))
        if best is None or cost < best[0]:
            best = (cost, [0] + list(c))
    return best[1]


class Rows:
    name = "rows"

    def __init__(self, base: Net) -> None:
        self.layers = []
        for l in range(16):
            up = base.ix["blocks.%d.mlp.up.weight.q" % l]
            dn = base.ix["blocks.%d.mlp.down.weight.q" % l]
            imp = np.linalg.norm(base.w(up), axis=1) * np.linalg.norm(base.w(dn), axis=0)
            self.layers.append((up, dn, np.argsort(imp, kind="stable")))

    def apply(self, base: Net, f: float) -> list:
        es = np2lib.clone(base.npc, base.es)
        for up, dn, order in self.layers:
            n = order.size
            k = int(round(f * n))
            if k <= 0:
                continue
            drop = order[:k]
            mu, md = es[up].m2(), es[dn].m2()
            md[:, drop] = 0
            mu[drop] = 0
            cols = mu.shape[1]
            for r, j in enumerate(drop):          # marker rows: distinct, a single small entry
                v = 1 + r // cols
                mu[j, r % cols] = v if v <= 7 else -(v - 7)
            sc = es[base.scale_i[up]].a.reshape(-1)
            live = np.setdiff1d(np.arange(n), drop)
            sc[drop] = np.sort(sc[live])[live.size // 2]   # one common scale pattern for the removed units
        return es


class Bf16:
    name = "bf16"

    def __init__(self, base: Net) -> None:
        npc = base.npc
        wc = npc.wc
        gs = npc.np_groups(base.es, True, True)
        keys = {g.key for g in gs}
        self.scales = [i for i, e in enumerate(base.es) if e.name.endswith(".weight.scale") and i <= base.last_a]
        self.f32 = [i for i, e in enumerate(base.es)
                    if e.code == wc.DTYPE_FLOAT32 and i not in keys and i <= base.last_a and not e.name.startswith("rope.")
                    and "value_embedding_coefficients" not in e.name
                    and not (np.ascontiguousarray(e.a).view(np.uint32) & 0xFFFF).any()]

    def apply(self, base: Net, m: float) -> list:
        m = int(m)
        es = np2lib.clone(base.npc, base.es)
        drop = 7 - m
        if drop <= 0:
            return es
        half, mask = 1 << (drop - 1), 0xFFFF ^ ((1 << drop) - 1)
        for i in self.scales:
            u = es[i].a.astype(np.uint32)
            es[i].a[...] = ((u + half) & mask).astype(np.uint16)
        for i in self.f32:
            u = es[i].a.view(np.uint32)
            hi = u >> 16
            big = (hi & 0x7FFF) >= 256          # leaves zeros and denormal marker values alone
            u[big] = (((hi[big] + half) & mask) << 16).astype(np.uint32)
        return es


# ---------------------------------------------------------------- driver
def write_candidate(args) -> dict:
    try:
        return write_candidate_(args)
    except BaseException as ex:     # upstream's writer leaves with SystemExit; keep the pool alive
        return dict(id=args[3], family=args[4], parameter=args[5], error=repr(ex))


def write_candidate_(args) -> dict:
    up, npz, out, cid, fam, param, raw = args
    npc, wc = np2lib.load_upstream(up)
    base = Net(npc, np2lib.load_npz(npc, npz))
    if raw:
        es = np2lib.read_raw(npc, raw)
    elif fam == "identity":
        es = np2lib.clone(npc, base.es)
    elif fam in FAM:
        es = FAM[fam](base).apply(base, param)
    else:
        es = Snap(base, best_levels(base, 3 if fam == "snap7" else 2), fam).apply(base, param)
    t = time.time()
    blob, K, perm, dropped = np2lib.encode_np2_safe(npc, es)
    d = os.path.join(out, cid)
    os.makedirs(d, exist_ok=True)
    p = os.path.join(d, cid + ".np2.c5")
    open(p, "wb").write(blob)
    back = npc.read_container(p)
    assert len(back) == len(perm) and all(x.same(y) for x, y in zip(back, perm)), cid + ": read back differs"
    npc.write_raw(perm, os.path.join(d, cid + ".raw"))
    if raw:
        mod, _, _ = np2lib.align_units(npc, es, base.es)       # distortion needs matched units
        mod = Net(npc, mod)
    else:
        mod = Net(npc, es)
    r = dict(id=cid, family=fam, parameter=param, container_bytes=len(blob), delta_bytes=len(blob) - SHIPPED, path=p,
             raw=os.path.join(d, cid + ".raw"), sha256=np2lib.sha256(blob), K=K, groups_dropped=len(dropped),
             est_int4=Net(npc, es).est_int4_bytes(), secs=time.time() - t)
    r.update(distortion(base, mod))
    return r


FAM = {"zero": Zero, "rows": Rows, "bf16": Bf16}


def main() -> None:
    up, npz, out = sys.argv[1:4]
    procs = 8
    extra = []
    av = sys.argv[4:]
    while av:
        a = av.pop(0)
        if a == "--procs":
            procs = int(av.pop(0))
        elif a == "--extra":
            cid, raw = av.pop(0).split("=", 1)
            extra.append((cid, raw))
    os.makedirs(out, exist_ok=True)
    npc, wc = np2lib.load_upstream(up)
    base = Net(npc, np2lib.load_npz(npc, npz))
    e0 = base.est_int4_bytes()
    print("int4 weights %d; estimator on the shipped weights %.0f B" % (base.n_int4(), e0), flush=True)
    lv7, lv5 = best_levels(base, 3), best_levels(base, 2)
    print("best 7-value set %s, best 5-value set %s" % (lv7, lv5), flush=True)
    fams = [Zero(base), Snap(base, lv7, "snap7"), Snap(base, lv5, "snap5"), Rows(base)]
    grids = {"zero": [0.01, 0.02, 0.04, 0.07, 0.10, 0.15, 0.20, 0.25, 0.30, 0.40, 0.50],
             "snap7": [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0],
             "snap5": [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0],
             "rows": [0.01, 0.02, 0.04, 0.07, 0.10, 0.15, 0.20, 0.30, 0.40, 0.50, 0.60]}
    cands = [("c00-identity", "identity", 0.0, None)]
    with open(os.path.join(out, "curves.tsv"), "w") as cf:
        cf.write("family\tparameter\test_delta_bytes\trel_w\trel_max\tchanged\tzeros\n")

        def measure(F, p):
            es = F.apply(base, p)
            mod = Net(npc, es)
            return mod.est_int4_bytes() - e0, distortion(base, mod)

        for F in fams:
            pts = []
            for p in grids[F.name]:
                d, dist = measure(F, p)
                pts.append((p, d))
                cf.write("%s\t%g\t%.0f\t%.5f\t%.5f\t%.5f\t%.5f\n" % (F.name, p, d, dist["rel_w"], dist["rel_max"], dist["changed"], dist["zeros"]))
                cf.flush()
                print("curve %s %g: est %+.0f B, rel_w %.4f, changed %.4f, zeros %.4f" % (F.name, p, d, dist["rel_w"], dist["changed"], dist["zeros"]), flush=True)
            # candidates: the parameter whose estimated saving meets each target (bisection)
            lo_p, hi_p = 0.0, grids[F.name][-1]
            full = pts[-1][1]
            for ti, tgt in enumerate(TARGETS):
                if F.name == "snap5" and tgt != TARGETS[-1]:
                    continue                      # snap5 only supplies the largest saving
                if F.name == "snap7" and tgt in TARGETS[2:]:
                    continue                      # the full projection (about -0.6 MB) is the last snap7 point
                if full > tgt:
                    continue                      # not reachable inside the grid
                a, b = lo_p, hi_p
                for _ in range(11):
                    mid = (a + b) / 2
                    d, _ = measure(F, mid)
                    if d > tgt:
                        a = mid
                    else:
                        b = mid
                p = round(b, 5)
                cands.append(("%s-%s" % (F.name, "m%04dk" % (-tgt // 1000)), F.name, p, None))
            if F.name in ("snap7", "snap5"):
                cands.append((F.name + "-full", F.name, 1.0, None))
    for m in (5, 4, 3):
        cands.append(("bf16-m%d" % m, "bf16", float(m), None))
    for cid, raw in extra:
        cands.append((cid, "external", 0.0, raw))
    cands = [("c%02d-%s" % (n, c[0]) if n else c[0], c[1], c[2], c[3]) for n, c in enumerate(cands)]
    print("candidates: " + ", ".join("%s(%s=%g)" % (c[0], c[1], c[2]) for c in cands), flush=True)
    jobs = [(up, npz, out, c[0], c[1], c[2], c[3]) for c in cands]
    with Pool(procs) as pool:
        res = pool.map(write_candidate, jobs, chunksize=1)
    with open(os.path.join(out, "MANIFEST.tsv"), "w") as f:
        cols = ["id", "family", "parameter", "container_bytes", "delta_bytes", "path", "raw", "rel_w", "rel_max", "changed", "zeros", "K",
                "groups_dropped", "est_int4", "sha256"]
        f.write("\t".join(cols) + "\n")
        for r in res:
            if "error" in r:
                print("FAILED %s: %s" % (r["id"], r["error"]), flush=True)
                continue
            f.write("\t".join(("%.5f" % r[c] if isinstance(r[c], float) and c not in ("parameter", "est_int4") else
                               ("%g" % r[c] if c == "parameter" else ("%.0f" % r[c] if c == "est_int4" else str(r[c])))) for c in cols) + "\n")
            print("written %s: %d B (%+d), rel_w %.4f, est int4 %+.0f vs real %+d, groups dropped %d, %.0f s"
                  % (r["id"], r["container_bytes"], r["delta_bytes"], r["rel_w"], r["est_int4"] - e0, r["delta_bytes"], r["groups_dropped"], r["secs"]), flush=True)


if __name__ == "__main__":
    main()
