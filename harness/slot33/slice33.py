#!/usr/bin/env python3
"""slice33.py: a ladder rung package = every k-th document of a training package, with its real rows and PPMd priors.

    slice33.py make  <src root> <dst root> --stride K [--phase J]
    slice33.py check <src root> <dst root> --stride K [--phase J] [--docs 64]

<root> is a package root as written by harness/slurm/build_package.sbatch ($HP_WORK/pkg/<TAG>: pkg/ + priors/).

Why documents and not a contiguous slice of the stream: the stream is in "readalike" order (similar articles are
neighbours, and the first 15.3 M tokens are a preamble of 131 k-token pieces), so a contiguous 1/10 of it is
topically skewed. The transformer never attends across a document boundary (cu_seqlens), and its PPMd prior is
precomputed on the full stream, so a document sample loses nothing the model could see and thins every cluster of
similar articles uniformly - the analogue of "less data from the same distribution". Strides nest: the k = 20
rung (phase 0) is every 2nd document of the k = 10 rung.

What is kept exactly: every dump row of each chosen document (tokens, predecessors, match channel, flags), its
coded tokens, and the PPMd prior row of every target. Positions are re-based per document:
new = old - b[d] + nb[d], with one pad token at new position 0 so that the prior row of a document's first target
(index target - 1) exists. Prior row new i = old prior row of the same document (row i predicts token i + 1).
A document whose rows refer to stream positions outside its own token range [b[d], b[d+1]) is dropped (counted).
Not exact: the prior of a row that has no target and no prior0 flag is the next stream row's PPMd row, which can
lie in the next document (8 rows of the full stream are of this kind and all are masked).
"""
import argparse
import hashlib
import json
import os
import shutil
import sys

import numpy as np

V = 208


def load(root):
    P = os.path.join(root, "pkg")
    b = np.fromfile(os.path.join(P, "article-boundaries.int32"), dtype=np.int32).astype(np.int64)
    r = np.fromfile(os.path.join(P, "doc-rows.int64"), dtype=np.int64)
    dz = np.fromfile(os.path.join(P, "doc-last-ziel.int32"), dtype=np.int32).astype(np.int64)
    tl = np.fromfile(os.path.join(P, "title-lengths.int32"), dtype=np.int32)
    raw = np.memmap(os.path.join(P, "zeilen.dump"), dtype=np.dtype([
        ("src", "<i4"), ("tok", "u1"), ("p1", "u1"), ("p2", "u1"),
        ("mb", "u1"), ("mc", "u1"), ("fl", "u1"), ("res", "<u2")]), mode="r")
    nk = 1 if int(raw["src"][0]) == -2 else 0
    tok = np.memmap(os.path.join(P, "ppmd-bytes.uint8"), dtype=np.uint8, mode="r")
    zm = np.memmap(os.path.join(P, "zonenmaske.u8"), dtype=np.uint8, mode="r")
    n = len(tok)
    probs = np.memmap(os.path.join(root, "priors", "ppmd-probs.float16"), dtype=np.float16, mode="r").reshape(n, V)
    p0 = np.fromfile(os.path.join(P, "z3-prior0.float16"), dtype=np.float16)
    assert b[-1] == n and r[-1] == len(raw) - nk and len(dz) == len(b) - 1 == len(r) - 1
    return dict(P=P, b=b, r=r, dz=dz, tl=tl, raw=raw, nk=nk, tok=tok, zm=zm, probs=probs, p0=p0, n=n)


def choose(S, stride, phase):
    nd = len(S["b"]) - 1
    cand = np.arange(phase, nd, stride)
    keep, dropped = [], []
    data = S["raw"][S["nk"]:]
    for d in cand:
        r0, r1 = int(S["r"][d]), int(S["r"][d + 1])
        src = np.asarray(data["src"][r0:r1]).astype(np.int64)
        s = src[src >= 0]
        lo, hi = int(S["b"][d]), int(S["b"][d + 1])
        z = int(S["dz"][d])
        ok = (len(s) == 0 or (s.min() >= lo and s.max() < hi)) and (z < 0 or lo <= z < hi)
        (keep if ok else dropped).append(int(d))
    return np.array(keep, dtype=np.int64), dropped


def cmd_make(a):
    S = load(a.src)
    keep, dropped = choose(S, a.stride, a.phase)
    b, r = S["b"], S["r"]
    lens = b[keep + 1] - b[keep]
    rlen = r[keep + 1] - r[keep]
    nb = np.concatenate([[1], 1 + np.cumsum(lens)])          # new token start of each kept doc; pad at 0
    N = int(nb[-1])
    nr = np.concatenate([[0], np.cumsum(rlen)])
    out_p = os.path.join(a.dst, "pkg")
    out_q = os.path.join(a.dst, "priors")
    os.makedirs(out_p, exist_ok=True)
    os.makedirs(out_q, exist_ok=True)
    data = S["raw"][S["nk"]:]
    # --- dump rows
    with open(os.path.join(out_p, "zeilen.dump"), "wb") as f:
        if S["nk"]:
            f.write(np.asarray(S["raw"][:1]).tobytes())
        for i, d in enumerate(keep):
            rows = np.array(data[int(r[d]):int(r[d + 1])])
            m = rows["src"] >= 0
            rows["src"][m] = (rows["src"][m].astype(np.int64) - b[d] + nb[i]).astype(np.int32)
            f.write(rows.tobytes())
    # --- tokens, zone mask, priors
    tok_new = np.zeros(N, dtype=np.uint8)
    zm_new = np.zeros(N, dtype=np.uint8)
    for i, d in enumerate(keep):
        tok_new[nb[i]:nb[i + 1]] = S["tok"][b[d]:b[d + 1]]
        zm_new[nb[i]:nb[i + 1]] = S["zm"][b[d]:b[d + 1]]
    tok_new.tofile(os.path.join(out_p, "ppmd-bytes.uint8"))
    zm_new.tofile(os.path.join(out_p, "zonenmaske.u8"))
    probs_path = os.path.join(out_q, "ppmd-probs.float16")
    with open(probs_path, "wb") as f:
        for i, d in enumerate(keep):
            lo = int(b[d]) - 1
            hi = int(b[d + 1]) - 1
            if lo < 0:                                  # full-stream position 0: the loader uses prior0 there
                f.write(S["p0"].astype(np.float16).tobytes())
                lo = 0
            f.write(np.asarray(S["probs"][lo:hi]).tobytes())
        f.write(S["p0"].astype(np.float16).tobytes())   # row N-1 (predicts nothing that exists)
    assert os.path.getsize(probs_path) == N * V * 2, (os.path.getsize(probs_path), N * V * 2)
    # --- per-document tables
    bnew = np.concatenate([[0], nb[1:]]).astype(np.int32)      # doc 0 also holds the pad token
    bnew.tofile(os.path.join(out_p, "article-boundaries.int32"))
    nr.astype(np.int64).tofile(os.path.join(out_p, "doc-rows.int64"))
    dz = S["dz"][keep]
    dzn = np.where(dz >= 0, dz - b[keep] + nb[:-1], -1).astype(np.int32)
    dzn.tofile(os.path.join(out_p, "doc-last-ziel.int32"))
    S["tl"][keep].astype(np.int32).tofile(os.path.join(out_p, "title-lengths.int32"))
    for f in ("z3-prior0.float16", "vocab-bitmap.u8"):
        shutil.copy(os.path.join(S["P"], f), os.path.join(out_p, f))
    shutil.copy(os.path.join(S["P"], "z3-prior0.float16"), os.path.join(out_q, "z3-prior0.float16"))
    shutil.copy(os.path.join(out_p, "ppmd-bytes.uint8"), os.path.join(out_q, "ppmd-bytes.uint8"))
    # page table: pages whose start lies in a kept document, re-based
    with open(os.path.join(S["P"], "seiten.tsv")) as fi, open(os.path.join(out_p, "seiten.tsv"), "w") as fo:
        head = fi.readline()
        fo.write(head)
        cols = head.rstrip("\n").split("\t")
        ks, kt = cols.index("seiten_start"), cols.index("titel_start")
        kept_pos = {int(d): i for i, d in enumerate(keep)}
        for line in fi:
            v = line.rstrip("\n").split("\t")
            ss = int(v[ks])
            d = int(np.searchsorted(b, ss, side="right") - 1)
            if d in kept_pos:
                i = kept_pos[d]
                sh = int(nb[i] - b[d])
                v[ks] = str(ss + sh)
                v[kt] = str(int(v[kt]) + sh)
                fo.write("\t".join(v) + "\n")
    meta = json.load(open(os.path.join(S["P"], "dump-meta.json")))
    meta.update(n_dokumente=int(len(keep)), dokumente_vor_schnitt=int(len(keep)), n_tokens=N, n_zeilen=int(nr[-1]),
                slot33={"source": os.path.abspath(a.src), "stride": a.stride, "phase": a.phase})
    meta.pop("zeilen_sha256", None)
    json.dump(meta, open(os.path.join(out_p, "dump-meta.json"), "w"), indent=1)
    # scored count of the slice (same rule as the loader)
    sys.path.insert(0, os.environ.get("TFT_TREE", ""))
    from zctx import dumpv2
    d2, _, _ = dumpv2.lade(os.path.join(out_p, "zeilen.dump"))
    f2 = dumpv2.felder(d2)
    _, _, bew, _ = dumpv2.zielspalten(f2, nr, V, doc_ziel=dzn.astype(np.int64))
    kz = {"bewertet": int(bew.sum()), "dokumente": int(len(keep)), "zeilen": int(nr[-1]), "tokens": N,
          "slot33": {"source": os.path.abspath(a.src), "stride": a.stride, "phase": a.phase,
                     "docs_candidates": int(len(keep) + len(dropped)), "docs_dropped": dropped[:50],
                     "n_dropped": len(dropped), "source_docs": int(len(b) - 1)}}
    json.dump(kz, open(os.path.join(out_p, "kennzahlen.json"), "w"), indent=1)
    json.dump({"slot33_slice": kz["slot33"], "kept_docs_sha256":
               hashlib.sha256(keep.tobytes()).hexdigest()}, open(os.path.join(out_p, "MANIFEST.json"), "w"), indent=1)
    np.save(os.path.join(a.dst, "kept_docs.npy"), keep)
    with open(os.path.join(a.dst, "DONE"), "w") as f:
        f.write(json.dumps(kz) + "\n")
    print(json.dumps(kz))


def cmd_check(a):
    """the loader's micro-batch of single documents: source package vs slice, field by field"""
    import torch
    sys.path.insert(0, os.environ["TFT_TREE"])
    os.environ.setdefault("PK_LAST_X0ROW", "1")
    from zctx.zpdump import PaketDumpDataLoader

    def loader(root, stage):
        os.makedirs(stage, exist_ok=True)
        for f in os.listdir(os.path.join(root, "pkg")):
            if f != "pkg.tar":
                dst = os.path.join(stage, f)
                if not os.path.exists(dst):
                    os.symlink(os.path.join(root, "pkg", f), dst)
        dst = os.path.join(stage, "ppmd-probs.float16")
        if not os.path.exists(dst):
            os.symlink(os.path.join(root, "priors", "ppmd-probs.float16"), dst)
        return PaketDumpDataLoader(
            dump_dir=stage, tokens_filename=os.path.join(stage, "ppmd-bytes.uint8"),
            priors_filename=dst, article_boundaries_filename=os.path.join(stage, "article-boundaries.int32"),
            mmap=True, epochs=1, micro_batch_tokens=131072, gradient_accumulation_steps=1,
            max_article_tokens=131072, max_merge_tokens=None, device=torch.device("cpu"), rank=0, world_size=1)

    keep = np.load(os.path.join(a.dst, "kept_docs.npy"))
    tmp = a.tmp
    A = loader(a.src, os.path.join(tmp, "src"))
    B = loader(a.dst, os.path.join(tmp, "dst"))
    rng = np.random.default_rng(0)
    idx = sorted(set([0, len(keep) - 1] + rng.choice(len(keep), size=min(a.docs, len(keep)), replace=False).tolist()))
    bad = 0
    tot_scored = 0
    for i in idx:
        ma = A._make_micro_batch([int(keep[i])])
        mb = B._make_micro_batch([int(i)])
        for k in ("input_tokens", "output_tokens", "loss_mask", "priors", "cumulative_sequence_lengths"):
            x, y = getattr(ma, k), getattr(mb, k)
            if x.shape != y.shape or not torch.equal(x, y):
                bad += 1
                diff = (x != y).sum().item() if x.shape == y.shape else "shape"
                print("MISMATCH doc %d (src %d) field %s: %s" % (i, keep[i], k, diff))
        tot_scored += int(mb.loss_mask.sum())
    print(json.dumps({"checked_docs": len(idx), "mismatches": bad, "scored_in_checked": tot_scored}))
    sys.exit(1 if bad else 0)


def main():
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    for name in ("make", "check"):
        p = sp.add_parser(name)
        p.add_argument("src")
        p.add_argument("dst")
        p.add_argument("--stride", type=int, required=True)
        p.add_argument("--phase", type=int, default=0)
        if name == "check":
            p.add_argument("--docs", type=int, default=64)
            p.add_argument("--tmp", default=os.environ.get("TMPDIR", "/tmp") + "/s33check")
    a = ap.parse_args()
    {"make": cmd_make, "check": cmd_check}[a.cmd](a)


if __name__ == "__main__":
    main()
