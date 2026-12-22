#!/usr/bin/env python3
"""bytes98.py (slot 98): exact NP2 container bytes of b80w_fin with the 24 KDA gates replaced by a variant of
stats98.py (variants.npz), written by the shipped NP2 writer (np2w.py of the b80w_fin export, options k fw np2 dead).

Gauge-fixed entries are not stored: upiv stores up.weight.q as 64x128 (pivot columns removed), dpiv stores
down.weight.q / .scale as 128 rows (pivot rows removed), orth/orthw store up.weight.q as 64x128 plus the 2,080 entries
of the triangular block as a 1x2080 tensor '<gate>.up.tri.q' right after it.  The NP2 unit-order groups stay as
shipped; for dpiv the 128-row down tensors leave the key_dims / value_dims groups (their capacity is unchanged).
Not in the container and added by the caller: the ordered pivot list costs log2(192!/128!) bits per gate, of which
log2(64!) come back through the gate's own bits-back group, net log2 C(192,64) = 172.3 bits = 21.5 B per gate.

usage: bytes98.py <variants.npz> <v5.c5> <out.jsonl> <variant> [<variant> ...]   ('base' = the container as shipped)
"""
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, "/proj/assert-berzelius/users/x_andaf/hutter-prize-work/runs/80-bundle/b80w_fin/export/scripts")
import np2w  # noqa: E402

wc = np2w.wc
Zp, v5, outp = sys.argv[1], sys.argv[2], sys.argv[3]
variants = sys.argv[4:]
Z = np.load(Zp)
GN = sorted({k.split("|")[1] for k in Z.files if k.startswith("today|")})
assert len(GN) == 24


def np_groups_98(es, with_fw, kda):
    """np2w.np_groups with the 192-row condition on the KDA dim groups' down rows / scales"""
    kimi = es[np2w.find_t(es, "config.kimi")].a.reshape(-1).astype(np.int64).tolist()
    NL = len(kimi)
    gs = []
    vi = 0
    fd = np2w.find_t
    for l in range(NL):
        b = "blocks.%d." % l
        a = b + "attention."
        if kimi[l]:
            for g in ("forget_gate_projection", "output_gate_projection"):
                p = a + g
                key = fd(es, p + ".up.weight.q")
                n = es[key].rows()
                gs.append(np2w.group_at(p, key, 0, n, [key], [fd(es, p + ".up.weight.scale")],
                                        [fd(es, p + ".down.weight.q")], n))
            if kda:
                for h in range(3):
                    rows = [fd(es, a + t) for t in (
                        "query_convolution.weight", "key_convolution.weight",
                        "query_projection.weight.q", "key_projection.weight.q",
                        "forget_gate_projection.down.weight.q")]
                    elem = [fd(es, a + t) for t in (
                        "query_projection.weight.scale", "key_projection.weight.scale",
                        "forget_gate_projection.down.weight.scale", "dt_bias")]
                    rows = [t for t in rows if es[t].rows() == 192]
                    elem = [t for t in elem if es[t].a.size == 192]
                    key = fd(es, a + "query_convolution.weight")
                    gs.append(np2w.group_at(a + "key_dims.h%d" % h, key, 64 * h, 64, rows, elem, [],
                                            es[key].rows()))
                g = np2w.Group(a + "value_dims", fd(es, a + "value_projection.weight.q"), np2w.FLAG_FIRST, 0, 64)
                for h in range(3):
                    for t in ("value_convolution.weight", "value_projection.weight.q",
                              "output_gate_projection.down.weight.q"):
                        ti = fd(es, a + t)
                        if es[ti].rows() == 192:
                            g.rows_at.append((ti, 64 * h))
                    for t in ("value_projection.weight.scale", "output_gate_projection.down.weight.scale"):
                        ti = fd(es, a + t)
                        if es[ti].a.size == 192:
                            g.elem_at.append((ti, 64 * h))
                    g.cols_at.append((fd(es, a + "output_projection.weight.q"), 64 * h))
                g.elem_at.append((fd(es, a + "output_fused_norm_gate.weight"), 0))
                gs.append(g)
        elif es[fd(es, a + "value_projection.weight.q")].rows() == 64:
            key = fd(es, a + "value_projection.weight.q")
            g = np2w.group_at(a + "v_dims.mqa", key, 0, 64, [key],
                              [fd(es, a + "value_projection.weight.scale")], [], 64)
            op = fd(es, a + "output_projection.weight.q")
            g.cols_at = [(op, 0), (op, 64), (op, 128)]
            ve = fd(es, "value_embeddings.%d.inner.weight.q" % vi, need=False)
            if ve >= 0:
                g.cols_at.append((ve, 0))
            gs.append(g)
            vi += 1
        else:
            for h in range(3):
                key = fd(es, a + "value_projection.weight.q")
                gs.append(np2w.group_at(a + "v_dims.h%d" % h, key, 64 * h, 64, [key],
                                        [fd(es, a + "value_projection.weight.scale")],
                                        [fd(es, a + "output_projection.weight.q")], es[key].rows()))
        if l < NL - 4 or with_fw:
            key = fd(es, b + "mlp.up.weight.q")
            n = es[key].rows()
            gs.append(np2w.group_at(b + "mlp", key, 0, n, [key], [fd(es, b + "mlp.up.weight.scale")],
                                    [fd(es, b + "mlp.down.weight.q")], n))
    gs.sort(key=lambda g: (g.key, g.r0))
    return gs


def load():
    es = np2w.ents_of(wc.read_tensor_file_v3(v5))
    return es


def check_today(es):
    bad = 0
    for n in GN:
        for side, k in (("up", "qU"), ("down", "qD")):
            t = es[np2w.find_t(es, n + ".%s.weight.q" % side)].a
            if t.shape != Z["today|%s|%s" % (n, k)].shape or not np.array_equal(t, Z["today|%s|%s" % (n, k)]):
                bad += 1
    return bad


def substitute(es, v):
    gk = None
    info = {}
    for n in GN:
        g = lambda k: Z["%s|%s|%s" % (v, n, k)]  # noqa: E731
        qU, qD, sbU, sbD, mU, mD = g("qU"), g("qD"), g("sbU"), g("sbD"), g("mU"), g("mD")
        iu = np2w.find_t(es, n + ".up.weight.q")
        ius = np2w.find_t(es, n + ".up.weight.scale")
        idn = np2w.find_t(es, n + ".down.weight.q")
        ids = np2w.find_t(es, n + ".down.weight.scale")
        assert es[ius].code == wc.DTYPE_BF16_BITS and es[ius].a.size == 64, (es[ius].code, es[ius].a.shape)
        # rows zero in the variant and in the shipped container keep the shipped scale bits (collapsed rows)
        sbU, sbD = sbU.copy(), sbD.copy()
        for qv, sv, iq, isc in ((qU, sbU, iu, ius), (qD, sbD, idn, ids)):
            z = ~qv.any(1) & ~es[iq].m2().any(1)
            sv[z] = es[isc].a.reshape(-1)[z]
        # rows fully stored / columns fully stored decide the stored shape
        colsU = mU.all(0)            # columns of U stored in every row
        rowsD = mD.all(1)            # rows of D stored
        tri = None
        if not colsU.all():
            P = np.where(~colsU)[0]
            sub = mU[:, P]
            if sub.any():            # orth: a triangular block inside the pivot columns
                Pv = g("P")
                blk = qU[:, Pv]
                tri = blk[np.triu(np.ones((64, 64), bool))].astype(np.int8).reshape(1, -1)
                colsU = np.ones(qU.shape[1], bool)
                colsU[Pv] = False    # the whole pivot block lives in the triangle tensor
            qUs = qU[:, colsU]
        else:
            qUs = qU
        qDs = qD[rowsD] if not rowsD.all() else qD
        sDs = sbD[rowsD] if not rowsD.all() else sbD
        es[iu].a = np.ascontiguousarray(qUs.astype(np.int8))
        es[ius].a = np.ascontiguousarray(sbU.astype(np.uint16).reshape(es[ius].a.shape))
        es[idn].a = np.ascontiguousarray(qDs.astype(np.int8))
        es[ids].a = np.ascontiguousarray(sDs.astype(np.uint16).reshape(-1))
        if tri is not None:
            es.insert(iu + 1, np2w.Ent(n + ".up.tri.q", wc.DTYPE_INT8, tri))
        info[n] = [list(qUs.shape), list(qDs.shape), None if tri is None else tri.size]
        gk = info[n]
    return info


with open(outp, "a") as fo:
    for v in variants:
        t0 = time.time()
        es = load()
        bad = check_today(es)
        nd, qm = np2w.zero_dead_key_dims(es, True)
        info = {} if v == "base" else substitute(es, v)
        gs = np_groups_98(es, True, True)
        blob, K, _ = np2w.encode_np(es, True, gs, True)
        r = dict(variant=v, bytes=len(blob), K=K, dead=nd, qmark=qm, today_mismatch=bad,
                 shapes=info.get(GN[0]), ntensors=len(es), sec=round(time.time() - t0, 1))
        fo.write(json.dumps(r) + "\n")
        fo.flush()
        print(json.dumps(r), flush=True)
