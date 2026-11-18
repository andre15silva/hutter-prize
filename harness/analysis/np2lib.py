"""Shared helpers for the slot-03 container studies.

Wraps the upstream NP2 reader/writer (`training/tf/3_train/export/np2/np2_container.py` of
cmix-neif-2.0, GPL-3.0, imported read-only from the upstream clone, never copied) and adds
* an instrumented writer that attributes the coded bytes to tensors exactly,
* a vectorised, exact computation of the coder's int4 "width bucket" contexts,
* a fast size estimate for modified weight sets (calibrated against the real writer),
* npz <-> tensor-list conversion (the form handed to the evaluator).

Run every script that imports this with `python -I` and pass the upstream directory explicitly.
"""
from __future__ import annotations

import hashlib
import math
import os
import struct
import sys

import numpy as np

NP2_REL = "training/tf/3_train/export/np2"


def load_upstream(upstream_root: str):
    """import np2_container (and its weights_compress_v3) from an upstream clone"""
    d = os.path.join(upstream_root, NP2_REL)
    if not os.path.isfile(os.path.join(d, "np2_container.py")):
        sys.exit("np2lib: no np2_container.py under " + d)
    if d not in sys.path:
        sys.path.insert(0, d)
    sys.dont_write_bytecode = True  # never write __pycache__ into the read-only upstream clone
    import np2_container as npc  # noqa: E402
    return npc, npc.wc


# ---------------------------------------------------------------- tensor sets
def save_npz(es, path: str) -> None:
    """decoded tensors in file order: arrays t000000.. plus names and dtype codes"""
    d = {"__names__": np.array([e.name for e in es]), "__codes__": np.array([e.code for e in es], dtype=np.int64)}
    for i, e in enumerate(es):
        d["t%06d" % i] = e.a
    np.savez(path, **d)


def load_npz(npc, path: str) -> list:
    z = np.load(path, allow_pickle=False)
    names = [str(x) for x in z["__names__"]]
    codes = [int(x) for x in z["__codes__"]]
    return [npc.Ent(n, c, z["t%06d" % i]) for i, (n, c) in enumerate(zip(names, codes))]


def clone(npc, es) -> list:
    return [npc.Ent(e.name, e.code, e.a) for e in es]


def index(es) -> dict:
    return {e.name: i for i, e in enumerate(es)}


# ---------------------------------------------------------------- writer
def enc_pos(enc) -> float:
    """bytes of information put into a BinEncoder so far (fractional)"""
    return len(enc.out) + enc.cache_size + (32.0 - math.log2(enc.range)) / 8.0


def encode_np2(npc, es, k: bool = True, fw: bool = True, ledger: bool = False):
    """NP2 container of the tensor list `es` (any order of the free units: the writer
    re-derives the order from the carried bytes).  Returns (blob, K, permuted tensors, rows)
    where rows is the per-tensor ledger when ledger=True (else None).

    Same steps as upstream encode_np(es, k, np_groups(es, fw, True), True); the instrumented
    path repeats its logic with position bookkeeping and is checked against it by the caller.
    """
    wc = npc.wc
    gs = npc.np_groups(es, fw, True)
    if not ledger:
        blob, K, perm = npc.encode_np(es, k, gs, True)
        return blob, K, perm, None
    es = clone(npc, es)
    inA = [False] * len(es)
    keyflag = [0] * len(es)
    for g in gs:
        for v in (g.rows_at, g.elem_at, g.cols_at):
            for t, _ in v:
                inA[t] = True
        inA[g.key] = True
        keyflag[g.key] = g.flag
    enc = npc.encodings(es, k)
    last = max(i for i in range(len(es)) if inA[i])
    ia = list(range(last + 1))
    ib = list(range(last + 1, len(es)))
    scratch, models, tmpl = npc.new_state()
    for i in ia:
        cn = npc.code_head(scratch, models, tmpl, es[i], enc[i] | keyflag[i])
        npc.code_values(scratch, models, es[i], enc[i], cn)
    npc.reset_for_b(models, True)
    rows = [None] * len(es)
    eb = wc.BinEncoder()
    p0b = enc_pos(eb)
    p = p0b
    for i in ib:
        cn = npc.code_head(eb, models, tmpl, es[i], enc[i])
        p1 = enc_pos(eb)
        npc.code_values(eb, models, es[i], enc[i], cn)
        p2 = enc_pos(eb)
        rows[i] = dict(stream="B", enc=enc[i], keyflag=0, head_bytes=p1 - p, value_bytes=p2 - p1)
        p = p2
    endb = p - p0b
    B = eb.finish()
    K = npc.capacity_bytes(gs)
    assert len(B) >= K + 2 and B[0] == 0
    X = int.from_bytes(B[1:1 + K], "little")
    digs = [[0] * g.n for g in gs]
    for gi in range(len(gs) - 1, -1, -1):
        n = gs[gi].n
        for j in range(n - 1, -1, -1):
            X, digs[gi][j] = divmod(X, n - j)
    assert X == 0
    for gi, g in enumerate(gs):
        kr = npc.key_rows(es, g.key, g.r0, g.n)
        idx = sorted(range(g.n), key=lambda x: kr[x])
        for j in range(1, g.n):
            if kr[idx[j - 1]] == kr[idx[j]]:
                raise ValueError("group %s: two equal key rows, the order is not readable" % g.name)
        perm = [idx.pop(d) for d in digs[gi]]
        npc.apply_perm(es, g, perm)
    ea, models, tmpl = npc.new_state()
    p0a = enc_pos(ea)
    p = p0a
    for i in ia:
        cn = npc.code_head(ea, models, tmpl, es[i], enc[i] | keyflag[i])
        p1 = enc_pos(ea)
        npc.code_values(ea, models, es[i], enc[i], cn)
        p2 = enc_pos(ea)
        rows[i] = dict(stream="A", enc=enc[i], keyflag=keyflag[i], head_bytes=p1 - p, value_bytes=p2 - p1)
        p = p2
    enda = p - p0a
    A = ea.finish()
    assert A[0] == 0
    blob = npc.MAGIC_NP2 + struct.pack("<4I", len(es), len(ia), len(A) - 1, K) + A[1:] + B[1 + K:]
    summary = dict(header=24, lenA=len(A) - 1, lenB_full=len(B) - 1, K=K,
                   termA=(len(A) - 1) - enda, termB=(len(B) - 1) - endb,
                   groups=[dict(name=g.name, n=g.n, flag=g.flag, bits=math.lgamma(g.n + 1) / math.log(2)) for g in gs])
    for i, e in enumerate(es):
        rows[i].update(name=e.name, code=e.code, shape=list(e.a.shape), n=int(e.a.size))
    return blob, K, es, dict(rows=rows, summary=summary)


def sha256(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


# ---------------------------------------------------------------- int4 contexts
W_NB, W_M0 = 24, 190054


def width_buckets(q2: np.ndarray):
    """exact vectorised form of wc._width_bucket for one int4 matrix.
    Returns (coded_row_mask, buckets[coded rows, cols])."""
    q = q2.astype(np.int64)
    coded = (q != 0).any(axis=1)
    a = np.abs(q[coded])
    n_rows, cols = a.shape
    if n_rows == 0:
        return coded, np.zeros((0, cols), dtype=np.int64)
    flat = a.reshape(-1)
    T = (np.cumsum(flat) - flat).reshape(a.shape)
    N = np.arange(flat.size, dtype=np.int64).reshape(a.shape)
    rs = np.cumsum(a, axis=1) - a
    cs = np.cumsum(a, axis=0) - a
    j = np.arange(cols, dtype=np.int64)[None, :]
    n = np.arange(n_rows, dtype=np.int64)[:, None]
    M = np.maximum((T * 65536 + 64 * W_M0) // (N + 64), 1)
    r = (rs * 65536 + 64 * M) // (j + 64)
    c = (cs * 65536 + 64 * M) // (n + 64)
    b = (8 * r * c) // (M * 65536) - 8
    return coded, np.clip(b, 0, W_NB - 1)


def h0_bits(counts: np.ndarray) -> float:
    """total bits of an order-0 static code with the empirical distribution"""
    c = counts[counts > 0].astype(np.float64)
    if c.size == 0:
        return 0.0
    return float(-(c * np.log2(c / c.sum())).sum())


def adaptive_bits(counts: np.ndarray, alpha: float = 0.5) -> float:
    """bits of a sequential add-alpha (KT for 0.5) code over an alphabet of len(counts):
    a realisable code length that includes the cost of learning the distribution"""
    from math import lgamma
    c = counts.astype(np.float64)
    m = c.size
    n = c.sum()
    if n == 0:
        return 0.0
    nat = lgamma(n + m * alpha) - lgamma(m * alpha) - sum(lgamma(x + alpha) - lgamma(alpha) for x in c)
    return nat / math.log(2)


def int4_counts(sym: np.ndarray, ctx: np.ndarray, nctx: int) -> np.ndarray:
    """histogram [nctx, 15] of symbols q+7 by context"""
    return np.bincount(ctx.reshape(-1) * 15 + sym.reshape(-1) + 7, minlength=nctx * 15).reshape(nctx, 15)


class Int4Estimator:
    """Size estimate of the int4 payload of a whole tensor list under the shipped coder's
    context structure: 24 width-bucket trees and the zero-row flag, shared by all int4
    tensors of a stream (static entropy per bucket; the real coder is adaptive with count
    halving at 4095, so this is a model of it, calibrated by the caller)."""

    def __init__(self) -> None:
        self.counts = np.zeros((W_NB, 15), dtype=np.int64)
        self.zrows = 0
        self.rows = 0

    def add(self, q2: np.ndarray) -> None:
        coded, b = width_buckets(q2)
        self.counts += int4_counts(q2[coded].astype(np.int64), b, W_NB)
        self.rows += q2.shape[0]
        self.zrows += int((~coded).sum())

    def bytes(self) -> float:
        bits = sum(h0_bits(self.counts[i]) for i in range(W_NB))
        bits += h0_bits(np.array([self.zrows, self.rows - self.zrows]))
        return bits / 8.0


# ---------------------------------------------------------------- raw tensor files
def read_raw(npc, path: str) -> list:
    """FX2TFW01 file (np2_container.py read <c> <out.raw> / tf1_np_codec dump) -> tensor list"""
    wc = npc.wc
    d = open(path, "rb").read()
    if d[:8] != b"FX2TFW01":
        raise ValueError("%s: not an FX2TFW01 file" % path)
    (n,) = struct.unpack_from("<I", d, 8)
    p = 12
    es = []
    for _ in range(n):
        (nl,) = struct.unpack_from("<I", d, p)
        p += 4
        name = d[p:p + nl].decode()
        p += nl
        code = d[p]
        p += 1
        (nd,) = struct.unpack_from("<I", d, p)
        p += 4
        shape = struct.unpack_from("<%dI" % nd, d, p)
        p += 4 * nd
        dt = np.dtype(wc._DTYPE_TO_NUMPY[code])
        cnt = int(np.prod(shape)) if nd else 1
        a = np.frombuffer(d, dtype=dt, count=cnt, offset=p).reshape(shape)
        p += cnt * dt.itemsize
        es.append(npc.Ent(name, code, a))
    if p != len(d):
        raise ValueError("%s: %d trailing bytes" % (path, len(d) - p))
    return es


def bf16_to_f32(u16: np.ndarray) -> np.ndarray:
    return (u16.astype(np.uint32) << 16).view(np.float32)


def f32_to_bf16(x: np.ndarray) -> np.ndarray:
    """round-to-nearest-even of f32 to the upper 16 bits (bfloat16 bit pattern)"""
    u = np.ascontiguousarray(x, dtype=np.float32).view(np.uint32).astype(np.uint64)
    r = (u + 0x7FFF + ((u >> 16) & 1)) >> 16
    return r.astype(np.uint16)


def align_units(npc, ref: list, other: list, rounds: int = 3) -> tuple:
    """Reorder the free units of `ref` (a copy) so that they line up with `other`, which holds
    the same network with (possibly modified) weights in another unit order.  Units are matched
    by the cosine similarity of their rows in the group's row tensors.  Returns (aligned copy
    of ref, number of groups whose order differed, smallest matched similarity)."""
    ref = clone(npc, ref)
    gs = npc.np_groups(ref, True, True)
    col_tensors = {t for g in gs for t, _ in g.cols_at}
    moved_groups = set()
    worst = 1.0
    for _ in range(rounds):
        changed = 0
        for gi, g in enumerate(gs):
            fa, fb = [], []
            for t, o in g.rows_at:
                if t in col_tensors:
                    continue
                ma = ref[t].m2()[o:o + g.n]
                mb = other[t].m2()[o:o + g.n]
                if ref[t].code == npc.wc.DTYPE_FLOAT32:
                    ma, mb = ma.astype(np.float64), mb.astype(np.float64)
                    s = np.abs(ma).max() or 1.0
                    ma, mb = ma / s, mb / s
                fa.append(ma.astype(np.float64))
                fb.append(mb.astype(np.float64))
            A = np.concatenate(fa, axis=1)
            B = np.concatenate(fb, axis=1)
            A = A / np.maximum(np.linalg.norm(A, axis=1, keepdims=True), 1e-30)
            B = B / np.maximum(np.linalg.norm(B, axis=1, keepdims=True), 1e-30)
            sim = B @ A.T                      # [other unit j, ref unit i]
            perm = sim.argmax(axis=1)
            if len(set(perm.tolist())) != g.n:
                # units without signal (all-zero rows): keep a bijection, greedy on the rest
                free = [i for i in range(g.n) if i not in set(perm.tolist())]
                seen = set()
                for j in range(g.n):
                    if perm[j] in seen:
                        perm[j] = free.pop()
                    seen.add(int(perm[j]))
            worst = min(worst, float(sim[np.arange(g.n), perm].min()))
            if not np.array_equal(perm, np.arange(g.n)):
                npc.apply_perm(ref, g, perm.tolist())
                changed += 1
                moved_groups.add(gi)
        if not changed:
            break
    return ref, len(moved_groups), worst


# ---------------------------------------------------------------- writing modified weight sets
def usable_groups(npc, es, fw: bool = True) -> tuple:
    """np_groups(es, fw, True) without the groups whose key rows are not pairwise distinct
    (the order of such a group cannot be read back, upstream's writer stops on it).  The
    groups of one key tensor go together, because the reader takes them from one flag.
    Returns (groups, names of the dropped groups)."""
    gs = npc.np_groups(es, fw, True)
    bad = set()
    for g in gs:
        kr = npc.key_rows(es, g.key, g.r0, g.n)
        if len(set(kr)) < g.n:
            bad.add(g.key)
    return [g for g in gs if g.key not in bad], [g.name for g in gs if g.key in bad]


def encode_np2_safe(npc, es, k: bool = True, fw: bool = True) -> tuple:
    """as encode_np2, for modified weights: (blob, K, permuted tensors, dropped group names)"""
    gs, dropped = usable_groups(npc, es, fw)
    blob, K, perm = npc.encode_np(es, k, gs, True)
    return blob, K, perm, dropped
