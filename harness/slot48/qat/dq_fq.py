"""dq_fq.py (slot 48): rate-aware fake quantisation of the per-row int4 weight quantizers for QAT (rx7r), two modes:

  dq8   dependent quantisation: Q0 = {0,+-2,+-4,+-6} (index k -> 2k), Q1 = {0,+-1,+-3,+-5,+-7} (k -> 2k - sgn k);
        the 8-state machine of dq48 (next = ((p ^ h(s)) << 2) | (s >> 1)); per row a Viterbi minimises
        sum (x - L)^2 + lam * bits(k | state), x = w / s in code units, starting in state 0.
  ecsq  the scalar control with the SAME mechanism: each weight takes argmin (x - L)^2 + lam * bits(L), L in [-7, 7].

bits come from adaptive tables (per state for dq8, one for ecsq), pooled over all tensors, refreshed from the chosen
symbols at every recompute (EMA 0.9).  Levels are recomputed for ALL tensors at once (batched over tensors of the same
d_in) whenever any weight or scale changed (tensor._version), i.e. once per optimiser step; the module forwards then
return s * L with the LSQ straight-through backward of rx3.PerRowQuantize / slot 23's lattice_fq.
Rows with qrow != 7 fall back to the scalar rule.  The levels are integers in [-7, 7]: kernels and NP2 range unchanged.

install(raw, mode, lam, verbose)  ->  registry (also reachable as dq_fq.REG)
levels_for(xs, mode, lam, tables) ->  (levels, symbols, states) for a list of code-unit matrices (CPU/GPU; bake)
"""
from __future__ import annotations

import json
import math
import os
import types

import torch

TR8 = [[0, 4], [4, 0], [5, 1], [1, 5], [2, 6], [6, 2], [7, 3], [3, 7]]   # dq8_design.json
QID8 = [0, 0, 1, 1, 1, 1, 0, 0]
K0 = list(range(-3, 4))
K1 = list(range(-4, 5))
REG = None


def _lev(q, k):
    return 2 * k if q == 0 else 2 * k - (1 if k > 0 else (-1 if k < 0 else 0))


class Tables:
    """rate tables: dq8 -> bits[8, 9] over the state's index set (padded); ecsq -> bits[1, 15]"""

    def __init__(self, mode, device):
        self.mode = mode
        if mode == "dq8":
            c = torch.zeros(8, 9, dtype=torch.float64)
            for s in range(8):
                ks = K0 if QID8[s] == 0 else K1
                for j, k in enumerate(ks):
                    c[s, j] = 2.0 ** (-abs(k))
            self.p = (c / c.sum(1, keepdim=True)).to(device)
        else:
            c = torch.tensor([2.0 ** (-abs(v) / 2) for v in range(-7, 8)], dtype=torch.float64)
            self.p = (c / c.sum()).view(1, 15).to(device)

    def bits(self):
        return -torch.log2(self.p.clamp_min(1e-12)).float()

    def update(self, counts, ema=0.9):
        c = counts.double() + 0.5
        if self.mode == "dq8":
            for s in range(8):
                n = 7 if QID8[s] == 0 else 9
                c[s, n:] = 0
        newp = c / c.sum(1, keepdim=True)
        self.p = ema * self.p + (1 - ema) * newp.to(self.p.device)

    def state_dict(self):
        return {"mode": self.mode, "p": self.p.cpu()}


def _tensors(device):
    """per state s: candidate levels lev[s, j] (padded with a large value), index k[s, j], parity par[s, j], valid"""
    lev = torch.full((8, 9), 99.0)
    kk = torch.zeros(8, 9, dtype=torch.long)
    ok = torch.zeros(8, 9, dtype=torch.bool)
    for s in range(8):
        ks = K0 if QID8[s] == 0 else K1
        for j, k in enumerate(ks):
            lev[s, j] = _lev(QID8[s], k)
            kk[s, j] = k
            ok[s, j] = True
    par = kk.abs() % 2
    return lev.to(device), kk.to(device), par.to(device), ok.to(device)


@torch.no_grad()
def viterbi_dq8(X, bits, lam):
    """X: (R, C) float, code units. returns levels (R, C) float, k (R, C) long, states (R, C) long"""
    dev = X.device
    R, C = X.shape
    lev, kk, par, ok = _tensors(dev)
    TR = torch.tensor(TR8, device=dev)
    # predecessors of each next state: two (s, p) pairs
    preds = [[] for _ in range(8)]
    for s in range(8):
        for p in range(2):
            preds[int(TR8[s][p])].append((s, p))
    ps = torch.tensor([[a[0] for a in preds[n]] for n in range(8)], device=dev)   # (8, 2)
    pp = torch.tensor([[a[1] for a in preds[n]] for n in range(8)], device=dev)
    rate = lam * bits                                   # (8, 9)
    inf = torch.tensor(float("inf"), device=dev)
    J = torch.full((R, 8), float("inf"), device=dev)
    J[:, 0] = 0.0
    bp_choice = torch.zeros(C, R, 8, dtype=torch.int8, device=dev)
    bp_k = torch.zeros(C, R, 8, dtype=torch.int8, device=dev)
    for c in range(C):
        x = X[:, c].view(R, 1, 1)
        cost = (x - lev.view(1, 8, 9)) ** 2 + rate.view(1, 8, 9)      # (R, 8, 9)
        cost = torch.where(ok.view(1, 8, 9), cost, inf)
        # best per (state, parity)
        c0 = torch.where((par == 0).view(1, 8, 9), cost, inf)
        c1 = torch.where((par == 1).view(1, 8, 9), cost, inf)
        b0, j0 = c0.min(-1)
        b1, j1 = c1.min(-1)
        best = torch.stack([b0, b1], -1)                               # (R, 8, 2)
        jbest = torch.stack([j0, j1], -1)
        cand = J[:, ps] + best[:, ps, pp]                              # (R, 8, 2): next state n, predecessor a
        a = cand.argmin(-1)                                            # (R, 8)
        J = cand.gather(-1, a.unsqueeze(-1)).squeeze(-1)
        s_prev = ps[torch.arange(8, device=dev).view(1, 8), a]         # (R, 8)
        p_prev = pp[torch.arange(8, device=dev).view(1, 8), a]
        jsel = jbest[torch.arange(R, device=dev).view(R, 1), s_prev, p_prev]
        bp_choice[c] = a.to(torch.int8)
        bp_k[c] = kk[s_prev, jsel].to(torch.int8)
    s = J.argmin(1)
    K = torch.zeros(R, C, dtype=torch.long, device=dev)
    ar = torch.arange(R, device=dev)
    for c in range(C - 1, -1, -1):
        K[:, c] = bp_k[c, ar, s].long()
        a = bp_choice[c, ar, s].long()
        s = ps[s, a]
    # forward pass for states and levels
    ST = torch.zeros(R, C, dtype=torch.long, device=dev)
    st = torch.zeros(R, dtype=torch.long, device=dev)
    q = torch.tensor(QID8, device=dev)
    for c in range(C):
        ST[:, c] = st
        st = TR[st, K[:, c].abs() % 2]
    Q = q[ST]
    L = torch.where(Q == 0, 2 * K, 2 * K - torch.sign(K)).float()
    return L, K, ST


@torch.no_grad()
def scalar_rdo(X, bits, lam, qmax):
    levels = torch.arange(-7, 8, device=X.device, dtype=X.dtype)
    cost = (X.unsqueeze(-1) - levels) ** 2 + lam * bits.view(-1)
    cost = torch.where(levels.abs().view(1, 1, 15) <= qmax.view(-1, 1, 1), cost, torch.tensor(float("inf"), device=X.device))
    j = cost.argmin(-1)
    return levels[j]


class Registry:
    def __init__(self, mode, lam, mods, device):
        self.mode, self.lam = mode, lam
        self.mods = mods           # list of (name, quantizer module, weight parameter)
        self.tables = Tables(mode, device)
        self.versions = None
        self.L = {}
        self.n_recompute = 0
        self.last_stats = {}

    def _stale(self):
        v = tuple((w._version, m.scale._version) for _, m, w in self.mods)
        return v != self.versions, v

    @torch.no_grad()
    def recompute(self, force=False):
        stale, v = self._stale()
        if not stale and not force:
            return
        bits = self.tables.bits().to(self.mods[0][2].device)
        groups = {}
        for i, (n, m, w) in enumerate(self.mods):
            groups.setdefault(w.shape[1], []).append(i)
        counts = torch.zeros(8 if self.mode == "dq8" else 1, 9 if self.mode == "dq8" else 15, device=bits.device)
        odd = tot = 0
        for C, idx in groups.items():
            xs, qs = [], []
            for i in idx:
                n, m, w = self.mods[i]
                s = m.scale.view(-1).to(torch.bfloat16).float().clamp_min(1e-30).view(-1, 1)
                xs.append(w.detach().float() / s)
                qs.append(m.qrow.float().view(-1))
            X = torch.cat(xs, 0)
            q = torch.cat(qs, 0)
            if self.mode == "dq8":
                Ld, K, ST = viterbi_dq8(X.clamp(-7.5, 7.5), bits, self.lam)
                Ls = scalar_rdo(X, bits.new_zeros(15), 0.0, q)      # rows with qrow != 7: nearest on their grid
                full = (q == 7).view(-1, 1)
                L = torch.where(full, Ld, Ls)
                kk = (K + torch.where(torch.tensor(QID8, device=X.device)[ST] == 0, 3, 4)).clamp(0, 8)
                counts.index_put_((ST[full.expand_as(ST)], kk[full.expand_as(kk)]),
                                  torch.ones_like(K[full.expand_as(K)], dtype=counts.dtype), accumulate=True)
            else:
                L = scalar_rdo(X, bits, self.lam, q)
                counts[0] += torch.bincount((L + 7).long().flatten(), minlength=15).to(counts.dtype)
            odd += int((L.abs() % 2 == 1).sum())
            tot += L.numel()
            r0 = 0
            for i in idx:
                rows = self.mods[i][2].shape[0]
                self.L[i] = L[r0:r0 + rows]
                r0 += rows
        self.tables.update(counts)
        self.versions = self._stale()[1]
        self.n_recompute += 1
        self.last_stats = {"odd_share": odd / max(tot, 1), "n": tot}
        path = os.environ.get("DQ48_TABLES")
        if path and os.environ.get("LOCAL_RANK", "0") == "0" and self.n_recompute % 100 == 1:
            dump_tables(path)


class DQRowQuant(torch.autograd.Function):
    @staticmethod
    def forward(ctx, w, flat_scale, qrow, L):
        M, C = w.shape
        s = flat_scale.to(torch.bfloat16).float().view(M, 1)
        x = w.float() / s
        ctx.save_for_backward(x, L, qrow)
        return (s * L).to(w.dtype)

    @staticmethod
    def backward(ctx, g):
        x, L, qrow = ctx.saved_tensors
        q = qrow.float().view(-1, 1)
        gf = g.float()
        small, big = x < -q, x > q
        inside = ~(small | big)
        gx = gf * inside
        term = torch.where(inside, L - x, torch.where(small, -q.expand_as(x), q.expand_as(x)))
        gs = (gf * term).sum(1) / torch.sqrt(x.numel() * qrow.float())
        return gx.to(g.dtype), gs.to(g.dtype), None, None


def install(raw_model, mode="dq8", lam=0.0, verbose=False):
    global REG
    from pysrc.quantization import Quantize
    params = dict(raw_model.named_parameters())
    mods = []
    for name, mod in raw_model.named_modules():
        if not isinstance(mod, Quantize) or mod.batched or not hasattr(mod, "qrow") or len(mod.size) != 2:
            continue
        w = params[name[: -len(".quantize_weight")] + ".weight"]
        mods.append((name, mod, w))
    REG = Registry(mode, lam, mods, mods[0][2].device)
    for i, (name, mod, w) in enumerate(mods):
        orig = mod.forward

        def fwd(self, input, initialize_scales_steps, return_ints, _orig=orig, _i=i):
            if initialize_scales_steps is not None:
                return _orig(input, initialize_scales_steps, return_ints)
            REG.recompute()
            if return_ints:
                return REG.L[_i].to(torch.int64)
            assert input.shape == self.size
            return DQRowQuant.apply(input, self.scale.view(-1), self.qrow, REG.L[_i])

        mod.forward = types.MethodType(fwd, mod)
    if verbose:
        print("dq_fq: mode %s lambda %g on %d per-row weight quantizers" % (mode, lam, len(mods)), flush=True)
    return REG


def dump_tables(path):
    if REG is not None:
        torch.save({"tables": REG.tables.state_dict(), "lam": REG.lam, "n_recompute": REG.n_recompute,
                    "last": REG.last_stats}, path)
