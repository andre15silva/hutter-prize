"""g98lib.py (slot 98): GL(64) gauge fixing of the KDA gate bottlenecks (192 -> 64 -> 192, LowRankCastedLinear).

The gate is y = D (Q8(U x)) with U 64x192 (int4, per-row bf16 scale), D 192x64 (same), Q8 the static-scale int8
quantiser of the down projection's input.  In float, (U, D) -> (A U, D A^-1) is the same function for any A in GL(64).
This module builds the gauge-fixed factors and requantises them on the shipped grid (|q| <= 7, one bf16 scale per row).

Gauges (all numpy float64):
  upiv   A = U[:,P]^-1 : U'[:,P] = I (64 columns never stored), D' = D U[:,P]            stores 64x128 + 192x64
  dpiv   A = D[P,:]    : D'[P,:] = I (64 rows never stored),    U' = D[P,:] U             stores 64x192 + 128x64
  orth   U = L Q (LQ), A = Q3^T L^-1 with Q[:,P] = Q3 R3: U' has orthonormal rows and U'[:,P] upper triangular
         (2,016 zeros never stored), D' = D L Q3                                         stores 64x128 + 2080 + 192x64
  orthw  the same in the input-whitened metric (U' C^1/2 orthonormal rows): bottleneck activations decorrelated
P are 64 pivots from greedy column-pivoted QR (row pivots of D for dpiv).
"""
import numpy as np

BF16_MASK = np.uint32(0xFFFF0000)


def bf16(x):
    """round to bf16 (nearest even), returned as float64, and the bf16 bit patterns (uint16)"""
    f = np.asarray(x, dtype=np.float32)
    u = f.view(np.uint32).astype(np.uint64)
    r = ((u + 0x7FFF + ((u >> 16) & 1)) >> 16).astype(np.uint16)
    back = (r.astype(np.uint32) << 16).view(np.float32).astype(np.float64)
    return back, r


def qrcp_pivots(M, k):
    """greedy column-pivoted QR (Businger-Golub): the first k pivot columns of M (rows x cols)"""
    R = np.array(M, dtype=np.float64, copy=True)
    piv = []
    norms = (R * R).sum(0)
    for _ in range(k):
        nn = norms.copy()
        nn[piv] = -1.0
        j = int(np.argmax(nn))
        piv.append(j)
        v = R[:, j] / np.linalg.norm(R[:, j])
        R -= np.outer(v, v @ R)
        norms = (R * R).sum(0)
    return np.array(piv, dtype=np.int64)


def gauge(U, D, kind, Cx=None):
    """returns dict(U=U' 64x192 float, D=D' 192x64 float, P=pivots, mask_U, mask_D (True = stored entry), A)"""
    r, n = U.shape
    if kind == "none":
        return dict(U=U.copy(), D=D.copy(), P=None, mask_U=np.ones_like(U, bool), mask_D=np.ones_like(D, bool),
                    A=np.eye(r))
    if kind == "upiv":
        P = qrcp_pivots(U, r)
        B = U[:, P]
        A = np.linalg.inv(B)
        Up = A @ U
        Up[:, P] = np.eye(r)
        Dp = D @ B
        mU = np.ones_like(U, bool)
        mU[:, P] = False
        return dict(U=Up, D=Dp, P=P, mask_U=mU, mask_D=np.ones_like(D, bool), A=A)
    if kind == "dpiv":
        P = qrcp_pivots(D.T, r)
        A = D[P, :].copy()
        Up = A @ U
        Dp = D @ np.linalg.inv(A)
        Dp[P, :] = np.eye(r)
        mD = np.ones_like(D, bool)
        mD[P, :] = False
        return dict(U=Up, D=Dp, P=P, mask_U=np.ones_like(U, bool), mask_D=mD, A=A)
    if kind in ("orth", "orthw"):
        if kind == "orthw":
            w, V = np.linalg.eigh(Cx)
            w = np.maximum(w, w.max() * 1e-8)
            S = (V * np.sqrt(w)) @ V.T          # C^1/2
            Si = (V / np.sqrt(w)) @ V.T         # C^-1/2
        else:
            S = Si = np.eye(n)
        Uw = U @ S                              # metric space
        Qt, Rt = np.linalg.qr(Uw.T)             # Uw^T = Qt Rt -> Uw = L Q, L = Rt^T, Q = Qt^T
        L = Rt.T
        Linv = np.linalg.inv(L)
        Uo = Linv @ U                           # Uo S has orthonormal rows
        P = qrcp_pivots(Uo, r)
        Q3, R3 = np.linalg.qr(Uo[:, P])
        A = Q3.T @ Linv
        Up = A @ U
        blk = Up[:, P]
        tri = np.triu(np.ones((r, r), bool))
        blk[~tri] = 0.0
        Up[:, P] = blk
        Dp = D @ L @ Q3
        mU = np.ones_like(U, bool)
        sub = mU[:, P]
        sub[~tri] = False
        mU[:, P] = sub
        return dict(U=Up, D=Dp, P=P, mask_U=mU, mask_D=np.ones_like(D, bool), A=A)
    raise ValueError(kind)


def mse_step(W, mask, qmax=7, grid=None):
    """per-row MSE-optimal step of the 2*qmax+1-level uniform quantiser (search over t * max|w| / qmax)"""
    if grid is None:
        grid = np.linspace(0.15, 1.0, 86)
    Wm = np.where(mask, W, 0.0)
    mx = np.abs(Wm).max(1)
    best = np.zeros(W.shape[0])
    berr = np.full(W.shape[0], np.inf)
    for t in grid:
        st = np.where(mx > 0, t * mx / qmax, 1.0)
        e = ((Wm - np.clip(np.rint(Wm / st[:, None]), -qmax, qmax) * st[:, None]) ** 2 * mask).sum(1)
        better = e < berr
        berr[better] = e[better]
        best[better] = st[better]
    return np.where(mx > 0, best, 0.0)


def requant_rows(W, mask, c, qmax=7, dead=1e-20):
    """per-row int4 requantisation on the shipped grid: step = c * (MSE-optimal step of the row), bf16 scale,
    |q| <= qmax.  Entries outside mask are forced to 0 (not stored; the decoder knows them).  Rows whose entries are
    all below `dead` (collapsed rows, zeroed by the exporter) get q = 0, scale 0.
    returns (q int8, scale float64 (bf16-rounded), scale bits uint16)"""
    Wm = np.where(mask, W, 0.0)
    live = np.abs(Wm).max(1) > dead
    st = mse_step(np.where(live[:, None], Wm, 0.0), mask, qmax)
    s, sb = bf16(c * st)
    s = np.where(live, s, 0.0)
    sb = np.where(live, sb, 0).astype(np.uint16)
    s_safe = np.where(s == 0, 1.0, s)
    q = np.clip(np.rint(Wm / s_safe[:, None]), -qmax, qmax)
    q[~mask] = 0
    q[s == 0] = 0
    return q.astype(np.int8), s, sb


def deq(q, s, W_exact, mask):
    """dequantised factor: stored entries from codes, the gauge-fixed entries exact (identity / zeros)"""
    return np.where(mask, q.astype(np.float64) * s[:, None], W_exact)


def out_err(Wnew, Wref, Cx):
    """relative output error of the gate, E||(Wnew - Wref) x||^2 / E||Wref x||^2 with input covariance Cx"""
    E = Wnew - Wref
    return float(np.einsum("ij,jk,ik->", E, Cx, E) / np.einsum("ij,jk,ik->", Wref, Cx, Wref))
