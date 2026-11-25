"""fwtorch.py: the coder's fast-weight (FW) head as a differentiable, chunked torch recursion (slot 47, idea 1).

Same rule as compressor/src/tf1/opt/model_opt.cpp fw_apply / fw_head / fw_update (and harness/fwhead/fwrep.cpp):
  dx = sum_b dW_b h_b over the top-32 relu^2 codes of MLPs 12-15, x2 = x + dx, p_fw = head(rms_norm(x2)),
  g = closed-form CE gradient through the soft cap, the unembedding and the RMS norm,
  dW_b[:, i] -= kappa / (1 + sum h.sh) * sh_i g, sh_i = h_i * msd_b / (sqrt(v_i) + 1e-3 msd_b + 1e-12).
Differences, all for training only (scoring uses the engine or fwrep):
  * chunked: the rows of a chunk of B rows are predicted with the dW of the chunk start and their updates are applied
    together at the chunk end (replay: b = 512 keeps ~99 % of the head's value);
  * the RMS statistics v are exact per row (EMA in closed form inside the chunk) but treated as constants (no
    gradient); msd is renewed once per chunk instead of every 16 updates;
  * gradients flow through x, the codes h (straight-through), the head, and the recursion inside one call; the state
    is detached between calls (truncated).
"""
from __future__ import annotations

import math

import torch

K, DM, D, TOPK = 4, 1024, 192, 32
FB = 0.999


class FWState:
    def __init__(self, device, kf=1.5e-3):
        self.W = torch.zeros(K * DM, D, device=device)     # stacked dW_b^T: row b*DM+i = column i of dW_b
        self.v = torch.zeros(K * DM, device=device)
        self.kf = kf

    def detach_(self):
        self.W = self.W.detach()
        self.v = self.v.detach()

    def reset_(self):
        self.W = torch.zeros_like(self.W)
        self.v = torch.zeros_like(self.v)


def topk_codes(a, s, topk=TOPK):
    """a: [n, DM] relu^2 activations (pre-quantisation), s: activation scale. Returns (idx [n, topk] int64,
    h [n, topk] float32 straight-through values, zero where the code is 0). Ties by ascending index (engine)."""
    a = a.float()
    q = torch.clamp(torch.round(a / s), -128, 127)
    hst = a + (q * s - a).detach()
    key = q * 2048 + (2047 - torch.arange(a.shape[1], device=a.device, dtype=q.dtype))
    key = torch.where(q > 0, key, torch.full_like(key, -1.0))
    _, idx = torch.topk(key, topk, dim=1, sorted=False)
    h = hst.gather(1, idx) * (q.gather(1, idx) > 0)
    return idx, h


def run_chain(state, x, idx, h, y, head, unemb_w, chunk=512, mix_a=None, lp_main=None):
    """x [n, D] final residuals (pre-norm), idx [n, K, TOPK] (block-local), h [n, K, TOPK], y [n] targets,
    head(xn) -> (raw unembedding logits z [n, V], final logits [n, V]), unemb_w [V, D] effective unembedding.
    Returns per-row log p_fw[y] (and log of the mixture with lp_main if given). Advances state."""
    n = x.shape[0]
    dev = x.device
    gidx = idx + (torch.arange(K, device=dev) * DM)[None, :, None]
    gidx = gidx.reshape(n, K * TOPK)
    hf = h.reshape(n, K * TOPK).float()
    out_fw, out_mix = [], []
    for c0 in range(0, n, chunk):
        c1 = min(n, c0 + chunk)
        b = c1 - c0
        gi, hc = gidx[c0:c1], hf[c0:c1]
        Hc = torch.zeros(b, K * DM, device=dev).scatter(1, gi, hc)
        x2 = x[c0:c1].float() + Hc @ state.W
        rms = torch.sqrt((x2 * x2).mean(1, keepdim=True) + 1.1920928955078125e-07)
        xn = x2 / rms
        z, lg = head(xn)
        lsm = torch.log_softmax(lg.float(), 1)
        yc = y[c0:c1]
        lpf = lsm.gather(1, yc[:, None])[:, 0]
        out_fw.append(lpf)
        if lp_main is not None:
            a = mix_a
            lm = torch.logaddexp(lp_main[c0:c1] + math.log(a), lpf + math.log(1 - a))
            out_mix.append(lm)
        # the update (closed form, as fw_update)
        p = lsm.exp()
        tc = torch.tanh(z.float() / 15.0)
        dl = (p - torch.nn.functional.one_hot(yc, p.shape[1]).float()) * (1 - tc * tc)
        gxn = dl @ unemb_w.float()
        m = (gxn * xn).sum(1, keepdim=True) / D
        gx = (gxn - xn * m) / rms
        with torch.no_grad():
            H2 = torch.zeros(b, K * DM, device=dev).scatter(1, gi, hc.detach() ** 2)
            r = torch.arange(b, device=dev, dtype=torch.float32)
            L = torch.tril(FB ** (r[:, None] - r[None, :]).clamp(min=0))
            V = (FB ** (r + 1))[:, None] * state.v[None, :] + (1 - FB) * (L @ H2)
            msd = torch.sqrt(V[0].view(K, DM)).mean(1)                    # renewed per chunk (after its first row)
            vg = V.gather(1, gi)
            msdg = msd.repeat_interleave(TOPK)[None, :]
            sk = msdg / (torch.sqrt(vg) + 1e-3 * msdg + 1e-12)
            state.v = V[-1]
        sh = sk * hc
        hsh = (hc * sh).sum(1, keepdim=True)
        step = state.kf / (1 + hsh)
        Sc = torch.zeros(b, K * DM, device=dev).scatter(1, gi, step * sh)
        state.W = state.W - Sc.t() @ gx
    lpf = torch.cat(out_fw)
    return lpf, (torch.cat(out_mix) if out_mix else None)
