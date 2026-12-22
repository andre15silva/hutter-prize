"""Slot 97 (c): re-price slot 74's census-income interpolation model against the bits the coder actually spends.

censblock_zahl writes an income below $200,000 as the token "[_fmt]kr/o" (kr = 2,500-bracket residual against the
record's estimate, o = position inside the 2,500 bracket), terminated by TAB.  The slot 80 L1 dump (one record per
coder-stream byte with its exact coded cost, job 18599029) gives the bits of every byte of the census line.
C_o = cost of the digits of o + the TAB that ends them.  The structured model (slot 74's income_lik.py: median =
L + W*a/f, f households/families in the median bracket, a = N/2 - cumulative count) prices o GIVEN the 2,500 bracket:
  P(v | bracket) = mix(v) / mix(bracket),  mix = 0.8 * lik + 0.2 * uniform-in-census-bracket.
Saving = sum(C_o - C_struct), ideal (arithmetic-coded) on the tokens it can price.

Records are matched to the census pages of enwik9 by the 4-tuple of positions (HH, FAM, M, F incomes mod 2,500),
which is unique for almost all pages; unmatched tokens are counted and reported.
usage: census_reprice.py <l1_dump.bin> <enwik9>
"""
import math
import re
import sys
from collections import defaultdict

import numpy as np

REC = np.dtype([('pos', '<u4'), ('b', 'u1'), ('fl', 'u1'), ('mb', 'u1'), ('ml', 'u1'),
                ('fin', '<f4'), ('tf', '<f4'), ('fx', '<f4'), ('pp', '<f4')])
HH_BR = [0, 10000, 15000, 20000, 25000, 30000, 35000, 40000, 45000, 50000, 60000, 75000, 100000, 125000, 150000,
         200000]
TOK = re.compile(rb'^(_\d c?p?)?(-?\d+)/(\d+)$'.replace(b' ', b''))


def census_line(dump):
    d = np.memmap(dump, dtype=REC, mode='r')
    b = np.asarray(d['b'])
    raw = b.tobytes()
    s = raw.find(b'zcb3')
    if s < 0:
        sys.exit('census line not in this dump')
    e = raw.find(b'\n', s)
    if e < 0:
        sys.exit('census line not complete in this dump')
    fin = np.asarray(d['fin'][s:e + 1], dtype=np.float64)
    live = np.asarray(d['fl'][s:e + 1]) & 1
    print(f'census line: stream bytes {s:,} .. {e:,} ({e - s + 1:,} B), coded cost {fin.sum() / 8:,.0f} B, '
          f'transformer live on {live.mean() * 100:.1f} % of its bytes')
    print(f'dump covers {len(b):,} stream bytes')
    return raw[s:e + 1], fin, s


def tokens(line, fin):
    """Yield records: list of income tokens (kr, o, cost_o_bits, cost_all_bits) in record order."""
    recs, cur = [], []
    i, n = 0, len(line)
    start = 0
    while i < n:
        c = line[i]
        if c == 0x0B:
            recs.append(cur); cur = []; start = i + 1
        elif c == 0x09:
            tok_start = start
            while tok_start < i and line[tok_start] >= 0x80:   # record head bytes (base-100 digits)
                tok_start += 1
            t = line[tok_start:i]
            m = TOK.match(t)
            if m:
                o_txt = m.group(3)
                o0 = i - len(o_txt)
                cost_o = float(fin[o0:i + 1].sum())            # digits of o and the TAB
                cost_all = float(fin[tok_start:i + 1].sum())
                cur.append((int(m.group(2)), int(o_txt), cost_o, cost_all, cost_o - float(fin[i])))
            start = i + 1
        i += 1
    if cur:
        recs.append(cur)
    return recs


def pages(enwik9):
    txt = open(enwik9, 'rb').read().decode('utf-8', 'replace')
    rx_hh = re.compile(r'there are ([\d,]+) people, ([\d,]+) households, and ([\d,]+) families')
    rx_inc = re.compile(r'The median income for a household in the [^$]{0,60}is \$([\d,]+), and the median income '
                        r'for a family is \$([\d,]+)\. Males have a median income of \$([\d,]+) versus \$([\d,]+) '
                        r'for females')
    out = []
    for m in rx_inc.finditer(txt):
        seg = txt[max(0, m.start() - 3000):m.start()]
        h = list(rx_hh.finditer(seg))
        if not h:
            continue
        P, H, F = (int(x.replace(',', '')) for x in h[-1].groups())
        out.append((P, H, F, [int(x.replace(',', '')) for x in m.groups()]))
    return out


def br_of(v, br):
    for i in range(len(br) - 1, -1, -1):
        if v >= br[i]:
            return br[i], (br[i + 1] - br[i] if i + 1 < len(br) else None)


def mass(lo_v, hi_v, L, W, N, fcap, rel, prior_N):
    """P(value rounds into [lo_v, hi_v]) under value = round(L + W a/f), f ~ prior, a uniform in its admissible set."""
    fm = min(N, fcap)
    f = np.arange(1, fm + 1, dtype=np.float64)
    off = 0.5 if N % 2 else 0.0
    lo = (lo_v - 0.5 - L) * f / W
    hi = (hi_v + 0.5 - L) * f / W
    lo = np.maximum(lo, 0.0); hi = np.minimum(hi, f)
    cnt = np.floor(hi - off + 1e-12) - np.ceil(lo - off - 1e-12) + 1
    cnt = np.maximum(cnt, 0)
    na = np.floor(f - off) + 1
    if rel is None:
        pf = np.ones_like(f)
    else:
        x = np.log(f / prior_N / rel); pf = np.exp(-0.5 * x ** 2) / f
    pf /= pf.sum()
    return float((pf * cnt / na).sum())


def struct_cost(v, L, W, N, rel, prior_N=None, fcap=4000):
    """-log2 P(v | v in its 2,500 bracket) under the 0.8/0.2 mixture of slot 74."""
    lo = v // 2500 * 2500
    pv = 0.8 * mass(v, v, L, W, N, fcap, rel, prior_N or N) + 0.2 / W
    pb = 0.8 * mass(lo, lo + 2499, L, W, N, fcap, rel, prior_N or N) + 0.2 * 2500 / W
    return -math.log2(pv / pb)


def main():
    line, fin, s0 = census_line(sys.argv[1])
    recs = tokens(line, fin)
    ntok = sum(len(r) for r in recs)
    allc = sum(t[2] for r in recs for t in r)
    print(f'records {len(recs):,}; income bracket tokens {ntok:,}; bits on o (+TAB) {allc:,.0f} = {allc / 8:,.0f} B, '
          f'{allc / max(ntok, 1):.2f} bits/token (uniform in 2,500 = {math.log2(2500):.2f})')
    pg = pages(sys.argv[2])
    print(f'census pages with all four incomes in enwik9: {len(pg):,}')
    key = defaultdict(list)
    for p in pg:
        k = tuple(v % 2500 for v in p[3] if v < 200000)
        key[k].append(p)
    # per-field accumulators: name -> [n, C_o, C_struct(uniform f), C_struct(lognormal f)]
    acc = defaultdict(lambda: np.zeros(4))
    pairs = []   # (record index, coder bits, structured bits uniform-f, structured bits lognormal) of priced tokens
    matched = unmatched = ambiguous = 0
    for ri, r in enumerate(recs):
        os_ = tuple(t[1] for t in r)
        cand = key.get(os_)
        if not r:
            continue
        if not cand:
            unmatched += len(r); continue
        if len(cand) > 1:
            ambiguous += len(r); continue
        P, H, F, vals = cand[0]
        fields = [(nm, v) for nm, v in zip(('HH', 'FAM', 'M', 'F'), vals) if v < 200000]
        if len(fields) != len(r):
            unmatched += len(r); continue
        matched += len(r)
        for (nm, v), t in zip(fields, r):
            assert v % 2500 == t[1]
            a = acc[nm]
            a[0] += 1; a[1] += t[2]
            if nm in ('HH', 'FAM'):
                N = H if nm == 'HH' else F
                if v < 10000 or N < 2:
                    a[2] += t[2]; a[3] += t[2]; continue
                L, W = br_of(v, HH_BR)
                s1, s2 = struct_cost(v, L, W, N, None), struct_cost(v, L, W, N, 0.1)
                a[2] += s1; a[3] += s2; pairs.append((ri, t[2], s1, s2))
            else:
                # earnings brackets are 2,500 wide below $50,000: the census bracket is the token's bracket.
                # N (full-time workers of that sex) is not in the text: f prior lognormal around rel * P.
                if v >= 50000 or v < 2500 or P < 4:
                    a[2] += t[2]; a[3] += t[2]; continue
                L, W = v // 2500 * 2500, 2500
                N = max(2, P)
                s1, s2 = struct_cost(v, L, W, N, 0.02, prior_N=P), struct_cost(v, L, W, N, 0.01, prior_N=P)
                a[2] += s1; a[3] += s2; pairs.append((ri, t[2], s1, s2))
    print(f'tokens matched to a page {matched:,}, unmatched {unmatched:,}, ambiguous {ambiguous:,}')
    tot = np.zeros(4)
    for nm in ('HH', 'FAM', 'M', 'F'):
        a = acc[nm]
        if not a[0]:
            continue
        tot += a
        print(f'{nm:4s} n={int(a[0]):6,d}  coder bits on o {a[1] / a[0]:6.2f}/tok ({a[1] / 8:8,.0f} B) | structured '
              f'{a[2] / a[0]:6.2f} ({(a[1] - a[2]) / 8:7,.0f} B saved) | structured, lognormal prior {a[3] / a[0]:6.2f} '
              f'({(a[1] - a[3]) / 8:7,.0f} B saved)')
    print(f'ALL  n={int(tot[0]):6,d}  saved {(tot[1] - tot[2]) / 8:,.0f} B (uniform-f prior) / {(tot[1] - tot[3]) / 8:,.0f} B '
          f'(lognormal prior), on {tot[0] / max(ntok, 1) * 100:.1f} % of the income tokens; scaled to all tokens '
          f'{(tot[1] - tot[3]) / 8 * ntok / max(tot[0], 1):,.0f} B')

    # Static linear mixture of the two distributions at the coded symbol (a valid distribution over o):
    # P = lam * 2^-C + (1 - lam) * 2^-S.  lam fitted on even records, scored on odd records (and vice versa).
    q = np.array(pairs)
    for col, nm in ((2, 'uniform-f'), (3, 'lognormal')):
        lams = np.linspace(0.0, 1.0, 101)
        def cost(sel, lam):
            return float(-np.log2(lam * 2.0 ** -q[sel, 1] + (1 - lam) * 2.0 ** -q[sel, col]).sum())
        out = 0.0
        for fit, ev in ((q[:, 0] % 2 == 0, q[:, 0] % 2 == 1), (q[:, 0] % 2 == 1, q[:, 0] % 2 == 0)):
            lam = min(lams, key=lambda l: cost(fit, l))
            out += q[ev, 1].sum() - cost(ev, lam)
            print(f'mixture ({nm}): lambda fitted {lam:.2f}')
        print(f'mixture ({nm}) coder + structured, held-out halves: saved {out / 8:,.0f} B on {len(q):,} priced tokens '
              f'(scaled to all income tokens {out / 8 * ntok / len(q):,.0f} B)')
    # per-token: how often the coder beats the structured model
    print(f'tokens where the coder is cheaper than the structured model: {np.mean(q[:, 1] < q[:, 3]) * 100:.1f} %; '
          f'coder bits quartiles {np.percentile(q[:, 1], [25, 50, 75])}, structured {np.percentile(q[:, 3], [25, 50, 75])}')


if __name__ == '__main__':
    main()
