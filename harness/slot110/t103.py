#!/usr/bin/env python3
"""Slot 110 gate 4 (T103 stage 0): final-coder bit mass on rows with non-verbatim prefix support.

    python3 t103.py <l1_dump.bin> <out.json> [--lo 18930000] [--max-bytes N]

Input: a -DL1_DUMP=1 run (24-B records per stream byte: pos, byte, flags, match byte, match length, final/tf/fxcm/ppmd
bits; compressor/src/l1_dump.h on exp/09-l1dump).  Slot 43's dump covers the stream to 19.8 % (99.2 M bytes).

Documents = stream segments between page separators (slot 09's compare_pages.py) from the article start `lo`.
Rows = word tokens of the transformed stream (maximal runs of [a-z0-9] and dictionary-code bytes >= 0x80, with the
'@' capital flags before them) and link targets ('[' target ('Q' | ']')).  Keys = the token bytes (links: 'L' + target).
df = number of documents in the window that contain the key (window df <= full-corpus df, so a df filter here is a
superset of the same filter on the full corpus: the tagged mass is an upper bound for a kill test).

Retrieval (T103 entry): strictly causal inverted index over EARLIER documents (coding order); query = the document's
own rare keys (df <= RETR_DF: rare words, numbers, link targets) - the whole document's keys, an oracle-side upper
bound; top-2 earlier documents by idf-weighted key overlap.  A row is tagged if its key has df <= T, appears in the
top-2 neighbours, and the row's first byte is not inside a match of length >= 8 (match channel length field).
Also reported: support from ANY earlier document (the most a causal store could see), and first occurrences only.
Bits = sum of the final coder cost over the tagged bytes (bytes of S; the dump costs already include every stage).
"""
import argparse
import json
import math
import re
import sys
import time

import numpy as np

SEP = b'  L/\xdf\x98N\n'
DT = np.dtype([('pos', '<u4'), ('c', 'u1'), ('fl', 'u1'), ('mb', 'u1'), ('ml', 'u1'),
               ('fin', '<f4'), ('tf', '<f4'), ('fx', '<f4'), ('pp', '<f4')])
WORD = re.compile(rb'@*[a-z0-9\x80-\xff]+')
LINK = re.compile(rb'(?<!\[)\[([^\[\]Q\n]{1,200})[Q\]]')
THRESH = [2, 3, 5, 10, 30, 100, 1000, 10**9]
RETR_DF = 50
MATCH_LEN = 8


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('dump')
    ap.add_argument('out')
    ap.add_argument('--lo', type=int, default=18_930_000)
    ap.add_argument('--max-bytes', type=int, default=0)
    a = ap.parse_args()
    t0 = time.time()
    mm = np.memmap(a.dump, dtype=DT, mode='r')
    n_all = len(mm)
    hi = n_all if not a.max_bytes else min(n_all, a.lo + a.max_bytes)
    d = np.array(mm[a.lo:hi])
    b = d['c'].tobytes()
    fin = d['fin'].astype(np.float64)
    ml = d['ml']
    print(f'records {n_all:,}; window [{a.lo:,}, {hi:,}) {len(b):,} bytes; final {fin.sum()/8/1e6:.3f} MB '
          f'({time.time()-t0:.0f}s)', flush=True)

    # ---- documents
    seps = [m.start() for m in re.finditer(re.escape(SEP), b)]
    starts = [0] + [s + len(SEP) for s in seps]
    ends = [s + len(SEP) for s in seps] + [len(b)]
    if not seps:
        sys.exit('no page separator in the window')
    docs = list(zip(starts[1:], ends[1:]))[:-1]      # complete pages only (drop the head and the incomplete tail)
    head_end = docs[0][0]
    print(f'documents {len(docs):,} (head before the first separator {head_end:,} B)', flush=True)

    # ---- tokens per document
    key_id = {}
    occ_doc, occ_key, occ_s, occ_e = [], [], [], []
    doc_keys = []
    for di, (s, e) in enumerate(docs):
        seg = b[s:e]
        ks = set()
        for m in WORD.finditer(seg):
            k = m.group().lstrip(b'@')
            kid = key_id.setdefault(k, len(key_id))
            occ_doc.append(di); occ_key.append(kid); occ_s.append(s + m.start()); occ_e.append(s + m.end())
            ks.add(kid)
        for m in LINK.finditer(seg):
            k = b'L' + m.group(1).replace(b'@', b'')
            kid = key_id.setdefault(k, len(key_id))
            occ_doc.append(di); occ_key.append(kid); occ_s.append(s + m.start(1)); occ_e.append(s + m.end(1))
            ks.add(kid)
        doc_keys.append(np.fromiter(ks, dtype=np.int64, count=len(ks)))
    occ_doc = np.array(occ_doc, dtype=np.int64); occ_key = np.array(occ_key, dtype=np.int64)
    occ_s = np.array(occ_s, dtype=np.int64); occ_e = np.array(occ_e, dtype=np.int64)
    nk = len(key_id)
    df = np.bincount(np.concatenate(doc_keys), minlength=nk)
    first_doc = np.full(nk, 1 << 40, dtype=np.int64)
    for di, ks in enumerate(doc_keys):
        first_doc[ks] = np.minimum(first_doc[ks], di)
    print(f'keys {nk:,}, occurrences {len(occ_doc):,} ({time.time()-t0:.0f}s)', flush=True)

    # ---- causal retrieval: top-2 earlier documents by idf-weighted overlap of rare keys
    ndoc = len(docs)
    idf = np.log(ndoc / np.maximum(df, 1))
    post = {}
    nb1 = np.full(ndoc, -1, dtype=np.int64); nb2 = np.full(ndoc, -1, dtype=np.int64)
    for di, ks in enumerate(doc_keys):
        rk = ks[df[ks] <= RETR_DF]
        sc = {}
        for k in rk.tolist():
            pl = post.get(k)
            if pl:
                w = idf[k]
                for e in pl:
                    sc[e] = sc.get(e, 0.0) + w
        if sc:
            top = sorted(sc.items(), key=lambda x: -x[1])[:2]
            nb1[di] = top[0][0]
            if len(top) > 1:
                nb2[di] = top[1][0]
        for k in rk.tolist():
            post.setdefault(k, []).append(di)
    print(f'retrieval done: {np.mean(nb1 >= 0):.1%} of documents have a neighbour ({time.time()-t0:.0f}s)', flush=True)

    # ---- tagging
    in_nb = np.zeros(len(occ_doc), dtype=bool)
    keysets = [None] * ndoc
    for di in range(ndoc):
        o = slice(*np.searchsorted(occ_doc, [di, di + 1]))
        if nb1[di] < 0:
            continue
        nbk = doc_keys[nb1[di]] if nb2[di] < 0 else np.union1d(doc_keys[nb1[di]], doc_keys[nb2[di]])
        in_nb[o] = np.isin(occ_key[o], nbk, assume_unique=False)
    any_earlier = first_doc[occ_key] < occ_doc
    # verbatim = every byte of the row predicted right by the match channel at length >= 8 (refined criterion);
    # the pre-registered reading used the length field alone (ml >= 8 at the first byte), but that field is the
    # length of the current context match whether or not it predicts the byte (60 % of bytes have ml >= 8)
    nonverb_len = ml[occ_s] < MATCH_LEN
    bad = ~((d['mb'] == d['c']) & (ml >= MATCH_LEN))
    cbad = np.concatenate([[0], np.cumsum(bad.astype(np.int64))])
    nonverb = (cbad[occ_e] - cbad[occ_s]) > 0
    print(f'rows verbatim (all bytes match-right, len >= {MATCH_LEN}): {1 - nonverb.mean():.1%}; '
          f'rows with length field >= {MATCH_LEN} at the first byte: {1 - nonverb_len.mean():.1%}', flush=True)
    # first occurrence of the key inside its document
    order = np.lexsort((occ_s, occ_key, occ_doc))
    od, ok = occ_doc[order], occ_key[order]
    firstin = np.ones(len(od), dtype=bool)
    firstin[1:] = (od[1:] != od[:-1]) | (ok[1:] != ok[:-1])
    first_occ = np.empty_like(firstin); first_occ[order] = firstin
    # extend each row to the '@' flags just before it (words: already in the match; links: the target only)
    dfo = df[occ_key]

    art_bits = fin[head_end:docs[-1][1]].sum()
    # per-document final bits (for the growth curve)
    cum = np.concatenate([[0.0], np.cumsum(fin)])
    doc_bits = np.array([cum[e] - cum[s] for s, e in docs])

    def mass(sel):
        m = np.zeros(len(b), dtype=bool)
        idx = np.nonzero(sel)[0]
        # mark byte ranges (diff trick)
        dlt = np.zeros(len(b) + 1, dtype=np.int32)
        np.add.at(dlt, occ_s[idx], 1)
        np.add.at(dlt, occ_e[idx], -1)
        m = np.cumsum(dlt[:-1]) > 0
        return m

    res = {'window': [a.lo, hi], 'documents': ndoc, 'article_final_MB': art_bits / 8 / 1e6, 'keys': nk,
           'occurrences': int(len(occ_doc)), 'retr_df': RETR_DF, 'match_len': MATCH_LEN, 'rows': {}}
    print(f'\narticle-zone final bits in window: {art_bits/8/1e6:.3f} MB over {ndoc:,} documents')
    print('df<=T\tvariant\ttagged_MB\tshare_of_article_bits\ttagged_bytes')
    deciles = np.linspace(0, ndoc, 11).astype(int)
    for T in THRESH:
        for name, sel in (('top2', (dfo <= T) & in_nb & nonverb),
                          ('top2_lenfield', (dfo <= T) & in_nb & nonverb_len),
                          ('top2_first', (dfo <= T) & in_nb & nonverb & first_occ),
                          ('any_earlier', (dfo <= T) & any_earlier & nonverb)):
            m = mass(sel)
            mb = fin[m].sum() / 8 / 1e6
            # growth: share per document decile
            cm = np.concatenate([[0.0], np.cumsum(np.where(m, fin, 0.0))])
            tb = np.array([cm[e] - cm[s] for s, e in docs])
            dec = [float(tb[deciles[i]:deciles[i + 1]].sum() / max(doc_bits[deciles[i]:deciles[i + 1]].sum(), 1))
                   for i in range(10)]
            res['rows'][f'{T}:{name}'] = {'T': T, 'variant': name, 'tagged_MB': mb, 'share': mb * 8e6 / art_bits,
                                          'tagged_bytes': int(m.sum()), 'decile_share': dec}
            print(f'{T}\t{name}\t{mb:.4f}\t{mb*8e6/art_bits:.4f}\t{int(m.sum()):,}\tdeciles ' +
                  ' '.join(f'{x:.3f}' for x in dec), flush=True)
    json.dump(res, open(a.out, 'w'), indent=1)
    print(f'done {time.time()-t0:.0f}s')


if __name__ == '__main__':
    main()
