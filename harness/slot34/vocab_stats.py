"""Slot 34: code statistics for flat-vocabulary designs (C40 stream after the 2.5 M-token preamble cut point used by
slot 11; real package bytes). For the K most frequent multi-byte codes given a dedicated token: share of
continuation rows removed, and the table cost at full scale."""
import sys, json
import numpy as np
sys.path.insert(0, __file__.rsplit('/', 1)[0])
from tok_proxy import segment, W
b = np.fromfile(W + "priors/ppmd-bytes.uint8", np.uint8)
bm = np.unpackbits(np.fromfile(W + "pkg/vocab-bitmap.u8", np.uint8), bitorder="little").astype(bool)
used = np.nonzero(bm)[0]
raw = used[b[2_500_000:]].astype(np.int64)
kpos, uid = segment(raw)
n = len(raw)
starts = np.nonzero(kpos == 1)[0]
ln = np.diff(np.append(starts, n))
multi = starts[ln >= 2]
key = raw[multi] * 65536 + raw[multi + 1] * 256 + np.where(ln[ln >= 2] == 3, raw[np.minimum(multi + 2, n - 1)], 0)
cont = (ln[ln >= 2] - 1)
u, inv = np.unique(key, return_inverse=True)
saved = np.bincount(inv, weights=cont)
order = np.argsort(-saved)
cs = np.cumsum(saved[order])
tot_cont = cont.sum()
out = {"bytes": int(n), "units": int(len(starts)), "row_ratio_U1": len(starts) / n, "distinct_multibyte_codes": int(len(u)),
       "cont_rows": int(tot_cont)}
for K in (256, 1024, 4096, 16384, len(u)):
    K = min(K, len(u))
    out[f"K{K}_share_of_cont_rows"] = float(cs[K - 1] / tot_cont)
    out[f"K{K}_rows_saved_frac"] = float(cs[K - 1] / n)
print(json.dumps(out, indent=1))
