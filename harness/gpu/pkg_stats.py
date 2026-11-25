#!/usr/bin/env python3
"""pkg_stats.py <flat package dir>: documents, rows and micro-batches of a training package (numpy only)."""
import json
import os
import sys

import numpy as np

d = sys.argv[1]
micro = int(os.environ.get("TFT_MICRO_BATCH_TOKENS", "131072"))
rows = np.fromfile(os.path.join(d, "doc-rows.int64"), dtype=np.int64)
L = np.diff(rows)
ntok = os.path.getsize(os.path.join(d, "ppmd-bytes.uint8"))
mb, cur = 0, 0
for x in L.tolist():          # the loader's greedy packing, documents in file order (as in the evaluation)
    if cur + x > micro:
        mb += 1
        cur = 0
    cur += x
mb += 1 if cur else 0
q = np.percentile(L, [50, 90, 99]).tolist()
out = {"dir": d, "n_tokens": ntok, "priors_bytes": os.path.getsize(os.path.join(d, "ppmd-probs.float16")),
       "documents": int(len(L)), "rows": int(rows[-1]), "rows_mean": float(L.mean()), "rows_median": q[0],
       "rows_p90": q[1], "rows_p99": q[2], "rows_max": int(L.max()),
       "share_of_rows_in_docs_over_2048": float(L[L > 2048].sum() / L.sum()),
       "micro_batch": micro, "eval_micro_batches": mb, "fill": float(rows[-1] / (mb * micro)),
       "optimizer_steps_per_epoch_approx": mb * micro // 1048576}
for k in ("dump-meta.json", "kennzahlen.json"):
    p = os.path.join(d, k)
    if os.path.exists(p):
        out[k] = json.load(open(p))
print(json.dumps(out, indent=1))
