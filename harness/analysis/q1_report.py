#!/usr/bin/env python3
"""Q1 report: the byte ledger of the shipped NP2 container by tensor, by category and by layer,
with empirical entropies of the int4 symbols under simple models.

  python -I q1_report.py <q1 dir with decoded.npz + ledger.json> <out dir>

Needs numpy only (does not import upstream code).  Writes tensors.tsv, categories.tsv,
layers.tsv, int4_models.tsv and prints the tables in Markdown.
"""
import json
import os
import re
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import np2lib  # noqa: E402

ENC = {0: "raw", 2: "bf16", 3: "plane4", 4: "rope-sin", 5: "rope-cos", 6: "int4w", 8: "bf16c", 10: "f32hc"}
DT = {0: "i8", 1: "bf16", 2: "f32", 3: "i32"}
RAWBITS = {0: 8, 1: 16, 2: 32, 3: 32}


def canon(name: str) -> str:
    return re.sub(r"^value_embeddings\.\d+\.", "value_embeddings.#.", re.sub(r"^blocks\.\d+\.", "blocks.#.", name))


def category(name: str, kimi: list) -> str:
    cn = canon(name)
    m = re.match(r"^blocks\.(\d+)\.", name)
    kind = ("KDA" if kimi[int(m.group(1))] else "attn") if m else ""
    if cn.endswith(".weight.scale"):
        return "row scales (bf16, one per int4 row)"
    if "quantize_" in cn:
        return "activation-quantiser scales"
    if cn == "embedding.weight.q":
        return "token embedding"
    if cn.startswith("embedding.last_"):
        return "preceding-token channel (table + projection)"
    if cn.startswith("embedding.match_"):
        return "match channel (table + projection)"
    if cn.startswith("value_embeddings."):
        return "value embeddings (4 tables)"
    if cn.startswith("prior_embedding"):
        return "prior embedding (PPMd distribution in)"
    if cn.startswith("unembedding"):
        return "output head (unembedding)"
    if cn == "logit_mixing_head.weight":
        return "prior-logit mixing head"
    if cn.startswith("rope.") or cn.startswith("config."):
        return "RoPE inv_freq + config (tables recomputed)"
    if re.search(r"\.q_(mix|mlp|final)\.w$", cn):
        return "attention-residual pseudo-queries (q_mix/q_mlp/q_final)"
    if ".mlp.up." in cn:
        return "MLP up (1024x192)"
    if ".mlp.down." in cn:
        return "MLP down (192x1024)"
    if "gate_projection" in cn and cn.endswith(".q"):
        return "KDA gate bottlenecks (forget/output, up+down)"
    if cn.endswith("_projection.weight.q"):
        return "%s q/k/v/o projections" % kind
    return "%s small f32 tensors (convolutions, dt_bias, beta, decay, norm gate, VE coeff)" % kind


def row_stats(q2: np.ndarray):
    """bits of static and adaptive (KT) order-0 codes with one model per tensor / row / column"""
    s = q2.astype(np.int64) + 7

    def per(axis_rows):
        m = s if axis_rows else s.T
        cnt = np.zeros((m.shape[0], 15), dtype=np.int64)
        for v in range(15):
            cnt[:, v] = (m == v).sum(axis=1)
        st = sum(np2lib.h0_bits(c) for c in cnt)
        ad = sum(np2lib.adaptive_bits(c) for c in cnt)
        return st, ad

    c = np.bincount(s.reshape(-1), minlength=15)
    return (np2lib.h0_bits(c), np2lib.adaptive_bits(c)) + per(True) + per(False)


def main() -> None:
    q1, out = sys.argv[1:3]
    os.makedirs(out, exist_ok=True)
    led = json.load(open(os.path.join(q1, "ledger.json")))
    z = np.load(os.path.join(q1, "decoded.npz"))
    names = [str(x) for x in z["__names__"]]
    arrs = [z["t%06d" % i] for i in range(len(names))]
    kimi = [int(x) for x in arrs[names.index("config.kimi")].reshape(-1)]
    S = led["summary"]
    rows = led["rows"]
    hdr = ("idx stream name dtype encoding shape params rows_total rows_zero rows_max1 rows_max3 zero_frac mean_abs "
           "head_bytes value_bytes bits_per_param h0_tensor_bits kt_tensor_bits h0_row_bits kt_row_bits h0_col_bits kt_col_bits "
           "bucket_static_bits category").split()
    T = []
    hist_all = np.zeros(15, dtype=np.int64)
    glob_bucket = np.zeros((np2lib.W_NB, 15), dtype=np.int64)
    for i, (r, a) in enumerate(zip(rows, arrs)):
        assert r["name"] == names[i]
        d = dict(idx=i, stream=r["stream"], name=r["name"], dtype=DT[r["code"]], encoding=ENC.get(r["enc"], str(r["enc"])),
                 shape="x".join(map(str, r["shape"])), params=r["n"], head_bytes=r["head_bytes"], value_bytes=r["value_bytes"],
                 category=category(r["name"], kimi))
        d["bits_per_param"] = 8 * r["value_bytes"] / r["n"] if r["n"] else 0
        if r["enc"] == 6:
            q2 = a.reshape(a.shape[0], -1) if a.ndim > 1 else a.reshape(1, -1)
            mx = np.abs(q2).max(axis=1)
            d.update(rows_total=q2.shape[0], rows_zero=int((mx == 0).sum()), rows_max1=int((mx == 1).sum()),
                     rows_max3=int(((mx > 1) & (mx <= 3)).sum()), zero_frac=float((q2 == 0).mean()),
                     mean_abs=float(np.abs(q2).mean()))
            st = row_stats(q2)
            for k, v in zip(("h0_tensor_bits", "kt_tensor_bits", "h0_row_bits", "kt_row_bits", "h0_col_bits", "kt_col_bits"), st):
                d[k] = v
            coded, b = np2lib.width_buckets(q2)
            cnt = np2lib.int4_counts(q2[coded].astype(np.int64), b, np2lib.W_NB)
            d["bucket_static_bits"] = sum(np2lib.h0_bits(c) for c in cnt)
            glob_bucket += cnt
            hist_all += np.bincount(q2.reshape(-1).astype(np.int64) + 7, minlength=15)
        T.append(d)
    with open(os.path.join(out, "tensors.tsv"), "w") as f:
        f.write("\t".join(hdr) + "\n")
        for d in T:
            f.write("\t".join(("%.4f" % d[h] if isinstance(d.get(h), float) else str(d.get(h, ""))) for h in hdr) + "\n")

    # ---- categories
    cats = {}
    for d in T:
        c = cats.setdefault(d["category"], dict(tensors=0, params=0, bytes=0.0, zeros=0.0, int4=0))
        c["tensors"] += 1
        c["params"] += d["params"] if not d["name"].startswith("rope.s") and not d["name"].startswith("rope.c") else 0
        c["bytes"] += d["value_bytes"]
        if d["encoding"] == "int4w":
            c["zeros"] += d["zero_frac"] * d["params"]
            c["int4"] += d["params"]
    head = sum(d["head_bytes"] for d in T)
    total = S["header"] + head + sum(d["value_bytes"] for d in T) + S["termA"] + S["termB"] - S["K"]
    fb = led["file_bytes"]
    print("\n### Ledger by category (file %d B; sum of the lines %.3f B)\n" % (fb, total))
    print("| category | tensors | parameters | coded bytes | share | bits/param | exact zeros |")
    print("|---|---:|---:|---:|---:|---:|---:|")
    lines = []
    for k, c in sorted(cats.items(), key=lambda kv: -kv[1]["bytes"]):
        zf = ("%.1f %%" % (100 * c["zeros"] / c["int4"])) if c["int4"] else ""
        print("| %s | %d | %s | %s | %.2f %% | %.3f | %s |" % (k, c["tensors"], f"{c['params']:,}", f"{c['bytes']:,.1f}", 100 * c["bytes"] / fb,
                                                             8 * c["bytes"] / max(c["params"], 1), zf))
        lines.append((k, c["tensors"], c["params"], c["bytes"]))
    extra = [("tensor names + metadata (597 heads)", head), ("container header", S["header"]),
             ("coder termination, streams A + B", S["termA"] + S["termB"]),
             ("bits-back credit: stream-B bytes carried by the unit order (K)", -S["K"])]
    for k, v in extra:
        print("| %s | | | %s | %.2f %% | | |" % (k, f"{v:,.1f}", 100 * v / fb))
        lines.append((k, 0, 0, v))
    print("| **total** | %d | %s | **%s** | 100 %% | %.3f | |" % (len(T), f"{sum(c['params'] for c in cats.values()):,}", f"{total:,.1f}",
                                                             8 * fb / sum(c["params"] for c in cats.values())))
    with open(os.path.join(out, "categories.tsv"), "w") as f:
        f.write("category\ttensors\tparams\tbytes\n")
        for l in lines:
            f.write("%s\t%d\t%d\t%.3f\n" % l)

    # ---- layers
    print("\n### Ledger by layer (coded value bytes; heads, header and the K credit excluded)\n")
    cols = ["q/k/v/o proj", "gates", "MLP up", "MLP down", "f32 + misc", "row scales"]
    print("| block | type | " + " | ".join(cols) + " | total | params | bits/param |")
    print("|---|---|" + "---:|" * (len(cols) + 3))
    lay = {}
    for d in T:
        m = re.match(r"^blocks\.(\d+)\.", d["name"])
        key = int(m.group(1)) if m else -1
        c = d["category"]
        col = ("row scales" if c.startswith("row scales") else "MLP up" if c.startswith("MLP up") else "MLP down" if c.startswith("MLP down")
               else "gates" if c.startswith("KDA gate") else "q/k/v/o proj" if "projections" in c else "f32 + misc")
        L = lay.setdefault(key, dict(params=0, **{k: 0.0 for k in cols}))
        L[col] += d["value_bytes"]
        if not d["name"].startswith("rope."):
            L["params"] += d["params"]
    with open(os.path.join(out, "layers.tsv"), "w") as f:
        f.write("block\ttype\t" + "\t".join(cols) + "\ttotal\tparams\n")
        for key in sorted(lay):
            L = lay[key]
            tot = sum(L[c] for c in cols)
            typ = "outside blocks" if key < 0 else ("KDA" if kimi[key] else "attention")
            nm = "-" if key < 0 else str(key)
            print("| %s | %s | " % (nm, typ) + " | ".join(f"{L[c]:,.0f}" for c in cols) + " | %s | %s | %.3f |" % (f"{tot:,.0f}", f"{L['params']:,}", 8 * tot / L["params"]))
            f.write("%s\t%s\t" % (nm, typ) + "\t".join("%.1f" % L[c] for c in cols) + "\t%.1f\t%d\n" % (tot, L["params"]))

    # ---- int4 symbol models
    I = [d for d in T if d["encoding"] == "int4w"]
    n = sum(d["params"] for d in I)
    act = sum(d["value_bytes"] for d in I)
    print("\n### int4 symbols: %s weights in %d tensors, %s rows (%d all-zero, %d with max|q|=1, %d with max|q| in 2..3)\n"
          % (f"{n:,}", len(I), f"{sum(d['rows_total'] for d in I):,}", sum(d["rows_zero"] for d in I), sum(d["rows_max1"] for d in I),
             sum(d["rows_max3"] for d in I)))
    models = [
        ("shipped coder (24 width-bucket trees, adaptive, shared by all tensors of a stream) — measured", act * 8),
        ("same contexts, static entropy per bucket and tensor (ideal, no model cost)", sum(d["bucket_static_bits"] for d in I)),
        ("same contexts, static entropy per bucket, one table for all tensors", sum(np2lib.h0_bits(c) for c in glob_bucket)),
        ("order-0, one static table for all tensors", np2lib.h0_bits(hist_all)),
        ("order-0, static table per tensor (no model cost)", sum(d["h0_tensor_bits"] for d in I)),
        ("order-0, adaptive (KT) per tensor", sum(d["kt_tensor_bits"] for d in I)),
        ("order-0, static table per row (no model cost: not realisable)", sum(d["h0_row_bits"] for d in I)),
        ("order-0, adaptive (KT) per row", sum(d["kt_row_bits"] for d in I)),
        ("order-0, static table per column (no model cost: not realisable)", sum(d["h0_col_bits"] for d in I)),
        ("order-0, adaptive (KT) per column", sum(d["kt_col_bits"] for d in I)),
        ("fixed 4 bits per weight", 4.0 * n),
        ("log2(15) bits per weight", np.log2(15) * n),
    ]
    print("| model of the int4 symbols | bytes | bits/weight | vs shipped |")
    print("|---|---:|---:|---:|")
    with open(os.path.join(out, "int4_models.tsv"), "w") as f:
        f.write("model\tbytes\tbits_per_weight\n")
        for k, b in models:
            print("| %s | %s | %.4f | %+.0f |" % (k, f"{b / 8:,.0f}", b / n, b / 8 - act))
            f.write("%s\t%.1f\t%.5f\n" % (k, b / 8, b / n))
    p = hist_all / hist_all.sum()
    print("\nValue histogram of all int4 weights (q = -7..7), per cent: " + " ".join("%.2f" % (100 * x) for x in p))
    print("exact zeros: %.2f %%; |q|=1: %.2f %%; |q|>=5: %.2f %%; |q|=7: %.2f %%" % (100 * p[7], 100 * (p[6] + p[8]),
          100 * (p[:3].sum() + p[12:].sum()), 100 * (p[0] + p[14])))
    non = [d for d in T if d["encoding"] != "int4w" and not d["encoding"].startswith("rope")]
    print("\nNon-int4 payload: %s parameters, %s B coded (%.2f bits/param); of which f32hc %s B / %s params, bf16c row scales %s B / %s params"
          % (f"{sum(d['params'] for d in non):,}", f"{sum(d['value_bytes'] for d in non):,.0f}",
             8 * sum(d["value_bytes"] for d in non) / sum(d["params"] for d in non),
             f"{sum(d['value_bytes'] for d in non if d['encoding'] == 'f32hc'):,.0f}", f"{sum(d['params'] for d in non if d['encoding'] == 'f32hc'):,}",
             f"{sum(d['value_bytes'] for d in non if d['encoding'] == 'bf16c'):,.0f}", f"{sum(d['params'] for d in non if d['encoding'] == 'bf16c'):,}"))
    print("groups carrying the bits-back bytes: %d groups, capacity %.1f bits = K %d B" % (len(S["groups"]), sum(g["bits"] for g in S["groups"]), S["K"]))


if __name__ == "__main__":
    main()
