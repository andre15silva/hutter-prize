#!/bin/bash
# eval_container.sh <weights> <package dir> <out dir>          (D2 of slot 01: the L0 score of a weight set)
#
# Strict deployed-form cross-entropy of a weight set on a training package, with upstream's own evaluation
# (cmix-neif 2.0 training/tf/3_train/tree/rx3a.py, phase fp32, 0 epochs: int4 weight rows, int8 activations,
# fp32 arithmetic, window 2048, every document of the package), plus container bytes and the proxy against
# the shipped baseline.  Run it INSIDE a GPU job (it submits nothing).  NGPU ranks (default: all visible GPUs).
#
# <weights>      a packed container (NP2 / NP / v3 / v4 / v5), or a decoded raw tensor file (FX2TFW01, what
#                `np2_container.py read <container> <raw>` writes: the interface for modified weights), or a
#                trainer state dict (.tch) of the fp32 phase (EVAL_PHASE=bf16: of the bf16 phase, then the
#                evaluation is the bf16 one and not the deployed form)
# <package dir>  a flat package directory (stage_pkg.sh) or a package root $HP_WORK/pkg/<TAG>; a root is staged
#                into <out dir>/pkg as symbolic links (EVAL_STAGE=copy EVAL_LOCAL=<dir>: copied to <dir>)
# <out dir>      must not hold an earlier evaluation.  Result: <out dir>/eval.json and one line "L0 ..." on stdout
#
# Environment:
#   CONTAINER_BYTES  container size to use for a raw file or a .tch (default: a packed container's file size;
#                    a raw file is packed with upstream's writers when EVAL_PACK=1, about 5 CPU minutes)
#   EVAL_BASELINE    eval.json of the shipped container on the SAME package (default:
#                    $HP_TRAIN/baselines/<n_tokens of the package>.json, written when the shipped container
#                    itself is evaluated; on the full package the published 1.40507 is the fallback)
# Proxy (beehive's records, docs/landscape.md):  dS ~= 0.93 * dCE[bits/token] * N / 8 + 2 * dContainer[B],
# N = 487,298,491 scored positions of the full package.  On a partial package dCE is a sample, flagged in eval.json.
set -euo pipefail
source "$(dirname "$0")/train_env.sh"
W="${1:?weights}"; P="${2:?package dir}"; O="${3:?out dir}"
PHASE="${EVAL_PHASE:-fp32}"
[ -e "$O/result.json" ] && { echo "eval_container: $O already holds a result" >&2; exit 2; }
mkdir -p "$O"; O="$(cd "$O" && pwd)"
if [ -s "$P/ppmd-probs.float16" ] && [ -s "$P/zeilen.dump" ]; then PKGDIR="$(cd "$P" && pwd)"
elif [ "${EVAL_STAGE:-link}" = copy ]; then PKGDIR="${EVAL_LOCAL:?EVAL_LOCAL}"; bash "$HP_GPU_DIR/stage_pkg.sh" "$P" "$PKGDIR" copy
else PKGDIR="$O/pkg"; bash "$HP_GPU_DIR/stage_pkg.sh" "$P" "$PKGDIR" link; fi
hp_train_env "$PKGDIR"
NGPU="${NGPU:-$(nvidia-smi -L 2>/dev/null | grep -c '^GPU' || true)}"; [ "${NGPU:-0}" -ge 1 ] || NGPU=1

MAGIC="$(head -c 8 "$W" | tr -d '\0')"
BYTES="${CONTAINER_BYTES:-}"; KIND=container
case "$MAGIC" in
  FX2TFW01) KIND=raw
    if [ -z "$BYTES" ] && [ "${EVAL_PACK:-0}" = 1 ]; then
      "$HP_PY" "$HP_GPU_DIR/pack_raw.py" "$W" "$O/packed.np2.c5" "$O" | tee "$O/pack.log"
      BYTES="$(stat -c%s "$O/packed.np2.c5")"
    fi ;;
  FX2TFW*) [ -n "$BYTES" ] || BYTES="$(stat -c%s "$W")" ;;
  PK*) KIND=tch ;;
  *) echo "eval_container: $W: unknown format" >&2; exit 2 ;;
esac
if [ "$KIND" = tch ]; then INIT="$(cd "$(dirname "$W")" && pwd)/$(basename "$W")"
else
  [ "$PHASE" = fp32 ] || { echo "eval_container: EVAL_PHASE=$PHASE needs a .tch" >&2; exit 2; }
  bash "$HP_GPU_DIR/convert_weights.sh" "$W" "$O/state" > "$O/convert.log" 2>&1 || { tail -5 "$O/convert.log" >&2; exit 1; }
  INIT="$O/state/strict.tch"
fi
"$HP_PY" "$HP_GPU_DIR/mkcfg.py" "$HP_T3/chain/00_start_arch.json" "$O/cfg.json" \
  'c["overrides"]["window_size"]=2048; c["eval"]=True; c["epochs"]=0; c["init_strict"]=True; c["name"]="l0_eval"; c["phase"]="'"$PHASE"'"; c["init"]="'"$INIT"'"; c["out"]="'"$O"'"'
T0=$(date +%s)
bash "$HP_GPU_DIR/trun.sh" "$NGPU" rx3a.py "$O/cfg.json" > "$O/eval.log" 2>&1 || { tail -30 "$O/eval.log" >&2; echo "eval_container: evaluation failed, see $O/eval.log" >&2; exit 1; }
WSHA="$(sha256sum < "$W" | cut -c1-64)"
"$HP_PY" - "$O" "$W" "$WSHA" "$KIND" "${BYTES:-}" "$PKGDIR" "$PHASE" "$NGPU" "$(( $(date +%s) - T0 ))" "${EVAL_BASELINE:-}" <<'PY'
import json, os, sys
o, w, wsha, kind, nbytes, pkg, phase, ngpu, wall, basefile = sys.argv[1:11]
E = os.environ
r = json.load(open(os.path.join(o, "result.json")))["evals"][-1]
ntok = os.path.getsize(os.path.join(pkg, "ppmd-bytes.uint8"))
full = ntok == int(E["HP_FULL_NTOKENS"]) and r["n_scored"] == int(E["HP_BASE_NSCORED"])
res = {"weights": w, "weights_sha256": wsha, "kind": kind, "phase": phase, "bits_per_tok": r["bits_per_tok"],
       "nats_per_tok": r["nats_per_tok"], "n_scored": r["n_scored"], "eval_s": r.get("eval_s"), "ngpu": int(ngpu),
       "wall_s": int(wall), "package": pkg, "package_n_tokens": ntok, "package_is_full": full,
       "container_bytes": int(nbytes) if nbytes else None}
bdir = os.path.join(E["HP_TRAIN"], "baselines")
is_base = wsha == E["HP_BASE_CONTAINER_SHA256"] and phase == "fp32"
if is_base:
    os.makedirs(bdir, exist_ok=True)
    json.dump(res, open(os.path.join(bdir, "%d.json" % ntok), "w"), indent=1)
basefile = basefile or os.path.join(bdir, "%d.json" % ntok)
base = None
if os.path.exists(basefile):
    b = json.load(open(basefile))
    if b["n_scored"] == r["n_scored"] and b["package_n_tokens"] == ntok:
        base = {"bits_per_tok": b["bits_per_tok"], "source": basefile}
if base is None and full:
    base = {"bits_per_tok": float(E["HP_BASE_BITS"]), "source": "published (chain/results/fp32.json)"}
res["baseline"] = base
if base is not None and phase == "fp32":
    N = int(E["HP_BASE_NSCORED"])
    d_ce = r["bits_per_tok"] - base["bits_per_tok"]
    res["d_bits_per_tok"] = d_ce
    res["dS_ce_term"] = 0.93 * d_ce * N / 8
    if res["container_bytes"] is not None:
        res["dS_container_term"] = 2 * (res["container_bytes"] - int(E["HP_BASE_CONTAINER_BYTES"]))
        res["dS_proxy"] = res["dS_ce_term"] + res["dS_container_term"]
    if not full:
        res["note"] = "partial package: dCE is a sample of %d positions, extrapolated to N = %d" % (r["n_scored"], N)
json.dump(res, open(os.path.join(o, "eval.json"), "w"), indent=1)
f = lambda k: "n/a" if res.get(k) is None else ("%.1f" % res[k])
print("L0 bits_per_tok=%.6f n_scored=%d container_bytes=%s dS_ce=%s dS_container=%s dS_proxy=%s full=%s phase=%s"
      % (res["bits_per_tok"], res["n_scored"], res["container_bytes"], f("dS_ce_term"), f("dS_container_term"),
         f("dS_proxy"), full, phase))
PY
