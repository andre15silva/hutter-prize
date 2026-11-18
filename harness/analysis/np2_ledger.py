#!/usr/bin/env python3
"""Q1: decode an NP2 weight container, re-encode it with the upstream writer (byte-for-byte
check) and attribute every stored byte to a tensor.

  python -I np2_ledger.py <upstream_root> <container> <outdir>

Writes <outdir>/decoded.npz (tensors in file order, the stored unit order),
<outdir>/decoded.raw (FX2TFW01 layout, as `np2_container.py read <c> <out.raw>`),
<outdir>/ledger.json (per tensor: stream, encoding, head/value bytes) and prints the checks.
Pure Python coder: about 5 passes of ~1 min each on one core.
"""
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import np2lib  # noqa: E402


def main() -> None:
    up, path, out = sys.argv[1:4]
    os.makedirs(out, exist_ok=True)
    npc, wc = np2lib.load_upstream(up)
    orig = open(path, "rb").read()
    t = time.time()
    es = npc.read_container(path)
    print("read %s: %d B, %d tensors, tensors sha256 %s (%.0f s)" % (path, len(orig), len(es), npc.tensors_sha(es), time.time() - t), flush=True)
    np2lib.save_npz(es, os.path.join(out, "decoded.npz"))
    npc.write_raw(es, os.path.join(out, "decoded.raw"))

    # 1. the unmodified upstream writer on the decoded tensors
    t = time.time()
    blob, K, perm, _ = np2lib.encode_np2(npc, es, k=True, fw=True)
    same = blob == orig
    print("upstream encode_np(k, fw, np2) on the decoded tensors: %d B, sha256 %s, %s the shipped file (%.0f s)"
          % (len(blob), np2lib.sha256(blob), "BYTE-IDENTICAL to" if same else "DIFFERENT from", time.time() - t), flush=True)
    print("order of the units after re-encoding is %s" % ("unchanged" if all(a.same(b) for a, b in zip(es, perm)) else "CHANGED"))

    # 2. the instrumented writer
    t = time.time()
    blob2, K2, perm2, led = np2lib.encode_np2(npc, es, k=True, fw=True, ledger=True)
    print("instrumented writer: %d B, %s the shipped file (%.0f s)" % (len(blob2), "BYTE-IDENTICAL to" if blob2 == orig else "DIFFERENT from", time.time() - t), flush=True)
    s = led["summary"]
    tot_a = sum(r["head_bytes"] + r["value_bytes"] for r in led["rows"] if r["stream"] == "A")
    tot_b = sum(r["head_bytes"] + r["value_bytes"] for r in led["rows"] if r["stream"] == "B")
    total = s["header"] + tot_a + s["termA"] + tot_b + s["termB"] - s["K"]
    print("ledger: header %d + A tensors %.3f + A termination %.3f + B tensors %.3f + B termination %.3f - carried K %d = %.3f (file %d)"
          % (s["header"], tot_a, s["termA"], tot_b, s["termB"], s["K"], total, len(orig)))
    led["file_bytes"] = len(orig)
    led["sha256"] = np2lib.sha256(orig)
    led["reencode_identical"] = bool(same)
    json.dump(led, open(os.path.join(out, "ledger.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
