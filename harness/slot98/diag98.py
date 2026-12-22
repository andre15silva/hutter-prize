#!/usr/bin/env python3
"""diag98.py (slot 98): where do the NP2 bytes of a gate variant go?
  full_codes : shipped container, only the gate codes of the variant (shipped scales; same shapes only)
  full_scales: shipped container, only the gate scales of the variant
  gates_only : a plain v5 stream holding only the 96 gate tensors (q + scale) of the variant, in file order
usage: diag98.py <variants.npz> <v5.c5> <out.jsonl> <variant> [...]"""
import json, sys, time
import numpy as np
sys.argv_saved = list(sys.argv)
Zp, v5, outp = sys.argv[1:4]
vs = sys.argv[4:]
sys.argv = [sys.argv[0], Zp, v5, "/dev/null"]   # bytes98 runs no variant with an empty list
import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bytes98 as B  # noqa: E402
np2w, wc, Z, GN = B.np2w, B.wc, B.Z, B.GN


def enc_full(es):
    gs = B.np_groups_98(es, True, True)
    return len(B.np2w.encode_np(es, True, gs, True)[0])


with open(outp, "a") as fo:
    for v in vs:
        t0 = time.time()
        r = {"variant": v}
        es0 = B.load()
        np2w.zero_dead_key_dims(es0, True)
        if v.startswith("ctl") or v == "base":
            for mode in ("full_codes", "full_scales"):
                es = [np2w.Ent(e.name, e.code, e.a) for e in es0]
                if v != "base":
                    for n in GN:
                        for side, k, ks in (("up", "qU", "sbU"), ("down", "qD", "sbD")):
                            iq = np2w.find_t(es, n + ".%s.weight.q" % side)
                            isc = np2w.find_t(es, n + ".%s.weight.scale" % side)
                            if mode == "full_codes":
                                es[iq].a = Z["%s|%s|%s" % (v, n, k)].astype(np.int8)
                            else:
                                sb = Z["%s|%s|%s" % (v, n, ks)].astype(np.uint16)
                                z = sb == 0
                                sb[z] = es[isc].a.reshape(-1)[z]
                                es[isc].a = sb.reshape(es[isc].a.shape)
                r[mode] = enc_full(es)
        es = [np2w.Ent(e.name, e.code, e.a) for e in es0]
        if v != "base":
            B.substitute(es, v)
        keep = [e for e in es if any(e.name.startswith(n + ".") and (".weight." in e.name or ".tri." in e.name)
                                     for n in GN)]
        r["gates_only_tensors"] = len(keep)
        r["gates_only"] = len(np2w.encode_plain(keep, True))
        r["sec"] = round(time.time() - t0, 1)
        fo.write(json.dumps(r) + "\n")
        fo.flush()
        print(json.dumps(r), flush=True)
