#!/usr/bin/env python3
"""weights_to_tch.py: any weight container of the cmix-neif transformer -> trainer state dicts.

    weights_to_tch.py --container <file> --cfg <cfg.json> --strict <out_fp32.tch>
                      [--warm <out_bf16.tch>] [--wiederbelebe] [--sentinel-null]
                      [--qrow <out.npz>] [--report <json>]

A thin front end of upstream's training/tf/3_train/container_to_tch.py (cmix-neif 2.0), which does all the
work and all the checks (the integer check: the model's own quantizers give back the container's integers).
Upstream's script reads container formats v3/v4/v5 only. The shipped container of cmix-neif 2.0 is format
NP2, so this front end replaces the *reader* and nothing else. Accepted inputs, by magic:

    FX2TFWP5 / FX2TFWN5   NP2 / NP container        -> upstream export/np2/np2_container.py read_container()
    FX2TFWC3 / C4 / C5    v3 / v4 / v5 container    -> upstream export/export4/weights_compress_v3.py (unchanged path)
    FX2TFW01              decoded tensors, raw      -> the layout `np2_container.py read <c> <raw>` writes
                                                       (name, dtype code, shape, bytes per tensor, file order)

The raw form is the interface for modified weight sets (slot 03): decode a container with
`np2_container.py read <container> <raw>`, change tensors, evaluate the raw file.

Needs the environment of the trainer (harness/gpu/train_env.sh: TFT_TREE, TFT_GEOMETRY, PK_*), no GPU.
The NP2 decode is pure Python: a few minutes on one core.
"""
import hashlib
import os
import struct
import sys

T3 = os.environ.get("HP_T3") or os.path.join(os.environ["HP_TRAIN"], "3_train")
sys.path.insert(0, T3)
sys.path.insert(0, os.path.join(T3, "export", "np2"))

import numpy as np  # noqa: E402

import container_to_tch as c2t  # noqa: E402  (puts tree/, export4/ and TFT_TREE on sys.path)
import np2_container as np2  # noqa: E402

wc = c2t.wc
_DTYPES = {0: np.int8, 1: np.uint16, 2: np.float32, 3: np.int32}   # pysrc.export_weights dtype codes
_V345 = wc.read_tensor_file_v3


def read_raw(path):
    """FX2TFW01 as written by np2_container.write_raw (and pysrc.export_weights.write_tensor_file)"""
    out = {}
    with open(path, "rb") as f:
        assert f.read(8) == b"FX2TFW01"
        (n,) = struct.unpack("<I", f.read(4))
        for _ in range(n):
            (ln,) = struct.unpack("<I", f.read(4))
            name = f.read(ln).decode()
            (code,) = struct.unpack("<B", f.read(1))
            (nd,) = struct.unpack("<I", f.read(4))
            shape = struct.unpack("<%dI" % nd, f.read(4 * nd))
            dt = np.dtype(_DTYPES[code])
            cnt = int(np.prod(shape, dtype=np.int64)) if nd else 1
            a = np.frombuffer(f.read(cnt * dt.itemsize), dtype=dt).reshape(shape).copy()
            assert name not in out, name
            out[name] = (code, a)
        assert f.read(1) == b"", "trailing bytes in %s" % path
    return out


def read_any(path):
    magic = open(path, "rb").read(8)
    if magic in (np2.MAGIC_NP, np2.MAGIC_NP2):
        es = np2.read_container(path)
        kind = "NP2" if magic == np2.MAGIC_NP2 else "NP"
        t = {e.name: (e.code, e.a) for e in es}
        assert len(t) == len(es), "duplicate tensor names"
    elif magic in (wc.MAGIC_V3, wc.MAGIC_V4, wc.MAGIC_V5):
        t = _V345(path)
        kind = {wc.MAGIC_V3: "v3", wc.MAGIC_V4: "v4", wc.MAGIC_V5: "v5"}[magic]
    elif magic == b"FX2TFW01":
        t = read_raw(path)
        kind = "raw"
    else:
        raise SystemExit("weights_to_tch: %s: unknown magic %r" % (path, magic))
    sha = np2.tensors_sha(np2.ents_of(t))
    print("weights_to_tch: %s: format %s, %d B, file sha256 %s, %d tensors, tensors sha256 %s"
          % (path, kind, os.path.getsize(path), hashlib.sha256(open(path, "rb").read()).hexdigest(), len(t), sha),
          flush=True)
    return t


if __name__ == "__main__":
    wc.read_tensor_file_v3 = read_any     # the only change: container_to_tch.main() reads through read_any
    c2t.main()
    sys.stdout.flush()
    os._exit(0)
