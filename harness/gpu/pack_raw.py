#!/usr/bin/env python3
"""pack_raw.py <raw tensor file (FX2TFW01, container tensors)> <out container> [<work dir>]

Packs a decoded weight set into the shipped container format with upstream's own writers, to get the exact
container size of a modified weight set:  raw -> v5 (weights_compress_v3.write_tensor_file_v5, lossless)
-> NP2 (`np2_container.py np <v5> <out> k fw np2 dead`, the options of the shipped container; it checks itself
by reading the result back).  CPU, pure Python, about 5 minutes on one core.  The raw file must hold the tensors
of a container (`*.weight.q` int8, `*.weight.scale` bf16 bits, activation scales, f32 tensors, rope.*, config.*),
i.e. what `np2_container.py read <container> <raw>` writes.  Prints "PACKED <bytes> <sha256>".
"""
import hashlib
import os
import subprocess
import sys

T3 = os.environ.get("HP_T3") or os.path.join(os.environ["HP_TRAIN"], "3_train")
sys.path.insert(0, os.path.join(T3, "export", "np2"))
import np2_container as np2  # noqa: E402  (numpy only; brings weights_compress_v3 as np2.wc)

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

raw, out = sys.argv[1], sys.argv[2]
work = sys.argv[3] if len(sys.argv) > 3 else os.path.dirname(os.path.abspath(out))
os.makedirs(work, exist_ok=True)
v5 = os.path.join(work, os.path.basename(out) + ".v5.c5")


def read_raw(path):
    import struct
    import numpy as np
    dts = {0: np.int8, 1: np.uint16, 2: np.float32, 3: np.int32}
    ents = []
    with open(path, "rb") as f:
        assert f.read(8) == b"FX2TFW01", "not a raw tensor file"
        (n,) = struct.unpack("<I", f.read(4))
        for _ in range(n):
            (ln,) = struct.unpack("<I", f.read(4))
            name = f.read(ln).decode()
            (code,) = struct.unpack("<B", f.read(1))
            (nd,) = struct.unpack("<I", f.read(4))
            shape = struct.unpack("<%dI" % nd, f.read(4 * nd))
            dt = np.dtype(dts[code])
            cnt = int(np.prod(shape, dtype=np.int64)) if nd else 1
            ents.append((name, code, np.frombuffer(f.read(cnt * dt.itemsize), dtype=dt).reshape(shape).copy()))
        assert f.read(1) == b""
    return ents


ents = read_raw(raw)
np2.wc.write_tensor_file_v5(v5, ents, k=False)
print("pack_raw: v5 %d B (%d tensors)" % (os.path.getsize(v5), len(ents)), flush=True)
if os.path.exists(out):
    os.remove(out)
subprocess.run([sys.executable, os.path.join(T3, "export", "np2", "np2_container.py"), "np", v5, out,
                "k", "fw", "np2", "dead"], check=True)
b = open(out, "rb").read()
print("PACKED %d %s" % (len(b), hashlib.sha256(b).hexdigest()), flush=True)
