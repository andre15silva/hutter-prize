"""fx2raw.py: read / write the FX2TFW01 tensor file (pysrc.export_weights.write_tensor_file layout, also what
`np2_container.py read <c> <raw>` writes): magic, u32 n, per tensor u32 len(name) name u8 dtype u32 ndim u32 dims
data.  dtype codes 0 int8, 1 bf16 bits (uint16), 2 float32, 3 int32.  numpy only."""
import struct

import numpy as np

DTYPES = {0: np.int8, 1: np.uint16, 2: np.float32, 3: np.int32}


def read(path):
    """list of (name, code, array) in file order"""
    out = []
    with open(path, "rb") as f:
        assert f.read(8) == b"FX2TFW01", "%s: not an FX2TFW01 file" % path
        (n,) = struct.unpack("<I", f.read(4))
        for _ in range(n):
            (ln,) = struct.unpack("<I", f.read(4))
            name = f.read(ln).decode()
            (code,) = struct.unpack("<B", f.read(1))
            (nd,) = struct.unpack("<I", f.read(4))
            shape = struct.unpack("<%dI" % nd, f.read(4 * nd))
            dt = np.dtype(DTYPES[code])
            cnt = int(np.prod(shape, dtype=np.int64)) if nd else 1
            out.append((name, code, np.frombuffer(f.read(cnt * dt.itemsize), dtype=dt).reshape(shape).copy()))
        assert f.read(1) == b"", "trailing bytes in %s" % path
    return out


def write(ents, path):
    with open(path, "wb") as f:
        f.write(b"FX2TFW01" + struct.pack("<I", len(ents)))
        for name, code, a in ents:
            a = np.ascontiguousarray(a)
            assert a.dtype == np.dtype(DTYPES[code]), (name, a.dtype, code)
            nm = name.encode()
            f.write(struct.pack("<I", len(nm)) + nm + bytes([code]))
            f.write(struct.pack("<I", a.ndim) + struct.pack("<%dI" % a.ndim, *a.shape))
            f.write(a.tobytes())
