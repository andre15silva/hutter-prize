"""Slot 97: exact archive bytes of a candidate comp9 whose payload equals a reference run's payload.

archive9 = decoder | weight container | payload | u32 payload_size | u32 container_size, where the decoder is the
packed comp9 program cut after its decompressor part (stub + packed stream up to dec_clen; the cut header at file
offset 120 carries the packed length and the image cut, as the -e path writes them; layout as in Lanning's
research/early_decode.py and slot 11's progsize.py).  The payload of the reference archive is reused: valid when the
candidate decodes the same model (identical weights) and the coder is unchanged.
usage: reassemble.py <reference archive9> <candidate comp9> <out archive9>  -> JSON on stdout
"""
import hashlib
import json
import struct
import sys
from pathlib import Path


def split_compressor(comp):
    hints, order, model_size = struct.unpack_from("<III", comp, len(comp) - 12)
    size = len(comp) - 12 - hints - order - model_size
    if size <= 144 or model_size == 0 or comp[:4] != b"\x7fELF":
        raise ValueError("unexpected compressor format")
    offset, length, _, image_size, cut, packed_cut = struct.unpack_from("<6I", comp, 120)
    if not (offset and packed_cut and offset + length == size and packed_cut <= length and 0 < cut < image_size):
        raise ValueError("unexpected packed code layout")
    decoder = bytearray(comp[:offset + packed_cut])
    struct.pack_into("<II", decoder, 124, packed_cut, cut)
    model = comp[size + hints + order:-12]
    return bytes(decoder), model, dict(program=size, hints=hints, order=order, container=model_size,
                                        decoder=len(decoder))


def main():
    ref = Path(sys.argv[1]).read_bytes()
    comp = Path(sys.argv[2]).read_bytes()
    payload_size, weights_size = struct.unpack_from("<II", ref, len(ref) - 8)
    start = len(ref) - 8 - payload_size
    ref_decoder = start - weights_size
    payload = ref[start:-8]
    decoder, model, parts = split_compressor(comp)
    out = decoder + model + payload + struct.pack("<II", len(payload), len(model))
    Path(sys.argv[3]).write_bytes(out)
    print(json.dumps(dict(reference_archive=len(ref), reference_decoder=ref_decoder, reference_container=weights_size,
                          payload=payload_size, comp9=len(comp), **{"comp9_" + k: v for k, v in parts.items()},
                          archive=len(out), archive_sha256=hashlib.sha256(out).hexdigest(),
                          S=len(comp) + len(out)), indent=1))


if __name__ == "__main__":
    main()
