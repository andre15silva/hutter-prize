#!/usr/bin/env python3
"""Slot 11 family C: exact program bytes of a packed comp9 (cmix-neif-2.0 layout).
comp9 = packed program | comp_hints | comp_order | weights | header (3 x i32 sizes).
The decompressor written into archive9 is the packed program cut after the decoder part:
payload_off + dec_clen (cut header, six u32 at file offset 120)."""
import struct, sys
for p in sys.argv[1:]:
    b = open(p, 'rb').read()
    h, o, w = struct.unpack('<3i', b[-12:])
    prog = len(b) - 12 - h - o - w
    off, clen, dlen, ilen, nd, dclen = struct.unpack('<6I', b[120:144])
    dec = off + dclen
    print('%s comp9=%d program=%d hints=%d order=%d weights=%d | stub+payload: off=%d comp_len=%d image=%d Nd=%d dec_clen=%d -> decompressor=%d  S_programs=%d'
          % (p, len(b), prog, h, o, w, off, clen, ilen, nd, dclen, dec, prog + dec))
