"""Slot 97 (b): zero-coverage functions of the release image.

Inputs: the instrumented build's linker map (-finstrument-functions-after-inlining, so its out-of-line functions are
those of the release build), the coverage files of a prefix encode and a prefix decode (8-byte first-entry
addresses, cov_rt.c), and the release build's linker map.  Functions are matched by input-section symbol.
Output: per release function: size, part (decoder part = below .encoder_only, counts in comp9 AND archive9;
.encoder_only counts in comp9 only), entered by enc / dec.  Totals of the never-entered code and a packed estimate
at the decoder part's measured pack ratio (dec_clen / Nd).
usage: cov_analyze.py <instr map> <enc cov> <dec cov> <release map> <release comp9> <out tsv>
"""
import bisect
import re
import struct
import sys

sys.path.insert(0, __file__.rsplit('/', 1)[0])
from dead_text import read_map  # noqa: E402  (cut_dpath's lld map reader)

RX = re.compile(r'\((\.text(?:\.unlikely|\.hot|\.startup|\.exit)?\.([^)]+))\)$')


def code_sections(mp):
    out_sec, in_sec, _ = read_map(mp)
    enc = out_sec['.encoder_only']
    rows = []
    for vma, size, name in in_sec:
        m = RX.search(name)
        if m and size:
            rows.append((vma, size, m.group(2), name))
    rows.sort()
    return enc, rows


def covered(rows, path):
    starts = [r[0] for r in rows]
    names = set()
    data = open(path, 'rb').read()
    miss = 0
    for (a,) in struct.iter_unpack('<Q', data[:len(data) // 8 * 8]):
        i = bisect.bisect_right(starts, a) - 1
        if i >= 0 and a < rows[i][0] + rows[i][1]:
            names.add(rows[i][2])
        else:
            miss += 1
    return names, len(data) // 8, miss


def main():
    imap, enc_cov, dec_cov, rmap, rcomp, out = sys.argv[1:7]
    _, irows = code_sections(imap)
    inames = {r[2] for r in irows}
    ce, ne, me = covered(irows, enc_cov)
    cd, nd, md = covered(irows, dec_cov)
    print(f'instrumented build: {len(irows):,} code sections; enc entered {len(ce):,} ({ne:,} records, {me} outside), '
          f'dec entered {len(cd):,} ({nd:,} records, {md} outside)')
    (elo, esz), rrows = code_sections(rmap)
    comp = open(rcomp, 'rb').read()
    _, _, _, _, Nd, dclen = struct.unpack('<6I', comp[120:144])
    ratio = dclen / Nd
    tot = dict()
    with open(out, 'w') as fo:
        fo.write('size\tpart\tenc\tdec\tin_instr\tsymbol\n')
        for vma, size, sym, name in sorted(rrows, key=lambda r: -r[1]):
            part = 'enc_only' if elo <= vma < elo + esz else 'dec_part'
            e, d, known = sym in ce, sym in cd, sym in inames
            key = (part, e, d, known)
            tot[key] = tot.get(key, 0) + size
            fo.write(f'{size}\t{part}\t{int(e)}\t{int(d)}\t{int(known)}\t{sym}\n')
    print(f'release: .encoder_only {esz:,} B; decoder part pack ratio dec_clen/Nd = {dclen:,}/{Nd:,} = {ratio:.3f}')
    for k in sorted(tot):
        print(f'  part={k[0]:8s} enc={int(k[1])} dec={int(k[2])} in_instr={int(k[3])}: {tot[k]:9,d} B')
    dead_dec = sum(v for k, v in tot.items() if k[0] == 'dec_part' and not k[1] and not k[2] and k[3])
    dec_only_unused = sum(v for k, v in tot.items() if k[0] == 'dec_part' and k[1] and not k[2] and k[3])
    dead_enc = sum(v for k, v in tot.items() if k[0] == 'enc_only' and not k[1] and k[3])
    print(f'never entered (enc nor dec), decoder part: {dead_dec:,} B unpacked ~ {dead_dec * ratio:,.0f} B packed '
          f'-> ceiling dS ~ {2 * dead_dec * ratio:,.0f} B (counts in comp9 and archive9)')
    print(f'never entered, .encoder_only: {dead_enc:,} B ~ {dead_enc * ratio:,.0f} B packed (comp9 only)')
    print(f'entered by enc only, decoder part: {dec_only_unused:,} B ~ {dec_only_unused * ratio:,.0f} B packed '
          f'(statically reachable from the decoder entry, so not movable to .encoder_only)')


if __name__ == '__main__':
    main()
