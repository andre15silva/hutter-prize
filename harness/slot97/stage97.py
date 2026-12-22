"""Slot 97 (a): install Lanning's chained row-predicted rANS weight reader into OUR loader, behind -DHP97_RANS=1.

Same edits as research/ans/stage_hybrid.py of thomas-lanning/cmix-neif-2.0 @ 488c3b2 (GPL-3.0), except:
  * every change is guarded by `#if HP97_RANS` (off = the c94d7a2 reader, byte for byte the same code path);
  * the container fingerprint is not edited: our tree takes it from -DFX_WEIGHTS_FNV (ltbuild computes it over the
    container it embeds), so transformer.h / weights_io.h stay untouched.
Usage: python3 stage97.py <compressor dir>   (edits src/tf1/weights_io_compressed.cpp, copies the two headers)
"""
import shutil
import sys
from pathlib import Path


def once(text, before, after):
    if text.count(before) != 1:
        raise ValueError(f"source differs at {before[:60]!r}")
    return text.replace(before, after, 1)


def install(root):
    reader = root / "src/tf1/weights_io_compressed.cpp"
    t = reader.read_text()
    if "HP97_RANS" in t:
        raise SystemExit("already staged")
    t = once(t, '#include "weights_io.h"\n',
             '#include "weights_io.h"\n#if HP97_RANS   // slot 97: chained row-predicted rANS matrices (Lanning)\n'
             '#include "residual_matrix.h"\n#endif\n')
    t = once(t, "  const uint32_t nA = r.u32(), lenA = r.u32(), K = r.u32();\n", """#if HP97_RANS
  // slot 97: header n, nA, K, lenA, extra; the extra section (behind stream A) is the
  // matrix directory (u16 count, then gap/mode byte pairs) and one rANS stream for all
  // external INT4W matrices; the rest of the file is stream B as before
  const uint32_t nA = r.u32(), K = r.u32(), lenA = r.u32(), extra = r.u32();
  r.need(size_t(lenA) + extra);
  Reader section{r.p + lenA, extra, path};
  uint16_t count_external;
  section.read(&count_external, sizeof(count_external));
  section.need(2 * size_t(count_external) + 4);
  const uint8_t* directory = section.p;
  const uint8_t* after_directory = directory + 2 * count_external;
  uint32_t next_external = count_external ? directory[0] : nA;
  matrix_ans::Reader chain(after_directory, section.left - 2 * count_external);
  const size_t tail_offset = size_t(lenA) + extra;
#else
  const uint32_t nA = r.u32(), lenA = r.u32(), K = r.u32();
  const size_t tail_offset = lenA;
#endif
""")
    t = once(t, "(r.left - lenA)", "(r.left - tail_offset)")
    t = once(t, "r.p + lenA, r.left - lenA", "r.p + tail_offset, r.left - tail_offset")
    t = once(t, "  int decode_cbit(CountNode* n, uint32_t limit) {", """#if HP97_RANS
  static void observe(CountNode* n, unsigned bit, uint32_t limit) {
    if (bit) ++n->n1; else ++n->n0;
    if (uint32_t(n->n0) + n->n1 > limit) {
      n->n0 = std::max(1u, unsigned(n->n0) >> 1);
      n->n1 = std::max(1u, unsigned(n->n1) >> 1);
    }
  }
#endif
  int decode_cbit(CountNode* n, uint32_t limit) {""")
    t = once(t, "        uint64_t* cs =", """#if HP97_RANS
        bool external = false;
        if (i == next_external) {
          if (directory == after_directory || directory[1] >= 48 || t.ndim != 2) msg_stop(235);
          matrix_ans::selected_pass(out, rows, cols, directory[1], chain);
          directory += 2;
          next_external = directory == after_directory ? nA : i + directory[0];
          external = true;
        }
#endif
        uint64_t* cs =""")
    t = once(t, "          if (dec.decode_cbit(&m->zrow, CNT_LIMIT_ZROW)) continue;\n", """#if HP97_RANS
          if (external) {
            bool zero = std::all_of(row, row + cols, [](int8_t value) { return value == 0; });
            BinDecoder::observe(&m->zrow, zero, CNT_LIMIT_ZROW);
            if (zero) continue;
          } else
#endif
          if (dec.decode_cbit(&m->zrow, CNT_LIMIT_ZROW)) continue;
""")
    t = once(t, "            int v = int(dec.decode_ctree(&m->cint4w[b * 16], 4, CNT_LIMIT_INT4W)) - 7;\n", """#if HP97_RANS
            CountNode* nodes = &m->cint4w[b * 16];
            int v;
            if (external) {
              v = row[k];
              unsigned node = 1;
              for (int shift = 3; shift >= 0; --shift) {
                unsigned bit = (unsigned(v + 7) >> shift) & 1u;
                BinDecoder::observe(&nodes[node], bit, CNT_LIMIT_INT4W);
                node = node * 2 + bit;
              }
            } else v = int(dec.decode_ctree(nodes, 4, CNT_LIMIT_INT4W)) - 7;
#else
            int v = int(dec.decode_ctree(&m->cint4w[b * 16], 4, CNT_LIMIT_INT4W)) - 7;
#endif
""")
    t = once(t, "  if (n_cn != size_t(kNamenN)", """#if HP97_RANS
  if (directory != after_directory) msg_stop(235);
  chain.finish();
#endif
  if (n_cn != size_t(kNamenN)""")
    reader.write_text(t)
    here = Path(__file__).resolve().parent / "lanning"
    for h in ("adaptive_matrix.h", "residual_matrix.h"):
        shutil.copyfile(here / h, reader.parent / h)


if __name__ == "__main__":
    install(Path(sys.argv[1]))
