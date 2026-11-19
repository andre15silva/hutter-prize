// gram_mask: run the leader's own grammar automaton (cmix-neif-2.0 src/run_mode.h, GPL-3.0) over a
// slice of the coder stream and write, per stream byte, the id of the allowed-value mask that holds
// *before* the byte is seen, plus the allow/forced tables. Slot 11 (canonical-token masking).
//
//   gram_mask <dictionary> <coder_stream> <start> <n> <out_prefix>
// out_prefix.mask.u8   n bytes: mask id per stream position start..start+n-1
// out_prefix.allow.u8  N_MASK*256: allow_[m][byte value] (stream byte domain)
// out_prefix.forced.i8 N_MASK*256: forced_[m][partial-byte node]
// stderr: violations (actual byte not allowed) and their first positions.
#define private public
#include "src/run_mode.h"
#undef private
#include <cstdio>
#include <cstdlib>
#include <vector>
#include <string>

int main(int argc, char** argv) {
  if (argc < 6) { fprintf(stderr, "usage\n"); return 2; }
  FILE* d = fopen(argv[1], "rb");
  FILE* s = fopen(argv[2], "rb");
  if (!d || !s) { perror("open"); return 1; }
  const long long start = atoll(argv[3]), n = atoll(argv[4]);
  fseek(s, 0, SEEK_END);
  const long long len = ftell(s);
  static run_mode::Gram g;   // large tables: static
  g.Init(d, (unsigned long long)len, 0);
  if (!g.active()) { fprintf(stderr, "gram not active\n"); return 1; }
  g.Reset();
  std::vector<unsigned char> buf(n), out(n);
  fseek(s, start, SEEK_SET);
  if ((long long)fread(buf.data(), 1, n, s) != n) { fprintf(stderr, "short read\n"); return 1; }
  long long viol = 0, nonstart = 0;
  long long per_mask[256] = {0}, viol_mask[256] = {0};
  for (long long i = 0; i < n; ++i) {
    const int m = g.mask_;
    out[i] = (unsigned char)m;
    const int c = buf[i];
    ++per_mask[m];
    if (!g.allow_[m][c]) {
      ++viol; ++viol_mask[m];
      if (viol <= 20) fprintf(stderr, "violation at %lld (+%lld) mask %d byte 0x%02x\n", start + i, i, m, c);
    }
    if (m != run_mode::M_START) ++nonstart;
    g.NextByte((unsigned)c);
  }
  std::string p = argv[5];
  FILE* f = fopen((p + ".mask.u8").c_str(), "wb"); fwrite(out.data(), 1, n, f); fclose(f);
  f = fopen((p + ".allow.u8").c_str(), "wb"); fwrite(g.allow_, 1, sizeof g.allow_, f); fclose(f);
  f = fopen((p + ".forced.i8").c_str(), "wb"); fwrite(g.forced_, 1, sizeof g.forced_, f); fclose(f);
  printf("n=%lld violations=%lld nonstart=%lld N_MASK=%d\n", n, viol, nonstart, (int)run_mode::N_MASK);
  for (int m = 0; m < run_mode::N_MASK; ++m) {
    int na = 0;
    for (int b = 0; b < 256; ++b) na += g.allow_[m][b];
    if (per_mask[m]) printf("mask %2d allowed %3d positions %lld violations %lld\n", m, na, per_mask[m], viol_mask[m]);
  }
  return 0;
}
