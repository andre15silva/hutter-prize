// row_ce: cross-entropy of the transformer's primary head on fed rows of a training package,
// on the CPU, with the inference engine of the entry (deployed numerics: int4 weights, int8
// activations), the true PPMd priors, side channels and inserted rows.
//
// Written for slot 03 against the public interface of the cmix-neif-2.0 engine
// (src/tf1/opt/model_opt.h, GPL-3.0-only; this file is GPL-3.0-only).  The idea of replaying
// dump rows through the engine is also used by research/quant/replay.cpp of
// thomas-lanning/cmix-neif-2.0; this is an independent implementation with its own fixture.
//
//   row_ce <weights.c5> <fixture.bin> [<per-document.tsv>]
//
// Fixture (row_fixture.py): "HP03ROW1" then rows of 424 B:
//   u8 tok, prev1, prev2, match_byte, match_class, target, score, reset; u16 prior[208]
// reset 1 = context restart (begin_article), 2 = first row of the scored document behind a
// prefix (no restart).  A scored row adds -log2 p(target).
#include "src/tf1/opt/model_opt.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>

using namespace fx2::opt;

struct Row {
  uint8_t token, prev1, prev2, match, match_class, target, score, reset;
  uint16_t prior[208];
};
static_assert(sizeof(Row) == 424, "fixture row layout");

int main(int argc, char** argv) {
  if (argc < 3) { std::fprintf(stderr, "usage: row_ce <weights> <fixture> [per-doc.tsv]\n"); return 2; }
  FILE* f = std::fopen(argv[2], "rb");
  char magic[8];
  if (!f || std::fread(magic, 1, 8, f) != 8 || std::memcmp(magic, "HP03ROW1", 8)) { std::fprintf(stderr, "bad fixture\n"); return 2; }
  FILE* pd = argc > 3 ? std::fopen(argv[3], "w") : nullptr;
  // slot 62: optional per-scored-row bits (float32) for a row-by-row comparison with the GPU strict path
  FILE* pr = std::getenv("ROWBITS") ? std::fopen(std::getenv("ROWBITS"), "wb") : nullptr;
  TransformerOpt model(argv[1], AttnKind::KVI8);
  alignas(64) float probs[224];
  const long edge[3] = {256, 1024, 2048};
  double bits[4] = {0, 0, 0, 0};
  long cnt[4] = {0, 0, 0, 0};
  long rows = 0, docs = 0, pos = 0;
  double dbits = 0; long dcnt = 0;
  bool own = false;
  Row r;
  while (std::fread(&r, 1, sizeof(r), f) == sizeof(r)) {
    if (r.reset == 1) {
      if (pd && docs) std::fprintf(pd, "%ld\t%ld\t%.6f\n", docs - 1, dcnt, dbits);
      model.begin_article();
      docs++; dbits = 0; dcnt = 0; pos = 0; own = true;
      // with a prefix the document's own rows start at the row marked 2
    }
    if (r.reset == 2) pos = 0;
    fx2::PaketChannels ch{r.prev1, r.prev2, r.match, r.match_class};
    model.set_gelesen(r.score != 0);
    model.step(r.token, r.prior, probs, ch);
    if (r.score) {
      double p = std::max(double(probs[r.target]), 3e-8);
      double b = -std::log2(p);
      int c = pos < edge[0] ? 0 : (pos < edge[1] ? 1 : (pos < edge[2] ? 2 : 3));
      bits[c] += b; cnt[c]++; dbits += b; dcnt++;
      if (pr) { float fb = float(b); std::fwrite(&fb, 4, 1, pr); }
    }
    pos++; rows++;
  }
  (void)own;
  if (pr) std::fclose(pr);
  if (pd) { std::fprintf(pd, "%ld\t%ld\t%.6f\n", docs - 1, dcnt, dbits); std::fclose(pd); }
  double tb = bits[0] + bits[1] + bits[2] + bits[3];
  long tc = cnt[0] + cnt[1] + cnt[2] + cnt[3];
  std::printf("RESULT weights=%s fixture=%s docs=%ld rows=%ld scored=%ld bits_per_token=%.6f", argv[1], argv[2], docs, rows, tc, tc ? tb / tc : 0.0);
  const char* nm[4] = {"p0_255", "p256_1023", "p1024_2047", "p2048_up"};
  for (int c = 0; c < 4; c++) std::printf(" %s=%ld:%.6f", nm[c], cnt[c], cnt[c] ? bits[c] / cnt[c] : 0.0);
  std::printf("\n");
  return 0;
}
