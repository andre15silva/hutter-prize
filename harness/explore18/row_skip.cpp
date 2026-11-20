// row_skip (slot 18): zero-shot whole-row skip probe on the cmix-neif-2.0 engine (CPU, deployed numerics).
// Fixture: harness/analysis/row_fixture.py (HP03ROW1, 424 B rows). A scored row is "flagged" by a rule the
// decoder can evaluate before coding its target (PPMd prior max >= thr, and/or match class >= mcmin).
// mode 0: every row is fed (baseline; flags only counted).  mode 1: flagged rows are not fed at all (no K/V,
// no KDA state update, no prediction): the transformer never sees that token, as if the row were elided.
// comb: 0 = (prior>=thr OR mc>=mcmin), 1 = (prior>=thr AND mc>=mcmin).
//   row_skip <weights> <fixture> <mode> <thr> <mcmin> <comb> <dump>
// dump per scored row (12 B): f32 p_tf(target) (NaN when skipped), f32 p_prior(target), u8 flag, u8 mc,
// u8 match_hit (match byte == target), u8 pmax quantised (0..255).  GPL-3.0-only (links the engine).
#include "src/tf1/opt/model_opt.h"

#include <algorithm>
#include <chrono>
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
#pragma pack(push, 1)
struct Out { float ptf, ppr; uint8_t flag, mc, hit, pq; };
#pragma pack(pop)
static_assert(sizeof(Out) == 12, "dump layout");

static float h2f(uint16_t h) {
  const uint32_t s = (h & 0x8000u) << 16, e = (h >> 10) & 0x1f, m = h & 0x3ff;
  uint32_t b;
  if (e == 0) {
    if (m == 0) b = s;
    else { float v = std::ldexp((float)m, -24); return s ? -v : v; }
  } else if (e == 31) b = s | 0x7f800000u | (m << 13);
  else b = s | ((e + 112) << 23) | (m << 13);
  float f; std::memcpy(&f, &b, 4); return f;
}

int main(int argc, char** argv) {
  if (argc < 8) { std::fprintf(stderr, "usage: row_skip <weights> <fixture> <mode> <thr> <mcmin> <comb> <dump>\n"); return 2; }
  FILE* f = std::fopen(argv[2], "rb");
  char magic[8];
  if (!f || std::fread(magic, 1, 8, f) != 8 || std::memcmp(magic, "HP03ROW1", 8)) { std::fprintf(stderr, "bad fixture\n"); return 2; }
  const int mode = std::atoi(argv[3]);
  const double thr = std::atof(argv[4]);
  const int mcmin = std::atoi(argv[5]);
  const int comb = std::atoi(argv[6]);
  FILE* dump = std::fopen(argv[7], "wb");
  TransformerOpt model(argv[1], AttnKind::KVI8);
  alignas(64) float probs[224];
  double bits_f = 0, bits_u = 0; long n_f = 0, n_u = 0, rows = 0, fed = 0, docs = 0;
  Row r;
  const float nanv = std::nanf("");
  auto t0 = std::chrono::steady_clock::now();
  while (std::fread(&r, 1, sizeof(r), f) == sizeof(r)) {
    if (r.reset == 1) { model.begin_article(); docs++; }
    float pmax = 0;
    for (int k = 0; k < 208; k++) pmax = std::max(pmax, h2f(r.prior[k]));
    const bool a = pmax >= thr, b = r.match_class >= mcmin;
    const int flag = r.score && (comb ? (a && b) : (a || b));
    rows++;
    const bool skip = mode == 1 && flag;
    if (!skip) {
      fx2::PaketChannels ch{r.prev1, r.prev2, r.match, r.match_class};
      model.set_gelesen(r.score != 0);
      model.step(r.token, r.prior, probs, ch);
      fed++;
    }
    if (r.score) {
      Out o;
      o.ptf = skip ? nanv : probs[r.target];
      o.ppr = h2f(r.prior[r.target]);
      o.flag = flag; o.mc = r.match_class; o.hit = r.match == r.target;
      o.pq = (uint8_t)std::min(255.0f, std::floor(pmax * 255.0f));
      std::fwrite(&o, sizeof o, 1, dump);
      if (!skip) {
        const double bb = -std::log2(std::max(double(probs[r.target]), 3e-8));
        if (flag) { bits_f += bb; n_f++; } else { bits_u += bb; n_u++; }
      } else n_f++;
    }
  }
  std::fclose(dump);
  const double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  std::printf("RESULT mode=%d thr=%g mcmin=%d comb=%d docs=%ld rows=%ld fed=%ld scored=%ld flagged=%ld frac=%.4f "
              "tf_bits_flagged=%.1f tf_bits_unflagged=%.1f bpt_unflagged=%.5f sec=%.1f us_per_row=%.2f us_per_fed=%.2f\n",
              mode, thr, mcmin, comb, docs, rows, fed, n_f + n_u, n_f, double(n_f) / (n_f + n_u), bits_f, bits_u,
              n_u ? bits_u / n_u : 0.0, sec, 1e6 * sec / rows, 1e6 * sec / std::max(1L, fed));
  return 0;
}
