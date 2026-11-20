// row_exit (slot 13): zero-shot early-exit probe on the cmix-neif-2.0 engine (CPU, deployed numerics).
// Same fixture and replay as harness/analysis/row_ce.cpp (slot 03).  Read rows whose PPMd prior is
// confident (max prior >= thr) or whose match class >= mcmin are "flagged"; in layers >= from the engine
// skips their MLP (mode 1) or their MLP and mixer outputs, keeping only K/V inserts and KDA state updates
// (mode 2).  mode 0 = unmodified engine; flagged rows are still counted, so a mode-0 run gives the baseline
// bits on the same rows.  GPL-3.0-only (links the cmix-neif-2.0 engine).
//   row_exit <weights.c5> <fixture.bin> <mode> <from> <thr> <mcmin> [dump.f32]
// dump: per flagged scored row two float32: p_tf(target), p_prior(target) (for the mixer proxy, exit_mix.py).
#include "src/tf1/opt/model_opt.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace fx2 { namespace opt { extern int hp13_from, hp13_mode, hp13_flag; } }
using namespace fx2::opt;

struct Row {
  uint8_t token, prev1, prev2, match, match_class, target, score, reset;
  uint16_t prior[208];
};
static_assert(sizeof(Row) == 424, "fixture row layout");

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
  if (argc < 7) { std::fprintf(stderr, "usage: row_exit <weights> <fixture> <mode> <from> <thr> <mcmin>\n"); return 2; }
  FILE* f = std::fopen(argv[2], "rb");
  char magic[8];
  if (!f || std::fread(magic, 1, 8, f) != 8 || std::memcmp(magic, "HP03ROW1", 8)) { std::fprintf(stderr, "bad fixture\n"); return 2; }
  hp13_mode = std::atoi(argv[3]);
  hp13_from = std::atoi(argv[4]);
  const double thr = std::atof(argv[5]);
  const int mcmin = std::atoi(argv[6]);
  FILE* dump = argc > 7 ? std::fopen(argv[7], "wb") : nullptr;
  TransformerOpt model(argv[1], AttnKind::KVI8);
  alignas(64) float probs[224];
  double bits_f = 0, bits_u = 0; long n_f = 0, n_u = 0, rows = 0, docs = 0;
  Row r;
  auto t0 = std::chrono::steady_clock::now();
  while (std::fread(&r, 1, sizeof(r), f) == sizeof(r)) {
    if (r.reset == 1) { model.begin_article(); docs++; }
    float pmax = 0;
    for (int k = 0; k < 208; k++) pmax = std::max(pmax, h2f(r.prior[k]));
    const int flag = r.score && (pmax >= thr || r.match_class >= mcmin);
    hp13_flag = flag;
    fx2::PaketChannels ch{r.prev1, r.prev2, r.match, r.match_class};
    model.set_gelesen(r.score != 0);
    model.step(r.token, r.prior, probs, ch);
    hp13_flag = 0;
    if (r.score) {
      const double b = -std::log2(std::max(double(probs[r.target]), 3e-8));
      if (flag) { bits_f += b; n_f++; } else { bits_u += b; n_u++; }
      if (flag && dump) { float pp[2] = {probs[r.target], h2f(r.prior[r.target])}; std::fwrite(pp, 4, 2, dump); }
    }
    rows++;
  }
  if (dump) std::fclose(dump);
  const double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  const long n = n_f + n_u;
  std::printf("RESULT mode=%d from=%d thr=%g mcmin=%d docs=%ld rows=%ld scored=%ld flagged=%ld frac=%.4f "
              "bpt=%.6f bits_flagged=%.1f bits_unflagged=%.1f bpt_flagged=%.5f sec=%.1f us_per_row=%.2f\n",
              hp13_mode, hp13_from, thr, mcmin, docs, rows, n, n_f, n ? double(n_f) / n : 0.0,
              n ? (bits_f + bits_u) / n : 0.0, bits_f, bits_u, n_f ? bits_f / n_f : 0.0, sec, 1e6 * sec / rows);
  return 0;
}
