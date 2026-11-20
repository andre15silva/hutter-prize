// row_win: row_ce (slot 03, harness/analysis/row_ce.cpp) with a per-layer attention window.
// Slot 20 (context reach).  GPL-3.0-only (links the cmix-neif-2.0 engine).
//   TF_WINS="w0,w1,w2,w3"  effective window of window layers 3/7/11/15 (each <= 2048, multiple of 16)
//   row_win <weights.c5> <fixture.bin>
// Needs the engine patched by patch_engine.py (g_win_l, g_attn_n).
#include "src/tf1/opt/model_opt.h"
#include "src/tf1/opt/attn.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace fx2 { namespace opt { extern int g_win_l[4]; extern long long g_attn_n[4]; extern float g_skip_thr; } }
using namespace fx2::opt;

struct Row {
  uint8_t token, prev1, prev2, match, match_class, target, score, reset;
  uint16_t prior[208];
};
static_assert(sizeof(Row) == 424, "fixture row layout");

int main(int argc, char** argv) {
  if (argc < 3) { std::fprintf(stderr, "usage: row_win <weights> <fixture>\n"); return 2; }
  if (const char* e = std::getenv("TF_WINS")) {
    int w[4];
    if (std::sscanf(e, "%d,%d,%d,%d", &w[0], &w[1], &w[2], &w[3]) != 4) { std::fprintf(stderr, "bad TF_WINS\n"); return 2; }
    for (int i = 0; i < 4; i++) {
      if (w[i] < 16 || w[i] > ATTN_WIN || w[i] % 16) { std::fprintf(stderr, "bad window %d\n", w[i]); return 2; }
      g_win_l[i] = w[i];
    }
  }
  if (const char* e = std::getenv("TF_SKIP")) g_skip_thr = std::strtof(e, nullptr);
  FILE* f = std::fopen(argv[2], "rb");
  char magic[8];
  if (!f || std::fread(magic, 1, 8, f) != 8 || std::memcmp(magic, "HP03ROW1", 8)) { std::fprintf(stderr, "bad fixture\n"); return 2; }
  TransformerOpt model(argv[1], AttnKind::KVI8);
  alignas(64) float probs[224];
  const int NB = 6;
  const long edge[NB - 1] = {256, 512, 1024, 2048, 4096};
  double bits[NB] = {0};
  long cnt[NB] = {0};
  long rows = 0, docs = 0, pos = 0;
  Row r;
  auto t0 = std::chrono::steady_clock::now();
  while (std::fread(&r, 1, sizeof(r), f) == sizeof(r)) {
    if (r.reset == 1) { model.begin_article(); docs++; pos = 0; }
    if (r.reset == 2) pos = 0;
    fx2::PaketChannels ch{r.prev1, r.prev2, r.match, r.match_class};
    model.set_gelesen(r.score != 0);
    model.step(r.token, r.prior, probs, ch);
    if (r.score) {
      double p = std::max(double(probs[r.target]), 3e-8);
      double b = -std::log2(p);
      int c = 0;
      while (c < NB - 1 && pos >= edge[c]) c++;
      bits[c] += b; cnt[c]++;
    }
    pos++; rows++;
  }
  double secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  double tb = 0; long tc = 0;
  for (int c = 0; c < NB; c++) { tb += bits[c]; tc += cnt[c]; }
  std::printf("RESULT wins=%d,%d,%d,%d docs=%ld rows=%ld scored=%ld bits_per_token=%.6f", g_win_l[0], g_win_l[1], g_win_l[2], g_win_l[3], docs, rows, tc, tc ? tb / tc : 0.0);
  const char* nm[NB] = {"p0_255", "p256_511", "p512_1023", "p1024_2047", "p2048_4095", "p4096_up"};
  for (int c = 0; c < NB; c++) std::printf(" %s=%ld:%.6f", nm[c], cnt[c], cnt[c] ? bits[c] / cnt[c] : 0.0);
  std::printf(" skip=%g attn_n=%lld,%lld,%lld,%lld secs=%.1f\n", g_skip_thr, g_attn_n[0], g_attn_n[1], g_attn_n[2], g_attn_n[3], secs);
  return 0;
}
