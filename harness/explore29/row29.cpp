// row29 (slot 29): conditional MLP up projection probe on the cmix-neif-2.0 engine (CPU, deployed numerics).
// Same fixture/replay as harness/analysis/row_ce.cpp (slot 03) and slot 13's row_exit.
//   row29 <weights.c5> <fixture.bin> dump <every> <dump.bin> <arena.bin>     dump MLP-up in/out of every k-th row
//   row29 <weights.c5> <fixture.bin> base                                    bits of the unmodified engine
//   row29 <weights.c5> <fixture.bin> lr <pred.bin> <frac> [lmin]             low-rank predictor policy:
//        per layer, a rank-r projection P (192 -> r, float) and unit loadings U (1024 x r) and bias b give a score
//        s_o = U_o . (P xq) + b_o; units outside the top `frac` share of scores are forced to zero (layers >= lmin).
// GPL-3.0-only (links the cmix-neif-2.0 engine).
#include "src/tf1/opt/model_opt.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace fx2 { namespace opt {
extern FILE* hp29_dump; extern FILE* hp29_arena; extern int hp29_take;
extern void (*hp29_mask)(int, const uint8_t*, uint8_t*);
} }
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

// low-rank predictor
static int g_rank = 0, g_lmin = 0; static double g_frac = 1.0;
static std::vector<float> g_P[16], g_U[16], g_b[16];
static long g_kept = 0, g_tot = 0, g_lost = 0, g_active = 0;
static void lr_mask(int l, const uint8_t* q5, uint8_t* q768) {
  if (l < g_lmin) return;
  const int r = g_rank;
  float z[64];
  for (int k = 0; k < r; k++) {
    float a = 0; const float* p = &g_P[l][size_t(k) * 192];
    for (int i = 0; i < 192; i++) a += p[i] * (float(q5[i]) - 128.0f);
    z[k] = a;
  }
  float s[1024];
  for (int o = 0; o < 1024; o++) {
    float a = g_b[l][o]; const float* u = &g_U[l][size_t(o) * r];
    for (int k = 0; k < r; k++) a += u[k] * z[k];
    s[o] = a;
  }
  const int keep = std::max(1, int(std::lround(g_frac * 1024)));
  std::vector<float> t(s, s + 1024);
  std::nth_element(t.begin(), t.begin() + (1024 - keep), t.end());
  const float thr = t[1024 - keep];
  for (int o = 0; o < 1024; o++) {
    const bool on = s[o] >= thr;
    if (q768[o]) { g_active++; if (!on) { g_lost++; q768[o] = 0; } }
    g_kept += on;
  }
  g_tot += 1024;
}

// partial-dims predictor: exact partial dot over the m largest-|qa| input dims; keep units with z >= z0
// (z0 mode) or the top `frac` share (frac mode); kept units keep their exact code, the others are zeroed.
static int g_m = 64; static double g_z0 = -1e9; static int g_topk = 0;
static std::vector<int8_t> g_W[16]; static std::vector<float> g_mu[16], g_sig[16], g_T[16];
static void pd_mask(int l, const uint8_t* q5, uint8_t* q768) {
  if (l < g_lmin) return;
  int qa[192], idx[192];
  for (int i = 0; i < 192; i++) { qa[i] = int(q5[i]) - 128; idx[i] = i; }
  std::nth_element(idx, idx + g_m, idx + 192, [&](int a, int b) { return std::abs(qa[a]) > std::abs(qa[b]); });
  float z[1024];
  int acc[1024];
  for (int o = 0; o < 1024; o++) acc[o] = 0;
  for (int k = 0; k < g_m; k++) {
    const int i = idx[k], x = qa[i];
    const int8_t* wc = &g_W[l][size_t(i) * 1024];   // column-major copy
    for (int o = 0; o < 1024; o++) acc[o] += x * wc[o];
  }
  for (int o = 0; o < 1024; o++) z[o] = (float(acc[o]) + g_mu[l][o] - g_T[l][o]) / g_sig[l][o];
  float thr = float(g_z0);
  if (g_topk > 0) {
    std::vector<float> t(z, z + 1024);
    std::nth_element(t.begin(), t.begin() + (1024 - g_topk), t.end());
    thr = t[1024 - g_topk];
  }
  for (int o = 0; o < 1024; o++) {
    const bool on = z[o] >= thr;
    if (q768[o]) { g_active++; if (!on) { g_lost++; q768[o] = 0; } }
    g_kept += on;
  }
  g_tot += 1024;
}

int main(int argc, char** argv) {
  if (argc < 4) { std::fprintf(stderr, "usage: see header\n"); return 2; }
  FILE* f = std::fopen(argv[2], "rb");
  char magic[8];
  if (!f || std::fread(magic, 1, 8, f) != 8 || std::memcmp(magic, "HP03ROW1", 8)) { std::fprintf(stderr, "bad fixture\n"); return 2; }
  const char* mode = argv[3];
  long every = 0;
  if (!std::strcmp(mode, "dump")) {
    every = std::atol(argv[4]);
    hp29_dump = std::fopen(argv[5], "wb");
    hp29_arena = std::fopen(argv[6], "wb");
  } else if (!std::strcmp(mode, "lr")) {
    FILE* pf = std::fopen(argv[4], "rb");
    int hdr[2];
    if (!pf || std::fread(hdr, 4, 2, pf) != 2) { std::fprintf(stderr, "bad pred\n"); return 2; }
    g_rank = hdr[1];
    for (int l = 0; l < hdr[0]; l++) {
      g_P[l].resize(size_t(g_rank) * 192); g_U[l].resize(size_t(1024) * g_rank); g_b[l].resize(1024);
      if (std::fread(g_P[l].data(), 4, g_P[l].size(), pf) != g_P[l].size() ||
          std::fread(g_U[l].data(), 4, g_U[l].size(), pf) != g_U[l].size() ||
          std::fread(g_b[l].data(), 4, 1024, pf) != 1024) { std::fprintf(stderr, "short pred\n"); return 2; }
    }
    std::fclose(pf);
    g_frac = std::atof(argv[5]);
    g_lmin = argc > 6 ? std::atoi(argv[6]) : 0;
    hp29_mask = lr_mask;
  }
  if (!std::strcmp(mode, "pd")) {
    //   row29 <weights> <fixture> pd <pd.bin> z <z0> [lmin]   |   ... pd <pd.bin> frac <f> [lmin]
    FILE* pf = std::fopen(argv[4], "rb");
    int hdr[2];
    if (!pf || std::fread(hdr, 4, 2, pf) != 2) { std::fprintf(stderr, "bad pd\n"); return 2; }
    g_m = hdr[1];
    for (int l = 0; l < hdr[0]; l++) {
      g_W[l].resize(size_t(1024) * 192); g_mu[l].resize(1024); g_sig[l].resize(1024); g_T[l].resize(1024);
      if (std::fread(g_W[l].data(), 1, g_W[l].size(), pf) != g_W[l].size() ||
          std::fread(g_mu[l].data(), 4, 1024, pf) != 1024 || std::fread(g_sig[l].data(), 4, 1024, pf) != 1024 ||
          std::fread(g_T[l].data(), 4, 1024, pf) != 1024) { std::fprintf(stderr, "short pd\n"); return 2; }
    }
    std::fclose(pf);
    for (int l = 0; l < hdr[0]; l++) {   // to column-major
      std::vector<int8_t> t(g_W[l].size());
      for (int o = 0; o < 1024; o++) for (int i = 0; i < 192; i++) t[size_t(i) * 1024 + o] = g_W[l][size_t(o) * 192 + i];
      g_W[l].swap(t);
    }
    if (!std::strcmp(argv[5], "z")) g_z0 = std::atof(argv[6]);
    else g_topk = int(std::lround(std::atof(argv[6]) * 1024));
    g_lmin = argc > 7 ? std::atoi(argv[7]) : 0;
    hp29_mask = pd_mask;
  }
  TransformerOpt model(argv[1], AttnKind::KVI8);
  alignas(64) float probs[224];
  double bits = 0; long n = 0, rows = 0, docs = 0;
  Row r;
  auto t0 = std::chrono::steady_clock::now();
  while (std::fread(&r, 1, sizeof(r), f) == sizeof(r)) {
    if (r.reset == 1) { model.begin_article(); docs++; }
    hp29_take = every > 0 && (rows % every) == 0;
    fx2::PaketChannels ch{r.prev1, r.prev2, r.match, r.match_class};
    model.set_gelesen(r.score != 0);
    model.step(r.token, r.prior, probs, ch);
    hp29_take = 0;
    if (r.score) { bits += -std::log2(std::max(double(probs[r.target]), 3e-8)); n++; }
    rows++;
  }
  if (hp29_dump) std::fclose(hp29_dump);
  if (hp29_arena) std::fclose(hp29_arena);
  const double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  std::printf("RESULT mode=%s docs=%ld rows=%ld scored=%ld bpt=%.6f bits=%.1f kept=%.5f lost_active=%.5f sec=%.1f\n",
              mode, docs, rows, n, n ? bits / n : 0.0, bits, g_tot ? double(g_kept) / g_tot : 1.0,
              g_active ? double(g_lost) / g_active : 0.0, sec);
  return 0;
}
