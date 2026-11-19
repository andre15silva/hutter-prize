// row_calib (slot 11, family "offline calibration table"): grid of class-conditional temperature T and PPMd
// exponent a applied to the grammar-masked transformer row, p' ~ p_tf^(1/T) * p_ppmd^a over the allowed values;
// accumulates -log2 p'(target) per (class, T, a).  Classes: grammar mask (43) x top-prob bucket (8) x position
// bucket in the document (4).  Fit on one sample of documents, evaluate on others (calib_fit.py).
// Derived from row_mask_ce: how much probability the transformer (and its PPMd prior) put on byte values that the
// leader's own grammar automaton (src/run_mode.h) already rules out, and what masking + renormalising
// would save on the bits the coder actually codes.  Slot 11.  GPL-3.0-only (uses the cmix-neif-2.0
// engine, src/tf1/opt/model_opt.h), same build as harness/analysis/row_ce.cpp.
//
//   row_mask_ce <weights.c5> <fixture.bin> <fixture.ziel.i32> <mask.u8> <allow.u8> <forced.i8> <min_ziel>
//
// For each scored row whose target is a stream byte (< 208) at token-stream index >= min_ziel:
//   byte level:  full = -log2 p(t);  masked = -log2 p(t)/p(A)          (A = values the grammar allows)
//   coded bits:  walk the 8 bits of the target byte; bits the grammar forces (forced_[m][node] >= 0)
//                are not coded by the leader and are skipped; for the others
//                p1 = P(subtree 1)/P(subtree) over the 208 values (unmasked) or over A (masked).
// Same numbers for the PPMd prior row of the fixture (float16, the real PPMd distribution of the
// target position, or the fixed prior0 row for inserted-row priors).
#include "src/tf1/opt/model_opt.h"
#include "src/vocab_frozen.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#include <bitset>
#include <unordered_map>
#include <cstdint>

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

struct Acc {
  double full = 0, masked = 0, cfull = 0, cmasked = 0, outmass = 0;
  long n = 0;
  void add(const Acc& o) { full += o.full; masked += o.masked; cfull += o.cfull; cmasked += o.cmasked; outmass += o.outmass; n += o.n; }
};

static int n_mask = 0;
static std::vector<unsigned char> allow;   // [m][byte]
static std::vector<signed char> forced;    // [m][node]
static int val_of_tok[208];
static int emp_k = 0;
static std::vector<unsigned char> tokstream;
struct SC { std::bitset<208> b; uint32_t n = 0; };
static std::unordered_map<uint64_t, SC> succ, par;   // order k and order k-1 successor sets + counts
static int Bucket(uint32_t n) { int b = 0; while ((1u << b) < n && b < 31) ++b; return b; }   // ceil(log2 n)
static double LogC(int n, int k) { return (std::lgamma(n + 1.0) - std::lgamma(k + 1.0) - std::lgamma(n - k + 1.0)) / std::log(2.0); }
static double bk_gain_tf[32], bk_gain_pp[32]; static long bk_rows[32];

// p: probabilities indexed by token 0..207. tbyte: target stream byte, m: mask id
static void score(const float* p, int tok, int tbyte, int m, const unsigned char* al, Acc& a) {
  double tot = 0, totA = 0;
  for (int k = 0; k < 208; ++k) { tot += p[k]; if (al[val_of_tok[k]]) totA += p[k]; }
  const double pt = std::max((double)p[tok], 1e-12);
  a.full += -std::log2(pt / tot);
  a.masked += -std::log2(pt / std::max(totA, 1e-12));
  a.outmass += 1.0 - totA / tot;
  // coded bits
  double pv[256], pa[256];
  for (int v = 0; v < 256; ++v) pv[v] = pa[v] = 0;
  for (int k = 0; k < 208; ++k) { pv[val_of_tok[k]] = p[k]; if (al[val_of_tok[k]]) pa[val_of_tok[k]] = p[k]; }
  unsigned node = 1;
  for (int j = 7; j >= 0; --j) {
    const int bit = (tbyte >> j) & 1;
    const int f = forced[(size_t)m * 256 + (node & 255)];
    if (f < 0) {
      const int lo = (node - (1u << (7 - j))) << (j + 1);   // first value of this subtree
      const int mid = lo + (1 << j), hi = lo + (2 << j);
      double s0 = 0, s1 = 0, a0 = 0, a1 = 0;
      for (int v = lo; v < mid; ++v) { s0 += pv[v]; a0 += pa[v]; }
      for (int v = mid; v < hi; ++v) { s1 += pv[v]; a1 += pa[v]; }
      const double eps = 1e-12;
      a.cfull += -std::log2(std::max(bit ? s1 : s0, eps) / std::max(s0 + s1, eps));
      a.cmasked += -std::log2(std::max(bit ? a1 : a0, eps) / std::max(a0 + a1, eps));
    }
    node = node * 2 + bit;
  }
  a.n++;
}


static const int NT = 15, NA = 7;
static const double kT[NT] = {0.70, 0.75, 0.80, 0.85, 0.90, 0.93, 0.96, 1.00, 1.04, 1.08, 1.12, 1.18, 1.25, 1.35, 1.50};
static const double kA[NA] = {-0.15, -0.10, -0.05, 0.00, 0.05, 0.10, 0.20};
int main(int argc, char** argv) {
  if (argc < 9) { std::fprintf(stderr, "usage: row_calib <weights> <fixture> <ziel.i32> <mask.u8> <allow.u8> <forced.i8> <min_ziel> <out.bin>\n"); return 2; }
  FILE* f = std::fopen(argv[2], "rb");
  FILE* fz = std::fopen(argv[3], "rb");
  char magic[8];
  if (!f || !fz || std::fread(magic, 1, 8, f) != 8 || std::memcmp(magic, "HP03ROW1", 8)) { std::fprintf(stderr, "bad fixture\n"); return 2; }
  auto slurp = [](const char* p) { FILE* g = std::fopen(p, "rb"); std::vector<unsigned char> v; if (!g) { perror(p); exit(1); }
    std::fseek(g, 0, SEEK_END); long n = std::ftell(g); std::fseek(g, 0, SEEK_SET); v.resize(n); if (std::fread(v.data(), 1, n, g) != (size_t)n) exit(1); std::fclose(g); return v; };
  std::vector<unsigned char> mask = slurp(argv[4]);
  allow = slurp(argv[5]);
  const long min_ziel = std::atol(argv[7]);
  { int k = 0; for (int v = 0; v < 256; ++v) if (vocab_frozen::InSet(v)) val_of_tok[k++] = v; }
  const int NC = 64 * 8 * 4;
  std::vector<double> acc((size_t)NC * NT * NA, 0.0);
  std::vector<long> cnt(NC, 0);
  TransformerOpt model(argv[1], AttnKind::KVI8);
  alignas(64) float probs[224];
  long rows = 0, pos = 0, used = 0;
  Row r; int32_t z;
  double lt[208], lp[208];
  while (std::fread(&r, 1, sizeof(r), f) == sizeof(r) && std::fread(&z, 4, 1, fz) == 1) {
    if (r.reset == 1) { model.begin_article(); pos = 0; }
    if (r.reset == 2) pos = 0;
    fx2::PaketChannels ch{r.prev1, r.prev2, r.match, r.match_class};
    model.set_gelesen(r.score != 0);
    model.step(r.token, r.prior, probs, ch);
    rows++; pos++;
    if (!r.score || z < min_ziel || z >= (long)mask.size() || r.target >= 208) continue;
    const int m = mask[z];
    const unsigned char* al = &allow[(size_t)m * 256];
    if (!al[val_of_tok[r.target]] || m >= 64) continue;
    double tot = 0, top = 0;
    for (int k = 0; k < 208; ++k) if (al[val_of_tok[k]]) { tot += probs[k]; top = std::max(top, (double)probs[k]); }
    top /= tot;
    const int tb = top < 0.3 ? 0 : top < 0.5 ? 1 : top < 0.7 ? 2 : top < 0.85 ? 3 : top < 0.95 ? 4 : top < 0.99 ? 5 : top < 0.999 ? 6 : 7;
    const int pb = pos < 64 ? 0 : pos < 512 ? 1 : pos < 4096 ? 2 : 3;
    const int c = (m * 8 + tb) * 4 + pb;
    for (int k = 0; k < 208; ++k) {
      lt[k] = std::log(std::max((double)probs[k], 1e-12));
      lp[k] = std::log(std::max((double)h2f(r.prior[k]), 1e-9));
    }
    for (int i = 0; i < NT; ++i)
      for (int j = 0; j < NA; ++j) {
        double mx = -1e300;
        for (int k = 0; k < 208; ++k) if (al[val_of_tok[k]]) mx = std::max(mx, lt[k] / kT[i] + kA[j] * lp[k]);
        double s = 0;
        for (int k = 0; k < 208; ++k) if (al[val_of_tok[k]]) s += std::exp(lt[k] / kT[i] + kA[j] * lp[k] - mx);
        const double lq = lt[r.target] / kT[i] + kA[j] * lp[r.target] - mx - std::log(s);
        acc[((size_t)c * NT + i) * NA + j] += -lq / std::log(2.0);
      }
    cnt[c]++; used++;
  }
  FILE* o = std::fopen(argv[8], "wb");
  int hdr[4] = {NC, NT, NA, 0};
  std::fwrite(hdr, sizeof hdr, 1, o);
  std::fwrite(cnt.data(), sizeof(long), NC, o);
  std::fwrite(acc.data(), sizeof(double), acc.size(), o);
  std::fclose(o);
  std::printf("rows=%ld used=%ld\n", rows, used);
  return 0;
}
