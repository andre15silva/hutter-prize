// row_mask_ce: how much probability the transformer (and its PPMd prior) put on byte values that the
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

int main(int argc, char** argv) {
  if (argc < 8) { std::fprintf(stderr, "usage: row_mask_ce <weights> <fixture> <ziel.i32> <mask.u8> <allow.u8> <forced.i8> <min_ziel> [max_rows]\n"); return 2; }
  FILE* f = std::fopen(argv[2], "rb");
  FILE* fz = std::fopen(argv[3], "rb");
  char magic[8];
  if (!f || !fz || std::fread(magic, 1, 8, f) != 8 || std::memcmp(magic, "HP03ROW1", 8)) { std::fprintf(stderr, "bad fixture\n"); return 2; }
  auto slurp = [](const char* p) { FILE* g = std::fopen(p, "rb"); std::vector<unsigned char> v; if (!g) { perror(p); exit(1); }
    std::fseek(g, 0, SEEK_END); long n = std::ftell(g); std::fseek(g, 0, SEEK_SET); v.resize(n); if (std::fread(v.data(), 1, n, g) != (size_t)n) exit(1); std::fclose(g); return v; };
  std::vector<unsigned char> mask = slurp(argv[4]);
  allow = slurp(argv[5]);
  { auto fv = slurp(argv[6]); forced.assign(fv.begin(), fv.end()); }
  n_mask = (int)(allow.size() / 256);
  const long min_ziel = std::atol(argv[7]);
  const long max_rows = argc > 8 ? std::atol(argv[8]) : -1;
  if (argc > 10) {   // <token stream (uint8 token indices)> <order k>
    tokstream = slurp(argv[9]);
    emp_k = std::atoi(argv[10]);
    succ.reserve(1 << 22);
    for (size_t i = emp_k; i < tokstream.size(); ++i) {
      uint64_t key = 0;
      for (int j = emp_k; j >= 1; --j) key = key * 256 + tokstream[i - j];
      SC& e = succ[key]; e.b.set(tokstream[i]); e.n++;
      if (emp_k > 1) { SC& q = par[key & ((1ull << (8 * (emp_k - 1))) - 1)]; q.b.set(tokstream[i]); q.n++; }
    }
    std::fprintf(stderr, "order-%d successor sets: %zu contexts\n", emp_k, succ.size());
    // side information: each order-k set coded as a subset of its order-(k-1) set (size, then which members);
    // order 1 against the full 208-value alphabet.  Summed per count bucket ceil(log2 n_c).
    double tb[32] = {0}; long nctx[32] = {0}, nocc[32] = {0};
    for (auto& kv : succ) {
      const int k = (int)kv.second.b.count();
      int np = 208;
      if (emp_k > 1) np = (int)par[kv.first & ((1ull << (8 * (emp_k - 1))) - 1)].b.count();
      const int bk = Bucket(kv.second.n);
      tb[bk] += std::log2((double)np) + LogC(np, k); nctx[bk]++; nocc[bk] += kv.second.n;
    }
    std::printf("TABLE order=%d bucket\tcontexts\toccurrences\ttable_bytes\n", emp_k);
    for (int b = 0; b < 32; ++b) if (nctx[b]) std::printf("TABLE %d\t%ld\t%ld\t%.0f\n", b, nctx[b], nocc[b], tb[b] / 8);
  }
  { int k = 0; for (int v = 0; v < 256; ++v) if (vocab_frozen::InSet(v)) val_of_tok[k++] = v; }

  TransformerOpt model(argv[1], AttnKind::KVI8);
  alignas(64) float probs[224];
  float pp[208];
  Acc tf[64], pm[64], te[64], pe[64];
  long rows = 0, skipped = 0, bad = 0, nomask = 0;
  Row r; int32_t z;
  while (std::fread(&r, 1, sizeof(r), f) == sizeof(r) && std::fread(&z, 4, 1, fz) == 1) {
    if (max_rows >= 0 && rows >= max_rows) break;
    if (r.reset == 1) model.begin_article();
    fx2::PaketChannels ch{r.prev1, r.prev2, r.match, r.match_class};
    model.set_gelesen(r.score != 0);
    model.step(r.token, r.prior, probs, ch);
    rows++;
    if (!r.score) continue;
    if (z < min_ziel || z >= (long)mask.size() || r.target >= 208) { skipped++; continue; }
    const int m = mask[z];
    const int tbyte = val_of_tok[r.target];
    if (!allow[(size_t)m * 256 + tbyte]) { bad++; continue; }
    if (m >= 64) { nomask++; continue; }
    const unsigned char* alg = &allow[(size_t)m * 256];
    score(probs, r.target, tbyte, m, alg, tf[m]);
    for (int k = 0; k < 208; ++k) pp[k] = h2f(r.prior[k]);
    score(pp, r.target, tbyte, m, alg, pm[m]);
    if (emp_k > 0 && z >= emp_k) {
      // oracle upper bound: grammar AND the successor set of the previous emp_k tokens, built from this
      // very token stream (in-sample: always contains the target, so it bounds any context-set constraint)
      uint64_t key = 0;
      for (int i = emp_k; i >= 1; --i) key = key * 256 + tokstream[z - i];
      const SC& sc = succ[key]; const auto& bs = sc.b;
      unsigned char al2[256];
      for (int v = 0; v < 256; ++v) al2[v] = alg[v] && vocab_frozen::InSet(v) && bs.test(vocab_frozen::kByteMap[v]);
      if (!al2[tbyte]) { std::fprintf(stderr, "succ set misses target at %d\n", z); exit(3); }
      const double g0 = te[m].cfull - te[m].cmasked, h0 = pe[m].cfull - pe[m].cmasked;
      score(probs, r.target, tbyte, m, al2, te[m]);
      score(pp, r.target, tbyte, m, al2, pe[m]);
      const int bk = Bucket(sc.n);
      bk_gain_tf[bk] += (te[m].cfull - te[m].cmasked) - g0; bk_gain_pp[bk] += (pe[m].cfull - pe[m].cmasked) - h0; bk_rows[bk]++;
    }
  }
  Acc T, P;
  std::printf("rows=%ld skipped=%ld target_not_allowed=%ld\n", rows, skipped, bad);
  std::printf("mask\tn\ttf_outmass\ttf_byte_full\ttf_byte_masked\ttf_coded_full\ttf_coded_masked\tpp_outmass\tpp_coded_full\tpp_coded_masked\n");
  for (int m = 0; m < 64; ++m) {
    if (!tf[m].n) continue;
    T.add(tf[m]); P.add(pm[m]);
    const double n = (double)tf[m].n;
    std::printf("%d\t%ld\t%.3e\t%.6f\t%.6f\t%.6f\t%.6f\t%.3e\t%.6f\t%.6f\n", m, tf[m].n, tf[m].outmass / n, tf[m].full / n,
                tf[m].masked / n, tf[m].cfull / n, tf[m].cmasked / n, pm[m].outmass / n, pm[m].cfull / n, pm[m].cmasked / n);
  }
  const double n = (double)T.n;
  if (emp_k > 0) {
    Acc E, Q;
    for (int m = 0; m < 64; ++m) { E.add(te[m]); Q.add(pe[m]); }
    const double ne = (double)E.n;
    std::printf("GAIN bucket\tsample_rows\ttf_gain_per_row\tpp_gain_per_row\n");
    for (int b = 0; b < 32; ++b) if (bk_rows[b]) std::printf("GAIN %d\t%ld\t%.6f\t%.6f\n", b, bk_rows[b], bk_gain_tf[b] / bk_rows[b], bk_gain_pp[b] / bk_rows[b]);
    std::printf("EMPIRICAL order=%d n=%ld tf_outmass=%.4e tf_coded_full=%.6f tf_coded_masked=%.6f tf_gain_coded=%.6f "
                "pp_outmass=%.4e pp_gain_coded=%.6f\n", emp_k, E.n, E.outmass / ne, E.cfull / ne, E.cmasked / ne,
                (E.cfull - E.cmasked) / ne, Q.outmass / ne, (Q.cfull - Q.cmasked) / ne);
  }
  std::printf("RESULT n=%ld tf_outmass=%.4e tf_byte_full=%.6f tf_byte_masked=%.6f tf_coded_full=%.6f tf_coded_masked=%.6f "
              "tf_gain_coded=%.6f pp_outmass=%.4e pp_coded_full=%.6f pp_coded_masked=%.6f pp_gain_coded=%.6f\n",
              T.n, T.outmass / n, T.full / n, T.masked / n, T.cfull / n, T.cmasked / n, (T.cfull - T.cmasked) / n,
              P.outmass / n, P.cfull / n, P.cmasked / n, (P.cfull - P.cmasked) / n);
  return 0;
}
