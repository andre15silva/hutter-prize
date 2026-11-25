#ifndef GLN49_H_
#define GLN49_H_

// Slot 49 (project addition, compiled only with -DHP49_GLN=1): GLN-style
// halfspace gating of one mixer's weight set by the transformer's state.
//
// h = m sign bits of fixed +-1 random projections (seeded, nothing shipped)
// of the transformer's last-layer state (Tf1Engine::LastHidden(), the
// RMS-normed residual the unembedding reads, 192 floats), standardised per
// dimension by a running mean and standard deviation over live bytes (refreshed
// every 4096 live bytes, frozen after 2^20).  h is computed once per byte, at
// the first bit, on live transformer rows only (gate zone 0 and a live slot
// row); otherwise the "no state" code 0 is used, else 1 + h.
//
// Hosts (runtime switch GLN49, read once; unset = the unmodified predictor):
//   GLN49="host=F:m=4"  final-mixer add row: ctxa = kBase + Sel24 * 2^m + h on
//                       live bytes (gate zone otherwise, as before)
//   GLN49="host=A:m=6"  layer-0 mixer keyed by the fxcm confidence
//                       (auxiliary_context_, 16 values): context
//                       aux * (2^m + 1) + (live ? 1 + h : 0)
// (any separator but a comma: apptainer --env splits its argument on commas).
// Encoder and decoder compute the same h from the same state.

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <immintrin.h>

namespace gln49 {

constexpr int kD = 192;
constexpr int kMaxM = 8;
constexpr uint32_t kRefresh = 4096;
constexpr uint32_t kFreeze = 1u << 20;

struct State {
  int host = 0;        // 0 off, 1 final add row (F), 2 layer-0 aux mixer (A)
  int m = 0;
  float r[kMaxM][kD];  // +-1
  float w[kMaxM][kD];  // r * inv_sd
  float b[kMaxM];      // sum_j mu_j w_ij
  double s1[kD], s2[kD];
  uint32_t n = 0;      // live bytes counted into the stats
  bool frozen = false;
  unsigned int code = 0;   // 0 = no live state, else 1 + h
  uint64_t hist[1u << kMaxM];
  uint64_t live = 0;
};
extern State st;
extern unsigned long long ctx_aux;

static inline uint64_t SplitMix(uint64_t& x) {
  uint64_t z = (x += 0x9E3779B97F4A7C15ull);
  z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
  z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
  return z ^ (z >> 31);
}

// exact IEEE ops only (no reciprocal-sqrt estimate under -ffast-math)
static inline float InvSd(double var) {
  const float v = (float)var;
  if (!(v > 1e-12f)) return 1.0f;
  const __m128 s = _mm_sqrt_ss(_mm_set_ss(v));
  return _mm_cvtss_f32(_mm_div_ss(_mm_set_ss(1.0f), s));
}

static inline void Refresh() {
  const double inv = st.n ? 1.0 / (double)st.n : 0.0;
  float mu[kD], is[kD];
  for (int j = 0; j < kD; ++j) {
    const double m1 = st.s1[j] * inv;
    double var = st.s2[j] * inv - m1 * m1;
    if (var < 0.0) var = 0.0;
    mu[j] = (float)m1;
    is[j] = st.n ? InvSd(var) : 1.0f;
  }
  for (int i = 0; i < st.m; ++i) {
    float bb = 0.0f;
    for (int j = 0; j < kD; ++j) {
      st.w[i][j] = st.r[i][j] * is[j];
      bb += mu[j] * st.w[i][j];
    }
    st.b[i] = bb;
  }
}

// once, before the first byte
static inline void Init() {
  const char* e = getenv("GLN49");
  st.host = 0;
  st.m = 0;
  if (e && *e) {
    const char* h = strstr(e, "host=");
    const char* mm = strstr(e, "m=");
    if (h) st.host = h[5] == 'F' ? 1 : h[5] == 'A' ? 2 : 0;
    if (mm) st.m = atoi(mm + 2);
    if (st.m < 1 || st.m > kMaxM) st.host = 0;
  }
  uint64_t seed = 0x49u;
  for (int i = 0; i < kMaxM; ++i)
    for (int j = 0; j < kD; ++j) st.r[i][j] = (SplitMix(seed) >> 63) ? 1.0f : -1.0f;
  memset(st.s1, 0, sizeof st.s1);
  memset(st.s2, 0, sizeof st.s2);
  memset(st.hist, 0, sizeof st.hist);
  Refresh();
  fprintf(stderr, "gln49: GLN49=\"%s\" host=%d m=%d\n", e ? e : "", st.host, st.m);
}

// at the first bit of a byte
static inline void Byte(bool live, const float* x) {
  if (st.host == 0) return;
  if (!live || x == nullptr) { st.code = 0; return; }
  if (!st.frozen) {
    for (int j = 0; j < kD; ++j) {
      const double v = (double)x[j];
      st.s1[j] += v;
      st.s2[j] += v * v;
    }
    ++st.n;
    if ((st.n % kRefresh) == 0) {
      Refresh();
      if (st.n >= kFreeze) st.frozen = true;
    }
  }
  unsigned int h = 0;
  for (int i = 0; i < st.m; ++i) {
    float d = 0.0f;
    for (int j = 0; j < kD; ++j) d += x[j] * st.w[i][j];
    h |= (d > st.b[i] ? 1u : 0u) << i;
  }
  st.code = 1u + h;
  ++st.hist[h];
  ++st.live;
#if L1_HARNESS
  if ((st.live & ((1ull << 23) - 1)) == 0) {
    const unsigned int K = 1u << st.m;
    double H = 0.0;
    for (unsigned int k = 0; k < K; ++k)
      if (st.hist[k]) { const double p = (double)st.hist[k] / (double)st.live; H -= p * __builtin_log2(p); }
    fprintf(stderr, "gln49: live=%llu H(h)=%.4f of %d bits\n", (unsigned long long)st.live, H, st.m);
  }
#endif
}

}  // namespace gln49

#endif
