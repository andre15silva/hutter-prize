// Slot 43: shared pieces of the offline SEMCACHE replay (mirrors compressor/src/predictor.cpp, cmix-neif 2.0).
#pragma once
#include <immintrin.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <string>
#include <vector>

namespace rep {

#pragma pack(push, 1)
struct Rec {   // = l1semdump::Rec (compressor/src/l1_semdump.h)
  uint32_t spos;
  uint8_t pb, y, t1, flags;
  float p1;
  float mass[8];
  uint8_t mbyte, mlen, fa, pa;
  uint8_t nk, nn, topb, cls;
  float pc_y, smax0;
  int8_t ck[128];
  uint32_t kid[32];
  uint16_t xl[192], x12[192], xf[192];
};
#pragma pack(pop)
static_assert(sizeof(Rec) == 1468, "record");

inline uint32_t SemRng(uint64_t& s) {
  s ^= s >> 12; s ^= s << 25; s ^= s >> 27;
  return (uint32_t)((s * 0x2545F4914F6CDD1DULL) >> 32);
}
inline float H2F(uint16_t h) { return _cvtsh_ss(h); }

// file helpers
inline std::vector<uint8_t> ReadAll(const std::string& p) {
  FILE* f = fopen(p.c_str(), "rb");
  if (!f) { fprintf(stderr, "cannot open %s\n", p.c_str()); exit(2); }
  fseek(f, 0, SEEK_END); long n = ftell(f); fseek(f, 0, SEEK_SET);
  std::vector<uint8_t> v((size_t)n);
  if (n && fread(v.data(), 1, (size_t)n, f) != (size_t)n) { fprintf(stderr, "short read %s\n", p.c_str()); exit(2); }
  fclose(f);
  return v;
}
struct RecReader {   // sequential reader of sem_recs.bin
  FILE* f = nullptr;
  std::vector<Rec> buf;
  size_t n = 0, i = 0;
  uint64_t total = 0;
  void Open(const std::string& p) {
    f = fopen(p.c_str(), "rb");
    if (!f) { fprintf(stderr, "cannot open %s\n", p.c_str()); exit(2); }
    setvbuf(f, nullptr, _IOFBF, 1 << 24);
    buf.resize(1 << 14);
  }
  const Rec* Next() {
    if (i == n) {
      n = fread(buf.data(), sizeof(Rec), buf.size(), f);
      i = 0;
      if (n == 0) return nullptr;
    }
    ++total;
    return &buf[i++];
  }
};

// ---- key pipeline: float vector (192) -> int8 key (128), as SemByteStart step 5
struct KeyMaker {
  int8_t proj[128][192];
  double kmu[192] = {0};
  float kmuf[192] = {0};
  uint32_t kcnt = 0;
  int kmf = 0;
  static constexpr uint32_t kCen = 1048576;
  void Init(uint64_t seed) {
    uint64_t r = seed;
    for (int a = 0; a < 128; ++a)
      for (int c = 0; c < 192; ++c) proj[a][c] = (SemRng(r) >> 31) ? 1 : -1;
  }
  // x: raw vector; kc_ok: p1 < 0.9; writes ck, returns n2
  uint32_t Make(const float* x, bool kc_ok, int8_t* ck) {
    float xc[192];
    if (kc_ok && kcnt < kCen) {
      for (int c = 0; c < 192; ++c) kmu[c] += (double)x[c];
      ++kcnt;
    }
    const double inv = kcnt ? 1.0 / (double)kcnt : 0.0;
    if (kcnt < kCen) {
      for (int c = 0; c < 192; ++c) xc[c] = x[c] - (float)(kmu[c] * inv);
    } else {
      if (!kmf) { for (int c = 0; c < 192; ++c) kmuf[c] = (float)(kmu[c] * inv); kmf = 1; }
      for (int c = 0; c < 192; ++c) xc[c] = x[c] - kmuf[c];
    }
    float m = 0.0f;
    for (int c = 0; c < 192; ++c) { const float a = fabsf(xc[c]); if (a > m) m = a; }
    const float rv = m > 0.0f ? 127.0f / m : 1.0f;
    int8_t q[192];
    for (int c = 0; c < 192; ++c) {
      float v = xc[c] * rv;
      v = v > 127.0f ? 127.0f : (v < -127.0f ? -127.0f : v);
      q[c] = (int8_t)(int)nearbyintf(v);
    }
    int32_t y[128], ym = 0;
    for (int a = 0; a < 128; ++a) {
      int32_t s = 0;
      for (int c = 0; c < 192; ++c) s += proj[a][c] * q[c];
      y[a] = s;
      const int32_t av = s < 0 ? -s : s;
      if (av > ym) ym = av;
    }
    const uint64_t mr = ym > 0 ? ((((uint64_t)1) << 37) + (uint64_t)ym - 1) / (uint64_t)ym : 0;
    uint32_t n2 = 0;
    for (int a = 0; a < 128; ++a) {
      const uint32_t u = (uint32_t)(y[a] < 0 ? -y[a] : y[a]) * 127u;
      const int32_t mm = (int32_t)(((uint64_t)u * mr) >> 37);
      const int32_t v = y[a] < 0 ? -mm : mm;
      ck[a] = (int8_t)v;
      n2 += (uint32_t)(v * v);
    }
    return n2;
  }
};

// int4 ring key (SemPut4): max |k| -> 7, rounded to nearest; low nibble first
inline void Put4(uint8_t* dst, const int8_t* k) {
  int m = 0;
  for (int a = 0; a < 128; ++a) { const int v = k[a] < 0 ? -k[a] : k[a]; if (v > m) m = v; }
  const float f = m > 0 ? 7.0f / (float)m : 0.0f;
  for (int j = 0; j < 64; ++j) {
    const int lo = (int)nearbyintf((float)k[2 * j] * f), hi = (int)nearbyintf((float)k[2 * j + 1] * f);
    dst[j] = (uint8_t)((lo & 15) | ((hi & 15) << 4));
  }
}
inline void Unpack4(const uint8_t* src, int8_t* out) {
  for (int j = 0; j < 64; ++j) {
    out[2 * j] = (int8_t)((((src[j] & 15) ^ 8)) - 8);
    out[2 * j + 1] = (int8_t)((((src[j] >> 4) ^ 8)) - 8);
  }
}
// exact int4 cosine pieces: d = sum ck * k4, kn2 = sum k4^2
inline void Dot4(const int8_t* ck, const uint8_t* kk, int32_t& d, uint32_t& kn2) {
  int32_t s = 0; uint32_t n = 0;
  for (int j = 0; j < 64; ++j) {
    const int lo = ((kk[j] & 15) ^ 8) - 8, hi = ((kk[j] >> 4) ^ 8) - 8;
    s += ck[2 * j] * lo + ck[2 * j + 1] * hi;
    n += (uint32_t)(lo * lo + hi * hi);
  }
  d = s; kn2 = n;
}
// AVX2 version (same integers as the engine's vpmaddubsw form)
struct QueryAvx {
  __m256i cev[2], cov[2], aev[2], aov[2];
  void Set(const int8_t* ck) {
    alignas(32) int8_t ce[64], co[64];
    for (int c = 0; c < 64; ++c) { ce[c] = ck[2 * c]; co[c] = ck[2 * c + 1]; }
    for (int v = 0; v < 2; ++v) {
      cev[v] = _mm256_load_si256((const __m256i*)(ce + 32 * v));
      cov[v] = _mm256_load_si256((const __m256i*)(co + 32 * v));
      aev[v] = _mm256_abs_epi8(cev[v]);
      aov[v] = _mm256_abs_epi8(cov[v]);
    }
  }
  inline void Dot(const uint8_t* kk, int32_t& d, uint32_t& kn2) const {
    const __m256i m0f = _mm256_set1_epi8(0x0F), m08 = _mm256_set1_epi8(8), one16 = _mm256_set1_epi16(1);
    __m256i da = _mm256_setzero_si256(), na = _mm256_setzero_si256();
    for (int v = 0; v < 2; ++v) {
      const __m256i x = _mm256_loadu_si256((const __m256i*)(kk + 32 * v));
      const __m256i lo = _mm256_sub_epi8(_mm256_xor_si256(_mm256_and_si256(x, m0f), m08), m08);
      const __m256i hi = _mm256_sub_epi8(_mm256_xor_si256(_mm256_and_si256(_mm256_srli_epi16(x, 4), m0f), m08), m08);
      da = _mm256_add_epi16(da, _mm256_maddubs_epi16(aev[v], _mm256_sign_epi8(lo, cev[v])));
      da = _mm256_add_epi16(da, _mm256_maddubs_epi16(aov[v], _mm256_sign_epi8(hi, cov[v])));
      const __m256i al = _mm256_abs_epi8(lo), ah = _mm256_abs_epi8(hi);
      na = _mm256_add_epi16(na, _mm256_maddubs_epi16(al, al));
      na = _mm256_add_epi16(na, _mm256_maddubs_epi16(ah, ah));
    }
    const __m256i t = _mm256_hadd_epi32(_mm256_madd_epi16(da, one16), _mm256_madd_epi16(na, one16));
    const __m128i u = _mm_add_epi32(_mm256_castsi256_si128(t), _mm256_extracti128_si256(t, 1));
    const __m128i w = _mm_hadd_epi32(u, u);
    d = _mm_cvtsi128_si32(w);
    kn2 = (uint32_t)_mm_extract_epi32(w, 1);
  }
};

// raw float vector of a record for a key variant
enum KeyVar { K_CK = 0, K_XL, K_PN, K_MM, K_X12, K_XF, K_PN12 };
inline KeyVar ParseKey(const std::string& s) {
  if (s == "ck") return K_CK;
  if (s == "xl") return K_XL;
  if (s == "pn") return K_PN;
  if (s == "mm") return K_MM;
  if (s == "x12") return K_X12;
  if (s == "xf") return K_XF;
  if (s == "pn12") return K_PN12;
  fprintf(stderr, "unknown key %s\n", s.c_str()); exit(2);
}
struct RawKey {
  std::vector<float> M;   // 192 x 192 metric for K_MM
  void LoadMetric(const std::string& p) {
    auto b = ReadAll(p);
    M.resize(192 * 192);
    memcpy(M.data(), b.data(), 192 * 192 * 4);
  }
  void Get(const Rec& r, KeyVar v, float* x) const {
    const uint16_t* h = (v == K_X12 || v == K_PN12) ? r.x12 : (v == K_XF ? r.xf : r.xl);
    for (int c = 0; c < 192; ++c) x[c] = H2F(h[c]);
    if (v == K_PN || v == K_MM || v == K_PN12) {
      double s = 0; for (int c = 0; c < 192; ++c) s += (double)x[c] * x[c];
      const float inv = (float)(1.0 / sqrt(s / 192.0 + 1e-12));
      for (int c = 0; c < 192; ++c) x[c] *= inv;
    }
    if (v == K_MM) {
      float y[192];
      for (int a = 0; a < 192; ++a) { float s = 0; for (int c = 0; c < 192; ++c) s += M[a * 192 + c] * x[c]; y[a] = s; }
      memcpy(x, y, sizeof y);
    }
  }
};

}  // namespace rep
