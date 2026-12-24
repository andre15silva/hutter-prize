// bench110 (slot 110, gate 1 = T039/T008): ternary / 2-bit AVX2 kernels against the shipped int4 x int8 MLP path.
//
// Reference (shipped, slot 80 candidate tree compressor/src/tf1/opt, included unchanged):
//   mlp.up   U0 = qgemv_i32 on the unpacked int8 G8 arena (biased u8 activations, exact int32 dot)
//   mlp.down D0 = qsparse4_i32 on int4 nibble columns (128 B), index list of nonzero relu^2 inputs
//            D0b = qsparse_i32 on int8 columns (192 B), the other shipped variant, for reference
// Low-bit kernels written here (one thread, AVX2 = the release build's x86-64-v3):
//   U2d   2-bit packed (4 codes per byte) decoded by shift/and, codes c = w + off as the UNSIGNED vpmaddubsw operand,
//         signed int8 activations, exact scalar correction off * sum(a).  Serves 2-bit (off 2) and ternary (off 1).
//   U2L   LUT over PAIRS of weights: 4-bit index (c0 << 2 | c1) into a 16-entry int16 table per input pair,
//         exact via lo/hi-byte vpshufb + unpack.  2 bits/weight.  2-bit or ternary codes.
//   UBSt  bit-sliced ternary: pos / neg bit planes, 4-input subset-sum LUT (16 x int16, lo/hi vpshufb), add / sub.
//   UBS2  bit-serial 2-bit (T-MAC style): planes b0, b1 of c = w + 2, tables T and 2T, exact correction -2 sum(a).
//   U2Lq  LOSSY upper bound (not a candidate: changes the network's function): U2L with the tables rounded to int8
//         in [-63, 63] (one scale per call), two lookups summed in int8, widened once (T-MAC's fast path).  Checked
//         exactly against a scalar emulation of the same integer arithmetic.
//   D2d   2-bit packed columns (64 B = 1 cache line: 192 rows x 2 bits + pad), the shipped column-pair gather with
//         codes as the unsigned vpmaddubsw operand; exact correction off * sum(processed acts).
// Every kernel's int32 outputs are checked equal to a scalar reference on every layer before timing.
//
//   bench110 check  <N> <tokens>
//   bench110 time   <N> <tokens_per_round> <rounds> <pollute_kib_per_token> <cfg,cfg,...>
//   bench110 cotenant <MiB>          (L3 co-tenant: read-modify-write sweep over a buffer until killed)
// GPL-3.0-only (includes the cmix-neif-2.0 engine kernels).
#include "qmat_dense.cpp"
#include "qmat_sparse.cpp"

#include <x86intrin.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <string>
#include <vector>

using namespace fx2::opt;

static constexpr int D = 192;
static constexpr int L = 16;
static constexpr double DENSITY = 0.14;

static void* amalloc(size_t n) {
  void* p = nullptr;
  if (posix_memalign(&p, 64, n + QMAT_TAIL_SLACK)) abort();
  memset(p, 0, n + QMAT_TAIL_SLACK);
  return p;
}

struct Rng {
  uint64_t s;
  explicit Rng(uint64_t seed) : s(seed * 0x9E3779B97F4A7C15ull + 0x1234567ull) { next(); next(); }
  inline uint64_t next() { s ^= s << 13; s ^= s >> 7; s ^= s << 17; return s; }
  inline uint32_t below(uint32_t n) { return (uint32_t)((next() >> 11) % n); }
};

static inline uint64_t tsc() { _mm_lfence(); uint64_t t = __rdtsc(); _mm_lfence(); return t; }

// =====================================================================================================================
// U2d: 2-bit packed, decode + maddubs.  Group block (8 rows) = 12 x 32 B = 384 B:
//   V1[r] (r < 8): byte j = c[r][j] | c[r][32+j] << 2 | c[r][64+j] << 4 | c[r][96+j] << 6
//   V2[r] (r < 4): byte j = c[r][128+j] | c[r][160+j] << 2 | c[r+4][128+j] << 4 | c[r+4][160+j] << 6
// =====================================================================================================================
struct U2d { uint8_t* arena; int N, ngroups, off; };

static U2d u2d_build(const int8_t* w, int N, int off) {   // w row-major [N][192], values in [-off, 3 - off]
  U2d m;
  m.N = N; m.ngroups = (N + 7) / 8; m.off = off;
  m.arena = (uint8_t*)amalloc((size_t)m.ngroups * 384);
  auto c = [&](int row, int col) -> uint32_t { return row < N ? (uint32_t)(w[(size_t)row * D + col] + off) : (uint32_t)off; };
  for (int g = 0; g < m.ngroups; g++) {
    uint8_t* b = m.arena + (size_t)g * 384;
    for (int r = 0; r < 8; r++)
      for (int j = 0; j < 32; j++)
        b[r * 32 + j] = (uint8_t)(c(8 * g + r, j) | c(8 * g + r, 32 + j) << 2 | c(8 * g + r, 64 + j) << 4 | c(8 * g + r, 96 + j) << 6);
    for (int r = 0; r < 4; r++)
      for (int j = 0; j < 32; j++)
        b[256 + r * 32 + j] = (uint8_t)(c(8 * g + r, 128 + j) | c(8 * g + r, 160 + j) << 2 | c(8 * g + r + 4, 128 + j) << 4 |
                                        c(8 * g + r + 4, 160 + j) << 6);
  }
  return m;
}

static inline int32_t sum_s8_192(const int8_t* a) {
  __m256i s = _mm256_setzero_si256();
  const __m256i ones8 = _mm256_set1_epi8(1);
  for (int c = 0; c < 6; c++) {   // maddubs(ones u8, a s8) -> pair sums
    __m256i p = _mm256_maddubs_epi16(ones8, _mm256_load_si256((const __m256i*)(a + 32 * c)));
    s = _mm256_add_epi32(s, _mm256_madd_epi16(p, _mm256_set1_epi16(1)));
  }
  __m128i x = _mm_add_epi32(_mm256_castsi256_si128(s), _mm256_extracti128_si256(s, 1));
  x = _mm_hadd_epi32(x, x); x = _mm_hadd_epi32(x, x);
  return _mm_cvtsi128_si32(x);
}

static inline __m256i reduce8(__m256i s0, __m256i s1, __m256i s2, __m256i s3, __m256i s4, __m256i s5, __m256i s6,
                              __m256i s7) {   // 8 int16 accumulators (one per row) -> 8 int32 row sums
  const __m256i ones = _mm256_set1_epi16(1);
  __m256i p01 = _mm256_hadd_epi32(_mm256_madd_epi16(s0, ones), _mm256_madd_epi16(s1, ones));
  __m256i p23 = _mm256_hadd_epi32(_mm256_madd_epi16(s2, ones), _mm256_madd_epi16(s3, ones));
  __m256i p45 = _mm256_hadd_epi32(_mm256_madd_epi16(s4, ones), _mm256_madd_epi16(s5, ones));
  __m256i p67 = _mm256_hadd_epi32(_mm256_madd_epi16(s6, ones), _mm256_madd_epi16(s7, ones));
  __m256i q0 = _mm256_hadd_epi32(p01, p23);
  __m256i q1 = _mm256_hadd_epi32(p45, p67);
  return _mm256_add_epi32(_mm256_permute2x128_si256(q0, q1, 0x20), _mm256_permute2x128_si256(q0, q1, 0x31));
}

__attribute__((noinline)) static void u2d_run(const U2d& m, const int8_t* a, int32_t* out) {
  const int32_t corr = m.off * sum_s8_192(a);
  const __m256i vcorr = _mm256_set1_epi32(corr);
  const __m256i m3 = _mm256_set1_epi8(3);
  const __m256i* A = (const __m256i*)a;
  const uint8_t* gp = m.arena;
  for (int g = 0; g < m.ngroups; g++, gp += 384) {
    const __m256i* v = (const __m256i*)gp;
    _mm_prefetch((const char*)gp + 1536, _MM_HINT_T0);
    _mm_prefetch((const char*)gp + 1600, _MM_HINT_T0);
    _mm_prefetch((const char*)gp + 1664, _MM_HINT_T0);
    _mm_prefetch((const char*)gp + 1728, _MM_HINT_T0);
    _mm_prefetch((const char*)gp + 1792, _MM_HINT_T0);
    _mm_prefetch((const char*)gp + 1856, _MM_HINT_T0);
    __m256i s[8];
    const __m256i a0 = _mm256_load_si256(A + 0), a1 = _mm256_load_si256(A + 1);
    const __m256i a2 = _mm256_load_si256(A + 2), a3 = _mm256_load_si256(A + 3);
#define U2D_ROW(r)                                                                                     \
    {                                                                                                  \
      const __m256i x = _mm256_load_si256(v + (r));                                                    \
      __m256i t = _mm256_maddubs_epi16(_mm256_and_si256(x, m3), a0);                                   \
      t = _mm256_add_epi16(t, _mm256_maddubs_epi16(_mm256_and_si256(_mm256_srli_epi16(x, 2), m3), a1)); \
      t = _mm256_add_epi16(t, _mm256_maddubs_epi16(_mm256_and_si256(_mm256_srli_epi16(x, 4), m3), a2)); \
      t = _mm256_add_epi16(t, _mm256_maddubs_epi16(_mm256_and_si256(_mm256_srli_epi16(x, 6), m3), a3)); \
      s[r] = t;                                                                                        \
    }
    U2D_ROW(0) U2D_ROW(1) U2D_ROW(2) U2D_ROW(3) U2D_ROW(4) U2D_ROW(5) U2D_ROW(6) U2D_ROW(7)
#undef U2D_ROW
    const __m256i a4 = _mm256_load_si256(A + 4), a5 = _mm256_load_si256(A + 5);
#define U2D_TAIL(r)                                                                                               \
    {                                                                                                             \
      const __m256i x = _mm256_load_si256(v + 8 + (r));                                                           \
      s[r] = _mm256_add_epi16(s[r], _mm256_maddubs_epi16(_mm256_and_si256(x, m3), a4));                           \
      s[r] = _mm256_add_epi16(s[r], _mm256_maddubs_epi16(_mm256_and_si256(_mm256_srli_epi16(x, 2), m3), a5));     \
      s[r + 4] = _mm256_add_epi16(s[r + 4], _mm256_maddubs_epi16(_mm256_and_si256(_mm256_srli_epi16(x, 4), m3), a4)); \
      s[r + 4] = _mm256_add_epi16(s[r + 4], _mm256_maddubs_epi16(_mm256_and_si256(_mm256_srli_epi16(x, 6), m3), a5)); \
    }
    U2D_TAIL(0) U2D_TAIL(1) U2D_TAIL(2) U2D_TAIL(3)
#undef U2D_TAIL
    __m256i sums = reduce8(s[0], s[1], s[2], s[3], s[4], s[5], s[6], s[7]);
    _mm256_storeu_si256((__m256i*)(out + 8 * g), _mm256_sub_epi32(sums, vcorr));
  }
}

// =====================================================================================================================
// LUT helpers.  A table = 16 int16 entries, stored as lo bytes (16) and hi bytes (16), each broadcast to 32 B.
// =====================================================================================================================
static inline void split_store(__m256i v16, uint8_t* lo32, uint8_t* hi32) {   // v16 = 16 int16 entries
  const __m256i ctl = _mm256_setr_epi8(0, 2, 4, 6, 8, 10, 12, 14, 1, 3, 5, 7, 9, 11, 13, 15,
                                       0, 2, 4, 6, 8, 10, 12, 14, 1, 3, 5, 7, 9, 11, 13, 15);
  __m256i x = _mm256_shuffle_epi8(v16, ctl);              // lane0: lo(e0..7) hi(e0..7); lane1: lo(e8..15) hi(e8..15)
  x = _mm256_permute4x64_epi64(x, _MM_SHUFFLE(3, 1, 2, 0));   // [lo e0..7, lo e8..15, hi e0..7, hi e8..15]
  const __m256i lo = _mm256_permute2x128_si256(x, x, 0x00);
  const __m256i hi = _mm256_permute2x128_si256(x, x, 0x11);
  _mm256_store_si256((__m256i*)lo32, lo);
  _mm256_store_si256((__m256i*)hi32, hi);
}

static inline void flush16(__m256i acc0, __m256i acc1, __m256i* r32) {
  // acc0 lanes = rows [0..7 | 16..23], acc1 = rows [8..15 | 24..31] (unpacklo/hi_epi8 order)
  r32[0] = _mm256_add_epi32(r32[0], _mm256_cvtepi16_epi32(_mm256_castsi256_si128(acc0)));
  r32[2] = _mm256_add_epi32(r32[2], _mm256_cvtepi16_epi32(_mm256_extracti128_si256(acc0, 1)));
  r32[1] = _mm256_add_epi32(r32[1], _mm256_cvtepi16_epi32(_mm256_castsi256_si128(acc1)));
  r32[3] = _mm256_add_epi32(r32[3], _mm256_cvtepi16_epi32(_mm256_extracti128_si256(acc1, 1)));
}

// =====================================================================================================================
// U2L: LUT over input pairs (96 pairs).  Index arena: per 32-row block, per q < 48: 32 B, byte j =
//   idx(row j, pair 2q) | idx(row j, pair 2q+1) << 4,  idx(row, p) = c(row, 2p) << 2 | c(row, 2p+1).
// Table p: T[e] = a[2p] * ((e >> 2) - off) + a[2p+1] * ((e & 3) - off).
// =====================================================================================================================
struct U2L { uint8_t* arena; int N, nblk, off; };
struct LutScratch { uint8_t* lo; uint8_t* hi; uint8_t* lo2; uint8_t* hi2; int8_t* t8; };   // 96 x 32 B each

static U2L u2l_build(const int8_t* w, int N, int off) {
  U2L m;
  m.N = N; m.nblk = (N + 31) / 32; m.off = off;
  m.arena = (uint8_t*)amalloc((size_t)m.nblk * 48 * 32);
  auto c = [&](int row, int col) -> uint32_t { return row < N ? (uint32_t)(w[(size_t)row * D + col] + off) : (uint32_t)off; };
  for (int b = 0; b < m.nblk; b++)
    for (int q = 0; q < 48; q++)
      for (int j = 0; j < 32; j++) {
        const int row = 32 * b + j;
        const uint32_t i0 = c(row, 4 * q) << 2 | c(row, 4 * q + 1);
        const uint32_t i1 = c(row, 4 * q + 2) << 2 | c(row, 4 * q + 3);
        m.arena[((size_t)b * 48 + q) * 32 + j] = (uint8_t)(i0 | i1 << 4);
      }
  return m;
}

static inline void u2l_tables(const int8_t* a, int off, uint8_t* lo, uint8_t* hi) {
  const __m256i eh = _mm256_sub_epi16(_mm256_setr_epi16(0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3), _mm256_set1_epi16((short)off));
  const __m256i el = _mm256_sub_epi16(_mm256_setr_epi16(0, 1, 2, 3, 0, 1, 2, 3, 0, 1, 2, 3, 0, 1, 2, 3), _mm256_set1_epi16((short)off));
  for (int p = 0; p < 96; p++) {
    const __m256i v = _mm256_add_epi16(_mm256_mullo_epi16(_mm256_set1_epi16(a[2 * p]), eh),
                                       _mm256_mullo_epi16(_mm256_set1_epi16(a[2 * p + 1]), el));
    split_store(v, lo + 32 * p, hi + 32 * p);
  }
}

__attribute__((noinline)) static void u2l_run(const U2L& m, const int8_t* a, LutScratch& S, int32_t* out) {
  u2l_tables(a, m.off, S.lo, S.hi);
  const __m256i m0F = _mm256_set1_epi8(0x0F);
  const __m256i* TL = (const __m256i*)S.lo;
  const __m256i* TH = (const __m256i*)S.hi;
  const uint8_t* bp = m.arena;
  for (int b = 0; b < m.nblk; b++, bp += 48 * 32) {
    __m256i r32[4] = {_mm256_setzero_si256(), _mm256_setzero_si256(), _mm256_setzero_si256(), _mm256_setzero_si256()};
    _mm_prefetch((const char*)bp + 1536 + 0, _MM_HINT_T0);
    int q = 0;
    for (int seg = 0; seg < 2; seg++) {      // flush after 31 q (31 * 1024 <= 32767), then 17
      const int qe = seg == 0 ? 31 : 48;
      __m256i acc0 = _mm256_setzero_si256(), acc1 = _mm256_setzero_si256();
      for (; q < qe; q++) {
        if ((q & 1) == 0) _mm_prefetch((const char*)bp + 1536 + 32 * q + 64, _MM_HINT_T0);
        const __m256i x = _mm256_load_si256((const __m256i*)(bp + 32 * q));
        const __m256i i0 = _mm256_and_si256(x, m0F);
        const __m256i i1 = _mm256_and_si256(_mm256_srli_epi16(x, 4), m0F);
        __m256i lo = _mm256_shuffle_epi8(_mm256_load_si256(TL + 2 * q), i0);
        __m256i hi = _mm256_shuffle_epi8(_mm256_load_si256(TH + 2 * q), i0);
        acc0 = _mm256_add_epi16(acc0, _mm256_unpacklo_epi8(lo, hi));
        acc1 = _mm256_add_epi16(acc1, _mm256_unpackhi_epi8(lo, hi));
        lo = _mm256_shuffle_epi8(_mm256_load_si256(TL + 2 * q + 1), i1);
        hi = _mm256_shuffle_epi8(_mm256_load_si256(TH + 2 * q + 1), i1);
        acc0 = _mm256_add_epi16(acc0, _mm256_unpacklo_epi8(lo, hi));
        acc1 = _mm256_add_epi16(acc1, _mm256_unpackhi_epi8(lo, hi));
      }
      flush16(acc0, acc1, r32);
    }
    for (int k = 0; k < 4; k++) _mm256_storeu_si256((__m256i*)(out + 32 * b + 8 * k), r32[k]);
  }
}

// =====================================================================================================================
// U2Lq: LOSSY bound.  Same index arena as U2L; tables rounded to int8 in [-63, 63] with one scale per call.
// out = sum_p t8[p][idx] (exact integer of the lossy arithmetic; the float result would be out * scale).
// =====================================================================================================================
static inline float u2lq_tables(const int8_t* a, int off, uint8_t* lo, uint8_t* hi, int8_t* t8) {
  // exact int16 tables (vector), one scale per call (max |T| -> 63), round-to-nearest-even, packed to int8
  const __m256i eh = _mm256_sub_epi16(_mm256_setr_epi16(0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3), _mm256_set1_epi16((short)off));
  const __m256i el = _mm256_sub_epi16(_mm256_setr_epi16(0, 1, 2, 3, 0, 1, 2, 3, 0, 1, 2, 3, 0, 1, 2, 3), _mm256_set1_epi16((short)off));
  alignas(32) int16_t tv[96 * 16];
  __m256i vmx = _mm256_set1_epi16(1);
  for (int p = 0; p < 96; p++) {
    const __m256i v = _mm256_add_epi16(_mm256_mullo_epi16(_mm256_set1_epi16(a[2 * p]), eh),
                                       _mm256_mullo_epi16(_mm256_set1_epi16(a[2 * p + 1]), el));
    _mm256_store_si256((__m256i*)(tv + 16 * p), v);
    vmx = _mm256_max_epi16(vmx, _mm256_abs_epi16(v));
  }
  __m128i m = _mm_max_epi16(_mm256_castsi256_si128(vmx), _mm256_extracti128_si256(vmx, 1));
  m = _mm_max_epi16(m, _mm_srli_si128(m, 8)); m = _mm_max_epi16(m, _mm_srli_si128(m, 4)); m = _mm_max_epi16(m, _mm_srli_si128(m, 2));
  const int mx = _mm_extract_epi16(m, 0);
  const float s = 63.0f / (float)mx;
  const __m256 vs = _mm256_set1_ps(s);
  for (int p = 0; p < 96; p++) {
    const __m256i v = _mm256_load_si256((const __m256i*)(tv + 16 * p));
    const __m256i i0 = _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(_mm256_castsi256_si128(v))), vs));
    const __m256i i1 = _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(_mm256_extracti128_si256(v, 1))), vs));
    __m256i w16 = _mm256_permute4x64_epi64(_mm256_packs_epi32(i0, i1), _MM_SHUFFLE(3, 1, 2, 0));   // 16 int16 in order
    __m128i b8 = _mm_packs_epi16(_mm256_castsi256_si128(w16), _mm256_extracti128_si256(w16, 1));    // 16 int8
    _mm256_store_si256((__m256i*)(t8 + 32 * p), _mm256_broadcastsi128_si256(b8));
  }
  (void)lo; (void)hi;
  return 1.0f / s;
}

__attribute__((noinline)) static void u2lq_run(const U2L& m, const int8_t* a, LutScratch& S, int32_t* out) {
  u2lq_tables(a, m.off, S.lo, S.hi, S.t8);
  const __m256i m0F = _mm256_set1_epi8(0x0F);
  const __m256i* T = (const __m256i*)S.t8;
  const uint8_t* bp = m.arena;
  for (int b = 0; b < m.nblk; b++, bp += 48 * 32) {
    __m256i acc0 = _mm256_setzero_si256(), acc1 = _mm256_setzero_si256();   // rows 0..15, 16..31
    for (int q = 0; q < 48; q++) {
      if ((q & 1) == 0) _mm_prefetch((const char*)bp + 1536 + 32 * q + 64, _MM_HINT_T0);
      const __m256i x = _mm256_load_si256((const __m256i*)(bp + 32 * q));
      const __m256i i0 = _mm256_and_si256(x, m0F);
      const __m256i i1 = _mm256_and_si256(_mm256_srli_epi16(x, 4), m0F);
      const __m256i s = _mm256_add_epi8(_mm256_shuffle_epi8(_mm256_load_si256(T + 2 * q), i0),
                                        _mm256_shuffle_epi8(_mm256_load_si256(T + 2 * q + 1), i1));
      acc0 = _mm256_add_epi16(acc0, _mm256_cvtepi8_epi16(_mm256_castsi256_si128(s)));
      acc1 = _mm256_add_epi16(acc1, _mm256_cvtepi8_epi16(_mm256_extracti128_si256(s, 1)));
    }
    _mm256_storeu_si256((__m256i*)(out + 32 * b), _mm256_cvtepi16_epi32(_mm256_castsi256_si128(acc0)));
    _mm256_storeu_si256((__m256i*)(out + 32 * b + 8), _mm256_cvtepi16_epi32(_mm256_extracti128_si256(acc0, 1)));
    _mm256_storeu_si256((__m256i*)(out + 32 * b + 16), _mm256_cvtepi16_epi32(_mm256_castsi256_si128(acc1)));
    _mm256_storeu_si256((__m256i*)(out + 32 * b + 24), _mm256_cvtepi16_epi32(_mm256_extracti128_si256(acc1, 1)));
  }
}

// =====================================================================================================================
// UBS: bit-sliced, 4-input subset-sum tables (48 groups).  Per 32-row block, per q < 24: plane A 32 B, plane B 32 B;
//   byte j = mask(row j, group 2q) | mask(row j, group 2q+1) << 4 (bit k of mask = plane bit of weight 4g + k).
// Ternary (mode 0): A = (w == +1), B = (w == -1); out = sum T[A] - T[B].
// 2-bit   (mode 1): c = w + 2, A = c & 1, B = c >> 1; out = sum T[A] + 2T[B] - 2 sum(a).
// =====================================================================================================================
struct UBS { uint8_t* arena; int N, nblk, mode; };

static UBS ubs_build(const int8_t* w, int N, int mode) {
  UBS m;
  m.N = N; m.nblk = (N + 31) / 32; m.mode = mode;
  m.arena = (uint8_t*)amalloc((size_t)m.nblk * 24 * 64);
  auto bits = [&](int row, int col, int plane) -> uint32_t {
    if (row >= N) return mode == 0 ? 0u : (plane == 1 ? 1u : 0u);   // zero weight: ternary 0; 2-bit c = 2 (B = 1)
    const int v = w[(size_t)row * D + col];
    if (mode == 0) return plane == 0 ? (v == 1) : (v == -1);
    const int c = v + 2;
    return plane == 0 ? (c & 1) : (c >> 1);
  };
  for (int b = 0; b < m.nblk; b++)
    for (int q = 0; q < 24; q++)
      for (int pl = 0; pl < 2; pl++)
        for (int j = 0; j < 32; j++) {
          const int row = 32 * b + j;
          uint32_t v = 0;
          for (int k = 0; k < 4; k++) v |= bits(row, 8 * q + k, pl) << k;
          for (int k = 0; k < 4; k++) v |= bits(row, 8 * q + 4 + k, pl) << (4 + k);
          m.arena[(((size_t)b * 24 + q) * 2 + pl) * 32 + j] = (uint8_t)v;
        }
  return m;
}

static inline void ubs_tables(const int8_t* a, int mode, LutScratch& S) {
  const __m256i b0 = _mm256_setr_epi16(0, -1, 0, -1, 0, -1, 0, -1, 0, -1, 0, -1, 0, -1, 0, -1);
  const __m256i b1 = _mm256_setr_epi16(0, 0, -1, -1, 0, 0, -1, -1, 0, 0, -1, -1, 0, 0, -1, -1);
  const __m256i b2 = _mm256_setr_epi16(0, 0, 0, 0, -1, -1, -1, -1, 0, 0, 0, 0, -1, -1, -1, -1);
  const __m256i b3 = _mm256_setr_epi16(0, 0, 0, 0, 0, 0, 0, 0, -1, -1, -1, -1, -1, -1, -1, -1);
  for (int g = 0; g < 48; g++) {
    __m256i v = _mm256_and_si256(_mm256_set1_epi16(a[4 * g]), b0);
    v = _mm256_add_epi16(v, _mm256_and_si256(_mm256_set1_epi16(a[4 * g + 1]), b1));
    v = _mm256_add_epi16(v, _mm256_and_si256(_mm256_set1_epi16(a[4 * g + 2]), b2));
    v = _mm256_add_epi16(v, _mm256_and_si256(_mm256_set1_epi16(a[4 * g + 3]), b3));
    split_store(v, S.lo + 32 * g, S.hi + 32 * g);
    if (mode == 1) split_store(_mm256_add_epi16(v, v), S.lo2 + 32 * g, S.hi2 + 32 * g);
  }
}

template <int MODE>
__attribute__((noinline)) static void ubs_run(const UBS& m, const int8_t* a, LutScratch& S, int32_t* out) {
  ubs_tables(a, MODE, S);
  const __m256i vcorr = _mm256_set1_epi32(MODE == 1 ? 2 * sum_s8_192(a) : 0);
  const __m256i m0F = _mm256_set1_epi8(0x0F);
  const __m256i* TL = (const __m256i*)S.lo;
  const __m256i* TH = (const __m256i*)S.hi;
  const __m256i* TL2 = (const __m256i*)(MODE == 1 ? S.lo2 : S.lo);
  const __m256i* TH2 = (const __m256i*)(MODE == 1 ? S.hi2 : S.hi);
  // per q the int16 lanes move by <= 2 * (512 + 512) (ternary) or 2 * (512 + 1024) (2-bit)
  constexpr int FL = MODE == 1 ? 10 : 15;
  const uint8_t* bp = m.arena;
  for (int b = 0; b < m.nblk; b++, bp += 24 * 64) {
    __m256i r32[4] = {_mm256_setzero_si256(), _mm256_setzero_si256(), _mm256_setzero_si256(), _mm256_setzero_si256()};
    int q = 0;
    while (q < 24) {
      const int qe = std::min(24, q + FL);
      __m256i acc0 = _mm256_setzero_si256(), acc1 = _mm256_setzero_si256();
      for (; q < qe; q++) {
        _mm_prefetch((const char*)bp + 1536 + 64 * q, _MM_HINT_T0);
        const __m256i xa = _mm256_load_si256((const __m256i*)(bp + 64 * q));
        const __m256i xb = _mm256_load_si256((const __m256i*)(bp + 64 * q + 32));
        const __m256i ia0 = _mm256_and_si256(xa, m0F), ia1 = _mm256_and_si256(_mm256_srli_epi16(xa, 4), m0F);
        const __m256i ib0 = _mm256_and_si256(xb, m0F), ib1 = _mm256_and_si256(_mm256_srli_epi16(xb, 4), m0F);
        const int g0 = 2 * q, g1 = 2 * q + 1;
        __m256i lo, hi;
        lo = _mm256_shuffle_epi8(_mm256_load_si256(TL + g0), ia0);
        hi = _mm256_shuffle_epi8(_mm256_load_si256(TH + g0), ia0);
        acc0 = _mm256_add_epi16(acc0, _mm256_unpacklo_epi8(lo, hi));
        acc1 = _mm256_add_epi16(acc1, _mm256_unpackhi_epi8(lo, hi));
        lo = _mm256_shuffle_epi8(_mm256_load_si256(TL + g1), ia1);
        hi = _mm256_shuffle_epi8(_mm256_load_si256(TH + g1), ia1);
        acc0 = _mm256_add_epi16(acc0, _mm256_unpacklo_epi8(lo, hi));
        acc1 = _mm256_add_epi16(acc1, _mm256_unpackhi_epi8(lo, hi));
        lo = _mm256_shuffle_epi8(_mm256_load_si256(TL2 + g0), ib0);
        hi = _mm256_shuffle_epi8(_mm256_load_si256(TH2 + g0), ib0);
        if (MODE == 0) {
          acc0 = _mm256_sub_epi16(acc0, _mm256_unpacklo_epi8(lo, hi));
          acc1 = _mm256_sub_epi16(acc1, _mm256_unpackhi_epi8(lo, hi));
        } else {
          acc0 = _mm256_add_epi16(acc0, _mm256_unpacklo_epi8(lo, hi));
          acc1 = _mm256_add_epi16(acc1, _mm256_unpackhi_epi8(lo, hi));
        }
        lo = _mm256_shuffle_epi8(_mm256_load_si256(TL2 + g1), ib1);
        hi = _mm256_shuffle_epi8(_mm256_load_si256(TH2 + g1), ib1);
        if (MODE == 0) {
          acc0 = _mm256_sub_epi16(acc0, _mm256_unpacklo_epi8(lo, hi));
          acc1 = _mm256_sub_epi16(acc1, _mm256_unpackhi_epi8(lo, hi));
        } else {
          acc0 = _mm256_add_epi16(acc0, _mm256_unpacklo_epi8(lo, hi));
          acc1 = _mm256_add_epi16(acc1, _mm256_unpackhi_epi8(lo, hi));
        }
      }
      flush16(acc0, acc1, r32);
    }
    for (int k = 0; k < 4; k++) _mm256_storeu_si256((__m256i*)(out + 32 * b + 8 * k), _mm256_sub_epi32(r32[k], vcorr));
  }
}

// =====================================================================================================================
// D2d: 2-bit packed columns for the sparse down projection (d_out 192).  Column = 64 B (one cache line):
//   v0 byte j (j < 32) = c[j] | c[32+j] << 2 | c[64+j] << 4 | c[96+j] << 6;  v1 byte j = c[128+j] | c[160+j] << 2.
// Column pairs as in the shipped kernel: unpack the two columns' codes byte-wise, maddubs(unsigned codes, act pair).
// Accumulators: field f of v0 -> rows 32f + {0..7,16..23} (lo) and 32f + {8..15,24..31} (hi); v1 fields 0, 1 -> 128.., 160..
// =====================================================================================================================
struct D2d { uint8_t* cols; int N, off; };

static D2d d2d_build(const int8_t* w, int N, int off) {   // w row-major [192][N]
  D2d m;
  m.N = N; m.off = off;
  m.cols = (uint8_t*)amalloc((size_t)N * 64);
  for (int i = 0; i < N; i++) {
    uint8_t* c = m.cols + (size_t)i * 64;
    auto cd = [&](int r) -> uint32_t { return (uint32_t)(w[(size_t)r * N + i] + off); };
    for (int j = 0; j < 32; j++) {
      c[j] = (uint8_t)(cd(j) | cd(32 + j) << 2 | cd(64 + j) << 4 | cd(96 + j) << 6);
      c[32 + j] = (uint8_t)(cd(128 + j) | cd(160 + j) << 2);
    }
  }
  return m;
}

__attribute__((noinline)) static void d2d_run(const D2d& m, const uint8_t* q8, const uint16_t* idx, int nnz, int32_t* out) {
  alignas(64) int32_t acc[192];
  memset(acc, 0, sizeof(acc));
  const __m256i m3 = _mm256_set1_epi8(3);
  __m256i A[12];
  for (int k = 0; k < 12; k++) A[k] = _mm256_setzero_si256();
  uint32_t asum = 0;
  auto flush = [&]() {
    // A[2f] = rows 32f + [0..7 | 16..23], A[2f+1] = rows 32f + [8..15 | 24..31]
    for (int f = 0; f < 6; f++) {
      const int base = 32 * f;
      __m256i x = A[2 * f], y = A[2 * f + 1];
      __m256i* p = (__m256i*)(acc + base);
      p[0] = _mm256_add_epi32(p[0], _mm256_cvtepi16_epi32(_mm256_castsi256_si128(x)));
      p[2] = _mm256_add_epi32(p[2], _mm256_cvtepi16_epi32(_mm256_extracti128_si256(x, 1)));
      p[1] = _mm256_add_epi32(p[1], _mm256_cvtepi16_epi32(_mm256_castsi256_si128(y)));
      p[3] = _mm256_add_epi32(p[3], _mm256_cvtepi16_epi32(_mm256_extracti128_si256(y, 1)));
      A[2 * f] = _mm256_setzero_si256(); A[2 * f + 1] = _mm256_setzero_si256();
    }
  };
#define D2D_FIELD(W, X, SH, F)                                                              \
  {                                                                                         \
    const __m256i wl = SH ? _mm256_and_si256(_mm256_srli_epi16(W, SH), m3) : _mm256_and_si256(W, m3); \
    const __m256i xl = SH ? _mm256_and_si256(_mm256_srli_epi16(X, SH), m3) : _mm256_and_si256(X, m3); \
    A[2 * (F)] = _mm256_add_epi16(A[2 * (F)], _mm256_maddubs_epi16(_mm256_unpacklo_epi8(wl, xl), av));     \
    A[2 * (F) + 1] = _mm256_add_epi16(A[2 * (F) + 1], _mm256_maddubs_epi16(_mm256_unpackhi_epi8(wl, xl), av)); \
  }
  auto pair = [&](uint32_t i0, uint32_t i1, uint32_t v0, uint32_t v1) {
    const __m256i* c0 = (const __m256i*)(m.cols + 64u * i0);
    const __m256i* c1 = (const __m256i*)(m.cols + 64u * i1);
    const __m256i av = _mm256_set1_epi16((short)(v0 | (v1 << 8)));
    const __m256i w0 = _mm256_load_si256(c0), x0 = _mm256_load_si256(c1);
    const __m256i w1 = _mm256_load_si256(c0 + 1), x1 = _mm256_load_si256(c1 + 1);
    D2D_FIELD(w0, x0, 0, 0)
    D2D_FIELD(w0, x0, 2, 1)
    D2D_FIELD(w0, x0, 4, 2)
    D2D_FIELD(w0, x0, 6, 3)
    D2D_FIELD(w1, x1, 0, 4)
    D2D_FIELD(w1, x1, 2, 5)
  };
#undef D2D_FIELD
  // lane bound: 2 * 3 * 127 = 762 per pair -> 40 pairs < 32767
  constexpr int FLUSH = 40;
  const int npairs = nnz / 2;
  int p = 0;
  while (p < npairs) {
    const int end = std::min(p + FLUSH, npairs);
    for (; p < end; p++) {
      const uint32_t i0 = idx[2 * p], i1 = idx[2 * p + 1];
      _mm_prefetch((const char*)m.cols + 64u * idx[2 * (p + PF_PAIRS_AHEAD)], _MM_HINT_T0);
      _mm_prefetch((const char*)m.cols + 64u * idx[2 * (p + PF_PAIRS_AHEAD) + 1], _MM_HINT_T0);
      const uint32_t v0 = q8[i0], v1 = q8[i1];
      asum += v0 + v1;
      pair(i0, i1, v0, v1);
    }
    flush();
  }
  if (nnz & 1) {
    const uint32_t i0 = idx[nnz - 1];
    const uint32_t v0 = q8[i0];
    asum += v0;
    pair(i0, i0, v0, 0);
    flush();
  }
  const int32_t corr = (int32_t)(m.off * asum);
  for (int r = 0; r < 192; r++) out[r] = acc[r] - corr;
}

// =====================================================================================================================
// model: 16 layers, every format
// =====================================================================================================================
struct Layer {
  std::vector<int8_t> wu4, wd4;     // int4 [-7,7]: up [N][192], down [192][N]
  std::vector<int8_t> wu2, wd2;     // 2-bit {-2..1}
  std::vector<int8_t> wut;          // ternary {-1,0,1}
  QDense U0;
  QSparse4 D0;
  QSparse D0b;
  U2d u2d; U2L u2l; UBS ubst, ubs2;
  D2d d2d;
};

struct Model {
  int N;
  std::vector<Layer> Ls;
};

static Model build_model(int N, uint64_t seed) {
  Model M;
  M.N = N;
  M.Ls.resize(L);
  Rng r(seed);
  std::vector<float> fold_up(N + 64, 1.0f), fold_dn(192, 1.0f);
  for (int l = 0; l < L; l++) {
    Layer& y = M.Ls[l];
    y.wu4.resize((size_t)N * D); y.wd4.resize((size_t)D * N);
    y.wu2.resize((size_t)N * D); y.wd2.resize((size_t)D * N); y.wut.resize((size_t)N * D);
    for (auto& v : y.wu4) v = (int8_t)((int)r.below(15) - 7);
    for (auto& v : y.wd4) v = (int8_t)((int)r.below(15) - 7);
    for (auto& v : y.wu2) v = (int8_t)((int)r.below(4) - 2);
    for (auto& v : y.wd2) v = (int8_t)((int)r.below(4) - 2);
    for (auto& v : y.wut) v = (int8_t)((int)r.below(3) - 1);
    uint8_t* ua = (uint8_t*)amalloc(qdense_bytes(N, D));
    y.U0 = qdense_build(ua, y.wu4.data(), fold_up.data(), N, D, true);
    float* f4 = (float*)amalloc(192 * 4);
    uint8_t* c4 = (uint8_t*)amalloc(qsparse4_bytes(N));
    y.D0 = qsparse4_build(c4, f4, y.wd4.data(), fold_dn.data(), 192, N);
    float* f8 = (float*)amalloc(192 * 4);
    int8_t* c8 = (int8_t*)amalloc(qsparse_bytes(N));
    y.D0b = qsparse_build(c8, f8, y.wd4.data(), fold_dn.data(), 192, N);
    y.u2d = u2d_build(y.wu2.data(), N, 2);
    y.u2l = u2l_build(y.wu2.data(), N, 2);
    y.ubst = ubs_build(y.wut.data(), N, 0);
    y.ubs2 = ubs_build(y.wu2.data(), N, 1);
    y.d2d = d2d_build(y.wd2.data(), N, 2);
  }
  return M;
}

// per-token inputs of every layer
struct Inputs {
  int N;
  int8_t* qa;        // [L][192] signed
  uint8_t* qa_b;     // [L][192] biased u8 (shipped up)
  uint8_t* q8;       // [L][Npad] raw u8 relu^2 codes
  uint16_t* idx;     // [L][Npad + 64]
  int nnz[L];
  size_t npad;
};

static Inputs alloc_inputs(int N) {
  Inputs I;
  I.N = N;
  I.npad = (size_t)((N + 63) / 64 * 64);
  I.qa = (int8_t*)amalloc(L * 192);
  I.qa_b = (uint8_t*)amalloc(L * 192);
  I.q8 = (uint8_t*)amalloc(L * I.npad);
  I.idx = (uint16_t*)amalloc(L * (I.npad + 64) * 2);
  return I;
}

static void make_inputs(Inputs& I, uint64_t seed) {
  Rng r(seed);
  const uint32_t thr = (uint32_t)(DENSITY * 65536.0);
  for (int l = 0; l < L; l++) {
    int8_t* a = I.qa + l * 192;
    uint8_t* ab = I.qa_b + l * 192;
    for (int i = 0; i < 192; i++) { a[i] = (int8_t)(r.below(256) - 128); ab[i] = (uint8_t)(a[i] + 128); }
    uint8_t* q = I.q8 + l * I.npad;
    uint16_t* ix = I.idx + l * (I.npad + 64);
    int n = 0;
    for (int i = 0; i < I.N; i++) {
      const uint64_t x = r.next();
      if ((uint32_t)(x & 0xFFFF) < thr) { q[i] = (uint8_t)(1 + (x >> 16) % 127); ix[n++] = (uint16_t)i; }
      else q[i] = 0;
    }
    for (int k = n; k < n + 64; k++) ix[k] = 0;
    I.nnz[l] = n;
  }
}

// =====================================================================================================================
// configurations: (up kernel, down kernel)
// =====================================================================================================================
enum UpK { UK_U0, UK_U2D, UK_U2L, UK_UBST, UK_UBS2, UK_U2LQ, UK_NONE };
enum DnK { DK_D0, DK_D0B, DK_D2D, DK_NONE };
struct Cfg { const char* name; UpK u; DnK d; };
static const Cfg CFGS[] = {
    {"P0", UK_U0, DK_D0},       // shipped
    {"P0b", UK_U0, DK_D0B},     // shipped up + shipped int8-column down
    {"P2d", UK_U2D, DK_D2D},    // 2-bit decode up + 2-bit columns down
    {"P2L", UK_U2L, DK_D2D},    // LUT pairs up
    {"PBSt", UK_UBST, DK_D2D},  // bit-sliced ternary up (down: ternary stored as 2-bit columns)
    {"PBS2", UK_UBS2, DK_D2D},  // bit-serial 2-bit up
    {"P2Lq", UK_U2LQ, DK_D2D},  // lossy int8-table bound
};

struct Ctx {
  Model* M;
  Inputs* I;
  LutScratch S;
  int32_t* out;
};

static inline void run_up(Ctx& c, UpK k, int l) {
  Layer& y = c.M->Ls[l];
  const int8_t* a = c.I->qa + l * 192;
  switch (k) {
    case UK_U0: qgemv_i32(y.U0, c.I->qa_b + l * 192, c.out); break;
    case UK_U2D: u2d_run(y.u2d, a, c.out); break;
    case UK_U2L: u2l_run(y.u2l, a, c.S, c.out); break;
    case UK_UBST: ubs_run<0>(y.ubst, a, c.S, c.out); break;
    case UK_UBS2: ubs_run<1>(y.ubs2, a, c.S, c.out); break;
    case UK_U2LQ: u2lq_run(y.u2l, a, c.S, c.out); break;
    default: break;
  }
}

static inline void run_dn(Ctx& c, DnK k, int l) {
  Layer& y = c.M->Ls[l];
  const uint8_t* q = c.I->q8 + l * c.I->npad;
  const uint16_t* ix = c.I->idx + l * (c.I->npad + 64);
  const int n = c.I->nnz[l];
  switch (k) {
    case DK_D0: qsparse4_i32(y.D0, q, ix, n, c.out + 4096); break;
    case DK_D0B: qsparse_i32(y.D0b, q, ix, n, c.out + 4096); break;
    case DK_D2D: d2d_run(y.d2d, q, ix, n, c.out + 4096); break;
    default: break;
  }
}

static LutScratch alloc_scratch() {
  LutScratch S;
  S.lo = (uint8_t*)amalloc(96 * 32); S.hi = (uint8_t*)amalloc(96 * 32);
  S.lo2 = (uint8_t*)amalloc(96 * 32); S.hi2 = (uint8_t*)amalloc(96 * 32);
  S.t8 = (int8_t*)amalloc(96 * 32);
  return S;
}

// ------------------------------------------------------------------ scalar references
static long ref_up(const int8_t* w, const int8_t* a, int row) {
  long s = 0;
  for (int i = 0; i < D; i++) s += (long)w[(size_t)row * D + i] * a[i];
  return s;
}
static long ref_dn(const int8_t* w, int N, const uint8_t* q, int row) {
  long s = 0;
  for (int i = 0; i < N; i++) s += (long)w[(size_t)row * N + i] * q[i];
  return s;
}
static long ref_u2lq(const int8_t* w, const int8_t* t8, int row) {   // scalar emulation of the lossy integer sum
  long s = 0;
  for (int p = 0; p < 96; p++) {
    const int e = (w[(size_t)row * D + 2 * p] + 2) << 2 | (w[(size_t)row * D + 2 * p + 1] + 2);
    s += t8[32 * p + e];
  }
  return s;
}

static int do_check(int N, int tokens) {
  Model M = build_model(N, 110);
  Inputs I = alloc_inputs(N);
  Ctx c{&M, &I, alloc_scratch(), (int32_t*)amalloc(8192 * 4)};
  long bad = 0, checked = 0;
  double qerr = 0, qnorm = 0;
  for (int t = 0; t < tokens; t++) {
    make_inputs(I, 1000 + t);
    for (int l = 0; l < L; l++) {
      Layer& y = M.Ls[l];
      const int8_t* a = I.qa + l * 192;
      for (int k = UK_U0; k < UK_NONE; k++) {
        run_up(c, (UpK)k, l);
        for (int row = 0; row < N; row++) {
          long ref;
          switch (k) {
            case UK_U0: ref = ref_up(y.wu4.data(), a, row); break;
            case UK_UBST: ref = ref_up(y.wut.data(), a, row); break;
            case UK_U2LQ: ref = ref_u2lq(y.wu2.data(), c.S.t8, row); break;
            default: ref = ref_up(y.wu2.data(), a, row); break;
          }
          checked++;
          if (c.out[row] != ref) {
            if (bad < 10) fprintf(stderr, "MISMATCH up k=%d l=%d row=%d got %d ref %ld\n", k, l, row, c.out[row], ref);
            bad++;
          }
          if (k == UK_U2LQ) {   // how lossy: rescaled lossy sum vs the exact dot
            int mx = 1;
            for (int p = 0; p < 96; p++) for (int e = 0; e < 16; e++) mx = std::max(mx, std::abs(a[2 * p] * ((e >> 2) - 2) + a[2 * p + 1] * ((e & 3) - 2)));
            const double ex = (double)ref_up(y.wu2.data(), a, row), ap = (double)c.out[row] * mx / 63.0;
            qerr += (ap - ex) * (ap - ex); qnorm += ex * ex;
          }
        }
      }
      for (int k = DK_D0; k < DK_NONE; k++) {
        run_dn(c, (DnK)k, l);
        for (int row = 0; row < 192; row++) {
          const long ref = ref_dn(k == DK_D2D ? y.wd2.data() : y.wd4.data(), N, I.q8 + l * I.npad, row);
          checked++;
          if (c.out[4096 + row] != ref) {
            if (bad < 10) fprintf(stderr, "MISMATCH dn k=%d l=%d row=%d got %d ref %ld\n", k, l, row, c.out[4096 + row], ref);
            bad++;
          }
        }
      }
    }
  }
  printf("check N=%d tokens=%d outputs=%ld mismatches=%ld lossy_rel_rms=%.4f\n", N, tokens, checked, bad,
         std::sqrt(qerr / std::max(qnorm, 1.0)));
  return bad ? 1 : 0;
}

// ------------------------------------------------------------------ timing
static uint8_t* g_poll = nullptr;
static size_t g_poll_bytes = 64ull << 20, g_poll_pos = 0;
static void pollute(size_t kib) {
  if (!kib) return;
  const size_t n = kib * 1024;
  volatile uint64_t sink = 0;
  for (size_t i = 0; i < n; i += 64) {
    uint64_t* p = (uint64_t*)(g_poll + g_poll_pos);
    sink += *p; *p += 1;
    g_poll_pos = (g_poll_pos + 64 * 97) % g_poll_bytes;   // stride over the 64 MiB buffer
  }
  (void)sink;
}

static int do_time(int N, int tokens, int rounds, size_t pkib, const std::string& cfgs) {
  std::vector<int> sel;
  for (int k = 0; k < (int)(sizeof(CFGS) / sizeof(CFGS[0])); k++)
    if (cfgs == "all" || ("," + cfgs + ",").find(std::string(",") + CFGS[k].name + ",") != std::string::npos) sel.push_back(k);
  Model M = build_model(N, 110);
  Inputs I = alloc_inputs(N);
  Ctx c{&M, &I, alloc_scratch(), (int32_t*)amalloc(8192 * 4)};
  g_poll = (uint8_t*)amalloc(g_poll_bytes);
  size_t bytes_u0 = 0, bytes_d0 = 0;
  for (auto& y : M.Ls) { bytes_u0 += y.U0.bytes; bytes_d0 += qsparse4_bytes(N); }
  printf("#N=%d tokens=%d rounds=%d pollute_kib=%zu shipped_arena_MB=%.2f lowbit_arena_MB=%.2f\n", N, tokens, rounds, pkib,
         (bytes_u0 + bytes_d0) / 1e6, (double)L * ((M.Ls[0].u2l.nblk * 48 * 32) + N * 64) / 1e6);
  printf("N\tpollute_kib\tround\tcfg\tup_cyc_per_tok\tdn_cyc_per_tok\tnnz_mean\n");
  const int C = (int)sel.size();
  for (int rd = -1; rd < rounds; rd++) {   // round -1 = warm-up, not printed
    for (int ci = 0; ci < C; ci++) {
      const Cfg& cf = CFGS[sel[(ci + (rd < 0 ? 0 : rd)) % C]];   // rotate the order every round
      uint64_t cu = 0, cd = 0, nz = 0;
      for (int t = 0; t < tokens; t++) {
        make_inputs(I, (uint64_t)(rd + 7) * 1000003ull + t);
        pollute(pkib);
        for (int l = 0; l < L; l++) {
          const uint64_t t0 = tsc();
          run_up(c, cf.u, l);
          const uint64_t t1 = tsc();
          run_dn(c, cf.d, l);
          const uint64_t t2 = tsc();
          cu += t1 - t0; cd += t2 - t1; nz += I.nnz[l];
        }
      }
      if (rd >= 0)
        printf("%d\t%zu\t%d\t%s\t%.1f\t%.1f\t%.1f\n", N, pkib, rd, cf.name, (double)cu / tokens, (double)cd / tokens,
               (double)nz / tokens / L);
    }
    fflush(stdout);
  }
  return 0;
}

static int do_cotenant(size_t mib) {
  const size_t n = mib << 20;
  uint64_t* b = (uint64_t*)amalloc(n);
  const size_t words = n / 8;
  uint64_t x = 1;
  for (;;) {   // read-modify-write sweep, one word per cache line, killed by the driver
    for (size_t i = 0; i < words; i += 8) { x += b[i]; b[i] = x; }
  }
  return 0;
}

int main(int argc, char** argv) {
  if (argc >= 4 && !strcmp(argv[1], "check")) return do_check(atoi(argv[2]), atoi(argv[3]));
  if (argc >= 7 && !strcmp(argv[1], "time")) return do_time(atoi(argv[2]), atoi(argv[3]), atoi(argv[4]), (size_t)atol(argv[5]), argv[6]);
  if (argc >= 3 && !strcmp(argv[1], "cotenant")) return do_cotenant((size_t)atol(argv[2]));
  fprintf(stderr, "usage: bench110 check N tokens | time N tokens rounds pollute_kib cfgs | cotenant MiB\n");
  return 2;
}
