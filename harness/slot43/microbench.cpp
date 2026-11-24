// Slot 43: single-core cost of the pieces of a cache search, on synthetic data of the real sizes.
//   fastscan : 4-bit PQ ADC over 32 sub-quantisers (16 B codes), AVX2 pshufb, blocks of 32 codes (Quick ADC layout)
//   rerank   : exact int4 cosine of R random entries of a 2^24 x 64 B ring (1 GiB), with prefetch
//   coarse   : IMI coarse step (2 x 256 centroids of 64 dims, int8) and flat IVF (C centroids of 128 dims, int8)
//   exact    : streaming int8 dot over contiguous 128 B keys (the oracle's inner loop)
//   bucket   : release SimHash bucket scan (64 buckets x 15 slots of 16 B, random in 960 MiB)
#include <immintrin.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <chrono>
#include <vector>
#include <algorithm>
static uint64_t rs = 88172645463325252ull;
static inline uint64_t R() { rs ^= rs << 13; rs ^= rs >> 7; rs ^= rs << 17; return rs; }
static double now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
volatile uint64_t sink;

int main() {
  // ---- fast-scan: n codes in blocks of 32 (16 B x 32 = 512 B per block, transposed nibbles)
  {
    const size_t n = 1 << 22;
    std::vector<uint8_t> codes(n * 16);
    for (auto& c : codes) c = (uint8_t)R();
    alignas(32) uint8_t lut[32][16];
    for (int m = 0; m < 32; ++m) for (int c = 0; c < 16; ++c) lut[m][c] = (uint8_t)(R() & 15);
    const __m256i mask = _mm256_set1_epi8(0x0F);
    double t0 = now();
    uint64_t acc_all = 0;
    for (int rep = 0; rep < 4; ++rep) {
      for (size_t b = 0; b < n / 32; ++b) {
        const uint8_t* blk = &codes[b * 512];
        __m256i acc0 = _mm256_setzero_si256(), acc1 = _mm256_setzero_si256();
        for (int m = 0; m < 32; m += 2) {   // one 32-byte row = two sub-quantisers' nibbles of 32 codes
          const __m256i c = _mm256_loadu_si256((const __m256i*)(blk + m * 16));
          const __m256i l0 = _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i*)lut[m]));
          const __m256i l1 = _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i*)lut[m + 1]));
          const __m256i lo = _mm256_shuffle_epi8(l0, _mm256_and_si256(c, mask));
          const __m256i hi = _mm256_shuffle_epi8(l1, _mm256_and_si256(_mm256_srli_epi16(c, 4), mask));
          acc0 = _mm256_add_epi16(acc0, _mm256_unpacklo_epi8(_mm256_add_epi8(lo, hi), _mm256_setzero_si256()));
          acc1 = _mm256_add_epi16(acc1, _mm256_unpackhi_epi8(_mm256_add_epi8(lo, hi), _mm256_setzero_si256()));
        }
        const __m256i mx = _mm256_max_epu16(acc0, acc1);
        acc_all += (uint64_t)_mm256_movemask_epi8(_mm256_cmpgt_epi16(mx, _mm256_set1_epi16(400)));
      }
    }
    const double t = now() - t0;
    sink = acc_all;
    printf("fastscan_ns_per_code\t%.3f\n", t * 1e9 / (4.0 * n));
  }
  // ---- rerank: random int4 keys of a 1 GiB ring, R = 512 per query, prefetched 8 ahead
  {
    const size_t N = 1 << 24;
    std::vector<uint8_t> ring(N * 64);
    for (size_t i = 0; i < ring.size(); i += 8) { uint64_t v = R(); memcpy(&ring[i], &v, 8); }
    alignas(32) int8_t q[128];
    for (int a = 0; a < 128; ++a) q[a] = (int8_t)((int)(R() % 255) - 127);
    const int Rr = 512, Q = 20000;
    std::vector<uint32_t> ids(Rr);
    const __m256i m0f = _mm256_set1_epi8(0x0F), m08 = _mm256_set1_epi8(8), one16 = _mm256_set1_epi16(1);
    __m256i qe[2], qo[2];
    { alignas(32) int8_t e[64], o[64]; for (int c = 0; c < 64; ++c) { e[c] = q[2 * c]; o[c] = q[2 * c + 1]; }
      for (int v = 0; v < 2; ++v) { qe[v] = _mm256_load_si256((const __m256i*)(e + 32 * v)); qo[v] = _mm256_load_si256((const __m256i*)(o + 32 * v)); } }
    double t = 0; int64_t s = 0;
    for (int qq = 0; qq < Q; ++qq) {
      for (int i = 0; i < Rr; ++i) ids[i] = (uint32_t)(R() & (N - 1));
      const double t0 = now();
      for (int i = 0; i < Rr; ++i) {
        if (i + 8 < Rr) __builtin_prefetch(&ring[(size_t)ids[i + 8] * 64]);
        const uint8_t* k = &ring[(size_t)ids[i] * 64];
        __m256i da = _mm256_setzero_si256();
        for (int v = 0; v < 2; ++v) {
          const __m256i x = _mm256_loadu_si256((const __m256i*)(k + 32 * v));
          const __m256i lo = _mm256_sub_epi8(_mm256_xor_si256(_mm256_and_si256(x, m0f), m08), m08);
          const __m256i hi = _mm256_sub_epi8(_mm256_xor_si256(_mm256_and_si256(_mm256_srli_epi16(x, 4), m0f), m08), m08);
          da = _mm256_add_epi16(da, _mm256_maddubs_epi16(_mm256_abs_epi8(qe[v]), _mm256_sign_epi8(lo, qe[v])));
          da = _mm256_add_epi16(da, _mm256_maddubs_epi16(_mm256_abs_epi8(qo[v]), _mm256_sign_epi8(hi, qo[v])));
        }
        s += _mm256_extract_epi32(_mm256_madd_epi16(da, one16), 0);
      }
      t += now() - t0;
    }
    sink = (uint64_t)s;
    printf("rerank_ns_per_candidate\t%.2f\n", t * 1e9 / ((double)Q * Rr));
  }
  // ---- bucket scan of the release index: 64 random buckets of 15 x 16 B in 960 MiB, popcount distances
  {
    const size_t nb = (size_t)16 << 18;
    std::vector<uint8_t> tab(nb * 240 + 64);
    for (size_t i = 0; i + 8 <= tab.size(); i += 8) { uint64_t v = R(); memcpy(&tab[i], &v, 8); }
    const int Q = 50000;
    double t = 0; uint64_t s = 0;
    std::vector<size_t> b(64);
    for (int qq = 0; qq < Q; ++qq) {
      for (int i = 0; i < 64; ++i) b[i] = (size_t)(R() % nb);
      const double t0 = now();
      for (int i = 0; i < 8; ++i) for (int l = 0; l < 240; l += 64) __builtin_prefetch(&tab[b[i] * 240 + l]);
      for (int i = 0; i < 64; ++i) {
        if (i + 8 < 64) for (int l = 0; l < 240; l += 64) __builtin_prefetch(&tab[b[i + 8] * 240 + l]);
        const uint8_t* p = &tab[b[i] * 240];
        for (int u = 0; u < 15; ++u) { uint64_t a; memcpy(&a, p + 16 * u + 8, 8); s += (uint64_t)__builtin_popcountll(a ^ 0x5555); }
      }
      t += now() - t0;
    }
    sink = s;
    printf("bucketscan_us_per_lookup_64x15\t%.3f\n", t * 1e6 / Q);
  }
  // ---- coarse: flat IVF with C int8 centroids (C = 1024, 4096), and IMI 2 x 256 x 64
  for (int C : {1024, 4096, 512}) {
    const int D = C == 512 ? 64 : 128;   // 512 = IMI: 2 x 256 centroids of 64 dims
    std::vector<int8_t> cent((size_t)C * D);
    for (auto& c : cent) c = (int8_t)((int)(R() % 255) - 127);
    alignas(32) int8_t q[128];
    for (int a = 0; a < 128; ++a) q[a] = (int8_t)((int)(R() % 255) - 127);
    const int Q = 20000;
    std::vector<int32_t> out(C);
    const double t0 = now();
    for (int qq = 0; qq < Q; ++qq) {
      for (int c = 0; c < C; ++c) {
        const int8_t* cc = &cent[(size_t)c * D];
        __m256i acc = _mm256_setzero_si256();
        for (int v = 0; v < D / 32; ++v) {
          const __m256i x = _mm256_load_si256((const __m256i*)(q + 32 * v));
          acc = _mm256_add_epi32(acc, _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_abs_epi8(x),
                    _mm256_sign_epi8(_mm256_loadu_si256((const __m256i*)(cc + 32 * v)), x)), _mm256_set1_epi16(1)));
        }
        out[c] = _mm256_extract_epi32(acc, 0) + _mm256_extract_epi32(acc, 4);
      }
      std::nth_element(out.begin(), out.begin() + 16, out.end());
      q[qq & 127] ^= 1;
    }
    const double t = now() - t0;
    printf("coarse_%s_us_per_lookup\t%.3f\n", C == 512 ? "imi2x256" : (C == 1024 ? "ivf1024" : "ivf4096"), t * 1e6 / Q);
  }
  // ---- exact: streaming dot over contiguous 128 B int8 keys (1M keys = 128 MiB)
  {
    const size_t n = 1 << 20;
    std::vector<int8_t> keys(n * 128);
    for (auto& k : keys) k = (int8_t)((int)(R() % 16) - 8);
    alignas(32) int8_t q[128];
    for (int a = 0; a < 128; ++a) q[a] = (int8_t)((int)(R() % 255) - 127);
    const double t0 = now();
    int64_t s = 0;
    for (int rep = 0; rep < 4; ++rep)
      for (size_t i = 0; i < n; ++i) {
        __m256i acc = _mm256_setzero_si256();
        for (int v = 0; v < 4; ++v) {
          const __m256i x = _mm256_load_si256((const __m256i*)(q + 32 * v));
          acc = _mm256_add_epi16(acc, _mm256_maddubs_epi16(_mm256_abs_epi8(x), _mm256_sign_epi8(_mm256_loadu_si256((const __m256i*)(&keys[i * 128] + 32 * v)), x)));
        }
        s += _mm256_extract_epi16(acc, 0);
      }
    sink = (uint64_t)s;
    printf("exact_stream_ns_per_entry\t%.3f\n", (now() - t0) * 1e9 / (4.0 * n));
  }
  return 0;
}
