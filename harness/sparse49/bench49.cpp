// bench49 (slot 49): timing of sparse-and-wide int4 MLPs against the engine's dense MLP path.
//
// One token at a time, sequential, layers 0..15 per token, the engine's own kernels and arena layouts
// (qmat_dense.cpp run_g8 + relu2q epilogue for mlp.up; qmat_sparse.cpp int4 column gather for mlp.down).
// Real data: the 16 mlp.up arenas and the per-row up inputs q5 / relu^2 codes q of slot 29's row29 dump
// (runs/29/dump_18423234: arena.bin, mlp.bin).  The mlp.down weights are random int4 (timing does not
// depend on their values; the activation index lists are real).
//
// Configurations (per layer and token):
//   C0  dense 1024:   up = qgemv_relu2q (1024 x 192 G8), down = qsparse4_add over 1024 columns
//   C1  wide dense:   up 2048 x 192 dense with 50 % zeros (two engine calls), down over 2048 columns
//   C2  4:8 per row:  up 2048 rows x 96 kept per row (pshufb gather of the activations per row, byte ctrl),
//                     down 2048 columns compressed to 96 kept rows (4:8 along rows, pshufb expansion, byte ctrl)
//   C2n as C2 with the up gather ctrl stored as nibbles (16 B per row-chunk instead of 32 B)
//   C3  4:8 shared:   up 2048 rows, the 4:8 pattern shared by the 8 rows of a G8 group (gather once per group);
//                     down compressed columns with ONE ctrl for all columns of a layer (lower bound of the
//                     compressed-column cost)
//   C4  CSR up:       unstructured 50 %, scalar CSR (u8 column index + s8 weight) for 2048 rows; down as C1
// The wide down input = the codes of two real rows of the same layer side by side (same density).
//
//   bench49 <arena.bin> <mlp.bin> <tokens> <thrash_kib> <config+config+...>   (C0 first: the reference)
// GPL-3.0-only (includes the cmix-neif-2.0 engine kernels).
#include "../../compressor/src/tf1/opt/qmat_dense.cpp"
#include "../../compressor/src/tf1/opt/qmat_sparse.cpp"

#include <x86intrin.h>
#include <time.h>

#include <algorithm>
#include <random>
#include <string>
#include <vector>

using namespace fx2::opt;

static void* amalloc(size_t n) {
  void* p = nullptr;
  if (posix_memalign(&p, 64, n + QMAT_TAIL_SLACK)) abort();
  memset(p, 0, n + QMAT_TAIL_SLACK);
  return p;
}

struct UpArena {   // decoded real layer
  std::vector<int8_t> W;   // 1024 x 192
  std::vector<float> scale;
  float s_next;
};

static std::vector<UpArena> read_arenas(const char* path) {
  std::vector<UpArena> out(16);
  FILE* f = fopen(path, "rb");
  if (!f) { perror(path); exit(1); }
  for (;;) {
    int32_t h[8];
    if (fread(h, 4, 8, f) != 8) break;
    float s; uint64_t nb;
    if (fread(&s, 4, 1, f) != 1 || fread(&nb, 8, 1, f) != 1) abort();
    std::vector<uint8_t> buf(nb);
    if (fread(buf.data(), 1, nb, f) != nb) abort();
    const int l = h[0], d_out = h[1], ng = h[6];
    UpArena& a = out[l];
    a.W.assign((size_t)d_out * 192, 0);
    a.scale.assign(d_out, 0.f);
    a.s_next = s;
    const size_t gb = 64 + 6 * 256;
    for (int g = 0; g < ng; g++) {
      const uint8_t* b = buf.data() + g * gb;
      for (int r = 0; r < 8; r++) a.scale[g * 8 + r] = ((const float*)(b + 32))[r];
      const int8_t* w = (const int8_t*)(b + 64);
      for (int c = 0; c < 6; c++)
        for (int r = 0; r < 8; r++)
          for (int j = 0; j < 32; j++) a.W[(size_t)(g * 8 + r) * 192 + 32 * c + j] = w[(c * 8 + r) * 32 + j];
    }
  }
  fclose(f);
  return out;
}

// ---------------------------------------------------------------------------------------------------------
// relu^2 epilogue of the engine (phase 2a + 2b of qgemv_relu2q), any number of 32-row blocks
static int phase2(const float* y, int rows, float s_next, uint8_t* q_out, uint16_t* idx_out) {
  const __m256 vs = _mm256_set1_ps(s_next), v127 = _mm256_set1_ps(127.0f), vz = _mm256_setzero_ps();
  const int ng = rows / 8;
  for (int g = 0; g < ng; g += 2) {
    __m256 y0 = _mm256_max_ps(_mm256_load_ps(y + 8 * g), vz);
    __m256 y1 = _mm256_max_ps(_mm256_load_ps(y + 8 * g + 8), vz);
    __m256 t0 = _mm256_div_ps(_mm256_mul_ps(y0, y0), vs);
    __m256 t1 = _mm256_div_ps(_mm256_mul_ps(y1, y1), vs);
    __m256i q0 = _mm256_cvtps_epi32(_mm256_min_ps(t0, v127));
    __m256i q1 = _mm256_cvtps_epi32(_mm256_min_ps(t1, v127));
    __m256i q16 = _mm256_packs_epi32(q0, q1);
    q16 = _mm256_permute4x64_epi64(q16, _MM_SHUFFLE(3, 1, 2, 0));
    __m128i q8v = _mm_packus_epi16(_mm256_castsi256_si128(q16), _mm256_extracti128_si256(q16, 1));
    _mm_storeu_si128(reinterpret_cast<__m128i*>(q_out + 8 * g), q8v);
  }
  int nnz = 0;
  for (int b = 0; b < rows / 32; b++) {
    __m256i v = _mm256_load_si256(reinterpret_cast<const __m256i*>(q_out + 32 * b));
    uint32_t mk = ~static_cast<uint32_t>(_mm256_movemask_epi8(_mm256_cmpeq_epi8(v, _mm256_setzero_si256())));
    for (int k = 0; k < 4; k++) {
      const uint32_t m8 = (mk >> (8 * k)) & 0xFF;
      __m128i lut = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(g_bitpos.t[m8]));
      __m128i i16 = _mm_add_epi16(_mm_cvtepu8_epi16(lut), _mm_set1_epi16(static_cast<short>(32 * b + 8 * k)));
      _mm_storeu_si128(reinterpret_cast<__m128i*>(idx_out + nnz), i16);
      nnz += __builtin_popcount(m8);
    }
  }
  return nnz;
}

// ---------------------------------------------------------------------------------------------------------
// 4:8 per-row up kernel.  Activation relayout per token (64-input block k):
//   A_k = [x[64k+0..15] | x[64k+32..47]],  B_k = [x[64k+16..31] | x[64k+48..63]]
// row-chunk ctrl (32 B): lane L bytes 0..7 index A lane L, bytes 8..15 index B lane L;
// gathered = blend32(pshufb(A,ctrl), pshufb(B,ctrl), 0xCC): lane L = 16 kept inputs of x[64k+32L ..+31].
// Group block (8 rows): [corr 8 x i32 | scale 8 x f32 | for c<3: for r<8: ctrl 32 B, w 32 B]   (1600 B)
// nibble variant:       [corr | scale | for c<3: for r<8: ctrl 16 B (nibbles), w 32 B]          (1216 B)
// shared variant (G8):  [corr | scale | for c<3: ctrl 32 B, for r<8: w 32 B]                     (928 B)
struct Sp48 {
  uint8_t* arena;
  int rows, ngroups;
  size_t gb;
  int mode;   // 0 byte ctrl per row, 1 nibble ctrl per row, 2 ctrl shared by the group
};

static inline void relayout(const uint8_t* x, __m256i* A, __m256i* B) {
  for (int k = 0; k < 3; k++) {
    const __m256i lo = _mm256_load_si256((const __m256i*)(x + 64 * k));        // x0..31
    const __m256i hi = _mm256_load_si256((const __m256i*)(x + 64 * k + 32));   // x32..63
    A[k] = _mm256_permute2x128_si256(lo, hi, 0x20);   // [x0..15 | x32..47]
    B[k] = _mm256_permute2x128_si256(lo, hi, 0x31);   // [x16..31 | x48..63]
  }
}

template <int MODE>
static void sp48_y(const Sp48& m, const uint8_t* x, float* y) {
  __m256i A[3], B[3];
  relayout(x, A, B);
  const __m256i ones = _mm256_set1_epi16(1);
  const __m256i m0F = _mm256_set1_epi8(0x0F);
  const uint8_t* gp = m.arena;
  for (int g = 0; g < m.ngroups; g++, gp += m.gb) {
    _mm_prefetch((const char*)gp + 4096, _MM_HINT_T0);
    _mm_prefetch((const char*)gp + 4096 + 64, _MM_HINT_T0);
    _mm_prefetch((const char*)gp + 4096 + 128, _MM_HINT_T0);
    _mm_prefetch((const char*)gp + 4096 + 192, _MM_HINT_T0);
    __m256i s[8];
    for (int r = 0; r < 8; r++) s[r] = _mm256_setzero_si256();
    const uint8_t* p = gp + 64;
    for (int c = 0; c < 3; c++) {
      if (MODE == 2) {
        const __m256i ctl = _mm256_load_si256((const __m256i*)p);
        const __m256i gx = _mm256_blend_epi32(_mm256_shuffle_epi8(A[c], ctl), _mm256_shuffle_epi8(B[c], ctl), 0xCC);
        p += 32;
        for (int r = 0; r < 8; r++)
          s[r] = _mm256_add_epi16(s[r], _mm256_maddubs_epi16(gx, _mm256_load_si256((const __m256i*)(p + 32 * r))));
        p += 256;
      } else {
        for (int r = 0; r < 8; r++) {
          __m256i ctl;
          if (MODE == 0) {
            ctl = _mm256_load_si256((const __m256i*)p);
            p += 32;
          } else {
            const __m128i v = _mm_loadu_si128((const __m128i*)p);
            const __m128i lo = _mm_and_si128(v, _mm256_castsi256_si128(m0F));
            const __m128i hi = _mm_and_si128(_mm_srli_epi16(v, 4), _mm256_castsi256_si128(m0F));
            ctl = _mm256_inserti128_si256(_mm256_castsi128_si256(lo), hi, 1);
            p += 16;
          }
          const __m256i gx = _mm256_blend_epi32(_mm256_shuffle_epi8(A[c], ctl), _mm256_shuffle_epi8(B[c], ctl), 0xCC);
          s[r] = _mm256_add_epi16(s[r], _mm256_maddubs_epi16(gx, _mm256_load_si256((const __m256i*)p)));
          p += 32;
        }
      }
    }
    __m256i p01 = _mm256_hadd_epi32(_mm256_madd_epi16(s[0], ones), _mm256_madd_epi16(s[1], ones));
    __m256i p23 = _mm256_hadd_epi32(_mm256_madd_epi16(s[2], ones), _mm256_madd_epi16(s[3], ones));
    __m256i p45 = _mm256_hadd_epi32(_mm256_madd_epi16(s[4], ones), _mm256_madd_epi16(s[5], ones));
    __m256i p67 = _mm256_hadd_epi32(_mm256_madd_epi16(s[6], ones), _mm256_madd_epi16(s[7], ones));
    __m256i q0 = _mm256_hadd_epi32(p01, p23), q1 = _mm256_hadd_epi32(p45, p67);
    __m256i sums = _mm256_add_epi32(_mm256_permute2x128_si256(q0, q1, 0x20), _mm256_permute2x128_si256(q0, q1, 0x31));
    sums = _mm256_sub_epi32(sums, _mm256_load_si256((const __m256i*)gp));
    _mm256_store_ps(y + 8 * g, _mm256_mul_ps(_mm256_cvtepi32_ps(sums), _mm256_load_ps((const float*)(gp + 32))));
  }
}

// position of input j inside the gathered chunk layout: chunk c = j / 64, lane L = (j % 64) / 32,
// source A if (j % 32) < 16 else B; output byte within lane: A -> 0..7, B -> 8..15.
// kept[row][192] (4 of every 8 inputs) -> arena
static Sp48 build_sp48(const std::vector<int8_t>& W, const std::vector<uint8_t>& kept, const std::vector<float>& scale,
                       int rows, int mode) {
  Sp48 m;
  m.rows = rows;
  m.ngroups = rows / 8;
  m.mode = mode;
  m.gb = mode == 0 ? 1600 : mode == 1 ? 1216 : 928;
  m.arena = (uint8_t*)amalloc(m.gb * m.ngroups);
  for (int g = 0; g < m.ngroups; g++) {
    uint8_t* gp = m.arena + g * m.gb;
    int32_t* corr = (int32_t*)gp;
    float* scl = (float*)(gp + 32);
    for (int r = 0; r < 8; r++) {
      const int row = g * 8 + r;
      int32_t s = 0;
      for (int i = 0; i < 192; i++) if (kept[(size_t)row * 192 + i]) s += W[(size_t)row * 192 + i];
      corr[r] = 128 * s;
      scl[r] = scale[row];
    }
    uint8_t* p = gp + 64;
    for (int c = 0; c < 3; c++) {
      for (int r = 0; r < (mode == 2 ? 1 : 8); r++) {
        // ctrl and weights of row (g*8 + r) (mode 2: the pattern of row g*8, shared)
        const int row = g * 8 + r;
        uint8_t ctl[32];
        int8_t wv[32];
        for (int L = 0; L < 2; L++) {
          int na = 0, nb = 0;
          for (int j = 0; j < 32; j++) {
            const int in = 64 * c + 32 * L + j;
            if (!kept[(size_t)row * 192 + in]) continue;
            if (j < 16) { ctl[16 * L + na] = (uint8_t)j; wv[16 * L + na] = W[(size_t)row * 192 + in]; na++; }
            else { ctl[16 * L + 8 + nb] = (uint8_t)(j - 16); wv[16 * L + 8 + nb] = W[(size_t)row * 192 + in]; nb++; }
          }
          if (na != 8 || nb != 8) { fprintf(stderr, "pattern not 4:8 (%d %d)\n", na, nb); exit(1); }
        }
        if (mode == 0) { memcpy(p, ctl, 32); p += 32; memcpy(p, wv, 32); p += 32; }
        else if (mode == 1) {
          for (int k = 0; k < 16; k++) p[k] = (uint8_t)(ctl[k] | (ctl[16 + k] << 4));   // lane 0 low, lane 1 high
          p += 16; memcpy(p, wv, 32); p += 32;
        } else {
          memcpy(p, ctl, 32); p += 32;
          for (int rr = 0; rr < 8; rr++) {
            const int row2 = g * 8 + rr;
            int8_t w2[32];
            for (int L = 0; L < 2; L++) {
              int na = 0, nb = 0;
              for (int j = 0; j < 32; j++) {
                const int in = 64 * c + 32 * L + j;
                if (!kept[(size_t)row * 192 + in]) continue;   // the shared pattern
                if (j < 16) w2[16 * L + na++] = W[(size_t)row2 * 192 + in];
                else w2[16 * L + 8 + nb++] = W[(size_t)row2 * 192 + in];
              }
            }
            memcpy(p, w2, 32); p += 32;
          }
        }
      }
    }
  }
  return m;
}

// ---------------------------------------------------------------------------------------------------------
// CSR up (unstructured): per row nk entries of (u8 column, s8 weight); scalar dot, biased-input correction
struct Csr {
  std::vector<uint8_t> col;
  std::vector<int8_t> w;
  std::vector<int32_t> start, corr;
  std::vector<float> scale;
  int rows;
};
static void csr_y(const Csr& m, const uint8_t* x, float* y) {
  for (int r = 0; r < m.rows; r++) {
    int32_t s = 0;
    for (int k = m.start[r]; k < m.start[r + 1]; k++) s += (int32_t)x[m.col[k]] * m.w[k];
    y[r] = (float)(s - m.corr[r]) * m.scale[r];
  }
}

// ---------------------------------------------------------------------------------------------------------
// compressed int4 columns for mlp.down (4:8 along the byte positions of the engine's column: byte b holds
// rows b and 96 + b).  Column = 3 blocks x 16 B of kept bytes (xor 0x77), padded to 64 B; ctrl per column
// 3 x 32 B (byte-wise pshufb control; 0x80 = pruned -> 0x00 ^ 0x77 = two zero weights), or one ctrl table
// shared by every column (SHARED).
template <bool SHARED, bool PF>
int32_t sparse4c_accum(const uint8_t* __restrict cols, const uint8_t* __restrict ctls,
                       const uint8_t* __restrict q8, const uint16_t* __restrict idx, int nnz,
                       int32_t* __restrict acc) {
  std::memset(acc, 0, sizeof(int32_t) * 192);
  const __m256i m0F = _mm256_set1_epi8(0x0F);
  const __m256i x77 = _mm256_set1_epi8(0x77);
  const __m256i vbias = _mm256_set1_epi16(static_cast<short>(0x8000));
  __m256i a0 = vbias, a1 = vbias, a2 = vbias, a3 = vbias, a4 = vbias, a5 = vbias, a6 = vbias, a7 = vbias,
          a8 = vbias, a9 = vbias, a10 = vbias, a11 = vbias;
  __m256i k0 = _mm256_setzero_si256(), k1 = k0, k2 = k0;
  if (SHARED) {
    k0 = _mm256_load_si256((const __m256i*)ctls);
    k1 = _mm256_load_si256((const __m256i*)(ctls + 32));
    k2 = _mm256_load_si256((const __m256i*)(ctls + 64));
  }
  uint32_t asum = 0;
  const int npairs = nnz / 2;
  int p = 0;
#define C4_EXP(dst, colp, ctlp, b, K)                                                                \
  {                                                                                                \
    const __m256i src = _mm256_broadcastsi128_si256(_mm_load_si128((const __m128i*)((colp) + 16 * (b)))); \
    const __m256i ctl = SHARED ? K : _mm256_load_si256((const __m256i*)((ctlp) + 32 * (b)));        \
    dst = _mm256_xor_si256(_mm256_shuffle_epi8(src, ctl), x77);                                    \
  }
#define C4_BLOCK(b, K, AL0, AL1, AH0, AH1)                                                           \
  {                                                                                                \
    __m256i w, x;                                                                                  \
    C4_EXP(w, c0, t0, b, K)                                                                        \
    C4_EXP(x, c1, t1, b, K)                                                                        \
    __m256i wl = _mm256_and_si256(w, m0F);                                                         \
    __m256i xl = _mm256_and_si256(x, m0F);                                                         \
    __m256i t = _mm256_unpacklo_epi8(wl, xl);                                                      \
    AL0 = _mm256_add_epi16(AL0, _mm256_maddubs_epi16(t, av));                                      \
    t = _mm256_unpackhi_epi8(wl, xl);                                                              \
    AL1 = _mm256_add_epi16(AL1, _mm256_maddubs_epi16(t, av));                                      \
    w = _mm256_and_si256(_mm256_srli_epi16(w, 4), m0F);                                            \
    x = _mm256_and_si256(_mm256_srli_epi16(x, 4), m0F);                                            \
    t = _mm256_unpacklo_epi8(w, x);                                                                \
    AH0 = _mm256_add_epi16(AH0, _mm256_maddubs_epi16(t, av));                                      \
    t = _mm256_unpackhi_epi8(w, x);                                                                \
    AH1 = _mm256_add_epi16(AH1, _mm256_maddubs_epi16(t, av));                                      \
  }
  auto pair = [&](uint32_t i0, uint32_t i1, uint32_t v0, uint32_t v1) __attribute__((always_inline)) {
    const uint8_t* c0 = cols + 64u * i0;
    const uint8_t* c1 = cols + 64u * i1;
    const uint8_t* t0 = SHARED ? ctls : ctls + 96u * i0;
    const uint8_t* t1 = SHARED ? ctls : ctls + 96u * i1;
    const __m256i av = _mm256_set1_epi16(static_cast<short>(v0 | (v1 << 8)));
    C4_BLOCK(0, k0, a0, a1, a2, a3)
    C4_BLOCK(1, k1, a4, a5, a6, a7)
    C4_BLOCK(2, k2, a8, a9, a10, a11)
  };
  while (p < npairs) {
    const int end = std::min(p + FLUSH_PAIRS4, npairs);
    for (; p < end; p++) {
      const uint32_t i0 = idx[2 * p], i1 = idx[2 * p + 1];
      if (PF) {
        const uint32_t f0 = idx[2 * (p + PF_PAIRS_AHEAD)], f1 = idx[2 * (p + PF_PAIRS_AHEAD) + 1];
        _mm_prefetch((const char*)cols + 64u * f0, _MM_HINT_T0);
        _mm_prefetch((const char*)cols + 64u * f1, _MM_HINT_T0);
        if (!SHARED) {
          _mm_prefetch((const char*)ctls + 96u * f0, _MM_HINT_T0);
          _mm_prefetch((const char*)ctls + 96u * f0 + 64, _MM_HINT_T0);
          _mm_prefetch((const char*)ctls + 96u * f1, _MM_HINT_T0);
          _mm_prefetch((const char*)ctls + 96u * f1 + 64, _MM_HINT_T0);
        }
      }
      const uint32_t v0 = q8[i0], v1 = q8[i1];
      asum += v0 + v1;
      pair(i0, i1, v0, v1);
    }
    QS4_FLUSH_ALL()
  }
  if (nnz & 1) {
    const uint32_t i0 = idx[nnz - 1];
    const uint32_t v0 = q8[i0];
    asum += v0;
    pair(i0, i0, v0, 0);
    QS4_FLUSH_ALL()
  }
#undef C4_EXP
#undef C4_BLOCK
  return static_cast<int32_t>(7u * asum);
}

struct Down4c {
  uint8_t* cols;   // d_in x 64
  uint8_t* ctls;   // d_in x 96 (or 96 shared)
  float* fold;
  int d_in;
  bool shared;
};

// qw: 192 x d_in int4 values; keptb[d_in][96]: kept byte positions (4 of every 8)
static Down4c build_down4c(const std::vector<int8_t>& qw, const std::vector<uint8_t>& keptb, int d_in, bool shared,
                           const float* fold) {
  Down4c d;
  d.d_in = d_in;
  d.shared = shared;
  d.cols = (uint8_t*)amalloc((size_t)d_in * 64);
  d.ctls = (uint8_t*)amalloc(shared ? 96 : (size_t)d_in * 96);
  d.fold = (float*)amalloc(192 * 4);
  memcpy(d.fold, fold, 192 * 4);
  for (int c = 0; c < d_in; c++) {
    const uint8_t* kb = &keptb[(size_t)(shared ? 0 : c) * 96];
    uint8_t* col = d.cols + (size_t)c * 64;
    uint8_t* ctl = d.ctls + (size_t)(shared ? 0 : c) * 96;
    for (int b = 0; b < 3; b++) {
      int n = 0;
      for (int L = 0; L < 2; L++)
        for (int j = 0; j < 16; j++) {
          const int byte = 32 * b + 16 * L + j;
          const int bb = shared ? byte : byte;
          if (kb[bb]) {
            const int lo = qw[(size_t)byte * d_in + c] + 7, hi = qw[(size_t)(96 + byte) * d_in + c] + 7;
            col[16 * b + n] = (uint8_t)(((hi << 4) | lo) ^ 0x77);
            if (!shared || c == 0) ctl[32 * b + 16 * L + j] = (uint8_t)n;
            n++;
          } else if (!shared || c == 0) {
            ctl[32 * b + 16 * L + j] = 0x80;
          }
        }
      if (n != 16) { fprintf(stderr, "down pattern not 4:8\n"); exit(1); }
      // lane L reads source bytes 0..15 of the broadcast: kept bytes of lane 0 are 0..7, of lane 1 8..15
    }
  }
  return d;
}

// ---------------------------------------------------------------------------------------------------------
static inline uint64_t ns_now() {
  timespec ts;
  clock_gettime(CLOCK_MONOTONIC, &ts);
  return (uint64_t)ts.tv_sec * 1000000000ull + ts.tv_nsec;
}

int main(int argc, char** argv) {
  if (argc < 6) {
    fprintf(stderr, "bench49 <arena.bin> <mlp.bin> <tokens> <thrash_kib> <configs>\n");
    return 2;
  }
  const int T = atoi(argv[3]);
  const size_t thrash = (size_t)atoi(argv[4]) * 1024;
  const std::string cfgs = argv[5];
  std::vector<UpArena> up = read_arenas(argv[1]);
  // records: l, q5[192], q[1024]; take the first 2T rows of each layer
  std::vector<std::vector<uint8_t>> q5(16), qd(16);
  {
    FILE* f = fopen(argv[2], "rb");
    if (!f) { perror(argv[2]); return 1; }
    std::vector<uint8_t> rec(1 + 192 + 1024);
    std::vector<int> cnt(16, 0);
    int full = 0;
    while (full < 16 && fread(rec.data(), 1, rec.size(), f) == rec.size()) {
      const int l = rec[0];
      if (cnt[l] >= 2 * T) continue;
      q5[l].insert(q5[l].end(), rec.begin() + 1, rec.begin() + 193);
      qd[l].insert(qd[l].end(), rec.begin() + 193, rec.end());
      if (++cnt[l] == 2 * T) ++full;
    }
    fclose(f);
    for (int l = 0; l < 16; l++) if (cnt[l] < 2 * T) { fprintf(stderr, "layer %d: %d rows\n", l, cnt[l]); return 1; }
  }
  std::mt19937_64 rng(49);
  // per layer: weights of 2048 rows = real layer l and real layer (l+1)%16
  struct L {
    QDense up1024, upA, upB;           // dense 1024 and the two halves of the dense 2048
    Sp48 sp_row, sp_nib, sp_grp;
    Csr csr;
    QSparse4 dn1024, dn2048;
    Down4c dc, dcs;
    float s_next;
  };
  std::vector<L> Ls(16);
  double up_mac_dense = 0, keep_frac_csr = 0;
  for (int l = 0; l < 16; l++) {
    L& z = Ls[l];
    z.s_next = up[l].s_next;
    const UpArena& a = up[l];
    const UpArena& b = up[(l + 1) % 16];
    std::vector<int8_t> W2(2048 * 192);
    std::vector<float> sc2(2048);
    memcpy(W2.data(), a.W.data(), 1024 * 192);
    memcpy(W2.data() + 1024 * 192, b.W.data(), 1024 * 192);
    memcpy(sc2.data(), a.scale.data(), 1024 * 4);
    memcpy(sc2.data() + 1024, b.scale.data(), 1024 * 4);
    // 4:8 per row: keep the 4 largest |w| of every 8 inputs
    std::vector<uint8_t> kept(2048 * 192, 0), keptg(2048 * 192, 0);
    for (int r = 0; r < 2048; r++)
      for (int g = 0; g < 24; g++) {
        int o[8];
        for (int k = 0; k < 8; k++) o[k] = k;
        std::stable_sort(o, o + 8, [&](int x, int y) {
          return std::abs((int)W2[r * 192 + 8 * g + x]) > std::abs((int)W2[r * 192 + 8 * g + y]);
        });
        for (int k = 0; k < 4; k++) kept[r * 192 + 8 * g + o[k]] = 1;
      }
    // shared per G8 group: the 4 of 8 with the largest sum |w| over the 8 rows
    for (int G = 0; G < 256; G++)
      for (int g = 0; g < 24; g++) {
        int sum[8] = {0};
        for (int r = 0; r < 8; r++)
          for (int k = 0; k < 8; k++) sum[k] += std::abs((int)W2[(G * 8 + r) * 192 + 8 * g + k]);
        int o[8];
        for (int k = 0; k < 8; k++) o[k] = k;
        std::stable_sort(o, o + 8, [&](int x, int y) { return sum[x] > sum[y]; });
        for (int r = 0; r < 8; r++)
          for (int k = 0; k < 4; k++) keptg[(G * 8 + r) * 192 + 8 * g + o[k]] = 1;
      }
    // dense 1024 (engine) and dense 2048 with the pruned weights zeroed (two engine arenas)
    z.up1024.arena = nullptr;
    {
      uint8_t* d = (uint8_t*)amalloc(qdense_bytes(1024, 192));
      z.up1024 = qdense_build(d, a.W.data(), a.scale.data(), 1024, 192, true);
      std::vector<int8_t> Wz(W2);
      for (size_t i = 0; i < Wz.size(); i++) if (!kept[i]) Wz[i] = 0;
      uint8_t* dA = (uint8_t*)amalloc(qdense_bytes(1024, 192));
      uint8_t* dB = (uint8_t*)amalloc(qdense_bytes(1024, 192));
      z.upA = qdense_build(dA, Wz.data(), sc2.data(), 1024, 192, true);
      z.upB = qdense_build(dB, Wz.data() + 1024 * 192, sc2.data() + 1024, 1024, 192, true);
    }
    z.sp_row = build_sp48(W2, kept, sc2, 2048, 0);
    z.sp_nib = build_sp48(W2, kept, sc2, 2048, 1);
    z.sp_grp = build_sp48(W2, keptg, sc2, 2048, 2);
    // CSR: unstructured 50 % (largest |w| half of every row, any position)
    {
      Csr& c = z.csr;
      c.rows = 2048;
      c.start.assign(2049, 0);
      c.corr.assign(2048, 0);
      c.scale = sc2;
      for (int r = 0; r < 2048; r++) {
        int o[192];
        for (int k = 0; k < 192; k++) o[k] = k;
        std::stable_sort(o, o + 192, [&](int x, int y) {
          return std::abs((int)W2[r * 192 + x]) > std::abs((int)W2[r * 192 + y]);
        });
        std::sort(o, o + 96);
        int32_t s = 0;
        for (int k = 0; k < 96; k++) {
          c.col.push_back((uint8_t)o[k]);
          c.w.push_back(W2[r * 192 + o[k]]);
          s += W2[r * 192 + o[k]];
        }
        c.corr[r] = 128 * s;
        c.start[r + 1] = (int)c.col.size();
      }
    }
    // down: random int4 weights 192 x 2048; the 1024 arena uses the first 1024 columns
    std::vector<int8_t> dq(192 * 2048), dq1(192 * 1024);
    std::uniform_int_distribution<int> U7(-7, 7);
    for (auto& v : dq) v = (int8_t)U7(rng);
    for (int r = 0; r < 192; r++) for (int c = 0; c < 1024; c++) dq1[r * 1024 + c] = dq[r * 2048 + c];
    float fold[192];
    for (int r = 0; r < 192; r++) fold[r] = 1e-3f * (1 + r % 7);
    {
      uint8_t* c1 = (uint8_t*)amalloc(qsparse4_bytes(1024));
      float* f1 = (float*)amalloc(192 * 4);
      z.dn1024 = qsparse4_build(c1, f1, dq1.data(), fold, 192, 1024);
      // 2048 columns, 4:8 along the byte positions, pruned weights zeroed in the dense-with-zeros arena
      std::vector<uint8_t> kb(2048 * 96, 0), kbs(96, 0);
      for (int c = 0; c < 2048; c++)
        for (int g = 0; g < 12; g++) {
          int o[8];
          for (int k = 0; k < 8; k++) o[k] = k;
          std::shuffle(o, o + 8, rng);
          for (int k = 0; k < 4; k++) kb[c * 96 + 8 * g + o[k]] = 1;
        }
      for (int g = 0; g < 12; g++) for (int k = 0; k < 4; k++) kbs[8 * g + 2 * k] = 1;
      std::vector<int8_t> dqz(dq);
      for (int c = 0; c < 2048; c++)
        for (int byte = 0; byte < 96; byte++)
          if (!kb[c * 96 + byte]) { dqz[(size_t)byte * 2048 + c] = 0; dqz[(size_t)(96 + byte) * 2048 + c] = 0; }
      uint8_t* c2 = (uint8_t*)amalloc(qsparse4_bytes(2048));
      float* f2 = (float*)amalloc(192 * 4);
      z.dn2048 = qsparse4_build(c2, f2, dqz.data(), fold, 192, 2048);
      z.dc = build_down4c(dqz, kb, 2048, false, fold);
      std::vector<int8_t> dqs(dq);
      for (int c = 0; c < 2048; c++)
        for (int byte = 0; byte < 96; byte++)
          if (!kbs[byte]) { dqs[(size_t)byte * 2048 + c] = 0; dqs[(size_t)(96 + byte) * 2048 + c] = 0; }
      z.dcs = build_down4c(dqs, kbs, 2048, true, fold);
      // correctness of the compressed down columns: against the dense-with-zeros engine kernel
      if (l == 0) {
        alignas(64) uint8_t q8[2048 + 64] = {0};
        alignas(64) uint16_t idx[2048 + 32];
        memcpy(q8, &qd[0][0], 1024);
        memcpy(q8 + 1024, &qd[0][1024], 1024);
        const int nnz = qsparse_make_idx(q8, 2048, idx);
        alignas(64) int32_t r1[192], r2[192];
        qsparse4_i32(z.dn2048, q8, idx, nnz, r1);
        const int32_t corr = sparse4c_accum<false, true>(z.dc.cols, z.dc.ctls, q8, idx, nnz, r2);
        for (int r = 0; r < 192; r++) r2[r] -= corr;
        for (int r = 0; r < 192; r++)
          if (r1[r] != r2[r]) { fprintf(stderr, "down4c mismatch row %d: %d vs %d\n", r, r1[r], r2[r]); return 1; }
        uint8_t* c3 = (uint8_t*)amalloc(qsparse4_bytes(2048));
        float* f3 = (float*)amalloc(192 * 4);
        QSparse4 ds = qsparse4_build(c3, f3, dqs.data(), fold, 192, 2048);
        qsparse4_i32(ds, q8, idx, nnz, r1);
        const int32_t corr2 = sparse4c_accum<true, true>(z.dcs.cols, z.dcs.ctls, q8, idx, nnz, r2);
        for (int r = 0; r < 192; r++)
          if (r1[r] != r2[r] - corr2) { fprintf(stderr, "down4c shared mismatch row %d\n", r); return 1; }
        fprintf(stderr, "down4c: exact vs engine kernel (nnz %d)\n", nnz);
      }
    }
    // correctness of the up variants (exact int dots via y / scale on one token)
    if (l == 0) {
      alignas(64) uint8_t x[192];
      memcpy(x, &q5[0][0], 192);
      alignas(64) float y0[2048], y1[2048], y2[2048], y3[2048], yc[2048];
      for (int r = 0; r < 2048; r++) {
        int32_t s = 0, sg = 0;
        for (int i = 0; i < 192; i++) {
          if (kept[r * 192 + i]) s += ((int)x[i] - 0) * W2[r * 192 + i];
          if (keptg[r * 192 + i]) sg += (int)x[i] * W2[r * 192 + i];
        }
        int32_t c = 0, cg = 0;
        for (int i = 0; i < 192; i++) { if (kept[r * 192 + i]) c += W2[r * 192 + i]; if (keptg[r * 192 + i]) cg += W2[r * 192 + i]; }
        y0[r] = (float)(s - 128 * c) * sc2[r];
        yc[r] = (float)(sg - 128 * cg) * sc2[r];
      }
      sp48_y<0>(z.sp_row, x, y1);
      sp48_y<1>(z.sp_nib, x, y2);
      sp48_y<2>(z.sp_grp, x, y3);
      for (int r = 0; r < 2048; r++)
        if (y0[r] != y1[r] || y0[r] != y2[r] || yc[r] != y3[r]) {
          fprintf(stderr, "sp48 mismatch row %d: %g %g %g | %g %g\n", r, y0[r], y1[r], y2[r], yc[r], y3[r]);
          return 1;
        }
      fprintf(stderr, "sp48: exact vs scalar reference (2048 rows, 3 layouts)\n");
    }
    up_mac_dense += 1024.0 * 192;
  }
  (void)keep_frac_csr;
  // thrash buffer: random lines touched after every token (L2/L3 pollution by the rest of the coder)
  std::vector<uint8_t> thr(thrash ? 256u << 20 : 64);
  std::vector<uint32_t> thr_idx;
  if (thrash) {
    for (size_t i = 0; i < thr.size(); i += 4096) thr[i] = 1;
    std::uniform_int_distribution<uint32_t> UL(0, (uint32_t)(thr.size() / 64 - 1));
    thr_idx.resize(1 << 20);
    for (auto& v : thr_idx) v = UL(rng);
  }
  size_t thr_pos = 0;
  volatile uint32_t sink = 0;

  // calibrate TSC
  const uint64_t n0 = ns_now(), c0 = __rdtsc();
  { volatile double z = 0; for (int i = 0; i < 20000000; i++) z = z + 1.0; }
  const double tsc_ghz = (double)(__rdtsc() - c0) / (double)(ns_now() - n0);
  printf("# tsc_ghz %.4f tokens %d thrash_kib %zu\n", tsc_ghz, T, thrash / 1024);

  alignas(64) uint8_t x[256];
  alignas(64) float y[2048 + 64];
  alignas(64) uint8_t q[2048 + 64];
  alignas(64) uint16_t idx[2048 + 64];
  alignas(64) float resid[192];
  memset(resid, 0, sizeof resid);
  memset(q, 0, sizeof q);
  memset(x, 0, sizeof x);

  // configurations, separated by ',' or '+' (sbatch --export splits on commas)
  std::vector<std::string> CF;
  {
    std::string cur;
    for (char ch : cfgs + "+") {
      if (ch == ',' || ch == '+') { if (!cur.empty()) CF.push_back(cur); cur.clear(); }
      else cur += ch;
    }
  }
  const int NC = (int)CF.size();
  // R rounds of B tokens; every round runs every configuration on the SAME B tokens, in a rotated order, the
  // first W tokens of a block only warm the caches.  Ratios vs the first configuration are taken per round
  // (so drifting node load hits all configurations alike) and summarised as mean and range.
  const int R = 8, B = T / R, W = 8;
  std::vector<double> CU(NC, 0), CD(NC, 0), ACT(NC, 0), MAC(NC, 0);
  std::vector<std::vector<double>> RU(NC), RD(NC), RT(NC);
  for (int r = 0; r < R; r++) {
    std::vector<double> ru(NC), rd(NC);
    for (int k = 0; k < NC; k++) {
      const int ci = (k + r) % NC;
      const std::string& cfg = CF[ci];
      uint64_t cu = 0, cd = 0;
      double act_nnz = 0, mac_nnz = 0;
      for (int i = 0; i < B; i++) {
        const int t = r * B + i;
        const bool count = i >= W;
        for (int l = 0; l < 16; l++) {
          L& z = Ls[l];
          memcpy(x, &q5[l][(size_t)t * 192], 192);
          uint64_t a = __rdtsc();
          int nnz = 0;
          if (cfg == "C0") {
            nnz = qgemv_relu2q(z.up1024, x, z.s_next, q, idx);
          } else if (cfg == "C1") {
            nnz = qgemv_relu2q(z.upA, x, z.s_next, q, idx);
            const int n2 = qgemv_relu2q(z.upB, x, z.s_next, q + 1024, idx + nnz);
            for (int k2 = 0; k2 < n2; k2++) idx[nnz + k2] += 1024;
            nnz += n2;
          } else if (cfg == "C2" || cfg == "C2n" || cfg == "C3" || cfg == "C4") {
            if (cfg == "C2") sp48_y<0>(z.sp_row, x, y);
            else if (cfg == "C2n") sp48_y<1>(z.sp_nib, x, y);
            else if (cfg == "C3") sp48_y<2>(z.sp_grp, x, y);
            else csr_y(z.csr, x, y);
            nnz = phase2(y, 2048, z.s_next, q, idx);
          } else {
            fprintf(stderr, "unknown config %s\n", cfg.c_str());
            return 2;
          }
          uint64_t b = __rdtsc();
          if (count) cu += b - a;
          sink += nnz;
          // the real down input: the codes of one row (1024) or of two rows of the same layer (2048)
          const bool wide = cfg != "C0";
          if (wide) {
            memcpy(q, &qd[l][(size_t)(2 * t) * 1024], 1024);
            memcpy(q + 1024, &qd[l][(size_t)(2 * t + 1) * 1024], 1024);
          } else {
            memcpy(q, &qd[l][(size_t)t * 1024], 1024);
          }
          const int dn = qsparse_make_idx(q, wide ? 2048 : 1024, idx);
          a = __rdtsc();
          if (cfg == "C0") {
            qsparse4_add(z.dn1024, q, idx, dn, resid);
          } else if (cfg == "C1" || cfg == "C4") {
            qsparse4_add(z.dn2048, q, idx, dn, resid);
          } else {
            alignas(64) int32_t acc[192];
            const Down4c& d = cfg == "C3" ? z.dcs : z.dc;
            const int32_t corr = cfg == "C3" ? sparse4c_accum<true, true>(d.cols, d.ctls, q, idx, dn, acc)
                                             : sparse4c_accum<false, true>(d.cols, d.ctls, q, idx, dn, acc);
            epi4_add(acc, corr, d.fold, resid);
          }
          b = __rdtsc();
          if (count) {
            cd += b - a;
            act_nnz += dn;
            mac_nnz += (wide ? 96.0 : 192.0) * dn;
          }
        }
        if (thrash) {
          const size_t nl = thrash / 64;
          for (size_t k2 = 0; k2 < nl; k2++) {
            sink += thr[(size_t)thr_idx[thr_pos & ((1 << 20) - 1)] * 64];
            ++thr_pos;
          }
        }
      }
      CU[ci] += cu; CD[ci] += cd; ACT[ci] += act_nnz; MAC[ci] += mac_nnz;
      ru[ci] = (double)cu; rd[ci] = (double)cd;
    }
    for (int c = 0; c < NC; c++) {
      RU[c].push_back(ru[c] / ru[0]);
      RD[c].push_back(rd[c] / rd[0]);
      RT[c].push_back((ru[c] + rd[c]) / (ru[0] + rd[0]));
    }
  }
  printf("# rounds %d x %d tokens (%d warm-up per block); ratios vs %s per round: mean [min, max]\n", R, B, W,
         CF[0].c_str());
  printf("config\tup_cyc\tdown_cyc\ttotal_cyc\tdown_act_nnz\tdown_nnz_mac\tr_up\tr_up_lo\tr_up_hi\tr_down\tr_down_lo\tr_down_hi\tr_tot\tr_tot_lo\tr_tot_hi\n");
  const double n = (double)R * (B - W) * 16;
  auto st = [](const std::vector<double>& v, double& m, double& lo, double& hi) {
    m = 0; lo = 1e300; hi = -1e300;
    for (double a : v) { m += a; lo = std::min(lo, a); hi = std::max(hi, a); }
    m /= (double)v.size();
  };
  for (int c = 0; c < NC; c++) {
    double mu, lu, hu, md, ld, hd, mt, lt, ht;
    st(RU[c], mu, lu, hu); st(RD[c], md, ld, hd); st(RT[c], mt, lt, ht);
    printf("%s\t%.1f\t%.1f\t%.1f\t%.1f\t%.0f\t%.3f\t%.3f\t%.3f\t%.3f\t%.3f\t%.3f\t%.3f\t%.3f\t%.3f\n", CF[c].c_str(),
           CU[c] / n, CD[c] / n, (CU[c] + CD[c]) / n, ACT[c] / n, MAC[c] / n, mu, lu, hu, md, ld, hd, mt, lt, ht);
  }
  fflush(stdout);
  return sink == 12345 ? 1 : 0;
}
