// minscale107.h - slot 107 (project addition): per-row int8 activation
// "min-scale" for the activation quantisers of the engine.
//
// With HP107_MINSCALE > 0 a quantiser that today uses its static learned scale
// s for every row (token vector, or head block) uses
//     s_t = min(s, absmax(x_t) / 127)          (s when absmax = 0)
// instead: the clip is unchanged wherever today's quantiser clips, rows with a
// small range get finer steps.  The consumer's output is multiplied by
// rho = s_t / s (the folded weight scale keeps s).  Encoder and decoder run the
// same arithmetic on the same values, so the coded stream stays decodable; the
// weight container is unchanged.
//   1  mlp.down input (relu^2 codes; the fast-weight head reads them with s_t)
//      + the attention output-projection input (KDA and window layers)
//   2  1 + softmax values (per-slot V scale folded into the quantised
//      attention weights of the PV pass)
//   3  2 + the other matvec inputs: rms-normed q/k/v/gate/mlp.up/unembedding
//      inputs, the gate down inputs, the query heads, the prior input and the
//      two side-channel projections (keys stay static: per-slot K scales
//      would change the QK scan kernel)
//   4  1, but the mlp.down codes keep the static scale's zero set: an entry
//      that rounds to 0 at s stays 0, the others are quantised with s_t (the
//      sparse mlp.down kernel then reads exactly as many columns as today)
//   5  4 with the same arithmetic (bit-identical outputs) in fused kernels: the
//      row max in the mlp.up epilogue, one pass for the relu^2 codes, the ratio
//      in the epilogues of the mlp.down and output projections as
//      out = fma(rho, fold * x, out), which is 4's scratch + add_scaled192
//   6  5 with the static-zero test moved onto the mlp.up output: relu(y) and
//      "relu(y)^2 / s > 0.5" become one mask y > y_thr (y_thr per layer, set
//      when the arenas are built); the same codes as 4 and 5
// HP107_MINSCALE = 0 (default) compiles to the unchanged program.
#pragma once

#ifndef HP107_MINSCALE
#define HP107_MINSCALE 0
#endif
// the variant's parts
#define HP107_V (HP107_MINSCALE == 2 || HP107_MINSCALE == 3)    // softmax values
#define HP107_ALL (HP107_MINSCALE == 3)                         // the other matvec inputs
#define HP107_ZDOWN (HP107_MINSCALE >= 4 && HP107_MINSCALE <= 6)  // mlp.down keeps the static zero set
#define HP107_FUSED (HP107_MINSCALE == 5 || HP107_MINSCALE == 6)                     // 4's arithmetic in fused kernels
#define HP107_YMASK (HP107_MINSCALE == 6)                       // 5 with the zero test on y (one mask)

#if HP107_MINSCALE
#include <immintrin.h>
#include <cmath>
#include <cstdint>
#include <cstring>

namespace fx2 {
namespace opt {

// max |x_i| over n floats, n a multiple of 8
inline float ms107_absmax(const float* x, int n) {
  const __m256 sign = _mm256_set1_ps(-0.0f);
  __m256 m = _mm256_setzero_ps();
  for (int i = 0; i < n; i += 8)
    m = _mm256_max_ps(m, _mm256_andnot_ps(sign, _mm256_loadu_ps(x + i)));
  __m128 lo = _mm_max_ps(_mm256_castps256_ps128(m), _mm256_extractf128_ps(m, 1));
  lo = _mm_max_ps(lo, _mm_movehl_ps(lo, lo));
  lo = _mm_max_ss(lo, _mm_movehdup_ps(lo));
  return _mm_cvtss_f32(lo);
}

// max x_i over n floats (n a multiple of 8), floored at 0
inline float ms107_max0(const float* x, int n) {
  __m256 m = _mm256_setzero_ps();
  for (int i = 0; i < n; i += 8) m = _mm256_max_ps(m, _mm256_loadu_ps(x + i));
  __m128 lo = _mm_max_ps(_mm256_castps256_ps128(m), _mm256_extractf128_ps(m, 1));
  lo = _mm_max_ps(lo, _mm_movehl_ps(lo, lo));
  lo = _mm_max_ss(lo, _mm_movehdup_ps(lo));
  return _mm_cvtss_f32(lo);
}

// the row scale: as the PyTorch reference (slot 106 eval106.py),
// where(amax > 0, min(s, amax / qmax), s), qmax = 127
inline float ms107_scale(float s, float amax) {
  const float t = amax / 127.0f;
  return (amax > 0.0f && t < s) ? t : s;
}

#if HP107_ZDOWN
// keep <=> fl(h / s) > 0.5 <=> h > T: correctly rounded division is monotone
// in h, and T is the largest float with fl(T / s) <= 0.5 (0.5 s is exact and
// gives 0.5; step up one ulp at a time; h, s > 0)
inline float ms107_next_up(float v) {
  uint32_t b;
  std::memcpy(&b, &v, 4);
  b++;
  std::memcpy(&v, &b, 4);
  return v;
}
inline float ms107_next_down(float v) {
  uint32_t b;
  std::memcpy(&b, &v, 4);
  b--;
  std::memcpy(&v, &b, 4);
  return v;
}
inline float ms107_keep_thr(float s0) {
  float v = 0.5f * s0;
  for (float u = ms107_next_up(v); u / s0 <= 0.5f; u = ms107_next_up(v)) v = u;
  return v;
}
// the same test on y >= 0 before the square: fl(y * y) > T <=> y > Y, Y the
// largest float with fl(Y * Y) <= T (fl(y * y) is monotone in y >= 0)
inline float ms107_keep_ythr(float s0) {
  const float T = ms107_keep_thr(s0);
  float y = std::sqrt(T);
  while (y * y > T) y = ms107_next_down(y);
  for (float u = ms107_next_up(y); u * u <= T; u = ms107_next_up(y)) y = u;
  return y;
}
#endif

// out[i] *= r over 192 floats (no-op for r == 1)
inline void ms107_scale192(float* out, float r) {
  if (r == 1.0f) return;
  const __m256 vr = _mm256_set1_ps(r);
  for (int i = 0; i < 192; i += 8)
    _mm256_storeu_ps(out + i, _mm256_mul_ps(_mm256_loadu_ps(out + i), vr));
}

// the per-slot V ratios of the window layer whose attention step runs next
// (attn.cpp reads it; null = static V scale)
extern const float* g_ms107_vrho;

}  // namespace opt
}  // namespace fx2
#endif
