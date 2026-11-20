// Slot 11: microbenchmark of the BITLSTM forward step (kernels copied from cmix-neif-2.0 src/bit_head.cpp, GPL-3.0)
#include <immintrin.h>
#include <cstdio>
#include <chrono>
#include <cstdlib>
#include <vector>
inline __m256 Exp8(__m256 x) {
  const __m256 exp_hi = _mm256_set1_ps(88.3762626647949f);
  const __m256 exp_lo = _mm256_set1_ps(-88.3762626647949f);
  const __m256 log2e = _mm256_set1_ps(1.44269504088896341f);
  const __m256 c1 = _mm256_set1_ps(0.693359375f);
  const __m256 c2 = _mm256_set1_ps(-2.12194440e-4f);
  const __m256 p0 = _mm256_set1_ps(1.9875691500e-4f);
  const __m256 p1 = _mm256_set1_ps(1.3981999507e-3f);
  const __m256 p2 = _mm256_set1_ps(8.3334519073e-3f);
  const __m256 p3 = _mm256_set1_ps(4.1665795894e-2f);
  const __m256 p4 = _mm256_set1_ps(1.6666665459e-1f);
  const __m256 p5 = _mm256_set1_ps(5.0000001201e-1f);
  const __m256 one = _mm256_set1_ps(1.0f);
  x = _mm256_min_ps(x, exp_hi);
  x = _mm256_max_ps(x, exp_lo);
  __m256 fx = _mm256_fmadd_ps(x, log2e, _mm256_set1_ps(0.5f));
  fx = _mm256_floor_ps(fx);
  x = _mm256_fnmadd_ps(fx, c1, x);
  x = _mm256_fnmadd_ps(fx, c2, x);
  const __m256 z = _mm256_mul_ps(x, x);
  __m256 y = p0;
  y = _mm256_fmadd_ps(y, x, p1);
  y = _mm256_fmadd_ps(y, x, p2);
  y = _mm256_fmadd_ps(y, x, p3);
  y = _mm256_fmadd_ps(y, x, p4);
  y = _mm256_fmadd_ps(y, x, p5);
  y = _mm256_fmadd_ps(y, z, x);
  y = _mm256_add_ps(y, one);
  const __m256i imm = _mm256_add_epi32(_mm256_cvttps_epi32(fx),
                                       _mm256_set1_epi32(0x7f));
  const __m256 pow2n = _mm256_castsi256_ps(_mm256_slli_epi32(imm, 23));
  return _mm256_mul_ps(y, pow2n);
}
inline __m256 Sigmoid8(__m256 x) {
  const __m256 one = _mm256_set1_ps(1.0f);
  return _mm256_div_ps(one, _mm256_add_ps(one,
      Exp8(_mm256_sub_ps(_mm256_setzero_ps(), x))));
}
inline __m256 Tanh8(__m256 x) {
  const __m256 one = _mm256_set1_ps(1.0f);
  const __m256 e = Exp8(_mm256_mul_ps(x, _mm256_set1_ps(-2.0f)));
  return _mm256_div_ps(_mm256_sub_ps(one, e), _mm256_add_ps(one, e));
}

// Deterministic dense dot product with a fixed-order horizontal reduction.
inline float DotPadded(const float* w, const float* x, int n_padded) {
  __m256 acc = _mm256_setzero_ps();
  for (int j = 0; j < n_padded; j += 8) {
    acc = _mm256_fmadd_ps(_mm256_loadu_ps(w + j), _mm256_loadu_ps(x + j), acc);
  }
  __m128 lo = _mm256_castps256_ps128(acc);
  __m128 hi = _mm256_extractf128_ps(acc, 1);
  __m128 s = _mm_add_ps(lo, hi);
  s = _mm_add_ps(s, _mm_movehl_ps(s, s));
  s = _mm_add_ss(s, _mm_shuffle_ps(s, s, 1));
  return _mm_cvtss_f32(s);
}

template <int C>
double Bench(long n) {
  constexpr int inw = 88;
  std::vector<float> win(C * inw), wih(4 * C * C), whh(4 * C * C), bin(C), bg(4 * C), wout(C);
  for (auto* v : {&win, &wih, &whh, &bin, &bg, &wout}) for (auto& x : *v) x = (rand() / (float)RAND_MAX - 0.5f) * 0.2f;
  alignas(32) float x[inw], z[C], sg[C], a[C], pre[4 * C], hprev[C] = {0}, cprev[C] = {0}, h[C], c[C];
  float bout = 0, sink = 0;
  for (int i = 0; i < inw; ++i) x[i] = 0.1f * (i % 7);
  auto t0 = std::chrono::steady_clock::now();
  for (long it = 0; it < n; ++it) {
    x[it & 63] = (float)(it & 255) * 0.003f;
    for (int r = 0; r < C; ++r) z[r] = DotPadded(win.data() + r * inw, x, inw) + bin[r];
    for (int r = 0; r < C; r += 8) {
      const __m256 zv = _mm256_loadu_ps(z + r); const __m256 s = Sigmoid8(zv);
      _mm256_storeu_ps(sg + r, s); _mm256_storeu_ps(a + r, _mm256_mul_ps(zv, s));
    }
    for (int k = 0; k < 4 * C; ++k)
      pre[k] = DotPadded(wih.data() + k * C, a, C) + DotPadded(whh.data() + k * C, hprev, C) + bg[k];
    for (int r = 0; r < C; r += 8) {
      const __m256 vi = Sigmoid8(_mm256_loadu_ps(pre + 0 * C + r));
      const __m256 vf = Sigmoid8(_mm256_loadu_ps(pre + 1 * C + r));
      const __m256 vg = Tanh8(_mm256_loadu_ps(pre + 2 * C + r));
      const __m256 vo = Sigmoid8(_mm256_loadu_ps(pre + 3 * C + r));
      const __m256 cn = _mm256_fmadd_ps(vf, _mm256_loadu_ps(cprev + r), _mm256_mul_ps(vi, vg));
      const __m256 th = Tanh8(cn);
      _mm256_storeu_ps(c + r, cn); _mm256_storeu_ps(h + r, _mm256_mul_ps(vo, th));
    }
    for (int r = 0; r < C; ++r) { hprev[r] = h[r]; cprev[r] = c[r]; }
    sink += DotPadded(wout.data(), h, C) + bout;
  }
  auto t1 = std::chrono::steady_clock::now();
  if (sink == 12345.678f) std::puts("");
  return std::chrono::duration<double>(t1 - t0).count() / n * 1e9;
}
int main() {
  const long n = 20000000; const double bits = 1694239343.0;
  for (int rep = 0; rep < 2; ++rep) {
    double a = Bench<32>(n), b = Bench<48>(n), c = Bench<64>(n), d = Bench<24>(n), e = Bench<16>(n);
    std::printf("ns/bit: 16 %.1f  24 %.1f  32 %.1f  48 %.1f  64 %.1f | hours over %.0f bits: 16 %.3f 24 %.3f 32 %.3f 48 %.3f 64 %.3f\n",
                e, d, a, b, c, bits, e * bits / 3.6e12, d * bits / 3.6e12, a * bits / 3.6e12, b * bits / 3.6e12, c * bits / 3.6e12);
  }
}
