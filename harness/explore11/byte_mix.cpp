// Slot 11, final-stage family: causal byte-level mixture over the experts of slot 09's exact per-byte dump.
// Each expert's probability of the coded byte is 2^-cost (cost summed over the coded bits; forced bits cost
// nothing for all), so p = sum_i w_i 2^-c_i with causal weights is a valid code: its cost is exact.
// Experts: final (the shipped coder), tf, fxcm, ppmd.  Weights: per context, w_i <- w_i (p_i/p)^eta, then fixed
// share alpha.  Contexts: 0 global; 1 match-length class (16); 2 tf-live x previous-byte final-cost bucket (2x8).
//   byte_mix <l1_dump.bin> <from_pos>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#include <cstdint>
struct Rec { uint32_t pos; uint8_t b, fl, mb, ml; float c[4]; };
int main(int argc, char** argv) {
  FILE* f = fopen(argv[1], "rb"); long from = atol(argv[2]);
  fseek(f, 0, SEEK_END); long n = ftell(f) / 24; fseek(f, 0, SEEK_SET);
  std::vector<Rec> d(n); fread(d.data(), 24, n, f); fclose(f);
  static_assert(sizeof(Rec) == 24, "rec");
  const double etas[] = {0.25, 0.5, 1.0};
  const double alphas[] = {1e-4, 1e-3, 1e-2};
  const int sets[] = {0, 1, 2};
  double base = 0; long nb = 0;
  for (long i = 0; i < n; ++i) if (d[i].pos >= from) { base += d[i].c[0]; nb++; }
  printf("bytes %ld final %.0f B\n", nb, base / 8);
  for (int cs : sets) for (double eta : etas) for (double al : alphas) {
    int NC = cs == 0 ? 1 : 16;
    std::vector<double> w(NC * 4, 0.25);
    w[0] = 0.25;
    for (int c = 0; c < NC; ++c) { w[c*4+0] = 0.97; w[c*4+1] = w[c*4+2] = w[c*4+3] = 0.01; }
    double cost = 0, prevc = 0;
    for (long i = 0; i < n; ++i) {
      const Rec& r = d[i];
      int c = 0;
      if (cs == 1) { int l = r.ml; c = l == 0 ? 0 : (l < 8 ? 1 : l < 16 ? 2 : l < 24 ? 3 : l < 32 ? 4 : 5 + (l >= 48) + (l >= 64) + (l >= 96) + (l >= 128) + (l >= 255)); }
      if (cs == 2) { int b = prevc < 0.05 ? 0 : prevc < 0.3 ? 1 : prevc < 1 ? 2 : prevc < 2 ? 3 : prevc < 4 ? 4 : prevc < 8 ? 5 : prevc < 12 ? 6 : 7; c = (r.fl & 1) * 8 + b; }
      double* wc = &w[c * 4];
      double pi[4], p = 0;
      for (int k = 0; k < 4; ++k) { pi[k] = std::exp2(-(double)r.c[k]); p += wc[k] * pi[k]; }
      if (r.pos >= from) cost += -std::log2(p);
      double s = 0;
      for (int k = 0; k < 4; ++k) { wc[k] *= std::pow(pi[k] / p, eta); s += wc[k]; }
      for (int k = 0; k < 4; ++k) wc[k] = (1 - al) * wc[k] / s + al / 4;
      prevc = r.c[0];
    }
    printf("ctx %d eta %.2f alpha %.0e: mix %.0f B  delta %+.0f B (%+.3f %%)\n", cs, eta, al, cost / 8, (cost - base) / 8, 100 * (cost - base) / base);
    fflush(stdout);
  }
}
