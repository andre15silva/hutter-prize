// bench_block.cpp - slot 08: per-row cost of the cmix-neif 2.0 transformer when n READ rows run as one
// block (speculative batching cost model), on real fed rows with PPMd priors (mkrows output).
// usage: bench_block WEIGHTS ROWS NROWS REPS
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <cstring>
#include <cmath>
#include <vector>
#include <ctime>
#include <algorithm>
#include <x86intrin.h>
#include "../compressor/src/tf1/opt/model_opt.h"

using fx2::opt::TransformerOpt;
using fx2::PaketChannels;

struct Row { uint8_t tok, p1, p2, mb, mc, fl, pad0, pad1; uint16_t prior[208]; };

static double now() { timespec ts; clock_gettime(CLOCK_MONOTONIC, &ts); return ts.tv_sec + 1e-9 * ts.tv_nsec; }

int main(int argc, char** argv) {
  if (argc < 5) { std::fprintf(stderr, "usage\n"); return 1; }
  FILE* f = std::fopen(argv[2], "rb");
  long N = std::atol(argv[3]); int REPS = std::atoi(argv[4]);
  std::vector<Row> rows(N);
  N = std::fread(rows.data(), sizeof(Row), N, f); std::fclose(f);
  std::vector<PaketChannels> pk(N);
  std::vector<uint8_t> tok(N);
  std::vector<uint16_t> pri(size_t(N) * 208);
  long ndoc = 0;
  for (long i = 0; i < N; i++) {
    pk[i].prev1 = rows[i].p1; pk[i].prev2 = rows[i].p2; pk[i].match_byte = rows[i].mb; pk[i].match_class = rows[i].mc;
    tok[i] = rows[i].tok; std::memcpy(&pri[size_t(i) * 208], rows[i].prior, 416);
    ndoc += (rows[i].fl >> 2) & 1;
  }
  std::printf("rows %ld docs %ld\n", N, ndoc);
  TransformerOpt tf(argv[1], fx2::opt::AttnKind::KVI8);
  std::vector<float> ref(size_t(N) * 208), out(size_t(N) * 208);
  const int Ms[] = {1, 0, 2, 3, 4, 5, 6, 8, 12, 16};  // 0 = shipped step() (with fast-weight head)
  const int NM = sizeof(Ms) / sizeof(Ms[0]);
  std::vector<std::vector<double>> cyc(NM), sec(NM);
  for (int rep = 0; rep < REPS; rep++) {
    for (int mi = 0; mi < NM; mi++) {
      const int m = Ms[mi];
      float* o = (rep == 0 && m == 1) ? ref.data() : out.data();
      if (fx2::opt::prof_enabled()) fx2::opt::prof_reset();
      double t0 = now(); uint64_t c0 = __rdtsc();
      long i = 0;
      while (i < N) {
        if (i == 0 || ((rows[i].fl >> 2) & 1)) tf.begin_article(0);
        if (m == 0) {
          tf.set_gelesen(true);
          tf.step(tok[i], &pri[size_t(i) * 208], o + size_t(i) * 208, pk[i]);
          i++;
          continue;
        }
        int n = 1;
        while (n < m && i + n < N && !((rows[i + n].fl >> 2) & 1)) n++;
        tf.bench_block(n, &tok[i], &pri[size_t(i) * 208], &pk[i], o + size_t(i) * 208);
        i += n;
      }
      uint64_t c1 = __rdtsc(); double t1 = now();
      cyc[mi].push_back(double(c1 - c0) / N); sec[mi].push_back((t1 - t0) / N * 1e6);
      if (!(rep == 0 && m == 1)) {
        long same = 0; double mx = 0, kl = 0;
        for (long r = 0; r < N; r++) {
          bool eq = std::memcmp(&ref[size_t(r) * 208], &out[size_t(r) * 208], 208 * 4) == 0;
          same += eq;
          for (int v = 0; v < 208; v++) {
            double a = ref[size_t(r) * 208 + v], b = out[size_t(r) * 208 + v];
            mx = std::fmax(mx, std::fabs(a - b));
          }
          // cross-entropy of the actual next token under both (to see if any drift matters)
        }
        if (rep == 0) std::printf("m=%2d identical_rows %ld/%ld max_abs_diff %.3g\n", m, same, N, mx);
      }
      if (fx2::opt::prof_enabled() && rep == REPS - 1 && (m == 1 || m == 4 || m == 8)) {
        std::printf("--- profile m=%d (tsc ticks per row)\n", m); fx2::opt::prof_print(1.0, N); }
      std::fflush(stdout);
    }
  }
  // bits of the next token: ref (m=1) model CE over rows whose next row is the target
  double bits = 0; long nb = 0;
  for (long r = 0; r + 1 < N; r++) if (!((rows[r + 1].fl >> 2) & 1) && !(rows[r + 1].fl & 1)) {
    bits += -std::log2(std::fmax(ref[size_t(r) * 208 + tok[r + 1]], 1e-9)); nb++; }
  std::printf("ref bits/row over %ld rows: %.4f\n", nb, bits / nb);
  std::printf("%4s %12s %12s %12s %12s\n", "m", "tsc/row_med", "us/row_med", "us/row_min", "rel_to_m1");
  double base = 0;
  for (int mi = 0; mi < NM; mi++) {
    std::vector<double> s = sec[mi], c = cyc[mi];
    std::sort(s.begin(), s.end()); std::sort(c.begin(), c.end());
    double med = s[s.size() / 2];
    if (Ms[mi] == 1) base = med;
    std::printf("%4d %12.0f %12.2f %12.2f %12s\n", Ms[mi], c[c.size() / 2], med, s[0], "");
  }
  for (int mi = 0; mi < NM; mi++) {
    std::vector<double> s = sec[mi]; std::sort(s.begin(), s.end());
    std::printf("rel m=%2d %.4f\n", Ms[mi], s[s.size() / 2] / base);
  }
  return 0;
}
