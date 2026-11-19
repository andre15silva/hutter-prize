// costsim.c - slot 08: relative transformer time of speculative batching on real drafter traces.
// usage: costsim COSTS(c1..c16 per-pass cost relative to one single row) EPS DR_FILE...
//   EPS = extra cost of one wasted speculative row outside the transformer (PPMd/match run-ahead + undo),
//   relative to one single-row transformer step.
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
// empirical accuracy of the match drafter per length class (full stream, out/full_match.txt)
static const double macc[16] = {.1657,.2967,.5555,.6336,.7219,.7419,.7629,.7824,.8030,.8208,.8240,.8302,.8514,.8595,.8664,.9202};
int main(int argc, char** argv) {
  double C[33]; char* s = argv[1];
  for (int m = 1; m <= 16; m++) { C[m] = strtod(s, &s); if (*s == ',') s++; }
  double eps = atof(argv[2]);
  for (int fi = 3; fi < argc; fi++) {
    FILE* f = fopen(argv[fi], "rb"); fseek(f, 0, SEEK_END); long n = ftell(f) / 8; fseek(f, 0, SEEK_SET);
    float* conf = malloc(n * 4); uint8_t* ok = malloc(n); double* p = malloc(n * 8); uint8_t* okp = malloc(n); double* pa = malloc(n * 8);
    for (long i = 0; i < n; i++) {
      float c; uint8_t h[4]; if (fread(&c, 4, 1, f) != 1 || fread(h, 1, 4, f) != 4) return 2;
      int contig = h[3] >> 7, mc = h[3] & 15;
      int mok = h[2] == h[1] && contig, pok = h[0] == h[1] && contig;
      double mp = h[2] == 208 ? 0 : macc[mc];
      conf[i] = c; okp[i] = pok;
      { double a = (h[2] != 208 && h[2] == h[0]) ? 1 - (1 - c) * (1 - mp) : (mp > c ? mp * (1 - c) : c * (1 - mp)); pa[i] = a; }
      if (mp > c) { p[i] = mp; ok[i] = mok; } else { p[i] = c; ok[i] = pok; }
    }
    fclose(f);
    printf("== %s rows %ld\n", argv[fi], n);
    printf("%-22s %3s %8s %8s %8s %10s\n", "policy", "M", "acc/pass", "rows/pas", "waste/r", "rel_time");
    double best = 9; char bestn[64] = "";
    for (int kind = 0; kind < 4; kind++)
    for (int ti = 0; ti < 8; ti++) {
      static const double taus[] = {0.3, 0.5, 0.7, 0.8, 0.9, 0.95, 0.98, 0.99};
      double tau = taus[ti];
      for (int M = 2; M <= 16; M *= 2) {
        long t = 0, passes = 0, rows = 0, acc = 0; double cost = 0;
        while (t < n) {
          int m = 1; double prod = 1;
          while (m < M && t + m - 1 < n - 1) {
            double q = kind == 1 ? conf[t + m - 1] : kind == 3 ? pa[t + m - 1] : p[t + m - 1];
            if (kind == 2) { prod *= q; if (prod < tau) break; } else if (q < tau) break;
            m++;
          }
          const uint8_t* okk = kind == 1 ? okp : ok;
          int a = 1; while (a < m && okk[t + a - 1]) a++;
          passes++; rows += m; acc += a; cost += C[m] + eps * (m - a);
          t += a;
        }
        double rel = cost / n;
        const char* kn = kind == 0 ? "best-of conf>=" : kind == 1 ? "ppmd conf>=" : kind == 2 ? "best-of cumprod>=" : "agree-conf>=";
        printf("%-18s%.2f %3d %8.3f %8.3f %8.4f %10.4f\n", kn, tau, M, (double)acc / passes, (double)rows / passes,
               (double)(rows - acc) / n, rel);
        if (rel < best) { best = rel; snprintf(bestn, 64, "%s%.2f M=%d", kn, tau, M); }
      }
    }
    // oracle stopping: pass length = run of correct drafts + 1, capped at M
    for (int M = 2; M <= 16; M *= 2) {
      long t = 0; double cost = 0; long passes = 0;
      while (t < n) { int a = 1; while (a < M && t + a - 1 < n - 1 && ok[t + a - 1]) a++; cost += C[a]; passes++; t += a; }
      printf("oracle-stop M=%2d acc/pass %.3f rel_time %.4f\n", M, (double)n / passes, cost / n);
    }
    printf("BEST %s rel_time %.4f\n", bestn, best);
  }
  return 0;
}
