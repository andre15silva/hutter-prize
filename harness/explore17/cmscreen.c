// cmscreen.c (slot 17): fast screen for NEW context models next to the leader's final probability.
// Input: slot 09's L1 dump (24-B record per coder-stream byte: pos u32, byte u8, flags u8, match byte u8, match len
// u8, f32 final/tf/fxcm/ppmd costs in bits of the true byte). For each candidate model (hashed context -> counts of
// the next byte, KT-like estimate with an adaptive order-0 fallback), the true byte's probability p_c is mixed with
// the leader's final probability p_f = 2^-final by an online linear mixture p = (1-w_k) p_f + w_k p_c, w_k per bucket
// k (causal: transformer-live flag x candidate count x candidate confidence), gradient step on log p.
// A linear mixture of two normalised distributions is normalised, so sum(-log2 p) is an exact, decodable code length
// given the final's distribution: gain = sum(final) - sum(-log2 p) is a LOWER bound on what a mixer could get from
// the candidate (the coder's logistic mixer + SSE would do better on the same information).
// Controls: re-mixing the leader's own experts (tf, fxcm, ppmd costs from the dump) measures how much "already used"
// information still registers in this screen.
// usage: cmscreen <dump> <zone_start> <end> [tablebits]
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef struct { uint32_t pos; uint8_t b, fl, mb, ml; float fin, tf, fx, pp; } __attribute__((packed)) Rec;

static inline uint64_t mix64(uint64_t x) {
  x ^= x >> 30; x *= 0xbf58476d1ce4e5b9ULL; x ^= x >> 27; x *= 0x94d049bb133111ebULL; x ^= x >> 31; return x;
}

typedef struct { uint32_t chk; uint8_t sym[4]; uint16_t cnt[4]; uint32_t pad; } Slot;  // 16 B

enum { K_RAW, K_NORM, K_W1, K_W2, K_WS, K_WS2, K_COL, K_CTL_PP, K_CTL_TF, K_CTL_FX };
typedef struct {
  const char* name; int kind, k;
  Slot* t; uint64_t mask;
  double lp[2 * 8 * 4][10];   // log posterior of each grid weight per bucket (Bayes mixture: regret <= log2 10 / bucket)
  double gain, nb;   // bits saved, scored bytes
  // per-candidate prediction state for the current byte
  Slot* cur; uint32_t curchk;
} Cand;

#define MAXK 64
static uint64_t PW[MAXK + 1];
static const uint64_t P = 0x9E3779B97F4A7C15ULL | 1;

static int is_sep(int c) {
  return c == ' ' || c == '\n' || c == '[' || c == ']' || c == '|' || c == '\'' || c == ',' || c == '.' || c == '(' ||
         c == ')' || c == '=' || c == '{' || c == '}' || c == ':' || c == ';' || c == '"' || c == '*' || c == '#';
}

int main(int argc, char** argv) {
  if (argc < 4) { fprintf(stderr, "usage: cmscreen dump zone_start end [tablebits]\n"); return 1; }
  const char* path = argv[1];
  long z0 = atol(argv[2]), end = atol(argv[3]);
  int tb = argc > 4 ? atoi(argv[4]) : 22;
  const int use_tf = argc > 5 && atoi(argv[5]) == 1;
  FILE* f = fopen(path, "rb");
  if (!f) { perror(path); return 1; }
  Rec* R = (Rec*)malloc(sizeof(Rec) * end);
  if (fread(R, sizeof(Rec), end, f) != (size_t)end) { fprintf(stderr, "short read\n"); return 1; }
  fclose(f);
  PW[0] = 1;
  for (int i = 1; i <= MAXK; i++) PW[i] = PW[i - 1] * P;

  Cand C[64];
  int nc = 0;
  const int raw_k[] = {1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 64};
  for (unsigned i = 0; i < sizeof raw_k / sizeof *raw_k; i++) { C[nc].kind = K_RAW; C[nc].k = raw_k[i]; nc++; }
  const int norm_k[] = {4, 8, 12, 16, 24, 32, 48};
  for (unsigned i = 0; i < sizeof norm_k / sizeof *norm_k; i++) { C[nc].kind = K_NORM; C[nc].k = norm_k[i]; nc++; }
  C[nc].kind = K_W1; nc++; C[nc].kind = K_W2; nc++; C[nc].kind = K_WS; nc++; C[nc].kind = K_WS2; nc++;
  C[nc].kind = K_COL; nc++;
  C[nc].kind = K_CTL_PP; nc++; C[nc].kind = K_CTL_TF; nc++; C[nc].kind = K_CTL_FX; nc++;
  static char names[64][32];
  for (int c = 0; c < nc; c++) {
    switch (C[c].kind) {
      case K_RAW: snprintf(names[c], 32, "raw%d", C[c].k); break;
      case K_NORM: snprintf(names[c], 32, "norm%d", C[c].k); break;
      case K_W1: strcpy(names[c], "word1+partial"); break;
      case K_W2: strcpy(names[c], "word2+partial"); break;
      case K_WS: strcpy(names[c], "skipword2+partial"); break;
      case K_WS2: strcpy(names[c], "skipwords3,2+partial"); break;
      case K_COL: strcpy(names[c], "column(above,col)"); break;
      case K_CTL_PP: strcpy(names[c], "CONTROL ppmd"); break;
      case K_CTL_TF: strcpy(names[c], "CONTROL tf"); break;
      case K_CTL_FX: strcpy(names[c], "CONTROL fxcm"); break;
    }
    C[c].name = names[c];
    if (C[c].kind < K_CTL_PP) {
      C[c].mask = (1ULL << tb) - 1;
      C[c].t = (Slot*)calloc(1ULL << tb, sizeof(Slot));
      if (!C[c].t) { fprintf(stderr, "oom\n"); return 1; }
    }
    for (int j = 0; j < 64; j++) for (int g = 0; g < 10; g++) C[c].lp[j][g] = 0;
    C[c].gain = C[c].nb = 0;
  }
  // rolling state
  uint64_t Hraw[MAXK + 1] = {0};
  uint8_t* nb = (uint8_t*)malloc(end + 1);   // normalised stream (no '@')
  long nn = 0;
  uint64_t Hn[MAXK + 1] = {0};
  uint64_t wcur = 0, w1 = 0, w2 = 0, w3 = 0;
  long line_start = 0, prev_line_start = -1;
  double o0[256];
  double o0n = 256;
  for (int i = 0; i < 256; i++) o0[i] = 1;
  const double alpha = 0.4;
  double base = 0;

  for (long i = 0; i < end; i++) {
    const int y = R[i].b;
    const int scored = i >= z0;
    const int live = R[i].fl & 1;
    const double bcost = use_tf ? (double)R[i].tf : (double)R[i].fin;   // base expert (sensitivity check: tf alone)
    const double pf = exp2(-bcost);
    if (scored) base += bcost;
    long col = i - line_start;
    for (int c = 0; c < nc; c++) {
      Cand* K = &C[c];
      double pc;
      int nbk = 0, cbk = 0;
      if (K->kind >= K_CTL_PP) {
        float v = K->kind == K_CTL_PP ? R[i].pp : K->kind == K_CTL_TF ? R[i].tf : R[i].fx;
        pc = exp2(-(double)v);
        nbk = 7; cbk = 0;
      } else {
        uint64_t h;
        switch (K->kind) {
          case K_RAW: h = Hraw[K->k] + (uint64_t)K->k * 0x1234567ULL; break;
          case K_NORM: h = Hn[K->k] + (uint64_t)K->k * 0x7654321ULL + 99; break;
          case K_W1: h = mix64(w1 * 31 + wcur + 1); break;
          case K_W2: h = mix64(mix64(w2 * 31 + w1) + wcur + 2); break;
          case K_WS: h = mix64(mix64(w2 + 77) + wcur + 3); break;
          case K_WS2: h = mix64(mix64(w3 * 31 + w2 + 78) + wcur + 4); break;
          default: {
            int above = (prev_line_start >= 0 && prev_line_start + col < line_start) ? R[prev_line_start + col].b : 256;
            h = mix64(((uint64_t)above << 20) + (col < 4095 ? col : 4095) + ((uint64_t)(i > 0 ? R[i - 1].b : 0) << 32) + 5);
          }
        }
        h = mix64(h);
        Slot* s = &K->t[h & K->mask];
        uint32_t chk = (uint32_t)(h >> 40) | 1;
        K->cur = s; K->curchk = chk;
        double N = 0, cy = 0, mx = 0;
        if (s->chk == chk) {
          for (int j = 0; j < 4; j++) {
            N += s->cnt[j];
            if (s->cnt[j] > mx) mx = s->cnt[j];
            if (s->sym[j] == y && s->cnt[j]) cy = s->cnt[j];
          }
        }
        pc = (cy + alpha * o0[y] / o0n) / (N + alpha);
        int Ni = (int)N;
        nbk = Ni == 0 ? 0 : Ni == 1 ? 1 : Ni == 2 ? 2 : Ni <= 4 ? 3 : Ni <= 8 ? 4 : Ni <= 16 ? 5 : Ni <= 64 ? 6 : 7;
        double cf = N > 0 ? mx / N : 0;
        cbk = cf < 0.5 ? 0 : cf < 0.8 ? 1 : cf < 0.95 ? 2 : 3;
      }
      if (scored) {
      int bk = (live * 8 + nbk) * 4 + cbk;
      static const double WG[10] = {0, 1.0 / 1024, 1.0 / 256, 1.0 / 64, 1.0 / 16, 0.125, 0.25, 0.4, 0.6, 0.8};
      double* L = K->lp[bk];
      double mxl = L[0];
      for (int g = 1; g < 10; g++) if (L[g] > mxl) mxl = L[g];
      double num = 0, den = 0, pg[10];
      for (int g = 0; g < 10; g++) {
        double pi = exp(L[g] - mxl);
        pg[g] = (1 - WG[g]) * pf + WG[g] * pc;
        if (pg[g] < 1e-300) pg[g] = 1e-300;
        num += pi * pg[g]; den += pi;
      }
      double pm = num / den;
      if (scored) { K->gain += bcost + log2(pm); K->nb += 1; }
      for (int g = 0; g < 10; g++) L[g] += log(pg[g]);
      }
      // update the count table
      if (K->kind < K_CTL_PP) {
        Slot* s = K->cur;
        if (s->chk != K->curchk) { memset(s, 0, sizeof *s); s->chk = K->curchk; }
        int j, lo = 0;
        for (j = 0; j < 4; j++) if (s->cnt[j] && s->sym[j] == y) break;
        if (j == 4) {
          for (j = 1; j < 4; j++) if (s->cnt[j] < s->cnt[lo]) lo = j;
          j = lo; s->sym[j] = (uint8_t)y; s->cnt[j] = 0;
        }
        s->cnt[j] += 2;
        if (s->cnt[j] > 1000) for (int q = 0; q < 4; q++) s->cnt[q] >>= 1;
      }
    }
    // advance history
    o0[y] += 1; o0n += 1;
    for (int k = MAXK; k >= 1; k--) {
      uint64_t out = (i - k >= 0) ? (uint64_t)R[i - k].b + 1 : 0;
      Hraw[k] = Hraw[k] * P + (uint64_t)y + 1 - out * PW[k];
    }
    if (y != '@') {
      nb[nn] = (uint8_t)y;
      for (int k = MAXK; k >= 1; k--) {
        uint64_t out = (nn - k >= 0) ? (uint64_t)nb[nn - k] + 1 : 0;
        Hn[k] = Hn[k] * P + (uint64_t)y + 1 - out * PW[k];
      }
      nn++;
      if (is_sep(y)) {
        if (wcur) { w3 = w2; w2 = w1; w1 = wcur; }
        wcur = 0;
      } else {
        wcur = mix64(wcur * 257 + y + 1);
      }
    }
    if (y == '\n') { prev_line_start = line_start; line_start = i + 1; }
    if ((i + 1) % 10000000 == 0) fprintf(stderr, "%ld\n", i + 1);
  }
  printf("zone [%ld,%ld): %ld bytes, final %.0f bits (%.5f bits/byte)\n", z0, end, end - z0, base, base / (end - z0));
  printf("%-24s %14s %10s %12s\n", "candidate", "gain_bits", "gain_%", "KB_S_scaled");
  for (int c = 0; c < nc; c++) {
    // scale: share of final bits in this zone applied to the article payload (76.4 MB, slot 09)
    double frac = C[c].gain / base;
    printf("%-24s %14.0f %10.4f %12.1f\n", C[c].name, C[c].gain, 100 * frac, frac * 76.4e6 / 1e3);
  }
  return 0;
}
