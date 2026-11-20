// bitscreen.c (slot 17): bit-level screen for new context models next to the leader's final probability.
// Inputs: per-byte L1 dump (24-B records: pos, byte, ...) for the byte history, and the per-coded-bit dump of the
// same run (24-B records: u32 pos, u8 bit context (partial byte with leading 1), u8 bit, u8 live, u8 0,
// f32 final logit, f32 tf, f32 fxcm true final input, f32 ppmd), both from exp/17-bitdump.
// For every coded bit at stream position >= Z0, a small online final stage is run on top of the leader's final logit:
//   logistic mixer over [final logit, candidate inputs..., bias] with weight sets selected per (bit position x
//   candidate confidence), then an interpolated APM on the mixer output (per bit position), averaged 1:3.
// "base" = the same stage with the final logit only (recalibration of the final by this stage).
// Gain of a candidate set = cost(base) - cost(base + candidates). Every cost is an exact sequential code length
// (all state is causal: updated after the bit is coded).
// Candidate sets (one stage each, run side by side):
//   VALID   : the dump's fxcm TRUE final input (validation on a run with L1_FXCM_NEUTRAL=2: should recover the
//             ablation loss measured exactly between the two runs' dumps)
//   TFPP    : tf + ppmd inputs (control: already inside the final; should be ~0)
//   one stage per new count-model family (input-specific memory): raw order k, '@'-free order k, word contexts,
//   and a doc-local fast-adapting order-2/3 pair.
// usage: bitscreen <byte_dump> <bit_dump> <z0> [tablebits]
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef struct { uint32_t pos; uint8_t b, fl, mb, ml; float fin, tf, fx, pp; } __attribute__((packed)) ByteRec;
typedef struct { uint32_t pos; uint8_t ctx, bit, live, z; float xf, tf, fx, pp; } __attribute__((packed)) BitRec;

static inline uint64_t mix64(uint64_t x) {
  x ^= x >> 30; x *= 0xbf58476d1ce4e5b9ULL; x ^= x >> 27; x *= 0x94d049bb133111ebULL; x ^= x >> 31; return x;
}
static inline double sq(double x) { return 1.0 / (1.0 + exp(-x)); }
static inline double st(double p) { return log(p / (1.0 - p)); }
static inline double clampx(double x) { return x < -15 ? -15 : x > 15 ? 15 : x; }

// ---------------------------------------------------------------- bit-level count model
typedef struct { uint16_t p; uint8_t n; uint8_t chk; } BSlot;
typedef struct {
  BSlot* t; uint64_t mask; int lim;
  BSlot* cur; uint8_t curchk;
} BModel;
static void bm_init(BModel* m, int tb, int lim) {
  m->t = (BSlot*)calloc(1ULL << tb, sizeof(BSlot)); m->mask = (1ULL << tb) - 1; m->lim = lim;
  if (!m->t) { fprintf(stderr, "oom\n"); exit(1); }
}
// returns stretched prediction and count n (0 = unseen)
static inline double bm_pred(BModel* m, uint64_t h, int* n) {
  h = mix64(h);
  BSlot* s = &m->t[h & m->mask];
  uint8_t c = (uint8_t)(h >> 56) | 1;
  m->cur = s; m->curchk = c;
  if (s->chk != c) { *n = 0; return 0; }
  *n = s->n;
  double p = (s->p + 0.5) / 65536.0;
  return clampx(st(p));
}
static inline void bm_upd(BModel* m, int bit) {
  BSlot* s = m->cur;
  if (s->chk != m->curchk) { s->chk = m->curchk; s->p = 32768; s->n = 0; }
  int n = s->n < m->lim ? s->n : m->lim;
  int target = bit ? 65535 : 0;
  s->p += (int)((target - (int)s->p) / (n + 1.5));
  if (s->n < 255) s->n++;
}

// ---------------------------------------------------------------- final stage (mixer + APM)
#define MAXIN 8
static double G_LR = 0.002, G_APMR = 0.02, G_APMW = 0.75;
typedef struct {
  const char* name;
  int nin;
  double w[8 * 4 * 4][MAXIN + 2];
  double wb[256 * 4][MAXIN + 2];   // mixer B: selected by the partial byte x final confidence
  double wc[256 * 8][MAXIN + 2];   // mixer C: selected by the previous byte x bit position
  double w2[8][3];                 // layer 2 over the three mixers, per bit position
  double apm[8][33];
  double cost;
  double lr;
} Stage;
static void stage_init(Stage* S, const char* name, int nin) {
  S->name = name; S->nin = nin; S->cost = 0; S->lr = G_LR;
  for (int k = 0; k < 128; k++) {
    for (int i = 0; i < MAXIN + 2; i++) S->w[k][i] = 0;
    S->w[k][0] = 1.0;   // start as the identity on the final logit
  }
  for (int k = 0; k < 1024; k++) { for (int i = 0; i < MAXIN + 2; i++) S->wb[k][i] = 0; S->wb[k][0] = 1.0; }
  for (int k = 0; k < 2048; k++) { for (int i = 0; i < MAXIN + 2; i++) S->wc[k][i] = 0; S->wc[k][0] = 1.0; }
  for (int j = 0; j < 8; j++) for (int i = 0; i < 3; i++) S->w2[j][i] = 1.0 / 3;
  for (int j = 0; j < 8; j++)
    for (int i = 0; i < 33; i++) S->apm[j][i] = sq((i - 16) / 2.0) * 65536;
}
// x[0] = final logit, x[1..nin] candidate inputs; sel = confidence bucket 0..3; bp = bit position 0..7
static int G_CTX = 1, G_PB = 0;   // set per bit by the caller (partial byte, previous byte)
static int G_L2 = 0;
static inline void stage_run(Stage* S, const double* x, int bp, int sel, int bit) {
  const double ax = fabs(x[0]);
  const int fc = ax < 1 ? 0 : ax < 3 ? 1 : ax < 6 ? 2 : 3;
  double* w = S->w[(bp * 4 + sel) * 4 + fc];
  int n = S->nin + 2;
  double xi[MAXIN + 2];
  for (int i = 0; i <= S->nin; i++) xi[i] = x[i];
  xi[S->nin + 1] = 0.3;   // bias
  double dot = 0;
  for (int i = 0; i < n; i++) dot += w[i] * xi[i];
  dot = clampx(dot);
  double* wB = S->wb[(G_CTX & 255) * 4 + fc];
  double* wC = S->wc[(G_PB & 255) * 8 + bp];
  double dB = 0, dC = 0;
  if (G_L2) {
    for (int i = 0; i < n; i++) { dB += wB[i] * xi[i]; dC += wC[i] * xi[i]; }
    dB = clampx(dB); dC = clampx(dC);
    double* v = S->w2[bp];
    double dA = dot;
    dot = clampx(v[0] * dA + v[1] * dB + v[2] * dC);
    double e2 = bit - sq(dot);
    v[0] += S->lr * e2 * dA; v[1] += S->lr * e2 * dB; v[2] += S->lr * e2 * dC;
    double eA = bit - sq(dA), eB = bit - sq(dB), eC = bit - sq(dC);
    for (int i = 0; i < n; i++) { w[i] += S->lr * eA * xi[i]; wB[i] += S->lr * eB * xi[i]; wC[i] += S->lr * eC * xi[i]; }
  }
  double pm = sq(dot);
  // APM on the mixer output
  double pos = (dot + 8.0) * 2.0;
  if (pos < 0) pos = 0;
  if (pos > 31.999) pos = 31.999;
  int lo = (int)pos;
  double fr = pos - lo;
  double pa = ((1 - fr) * S->apm[bp][lo] + fr * S->apm[bp][lo + 1]) / 65536.0;
  double p = (1 - G_APMW) * pm + G_APMW * pa;
  if (p < 1.0 / 65536) p = 1.0 / 65536;
  if (p > 1 - 1.0 / 65536) p = 1 - 1.0 / 65536;
  S->cost += -log2(bit ? p : 1 - p);
  if (!G_L2) {
    double err = bit - pm;
    for (int i = 0; i < n; i++) w[i] += S->lr * err * xi[i];
  }
  double tgt = bit ? 65535.0 : 0.0;
  S->apm[bp][lo] += (tgt - S->apm[bp][lo]) * (1 - fr) * G_APMR;
  S->apm[bp][lo + 1] += (tgt - S->apm[bp][lo + 1]) * fr * G_APMR;
}

static int is_sep(int c) {
  return c == ' ' || c == '\n' || c == '[' || c == ']' || c == '|' || c == '\'' || c == ',' || c == '.' || c == '(' ||
         c == ')' || c == '=' || c == '{' || c == '}' || c == ':' || c == ';' || c == '"' || c == '*' || c == '#';
}
static inline int nbucket(int n) { return n == 0 ? 0 : n < 3 ? 1 : n < 12 ? 2 : 3; }

int main(int argc, char** argv) {
  if (argc < 4) { fprintf(stderr, "usage: bitscreen byte_dump bit_dump z0 [tablebits]\n"); return 1; }
  long z0 = atol(argv[3]);
  int tb = argc > 4 ? atoi(argv[4]) : 22;
  if (argc > 5) G_LR = atof(argv[5]);
  if (argc > 6) G_APMR = atof(argv[6]);
  if (argc > 7) G_APMW = atof(argv[7]);
  if (argc > 8) G_L2 = atoi(argv[8]);
  printf("lr %g apm_rate %g apm_weight %g\n", G_LR, G_APMR, G_APMW);
  FILE* f = fopen(argv[1], "rb");
  if (!f) { perror(argv[1]); return 1; }
  fseek(f, 0, SEEK_END); long nby = ftell(f) / 24; fseek(f, 0, SEEK_SET);
  uint8_t* B = (uint8_t*)malloc(nby);
  float* FIN = (float*)malloc(sizeof(float) * nby);
  { ByteRec r; for (long i = 0; i < nby; i++) { if (fread(&r, 24, 1, f) != 1) { nby = i; break; } B[i] = r.b; FIN[i] = r.fin; } }
  fclose(f);
  FILE* fb = fopen(argv[2], "rb");
  if (!fb) { perror(argv[2]); return 1; }

  // models
  enum { NR = 4, NN = 3 };
  const int rk[NR] = {6, 12, 24, 48};
  const int nk[NN] = {6, 12, 24};
  BModel MR[NR], MN[NN], MW1, MW2, MWS, ML2, ML3;
  for (int i = 0; i < NR; i++) bm_init(&MR[i], tb, 60);
  for (int i = 0; i < NN; i++) bm_init(&MN[i], tb, 60);
  bm_init(&MW1, tb, 60); bm_init(&MW2, tb, 60); bm_init(&MWS, tb, 60);
  bm_init(&ML2, tb, 6); bm_init(&ML3, tb, 6);   // fast-adapting (local burstiness)

  enum { S_BASE, S_VALID, S_TFPP, S_RAW, S_NORM, S_WORD, S_LOCAL, S_ALL, NS };
  Stage S[NS];
  stage_init(&S[S_BASE], "base (final only)", 0);
  stage_init(&S[S_VALID], "VALID +fxcm true final", 1);
  stage_init(&S[S_TFPP], "CONTROL +tf +ppmd", 2);
  stage_init(&S[S_RAW], "+raw order 6,12,24,48", 4);
  stage_init(&S[S_NORM], "+'@'-free order 6,12,24", 3);
  stage_init(&S[S_WORD], "+word1, word2, skipword", 3);
  stage_init(&S[S_LOCAL], "+fast order 2,3", 2);
  stage_init(&S[S_ALL], "+all new (raw,norm,word,local)", 8);
  // only 8 inputs fit in ALL: raw 12,24,48 + norm 12,24 + word1, skipword + local3

  // rolling history state, advanced byte by byte up to the record's pos
  const uint64_t P = 0x9E3779B97F4A7C15ULL | 1;
  uint64_t PW[65]; PW[0] = 1; for (int i = 1; i <= 64; i++) PW[i] = PW[i - 1] * P;
  uint64_t Hr[65] = {0}, Hn[65] = {0};
  uint8_t* NB = (uint8_t*)malloc(nby + 1);
  long nn = 0, hp = 0;   // bytes of history consumed
  uint64_t wcur = 0, w1 = 0, w2 = 0;
  double raw_base = 0;
  long nbits = 0;
  BitRec r;
  uint64_t hR[NR], hN[NN], hW1 = 0, hW2 = 0, hWS = 0, hL2 = 0, hL3 = 0;
  long cur_pos = -1;
  while (fread(&r, 24, 1, fb) == 1) {
    if ((long)r.pos >= nby - 1) break;
    if ((long)r.pos != cur_pos) {
      // advance history to r.pos
      while (hp < (long)r.pos) {
        int y = B[hp];
        for (int k = 64; k >= 1; k--) { uint64_t out = hp - k >= 0 ? (uint64_t)B[hp - k] + 1 : 0; Hr[k] = Hr[k] * P + y + 1 - out * PW[k]; }
        if (y != '@') {
          NB[nn] = (uint8_t)y;
          for (int k = 64; k >= 1; k--) { uint64_t out = nn - k >= 0 ? (uint64_t)NB[nn - k] + 1 : 0; Hn[k] = Hn[k] * P + y + 1 - out * PW[k]; }
          nn++;
          if (is_sep(y)) { if (wcur) { w2 = w1; w1 = wcur; } wcur = 0; } else wcur = mix64(wcur * 257 + y + 1);
        }
        hp++;
      }
      cur_pos = r.pos;
      for (int i = 0; i < NR; i++) hR[i] = Hr[rk[i]] * 31 + rk[i];
      for (int i = 0; i < NN; i++) hN[i] = Hn[nk[i]] * 37 + nk[i] + 1000;
      hW1 = mix64(w1 * 31 + wcur + 11); hW2 = mix64(mix64(w2 * 31 + w1) + wcur + 12); hWS = mix64(mix64(w2 + 77) + wcur + 13);
      hL2 = Hr[2] * 41 + 2000; hL3 = Hr[3] * 43 + 3000;
    }
    if ((long)r.pos < z0) continue;
    const int bit = r.bit, ctx = r.ctx;
    int bp = 31 - __builtin_clz((unsigned)ctx | 1u); if (bp > 7) bp = 7;
    const double xf = clampx(r.xf);
    raw_base += -log2(bit ? sq(xf) : 1 - sq(xf));
    nbits++;
    // candidate predictions
    double xr[NR], xn[NN], xw[3], xl[2];
    int nr[NR], nnn[NN], nw[3], nl[2];
    for (int i = 0; i < NR; i++) xr[i] = bm_pred(&MR[i], hR[i] * 0x100 + ctx, &nr[i]);
    for (int i = 0; i < NN; i++) xn[i] = bm_pred(&MN[i], hN[i] * 0x100 + ctx, &nnn[i]);
    xw[0] = bm_pred(&MW1, hW1 * 0x100 + ctx, &nw[0]);
    xw[1] = bm_pred(&MW2, hW2 * 0x100 + ctx, &nw[1]);
    xw[2] = bm_pred(&MWS, hWS * 0x100 + ctx, &nw[2]);
    xl[0] = bm_pred(&ML2, hL2 * 0x100 + ctx, &nl[0]);
    xl[1] = bm_pred(&ML3, hL3 * 0x100 + ctx, &nl[1]);
    double x[MAXIN + 1];
    x[0] = xf;
    G_CTX = ctx; G_PB = r.pos > 0 ? B[r.pos - 1] : 0;
    stage_run(&S[S_BASE], x, bp, 0, bit);
    x[1] = clampx(r.fx); stage_run(&S[S_VALID], x, bp, 0, bit);
    x[1] = clampx(r.tf); x[2] = clampx(r.pp); stage_run(&S[S_TFPP], x, bp, 0, bit);
    for (int i = 0; i < NR; i++) x[1 + i] = xr[i];
    stage_run(&S[S_RAW], x, bp, nbucket(nr[NR - 1] > 0 ? nr[NR - 1] : nr[1]), bit);
    for (int i = 0; i < NN; i++) x[1 + i] = xn[i];
    stage_run(&S[S_NORM], x, bp, nbucket(nnn[NN - 1] > 0 ? nnn[NN - 1] : nnn[1]), bit);
    for (int i = 0; i < 3; i++) x[1 + i] = xw[i];
    stage_run(&S[S_WORD], x, bp, nbucket(nw[1]), bit);
    x[1] = xl[0]; x[2] = xl[1];
    stage_run(&S[S_LOCAL], x, bp, nbucket(nl[1]), bit);
    x[1] = xr[1]; x[2] = xr[2]; x[3] = xr[3]; x[4] = xn[1]; x[5] = xn[2]; x[6] = xw[0]; x[7] = xw[2]; x[8] = xl[1];
    stage_run(&S[S_ALL], x, bp, nbucket(nr[3] > 0 ? nr[3] : nr[1]), bit);
    // updates
    for (int i = 0; i < NR; i++) bm_upd(&MR[i], bit);
    for (int i = 0; i < NN; i++) bm_upd(&MN[i], bit);
    bm_upd(&MW1, bit); bm_upd(&MW2, bit); bm_upd(&MWS, bit); bm_upd(&ML2, bit); bm_upd(&ML3, bit);
    if (nbits % 50000000 == 0) fprintf(stderr, "%ld bits, pos %u\n", nbits, r.pos);
  }
  fclose(fb);
  double zone_fin = 0;
  for (long i = z0; i < cur_pos && i < nby; i++) zone_fin += FIN[i];   // bytes fully covered by the bit dump
  printf("zone from %ld to %ld: %ld coded bits; per-byte dump final %.0f bits; per-bit final %.0f bits (check)\n",
         z0, cur_pos + 1, nbits, zone_fin, raw_base);
  printf("%-34s %14s %14s %10s\n", "stage", "cost_bits", "gain_vs_base", "gain_%");
  for (int s = 0; s < NS; s++)
    printf("%-34s %14.0f %14.0f %10.4f\n", S[s].name, S[s].cost, S[S_BASE].cost - S[s].cost,
           100 * (S[S_BASE].cost - S[s].cost) / S[S_BASE].cost);
  return 0;
}
