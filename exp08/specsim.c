// specsim.c - slot 08: how many transformer rows could be batched by speculative drafting.
// Reads the training package's fed-row dump (zeilen.dump, 12-B records) and optionally the PPMd prior
// dump (ppmd-probs.float16 + ppmd-quelle.u8 + ppmd-bytes_roh.uint8) and simulates passes:
// a pass at stream row t computes rows t..t+m-1, rows t+1.. on drafted inputs; accepted = 1 + leading
// correct drafts.  Exact counts on the real stream.
// usage: specsim ZEILEN [PRIORDIR START_FRAC LEN]   (PPMd part only over coded bytes [start, start+len))
#define _FILE_OFFSET_BITS 64
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <math.h>

typedef struct { int32_t src; uint8_t tok, p1, p2, mb, mc, fl; uint16_t res; } __attribute__((packed)) Rec;

static float h2f(uint16_t h) {
  uint32_t s = (h >> 15) & 1, e = (h >> 10) & 31, m = h & 1023, f;
  if (e == 0) { if (!m) f = s << 31; else { e = 127 - 15 + 1; while (!(m & 1024)) { m <<= 1; e--; } m &= 1023; f = (s << 31) | (e << 23) | (m << 13); } }
  else if (e == 31) f = (s << 31) | 0x7f800000 | (m << 13);
  else f = (s << 31) | ((e - 15 + 127) << 23) | (m << 13);
  float r; memcpy(&r, &f, 4); return r;
}

// drafter state per stream row i (predicting the byte of stream row i+1):
//   avail[i] (bit k = drafter k has a draft), ok[i] (bit k = draft correct)
#define ND 16
static const char* dname[ND];
static int ndr = 0;

typedef struct { long passes, rows, acc; long hist[33]; } Res;

static void sim(const uint8_t* avail, const uint8_t* ok, long n, int bit, int M, Res* r, const uint16_t* lim) {
  memset(r, 0, sizeof *r);
  long t = 0;
  while (t < n) {
    int m = 1;
    while (m < M && t + m - 1 < n - 1 && (avail[t + m - 1] >> bit & 1)) {
      if (lim && m >= lim[t + m - 1]) break;
      m++;
    }
    int a = 1;
    while (a < m && (ok[t + a - 1] >> bit & 1)) a++;
    r->passes++; r->rows += m; r->acc += a; r->hist[a > 32 ? 32 : a]++;
    t += a;
  }
}

int main(int argc, char** argv) {
  if (argc < 2) { fprintf(stderr, "usage\n"); return 1; }
  FILE* f = fopen(argv[1], "rb");
  fseeko(f, 0, SEEK_END); long nrec = ftello(f) / 12; fseeko(f, 0, SEEK_SET);
  // pass 1: stream rows (not inserted): tok, mb, mc, src, masked
  long cap = nrec;
  uint8_t* tok = malloc(cap); uint8_t* mb = malloc(cap); uint8_t* mc = malloc(cap); int32_t* src = malloc(cap * 4);
  uint8_t* masked = malloc(cap);
  long n = 0, nins = 0;
  Rec buf[65536];
  size_t k;
  while ((k = fread(buf, 12, 65536, f)) > 0) {
    for (size_t j = 0; j < k; j++) {
      if (buf[j].src == -2) continue;
      if (buf[j].fl & 1) { nins++; continue; }
      tok[n] = buf[j].tok; mb[n] = buf[j].mb; mc[n] = buf[j].mc; src[n] = buf[j].src; masked[n] = (buf[j].fl >> 1) & 1; n++;
    }
  }
  fclose(f);
  fprintf(stderr, "records %ld stream rows %ld inserted %ld\n", nrec, n, nins);
  // alignment check: match byte of row i vs tok of row i+1 and tok of row i
  long same_next = 0, same_cur = 0, have = 0, contig = 0, nmask = 0;
  for (long i = 0; i + 1 < n; i++) {
    if (src[i + 1] == src[i] + 1) contig++;
    nmask += masked[i];
    if (mb[i] == 208) continue;
    have++; same_next += (mb[i] == tok[i + 1]); same_cur += (mb[i] == tok[i]);
  }
  printf("stream_rows %ld contiguous_next %ld masked %ld match_avail %ld (%.4f) mb==tok[i+1] %.4f mb==tok[i] %.4f\n",
         n, contig, nmask, have, (double)have / n, (double)same_next / have, (double)same_cur / have);
  // per-class accuracy of match drafter
  long cc[16] = {0}, co[16] = {0};
  for (long i = 0; i + 1 < n; i++) if (mb[i] != 208) { cc[mc[i]]++; co[mc[i]] += (mb[i] == tok[i + 1]); }
  for (int c = 0; c < 16; c++) printf("match_class %2d rows %10ld (%.4f) acc %.4f\n", c, cc[c], (double)cc[c] / n, cc[c] ? (double)co[c] / cc[c] : 0);

  // drafters over the whole stream: match with class >= c
  static const int cls[] = {0, 1, 2, 3, 4, 6, 8, 15};
  uint8_t* avail = calloc(n, 1); uint8_t* ok = calloc(n, 1);
  for (int d = 0; d < 8; d++) {
    char* s = malloc(32); sprintf(s, "match_cls>=%d", cls[d]); dname[d] = s;
    for (long i = 0; i + 1 < n; i++) if (mb[i] != 208 && mc[i] >= cls[d]) {
      avail[i] |= 1 << d; if (mb[i] == tok[i + 1] && src[i + 1] == src[i] + 1) ok[i] |= 1 << d;
    }
  }
  static const int Ms[] = {2, 4, 8, 16, 32};
  printf("\n== whole stream, match drafter (rows = stream rows)\n");
  printf("%-14s %3s %12s %12s %8s %8s %8s\n", "drafter", "M", "passes", "rows_comp", "acc/pass", "rows/pass", "waste");
  for (int d = 0; d < 8; d++) for (int mi = 0; mi < 5; mi++) {
    Res r; sim(avail, ok, n, d, Ms[mi], &r, NULL);
    printf("%-14s %3d %12ld %12ld %8.3f %8.3f %8.4f\n", dname[d], Ms[mi], r.passes, r.rows, (double)r.acc / r.passes,
           (double)r.rows / r.passes, (double)(r.rows - r.acc) / n);
  }
  if (argc < 5) return 0;

  // PPMd drafter over stream rows [i0, i0+len): probs row src[i] (package priors are indexed by src)
  char path[4096];
  double frac = atof(argv[3]); long len = atol(argv[4]);
  long i0 = (long)(frac * n); if (i0 + len + 1 > n) len = n - i0 - 1;
  long m = len;
  sprintf(path, "%s/ppmd-probs.float16", argv[2]); FILE* fp = fopen(path, "rb");
  fseeko(fp, 0, SEEK_END); long nprob = ftello(fp) / 416;
  uint8_t* pok = calloc(len, 1); float* pconf = calloc(len, 4); uint8_t* parg = calloc(len, 1);
  uint16_t row[208]; long cur = -1; long pcorrect = 0;
  for (long ii = 0; ii < len; ii++) {
    long k = src[i0 + ii];
    if (k < 0 || k >= nprob) { pconf[ii] = -1; continue; }
    if (k != cur + 1) fseeko(fp, (off_t)k * 416, SEEK_SET);
    if (fread(row, 2, 208, fp) != 208) return 3;
    cur = k;
    int am = 0; float best = -1;
    for (int v = 0; v < 208; v++) { float x = h2f(row[v]); if (x > best) { best = x; am = v; } }
    parg[ii] = am; pconf[ii] = best; pok[ii] = (am == tok[i0 + ii + 1]) && src[i0 + ii + 1] == k + 1; pcorrect += pok[ii];
  }
  fclose(fp);
  long p0 = i0;
  if (argc >= 6) {  // per-row dump: conf(f32) parg tgt mb mc contiguous
    FILE* fd = fopen(argv[5], "wb");
    for (long ii = 0; ii < len; ii++) {
      long i = i0 + ii; uint8_t h[4] = {parg[ii], tok[i + 1], mb[i], (uint8_t)(mc[i] | ((src[i + 1] == src[i] + 1) << 7))};
      fwrite(&pconf[ii], 4, 1, fd); fwrite(h, 1, 4, fd);
    }
    fclose(fd);
  }
  printf("\n== PPMd argmax drafter over stream rows [%ld, %ld) (src %d..%d): acc %.4f\n", i0, i0 + len, src[i0], src[i0 + len - 1], (double)pcorrect / len);
  static const double th[] = {0.0, 0.3, 0.5, 0.7, 0.8, 0.9, 0.95, 0.99};
  for (int b = 0; b < 8; b++) { long c = 0, o = 0; for (long i = 0; i < len; i++) if (pconf[i] >= th[b]) { c++; o += pok[i]; }
    printf("ppmd conf>=%.2f frac %.4f acc %.4f\n", th[b], (double)c / len, c ? (double)o / c : 0); }
  { long c = 0, o = 0, both = 0; for (long i = 0; i < len; i++) { int mo = mb[i0+i] == tok[i0+i+1]; c += mo; o += pok[i]; both += (mo || pok[i]); }
    printf("match ok %.4f ppmd ok %.4f either ok %.4f (oracle union)\n", (double)c/len, (double)o/len, (double)both/len); }
  uint8_t* av2 = calloc(m, 1); uint8_t* ok2 = calloc(m, 1);
  int nd2 = 0; const char* dn2[8];
  static const double pth[] = {0.0, 0.5, 0.8, 0.9};
  // drafters: 0..3 ppmd conf>=pth; 4..7 match(cls>=2) else ppmd conf>=pth
  for (long ii = 0; ii < m; ii++) {
    long i = i0 + ii; long pp = ii; (void)p0;
    if (pconf[pp] < 0 || src[i + 1] != src[i] + 1) continue;
    int tgt = tok[i + 1];
    for (int b = 0; b < 4; b++) {
      if (pconf[pp] >= pth[b]) { av2[ii] |= 1 << b; if (parg[pp] == tgt) ok2[ii] |= 1 << b; }
      int hm = mb[i] != 208 && mc[i] >= 2;
      if (hm) { av2[ii] |= 1 << (4 + b); if (mb[i] == tgt) ok2[ii] |= 1 << (4 + b); }
      else if (pconf[pp] >= pth[b]) { av2[ii] |= 1 << (4 + b); if (parg[pp] == tgt) ok2[ii] |= 1 << (4 + b); }
    }
  }
  for (int b = 0; b < 4; b++) { char* s = malloc(40); sprintf(s, "ppmd>=%.1f", pth[b]); dn2[b] = s;
    s = malloc(40); sprintf(s, "m2|ppmd>=%.1f", pth[b]); dn2[4 + b] = s; }
  nd2 = 8;
  // also the match drafter alone on this range for comparison (bit from global arrays)
  printf("%-14s %3s %12s %12s %8s %8s %8s\n", "drafter", "M", "passes", "rows_comp", "acc/pass", "rows/pass", "waste");
  for (int d = 0; d < nd2; d++) for (int mi = 0; mi < 5; mi++) {
    Res r; sim(av2, ok2, m, d, Ms[mi], &r, NULL);
    printf("%-14s %3d %12ld %12ld %8.3f %8.3f %8.4f\n", dn2[d], Ms[mi], r.passes, r.rows, (double)r.acc / r.passes,
           (double)r.rows / r.passes, (double)(r.rows - r.acc) / m);
  }
  for (int mi = 0; mi < 5; mi++) { Res r; sim(avail + i0, ok + i0, m, 2, Ms[mi], &r, NULL);
    printf("%-14s %3d %12ld %12ld %8.3f %8.3f %8.4f\n", "match>=2(rng)", Ms[mi], r.passes, r.rows, (double)r.acc / r.passes,
           (double)r.rows / r.passes, (double)(r.rows - r.acc) / m); }
  return 0;
}
