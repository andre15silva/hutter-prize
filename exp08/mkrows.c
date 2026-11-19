// mkrows.c - slot 08: cut R fed rows (from a document start at/after fraction F of the dump) with their
// PPMd priors into a bench file.  Record: tok p1 p2 mb mc flags pad pad | 208 x f16 prior  (424 B).
// Stream row with src p gets probs[p] (package priors are indexed by src; checked: ppmd-bytes[src]==tok);
// an inserted row gets the prior of the preceding stream row (timing-only approximation).
#define _FILE_OFFSET_BITS 64
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
typedef struct { int32_t src; uint8_t tok, p1, p2, mb, mc, fl; uint16_t res; } __attribute__((packed)) Rec;
int main(int argc, char** argv) {
  if (argc < 6) { fprintf(stderr, "mkrows ZEILEN PRIORDIR FRAC R OUT\n"); return 1; }
  double frac = atof(argv[3]); long R = atol(argv[4]);
  char path[4096];
  FILE* f = fopen(argv[1], "rb"); fseeko(f, 0, SEEK_END); long nrec = ftello(f) / 12;
  long start = (long)(frac * nrec);
  fseeko(f, (off_t)start * 12, SEEK_SET);
  Rec r; long i = start;
  while (fread(&r, 12, 1, f) == 1) { if (r.fl & 4) break; i++; }
  fseeko(f, (off_t)i * 12, SEEK_SET);
  sprintf(path, "%s/ppmd-probs.float16", argv[2]); FILE* fp = fopen(path, "rb");
  FILE* fo = fopen(argv[5], "wb");
  uint16_t prior[208]; memset(prior, 0, sizeof prior);
  long ndoc = 0, nins = 0;
  for (long k = 0; k < R; k++) {
    if (fread(&r, 12, 1, f) != 1) break;
    if (!(r.fl & 1) && r.src >= 0) {
      fseeko(fp, (off_t)r.src * 416, SEEK_SET);
      if (fread(prior, 2, 208, fp) != 208) return 3;
    } else nins++;
    ndoc += (r.fl >> 2) & 1;
    uint8_t h[8] = {r.tok, r.p1, r.p2, r.mb, r.mc, r.fl, 0, 0};
    fwrite(h, 1, 8, fo); fwrite(prior, 2, 208, fo);
  }
  fclose(fo);
  fprintf(stderr, "start record %ld rows %ld docs %ld inserted %ld\n", i, R, ndoc, nins);
  return 0;
}
