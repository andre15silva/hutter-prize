// Slot 45 M5: bytes whose value is fixed by markup already seen (a perfect markup model predicts them exactly).
// forced STREAM SEITEN OUT -> one byte per stream byte: 0 = free, 1 = separator tail, 2 = closing quote run after its
// first quote, 3 = heading closer after its first '=' plus the line feed behind it.
// Rules (pre-registered 2026-11-24 as "closers of open '''/heading = runs, ... set to 0"):
//  1  the page separator "  </page>\n" is "  L/" + code(page) + "N\n": after "\n  L" the 5 bytes "/\xdf\x98N\n" are fixed
//     (counted only where seiten.tsv puts a separator)
//  2  in a line, runs of 2..5 quotes are paired in order (open, close); in a closing run of the same length as its
//     opener every quote after the first is fixed
//  3  a heading line "M{k} ... M{k}" (k = 2..6): in the closing run every '=' after the first is fixed, and so is the
//     line feed right behind it
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
int main(int argc, char** argv) {
  if (argc < 4) return 2;
  FILE* f = fopen(argv[1], "rb"); fseek(f, 0, SEEK_END); long n = ftell(f); fseek(f, 0, SEEK_SET);
  unsigned char* s = malloc(n + 8); memset(s + n, 0, 8);
  if (fread(s, 1, n, f) != (size_t)n) return 3;
  fclose(f);
  unsigned char* o = calloc(n, 1);
  FILE* g = fopen(argv[2], "r"); char line[512]; long cnt[4] = {0};
  if (!fgets(line, sizeof line, g)) return 4;
  while (fgets(line, sizeof line, g)) {
    long pg, a, st, ts, tl;
    if (sscanf(line, "%ld\t%ld\t%ld\t%ld\t%ld", &pg, &a, &st, &ts, &tl) != 5 || a < 0) continue;
    if (a + 8 <= n && s[a] == ' ' && s[a + 1] == ' ' && s[a + 2] == 'L' && s[a + 3] == '/')
      for (int k = 3; k < 8; ++k) { o[a + k] = 1; cnt[1]++; }
  }
  fclose(g);
  const long kStart = 13023920;
  long i = kStart;
  while (i < n) {
    long le = i; while (le < n && s[le] != '\n') ++le;
    // quote runs
    long runs_s[256], runs_l[256]; int nr = 0;
    for (long j = i; j < le && nr < 256;) {
      if (s[j] == '\'') { long k = j; while (k < le && s[k] == '\'') ++k;
        if (k - j >= 2 && k - j <= 5) { runs_s[nr] = j; runs_l[nr] = k - j; ++nr; }
        j = k; } else ++j;
    }
    for (int r = 0; r + 1 < nr; r += 2)
      if (runs_l[r] == runs_l[r + 1]) for (long k = 1; k < runs_l[r + 1]; ++k) { if (!o[runs_s[r + 1] + k]) { o[runs_s[r + 1] + k] = 2; cnt[2]++; } }
    // heading
    long k0 = 0; while (i + k0 < le && s[i + k0] == 'M') ++k0;
    if (k0 >= 2 && k0 <= 6 && le - i > 2 * k0) {
      long e = le; while (e > i && s[e - 1] == ' ') --e;   // trailing blanks
      long k1 = 0; while (e - k1 - 1 > i + k0 && s[e - k1 - 1] == 'M') ++k1;
      if (k1 == k0) {
        for (long k = e - k1 + 1; k < e; ++k) { o[k] = 3; cnt[3]++; }
        if (le < n && e == le) { o[le] = 3; cnt[3]++; }
      }
    }
    i = le + 1;
  }
  FILE* w = fopen(argv[3], "wb"); fwrite(o, 1, n, w); fclose(w);
  printf("separator %ld quote-closer %ld heading-closer %ld\n", cnt[1], cnt[2], cnt[3]);
  return 0;
}
