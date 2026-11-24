// Slot 45: lexical content classifier for the cmix-neif 2.0 coder stream (501,062,281 B).
// classify STREAM SEITEN_TSV OUT_CLS   -> one byte per stream byte: (primary class << 4) | token type
// The stream is the WRT form after preprocessor.cpp's final remap: 'P','Q','R','S' = '{','|','}','~';
// 'J'..'O' = ':',';','<','=','>','?'; '`'<->'X'. Bytes >= 0x80 are dictionary codes (lead 0x80-0xCF: 1 byte,
// >= 0xD0: 2 bytes, 3 if the second is >= 0xD0); 0x0C escapes the next (raw UTF-8) byte; '&' 0x05 marks a numeric
// entity; '@' / 0x07 / 0x06 are case marks. Page form (seiten.tsv): separator "  </page>" (8 B), title line, body,
// comment lines starting 0x03 / 0x02, a 2-byte minor mark in front of the next separator.
// Primary classes (first rule that applies; pre-registered 2026-11-24T14:45Z):
enum { C_META = 0, C_TSTART, C_REDIR, C_HEAD, C_UNI, C_ILANG, C_TABLE, C_TMPL, C_LINK, C_NUM, C_RARE, C_MARK, C_PROSE };
// token types (low nibble)
enum { T_CODE = 0, T_LETTER, T_DIGIT, T_UNI, T_SPACE, T_CASE, T_MARKUP, T_PUNCT, T_CTRL };
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>

static unsigned char* s;
static unsigned char* out;
static long n;

static int is_digit(int c) { return c >= '0' && c <= '9'; }
static int is_letter(int c) { return c >= 'a' && c <= 'z'; }

static int token_type(long i, const unsigned char* esc) {
  int c = s[i];
  if (esc[i]) return T_UNI;
  if (c >= 0x80) return T_CODE;
  if (is_letter(c)) return T_LETTER;
  if (is_digit(c)) return T_DIGIT;
  if (c == ' ' || c == '\n' || c == '\t') return T_SPACE;
  if (c == '@' || c == 7 || c == 6) return T_CASE;
  if (c == '\'' || c == '[' || c == ']' || c == 'P' || c == 'Q' || c == 'R' || c == 'M' || c == '*' || c == '#' ||
      c == 'L' || c == 'N' || c == '&' || c == '!' || c == '_' || c == 'S' || c == '^') return T_MARKUP;
  if (c < 32) return T_CTRL;
  return T_PUNCT;
}

int main(int argc, char** argv) {
  if (argc < 4) { fprintf(stderr, "usage: classify STREAM SEITEN OUT\n"); return 2; }
  FILE* f = fopen(argv[1], "rb"); fseek(f, 0, SEEK_END); n = ftell(f); fseek(f, 0, SEEK_SET);
  s = malloc(n + 16); memset(s + n, 0, 16);
  if (fread(s, 1, n, f) != (size_t)n) return 3; fclose(f);
  out = malloc(n);
  unsigned char* esc = calloc(n + 1, 1);   // byte belongs to a Unicode escape
  for (long i = 0; i + 1 < n; ++i) {
    if (s[i] == 0x0C) { esc[i] = esc[i + 1] = 1; ++i; }
    else if (s[i] == '&' && s[i + 1] == 0x05) { esc[i] = esc[i + 1] = 1; ++i; }
  }
  // pages
  long cap = 300000, np = 0; long* anc = malloc(cap * sizeof(long)); long* tst = malloc(cap * sizeof(long));
  FILE* g = fopen(argv[2], "r"); char line[512]; fgets(line, sizeof line, g);
  while (fgets(line, sizeof line, g)) {
    long pg, a, st, ts, tl;
    if (sscanf(line, "%ld\t%ld\t%ld\t%ld\t%ld", &pg, &a, &st, &ts, &tl) != 5) continue;
    anc[np] = a < 0 ? st : a; tst[np] = ts; ++np;
  }
  fclose(g);
  const long kMeta = 13023920;
  const long kRedirPages = 71148;
  for (long i = 0; i < n; ++i) out[i] = (C_PROSE << 4) | token_type(i, esc);
  for (long i = 0; i < kMeta && i < n; ++i) out[i] = (C_META << 4) | (out[i] & 15);
  for (long i = kMeta; i < anc[0]; ++i) out[i] = (C_TSTART << 4) | (out[i] & 15);
  long stats[16] = {0};
  for (long p = 0; p < np; ++p) {
    const long a = anc[p], e = (p + 1 < np) ? anc[p + 1] : n;
    if (p < kRedirPages) { for (long i = a; i < e; ++i) out[i] = (C_REDIR << 4) | (out[i] & 15); continue; }
    // head: separator + title line
    long tend = tst[p]; while (tend < e && s[tend] != '\n') ++tend; if (tend < e) ++tend;
    for (long i = a; i < tend; ++i) out[i] = (C_HEAD << 4) | (out[i] & 15);
    // tail: minor mark right in front of the next separator, then trailing 0x03 / 0x02 lines
    long be = e;
    if (be - 2 >= tend && s[be - 2] == 0xDF && s[be - 1] == 0x96) be -= 2;
    for (;;) {   // be is at a line start (or at the mark); look at the previous line
      if (be <= tend) break;
      long ls = be - 1; if (s[ls] != '\n') break;   // previous line must end with '\n'
      long q = ls - 1; while (q >= tend && s[q] != '\n') --q; long st = q + 1;
      if (st < ls && (s[st] == 3 || s[st] == 2)) be = st; else break;
    }
    for (long i = be; i < e; ++i) out[i] = (C_HEAD << 4) | (out[i] & 15);
    // body [tend, be)
    int tdepth = 0, ldepth = 0, in_table = 0, lit_skip = 0;
    long i = tend;
    while (i < be) {
      long le = i; while (le < be && s[le] != '\n') ++le;   // line [i, le], le = '\n' or be
      long lend = le < be ? le + 1 : le;
      int ltype = 0;   // 1 table, 2 interlanguage, 3 heading
      {
        // tables: "{|" = "PPQ" opens (nesting counted), "|}" = "QRR" closes; every line in between is a table line
        if (s[i] == 'P' && s[i + 1] == 'P' && s[i + 2] == 'Q') { ++in_table; ltype = 1; }
        else if (in_table && s[i] == 'Q' && s[i + 1] == 'R' && s[i + 2] == 'R') { --in_table; ltype = 1; }
        else if (in_table) ltype = 1;
      }
      if (tdepth == 0) {
        if (s[i] == '[' && ltype == 0) {   // [xx:...] with a language code of letters / '-' or one 1-byte code
          long k = i + 1; int ok = 0;
          if (s[k] >= 0x80 && s[k] < 0xD0 && s[k + 1] == 'J') ok = 1;
          else { long m = k; while (m < lend && m - k <= 12 && (is_letter(s[m]) || s[m] == '-')) ++m;
                 if (m - k >= 2 && s[m] == 'J') ok = 1; }
          if (ok) ltype = 2;
        }
        if (ltype == 0 && s[i] == 'M' && s[i + 1] == 'M') ltype = 3;
      }
      for (long j = i; j < lend; ++j) {
        const int c = s[j];
        int cls;
        // context update before classifying this byte (opening brackets belong to their construct)
        int literal = 0;
        if (!esc[j]) {
          if (c == 'P') {
            if (s[j + 1] == 'P' && s[j + 2] == 'Q') { lit_skip = 2; }   // "{|" of a table: literal
            if (lit_skip == 0) ++tdepth;
          } else if (c == 'R' && j >= 2 && s[j - 1] == 'Q' && j - 1 == i) { lit_skip = 2; }   // "|}" closes a table
          else if (c == '[') ++ldepth;
        }
        if (lit_skip > 0) { literal = 1; --lit_skip; }
        if (esc[j]) cls = C_UNI;
        else if (ltype == 2) cls = C_ILANG;
        else if (ltype == 1) cls = C_TABLE;
        else if (tdepth > 0) cls = C_TMPL;
        else if (ldepth > 0) cls = C_LINK;
        else if (is_digit(c) || ((c == '.' || c == ',' || c == 'J' || c == '-' || c == '/') && j > i &&
                                  is_digit(s[j - 1]) && is_digit(s[j + 1]))) cls = C_NUM;
        else if (is_letter(c)) cls = C_RARE;
        else if (ltype == 3 || c == '\'' || c == 'L' || c == 'N' || c == '&' || c == 'Q' || c == 'R' || c == 'P' ||
                 c == ']' || ((c == '*' || c == '#' || c == 'J' || c == 'K') && j == i) || c == '_' || c == '^')
          cls = C_MARK;
        else cls = C_PROSE;
        out[j] = (cls << 4) | (out[j] & 15);
        if (!esc[j] && !literal) {
          if (c == 'R' && tdepth > 0) --tdepth;
          else if (c == ']' && ldepth > 0) --ldepth;
        }
      }
      if (ldepth > 0 && tdepth == 0) ldepth = 0;   // links do not span lines outside templates
      i = lend;
    }
    stats[tdepth > 0 ? 1 : 0]++; stats[2 + (in_table > 0)]++;
  }
  fprintf(stderr, "pages %ld, pages ending inside a template %ld, inside a table %ld\n", np, stats[1], stats[3]);
  FILE* o = fopen(argv[3], "wb"); fwrite(out, 1, n, o); fclose(o);
  long cnt[16] = {0}; for (long i = 0; i < n; ++i) cnt[out[i] >> 4]++;
  const char* nm[] = {"meta", "textstart", "redirect", "pagehead", "unicode", "interlang", "table", "template", "link",
                      "number", "rareword", "markup", "prose"};
  for (int k = 0; k < 13; ++k) printf("%s\t%ld\t%.4f\n", nm[k], cnt[k], cnt[k] / (double)n);
  return 0;
}
