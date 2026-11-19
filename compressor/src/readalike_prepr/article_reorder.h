// Based on STARLIT (Artemiy Margaritov, github.com/amargaritov/starlit,
// GPL-3.0), src/readalike_prepr/; inherited through fx2-cmix and cmix-lex.
#ifndef ARTICLE_REORDER_H
#define ARTICLE_REORDER_H
#include "../meld.h"

#include <string.h>
#include <string>
#include <vector>
#include <cstdio>
#include <cstdint>
#include <unordered_map>
#include <fstream>
#include <sys/stat.h>
#include <algorithm>

#include <stdlib.h>
#include "order_codec.h"

#define NUM_OF_ARTICLES 243425
#ifndef L1_SHUF
#define L1_SHUF 0
#endif
#include <algorithm>

struct Accumulator {
  int id;
  int start;
  int end;
};

enum ParserState {
  expect_page = 0,
  expect_id,
  expect_pageend
};

int line_count = 0;
static char s[8192*8];

const char *patterns1[] = { "<page>", "<id>", "</page>" };
const int transitions1[3] = { expect_id, expect_pageend, expect_page };
// pages of the loaded file: id and line range
static Accumulator* vec = nullptr;
static size_t vec_n = 0, vec_cap = 0;
static char* line_buf = nullptr;      // text of all lines, back to back
static uint64_t* line_off = nullptr;  // line i = line_buf[line_off[i] .. line_off[i+1])
static size_t line_n = 0, line_cap = 0;
// in phda9
int wfgets(char *str, int count, FILE  *fp);
void wfputs(const char *str,FILE *fp);

// Write lines a..b (inclusive) of the store.
static void writeLines(int a, int b, FILE* out) {
  fwrite(line_buf + line_off[a], 1, (size_t)(line_off[b + 1] - line_off[a]), out);
}

static void freeLines() {
  free(line_buf); line_buf = nullptr;
  free(line_off); line_off = nullptr;
  line_n = line_cap = 0;
  free(vec); vec = nullptr;
  vec_n = vec_cap = 0;
}

void loadFile(const char *fname) {

    line_count = 0;
    int  state = expect_page;
    Accumulator acc;
    {
      FILE* sf = fopen(fname, "rb");   // size without stat (one import less)
      size_t n = 0; if (sf) { fseek(sf, 0, SEEK_END); n = (size_t)ftell(sf); fclose(sf); }
      freeLines();
      line_buf = (char*)malloc(n + 1);  // the text never outgrows the file
      line_cap = n / 40 + 2;            // enwik9 averages ~75 B per line
      line_off = (uint64_t*)malloc(line_cap * sizeof(uint64_t));
      if (!line_buf || !line_off) exit(1);
      line_off[0] = 0;
    }
    FILE* file = fopen(fname, "rb");
    while (wfgets(s, 8192*8, file) )  {
    char *p = strstr(s, patterns1[state]);
    if (p) {
      if (state==expect_page){
           acc.start = line_count;
      }else if(state==expect_id){
           char *p = strstr(s, patterns1[1]); //id
           if (p){
               p=p+4;
               acc.id = atoi(p);
           }
      }else if(state==expect_pageend){
           acc.end = line_count;
      }
      state = transitions1[state];
      if (state == expect_page){
        if (vec_n == vec_cap) {
          vec_cap = vec_cap * 2 + 262144;
          vec = (Accumulator*)realloc(vec, vec_cap * sizeof(Accumulator));
          if (!vec) exit(1);
        }
        vec[vec_n++] = acc;
       }
    }
    line_count++;
    {
      const size_t len = strlen(s), o = line_off[line_n];
      memcpy(line_buf + o, s, len);
      if (++line_n == line_cap) {
        line_cap *= 2;
        line_off = (uint64_t*)realloc(line_off, line_cap * sizeof(uint64_t));
        if (!line_off) exit(1);
      }
      line_off[line_n] = o + len;
    }
  }
  fclose(file);

}
// The store holds .main up to its first NUL, and .main has none: the lines
// read below are those of the file.
void reorder() {
    loadFile(".main");
    const char* const txt = line_buf;
    const char* const txt_end = line_buf + line_off[line_n];

    // Article numbers need to be remapped (see article_remap.cpp): at every
    // page line the number of non-redirect pages before the previous page is
    // mapped to the index of that page (the last write wins, an unwritten
    // number maps to 0).  remap[u + 1] is the page of unit u.
    int* remap = (int*)calloc(NUM_OF_ARTICLES + 2, sizeof(int));
    {
      int count1 = -1, count2 = -1;
      bool redirect = false;
      for (const char* p = txt; p < txt_end; ) {
        const char* e = (const char*)memchr(p, '\n', (size_t)(txt_end - p));
        const size_t n = e ? (size_t)(e - p) : (size_t)(txt_end - p);
        if (ord::IsRedirLine(p, n)) redirect = true;
        if (n == 8 && memcmp(p, "  <page>", 8) == 0) {
          if (count2 + 1 <= NUM_OF_ARTICLES + 1) remap[count2 + 1] = count1;
          if (!redirect) ++count2;
          ++count1;
          redirect = false;
        }
        p += n + 1;
      }
    }

    int* units = (int*)malloc(NUM_OF_ARTICLES * sizeof(int));
    const int nu = ord::DecodeOrderV3(".new_article_order", txt, (size_t)(txt_end - txt),
                                     units, NUM_OF_ARTICLES);
    if (nu < 0) {
      msg_stop(115);
      exit(1);
    }
    int* positions = (int*)malloc((size_t)(nu + NUM_OF_ARTICLES) * sizeof(int));
    unsigned char* used = (unsigned char*)calloc(NUM_OF_ARTICLES, 1);
    int np = 0;
    for (int i = 0; i < nu; i++) {
      int res = remap[units[i] + 1];    // Article numbers get remapped.
      positions[np++] = res;
      used[res] = 1;
    }
    free(units); free(remap);

    const int n_front = np;
    if (np < NUM_OF_ARTICLES) {
        for (int i = 0; i < NUM_OF_ARTICLES; i++) {
            if (used[i] == 0) {
                positions[np++] = i;
            }
       }
    }
    free(used);

  FILE* out = fopen(".main_reordered", "wb");
  const int n_rest = np - n_front;
#if L1_SHUF
  // Slot 09 experiment (project addition): shuffle the order inside blocks of L1_SHUF_B pages, over
  // L1_SHUF_N pages from the first non-redirect page of the order on (seed L1_SHUF_SEED). Off unless
  // built with -DL1_SHUF=1 and L1_SHUF_B > 1. Compressor-side only; the coded stream is not decodable
  // in this form (the order residual is not adjusted), it is for L1 cost comparisons.
  {
    std::vector<int> fin((size_t)np);
    for (int i = 0; i < np; i++) fin[(size_t)i] = positions[i < n_rest ? n_front + i : i - n_rest];
    const char* eb = getenv("L1_SHUF_B"); const char* en = getenv("L1_SHUF_N"); const char* es = getenv("L1_SHUF_SEED");
    const long B = eb ? atol(eb) : 0, N = en ? atol(en) : 16384;
    unsigned long long st = es ? strtoull(es, nullptr, 10) : 9ULL;
    if (B > 1) {
      // the pages outside the coded order (the redirects) are written first, then the ordered units
      int k0 = n_rest;
      if (getenv("L1_SHUF_K0")) k0 = n_rest + atoi(getenv("L1_SHUF_K0"));
      const long k1 = std::min<long>((long)np, k0 + N);
      fprintf(stderr, "\nL1_SHUF: B=%ld pages %d..%ld of %d, seed %llu\n", B, k0, k1, np, st);
      for (long b0 = k0; b0 < k1; b0 += B) {
        const long b1 = std::min<long>(k1, b0 + B);
        for (long i = b1 - 1; i > b0; i--) {
          st ^= st << 13; st ^= st >> 7; st ^= st << 17;
          const long j = b0 + (long)(st % (unsigned long long)(i - b0 + 1));
          std::swap(fin[(size_t)i], fin[(size_t)j]);
        }
      }
    }
    // L1_ORDER_IN: page ids (one per line) that replace the order from the first ordered unit on; they must be a
    // permutation of the ids standing there. L1_ORDER_OUT: write "index id" of the final order.
    if (const char* fi = getenv("L1_ORDER_IN")) {
      FILE* f = fopen(fi, "r");
      if (!f) { fprintf(stderr, "\nL1_ORDER_IN: cannot open %s\n", fi); exit(1); }
      std::unordered_map<int, int> where;   // page id -> index into vec
      for (int i = n_rest; i < np; i++) where[vec[fin[(size_t)i]].id] = fin[(size_t)i];
      std::vector<int> repl; int id;
      while (fscanf(f, "%d", &id) == 1) {
        auto it = where.find(id);
        if (it == where.end()) { fprintf(stderr, "\nL1_ORDER_IN: id %d not in the ordered part\n", id); exit(1); }
        repl.push_back(it->second);
      }
      fclose(f);
      std::vector<int> a(fin.begin() + n_rest, fin.begin() + n_rest + (long)repl.size()), b(repl);
      std::sort(a.begin(), a.end()); std::sort(b.begin(), b.end());
      if (a != b) { fprintf(stderr, "\nL1_ORDER_IN: not a permutation of the first %zu ordered units\n", repl.size()); exit(1); }
      for (size_t i = 0; i < repl.size(); i++) fin[(size_t)n_rest + i] = repl[i];
      fprintf(stderr, "\nL1_ORDER_IN: %zu units replaced from index %d\n", repl.size(), n_rest);
    }
    if (const char* fo = getenv("L1_ORDER_OUT")) {
      FILE* f = fopen(fo, "w");
      for (int i = 0; i < np; i++) fprintf(f, "%d %d\n", i, vec[fin[(size_t)i]].id);
      fclose(f);
      fprintf(stderr, "\nL1_ORDER_OUT: %d pages, ordered part from %d\n", np, n_rest);
    }
    for (int i = 0; i < np; i++) writeLines(vec[fin[(size_t)i]].start, vec[fin[(size_t)i]].end, out);
  }
#else
  for(int i = 0; i < np; i++) {
    int pos = positions[i < n_rest ? n_front + i : i - n_rest];
    writeLines(vec[pos].start, vec[pos].end, out);
  }
#endif
  fclose(out);
  free(positions);
  freeLines();
}

// pages by id ascending (the ids of enwik9 are distinct)
static int AccLess(const void* a, const void* b) {
  const int x = ((const Accumulator*)a)->id, y = ((const Accumulator*)b)->id;
  return (x > y) - (x < y);
}

void sort() {
  loadFile(".main_decomp_restored");

  qsort(vec, vec_n, sizeof(Accumulator), AccLess);

  FILE* out = fopen(".main_decomp_restored_sorted", "wb");
  for(size_t i =0; i < vec_n; i++) {
    writeLines(vec[i].start, vec[i].end, out);
  }

  fclose(out);
  freeLines();
}
#endif // ARTICLE_REORDER_H
