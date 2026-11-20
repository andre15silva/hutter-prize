// bintree.c (slot 12, family 7): does the binary decomposition of the 208-symbol coder alphabet matter?
//
// The coder codes each stream symbol as a path in a binary tree.  Today that tree is the byte tree over the leader's
// 208 byte values (ImAlphabet bitmap; token id = rank of the byte value), with alphabet-forced bits skipped.  A
// 208-way predictor (transformer, PPMd) gives exactly the same total code length under any tree (chain rule), so a
// different tree can only matter through (a) the bit-level context models and the mixing, and (b) the number of
// binary decisions coded, which sets the per-bit CPU time of the whole CM/mixer cascade.
//
// Exact, CPU-only proxy on a slice of the real coder stream (C40 package): the PPMd 208-way distribution of every row
// (ppmd-probs.float16, the leader's own PPMd), three adaptive bit models keyed by tree node (order 0, order 1, order 2
// on previous symbols, hashed), a logistic mixer whose weight set is selected by tree node, and an APM-free final p.
// Run once per tree; report bits per symbol for PPMd alone (must be tree-invariant), for the mix, and decisions/symbol.
//
// Trees: byte  = the leader's tree (bit 7..0 of the byte value, forced nodes skipped)
//        huff  = Huffman tree on symbol counts of the slice (static; ~200 B of side info, ignored)
//        rand  = the byte tree after a random permutation of the 208 symbols onto the same 208 byte values (control)
//        freq  = byte tree with symbols assigned to byte values in descending frequency order (balanced, no gaps)
// Usage: bintree <ppmd-bytes.uint8> <ppmd-probs.float16> <start> <count> <tree> [seed]
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define NS 208
static const unsigned char bm[32] = {0xfe, 0x1e, 0x00, 0x00, 0xff, 0xff, 0xff, 0x03, 0x01, 0xfc, 0x0f,
                                     0xf9, 0xfe, 0xff, 0xff, 0x07, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff,
                                     0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff};
static int inset(int b) { return (bm[b >> 3] >> (b & 7)) & 1; }

// generic binary tree: node 0 = root; internal nodes have child[2]; leaves = -(sym+1)
#define MAXN 1024
static int child[MAXN][2], nnodes;
static int path_node[NS][32], path_bit[NS][32], path_len[NS];
static double cnt[NS];

static int new_node(void) { child[nnodes][0] = child[nnodes][1] = 0; return nnodes++; }

// build from a code assignment sym -> 8-bit value (byte tree), skipping nodes with one-sided support
static int build_bytes(const int *val, int lo, int hi, int depth, const int *syms, int ns) {
  // syms: symbols whose value lies in [lo,hi); returns node id or leaf code
  if (ns == 1) return -(syms[0] + 1);
  int mid = (lo + hi) / 2, a[NS], b[NS], na = 0, nb = 0;
  for (int i = 0; i < ns; i++) { if (val[syms[i]] < mid) a[na++] = syms[i]; else b[nb++] = syms[i]; }
  if (na == 0) return build_bytes(val, mid, hi, depth + 1, b, nb);   // forced bit: no decision
  if (nb == 0) return build_bytes(val, lo, mid, depth + 1, a, na);
  int n = new_node();
  int l = build_bytes(val, lo, mid, depth + 1, a, na), r = build_bytes(val, mid, hi, depth + 1, b, nb);
  child[n][0] = l; child[n][1] = r;
  return n;
}

static int build_huff(void) {
  int item[2 * NS]; double w[2 * NS]; int m = NS;
  for (int i = 0; i < NS; i++) { item[i] = -(i + 1); w[i] = cnt[i] + 0.5; }
  while (m > 1) {
    int i1 = -1, i2 = -1;
    for (int i = 0; i < m; i++) if (i1 < 0 || w[i] < w[i1]) i1 = i;
    for (int i = 0; i < m; i++) if (i != i1 && (i2 < 0 || w[i] < w[i2])) i2 = i;
    int n = new_node(); child[n][0] = item[i1]; child[n][1] = item[i2];
    double ww = w[i1] + w[i2];
    int hi = i1 > i2 ? i1 : i2, lo = i1 < i2 ? i1 : i2;
    item[hi] = item[m - 1]; w[hi] = w[m - 1]; m--;
    item[lo] = n; w[lo] = ww;
  }
  return item[0];
}

// Ward agglomerative clustering on distributional features (previous- and next-symbol profiles); prior Huffman-like
// size balance through the weight 'alpha': merge cost = ward + alpha * (n_a + n_b) / N  (alpha 0 = pure semantic tree)
static double feat[NS][2 * NS];
static int build_clus(double alpha, const uint8_t *tok, long count) {
  static double prof[2 * NS][2 * NS]; static double n[2 * NS]; int item[2 * NS], m = NS;
  for (int i = 0; i < NS; i++) for (int j = 0; j < 2 * NS; j++) feat[i][j] = 0;
  for (long t = 1; t + 1 < count; t++) { feat[tok[t]][tok[t - 1]] += 1; feat[tok[t]][NS + tok[t + 1]] += 1; }
  double N = 0;
  for (int i = 0; i < NS; i++) {
    n[i] = cnt[i] + 0.5; N += n[i]; item[i] = -(i + 1);
    double z = 0; for (int j = 0; j < 2 * NS; j++) z += feat[i][j];
    for (int j = 0; j < 2 * NS; j++) prof[i][j] = z > 0 ? sqrt(feat[i][j] / z) : 0;   // Hellinger embedding
  }
  int slot[2 * NS]; for (int i = 0; i < NS; i++) slot[i] = i;
  while (m > 1) {
    double best = 1e300; int bi = 0, bj = 1;
    for (int i = 0; i < m; i++) for (int j = i + 1; j < m; j++) {
      int a = slot[i], b = slot[j]; double d = 0;
      for (int k = 0; k < 2 * NS; k++) { double e = prof[a][k] - prof[b][k]; d += e * e; }
      double c = n[a] * n[b] / (n[a] + n[b]) / N * d + alpha * (n[a] + n[b]) / N;
      if (c < best) { best = c; bi = i; bj = j; }
    }
    int a = slot[bi], b = slot[bj], nn = new_node();
    child[nn][0] = item[bi]; child[nn][1] = item[bj];
    for (int k = 0; k < 2 * NS; k++) prof[a][k] = (n[a] * prof[a][k] + n[b] * prof[b][k]) / (n[a] + n[b]);
    n[a] += n[b]; item[bi] = nn;
    slot[bj] = slot[m - 1]; item[bj] = item[m - 1]; m--;
  }
  return item[0];
}

static void walk(int node, int *pn, int *pb, int d) {
  for (int s = 0; s < 2; s++) {
    pn[d] = node; pb[d] = s;
    int c = child[node][s];
    if (c < 0) { int sym = -c - 1; path_len[sym] = d + 1; memcpy(path_node[sym], pn, 4 * (d + 1)); memcpy(path_bit[sym], pb, 4 * (d + 1)); }
    else walk(c, pn, pb, d + 1);
  }
}

// leaf sets per node for PPMd marginalisation
static uint8_t under[MAXN][2][NS];
static void mark(int node) {
  for (int s = 0; s < 2; s++) {
    int c = child[node][s];
    if (c < 0) under[node][s][-c - 1] = 1;
    else { mark(c); for (int i = 0; i < NS; i++) under[node][s][i] = under[c][0][i] | under[c][1][i]; }
  }
}

static inline double sq(double x) { return 1 / (1 + exp(-x)); }
static inline double st(double p) { return log(p / (1 - p)); }
static inline double clampp(double p) { return p < 1e-6 ? 1e-6 : (p > 1 - 1e-6 ? 1 - 1e-6 : p); }

#define H2 (1 << 22)
static uint16_t o0[MAXN], o1[NS + 1][MAXN];
static uint16_t *o2;
#define NIN 5
static float wts[MAXN][NIN];

int main(int argc, char **argv) {
  if (argc < 6) { fprintf(stderr, "usage\n"); return 2; }
  long start = atol(argv[3]), count = atol(argv[4]);
  const char *tree = argv[5]; unsigned seed = argc > 6 ? atoi(argv[6]) : 1;
  FILE *fb = fopen(argv[1], "rb"), *fp = fopen(argv[2], "rb");
  uint8_t *tok = malloc(count);
  fseek(fb, start, SEEK_SET);
  if (fread(tok, 1, count, fb) != (size_t)count) { fprintf(stderr, "short bytes\n"); return 1; }
  fseeko(fp, (off_t)(start - 1) * NS * 2, SEEK_SET);   // probs row j predicts ppmd-bytes[j+1] (checked: 2.54 vs 13 bits)
  for (long i = 0; i < count; i++) cnt[tok[i]]++;
  int val[NS], k = 0;
  for (int b = 0; b < 256; b++) if (inset(b)) val[k++] = b;
  int syms[NS]; for (int i = 0; i < NS; i++) syms[i] = i;
  int root;
  if (!strcmp(tree, "huff")) root = build_huff();
  else if (!strncmp(tree, "clus", 4)) root = build_clus(atof(tree + 4), tok, count);
  else {
    if (!strcmp(tree, "rand")) {
      int perm[NS]; for (int i = 0; i < NS; i++) perm[i] = val[i];
      srand(seed); for (int i = NS - 1; i > 0; i--) { int j = rand() % (i + 1), t = perm[i]; perm[i] = perm[j]; perm[j] = t; }
      memcpy(val, perm, sizeof val);
    } else if (!strcmp(tree, "freq")) {
      int ord[NS]; for (int i = 0; i < NS; i++) ord[i] = i;
      for (int i = 0; i < NS; i++) for (int j = i + 1; j < NS; j++) if (cnt[ord[j]] > cnt[ord[i]]) { int t = ord[i]; ord[i] = ord[j]; ord[j] = t; }
      for (int r = 0; r < NS; r++) val[ord[r]] = r;   // values 0..207: dense
    }
    root = build_bytes(val, 0, 256, 0, syms, NS);
  }
  int pn[32], pb[32]; walk(root, pn, pb, 0); mark(root);
  double dec = 0; for (int i = 0; i < NS; i++) dec += cnt[i] * path_len[i];
  o2 = malloc(sizeof(uint16_t) * H2);
  for (int i = 0; i < MAXN; i++) { o0[i] = 32768; for (int j = 0; j <= NS; j++) o1[j][i] = 32768; for (int j = 0; j < NIN; j++) wts[i][j] = j == 0 ? 1.0f : 0.15f; }
  for (int i = 0; i < H2; i++) o2[i] = 32768;
  _Float16 pr16[NS]; double pr[NS];
  double c_ppmd = 0, c_mix = 0, lr = 0.002;
  int p1 = NS, p2 = NS;
  for (long t = 0; t < count; t++) {
    if (fread(pr16, 2, NS, fp) != NS) { fprintf(stderr, "short probs at %ld\n", t); return 1; }
    double z = 0; for (int i = 0; i < NS; i++) { pr[i] = (double)pr16[i] + 1e-7; z += pr[i]; }
    for (int i = 0; i < NS; i++) pr[i] /= z;
    int s = tok[t];
    double live[NS]; memcpy(live, pr, sizeof live);
    for (int d = 0; d < path_len[s]; d++) {
      int n = path_node[s][d], y = path_bit[s][d];
      double a0 = 0, a1 = 0;
      for (int i = 0; i < NS; i++) { if (under[n][0][i]) a0 += live[i]; else if (under[n][1][i]) a1 += live[i]; }
      double pp = clampp(a1 / (a0 + a1));
      uint32_t h = ((uint32_t)p1 * 2654435761u ^ (uint32_t)p2 * 40503u ^ (uint32_t)n * 2246822519u) & (H2 - 1);
      double in[NIN] = {st(pp), st(clampp(o0[n] / 65536.0)), st(clampp(o1[p1][n] / 65536.0)), st(clampp(o2[h] / 65536.0)), 0.3};
      double dot = 0; for (int j = 0; j < NIN; j++) dot += wts[n][j] * in[j];
      double pm = clampp(sq(dot));
      c_ppmd -= log2(y ? pp : 1 - pp);
      c_mix -= log2(y ? pm : 1 - pm);
      double err = y - pm;
      for (int j = 0; j < NIN; j++) wts[n][j] += lr * err * in[j];
      int tgt = y ? 65535 : 0;
      o0[n] += (tgt - o0[n]) >> 5; o1[p1][n] += (tgt - o1[p1][n]) >> 4; o2[h] += (tgt - o2[h]) >> 3;
      for (int i = 0; i < NS; i++) if (!under[n][y][i]) live[i] = 0;
    }
    p2 = p1; p1 = s;
  }
  printf("tree %s seed %u start %ld count %ld nodes %d decisions/sym %.4f ppmd_bits/sym %.6f mix_bits/sym %.6f\n",
         tree, seed, start, count, nnodes, dec / count, c_ppmd / count, c_mix / count);
  return 0;
}
