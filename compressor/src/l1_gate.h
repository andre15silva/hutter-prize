#ifndef L1_GATE_H_
#define L1_GATE_H_
// Slot 21 L1 knob (project addition, off by default; needs -DL1_FXCM_LITE=1 -DL1_FXCM_GATE=1):
// per-document gate of the fxcm text model.  The file named by env L1_GATE_PATH holds sorted, disjoint
// stream ranges "start end" (decimal, one per line, end exclusive).  Before each stream byte the runner sets
// fxcmv1::g_l1_lite = (pos inside a range): parse-only there (no context maps, mixers, APMs, no training),
// full model elsewhere.  The switch happens only at byte boundaries.  In a shipped form the ranges are
// per-document flags sent as side information; the decoder mirrors the same call (not wired here: L1 runs
// compress only).
#include <stdio.h>
#include <stdlib.h>
#include <vector>
namespace l1gate {
inline std::vector<unsigned long long> lo, hi;
inline size_t k = 0;
inline bool loaded = false;
inline unsigned long long n_gated = 0;
inline void Load() {
  loaded = true;
  const char* p = getenv("L1_GATE_PATH");
  if (!p || !*p) { fprintf(stderr, "l1_gate: no L1_GATE_PATH, gate never on\n"); return; }
  FILE* f = fopen(p, "r");
  if (!f) { fprintf(stderr, "l1_gate: cannot open %s\n", p); exit(4); }
  unsigned long long a, b;
  while (fscanf(f, "%llu %llu", &a, &b) == 2) { lo.push_back(a); hi.push_back(b); }
  fclose(f);
  fprintf(stderr, "l1_gate: %zu ranges from %s\n", lo.size(), p);
}
inline bool At(unsigned long long pos) {
  if (!loaded) Load();
  while (k < lo.size() && pos >= hi[k]) ++k;
  const bool g = k < lo.size() && pos >= lo[k];
  n_gated += g;
  return g;
}
}  // namespace l1gate
#endif
