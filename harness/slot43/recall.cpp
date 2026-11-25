// recall@K of neighbour lists (NbRec files) against a reference file, matched by stream position
#include <stdio.h>
#include <stdint.h>
#include <string.h>
#include <vector>
#include <unordered_map>
#include <algorithm>
#pragma pack(push, 1)
struct NbRec { uint32_t spos; uint8_t nk, pad[3]; uint32_t e[32]; float s[32]; };
#pragma pack(pop)
static std::vector<NbRec> Load(const char* p) {
  FILE* f = fopen(p, "rb"); if (!f) { perror(p); exit(2); }
  fseek(f, 0, SEEK_END); long n = ftell(f) / sizeof(NbRec); fseek(f, 0, SEEK_SET);
  std::vector<NbRec> v(n); if (fread(v.data(), sizeof(NbRec), n, f) != (size_t)n) exit(2); fclose(f); return v;
}
int main(int argc, char** argv) {
  auto ref = Load(argv[1]);
  std::unordered_map<uint32_t, size_t> ix; for (size_t i = 0; i < ref.size(); ++i) ix[ref[i].spos] = i;
  for (int a = 2; a < argc; ++a) {
    auto v = Load(argv[a]);
    double hit = 0, tot = 0, top1 = 0, n = 0, dsim = 0;
    for (auto& r : v) {
      auto it = ix.find(r.spos); if (it == ix.end()) continue;
      const NbRec& q = ref[it->second];
      ++n; if (q.nk == 0) continue;
      int h = 0; for (int i = 0; i < q.nk; ++i) for (int j = 0; j < r.nk; ++j) if (q.e[i] == r.e[j]) { ++h; break; }
      hit += h; tot += q.nk;
      for (int j = 0; j < r.nk; ++j) if (r.e[j] == q.e[0]) { ++top1; break; }
    }
    printf("%s\tmatched %.0f\trecall@32 %.4f\ttop1-found %.4f\n", argv[a], n, tot ? hit / tot : 0, n ? top1 / n : 0);
  }
}
