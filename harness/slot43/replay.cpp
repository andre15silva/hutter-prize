// Slot 43: offline replay of SEMCACHE (cmix-neif 2.0 semantic cache) on a dump of the p2l2x20 coder
// (compressor/src/l1_semdump.h).  Reproduces the engine's lookups exactly for the release geometry (control) and
// runs search/key/weighting arms; scores each with two proxy mixers built like SEMCACHE's end stage:
//   P-tf : base = the transformer's bit probability (from the dumped path masses)
//   P-fin: base = the coder's own final bit probability (already contains today's SEMCACHE)
// Output: per 0.1 % stream window, the coded cost of the looked-up bytes under each proxy (bits).
//
//   replay dir=<dump dir> out=<prefix> [key=ck|xl|pn|mm|x12|xf] [L= B= M= flip= pre= nlog= dedup= qp= sp=]
//          [search=sim|none|file:<nbfile>] [key2=none|x12|...] [lw=0|1] [skip=<tau>,<share e3>] [verify=1]
//          [metric=<mlp metric f32>] [tmax=<stream pos>] [dumpnb=<file>,<from>,<to>]
#include <omp.h>
#include <algorithm>
#include <chrono>
#include <map>
#include "semrep.h"
using namespace rep;

static std::map<std::string, std::string> A;
static std::string Arg(const char* k, const char* d) { auto it = A.find(k); return it == A.end() ? d : it->second; }
static long ArgI(const char* k, long d) { auto it = A.find(k); return it == A.end() ? d : strtol(it->second.c_str(), 0, 0); }

static constexpr uint64_t kWin = 501070;   // 0.1 % of the baseline stream
static constexpr int kG = 4, kWtMax = 24, kGap = 1024;
static constexpr uint64_t kHist = (uint64_t)1 << 25;
static constexpr double kTinv = 1000.0 / 20.0;
static constexpr int kNbMax = 32 * (1 + kG);

struct Slot { uint32_t e1, s2; uint64_t s01; };

// out[r] = sum_c rows[r][c] * x[c], rows of 128 entries +-1 (as SemDotPm1<128>); nr rounded up to 4
static void DotPm1(const int8_t* rows, int nr, const int8_t* x, int32_t* out) {
  const __m256i one8 = _mm256_set1_epi8(1), one16 = _mm256_set1_epi16(1);
  __m256i xv[4];
  for (int v = 0; v < 4; ++v) xv[v] = _mm256_loadu_si256((const __m256i*)(x + 32 * v));
  for (int r = 0; r < nr; r += 4) {
    __m256i acc[4];
    for (int i = 0; i < 4; ++i) {
      const int8_t* h = rows + (size_t)(r + i) * 128;
      __m256i a = _mm256_maddubs_epi16(one8, _mm256_sign_epi8(xv[0], _mm256_loadu_si256((const __m256i*)h)));
      for (int v = 1; v < 4; ++v)
        a = _mm256_add_epi16(a, _mm256_maddubs_epi16(one8, _mm256_sign_epi8(xv[v], _mm256_loadu_si256((const __m256i*)(h + 32 * v)))));
      acc[i] = _mm256_madd_epi16(a, one16);
    }
    const __m256i t = _mm256_hadd_epi32(_mm256_hadd_epi32(acc[0], acc[1]), _mm256_hadd_epi32(acc[2], acc[3]));
    alignas(16) int32_t o4[4];
    _mm_store_si128((__m128i*)o4, _mm_add_epi32(_mm256_castsi256_si128(t), _mm256_extracti128_si256(t, 1)));
    for (int i = 0; i < 4 && r + i < nr; ++i) out[r + i] = o4[i];
  }
}

// ---------------- neighbour file (exact / IVF precomputed searches) ----------------
#pragma pack(push, 1)
struct NbRec { uint32_t spos; uint8_t nk, pad[3]; uint32_t e[32]; float s[32]; };
#pragma pack(pop)

struct Cache {
  // geometry
  int L = 16, B = 18, M = 15, Flip = 3, Pre = 128, NLog = 24, DedupLog = 9, K = 32, qpE3 = 990, spE3 = 950;
  uint64_t seed = 0x5EC0CAC4E2ULL;
  KeyVar kv = K_CK;
  std::string search = "sim";
  int lw = 0, skip_tau = 0, skip_share = 0;
  double lwlr = 0.02;
  // state
  uint32_t N = 0, Dedup = 0;
  KeyMaker km;
  std::vector<uint8_t> key, val;
  std::vector<Slot> slot;
  std::vector<uint32_t> epos;
  std::vector<int8_t> hyp, skp;
  uint64_t nins = 0;
  bool pend = false;
  alignas(32) int8_t ck[128];
  uint32_t n2 = 0, c2 = 0;
  uint64_t c01 = 0;
  std::vector<uint32_t> chb;
  std::vector<size_t> bixv;
  std::vector<int32_t> dhv;
  std::vector<uint8_t> cand_hm;
  std::vector<uint32_t> cand_e, ord_e, dke, dst, pid;
  uint32_t dstamp = 0;
  uint32_t nh[4096];
  int fn[1 + kG] = {0};
  uint64_t fq[1 + kG];
  uint64_t fvp[1 + kG][32];
  double fsim[1 + kG][32];
  uint8_t fal[1 + kG][32];
  int ghead = 0;
  // neighbours of the byte
  int nk = 0;
  uint32_t kid[32];
  double ks[32];
  int nn = 0, nfr = 0, topb = -1, cls = 0, agr = 0;
  uint8_t nbyte[kNbMax], ngn[kNbMax], nrank[kNbMax];
  double nw[kNbMax], asim[kNbMax], hw[kNbMax], wsum = 0, smax0 = 0;
  uint32_t aage[kNbMax];
  double hrate = 0.4;
  int htopb = -1;
  // file search
  FILE* nbf = nullptr;
  NbRec nbr;
  bool nbr_ok = false;
  uint64_t file_from = 0;
  // learned weighting (lw)
  static constexpr int kPhi = 34;
  double th[kPhi] = {0}, thg[kPhi] = {0};
  uint16_t phi[kNbMax][5];
  // stats
  uint64_t n_lookup = 0, n_skip = 0, t_ns = 0, n_timed = 0, n_store = 0;
  // neighbour dump
  FILE* dumpf = nullptr;
  uint64_t dump_from = 0, dump_to = 0;

  void Init() {
    N = 1u << NLog;
    Dedup = 1u << DedupLog;
    key.assign((size_t)N * 64, 0);
    val.assign(N, 0);
    epos.assign(N, 0);
    slot.assign(((size_t)L << B) * M + 1, Slot{0, 0, 0});
    hyp.assign(((size_t)L * B + 4) * 128, 0);
    skp.resize(128 * 128);
    chb.resize(L);
    const int cmax = L * (Flip + 1) * M;
    cand_hm.resize(cmax); cand_e.resize(cmax); ord_e.resize(cmax);
    dke.assign(Dedup, 0); dst.assign(Dedup, 0); pid.resize(Pre);
    km.Init(seed);
    uint64_t r = seed;
    for (int a = 0; a < 128 * 192; ++a) SemRng(r);   // the projection (KeyMaker drew the same numbers)
    for (size_t h = 0; h < (size_t)L * B; ++h)
      for (int a = 0; a < 128; ++a) hyp[h * 128 + a] = (SemRng(r) >> 31) ? 1 : -1;
    for (int h = 0; h < 128; ++h)
      for (int a = 0; a < 128; ++a) skp[h * 128 + a] = (SemRng(r) >> 31) ? 1 : -1;
    memset(nh, 0, sizeof nh);
    if (search.rfind("file:", 0) == 0) {
      nbf = fopen(search.c_str() + 5, "rb");
      if (!nbf) { fprintf(stderr, "no nb file %s\n", search.c_str() + 5); exit(2); }
      setvbuf(nbf, nullptr, _IOFBF, 1 << 22);
      nbr_ok = fread(&nbr, sizeof nbr, 1, nbf) == 1;
      file_from = nbr_ok ? nbr.spos : ~0ULL;
    }
  }
  int Oldest(const Slot* sl) const {
    int um = 0;
    for (int u = 1; u < M; ++u) if (sl[u].e1 < sl[um].e1) um = u;
    return um;
  }
  // step 1: insert the previous byte's entry
  void Insert(uint64_t spos, int pbyte) {
    if (!pend) return;
    const uint32_t ri = (uint32_t)(nins & (N - 1));
    Put4(&key[(size_t)ri * 64], ck);
    val[ri] = (uint8_t)pbyte;
    for (int t = 0; t < L; ++t) {
      Slot* sl = &slot[(((size_t)t << B) + chb[t]) * M];
      const int um = Oldest(sl);
      sl[um].e1 = (uint32_t)nins + 1u;
      sl[um].s2 = c2;
      sl[um].s01 = c01;
    }
    epos[ri] = (uint32_t)(spos - 1);
    ++nins;
    ++n_store;
    pend = false;
  }
  void Hashes(int pb, size_t* bix) {
    const uint32_t part = (uint32_t)((((uint64_t)pb + 1u) * 0x9E3779B97F4A7C15ull) >> (64 - B));
    if (dhv.size() < (size_t)L * B + 4) dhv.resize((size_t)L * B + 4);
    int32_t* dh = dhv.data();
    DotPm1(hyp.data(), L * B, ck, dh);
    const int P = Flip + 1;
    for (int tb = 0; tb < L; ++tb) {
      uint32_t h = 0;
      int32_t ad[32];
      for (int j = 0; j < B; ++j) {
        const int32_t d = dh[tb * B + j];
        h = (h << 1) | (d > 0 ? 1u : 0u);
        ad[B - 1 - j] = d < 0 ? -d : d;
      }
      h ^= part;
      chb[tb] = h;
      int ord[32];
      for (int pp = 0; pp < B; ++pp) {
        int j = pp;
        while (j > 0 && ad[ord[j - 1]] > ad[pp]) { ord[j] = ord[j - 1]; --j; }
        ord[j] = pp;
      }
      bix[tb * P] = ((size_t)tb << B) + h;
      for (int fl = 1; fl < P; ++fl) bix[tb * P + fl] = ((size_t)tb << B) + (h ^ (1u << ord[fl - 1]));
    }
    uint64_t q01 = 0; uint32_t q2 = 0;
    int32_t dk[96];
    DotPm1(skp.data(), 96, ck, dk);
    for (int j = 0; j < 96; ++j)
      if (dk[j] > 0) { if (j < 64) q01 |= 1ull << j; else q2 |= 1u << (j - 64); }
    c01 = q01; c2 = q2;
  }
  void SimSearch(const size_t* bix, uint64_t spos) {
    const int NB = L * (Flip + 1);
    const uint64_t oldest = nins > N ? nins - N : 0;
    const uint64_t enear = spos + 1 >= (uint64_t)kGap ? nh[(spos + 1 - kGap) & 4095] : 0;
    int nc = 0;
    int cnt[98];
    for (int h = 0; h < 98; ++h) cnt[h] = 0;
    for (int tp = 0; tp < NB; ++tp) {
      const Slot* sl = &slot[bix[tp] * M];
      for (int u = 0; u < M; ++u) {
        const uint32_t e1 = sl[u].e1;
        if (e1 == 0u || (uint64_t)(e1 - 1u) < oldest) continue;
        if ((uint64_t)(e1 - 1u) >= enear) continue;
        const int hm = __builtin_popcountll(c01 ^ sl[u].s01) + __builtin_popcount(c2 ^ sl[u].s2);
        cand_hm[nc] = (uint8_t)hm;
        cand_e[nc] = e1 - 1u;
        ++cnt[hm + 1];
        ++nc;
      }
    }
    for (int h = 1; h < 98; ++h) cnt[h] += cnt[h - 1];
    for (int i = 0; i < nc; ++i) ord_e[cnt[cand_hm[i]]++] = cand_e[i];
    int npre = 0;
    if (++dstamp == 0) { std::fill(dst.begin(), dst.end(), 0u); dstamp = 1; }
    const uint32_t st = dstamp;
    const int nall = cnt[96];
    for (int i = 0; i < nall && npre < Pre; ++i) {
      const uint32_t e = ord_e[i];
      for (uint32_t x = (e * 0x9E3779B1u) >> (32 - DedupLog);; x = (x + 1) & (Dedup - 1)) {
        if (dst[x] != st) { dst[x] = st; dke[x] = e; pid[npre++] = e; break; }
        if (dke[x] == e) break;
      }
    }
    nk = 0;
    const double qn = n2 > 0 ? 1.0 / sqrt((double)n2) : 0.0;
    QueryAvx qa;
    qa.Set(ck);
    for (int a = 0; a < npre; ++a) {
      const uint32_t ri = pid[a] & (N - 1);
      int32_t d; uint32_t kn2;
      qa.Dot(&key[(size_t)ri * 64], d, kn2);
      const double sim = kn2 > 0 ? d * qn / sqrt((double)kn2) : 0.0;
      if (nk < K || sim > ks[nk - 1]) {
        int j = nk < K ? nk++ : K - 1;
        while (j > 0 && ks[j - 1] < sim) { ks[j] = ks[j - 1]; kid[j] = kid[j - 1]; --j; }
        ks[j] = sim;
        kid[j] = ri;
      }
    }
  }
  bool FileSearch(uint64_t spos) {
    while (nbr_ok && nbr.spos < spos) nbr_ok = fread(&nbr, sizeof nbr, 1, nbf) == 1;
    if (!nbr_ok || nbr.spos != spos) return false;
    // exact sims from the ring (same int4 keys), order as given (ties as the file)
    const double qn = n2 > 0 ? 1.0 / sqrt((double)n2) : 0.0;
    QueryAvx qa;
    qa.Set(ck);
    nk = 0;
    const uint64_t oldest = nins > N ? nins - N : 0;
    for (int j = 0; j < nbr.nk && j < K; ++j) {
      const uint64_t e = nbr.e[j];
      if (e < oldest || e >= nins) { fprintf(stderr, "nb file entry out of ring at %llu\n", (unsigned long long)spos); exit(3); }
      const uint32_t ri = (uint32_t)(e & (N - 1));
      int32_t d; uint32_t kn2;
      qa.Dot(&key[(size_t)ri * 64], d, kn2);
      const double sim = kn2 > 0 ? d * qn / sqrt((double)kn2) : 0.0;
      int i = nk++;
      while (i > 0 && ks[i - 1] < sim) { ks[i] = ks[i - 1]; kid[i] = kid[i - 1]; --i; }
      ks[i] = sim; kid[i] = ri;
    }
    return true;
  }
  // the follower state machine at a byte start (steps 3 of SemByteStart), before the live test
  void FollowStart(uint64_t spos, int pbyte, const uint8_t* stream) {
    if (spos == 0) return;
    for (int g = 0; g <= kG; ++g) {
      if (fn[g] <= 0) continue;
      const uint64_t t = spos - fq[g];
      if (t > (uint64_t)kWtMax) { fn[g] = 0; continue; }
      for (int j = 0; j < fn[g]; ++j)
        if (fal[g][j] && stream[fvp[g][j] + t - 1] != (uint8_t)pbyte) fal[g][j] = 0;
    }
  }
  // whole byte start; r = record of this byte (or null); live/sumok from the flags; returns true if nn > 0
  bool ByteStart(uint64_t spos, int pbyte, int fl, const Rec* r, const uint8_t* stream, const RawKey& rk) {
    Insert(spos, pbyte);
    if (htopb >= 0) { const double hit = (htopb == pbyte) ? 1.0 : 0.0; hrate += (hit - hrate) / 64.0; htopb = -1; }
    FollowStart(spos, pbyte, stream);
    nh[spos & 4095] = (uint32_t)nins;
    nn = 0; nk = 0;
    if (!(fl & 1)) { for (int g = 0; g <= kG; ++g) fn[g] = 0; return false; }
    if (!(fl & 16) || !r) return false;
    const double p1 = (double)r->p1;
    // the engine's own decisions at the default thresholds (p1 is stored as float: a value just above a threshold
    // can round onto it); other thresholds compare the float
    const bool q_ok = qpE3 == 990 ? (r->flags & 1) != 0 : (float)p1 < (float)(qpE3 / 1000.0);
    const bool s_ok = spE3 == 950 ? (r->flags & 2) != 0 : (float)p1 < (float)(spE3 / 1000.0);
    const bool kc_ok = (r->flags & 4) != 0;
    if (!q_ok && !s_ok) return false;
    if (kv == K_CK) {
      memcpy(ck, r->ck, 128);
      n2 = 0; for (int a = 0; a < 128; ++a) n2 += (uint32_t)(ck[a] * ck[a]);
      if (kc_ok && km.kcnt < KeyMaker::kCen) ++km.kcnt;
    } else {
      float x[192];
      rk.Get(*r, kv, x);
      n2 = km.Make(x, kc_ok, ck);
    }
    if (bixv.size() < (size_t)L * (Flip + 1)) bixv.resize((size_t)L * (Flip + 1));
    size_t* bixp = bixv.data();
    const bool timed = search == "sim";
    auto t0 = std::chrono::steady_clock::now();
    Hashes(pbyte, bixp);
    pend = s_ok;
    if (!q_ok) return false;
    ++n_lookup;
    // search skipping: enough alive followed neighbours that agree
    bool skipped = false;
    if (skip_tau > 0) {
      int cntb[256] = {0}, na = 0, best = 0;
      for (int g = 0; g <= kG; ++g) {
        if (fn[g] <= 0) continue;
        const uint64_t t = spos - fq[g];
        for (int j = 0; j < fn[g]; ++j) {
          if (!fal[g][j] || fvp[g][j] + t >= spos) continue;
          const int c = stream[fvp[g][j] + t];
          ++na; if (++cntb[c] > best) best = cntb[c];
        }
      }
      if (na >= skip_tau && best * 1000 >= skip_share * na) skipped = true;
    }
    if (skipped) { nk = 0; ++n_skip; }
    else if (search == "none") nk = 0;
    else if (nbf && spos >= file_from) { if (!FileSearch(spos)) SimSearch(bixp, spos); }
    else SimSearch(bixp, spos);
    if (timed && !skipped) {
      t_ns += (uint64_t)std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - t0).count();
      ++n_timed;
    }
    if (dumpf && spos >= dump_from && spos < dump_to) {
      NbRec o; memset(&o, 0, sizeof o);
      o.spos = (uint32_t)spos; o.nk = (uint8_t)nk;
      // ring index -> global entry index
      for (int j = 0; j < nk; ++j) {
        o.e[j] = (uint32_t)(nins - 1 - ((nins - 1 - kid[j]) & (uint64_t)(N - 1)));
        o.s[j] = (float)ks[j];
      }
      fwrite(&o, sizeof o, 1, dumpf);
    }
    // 7. followers
    const bool ngen = skipped || !kc_ok;
    if (!ngen) {
      if (fn[0] > 0) {
        ghead = ghead % kG + 1;
        const int g = ghead;
        fn[g] = fn[0]; fq[g] = fq[0];
        for (int j = 0; j < fn[0]; ++j) { fvp[g][j] = fvp[0][j]; fsim[g][j] = fsim[0][j]; fal[g][j] = fal[0][j]; }
      }
      fn[0] = nk;
      fq[0] = spos;
      for (int j = 0; j < nk; ++j) {
        fvp[0][j] = (uint64_t)epos[kid[j]];
        fsim[0][j] = ks[j];
        fal[0][j] = (spos - fvp[0][j]) + (uint64_t)kWtMax < kHist ? 1 : 0;
      }
    }
    int gl[kG], ngl = 0;
    if (ngen && fn[0] > 0) gl[ngl++] = 0;
    for (int gi = 0; ngl < kG; ++gi) gl[ngl++] = (ghead - 1 - gi + kG) % kG + 1;
    bool anyf = false;
    for (int gi = 0; gi < kG; ++gi) if (fn[gl[gi]] > 0) anyf = true;
    if (nk == 0 && !anyf) return false;
    // 8. main readout
    double acc[256];
    int used[kNbMax], nu = 0;
    uint8_t has[256] = {};
    wsum = 0.0;
    int nb = 0;
    const uint32_t ut_pos = (uint32_t)spos;
    for (int j = 0; j < nk; ++j) {
      const int c = val[kid[j]];
      const double w = exp((ks[j] - ks[0]) * kTinv);
      nbyte[nb] = (uint8_t)c; nw[nb] = w; asim[nb] = ks[j] - ks[0]; aage[nb] = ut_pos - epos[kid[j]];
      ngn[nb] = 0; nrank[nb] = (uint8_t)j;
      ++nb; wsum += w;
      if (has[c]) acc[c] += w; else { has[c] = 1; used[nu++] = c; acc[c] = w; }
    }
    smax0 = nk > 0 ? ks[0] : 0.0;
    bool smset = nk > 0;
    nfr = nb;
    for (int gi = 0; gi < kG; ++gi) {
      const int g = gl[gi];
      if (fn[g] <= 0) continue;
      if (!smset) { smax0 = fsim[g][0]; smset = true; }
      const uint64_t t = spos - fq[g];
      for (int j = 0; j < fn[g]; ++j) {
        if (!fal[g][j] || fvp[g][j] + t >= spos) continue;
        const int c = stream[fvp[g][j] + t];
        const double w = exp((fsim[g][j] - fsim[g][0]) * kTinv);
        nbyte[nb] = (uint8_t)c; nw[nb] = w; asim[nb] = fsim[g][j] - fsim[g][0];
        aage[nb] = (uint32_t)(fq[g] - fvp[g][j]);
        ngn[nb] = (uint8_t)(1 + gi); nrank[nb] = (uint8_t)j;
        ++nb; wsum += w;
        if (has[c]) acc[c] += w; else { has[c] = 1; used[nu++] = c; acc[c] = w; }
      }
    }
    if (nb == 0) return false;
    nn = nb;
    if (lw == 1) Reweight(acc, used, nu, has);
    else if (lw == 2) LearnedOnly();
    topb = used[0];
    for (int u = 1; u < nu; ++u) {
      const int c = used[u];
      if (acc[c] > acc[topb] || (acc[c] == acc[topb] && c < topb)) topb = c;
    }
    cls = smax0 < 0.833 ? 1 : (smax0 < 0.927 ? 2 : 3);
    agr = (topb == r->t1) ? 1 : 0;
    htopb = topb;
    for (int j = 0; j < nn; ++j) hw[j] = exp(asim[j] * 4.0 * kTinv);
    last_acc_y = has[r->y] ? acc[r->y] / wsum : 0.0;
    return true;
  }
  double last_acc_y = 0;
  // learned per-neighbour weights: nw_j = exp(asim/T + th . phi_j), phi one-hot groups
  void Phi(int j, int votes) {
    const uint32_t a = aage[j];
    int ab = 0; { uint32_t x = a + 1; int l2 = 31 - __builtin_clz(x); ab = std::min(12, l2 / 2); }
    const int gb = ngn[j];                                   // 0 fresh, 1..4 followed generation order
    const int r = nrank[j]; const int rb = r < 1 ? 0 : r < 4 ? 1 : r < 8 ? 2 : r < 16 ? 3 : 4;
    const double s = -asim[j]; const int sb = s < 0.005 ? 0 : s < 0.01 ? 1 : s < 0.02 ? 2 : s < 0.04 ? 3 : s < 0.08 ? 4 : 5;
    const int vb = votes <= 1 ? 0 : votes < 4 ? 1 : votes < 8 ? 2 : votes < 16 ? 3 : 4;
    phi[j][0] = (uint16_t)ab; phi[j][1] = (uint16_t)(13 + gb); phi[j][2] = (uint16_t)(18 + rb);
    phi[j][3] = (uint16_t)(23 + sb); phi[j][4] = (uint16_t)(29 + vb);
  }
  int lw_pending = 0;
  double lw_w[kNbMax];
  // lw = 2: learned weights in lw_w only (an extra readout); nw stays the engine's
  void LearnedOnly() {
    int votes[256] = {0};
    for (int j = 0; j < nn; ++j) ++votes[nbyte[j]];
    lw_sum = 0;
    for (int j = 0; j < nn; ++j) {
      Phi(j, votes[nbyte[j]]);
      double z = 0; for (int q = 0; q < 5; ++q) z += th[phi[j][q]];
      lw_w[j] = nw[j] * exp(z);
      lw_sum += lw_w[j];
    }
    lw_pending = 2;
  }
  double lw_sum = 0;
  void Reweight(double* acc, int* used, int nu, uint8_t* has) {
    int votes[256] = {0};
    for (int j = 0; j < nn; ++j) ++votes[nbyte[j]];
    wsum = 0;
    for (int u = 0; u < nu; ++u) acc[used[u]] = 0;
    for (int j = 0; j < nn; ++j) {
      Phi(j, votes[nbyte[j]]);
      double z = 0; for (int q = 0; q < 5; ++q) z += th[phi[j][q]];
      nw[j] = nw[j] * exp(z);
      wsum += nw[j];
      acc[nbyte[j]] += nw[j];
    }
    lw_pending = 1;
  }
  // after the byte is known: one AdaGrad step on -log((W_y + a) / (W + 256 a))
  void LearnWeights(int y) {
    if (!lw_pending) return;
    const bool sep = lw_pending == 2;
    lw_pending = 0;
    double* W = sep ? lw_w : nw;
    const double wsum = sep ? lw_sum : this->wsum;
    // p(y) = (W_y + eps W) / ((1 + 256 eps) W): invariant to a common scale of the weights, so the gradient wrt
    // log w_j is w_j / W - (1[b_j = y] + eps) w_j / (W_y + eps W), which sums to 0 over j (no drift)
    const double eps = 1e-3;
    double wy = 0; for (int j = 0; j < nn; ++j) if (nbyte[j] == y) wy += W[j];
    double g[kPhi] = {0};
    for (int j = 0; j < nn; ++j) {
      const double c = W[j] / wsum - ((nbyte[j] == y ? 1.0 : 0.0) + eps) * W[j] / (wy + eps * wsum);
      for (int q = 0; q < 5; ++q) g[phi[j][q]] += c;
    }
    for (int i = 0; i < kPhi; ++i) {
      thg[i] += g[i] * g[i];
      th[i] -= lwlr * g[i] / (sqrt(thg[i]) + 1e-6);
      th[i] = std::max(-8.0, std::min(8.0, th[i]));
    }
  }
};

// ---------------- end stage (SemUtCorrect / SemUtLearn), generic number of inputs ----------------
struct EndStage {
  static constexpr int kUC4 = 8 * 4 * 2 * 2 * 3, kUC5 = 8 * 256, kUC6 = 8 * 4 * 2 * 64;
  int nin;
  std::vector<double> w4, g4, w5, g5, w6, g6;
  double ufw[8][4], ufg[8][4];
  int uc[3], cell = -1;
  double uz[3], ufz, ufe;
  std::vector<double> f;
  void Init(int n) {
    nin = n;
    w4.assign((size_t)kUC4 * n, 0); g4 = w4; w5.assign((size_t)kUC5 * n, 0); g5 = w5; w6.assign((size_t)kUC6 * n, 0); g6 = w6;
    for (int c = 0; c < kUC4; ++c) w4[(size_t)c * n] = 1.0;
    for (int c = 0; c < kUC5; ++c) w5[(size_t)c * n] = 1.0;
    for (int c = 0; c < kUC6; ++c) w6[(size_t)c * n] = 1.0;
    for (int c = 0; c < 8; ++c) { ufw[c][0] = ufw[c][1] = ufw[c][2] = 1.0 / 3.0; ufw[c][3] = 0; for (int i = 0; i < 4; ++i) ufg[c][i] = 0; }
    f.assign(n, 0.0);
  }
  static double Cl(double x) { return x > 30 ? 30 : (x < -30 ? -30 : x); }
  double Predict(int k, int c1, int c2, int c3) {
    double z1 = 0, z2 = 0, z3 = 0;
    const double *a = &w4[(size_t)c1 * nin], *b = &w5[(size_t)c2 * nin], *c = &w6[(size_t)c3 * nin];
    for (int i = 0; i < nin; ++i) { z1 += a[i] * f[i]; z2 += b[i] * f[i]; z3 += c[i] * f[i]; }
    uz[0] = Cl(z1); uz[1] = Cl(z2); uz[2] = Cl(z3);
    uc[0] = c1; uc[1] = c2; uc[2] = c3;
    const double* fw = ufw[k];
    ufz = Cl(fw[0] * uz[0] + fw[1] * uz[1] + fw[2] * uz[2] + fw[3]);
    cell = k;
    ufe = exp(-ufz);
    return 1.0 / (1.0 + ufe);
  }
  static void Step(double* w, double* g2, const double* f, int n, double e, int bit, double lr) {
    const double err = 1.0 / (1.0 + e) - (double)bit;
    for (int i = 0; i < n; ++i) { const double g = err * f[i]; g2[i] += g * g; w[i] -= lr * g / (sqrt(g2[i]) + 1e-6); }
  }
  void Learn(int bit) {
    if (cell < 0) return;
    const double lr = 0.02;
    Step(&w4[(size_t)uc[0] * nin], &g4[(size_t)uc[0] * nin], f.data(), nin, exp(-uz[0]), bit, lr);
    Step(&w5[(size_t)uc[1] * nin], &g5[(size_t)uc[1] * nin], f.data(), nin, exp(-uz[1]), bit, lr);
    Step(&w6[(size_t)uc[2] * nin], &g6[(size_t)uc[2] * nin], f.data(), nin, exp(-uz[2]), bit, lr);
    const double ff[4] = {uz[0], uz[1], uz[2], 1.0};
    Step(ufw[cell], ufg[cell], ff, 4, ufe, bit, lr * 0.2);
    cell = -1;
  }
};

// per-byte readout groups of one cache (SemUtByte part sums)
struct Groups {
  int ngr = 0;
  uint8_t gb[kNbMax];
  double gm[kNbMax][10];
  double hws = 0, ws_n = 0, ws_f = 0, wf = 0, wg = 0, ws_lw = 0, ws_t2 = 0, ws_k4 = 0;
  int n_n = 0, n_f = 0, gcl = 0;
  void Build(const Cache& c) {
    uint8_t gix[256];
    uint64_t bm[4] = {0, 0, 0, 0};
    for (int j = 0; j < c.nn; ++j) bm[c.nbyte[j] >> 6] |= 1ull << (c.nbyte[j] & 63);
    int g = 0;
    for (int w = 0; w < 4; ++w)
      for (uint64_t bb = bm[w]; bb; bb &= bb - 1) { const int v = w * 64 + __builtin_ctzll(bb); gb[g] = (uint8_t)v; gix[v] = (uint8_t)g; ++g; }
    ngr = g;
    memset(gm, 0, sizeof(gm[0]) * (size_t)g);
    hws = ws_n = ws_f = wf = wg = ws_lw = ws_t2 = ws_k4 = 0; n_n = n_f = 0;
    for (int j = 0; j < c.nn; ++j) {
      double* m = gm[gix[c.nbyte[j]]];
      m[0] += c.nw[j]; m[1] += c.hw[j]; m[j < c.nfr ? 2 : 3] += c.nw[j];
      m[c.aage[j] < 65536u ? 4 : 5] += c.nw[j]; m[6] += 1.0;
      hws += c.hw[j];
      if (c.aage[j] < 65536u) { ++n_n; ws_n += c.nw[j]; } else { ++n_f; ws_f += c.nw[j]; }
      if (j < c.nfr) wf += c.nw[j]; else wg += c.nw[j];
      if (c.lw == 2) { m[7] += c.lw_w[j]; ws_lw += c.lw_w[j]; }
      const double t2 = exp(c.asim[j] * 0.5 * kTinv);
      m[8] += t2; ws_t2 += t2;
      if (j < c.nfr && j < 4) { m[9] += c.nw[j]; ws_k4 += c.nw[j]; }
    }
    const uint32_t a0 = c.aage[0];
    gcl = a0 < 2048u ? 0 : (a0 < 1048576u ? 1 : 2);
  }
  static double ReadM(const double* m, double ws) {
    if (!((m[0] + m[1]) > 0.0) || !(ws > 0.0)) return 0.0;
    return log((m[1] / ws + 0.01) / (m[0] / ws + 0.01));
  }
  // readouts of bit k (ctx = known prefix with leading 1) into f[off...]; returns rx, conf
  void Bit(const Cache& c, unsigned ctx, int k, double rm[10][2], double& rx, double& conf) const {
    double g2[2][10] = {};
    for (int i = 0; i < ngr; ++i) {
      const unsigned v = 0x100u | gb[i];
      if ((v >> (8 - k)) != ctx) continue;
      double* t = g2[(v >> (7 - k)) & 1u];
      for (int r = 0; r < 10; ++r) t[r] += gm[i][r];
    }
    for (int r = 0; r < 10; ++r) { rm[r][0] = g2[0][r]; rm[r][1] = g2[1][r]; }
    rx = conf = 0.0;
    if ((g2[0][0] + g2[1][0]) > 0.0) {
      rx = log((g2[1][0] / c.wsum + 0.01) / (g2[0][0] / c.wsum + 0.01));
      conf = (g2[0][0] + g2[1][0]) / c.wsum;
    }
  }
};

static inline double Logit(double p) { if (!(p > 0)) return -40; if (!(p < 1)) return 40; return log(p / (1 - p)); }
static inline double Cl30(double x) { return x > 30 ? 30 : (x < -30 ? -30 : x); }

int main(int argc, char** argv) {
  for (int i = 1; i < argc; ++i) {
    const char* e = strchr(argv[i], '=');
    if (e) A[std::string(argv[i], e - argv[i])] = e + 1;
  }
  const std::string dir = Arg("dir", ".");
  const std::string out = Arg("out", "replay");
  const uint64_t tmax = (uint64_t)ArgI("tmax", 0);
  const int verify = (int)ArgI("verify", 0);
  long vdbg = ArgI("vdbg", 0);
  RawKey rk;
  if (!Arg("metric", "").empty()) rk.LoadMetric(Arg("metric", ""));

  // per-byte inputs
  std::vector<uint8_t> flags = ReadAll(dir + "/sem_flags.bin");
  std::vector<uint8_t> d24 = ReadAll(dir + "/l1_dump.bin");
  std::vector<uint8_t> bits = ReadAll(dir + "/sem_bits.bin");
  uint64_t N = std::min<uint64_t>({flags.size(), d24.size() / 24, bits.size() / 33});
  if (tmax && tmax < N) N = tmax;
  std::vector<uint8_t> stream(N + 64, 0);
  for (uint64_t i = 0; i < N; ++i) {
    uint32_t p; memcpy(&p, &d24[i * 24], 4);
    if (p != i) { fprintf(stderr, "l1_dump pos mismatch at %llu\n", (unsigned long long)i); return 3; }
    stream[i] = d24[i * 24 + 4];
  }
  std::vector<uint8_t>().swap(d24);
  fprintf(stderr, "stream bytes %llu\n", (unsigned long long)N);

  auto MakeCache = [&](const char* pfx) {
    Cache* c = new Cache();
    auto P = [&](const char* k, long d) { std::string kk = std::string(pfx) + k; return ArgI(kk.c_str(), d); };
    c->L = (int)P("L", 16); c->B = (int)P("B", 18); c->M = (int)P("M", 15); c->Flip = (int)P("flip", 3);
    c->Pre = (int)P("pre", 128); c->NLog = (int)P("nlog", 24); c->DedupLog = (int)P("dedup", 9);
    c->qpE3 = (int)P("qp", 990); c->spE3 = (int)P("sp", 950);
    c->seed = (uint64_t)P("seed", 0x5EC0CAC4E2LL);
    c->lw = (int)P("lw", 0);
    c->lwlr = P("lwlr_e4", 200) * 1e-4;
    std::string sk = Arg((std::string(pfx) + "skip").c_str(), "");
    if (!sk.empty()) { c->skip_tau = atoi(sk.c_str()); const char* q = strchr(sk.c_str(), ','); c->skip_share = q ? atoi(q + 1) : 1000; }
    c->kv = ParseKey(Arg((std::string(pfx) + "key").c_str(), pfx[0] ? "x12" : "ck"));
    c->search = Arg((std::string(pfx) + "search").c_str(), "sim");
    c->Init();
    return c;
  };
  Cache* ca = MakeCache("");
  Cache* cb = nullptr;
  if (Arg("key2", "none") != "none") { A["2key"] = Arg("key2", "x12"); cb = MakeCache("2"); }
  {
    std::string dn = Arg("dumpnb", "");
    if (!dn.empty()) {
      char f[4096]; unsigned long long a = 0, b = 0;
      if (sscanf(dn.c_str(), "%4095[^,],%llu,%llu", f, &a, &b) != 3) { fprintf(stderr, "dumpnb=file,from,to\n"); return 2; }
      ca->dumpf = fopen(f, "wb"); ca->dump_from = a; ca->dump_to = b;
    }
  }
  const int xr = (int)ArgI("xr", 0);
  const int xoff = cb ? 27 : 20;
  const int nin = xoff + (xr ? 2 : 0) + (ca->lw == 2 ? 1 : 0);
  EndStage es_tf, es_fin;
  es_tf.Init(nin); es_fin.Init(nin);

  // per-window accumulators
  const int nwin = (int)(N / kWin) + 2;
  struct W { double n = 0, tf0 = 0, tf1 = 0, fi0 = 0, fi1 = 0, nnb = 0, nlk = 0; };
  std::vector<W> win(nwin);
  // verification counters
  uint64_t v_lookups = 0, v_kid_eq = 0, v_nk_eq = 0, v_nn_eq = 0, v_pc_ok = 0, v_pc_n = 0, v_y_eq = 0, recs = 0;
  double v_pc_maxerr = 0;

  RecReader rr;
  rr.Open(dir + "/sem_recs.bin");
  const Rec* r = nullptr;
  // byte-level state for the end-stage contexts (SemByteStart step 2)
  int wlen = 0;
  Groups ga, gbg;
  auto t_start = std::chrono::steady_clock::now();
  for (uint64_t spos = 0; spos < N; ++spos) {
    const int fl = flags[spos];
    const int pbyte = spos ? stream[spos - 1] : 0;
    r = nullptr;
    if (fl & 2) {
      r = rr.Next();
      if (!r) break;
      ++recs;
      if (r->spos != (uint32_t)spos) { fprintf(stderr, "record order mismatch at %llu (rec %u)\n", (unsigned long long)spos, r->spos); return 3; }
      if (r->y == stream[spos]) ++v_y_eq;
    }
    // word start / letter run classes of this byte (from the previous byte)
    const int ws = (pbyte == 0x20 || pbyte == 0x0A || pbyte == '@') ? 1 : 0;
    const bool al = (pbyte >= 'a' && pbyte <= 'z') || (pbyte >= 'A' && pbyte <= 'Z') || pbyte >= 0x80;
    wlen = al ? (wlen < 15 ? wlen + 1 : 15) : 0;
    const int pc = (pbyte >= 'a' && pbyte <= 'z') ? 0 : (pbyte >= 'A' && pbyte <= 'Z') ? 1 : (pbyte >= '0' && pbyte <= '9') ? 2 :
                   pbyte == ' ' ? 3 : pbyte == 10 ? 4 : pbyte >= 0x80 ? 5 : (pbyte == '[' || pbyte == ']' || pbyte == '|') ? 6 : 7;
    const int wl = wlen == 0 ? 0 : wlen < 3 ? 1 : wlen < 5 ? 2 : wlen < 7 ? 3 : wlen < 9 ? 4 : wlen < 11 ? 5 : wlen < 14 ? 6 : 7;
    const int ecl = pc * 8 + wl;

    const bool ha = ca->ByteStart(spos, pbyte, fl, r, stream.data(), rk);
    const bool hb = cb ? cb->ByteStart(spos, pbyte, fl, r, stream.data(), rk) : false;
    if (!r) continue;
    // verification against the engine (release geometry, ck key, sim search)
    if (verify && (r->flags & 1)) {
      ++v_lookups;
      if (ca->nk == r->nk) {
        ++v_nk_eq;
        bool eq = true;
        for (int j = 0; j < ca->nk; ++j) if (ca->kid[j] != r->kid[j]) { eq = false; break; }
        if (eq) ++v_kid_eq;
        else if (vdbg > 0) {
          --vdbg;
          fprintf(stderr, "kid mismatch spos=%llu nins=%llu nk=%d:", (unsigned long long)spos, (unsigned long long)ca->nins, ca->nk);
          for (int j = 0; j < std::min(ca->nk, 6); ++j) fprintf(stderr, " %u/%u", ca->kid[j], r->kid[j]);
          fprintf(stderr, "\n");
        }
      }
      if ((ha ? ca->nn : 0) == r->nn) ++v_nn_eq;
      if (r->nn > 0 && ha) {
        ++v_pc_n;
        const double e = fabs(ca->last_acc_y - (double)r->pc_y);
        if (e > v_pc_maxerr) v_pc_maxerr = e;
        if (e <= 1e-5) ++v_pc_ok;
      }
    }
    // scoring of the looked-up byte
    const int y = r->y;
    W& w = win[spos / kWin];
    w.n += 1;
    if (ha || hb) w.nnb += 1;
    const float* bp = (const float*)&bits[spos * 33];
    const int cmask = bits[spos * 33 + 32];
    if (ha) ga.Build(*ca);
    if (hb) gbg.Build(*cb);
    // topb agreement votes (SemUtByte): match / fast-weight / PPMd top-1 equal to the cache top-1
    const Cache* cc = ha ? ca : cb;
    const Groups& gg = ha ? ga : gbg;
    int mtop = 0, ftop = 0, ptop = 0;
    if (ha || hb) {
      mtop = ((r->flags & 16) && r->mbyte == cc->topb) ? 1 : 0;
      ftop = ((r->flags & 32) && r->fa == cc->topb) ? 1 : 0;
      ptop = ((r->flags & 64) && r->pa == cc->topb) ? 1 : 0;
    }
    unsigned ctx = 1;
    for (int k = 0; k < 8; ++k) {
      const int bit = (y >> (7 - k)) & 1;
      const double Mk = k == 0 ? 1.0 : (double)r->mass[k - 1];
      double qtf = Mk > 0 ? (double)r->mass[k] / Mk : 0.5;   // P(actual bit)
      qtf = std::min(1 - 1e-7, std::max(1e-7, qtf));
      const double ptf1 = bit ? qtf : 1 - qtf;               // P(bit = 1)
      if (!((cmask >> k) & 1) || !(bp[k] == bp[k])) { ctx = (ctx << 1) | (unsigned)bit; continue; }   // forced bit: free
      const bool fin_ok = true;
      const double pfi1 = std::min(1 - 1e-9, std::max(1e-9, (double)bp[k]));
      for (int s = 0; s < 2; ++s) {
        EndStage& es = s == 0 ? es_tf : es_fin;
        const double p = s == 0 ? ptf1 : pfi1;
        double c0 = -log2(bit ? p : 1 - p);
        double c1 = c0;
        const bool sure = p <= 0.01 || p >= 0.99;
        if ((ha || hb) && !sure && (s == 0 || fin_ok)) {
          std::vector<double>& f = es.f;
          std::fill(f.begin(), f.end(), 0.0);
          double rm[10][2], rx = 0, conf = 0;
          if (ha || hb) gg.Bit(*cc, ctx, k, rm, rx, conf);
          const bool info = conf > 0.0;
          f[0] = Cl30(Logit(p)); f[1] = rx; f[2] = 1.0; f[3] = rx * conf; f[4] = Cl30(Logit(ptf1));
          f[8] = Groups::ReadM(rm[1], gg.hws);
          f[9] = log(((rm[6][1]) / cc->nn + 0.01) / ((rm[6][0]) / cc->nn + 0.01));
          {
            const unsigned v = 0x100u | cc->nbyte[0];
            f[10] = ((v >> (8 - k)) != ctx) ? 0.0 : (((v >> (7 - k)) & 1u) ? log(1.01 / 0.01) : log(0.01 / 1.01));
          }
          f[11] = rx;
          f[12] = gg.n_n ? Groups::ReadM(rm[4], gg.ws_n) : 0.0;
          f[13] = gg.n_f ? Groups::ReadM(rm[5], gg.ws_f) : 0.0;
          {
            const unsigned tb = (unsigned)cc->topb;
            const double vote = (((0x100u | tb) >> (8 - k)) == ctx) ? (((tb >> (7 - k)) & 1u) ? 1.0 : -1.0) : 0.0;
            f[14] = vote * mtop; f[15] = vote * ftop; f[16] = vote * ptop;
          }
          f[17] = info ? rx * (cc->hrate - 0.4) : 0.0;
          f[18] = cc->nfr > 0 ? Groups::ReadM(rm[2], gg.wf) : 0.0;
          f[19] = cc->nn - cc->nfr > 0 ? Groups::ReadM(rm[3], gg.wg) : 0.0;
          if (cb && ha && hb) {   // second cache's readouts as extra inputs
            double rm2[10][2], rx2 = 0, conf2 = 0;
            gbg.Bit(*cb, ctx, k, rm2, rx2, conf2);
            f[20] = rx2; f[21] = rx2 * conf2;
            f[22] = Groups::ReadM(rm2[1], gbg.hws);
            f[23] = log(((rm2[6][1]) / cb->nn + 0.01) / ((rm2[6][0]) / cb->nn + 0.01));
            f[24] = cb->nfr > 0 ? Groups::ReadM(rm2[2], gbg.wf) : 0.0;
            f[25] = cb->nn - cb->nfr > 0 ? Groups::ReadM(rm2[3], gbg.wg) : 0.0;
            const unsigned tb = (unsigned)cb->topb;
            f[26] = (((0x100u | tb) >> (8 - k)) == ctx) ? (((tb >> (7 - k)) & 1u) ? 1.0 : -1.0) * (tb == (unsigned)ca->topb ? 1.0 : 0.5) : 0.0;
          }
          if (ha) {
            int o = xoff;
            if (xr) { f[o++] = Groups::ReadM(rm[8], ga.ws_t2); f[o++] = ga.ws_k4 > 0 ? Groups::ReadM(rm[9], ga.ws_k4) : 0.0; }
            if (ca->lw == 2) f[o++] = Groups::ReadM(rm[7], ga.ws_lw);
          }
          const int ag = cc->agr, cl = cc->cls;
          const int uo1 = info ? (cl * 2 + ag) * 6 + ws * 3 + gg.gcl : ws * 3 + gg.gcl;
          const int uo3 = info ? (cl * 2 + ag) * 64 + ecl : ecl;
          const double po = es.Predict(k, k * 48 + uo1, k * 256 + pbyte, k * 512 + uo3);
          const double pq = std::min(1 - 1e-9, std::max(1e-9, po));
          c1 = -log2(bit ? pq : 1 - pq);
          es.Learn(bit);
        }
        if (s == 0) { w.tf0 += c0; w.tf1 += c1; } else { w.fi0 += c0; w.fi1 += c1; }
      }
      ctx = (ctx << 1) | (unsigned)bit;
    }
    ca->LearnWeights(y);
  }
  const double secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count();
  // output
  FILE* fo = fopen((out + ".tsv").c_str(), "w");
  fprintf(fo, "win\tto_pos\tn\tnnb\ttf_base\ttf_mix\tfin_base\tfin_mix\n");
  for (int i = 0; i < nwin; ++i) {
    const W& w = win[i];
    if (w.n == 0) continue;
    fprintf(fo, "%d\t%llu\t%.0f\t%.0f\t%.3f\t%.3f\t%.3f\t%.3f\n", i, (unsigned long long)((i + 1) * kWin), w.n, w.nnb, w.tf0, w.tf1, w.fi0, w.fi1);
  }
  fclose(fo);
  FILE* fs = fopen((out + ".env").c_str(), "w");
  auto both = [&](FILE* f) {
    fprintf(f, "args=");
    for (int i = 1; i < argc; ++i) fprintf(f, "%s ", argv[i]);
    fprintf(f, "\nstream_bytes=%llu\nrecords=%llu\nrecords_y_eq=%llu\n", (unsigned long long)N, (unsigned long long)recs, (unsigned long long)v_y_eq);
    fprintf(f, "a_lookups=%llu\na_skipped=%llu\na_stores=%llu\na_ns_per_lookup=%.1f\n", (unsigned long long)ca->n_lookup,
            (unsigned long long)ca->n_skip, (unsigned long long)ca->n_store, ca->n_timed ? (double)ca->t_ns / ca->n_timed : 0.0);
    if (cb) fprintf(f, "b_lookups=%llu\nb_ns_per_lookup=%.1f\n", (unsigned long long)cb->n_lookup, cb->n_timed ? (double)cb->t_ns / cb->n_timed : 0.0);
    if (verify)
      fprintf(f, "verify_lookups=%llu\nverify_nk_eq=%llu\nverify_kid_eq=%llu\nverify_nn_eq=%llu\nverify_pc_n=%llu\nverify_pc_ok=%llu\nverify_pc_maxerr=%.3g\n",
              (unsigned long long)v_lookups, (unsigned long long)v_nk_eq, (unsigned long long)v_kid_eq, (unsigned long long)v_nn_eq,
              (unsigned long long)v_pc_n, (unsigned long long)v_pc_ok, v_pc_maxerr);
    if (ca->lw) { fprintf(f, "lw_theta="); for (int i = 0; i < Cache::kPhi; ++i) fprintf(f, "%.3f ", ca->th[i]); fprintf(f, "\n"); }
    fprintf(f, "replay_s=%.1f\n", secs);
  };
  both(fs); fclose(fs); both(stderr);
  if (ca->dumpf) fclose(ca->dumpf);
  return 0;
}
