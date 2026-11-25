// Slot 43: exact top-K cosine search over SEMCACHE's ring, offline and parallel.
// Same stored entries (p1 < 0.95), same int4 ring keys, same validity rule as the engine (an entry is a candidate
// for a lookup at stream position p iff it is among the last 2^nlog stored before p and its byte lies at least kGap
// bytes back).  Writes one NbRec per lookup with spos in [qfrom, qto) (and every qstep-th lookup there), sorted by
// spos, for `replay search=file:...`.
//
//   knn dir=<dump> out=<file> key=ck|xl|pn|mm|x12|xf [cond=1] [nlog=24] [K=32] [qfrom=] [qto=] [qstep=1]
//       [metric=<f32>] [ivf=<cells>] [nprobe=] [pq=<bits per sub, 0 = off>] [rr=<re-rank depth>] [train=<entries>]
//   ivf: approximate search instead of exact (coarse k-means cells on the first `train` entries, nprobe cells per
//   lookup, optional 4-bit PQ (32 x 4 bit = 16 B) ADC pre-rank to rr candidates, re-rank by the exact int4 cosine).
#include <omp.h>
#include <algorithm>
#include <chrono>
#include <map>
#include <numeric>
#include "semrep.h"
using namespace rep;

static std::map<std::string, std::string> A;
static std::string Arg(const char* k, const char* d) { auto it = A.find(k); return it == A.end() ? d : it->second; }
static long ArgI(const char* k, long d) { auto it = A.find(k); return it == A.end() ? d : strtol(it->second.c_str(), 0, 0); }
#pragma pack(push, 1)
struct NbRec { uint32_t spos; uint8_t nk, pad[3]; uint32_t e[32]; float s[32]; };
#pragma pack(pop)

struct TopK {
  int n = 0, K = 32;
  double s[32];
  uint32_t e[32];
  float thr = -2.0f;
  void Add(double sim, uint32_t id) {
    if (n == K && !(sim > s[n - 1])) return;
    int j = n < K ? n++ : K - 1;
    while (j > 0 && s[j - 1] < sim) { s[j] = s[j - 1]; e[j] = e[j - 1]; --j; }
    s[j] = sim; e[j] = id;
    if (n == K) thr = (float)s[K - 1] - 1e-5f;
  }
};

// int8 x int8 dot of 128 entries (a: query with |a| <= 127, b: unpacked int4 in [-8, 7])
static inline int32_t Dot8(const int8_t* a, const int8_t* b) {
  __m256i acc = _mm256_setzero_si256();
  const __m256i one16 = _mm256_set1_epi16(1);
  for (int v = 0; v < 4; ++v) {
    const __m256i x = _mm256_loadu_si256((const __m256i*)(a + 32 * v));
    const __m256i y = _mm256_loadu_si256((const __m256i*)(b + 32 * v));
    acc = _mm256_add_epi32(acc, _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_abs_epi8(x), _mm256_sign_epi8(y, x)), one16));
  }
  __m128i s = _mm_add_epi32(_mm256_castsi256_si128(acc), _mm256_extracti128_si256(acc, 1));
  s = _mm_hadd_epi32(s, s); s = _mm_hadd_epi32(s, s);
  return _mm_cvtsi128_si32(s);
}

int main(int argc, char** argv) {
  for (int i = 1; i < argc; ++i) { const char* e = strchr(argv[i], '='); if (e) A[std::string(argv[i], e - argv[i])] = e + 1; }
  const std::string dir = Arg("dir", "."), out = Arg("out", "knn.bin");
  const KeyVar kv = ParseKey(Arg("key", "ck"));
  const int cond = (int)ArgI("cond", 1), NLog = (int)ArgI("nlog", 24), K = (int)ArgI("K", 32);
  const uint64_t N = 1ull << NLog;
  const uint64_t qfrom = (uint64_t)ArgI("qfrom", 0), qto = (uint64_t)ArgI("qto", 1LL << 40), qstep = (uint64_t)ArgI("qstep", 1);
  const int qpE3 = (int)ArgI("qp", 990), spE3 = (int)ArgI("sp", 950);
  const uint64_t seed = (uint64_t)ArgI("seed", 0x5EC0CAC4E2LL);
  const int ivf = (int)ArgI("ivf", 0), nprobe = (int)ArgI("nprobe", 8), pq = (int)ArgI("pq", 0), rr = (int)ArgI("rr", 512);
  const uint64_t ntrain = (uint64_t)ArgI("train", 1 << 20);
  const int kGap = 1024;
  const int engine_mode = Arg("mode", "") == "engine";
  std::vector<NbRec> eng;
  RawKey rk;
  if (!Arg("metric", "").empty()) rk.LoadMetric(Arg("metric", ""));
  auto T0 = std::chrono::steady_clock::now();
  auto el = [&]() { return std::chrono::duration<double>(std::chrono::steady_clock::now() - T0).count(); };

  // pass 1: keys of every record, entries and queries
  KeyMaker km; km.Init(seed);
  std::vector<int8_t> ekey;          // entries: unpacked int4 keys, 128 B each
  std::vector<uint32_t> epos;        // entry stream position
  std::vector<uint8_t> epb;          // entry previous byte
  std::vector<int8_t> qkey;          // queries in range
  std::vector<uint32_t> qspos, qn_ins, qenear;
  std::vector<uint8_t> qpb;
  std::vector<uint32_t> qn2;
  {
    RecReader rd; rd.Open(dir + "/sem_recs.bin");
    const Rec* r;
    uint64_t nq_all = 0;
    while ((r = rd.Next())) {
      const double p1 = r->p1;
      const bool q_ok = qpE3 == 990 ? (r->flags & 1) != 0 : (float)p1 < (float)(qpE3 / 1000.0);
      const bool s_ok = spE3 == 950 ? (r->flags & 2) != 0 : (float)p1 < (float)(spE3 / 1000.0);
      const bool kc_ok = (r->flags & 4) != 0;
      if (!q_ok && !s_ok) continue;
      alignas(32) int8_t ck[128];
      uint32_t n2 = 0;
      if (kv == K_CK) { memcpy(ck, r->ck, 128); for (int a = 0; a < 128; ++a) n2 += (uint32_t)(ck[a] * ck[a]); }
      else { float x[192]; rk.Get(*r, kv, x); n2 = km.Make(x, kc_ok, ck); }
      if (q_ok && r->spos >= qfrom && r->spos < qto) {
        if ((nq_all++ % qstep) == 0) {
          // entries stored before this byte: all appended so far (their spos < r->spos)
          const uint32_t nins = (uint32_t)epos.size();
          const uint32_t lim = r->spos >= (uint32_t)kGap ? r->spos - kGap : 0;   // epos <= spos - kGap
          uint32_t en = (uint32_t)(std::upper_bound(epos.begin(), epos.end(), lim) - epos.begin());
          if (r->spos < (uint32_t)kGap) en = 0;
          if (engine_mode) {
            NbRec o; memset(&o, 0, sizeof o);
            o.spos = r->spos; o.nk = r->nk;
            for (int j = 0; j < r->nk; ++j) o.e[j] = (uint32_t)(nins - 1 - ((nins - 1 - r->kid[j]) & (uint32_t)(N - 1)));
            eng.push_back(o);
          }
          qkey.insert(qkey.end(), ck, ck + 128);
          qspos.push_back(r->spos); qn_ins.push_back(nins); qenear.push_back(en); qpb.push_back(r->pb); qn2.push_back(n2);
        }
      }
      if (s_ok) {
        uint8_t k4[64]; int8_t u[128];
        Put4(k4, ck); Unpack4(k4, u);
        ekey.insert(ekey.end(), u, u + 128);
        epos.push_back(r->spos); epb.push_back(r->pb);
      }
    }
    fprintf(stderr, "[%.0fs] records %llu entries %zu queries %zu\n", el(), (unsigned long long)rd.total, epos.size(), qspos.size());
  }
  if (engine_mode) {
    FILE* f = fopen(out.c_str(), "wb"); fwrite(eng.data(), sizeof(NbRec), eng.size(), f); fclose(f);
    fprintf(stderr, "engine lists: %zu\n", eng.size());
    return 0;
  }
  const size_t NE = epos.size(), NQ = qspos.size();
  std::vector<float> einv(NE);
  std::vector<uint32_t> ekn2(NE);
  for (size_t e = 0; e < NE; ++e) {
    uint32_t s = 0; for (int a = 0; a < 128; ++a) { const int v = ekey[e * 128 + a]; s += (uint32_t)(v * v); }
    ekn2[e] = s; einv[e] = s ? (float)(1.0 / sqrt((double)s)) : 0.0f;
  }
  // per previous byte: sorted entry lists (cond), or one list of all entries
  std::vector<std::vector<uint32_t>> lists(cond ? 256 : 1);
  for (size_t e = 0; e < NE; ++e) lists[cond ? epb[e] : 0].push_back((uint32_t)e);
  // exact path: keys, inverse norms and squared norms in list order (contiguous scans)
  std::vector<std::vector<int8_t>> lkey(lists.size());
  std::vector<std::vector<float>> linv(lists.size());
  if (!ivf) {
    for (size_t l = 0; l < lists.size(); ++l) {
      lkey[l].resize(lists[l].size() * 128); linv[l].resize(lists[l].size());
      for (size_t i = 0; i < lists[l].size(); ++i) { memcpy(&lkey[l][i * 128], &ekey[(size_t)lists[l][i] * 128], 128); linv[l][i] = einv[lists[l][i]]; }
    }
    fprintf(stderr, "[%.0fs] list-ordered keys built\n", el());
  }

  // ---------------- IVF: coarse cells (k-means on the first ntrain entries) + optional PQ ----------------
  std::vector<float> cent;           // ivf x 128, unit vectors
  std::vector<uint16_t> ecell;       // entry -> cell
  std::vector<uint8_t> ecode;        // entry -> 32 nibbles (PQ4) packed in 16 B
  std::vector<float> pqc;            // 32 subspaces x 16 centroids x 4 dims
  if (ivf) {
    const size_t nt = std::min<size_t>(ntrain, NE);
    std::vector<float> X(nt * 128);
    for (size_t i = 0; i < nt; ++i) { const float s = einv[i]; for (int a = 0; a < 128; ++a) X[i * 128 + a] = ekey[i * 128 + a] * s; }
    cent.resize((size_t)ivf * 128);
    uint64_t rs = 12345;
    for (int c = 0; c < ivf; ++c) { const size_t i = SemRng(rs) % nt; memcpy(&cent[(size_t)c * 128], &X[i * 128], 512); }
    std::vector<int> asg(nt);
    for (int it = 0; it < 12; ++it) {
#pragma omp parallel for schedule(static)
      for (size_t i = 0; i < nt; ++i) {
        float best = -1e9f; int bc = 0;
        for (int c = 0; c < ivf; ++c) { float s = 0; const float* cc = &cent[(size_t)c * 128]; for (int a = 0; a < 128; ++a) s += cc[a] * X[i * 128 + a]; if (s > best) { best = s; bc = c; } }
        asg[i] = bc;
      }
      std::vector<double> sum((size_t)ivf * 128, 0.0); std::vector<int> cnt(ivf, 0);
      for (size_t i = 0; i < nt; ++i) { ++cnt[asg[i]]; for (int a = 0; a < 128; ++a) sum[(size_t)asg[i] * 128 + a] += X[i * 128 + a]; }
      for (int c = 0; c < ivf; ++c) {
        if (!cnt[c]) { const size_t i = SemRng(rs) % nt; memcpy(&cent[(size_t)c * 128], &X[i * 128], 512); continue; }
        double n = 0; for (int a = 0; a < 128; ++a) n += sum[(size_t)c * 128 + a] * sum[(size_t)c * 128 + a];
        n = sqrt(n) + 1e-12; for (int a = 0; a < 128; ++a) cent[(size_t)c * 128 + a] = (float)(sum[(size_t)c * 128 + a] / n);
      }
    }
    ecell.resize(NE);
#pragma omp parallel for schedule(static)
    for (size_t e = 0; e < NE; ++e) {
      float best = -1e9f; int bc = 0; float xe[128]; for (int a = 0; a < 128; ++a) xe[a] = ekey[e * 128 + a] * einv[e];
      for (int c = 0; c < ivf; ++c) { float s = 0; const float* cc = &cent[(size_t)c * 128]; for (int a = 0; a < 128; ++a) s += cc[a] * xe[a]; if (s > best) { best = s; bc = c; } }
      ecell[e] = (uint16_t)bc;
    }
    if (pq) {   // 32 subspaces of 4 dims, 16 centroids each, on unit-normalised keys
      pqc.assign(32 * 16 * 4, 0.0f);
      for (int m = 0; m < 32; ++m) {
        float* C = &pqc[(size_t)m * 64];
        for (int c = 0; c < 16; ++c) { const size_t i = SemRng(rs) % nt; for (int d = 0; d < 4; ++d) C[c * 4 + d] = X[i * 128 + m * 4 + d]; }
        std::vector<int> a2(nt);
        for (int it = 0; it < 15; ++it) {
          std::vector<double> s(64, 0.0); std::vector<int> n(16, 0);
          for (size_t i = 0; i < nt; ++i) {
            float bd = 1e9f; int bc = 0;
            for (int c = 0; c < 16; ++c) { float d2 = 0; for (int d = 0; d < 4; ++d) { const float t = X[i * 128 + m * 4 + d] - C[c * 4 + d]; d2 += t * t; } if (d2 < bd) { bd = d2; bc = c; } }
            ++n[bc]; for (int d = 0; d < 4; ++d) s[bc * 4 + d] += X[i * 128 + m * 4 + d];
          }
          for (int c = 0; c < 16; ++c) if (n[c]) for (int d = 0; d < 4; ++d) C[c * 4 + d] = (float)(s[c * 4 + d] / n[c]);
        }
      }
      ecode.assign(NE * 16, 0);
#pragma omp parallel for schedule(static)
      for (size_t e = 0; e < NE; ++e) {
        for (int m = 0; m < 32; ++m) {
          const float* C = &pqc[(size_t)m * 64];
          float bd = 1e9f; int bc = 0;
          for (int c = 0; c < 16; ++c) { float d2 = 0; for (int d = 0; d < 4; ++d) { const float t = ekey[e * 128 + m * 4 + d] * einv[e] - C[c * 4 + d]; d2 += t * t; } if (d2 < bd) { bd = d2; bc = c; } }
          ecode[e * 16 + m / 2] |= (uint8_t)(bc << ((m & 1) * 4));
        }
      }
    }
    // per (cond list, cell): entries in order
    fprintf(stderr, "[%.0fs] ivf %d cells trained on %zu, pq=%d\n", el(), ivf, nt, pq);
  }
  std::vector<std::vector<std::vector<uint32_t>>> cl;   // [list][cell] -> entries
  if (ivf) {
    cl.assign(lists.size(), std::vector<std::vector<uint32_t>>(ivf));
    for (size_t l = 0; l < lists.size(); ++l) for (uint32_t e : lists[l]) cl[l][ecell[e]].push_back(e);
  }

  // ---------------- search ----------------
  std::vector<NbRec> res(NQ);
  std::vector<uint64_t> scanned(NQ, 0);
  auto Emit = [&](size_t q, const TopK& tk, uint64_t sc) {
    NbRec& o = res[q];
    memset(&o, 0, sizeof o);
    o.spos = qspos[q]; o.nk = (uint8_t)tk.n;
    for (int j = 0; j < tk.n; ++j) { o.e[j] = tk.e[j]; o.s[j] = (float)tk.s[j]; }
    scanned[q] = sc;
  };
  if (!ivf) {
    // exact: work items = up to QG queries with the same list from one time chunk; each entry tile is read once
    // per work item and scored against all its queries
    const size_t QB = 1 << 15; const int QG = 128, TL = 256;
    std::vector<std::vector<uint32_t>> items;
    for (size_t c0 = 0; c0 < NQ; c0 += QB) {
      std::vector<std::vector<uint32_t>> byl(lists.size());
      for (size_t q = c0; q < std::min(NQ, c0 + QB); ++q) byl[cond ? qpb[q] : 0].push_back((uint32_t)q);
      for (auto& v : byl) for (size_t i = 0; i < v.size(); i += QG) items.emplace_back(v.begin() + i, v.begin() + std::min(v.size(), i + QG));
    }
    fprintf(stderr, "[%.0fs] %zu work items\n", el(), items.size());
    size_t done = 0;
#pragma omp parallel for schedule(dynamic, 1)
    for (size_t it = 0; it < items.size(); ++it) {
      const auto& qs = items[it];
      const int nq = (int)qs.size();
      std::vector<TopK> tk(nq);
      std::vector<uint64_t> lo(nq), hi(nq);
      __m256i* qa = (__m256i*)aligned_alloc(32, sizeof(__m256i) * 4 * QG);
      __m256i* qx = (__m256i*)aligned_alloc(32, sizeof(__m256i) * 4 * QG);
      std::vector<double> qn(nq); std::vector<float> qnf(nq);
      uint64_t lmin = ~0ull, hmax = 0;
      for (int i = 0; i < nq; ++i) {
        const size_t q = qs[i];
        tk[i].K = K;
        const uint64_t nins = qn_ins[q];
        hi[i] = qenear[q]; lo[i] = nins > N ? nins - N : 0;
        lmin = std::min(lmin, lo[i]); hmax = std::max(hmax, hi[i]);
        for (int v = 0; v < 4; ++v) {
          qx[4 * i + v] = _mm256_loadu_si256((const __m256i*)(&qkey[q * 128] + 32 * v));
          qa[4 * i + v] = _mm256_abs_epi8(qx[4 * i + v]);
        }
        qn[i] = qn2[q] ? 1.0 / sqrt((double)qn2[q]) : 0.0; qnf[i] = (float)qn[i];
      }
      const size_t li = cond ? qpb[qs[0]] : 0;
      const std::vector<uint32_t>& L = lists[li];
      const int8_t* LK = lkey[li].data();
      const float* LI = linv[li].data();
      if (hmax <= lmin) { for (int i = 0; i < nq; ++i) Emit(qs[i], tk[i], 0); free(qa); free(qx); continue; }
      const size_t i0 = std::lower_bound(L.begin(), L.end(), (uint32_t)lmin) - L.begin();
      const size_t i1 = std::lower_bound(L.begin(), L.end(), (uint32_t)hmax) - L.begin();
      std::vector<uint64_t> sc(nq, 0);
      const __m256i one16 = _mm256_set1_epi16(1);
      for (size_t t0 = i0; t0 < i1; t0 += TL) {
        const size_t t1 = std::min(i1, t0 + TL);
        const uint32_t ef = L[t0], el_ = L[t1 - 1];
        for (int i = 0; i < nq; ++i) {
          if (el_ < lo[i] || ef >= hi[i]) continue;
          const bool full = ef >= lo[i] && el_ < hi[i];
          const __m256i a0 = qa[4 * i], a1 = qa[4 * i + 1], a2 = qa[4 * i + 2], a3 = qa[4 * i + 3];
          const __m256i x0 = qx[4 * i], x1 = qx[4 * i + 1], x2 = qx[4 * i + 2], x3 = qx[4 * i + 3];
          size_t j = t0;
          for (; j + 4 <= t1; j += 4) {
            __m256i acc[4];
            for (int u = 0; u < 4; ++u) {
              const int8_t* b = LK + (j + u) * 128;
#ifdef __AVX512VNNI__
              __m256i a = _mm256_dpbusd_epi32(_mm256_setzero_si256(), a0, _mm256_sign_epi8(_mm256_loadu_si256((const __m256i*)b), x0));
              a = _mm256_dpbusd_epi32(a, a1, _mm256_sign_epi8(_mm256_loadu_si256((const __m256i*)(b + 32)), x1));
              a = _mm256_dpbusd_epi32(a, a2, _mm256_sign_epi8(_mm256_loadu_si256((const __m256i*)(b + 64)), x2));
              acc[u] = _mm256_dpbusd_epi32(a, a3, _mm256_sign_epi8(_mm256_loadu_si256((const __m256i*)(b + 96)), x3));
#else
              __m256i s16 = _mm256_maddubs_epi16(a0, _mm256_sign_epi8(_mm256_loadu_si256((const __m256i*)b), x0));
              s16 = _mm256_add_epi16(s16, _mm256_maddubs_epi16(a1, _mm256_sign_epi8(_mm256_loadu_si256((const __m256i*)(b + 32)), x1)));
              s16 = _mm256_add_epi16(s16, _mm256_maddubs_epi16(a2, _mm256_sign_epi8(_mm256_loadu_si256((const __m256i*)(b + 64)), x2)));
              s16 = _mm256_add_epi16(s16, _mm256_maddubs_epi16(a3, _mm256_sign_epi8(_mm256_loadu_si256((const __m256i*)(b + 96)), x3)));
              acc[u] = _mm256_madd_epi16(s16, one16);
#endif
            }
            const __m256i t = _mm256_hadd_epi32(_mm256_hadd_epi32(acc[0], acc[1]), _mm256_hadd_epi32(acc[2], acc[3]));
            alignas(16) int32_t d4[4];
            _mm_store_si128((__m128i*)d4, _mm_add_epi32(_mm256_castsi256_si128(t), _mm256_extracti128_si256(t, 1)));
            for (int u = 0; u < 4; ++u) {
              const uint32_t e = L[j + u];
              if (!full && (e < lo[i] || e >= hi[i])) continue;
              const float sf = (float)d4[u] * qnf[i] * LI[j + u];
              if (tk[i].n == K && sf <= tk[i].thr) continue;
              tk[i].Add(ekn2[e] ? d4[u] * qn[i] / sqrt((double)ekn2[e]) : 0.0, e);
            }
          }
          for (; j < t1; ++j) {
            const uint32_t e = L[j];
            if (!full && (e < lo[i] || e >= hi[i])) continue;
            const int32_t d = Dot8(&qkey[(size_t)qs[i] * 128], &ekey[(size_t)e * 128]);
            const float sf = (float)d * qnf[i] * einv[e];
            if (tk[i].n == K && sf <= tk[i].thr) continue;
            tk[i].Add(ekn2[e] ? d * qn[i] / sqrt((double)ekn2[e]) : 0.0, e);
          }
          sc[i] += t1 - t0;
        }
      }
      for (int i = 0; i < nq; ++i) Emit(qs[i], tk[i], sc[i]);
      free(qa); free(qx);
      size_t dn;
#pragma omp atomic capture
      dn = ++done;
      if (dn % 20000 == 0) fprintf(stderr, "[%.0fs] %zu / %zu items\n", el(), dn, items.size());
    }
  } else {
#pragma omp parallel
    {
      std::vector<std::pair<float, uint32_t>> pre;
#pragma omp for schedule(dynamic, 64)
      for (size_t q = 0; q < NQ; ++q) {
        const int8_t* qk = &qkey[q * 128];
        const double qn = qn2[q] ? 1.0 / sqrt((double)qn2[q]) : 0.0;
        const float qnf = (float)qn;
        const uint64_t nins = qn_ins[q], hi = qenear[q], lo = nins > N ? nins - N : 0;
        TopK tk; tk.K = K;
        uint64_t sc = 0;
        float xq[128]; for (int a = 0; a < 128; ++a) xq[a] = qk[a] * qnf;
        std::vector<std::pair<float, int>> cs(ivf);
        for (int c = 0; c < ivf; ++c) { float s = 0; const float* cc = &cent[(size_t)c * 128]; for (int a = 0; a < 128; ++a) s += cc[a] * xq[a]; cs[c] = {-s, c}; }
        const int np = std::min(nprobe, ivf);
        std::partial_sort(cs.begin(), cs.begin() + np, cs.end());
        const auto& CL = cl[cond ? qpb[q] : 0];
        if (!pq) {
          for (int pi = 0; pi < np; ++pi) {
            const auto& V = CL[cs[pi].second];
            size_t i0 = std::lower_bound(V.begin(), V.end(), (uint32_t)lo) - V.begin();
            size_t i1 = std::lower_bound(V.begin(), V.end(), (uint32_t)hi) - V.begin();
            for (size_t i = i0; i < i1; ++i) {
              const uint32_t e = V[i];
              const int32_t d = Dot8(qk, &ekey[(size_t)e * 128]);
              const float sf = (float)d * qnf * einv[e];
              if (tk.n == K && sf <= tk.thr) continue;
              tk.Add(ekn2[e] ? d * qn / sqrt((double)ekn2[e]) : 0.0, e);
            }
            sc += i1 - i0;
          }
        } else {
          float lut[32][16];
          for (int m = 0; m < 32; ++m) for (int c = 0; c < 16; ++c) { float s = 0; for (int d = 0; d < 4; ++d) s += xq[m * 4 + d] * pqc[(size_t)m * 64 + c * 4 + d]; lut[m][c] = s; }
          pre.clear();
          for (int pi = 0; pi < np; ++pi) {
            const auto& V = CL[cs[pi].second];
            size_t i0 = std::lower_bound(V.begin(), V.end(), (uint32_t)lo) - V.begin();
            size_t i1 = std::lower_bound(V.begin(), V.end(), (uint32_t)hi) - V.begin();
            for (size_t i = i0; i < i1; ++i) {
              const uint32_t e = V[i];
              const uint8_t* cd = &ecode[(size_t)e * 16];
              float s = 0; for (int m = 0; m < 32; ++m) s += lut[m][(cd[m / 2] >> ((m & 1) * 4)) & 15];
              pre.push_back({-s, e});
            }
            sc += i1 - i0;
          }
          const size_t R = std::min<size_t>(rr, pre.size());
          std::partial_sort(pre.begin(), pre.begin() + R, pre.end());
          std::sort(pre.begin(), pre.begin() + R, [](const std::pair<float, uint32_t>& a, const std::pair<float, uint32_t>& b) { return a.second < b.second; });
          for (size_t i = 0; i < R; ++i) {
            const uint32_t e = pre[i].second;
            const int32_t d = Dot8(qk, &ekey[(size_t)e * 128]);
            tk.Add(ekn2[e] ? d * qn / sqrt((double)ekn2[e]) : 0.0, e);
          }
        }
        Emit(q, tk, sc);
      }
    }
  }
  FILE* f = fopen(out.c_str(), "wb");
  fwrite(res.data(), sizeof(NbRec), NQ, f);
  fclose(f);
  double sc = 0; for (auto v : scanned) sc += (double)v;
  fprintf(stderr, "[%.0fs] wrote %zu queries, mean scanned %.0f entries\n", el(), NQ, NQ ? sc / NQ : 0.0);
  FILE* g = fopen((out + ".env").c_str(), "w");
  fprintf(g, "args="); for (int i = 1; i < argc; ++i) fprintf(g, "%s ", argv[i]);
  fprintf(g, "\nentries=%zu\nqueries=%zu\nmean_scanned=%.0f\nseconds=%.1f\nthreads=%d\n", NE, NQ, NQ ? sc / NQ : 0.0, el(), omp_get_max_threads());
  fclose(g);
  return 0;
}
