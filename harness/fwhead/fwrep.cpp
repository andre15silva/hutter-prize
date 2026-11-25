// fwrep: replay of the coder's fast-weight (FW) head (slot 47).
//
// Mirrors fw_apply / fw_head / fw_update of compressor/src/tf1/opt/model_opt.cpp
// (cmix-neif 2.0, after ex-girlfriend 1.0) with the FW47 switches of the slot-47
// build, on rows in the 2048-byte record format of that build's FW47 dump
// (or of a converted GPU capture, harness/fwhead/cap2rec.py):
//   u32 u | u8 y | u8 nnz[4] | 3 pad | f32 pfw_y | f32 pmain_y | f32 x[192] |
//   f32 prior[208] | u16 idx[4][32] | u8 code[4][32] | pad
// The constants (s_un, s_dn[4], plm_w[192], unembed_f32[208*192]) come from the
// dump header, or from a separate params file (same layout) for captures.
//
// Differences to the engine: float summation order (the engine uses 8-lane AVX
// sums), the engine's lazy column steps (arithmetically identical), and the
// int8 x int4 unembedding product, done here as float U_f32 . (q * s_un).
//
// Extra mode for idea 1: --chunk B applies the updates of B consecutive rows
// together at the end of the chunk (every row of the chunk is predicted with the
// dW of the chunk start and its gradient taken there); the RMS statistics, msd and
// kappa still advance row by row.
//
// usage: fwrep --rows R [--params P] [--skip-header] --out lp.f32 [--n N]
//          [--kf --k0 --tau --t0] [--dg] [--dc --dcm] [--chunk B]
//          [--load-state S] [--save-state S] [--warm F]
// prints one JSON line: rows, ce_main, ce_fw, mix (ce, a) over rows >= warm * n.
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

static constexpr int V = 208, D = 192, K = 4, DM = 1024, TOPK = 32, REC = 2048;
static constexpr int HDR = 16 + 4 + 16 + 4 * D + 4 * V * D;

struct Params {
  float s_un, s_dn[K], plm[D];
  std::vector<float> U;  // V x D
};

static void read_params(const unsigned char* p, Params& P) {
  uint32_t hd[4];
  std::memcpy(hd, p, 16);
  if (hd[0] != 0x34375746u || hd[1] != V || hd[2] != D || hd[3] != K) {
    std::fprintf(stderr, "bad header\n");
    std::exit(2);
  }
  std::memcpy(&P.s_un, p + 16, 4);
  std::memcpy(P.s_dn, p + 20, 4 * K);
  std::memcpy(P.plm, p + 36, 4 * D);
  P.U.resize(size_t(V) * D);
  std::memcpy(P.U.data(), p + 36 + 4 * D, 4 * size_t(V) * D);
}

static const unsigned char* map_file(const char* path, size_t& n) {
  int fd = open(path, O_RDONLY);
  if (fd < 0) { std::perror(path); std::exit(2); }
  struct stat st;
  fstat(fd, &st);
  n = size_t(st.st_size);
  void* m = mmap(nullptr, n, PROT_READ, MAP_PRIVATE, fd, 0);
  if (m == MAP_FAILED) { std::perror("mmap"); std::exit(2); }
  madvise(m, n, MADV_SEQUENTIAL);
  close(fd);
  return static_cast<const unsigned char*>(m);
}

struct State {
  std::vector<float> dW;  // K x DM x D
  std::vector<float> v, sq;  // K x DM
  std::vector<int64_t> last;  // K x DM
  float msd[K];
  double sig;
  int64_t t, u;
  State() : dW(size_t(K) * DM * D, 0.f), v(K * DM, 0.f), sq(K * DM, 0.f), last(K * DM, 0), sig(1.0), t(0), u(0) {
    for (auto& m : msd) m = 0.f;
  }
  void save(const char* path) {
    FILE* f = std::fopen(path, "wb");
    // fold the scale before saving
    for (auto& w : dW) w = float(w * sig);
    sig = 1.0;
    std::fwrite(dW.data(), 4, dW.size(), f);
    std::fwrite(v.data(), 4, v.size(), f);
    std::fwrite(sq.data(), 4, sq.size(), f);
    std::fwrite(last.data(), 8, last.size(), f);
    std::fwrite(msd, 4, K, f);
    std::fwrite(&t, 8, 1, f);
    std::fwrite(&u, 8, 1, f);
    std::fclose(f);
  }
  void load(const char* path) {
    FILE* f = std::fopen(path, "rb");
    if (!f) { std::perror(path); std::exit(2); }
    size_t ok = std::fread(dW.data(), 4, dW.size(), f);
    ok += std::fread(v.data(), 4, v.size(), f);
    ok += std::fread(sq.data(), 4, sq.size(), f);
    ok += std::fread(last.data(), 8, last.size(), f);
    ok += std::fread(msd, 4, K, f);
    ok += std::fread(&t, 8, 1, f);
    ok += std::fread(&u, 8, 1, f);
    (void)ok;
    std::fclose(f);
    sig = 1.0;
  }
};

struct Pending {  // one row's update, deferred to the chunk end
  int nnz[K];
  uint16_t idx[K][TOPK];
  float coef[K][TOPK];
  float gx[D];
};

int main(int argc, char** argv) {
  const char *rows_path = nullptr, *params_path = nullptr, *out_path = nullptr, *load_s = nullptr, *save_s = nullptr;
  bool skip_header = false;
  long long nmax = -1;
  double kf = 1500.0e-6, k0 = 6000.0e-6, tau = 8000.0, dg = 0.0, dc = 0.0, warm = 0.0;
  long long t0 = -1;
  int dcm = 0, chunk = 1;
  for (int i = 1; i < argc; i++) {
    std::string a = argv[i];
    auto nx = [&]() { return argv[++i]; };
    if (a == "--rows") rows_path = nx();
    else if (a == "--params") params_path = nx();
    else if (a == "--skip-header") skip_header = true;
    else if (a == "--out") out_path = nx();
    else if (a == "--n") nmax = std::atoll(nx());
    else if (a == "--kf") kf = std::atof(nx());
    else if (a == "--k0") k0 = std::atof(nx());
    else if (a == "--tau") tau = std::atof(nx());
    else if (a == "--t0") t0 = std::atoll(nx());
    else if (a == "--dg") dg = std::atof(nx());
    else if (a == "--dc") dc = std::atof(nx());
    else if (a == "--dcm") dcm = std::atoi(nx());
    else if (a == "--chunk") chunk = std::atoi(nx());
    else if (a == "--load-state") load_s = nx();
    else if (a == "--save-state") save_s = nx();
    else if (a == "--warm") warm = std::atof(nx());
    else { std::fprintf(stderr, "unknown %s\n", a.c_str()); return 2; }
  }
  size_t nb = 0, pb = 0;
  const unsigned char* R = map_file(rows_path, nb);
  Params P;
  size_t off = 0;
  if (params_path) {
    const unsigned char* pp = map_file(params_path, pb);
    read_params(pp, P);
  }
  if (skip_header || !params_path) {
    if (!params_path) read_params(R, P);
    off = HDR;
  }
  long long n = (long long)((nb - off) / REC);
  if (nmax >= 0 && nmax < n) n = nmax;
  State S;
  if (load_s) S.load(load_s);
  if (t0 >= 0) S.t = t0;
  std::vector<float> lpf(n), lpm(n);
  long long chk_n = 0, chk_big = 0;
  double chk_sum = 0, chk_max = 0, chk_ce = 0;
  std::vector<Pending> pend(chunk);
  int npend = 0;
  const float fb = 999000.0e-6f;
  const float* U = P.U.data();
  std::vector<float> Ut(size_t(D) * V);
  for (int o = 0; o < V; o++)
    for (int i = 0; i < D; i++) Ut[size_t(i) * V + o] = U[size_t(o) * D + i];
  auto col = [&](int b, int j) { return S.dW.data() + (size_t(b) * DM + j) * D; };
  auto flush = [&]() {
    for (int q = 0; q < npend; q++) {
      const Pending& pd = pend[q];
      for (int b = 0; b < K; b++)
        for (int k = 0; k < pd.nnz[b]; k++) {
          float* c = col(b, pd.idx[b][k]);
          const float cf = pd.coef[b][k];
          for (int i = 0; i < D; i++) c[i] -= cf * pd.gx[i];
        }
    }
    npend = 0;
  };
  for (long long r = 0; r < n; r++) {
    const unsigned char* rec = R + off + size_t(r) * REC;
    const int y = rec[4];
    int nnz[K];
    for (int b = 0; b < K; b++) nnz[b] = rec[5 + b];
    float pm, pe;
    std::memcpy(&pm, rec + 16, 4);
    std::memcpy(&pe, rec + 12, 4);
    const float* x = reinterpret_cast<const float*>(rec + 20);
    const float* prior = reinterpret_cast<const float*>(rec + 20 + 4 * D);
    const uint16_t* idx = reinterpret_cast<const uint16_t*>(rec + 20 + 4 * D + 4 * V);
    const uint8_t* code = rec + 20 + 4 * D + 4 * V + 2 * K * TOPK;
    float h[K][TOPK];
    float dx[D] = {};
    for (int b = 0; b < K; b++) {
      for (int k = 0; k < nnz[b]; k++) {
        const int j = idx[b * TOPK + k];
        h[b][k] = float(code[b * TOPK + k]) * P.s_dn[b];
        float* c = col(b, j);
        if (dcm) {
          double f;
          if (dcm == 1) {
            const int64_t e = S.u - S.last[b * DM + j];
            const double rr = S.msd[b] > 0.f ? std::sqrt(double(S.v[b * DM + j])) / double(S.msd[b]) : 1.0;
            const double base = std::max(0.0, 1.0 - dc * rr);
            f = e > 0 ? std::exp(double(e) * std::log(std::max(base, 1e-300))) : 1.0;
          } else {
            f = 1.0 - dc;
          }
          S.last[b * DM + j] = S.u;
          const float ff = float(f);
          for (int i = 0; i < D; i++) c[i] *= ff;
        }
        const float hk = h[b][k];
        for (int i = 0; i < D; i++) dx[i] += c[i] * hk;
      }
    }
    // head
    float x2[D], xn[D];
    const float sg = float(S.sig);
    float ss = 0.f;
    for (int i = 0; i < D; i++) {
      x2[i] = dg != 0.0 ? x[i] + sg * dx[i] : x[i] + dx[i];
      ss += x2[i] * x2[i];
    }
    const float den = std::sqrt(ss / float(D) + 1.1920928955078125e-07f);
    float sx = 0.f, sn = 0.f;
    for (int i = 0; i < D; i++) {
      xn[i] = x2[i] / den;
      sx += x2[i] * x2[i];
      sn += xn[i] * xn[i];
    }
    const float denom = sx > 0.f ? std::sqrt(sn / sx) : 0.f;
    float xq[D];
    for (int i = 0; i < D; i++) {
      float q = xn[i] / P.s_un;
      q = std::fmin(std::fmax(q, -128.f), 127.f);
      xq[i] = std::nearbyintf(q) * P.s_un;
    }
    float raw[V], tc[V], lg[V];
    for (int o = 0; o < V; o++) {
      const float* uo = U + size_t(o) * D;
      float a = 0.f;
      for (int i = 0; i < D; i++) a += uo[i] * xq[i];
      raw[o] = a;
    }
    float hdot = 0.f;
    for (int i = 0; i < D; i++) hdot += P.plm[i] * xn[i];
    const float z = hdot + 0.5413248546129181f;
    const float w = std::log1p(std::exp(-std::fabs(z))) + std::fmax(z, 0.f);
    float cm = 0.f, cc[V];
    for (int o = 0; o < V; o++) {
      cc[o] = std::fmax(std::log(std::fmax(prior[o], 1.17549435e-38f)), -12.f);
      cm += cc[o];
    }
    cm /= float(V);
    float mx = -1e30f;
    for (int o = 0; o < V; o++) {
      tc[o] = std::tanh(raw[o] / 15.f);
      lg[o] = 15.f * tc[o] + w * (cc[o] - cm);
      mx = std::fmax(mx, lg[o]);
    }
    double se = 0.0;
    float p[V];
    for (int o = 0; o < V; o++) {
      p[o] = std::exp(lg[o] - mx);
      se += p[o];
    }
    for (int o = 0; o < V; o++) p[o] = float(p[o] / se);
    lpf[r] = std::log(std::fmax(p[y], 1e-30f));
    if (pe > 0.f) {   // the engine's own p_fw[y] (FW47 dump): replay check
      const double d = std::fabs(double(lpf[r]) - std::log(double(pe)));
      chk_n++; chk_sum += d; if (d > chk_max) chk_max = d;
      chk_ce -= std::log(double(pe));
      if (d > 1e-3) chk_big++;
    }
    lpm[r] = std::log(std::fmax(pm, 1e-30f));
    // update
    float dl[V];
    for (int o = 0; o < V; o++) dl[o] = (p[o] - (o == y ? 1.f : 0.f)) * (1.f - tc[o] * tc[o]);
    float gxn[D];
    for (int i = 0; i < D; i++) {
      const float* ui = Ut.data() + size_t(i) * V;
      float a = 0.f;
      for (int o = 0; o < V; o++) a += ui[o] * dl[o];
      gxn[i] = a;
    }
    float m = 0.f;
    for (int i = 0; i < D; i++) m += gxn[i] * xn[i];
    m *= 1.f / float(D);
    Pending& pd = pend[npend];
    for (int i = 0; i < D; i++) pd.gx[i] = denom * (gxn[i] - xn[i] * m);
    const bool neu = S.t % 16 == 0;
    for (int b = 0; b < K; b++) {
      float* vb = S.v.data() + b * DM;
      for (int i = 0; i < DM; i++) vb[i] *= fb;
      for (int k = 0; k < nnz[b]; k++) vb[idx[b * TOPK + k]] += (1.f - fb) * h[b][k] * h[b][k];
      if (neu) {
        float* sb = S.sq.data() + b * DM;
        float sm = 0.f;
        for (int i = 0; i < DM; i++) { sb[i] = std::sqrt(vb[i]); sm += sb[i]; }
        S.msd[b] = sm / float(DM);
      }
    }
    const double kap = kf + (k0 - kf) / (1.0 + double(S.t) / tau);
    S.t++;
    S.u++;
    float hsh = 0.f, sh[K][TOPK];
    for (int b = 0; b < K; b++)
      for (int k = 0; k < nnz[b]; k++) {
        const float sk = S.msd[b] / (std::sqrt(S.v[b * DM + idx[b * TOPK + k]]) + 1e-3f * S.msd[b] + 1e-12f);
        sh[b][k] = sk * h[b][k];
        hsh += h[b][k] * sh[b][k];
      }
    float step = float(kap) / (1.f + hsh);
    if (dg != 0.0) {
      S.sig *= (1.0 - dg);
      step = float(double(step) / S.sig);
    }
    for (int b = 0; b < K; b++) {
      pd.nnz[b] = nnz[b];
      for (int k = 0; k < nnz[b]; k++) {
        pd.idx[b][k] = idx[b * TOPK + k];
        pd.coef[b][k] = step * sh[b][k];
      }
    }
    npend++;
    if (npend == chunk) flush();
    if (dg != 0.0 && S.sig < 1e-4) {
      flush();
      const float s2 = float(S.sig);
      for (auto& v : S.dW) v *= s2;
      S.sig = 1.0;
    }
  }
  flush();
  if (out_path) {
    FILE* f = std::fopen(out_path, "wb");
    std::fwrite(lpf.data(), 4, lpf.size(), f);
    std::fclose(f);
  }
  if (save_s) S.save(save_s);
  // summary over rows >= w0: CE in bits/token and the best static linear mixture
  const long long w0 = (long long)(warm * double(n));
  const long long m = n - w0;
  double cf = 0, cmn = 0;
  for (long long r = w0; r < n; r++) { cf -= lpf[r]; cmn -= lpm[r]; }
  auto mixce = [&](double a) {
    double c = 0;
    for (long long r = w0; r < n; r++) c -= std::log(a * std::exp(double(lpm[r])) + (1 - a) * std::exp(double(lpf[r])));
    return c / double(m) / std::log(2.0);
  };
  double lo = 0.0, hi = 1.0;
  for (int it = 0; it < 40; it++) {
    const double a1 = lo + (hi - lo) / 3, a2 = hi - (hi - lo) / 3;
    if (mixce(a1) < mixce(a2)) hi = a2; else lo = a1;
  }
  const double a = 0.5 * (lo + hi);
  double cf_all = 0;
  for (long long r = 0; r < n; r++) cf_all -= lpf[r];
  std::printf("{\"rows\": %lld, \"warm_rows\": %lld, \"ce_main\": %.7f, \"ce_fw\": %.7f, \"mix_ce\": %.7f, \"mix_a\": %.5f, "
              "\"chk_n\": %lld, \"chk_mean_abs_dlnp\": %.3e, \"chk_max\": %.3e, \"chk_n_gt_1e-3\": %lld, "
              "\"chk_ce_engine_all\": %.7f, \"ce_fw_replay_all\": %.7f}\n",
              n, w0, cmn / m / std::log(2.0), cf / m / std::log(2.0), mixce(a), a, chk_n,
              chk_n ? chk_sum / chk_n : 0.0, chk_max, chk_big, chk_n ? chk_ce / chk_n / std::log(2.0) : 0.0,
              cf_all / n / std::log(2.0));
  return 0;
}
