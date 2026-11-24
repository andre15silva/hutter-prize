#!/bin/bash
#SBATCH -J hp-46-unit
#SBATCH -p berzelius-cpu
#SBATCH -n 1
#SBATCH -c 2
#SBATCH -t 00:30:00
#SBATCH -o /proj/assert-berzelius/users/x_andaf/hutter-prize-work/runs/46-mixed/logs/%x-%j.out
# Slot 46 unit tests of the wide (+-15) engine path, from the committed source of REV:
#   1. kernels: qdense arenas with |q| <= 15 and <= 7, every dense entry point (qgemv_i32/f32/add,
#      qgemm, relu2q, quant_bias, single row and n rows) against a scalar exact reference, and the
#      wide kernels forced on narrow arenas against the narrow kernels (bitwise)
#   2. loader: WeightsFile::load_compressed of each CONTAINER (built with -DFX_WDUMP and its
#      fingerprint) dumps the decoded tensors in FX2TFW01 layout; cmp against the Python reader's raw.bin
#   3. arena build: OptModel::load of each container; prints which dense sites run wide
#
#   sbatch -A $HP_ACCOUNT --export=ALL,REV=<rev>,PAIRS="<c1>:<raw1> <c2>:<raw2>" harness/slurm/46-unit.sbatch
set -euo pipefail
source "${HP_REPO:-/proj/assert-berzelius/users/x_andaf/hutter-prize}/harness/env.sh"
: "${REV:?}" "${PAIRS:?}"
SRC="${SRC:-$HP_WORK/wt/46}"
BT="/scratch/local/hp46-unit-$SLURM_JOB_ID"; mkdir -p "$BT/src"
git -C "$SRC" archive "$(git -C "$SRC" rev-parse "$REV")" compressor/src | tar x -C "$BT/src"
echo "rev=$(git -C "$SRC" rev-parse "$REV")"
S="$BT/src/compressor/src"
APP=(apptainer exec --cleanenv --no-home -B /proj -B "$BT" --pwd "$BT" "$HP_SIF")
FL="-O2 -std=c++17 -march=x86-64-v3 -mtune=znver2 -mrecip=none -ffp-model=precise -ffp-contract=off -fno-math-errno -fno-exceptions -fno-rtti -DNDEBUG -Wno-unused-variable"

cat > "$BT/kt.cpp" <<'EOF'
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cstdint>
#include <chrono>
#include <random>
#include <vector>
#include "tf1/opt/qmat_dense.h"
using namespace fx2::opt;
static int fails = 0;
#define CHECK(c, ...) do { if (!(c)) { if (fails++ < 20) { std::printf("FAIL: " __VA_ARGS__); std::printf("\n"); } } } while (0)
static uint8_t* amem(size_t n) { void* p = nullptr; if (posix_memalign(&p, 64, n + QMAT_TAIL_SLACK)) std::abort(); std::memset(p, 0, n + QMAT_TAIL_SLACK); return (uint8_t*)p; }

// one case: d_out x d_in, weights in [-qm, qm] (extreme: all +-qm), n activation rows
static void run_case(std::mt19937& rng, int d_out, int d_in, int qm, int mode, bool expect_wide) {
  const int n = 5, stride = qmat_round_up(d_in, 32);
  std::vector<int8_t> q(size_t(d_out) * d_in);
  std::vector<float> fold(d_out);
  for (auto& v : q) v = int8_t(mode == 1 ? qm : mode == 2 ? -qm : int(rng() % (2 * qm + 1)) - qm);
  for (auto& f : fold) f = std::ldexp(float(int(rng() % 2001) - 1000), -17);
  uint8_t* arena = amem(qdense_bytes(d_out, d_in));
  QDense m = qdense_build(arena, q.data(), fold.data(), d_out, d_in, true);
  CHECK(m.wide == (expect_wide ? 1 : 0), "wide flag %d d_out %d d_in %d qm %d", m.wide, d_out, d_in, qm);
  const ptrdiff_t AS = 1024;   // activation row stride (bytes), 32-aligned
  uint8_t* act = amem(AS * n);
  for (int j = 0; j < n; j++)
    for (int i = 0; i < d_in; i++) act[j * AS + i] = uint8_t(mode && j == 0 ? 255 : mode && j == 1 ? 0 : rng() % 256);
  std::vector<int64_t> ref(size_t(n) * m.rows_padded, 0);
  for (int j = 0; j < n; j++)
    for (int o = 0; o < d_out; o++) {
      int64_t s = 0;
      for (int i = 0; i < d_in; i++) s += int64_t(int(act[j * AS + i]) - 128) * q[size_t(o) * d_in + i];
      ref[size_t(j) * m.rows_padded + o] = s;
    }
  QDense alt = m;          // the other kernel family on the same arena
  alt.wide = 1 - m.wide;
  const bool alt_exact = !m.wide || d_in == 64;   // narrow kernel on a wide 192 arena may overflow
  int alt_diff = 0;
  std::vector<int32_t> oi(m.rows_padded + 8);
  std::vector<float> of(m.rows_padded + 8), of2(m.rows_padded + 8), og(size_t(n) * 1024);
  for (int j = 0; j < n; j++) {
    qgemv_i32(m, act + j * AS, oi.data());
    for (int o = 0; o < d_out; o++)
      CHECK(oi[o] == ref[size_t(j) * m.rows_padded + o], "i32 d_out %d d_in %d qm %d j %d o %d: %d vs %lld", d_out, d_in, qm, j, o, oi[o], (long long)ref[size_t(j) * m.rows_padded + o]);
    qgemv_f32(m, act + j * AS, of.data());
    for (int o = 0; o < d_out; o++) {
      const float r = float(int32_t(ref[size_t(j) * m.rows_padded + o])) * fold[o];
      CHECK(std::memcmp(&of[o], &r, 4) == 0, "f32 d_out %d d_in %d o %d", d_out, d_in, o);
    }
    qgemv_f32(alt, act + j * AS, of2.data());
    alt_diff += std::memcmp(of.data(), of2.data(), 4 * d_out) != 0;
    std::vector<float> oa(of.begin(), of.end()), ob(of.begin(), of.end());
    qgemv_add(m, act + j * AS, oa.data());
    for (int o = 0; o < d_out; o++) { const float r = of[o] + of[o]; CHECK(std::memcmp(&oa[o], &r, 4) == 0, "add o %d", o); }
  }
  if (alt_exact) CHECK(alt_diff == 0, "forced %s kernel differs (d_out %d d_in %d qm %d)", alt.wide ? "wide" : "narrow", d_out, d_in, qm);
  // n rows (qgemm) == single rows
  qgemm(m, act, AS, og.data(), 4096, n, false);
  for (int j = 0; j < n; j++) {
    qgemv_f32(m, act + j * AS, of.data());
    CHECK(std::memcmp(og.data() + j * 1024, of.data(), 4 * d_out) == 0, "qgemm row %d d_out %d d_in %d qm %d", j, d_out, d_in, qm);
  }
  if (d_in == 192) {
    // relu2q / quant_bias: single and n rows, against the scalar phase 2 on the exact y
    const float s_next = 0.37f;
    std::vector<uint8_t> qo(1024 + 64), qo2(1024 + 64);
    std::vector<uint16_t> idx(1024 + 64);
    for (int j = 0; j < n; j++) {
      int nnz = qgemv_relu2q(m, act + j * AS, s_next, qo.data(), idx.data());
      int nz = 0;
      for (int o = 0; o < m.rows_padded; o++) {
        const float y = o < d_out ? float(int32_t(ref[size_t(j) * m.rows_padded + o])) * fold[o] : 0.0f;
        const float y0 = y > 0.0f ? y : 0.0f;
        float t = (y0 * y0) / s_next;
        t = t < 127.0f ? t : 127.0f;
        const int qq = int(std::nearbyintf(t));
        CHECK(qo[o] == qq, "relu2q o %d: %d vs %d", o, qo[o], qq);
        if (qq) { CHECK(nz < nnz && idx[nz] == o, "relu2q idx %d", o); nz++; }
      }
      CHECK(nz == nnz, "relu2q nnz %d vs %d", nnz, nz);
      qgemv_quant_bias(m, act + j * AS, s_next, qo2.data());
      for (int o = 0; o < m.rows_padded; o++) {
        const float y = o < d_out ? float(int32_t(ref[size_t(j) * m.rows_padded + o])) * fold[o] : 0.0f;
        float t = y / s_next;
        t = t > -128.0f ? t : -128.0f;
        t = t < 127.0f ? t : 127.0f;
        const int qq = int(std::nearbyintf(t)) + 128;
        CHECK(qo2[o] == qq, "quant_bias o %d: %d vs %d", o, qo2[o], qq);
      }
    }
    const ptrdiff_t QS = 4096;   // output row stride (bytes) of q, idx and nnz
    std::vector<uint8_t> qn(size_t(n) * QS + 64), qb(size_t(n) * QS + 64);
    std::vector<uint16_t> in(size_t(n) * QS / 2 + 64);
    std::vector<int> nn(size_t(n) * QS / 4);
    qgemm_relu2q(m, act, AS, s_next, qn.data(), in.data(), nn.data(), QS, n);
    qgemm_quant_bias(m, act, AS, s_next, qb.data(), QS, n);
    for (int j = 0; j < n; j++) {
      int nnz = qgemv_relu2q(m, act + j * AS, s_next, qo.data(), idx.data());
      qgemv_quant_bias(m, act + j * AS, s_next, qo2.data());
      CHECK(std::memcmp(qn.data() + j * QS, qo.data(), m.rows_padded) == 0, "qgemm_relu2q row %d", j);
      CHECK(nn[j * QS / 4] == nnz, "qgemm_relu2q nnz row %d", j);
      CHECK(std::memcmp(in.data() + j * QS / 2, idx.data(), 2 * nnz) == 0, "qgemm_relu2q idx row %d", j);
      CHECK(std::memcmp(qb.data() + j * QS, qo2.data(), m.rows_padded) == 0, "qgemm_quant_bias row %d", j);
    }
  }
  std::printf("case d_out %4d d_in %3d qmax %2d mode %d: wide %d, forced-%s kernel %s\n", d_out, d_in, qm, mode, m.wide,
              alt.wide ? "wide" : "narrow", alt_diff ? "DIFFERS (expected only for narrow-on-wide)" : "identical");
  std::free(arena);
  std::free(act);
}

int main() {
  std::mt19937 rng(46);
  const int shapes[][2] = {{192, 192}, {64, 192}, {205, 192}, {1024, 192}, {768, 192}, {192, 64}};
  for (auto& sh : shapes)
    for (int qm : {7, 15, 8, 3})
      for (int mode = 0; mode < 3; mode++) run_case(rng, sh[0], sh[1], qm, mode, qm > 7);
  std::printf(fails ? "KERNELS: %d FAILURES\n" : "KERNELS: ALL EXACT\n", fails);
  // speed of the single-row kernel, narrow vs wide, on one L1/L2-resident arena (best of 5 x 20000 calls)
  for (int d_out : {64, 192, 205}) {
    std::vector<int8_t> q(size_t(d_out) * 192);
    std::vector<float> fold(d_out, 1.0f);
    for (auto& v : q) v = int8_t(int(rng() % 15) - 7);
    uint8_t* arena = amem(qdense_bytes(d_out, 192));
    QDense m = qdense_build(arena, q.data(), fold.data(), d_out, 192, true);
    uint8_t* act = amem(256);
    for (int i = 0; i < 192; i++) act[i] = uint8_t(rng());
    std::vector<float> out(1024);
    double best[2] = {1e30, 1e30};
    for (int rep = 0; rep < 5; rep++)
      for (int w = 0; w < 2; w++) {
        m.wide = w;
        const auto t0 = std::chrono::steady_clock::now();
        for (int it = 0; it < 20000; it++) { qgemv_f32(m, act, out.data()); act[it & 127] ^= uint8_t(out[it & 7] > 0); }
        const double ns = std::chrono::duration<double, std::nano>(std::chrono::steady_clock::now() - t0).count() / 20000;
        if (ns < best[w]) best[w] = ns;
      }
    std::printf("speed qgemv_f32 %dx192: narrow %.1f ns, wide %.1f ns per call (x%.2f)\n", d_out, best[0], best[1], best[1] / best[0]);
    std::free(arena);
    std::free(act);
  }
  return fails != 0;
}
EOF

cat > "$BT/ld.cpp" <<'EOF'
#include <cstdio>
#include <cstdlib>
#include <new>
#include "tf1/opt/arena_build.h"
using namespace fx2::opt;
int main(int argc, char** argv) {
  OptModel* M = new (std::calloc(1, sizeof(OptModel))) OptModel;
  M->load(argv[1]);   // FX_WDUMP in the environment: the loader writes the decoded tensors
  int nw = 0;
  auto site = [&](const char* nm, int l, const QDense& m) { if (m.wide) { std::printf("wide site: %s layer %d\n", nm, l); nw++; } };
  for (int l = 0; l < OptModel::NL; l++) {
    if (OptModel::KIMI_L[l]) {
      const KimiArenas& K = M->kimi[M->layer2kimi[l]];
      site("qp", l, K.qp.m); site("kp", l, K.kp.m); site("vp", l, K.vp.m); site("op", l, K.op.m);
      site("fg_up", l, K.fg_up.m); site("fg_down", l, K.fg_down.m); site("og_up", l, K.og_up.m); site("og_down", l, K.og_down.m);
    } else {
      const VanArenas& V = M->van[M->layer2van[l]];
      site("qp", l, V.qp.m); site("kp", l, V.kp.m); site("vp", l, V.vp.m); site("op", l, V.op.m);
    }
    site("mlp.up", l, M->mlp[l].up.m);
  }
  site("unembed", -1, M->unembed.m);
  std::printf("dense sites wide: %d; stream_bytes %zu\n", nw, M->stream_bytes);
  return 0;
}
EOF

fnv() { python3 -I -c '
import sys
h = 14695981039346656037
for b in open(sys.argv[1], "rb").read():
    h = ((h ^ b) * 1099511628211) & 0xFFFFFFFFFFFFFFFF
print("0x%016xULL" % h)' "$1"; }

echo "=== 1. kernels"
"${APP[@]}" clang++-18 $FL -I"$S" "$BT/kt.cpp" "$S/tf1/opt/qmat_dense.cpp" -o "$BT/kt"
"${APP[@]}" "$BT/kt"

RC=0
k=0
for P in $PAIRS; do
  C="${P%%:*}"; R="${P#*:}"; k=$((k + 1))
  echo "=== 2./3. container $k: $C"
  F=$(fnv "$C"); echo "fnv=$F"
  "${APP[@]}" clang++-18 $FL -DFX_WDUMP -DFX_WEIGHTS_FNV=$F -I"$S" -I"$S/tf1" "$BT/ld.cpp" \
    "$S/tf1/opt/arena_build.cpp" "$S/tf1/opt/qmat_dense.cpp" "$S/tf1/opt/qmat_sparse.cpp" \
    "$S/tf1/weights_io_compressed.cpp" -o "$BT/ld$k"
  /usr/bin/time -f "load: %e s, %M KB" "${APP[@]}" env FX_WDUMP="$BT/dump$k.bin" "$BT/ld$k" "$C"
  sha256sum "$BT/dump$k.bin" "$R"
  if cmp "$BT/dump$k.bin" "$R"; then echo "DECODE IDENTICAL to $R"; else echo "DECODE DIFFERENT"; RC=1; fi
done
rm -rf "$BT"
exit $RC
