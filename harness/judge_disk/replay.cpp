// Slot 101: PPMd-only replay of the slot 80 candidate's paged PPMd model (judge-disk timing risk, J092).
// Built by build.sh from a patched COPY of the candidate's models/ppmd.cpp + models/ppmd_page.cpp
// (c94d7a2 = the leader's paging code byte for byte). Drives the model over the coder stream as
// PPMD::ByteUpdate does (MetaSchnitt, ZeileSchnitt, UpdateByte, PrepareByte; Waermen at the end of
// the dictionary article), with
//   * the frame pool on a fixed schedule (candidate, or candidate + 1.06 GiB = leader), resized with
//     the pager's own dyn_setze() in 64 MiB steps, in place of the statm-driven control;
//   * anonymous ballast that keeps the process RSS at RP_RSS_KIB (the real runs sit at the clamp);
//   * a growing temp file standing in for the link-context copy of the coder stream;
//   * mincore() before every pread (replay_hooks.h).
// Environment: RP_STREAM, RP_STOP (bytes, 0 = all), RP_SCHED (cand|leader), RP_RSS_KIB,
//   RP_META_POS, RP_ZEILE_POS, RP_WARM_POS (stream offsets of the three events, -1 = never),
//   RP_REPORT_MB, RP_SLEEP_US (replay_hooks.h), RP_END_MIB (candidate pool at the stream end).
#include "models/ppmd.cpp"
// The PPMD wrapper class is compiled but never used: ByteModel stubs. CodeWord is the candidate's own,
// copied from preprocess/dictionary.cpp by build.sh (the prewarm material needs it).
ByteModel::ByteModel(const std::vector<bool>& v) : vocab_(v) { abort(); }
std::valarray<float>& ByteModel::Predict() { abort(); }
void ByteModel::Perceive(int) { abort(); }
void ByteModel::ByteUpdate() { abort(); }
namespace preprocessor {
#include "codeword.inc"
}
#include <sys/resource.h>
#include <vector>
#include <string>

namespace {
long long envll(const char* k, long long d) { const char* s = getenv(k); return s ? atoll(s) : d; }
double envd(const char* k, double d) { const char* s = getenv(k); return s ? atof(s) : d; }

// Candidate pool in MiB against the stream offset in MB, from slot 42's measurement of the same
// build configuration (b5h, memfd mapping every 10 min, docs/notes/42-eg2-port.md): 1,088 MiB at
// 25 MB, 960 at 53, 832 from 74 to 142, 768 at 148; after that a linear decline to RP_END_MIB at
// the end of the stream (slot 42 projected 0.45-0.6 GiB). The leader runs 1,088 MiB higher.
double cand_pool_mib(double mb, double end_mib, double end_mb) {
  static const double X[] = {0, 25, 53, 74, 142, 148};
  static const double Y[] = {1088, 1088, 960, 832, 832, 768};
  if (mb >= 148) return 768 + (end_mib - 768) * (mb - 148) / (end_mb - 148);
  for (int i = 1; i < 6; ++i)
    if (mb <= X[i]) return Y[i - 1] + (Y[i] - Y[i - 1]) * (mb - X[i - 1]) / (X[i] - X[i - 1]);
  return 768;
}

unsigned long long rss_kib() {
  FILE* f = fopen("/proc/self/statm", "r");
  unsigned long long a = 0, r = 0;
  if (f) { if (fscanf(f, "%llu %llu", &a, &r) != 2) r = 0; fclose(f); }
  return r * 4;
}

unsigned char* g_ballast = nullptr;
unsigned long long g_ballast_len = 24ULL << 30, g_ballast_touched = 0;
void ballast_fill(unsigned long long target_kib) {
  unsigned long long r = rss_kib();
  while (r + 1024 < target_kib && g_ballast_touched < g_ballast_len) {
    unsigned long long step = (target_kib - r) << 10;
    if (step > (256ULL << 20)) step = 256ULL << 20;
    step &= ~4095ULL;
    if (step == 0) break;
    for (unsigned long long o = 0; o < step; o += 4096) g_ballast[g_ballast_touched + o] = 1;
    g_ballast_touched += step;
    r = rss_kib();
  }
}
}  // namespace

int main() {
  const char* stream_path = getenv("RP_STREAM");
  if (!stream_path) { fprintf(stderr, "RP_STREAM?\n"); return 2; }
  FILE* in = fopen(stream_path, "rb");
  if (!in) { perror("stream"); return 2; }
  fseek(in, 0, SEEK_END);
  const long long total = ftell(in);
  fseek(in, 0, SEEK_SET);
  long long stop = envll("RP_STOP", 0);
  if (stop <= 0 || stop > total) stop = total;
  const std::string sched = getenv("RP_SCHED") ? getenv("RP_SCHED") : "cand";
  const double lead_add = sched == "leader" ? 1088.0 : 0.0;
  const double end_mib = envd("RP_END_MIB", 512);
  const unsigned long long rss_target = (unsigned long long)envll("RP_RSS_KIB", 10240000);
  const long long meta_pos = envll("RP_META_POS", -1), zeile_pos = envll("RP_ZEILE_POS", -1),
                  warm_pos = envll("RP_WARM_POS", -1);
  const long long report = envll("RP_REPORT_MB", 8) << 20;
  const double total_mb = total / 1e6;

  g_ballast = (unsigned char*)mmap(nullptr, g_ballast_len, PROT_READ | PROT_WRITE,
                                   MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
  if (g_ballast == MAP_FAILED) { perror("ballast"); return 2; }
  madvise(g_ballast, g_ballast_len, MADV_NOHUGEPAGE);
  FILE* link = tmpfile();   // stand-in for the link-context copy (0.50 GB at the end of 0.797 GB)
  if (!link) { perror("tmpfile"); return 2; }

  static PPMD::ppmd_Model M;   // as PPMD::PPMD: Init(25, 14000, 1, 0)
  if (M.Init(25, 14000, 1, 0)) { fprintf(stderr, "init failed\n"); return 2; }
  rp::map_file(ppmd_page::V.fd, ppmd_page::V.heapgr);
  ppmd_page::V.dyn_aus = 1;   // the schedule below replaces the statm control

  auto pool_frames = [&](long long pos) {
    double mib = cand_pool_mib(pos / 1e6, end_mib, total_mb) + lead_add;
    unsigned long long st = (unsigned long long)(mib / 64.0) * 64ULL;   // 64 MiB steps as DYN_STUFE_MIB
    if (st < 64) st = 64;
    return st << 8;   // frames of 4 KiB
  };
  const unsigned long long t0 = rp::now_ns();
  unsigned long long resizes = 0;
  auto line = [&](long long pos, const char* tag) {
    rusage u; getrusage(RUSAGE_SELF, &u);
    printf("%s pos=%lld wall=%.1f user=%.1f sys=%.1f volcs=%ld invcs=%ld inblk=%ld oublk=%ld majflt=%ld "
           "preads=%llu misses=%llu ms_hit=%.0f ms_miss=%.0f ms_sleep=%.0f pwrites=%llu ms_pwrite=%.0f "
           "pool_mib=%llu rss_mib=%llu ballast_mib=%llu holes=%llu resizes=%llu used_mib=%.0f",
           tag, pos, (rp::now_ns() - t0) / 1e9, u.ru_utime.tv_sec + u.ru_utime.tv_usec / 1e6,
           u.ru_stime.tv_sec + u.ru_stime.tv_usec / 1e6, u.ru_nvcsw, u.ru_nivcsw, u.ru_inblock,
           u.ru_oublock, u.ru_majflt, rp::Z.preads, rp::Z.misses, rp::Z.ns_hit / 1e6, rp::Z.ns_miss / 1e6,
           rp::Z.ns_sleep / 1e6, rp::Z.pwrites, rp::Z.ns_pwrite / 1e6,
           (ppmd_page::V.rahmen * 4096ULL) >> 20, rss_kib() >> 10, g_ballast_touched >> 20,
           ppmd_page::V.loecher, resizes, M.GetUsedMemory() / 1048576.0);
    printf(" hist_miss_us_log2=");
    for (int b = 0; b < 16; ++b) printf("%s%llu", b ? "," : "", rp::Z.hist_miss[b]);
    printf("\n");
    fflush(stdout);
  };

  std::vector<unsigned char> buf(1 << 20);
  long long pos = 0, next_report = report;
  unsigned long long counter = 0;
  while (pos < stop) {
    const size_t want = (size_t)std::min<long long>((long long)buf.size(), stop - pos);
    const size_t got = fread(buf.data(), 1, want, in);
    if (got == 0) break;
    // once per MiB of stream: pool schedule, then ballast up to the RSS target
    const unsigned long long nf = pool_frames(pos);
    if (nf != ppmd_page::V.rahmen) {
      if (ppmd_page::dyn_setze(nf) != 0) { fprintf(stderr, "resize failed\n"); return 3; }
      ++resizes;
    }
    ballast_fill(rss_target);
    fwrite(buf.data(), 1, got * 5 / 8, link);
    for (size_t i = 0; i < got; ++i, ++pos) {
      if (pos == meta_pos) ppmd_meta::block_fertig = true;
      if (pos == zeile_pos) ppmd_meta::zeile_fertig = true;
      if (pos == warm_pos) M.DictcodeFutter(2);   // PPMD::Waermen
      ++counter;   // PPMD::ByteUpdate
      M.MetaSchnitt(counter);
      M.ZeileSchnitt();
      M.ppmd_UpdateByte(buf[i]);
      M.ppmd_PrepareByte();
    }
    if (pos >= next_report) { line(pos, "R"); next_report += report; }
  }
  line(pos, "END");
  return 0;
}
