// Slot 101 (judge-disk replay): hooks patched into a COPY of the candidate's ppmd_page.cpp.
// Counts page-cache misses of the PPMd pager's preads with mincore() on a read-only mapping of
// ppm.page, times every pread/pwrite, and optionally sleeps per true miss (emulated slow disk).
#ifndef REPLAY_HOOKS_H_
#define REPLAY_HOOKS_H_
#include <sys/mman.h>
#include <time.h>
#include <unistd.h>
#include <stdlib.h>
namespace rp {
struct Zaehler {
  unsigned long long preads = 0, misses = 0, pwrites = 0;
  unsigned long long ns_hit = 0, ns_miss = 0, ns_pwrite = 0, ns_sleep = 0;
  unsigned long long hist_miss[16] = {0};   // pread time of true misses, log2 buckets from 1 us
};
inline Zaehler Z;
inline unsigned char* g_map = nullptr;   // PROT_READ MAP_SHARED mapping of ppm.page (never touched)
inline long g_sleep_ns = 0;              // RP_SLEEP_US * 1000
inline unsigned long long now_ns() {
  timespec t; clock_gettime(CLOCK_MONOTONIC, &t);
  return (unsigned long long)t.tv_sec * 1000000000ULL + (unsigned long long)t.tv_nsec;
}
inline void map_file(int fd, unsigned long long len) {
  void* m = mmap(nullptr, len, PROT_READ, MAP_SHARED, fd, 0);
  if (m == MAP_FAILED) { perror("rp: mmap ppm.page"); abort(); }
  g_map = (unsigned char*)m;
  const char* s = getenv("RP_SLEEP_US");
  g_sleep_ns = s ? (long)(atof(s) * 1000.0) : 0;
}
inline ssize_t pread_page(int fd, unsigned char* buf, unsigned long long page) {
  unsigned char v = 1;
  if (g_map && mincore(g_map + (page << 12), 4096, &v) != 0) { perror("rp: mincore"); abort(); }
  const bool hit = v & 1;
  const unsigned long long t0 = now_ns();
  const ssize_t n = pread(fd, buf, 4096, (off_t)(page << 12));
  const unsigned long long dt = now_ns() - t0;
  ++Z.preads;
  if (hit) {
    Z.ns_hit += dt;
  } else {
    ++Z.misses; Z.ns_miss += dt;
    unsigned b = 0; unsigned long long us = dt / 1000; while (us > 1 && b < 15) { us >>= 1; ++b; }
    ++Z.hist_miss[b];
    if (g_sleep_ns) {
      timespec r = {0, g_sleep_ns};
      const unsigned long long s0 = now_ns();
      nanosleep(&r, nullptr);
      Z.ns_sleep += now_ns() - s0;
    }
  }
  return n;
}
inline ssize_t pwrite_page(int fd, const void* buf, size_t len, off_t off) {
  const unsigned long long t0 = now_ns();
  const ssize_t n = pwrite(fd, buf, len, off);
  Z.ns_pwrite += now_ns() - t0; ++Z.pwrites;
  return n;
}
}  // namespace rp
#endif
