#ifndef L1_HARNESS_H_
#define L1_HARNESS_H_
// L1 verifier instrumentation (project addition, not part of cmix-neif 2.0).
//
// This file is included by runner.cpp ONLY when the build defines
// L1_HARNESS=1.  The default build never sees it, so the shipped coder is
// unchanged (the default build is checked to be byte-identical to the
// published comp9).
//
// What it does, in Compress() only (never in an embedded block):
//   * at fixed stream offsets it appends one line to a log:
//       pos  out_bytes  cpu_s  wall_s  mono_s  tag  user_s  sys_s  instr_u  cycles_u
//     pos       offset of the last stream byte coded (bytes 0..pos are
//               coded).  This is the progress tick of the stock program, and
//               the convention of doc/stream_rate.tsv: the cumulative
//               output_bytes of its rows up to to_byte == pos equal out_bytes.
//     out_bytes Encoder::OutputSize(): bytes the arithmetic coder has
//               emitted so far (the coder holds back at most 4 more)
//     cpu_s     process CPU seconds (user+system) since Compress() started
//     wall_s    monotonic seconds since Compress() started
//     mono_s    absolute CLOCK_MONOTONIC seconds (for aligning perf samples
//               taken with "perf record -k CLOCK_MONOTONIC")
//     tag       c = checkpoint, s = stop, f = after the final flush of a
//               stopped run, e = end of stream after the flush (pos = stream
//               length there)
//     user_s, sys_s  the two parts of cpu_s as getrusage() reports them
//     instr_u, cycles_u  user-space instructions retired and CPU cycles of
//               this thread since Compress() started, from the hardware
//               counters (perf_event_open on itself; 0 if the kernel refuses).
//               Instructions do not depend on the load of the machine, cycles
//               not on its clock frequency: use them, not seconds, to compare
//               runs made on shared nodes.
//   * at a chosen offset it flushes the coder and ends the process with
//     exit code 0, before the archive is built.
//
// Environment (all optional):
//   L1_LOG    path of the log (default ./l1_progress.tsv)
//   L1_STEP   checkpoint distance in stream bytes (default 1 + stream/10000,
//             the progress tick of the stock program; 10 of them are one
//             0.1 % window of doc/stream_rate.tsv)
//   L1_STOP   stop after the stream byte at this offset is coded (default: no
//             stop); the harness passes multiples of the 0.1 % window
#include <stdio.h>
#include <stdlib.h>
#include <time.h>
#include <unistd.h>
#include <string.h>
#include <sys/resource.h>
#include <sys/syscall.h>
#include <linux/perf_event.h>

#ifdef FX2_PROF
// The scoped rdtsc timers of the transformer engine (inherited from
// fx2-cmix-transformer, src/tf1/opt/model_opt.cpp, off unless FX2_PROF is
// defined): the L1 build prints their table when the run ends.
namespace fx2 { namespace opt {
void prof_reset();
void prof_print(double tsc_to_core, long tokens);
} }
#endif

namespace l1_harness {

inline FILE* log_ = nullptr;
inline unsigned long long next = ~0ULL;   // next offset at which Compress() calls At()
inline unsigned long long step_ = 0, stop_ = ~0ULL, next_cp_ = 0;
inline double cpu0_ = 0, wall0_ = 0, user0_ = 0, sys0_ = 0;
inline int fd_ins_ = -1, fd_cyc_ = -1;
inline unsigned long long tsc0_ = 0;

inline int OpenCounter(unsigned long long config) {
  perf_event_attr pe;
  memset(&pe, 0, sizeof pe);
  pe.type = PERF_TYPE_HARDWARE;
  pe.size = sizeof pe;
  pe.config = config;
  pe.exclude_kernel = 1;
  pe.exclude_hv = 1;
  return (int)syscall(SYS_perf_event_open, &pe, 0, -1, -1, 0);
}

inline unsigned long long ReadCounter(int fd) {
  unsigned long long v = 0;
  if (fd < 0 || read(fd, &v, sizeof v) != (ssize_t)sizeof v) return 0;
  return v;
}

inline double Clock(int id) {
  timespec ts;
  syscall(SYS_clock_gettime, id, &ts);
  return ts.tv_sec + 1e-9 * ts.tv_nsec;
}

inline void Usage(double* user, double* sys) {
  rusage ru;
  getrusage(RUSAGE_SELF, &ru);
  *user = ru.ru_utime.tv_sec + 1e-6 * ru.ru_utime.tv_usec;
  *sys = ru.ru_stime.tv_sec + 1e-6 * ru.ru_stime.tv_usec;
}

inline unsigned long long EnvU(const char* name, unsigned long long def) {
  const char* v = getenv(name);
  if (!v || !*v) return def;
  return strtoull(v, nullptr, 10);
}

__attribute__((noinline, cold)) inline void Line(unsigned long long pos,
    unsigned long long out, char tag) {
  if (!log_) return;
  double u, s;
  Usage(&u, &s);
  fprintf(log_, "%llu\t%llu\t%.6f\t%.6f\t%.6f\t%c\t%.6f\t%.6f\t%llu\t%llu\n", pos, out,
          Clock(CLOCK_PROCESS_CPUTIME_ID) - cpu0_,
          Clock(CLOCK_MONOTONIC) - wall0_, Clock(CLOCK_MONOTONIC), tag,
          u - user0_, s - sys0_, ReadCounter(fd_ins_), ReadCounter(fd_cyc_));
  fflush(log_);
}

// Start of Compress().  quiet: an embedded block, no log.
__attribute__((noinline, cold)) inline void Begin(unsigned long long total,
                                                  bool quiet) {
  next = ~0ULL;
  if (quiet) return;
  const char* path = getenv("L1_LOG");
  log_ = fopen(path && *path ? path : "l1_progress.tsv", "w");
  if (!log_) { fprintf(stderr, "l1_harness: cannot open the log\n"); exit(4); }
  step_ = EnvU("L1_STEP", 1 + total / 10000);
  if (step_ < 1) step_ = 1;
  stop_ = EnvU("L1_STOP", ~0ULL);
  fprintf(log_, "# l1_harness v2 stream_bytes=%llu step=%llu stop=%llu\n",
          total, step_, stop_);
  fprintf(log_, "# pos\tout_bytes\tcpu_s\twall_s\tmono_s\ttag\tuser_s\tsys_s\tinstr_u\tcycles_u\n");
  fd_ins_ = OpenCounter(PERF_COUNT_HW_INSTRUCTIONS);
  fd_cyc_ = OpenCounter(PERF_COUNT_HW_CPU_CYCLES);
#ifdef FX2_PROF
  fx2::opt::prof_reset();
#endif
  tsc0_ = __builtin_ia32_rdtsc();
  cpu0_ = Clock(CLOCK_PROCESS_CPUTIME_ID);
  wall0_ = Clock(CLOCK_MONOTONIC);
  Usage(&user0_, &sys0_);
  next_cp_ = 0;
  next = stop_ < next_cp_ ? stop_ : next_cp_;
}

// Called by Compress() when pos == next, after the byte at pos is coded.
// Returns true when the run has to stop here.
__attribute__((noinline, cold)) inline bool At(unsigned long long pos,
                                               unsigned long long out) {
  if (pos >= stop_) {
    Line(pos, out, 's');
    return true;
  }
  Line(pos, out, 'c');
  next_cp_ = pos + step_;
  next = stop_ < next_cp_ ? stop_ : next_cp_;
  return false;
}

// After Encoder::Flush(): tag f for a stopped run, e at the end of the stream.
__attribute__((noinline, cold)) inline void End(unsigned long long pos,
                                                unsigned long long out,
                                                bool stopped) {
  Line(pos, out, stopped ? 'f' : 'e');
#ifdef FX2_PROF
  if (log_) {
    // totals in TSC ticks ("cyc/token" column with tokens = 1, ratio = 1)
    printf("\nl1_harness: FX2_PROF table, TSC ticks since the coder started: %llu, wall %.3f s\n",
           (unsigned long long)__builtin_ia32_rdtsc() - tsc0_, Clock(CLOCK_MONOTONIC) - wall0_);
    fx2::opt::prof_print(1.0, 1);
  }
#endif
  if (log_) fclose(log_);
  log_ = nullptr;
  if (stopped) {
    fflush(nullptr);
    exit(0);
  }
}

// ---- decoder side (slot 04 loader test) -----------------------------------
// L1_DECODE=1 (read in main()): the image started without arguments takes the
// decompressor path (argc == 1, archive9 in the working directory) although
// it is the unpacked compressor image.
// L1_DSTOP=<pos>: Decompress() decodes the stream bytes 0..pos only (the
// bytes a compression run stopped with L1_STOP=<pos> has coded), writes them
// to its temporary output (.input_decomp.cmix.temp), appends one line
//   pos_end  in_bytes  cpu_s  wall_s  mono_s  d  user_s  sys_s  instr_u  cycles_u
// to L1_DLOG (default ./l1_decode.tsv) and ends with exit code 0, before any
// inverse transform.
inline bool decode_ = false;

__attribute__((noinline, cold)) inline unsigned long long DecBegin(unsigned long long n) {
  const unsigned long long s = EnvU("L1_DSTOP", ~0ULL);
  if (s == ~0ULL) return n;
  decode_ = true;
  fd_ins_ = OpenCounter(PERF_COUNT_HW_INSTRUCTIONS);
  fd_cyc_ = OpenCounter(PERF_COUNT_HW_CPU_CYCLES);
  cpu0_ = Clock(CLOCK_PROCESS_CPUTIME_ID);
  wall0_ = Clock(CLOCK_MONOTONIC);
  Usage(&user0_, &sys0_);
  return s + 1 < n ? s + 1 : n;
}

__attribute__((noinline, cold)) inline void DecEnd(unsigned long long n, FILE* is, FILE* os) {
  if (!decode_) return;
  const char* path = getenv("L1_DLOG");
  log_ = fopen(path && *path ? path : "l1_decode.tsv", "w");
  if (log_) {
    fprintf(log_, "# l1_harness decode stop=%llu\n", n - 1);
    Line(n - 1, (unsigned long long)ftell(is), 'd');
    fclose(log_);
    log_ = nullptr;
  }
  fflush(os);
  fflush(nullptr);
  exit(0);
}

}  // namespace l1_harness
#endif  // L1_HARNESS_H_
