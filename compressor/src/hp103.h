#ifndef HP103_H_
#define HP103_H_
// Slot 103 (project addition, not part of cmix-neif 2.0): the layer-0 mixer
// row cap (Mixer::GetContextData gives a new context its own row only while
// the map holds fewer than 10,000 rows, then every new context shares
// context_base_).  Experiment build only: with HP103 0 (the default) this
// header generates no code.
//
// With HP103=1 the build
//   * counts, per mixer and zone, Prime() calls (= bits on which the mixer
//     runs; skipped and char-rate-forced bits never call it), how many of them
//     resolve to the pooled row, and rows created; prints the table to stderr
//     at exit;
//   * reads HP103_ARM from the environment once:
//       0  control (unchanged coding)
//       1  arm A: at the last byte of the text start every layer-0 mixer whose
//          map is at the cap moves its rows to a free list and clears the map;
//          new rows come from that list as a copy of the pooled row
//       2  arm A': the same flush, new rows start at zero (as today)
// Zones: 0 metadata block (to its end), 1 text start (to TaFertig), 2
// articles before kSplit, 3 articles from kSplit on.
#ifndef HP103
#define HP103 0
#endif
#if HP103
#include <stdio.h>
#include <stdlib.h>

namespace hp103 {
constexpr int kZones = 4;
constexpr int kMixers = 32;          // layer 0: 0..19, layer 1: 24 + index
constexpr unsigned long long kSplit = 18930000ULL;

inline int arm_ = -1;
inline int Arm() {
  if (arm_ < 0) {
    const char* s = getenv("HP103_ARM");
    arm_ = s ? atoi(s) : 0;
  }
  return arm_;
}

inline int zone = 0;
inline unsigned long long pos = 0;        // stream bytes after which AfterStreamByte ran
inline unsigned long long zone_start[kZones + 1] = {0, 0, 0, 0, 0};
inline unsigned long long primes[kMixers][kZones];
inline unsigned long long pooled[kMixers][kZones];
inline unsigned long long created[kMixers][kZones];
inline unsigned long long map_end[kMixers][kZones];     // map size when the zone ended
inline unsigned long long cap_pos[kMixers];             // pos where the map first hit the cap (0 = never)
inline unsigned long long cap_pos2[kMixers];            // same, after a flush
inline int inputs_n[kMixers];
inline int flushed[kMixers];
inline bool registered = false;

void Dump();   // mixer.cpp

}  // namespace hp103
#endif
#endif
