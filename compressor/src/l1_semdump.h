#ifndef L1_SEMDUMP_H_
#define L1_SEMDUMP_H_
// Slot 43 instrumentation (project addition, not part of cmix-neif 2.0), compiled only with -DL1_SEMDUMP=1
// (needs -DL1_DUMP=1 for the main-stream flag).  Dumps what SEMCACHE sees, for an offline replay of the cache.
//
// sem_flags.bin: one byte per stream byte (SemByteStart call), bit0 transformer row live at the byte start,
//   bit1 looked up (p1 < kQpE3), bit2 stored (p1 < kSpE3), bit3 p1 < kGqE3 (starts a follower generation and
//   counts into the key mean), bit4 row sum > 0.
// sem_recs.bin: one Rec per looked-up byte (written at the NEXT byte start, when its value is known), see Rec.
// sem_bits.bin: per stream byte 8 floats: P(bit = 1) the coder split with for bit position k (0 = most significant)
//   and NaN for a bit that was not coded (known/forced); plus one byte: mask of coded positions.  33 B per byte.
// sem_meta.bin: the frozen key mean (192 floats, written once when SEMCACHE freezes it).
#include <immintrin.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

namespace l1semdump {

#pragma pack(push, 1)
struct Rec {
  uint32_t spos;     // stream position of the byte
  uint8_t pb;        // previous stream byte (bucket hash conditioning)
  uint8_t y;         // the byte
  uint8_t t1;        // transformer top-1 byte
  uint8_t flags;     // bit0 lookup, bit1 store, bit2 p1 < kGq, bit3 key mean frozen, bit4 match byte valid
                     // (mlen > 0), bit5 fast-weight top-1 valid, bit6 PPMd top-1 valid
  float p1;          // transformer top-1 probability (as SEMCACHE computes it)
  float mass[8];     // transformer probability of the first k+1 bits of y (k = 0..7), mass[7] = p_tf(y)
  uint8_t mbyte, mlen, fa, pa;   // top-1 path stage: match byte and length, fast-weight and PPMd top-1
  uint8_t nk;        // fresh neighbours of the engine's lookup
  uint8_t nn;        // all neighbours (fresh + followed) read for this byte (0: none)
  uint8_t topb;      // cache top-1 byte (nn > 0)
  uint8_t cls;       // similarity class (nn > 0)
  float pc_y;        // engine's main readout mass on y: acc[y] / wsum (nn > 0)
  float smax0;       // s_max of the lookup (or of the newest followed generation)
  int8_t ck[128];    // the int8 key SEMCACHE stores and queries with
  uint32_t kid[32];  // ring index of the fresh neighbours in rank order (0xFFFFFFFF = none)
  uint16_t xl[192];  // fp16: LastKey() raw (depth-mixed read of the last MLP, before the key mean)
  uint16_t x12[192]; // fp16: depth-mixed mixer read of layer 12 (EG2's second key)
  uint16_t xf[192];  // fp16: the final read (input of the unembedding norm)
};
#pragma pack(pop)
static_assert(sizeof(Rec) == 1468, "record size");

// transformer side (model_opt.cpp): staged at the layer, published with LastKey()
inline float stage12[192];
inline float g_l12[192];
inline float g_fin[192];

inline FILE *f_flags = nullptr, *f_recs = nullptr, *f_bits = nullptr;
inline bool opened = false, meta_done = false;
inline Rec cur;
inline bool pend = false;
inline float pcache[256];
inline float row[256];   // normalised transformer row of the pending record
inline float bitp[8];
inline int nbit = 0;
inline unsigned cmask = 0;

inline FILE* Open(const char* env, const char* def) {
  const char* d = getenv("L1_SEMDUMP_DIR");
  char path[4096];
  snprintf(path, sizeof path, "%s/%s", d && *d ? d : ".", def);
  (void)env;
  FILE* f = fopen(path, "wb");
  if (f) setvbuf(f, nullptr, _IOFBF, 1 << 22);
  return f;
}
inline void Ensure() {
  if (opened) return;
  opened = true;
  f_flags = Open("", "sem_flags.bin");
  f_recs = Open("", "sem_recs.bin");
  f_bits = Open("", "sem_bits.bin");
}
inline void Half(const float* x, uint16_t* h) {
  for (int i = 0; i < 192; i += 8)
    _mm_storeu_si128((__m128i*)(h + i), _mm256_cvtps_ph(_mm256_loadu_ps(x + i), _MM_FROUND_TO_NEAREST_INT));
}
// at a byte start: finish the pending record of the previous byte with its value
inline void Finish(int y) {
  if (!pend) return;
  pend = false;
  cur.y = (uint8_t)y;
  double m = 0.0;
  for (int k = 0; k < 8; ++k) {   // bytes sharing the first k+1 bits with y: a block of 2^(7-k) values
    const int lo = (y >> (7 - k)) << (7 - k), n = 1 << (7 - k);
    m = 0.0;
    for (int i = 0; i < n; ++i) m += (double)row[lo + i];
    cur.mass[k] = (float)m;
  }
  cur.pc_y = pcache[y];
  if (f_recs) fwrite(&cur, sizeof cur, 1, f_recs);
}
inline void Flag(uint8_t fl) { if (f_flags) fputc(fl, f_flags); }
// coder side (encoder.cpp / runner.cpp)
// k = bit position (0 = most significant, = number of known bits of the byte)
inline void Bit(int k, double p1) { if (k >= 0 && k < 8) { bitp[k] = (float)p1; cmask |= 1u << k; } ++nbit; }
inline void ByteEnd() {
  if (f_bits) {
    for (int k = 0; k < 8; ++k) if (!(cmask & (1u << k))) bitp[k] = NAN;
    fwrite(bitp, 4, 8, f_bits);
    fputc((int)cmask, f_bits);
  }
  nbit = 0; cmask = 0;
}
inline void Meta(const float* mu) {
  if (meta_done) return;
  meta_done = true;
  FILE* f = Open("", "sem_meta.bin");
  if (f) { fwrite(mu, 4, 192, f); fclose(f); }
}
inline void Close() {
  if (f_flags) { fclose(f_flags); f_flags = nullptr; }
  if (f_recs) { fclose(f_recs); f_recs = nullptr; }
  if (f_bits) { fclose(f_bits); f_bits = nullptr; }
}
}  // namespace l1semdump
#endif
