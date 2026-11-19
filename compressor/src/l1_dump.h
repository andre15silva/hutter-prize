#ifndef L1_DUMP_H_
#define L1_DUMP_H_
// Slot 09 instrumentation (project addition, not part of cmix-neif 2.0), compiled only with -DL1_DUMP=1.
// One 24-byte record per stream byte of Compress():
//   u32 pos | u8 byte | u8 flags (bit0 transformer live at the byte's first coded bit, bit1 any coded bit)
//   | u8 match byte | u8 match length (the transformer's match channel for this byte)
//   | f32 final | f32 tf | f32 fxcm | f32 ppmd      (bits)
// final = exact cost of the coder's interval split, summed over the coded bits of the byte;
// tf / fxcm / ppmd = cost of the same coded bits under that expert's own bit probability (the stretched
// layer-0 inputs that also feed the Bayes term of the final mixer). Forced/known bits cost nothing anywhere.
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

namespace l1dump {
inline float s_tf = 0, s_fx = 0, s_pp = 0;   // stretched (natural logit) inputs of the current bit
inline int live = 0;                          // transformer row live for the current bit
inline int mbyte = 0, mlen = 0;               // match channel as last handed to the transformer
inline int cur_mbyte = 0, cur_mlen = 0, cur_live = -1;
inline double c_fin = 0, c_tf = 0, c_fx = 0, c_pp = 0;
inline int coded = 0;
inline FILE* f = nullptr;
inline bool opened = false;
inline bool on = false;   // main stream only (not an embedded block)

inline double Cost(float s, int bit) {   // -log2 sigmoid(+-s)
  const double z = bit ? (double)s : -(double)s;
  return (z > 30 ? exp(-z) : log1p(exp(-z))) * 1.4426950408889634;
}
// in Encoder::Encode after the interval split: p1 = P(bit = 1) used by the coder
inline void Bit(int bit, double p1) {
  if (cur_live < 0) cur_live = live;
  c_fin += -log2(bit ? p1 : 1.0 - p1);
  c_tf += Cost(s_tf, bit); c_fx += Cost(s_fx, bit); c_pp += Cost(s_pp, bit);
  coded = 1;
}
inline void ByteStart() { cur_mbyte = mbyte; cur_mlen = mlen; cur_live = -1; }
inline void ByteEnd(unsigned long long pos, unsigned char c) {
  if (!on) { c_fin = c_tf = c_fx = c_pp = 0; coded = 0; return; }
  if (!opened) {
    opened = true;
    const char* p = getenv("L1_DUMP_PATH");
    f = fopen(p && *p ? p : "l1_dump.bin", "wb");
  }
  if (f) {
    unsigned char rec[24];
    const uint32_t ps = (uint32_t)pos;
    const float v[4] = {(float)c_fin, (float)c_tf, (float)c_fx, (float)c_pp};
    __builtin_memcpy(rec, &ps, 4);
    rec[4] = c;
    rec[5] = (unsigned char)((cur_live > 0 ? 1 : 0) | (coded ? 2 : 0));
    rec[6] = (unsigned char)cur_mbyte; rec[7] = (unsigned char)(cur_mlen > 255 ? 255 : cur_mlen);
    __builtin_memcpy(rec + 8, v, 16);
    fwrite(rec, 1, 24, f);
  }
  c_fin = c_tf = c_fx = c_pp = 0; coded = 0;
}
inline void Close() { if (f) { fflush(f); fclose(f); f = nullptr; } }
}  // namespace l1dump
#endif
