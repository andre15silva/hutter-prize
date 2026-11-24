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
// Slot 17 addition: per-coded-bit records (env L1_DUMP_BITS_PATH; only for stream positions >= L1_DUMP_BITS_FROM).
//   u32 pos | u8 bit context (partial byte with leading 1) | u8 bit | u8 live | u8 0
//   | f32 final logit (natural, of the coder's P(bit=1)) | f32 tf | f32 fxcm TRUE final input (before any L1 neutral
//   override) | f32 ppmd            (24 B)
inline float s_fx_true = 0;
inline unsigned long long cur_pos = 0, bits_from = ~0ULL;
inline FILE* fb = nullptr;
inline bool fb_opened = false;

// Slot 45 addition (compiled only with -DL1_DUMP_WIDE=1): the per-bit record becomes 96 B and carries every stage
// of the end of the coder, so a mixer can be refitted offline on the final mixer's own inputs:
//   u32 pos | u8 bit context | u8 bit | u8 live | u8 flags (b0 adaptive-depth skip, b1 byte-mixer override,
//     b2 BITLSTM applied, b3 layer-1 row fresh for this bit)
//   | f32 x 9: final logit (coder), m1raw (final mixer + Bayes term, logit), logit of Predict()'s p (after SSE,
//     SseMix, ISBN/cvz clip, id_exclude), logit of the p16 after BITLSTM, logit of the floor stage's p32 (before the
//     SEMCACHE end stages), tf, fxcm TRUE final input, ppmd, adaptive-depth z
//   | i16 x 24: the final mixer's stretched input row (layers_[1].Inputs()[0..24): 20 layer-0 mixer outputs, fxcm
//     final input, transformer, fast-weight head, SEMCACHE), each round(x * 2048) clamped to +-32767
//   | u32 0 (pad)                                                                                   (96 B)
inline float w_m1raw = 0, w_ppred = 0, w_bz = 0, w_pbitl = 0, w_pfloor = 0;
inline int w_flags = 0;
inline float w_row[24] = {0};

inline double Cost(float s, int bit) {   // -log2 sigmoid(+-s)
  const double z = bit ? (double)s : -(double)s;
  return (z > 30 ? exp(-z) : log1p(exp(-z))) * 1.4426950408889634;
}
// in Encoder::Encode after the interval split: p1 = P(bit = 1) used by the coder
inline void Bit(int bit, double p1, unsigned int ctx) {
  if (cur_live < 0) cur_live = live;
  if (on) {
    if (!fb_opened) {
      fb_opened = true;
      const char* p = getenv("L1_DUMP_BITS_PATH");
      const char* q = getenv("L1_DUMP_BITS_FROM");
      if (q && *q) bits_from = strtoull(q, nullptr, 10);
      if (p && *p) fb = fopen(p, "wb");
    }
#if L1_DUMP_WIDE
    if (fb && cur_pos >= bits_from) {
      unsigned char rec[96];
      __builtin_memset(rec, 0, sizeof rec);
      const uint32_t ps = (uint32_t)cur_pos;
      double pc = p1 < 1e-9 ? 1e-9 : (p1 > 1 - 1e-9 ? 1 - 1e-9 : p1);
      const float v[9] = {(float)log(pc / (1.0 - pc)), w_m1raw, w_ppred, w_pbitl, w_pfloor, s_tf, s_fx_true, s_pp,
                          w_bz};
      __builtin_memcpy(rec, &ps, 4);
      rec[4] = (unsigned char)ctx; rec[5] = (unsigned char)bit; rec[6] = (unsigned char)live;
      rec[7] = (unsigned char)w_flags;
      __builtin_memcpy(rec + 8, v, 36);
      for (int i = 0; i < 24; ++i) {
        double x = w_row[i] * 2048.0;
        x = x > 32767 ? 32767 : (x < -32767 ? -32767 : x);
        const int16_t q = (int16_t)lrint(x);
        __builtin_memcpy(rec + 44 + 2 * i, &q, 2);
      }
      fwrite(rec, 1, 96, fb);
    }
#else
    if (fb && cur_pos >= bits_from) {
      unsigned char rec[24];
      const uint32_t ps = (uint32_t)cur_pos;
      double pc = p1 < 1e-9 ? 1e-9 : (p1 > 1 - 1e-9 ? 1 - 1e-9 : p1);
      const float v[4] = {(float)log(pc / (1.0 - pc)), s_tf, s_fx_true, s_pp};
      __builtin_memcpy(rec, &ps, 4);
      rec[4] = (unsigned char)ctx; rec[5] = (unsigned char)bit; rec[6] = (unsigned char)live; rec[7] = 0;
      __builtin_memcpy(rec + 8, v, 16);
      fwrite(rec, 1, 24, fb);
    }
#endif
  }
  c_fin += -log2(bit ? p1 : 1.0 - p1);
  c_tf += Cost(s_tf, bit); c_fx += Cost(s_fx, bit); c_pp += Cost(s_pp, bit);
  coded = 1;
}
inline void ByteStart(unsigned long long pos = 0) { cur_pos = pos; cur_mbyte = mbyte; cur_mlen = mlen; cur_live = -1; }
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
inline void Close() {
  if (f) { fflush(f); fclose(f); f = nullptr; }
  if (fb) { fflush(fb); fclose(fb); fb = nullptr; }
}
}  // namespace l1dump
#endif
