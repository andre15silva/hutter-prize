// Origin: fx2-cmix-transformer by Vladimir Ivanov, GPL-3.0, file cpp_infer/src/opt/qmat_dense.h.
// Ported and modified for this entry in 2026; the changes are listed in
// sections 3 and 4 of README.md and of the README of cmix-neif-1.0.
// Dense GEMV kernels over the qmat.h row-major arenas (AVX2, Zen 2 tuned).
// All kernels produce int32 dots that are bit-identical to the naive scalar
// reference (kernels.cpp dot_i8 on the signed ints); the fp32 epilogues use
// exactly the single-rounding formulas documented per function.
//
// Shapes supported (d_out x d_in): any d_out; d_in in {64, 192, 224, 768}.
// Activations: u8, 32B-aligned, zero-padded to m.stride (biased qa+128 or raw
// [0,127] depending on the arena's corr convention - see qmat.h).
#pragma once

#include "qmat.h"
#include "minscale107.h"

namespace fx2 {
namespace opt {

// (a) out[r] = float(dot[r]) * scale[r]      for r in [0, rows_padded)
void qgemv_f32(const QDense& m, const uint8_t* act, float* out);

// (b) out[r] = out[r] + float(dot[r]) * scale[r]
//     (multiply rounded first, then the add - matches "residual += y" of the
//      naive model exactly; do NOT fuse into an FMA)
void qgemv_add(const QDense& m, const uint8_t* act, float* out);

// (c) mlp.up fused relu^2 + activation-quantize epilogue (d_in must be 192):
//       y = float(dot[r]) * scale[r]
//       y = max(y, 0);  h = y * y                       (fp32)
//       t = h / s_next  (IEEE div);  t = min(t, 127.0f)
//       q = cvt round-half-even(t)                      (in [0,127])
//     q_out[r] = q (u8, raw); idx_out receives the indices r with q != 0
//     (ascending); returns nnz. idx_out needs rows_padded + 8 entries of
//     room (written in 16 B blocks; slack entries are in-range indices).
//     Bit-identical to the naive path: qmatvec -> h=(y>0?y*y:0) ->
//     quantize_i8(h, s_next) reinterpreted as u8.
int qgemv_relu2q(const QDense& m, const uint8_t* act, float s_next,
                 uint8_t* q_out, uint16_t* idx_out);

// (d) low-rank gate chain epilogue (d_in must be 192; d_out 64):
//       y = float(dot[r]) * scale[r]
//       t = y / s_next;  t = clamp(t, -128.0f, 127.0f)
//       q = cvt round-half-even(t);  q_out[r] = u8(q + 128)   (BIASED u8)
//     Bit-identical to naive quantize_i8(y, s_next) + 128.
void qgemv_quant_bias(const QDense& m, const uint8_t* act, float s_next,
                      uint8_t* q_out);

// test/debug epilogue: the exact int32 dots (correction already subtracted)
void qgemv_i32(const QDense& m, const uint8_t* act, int32_t* out);

// benchmark ablation variant of (a) with software prefetch disabled
void qgemv_f32_nopf(const QDense& m, const uint8_t* act, float* out);

void qgemm(const QDense& m, const uint8_t* act0, ptrdiff_t astr, float* out0,
           ptrdiff_t ostr, int n, bool add);
void qgemm_relu2q(const QDense& m, const uint8_t* act0, ptrdiff_t astr,
                  float s_next, uint8_t* q_out0, uint16_t* idx_out0,
                  int* nnz0, ptrdiff_t ostr, int n);
void qgemm_quant_bias(const QDense& m, const uint8_t* act0, ptrdiff_t astr,
                      float s_next, uint8_t* q_out0, ptrdiff_t ostr, int n);

#if HP107_MINSCALE
// slot 107 (minscale107.h): (c) and (d) with the per-row min-scale of the
// quantised output.  The row's float output is first multiplied by rin (its
// input row's ratio; 1 when the input quantiser is static), then quantised
// with s_t = min(s_next, absmax/127); s_used receives s_t.  The gemm forms
// read rin0 / write s_used0 with the same byte stride ostr as the outputs.
int qgemv_relu2q_ms(const QDense& m, const uint8_t* act, float rin, float s_next,
                    uint8_t* q_out, uint16_t* idx_out, float* s_used);
void qgemm_relu2q_ms(const QDense& m, const uint8_t* act0, ptrdiff_t astr,
                     const float* rin0, float s_next, uint8_t* q_out0,
                     uint16_t* idx_out0, int* nnz0, float* s_used0,
                     ptrdiff_t ostr, int n);
void qgemv_quant_bias_ms(const QDense& m, const uint8_t* act, float rin,
                         float s_next, uint8_t* q_out, float* s_used);
void qgemm_quant_bias_ms(const QDense& m, const uint8_t* act0, ptrdiff_t astr,
                         const float* rin0, float s_next, uint8_t* q_out0,
                         float* s_used0, ptrdiff_t ostr, int n);
#if HP107_YMASK
// (c) of MS 6: ythr = ms107_keep_ythr(s_next), precomputed per layer
int qgemv_relu2q_ms6(const QDense& m, const uint8_t* act, float s_next, float ythr,
                     uint8_t* q_out, uint16_t* idx_out, float* s_used);
#endif
#if HP107_FUSED
// (b) with a ratio (MS 5): out[r] = fma(rho, float(dot[r]) * scale[r], out[r])
// (gemm: rho of row j at byte offset j * ostr from rho0)
void qgemv_add_rho(const QDense& m, const uint8_t* act, float rho, float* out);
void qgemm_add_rho(const QDense& m, const uint8_t* act0, ptrdiff_t astr, float* out0,
                   ptrdiff_t ostr, const float* rho0, int n);
#endif
#endif

// -------- packed int4 alternative (epilogue (a) + test i32 only) --------
// act is SIGNED int8, zero-padded to m.stride4; corr7 = 7 * sum_i qa[i].
void qgemv_packed_f32(const QPacked& m, const int8_t* act, int32_t corr7,
                      float* out);
void qgemv_packed_i32(const QPacked& m, const int8_t* act, int32_t corr7,
                      int32_t* out);

}  // namespace opt
}  // namespace fx2
