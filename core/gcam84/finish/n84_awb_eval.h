// GCam 8.4.167 Night Sight AWB (FFCC): the model-evaluation Halide pipeline, clean-room C++ reproduction
// (bit-exact vs Google's code in the emulator). Library: libgcastartup.so 8.4.167.
//
// Google's code (ELF vaddrs):
//   EvaluateModelHalide 0x1f38ac0 (FFCC inference 0x1efdfa0 calls it at 0x1efe928)
//   int f(void* user_context, halide_buffer_t* hist /*f32 [4][64][64]*/, halide_buffer_t* kdft /*f32 [8][33][64]*/,
//         halide_buffer_t* bias /*f32 [64][64]*/, halide_buffer_t* out5 /*f32 [5]*/,
//         halide_buffer_t* map /*f32 [64][64]*/, float first_bin_boundary, float bin_size, float diag_pad)
//   (only s0..s2 are read; x6/x7/s3/s4 at the call site are not arguments).
//
// What it computes (index order [u][v] = [row][column], v fastest, both 64 log-chroma bins):
//   F_c   = 2-D DFT of histogram channel c (c = 0..3), real-to-complex, half spectrum [33 (u freq)][64 (v freq)]
//   P     = sum_c F_c * K_c   (K_c = kdft planes 2c (re), 2c+1 (im))
//   map   = inverse 2-D DFT of P, scaled 1/4096  (= the FFCC filter response; the bias is NOT included)
//   L     = map + bias;  softmax over all 64 x 64 bins (max-shifted, Halide exp)
//   von Mises fit of the softmax on the 64 x 64 torus: circular mean per axis (atan2 of the marginals' first
//   trigonometric moments) and wrapped (co)variances around the rounded mean bin.
//   out5[0] = u = mu_u * bin + first,  out5[1] = v = mu_v * bin + first     (mu in bins, [0, 64))
//   out5[2] = bin^2 * (var_u + pad),   out5[3] = bin^2 * (var_v + pad),  out5[4] = bin^2 * cov_uv
// The exact op order (Halide's 64-point FFTs: 8x8 along u for the forward real transform, radix 4-2-8 along v
// and for the inverse, zipped real rows/columns, FMAs, two different exp polynomials, reduction orders, AArch64
// NaN rules) is reproduced; see n84_awb_eval.cpp.
// Every constant (twiddle table, exp polynomial, wrap / angle constants) is read from the library at run time.
#pragma once
#include <cstdint>
#include <string>
#include "f84_lib.h"

namespace f84 {
namespace awb {

struct EvalConsts {
    float twr[64], twi[64];      // forward twiddles W64^n = (cos, -sin)(2 pi n / 64), n = 0..49, as Google tabulates
    float sqrt_half;             // W8 multiplier
    float g_r2c, g_c2r;          // 0.5 (forward, r2c unzip gain), 1/4096 (inverse)
    float log2e, ln2, neg_ln2;   // exp range reduction (vector form uses ln2 via FMLS, scalar form -ln2 via FMADD)
    float ec[6];                 // exp polynomial: c0 3.2e-4, c1 1.19e-3, c2 8.5e-3, c3 0.0416, c4 0.1667, c5 0.49999899
    float one, inf;
    uint32_t one_bits;
    int32_t k_hi, k_lo;          // 128, -127 (2^k overflow / underflow limits)
    float step;                  // 2 pi / 64 (angle of a bin)
    float two_pi, bins_per_rad;  // 2 pi, 64 / (2 pi)
    float w_scale, w_off, w_n, w_half;   // 1/64, 31/64, 64, 32 (wrap of bin offsets to [-31, 32] + 32)
};

bool eval_load(const Lib& lib, EvalConsts& k, std::string& err);

// Optional intermediates (for tests).
struct EvalDebug {
    float S = 0.f;               // softmax normaliser
    float maxL = 0.f;            // max logit
    float P1[64], P2[64];        // marginals (sum over v per u, sum over u per v)
    float mu_u = 0.f, mu_v = 0.f;   // circular means in bins
    float E1, E2, S11, S22, S12;
};

// hist [4][64][64], kdft [8][33][64], bias [64][64]; out5 [5], map [64][64].
void eval_model(const EvalConsts& k, const float* hist, const float* kdft, const float* bias, float first,
                float bin, float pad, float out5[5], float* map, EvalDebug* dbg = nullptr);

}  // namespace awb
}  // namespace f84
