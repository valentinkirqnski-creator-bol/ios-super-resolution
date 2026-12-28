// RCam 7.1.015 Low Light AWB (FFCC): the model-evaluation Halide pipeline EvaluateModelHalide, clean-room C++
// reproduction (bit-exact vs the reference's code in the emulator). Library: the 7.1 library 7.1.015.
//
// the reference's code (ELF vaddrs):
//   EvaluateModelHalide 0xc9d294 (FFCC inference 0xc5edc0 calls it)
//   int f(float first_bin_boundary /*s0*/, float bin_size /*s1*/, float diag_pad /*s2*/, void* user_context /*x0*/,
//         halide_buffer_t* hist /*x1 f32 [4][64][64]*/, halide_buffer_t* kdft /*x2 f32 [8][33][64]*/,
//         halide_buffer_t* bias /*x3 f32 [64][64]*/, halide_buffer_t* out5 /*x4 f32 [5]*/,
//         halide_buffer_t* map /*x5 f32 [64][64]*/)
//   (FFCC object: hist = Awb+0x2d0, fused kernels Awb+0x3e0, fused bias Awb+0x468, map Awb+0x358.)
//
// What it computes (index order [u][v] = [row][column], v fastest, 64 log-chroma bins each):
//   F_c  = 2-D DFT of histogram channel c (c = 0..3), half spectrum [33 (u freq)][64 (v freq)]
//   P    = sum_c F_c * K_c   (K_c = kdft planes 2c (re), 2c+1 (im))
//   map  = inverse 2-D DFT of P, scaled 1/4096   (the bias is NOT included)
//   L    = map + bias; softmax over the 64 x 64 bins; von Mises fit on the torus
//   out5 = (mu_u * bin + first, mu_v * bin + first, bin^2 (var_u + pad), bin^2 (var_v + pad), bin^2 cov)
// The 7.1 pipeline differs from 8.4's in nearly every operation order: all 64-point FFTs are radix 4-2-8 with the
// twiddles of the last pass applied even for twiddle 1 (j >= 1), the forward u transform is 64-point (8.4: 8 x 8),
// per-pass operand orders / FMA forms differ, Halide's older exp (two-constant Cody-Waite, even/odd polynomial,
// three variants), constant sin / cos tables, different reductions. See awb71_eval.cpp.
// Constants: polynomial / range-reduction / angle / wrap constants are read from the library (eval_load); the FFT
// twiddles and the trig tables are the values Halide constant-folded at compile time, recomputed here with the same
// formula (f32 angle (f32)(2 pi / 64) * n, cos / sin in double, rounded; verified against every value in the code).
#pragma once
#include <cstdint>
#include <string>
#include "f71_lib.h"

namespace f71 {
namespace awb {

struct EvalConsts {
    float sqrt_half;                      // W8 multiplier
    float g_half, g_inv;                  // 0.5 (forward v pass), 1/4096 (inverse u pass)
    float twc[64], tws[64];               // (float)cos / (float)sin of the f32 angle step * n, n = 0..63
    float sn[64], cs[64];                 // the same as the trigonometric moment tables
    float log2e, ln2hi, ln2lo, nln2hi, nln2lo;
    float c0, c1, c2, c3, c4, c5, one;    // exp polynomial 3.2e-4, 1.19e-3, 8.49e-3, 0.0416, 0.16668, 0.499999, 1
    int32_t bias, emax;                   // 127, 255
    float inf;
    float two_pi, bins_per_rad;
    float w_off, w_scale, w_n, w_nneg, w_half;   // 31/64, 1/64, 64, -64, 32
};

bool eval_load(const Lib& lib, EvalConsts& k, std::string& err);

// hist [4][64][64], kdft [8][33][64], bias [64][64]; out5 [5], map [64][64].
void eval_model(const EvalConsts& k, const float* hist, const float* kdft, const float* bias, float first,
                float bin, float pad, float out5[5], float* map);

}  // namespace awb
}  // namespace f71
