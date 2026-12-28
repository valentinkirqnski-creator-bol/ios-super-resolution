// RCam 7.1.015 Low Light AWB: the per-unit colour transform of the FFCC estimator (color_transform.cc),
// clean-room C++ reproduction (bit-exact vs the reference's code in the emulator). Library: the 7.1 library 7.1.015.
//
// the reference's code (ELF vaddrs, 7.1; CreateAwbHelper ctor 0xc5b3c4 -> helper+0xbd0):
//   unit points X = (logf(1/r), logf(1/b)) of the golden calibration (GetGoldenReference 0xcba998), reference
//   points Y = the literals of 0xc5dc70.. (d, q, q, q loads)
//   CreateColorTransform 0xc64510(X, Y, type 3, 16383, 2, ...)
//     type 3 ("RBF"): fit 0xc713b8 (Eigen 3.3 JacobiSVD; kernel 0xc716dc) -> RBF model {W n x 2 at +0x88, X at +0xa0,
//     sigma 0.3 at +0xb8, lambda 0.1 at +0xbc}; forward LUT 0xc64318 (64 x 64 x 2 over [ln(1/16383), ln(16383)]^2,
//     data +0xf8, min +0x110, step +0x114)
//   ForwardTransform 0xc6518c -> Halide pipeline ForwardTransformRgbHalide 0xcb64f4 (log-chroma LUT, bilinear, Halide
//     fast_exp; the scalar tail for widths not a multiple of 8 is NOT reproduced)
//   BackwardTransform 0xc64ea0 -> type 3: ceres TinySolver 0xc71b6c (LM, LDLT, no function tolerance) inverting the
//     RBF map, cost functor 0xc78418 (float RBF + analytic Jacobian).
// 7.1 vs 8.4: Eigen 3.3 pexp, kernel sqrt(max(v, 0)) scalar + exp(-(d / sigma)), GEBP without half-packet rows,
// lazy-product FMA alignment rule, TinySolver without the function tolerance and with a NaN-sensitive cost check,
// forward tu = ((lg - lr) - lmin) and mask arg > max, Halide log of a negative input -> NaN via log(1.0).
// Remaining 0x1f..... addresses in this module's comments are of the 8.4.167 build it was ported from.
// RBF map (log-chroma u = ln(G/R), v = ln(G/B)):  f(p) = p + sum_i k_i(p) W_i,
//     k_i = exp(-(d_i - min_j d_j) / sigma) / sum_j(...),  d_i = |p - X_i|   (Eigen float, exact op order).
// Every constant / table is read from the library at run time (Lib); nothing of the reference's is stored here.
#pragma once
#include <cstdint>
#include <string>
#include <vector>
#include "f71_lib.h"

namespace f71 {
namespace awb {

struct ColorTransform {
    int type = -1;                  // 0 identity, 3 RBF (the only type the blueline AWB helper creates)
    int n = 0;                      // number of calibration points (7)
    std::vector<float> X, Y;        // n x 2, column-major (X[i] = u_i, X[n + i] = v_i): unit / reference points
    std::vector<float> W;           // n x 2 column-major RBF weights (fit + column mean of Y - X)
    float sigma = 0.f, lambda = 0.f;
    // forward LUT: lut[c * N * N + j * N + i] = f(min + step * i, min + step * j)[c]
    int lut_n = 0;
    float lut_min = 0.f, lut_max = 0.f, lut_step = 0.f;
    std::vector<float> lut;

    // ---- constants read from the library (ct_load_consts)
    // Eigen 3.3 pexp (packet exp of the RBF kernel 0xc74a44)
    float ex_hi, ex_lo, ex_log2e, ex_nln2, ex_p0, ex_p1, ex_p2, ex_p3, ex_p4, ex_p5, ex_one, ex_127;
    float k_alpha;                  // GEMM alpha of the squared-distance product (2)
    // Halide log / fast_exp polynomials of the LUT pipeline
    float hl_c[8];                  // even/odd coefficients as compiled (see ct_forward)
    float hl_ln2, hl_eps;
    uint32_t hl_mask;
    float hx_mlog2e, hx_ln2, hx_c[4];
    // ceres TinySolver options
    double ts_gtol, ts_ptol, ts_ftol, ts_cost, ts_radius, ts_dmin, ts_dmax, ts_third, ts_dblmin;
    int ts_maxit;
    // Eigen JacobiSVD / ColPivHouseholderQR tolerances of the fit (FLT_MIN, eps, sqrt(eps), 2 eps)
    float fit_flt_min, fit_eps, fit_sqrt_eps, fit_prec;
};

// Loads the constants above (pexp, Halide polynomials, TinySolver options) from the library.
bool ct_load_consts(const Lib& lib, ColorTransform& ct, std::string& err);

// Full init for the "nominal unit" convention of the Low Light harness (unit calibration = blueline golden
// reference): X = (logf(1/r), logf(1/b)) of the first 7 golden pairs, Y = blueline reference table, fit, LUT.
bool ct_init(const Lib& lib, ColorTransform& ct, std::string& err);

// Same with explicit points (per-unit calibration): X, Y as n x 2 column-major.
bool ct_init_points(const Lib& lib, ColorTransform& ct, const std::vector<float>& X, const std::vector<float>& Y,
                    std::string& err);

// The Low Light harness's unit / reference points (n x 2 column-major), read from the library.
bool ct_golden_points(const Lib& lib, std::vector<float>& X, std::string& err);
bool ct_reference_points(const Lib& lib, std::vector<float>& Y, std::string& err);

// Intermediates of the fit (tests): column-major matrices
struct CtFitTrace {
    std::vector<float> K, D, mean, A, rhs, U, V, S, W0;
};
void ct_set_fit_trace(CtFitTrace* t);

// The RBF fit (0x1f0c928): W from X, Y (needs X, Y, n, sigma, lambda and the constants set). false = not available.
bool ct_fit(ColorTransform& ct, std::string& err);

// Builds the forward LUT (0x1f04554 with lambda $_3) from X, W.
void ct_build_lut(ColorTransform& ct, int n, float vmin, float vmax);

// RBF map f(p) as the LUT lambda evaluates it (0x1f0e324).
void ct_rbf_eval(const ColorTransform& ct, const float p[2], float out[2]);

// ForwardTransform 0x1f06bf4 (Halide 0x1f4f148): in = 3 planes (R, G, B) of n floats each (the 64 x 48 AWB stats),
// out likewise. arg = the Awb object's float (+4; 1.0): pixels with max(R, G, B, R', B') >= arg or R*G*B == 0 -> 0.
void ct_forward(const ColorTransform& ct, const float* in_rgb_planar, float* out, int n, float arg);

// BackwardTransform 0x1f064e8 (call site 0x1efce18): in = (ln u, ln v) of the FFCC illuminant estimate in the
// transformed space -> out = the same in the unit's space (the caller then takes expf of both).
void ct_backward(const ColorTransform& ct, const float in[2], float out[2]);

// TinySolver cost functor (0x1f1318c), exposed for tests: residual r (2), jacobian J (2 x 2 column-major) or null.
void ct_functor(const ColorTransform& ct, const float y[2], const double x[2], double r[2], double* J);

// Eigen-exact RBF kernel (0x1f0d608) for tests: A (na x 2), B (nb x 2) column-major -> K (na x nb column-major).
void ct_kernel(const ColorTransform& ct, const float* A, int na, const float* B, int nb, bool normalise,
               std::vector<float>& K);

}  // namespace awb
}  // namespace f71
