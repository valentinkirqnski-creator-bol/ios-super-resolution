// GCam 8.4.167 Night Sight AWB: the per-unit colour transform of the FFCC estimator (color_transform.cc),
// clean-room C++ reproduction (bit-exact vs Google's code in the emulator). Library: libgcastartup.so 8.4.167.
//
// Google's code (ELF vaddrs):
//   CreateColorTransform 0x1f048f8(unit points X, reference points Y, type 3, 16383, 2, ...)
//     type 3 ("RBF"): fit 0x1f0c928 -> RBF model {W n x 2 at +0x88, X at +0xa0, sigma 0.3, lambda 0.1}
//     forward LUT 0x1f04554 (64 x 64 x 2 over [ln(1/16383), ln(16383)]^2, lambda $_3 = RBF eval 0x1f0e324)
//   ForwardTransform 0x1f06bf4 -> Halide pipeline 0x1f4f148 (log-chroma LUT, bilinear, Halide fast_exp)
//   BackwardTransform 0x1f064e8 -> type 3: 0x1f0e42c = ceres TinySolver (LM, LDLT) inverting the RBF map,
//     cost functor 0x1f1318c (float RBF + analytic Jacobian).
// RBF map (log-chroma u = ln(G/R), v = ln(G/B)):  f(p) = p + sum_i k_i(p) W_i,
//     k_i = exp(-(d_i - min_j d_j) / sigma) / sum_j(...),  d_i = |p - X_i|   (Eigen float, exact op order).
// Every constant / table is read from the library at run time (Lib); nothing of Google's is stored here.
#pragma once
#include <cstdint>
#include <string>
#include <vector>
#include "f84_lib.h"

namespace f84 {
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
    // Eigen pexp (packet exp used by the RBF kernel)
    float ex_hi, ex_lo, ex_log2e, ex_c1, ex_c2, ex_p0, ex_p1, ex_p2, ex_p3, ex_p4, ex_p5, ex_mlo, ex_mhi;
    float k_alpha;                  // GEMM alpha of the squared-distance product (2)
    // Halide log / fast_exp polynomials of the LUT pipeline
    float hl_c[8];                  // even/odd coefficients as compiled (see ct_forward)
    float hl_ln2, hl_eps;
    uint32_t hl_mask;
    float hx_mlog2e, hx_mln2, hx_c[4];
    // ceres TinySolver options
    double ts_gtol, ts_ptol, ts_ftol, ts_cost, ts_radius, ts_dmin, ts_dmax, ts_third, ts_dblmin;
    int ts_maxit;
    // Eigen JacobiSVD / ColPivHouseholderQR tolerances of the fit (FLT_MIN, eps, sqrt(eps), 2 eps)
    float fit_flt_min, fit_eps, fit_sqrt_eps, fit_prec;
};

// Loads the constants above (pexp, Halide polynomials, TinySolver options) from the library.
bool ct_load_consts(const Lib& lib, ColorTransform& ct, std::string& err);

// Full init for the "nominal unit" convention of the Night Sight harness (unit calibration = blueline golden
// reference): X = (logf(1/r), logf(1/b)) of the first 7 golden pairs, Y = blueline reference table, fit, LUT.
bool ct_init(const Lib& lib, ColorTransform& ct, std::string& err);

// Same with explicit points (per-unit calibration): X, Y as n x 2 column-major.
bool ct_init_points(const Lib& lib, ColorTransform& ct, const std::vector<float>& X, const std::vector<float>& Y,
                    std::string& err);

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
}  // namespace f84
