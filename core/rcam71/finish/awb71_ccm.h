// RCam 7.1.015 Low Light AWB: the illuminant-dependent colour matrix (rgb2rgb) of AwbHdrPlusHelper,
// clean-room C++ reproduction (bit-exact vs the reference's code in the emulator). Library: the 7.1 library 7.1.015.
//
// the reference's code (ELF vaddrs):
//   helper ctor 0xc5b3c4 (CreateAwbHelper 0xc5b298): 7 "lights" {int id, float pt[2], float M[9]} (48 bytes):
//     id / pt = the unit calibration points of the colour transform (pt = (logf(1/r), logf(1/b)), its X),
//     M = per-illuminant 3x3 literals materialised in code (device branches; blueline = 0x199b74c/0x199b8a8 true,
//     then cbz on the sensor id (StaticMetadata+0x60) at 0xc5b98c: sensor 0 -> 0xc5bbd8, else 0xc5b990; both
//     join at 0xc5bfac; the 7 matrices are the stack block sp+0x1a0 (0x24 bytes each) passed to 0xc5cf9c).
//   CCM init 0xc624d0(helper+0xb70, &lights):
//     +0x08 lights (copy); +0x50 line {o[2], d[2]} = LineFit 0xc62610(lights):
//       ceres::Solve 0x1696118 of y = a x + b over the lights with id != 4, 8 (residual functor vtable 0x246e130:
//       r = y - (b + a x), double), LM + jacobi scaling + SPARSE_NORMAL_CHOLESKY; CHECKs: >= 2 residuals,
//       !isnan(a), |0 - a| > FLT_EPSILON, |a| < FLT_MAX, summary.IsSolutionUsable();
//       origin (0, (float)b), direction = normalise(((float)(-b / a), 0) - origin) (0xc63f50: divide by sqrt of the
//       squared norm unless that is <= 0).
//     +0x20 entries = lights with id != 4, 8, pt projected onto the line (0xc62f44: p = o + d * (d . (x - o))),
//       libc++ std::sort 0xc62f94 by projected pt.x ascending;
//     +0x38 table = lights with id 4 or 8 (unprojected).
//   CcmInterp 0xc6289c(obj, &x, out M (column-major 3x3), float* signed_dist):
//     p = projection of x; i = 0xc62944: index of the first entry with p.x < entry.x (n if none);
//     d = |p - x|^2; signed_dist = sqrt(d) * (x[1] > p[1] ? 1 : -1);
//     0xc629ac: the table entry strictly closer to x than d (the closest) -> its M; else 0xc62a80: i == 0 -> first
//     entry's M, i == n -> last entry's M, else linear in x between entries i-1, i (middle row = 1 - others).
//   AwbInfo builder 0xc5c880(x8 AwbInfo*, x0 &{r, b}, x1 helper+0xb70): m = fmin(b < r ? b : r, 1),
//     gains (r/m, 1/m, 1/m, b/m), x = (logf r, logf b), rgb2rgb (row-major) = transpose(out), method 1, CCT 0.
// Every constant / table is read from the library at run time (Lib); nothing of the reference's is stored here.
#pragma once
#include <cstdint>
#include <string>
#include <vector>
#include "f71_lib.h"

namespace f71 {
namespace awb {

struct CcmLight {                    // the 48-byte entry: {int id, float pt[2], float M[9] (column-major)}
    int id = 0;
    float pt[2] = {0.f, 0.f};
    float m[9] = {0.f};
};

struct CcmFitInfo {                  // ceres result of the line fit (diagnostics / tests)
    double a = 0.0, b = 0.0;         // y = a x + b
    int iterations = 0, evaluations = 0;
    std::vector<double> candidates;  // (a, b) of every candidate point evaluated (2 per candidate)
    std::string termination;
};

struct CcmLine {                     // 16-byte line object (helper+0xb70+0x50)
    float o[2] = {0.f, 0.f};         // origin
    float d[2] = {0.f, 0.f};         // unit direction
};

struct CcmTable {                    // helper+0xb70
    bool init = false;               // +0x00
    std::vector<CcmLight> lights;    // +0x08
    std::vector<CcmLight> entries;   // +0x20: fit lights projected onto the line, sorted by x
    std::vector<CcmLight> table;     // +0x38: lights with id 4 or 8 (off-locus illuminants)
    CcmLine line;                    // +0x50
    CcmFitInfo fit;
};

// Per-illuminant matrices of the helper ctor, blueline branch (sensor_id: StaticMetadata+0x60).
bool ccm_load_matrices(const Lib& lib, int sensor_id, std::vector<CcmLight>& m7, std::string& err);

// LineFit 0xc62610 (ceres replica): lights -> line. false = the reference CHECK-fails (fewer than 2 fit lights,
// NaN / ~0 / huge slope, unusable solution).
bool ccm_fit_line(const std::vector<CcmLight>& lights, CcmLine& line, CcmFitInfo* info, std::string& err);

// 0xc624d0 with explicit lights (id, pt, M).
bool ccm_init_lights(const std::vector<CcmLight>& lights, CcmTable& t, std::string& err);

// Same with explicit unit points X (n x 2 column-major, as ColorTransform::X), n >= number of lights (7).
bool ccm_init_points(const Lib& lib, const std::vector<float>& X, CcmTable& t, std::string& err, int sensor_id = 0);

// Full init for the Low Light harness convention (blueline, unit calibration = golden reference):
// lights = 7 x {id i, X_i of the colour transform (ct_init), M_i}.
bool ccm_init(const Lib& lib, CcmTable& t, std::string& err, int sensor_id = 0);

// CcmInterp 0xc6289c: x = (ln r, ln b) -> out (column-major 3x3 as the reference stores it); signed_dist (optional).
void ccm_interp(const CcmTable& t, const float x[2], float out[9], float* signed_dist = nullptr);

// AwbInfo builder glue: estimator gains r, b -> AwbInfo gains (4) and the interpolation point (logf r, logf b).
void ccm_gains(float r, float b, float gains[4], float x[2]);

// AwbInfo rgb2rgb (row-major) from the interpolation output.
void ccm_rgb2rgb(const float out[9], float rgb2rgb[9]);

}  // namespace awb
}  // namespace f71
