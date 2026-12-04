// GCam 8.4.167 Night Sight AWB: the illuminant-dependent colour matrix (rgb2rgb) of AwbHdrPlusHelper,
// clean-room C++ reproduction (bit-exact vs Google's code in the emulator). Library: libgcastartup.so 8.4.167.
//
// Google's code (ELF vaddrs):
//   helper ctor 0x1ef66a8 (CreateAwbHdrPlusHelper 0x1ef73f0): 7 "lights" {int id, float pt[2], float M[9]}:
//     id / pt = the unit calibration points of 0x1efbdf4 (pt = (logf(1/r), logf(1/b)), the RBF transform's X),
//     M = per-illuminant 3x3 literals materialised in code (blueline branch 0x1ef88b8..0x1ef8d10, csel on
//     sensor id == 0; packed into the lights at 0x1ef8ed4..0x1ef90b0).
//   CCM init 0x1f0402c(helper+0xbd0, &lights): copy lights (+8); table (+0x20) = lights with id 4 or 8;
//     line (+0x38) = LineFit 0x1f01bf8(lights):
//       0x1f01e90: ceres::Solve 0x26ca6f4 of y = a x + b over the lights with id != 4, 8 (residual 0x1f03dc4:
//         r = y - (b + a x), double), LM + jacobi scaling + SPARSE_NORMAL_CHOLESKY (CHOLMOD simplicial LDL');
//         origin (0, (float)b), direction normalise(((float)(-b / a), 0) - origin) in float.
//       entries (+0x10) = those lights with pt projected onto the line, std::sort by CCT (table 0x36f790[id]).
//   CcmInterp 0x1f0425c(obj, &x, out M (column-major 3x3), float* signed_dist):
//     p = projection of x on the line; d = |p - x|^2; closest table entry strictly closer than d -> its M,
//     else 0x1f0249c: M interpolated along the sorted line entries at p (middle row = 1 - others).
//   AwbHdrPlusHelper::Run 0x1efb778 glue (0x1efb858..0x1efb92c): m = fmin(b < r ? b : r, 1),
//     gains (r/m, 1/m, 1/m, b/m), x = (logf r, logf b), rgb2rgb (row-major) = transpose(out), method 1.
// Every constant / table is read from the library at run time (Lib); nothing of Google's is stored here.
#pragma once
#include <cstdint>
#include <string>
#include <vector>
#include "f84_lib.h"

namespace f84 {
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

struct CcmLine {                     // 0x28-byte line object
    float o[2] = {0.f, 0.f};         // origin
    float d[2] = {0.f, 0.f};         // unit direction
    std::vector<CcmLight> entries;   // fit lights projected onto the line, sorted by CCT
};

struct CcmTable {                    // helper+0xbd0
    bool init = false;
    std::vector<CcmLight> lights;    // +0x08
    std::vector<CcmLight> table;     // +0x20: lights with id 4 or 8 (off-locus illuminants)
    CcmLine line;                    // +0x38
    CcmFitInfo fit;
    uint32_t cct[8] = {0};           // sort keys (0x36f790)
};

// Per-illuminant matrices of the helper ctor for the blueline model (sensor_id: StaticMetadata+0x60).
bool ccm_load_matrices(const Lib& lib, int sensor_id, std::vector<CcmLight>& m7, std::string& err);

// LineFit 0x1f01bf8 (ceres replica): lights -> line. cct = the 8 sort keys. false = Google CHECK-fails
// (fewer than 2 fit lights, |a| <= 2^-23, |a| >= FLT_MAX, NaN, unusable solution) or fewer than 3 lights.
bool ccm_fit_line(const std::vector<CcmLight>& lights, const uint32_t cct[8], CcmLine& line, CcmFitInfo* info,
                  std::string& err);

// 0x1f0402c with explicit lights (id, pt, M).
bool ccm_init_lights(const Lib& lib, const std::vector<CcmLight>& lights, CcmTable& t, std::string& err);

// Full init for the Night Sight harness convention (unit calibration = blueline golden reference, sensor 0):
// lights = 7 x {id i, X_i of the colour transform (ct_init), M_i}.
bool ccm_init(const Lib& lib, CcmTable& t, std::string& err, int sensor_id = 0);

// Same with explicit unit points X (n x 2 column-major, as ColorTransform::X), n == 7.
bool ccm_init_points(const Lib& lib, const std::vector<float>& X, CcmTable& t, std::string& err, int sensor_id = 0);

// CcmInterp 0x1f0425c: x = (ln r, ln b) -> out (column-major 3x3 as Google stores it); signed_dist (optional):
// +-|p - x| (+ when x[1] > p[1]).
void ccm_interp(const CcmTable& t, const float x[2], float out[9], float* signed_dist = nullptr);

// Run glue: estimator gains r, b -> AwbInfo gains (4) and the interpolation point (logf r, logf b).
void ccm_gains(float r, float b, float gains[4], float x[2]);

// AwbInfo rgb2rgb (row-major) from the interpolation output.
void ccm_rgb2rgb(const float out[9], float rgb2rgb[9]);

}  // namespace awb
}  // namespace f84
