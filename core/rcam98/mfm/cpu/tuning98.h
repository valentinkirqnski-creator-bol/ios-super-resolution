// tuning98.h - every tuning number of the RCam 9.8 merge, embedded (no library is read at run time).
//
// Values are exact float bit patterns (hex-float literals). The merge parameter tables, the alignment tile curve,
// the grid jitter tables, the resolve curve and the rejection variance scales are identical in the 9.8 and 8.4
// builds; the unblocker scale and the MergeOptions defaults are the 9.8 ones. Frame selection and the merge-method
// chooser run before the merge and keep the values of the selection code this engine was derived from.
#pragma once
#include <cstdint>

namespace rcam98 {
namespace tune {

struct CurvePt { float x, y; };

// ---- merge parameters p0..p13: defaults, then p0..p5 replaced by curves over x = snr * sqrt(N / 12)
constexpr float kParamDefaults[14] = {
    0x1p-2f,        0x1p+2f,        // 0.25, 4
    0x1.0624dep-10f, 0x1.cac084p-8f, // 0.001, 0.007
    0x1.8p+1f,      0x1.8p+0f,      // 3, 1.5
    0x1.8p+1f,      0x1p+2f,        // 3, 4
    0x1.780022p-2f, 0x1.8d09e8p+4f, // 0.367188, 24.8149185
    0x1.780022p-2f, 0x1.a0d3acp+4f, // 0.367188, 26.0516777
    -0x1.be6fcp+2f, 0x1.c1b288p+2f, // -6.97557068, 7.02652168
};
constexpr CurvePt kParamCurve0[] = {{0x1.ccccccp+2f, 0x1.51eb86p-2f}, {0x1.ccccccp+3f, 0x1p-2f}};   // (7.2, 0.33) (14.4, 0.25)
constexpr CurvePt kParamCurve1[] = {{0x1.59999ap+2f, 0x1.0cccccp+2f}, {0x1.6p+3f, 0x1p+2f}, {0x1.bp+4f, 0x1.8p+1f}};
constexpr CurvePt kParamCurve2[] = {{0x1.ccccccp-1f, 0x1.47ae14p-7f}, {0x1p+0f, 0x1.3a92a4p-10f}, {0x1.ccccccp+1f, 0x1.3a92a4p-10f},
                                    {0x1.933334p+3f, 0x1.0624dep-10f}, {0x1.bp+4f, 0x1.0624dep-10f}};
constexpr CurvePt kParamCurve3[] = {{0x1.ccccccp-1f, 0x1.cac084p-6f}, {0x1.59999ap+1f, 0x1.99999ap-6f},
                                    {0x1.59999ap+3f, 0x1.eb851ep-7f}, {0x1.bp+4f, 0x1.26e978p-7f}};
constexpr CurvePt kParamCurve4[] = {{0x1p+4f, 0x1.8p+1f}};   // (16, 3)
constexpr CurvePt kParamCurve5[] = {{0x1p+4f, 0x1.8p+0f}};   // (16, 1.5)
struct CurveRef { const CurvePt *pts; int n; };
constexpr CurveRef kParamCurves[6] = {{kParamCurve0, 2}, {kParamCurve1, 3}, {kParamCurve2, 5},
                                      {kParamCurve3, 4}, {kParamCurve4, 1}, {kParamCurve5, 1}};
// p14, p15: colour-difference multipliers; p16, p17: motion boost and its variance threshold; p18: motion threshold
constexpr float kColorDiff[2] = {0x1.1eb852p-4f, 0x1.666666p-2f};   // 0.07, 0.35
constexpr float kBoostVar[2] = {0x1.8p+2f, 0x1.9p+4f};              // 6, 25
constexpr float kMotionFactor = 0x1.a36e2ep-14f;                    // 1e-4
// the reference colour is forced to RGB when the base frame's SNR is at or below this
constexpr float kForceRgbSnr = 0x1.4p+3f;                           // 10
// unblocker: scale, offset (8 px tiles)
constexpr float kUnblockerScale = 1.0f;
constexpr float kUnblockerOffset = 0x1.ccccccp-2f;                  // 0.45 (float)

// ---- alignment tile size over the base SNR (piecewise linear, then the power of two at or below)
struct TilePt { float x; int32_t y; };
constexpr TilePt kAlignTileCurve[4] = {{0x1.fffffep-2f, 32}, {0x1p-1f, 64}, {0x1.599998p+1f, 64}, {0x1.59999ap+1f, 16}};

// ---- merge tile size (MergeOptions curve over the base SNR): one point
constexpr float kMergeTileX = 0.0f;
constexpr int kMergeTile = 16;

// ---- per-frame flow-grid jitter, in flow-stride units (frame index mod 10)
constexpr float kJitterX[10] = {-0x1.ccccccp-2f, -0x1.99999ap-5f, 0x1.666666p-2f, -0x1.333334p-3f, 0x1p-2f,
                                -0x1p-2f, 0x1.333334p-3f, -0x1.666666p-2f, 0x1.99999ap-5f, 0x1.ccccccp-2f};
constexpr float kJitterY[10] = {-0x1.ecb35cp-2f, -0x1.2777fep-7f, 0x1.da3bdcp-2f, 0x1.7de65ap-2f, -0x1.3d4418p-3f,
                                -0x1.f5ef1cp-3f, 0x1.d1001ap-3f, 0x1.185516p-3f, -0x1.905ddap-2f, 0x1.4c670ap-4f};

// ---- rejection: variance scale of the filtered values (green-only, RGB)
constexpr float kFilterVarianceGreen = 0.211665f;
constexpr float kFilterVarianceRgb = 0.0898866f;

// ---- resolve: demosaic blend range and the SNR -> green-keep curve
constexpr float kBlendStart = 3.0f, kBlendEnd = 4.0f;
constexpr CurvePt kResolveSnrCurve[3] = {{5.0f, 0.0f}, {20.0f, 0.5f}, {40.0f, 1.0f}};

// ---- frame selection
constexpr float kSelCenterRect[4] = {0x1p-2f, 0x1.8p-1f, 0x1p-2f, 0x1.8p-1f};   // x0, x1, y0, y1
constexpr float kSelIntervalLo = -0x1.0cccccp+0f, kSelIntervalHi = -0x1.e66666p-1f;
constexpr float kSelScoreHalf = 0x1p-1f, kSelBlurFloor = 0x1p+2f, kSelBlurExponent = -0x1.99999ap-3f;
constexpr float kSelTemporalSlope = -0x1.555556p-1f, kSelTemporalScale = 0x1.47ae14p-7f;
constexpr float kSelTemporalOne = 0x1p+0f, kSelTemporalFloor = 0x1.99999ap-4f;
constexpr float kSelNsToMs = 0x1.0c6f7ap-20f, kSelTimeNormMs = 0x1.388p+12f, kSelTimeDiv = 0x1.9p+6f, kSelTimeOne = 0x1p+0f;
constexpr double kSelZslNsPerMs = 0x1.e848p+19, kSelZslHalf = 0x1p-1, kSelZslMsPerNs = 0x1.12e0be826d695p-30;
constexpr int64_t kSelZslReferenceWindowNs = 10000000001LL;
constexpr float kSelBlurExposureMs = 0x1.4p+2f;
constexpr int kSelKeepCount[4] = {6, 11, 6, 8};
constexpr float kSelTetFactor[4] = {2.0f, 2.0f, __builtin_huge_valf(), __builtin_huge_valf()};
constexpr int kSelMfmMinValid = 4, kSelMfmMinValidNight = 6, kSelNightUxMode = 4;
constexpr float kSelSpatialRgbZoom = 1.5f;
constexpr float kSelCloseKey[3] = {66.0f, 313.5f, 990.0f};
constexpr float kSelCloseVal[3] = {205.0f, 700.0f, 1100.0f};
constexpr float kSelCloseMsToNs = 0x1.e848p+19f;

}  // namespace tune
}  // namespace rcam98
