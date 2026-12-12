// RCam 7.1.015 Low Light / Astro sky processing (FinishRawParams+0x701 = 1), clean-room reproduction.
// Every constant and the network come from the user's libgcastartup.so 7.1.015 at run time (f71::Lib).
//
// Where it runs (ProcessRaw 0x117d7b4 / ProcessLowFrequency 0x117ab40, gates set by the prep 0x116b130):
//   PRP+0x1d9 = FRP+0x701 (sky on), PRP+0x1f8 = !absl flag 0x23ccf30 (DarkenSky on; default on),
//   PRP+0x1f9 = !absl flag 0x23ccf38 (sky luma denoise on; default on), PRP+0x1fc = FRP+0x680 (DarkenSky p1),
//   PRP+0x4c = FRP+0x684 (SegmentSky mode, 3 in every run seen).
//   low frequency image (int16 planar RGB, 0..4095, merge / 2^PRP+0x120 per axis):
//     ... EndExposureFusion -> Dehaze (0x1184ed4)
//     -> SegmentSky (0x1258fe4) on the dehazed image          [segment_sky]
//     -> DarkenSky (0x125a810) in place on the same image      [darken_sky]
//     -> GlobalCurve (0x1184cc4; still applied in sky mode, same LUT) -> Apply3DLut0 -> ApplyColorMatrix1 ...
//   full resolution luma:
//     LumaDenoise0 (normal) and LumaDenoise1 (sky: same input / s0 / s1, levels from sky_denoise_levels)
//     -> CompositeWithSkyMask (0x125b678): LD0 output = mix(LD0, LD1, w(mask)), factor 2^PRP+0x120
//     -> GuidedUpsampleTo8Bit
#pragma once
#include <cstdint>
#include <string>
#include <vector>
#include "f71_lib.h"
#include "sky71_model.h"

namespace f71 {
namespace sky {

// ---------------------------------------------------------------- constants (read from the library)
struct Consts {
    // SegmentSky options block (ProcessLowFrequency 0x117b1e0..0x117b21c: rodata 0x17c140 + mov immediates)
    float conf_lo = 0.3f, conf_hi = 0.5f, conf_sharp = 0.8f;   // RefineSkyMask confidence band
    float smooth = 1.f;                                         // != 0: smooth (3-stage) upsampling in the GF
    float gf_spatial = 64.f, gf_luma = 0.001f, gf_chroma = 0.001f;
    float gf_temporal = 1.f;                                    // RefineSkyMask immediate (0x12587e0)
    bool refine = true;
    // DarkenSky maps (0x125aa08.., 0x125aae4..)
    float map1_k[6], map1_v[6];         // keyed by p1  (rodata 0x17ca50, 0x17bc70, 0x17a660)
    float mapB_k[4], mapB_v[4];         // keyed by max sky brightness (rodata 0x17c150, 0x17e4e0)
    double third_pi = 0, two_pi = 0, pi = 0;   // 0x179fe0, 0x179f98 (HSV helper 0x12580a0), 0x178840
    // ProcessRaw 9-float block (rodata 0x17a430, 0x17def0, 1.0 at 0x1181cc4):
    //   [0] composite threshold, [1..4] revert factors, [5..8] strength factors of the sky luma denoise
    float block[9];
};
bool consts_load(const Lib& lib, Consts& k, std::string& err);

// ---------------------------------------------------------------- SegmentSky
struct Segment {
    int W = 0, H = 0;
    std::vector<uint8_t> image_u8;       // H x W x 3 gamma image (0x125a2e0)
    std::vector<uint8_t> net_in_u8;      // 256 x 256 x 3 (cv::resize INTER_LINEAR)
    std::vector<float> net_out;          // 256 x 256 network output
    std::vector<float> mask_raw;         // H x W (cv::resize INTER_LINEAR float)
    std::vector<float> confidence;       // RefineSkyMask confidence
    std::vector<float> gf_out;           // GuidedFilterGenerated output
    std::vector<float> mask;             // final mask (refined, clamped to [0, 1])
    float ratio = 0.f;                   // #(mask_raw > 0.5) / N
    float bright[3] = {0.f, 0.f, 0.f};   // mean RGB / 32767 over those pixels (left 0 when none)
};
// img: planar int16 RGB (c, y, x), W x H, the dehazed low-frequency image. mode = PRP+0x4c (only 3 supported).
bool segment_sky(const Model& m, const Consts& k, const int16_t* img, int W, int H, int mode, Segment& out,
                 std::string& err);

// building blocks (exposed for tests)
void gamma_lut_u8(int white, float gamma, std::vector<uint8_t>& lut);
void cv_resize_linear_u8c3(const uint8_t* src, int sw, int sh, uint8_t* dst, int dw, int dh);
void cv_resize_linear_f32c1(const float* src, int sw, int sh, float* dst, int dw, int dh);
float refine_confidence(float p, float lo, float hi, float sharp);
void ratio_brightness(const float* mask, int W, int H, const int16_t* img, float& ratio, float rgb[3]);

// ---------------------------------------------------------------- DarkenSky (0x125a810)
// bias of the Schlick curve applied to HSV value; p1 = PRP+0x1fc, bright = SegmentSky brightness.
float darken_bias(const Consts& k, float p1, const float bright[3]);
// HSV helper 0x12580a0: rgb in [0, 1] -> {hue (radians), S, V}
void hsv71(const Consts& k, const float rgb[3], float out[3]);
// In place on img (planar int16 RGB), mask W x H. white = 4095 (DarkenSky's w1).
void darken_sky(const Consts& k, float p1, const float bright[3], const float* mask, int16_t* img, int W, int H,
                int white);

// ---------------------------------------------------------------- sky luma denoise + composite
// 0x125b5fc: sky LumaDenoise levels from the normal ones (PRP+0x50: strength[4], revert[4]).
void sky_denoise_levels(const Consts& k, const float strength[4], const float revert[4], float out_strength[4],
                        float out_revert[4]);
// 0x125b678: orig (W x H, row stride `stride`, in place) = mix(orig, update, w), w = (max(clamp01(m), t) - t) / (1 - t),
// m = bilinear sample of mask (MW x MH) at 1/factor, t = k.block[0].
void composite_with_sky_mask(const float* mask, int MW, int MH, const int16_t* update, int ustride, int16_t* orig,
                             int ostride, int W, int H, int factor, float thresh);

// ---------------------------------------------------------------- entry for the finishing driver
struct Params {
    bool darken = true;                  // PRP+0x1f8
    bool denoise = true;                 // PRP+0x1f9
    float p1 = -999.f;                   // PRP+0x1fc (= FRP+0x680)
    int mode = 3;                        // PRP+0x4c (= FRP+0x684)
    int white = 4095;
};
struct State {
    Segment seg;
    bool ok = false;
};
// Low-frequency part: called with the dehazed planar RGB at the point ProcessLowFrequency calls SegmentSky;
// runs SegmentSky and (if p.darken) DarkenSky in place on rgb.
bool sky_low_frequency(const Lib& lib, const Model& m, const Consts& k, const Params& p, int16_t* rgb, int W, int H,
                       State& st, std::string& err);
// Whether ProcessRaw runs the sky luma denoise (sky on && p.denoise && block[0] != 1).
bool sky_denoise_enabled(const Consts& k, const Params& p);
// Full-resolution part: after LumaDenoise0 (ld0, in place) and LumaDenoise1 (ld1, run with sky_denoise_levels):
// composite with the segment mask, factor = 1 << PRP+0x120.
// app speed: rows [y0, y1) where the composite reads ld1 (weight > 0); y0 == y1: none (see sky71.cpp)
void sky_rows(const Consts& k, const State& st, int W, int H, int factor, int& y0, int& y1);
void sky_composite(const Consts& k, const State& st, const int16_t* ld1, int ustride, int16_t* ld0, int ostride,
                   int W, int H, int factor);

}  // namespace sky
}  // namespace f71
