// GCam 8.4.167 Night Sight sky processing (sky_optimization.cc), clean-room reproduction.
//
// Gate: FinishShot sets FinishRawParams+0xb11 for ux_mode 4 (see_in_the_dark) && ShotParams.optimize_sky
// (phenotype camera.cuttle.sky; false on the Pixel 3 / blueline path) -> ProcessRawParams+0x4d2 -> ProcessRaw runs:
//   1. SegmentSky (0x2117614) in ProcessLowFrequency, on the int16 RGB image after RunLocalTonemapping
//      ("locally_tonemapped", 0..4095, the low-frequency resolution = 1/4 of the merge per axis):
//        a. gamma LUT to u8: lut[v] = round_away(powf(v / 4095, 1 / 2.2f) * 255), v clamped to [0, 4095]
//        b. cv::resize (OpenCV 3.4 INTER_LINEAR, u8 fixed point, NEON vertical rounding) to 256 x 256
//        c. v / 128 - 1 -> SkySegmenter network (n84_sky_nn.h) -> 256 x 256 sky probability
//        d. cv::resize (INTER_LINEAR, float) back to the image size
//        e. sky ratio = #(p > 0.5) / N; sky brightness = mean RGB / 32767 over those pixels
//        f. RefineSkyMask: manifold guided filter (GuidedFilterGenerated Halide pipeline) guided by the u8 image
//      DarkenSky (ChangeSkyTone 0x2118ca0) then modifies the image inside the mask.
//   2. Sky SNR + DenoiseSky (linear_yuv_composited_sky_denoise) in ProcessRaw.
#pragma once
#include <cstdint>
#include <string>
#include <vector>
#include "f84_lib.h"
#include "n84_sky_model.h"
#include "n84_sky_nn.h"

namespace sky {

struct SegmentOut {
    int W = 0, H = 0;
    std::vector<uint8_t> image_u8;       // H x W x 3 gamma-encoded guide image (step a)
    std::vector<uint8_t> net_in_u8;      // 256 x 256 x 3 (step b)
    std::vector<float> net_out;          // 256 x 256 (step c)
    std::vector<float> mask_raw;         // H x W (step d)
    float sky_ratio = 0.f;
    float brightness[3] = {0.f, 0.f, 0.f};
    bool brightness_valid = false;
};

// Steps a..e of SegmentSky. img: planar int16 RGB (c, y, x), W x H. interp: SegmentSky's resize mode argument
// (ProcessRawParams+0x25c; 1 = INTER_LINEAR in every run seen).
bool segment_sky_front(const Model& model, const int16_t* img, int W, int H, int interp, SegmentOut& out,
                       std::string& err);

// building blocks (exposed for tests)
void gamma_lut_u8(int white, float gamma, std::vector<uint8_t>& lut);
void cv_resize_linear_u8c3(const uint8_t* src, int sw, int sh, uint8_t* dst, int dw, int dh);
void cv_resize_linear_f32c1(const float* src, int sw, int sh, float* dst, int dw, int dh);
float refine_confidence(float p, float lo, float hi, float sharp);
bool sky_ratio_brightness(const float* mask, int W, int H, const int16_t* img, float thresh, int scale,
                          float& ratio, float rgb[3]);

// ---------------------------------------------------------------- whole sky chain (constants from the library)
struct SkyConsts {
    // SegmentSky options block ProcessLowFrequency builds (0x1fe1eb8..0x1fe1f54)
    float conf_lo = 0.3f, conf_hi = 0.5f, conf_sharp = 0.8f;    // RefineSkyMask confidence band
    float gf_spatial = 64.f, gf_luma = 0.001f, gf_chroma = 0.001f, gf_temporal = 1.f;
    bool refine = true, gf_smooth = true;
    int interp = 1;                     // ProcessRawParams+0x25c: resize mode of the network input (INTER_LINEAR)
    // sky denoise parameter block (ProcessRaw 0x1feb024: rodata 0x367660, 0x367020, 0x3692a0, 0.5)
    float dn[13] = {0};                 // [3] = sky_mask_threshold (0.75), [4..5] SNR ramp, [6..7] log-exposure ramp,
                                        // [12] strength reduction
    float min_sky_ratio = 0.015f;       // ProcessRaw 0x1feac60: sky denoise only when the sky ratio exceeds this
    std::vector<float> keys;            // sky denoise tuning map keys (SNR 5, 20, 40)
    std::vector<std::vector<float>> levels;   // per key: 5 levels x (strength, f2, f3)
};
bool sky_consts_load(const f84::Lib& lib, SkyConsts& k, std::string& err);

struct SkySegment {
    SegmentOut front;
    std::vector<float> confidence;      // RefineSkyMask guided-filter confidence
    std::vector<float> gf_out;          // GuidedFilterGenerated output
    std::vector<float> mask;            // final sky mask (W x H, [0, 1])
    bool refined = false;
};
// SegmentSky: front end + RefineSkyMask (confidence, guided filter, clamp to [0, 1]).
bool sky_segment(const Model& m, const SkyConsts& k, const int16_t* lin, int W, int H, SkySegment& out,
                 std::string& err);

// DarkenSky = ChangeSkyTone (0x2118ca0): tone parameters from the sky brightness (max of the 3 means), the scene
// value p1 = ProcessRawParams+0x484, snr = +0x488 and norm_exposure = +0x518; then, unless both biases are 0.5
// (absl-style approximate equality, eps 2^-18), every pixel of lin (planar int16, in place) is converted to HSV,
// V passes Schlick bias curves, and the result is mixed with the input by the mask.  Returns true if applied.
struct DarkenParams { float brightness_bias = 0.5f, contrast_bias = 0.5f; bool applied = false; };
DarkenParams darken_sky_params(const f84::Lib& lib, float p1, float snr, float norm_exposure, const float bright[3]);
bool darken_sky(const f84::Lib& lib, float p1, float snr, float norm_exposure, const float bright[3], const float* mask,
                int16_t* lin, int W, int H, int white, DarkenParams* out = nullptr);

// "Sky SNR" (0x211a2e4): central 7/8 of linear_luma (i16, LW x LH), mask sampled nearest from MW x MH.
float sky_snr(const int16_t* luma, int LW, int LH, const float* mask, int MW, int MH, float shot, float read);

// Sky denoise tuning at the given SNR: levels (5 x {strength, f2, f3}) after the strength reduction of 0x211a6d4.
// snr = ProcessRawParams+0x488 (the shot SNR), norm_exposure = +0x518.
void sky_denoise_levels(const SkyConsts& k, float sky_snr, float snr, float norm_exposure, float levels[5][3]);

// CompositeWithSkyMask (0x211a7fc): orig (W x H i16, in place) = mix(orig, update, w(mask)), mask MW x MH bilinear
// at 1/factor; w = (max(clamp(m, 0, 1), t) - t) / (1 - t).
void composite_with_sky_mask(const float* mask, int MW, int MH, const int16_t* update, int16_t* orig, int W, int H,
                             int factor, float thresh);

}  // namespace sky
