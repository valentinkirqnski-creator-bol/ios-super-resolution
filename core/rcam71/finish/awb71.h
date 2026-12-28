// RCam 7.1.015 AWB (FFCC, blueline model) as Low Light runs it on the base frame: clean-room C++ reproduction of
// CreateAwbHelper 0xc5b298 (static, model 1, 1, tuning[0]) + AwbHdrPlusHelper::Run 0xc5c95c(helper, raw view, frame
// metadata, gain map, AwbInfo*, float* log_scene_brightness) with Kalman filtering off (0xc5c95c -> 0xc5c744, w4 = 0),
// bit-exact vs the reference's code in the emulator (RunAwbOnBaseFrame 0xc33aac). Library: the 7.1 library 7.1.015
// (md5 7c27ee64010d96106f4673ebcb68b5b1); the model JSON, its four tables, every constant and the colour-matrix
// literals are read from the library at run time.
//
// Chain (awb71.cpp; module files in parentheses):
//   AwbStats::Run 0xc61c90 -> AwbStatsRawHalide 0xc7cdbc                                  (awb71_stats)
//   log scene brightness 0xc7c4f4 (extent enabled)
//   forward colour transform 0xc6518c -> ForwardTransformRgbHalide 0xcb64f4                (awb71_ct)
//   brightness-bin weights 0xc5e408 -> 0xcba874
//   FFCC 0xc5edc0: FeaturizeImageHalideF 0xca68fc (all-ones mask -> histogram channels 0, 1; face mask -> 2, 3)
//                                                                                          (awb71_feat)
//     FuseModelHalide 0xcb8628, EvaluateModelHalide 0xc9d294                               (awb71_eval)
//     ellipse constraint 0xc708ec, expf
//   RunCore 0xc5e14c: logf, BackwardTransform 0xc64ea0 (ceres TinySolver), expf, |gain| <= 1e-5 check (awb71_ct)
//   AwbInfo builder 0xc5c880 -> CcmInterp 0xc6289c                                         (awb71_ccm)
//
// Scope / refusals (run_awb returns false with a reason instead of approximating):
//   * faces: FrameMetadata+0x80 (face list) must be empty - the face mask is then all zero (face detection
//     results are not an input here);
//   * raw width / height such that the stats grid fails in the reference's pipeline -> false (as the reference's Run);
//   * models with spatial_denoise, post_adjustment, soft splatting, extent or face disabled are refused (the
//     library's blueline model has none of these);
//   * the forward transform's scalar tail (stats grid width not a multiple of 8) is not reproduced -> refused
//     (the blueline model's grid is 64 x 48).
#pragma once
#include <cstdint>
#include <string>
#include <vector>
#include "f71_lib.h"

namespace f71 {

struct AwbInput {
    // RawView (rcam::RawImage view; harness: 10-bit sensor scale = DNG raw >> shift so that white == 1023):
    // +0x10 width, +0x14 height, +0x28 row stride (elements), +0x40 data (u16)
    const uint16_t* raw = nullptr;
    int width = 0, height = 0, stride = 0;
    // StaticMetadata: +0x130 white level (AWB scale, 1023), +0x134 bayer pattern (RCam enum: 1 RGGB, 2 BGGR,
    // 3 GRBG, other GBRG), +0x60 sensor id (selects the colour-matrix literals; device = blueline)
    int white_level = 1023;
    int bayer = 0;
    int sensor_id = 0;
    // FrameMetadata: +0x00 exposure time (ms), +0x04 analog gain, +0x08 digital gain (TET = (exp * again) * dgain),
    // +0xC0 black levels per raw plane position 2 * (y & 1) + (x & 1) (AWB scale), +0x80 faces (must be empty)
    float exposure_ms = 0.f, analog_gain = 1.f, digital_gain = 1.f;
    float black[4] = {0.f, 0.f, 0.f, 0.f};
    // SpatialGainMap: f32 [gm_h][gm_w][4] (R, Gr, Gb, B); nullptr = unity 17 x 13 (the harness' map)
    const float* gain_map = nullptr;
    int gm_w = 0, gm_h = 0;
};

struct AwbResult {
    // AwbInfo (0x3c bytes, FrameMetadata+0x24): +0x00 color_temp, +0x04 gains[4] (R, Gr, Gb, B),
    // +0x14 rgb2rgb[9] (row-major), +0x38 method (1 = auto)
    float color_temp = 0.f;
    float gains[4] = {0.f, 0.f, 0.f, 0.f};
    float rgb2rgb[9] = {0.f};
    int32_t method = 0;
    uint8_t awb_info[0x3c] = {0};   // the struct bytes as the reference writes them
    float log_scene_brightness = 0.f;  // Run's float* output
    // neutral point as RunAwbOnBaseFrame / the harness store it (FrameMetadata+0x60): 1/r, 2/(g1+g2), 1/b
    float neutral[3] = {0.f, 0.f, 0.f};
    // intermediates (diagnostics / tests)
    float weights[4] = {0.f, 0.f, 0.f, 0.f};
    float ffcc_mu[2] = {0.f, 0.f};      // EvaluateModel mean (before the ellipse)
    float ffcc_rb[2] = {0.f, 0.f};      // FFCC output exp(mu') (before the backward transform)
    float rb[2] = {0.f, 0.f};           // RunCore output gains r, b
};

// Returns false (err set) where the reference's Run returns false or where the input is out of the reproduced scope.
bool run_awb(const Lib& lib, const AwbInput& in, AwbResult* out, std::string* err);

namespace awb {   // module test hooks (tests/t_awb71_*.py)
struct AwbModelParams {
    float first = 0, bin = 0, pad = 0;   // FFCC (helper+0x150) +0x230 / +0x234 / +0x23c
    bool constrain = false;              // FFCC +0x240
    float ell[7] = {0};                  // FFCC +0x250: W (column-major), b, alpha
    std::vector<float> lbins;            // helper+0x6f4
    float p0 = 0, tuning0 = 0, lsb_milli = 0, lsb_eps = 0, gain_min = 0;   // helper+4, helper+0x888, literals
    int grid_w = 0, grid_h = 0;
};
bool awb_model_params(const Lib& lib, AwbModelParams* p, std::string& err);
float awb_scene_brightness(const AwbModelParams& p, const float* g, int n, float tet);   // 0xc7c4f4 + 0xc7c628
void awb_bin_weights(const std::vector<float>& bins, float lsb, float w[4]);              // 0xcba874
void awb_fuse(const float* ext, const float* base, int n, const float w[4], float* out);  // 0xcb8628 (one table)
void awb_ellipse(const float E[7], const float mu[2], float out[2]);                      // 0xc708ec
}  // namespace awb

}  // namespace f71
