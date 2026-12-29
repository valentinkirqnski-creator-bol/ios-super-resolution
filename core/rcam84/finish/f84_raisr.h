// RCam 8.4.167 ResampleRAISR2020 (FinishShot resampling method 2), our own clean-room reimplementation.
//
// Every piece of RCam data it needs (the nano-RAISR 5x5 filter bank, the hash thresholds / angle configuration,
// the randomness LUT, the compositer parameters and the code-encoded constants of the luma / structure-tensor
// pipelines) is read at run time from the 8.4.167 library through f84::Lib; nothing is stored in this source.
//
// Layout conventions: RGB images interleaved u8, pixel (x, y) channel c at [(y * w + x) * 3 + c], dense rows;
// single planes u8 at [y * w + x]; feature planes stacked plane-major ([k][y][x]).
//
// Algorithm (2x, the zoom-2x case RCam uses: 2016x1512 -> 4032x3024):
//   Y      = (77 R + 150 G + 29 B) >> 8                             (RgbxToLuma)
//   cheapY = Resample(Y, Lanczos-3, 2x)                             (rcam Resample: int8 Q6 taps, vertical pass first)
//   F      = structure-tensor features of Y (strength, coherence, angle bin)
//   sel    = hash(F) on the 2x grid; Yr = 4-phase 5x5 filters(Y, sel)   (nano RAISR, per-shift)
//   Ys     = SharpenDOG(Yr, randomness LUT, 3, 0, strength_mid)     (census -> LUT -> pyramid blend weights)
//   Yc     = Composite(cheapY, Ys)                                   (census mismatch + randomness -> blend)
//   Yp     = Resample(Yc, Lanczos-3, final size)                     (identity at exactly 2x)
//   RGBup  = Resample(RGB, Lanczos-3, final size)
//   out    = sat(RGBup + Yp - luma(RGBup))                           (ReplaceLuma)
#pragma once
#include <cstdint>
#include <string>
#include <vector>

#include "f84_lib.h"

namespace f84 {

struct RaisrConsts {
    bool ok = false;
    int gray_w[3] = {0, 0, 0};             // luma weights (RgbxToLuma movi immediates)
    // structure tensor (code constants of the tensor pipeline)
    float half = 0, one = 0, f255 = 0, eps = 0, f127 = 0;
    int atan_c0 = 0, atan_c1 = 0;
    // 2x configuration (raisr2020 config builder for factor 2)
    int num_angles = 0, n_str = 0, n_coh = 0, taps = 0, n_shifts = 0, n_filters = 0;
    float hash_thr[4] = {0, 0, 0, 0};      // strength lo/hi, coherence lo/hi
    std::vector<int16_t> filters;          // [n_shifts][n_filters][taps][taps]
    // compositer (RaisrCompositer params {0.7, 1.0, 3.0, -0.25} as the pipeline receives them)
    float comp_f[4] = {0, 0, 0, 0};
    uint8_t randomness_lut[256] = {0};
};

// Reads every constant from the library. Cached by the caller (cheap: a few KB).
bool raisr_load_consts(const Lib& lib, RaisrConsts& k, std::string& err);

// Whole ResampleRAISR2020. Output size = ((int)(s * w), (int)(s * h)) with s = max(out_w / w, out_h / h) (float), as
// RCam computes it; out_w/out_h are updated to the produced size. Reproduced: the exact 2x case (output 2w x 2h),
// which is what RCam's zoom-2x finishing requests (2016x1512 -> 4032x3024). Any other size returns false with err
// (RCam's s < 2, 2 < s < 3 and 3x / 4x branches are not reproduced).
bool resample_raisr2020(const Lib& lib, const uint8_t* rgb, int w, int h, int& out_w, int& out_h,
                        std::vector<uint8_t>& out, std::string& err);
bool resample_raisr2020(const RaisrConsts& k, const uint8_t* rgb, int w, int h, int& out_w, int& out_h,
                        std::vector<uint8_t>& out, std::string& err);

// Our own driver for any enlargement of a finished picture (w x h -> out_w x out_h, neither side smaller): the exact
// 2x case is resample_raisr2020 itself; above it, that 2x picture is enlarged to the rest with the Lanczos-3
// resampler; below 2x, or with raisr = false or no library (lib = nullptr), Lanczos-3 alone.
bool enlarge_rgb8(const Lib* lib, bool raisr, const uint8_t* rgb, int w, int h, int out_w, int out_h,
                  std::vector<uint8_t>& out, std::string& err, bool* raisr_used = nullptr);

// ---- individual stages (exported for the tests) ----
void raisr_luma(const RaisrConsts& k, const uint8_t* rgb, int w, int h, uint8_t* y);
// rcam Resample with LanczosKernel<3> (resample.cc generic path), nc interleaved channels.
void raisr_lanczos3(const uint8_t* src, int w, int h, int nc, uint8_t* dst, int ow, int oh);
void raisr_features(const RaisrConsts& k, const uint8_t* y, int w, int h, uint8_t* feat /* 3*w*h */);
void raisr_hash(const RaisrConsts& k, const uint8_t* feat, int w, int h, uint8_t* sel /* 4*w*h */);
void raisr_apply(const RaisrConsts& k, const uint8_t* y, int w, int h, const uint8_t* sel, uint8_t* out);
void raisr_sharpen_dog(const uint8_t* in, int w, int h, const uint8_t lut[256], int baseline, int strength_high,
                       int strength_mid, uint8_t* out);
void raisr_composite(const uint8_t* fallback, const uint8_t* raisr, int w, int h, const uint8_t lut[256], int p_a,
                     int p_b, int p_c, int p_d, uint8_t* out);
void raisr_replace_luma(const RaisrConsts& k, const uint8_t* rgb, const uint8_t* new_y, int w, int h, uint8_t* out);

}  // namespace f84
