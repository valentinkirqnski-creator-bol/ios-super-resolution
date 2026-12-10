// RCam 8.4 AE: LDR statistics at a trial TET (see f84_ae_ldr.cpp).
#pragma once
#include <cstdint>
#include "f84_ae_internal.h"

namespace f84 {
namespace ae {

struct LdrConsts {
    int chroma_g = 0, chroma_b = 0;        // 120, -100
    float chroma_scale = 0, inv255_sum = 0, c255_sum = 0;
    float s0_long[2] = {0, 0};             // 28, 18
    float inv255 = 0, clip_w = 0, resid_scale = 0, resid_amp = 0, c255 = 0;
    int32_t lb_table[2] = {0, 0};
    float tol[2] = {0, 0};                 // coarse 0.5, fine 0.05
    int iters[2] = {0, 0};                 // 32, 36
    float target_cap = 0;                  // 254.99
    float ds_inv255 = 0, ds_255 = 0;
    float lut_c_slope = 0, lut_c_off = 0, lut_c_div = 0, lut_c_scale = 0;
    int lut_radius = 0, lut_passes = 0;
    bool load(const Lib& lib);
};
const LdrConsts* ldr_consts(const Lib& lib);

// AE LDR sum pipeline (0x299705c): rgb u8 interleaved w x h, mask u8 w x h, wmap2 float 2-ch interleaved;
// out[0] = sum w * v^2, out[1] = sum w.
void ldr_sum(const LdrConsts& K, const uint8_t* rgb, const uint8_t* mask, const float* wmap2, int w, int h, float s0,
             int view, bool flip, float out[2]);
// The dark-pixel LUT (static table of 0x29875e0, built once by 0x298aba4).
void dark_lut(const LdrConsts& K, uint8_t lut[256]);

// TetToAvgLdrValue (0x2987af8).  purpose 0: AE target value of `which` (0 short, 1 long), sqrt of the weighted
// mean of the squared chroma-penalised LDR max, flipped for long, + min(lb, 0) * -table[which]
// (+ (2*clamp(resid*90.9, 0, 1) - 1) * 8.5 for long), clamped to [0, 255].  purpose 1: weighted mean of max(R,G,B)
// (clipped pixels weighted x0.001).  wmap2: 2-channel weight map of `which` (weight_map()).
float tet_to_avg_ldr_value(const Lib& lib, float tet, float log_brightness, float resid, const SplitHdr& s, int purpose,
                           int which, const float* wmap2, const float saturation[2], bool s0_flag);
// AvgLdrValueToTet (0x2983420): TET in [range[0], range[1]] whose purpose-0 value is within the tolerance of
// min(target, 254.99) (regula falsi in log TET; returns the last estimate when it does not converge).
float avg_ldr_value_to_tet(const Lib& lib, float target, float log_brightness, float resid, int which,
                           const SplitHdr& s, const float* wmap2, const float range[2], const float saturation[2],
                           bool fine, bool s0_flag, int* n_evals = nullptr);
// FinalizeAe's dark-pixel scores (0x29875e0) at `tet`: mask-weighted mean of lut[max(R,G,B)] / 255 without and
// with the weight map channel 0, each clamped to [0, 1].
void dark_scores(const Lib& lib, float tet, const SplitHdr& s, const float* wmap2, const float saturation[2],
                 float* unweighted, float* weighted);

}  // namespace ae
}  // namespace f84
