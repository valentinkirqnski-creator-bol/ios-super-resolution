// GCam 8.4.167 finishing reproduction, BACK half of ProcessRaw (our own clean-room re-implementation):
//   SubtractStrayLight output (log-linear RGB, i16) -> RunLocalTonemapping (exposure fusion of n synthetic
//   exposures + dimming) -> Dehaze -> global tone curve -> 3D LUT (-> YUV) -> GuidedUpsampleTo8Bit -> u8 RGB.
// Buffers are planar numpy order [c][y][x] (Halide dim 0 = x), unless stated otherwise.
// Every stage function mirrors the arguments of the GCam pipeline / C++ routine it reproduces.
#pragma once
#include <cstdint>
#include <string>
#include <vector>

namespace f84 {

class Lib;

// ---------------------------------------------------------------- constants read from the library
struct BackConsts {
    // RunLocalTonemapping (0x20f03d4) level gating: a level of size W x H with s = 1/max(W,H) gets local contrast
    // ("lcf") when lcf_lo <= s <= lcf_hi and detail compression ("dhs") when dhs_lo <= s <= dhs_hi.
    float lcf_lo = 0, lcf_hi = 0, dhs_lo = 0, dhs_hi = 0;
    float hce_k = 0;            // -1/3 (hce strength vs level: clamp((log2(s) + 3) * hce_k, 0, 1))
    int lcf_gain_lo = 0, lcf_gain_hi = 0;   // local-contrast gains (/256) for lcf map value 0 and 256
    // ComputeDimmingMap (0x20ef9a4) / DimmingHalide (0x210b550)
    float dim_strength = 0;     // 0.75
    float dim_k = 0;            // 10.8: multiplier = round(strength * dim_k)
    int dim_thr = 0;            // 23: |se - blur(se)| threshold
    int dim_max = 0;            // 4096
    int dim_ceil = 0;           // 192: EndExposureFusion dimming_map_ceil
    // Dehaze (0x1ff7420)
    float dh_c[12] = {0};       // 0.001, 172, 0.6, 1.2, 4095, -0.001, 0.996, 0.97, 1.3, 1/4095, 1.5, 3137
    double dh_log_off = 0, dh_log_mul = 0;   // log2 weight: (log2(i) + off) * mul
    int dh_white_fallback = 0;  // 4095 index clamp (global int read through a GOT pointer)
    // GuidedUpsampleTo8Bit (0x2038b68)
    std::vector<uint8_t> dither;   // 16 rows x 128 ordered dither (u8)
    int yuv2rgb[4] = {0};          // Q12 YUV->RGB: R += V*c0, G += U*c1 + V*c2, B += U*c3 (3225, -541, -959, 5360)
};
bool back_load_consts(const Lib& lib, BackConsts& k, std::string& err);

// ---------------------------------------------------------------- log-linear helpers (int16 encoding)
int ll_decode(int v);           // log-linear i16 -> linear (15-bit)
int ll_encode(int linear);      // linear -> log-linear

// ---------------------------------------------------------------- exposure fusion pipelines
// BeginExposureFusionHalide (0x20f24a0): rgb [3][H][W] log-linear; tonemap/weight curves [n][4096];
// lcf_map [H][W] u8; outputs l_pyramid_fused_0 [H][W] and g_pyramid_1 [2n][(H+1)/2][(W+1)/2].
void fusion_begin(const BackConsts& k, const int16_t* rgb, int W, int H, const int16_t* tonemap, const int16_t* weight,
                  int n, int apply_lcf, const uint8_t* lcf_map, int apply_dhs, int16_t* lp_out, int16_t* g1_out,
                  float hce_str);
// ContinueExposureFusionHalide (0x2102ab8): g [2n][H][W] -> lp [H][W], g_next [2n][(H+1)/2][(W+1)/2]
void fusion_continue(const BackConsts& k, const int16_t* g, int W, int H, int n, int apply_lcf, const uint8_t* lcf_map,
                     int apply_dhs, int16_t* lp_out, int16_t* g1_out, float hce_str);
// PartialFuseExposuresHalide (0x211636c), FuseExposuresHalide (0x21159c4)
void fusion_partial_fuse(const int16_t* g, int W, int H, int n, float amount, int16_t* out);
void fusion_fuse(const int16_t* g, int W, int H, int n, int16_t* out);
// CollapseLaplacianPyramidHalide (0x20fcfc8): out[H][W] = l + up(coarse)
void fusion_collapse(const int16_t* coarse, int GW, int GH, const int16_t* l, int W, int H, int16_t* out);
// DimmingHalide (0x210b550): rgb log-linear [3][H][W], average SE index LUT (q8) [4096] -> result [H][W]
void dimming_halide(const BackConsts& k, const int16_t* rgb, int W, int H, const uint16_t* se_q8, float strength,
                    int16_t* out);
// gcam Resample (resample.cc, 0x2b851e4) with the triangle kernel: i16 plane w x h -> ow x oh
void resample_tent_i16(const int16_t* src, int w, int h, int16_t* dst, int ow, int oh);
// EndExposureFusionHalide (0x210ec44): -> linear 12-bit RGB [3][H][W]
void fusion_end(const int16_t* rgb, int W, int H, const int16_t* dimming_map, int dimming_ceil, const int16_t* coarse,
                int GW, int GH, const int16_t* l0, const int16_t* gamma_to_linear, int16_t* out);
// ResizeLcfLerpMap (0x20ef35c): nearest resize of the u8 map (sw x sh) to W x H
void resize_lcf_map(const uint8_t* src, int sw, int sh, int W, int H, uint8_t* out);

// RunLocalTonemapping (0x20f03d4): the whole driver. rgb log-linear [3][H][W] -> out linear 12-bit [3][H][W].
struct LtmParams {
    float hce_param = 0;                 // driver float argument (s0): hce strength b = clamp(log2(p) - 1, 0, 1)
    int n = 0;                           // number of synthetic exposures
    const int16_t* tonemap = nullptr;    // [n][4096]
    const int16_t* weight = nullptr;     // [n][4096] (sum 4096)
    const float* se_index = nullptr;     // [4096] average synthetic-exposure index (float, converted to q8)
    const int16_t* gamma_to_linear = nullptr;   // [4096]
    const uint8_t* lcf_map = nullptr;    // lcf_w x lcf_h
    int lcf_w = 0, lcf_h = 0;
};
void run_local_tonemapping(const BackConsts& k, const int16_t* rgb, int W, int H, const LtmParams& p, int16_t* out);

// ---------------------------------------------------------------- low-frequency tail
// Dehaze (dehaze.cc, 0x1ff7420): in place on linear 12-bit RGB [3][H][W]
void dehaze(const BackConsts& k, int16_t* rgb, int W, int H, float haze, float strength);
// global tone curve (0x1ff5e18): v -> lut[clamp(v, 0, 4095)], in place
void global_tonemap(int16_t* rgb, size_t n, const int16_t* lut);
// Apply3DLutHalide (0x1ffa9cc): lut [3][25][25][25] (numpy order: c, d2, d1, d0)
void apply_lut3d(const int16_t* in, int W, int H, const int16_t* lut, int16_t* out);

// ---------------------------------------------------------------- GuidedUpsampleTo8BitHalide (0x2038b68)
// guide: full-res denoised luma (GW x GH, i16; reads clamp to it), dsg: low-res luma (w x h, BoxDownsample Y),
// dsyuv: low-res YUV [3][h][w] (3D-LUT output), sharpen_curves: f32 [2][3][4] = [knot x | knot y][band][knot]
// (band 0 = finest detail L0-L1, 1 = L1-L2, 2 = L2-L3), out: interleaved u8 RGB OW x OH (stride 3*OW), OW = 4w,
// OH = 4h.  Only factor 4 is supported (returns -2 otherwise); 0 on success.  GCam's pipeline additionally
// requires GW % 128 == 0 and GH % 16 == 0 (guide covering the output); this implementation does not.
// Algorithm summary in f84_back_guided.cpp.
int guided_upsample_8bit(const BackConsts& k, const int16_t* guide, int GW, int GH, const int16_t* dsg,
                         const int16_t* dsyuv, int w, int h, int factor, const float* sharpen_curves,
                         uint8_t* out, int OW, int OH);

// ---------------------------------------------------------------- chain
struct BackParams {
    LtmParams ltm;                          // RunLocalTonemapping inputs (tables from the PARAMS generator)
    float dehaze_haze = 0;                  // ProcessRawParams +0x5c8 (float[0]) -- Dehaze amount
    float dehaze_strength = 1.f;            // Dehaze s0
    const int16_t* global_curve = nullptr;  // [4096] ApplyGlobalTonemap LUT
    const int16_t* lut3d = nullptr;         // [3][25][25][25]
    const float* sharpen_curves = nullptr;  // [2][3][4] GuidedUpsample detail-band curves (knot x | knot y)
    int guided_factor = 4;                  // GuidedUpsample downsample_factor
};
// stray: SubtractStrayLight output [3][h][w] (log-linear, i16); full_luma: LumaDenoise output (GW x GH, i16);
// box_y: BoxDownsample output channel 0 (Y, w x h). out: interleaved u8 RGB (OW x OH).
bool run_back(const BackConsts& k, const BackParams& p, const int16_t* stray, int w, int h, const int16_t* full_luma,
              int GW, int GH, const int16_t* box_y, uint8_t* out, int OW, int OH, std::string& err);

}  // namespace f84
