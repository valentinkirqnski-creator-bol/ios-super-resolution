// RCam 7.1.015 AE reproduction: internal building blocks (exposed for module-by-module tests).  Public entry point:
// ae71_ae.h.  Every the reference constant / table is read from the library (f71::Lib) at run time.
#pragma once
#include <cstddef>
#include <cstdint>
#include <utility>
#include <vector>
#include "ae71_util.h"

namespace f71 {
namespace ae71 {

// =============================================================================================================
// ExposeHq (ae71_exposehq.cpp)
// ExposeHqHalide (0x12722bc).  Interleaved RGB (x stride 3, channel stride 1, row stride in elements).
void exposehq_halide(const uint16_t* in, int width, int height, ptrdiff_t in_row_stride, const float rgb_scales[3],
                     const float ccm[9], const int16_t* punch_curve_plus_inv_sat_curve, const int16_t* sat_curve,
                     float white_level, float highlight_saturation, float shadow_saturation, uint8_t* out,
                     ptrdiff_t out_row_stride);
// The two 4096-entry int16 curves Expose_HQ passes to the pipeline (function statics 0x1967e2c / 0x1967efc).
struct ExposeHqCurves {
    int16_t punch_inv_sat[4096];
    int16_t sat[4096];
};
bool exposehq_build_curves(const Lib& lib, int16_t punch_inv_sat[4096], int16_t sat[4096]);
const ExposeHqCurves* exposehq_cached_curves(const Lib& lib);
void exposehq_rgb_scales(float exposure_scale, const float awb_gains[4], float rgb_scales[3]);
// Expose_HQ (0x1271c9c): (s0 exposure_scale, x0 ImageView<u16> image, w1 white_level, x2 AwbInfo*, x3 saturation[2],
// x4 unused, x5 ImageView<u8> out).  rgb_scales = {g*R, g*(Gr+Gb)*0.5, g*B}.
bool expose_hq(const Lib& lib, float exposure_scale, const uint16_t* in, int width, int height,
               ptrdiff_t in_row_stride, int white_level, const float awb_gains[4], const float awb_ccm[9],
               const float saturation[2], uint8_t* out, ptrdiff_t out_row_stride,
               const ExposeHqCurves* curves = nullptr);

// =============================================================================================================
// Metering (ae71_meter.cpp): AeHelper::AddMeteringFrame 0x1265538 + EndMeteringFrames 0x1265e60 ->
// SplitHdrImage::CreateFromFrame 0x126ad4c.  Same algorithm as 6.3 (0x157cee4 / 0x15862a8 / 0x1581fe0).
//   crop check, gain map copy, vignetting 0x1994ec4 (SpatialGainMap+0x51 == 0), FastCrop 0x1960d00,
//   ResizeAndCrop 0x1993024 -> ResampleLinear 0x19999c0; metering frame 0x126ee38: half-res downsample per Bayer
//   pattern (0x126d764 RGGB / 0x126dbd0 BGGR / 0x126e03c GRBG / 0x126e4a8 GBRG, row lambdas run by the Context's
//   thread pool), block statistics 0x126ce30, black / gain map normalisation 0x126e914; CreateFromFrame: RMS
//   0x126f7fc, WB gains 0x19824b8, CCM*diag(wb) 0x1982684 -> 0x19abdf0, ctor 0x126a2e8, quantisation 0x126b0e4.
// SplitHdrImage (0x1e0 bytes): +0x000/+0x050/+0x0a0/+0x0f0 TImage<u16> 40 x h x 3 (bright, dark, T*bright,
// T*dark), +0x140 TImage<u8> mask, +0x190 tet, +0x194 has_faces, +0x198 fraction clipped, +0x19c AwbInfo copy
// (FrameMetadata+0x24..+0x60), +0x1d8 flag 1.  TImage: +0x08 w, +0x0c h, +0x10 c, +0x18 xs, +0x20 ys, +0x28 cs,
// +0x38 data.
struct SplitHdr {
    int w = 0, h = 0;                       // views w x h x 3 interleaved ((y*w + x)*3 + c), mask y*w + x
    std::vector<uint16_t> view[4];
    std::vector<uint8_t> mask;
    float tet = 0.0f;                       // +0x190
    bool has_faces = false;                 // +0x194
    float fraction_pixels_clipped = 0.0f;   // +0x198
    uint8_t awb[0x3c] = {};                 // +0x19c AwbInfo: +0 float color temp, +4 gains R Gr Gb B, +0x14 ccm[9],
                                            //        +0x38 int
    bool flag_1d8 = true;                   // +0x1d8
    float awb_gains[4] = {0, 0, 0, 0};      // parsed from awb
    float awb_ccm[9] = {0};
    // diagnostics
    float view_scale = 0.0f;
    float T[9] = {0};
    int white_scaled = 0;
};
struct MeterInput {
    // raw view (ComputeAeResults x1 / AddMeteringFrame x1): u16, +0x10 w, +0x14 h, +0x20 xs (1), +0x28 ys, +0x40 data
    const uint16_t* raw = nullptr;
    int raw_w = 0, raw_h = 0;
    ptrdiff_t raw_row_stride = 0;           // elements
    int white_level = 0;                    // AddMeteringFrame w4 (StaticMetadata+0x130)
    int bayer_pattern = 0;                  // w5 (StaticMetadata+0x134): 1 RGGB 2 BGGR 3 GRBG 4 GBRG
    // FrameMetadata
    float exposure_time_ms = 0;             // FM+0x00
    float analog_gain = 1;                  // FM+0x04
    float digital_gain = 1;                 // FM+0x08
    uint8_t awb[0x3c] = {};                 // FM+0x24 AwbInfo (0x3c bytes)
    float black_levels[4] = {0, 0, 0, 0};   // FM+0xc0 (Bayer position order)
    bool has_faces = false;                 // FM+0x80 faces vector non-empty
    // AeHelper::BeginMeteringFrames crop (helper+0xc8 has_crop, +0xb8 x0 x1 y0 y1)
    bool has_crop = true;
    float crop[4] = {0, 1, 0, 1};
    // SpatialGainMap: gw x gh x 4 floats interleaved (+0x08 w, +0x0c h, +0x18 xs 4, +0x20 ys, +0x38 data);
    // +0x51 vignetting already applied
    const float* gain_map = nullptr;
    int gm_w = 0, gm_h = 0;
    bool gm_vignette_applied = false;
    float vignette[2] = {1, 1};             // helper+0x20 / +0x24 (AE params p3, p4 = tuning +0x100 / +0x104)
};
struct MeterFrame {                         // metering frame (ae_frame+0x08)
    float fraction_clipped = -1.0f;
    int tw = 0, th = 0;
    std::vector<float> f1, f2;              // bright / dark block means, RGB interleaved
    std::vector<uint8_t> m1, m2;            // 255 * #bright / #pixels; block has a clipped quad
    int white_scaled = 0;
};
int32_t aem_round(float x);                 // x > 0 ? (int)(x + 0.5f) : -(int)(0.5f - x)
bool aem_crop_ok(int raw_w, int raw_h, const float crop[4]);
bool aem_fastcrop_rect(int raw_w, int raw_h, const float crop[4], int rect[4]);
void aem_vignette(float* gm, int gw, int gh, float a, float b);
void aem_resample_linear(const float* in, int iw, int ih, ptrdiff_t in_row_stride, float sx, float ox, float sy,
                         float oy, float* out, int ow, int oh, ptrdiff_t out_row_stride);
void aem_resize_and_crop(const float* gm, int gw, int gh, const float crop[4], float* out, int ow, int oh);
void aem_halfres_size(int raw_w, int raw_h, int* hw, int* hh);
float aem_downsample(const Lib& lib, const uint16_t* raw, int raw_w, int raw_h, ptrdiff_t raw_row_stride,
                     int white_level, int bayer_pattern, int hw, int hh, uint16_t* img, uint8_t* clip_mask,
                     float* scale_out);
void aem_block_stats(const uint16_t* img, const uint8_t* clip_mask, int hw, int hh, MeterFrame* fr);
void aem_normalize(float white_scaled, MeterFrame* fr, const float* gm, int gw, int gh, const float black_rgb[3]);
bool aem_metering_frame(const Lib& lib, const uint16_t* raw, int raw_w, int raw_h, ptrdiff_t raw_row_stride,
                        int white_level, int bayer_pattern, const float black_levels[4], const float* gm, int gw,
                        int gh, MeterFrame* fr);
// AwbInfo -> RGB gains (0x19824b8): R = +4; B > 0 ? (G = (Gr + Gb) * 0.5, B = +0x10) : (G = Gr, B = +0xc)
void awb_rgb_gains(const uint8_t awb[0x3c], float* r, float* g, float* b);
bool aem_create_split_hdr(const Lib& lib, const MeterFrame& fr, const MeterInput& in, SplitHdr* out);
bool build_split_hdr(const Lib& lib, const MeterInput& in, SplitHdr* out);

// =============================================================================================================
// AE core (ae71_core.cpp): ComputeUnconstrainedAe 0x1266098 -> weight maps 0x1268930 / 0x12685ec (vignette
// 0x128fa24, touch 0x1290184, normalisation 0x12905a0), RunDualAe 0x1268d68 -> RunAe 0x1268f48 x2:
// HdrImageToWeightedAeSamples 0x12697b4 (0x126c00c, blend 0x126a750, blur 0x18acd4c, histograms 0x126be60),
// features 0x1269fdc, kNN over the AeTraining exemplars (ctor 0x128ddc8) with CompareAeHistograms 0x128e368
// (static weights 0x128ec2c), long residual 0x128dbec, AvgLdrValueToTet 0x1268974 -> TetToAvgLdrValue 0x126b804
// -> Expose_HQ 0x1271c9c.
struct Consts {
    float lg_c0, lg_c1, lg_c2, lg_c3, lg_c4, ln2, log_min0, log_max0;
    float eps, k14_6, k1e4, k0_1, k32767;
    int hist_n[4], hist_off[4];
    float q_tail, q_scale;
    float lb_window[2], cmp_off_k[2], cmp_flag_k[2], run_rel_thr[2], run_a[2], run_b[2], t2a_ch1[2];
    int32_t t2a_logb_k[2];
    float wm_r0[2], wm_r1[2], wm_in[2], wm_out[2];
    float run_init[4], feat_init[4];
    float cmp_dist_k, cmp_40, cmp_k, cmp_13, run_default_T, a2t_maxT, a2t_off, a2t_scale;
    float t2a_m1, t2a_hue, t2a_255, t2a_m0, t2a_res_k, t2a_res_amp, wm_flat, wm_maxcap, cua_area;
    float res_c0, res_c1, res_c2, res_c3, res_half, res_c4, res_c5, res_c6, res_c7, res_s0, res_s1;
    uint16_t bin_w[2][36];
    float inv_wsum[2];
};
const Consts* consts(const Lib& lib);
float fast_log(const Consts& k, float f);
// AE exemplar / query feature (0x5c bytes)
struct Feature {
    float T;                 // +0x00 training: target average LDR value; query: 0
    float log_brightness;    // +0x04
    float mean_log;          // +0x08
    float fraction_clipped;  // +0x0c SplitHdrImage+0x198
    int32_t flag;            // +0x10 SplitHdrImage+0x194 (has_faces)
    int16_t hist[36];        // +0x14 quantile features: 14 + 11 + 7 + 4 bins (offsets 0, 14, 25, 32)
};
static_assert(sizeof(Feature) == 0x5c, "Feature must be 0x5c bytes");
struct TrainingMode {
    int count = 0;
    const uint8_t* inst = nullptr;   // count x 0x5c bytes (into the library image), sorted by log_brightness
    const uint8_t* tags = nullptr;   // count x 0x8c or nullptr (int at +0x80 != 0 selects the exemplar)
};
struct Training {
    TrainingMode mode[2];
    uint32_t version = 0;
};
bool training_load(const Lib& lib, Training* out);
Feature training_feature(const TrainingMode& m, int i);
using Hist = std::vector<std::pair<float, float>>;   // {weighted mean, weight} of the non-empty bins
struct TouchRegion { float x0, x1, y0, y1, weight; };
struct CuaParams {
    float touch_weight_scale = 0;   // s0 of ComputeUnconstrainedAe (runner: AeShotParams-derived; 0 here)
    float device_min_tet = 0;       // AeHelper+0x08
    float device_max_tet = 0;       // AeHelper+0x0c
    float tet_scale = 0;            // AeHelper+0x14 (tuning[0])
    float saturation[2] = {0, 0};   // AeHelper+0x18
    bool fine_convergence = false;  // AeHelper+0x70
    bool keep_all_matches = false;  // RunDualAe argument (0)
    bool crop_enabled = false;      // AeHelper+0xc8, crop +0xb8
    float crop[4] = {0, 1, 0, 1};
    int num_metering_frames = 1;    // AeHelper+0xd0..+0xd8
    int num_faces = 0;              // faces over the metering frames (> 0 not supported)
    std::vector<TouchRegion> touch; // x3 (+0x20 std::vector of 20-byte regions)
};
struct RunResult {                  // RunAe output (AeResults+0x38 short / +0x4c long)
    float tet = 0, T = 0, max_sim = 0, log_brightness = 0, resid = -1;
};
struct Unconstrained {
    RunResult run[2];
    Feature feat[2];
    int num_faces = 0;
    std::vector<float> wmap[2];     // AeHelper+0xf0 (short) / +0x140 (long): 2-channel interleaved w x h
    int wmap_w = 0, wmap_h = 0;
};
bool weight_map(const Lib& lib, int which, int w, int h, const CuaParams& p, std::vector<float>* map2ch);
void blend_views(const SplitHdr& s, std::vector<uint16_t>* rgb);
void box_blur(uint16_t* img, int w, int h, int c, int r);
void bin_hist(float lo, float hi, const float* v, const float* wt, size_t count, int nbins, Hist* out);
bool weighted_samples(const Lib& lib, float tet_scale, const SplitHdr& s, const float* wmap, Hist H[4],
                      float* mean_log, float* log_brightness);
void hist_features(const Lib& lib, const Hist H[4], int16_t hist[36]);
float compare_histograms(const Lib& lib, const Feature& a, const Feature& b, int which);
float long_residual(const Lib& lib, const Feature& f);
float tet_to_avg_ldr(const Lib& lib, const SplitHdr& s, int purpose, int which, const float* wmap,
                     const float saturation[2], float tet, float log_brightness, float resid);
float avg_ldr_to_tet(const Lib& lib, float T, float log_brightness, float resid, int which, const SplitHdr& s,
                     const float* wmap, const float sat[2], const float tet_range[2], bool fine);
bool run_ae(const Lib& lib, int which, const SplitHdr& s, const float* wmap, const CuaParams& p,
            const TrainingMode& M, RunResult* res, Feature* feat_out = nullptr);
bool compute_unconstrained(const Lib& lib, const CuaParams& p, const SplitHdr& s, const Training& tr,
                           Unconstrained* out);

// =============================================================================================================
// Runner / FinalizeAe (ae71_run.cpp)
float dark_score(const Lib& lib, float tet, const SplitHdr& s, const float* wmap2ch, const float saturation[2]);
void adjust_ae_for_cuttlefish(const Lib& lib, float logb, float avg_ldr, float mhr, float lo, float hi,
                              bool has_faces, float* lg, float* sh);
void count_clipped_raw16(const uint16_t* raw, int w, int h, ptrdiff_t row_stride, int white, uint16_t* out, int bw,
                         int bh);
float safe_underexposure(const uint16_t* counts, int bw, int bh, int crop_w, int crop_h, const float* gm, int gw,
                         int gh, const float wb[4], int bayer, float inf);
bool run_dark_lut(const Lib& lib, uint8_t lut[256]);

}  // namespace ae71
}  // namespace f71
