// GCam 8.4.167 finishing reproduction: derivation of every non-image argument FinishRaw / ProcessRaw pass to the
// finishing stages (Pixel 3 "blueline" tuning), from
//   (a) the FinishRawParams blob at FinishRaw's entry (0xb10 bytes, FinishRaw x0 after FinishShot's 3-channel switch),
//   (b) Google data read from libgcastartup.so at run time (embedded tuning .binarypb files, map initialiser arrays,
//       code immediates),
//   (c) the DNG-derived inputs (ShotMeta: NoiseProfile S/O; the blob holds only pointers to the noise vectors).
// Our own clean-room code. Offsets below are FinishRawParams ("FRP") offsets unless marked PRP (ProcessRawParams).
#pragma once
#include <cstdint>
#include <string>
#include <vector>

#include "f84_lib.h"
#include "f84_types.h"

namespace f84 {

// One denoise level of a LumaDenoise / ChromaDenoise tuning message (per pyramid level).
struct DenoiseLevel {
    float strength = 0;   // proto field 1 (struct +0x10): noise scaling of the level (luma: s, noise var * s^2/2 ...)
    float f2 = 0;         // proto field 2 (+0x14): LumaDenoiseHalide arg x6[k]
    float f3 = 0;         // proto field 3 (+0x18): LumaDenoiseHalide arg x5[k]
};

struct StageParams {
    // ---------------- per-shot scalars (FinishRaw.impl, 0x1fbd264)
    float snr = 0;                 // PRP+0x488: FRP+0xb0c if > 0 else msl/sqrt(S*msl+O) (0x2c97700, G channel)
    float wb3[3] = {0, 0, 0};      // (FRP wb[0], (wb[1]+wb[2])*0.5, wb[3])  (0x2c8f774)
    float pr_gain[3] = {0, 0, 0};  // PRP+0x10: net_gain(FRP+0xa50) * wb3[c]
    float black[3] = {0, 0, 0};    // PRP: FRP frame black (FRP+0x618..)
    float white = 0;               // FRP static white (FRP+0x298)
    // ---------------- ComputeSpatiallyVaryingGainMapHalide (0x2009a10) / RgbRawToYuv1xHalide (0x2096a58)
    float black4[4] = {0, 0, 0, 0};    // x1 (CSVGM) / x2 (YUV): {black[0..2], 0}
    float csvgm_gain4[4] = {0, 0, 0, 0}; // x2 (CSVGM): pr_gain[c] * (16383 / (white - black)) , [3] = 1
    float yuv_gain4[4] = {0, 0, 0, 0};   // x3 (YUV): 2 * csvgm_gain4
    float gm_rate_x = 0, gm_rate_y = 0;  // s0, s1: (gain map 17 - 1) / (W - 1), (13 - 1) / (H - 1)
    float sm_rate_x = 0, sm_rate_y = 0;  // ComputeDenoiseStrengthMaps / ApplyGainMapAndCcm s1,s2: 16/(W/4-1), 12/(H/4-1)
    // ---------------- LumaDenoiseHalide (0x205714c): per-level tuning (luma denoise map FRP+0x30 at the SNR)
    DenoiseLevel luma_level[5];
    float luma_x5[5] = {0}, luma_x6[5] = {0};   // = luma_level[k].f3, .f2
    // ---------------- ChromaDenoiseHalide (0x2027988): per-level tuning (map FRP+0x60 at the SNR)
    DenoiseLevel chroma_level[5];
    float chroma_x5[5] = {0};                    // = chroma_level[k].strength
    // ---------------- ApplyGainMapAndCcmHalide (0x2003d08)
    float ccm[9] = {0};            // x3: FRP frame rgb2rgb (FRP+0x314, row-major)
    float gmccm_white = 16383.0f;  // s0
    float gmccm_min_gain = 0;      // s3 = net gain (FRP+0xa50)
    float gmccm_precision = 0.25f; // s4
    // ---------------- GuidedUpsampleTo8BitHalide (0x2038b68) sharpen curves x5 = f32[2][3][4]
    float sharpen[2][3][4] = {};   // [0][c] = base curve c points, [1][c] = strong curve c points
    float sharpen_scale = 1.0f;    // map FRP+0x90 (pairs read at 0x2975024) at FRP+0xb08
    // ---------------- geometry
    int merge_w = 0, merge_h = 0;
    // ---------------- YUV noise model (ProcessRaw: DNG NoiseProfile -> merge DN -> RgbRawToYuv gains -> RGB2YUV)
    float nm_read[3] = {0, 0, 0}, nm_shot[3] = {0, 0, 0};   // Y, U, V variances (shot: Y only)
    float luma_shot[2][4] = {};    // LumaDenoiseHalide x3 (f32[4x2]): [scale 2 / scale 1][level]
    float luma_read[2][4] = {};    // LumaDenoiseHalide x4
    float chroma_read[3] = {0, 0, 0};   // ChromaDenoiseHalide x4 = nm_read / 16 (4x box-downsampled image)
    float chroma_shot = 0;              // ChromaDenoiseHalide s0 = nm_shot[0] / 16
    // ---------------- ApplyColorMatrixHalide (0x1ffd888, YUV -> RGB): x2 matrix (buffer order), x3 / x4 clamps
    float yuv2rgb[9] = {0};
    int16_t cm_min[3] = {0, 0, 0}, cm_max[3] = {32767, 32767, 32767};
    // ---------------- inputs of the local tone mapping (BuildFinishCurves 0x20ec520; generator NOT ported)
    float prp_484 = 0;             // PRP+0x484 = FRP+0x9e8
    float prp_48c = 0;             // PRP+0x48c = FRP+0xa58
    float prp_51c = 0;             // PRP+0x51c = FRP+0xa54
    float prp_520 = 0, prp_524 = 0;   // PRP+0x520 / +0x524 = FRP+0xae8 / +0xaec
    float norm_exposure = 0;       // PRP+0x518 = (FRP+0x9f0 * net) * FRP+0xa54 ("normalized_exposure")
};

// Local tone-mapping curves (BuildFinishCurves 0x20ec520, f84_params_curves.cpp). Inputs as ProcessLowFrequency
// passes them: flag = PRP vector +0x528 non-empty (false in every run seen); hdr_ratio = PRP+0x51c (FRP+0xa54)
// multiplied by the stray-light factor computed from the image in the stray-light stage (0x1ff80bc:
// hdr *= powf(sum_b / sum_a, 1.1)); p = PRP+0x520 (FRP+0xae8); L = PRP+0x524 (FRP+0xaec, long AE target level).
struct FinishCurves {
    int n = 0;                      // number of synthetic exposures
    float neff = 0;                 // fractional exposure count (sret+0x2a8)
    std::vector<int16_t> tc, wc;    // BeginExposureFusionHalide x2 (tone) / x3 (weight), [n][4096]
    std::vector<float> gain_lut;    // RunLocalTonemapping x3 / s8 (f32[4096]) -> dimming LUT
};
bool params_finish_curves(const Lib& lib, bool flag, float hdr_ratio, float p, float L, FinishCurves& out,
                          std::string& err);
extern int g_params_curve_mode;   // test hook (default 0)

// Per-level scalars of RunLocalTonemapping (0x20f03d4) for a level of w x h (Begin: the low-res image; Continue:
// the level input): s0 (Begin s0 / Continue s0), s1 (Continue s1), lcf_on / dhs_on (the two range flags of
// 1/max(w,h) passed as ints), lcf map value (255 inside the lcf range, else 0; no faces).
struct FusionLevelParams {
    float s0 = 0, s1 = 0;
    bool lcf_on = false, dhs_on = false;
    uint8_t lcf_value = 0;
};
FusionLevelParams params_fusion_level(const Lib& lib, int w, int h, float hdr_ratio);

// DimmingHalide (0x210b550) x2: u16 LUT from RunLocalTonemapping's f32[4096] gain LUT (x3 / s8):
// clamp(round_half_away(lut * 256), 0, 65535)  (0x20ef9a4)
void params_dimming_lut(const float lut[4096], uint16_t out[4096]);

// noise-model pieces (f84_params_noise.cpp); mode = float-ordering variant selector for tests (0 = shipped)
void params_noise_model(const Lib& lib, float S, float O, float range, const float yuv_gain[3], int mode,
                        float read_out[3], float shot_out[3]);
void params_luma_noise(const Lib& lib, const float read0[3], const float shot0[3], const DenoiseLevel lv[5],
                       float shot_out[2][4], float read_out[2][4]);
extern int g_params_noise_mode;   // test hook (default 0)

// Derives everything above. blob = FinishRawParams bytes (>= 0xb10). meta supplies NoiseProfile (S, O).
bool derive_stage_params(const Lib& lib, const uint8_t* blob, const ShotMeta& meta, StageParams& out, std::string& err);

// ---- pieces (exposed for tests)
// Embedded-file TOC lookup: name -> (data vaddr, size). toc = TOC base vaddr.
bool params_toc_find(const Lib& lib, uint64_t toc, const char* name, uint64_t& data, uint64_t& size);
// Parse a serialized DenoiseParams message: repeated level {f1, f2, f3} (field 1).
bool params_parse_levels(const Lib& lib, uint64_t data, uint64_t size, std::vector<DenoiseLevel>& out);

}  // namespace f84

namespace f84 {

// Exposure-fusion parameters of one shot. hdr_ratio = FRP+0xa54 (PRP+0x51c) * stray-light factor; the factor is
// image-dependent (stray-light stage 0x1ff80bc, see params_stray_light_hdr_factor) and is supplied by the caller
// (1.0f reproduces GCam only if the stray-light stage leaves the ratio unchanged).
struct FusionParams {
    float hdr_ratio = 0, p = 0, L = 0;
    bool flag = false;               // PRP+0x528 vector non-empty: false in every run seen
    FinishCurves curves;             // tc / wc / gain_lut / n / neff
    std::vector<uint16_t> dimming;   // DimmingHalide x2
};
bool derive_fusion_params(const Lib& lib, const uint8_t* frp_blob, float stray_light_hdr_factor, FusionParams& out,
                          std::string& err);
// Stray-light factor (0x1ff9988): sums over the PrepForStrayLight-resolution image of w * orig (sum_orig) and of
// w * max(orig - k * stray, 0) (sum_sub): returns powf(sum_orig / sum_sub, 1.1) when sum_sub > 0, else 1.
float params_stray_light_hdr_factor(const Lib& lib, float sum_orig, float sum_sub);

}  // namespace f84

namespace f84 {
// Static LUTs of BuildFinishCurves: lut_s6 = CollapseLaplacianPyramid / EndExposureFusion i16[4096] (x4 / s6);
// lut_aux = sret buffer 3 (0x299d6bc).
void params_static_luts(const Lib& lib, std::vector<int16_t>& lut_s6, std::vector<int16_t>& lut_aux);
}  // namespace f84

namespace f84 {
// Apply3DLutHalide x2: 25x25x25x3 int16 ([c][b][g][r], dim0 = R) from the colour-look parameters in the blob
// (FRP+0xc4 saturation, +0xc8, +0xcc keep-green flag, +0xd0 / +0xd4 contrast, +0xd8 mode).
// look_saturation / look_contrast: FuzeFrame's JPEG look controls (not GCam; 1 = GCam's LUT byte for byte): U / V
// scaled about neutral, and an S-curve on Y through mid-grey, applied to each LUT entry before quantisation.
bool params_lut3d(const Lib& lib, const uint8_t* frp_blob, std::vector<int16_t>& lut, std::string& err,
                  float look_saturation = 1.0f, float look_contrast = 1.0f);
}  // namespace f84

namespace f84 {
// Dehaze strength PRP+0x5c8 at the normalized exposure (StageParams::norm_exposure); 0 for every daylight shot
// seen (normalized exposure 6..205 < 2350).
float params_dehaze_strength(const Lib& lib, float norm_exposure);
}  // namespace f84

namespace f84 {
struct StrayLightResult;   // f84_front.h
struct StrayFactorDebug {
    std::vector<int16_t> low, sm;   // planar 3 x LW x LH
    std::vector<float> w;           // LW x LH
    float sum_orig = 0, sum_sub = 0;
};
// Stray-light HDR-ratio factor (f84_params_glue.cpp): rgb_low = the stray-light stage's input (ApplyGainMapAndCcm
// output, planar W x H x 3 log-linear codes), sr = FRONT's StrayLightResult for it (prep_shift, low_w/low_h,
// luma/chroma strengths). Returns 1 when the stage does not apply. hdr ratio for the curves = factor * FRP+0xa54.
float stray_light_hdr_factor(const Lib& lib, const int16_t* rgb_low, int W, int H, const StrayLightResult& sr,
                             std::string& err, StrayFactorDebug* dbg = nullptr);
}  // namespace f84

namespace f84 {
struct FrontParams;
struct FrontOutputs;
struct BackParams;
// Owned storage behind the pointers of FrontParams / BackParams filled by the glue (keep alive while they are used).
struct GlueStorage {
    std::vector<float> gain_map;          // unity 17 x 13 x 3 planar (no lens-shading map; GCam's reduced map)
    std::vector<uint16_t> strength_row;   // ComputeDenoiseStrengthMaps x0: one Q8 row (stride 0), 256 = 1.0
    FusionParams fusion;                  // curves / gain LUT / dimming
    std::vector<int16_t> lut_s6, global_curve, lut3d;
    std::vector<uint8_t> lcf_map;
    float stray_factor = 1.0f, hdr_ratio = 0.0f;
};
// Fills every FrontParams field from the blob + StageParams (+ the merge pointer / size).
bool fill_front_params(const Lib& lib, const uint8_t* frp_blob, const ShotMeta& meta, const StageParams& sp,
                       const uint16_t* merge_planar, int W, int H, FrontParams& fp, GlueStorage& st, std::string& err);
// Fills every BackParams field. Needs FRONT's outputs (the stray-light factor is recomputed from fo.yuv_low with
// the same FrontParams, i.e. the stray-light stage's input) and the FrontParams used.
bool fill_back_params(const Lib& lib, const uint8_t* frp_blob, const ShotMeta& meta, const StageParams& sp,
                      const FrontParams& fp, const FrontOutputs& fo, BackParams& bp, GlueStorage& st,
                      std::string& err);
}  // namespace f84
