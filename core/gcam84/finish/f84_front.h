// GCam 8.4.167 finishing reproduction -- FRONT stages of ProcessRaw (CPU path), our own clean-room implementation:
// from ProcessRaw's input (the SABRE merge, u16 planar RGB) to the output of SubtractStrayLight.
//
// Layout convention: every image is planar, numpy [c][y][x] (Halide dim 0 = x), dense (row stride = width,
// plane stride = width*height) unless stated otherwise.
#pragma once
#include <cstdint>
#include <string>
#include <vector>

namespace f84 {

// ---------------------------------------------------------------- RgbRawToYuv1x
struct YuvChannelFixed {
    int shift;
    uint16_t mant;
    uint16_t boff;
    int32_t off;
};
void front_yuv_setup(const float black[4], const float gains[4], YuvChannelFixed out[3]);
// raw: W x H x 3 u16; black_levels[4], channel_gains[4] (index 3 unused); gain_map: gw x gh x 3 f32 (planar);
// out: OW x OH x 3 i16 (OW >= W, OH >= H).
void rgb_raw_to_yuv_1x(const uint16_t* raw, int W, int H, const float black[4], const float gains[4],
                       const float* gain_map, int gw, int gh, float rate_x, float rate_y, int16_t* out, int OW,
                       int OH);

// ---------------------------------------------------------------- ComputeDenoiseStrengthMaps
// strength: u16 Q8 base strength, OW x OH addressed with row stride s_row_stride (GCam passes one row, stride 0);
// gain_map: gw x gh x nch f32 planar (nch 3: luma weights .2126/.7152/.0722; 4: .2126/.3576/.3576/.0722).
// out: OW x OH x 2 u16: plane 0 = sat(rint(g*s)), plane 1 = sat(rint(g*g*s)), g = bilinear gray gain map.
void compute_denoise_strength_maps(const uint16_t* strength, int s_row_stride, const float* gain_map, int gw, int gh,
                                   int nch, float rate_x, float rate_y, uint16_t* out, int OW, int OH);

// ---------------------------------------------------------------- ComputeSpatiallyVaryingGainMap (unity gain map only)
bool compute_spatially_varying_gain_map(const float* gain_map, int gw, int gh, float* out);

// ---------------------------------------------------------------- BoxDownsample
// y: W x H i16 (denoised luma); yuv: W x H x 3 i16 (planes 1, 2 used); out: OW x OH x 3, factor 2^log2f.
void box_downsample(const int16_t* y, const int16_t* yuv, int W, int H, int log2f, int16_t* out, int OW, int OH);

// ---------------------------------------------------------------- ApplyColorMatrix
// in/out: W x H x 3 i16 (may alias); m: 3x3 f32 as the Halide buffer (m[k*3+c] = input k -> output c); lo/hi: i16[3].
void apply_color_matrix(const int16_t* in, int W, int H, const float* m, const int16_t* lo, const int16_t* hi,
                        int16_t* out);
extern int g_front_variant;   // test hook (0 = shipped behaviour)

// ---------------------------------------------------------------- ApplyGainMapAndCcm
// in/out: W x H x 3 i16 (may alias); gain_map gw x gh x 3 f32 planar; ccm row-major (out_i = sum_j ccm[i*3+j] in_j;
// GCam's Halide buffer holds its transpose); scalars as GCam's arguments.
void apply_gain_map_and_ccm(const int16_t* in, int W, int H, const float* gain_map, int gw, int gh,
                            const float ccm[9], bool highlight_recovery, bool log_linear, int16_t* out, float white,
                            float rate_x, float rate_y, float min_channel_gain, float precision_gain);

// ---------------------------------------------------------------- PrepForStrayLight
// in: W x H x 3 i16 planar log-linear codes; out: (W >> k) x (H >> k) x 3 i16 PLANAR (GCam writes interleaved):
// codes averaged over 2^k x 2^k (y then x, rounding shifts) then decoded to linear.
void prep_for_stray_light(const int16_t* in, int W, int H, int log2f, int16_t* out, int OW, int OH);
extern int g_prep_xmax_off;

// ---------------------------------------------------------------- SubtractStrayLight
// in/out: W x H x 3 i16 planar log-linear codes (may alias); map: MW x MH x 3 i16 PLANAR linear stray-light map
// (GCam: hi-res on x, low-res on y, interleaved). luma_strength / chroma_strength: GCam's two float arguments.
void subtract_stray_light(const int16_t* in, int W, int H, const int16_t* map, int MW, int MH, int16_t* out,
                          float luma_strength, float chroma_strength);
extern int g_sub_rate_mode;

// ---------------------------------------------------------------- stray light (C++ of ProcessRaw + both pipelines)
// gcam generic Resample with the triangle kernel on planar int16 (Q6 taps, vertical pass first)
void resample_tri_i16(const int16_t* src, int w, int h, int nc, int16_t* dst, int ow, int oh);
struct StrayLightResult {
    float strength_scale = 0;                       // clamp((log_sb + 6.5) / 3, 0, 1); 0 = disabled
    float luma_strength = 0, chroma_strength = 0;   // SubtractStrayLight's two float arguments
    bool applied = false;
    int prep_shift = 0, low_w = 0, low_h = 0;
};
// in: W x H x 3 i16 planar log-linear codes (ApplyGainMapAndCcm output); out may alias in.
// log_sb: the stray-light function's float argument; p5: the float its 4th (pointer) argument points to;
// has_regions: its vector argument is non-empty. When disabled / zero strength the input is copied unchanged.
StrayLightResult stray_light(const int16_t* in, int W, int H, float log_sb, float p5, bool has_regions, int16_t* out);

// ---------------------------------------------------------------- ChromaDenoise
// yuv: W x H x 3 i16 (box-downsampled); smap: SW x SH x 2 u16 Q8 strength maps (ComputeDenoiseStrengthMaps
// output), log2_dec = log2 of the map decimation; shot = shot_noise_factor (float arg), read3 = read_noise_var[3],
// strength = strength[0..2]; uv_out: W x H x 2 (U, V).
void chroma_denoise(const int16_t* yuv, int W, int H, const uint16_t* smap, int SW, int SH, int log2_dec,
                    float shot, const float read3[3], const float strength[3], int16_t* uv_out);
extern int g_chroma_variant;

// ---------------------------------------------------------------- LumaDenoise
// in/out: W x H i16 (W multiple of 128); smap: (W/4) x (H/4) x 2 u16 Q8 maps; shot[2][4], read[2][4],
// outlier[4..5], revert[4..5]: GCam's four float buffers (x3, x4, x5, x6). Returns false if not implemented
// exactly (see the report): the chain then needs FrontParams::luma_override.
bool luma_denoise(const int16_t* in, int W, int H, const uint16_t* smap, int SW, int SH, const float shot[8],
                  const float read[8], const float outlier[5], const float revert[5], int16_t* out);

// ---------------------------------------------------------------- the FRONT chain
// Every field mirrors one GCam pipeline argument (trace: tr/b12_z2/pipes.jsonl, seq numbers of burst12 zoom2x).
struct FrontParams {
    // input: the SABRE merge, planar u16 W x H x 3 (ProcessRaw x2)
    const uint16_t* merge = nullptr;
    int W = 0, H = 0;
    // RgbRawToYuv1x (seq 17): x2 black_levels[4], x3 channel_gains[4]; output padded size (multiples of 128 x 16)
    float black[4] = {0, 0, 0, 0};
    float yuv_gains[4] = {1, 1, 1, 1};
    int yuv_w = 0, yuv_h = 0;
    // gain map (x4 of RgbRawToYuv1x / x1 of ComputeDenoiseStrengthMaps / x2 of ApplyGainMapAndCcm), planar gw x gh x 3
    const float* gain_map = nullptr;
    int gw = 17, gh = 13;
    float rate_full_x = 0, rate_full_y = 0;   // RgbRawToYuv1x s0, s1 (gain-map samples per full-res pixel)
    float rate_low_x = 0, rate_low_y = 0;     // ComputeDenoiseStrengthMaps / ApplyGainMapAndCcm s1, s2 (per low-res px)
    // ComputeDenoiseStrengthMaps (seq 16): x0 = one row of Q8 base strength (row stride 0), length low_w
    const uint16_t* strength_row = nullptr;
    // LumaDenoise (seq 18): x3 shot_noise_factor[2][4], x4 read_noise_var[2][4], x5 [5], x6 [5]
    float luma_shot[8] = {0}, luma_read[8] = {0}, luma_x5[5] = {0}, luma_x6[5] = {0};
    const int16_t* luma_override = nullptr;   // testing / fallback: GCam's LumaDenoise output (yuv_w x yuv_h)
    // BoxDownsample (seq 19): w3 log2 factor (2); output low_w x low_h = (W >> k) x (H >> k)
    int box_log2 = 2;
    // ChromaDenoise (seq 20): s0 shot_noise_factor, x4 read_noise_var[3], x5 strength[5], w3 decimation (0)
    float chroma_shot = 0, chroma_read[3] = {0, 0, 0}, chroma_strength[5] = {0, 0, 0, 0, 0};
    int chroma_dec = 0;
    // ApplyColorMatrix (seq 21): x2 matrix buffer [3x3] (m[k*3+c]), x3 lo[3], x4 hi[3]
    float yuv2rgb[9] = {0};
    int16_t cm_lo[3] = {0, 0, 0}, cm_hi[3] = {32767, 32767, 32767};
    // ApplyGainMapAndCcm (seq 22): x3 ccm (row-major M, out = M in; the Halide buffer is M^T), w4, w5, s0, s3, s4
    float ccm[9] = {1, 0, 0, 0, 1, 0, 0, 0, 1};
    bool highlight_recovery = true, log_linear = true;
    float white = 16383.0f, min_channel_gain = 1.0f, precision_gain = 1.0f;
    // stray light C++ (0x1ff80bc): s0, *x3, x1 vector non-empty
    float stray_log_sb = 0, stray_p5 = 1;
    bool stray_regions = false;
};
struct FrontOutputs {
    int yuv_w = 0, yuv_h = 0, low_w = 0, low_h = 0;
    std::vector<int16_t> yuv;          // RgbRawToYuv1x output (yuv_w x yuv_h x 3)
    std::vector<uint16_t> smap;        // strength maps (low_w x low_h x 2)
    std::vector<int16_t> luma_dn;      // LumaDenoise output (yuv_w x yuv_h)  -> GuidedUpsample x1
    std::vector<int16_t> yuv_low;      // box downsample + chroma denoise (low_w x low_h x 3)
    std::vector<int16_t> rgb_low;      // ApplyColorMatrix -> ApplyGainMapAndCcm -> stray light (log-linear codes)
    StrayLightResult stray;
};
bool run_front(const FrontParams& p, FrontOutputs& o, std::string* err = nullptr);

}  // namespace f84
