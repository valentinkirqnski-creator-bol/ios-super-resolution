// RCam 7.1.015 (the 7.1 library, md5 7c27ee64010d96106f4673ebcb68b5b1): every argument that FinishRaw
// (0x1169110, impl 0x1169344) -> parameter preparation 0x116b130 (ProcessRawParams = "PRP") -> ProcessRaw
// 0x117d7b4 -> ProcessLowFrequency 0x11783ec / RunHdrAndLcaRaw 0x12389bc hands to the image stages, rebuilt from
// the FinishRawParams struct ("FRP", the struct FinishRaw receives) and the reference's library.  Our own C++17.
//
// Scope: the 3-channel path Low Light uses (FRP+0x0 image with 3 channels, static bayer pattern kNone = 5), and
// the 4-channel path of a merge-method-0 (Wiener) MergeResult (FRP+0x0 = half-resolution 4-plane Bayer image,
// static bayer pattern = the sensor CFA; ProcessRaw runs BayerRawToYuv1x instead of RgbRawToYuv).  The 4-channel
// differences are marked "4 channels" below and in tab71_prep.cpp.
// Library constants / tables are read at run time from the .so through f71::Lib (vaddr == file offset).
//
// Paths that are NOT reproduced (build_process_raw_args fails with an explanatory error instead of
// approximating): 4-channel input with flare detection on (FRP+0x108) or a downsample rate >= 2 (BayerRawToYuv2x
// 0x11969b8), face rectangles in the FrameMetadata (lcf map face mask
// 0x128ef38), the extra local-contrast map at FRP+0x720 (+0x758 data != null), FRP+0x6d0 == 2 (colour space
// conversion of the CCM), a colour functor other than the reference's default lambda, FinishRaw mode 1 (its x4 int*
// pointing to 1: ProcessRaw resampler 0x122b41c), and non-default values of the command-line gflags RCam reads
// (they are all at their defaults in the shipped app).
//
// libm calls (log2f, powf, expf, logf, ...) are evaluated as (float)std::fn((double)x), which is what the Unicorn
// oracle's host hooks compute; on a device bionic's own libm is used instead.
#pragma once
#include <cstdint>
#include <string>
#include <vector>

namespace f71 {

class Lib;

namespace tab {

// ------------------------------------------------------------------------------------------------ inputs
// Fields of FinishRawParams (offsets into the struct FinishRaw 0x1169110 receives; the 0x720-byte dump
// runs/*/frp.bin holds +0x0 .. +0x71f).  Only these influence the stage arguments of the 3-channel path.
struct FrpInput {
    // image FRP+0x0 points to (the merged frame): size and channel count
    int in_w = 0, in_h = 0, in_channels = 3;  // 4 channels: half-resolution plane size, planes = CFA sites
    float revert_scale = 1.0f;                // +0x10   multiplies the 4 luma revert factors
    // RawFinishParams copy at +0x20 (tuning).  std::vector<float> fields (begin at the offset, end at +8):
    std::vector<float> yuv_param_pairs;       // +0x20  pairs (snr, v) -> PRP+0x48 (not consumed by the 3-ch stages)
    std::vector<float> luma_recs;             // +0x38  records of 9: snr, luma strength[4], luma revert[4]
    std::vector<float> chroma_recs;           // +0x50  records of 9: snr, chroma strength[4], 4 more (PRP+0x80)
    std::vector<float> luma0_scale_pairs;     // +0x68  pairs (frp_6fc, multiplier of luma strength[0]); empty -> 0
    std::vector<float> sharpen_recs;          // +0x80  records of 25: snr, 3 curves x 4 knots x (x, y)
    std::vector<float> sharpen_blend_pairs;   // +0x98  pairs (frp_6fc, blend of the curve y towards y = x); empty -> 0
    // colour functor (std::function at RawFinishParams+0xb0, __f_ at FRP+0xf0): must be the reference's default
    // lambda, vtable 0x238a520 (operator() 0x126209c -> 0x12615cc(r, g, b, 1.15, 1.0, frame+0x5c)).
    bool default_color_functor = true;
    float sat_lo = 1.0f, sat_hi = 1.0f;       // +0x100, +0x104 (RawFinishParams+0xe0): saturation pair (0x18ad5a8)
    // StaticMetadata copy at +0x150
    int white_level = 0;                      // +0x280 (static+0x130)
    int bayer_pattern = 5;                    // +0x284 (static+0x134), must be 5 (kNone) for 3 channels;
                                              // 4 channels: the sensor CFA (1 RGGB, 2 BGGR, 3 GRBG, 4 GBRG)
    // FrameMetadata copy at +0x2c8
    float mean_signal_level = 0.0f;           // +0x2e4 (frame+0x1c)
    float wb_gains[4] = {1, 1, 1, 1};         // +0x2f0 (frame+0x28) (4 channels: R, Gr, Gb, B)
    float rgb2rgb[9] = {1, 0, 0, 0, 1, 0, 0, 0, 1};   // +0x300 (frame+0x38), row major
    int awb_aux = 0;                          // +0x324 (frame+0x5c), selects the colour functor record set
    bool has_faces = false;                   // +0x348/+0x350 (frame+0x80 vector) non-empty
    float noise[8] = {0};                     // +0x368 (frame+0xa0): 4 x (shot S, read O), channel order R, G, G, B
                                              // (4 channels: CFA position order)
    float black[4] = {0, 0, 0, 0};            // +0x388 (frame+0xc0) (4 channels: CFA position order)
    // FinishRawParams tail
    float frp_680 = 0.0f;                     // +0x680 (float; -999 in every run) colour functor argument (unused)
    int frp_684 = 0;                          // +0x684 -> PRP+0x4c
    float frp_688 = 0.0f;                     // +0x688 (AE: tuning[0] * hdr ratio)
    // SpatialGainMap at +0x690: +0x698 w, +0x69c h, +0x6a0 c, +0x6a8/+0x6b0/+0x6b8 element strides, +0x6c8 data
    const float* gain_map = nullptr;
    int gm_w = 0, gm_h = 0, gm_c = 0;
    int64_t gm_sx = 1, gm_sy = 0, gm_sc = 0;
    int frp_6d0 = 1;                          // +0x6d0 output colour space (2 -> CCM conversion, not reproduced)
    float frp_6d8 = 0.0f;                     // +0x6d8 net gain (AE)
    float frp_6dc = 0.0f;                     // +0x6dc HDR ratio (AE)
    float frp_6e0 = 0.0f;                     // +0x6e0 shadow parameter (AE)
    int crop_x0 = 0, crop_x1 = 0, crop_y0 = 0, crop_y1 = 0;   // +0x6e4 (x0, x1, y0, y1); empty -> whole input
    int out_w = 0, out_h = 0;                 // +0x6f4, +0x6f8 (<= 0: crop size)
    float frp_6fc = 1.0f;                     // +0x6fc
    bool highlight_compress = false;          // +0x700 byte
    bool sky = false;                         // +0x701 byte (sky path; the global curve is applied either way)
    bool has_extra_lcf_map = false;           // +0x758 (data of the image at +0x720) != null
    bool has_flare_image = false;             // +0x8 non-null with data (+0x38): only used for 4 channels
    bool flare_detection = false;             // +0x108 byte (tuning): 4 channels run flare detection when set
    // not in FinishRawParams: FinishRaw's x4 (int*; null -> 0), passed to ProcessRaw as w1.  1 selects the
    // alternative resampler 0x122b41c (+ 0x12364bc(0, 2)), which is not reproduced.
    int finish_mode = 0;
};

// ------------------------------------------------------------------------------------------------ outputs
struct FusionLevel {
    int w = 0, h = 0;          // level size (level 0 = low-resolution image)
    bool lcf = false;          // x4 of Begin/ContinueExposureFusion (local contrast map in use)
    bool dhs = false;          // x6
    std::vector<uint8_t> lcf_map;   // (h, w) when lcf (otherwise the buffer the reference passes is uninitialised)
};

struct StageArgs {
    // sizes
    float rate = 1.0f;         // input -> output downsample rate (FinishRaw)
    int out_w = 0, out_h = 0;  // GuidedUpsampleTo8Bit output
    int yuv_w = 0, yuv_h = 0;  // RgbRawToYuv output (padded lround(rate * output size))
    int luma_w = 0, luma_h = 0;  // LumaDenoise / BoxDownsample input (padded output size; == yuv when not resampled)
    bool resample = false;     // BilinearDownsample 0x119e714 (yuv -> (3, luma_h, luma_w), s0 = rate) runs
    int lr_w = 0, lr_h = 0;    // low-resolution (BoxDownsample output) size
    // RgbRawToYuv (only elements 0..2 are written; the reference leaves index 3 of its 4-float buffers uninitialised)
    float yuv_black[3], yuv_gains[3];
    // LumaDenoise
    float luma_shot, luma_read, luma_strength[4], luma_revert[4];
    // BoxDownsample
    int box_log2;
    // ChromaDenoise
    float chroma_shot[9], chroma_read[3], chroma_strength[4];
    // ApplyColorMatrix #0 (YUV -> RGB) and #1 (RGB -> YUV): stage matrix m[3*y + x] (Halide (3,3) x fastest)
    float cm0[9]; int16_t cm0_lo[3], cm0_hi[3];
    float cm1[9]; int16_t cm1_lo[3], cm1_hi[3];
    // ApplyGainMapAndCcm
    std::vector<float> gain_map;   // (3, gm_h, gm_w) planar
    int gm_w = 0, gm_h = 0;
    float ccm[9];                  // PRP+0x128, as the stage takes it
    bool highlight_compress;
    float gm_white, gm_rate_x, gm_rate_y, gm_clip, gm_out_scale;
    // exposure fusion
    int n_exp = 0;
    std::vector<int16_t> tone_curves, weight_curves;   // (n_exp, 4096)
    std::vector<int16_t> g2l;                          // (4096) a15 of every fusion stage, a4 of End
    std::vector<FusionLevel> levels;                   // Begin = level 0, Continue k = level k + 1
    int partial_fuse_level = -1;                       // level whose input pyramid is partially fused first
    float partial_fuse_amount = 0.0f;
    // Dehaze
    float dehaze_strength, dehaze_haze;
    // global tone curve (applied with and without sky)
    bool apply_global_curve;
    std::vector<uint16_t> global_curve;                // (4096)
    // Apply3DLut
    std::vector<int16_t> lut3d;                        // (3, 17, 17, 17): [c][B][G][R]
    float lut3d_scale;                                 // s0 of the pipeline call (4095)
    // GuidedUpsampleTo8Bit
    int guided_factor;
    float guided_curves[24];                           // (2, 3, 4): [x|y][band][knot]
    // diagnostics (intermediate PRP values)
    // 4 channels: BayerRawToYuv1x (0x118e990) arguments instead of RgbRawToYuv's
    bool bayer4 = false;
    int cfa = 0;                                       // w2: PRP+0x44 (static bayer pattern)
    int raw_min_x = 0, raw_min_y = 0;                  // Halide mins of the raw planes: -(crop / 2)
    float b2y_black[4], b2y_gains[4];                  // x3, x4: PRP black (RGGB order), 16383-scaled gains
    float b2y_shot[4], b2y_read[4];                    // x5, x6: PRP noise pairs (S, O), RGGB order
    float b2y_s0;                                      // s0: PRP+0x48
    float snr;
    float prp_noise[8];                                // PRP+0x20 (S, O) x 4
    float yuv_noise[12];                               // RawToYuv noise output (luma read [0], shot [3])
    float prp_gain[3];                                 // PRP+0x10: net gain * wb gain (before the 16383 scaling)
    float prp_yuv_pair;                                // PRP+0x48: FRP+0x20 pair table at the SNR
    float prp_chroma_extra[4];                         // PRP+0x80: values 5..8 of the chroma record
    float sharpen_raw[24];                             // PRP+0x2f0: 3 curves x 4 knots x (x, y)
    float prp_luma[8], prp_chroma[8];                  // PRP+0x50 / +0x70 as prep left them (before the rate shift)
    int lcf_w = 0, lcf_h = 0;                          // size of the base local-contrast map
};

bool build_process_raw_args(const Lib& lib, const FrpInput& in, StageArgs* out, std::string* err);

// ------------------------------------------------------------------------------------------------ pieces
// (exposed for the tests that fuzz them against the reference's functions in the emulator)
float estimate_snr(const Lib& lib, float net_gain, float msl, const float noise8[8], int bayer, bool* ok);  // 0x198b4e0
// 0x198b4e0 with a CFA bayer pattern (4 channels): the two green pairs (CFA order noise8) averaged
float estimate_snr4(const Lib& lib, float net_gain, float msl, const float noise8[8], int bayer);
void scale_noise_pair(float g, float pair[2]);                                                 // 0x19856e8
void rate_shift4(const float in8[8], float rate, float out8[8]);                               // 0x127db88
void rate_shift_curves(const float in24[24], float rate, float out24[24]);                    // 0x127dd60
void rgb_noise_to_yuv(const Lib& lib, float s0, const float in6[6], float out12[12]);          // 0x1185848
void hdr_static_luts(const Lib& lib, uint16_t gamma[4096], uint16_t g2l[4096], uint16_t gcurve[4096]);
// HDR tone / weight curves (curve generator 0x123665c); returns n_exp or -1 where the reference's CHECKs fail
int hdr_curves(const Lib& lib, float hdr_ratio, float shadow, bool faces, std::vector<int16_t>* tc,
               std::vector<int16_t>* wc);
void hdr_weight_table(const Lib& lib, float param, int16_t table[4096]);                      // 0x123a414
// colour functor of the 3D LUT: 0x12615cc(r, g, b, c1, c2, aux) then saturation 0x18ad5a8 and blend
void color_xform(const Lib& lib, const float rgb[3], float c1, float c2, int aux, float out[3]);
void sat_post(const float rgb[3], const float p[2], float out[3]);                             // 0x18ad5a8
void chroma_noise_scale(float s, float io12[12]);                                              // 0x11857f4
bool build_lut3d(const Lib& lib, int aux, float sat_lo, float sat_hi, int16_t* lut);
// Dehaze (0x1184ed4), in place on planar int16 RGB (3, H, W)
void dehaze(const Lib& lib, int16_t* img, int W, int H, float strength, float haze);
void global_curve(int16_t* img, size_t n, const uint16_t* lut);

}  // namespace tab
}  // namespace f71
