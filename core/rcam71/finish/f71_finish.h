// RCam 7.1.015 Low Light / Astro finishing, our own C++: the app's merged linear RGB (or, bayer4, a method-0
// 4-channel Bayer merge, BayerRawToYuv1x st71_bayer2yuv.cpp) + the base frame's DNG data
// -> the JPEG RCam 7.1's code produces from the same inputs (byte-identical to the emulator oracle
// harness/night71.py, which runs the 7.1.015 library with the CPU processing path).
//
// Chain (each module documents the reference functions it reproduces):
//   MeasureMeanSignalLevelNormalized (f71_msl.cpp)            -> FrameMetadata+0x1c
//   AWB on the base frame, RunAwbOnBaseFrame (awb71*.cpp)     -> AwbInfo, neutral point
//   FinishImage AE: RunAe / ComputeAeResults (ae71_*.cpp)     -> AeResults, FinishRawParams AE fields
//   GetTuning('blueline') RawFinishParams (tun71_finish.cpp)  -> FinishRawParams+0x10..+0x150
//   FinishRaw: FrameMetadataToRgb 0x198b858, 3-channel switch, ProcessRaw argument preparation (tab71_*.cpp)
//   ProcessRaw stages: RgbRawToYuv, LumaDenoise, BoxDownsample, ChromaDenoise (st71_*), ApplyColorMatrix,
//     ApplyGainMapAndCcm, exposure fusion, Dehaze, SegmentSky + DarkenSky (sky71*), global curve, Apply3DLut,
//     ApplyColorMatrix, sky luma denoise + composite, GuidedUpsampleTo8Bit
//   WriteJpgToMemory 0x186e438 (f71_jpeg.cpp), quality 95, no EXIF.
// Every table, weight, network and constant of the reference's is read from the user's .so at run time (md5-checked).
// Device tuning: "blueline" (both modes; 7.1's finishing is identical for Low Light and Astro).
#pragma once
#include <cstddef>
#include <cstdint>
#include <functional>
#include <string>
#include <vector>
#include "f71_lib.h"

namespace f71 {

struct NightShot71 {
    // ---- base frame (DNG): visible raw area, CFA, levels, exposure, white balance, noise
    const uint16_t* base_raw = nullptr;
    int raw_w = 0, raw_h = 0;
    ptrdiff_t raw_stride = 0;                  // elements
    int bayer = 0;                             // 1 RGGB, 2 BGGR, 3 GRBG, 4 GBRG
    float black[4] = {0, 0, 0, 0};             // per CFA position (y & 1) * 2 + (x & 1) order as the harness passes
    int white = 0;                             // 1023, 4095 or 16383 (AWB runs on the 10-bit scale)
    double exposure_s = 0;                     // EXIF ExposureTime
    double as_shot_neutral[3] = {1, 1, 1};     // AsShotNeutral (only used if AWB is skipped: never in this path)
    double noise_S = 0, noise_O = 0;           // DNG NoiseProfile (S, O)
    // Frames in the 3-channel merge (> 1): the noise model handed to the finishing is the merged one, per channel
    // noise * curve(SNR of one frame) / frames, as RCam does after its multi-frame merge (0x11335ac -> 0x1133078).
    // 0 / 1: one frame's model as it is.
    int merged_frames = 0;
    bool nz4 = false;                          // Settings > Noise Model: per CFA site (row-major 2x2) instead
    float nz_s[4] = {0, 0, 0, 0}, nz_o[4] = {0, 0, 0, 0};
    // ---- the merge: planar (3, H, W) or interleaved (H, W, 3) u16, black / white levels of the merge
    const uint16_t* merge = nullptr;
    int merge_w = 0, merge_h = 0;
    bool merge_planar = false;
    std::vector<uint16_t>* merge_free = nullptr;   // interleaved merge: freed once the planar copy is made (memory)
    float merge_black = 2112.0f;
    int merge_white = 16380;
    // ---- 4-channel input (a method-0 / Wiener MergeResult): merge = planar (4, merge_h, merge_w) half-resolution
    // Bayer planes in CFA position order; FinishShot hands it to FinishRaw without the 3-channel switch, with the
    // merged levels / noise model, the reference frame's msl, the full-resolution crop and the output size
    bool bayer4 = false;
    float bayer_black[4] = {2112, 2112, 2112, 2112};  // FrameMetadata black (CFA position order)
    float bayer_noise[8] = {0, 0, 0, 0, 0, 0, 0, 0};  // merged noise model (S, O) per CFA position
    float bayer_msl = 0;                               // FrameMetadata+0x1c (the reference frame's)
    int crop_x0 = 0, crop_x1 = 0, crop_y0 = 0, crop_y1 = 0;   // FRP+0x6e4, full-resolution pixels
    int out_w = 0, out_h = 0;                          // FRP+0x6f4 / +0x6f8
    // ---- options
    bool sky = true;                           // FinishShot: ux_mode 4 && optimize_sky && enable_sky_optimization
    int jpeg_quality = 95;
    std::string device = "blueline";
    // FuzeFrame noise reduction (NOT RCam; Settings "Low Light Noise Reduction"): LumaDenoise / ChromaDenoise (and
    // the sky luma denoise) are told the noise is this fraction of RCam's model. 1 = RCam 7.1's own (byte-identical).
    float nr_luma = 1.0f, nr_chroma = 1.0f;
    // JPEG look (NOT RCam's; 1 = untouched, byte-identical), applied after the tone mapping. Vibrance: U / V scaled by up
    // to this factor, fully for pale colours and less the stronger a colour already is. Contrast: an S-curve on Y with
    // this slope at mid-grey (0.46) and fixed ends.
    // Brightness: Y to the power 1 / this, before the contrast; black and white stay.
    float look_vibrance = 1.0f, look_contrast = 1.0f, look_brightness = 1.0f;
    // Sharpening of the finished picture (NOT RCam's; 0 = none, byte-identical): this much of the fine brightness detail
    // (Gaussian, sigma 1 pixel) is added again; faint detail, which is mostly noise, gets less and edges get no halos.
    float look_sharpness = 0.0f;
    // The lens's dark corners: the finishing brightens them with the phone's shading map, which here is flat (its own test
    // input). >= 1: the map of the iPhone 15 main camera (5.96 mm) for a centred window 1 / corner_zoom of the sensor's
    // width; 0: flat (the reference's bytes).
    float corner_zoom = 0.0f;
    // the base frame's gain over the lowest one: how dark the scene was. 1 = not taken into account (as the reference
    // harness; what this app's photos are finished with); astro shots pass the real one, their sky treatment depends on it.
    float analog_gain = 1.0f;
    // Called with the finished RGB just before the JPEG is written; may enlarge it and change w, h. Empty: nothing.
    std::function<void(std::vector<uint8_t>& rgb, int& w, int& h)> resize;
    // Colours of the camera that took the frames (NOT RCam's): its white balance gains and the matrix balanced camera
    // RGB -> linear sRGB (row-major) instead of the own AWB's, whose calibration and matrix belong to the reference
    // phone's sensor. The AWB still measures the scene brightness. false = the reference's (byte-identical).
    bool camera_colours = false;
    float camera_gains[3] = {1, 1, 1};
    float camera_rgb2rgb[9] = {1, 0, 0, 0, 1, 0, 0, 0, 1};
    // The own AWB on a foreign camera (NOT RCam's; needs camera_colours): the raw is converted to the reference phone's
    // colours, the AWB estimates the light and its colour matrix there, and both are converted back to this camera
    // (finish/foreign71.h). XYZ -> camera matrices of this camera (row-major) for lamp light (A) and daylight (D65).
    // 0: off; 1: fully; between: that much of the way from the camera's own gains and matrix.
    float foreign_awb = 0.0f;
    double camera_xyz_a[9] = {0}, camera_xyz_d65[9] = {0};
};

struct NightInfo71 {
    float msl = 0;
    float noise_div[3] = {1, 1, 1};   // what the noise variances of R, G, B were divided by (merged_frames)
    float awb_gains[4] = {0, 0, 0, 0};
    float awb_lsb = 0;
    bool foreign_awb = false;   // the AWB's light and matrix were used, converted back to this camera
    float short_tet = 0, long_tet = 0, net_gain = 0, hdr_ratio = 0;
    int n_exp = 0;
    int out_w = 0, out_h = 0;   // the JPEG's size
    bool sky_ok = false;
    float sky_ratio = 0;
    double ms_params = 0, ms_stages = 0, ms_jpeg = 0;
};

// Whole finishing.  jpeg: output file bytes.  rgb8 (optional): the finished interleaved RGB before JPEG.
bool night71_to_jpeg(const Lib& lib, const NightShot71& in, std::vector<uint8_t>* jpeg, std::string* err,
                     NightInfo71* info = nullptr, std::vector<uint8_t>* rgb8 = nullptr);

// pieces (tests)
bool msl_channel_table(const Lib& lib, int table[4], std::string& err);
float measure_mean_signal_level(const int table[4], const uint16_t* raw, int w, int h, ptrdiff_t row_stride,
                                int bayer, const float black_levels[4], int white_level);

}  // namespace f71
