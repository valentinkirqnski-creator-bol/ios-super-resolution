#pragma once
//
// JPEG output through our clean-room reproduction of Google Camera 8.4.167's finishing (core/rcam84/finish,
// f84::finish84_to_jpeg) applied to THIS app's merged image, with RCam's two denoisers off (LumaDenoise and
// ChromaDenoise see zero noise: ShotMeta::nr_luma = nr_chroma = 0). Every Google table the finishing needs is read at
// run time from the user-imported libgcastartup.so (8.4.167, md5 f5e5c600...); nothing Google's is in this code.
//
// What the finishing takes (f84_finish.h / f84_types.h) and how this adapter provides it:
//   * the base frame: the pipeline's REFERENCE frame (process_burst_*_to_dng's ref_index_out), its DNG metadata and
//     its raw cropped to the merge's rect A (RCam's AE meters it). DNG input: f84::shot_meta_from_dng on that file.
//     Captured frames held in memory: the same fields from the capture metadata and the same crop / levels
//     (rcam_base_from_raw mirrors f84_shot.cpp line by line).
//   * the merge: interleaved RGB u16 at RCam's MFM output levels (merge_black = g * black, merge_white = g * white,
//     g = max(16384 / (white + 1), 1): 2112 / 16380 for 12-bit input), camera space, NOT white balanced (the
//     finishing applies the base frame's AsShotNeutral itself: f84_ae_blob.cpp wb = 1 / as_shot_neutral -> blob
//     +0x304.., f84_params.cpp pr_gain = net_gain * wb; ProcessRaw scales (v - merge_black) by
//     16383 / (merge_white - merge_black) * pr_gain).
//   * merge geometry (MergeMode) from the merged image's size: 1x = sensor (12 MP), full2x = 2 x sensor (48 MP),
//     zoom2x on the 2x grid = 2 x the centre crop (the 2x lens button), only where the pipeline's crop is RCam's.
//
// The app's merged LinearRaw DNG (pipeline_paths.cpp encode_band_rows_ptr, dng_writer.cpp) stores
//   s_c = round(clamp(v_c * k_c, 0, 1) * 65535),  v_c = (raw - black_c) / (white - black_c) * wb[c] / wb[G]
// (raw_io.cpp / SRBridge DecodeRawFrameDictionary), k_c = wb[G] / wb[c] when Config::dng_store_unwhitened (default:
// AsShotNeutral = 1 / gains, no AnalogBalance) and k_c = 1 otherwise (AsShotNeutral = 1, AnalogBalance = gains).
// So the camera-space value is u_c = s_c / 65535 (unwhitened) or s_c / 65535 * AB[G] / AB[c] (pre-whitened), and
//   merge_c = round(B_c + u_c * (merge_white - B_c)),  B_c = g * black_c (= merge_black when black_c = black[0])
// i.e. the base frame's raw scale x g. Clipping: the DNG already clips camera space at sensor white (u <= 1); a
// pre-whitened DNG clipped at the white-balanced 1, which the finishing's own WB gain maps back to its white.
#include <cstdint>
#include <string>
#include <vector>

#include "dng_writer.h"
#include "rcam84/finish/f84_finish.h"

namespace hhsr {

// The base frame for one merged image: ShotMeta (merge_w / merge_h = the merge it was built for) + its rect-A raw.
struct RcamBaseFrame {
    f84::ShotMeta meta;
    f84::MergeMode mode = f84::MergeMode::k1x;
    std::vector<uint16_t> raw;      // meta.base_raw.data points here
    std::string source;             // "DNG <name>" / "captured frame N" (status / provenance)
    bool valid() const { return meta.base_raw.data != nullptr && !raw.empty() && meta.merge_w > 0; }
    void clear() { *this = RcamBaseFrame(); }
};

// The merge geometry the pipeline produces for (scale, crop zoom) on a sensor_w x sensor_h raw, when RCam's finishing
// has it: scale 1 / zoom 1 -> k1x, scale 2 / zoom 1 -> kFull2x, scale 2 / zoom 2 -> kZoom2x2xGrid (only when the
// pipeline's even-aligned centre crop is RCam's rect A). false (why) otherwise.
bool rcam_merge_geometry(int sensor_w, int sensor_h, float scale, float crop_zoom, f84::MergeMode& mode,
                         int& merge_w, int& merge_h, std::string* why);

// DNG input: f84::shot_meta_from_dng on the reference frame's DNG.
bool rcam_base_from_dng(const std::string& dng_path, float scale, float crop_zoom, RcamBaseFrame& out,
                        std::string* why);

// Captured frame in memory (AVCapturePhoto pixel buffer + its metadata): exactly the fields f84's DNG reader takes.
struct RcamRawMeta {
    double exposure_time_s = 0;      // EXIF ExposureTime
    int iso = 0;                     // EXIF ISOSpeedRatings[0]
    double as_shot_neutral[3] = {1, 1, 1};
    double noise_profile[2] = {0, 0};          // NoiseProfile of the first plane (S, O)
    // Settings > Noise Model (core/devnoise.h): the device's calibrated model per CFA position (row-major 2x2), when
    // the bridge found one; the RCam engines read it per site (noise_profile then holds its green mean)
    bool device_noise = false;
    float device_noise_s[4] = {0, 0, 0, 0}, device_noise_o[4] = {0, 0, 0, 0};
    double color_matrix[9] = {0};              // ColorMatrix2, else ColorMatrix1
    double forward_matrix[9] = {0};            // ForwardMatrix2, else ForwardMatrix1 (unused by the normal finishing)
    float black_level[4] = {0, 0, 0, 0};       // per CFA position, row-major 2x2
    int white_level = 0;
    int cfa[4] = {0, 1, 1, 2};                 // CFA colours (0 R, 1 G, 2 B), row-major 2x2
};
// raw: w x h u16, row stride in ELEMENTS. Copies only the rect-A crop.
bool rcam_base_from_raw(const uint16_t* raw, int w, int h, size_t stride, const RcamRawMeta& md, float scale,
                        float crop_zoom, const std::string& source, RcamBaseFrame& out, std::string* why);

// The adapter: the merged DNG's samples (interleaved RGB u16, W x H, as load_linear_dng_rgb16_info returns them) ->
// finish84's merge input, in place. info: that DNG's tags (AnalogBalance marks pre-whitened pixels).
bool rcam_merge_from_linear_dng16(std::vector<uint16_t>& rgb, int W, int H, const LinearDngColorInfo& info,
                                  const f84::ShotMeta& meta, std::string* why);
// The inverse (tests only): finish84 merge levels -> the merged DNG's unwhitened u16 samples.
void rcam_linear_dng16_from_merge(std::vector<uint16_t>& rgb, const f84::ShotMeta& meta);

// Exif written into the finished JPEG (0 / empty = tag omitted).
struct RcamJpegExif {
    int orientation = 0;                 // 0 = the merged DNG's own Orientation
    std::string make, model, software, datetime, lens_model;   // datetime "YYYY:MM:DD HH:MM:SS"
    float iso = 0.f, exposure_s = 0.f, f_number = 0.f, focal_mm = 0.f;
};

struct RcamJpegOptions {
    float nr_luma = 0.f;     // 0 = RCam's LumaDenoise off, 1 = RCam's own strength
    float nr_chroma = 0.f;   // 0 = RCam's ChromaDenoise off, 1 = RCam's own strength
    // RCam 8.4 Low Light finishing (rcam84/finish/n84_finish.h night84_to_jpeg): RCam's FFCC AWB on the base frame,
    // the Low Light AE (ux_mode 4, night EV boost, HDR ratio limit 17.94), the AWB-method colour look. If the AWB
    // cannot run on this base frame (e.g. a white level that is not a 10-bit scale), the normal RCam 8.4 finishing runs
    // instead and RcamFinishInfo says why (as commit 868d09e's mfm84::finish_jpeg).
    bool lowlight = false;
    int quality = 95;        // RCam's
    bool exif = true;        // add an Exif APP1 (exif_fields); false = the finishing's bytes untouched
    RcamJpegExif exif_fields;
};

// Inserts an Exif APP1 segment (IFD0: Make, Model, Orientation, Software, DateTime; Exif IFD: ExposureTime, FNumber,
// ISO, DateTimeOriginal, FocalLength, LensModel) after SOI (+ JFIF APP0). The entropy-coded data and every other byte
// of the JPEG stay as they are.
void rcam_jpeg_add_exif(std::vector<uint8_t>& jpeg, const RcamJpegExif& e);

// What rcam_finish_linear_dng ran.
struct RcamFinishInfo {
    bool lowlight = false;        // the Low Light finishing ran
    std::string night_fallback;      // night requested but its AWB could not run: why (the normal finishing ran)
    float awb_gains[4] = {1, 1, 1, 1};   // Low Light: RCam's AwbInfo gains (R, Gr, Gb, B)
    float log_scene_brightness = 0;
};

// Reads the merged LinearRaw DNG, converts it and runs the RCam 8.4 finishing (normal, or Low Light with
// opt.lowlight; no RAISR). stats->note gets the finishing's per-shot values. Peak memory at 48 MP: the DNG samples
// (290 MB) + the finishing (~1.5 GB on the PC).
bool rcam_finish_linear_dng(const std::string& lib_path, const RcamBaseFrame& base, const std::string& dng_path,
                            const RcamJpegOptions& opt, std::vector<uint8_t>& jpeg, f84::FinishStats* stats,
                            std::string* why, RcamFinishInfo* info = nullptr);

// The same with the FuzeFrame finishing (core/ffinish, no Google library): our own AE + exposure-fusion tone mapping,
// colour and sharpening tuned to look like RCam 8.4's JPEG, standard JPEG tables. Same inputs and Exif as above
// (opt.nr_* unused: no denoising). stats_note: the finishing's one-line summary.
bool ff_finish_linear_dng(const RcamBaseFrame& base, const std::string& dng_path, const RcamJpegOptions& opt,
                          std::vector<uint8_t>& jpeg, std::string* stats_note, double* ms_total, int* out_w,
                          int* out_h, std::string* why);

} // namespace hhsr
