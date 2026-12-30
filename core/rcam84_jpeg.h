#pragma once
//
// JPEG output through our clean-room reproduction of the RCam 8.4.167 finishing (core/rcam84/finish,
// f84::finish84_to_jpeg) applied to THIS app's merged image (RCam 6.1 MFM or the Wronski merge), with the finishing's
// own noise reduction (LumaDenoise and ChromaDenoise at their own strength, from the base frame's noise profile:
// ShotMeta::nr_luma = nr_chroma = 1; 0 switches one off). Every table
// the finishing needs is read at run time from the user-imported 8.4 library (the 8.4.167 library, md5
// f5e5c600...; core/rcam84/rcam84_libimport.h); nothing of the library is in this code.
//
// What the finishing takes (f84_finish.h / f84_types.h) and how this adapter provides it:
//   * the base frame: frame 0 of the burst (the merge engine's base frame), its metadata and its raw cropped to the
//     region the merge covers (the finishing's auto exposure meters it). DNG input: f84::dng_read_frame on that file;
//     captured frames: the same fields from the capture metadata (rcam_base_from_raw).
//   * the merge: interleaved RGB u16 at MFM output levels (merge_black = g * black, merge_white = g * white,
//     g = max(16384 / (white + 1), 1): 2112 / 16380 for 12-bit input), camera space, NOT white balanced (the
//     finishing applies the base frame's AsShotNeutral itself).
//   * the merge geometry (f84::MergeMode): the whole sensor at 1x = k1x, on the 2x grid = kFull2x, the 2x lens crop on
//     the 2x grid = kZoom2x2xGrid, the same crop at 1x = kZoom2x (kept at the crop's size). Any other
//     crop zoom is finished the same way: the finishing takes only the merged region and its size.
//
// The merged LinearRaw DNG, as load_linear_dng_rgb16_info returns it (both writers: RCam 6.1's 16-bit SubIFD,
// black 1024 / white 16383, and the Wronski merge's LinearRaw IFD0), is camera RGB in [0, 65535] with black 0:
//   s_c = round(clamp(u_c, 0, 1) * 65535),  u_c = (raw - black_c) / (white - black_c)  (unwhitened camera space)
// or, for a pre-whitened file (AnalogBalance != 1), u_c = s_c / 65535 * AB[G] / AB[c]. So
//   merge_c = round(B_c + u_c * (merge_white - B_c)),  B_c = g * black_c (= merge_black when black_c = black[0]).
#include <cstdint>
#include <string>
#include <vector>

#include "dng_writer.h"
#include "rcam84/finish/f84_finish.h"

namespace hhsr {

// The base frame for one merged image: ShotMeta (merge_w / merge_h = the merge it was built for) + its raw crop.
struct RcamBaseFrame {
    f84::ShotMeta meta;
    f84::MergeMode mode = f84::MergeMode::k1x;
    std::vector<uint16_t> raw;      // meta.base_raw.data points here
    std::string source;             // "DNG <name>" / "captured frame 1" (status / provenance)
    RcamBaseFrame() = default;
    RcamBaseFrame(const RcamBaseFrame&) = delete;            // meta.base_raw points into raw: moves only
    RcamBaseFrame& operator=(const RcamBaseFrame&) = delete;
    RcamBaseFrame(RcamBaseFrame&& o) noexcept { *this = std::move(o); }
    RcamBaseFrame& operator=(RcamBaseFrame&& o) noexcept {
        meta = o.meta;
        mode = o.mode;
        raw = std::move(o.raw);
        source = std::move(o.source);
        meta.base_raw.data = raw.empty() ? nullptr : raw.data();
        o.clear();
        return *this;
    }
    bool valid() const { return meta.base_raw.data != nullptr && !raw.empty() && meta.merge_w > 0; }
    void clear() {
        meta = f84::ShotMeta();
        mode = f84::MergeMode::k1x;
        std::vector<uint16_t>().swap(raw);
        source.clear();
    }
};

// Where the merge sits on the sensor: the region of frame 0 the merge engine merged (RCam 6.1 MFM: a centred crop of
// round(size / zoom / 4) * 4, origin (size - crop) / 4 * 2, one column in for GRBG / GBRG; mfm61_engine.cpp) and the
// 8.4 finishing mode that goes with it.
struct RcamMergeView {
    int sensor_w = 0, sensor_h = 0;   // the full sensor
    int win_x0 = 0, win_y0 = 0;       // the frame buffer's origin on the sensor (a 2x capture crop; 0 = full frame)
    int x0 = 0, y0 = 0, w = 0, h = 0; // the merged region on the sensor
    int scale = 1;                    // merge grid / raw grid
    f84::MergeMode mode = f84::MergeMode::k1x;
};

// window (win_x0, win_y0, win_w x win_h): the frame buffer on the sensor (the whole sensor, or a capture-time centre
// crop: window_zoom = its zoom, 1 = none); cfa: colours at the window's origin (0 R, 1 G, 2 B, row-major 2x2);
// pre_crop_zoom: the bridge's even-aligned centre crop of the window before the merge (captured frames); engine_zoom:
// the merge engine's own crop (DNG input); scale: Config::scale (>= 1.5 = the 2x grid).
bool rcam_merge_view(int sensor_w, int sensor_h, int win_x0, int win_y0, int win_w, int win_h, const int cfa[4],
                     float window_zoom, float pre_crop_zoom, float engine_zoom, float scale, RcamMergeView& v,
                     std::string* why);

// Capture metadata of the base frame: exactly the fields the finishing's DNG reader takes.
struct RcamRawMeta {
    double exposure_time_s = 0;      // EXIF ExposureTime
    int iso = 0;                     // EXIF ISOSpeedRatings[0]
    double as_shot_neutral[3] = {1, 1, 1};
    double noise_profile[2] = {0, 0};          // NoiseProfile of the first plane (S, O)
    double color_matrix[9] = {0};              // ColorMatrix2, else ColorMatrix1
    double color_matrix_lamp[9] = {0};         // ColorMatrix1 when there is a ColorMatrix2 too, else 0
    double forward_matrix[9] = {0};            // ForwardMatrix2, else ForwardMatrix1 (unused by the normal finishing)
    float black_level[4] = {0, 0, 0, 0};       // per CFA position of the window's origin, row-major 2x2
    int white_level = 0;
    int cfa[4] = {0, 1, 1, 2};                 // CFA colours at the window's origin (0 R, 1 G, 2 B), row-major 2x2
};

// raw: the frame buffer (the view's window), row stride in ELEMENTS. Copies only the merged region.
bool rcam_base_from_raw(const uint16_t* raw, size_t stride, const RcamRawMeta& md, const RcamMergeView& v,
                        const std::string& source, RcamBaseFrame& out, std::string* why);

// DNG input: frame 0's DNG (f84::dng_read_frame), the merge engine's crop = crop_zoom.
bool rcam_base_from_dng(const std::string& dng_path, float scale, float crop_zoom, RcamBaseFrame& out,
                        std::string* why);

// The adapter: the merged DNG's samples (interleaved RGB u16, W x H, as load_linear_dng_rgb16_info returns them) ->
// the finishing's merge input, in place. info: that DNG's tags (AnalogBalance marks pre-whitened pixels).
// stored_black / stored_white (3 each, optional): the file's own BlackLevel / WhiteLevel when they are not 0 / 65535
// (the RCam 6.1 writer: 1024 / 16383), which the reader rescaled to [0, 65535]; the adapter then maps each stored
// level straight to the merge (one rounding: exact), instead of going through the reader's 16-bit rescale.
bool rcam_merge_from_linear_dng16(std::vector<uint16_t>& rgb, int W, int H, const LinearDngColorInfo& info,
                                  const f84::ShotMeta& meta, std::string* why, const float* stored_black = nullptr,
                                  const float* stored_white = nullptr);
// BlackLevel / WhiteLevel of the merged DNG's full-size image (IFD0, or the SubIFD under a reduced-resolution IFD0 as
// the RCam 6.1 writer lays it out). false (and 0 / 65535) when the file has none or is not little-endian TIFF.
bool rcam_dng_stored_levels(const std::string& dng_path, float black[3], float white[3]);
// The inverse (tests only): MFM merge levels -> the merged DNG's unwhitened u16 samples.
void rcam_linear_dng16_from_merge(std::vector<uint16_t>& rgb, const f84::ShotMeta& meta);

// Exif written into the finished JPEG (0 / empty = tag omitted).
struct RcamJpegExif {
    int orientation = 0;                 // 0 = the merged DNG's own Orientation
    std::string make, model, software, datetime, lens_model;   // datetime "YYYY:MM:DD HH:MM:SS"
    float iso = 0.f, exposure_s = 0.f, f_number = 0.f, focal_mm = 0.f;
};

struct RcamJpegOptions {
    float nr_luma = 1.f;     // 1 = the finishing's own LumaDenoise strength, 0 = off
    float nr_chroma = 1.f;   // 1 = the finishing's own ChromaDenoise strength, 0 = off
    int merged_frames = 0;   // the 7.1 night finishing: frames in the merge, for the merged noise model (NightShot71; 0 / 1 = one)
    float look_vibrance = 1.f, look_contrast = 1.f;   // the 7.1 night finishing's look (NightShot71; 1 = untouched)
    float look_brightness = 1.f;   // and its brightness (1 = untouched)
    float look_sharpness = 0.f;    // and its extra sharpening (NightShot71; 0 = none)
    // noise reduction where few frames were merged (finish/area71.h): how many other frames, others_w x others_h; empty = off
    std::vector<float> others;
    int others_w = 0, others_h = 0;
    float analog_gain = 1.f;       // the base frame's gain for the metering (NightShot71; 1 = not taken into account)
    float corner_zoom = 0.f;       // and the lens's dark corners (NightShot71; 0 = as they are)
    float pixel_colours = 0.f;     // its own white balance model and colour matrix, converted for this camera (foreign71.h): 0 .. 1
    // The 8.4 finishing's own upscaler (RAISR) after it: the JPEG twice as wide and high. Skipped, with the reason in
    // the stats' note, when the result would have more than raisr_max_pixels (48 MP: the largest checked).
    bool raisr = false;
    size_t raisr_max_pixels = (size_t)8064 * 6048;
    // Both > 0: the JPEG gets exactly this size when the merge is smaller (a zoomed 12 MP photo), whatever `raisr`
    // says. From 2x on with RAISR (and Lanczos-3 for what is left), otherwise, or beyond raisr_max_pixels, Lanczos-3.
    int full_w = 0, full_h = 0;
    bool enlarges(int w, int h) const { return full_w >= w && full_h >= h && (full_w > w || full_h > h) && w > 0 && h > 0; }
    std::string lib84;       // for the 7.1 finishing: the 8.4 library whose RAISR enlarges to full_w x full_h (empty: Lanczos-3)
    int quality = 95;        // the finishing's
    bool exif = true;        // add an Exif APP1 (exif_fields); false = the finishing's bytes untouched
    RcamJpegExif exif_fields;
};

// Inserts an Exif APP1 segment (IFD0: Make, Model, Orientation, Software, DateTime; Exif IFD: ExposureTime, FNumber,
// ISO, DateTimeOriginal, FocalLength, LensModel) after SOI (+ JFIF APP0). The entropy-coded data and every other byte
// of the JPEG stay as they are.
void rcam_jpeg_add_exif(std::vector<uint8_t>& jpeg, const RcamJpegExif& e);

// Reads the merged LinearRaw DNG, converts it and runs the RCam 8.4 finishing (no RAISR). stats->note gets the
// finishing's per-shot values. The library is md5-checked when it is opened. Peak memory at 48 MP: the finishing
// (~1.5 GB on the PC; the DNG samples are freed once it has its own planar copy).
bool rcam_finish_linear_dng(const std::string& lib_path, const RcamBaseFrame& base, const std::string& dng_path,
                            const RcamJpegOptions& opt, std::vector<uint8_t>& jpeg, f84::FinishStats* stats,
                            std::string* why);

} // namespace hhsr
