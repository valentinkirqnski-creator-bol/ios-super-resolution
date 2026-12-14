#pragma once
//
// RAW input/output. Two paths are provided:
//   1. A synthetic burst generator, so the full pipeline is runnable and
//      testable on-device immediately without any RAW files or extra deps.
//   2. A libraw-backed DNG/RAW loader (compiled only when HAVE_LIBRAW is set
//      and a prebuilt arm64 libraw is linked; see CMakeLists.txt).
//
#include "types.h"
#include <vector>
#include <string>
#include <cstdint>

namespace hhsr {

// Generates `n` slightly shifted/noisy frames of a synthetic Bayer scene.
// Useful for validating the pipeline end-to-end on a device.
std::vector<Image> synth_burst(int h, int w, int n, unsigned seed = 1234);

// Loads a burst of DNG/RAW files (first path == reference). Fills `cfg` fields
// read from metadata (CFA, white balance, alpha/beta) when available.
std::vector<Image> load_raw_burst(const std::vector<std::string>& paths, Config& cfg);

// Loads a single DNG/RAW frame. When `is_reference`, populates `cfg` metadata.
// If crop_h/crop_w > 0, crops to that even size (top-left) for burst consistency.
Image load_raw_frame(const std::string& path, Config& cfg, bool is_reference,
                     int crop_h = 0, int crop_w = 0);

// A DNG's EXIF ExposureTime (s, the rational) and ISOSpeedRatings, as RCam 6.3 MFM's reader takes them (RCam
// robustness, core/rob63s). False when either is missing.
bool read_exif_exposure_iso(const std::string& path, double* exp_s, int* iso);
// Settings > Calibrated Noise Model (core/devnoise.h): the camera's calibrated model at iso replaces cfg's NoiseProfile
// (alpha_dng / beta_dng per colour, device_noise_* per CFA site; cfg.cfa must be set). Appends a line to
// cfg.debug_string_capture. false (cfg unchanged): the switch is off, no table, or the camera is not in it.
bool apply_device_noise(Config& cfg, const std::string& camera, const std::string& lens, float iso);

// A DNG's capture time (EXIF DateTimeOriginal + SubsecTimeOriginal) in ns on a local-time axis: only differences
// within a burst are meaningful. False when DateTimeOriginal is missing.
bool read_exif_capture_time_ns(const std::string& path, int64_t* ns);

// Brightness matching within a burst (Config::exposure_match_enabled): per-2x2-CFA-site median and maximum of
// a raw frame's inner 3/4 (the maxima cap brightened pixels at the reference's saturation), and in-place scaling
// of a comparison frame by one exposure gain.
void raw_site_stats(const Image& raw, float med[4], float mx[4]);
void apply_raw_gain(Image& raw, float g, const float ref_max[4]);

// Convert a normalized RGB float image [H,W,3] (0..1) to packed 8-bit RGBA
// (for handing back to Android Bitmap). Applies sRGB gamma.
std::vector<uint8_t> to_rgba8(const Image& rgb);

} // namespace hhsr
