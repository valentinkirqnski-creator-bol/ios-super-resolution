// sabre63_app.h - the app side of the GCam 6.3.017 SABRE engine (Config::gcam63_sabre_enabled): burst in (DNG files
// or captured raw buffers), outputs beside dng_path:
//   <dng_path>                                     Adobe-layout linear DNG, the reference's u16 values (black 1024,
//                                                  white 16383, the source's colour tags) -- always written
//   <stem>_gcam63emu_frame<k>_rejection_weight.png / _dilated_weight.png, <stem>_gcam63emu_fraction_of_frames_merged.png
//                                                  (Config::gcam63_sabre_save_mask; post.py encoding)
//   <stem>.gcam63.jpg                              JPEG output (Config::gcam63_sabre_jpeg): GCam 6.3 finishing port
//                                                  (core/gcam63/finish); 1x: + RAISR 2x -> 48 MP
//   <stem>.gcam63_legacy.dng                       only if the finishing fails: the merge in the app's own DNG layout,
//                                                  for the app's current JPEG export (fallback)
// Stress test (Config::gcam63_stress, GCam's own alignment-corruption hook, cpu/stress.h): instead of <dng_path>,
//   <stem>_stress_robustON.dng / <stem>_stress_robustOFF.dng (same corrupted flow, robustness on / off), each with its
//   <stem>_stress_robust{ON,OFF}.gcam63.jpg in JPEG mode; the masks (named as above) are the ON run's.
// Mode: Config::scale <= 1.5 -> the reference's --mode 1x, else --mode full2x. Returns the preview, or an empty Image
// with the reason in *why (the caller then runs the other engines).
#pragma once
#include <cstdint>
#include <string>
#include <vector>

#include "../../pipeline.h"

namespace hhsr {

// One captured raw frame (AVCapturePhoto Bayer buffer) with the metadata the reference reads from a DNG.
struct Gcam63CaptureFrame {
    const uint8_t *data = nullptr;   // 16-bit samples
    int w = 0, h = 0, bytes_per_row = 0;
    double exposure_s = 0;           // ExposureTime
    int iso = 0;                     // ISOSpeedRatings
};
struct Gcam63CaptureMeta {           // of the base frame (frame 0)
    double neutral[3] = {1, 1, 1};   // AsShotNeutral
    double noise_s = 0, noise_o = 0; // NoiseProfile, first pair
    float black[4] = {0, 0, 0, 0};   // BlackLevel per CFA site (row-major 2x2)
    int white = 0;                   // WhiteLevel
    int cfa[2][2] = {{2, 1}, {1, 0}};// 0 R, 1 G, 2 B
};

Image process_burst_gcam63_sabre_paths(const std::vector<std::string> &paths, const Config &cfg, const std::string &dng_path,
                                       const ProgressFn &progress, int maxPreviewDim, std::string *why);
Image process_burst_gcam63_sabre_capture(const std::vector<Gcam63CaptureFrame> &frames, const Gcam63CaptureMeta &meta,
                                         const Config &cfg, const std::string &dng_path, const ProgressFn &progress,
                                         int maxPreviewDim, std::string *why);

}  // namespace hhsr
