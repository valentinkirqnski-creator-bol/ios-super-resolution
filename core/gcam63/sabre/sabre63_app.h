// sabre63_app.h - the app side of the GCam 6.3.017 SABRE engine, FuzeFrame's only processing engine: burst in (DNG
// files or captured raw buffers), outputs beside dng_path:
//   <dng_path>                                     Adobe-layout linear DNG, the reference's u16 values (black 1024,
//                                                  white 16383, the source's colour tags) -- always written
//   <stem>_gcam63emu_frame<k>_rejection_weight.png / _dilated_weight.png, <stem>_gcam63emu_fraction_of_frames_merged.png
//                                                  (Config::gcam63_sabre_save_mask; post.py encoding)
//   <stem>.gcam63.jpg                              JPEG output (Config::gcam63_sabre_jpeg): GCam 6.3 finishing port
//                                                  (core/gcam63/finish); 1x: + RAISR 2x -> 48 MP
// Stress test (Config::gcam63_stress, GCam's own alignment-corruption hook, cpu/stress.h): instead of <dng_path>,
//   <stem>_stress_robustON.dng / <stem>_stress_robustOFF.dng (same corrupted flow, robustness on / off), each with its
//   <stem>_stress_robust{ON,OFF}.gcam63.jpg in JPEG mode; the masks (named as above) are the ON run's.
// Mode: Config::scale <= 1.5 -> the reference's --mode 1x, else --mode full2x. Returns the preview, or an empty Image
// with the reason in *why (there is no other engine: the caller saves nothing). If the engine ran but the JPEG
// finishing failed, the preview is still returned, the SABRE DNG(s) exist, no .gcam63.jpg was written for that output
// and *finish_error says why (empty when the finishing succeeded or was not requested).
#pragma once
#include <cstdint>
#include <string>
#include <vector>

#include "../../types.h"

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

// Diagnostics of the last run (plain text, a few KB: device / limits, buffer sizes, SABRE's merge / output statistics
// and GPU self-check, the finishing's per-stage statistics and empty-output guard; also appended to the JPEG's COM
// segment). *guard_fired: an empty-output guard fired in the last run (the GPU returned zeros: the finishing re-ran on
// the CPU, or SABRE refused to save a black DNG) -- SRBridge then writes Documents/<time>_gcam63_diag.txt.
// Returns AND clears it (a burst that stops before the engine never reports an older run). One burst at a time.
std::string gcam63_last_run_diag(bool *guard_fired);

Image process_burst_gcam63_sabre_paths(const std::vector<std::string> &paths, const Config &cfg, const std::string &dng_path,
                                       const ProgressFn &progress, std::string *why, std::string *finish_error);
Image process_burst_gcam63_sabre_capture(const std::vector<Gcam63CaptureFrame> &frames, const Gcam63CaptureMeta &meta,
                                         const Config &cfg, const std::string &dng_path, const ProgressFn &progress,
                                         std::string *why, std::string *finish_error);

}  // namespace hhsr
