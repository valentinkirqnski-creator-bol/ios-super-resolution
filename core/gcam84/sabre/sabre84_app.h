// sabre84_app.h - the app side of the GCam 8.4.167 SABRE engine, FuzeFrame's processing engine: burst in (DNG files or
// captured raw buffers), outputs beside dng_path:
//   <dng_path>                                     Adobe-layout linear DNG of the merge (rect A; levels gray_scale x DNG
//                                                  black / white, e.g. 2112 / 16380; the selected base frame's colour
//                                                  tags) -- always written
//   <stem>_gcam84emu_frame<k>_rejection_weight.png / _dilated_weight.png, <stem>_gcam84emu_fraction_of_frames_merged.png,
//   <stem>_gcam84emu_merge_count_map.png           (Config::gcam84_sabre_save_mask; post84.py encodings)
//   <stem>.gcam84.jpg                              JPEG output (Config::gcam84_sabre_jpeg): GCam 8.4 finishing port
//                                                  (core/gcam84/finish); 1x: finishing at 12 MP + RAISR 2x -> 48 MP;
//                                                  2x: the 48 MP merge finished as is
// Stress test (Config::gcam84_stress, GCam 8.4's own alignment-corruption hook, cpu/stress84.h): instead of <dng_path>,
//   <stem>_stress_robustON.dng  (robustness ON with the tuning sliders; the main output, its preview is returned; masks
//                                if saved are this run's: <stem>_stress_robustON_gcam84emu_*.png)
//   <stem>_stress_robustOFF.dng (robustness OFF, the same corrupted flows: a fresh hook RNG per run)
//   JPEG mode: <stem>_stress_robustON.gcam84.jpg and <stem>_stress_robustOFF.gcam84.jpg
//   (provenance: "..., stress test p P sigma S, robustness ON|OFF"; the diagnostics name both runs)
// Mode: Config::scale <= 1.5 -> sabre84 --mode 1x, else the full frame on the 2x output grid. GCam's frame selection
// (base frame, order, drops) runs inside the engine. Returns the preview, or an empty Image with the reason in *why
// (there is no other engine and no fallback: the caller saves nothing). If the engine ran but the JPEG finishing failed,
// the preview is still returned, the SABRE DNG exists, no .gcam84.jpg was written and *finish_error says why.
#pragma once
#include <cstdint>
#include <string>
#include <vector>

#include "../../types.h"

namespace hhsr {

// One captured raw frame (AVCapturePhoto Bayer buffer) with the metadata the reference reads from a DNG.
struct Gcam84CaptureFrame {
    const uint8_t *data = nullptr;   // 16-bit samples
    int w = 0, h = 0, bytes_per_row = 0;
    double exposure_s = 0;           // ExposureTime
    int iso = 0;                     // ISOSpeedRatings
};
struct Gcam84CaptureMeta {           // of the burst (the capture's own values; the same for every frame)
    double neutral[3] = {1, 1, 1};   // AsShotNeutral
    double noise_s = 0, noise_o = 0; // NoiseProfile, first pair
    float black[4] = {0, 0, 0, 0};   // BlackLevel per CFA site (row-major 2x2)
    int white = 0;                   // WhiteLevel
    int cfa[2][2] = {{2, 1}, {1, 0}};// 0 R, 1 G, 2 B
};

// Diagnostics of the last run (plain text, a few KB: device / limits, buffer sizes, robustness values, SABRE's merge /
// output statistics and GPU self-check, the finishing's note; also appended to the JPEG's COM segment).
// *guard_fired: SABRE's empty-output guard fired in the last run (the GPU returned zeros; nothing was saved).
// Returns AND clears it. One burst at a time.
std::string gcam84_last_run_diag(bool *guard_fired);

Image process_burst_gcam84_sabre_paths(const std::vector<std::string> &paths, const Config &cfg, const std::string &dng_path,
                                       const ProgressFn &progress, std::string *why, std::string *finish_error);
Image process_burst_gcam84_sabre_capture(const std::vector<Gcam84CaptureFrame> &frames, const Gcam84CaptureMeta &meta,
                                         const Config &cfg, const std::string &dng_path, const ProgressFn &progress,
                                         std::string *why, std::string *finish_error);

}  // namespace hhsr
