#pragma once
// RCam 9.8 MFSR (Config::mfsr98_enabled, tuning "mfsr98", Settings > Robustness): the whole burst through the RCam 9.8
// MFM engine (core/rcam98/mfm/mfm98_engine.h) in place of this app's alignment, robustness and merge. Own code end to
// end: shot-level frame selection (base frame, order, drops), MergeOptions, shot setup, the 9.8 aligner, noise LUTs,
// unblocker, guide + kernel covariance, base reference filter, rejection, dilate, accumulate, merge, normalise,
// resolve; every tuning number is embedded (core/rcam98/mfm/cpu/tuning98.h), no library is needed. Always 2x: the full
// frame merged onto the 2x output grid (the engine's Full2x mode), the first 8 frames of the burst. On the PC the
// result is bit-identical to the emulated reference (burst12 2x crop, burst2 full 1x and full 2x: every pixel, every
// frame's flow / masks, the merge-count map), also with the Metal kernel source run as C++.
//
// Outputs beside dng_path:
//   <dng_path>              Adobe-layout linear DNG (LinearRaw, 3 x 16 bit, uncompressed). DNG input: the selected base
//                           DNG's own camera / colour tags; captured frames: Make / Model / Orientation / ColorMatrix1 /
//                           AsShotNeutral from the capture.
//   <stem>_robustness.pgm   with Config::robustness_save_mask: the accumulated robustness mask over all frames as the
//                           fraction of frames merged (white = every frame merged), nearest-upscaled to the input size.
//   <stem>_reference.dng    with Config::mfsr98_save_reference: the base frame the engine selected, alone through the
//                           same engine and settings (fed in twice with frame selection off). A stale file from an earlier
//                           run is removed first; if this pass fails the output stays and the reason is reported.
// Device: Metal on Apple, the CPU elsewhere. Metal runs the FAST kernels by default (native math and filtering: values
// differ from the exact path only in the last bits, burst2 2x p99 1 DN); Config::mfsr98_exact runs the exact GPU
// model (bit-identical to the reference), which needs Resources/rcam84/mfm84_alu.bin (Config::rcam_rob84_alu_path,
// the measured GPU-model tables shared with 8.4). On failure: an empty Image, the reason in *why.
// Robustness: Config::mfsr98_robustness and rcam_rejection_enabled (both on = the 9.8 rejection + dilate; either off =
// every frame at full weight). Config::mfsr98_rob63: RCam 6.3's robustness (core/rob63s) in place of 9.8's, on the
// 9.8 frames and flow texture; everything else stays 9.8 (mfm98::EngineOptions::outer_rob).
#include "../pipeline.h"

#include <string>
#include <vector>

namespace hhsr {

// the 15 robustness values of Config::mfsr98_rob, in order: tuning key "mfsr98_rob_" + mfsr98_rob_name(i)
constexpr int kMfsr98RobCount = 15;
const char* mfsr98_rob_name(int i);

// DNG burst (the files themselves)
Image process_burst_mfsr98_paths(const std::vector<std::string>& paths, const Config& cfg, const std::string& dng_path,
                                 const ProgressFn& progress, std::string* why);
// captured frames (the app's loader: each frame's sensor values Image::dn, exposure time and ISO)
Image process_burst_mfsr98_loader(int frame_count, const RawFrameLoaderFn& loader, const Config& cfg,
                                  const std::string& dng_path, const ProgressFn& progress, std::string* why);

// the reference's own per-shot k_detail / k_denoise of the last successful run (Settings shows them beside the
// overrides); false before any run
bool mfsr98_last_kernel_values(float k[2]);

}  // namespace hhsr
