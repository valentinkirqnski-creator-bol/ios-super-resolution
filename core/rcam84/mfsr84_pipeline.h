#pragma once
// RCam 8.4 MFSR (Config::mfsr84_enabled, tuning "mfsr84", Settings > Robustness): the whole burst through the RCam
// 8.4.167 MFM engine (core/rcam84/mfm/mfm84_engine.h) in place of this app's alignment, robustness and merge. The
// engine is the 8.4 reference program's code: shot-level frame selection (base frame, order, drops), a real shot's
// MergeOptions, shot setup, alignment, noise LUTs, unblocker, guide + kernel covariance, base reference filter,
// rejection, dilate, accumulate, merge, normalise, resolve. Always 2x: the full frame merged onto the 2x output grid
// (the engine's Full2x mode), the first 8 frames of the burst. On the PC its DNG is bit-identical to the reference
// program's (`mfsr84 --mode full2x`, burst12 and burst9: every pixel, every frame's masks, the merge-count map).
//
// Outputs beside dng_path:
//   <dng_path>              Adobe-layout linear DNG (LinearRaw, 3 x 16 bit, levels gray_scale x black / white, e.g.
//                           2112 / 16380 for 12-bit input; uncompressed). DNG input: the base DNG's own camera / colour
//                           tags (the selected base frame); captured frames: Make / Model / Orientation / ColorMatrix1 /
//                           AsShotNeutral from the capture.
//   <stem>_robustness.pgm   with Config::robustness_save_mask: the engine's accumulated robustness mask over all frames
//                           as the fraction of frames merged (white = every frame merged), nearest-upscaled to the input
//                           size; the values are the reference program's fraction_of_frames_merged.png.
//   <stem>_reference.dng    with Config::mfsr84_save_reference: the base frame the engine selected, alone through the
//                           same engine and settings (same kernels, robustness values, resolve, 2x size, DNG layout).
//                           A second run after the output, with the base frame re-read and fed in twice (frame
//                           selection off): the copy aligns at zero motion and adds only the base frame's own samples.
//                           A stale file from an earlier run is removed first; if this pass fails, the output stays
//                           and the reason is reported as "Reference frame DNG failed: ...".
// Needs the user-imported library (Config::mfsr84_lib_path, md5-checked) for RCam's tuning data and
// Resources/rcam84/mfm84_alu.bin (Config::rcam_rob84_alu_path). Device: Metal on Apple (the exact GPU model, no
// CPU stand-in), the CPU elsewhere. On failure: an empty Image, the reason in *why (nothing is saved).
#include "../pipeline.h"

#include <string>
#include <vector>

namespace hhsr {

// the 15 robustness values of Config::mfsr84_rob, in order: tuning key "mfsr84_rob_" + mfsr84_rob_name(i)
constexpr int kMfsr84RobCount = 15;
const char* mfsr84_rob_name(int i);

// DNG burst (the files themselves, read as the reference program reads them)
Image process_burst_mfsr84_paths(const std::vector<std::string>& paths, const Config& cfg, const std::string& dng_path,
                                 const ProgressFn& progress, std::string* why);
// captured frames (the app's loader: each frame's sensor values Image::dn, exposure time and ISO; the reference's
// metadata in the Config the loader fills)
Image process_burst_mfsr84_loader(int frame_count, const RawFrameLoaderFn& loader, const Config& cfg,
                                  const std::string& dng_path, const ProgressFn& progress, std::string* why);

// RCam's own per-shot k_detail / k_denoise of the last successful run (Settings shows them beside the overrides);
// false before any run
bool mfsr84_last_kernel_values(float k[2]);

}  // namespace hhsr
