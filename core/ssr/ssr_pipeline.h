#pragma once
// Handheld MFSR Merge (Config::ssr_merge_enabled, tuning "ssr_merge", Settings > Robustness): the whole burst through
// the SSR engine (ssr_engine.h; MIT, see LICENSE) in place of this app's alignment, robustness and merge. The frames
// come from the app's loader as their sensor values (Image::dn, kept by both loaders while the toggle is on) with the
// reference DNG's CFA, black / white levels, white balance and NoiseProfile, so the engine sees exactly what the
// reference program reads from the same DNGs. Output: the app's linear RGB DNG + preview (sensor orientation, scale x
// the raw size), and with Save Robustness Mask the mean kept share over the comparison frames. Reference = frame 0.
// Device: Metal on Apple (no CPU stand-in there), the CPU twin elsewhere. On failure an empty Image, reason in *why.
#include "../pipeline.h"

#include <string>

namespace hhsr {

Image process_burst_ssr_to_dng(int frame_count, const RawFrameLoaderFn& loader, const Config& cfg,
                               const std::string& dng_path, const ProgressFn& progress, int maxPreviewDim,
                               std::string* why);

// The merge's own per-shot k_detail / k_denoise of the last successful run (before Config::ssr_k_detail / ssr_k_denoise
// overrides; Settings shows them beside the sliders); false before any run.
bool ssr_last_kernel_values(float k[2]);

}  // namespace hhsr
