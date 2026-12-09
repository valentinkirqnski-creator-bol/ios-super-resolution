#pragma once
// RawLens MFSR engine (Config::rawlens_mfsr_enabled, Settings "RawLens MFSR merge").
//
// Runs RawLens's own MFSR (core/rawlens, Apache-2.0, see core/rawlens/README.md): Wronski et al. 2019 / IPOL
// handheld multi-frame super-resolution with RawLens's additions (continuous B-spline motion, regularised flow,
// soft rejection, S.3, minimum kernel width 0.64 px, colour-difference reconstruction, ghost grow, lateral CA,
// noise evening), the RawLens app tuning ("--tune app"). The GPU work is RawLens's unchanged Vulkan compute
// code; on the iPhone Vulkan is MoltenVK on top of Metal.
// The burst comes from the app's loader (same frames as every other path), is turned back into raw sensor
// samples, merged, and written as the app's linear RGB DNG with its usual preview. On failure an empty Image
// is returned with the reason in *why.
#include "pipeline.h"
#include <string>

namespace hhsr {

Image process_burst_rawlens_mfsr_to_dng(int frame_count, const RawFrameLoaderFn& loader, const Config& cfg,
                                        const std::string& dng_path, const ProgressFn& progress, int maxPreviewDim,
                                        std::string* why);

}  // namespace hhsr
