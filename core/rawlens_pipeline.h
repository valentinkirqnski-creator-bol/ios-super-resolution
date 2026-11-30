#pragma once
// RawLens whole-pipeline engines (Config::rawlens_mfsr_enabled / rawlens_lkr_enabled).
//
// Both run RawLens's own C++ + Vulkan compute code (core/rawlens, Apache-2.0, see
// core/rawlens/README.md) unchanged; on the iPhone Vulkan is MoltenVK on top of Metal.
//   MFSR  -- RawLens "SABRE 2.0" MFSR: Wronski et al. 2019 / IPOL handheld multi-frame
//            super-resolution with RawLens's additions (flow regularisation, S.3, colour
//            differences, ghost grow, lateral CA, noise evening...). core/rawlens/mfsr.
//   LK-R  -- RawLens LK-R Lite: LK-Reloaded (Lecouat et al. 2021) forward-model merge,
//            piecewise-affine + 16 px local motion, robust weights. core/rawlens/lkrl.
// The burst comes from the app's loader (same frames as every other path), is turned back
// into raw sensor samples, merged, and the result is written as the app's linear RGB DNG
// with its usual preview. On failure an empty Image is returned with the reason in *why and
// the caller runs the standard pipeline.
#include "pipeline.h"
#include <string>

namespace hhsr {

enum class RawLensEngine { MFSR, LKR };

Image process_burst_rawlens_to_dng(RawLensEngine engine, int frame_count, const RawFrameLoaderFn& loader,
                                   const Config& cfg, const std::string& dng_path, const ProgressFn& progress,
                                   int maxPreviewDim, std::string* why);

}  // namespace hhsr
