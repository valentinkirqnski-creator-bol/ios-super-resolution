#pragma once
// Wronski et al. + Unblocker engine (Config::wronskietal_enabled): the WHOLE burst through our port of
// Downloads/wronskietalplusunblocker (core/wronski: the "Handheld Multi-Frame Super-Resolution" package with
// Halide alignment + Slang shaders, plus its unblocker, accumulated rejection and reference fallback), on the
// GPU (Metal) on the iPhone, CPU elsewhere. Frames come from the app's loader; the output is the app's linear
// RGB DNG + preview; Save Robustness Mask writes the accumulated rejection (mean keep over the comparison
// frames). On failure an empty Image is returned with the reason in *why and the caller runs the standard
// pipeline.
#include "pipeline.h"
#include <string>

namespace hhsr {

Image process_burst_wronskietal_to_dng(int frame_count, const RawFrameLoaderFn& loader, const Config& cfg,
                                       const std::string& dng_path, const ProgressFn& progress, int maxPreviewDim,
                                       std::string* why);

}  // namespace hhsr
