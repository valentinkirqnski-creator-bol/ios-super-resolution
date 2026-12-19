#pragma once
//
// The app's burst entry points. Every burst -- normal photos, night mode, astrophotography, DNG imports; 1x or 2x;
// any CFA -- goes through the one merge engine, RCam 6.1 MFM (core/rcam61/rcam61_pipeline.h).
//
#include "types.h"
#include <vector>
#include <functional>

namespace hhsr {

// Progress callback: (stageName, fraction 0..1).
using ProgressFn = std::function<void(const std::string&, float)>;
// A caller-owned frame loader: frame `index` (capture order). The first call (is_reference = true) also fills `cfg`
// with the burst's metadata; crop_h / crop_w (> 0) cap the returned extent at the first frame's size.
using RawFrameLoaderFn = std::function<Image(int index, Config& cfg,
                                             bool is_reference,
                                             int crop_h, int crop_w)>;

// DNG burst (the files themselves, capture order; the first = the base frame): merged by RCam 6.1 MFM into the
// linear DNG at dng_path. Returns a small sRGB preview; an empty Image on failure, with the reason reported through
// `progress` as "RCam 6.1 MFM failed: <why>".
Image process_burst_paths_to_dng(const std::vector<std::string>& paths, const Config& cfg,
                                 const std::string& dng_path, const ProgressFn& progress);

// Same, with the frames supplied by a caller-owned loader (the app's captured RAW buffers).
Image process_burst_loader_to_dng(int frame_count, const RawFrameLoaderFn& loader,
                                  const Config& cfg, const std::string& dng_path,
                                  const ProgressFn& progress);

} // namespace hhsr
