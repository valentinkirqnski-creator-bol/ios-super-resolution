// Metal path of the Wronski et al. port (core/wronski/WronskiKernels.metal, orchestration wr_gpu_burst.h).
#pragma once

#include <string>
#include <vector>

#include "wr_pipeline.h"

namespace wr {

// The whole burst on the Apple GPU, same contract as process_burst (output rows in order, burst CFA
// orientation, clipped; accumulated_out as documented there): alignment, robustness and merge in one
// command buffer per frame (no CPU wait between frames), frame k + 1 decoded on a background thread
// while the GPU runs frame k, the reference kept resident on the GPU (in.load is called once per frame:
// k = 0 on this thread, then 1 .. N-1 in order on one background thread), the output resolved on the GPU.
// Returns false with *setup_failed = true when Metal (device, Apple4+ GPU, 32-bit float filtering,
// read-write textures, the kernels) or the big allocations are unavailable -- before any frame is loaded,
// so the caller can run process_burst + CpuBackend instead. Later failures return false with err.
bool process_burst_metal(const BurstInput& in, const Config& cfg,
                         const std::function<bool(int y0, int h, const float* rgb)>& write_rows, int out_w, int out_h,
                         std::string& err, const Progress* progress = nullptr,
                         std::vector<float>* accumulated_out = nullptr, bool* setup_failed = nullptr);

}  // namespace wr
