// rob84s.h - GCam 8.4.167 SABRE robustness, implemented from scratch from the static decompilation
// (SABRE84_SHADERS_WITH_CONSTANTS.md + ROBUSTNESS_FROM_SCRATCH_ALL.md). Our own C++ of the documented math; no Google
// code. Runs when "GCam SABRE Robustness" (Config::robustness_gcam_enabled) is on and replaces this app's robustness
// with GCam's per-frame weight; this app's alignment and merge are unchanged.
//
// Per burst (init):    noise models / noise LUT rows, base-frame guide, base reference filter, unblocker map.
// Per frame (weight):  guide of the frame, flow texture (xy in guide UV, z = 3x3 flow extent), rejection (1 - w, R8),
//                      dilate (5x5 box at quarter resolution, R8), and the merge weight plane at RAW resolution (the
//                      dilated weight sampled bilinearly at each raw pixel centre), which this app's merge reads 1:1.
// Defines: ANDROID; SQRT_COLOR_SPACE on; REJECTION_ONLY when the merge is 1x (scale <= 1), off for the 2x grid.
#pragma once
#include <cstdint>
#include <memory>
#include <vector>

#include "../types.h"

namespace rob84s {

struct Shot;

// Per burst. ref_raw: this app's reference frame (normalised (v - black) / (white - black) * wb[c] / wb[G]).
std::shared_ptr<Shot> init_shot(const hhsr::Image &ref_raw, const hhsr::Config &cfg);

// Per comparison frame: the merge weight plane (raw resolution, 1 channel, 0..1).
hhsr::Image frame_weight(const hhsr::Image &comp_raw, const Shot &shot, const hhsr::FlowField &flow, int tile_size,
                         const hhsr::Config &cfg);

}  // namespace rob84s
