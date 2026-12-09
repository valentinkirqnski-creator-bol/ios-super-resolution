// noise_unb.h - CPU stages that feed the GPU passes: noise-estimates LUT, unblocker.
// VENDORED from the GCam 6.3 SABRE engine (git f2b29a7, core/gcam63/sabre/cpu/noise_unb.h) for the GCam robustness
// (core/rob63s). Changes, same results: the per-frame aligner (Aligner, gcam63_align, stress test) is left out --
// this app aligns with its own flow; GCam's unblocker scale / offset come from sabre63_consts.h instead of the library.
#pragma once
#include <cstdint>
#include <vector>

#include "rawio.h"

namespace sabre63 {

// 10 x 1 RGBA32F noise-estimates LUT (x = var R, y = var of the averaged green, z = var B, w = 0)
std::vector<float> noise_lut(const RawFrame &base, const ShotParams &shot);
// u8 unblocker texture (16 raw px tiles) of the base frame fr[0]
// scale / offset overrides (< 0: GCam's constants, sabre63_consts.h)
std::vector<uint8_t> unblocker(const std::vector<RawFrame> &fr, const ShotParams &shot, int &OW, int &OH,
                               float scale_override = -1.0f, float offset_override = -1.0f);

}  // namespace sabre63
