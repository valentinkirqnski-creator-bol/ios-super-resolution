// RCam 7.1.015 sky processing: GuidedFilterGenerated Halide pipeline (7.1.015 the 7.1 library 0x196d28c, called by
// guided_filter_wrapper.cc 0x196bf34; copied from the 8.4.167 replica n84_sky_gf, where it is 0x267a778, the reference's "manifold guided filter", called by guided_filter_wrapper.cc for
// RefineSkyMask).  See the comment block at the top of n84_sky_gf.cpp for the algorithm.
#pragma once
#include <cstdint>
#include <functional>
#include <string>
#include <vector>

namespace f71 {
namespace sky {

// Filters `input` (W x H float, one channel, one frame) guided by the u8 RGB image `reference_rgb_planar`
// (3 planes of W*H, R then G then B) with per-pixel `confidence` (W x H float, must be >= 0).
//   spatial_scale   (pipeline s0): grid spacing in pixels; >= 1, and with smooth_upsample a multiple of 16 (>= 16)
//   temporal_scale  (s1): grid spacing in frames (>= 1); the shipped call uses 1 frame, which is all we support
//   luma_smoothness (s2), chroma_smoothness (s3): their squares regularise the Y / Cb / Cr variances
//   smooth_upsample (w3): true = 3-stage linear upsampling (x4, x4, x spatial_scale/16), false = one bilinear stage
// The pipeline reads no other arguments (s4..s7 are not used).  Returns false + err on a Halide-level error
// (the same conditions GuidedFilterGenerated reports: scale < 1, smooth scale not a multiple of 16, conf < 0).
bool guided_filter(const float* input, const float* confidence, const uint8_t* reference_rgb_planar, int W, int H,
                   float spatial_scale, float temporal_scale, float luma_smoothness, float chroma_smoothness,
                   bool smooth_upsample, float* output, std::string& err);

// Debug: if set, guided_filter reports named intermediates (planar float, shape = outer..inner).
using GfDebugFn = std::function<void(const char* name, const std::vector<float>& data, const std::vector<int>& shape)>;
void set_guided_filter_debug(GfDebugFn fn);

}  // namespace sky
}  // namespace f71
