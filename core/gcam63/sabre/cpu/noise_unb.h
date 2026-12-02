// noise_unb.h - CPU stages that feed the GPU passes: noise-estimates LUT, unblocker, alignment.
// From scratchpad/sabre63_repro/src/noise_unb.{h,cpp} with two APP CHANGES (same results):
//   * the LUT's 4096 normal draws come from the generated table noise_z.h (no libm log on the phone);
//   * the alignment is per frame (Aligner), so frames can be aligned as they are processed.
#pragma once
#include <cstdint>
#include <vector>

#include "../../../gcam63_align.h"
#include "rawio.h"

namespace sabre63 {

// 10 x 1 RGBA32F noise-estimates LUT (x = var R, y = var of the averaged green, z = var B, w = 0)
std::vector<float> noise_lut(const RawFrame &base, const ShotParams &shot);
// u8 unblocker texture (16 raw px tiles)
std::vector<uint8_t> unblocker(const std::vector<RawFrame> &fr, const ShotParams &shot, int &OW, int &OH);

struct AlignLayout { int out_w = 254, out_h = 192, x0 = 24, y0 = 32, tile = 16; };

// the GCam 6.3 aligner (core/gcam63_align.cpp) with the reference's run_alignment settings
class Aligner {
public:
    void init(const RawFrame &base, const ShotParams &shot, const AlignLayout &L);
    // flow texture of frame k (RGBA16F bits, out_w x out_h x 4)
    std::vector<uint16_t> align(const RawFrame &fk, int k) const;
    void release() { bp_ = gcam63::BasePyramid(); }
private:
    gcam63::RawFrame wrap(const RawFrame &f, int k) const;
    gcam63::AlignParams prm_;
    gcam63::BasePyramid bp_;
    AlignLayout L_;
    ShotParams shot_{};
};

}  // namespace sabre63
