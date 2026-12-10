// COPIED from scratchpad/mfm63_repro/src/unblocker.h (the reference program, our own clean-room C++), wrapped in
// namespace mfm63 for the app; see core/rcam63/mfm/README.md for every change.
// unblocker.h - our implementation of RCam 6.3.017's MFM unblocker (variance-loss detector per tile).
#pragma once
#include <cstdint>
#include <vector>

namespace mfm63 {

struct UnblockerParams {
    int tile = 8;               // tile size in Bayer quads (8 quads = 16 raw pixels)
    bool green_on_even = false; // green CFA sites at (0,0)/(1,1) (GRBG/GBRG); BGGR/RGGB: (0,1)/(1,0)
    float scale = 0.2f, offset = 0.45f;
    float noise_scale = 0.f, noise_offset = 0.f;   // green noise model in raw DN: var = offset + scale * signal
    float black = 0.f;          // green black level (DN)
};

// raw: W x H mosaic (row-major).  Output: ceil(W/2/tile) x ceil(H/2/tile) u8.
void unblocker_core(const uint16_t *raw, int W, int H, const UnblockerParams &p, std::vector<uint8_t> &out, int &OW, int &OH);

}  // namespace mfm63
