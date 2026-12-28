// Our re-implementation of RCam 7.1.015's 4-channel (Bayer) finishing input: merge method 0 hands FinishRaw a
// half-resolution 4-plane Bayer image, and ProcessRaw runs BayerRawToYuv1x instead of RgbRawToYuv.  See
// st71_bayer2yuv.cpp for the formulas and the reference's argument list.
#pragma once
#include <cstdint>

namespace f71 {

// BayerRawToYuv1x (0x118e990).  raw: u16 [4][LH][LW], planes = CFA sites (y&1)*2 + (x&1), Halide mins
// (min_x, min_y) in plane pixels; reads are clamped to the extent.  cfa: 2 BGGR, 3 GRBG, 4 GBRG, else RGGB.
// black, gains, shot (shot_noise_factor) and read (read_noise_var) are in RGGB colour order.  s0 is the
// green filter's centre weight.  out: i16 [3][OH][OW] (Y, U, V), full resolution, R site at (0, 0).
// the reference requires OW % 128 == 0 and OH % 16 == 0 (returns -8).
int bayer_raw_to_yuv_1x(const uint16_t* raw, int LW, int LH, int min_x, int min_y, int cfa, const float black[4],
                        const float gains[4], const float shot[4], const float read[4], float s0, int16_t* out,
                        int OW, int OH);

}  // namespace f71
