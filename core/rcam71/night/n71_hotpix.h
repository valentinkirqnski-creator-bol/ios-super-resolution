// n71_hotpix.h - RCam 7.1.015 hot-pixel detection + suppression (bad_pixels.cc), clean-room reproduction.
//
// Where RCam runs it (ELF vaddrs, libgcastartup.so 7.1.015): CPU.  ProcessCaptureBaseFrame 0xc2d5d0, when
// Tuning+0x108 suppress_hot_pixels (blueline / flame = 1) and the absl flag (GOT 0x23c9240, default false) is off:
//   DetectHotPixels 0xccad38(base raw, FrameMetadata black (+0xc0), white (static), AWB gains permuted to the raster
//   CFA, {t_lo 2.5, t_hi 3.0, normalized 0, k = 2 (+1 when shot+0xae0)}) -> shot+0xaa8 list
//     -> DetectRaw16HotPixelsHalide 0xcd364c (normalized 0) / DetectRaw16NormalizedHotPixelsHalide 0xcdb358 (1),
//        1-bit map per CFA plane, then a list in CFA-plane / row / column order;
//   shot+0xae0 (BeginPayloadFrames 0xc2ff14: any BurstSpec exposure > 1000 ms): burst detector 0xccc54c over every
//   valid frame, merged into the list (0xcccf54);  SuppressHotPixels 0xccd1e0 on the base frame (in place);
//   EndPayloadFrames 0xc31e74 then suppresses every other valid frame with the same list.
// Single-frame raw16 detection is identical to 8.4.167 (n84_hotpix); suppression drops 8.4's parity rounding; new in 7.1: the
// "normalized" detector and the burst detector's two-pass (raw16 + normalized) form with its own constants.
#pragma once
#include <array>
#include <cstdint>
#include <vector>

namespace n71 {

struct HotPixel { int x, y; };          // raw pixel coordinates

// Fixed-point parameters of the Halide detectors (what DetectHotPixels derives from its float arguments).
struct HotPixelQ {
    uint16_t t_lo = 640, t_hi = 768;    // q8 of the thresholds
    uint16_t black[4] = {0, 0, 0, 0};   // per raster CFA site: int16(round half away(black)) (fcvtas)
    uint16_t gain[4] = {256, 256, 256, 256};   // per raster CFA site: q8(s * g), s = white / (white - max black)
    uint16_t white = 1023;              // clamp of the gained value (16-bit lane: low 16 bits of white)
    int kth = 2;                        // rank of the neighbour maximum used (max hot pixels in neighbourhood)
    bool normalized = false;            // DetectRaw16NormalizedHotPixelsHalide instead of DetectRaw16HotPixelsHalide
};

// q8 as the wrapper computes it: fcvtzs(max(min(frinti(x * 256), 65535), 0))
uint16_t hp_q8(float x);

HotPixelQ hp_params(const float black[4], const float gain_raster[4], int white, float t_lo, float t_hi, int kth,
                    bool normalized);

// AwbInfo gains (R, Gr, Gb, B) -> raster CFA order as ProcessCaptureBaseFrame permutes them by the static
// metadata's Bayer enum (1 RGGB, 2 BGGR, 3 GRBG, 4 GBRG).
void hp_raster_gains(const float awb_rggb[4], int bayer, float out[4]);

// gained value of one raw sample of CFA site c: min(sat_u16(((raw -sat black) * gain) >> 8), white)
inline uint16_t hp_gain_px(uint16_t raw, int c, const HotPixelQ& q) {
    uint32_t d = raw > q.black[c] ? (uint32_t)(raw - q.black[c]) : 0u;
    uint32_t v = (d * q.gain[c]) >> 8;
    if (v > 65535u) v = 65535u;
    return (uint16_t)(v < q.white ? v : q.white);
}

// normalized detector's value: min((g << 6) / max(median5(g, same-colour L, R, U, D at distance 2; 0 outside), 1), 65535)
uint16_t hp_normalized_px(uint16_t g, uint16_t l, uint16_t r, uint16_t u, uint16_t dn);

// detection test of one pixel: centre vs its 12 diamond neighbours (|dx| + |dy| <= 2, all CFA sites, 0 outside):
// hot iff centre > (uint16)((t_hi + m * t_lo) mod 2^32 >> 8), m = kth largest neighbour
bool hp_detect_px(uint16_t centre, const uint16_t nb[12], const HotPixelQ& q);

// whole frame: list in RCam's order (CFA plane 0..3, then rows, then columns)
std::vector<HotPixel> hp_detect(const uint16_t* raw, int W, int H, int stride, const HotPixelQ& q);

// SuppressHotPixels 0xccd1e0: each listed pixel (in order, in place) <- median of its 4 same-colour neighbours at
// distance 2 (0 outside): (max(min(L, U), min(R, D)) + min(max(L, U), max(R, D))) >> 1  (helper 0xccd768;
// 8.4.167 adds a (x/2 + y/2) & 1 rounding term, 7.1 does not)
void hp_suppress(uint16_t* raw, int W, int H, int stride, const std::vector<HotPixel>& list);

// 0xcccf54(src, dst): dst + src, sorted (y, then x), duplicates removed
std::vector<HotPixel> hp_merge(const std::vector<HotPixel>& dst, const std::vector<HotPixel>& src);

// Burst detector 0xccc54c: raws summed as uint16 (wrapping), black levels summed (float, frame order), raster gains
// averaged (sum / N), white N x white; params (t_lo_b, N x t_hi_b_per_frame), k = kth_b; DetectHotPixels raw16 into
// the result, then normalized into a temporary list merged into it.
std::vector<HotPixel> hp_detect_burst(const std::vector<const uint16_t*>& raws, int W, int H, int stride,
                                      const std::vector<std::array<float, 4>>& blacks,
                                      const std::vector<std::array<float, 4>>& gains_raster, int white,
                                      float t_lo_b, float t_hi_b_per_frame, int kth_b);

}  // namespace n71
