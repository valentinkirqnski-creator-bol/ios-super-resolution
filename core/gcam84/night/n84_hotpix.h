// COPIED unchanged from C:/Users/valen/gcam84_repro/night/ns/src (2026-12-09; nightsight84.exe, bit-exact vs Google) for
// the app's Night Sight mode (core/nightsight84_app.h).
// n84_hotpix.h - GCam 8.4.167 hot-pixel detection + suppression (bad_pixels.cc), clean-room reproduction.
//
// Where GCam runs it: CPU. DetectHotPixels 0x1fc47ac -> Halide AOT pipeline DetectRaw16HotPixelsHalide 0x1fcc9ec
// (parallel body 0x1fcdc10, integer NEON) on the whole Bayer raw (W x H u16) -> a 1-bit map per CFA plane
// (W/2 x H/2 x 4), bitmask -> list 0x1fc4dd8, rect filter 0x1fc50fc, quad -> pixel coordinates; SuppressHotPixels
// 0x1fc5d28 = plain CPU loop over the list (in place).  Called by ProcessCaptureBaseFrame 0x1eca508 (base frame, every
// shot when Tuning+0x194 suppress_hot_pixels is set: blueline = 1) and by the burst detector 0x1fc573c (exposures >
// 350 ms, see n84_hotpix_burst); suppression of the other frames in EndPayloadFrames 0x1ecf80c.
//
// Structure (for the app port): hp_normalize_px / hp_detect_px are pure per-pixel functions with explicit inputs
// (integer arithmetic exactly as the Halide code; a native port can keep them as is), hp_detect / hp_suppress are the
// separable drivers (rows independent for detection; suppression is order-dependent and stays serial).
#pragma once
#include <cstdint>
#include <array>
#include <vector>

namespace n84 {

struct HotPixel { int x, y; };          // raw pixel coordinates

// Fixed-point parameters of DetectRaw16HotPixelsHalide (what the wrapper derives from its float arguments).
struct HotPixelQ {
    uint16_t t_lo = 640, t_hi = 768;    // round(2.5 * 256), round(3.0 * 256) (frinti, clamped to [0, 65535])
    uint16_t black[4] = {0, 0, 0, 0};   // per raster CFA site: int16(round half away(black)) (fcvtas)
    uint16_t gain[4] = {256, 256, 256, 256};   // per raster CFA site, round(g * 256)
    uint16_t white = 1023;              // clamp of the normalised value
    int kth = 2;                        // max_hot_pixels_in_neighborhood (2 or 3): rank of the neighbour maximum used
};

// q8 of a float as the wrapper computes it: fcvtzs(max(min(frinti(x * 256), 65535), 0)).
uint16_t hp_q8(float x);

// DetectHotPixels' parameter derivation (0x1fc47ac): black / gains in raster CFA order (FrameMetadata black levels,
// AwbInfo gains permuted to the CFA layout), white level, (t_lo, t_hi) = (2.5, 3.0), max_in_neighborhood = 2 or 3.
HotPixelQ hp_params(const float black[4], const float awb_gain_raster[4], int white, float t_lo, float t_hi, int kth);

// normalised value of one raw sample of CFA site c: min(sat_u16(((raw -sat black) * gain) >> 8), white)
inline uint16_t hp_normalize_px(uint16_t raw, int c, const HotPixelQ& q) {
    uint32_t d = raw > q.black[c] ? (uint32_t)(raw - q.black[c]) : 0u;
    uint32_t v = (d * q.gain[c]) >> 8;
    if (v > 65535u) v = 65535u;
    return (uint16_t)(v < q.white ? v : q.white);
}

// detection test of one pixel: centre value vs its 12 diamond neighbours (|dx| + |dy| <= 2, all CFA sites, 0 outside)
bool hp_detect_px(uint16_t centre, const uint16_t nb[12], const HotPixelQ& q);

// whole frame: list in GCam's order (CFA plane 0..3, then rows, then columns)
std::vector<HotPixel> hp_detect(const uint16_t* raw, int W, int H, int stride, const HotPixelQ& q);

// SuppressHotPixels: each listed pixel (in order, in place) <- median of its 4 same-colour neighbours at distance 2
// (0 outside the frame): (max(min(L, U), min(R, D)) + min(max(L, U), max(R, D)) + ((x/2 + y/2) & 1)) >> 1
void hp_suppress(uint16_t* raw, int W, int H, int stride, const std::vector<HotPixel>& list);

// Burst detector (0x1fc573c; ProcessCaptureBaseFrame when shot+0x128 = 1 or 2, i.e. a frame longer than 350 ms):
// the frames' raws summed as uint16 (wrapping), black levels summed (float, frame order), gains averaged, white
// N x white (the Halide clamp keeps its low 16 bits), thresholds (t_lo_b, N x t_hi_b_per_frame) = (1.3, 1.5 N),
// k = 3 when shot_mode == 2 else 2.  Pure per-pixel parts are hp_normalize_px / hp_detect_px as for one frame.
std::vector<HotPixel> hp_detect_burst(const std::vector<const uint16_t*>& raws, int W, int H, int stride,
                                      const std::vector<std::array<float, 4>>& blacks, const float gains[4], int white,
                                      int shot_mode, float t_lo_b, float t_hi_b_per_frame);
// 0x1fc65d4: base list + burst list -> sorted (y, then x: row-major), duplicates removed (the order the suppression then uses)
std::vector<HotPixel> hp_merge(const std::vector<HotPixel>& base, const std::vector<HotPixel>& burst);

}  // namespace n84
