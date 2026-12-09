// COPIED from C:/Users/valen/gcam84_repro/sabre/unblocker/unblocker84.h (the reference program sabre84, our own clean-room C++,
// snapshot 2026-12-03 20:20) for the app; see core/gcam84/sabre/README.md "Changes to the copied files".
// unblocker84.h - our reimplementation of GCam 8.4.167's SABRE "unblocker" (UnblockerRaw16Halide): a per-tile
// detector of variance lost by the reference frame's low-pass (a blocky / over-smoothed tile scores high).
// See SPEC.md in this directory.
#pragma once
#include <cstddef>
#include <cstdint>
#include <vector>

namespace sabre84 {

struct Unblocker84Params {
    int tile = 0;                 // tile edge in Bayer quads (GCam's caller passes 8: 16 raw pixels)
    float scale = 0;              // GCam's caller passes scale / offset as immediates (see SPEC.md)
    float offset = 0;
    bool green_on_even = false;   // greens at quad sites (0,0)/(1,1): GRBG / GBRG.  BGGR / RGGB: false
    float shot_noise_factor = 0;  // green noise model in raw DN: var(x) = read_noise_var + shot_noise_factor * (x - black)
    float read_noise_var = 0;
    float black_level_green = 0;  // DN
};

// raw: mosaic of W x H uint16 samples, row stride `stride` (in samples).  The quad grid is (W/2) x (H/2) (an odd last
// column / row is ignored).  Output: OW = ceil((W/2)/tile) by OH = ceil((H/2)/tile) bytes, row-major, stride OW.
// Bit-identical to GCam for 1 <= tile <= 127 (GCam keeps the tile's green sum in 32 bits) and W, H >= 2.
void unblocker84(const uint16_t* raw, int W, int H, ptrdiff_t stride, const Unblocker84Params& p,
                 std::vector<uint8_t>& out, int& OW, int& OH);

// Same, but into an output grid of caller-chosen size (GCam sizes it itself; tiles beyond the image read the
// mirrored mosaic).
void unblocker84_sized(const uint16_t* raw, int W, int H, ptrdiff_t stride, const Unblocker84Params& p,
                       int OW, int OH, uint8_t* out);

// CFA phase of the mosaic's top-left 2x2 quad, as GCam enumerates it.
enum class Cfa84 { RGGB = 1, BGGR = 2, GRBG = 3, GBRG = 4 };

// Derives the parameters exactly as GCam's SabreBurstMerge does from the frame's DNG data:
//   black[4]     per-CFA-site black levels in quad raster order (site (0,0), (1,0), (0,1), (1,1)), i.e. DNG BlackLevel
//   white        DNG WhiteLevel
//   S[4], O[4]   noise model per CFA site in quad raster order (DNG NoiseProfile pairs mapped to the sites' colours;
//                a single-pair profile: the same pair at all four sites)
// green black = (b_g1 + b_g2) * 0.5; range = float(white) - green black; green S / O = mean of the two green sites'
// S / O; shot_noise_factor = S_g * range; read_noise_var = O_g * (range * range).  tile / scale / offset are the
// caller's constants (passed through).
Unblocker84Params unblocker84_params_from_dng(Cfa84 cfa, const float black[4], int white, const float S[4],
                                              const float O[4], int tile, float scale, float offset);

}  // namespace sabre84
