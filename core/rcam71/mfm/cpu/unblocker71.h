// unblocker71.h - our reimplementation of RCam 8.4.167's MFM "unblocker" (UnblockerRaw16Halide): a per-tile
// detector of variance lost by the reference frame's low-pass (a blocky / over-smoothed tile scores high).
// See SPEC.md in this directory.
#pragma once
#include <cstddef>
#include <cstdint>
#include <vector>

namespace rcam71m {  // app: the 7.1 merge internals (global names of the reference clash with rcam63 / rcam84)

struct Unblocker71Params {
    int tile = 0;                 // tile edge in Bayer quads (RCam's caller passes 8: 16 raw pixels)
    float scale = 0;              // RCam's caller passes scale / offset as immediates (see SPEC.md)
    float offset = 0;
    bool green_on_even = false;   // greens at quad sites (0,0)/(1,1): GRBG / GBRG.  BGGR / RGGB: false
    float shot_noise_factor = 0;  // green noise model in raw DN: var(x) = read_noise_var + shot_noise_factor * (x - black)
    float read_noise_var = 0;
    float black_level_green = 0;  // DN
    // rounding of the 8 halving adds (bit set = round up): 0 lp-vert outer, 1 lp-vert centre, 2 lp-horiz outer,
    // 3 lp-horiz centre, 4 blur-vert outer, 5 blur-vert centre, 6 blur-horiz outer, 7 blur-horiz centre
    int round_bits = 0x66;        // 8.4.167: 0b01100110
};

// raw: mosaic of W x H uint16 samples, row stride `stride` (in samples).  The quad grid is (W/2) x (H/2) (an odd last
// column / row is ignored).  Output: OW = ceil((W/2)/tile) by OH = ceil((H/2)/tile) bytes, row-major, stride OW.
// Bit-identical to RCam for 1 <= tile <= 127 (RCam keeps the tile's green sum in 32 bits) and W, H >= 2.
void unblocker71(const uint16_t* raw, int W, int H, ptrdiff_t stride, const Unblocker71Params& p,
                 std::vector<uint8_t>& out, int& OW, int& OH);

// Same, but into an output grid of caller-chosen size (RCam sizes it itself; tiles beyond the image read the
// mirrored mosaic).
void unblocker71_sized(const uint16_t* raw, int W, int H, ptrdiff_t stride, const Unblocker71Params& p,
                       int OW, int OH, uint8_t* out);

// CFA phase of the mosaic's top-left 2x2 quad, as RCam enumerates it.
enum class Cfa71 { RGGB = 1, BGGR = 2, GRBG = 3, GBRG = 4 };

// Derives the parameters exactly as RCam's MfmBurstMerge does from the frame's DNG data:
//   black[4]     per-CFA-site black levels in quad raster order (site (0,0), (1,0), (0,1), (1,1)), i.e. DNG BlackLevel
//   white        DNG WhiteLevel
//   S[4], O[4]   noise model per CFA site in quad raster order (DNG NoiseProfile pairs mapped to the sites' colours;
//                a single-pair profile: the same pair at all four sites)
// green black = (b_g1 + b_g2) * 0.5; range = float(white) - green black; green S / O = mean of the two green sites'
// S / O; shot_noise_factor = S_g * range; read_noise_var = O_g * (range * range).  tile / scale / offset are the
// caller's constants (passed through).
Unblocker71Params unblocker71_params_from_dng(Cfa71 cfa, const float black[4], int white, const float S[4],
                                              const float O[4], int tile, float scale, float offset);

}  // namespace rcam71m
