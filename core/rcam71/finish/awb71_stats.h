// RCam 7.1.015 Low Light AWB (FFCC): the raw-statistics Halide pipeline rcam::awb::AwbStatsRawHalide,
// clean-room C++ reproduction (bit-exact vs the reference's code in the emulator). Library: the 7.1 library 7.1.015.
// Ported from the 8.4.167 replica; the 7.1 entry points are given here, sub-stage addresses written as 0x1f.....
// in the comments below are those of the 8.4 build (same Halide schedule; 7.1 differences are noted in the code:
// no 32-sample minimum row span in the bounds checks).
//
// the reference's code (ELF vaddrs, 7.1):
//   AwbStatsRawHalide 0xc7cdbc, called by AwbStats::Run 0xc61c90 (AwbHdrPlusHelper Run chain 0xc5e6a4):
//   int f(void* user_context, halide_buffer_t* raw /*u16 [h][w]*/, halide_buffer_t* gain_map /*f32 x gw, y gh, c 4;
//         stride.0 must be 4: memory [gh][gw][4]*/, halide_buffer_t* black /*f32 [4]*/, int white, int bayer,
//         int bright, int dark, /*stack*/ int block_w, int block_h, int x0, int y0, int ow, int oh,
//         halide_buffer_t* out /*f32 [3][oh][ow]*/, float scale /*s0*/)
//   (s1 = white as float and s2 = black[2] are set by the caller but not read by the pipeline.)
//   par_for tasks: 0x1f17ef4 (gain map: x-interpolation per gain-map row), 0x1f1829c (per output row: u8 quad
//   validity mask, u16 counts, u32 per-plane sums), 0x1f19238 (y-interpolation, normalisation, clamp, median).
//
// What it computes (raw plane p = 2 * (y & 1) + (x & 1); "quad" = 2x2 Bayer cell, quad grid [h/2][w/2]):
//   block (by, bx), by < oh, bx < ow: quads qy in [y0 + bh*by, +bh), qx in [x0 + bw*bx, +bw)
//   a quad is valid when all four of its samples v satisfy (u16)dark < v < (u16)bright (unsigned, strict)
//   S_p = u32 sum of plane p over the valid quads, n = u16 count of valid quads; mean_p = f(S_p) / f(max(n, 1))
//   gain map (channel k = 0 R, 1 G of the R row, 2 G of the B row, 3 B; RCam SpatialGainMap order):
//     G_k[j][i] = (1 / f((u16)white)) * (scale * gm[j][i][k])
//     bilinear at fx = bx / (f(ow - 1) / f(gw - 1)), fy = by / (f(oh - 1) / f(gh - 1)) with clamped indices,
//     x first: r = fma(tx, G[i1], fma(G[i0], fl - fx, G[i0])), then fma((fl_y - fy) + 1, r(j0), ty * r(j1))
//   v_k = min(g_k * max(mean_{plane(k)} - black[plane(k)], 0), 1)     (black indexed by raw plane position)
//   R = med5(v_R), G = med5(v_G1 + v_G2) * 0.5, B = med5(v_B); med5 = plus-shaped 5-tap median (centre, left, right,
//   down, up; edge-clamped) as Halide's min/max network.
// Every float constant (1.0, 0.5) is read from the library at run time (stats_load).
#pragma once
#include <cstdint>
#include <string>
#include "f71_lib.h"

namespace f71 {
namespace awb {

struct StatsConsts {
    float one;            // 1 / white numerator and the clamp (FMOV #1.0)
    float clamp_hi;       // 1.0 upper clamp of the normalised block values (vector FMOV)
    float half;           // 0.5: G = (G1 + G2) * 0.5 (MOVI)
};

bool stats_load(const Lib& lib, StatsConsts& k, std::string& err);

// The pipeline's scalar arguments.
struct StatsArgs {
    int white;            // w4: normaliser (1 / white); AwbStats config white level (must equal the frame's)
    int bayer;            // w5: RCam CFA enum: 1 RGGB, 2 BGGR, 3 GRBG, any other value GBRG
    int bright;           // w6: quad valid only if every sample < (uint16_t)bright
    int dark;             // w7: ... and > (uint16_t)dark
    int block_w, block_h; // block size in quads
    int x0, y0;           // first block origin in quads
    int ow, oh;           // output grid (also the gain-map interpolation grid)
    float scale;          // s0: caller passes white / (white - max(black))
};

// raw: u16 Bayer [h][stride]; gain_map: f32 [gh][gw][4] (channel fastest); black[4] indexed by raw plane
// 2 * (y & 1) + (x & 1); out: f32 [3][oh][ow] (R, G, B).
// Returns false where the reference's pipeline returns an error (Halide access_out_of_bounds, verified on ~700 failing
// fuzz cases): ow < 8 (output vectorised by 8), raw columns needed [min(2 x0, xe - 32), xe) with
// xe = 2 (x0 + block_w ow) (rows of quads vectorised by 16), raw rows [2 y0, 2 (y0 + block_h oh)) outside [0, w) x
// [0, h); out is then untouched.
bool stats_raw(const StatsConsts& k, const uint16_t* raw, int w, int h, int stride, const float* gain_map, int gw,
               int gh, const float black[4], const StatsArgs& a, float* out);

// AwbStats::Run 0xc61c90 (block computation at 0xc6215c): derivation of the pipeline arguments from the AwbStats configuration and the frame.
struct StatsConfig {      // AwbStats object (filled from the model JSON "stats" section)
    int white_level;      // +0x04 (blueline: 1023)
    int bright;           // +0x0c bright_pixel_threshold (1023)
    int dark;             // +0x10 dark_pixel_threshold (0)
    int grid_w, grid_h;   // +0x14 / +0x18 (64, 48): output size
};
// raw_w / raw_h: Bayer raw size (samples; RawView +0x10 / +0x14); frame_white: StaticMetadata white_level (+0x130,
// read through the helper's copy at helper+0x710); bayer: StaticMetadata bayer_pattern (+0x134); black: FrameMetadata
// black levels (+0xC0, raw plane order).
// Returns false where AwbStats::Run fails before the pipeline (config white level 255 = "not configured to consume
// RAW sensor"; config white != frame white). With a 64-wide grid the pipeline itself then fails only for raws
// narrower than 64 samples (block size 0 and x0 < 16).
bool stats_caller_args(const StatsConfig& c, int raw_w, int raw_h, int frame_white, int bayer, const float black[4],
                       StatsArgs& a, std::string& err);

}  // namespace awb
}  // namespace f71
