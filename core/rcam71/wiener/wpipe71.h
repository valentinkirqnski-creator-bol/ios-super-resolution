// wpipe71.h - our reproduction of RCam 7.1.015's Halide pipeline WienerFilterRaw16x16Halide (ELF 0x109e560, task
// 0x10a2360): the HDR+ "Merge filter" (pairwise temporal Wiener merge of 16x16 tiles in the frequency domain, then a
// spatial Wiener filter) on the four half-resolution Bayer planes of a raw16 burst, overlap-added into a uint16
// planar output.  Arguments mirror the pipeline's (see ../SPEC.md "Wiener pipeline").  Float operation order, fused
// multiply-adds and ARM reciprocal estimates are reproduced exactly; build with -ffp-contract=off.
#pragma once
#include <cstdint>
#include <vector>

namespace wiener71 {

struct PipeArgs {
    // s0..s7 of the pipeline call
    float temporal_strength = 16, spatial_strength = 0, noise_var_scale = 0, min_temporal_strength = 16;
    float mismatch_lo = 1, mismatch_hi = 1, merge_factor = 1, merge_factor_min_temporal = 1;
    // burst: frames[0] = base; raw16 Bayer, all frames share width/height/stride.  The pipeline's buffer min is
    // (24, 24) full-res, i.e. half-res plane coordinate p of a tile corner maps to sample row/col 2 * (p - 12) + site.
    std::vector<const uint16_t *> frames;
    int width = 0, height = 0, stride = 0;
    // half-res plane index of pipeline coordinate 0 = MergeRaw's TileLayout offset (the raw buffer's min is
    // -2 * offset): plane index = coordinate + plane_o
    int plane_ox = -12, plane_oy = -12;
    // alignment[f][comp][ty][tx] (comp 0 dx, 1 dy, 2 distance), half-res pixels, tiles_y x tiles_x per frame
    std::vector<float> alignment;
    std::vector<float> shot_noise;   // [c][f]
    std::vector<float> read_noise;   // [c][f]
    std::vector<float> burst_gains;  // [f]
    float black[4] = {0, 0, 0, 0};
    int white_level = 1023;
    float gain = 1;                  // max(0x4000 / (white + 1), 1) as MergeRaw passes it
    int tiles_x = 0, tiles_y = 0;
    float window[16];                // HDR+ raised-cosine window (read from the library)
    int threads = 0;
};

struct PipeDebug {
    bool enable = false;
    int tx = -1, ty = -1;            // tile to record
    // recorded for that tile: per channel
    std::vector<float> dft_base, dft_alt, filtered, spatial, out, c2r;   // [c][...]
    std::vector<uint16_t> win_base, win_alt;
    float level[4] = {0, 0, 0, 0}, psd_sp[4] = {0, 0, 0, 0};
    std::vector<float> var, cf, mf;
    int shift = 0;
    float m1 = 0, m2 = 0;
};

// output: 4 planes of (tiles_x * 8 + 8) x (tiles_y * 8 + 8) uint16, plane stride W*H.  Returns false on bad args.
bool run_wiener_pipeline(const PipeArgs &a, std::vector<uint16_t> &out, PipeDebug *dbg = nullptr);

// ARM FRECPE / FRECPS (single precision, FPCR.FZ = 0, round to nearest)
float arm_frecpe(float x);
float arm_frecps(float a, float b);

}  // namespace wiener71
