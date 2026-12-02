// CPU-side preparation steps of Downloads/wronskietal (Python): utils_image.compute_grey_images
// (DECIMATING), super_resolution.prepare_flow / create_flow_texture, utils_image.estimate_image_snr,
// config.py SNR resolution, and the CFA <-> RGGB flips.
#pragma once

#include <cstdint>

#include "wr_align.h"

namespace wr {

// utils_image.decimate_2x2: quad mean, then [1,2,1]/4 along rows then columns (scipy convolve1d,
// mode "nearest", double accumulation -> wr_conv121). No clipping.
Plane decimate_2x2(const Plane& im);

// Normalized RGGB Bayer (even w, h) -> alignment grey (w/2, h/2): decimate_2x2 clipped to [0, 1].
Plane grey_decimating(const Plane& rggb);

// unblocker.py compute_unblocker_texture / _compute_scores, on the reference (normalized RGGB):
// green frame (greens interpolated at R and B sites from the RGGB stack, which upstream builds with
// ref[1::2, ::2] twice), its 8x8 tile mean / population std (std minus the green noise std
// sqrt(beta_g + mean * alpha_g), clipped at 0) = fine, the 4x4 tile std of its decimate_2x2 = coarse;
// score = clip(fallback * fine / coarse / s - t, 0, 1) where coarse != 0, fallback where coarse == 0
// and fine > 0, else 0. All float32 with numpy's reduction order. Disabled (or a raw smaller than one
// tile): a zero grid. The grid is a linear clamp-to-edge texture sampled at guide uv * uv_scale.
struct UnblockerGrid {
    Plane score;                         // (raw h / 8) x (raw w / 8), at least 1 x 1
    float uv_scale_u = 1.f, uv_scale_v = 1.f;
};
// alpha / beta: R, G1, B, G2 (noise_profile order); the green noise uses (G1 + G2) / 2.
UnblockerGrid compute_unblocker(const Plane& rggb, bool enabled, const double alpha[4], const double beta[4],
                                float t, float s, float fallback_value);

// SABRE 6.3 unblocker (structure of GCam 6.1.009's, 6.3 constants and combination), once from the
// reference (normalized RGGB, no white balance), in 12-bit DN (round(v * 4095) clamped to 0..4095):
// a bilinear green demosaic at every raw pixel in 16x DN (the mosaic read reflects quad coordinates, so
// the CFA phase survives the border), 2x2 and [1,2,1] x [1,2,1] rounding-halving reductions to half
// resolution, and per 8 x 8 raw tile the ratio m = max(sigma_8x8(green) - sigma_noise, 0) /
// sigma_4x4(blurred half-res green) (float32 sums of values and exact 64-bit squares; noise variance =
// R alpha_G mean + R^2 beta_G with R = 16 x 4095), u8 = trunc(255 clamp(scale (m - offset), 0, 1)) (51 or 0
// when the coarse sigma is 0), then a [1,2,1] x [1,2,1] rounding-halving blur of the u8 tiles (evaluated
// with a one-tile halo). Grid ceil(W / 8) x ceil(H / 8), values u8 / 255, sampled at guide uv x
// (W / (8 OW), H / (8 OH)). Disabled: zeros.
UnblockerGrid compute_unblocker_sabre(const Plane& rggb, bool enabled, const double alpha[4], const double beta[4],
                                      float scale, float offset);

// GCam 6.3.017 SABRE unblocker (bit-exact with GCam's own code on the raw reference), computed in the
// sensor's CFA orientation on the reference in DN (DN = v x (white - black) + black, rounded), green noise
// var = noise_offset + noise_scale x signal with noise_scale = S x (white - black), noise_offset =
// O x (white - black)^2 (S, O = the first DNG NoiseProfile plane), black = the green site of row 0:
//  - average green per Bayer quad (g1 + g2 + 1) >> 1, blurred by a rounding-halving [1 2 1] vertically then
//    horizontally; the quad index mirrors at the borders so the CFA phase is kept;
//  - per tile of 8 x 8 quads (16 raw px): window A = the 128 greens at the quad sites (1,0) and (0,1),
//    window B = the 64 blurred averages; integer variances floor((N S2 - S^2 + N^2 / 2) / N^2), mean
//    floor((S + N / 2) / N); u = trunc(255 clamp(scale (sqrt(max(VarA - 4 var_noise(meanA - black), 0) /
//    (VarB x 128 / 9)) - offset), 0, 1)) (VarB = 0: scale if the numerator is positive, else 0);
//  - output = the same rounding-halving [1 2 1] blur of the tile scores (tiles -1 and n from the mirrored
//    mosaic). Grid ceil(W / 16) x ceil(H / 16) in sensor orientation, flipped like the CFA -> RGGB flip and
//    sampled at guide uv x 1 (GCam's unblocker_scale). Disabled: zeros.
// ref_cfa: the reference, black-subtracted and white-normalized, in the burst's own CFA orientation.
UnblockerGrid compute_unblocker_gcam63(const Plane& ref_cfa, const int cfa[2][2], const float black[4], float white,
                                       double noise_s, double noise_o, bool enabled, float scale, float offset);

// Flow texture of the merge/robustness shaders: (tiles_x, tiles_y) x 4 floats per tile:
// 3x3-median-filtered flow in uv units (dx / grey_w, dy / grey_h), hypot of the 3x3 max - min
// spread of that filtered flow, 0.
struct FlowTex {
    int w = 0, h = 0;
    std::vector<float> rgba;          // w * h * 4
    float offset_u = 0, offset_v = 0; // mode 0: image uv -> flow uv: (uv - offset) * scale
    float scale_u = 1, scale_v = 1;   // mode 1: flow uv = tc * scale + offset (GCam's flow_scale_offset)
    // 0 = the Wronski aligner's grid; 1 = the GCam 6.3 aligner's TileLayout grid, in the original sensor
    // orientation (wr_shaders_shared.h WrFlowMap: looked up per guide pixel and flipped to RGGB)
    int mode = 0;
    int guide_w = 0, guide_h = 0;     // guide grid
    int flip_x = 0, flip_y = 0;       // mode 1: CFA -> RGGB flips
    // SABRE motion / unblocker thresholds = (2016 / threshold_grid_w) x factor: the Wronski grid's width in
    // mode 0 (unchanged behaviour), GCam's gray width in mode 1 (= GCam's uploaded uniforms)
    int threshold_grid_w = 0;
    // prepare_flow only: the 3x3-median-filtered flow in grey px (dx then dy planes, w * h each), used by
    // the SABRE edge-shift test to warp the comparison grey like the merge
    std::vector<float> pdx, pdy;
};
FlowTex prepare_flow(const Flow& flow, int grey_w, int grey_h);
// The reference frame's zero flow texture (create_flow_texture before any prepare_flow).
FlowTex zero_flow_tex(int grey_w, int grey_h);
// create_flow_texture's grid size and uv mapping only (rgba left empty).
void tex_geometry(FlowTex& t, int grey_w, int grey_h);

// ---------------------------------------------------------------- GCam 6.3 aligner glue (core/gcam63_align)
// MergeRaw's TileLayout of the flow grid for a gray (raw / 2) size: tiles = (g + tile - 1 + 3 or + 1) /
// stride, offsets from the uncovered remainder, rounded to multiples of 4 / 2, and an odd tile row count
// made even with the offsets recomputed and re-rounded (as GCam 6.3 does, see wr_prep.cpp).
struct GcamTileLayout {
    int tiles_w = 0, tiles_h = 0, tile = 16, stride = 8, off_x = 0, off_y = 0;
};
GcamTileLayout gcam_tile_layout(int gray_w, int gray_h, int tile = 16, int stride = 8);
// The flow texture geometry of a layout (mode 1): scale = gray / (tile + stride (tiles - 1)), offset =
// -off / gray, as in GCam's flow_scale_offset uniform; rgba left empty.
FlowTex gcam_flow_geometry(const GcamTileLayout& L, int gray_w, int gray_h, const int cfa[2][2]);
// ConvertAlignmentHalide output (tiles_w x tiles_h x 4 halves, original orientation) -> mode-1 FlowTex.
FlowTex gcam_flow_tex(const std::vector<uint16_t>& halves, const GcamTileLayout& L, int gray_w, int gray_h,
                      const int cfa[2][2]);
float half_to_float(uint16_t h);
// Normalised CFA-orientation frame -> 12/16-bit DN for the aligner: clamp(rint(v (white - black_s) + black_s),
// 0, 65535) per CFA site s = (y & 1) * 2 + (x & 1).
void normalized_to_dn(const Plane& cfa_plane, const float black[4], float white, std::vector<uint16_t>& dn);

// estimate_image_snr on a normalized RGGB frame; alpha/beta in R, G1, B, G2 order.
double estimate_image_snr(const Plane& rggb, const float alpha[4], const float beta[4]);

// config.py: resolved SNR-dependent parameters.
struct SnrParams {
    int tile_size = 16;
    std::vector<int> tile_sizes;
    double sigma_detail = 0, k_denoise = 0, D_th = 0, D_tr = 0, k_stretch = 0, k_shrink = 0;   // np.interp (float64)
};
SnrParams resolve_snr(double snr, const std::vector<int>& search_radii);

// utils_image.cfa_to_rggb (its own inverse). cfa = 2x2 colour indices (0 R, 1 G, 2 B).
// Returns false for unsupported patterns.
bool cfa_to_rggb(Plane& img, const int cfa[2][2]);

}  // namespace wr
