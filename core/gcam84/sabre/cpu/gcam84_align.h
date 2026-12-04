// COPIED from C:/Users/valen/gcam84_repro/sabre/src/gcam84_align.h (the reference program sabre84, our own clean-room C++,
// snapshot 2026-12-03 20:20) for the app; see core/gcam84/sabre/README.md "Changes to the copied files".
// gcam84_align.h - independent reimplementation of the burst alignment stage
// ("SABRE" / HDR+ align) of Google Camera 8.4.167 (libgcastartup.so, arm64).
//
// Written from the specification in SPEC.md (same directory).  Structure and
// names are our own; only the algorithm, constants and numeric conventions
// were recovered from the shipped binary.
//
// Build requirements (they matter for bit-exactness):
//   * IEEE float, no -ffast-math
//   * -ffp-contract=off   (no silent FMA contraction)
//   * real fused multiply-add for std::fma(float) (x86: -mfma; arm64: native)
//
// Coordinates: every image and every tile field carries an absolute origin
// (x0, y0).  Tile (tx, ty) of a level with tile stride S covers pixels
// [S*tx, S*tx + T) x [S*ty, S*ty + T) in absolute level coordinates, exactly
// like the Halide pipelines in the binary (which index with buffer mins).
#pragma once
#include <cstdint>
#include <vector>

namespace gcam84 {

// ---------------------------------------------------------------- images ---
struct Gray16 {                     // int16 image with an absolute origin
    int x0 = 0, y0 = 0, w = 0, h = 0;
    std::vector<int16_t> px;
    int16_t at(int x, int y) const { return px[(size_t)(y - y0) * w + (x - x0)]; }
    int16_t clamped(int x, int y) const {
        x = x < x0 ? x0 : (x >= x0 + w ? x0 + w - 1 : x);
        y = y < y0 ? y0 : (y >= y0 + h ? y0 + h - 1 : y);
        return at(x, y);
    }
};

// A per-tile field with three planes: 0 = dx, 1 = dy (pixels of the level it
// belongs to), 2 = confidence-ish value (see SPEC.md section 8).
struct TileField {
    int x0 = 0, y0 = 0, w = 0, h = 0;           // tile-index box [x0,x0+w) x [y0,y0+h)
    std::vector<float> p[3];
    void reset(int bx0, int by0, int bw, int bh) {
        x0 = bx0; y0 = by0; w = bw < 0 ? 0 : bw; h = bh < 0 ? 0 : bh;
        for (auto &v : p) v.assign((size_t)w * h, 0.f);
    }
    float &at(int c, int tx, int ty) { return p[c][(size_t)(ty - y0) * w + (tx - x0)]; }
    float at(int c, int tx, int ty) const { return p[c][(size_t)(ty - y0) * w + (tx - x0)]; }
    float clamped(int c, int tx, int ty) const {
        tx = tx < x0 ? x0 : (tx >= x0 + w ? x0 + w - 1 : tx);
        ty = ty < y0 ? y0 : (ty >= y0 + h ? y0 + h - 1 : ty);
        return at(c, tx, ty);
    }
};

// ------------------------------------------------------------------ input ---
// One Bayer frame as GCam's RawImage hands it to the aligner.
struct RawFrame {
    const uint16_t *data = nullptr; // row-major samples
    int width = 0, height = 0;      // raw samples (even)
    int stride = 0;                 // samples per row (0 -> width)
    int x0 = 0, y0 = 0;             // absolute raw origin of data[0] (buffer min)
    float black[4] = {0, 0, 0, 0};  // per CFA site; only the sum matters
    float gain = 1.f;               // RawImage+0xa0: exposure normalisation (1 for the base)
    int grid_offset_x = 0;          // RawImage+0x98: per-frame tile-grid jitter of the
    int grid_offset_y = 0;          //   final flow grid, in gray pixels
};

struct AlignParams {
    int tile_size = 16;             // AlignOptions+0x08: 16|32|64 from the tuning curve
    int flow_stride = 8;            // AlignOptions+0x04: stride of the output flow grid (gray px)
    int max_displacement = 256;     // AlignOptions+0x00
    int lk_iters_finest = 2;        // AlignOptions+0x0c
    int lk_iters_coarser = 3;       // AlignOptions+0x10
    bool use_l1 = true;             // AlignOptions+0x16
    int white_level = 1023;         // AlignBurst w5: gray scale = gain*16384/(white_level+1)
    // Output flow grid (the caller pre-allocates it in GCam).  When w/h <= 0 it
    // defaults to ceil(gray_w / flow_stride) x ceil(gray_h / flow_stride) at min (0,0).
    int out_x0 = 0, out_y0 = 0, out_w = 0, out_h = 0;
};

// Final flow for one alternate frame: tile grid of the output (gray pixels,
// dx/dy positive = content of the alt frame is found at base position + d).
struct Flow {
    TileField field;                // planes 0,1 = dx,dy in level-0 gray px; plane 2 = -MAD
    int stride = 8;                 // grid spacing in gray px
    int gray_w = 0, gray_h = 0;     // base gray ROI size (flow normalisation)
    int gray_x0 = 0, gray_y0 = 0;
    int offset_x = 0, offset_y = 0; // the frame's grid jitter (for the merge lookup)
};

// --------------------------------------------------------------- pyramid ---
struct LevelPlan {
    int T = 16;          // tile size == tile stride at this level
    int radius = 3;      // L1 search radius
    int lk_iters = 3;    // Lucas-Kanade iterations (0 = none)
    float lk_reach = 0.5f; // LK object reach (0.5 when L1 is on, else the radius)
    int factor_lk = 1;   // the LK object's own factor (1 when L1 is on)
    int factor = 2;      // downsample factor from this level to the next coarser one
    int factor_l1 = 2;   // the L1 object's own factor (1 << floor(log2(2*radius)))
    int roi_x0 = 0, roi_y0 = 0, roi_x1 = 0, roi_y1 = 0;  // inclusive, level coords
    int l1_box[4] = {1, 1, 0, 0};   // tile index box (min x, min y, max x, max y), inclusive
    int lk_box[4] = {1, 1, 0, 0};
    bool has_l1 = true, has_lk = true;
};

struct BasePyramid {
    std::vector<LevelPlan> plan;            // finest first
    std::vector<Gray16> gray;               // base gray per level (finest first)
    std::vector<std::vector<float>> prod;   // per level: 5 x LK-box products
    float gray_scale = 16.f;                // scale used for the base frame
    int raw_fmt = 1;
};

// Build the level schedule, the base gray pyramid and the per-level
// structure tensors (GCam: BuildAlignPyramidForBurst + AlignPyramid::PrepareBase).
BasePyramid build_base(const RawFrame &base, const AlignParams &prm);

// Align one alternate frame against the base (GCam: AlignPyramid::AlignAlt).
// prewarp (NOT GCam; FuzeFrame's optional global pre-alignment): when non-null, the alternate frame's level-0 gray image
// is resampled (bilinear, edge-clamped, rounded to int16) through the affine map X -> (w0 X + w1 Y + w2, w3 X + w4 Y + w5)
// in absolute gray coordinates before the pyramid is built, so the returned flow is the residual against that map. The
// Bayer data is never resampled. nullptr = GCam's exact path.
Flow align_frame(const BasePyramid &bp, const RawFrame &alt, const AlignParams &prm, const double *prewarp = nullptr);

// GCam's ConvertAlignmentHalide: 3x3 median (optional) + normalisation into
// an RGBA half-float texture (uint16 bit patterns, 4 per texel, row-major).
// scale_x/scale_y are normally 1/gray_w and 1/gray_h.
std::vector<uint16_t> to_flow_texture(const Flow &f, float scale_x, float scale_y,
                                      bool use_median = true);

// Conversion of a flow texel to a raw-pixel vector: see SPEC.md section 12.
//   dx_raw = 2 * dx_gray,   texel (i,j) covers gray x in [stride*i - offset_x, ...+stride)

// ----------------------------------------------------- individual stages ---
// (exposed for the stage-by-stage tests)
Gray16 raw_to_gray(const RawFrame &f, float scale, int gx0, int gy0, int gw, int gh);
Gray16 downsample(const Gray16 &in, int factor, int ox0, int oy0, int ow, int oh);
void products(const Gray16 &base, int T, const int box[4], std::vector<float> &out);
void l1_search(const Gray16 &base, const Gray16 &alt, const TileField &init, int T,
               int radius, const int box[4], TileField &out);
void lk_iterate(const Gray16 &base, const std::vector<float> &prod, const int lk_box[4],
                const Gray16 &alt, int T, TileField &field);
void global_estimate(const TileField &coarse, float &gx, float &gy);
void upsample_select(const TileField &coarse, int rate, const Gray16 &base, const Gray16 &alt,
                     int base_dx, int base_dy, int stride, int T, float ext_x, float ext_y,
                     float scale, float bias, const int out_box[4], TileField &out);
void median3x3(const TileField &in, int ox0, int oy0, int ow, int oh, TileField &out);
uint16_t float_to_half_trunc(float v);

}  // namespace gcam84

namespace gcam84 {
// Default per-frame grid jitter (GCam 0x2912194): frame 0 (the base) gets
// (0,0); frame i >= 1 gets round_half_away(table[(i-1) % 10] * flow_stride)
// with the two 10-entry float tables stored at .rodata 0xaf950c / 0xaf9534.
void default_grid_offset(int frame_index, int flow_stride, const float tx[10], const float ty[10], int &ox, int &oy);
// Exposure normaliser GCam stores at RawImage+0xa0: the base frame's
// (t * g_analog * g_digital) product divided by this frame's, in float.
float exposure_gain(float base_t, float base_ga, float base_gd, float t, float ga, float gd);
}  // namespace gcam84
