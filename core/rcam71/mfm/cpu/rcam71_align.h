// rcam71_align.h - independent reimplementation of the burst alignment stage
// (MFM / HDR+ "align_raw") of the reference.
//
// Written from the specification in SPEC.md (same directory).  Structure and
// names are our own; only the algorithm, constants and numeric conventions
// were recovered from the shipped binary.
//
// Build requirements (they matter for bit-exactness):
//   * IEEE float, no -ffast-math, -ffp-contract=off
//   * a true fused multiply-add behind std::fma(float) (x86: -mfma; arm64: native)
//
// Coordinates: every image and every tile field carries an absolute origin
// (x0, y0).  Tile (tx, ty) of a level with tile size T covers pixels
// [T*tx, T*tx + T) x [T*ty, T*ty + T) in absolute level coordinates, exactly
// like the Halide pipelines in the binary (which index with buffer mins).
#pragma once
#include <cstdint>
#include <memory>
#include <vector>

namespace rcam71m {  // app: the 7.1 merge internals (global names of the reference clash with rcam63 / rcam84)

namespace rcam71 {

// ---------------------------------------------------------------- images ---
struct Gray16 {                     // uint16 gray image with an absolute origin
    int x0 = 0, y0 = 0, w = 0, h = 0;
    std::vector<uint16_t> px;
    int at(int x, int y) const { return px[(size_t)(y - y0) * w + (x - x0)]; }
    int clamped(int x, int y) const {
        x = x < x0 ? x0 : (x >= x0 + w ? x0 + w - 1 : x);
        y = y < y0 ? y0 : (y >= y0 + h ? y0 + h - 1 : y);
        return at(x, y);
    }
};

struct Grad16 {                     // int16 x/y gradient planes (ImageGradientHalide)
    int x0 = 0, y0 = 0, w = 0, h = 0;
    std::vector<int16_t> gx, gy;
    int ax(int x, int y) const { return gx[(size_t)(y - y0) * w + (x - x0)]; }
    int ay(int x, int y) const { return gy[(size_t)(y - y0) * w + (x - x0)]; }
};

// A per-tile field with three planes: 0 = dx, 1 = dy (pixels of the level it
// belongs to), 2 = cost / confidence value (SPEC.md).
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
// One Bayer frame as RCam 6.3 hands it to AlignBurst (a 0xA0-byte RawImage).
enum class RawFormat { RAW10 = 0, RAW16 = 2, PLANAR16 = 4 };   // AlignBurst w0 / RawBufferLayout

struct RawFrame {
    RawFormat format = RawFormat::RAW16;
    // RAW16:    data = row-major 16-bit Bayer samples, stride in samples (0 -> width)
    // PLANAR16: data = 4 planes of (width/2) x (height/2) samples (the 2x2 Bayer sites), plane after plane
    // RAW10:    data10 = MIPI RAW10 bytes (4 px -> 5 bytes), stride in bytes (0 -> width*5/4)
    const uint16_t *data = nullptr;
    const uint8_t *data10 = nullptr;
    int width = 0, height = 0;      // raw samples (even; multiple of 4 for RAW10)
    int stride = 0;
    int x0 = 0, y0 = 0;             // absolute raw origin of data[0] (buffer min, even)
    float black[4] = {0, 0, 0, 0};  // RawImage+0x88: per-CFA-site black levels
    float gain = 1.f;               // RawImage+0x98: per-frame gain (gain is applied about the black level)
    int jx = 0, jy = 0;             // 7.1: per-frame flow-grid jitter in gray px (0x113377c; as 8.4.167)
};

struct AlignParams {
    int max_displacement = 256;     // AlignOptions+0x00
    int flow_stride = 8;            // AlignOptions+0x04: stride S of the output flow grid (gray px)
    int tile_size = 16;             // AlignOptions+0x08: T in {16,32,64} (mfm_tuning curve)
    int lk_iters_finest = 2;        // AlignOptions+0x0c
    int lk_iters_coarser = 3;       // AlignOptions+0x10
    int white_level = 1023;         // AlignBurst w2
    // Output flow grid (pre-allocated by the caller in RCam).  When w/h <= 0 it
    // defaults to ceil(gray_w / S) x ceil(gray_h / S) at min (0,0).
    int out_x0 = 0, out_y0 = 0, out_w = 0, out_h = 0;
    // Rigid Flow (not part of the reference): the frame's shift and roll are found first and taken out before the tiles
    // are aligned (rcam61/mfm/cpu/prealign61.h); every tile of the flow grid is then refined with its own rotation
    // (rcam61/mfm/cpu/rigid61.h). Off = the reference's translations.
    bool rigid = false;
};

struct Flow {
    TileField field;                // planes 0,1 = dx,dy in level-0 gray px; plane 2 see SPEC
    int stride = 8;
    int gray_x0 = 0, gray_y0 = 0, gray_w = 0, gray_h = 0;
    std::vector<float> theta;       // Rigid Flow: each tile's rotation (rad); empty = translations
    float roll = 0;                 // Rigid Flow: the whole frame's roll (rad; diagnostics)
};

// --------------------------------------------------------------- pyramid ---
// One entry of the level-object list (finest first), as BuildAlignPyramidForBurst builds it.
struct Entry {
    bool lk;          // LKPyramidLevel (true) or L1PyramidLevel (false)
    int T;            // tile size == tile stride
    int n;            // LK iterations or L1 search radius
    float reach;      // LK: 0.5, L1: radius
    int factor;       // 1 << floor(log2(2*reach)): downsample factor to the next entry
    int level;        // index of the gray level this entry works on
    int box[4];       // inclusive tile box (min x, min y, max x, max y); empty if max < min
    bool active;      // PrepareBase reached this entry (stops at the first empty box)
};

struct RigidBase;                           // Rigid Flow: what it reads of the base frame
struct BasePyramid {
    std::shared_ptr<const RigidBase> rigid;
    std::vector<Entry> ent;                 // finest first
    std::vector<Gray16> gray;               // base gray per level
    std::vector<Grad16> grad;               // base gradient per level (LK levels)
    std::vector<std::vector<float>> prod;   // per entry: 5 x box products (LK entries)
    int levels = 0;                         // number of gray levels built
};

// Stage dumps for verification (optional).
struct StageDump {
    std::vector<Gray16> alt_gray;           // per level
    std::vector<TileField> init, result;    // per processed entry, in processing order (coarse->fine)
    std::vector<int> entry_index;
    std::vector<std::vector<TileField>> lk_iter;   // per processed entry: field after each LK iteration
    TileField regrid;                       // final UpsampleAlignment output (before the median)
};

BasePyramid build_base(const RawFrame &base, const AlignParams &prm);
Flow align_frame(const BasePyramid &bp, const RawFrame &alt, const AlignParams &prm, StageDump *dump = nullptr);

// ConvertAlignmentHalide (flow texture), see SPEC.md.
std::vector<uint16_t> to_flow_texture(const Flow &f, float scale_x, float scale_y, bool use_median = true);

// ----------------------------------------------------- individual stages ---
Gray16 raw_to_gray(const RawFrame &f, float gain, int white, int gx0, int gy0, int gw, int gh);
Gray16 downsample(const Gray16 &in, int factor, int ox0, int oy0, int ow, int oh);
Grad16 image_gradient(const Gray16 &g);
void products(const Gray16 &I, const Grad16 &g, int T, const int box[4], std::vector<float> &out);
void l1_search(const Gray16 &base, const Gray16 &alt, const TileField &init, int T, int radius,
               const int box[4], TileField &out);
void lk_iterate(const Grad16 &g, const std::vector<float> &prod, const int box[4], const Gray16 &alt,
                int T, TileField &field);
void global_estimate(const TileField &f, float &gx, float &gy);
void upsample_select(const TileField &coarse, int rate, const Gray16 &base, const Gray16 &alt,
                     int bdx, int bdy, int stride, int T, float ext_x, float ext_y,
                     float scale, float bias, const int out_box[4], TileField &out);
void median3x3(const TileField &in, int ox0, int oy0, int ow, int oh, TileField &out);

// gray conversion parameters (shift k, black offset B, Q11 multiplier M)
void gray_params(const float black[4], float gain, int white, int &k, int &B, int &M);
// ARM FRECPE + one FRECPS Newton step (the reciprocal the L1 kernel uses)
float recip_estimate_nr(float x);
// ConvertAlignmentHalide's float -> half conversion (truncating, exponent wraps on overflow)
uint16_t float_to_half_wrap(float v);

}  // namespace rcam71

}  // namespace rcam71m
