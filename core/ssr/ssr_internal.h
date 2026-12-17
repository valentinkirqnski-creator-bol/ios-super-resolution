#pragma once
// ssr_internal.h - the CPU stages of the SSR merge (core/ssr, MIT: see LICENSE), each the reference program's own
// computation value for value (numpy / scipy / Halide float semantics reproduced; see the .cpp files):
//   frames -> RGGB (CFA flip) -> normalised (x - black) / (white - black) -> SNR -> per-SNR parameters
//   -> 2x2-decimated grey -> 5-level pyramid -> block matching + ICA per level -> flow on 16 px tiles, stride 8
//   -> 3x3 medians -> flow texture (u, v, local spread); the reference's unblocker scores; the Monte-Carlo noise LUT.
// The GPU stages are ssr_kernels.inc (C++ twin: ssr_twin.cpp, Metal: ssr_metal.mm).
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace hhsr {
namespace ssr {

struct Plane {
    int w = 0, h = 0;
    std::vector<float> v;
    Plane() = default;
    Plane(int w_, int h_) : w(w_), h(h_), v((size_t)w_ * h_, 0.f) {}
    float& at(int x, int y) { return v[(size_t)y * w + x]; }
    float at(int x, int y) const { return v[(size_t)y * w + x]; }
};

// The burst's sensor description, as the reference reads it (rawpy / exifread).
struct Meta {
    int w = 0, h = 0;            // raw size (even)
    int cfa[2][2] = {{0, 1}, {1, 2}};   // colour per site, 0 R / 1 G / 2 B (rawpy raw_pattern with 3 -> 1)
    int black[4] = {0, 0, 0, 0};        // black_level_per_channel: R, G1, B, G2
    int white = 0;
    double wb[4] = {1, 1, 1, 1};        // camera_whitebalance R, G1, B, G2 (G2 = G1 when 0)
    double alpha[4] = {0, 0, 0, 0};     // NoiseProfile S, O expanded to R, G1, B, G2
    double beta[4] = {0, 0, 0, 0};
};

// Flip that turns the sensor CFA into RGGB (the reference's cfa_to_rggb; it is its own inverse): 0 none, 1 both axes
// (BGGR), 2 x (GBRG), 3 y (GRBG). -1 = unsupported pattern.
int cfa_flip(const int cfa[2][2]);
// dn (sensor layout, w x h) -> RGGB-flipped, normalised: f32((double)(x - black) / (white - black)) per site.
void normalise(const uint16_t* dn, const Meta& m, int flip, float* out);
// x * wb per RGGB site (R wb[0], G1 wb[1], G2 wb[3], B wb[2]), rounded to float like numpy's in-place multiply.
void apply_wb(const float* in, int w, int h, const double wb[4], float* out);
// per RGGB site (0 = (0,0) .. 3 = (1,1)) x 65536 DN: f32(f32((double)(dn - black) / (white - black)) * wb), the
// reference's normalise then white balance (sites of the RGGB-flipped frame)
void dn_table(const Meta& m, float* table /* 4 * 65536 */);
// estimate_image_snr: float32 maths and numpy's pairwise float32 sums.
double estimate_snr(const float* rggb, int w, int h, const double alpha[4], const double beta[4]);

struct Resolved {
    int tile_size = 16;
    int tiles[5] = {16, 16, 16, 8, 8};   // fine to coarse
    double sigma_detail = 0, k_denoise = 0, D_th = 0, D_tr = 0, k_stretch = 0, k_shrink = 0;
};
Resolved resolve(double snr, int n_frames);

// compute_grey_images(DECIMATING): 2x2 mean, [1 2 1]/4 vertically then horizontally (scipy, double line buffers,
// edges repeated), clipped to [0, 1]. Output (w/2) x (h/2).
Plane grey(const float* rggb, int w, int h);

// --- alignment (the reference's Halide routines, alignment/*.cpp)
constexpr int kLevels = 5;
constexpr int kFactors[4] = {2, 4, 4, 4};
constexpr int kRadii[5] = {1, 3, 3, 3, 3};
constexpr int kIcaIter = 3;

struct Pyramid {
    std::vector<Plane> lv;
    // reference only, per level: gx, gy, sum_gxx, sum_gxy, sum_gyy
    std::vector<std::vector<Plane>> pre;
};
struct Flow {
    Plane dx, dy;
    int tile = 0, stride = 0;
};
Pyramid build_pyramid(const Plane& g, const Resolved& r, bool reference);
void precompute_reference(Pyramid& p, const Resolved& r);   // the reference's gradients / Hessian sums
Plane downsample(const Plane& in, int factor);
// Full alignment: flow on the final grid (16 px tiles, stride 8), 3x3 medians applied (in grey pixels).
Flow align(const Pyramid& ref, const Pyramid& mov, const Resolved& r);

// prepare_flow: (u, v) = flow / (gw, gh), 3x3 median per component (edges repeated), spread = hypot of the 3x3
// max - min per component. Output fw x fh x 4 (u, v, spread, 0).
void prepare_flow(const Flow& f, int gw, int gh, std::vector<float>& tex);

// The unblocker's per-16x16-raw-tile scores (unblocker.py _compute_scores) on the normalised (not white-balanced)
// reference; rows = h / 16, cols = w / 16 (no tile: one zero texel).
void unblocker_scores(const float* rggb, int w, int h, const double alpha[4], const double beta[4],
                      std::vector<float>& score, int* cols, int* rows);

// Monte-Carlo noise LUT (monte_carlo.generate_noise_lut, 10 points, 4096 samples, seed 0), packed as the reference's
// texture: 3 rows x 10 points x RGBA, rows 0-1 zero, row 2 = (R, averaged-green, B) MSE.
constexpr int kLutPoints = 10;
constexpr int kLutRows = 3;
void noise_lut(const double alpha_wb[4], const double beta_wb[4], float* lut /* 3*10*4 */);
void numpy_standard_normal(uint32_t seed, size_t n, double* out);

// ---- GPU stages (ssr_kernels.inc). The uniforms, one layout for C++ and Metal:
#define SSR_EMIT(...) __VA_ARGS__
#include "ssr_params.inc"
#undef SSR_EMIT
static_assert(sizeof(SsrP) == 52 * 4, "SsrP must stay 52 x 32-bit fields (Metal mirror)");

// Kernels: ssr_kernels.inc, run through ssr_engine.h Dev (CPU twin: ssr_twin.cpp, Metal: ssr_metal.mm).

}  // namespace ssr
}  // namespace hhsr
