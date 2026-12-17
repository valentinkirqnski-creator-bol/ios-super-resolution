#pragma once
//
// Core data types for the Handheld Multi-Frame Super-Resolution port.
//
// This is a faithful C++ CPU re-implementation of the algorithm from
// Wronski et al. (SIGGRAPH 2019), ported from the Python/Numba reference in
// this repository. The types are intentionally simple (flat row-major float
// buffers) so the same data can later be uploaded to a GPU (Vulkan SSBOs)
// without changing the algorithm code.
//
#include <cstdint>
#include <cstddef>
#include <vector>
#include <memory>
#include <string>
#include <cmath>
#include <algorithm>

namespace hhsr {

using f32 = float;

// Row-major image / tensor with an arbitrary number of interleaved channels.
// Number of feature planes the learned robustness mask consumes
// (robustness_nn.h). Fixed by the trained weights --
// tools/rob_nn/rob_dataset.cpp writes them in this order and
// tools/rob_nn/train_rob.py trains on that layout, so changing it means
// retraining, not just editing a constant.
inline constexpr int kRobustnessNnChannels = 13;

// The learned mask runs in horizontal strips to bound peak memory (see
// build_robustness_nn_features). kRobustnessNnHalo is the network's exact
// receptive-field radius in guide pixels -- conv3x3 (1) + dilation-2 3x3 (2)
// + dilation-4 3x3 (4) + conv3x3 (1) -- so outputs inside the strip are
// bit-identical to whole-plane inference. Changing the architecture changes
// this number.
inline constexpr int kRobustnessNnHalo = 8;
inline constexpr int kRobustnessNnStripRows = 192;

// ---- Learned robustness REFINEMENT (robustness_nn.h, the *_refine_* entry
// points; tools/rob_refine) -----------------------------------------------
//
// A different network with a different job from the one above. That one
// REPLACES Wronski Eq. 5-9. This one keeps Eq. 5-9 as the authority and only
// multiplies its output down:
//
//     R_final = R_wronski * (1 - kappa * (1 - q_keep))
//
// so it can never trust a pixel Eq. 5-9 rejected, and kappa bounds how much
// of any one pixel it is allowed to take away. It exists for one failure the
// analytic mask is structurally unable to see: the flow field carries ONE
// VECTOR PER TILE, so under rotation or parallax the true displacement varies
// across the tile and the fetched content is off by a fraction of a pixel
// toward the tile edges. That leaves thin doubled or thickened edges which
// d^2/sigma^2 scores as MORE trustworthy rather than less -- sigma rises with
// the edge's own texture faster than d does (rotation-tile-artifact; and see
// Config::motion_geom_reject_enabled, the hand-designed version of this test).
//
// The refinement runs AFTER Eq. 9's 5x5 minimum, on the mask the merge would
// otherwise consume, and is deliberately not dilated again.
inline constexpr int kRobustnessRefineChannels = 47;

// Receptive-field radius in guide pixels. Zero for the pointwise (1x1-only)
// network, which is what tools/rob_refine/train_refine.py produces by
// default: every feature needing a neighbourhood -- the structure tensor, the
// flow gradient, the residual's local mean -- is computed in
// build_robustness_refine_features, so the network itself is per-pixel and a
// strip's output is trivially identical to whole-plane inference. The 5x5
// convolutional variant (ROB_REFINE_ARCH=cnn) has radius 2; shipping that
// model means raising this to match or the strips seam.
inline constexpr int kRobustnessRefineHalo = 0;
inline constexpr int kRobustnessRefineStripRows = 256;

struct Image {
    int h = 0;
    int w = 0;
    int c = 1;
    std::vector<f32> data;
    // Raw frames only: exposure from the frame's own metadata, shutter seconds x ISO (0 = unknown). Used to
    // match brightness within a burst (Config::exposure_match_enabled).
    f32 exposure = 0.f;
    // Raw frames while RCam robustness is on (Config::robustness_rcam_enabled): the frame's own sensor values (DN,
    // h x w, before normalisation and before any exposure gain) and its exposure time (s, the DNG's EXIF rational) /
    // ISO -- the inputs of RCam 6.3 MFM's robustness passes (core/rob63s). raw_gain = the exposure-match gain the
    // loader applied (1 = none).
    std::shared_ptr<const std::vector<uint16_t>> dn;
    double shutter_s = 0.0;
    double iso = 0.0;
    f32 raw_gain = 1.f;

    Image() = default;
    Image(int h_, int w_, int c_ = 1) : h(h_), w(w_), c(c_), data((size_t)h_ * w_ * c_, 0.f) {}

    inline f32&       at(int y, int x, int ch = 0)       { return data[((size_t)y * w + x) * c + ch]; }
    inline const f32& at(int y, int x, int ch = 0) const { return data[((size_t)y * w + x) * c + ch]; }

    inline bool inside(int y, int x) const { return y >= 0 && y < h && x >= 0 && x < w; }
    inline size_t size() const { return data.size(); }
};

// Per-tile optical flow field: shape [nTilesY, nTilesX, 2] (dx, dy).
// Apply a row-major 3x3 homography to (x,y), returning the de-homogenised
// result. Shared by the CPU merge/robustness; mirrored in HHSRKernels.metal.
inline void apply_homography(const f32 H[9], f32 x, f32 y, f32& ox, f32& oy) {
    const f32 w = H[6] * x + H[7] * y + H[8];
    const f32 iw = (w != 0.f) ? 1.f / w : 0.f;
    ox = (H[0] * x + H[1] * y + H[2]) * iw;
    oy = (H[3] * x + H[4] * y + H[5]) * iw;
}

struct FlowField {
    int ny = 0;
    int nx = 0;
    std::vector<f32> flow; // ny*nx*2
    std::vector<uint32_t> aperture_limited; // ny*nx, 1 = Hessian says 1D/aperture-limited
    std::vector<uint32_t> match_ambiguous;  // ny*nx, 1 = best BM match is not clearly unique

    // Wronski's motion prior M: 1 where the flow field varies sharply across the
    // 3x3 tile neighbourhood (the r_Mt test), selecting the strict s1 scale.
    //
    // Carried on the field rather than derived at use time, because it must be
    // measured on the grid alignment actually produced. flow_to_raw_tile_grid
    // duplicates each grey tile across a 2x2 block of raw tiles and multiplies
    // the displacements by 2; recomputing the span afterwards then samples only
    // 2 distinct vectors per axis instead of 3, while the doubled displacements
    // inflate what it does sample. For a linearly varying field those cancel,
    // but for alignment jitter the doubling wins and the test over-fires --
    // measured at roughly 6x the flagged area near the threshold.
    //
    // Deliberately NOT allocated by the constructor, unlike the two above: an
    // all-zero vector of the right length is indistinguishable from "measured,
    // nothing irregular". Empty means not measured, and compute_s falls back to
    // deriving it, which is what the full-resolution FFT path relies on.
    std::vector<uint32_t> motion_irregular;

    // 1 = this tile's vector was REPLACED by the forward-backward consistency
    // check (neighbour-median of round-trip-consistent tiles). The replacement
    // deliberately overrides pixel evidence: on the ambiguous/flat/repetitive
    // tiles FB corrects, the WRONG correspondence has lower photometric cost
    // (that is why block matching fell for it), so any later pixel-driven
    // refinement (affine_ica_refine's IC-GN, halftile's child LK) would walk
    // straight back into the wrong basin and its accept gate would approve it.
    // Consumers skip pixel re-optimisation for marked tiles. Empty = no FB pass
    // ran (same convention as motion_irregular: not allocated by default).
    std::vector<uint32_t> fb_corrected;

    // Per-tile local affine motion model (Config::affine_flow_enabled). Four
    // floats per tile -- the 2x2 Jacobian [Jxx, Jxy, Jyx, Jyy] of the flow field,
    // fitted by least squares over a window of neighbour tile vectors. The tile's
    // own vector (dx/dy above) stays the exact intercept; J adds the first-order
    // variation across the tile, so rotation/yaw/pitch (locally affine) warp each
    // sub-region correctly instead of by one constant vector. Empty = not fitted;
    // every consumer then falls back to the plain per-tile vector. See fit_affine
    // and sample_affine. Deliberately NOT allocated by the constructor.
    std::vector<f32> affine_jac;

    // Dense per-pixel optical flow (Config::dense_flow_enabled), the finest
    // motion representation: one (dx,dy) per GREY pixel, refined by windowed
    // Lucas-Kanade from the tile/affine flow (dense_lk_refine). Stored at grey
    // resolution in GREY-pixel displacements; dense_sx/sy are the raw/grey
    // scale so a consumer working in raw (lr) coords samples via sample_dense.
    // Empty = not computed; every consumer then falls back to the tile path.
    std::vector<f32> dense;
    int dense_h = 0, dense_w = 0;
    f32 dense_sx = 1.f, dense_sy = 1.f;   // raw = grey * s

    // Global homography warp-then-refine (Config::global_homography_enabled).
    // H maps a reference/output pixel to the ORIGINAL comparison-raw position
    // (lr coords): the comparison grey was warped by H into the reference frame
    // before align(), so the per-tile flow here is the small residual, and the
    // merge/robustness compose H back at sample time: comp_pos = H*(lr + flow).
    // Row-major 3x3, identity when not estimated (has_global_h == false).
    f32 global_h[9] = {1.f, 0.f, 0.f, 0.f, 1.f, 0.f, 0.f, 0.f, 1.f};
    bool has_global_h = false;
    // Per-frame flow-grid offset (Config::align_grid_offset_enabled), raw px: tile tx covers raw x in
    // [tx * ts - tile_off_x, (tx + 1) * ts - tile_off_x), i.e. the tile of raw x is floor((x + tile_off_x) / ts).
    // 0 = the plain grid.
    int tile_off_x = 0, tile_off_y = 0;
    // RCam 6.3's own flow texture for this frame (Config::rcam63_align_enabled: rob63s::align_frame; PC verification:
    // rob63s::inject_flow, environment variable ROB63S_INJECT_DIR): rcam_tw x rcam_th RGBA16F bits (ConvertAlignment
    // format) and its flow_scale_offset. The RCam robustness reads it as is, and the merge (CPU and Metal) picks each
    // output pixel's texel with RCam 6.3's merge-shader rule; dx / dy above hold the texels' vectors in raw px. Empty
    // with this app's own alignment.
    std::shared_ptr<const std::vector<uint16_t>> rcam_tex;
    int rcam_tw = 0, rcam_th = 0;
    float rcam_fso[4] = {0.f, 0.f, 0.f, 0.f};

    FlowField() = default;
    FlowField(int ny_, int nx_) : ny(ny_), nx(nx_),
        flow((size_t)ny_ * nx_ * 2, 0.f),
        aperture_limited((size_t)ny_ * nx_, 0u),
        match_ambiguous((size_t)ny_ * nx_, 0u) {}

    // True when motion_irregular carries a measurement for this grid.
    inline bool has_motion_prior() const {
        return motion_irregular.size() == (size_t)ny * (size_t)nx && ny > 0 && nx > 0;
    }
    // True when fb_corrected carries marks for this grid.
    inline bool has_fb_marks() const {
        return fb_corrected.size() == (size_t)ny * (size_t)nx && ny > 0 && nx > 0;
    }
    inline uint32_t fb_mark(int ty, int tx) const {
        return fb_corrected[(size_t)ty * nx + tx];
    }
    inline uint32_t& irregular(int ty, int tx) { return motion_irregular[(size_t)ty * nx + tx]; }
    inline uint32_t irregular(int ty, int tx) const { return motion_irregular[(size_t)ty * nx + tx]; }

    inline f32& dx(int ty, int tx) { return flow[((size_t)ty * nx + tx) * 2 + 0]; }
    inline f32& dy(int ty, int tx) { return flow[((size_t)ty * nx + tx) * 2 + 1]; }
    inline f32 dx(int ty, int tx) const { return flow[((size_t)ty * nx + tx) * 2 + 0]; }
    inline f32 dy(int ty, int tx) const { return flow[((size_t)ty * nx + tx) * 2 + 1]; }

    // Bilinear sample of the displacement at a RAW pixel position.
    //
    // Block matching yields ONE vector per tile, so consuming it nearest makes
    // the warp piecewise constant: v(x,y) = v_ij across each tile, jumping at
    // every boundary. For pure translation that is exact -- every tile carries
    // the same vector, so there is nothing to jump. For ROTATION it is not:
    // the true field varies continuously with position, and a per-tile
    // constant is a staircase approximation to it, with a step of about
    // theta * tile_size at every seam.
    //
    // Those steps are sub-pixel for modest rotation (0.28 raw px at 1 degree
    // on a 16-px tile) and therefore nearly invisible to Eq. 6, whose 3x3
    // guide means average over 6x6 raw pixels. But the eye detects
    // DISCONTINUITY far more readily than magnitude, so a sub-pixel error that
    // flips at every 16-pixel boundary reads as a grid while the same error
    // spread smoothly would not be seen at all. That asymmetry is why the
    // artifact is simultaneously below the mask's threshold and above the
    // viewer's.
    //
    // Tile t spans raw [t*ts, (t+1)*ts) so its CENTRE is at (t + 0.5)*ts;
    // hence a raw position p sits at tile coordinate p/ts - 0.5.
    //
    // Every consumer must use this or none of them: the mask has to score the
    // correspondence the merge actually fetches, so an interpolated merge with
    // a nearest mask would grade a fetch nobody performs.
    inline void sample_bilinear(f32 raw_y, f32 raw_x, int tile_size,
                                f32& out_dx, f32& out_dy) const {
        if (ny <= 0 || nx <= 0 || tile_size <= 0) { out_dx = 0.f; out_dy = 0.f; return; }
        const f32 tcy = raw_y / (f32)tile_size - 0.5f;
        const f32 tcx = raw_x / (f32)tile_size - 0.5f;
        const int y0 = (int)std::floor(tcy), x0 = (int)std::floor(tcx);
        const f32 ay = tcy - (f32)y0, ax = tcx - (f32)x0;
        auto cl = [](int v, int hi) { return v < 0 ? 0 : (v >= hi ? hi - 1 : v); };
        const int iy0 = cl(y0, ny), iy1 = cl(y0 + 1, ny);
        const int ix0 = cl(x0, nx), ix1 = cl(x0 + 1, nx);
        const f32 tx0 = dx(iy0, ix0) + (dx(iy0, ix1) - dx(iy0, ix0)) * ax;
        const f32 bx0 = dx(iy1, ix0) + (dx(iy1, ix1) - dx(iy1, ix0)) * ax;
        const f32 ty0 = dy(iy0, ix0) + (dy(iy0, ix1) - dy(iy0, ix0)) * ax;
        const f32 by0 = dy(iy1, ix0) + (dy(iy1, ix1) - dy(iy1, ix0)) * ax;
        out_dx = tx0 + (bx0 - tx0) * ay;
        out_dy = ty0 + (by0 - ty0) * ay;
    }

    inline bool has_affine() const {
        return affine_jac.size() == (size_t)ny * (size_t)nx * 4 && ny > 0 && nx > 0;
    }

    inline bool has_dense() const {
        return dense_h > 0 && dense_w > 0 &&
               dense.size() == (size_t)dense_h * (size_t)dense_w * 2;
    }

    // Per-pixel displacement from the dense field, sampled at RAW (lr) coords.
    // Maps raw -> grey with the stored scale (grey cell g sits at raw
    // (s-1)/2 + s*g, matching merge.py's 2g+0.5 for s=2; exact identity for the
    // full-res FFT grey where s=1), bilinearly interpolates the grey-pixel
    // displacement, and scales it back to raw. Consumers must use this wherever
    // they would otherwise sample the tile flow, so the robustness mask grades
    // exactly the correspondence the merge fetches.
    inline void sample_dense(f32 raw_y, f32 raw_x, f32& out_dx, f32& out_dy) const {
        const f32 gy = (raw_y - 0.5f * (dense_sy - 1.f)) / dense_sy;
        const f32 gx = (raw_x - 0.5f * (dense_sx - 1.f)) / dense_sx;
        const int y0 = (int)std::floor(gy), x0 = (int)std::floor(gx);
        const f32 ay = gy - (f32)y0, ax = gx - (f32)x0;
        auto cl = [](int v, int hi) { return v < 0 ? 0 : (v >= hi ? hi - 1 : v); };
        const int iy0 = cl(y0, dense_h), iy1 = cl(y0 + 1, dense_h);
        const int ix0 = cl(x0, dense_w), ix1 = cl(x0 + 1, dense_w);
        auto ddx = [&](int iy, int ix) { return dense[((size_t)iy * dense_w + ix) * 2 + 0]; };
        auto ddy = [&](int iy, int ix) { return dense[((size_t)iy * dense_w + ix) * 2 + 1]; };
        const f32 tx0 = ddx(iy0, ix0) + (ddx(iy0, ix1) - ddx(iy0, ix0)) * ax;
        const f32 bx0 = ddx(iy1, ix0) + (ddx(iy1, ix1) - ddx(iy1, ix0)) * ax;
        const f32 ty0 = ddy(iy0, ix0) + (ddy(iy0, ix1) - ddy(iy0, ix0)) * ax;
        const f32 by0 = ddy(iy1, ix0) + (ddy(iy1, ix1) - ddy(iy1, ix0)) * ax;
        out_dx = (tx0 + (bx0 - tx0) * ay) * dense_sx;
        out_dy = (ty0 + (by0 - ty0) * ay) * dense_sy;
    }

    // Per-pixel displacement from the per-tile affine model (Config::
    // affine_flow_enabled). The owning tile is floor(raw/ts) -- the same tile
    // index the merge/robustness nearest path uses -- and the within-tile
    // offset is in tile units, centred (off = raw/ts - 0.5 - tile_idx), so at a
    // tile centre this returns exactly the tile's own vector. Falls back to the
    // plain vector if the model was not fitted. See fit_affine.
    inline void sample_affine(f32 raw_y, f32 raw_x, int tile_size,
                              f32& out_dx, f32& out_dy) const {
        auto cl = [](int v, int hi) { return v < 0 ? 0 : (v >= hi ? hi - 1 : v); };
        const int px = cl((int)std::floor(raw_x / (f32)tile_size), nx);
        const int py = cl((int)std::floor(raw_y / (f32)tile_size), ny);
        const f32 d0x = dx(py, px), d0y = dy(py, px);
        if (!has_affine() || tile_size <= 0) { out_dx = d0x; out_dy = d0y; return; }
        const f32 offx = raw_x / (f32)tile_size - 0.5f - (f32)px;
        const f32 offy = raw_y / (f32)tile_size - 0.5f - (f32)py;
        const f32* J = &affine_jac[((size_t)py * nx + px) * 4];
        out_dx = d0x + J[0] * offx + J[1] * offy;
        out_dy = d0y + J[2] * offx + J[3] * offy;
    }

    // Least-squares fit of the per-tile flow Jacobian over a (2*radius+1)^2
    // window of neighbour tile vectors, keeping the tile's own vector as the
    // intercept. Rotation/yaw/pitch make the flow field locally affine, so J is
    // their first-order signature; a singular window gives J=0 and each element
    // is clamped to +/-jmax so noisy block matches cannot fling pixels.
    inline void fit_affine(int radius = 2, f32 jmax = 2.f) {
        if (ny <= 0 || nx <= 0) { affine_jac.clear(); return; }
        affine_jac.assign((size_t)ny * (size_t)nx * 4, 0.f);
        for (int ty = 0; ty < ny; ++ty) {
            for (int tx = 0; tx < nx; ++tx) {
                const f32 f0x = dx(ty, tx), f0y = dy(ty, tx);
                f32 m00 = 0.f, m01 = 0.f, m11 = 0.f;
                f32 bx0 = 0.f, bx1 = 0.f, by0 = 0.f, by1 = 0.f;
                for (int i = ty - radius; i <= ty + radius; ++i) {
                    if (i < 0 || i >= ny) continue;
                    for (int j = tx - radius; j <= tx + radius; ++j) {
                        if (j < 0 || j >= nx) continue;
                        const f32  dxx = (f32)(j - tx), dyy = (f32)(i - ty);
                        const f32 fx = dx(i, j) - f0x, fy = dy(i, j) - f0y;
                        m00 += dxx * dxx; m01 += dxx * dyy; m11 += dyy * dyy;
                        bx0 += dxx * fx;  bx1 += dyy * fx;
                        by0 += dxx * fy;  by1 += dyy * fy;
                    }
                }
                f32* J = &affine_jac[((size_t)ty * nx + tx) * 4];
                const f32 det = m00 * m11 - m01 * m01;
                if (std::fabs(det) < 1e-6f) { J[0] = J[1] = J[2] = J[3] = 0.f; continue; }
                const f32 inv = 1.f / det;
                auto cl = [&](f32 v) { return v < -jmax ? -jmax : (v > jmax ? jmax : v); };
                J[0] = cl(inv * ( m11 * bx0 - m01 * bx1));
                J[1] = cl(inv * (-m01 * bx0 + m00 * bx1));
                J[2] = cl(inv * ( m11 * by0 - m01 * by1));
                J[3] = cl(inv * (-m01 * by0 + m00 * by1));
            }
        }
    }

    inline uint32_t& aperture(int ty, int tx) { return aperture_limited[(size_t)ty * nx + tx]; }
    inline uint32_t aperture(int ty, int tx) const { return aperture_limited[(size_t)ty * nx + tx]; }
    inline uint32_t& ambiguous(int ty, int tx) { return match_ambiguous[(size_t)ty * nx + tx]; }
    inline uint32_t ambiguous(int ty, int tx) const { return match_ambiguous[(size_t)ty * nx + tx]; }
};

// Per-grey-pixel 2x2 covariance field (steerable kernels): [h, w, 4] = xx,xy,yx,yy.
struct CovField {
    int h = 0;
    int w = 0;
    std::vector<f32> cov;

    CovField() = default;
    CovField(int h_, int w_) : h(h_), w(w_), cov((size_t)h_ * w_ * 4, 0.f) {}

    inline f32* at(int y, int x) { return &cov[((size_t)y * w + x) * 4]; }
    inline const f32* at(int y, int x) const { return &cov[((size_t)y * w + x) * 4]; }
};

// Compact 8-bit single-channel mask (keep weight in [0,1] quantised to 0..255).
// Used by the rcam merge-output-res path so a 48MP robustness mask costs 1 byte/
// pixel (~48MB/frame, the same budget as a 12MP fp32 raw-res mask) instead of 4
// bytes (~195MB/frame, which OOM'd). The merge reads it 1:1 at the output pixel
// and dequantises (v/255). 8 bits is visually lossless for a merge weight, and
// the saved mask is already 8-bit.
struct Mask8 {
    int h = 0;
    int w = 0;
    std::vector<uint8_t> data;             // h*w, row-major
    bool empty() const { return data.empty() || h <= 0 || w <= 0; }
    inline f32 keep(int y, int x) const { return (f32)data[(size_t)y * w + x] * (1.f / 255.f); }
};

enum class GreyMethod { FFT, Decimate };
enum class KernelShape { Iso, Steerable };
enum class SelectionLaw { HardThreshold, Linear };

struct IspParams {
    // Manual trim on top of the automatic exposure, in stops.
    float exposure_ev = 0.0f;
    // Where highlight recovery starts, as a fraction of full scale. 1.0 off.
    //
    // The merge writes the DNG pre-white-balanced, so the WB gains are applied
    // BEFORE the 16-bit ceiling. On this sensor those are R x2.06, G x1.0,
    // B x1.84, so a highlight that clipped evenly in raw arrives with R and B
    // pinned at 1.0 and G far below -- hue 300-312, magenta -- and where only
    // green clipped, the complementary green patches. Measured on a raw clip of
    // 0.55: stored (1.000, 0.550, 1.000), saturation 0.45.
    //
    // Anything above the knee is pulled toward neutral at its own peak, so a
    // blown highlight renders white. The per-channel output curve used to hide
    // this by compressing the largest channel hardest; moving the curve onto
    // luminance was correct but removed that accidental cover.
    float highlight_knee = 0.88f;
    // How much of the local (as opposed to global) tone mapping to apply.
    // 0 disables it and leaves a purely global render.
    float local_strength = 0.75f;
    // Highlight compression and shadow lift, applied to the blurred base only.
    float highlight_rolloff = 0.65f;
    float shadow_lift = 0.28f;
    // Display-space black point, applied after the output curve. The log-space
    // shadow lift raises the whole lower range uniformly, which leaves no true
    // black -- measured p1 sat at 22/255 against a reference of 15 until this
    // was added. Renormalised so display white stays at 1.
    float black_point = 0.065f;
    // Red trim on the camera RGB before the matrix. The measured matrix runs
    // about 6% short on red against the reference renders, which reads as a
    // cool, flat image. Red only: also cutting blue overshot and left B at 92
    // against a reference 98.
    float warmth = 0.05f;
    // How much of the measured camera->sRGB matrix to apply, blended toward
    // identity with the neutral response held constant.
    //
    // This was reduced to 0.60 and then 0.75 while chasing teal blues and brown
    // reds, before the cause was found: the output curve running per channel.
    // With that curve moved onto luminance, hue is stable across this parameter
    // -- probing the full chain, sky blue lands at 214 degrees at 0.75 and 212
    // at 1.0, foliage at 122 and 125 -- and only saturation moves (sky 0.85 to
    // 0.95). So the reduction was never fixing the cast, only draining colour,
    // which is what made the render look flat. Back to the full measured matrix.
    float colour_strength = 1.0f;
    // S-curve in display space, applied to luminance so hue is preserved.
    // Raised for a punchier, more contrasty JPEG (tune on device).
    float contrast = 0.70f;
    // Saturation-dependent boost: muted colours gain, already-saturated ones
    // barely move. This is what separates vibrance from RGB *= k. Raised hard
    // for a much more vibrant look (tune on device; skin_protect guards faces).
    float vibrance = 0.80f;
    // Flat multiplier applied after vibrance.
    float saturation = 1.08f;
    // Re-adds the detail layer above unity for local micro-contrast. Distinct
    // from sharpening: no high-pass, no halos, no noise amplification.
    float local_contrast = 0.20f;
    // Chroma noise reduction, applied to the linear merge before anything else
    // in the render. 0 disables it.
    //
    // Colour noise is structurally the worst channel here and nothing upstream
    // removes it. The merge accumulates each colour from same-colour Bayer
    // samples only, so red and blue get half the samples green does. The camera
    // matrix then amplifies what is left unevenly -- the row norms of
    // kDefaultCamToSrgb are R 1.34, G 0.82, B 0.89 -- leaving red roughly 1.9x
    // noisier than green, which is why the blotching reads as red/magenta. And
    // vibrance is literally a chroma multiplier, so it amplifies it again,
    // hardest in the flat desaturated areas where it shows most.
    //
    // Filtering chroma is close to free perceptually: chroma carries very little
    // detail, which is why every JPEG subsamples it. Luminance is preserved
    // exactly here -- only the colour difference from luma is smoothed -- so
    // this cannot soften the image, only desaturate fine colour detail.
    // 0 = off, and off is the shipped default: it makes the JPEG bit-identical
    // to the render before this stage existed, since isp_denoise_chroma
    // early-returns and never touches the buffer. Raise it to trade fine
    // colour detail for less chroma blotching; measured -73% chroma sigma at
    // 0.75 with luma unchanged to six decimal places.
    float chroma_denoise = 0.0f;
    // Radius of the chroma filter in FULL-RESOLUTION pixels.
    float chroma_denoise_radius = 12.f;
    // Hold saturation and hue in the skin band. Without a face detector this is
    // the cheap substitute, and it is what stops strong tone mapping plus
    // vibrance turning skin orange.
    bool skin_protect = true;
    bool enabled = true;
};

// 2x2 Bayer CFA pattern (indices into {R=0,G=1,B=2}).
struct CFA {
    uint8_t p[2][2] = {{0, 1}, {1, 2}}; // default RGGB
    // How many of the four sites carry this colour. compute_guide averages the
    // sites of each colour into one guide pixel, so this is both that divisor
    // and the factor by which averaging reduces that channel's noise variance.
    // Two greens under any Bayer pattern, one R and one B -- but derived rather
    // than assumed, so the guide and the noise model cannot disagree.
    int count(uint8_t color) const {
        int n = 0;
        for (int i = 0; i < 2; ++i)
            for (int j = 0; j < 2; ++j)
                if (p[i][j] == color) ++n;
        return n;
    }
};

// Full pipeline configuration, mirroring configs/default.yaml.
// The rejection constants of the 6.3 / 8.4 robustness (Settings > Robustness > Robustness Values; tuning keys
// "rcam63_rob_*" / "rcam84_rob_*"). The defaults are RCam's own (masks bit-identical). motion_thresh / unb_thresh are
// multipliers of RCam's 1e-4 thresholds; noise_scale scales the noise LUT of the rejection only (the guide keeps the
// real one); dilate_div divides the dilated sum (6.3: 25 taps / 3, 8.4: (sum - 0.2) / 2).
struct RobValues {
    float cdm_rgb, cdm_green, noise_scale, boost, boost_var, motion_thresh, unb_thresh, unb_scale, unb_offset, dilate_div;
    static constexpr RobValues defaults63() { return {0.15f, 1.5f, 1.0f, 6.0f, 25.0f, 1.0f, 1.0f, 0.2f, 0.45f, 3.0f}; }
    static constexpr RobValues defaults84() { return {0.07f, 0.35f, 1.0f, 6.0f, 25.0f, 1.0f, 1.0f, 0.2f, 0.45f, 2.0f}; }
    // the tuning keys: prefix ("rcam63_rob_" / "rcam84_rob_") + name(i), i = 0 .. kCount - 1 in field order
    static constexpr int kCount = 10;
    static const char *name(int i) {
        static const char *const n[kCount] = {"cdm_rgb", "cdm_green", "noise_scale", "boost", "boost_var",
                                              "motion_thresh", "unb_thresh", "unb_scale", "unb_offset", "dilate_div"};
        return n[i];
    }
    float &at(int i) {
        switch (i) {
            case 0: return cdm_rgb;       case 1: return cdm_green;     case 2: return noise_scale;
            case 3: return boost;         case 4: return boost_var;     case 5: return motion_thresh;
            case 6: return unb_thresh;    case 7: return unb_scale;     case 8: return unb_offset;
            default: return dilate_div;
        }
    }
};

struct Config {
    float scale = 1.0f;
    // HDR mode: route the burst through the vendored HDR+ pipeline
    // (core/hdrplus) instead of the Wronski MFSR pipeline. A different
    // algorithm entirely � align + temporal/spatial merge + exposure-fusion
    // finish. Forces scale = 1 (native 12 MP). The DNG holds the merged linear
    // Bayer mosaic; the JPG holds the HDR+ tone-mapped render. Off = the normal
    // super-resolution path.
    bool hdr_mode = false;
    // Centre-crop the Bayer input by this factor before SR, which is how zoom
    // is realised: at 2.0 a 12 MP sensor frame becomes a 3 MP crop that SR takes
    // back to 12 MP. Continuous rather than integral, so any magnification works
    // on the same principle. 1.0 disables it.
    float input_crop_zoom = 1.f;
    bool  bayer_mode = true;
    GreyMethod grey_method = GreyMethod::FFT;

    // Noise model: sigma^2 = alpha * I + beta   (already scaled for ISO).
    // Raw DNG values, per-channel, before white balance. Indexed by CFA color: 0=R, 1=G, 2=B.
    // Defaults are Pixel-ish fallbacks; overwritten from DNG NoiseProfile (0xC761).
    // Set in load_raw_dng from the DNG tag; NOT averaged, preserves per-channel differences.
    float alpha_dng[3] = {1.80710882e-4f, 1.80710882e-4f, 1.80710882e-4f};
    float beta_dng[3]  = {3.1937599182128e-6f, 3.1937599182128e-6f, 3.1937599182128e-6f};
    bool  has_noise_profile = false;
    // The DNG NoiseProfile exactly as stored: (S, O) doubles per plane, noise_profile_pairs planes (0 = none read).
    // Set beside alpha_dng / beta_dng by both loaders; the Handheld MFSR Merge (core/ssr) uses these exact values.
    int    noise_profile_pairs = 0;
    double noise_profile_raw[8] = {0, 0, 0, 0, 0, 0, 0, 0};

    // The effective noise model, derived rather than stored.
    //
    // Both loaders multiply every Bayer site by wb[c]/wb[G] before anything
    // downstream sees the data, and scaling a signal by g scales the shot term
    // of its variance by g and the read term by g^2. The NoiseProfile in the
    // file describes the sensor before that multiplication, so consuming it
    // unscaled understates the noise on whichever channels the white balance
    // lifts -- typically R and B.
    //
    // This is derived at the point of use, from three fields every decode path
    // already sets, precisely so that no decode path can forget to update it.
    // There are two independent loaders -- load_raw_dng for LibRaw and the
    // ImageIO path in SRBridge.mm for the device -- and a stored copy filled by
    // only one of them silently pinned the device to the fallback constants.
    //
    // The mean is over the three GUIDE channels, and green is not like the
    // other two. compute_guide packs a Bayer quad into RGB by taking R and B
    // from their single sites but averaging the two green ones:
    //
    //     guide.G = 0.5 * (G1 + G2)
    //
    // Averaging two independent samples halves the variance, so the guide's
    // green channel carries half the noise its profile entry describes, while
    // R and B carry all of it:
    //
    //     Var(guide.R) = a'_R*I + b'_R
    //     Var(guide.G) = (a'_G*I + b'_G) / 2
    //     Var(guide.B) = a'_B*I + b'_B
    //
    // apply_noise_model scores all three guide channels against one scalar
    // curve, so that scalar should be the mean of those three variances -- which
    // is the /3 below with green weighted by a half, not an unweighted mean.
    //
    // This diverges from the reference, which weights all three equally. The
    // correction is small (about -10% on alpha and -6% on beta at typical white
    // balance gains) and always in the direction of trusting the data slightly
    // less. Guarded on bayer_mode: a non-Bayer guide is the raw plane itself,
    // with no quad averaging to account for.
    // 460-parity for the noise model. 460-main feeds run_fast_MC a single
    // RGB-averaged (alpha, beta) read straight from the DNG NoiseProfile, with
    // no white-balance scaling and no per-channel green down-weighting, and
    // scores all guide channels against that one curve. true restores that:
    // noise_wb_gain and noise_guide_weight collapse to 1, and the per-channel
    // robustness curves collapse to the single RGB-mean curve. false keeps the
    // port's more-correct WB-scaled, green-weighted, per-channel variant.
    bool noise_model_match_460 = true;
    float noise_wb_gain(int c) const {
        if (noise_model_match_460) return 1.f;   // 460: profile used unscaled
        if (!raw_prewhitened) return 1.f;   // nothing applied yet, profile stands
        if (c < 0 || c > 2) return 1.f;
        const float g = white_balance[c] / white_balance[1];
        return (std::isfinite(g) && g > 0.f) ? g : 1.f;
    }
    // Per-guide-channel variance weight: the reciprocal of how many Bayer sites
    // compute_guide averaged into that channel. Two greens gives 1/2, single R
    // and B give 1. Read from the CFA rather than hardcoded, so it tracks
    // whatever the guide actually did.
    float noise_guide_weight(int c) const {
        if (noise_model_match_460) return 1.f;   // 460: equal weight all channels
        if (!bayer_mode || c < 0 || c > 2) return 1.f;
        const int n = cfa.count((uint8_t)c);
        return (n > 0) ? 1.f / (float)n : 1.f;
    }
    float noise_alpha() const {
        float s = 0.f;
        for (int c = 0; c < 3; ++c)
            s += alpha_dng[c] * noise_wb_gain(c) * noise_guide_weight(c);
        return s / 3.f;
    }
    float noise_beta() const {
        float s = 0.f;
        for (int c = 0; c < 3; ++c) {
            const float g = noise_wb_gain(c);
            s += beta_dng[c] * g * g * noise_guide_weight(c);
        }
        return s / 3.f;
    }
    // Per-channel counterparts of the above, undivided by 3 and not summed
    // across channels. compute_robustness's Monte Carlo curve (apply_noise_
    // model) scores each guide channel against its own brightness; feeding
    // that a curve built from the cross-channel mean of R/G/B mixes their
    // (generally different, especially post-white-balance) noise
    // characteristics into one shared answer. These let each channel build
    // and look up its own curve instead. noise_alpha()/noise_beta() stay as
    // they are for the callers that genuinely want one representative
    // scalar for the whole (single-channel) grey image -- kernel estimation
    // (kernels.cpp apply_gat) and SNR auto-tuning.
    float noise_alpha_ch(int c) const {
        if (c < 0 || c > 2) return 0.f;
        return alpha_dng[c] * noise_wb_gain(c) * noise_guide_weight(c);
    }
    float noise_beta_ch(int c) const {
        if (c < 0 || c > 2) return 0.f;
        const float g = noise_wb_gain(c);
        return beta_dng[c] * g * g * noise_guide_weight(c);
    }
    // Debug: zero the noise model as read by the ROBUSTNESS MASK only. With
    // it on, apply_noise_model's sigma_t and d_t collapse to 0 for every
    // brightness bin, so sigma_sq = measured variance unfloored and the
    // Wiener shrink becomes d_p^2/(d_p^2+0) = 1 -- R is scored from the raw
    // measured local variance and the raw (unshrunk) pixel difference,
    // isolating whether a tile's d^2 reads small because the noise model
    // forgave it or because the content genuinely is that flat/self-similar.
    //
    // Deliberately NOT routed through make_noise_curves(cfg): that builder is
    // shared with SNR auto-tuning (noise_std_at_brightness) and gating it
    // there silently changed the alignment tile size 16 -> 32 and the four
    // SNR-lerped merge constants, confounding the probe -- measured on the
    // ok/ burst when this toggle first existed. Kernel estimation's GAT and
    // SNR tuning keep reading the ungated accessors above; only the mask's
    // own curve builds and noise floors read these.
    bool debug_noise_model_disabled = false;
    // Robustness-mask noise accessors: WB-SCALED per channel (eca686c's
    // convention), matching a guide built from the WB-multiplied, unclipped
    // raw. Under a per-channel gain g the noise law transforms exactly as
    // alpha' = g*alpha, beta' = g^2*beta, and the guide-quad weight stays
    // (green averages two samples). Gated by debug_noise_model_disabled;
    // GAT/SNR read the ungated noise_alpha()/noise_beta().
    //
    // Known, accepted imprecision of this space: the Monte-Carlo curves
    // model sensor clipping at brightness 1.0, but WB'd red/blue clip at
    // roughly their gain (>1), so the rolloff near the white point applies
    // at the wrong brightness for those channels. The sensor-space
    // alternative was measured on the ok/ burst and reverted by explicit
    // choice.
    // Every consumer of the mask's noise model reads these -- the Monte Carlo
    // curves, the mask kernels, the high-frequency loss map, CPU and Metal
    // alike -- so the FFT guide's filtered-noise correction is applied here
    // once instead of at each site.
    float fft_guide_noise_energy() const {
        return robustness_fft_guide_active()
            ? ((robustness_fft_guide_noise_energy > 0.f)
                   ? robustness_fft_guide_noise_energy : 1.f)
            : 1.f;
    }
    float noise_alpha_robustness() const {
        return debug_noise_model_disabled ? 0.f
                                          : noise_alpha() * fft_guide_noise_energy();
    }
    float noise_beta_robustness() const {
        return debug_noise_model_disabled ? 0.f
                                         : noise_beta() * fft_guide_noise_energy();
    }
    float noise_alpha_ch_robustness(int c) const {
        if (debug_noise_model_disabled) return 0.f;
        // 460: every guide channel scores against the one RGB-mean curve.
        if (noise_model_match_460) return noise_alpha_robustness();
        return noise_alpha_ch(c);
    }
    float noise_beta_ch_robustness(int c) const {
        if (debug_noise_model_disabled) return 0.f;
        if (noise_model_match_460) return noise_beta_robustness();
        return noise_beta_ch(c);
    }
    // Debug parity switch: ignore the camera/DNG NoiseProfile and use the
    // Pixel 4a model from the Python data/README, scaled by ISO. Robustness
    // curves use the bundled 460-main Pixel 4a .npy tables at the rounded ISO.

    // Alignment (coarse-to-fine handled internally).
    std::vector<int> bm_factors      = {1, 2, 4, 4};
    std::vector<int> bm_tile_sizes   = {16, 16, 16, 8}; // filled by SNR when tile_size=SNR_based
    std::vector<f32> bm_tile_size_factors = {1.f, 1.f, 1.f, 0.5f};
    // Finest level raised from 1 to 2.
    //
    // The align_ica_per_level comment below works out the budget: with factors
    // {1,2,4,4} the flow arriving at a level carries up to 0.5*factor of
    // residual, so levels 2 and 1 receive 2px against a radius of 4 and have
    // slack, while level 0 received 1px against a radius of 1 and had none.
    //
    // Measured on the ok/ burst -- repetitive straight-line structure, the
    // adverse case for this parameter -- comparing 0728 against 0727:
    //
    //   finest radius                    1        2        3        4
    //   adjacent tiles differing >4px    19.8%    22.2%    25.1%    28.0%
    //   tiles with M >= 8px              30.0%    31.8%    33.8%    35.3%
    //   mean R in the 8-32 M band        0.734    0.737    0.751    0.757
    //   candidates evaluated per tile    9        25       49       81
    //
    // Monotonic in the wrong direction on that scene: a wider window does not
    // only find better matches, it finds more near-ties, and on a repeating
    // pattern the minimum among near-ties is close to arbitrary. The paper's
    // small finest radius acts as a regularizer, holding level 0 near what the
    // coarser levels agreed on. Content with genuine fine-scale motion and no
    // repetition was never tested and may prefer the wider window.
    //
    // Also sets the ICA step clamp, which bounds one iteration to the level's
    // search radius -- so this is 3px at the finest level.
    // 460-parity: finest-level radius is 1, not 3. 460's reference uses
    // [1,4,4,4]; a wider finest window finds more near-ties on repeating
    // structure. The regularizer rationale above is why the port had widened it
    // to 3, but exact 460 alignment parity requires 1.
    std::vector<int> bm_search_radii = {1, 4, 4, 4};
    std::vector<std::string> bm_metrics = {"L1", "L2", "L2", "L2"};

    // User-adjustable offset applied ONLY to the coarsest pyramid level's block-match
    // search radius (the largest-motion level). Range [-5, +5]; 0 = ship default. The
    // coarsest radius bounds how far a tile can move between frames at the top of the
    // pyramid -- raise it to catch bigger inter-frame motion (handheld drift, moving
    // subjects), lower it to tighten the window on near-still bursts (fewer false
    // matches on repeating structure). The effective radius is clamped to >= 1.
    // Applied in search_radius_for_level so the CPU and Metal paths stay identical.
    int coarsest_search_radius_delta = 0;
    // Fix the coarsest level's search radius at exactly 4 (a +-4 px window, 9x9
    // offsets), ignoring coarsest_search_radius_delta. Off = 4 + the offset.
    bool coarsest_search_radius_fixed4 = false;

    // Settings "Use Neural Flow" toggle. When true, pipeline_paths.cpp routes
    // alignment through the bundled PWCNet Core ML model (neural_flow.h)
    // instead of align()'s block-matching pyramid, then re-uses the exact
    // same flow_to_raw_tile_grid-derived path into compute_robustness/merge
    // -- only the source of the flow field changes, not anything downstream
    // of it. Falls back to the classical path per-frame if neural_flow_
    // available() is false (model missing/failed to load) or the guide
    // image isn't the fixed size the bundled model was converted for.

    int  ica_n_iter = 3;
    // Run ICA after block matching on EVERY pyramid level, not only the finest.
    //
    // The reference implementation (alignment.py, align_lvl) does block matching
    // then align_lvl_ica at each level. This port refined only once, at the
    // finest, so every coarse level emits integer-only flow with up to half a
    // pixel of residual, which upscale_flow then multiplies by the upsampling
    // factor.
    //
    // That amplification is not unchecked -- each level re-searches, so it only
    // matters if the arriving error exceeds that level's search radius. With
    // factors {1,2,4,4} and radii {1,4,4,4} the arriving error is 0.5*factor:
    // 2px into levels 2 and 1 against a radius of 4, comfortable; but 1px into
    // level 0 against a radius of 1. The finest level runs with exactly zero
    // slack, so anything else that adds error -- aliasing from the box-filter
    // decimation, motion varying inside a tile, the multi-hypothesis step
    // taking a neighbour's vector -- lands outside what it can recover.
    //
    // Refining per level makes what arrives sub-pixel and restores that margin.
    // It also hands the finest-level ICA a far better starting point, which
    // matters because ICA is a local gradient method with a finite basin of
    // attraction. It does NOT improve final sub-pixel precision in raw terms:
    // the last refinement still happens on a half-resolution grey.
    //
    // Restricted to the decimate grey. It is half raw resolution, so both the
    // accumulated error and that +/-1 budget are twice as coarse in scene terms
    // as on the full-res FFT grey -- and keeping FFT on the single finest-level
    // refinement leaves its output bit-identical to before.

    // Extend per-level ICA to the full-res FFT grey as well.
    //
    // The restriction above was for bit-compatibility, not for any technical
    // reason, and it leaves the FFT path in the worse of the two positions:
    // levels 3..1 emit integer-only flow, level 1 runs at half scale so its
    // residual is up to 0.5px there, upscale_flow multiplies that by 2, and
    // exactly 1.0px arrives at a finest level whose search radius is 1. The
    // budget is spent before level 0 begins, so anything else that adds error
    // -- upscale_flow_460 taking a neighbour's vector, aliasing from the
    // decimation, motion varying inside a tile -- lands outside +/-1 and is
    // never corrected. That is what a tile-shaped displacement in the output
    // looks like.
    //
    // Costs memory rather than time: the reference gradient/Hessian cache goes
    // resident for the burst, and the FFT grey has 4x the pixels of the
    // decimate grey, so roughly +120MB at 12MP. It saves compute, since those
    // gradients are currently rebuilt per frame.

    // Match the alignment stage to Handheld-Multi-Frame-Super-Resolution-1.4
    // exactly, in the three places the port (a 460-main derivative) diverges
    // from 1.4:
    //   1. finest-level block-match search radius -> 1 (1.4 ships [1,4,4,4];
    //      the port defaults the finest to 3). See search_radius_for_level().
    //   2. inter-level flow upscaling -> a plain bilinear resize of the flow
    //      field (1.4 upscale_lvl = F.interpolate(mode="bilinear") *
    //      upsample_factor, zero-padded) instead of the 460 three-candidate
    //      re-match. See upscale_flow_bilinear_14() / align_upscale_flow_bilinear.
    //   3. per-level ICA on the FFT grey (1.4 runs ICA at every pyramid level;
    //      the port's FFT path runs it once at the finest). Folded into
    //      ica_every_level()/ica_per_level_coarse_only() below, so it reuses the
    //      memory-safe coarse-only cache path already built for the FFT grey.
    // Gated + reversible; off by default keeps the 460-derived behaviour so any
    // regression is one flag flip away from being ruled out. Bit-identity with
    // 1.4 is still not reachable (different FFT + GPU/CPU float order upstream);
    // this makes the ALGORITHM identical, which is what the flow diff was.
    bool align_match_14 = false;

    // How a coarse level's flow seeds the next finer one.
    //
    // TRUE (default): the paper's content-aware upsample. For each fine tile,
    // take the three coarse candidates -- the nearest coarse tile plus the
    // next-nearest in each dimension -- warp the reference patch by each, and
    // keep whichever gives the smallest L1 residual against the moving frame.
    // No vector is invented; every candidate was measured at the coarse level
    // and is then re-verified against the actual image content.
    //
    // FALSE: bilinear resize of the flow field, no image content consulted.
    //
    // The difference is entirely at motion discontinuities. Bilinear averages
    // across them and produces a vector wrong for BOTH sides -- the classic
    // smear. The candidate form keeps the discontinuity, because it can only
    // return a vector one side actually measured. Bilinear is smoother where
    // the motion genuinely is smooth, but this is a SEED: block matching then
    // searches +-3..4 px around it, so a seed that is wrong by more than the
    // radius can never be recovered, and correctness beats smoothness.
    //
    // This flag alone decides the upsampler. It used to be ANDed with
    // !align_match_14, which made it dead on the device: align_match_14 is false
    // here but TRUE in Sources/CameraModel.swift, and the Swift value is what
    // SRBridge pushes into Config, so the toggle read "on" and bilinear kept
    // running. align_match_14 keeps its other two effects -- the level-0 search
    // radius and the per-level ICA policy below -- and no longer silently owns a
    // third.
    bool flow_upsample_candidates = true;
    bool use_candidate_flow_upsample() const { return flow_upsample_candidates; }

    // Sub-pixel block matching (HDR+, Hasinoff et al. 2016 supplement): after a
    // level's integer search, fit a least-squares quadratic to the 3x3 L2 cost
    // neighbourhood around the chosen shift and move to its analytic minimum
    // (positive-definite Hessian required, offset clamped to +-1, L2 levels only
    // -- a parabola on a piecewise-linear L1 surface is biased). 460-main removed
    // this step because final ICA supersedes it at the finest level; the value
    // here is BETWEEN levels, where each level's +-0.5 px quantisation is
    // multiplied by the upsample factor before the next level must absorb it.
    // Runs as a separate refine pass after each level's block match, identical
    // math on the CPU and Metal aligners. Off by default.
    bool bm_subpixel_enabled = false;

    // Fresh per-level Lucas-Kanade refinement (independent implementation, not
    // the 1.4 ica_every_level path): after EVERY pyramid level's block match,
    // refine each tile's translation by inverse-compositional Gauss-Newton
    // against that level's pixels -- normalized central-difference template
    // gradients, Levenberg-damped 2x2 solve, per-iteration step clamp, and a
    // per-tile SSD accept gate so no tile leaves worse than its seed. The point
    // is BETWEEN levels: each level's residual error is multiplied by the
    // upsample factor on the way down, so polishing to sub-pixel before the
    // upscale keeps every finer search inside its radius and the final ICA
    // inside its basin. The finest-level production ICA still runs afterwards.
    // Off by default.
    bool lk_every_level_enabled = false;

    // Half-tile final refinement: after registration is finished, subdivide the
    // raw-grid flow 2x2 (each tile -> four children), seed every child from the
    // per-tile AFFINE model at the child's own centre (so rotation/zoom carries
    // over exactly, not a plain parent copy), carry the PARENT-measured flow
    // statistics (motion prior, match ambiguity, aperture flag) and the halved
    // Jacobian to the children, then polish each child with the gated LK.
    // Robustness and the merge then index the flow at half the tile size. The
    // point is motion DISCONTINUITIES (subject/depth boundaries) that one model
    // per 16px tile cannot follow; for smooth camera motion the affine model
    // already carries the field exactly, so children revert to it where 8px of
    // evidence cannot beat it. Off by default.
    bool halftile_refine_enabled = false;
    // TARGET tile size (raw px) for the refined flow. 0 => one level (ts/2, the
    // original behaviour). A positive value (e.g. 4 or 8) is an ABSOLUTE target:
    // the subdivision is chained until the tile reaches it, computed from the
    // ACTUAL alignment tile size at run time -- so "ts=4" is ts=4 whether the
    // block-match tile is 16 (2 levels), 32 (3) or 64 (4), and it works with
    // Auto (the SNR-chosen size, unknown to the UI). Refines to a finer tile
    // LATTICE at full resolution -- follows within-tile rotation WITHOUT the
    // interpolated waviness of a dense per-pixel field. The LK polish runs at
    // each level while the child tile stays >= 6 grey px (>=8px levels are
    // pixel-refined; a 4px level carries that refined motion + the affine
    // gradient, LK skipped there). Capped at 4 levels. The merge/mask index the
    // flow at the reached tile size.
    int  halftile_refine_target_ts = 0;

    // Per-tile local affine motion model. When on, the finalized flow field is
    // fitted to a per-tile affine (FlowField::fit_affine) and the merge and
    // robustness sample the per-pixel affine displacement (FlowField::
    // sample_affine) instead of one constant vector per tile. Models rotation /
    // yaw / pitch / smooth parallax within a tile; genuine motion discontinuities
    // (occlusion, moving-object edges) still fall to the robustness mask. OFF by
    // default: not part of the 460-main algorithm, purely additive.
    bool affine_flow_enabled = false;

    // Dense per-pixel optical flow (dense_lk_refine). When on, the finalized
    // tile/affine flow seeds a windowed inverse-compositional Lucas-Kanade that
    // produces one displacement per grey pixel, and the merge/robustness sample
    // it (FlowField::sample_dense) instead of the tile vector. The finest motion
    // representation: it follows motion that varies continuously within a tile
    // down to the pixel, where the per-tile and even half-tile models cannot.
    // Eigenvalue-gated per pixel so flat/aperture regions keep the seed rather
    // than drifting on noise. OFF by default. Consumed by BOTH the CPU and the
    // Metal (on-device) merge + robustness: the per-pixel field is uploaded
    // fp16 per frame (build 106), with a resident-memory cap that falls back to
    // the tile flow for any frame that would exceed it.
    bool  dense_flow_enabled = false;
    int   dense_flow_iters = 5;        // Lucas-Kanade iterations
    // The dense solve runs on a grey DOWNSAMPLED by this factor (not the full
    // FFT grey). At full res the per-pixel solve's ~15 working planes are ~16x
    // the grey (~780MB at 12MP), so the memory guard in pipeline_paths skips it
    // on device and the merge silently falls back to the tile flow -- "dense on"
    // then does nothing. 2 cuts the working set ~4x (~200MB) so it actually
    // runs, and the field is stored at that resolution (one vector per 2x2 grey
    // block -- the "ts2" density). The full-res FFT grey still drives block
    // match / affine / mask / merge; only the dense solve is coarsened. No Metal
    // change: dense_sx/sy carry the scale, so sample_dense (host + shader)
    // interpolates it. 1 = full-res (heavy; likely skipped on device).
    int   dense_flow_downsample = 2;
    // Analysis-window half-size, in DOWNSAMPLED grey pixels. 4 => a 9x9 window
    // on the 1/2 grey = ~18 raw px -- enough texture for a reliable solve
    // (a 5px full-res window was too aperture-limited; it locked onto the wrong
    // period in repetitive texture). Nearly free: separable running box sums.
    // Effective raw window ~= (2*radius+1) * dense_flow_downsample.
    int   dense_flow_radius = 4;
    float dense_flow_step_max = 1.0f;  // per-iteration displacement clamp, grey px
    float dense_flow_eig_floor = 4.0f; // min structure-tensor eigenvalue (noise units) to update a direction
    float dense_flow_max_dev = 2.0f;   // max |dense - seed| per axis, grey px (local-refinement bound)
    bool  dense_flow_median = true;    // 3x3 median regularization between iterations

    // Feature-metric alignment refinement (feat_metric.cpp). A tiny learned CNN
    // (core/feat_metric_weights.h, 956 params) maps the reference/comparison grey
    // to FM_NF feature planes; a per-tile AFFINE Lucas-Kanade then refines the
    // flow ON THOSE FEATURES, seeded from the finalized tile/affine flow, and
    // writes a per-pixel dense field (FlowField::dense, like dense_lk_refine).
    // Scene-aware features cut alignment error on handheld/parallax/repetitive
    // content where intensity LK cannot (measured +16..37% endpoint over
    // classical on held-out real bursts); the affine model keeps rotation from
    // regressing. Runs on the HOST (memory-guarded + downsample-aware at the call
    // site like dense). Off by default; an alternative dense-flow source (if both
    // dense_flow_enabled and this are on, whichever runs last wins -- this does).
    bool  feat_metric_refine_enabled = false;
    int   feat_metric_iters = 6;        // per-tile LK iterations (training used 6)
    int   feat_metric_downsample = 2;   // run on 1/N grey (memory, like dense_flow_downsample)
    bool  feat_metric_accept_gate = true; // per-tile SSD accept vs seed (false only for parity tests)

    // Half-res decimate alignment + dense per-pixel flow (one toggle). When on,
    // the bridge sets grey_method = Decimate so alignment runs on the half-res
    // Bayer-decimate grey (block match + tile ICA), then dense_lk_refine refines
    // the PLAIN block-match tile vectors (no affine) to one vector per grey pixel
    // with 3 LK iterations (windowed, noise-aware conditioning, bounded to seed,
    // accept-gated). The merge/robustness sample flow.dense via sample_dense.
    // Off by default; an explicit alternative to the full-res FFT aligner.
    bool  decimate_dense_align_enabled = false;

    // Global homography warp-then-refine for large camera roll / global
    // perspective. Estimates one homography between the reference and each
    // comparison grey, warps the comparison into the reference frame before
    // align() (so the per-tile match only cleans up a small residual), and the
    // merge/robustness compose it back at sample time. OFF by default; does not
    // model parallax or moving objects. See core/global_homography.h.
    bool global_homography_enabled = false;

    // ImageStackAlignator-style global pre-alignment (FFT phase-correlation
    // rotation+shift scan, core/isa_prealign.*), upgraded to a sub-pixel RIGID
    // (rotation+translation) Lucas-Kanade refine (refine_global_rigid_seed).
    // Estimates one global transform per comparison frame, WARPS the comparison
    // grey into the reference before align(), and composes it back via global_h
    // at merge/robustness sample time (same infra as global_homography). OFF by
    // default.
    bool  isa_prealign_enabled = false;
    float isa_prealign_rot_range_deg = 3.0f;   // rotation search half-range (+/- deg)
    float isa_prealign_rot_incr_deg  = 0.2f;   // rotation search increment (deg)
    int   isa_prealign_fft_max_dim   = 256;    // FFT content cap; N = next_pow2(2*cap)
    int   isa_prealign_refine_dim    = 384;    // finest resolution of the rigid LK refine

    // Gyro-seeded global pre-alignment (IMU sensor fusion). The capture layer
    // integrates the gyroscope between each comparison frame's and the reference
    // frame's timestamps, and converts the inter-frame camera rotation to an
    // IMAGE-PLANE rigid seed -- roll about the optical axis -> image rotation
    // (rad); pitch/yaw -> image shift (focal_px * angle), expressed in GREY
    // pixels. These are stored per burst frame as {dx, dy, rot, valid} in
    // gyro_seed and indexed by the ABSOLUTE frame index. When a valid seed exists
    // it REPLACES the ISA FFT angle scan as the coarse global pre-align seed: the
    // gyro is scene-independent, so it works where image estimation fails
    // (textureless, dominant moving subject, motion blur) and handles arbitrarily
    // large/fast rotation with no basin problem. The existing rigid LK refine
    // (refine_global_rigid_seed) then polishes it against the image, and -- since
    // it reverts non-improving iterations -- is the built-in consistency gate:
    // the result can only improve on the gyro seed, never drift away from it.
    // Default off; an empty gyro_seed means no IMU data (falls back to the scan).
    bool  gyro_prealign_enabled = false;
    std::vector<f32> gyro_seed;   // 4 floats per frame: dx, dy, rot_rad, valid(0|1)

    // Reads the gyro rigid seed for a frame, or false if absent/invalid.
    bool gyro_seed_for(int frame_index, f32& dx, f32& dy, f32& rot) const {
        if (!gyro_prealign_enabled || frame_index < 0) return false;
        const size_t o = (size_t)frame_index * 4u;
        if (o + 4u > gyro_seed.size()) return false;
        if (gyro_seed[o + 3u] == 0.f) return false;   // valid flag clear
        dx = gyro_seed[o + 0u]; dy = gyro_seed[o + 1u]; rot = gyro_seed[o + 2u];
        return true;
    }

    // Block-match search radius for a pyramid level, fine (0) to coarse.
    // Single source of truth for both align.cpp and metal_gpu.mm so the 1.4
    // finest-radius override lands on the CPU and the device identically.
    int search_radius_for_level(int lvl) const {
        int r = (lvl >= 0 && lvl < (int)bm_search_radii.size())
                    ? bm_search_radii[(size_t)lvl] : 2;
        if (align_match_14 && lvl == 0) r = 1; // 1.4 ships [1,4,4,4]
        // Coarsest level (largest index the radii vector addresses): apply the
        // user offset, clamped to [-5,+5], and keep the final radius >= 1.
        if (!bm_search_radii.empty() && lvl == (int)bm_search_radii.size() - 1) {
            if (coarsest_search_radius_fixed4) return 4;
            int d = coarsest_search_radius_delta;
            if (d < -5) d = -5; else if (d > 5) d = 5;
            r += d;
            if (r < 1) r = 1;
        }
        return r;
    }

    // True when ICA should run on every pyramid level rather than only the
    // finest.
    bool ica_every_level() const {
        return grey_method == GreyMethod::Decimate || align_match_14;
    }

    // On the FFT grey, run per-level ICA on the COARSE levels only and leave
    // the finest to the single pass that already exists.
    //
    // The per-level cache holds ref + gradx + grady as full-resolution float
    // buffers for each level. On the decimate grey that is about 180MB across
    // four levels at 48MP; on the FFT grey, which has four times the pixels,
    // level 0 alone is about 576MB and the set is about 730MB. Allocation then
    // fails, prep_level_ica_gpu returns false, align_metal returns false, and
    // pipeline_paths skips the frame -- every frame, so nothing merges at all.
    //
    // Skipping level 0 in the loop costs nothing, because the finest level is
    // refined either way: the existing single pass allocates those same
    // buffers. Levels 1..3 add only about a quarter of full resolution, and
    // they are where the benefit is -- integer-only flow originates on the
    // coarse levels, and that is what arrives at level 0 with its budget spent.
    bool ica_per_level_coarse_only() const {
        return align_match_14 && grey_method == GreyMethod::FFT;
    }

    // How many RAW pixels one alignment-grey pixel spans. The FFT grey is
    // full resolution (1); the decimate grey averages each Bayer quad, so it
    // is half resolution (2).
    //
    // bm_tile_sizes is defined in RAW pixels -- that is what the UI shows and
    // what robustness/merge index the flow field with. Block matching runs on
    // the grey, so it must divide by this to get the tile size in grey pixels.
    // Without that division a "16" tile is 16 grey px = 32 raw px on the
    // decimate path and 16 raw px on FFT: the same setting meaning two
    // different physical extents, and flow blocks twice the requested size.
    int alignment_grey_scale() const {
        return (bayer_mode && grey_method == GreyMethod::Decimate) ? 2 : 1;
    }
    // bm_tile_sizes[lvl] converted from raw pixels into alignment-grey
    // pixels. Floored at 8: the Metal block-matching kernels are specialised
    // for 8/16/32/64 and 4 would fall off that path.
    int grey_tile_size(int raw_tile_size) const {
        const int s = alignment_grey_scale();
        return (s <= 1) ? raw_tile_size : std::max(8, raw_tile_size / s);
    }
    int  alignment_tile_size = 0; // 0 = SNR auto; otherwise force 8/16/32/64.
    // Per-frame flow-grid offset for this app's alignment, as RCam 8.4 does (core/grid_offset.h): every
    // comparison frame's tile grid starts at a different place (RCam's offset tables as a fraction of the tile, so 16 px
    // tiles get RCam's exact raw-px offsets and 8 / 32 / 64 the same fraction of their tile), so the steps a
    // tile's motion vector leaves at tile borders average out instead of stacking into a visible break. The reference
    // and comparison greys are shifted by the frame's offset before align(); the flow carries it (FlowField::tile_off)
    // and the merge and both robustness paths read the flow through it. Needs the full-resolution FFT grey (any
    // alignment tile size); switches itself off when another flow reader is on (grid_offset_supported in
    // pipeline_paths.cpp).
    bool align_grid_offset_enabled = true;
    // Off: alignment matches d5215ec, which had no thumbnail pre-alignment pass.
    // With this false the plan stays empty, so every frame enters align() with a
    // zero initial transform and frame 0 stays the reference.
    bool global_prealignment_enabled = false;
    // Global homography warp-then-refine: estimate one 3x3 homography between
    // the reference and comparison greys, WARP the comparison grey into the
    // reference frame (removing global roll/scale/perspective), run the
    // existing per-tile block-match/ICA on the warped grey for residual
    // translation, then compose H back so the merge samples the original raw.
    // Independent of global_prealignment_enabled; supersedes it when on.
    // Off by default: it is the only thing that forces the pre-alignment pass
    // to decode every frame up front, and with it off the transform is computed
    // in the analysis loop from the buffer already decoded there -- the stage
    // goes from a separate decode pass to roughly the cost of one thumbnail per
    // frame. See prealign_use_decoded_frames.
    //
    // What it gives up: the merge base is frame 0 rather than the frame nearest
    // the midpoint of the burst's travel. The global transforms, the rotation,
    // the flow initialisation and the aperture-problem benefit are all
    // unaffected -- with frame 0 as reference from_reference[k] reduces to
    // to_first[k] identically, so the prior is the same value, measured
    // directly instead of composed.
    bool global_prealignment_choose_reference = false;
    float global_prealignment_rotation_range_deg = 0.0f;
    float global_prealignment_rotation_step_deg = 0.25f;
    int   global_prealignment_max_shift = 24;       // thumbnail pixels
    int   global_prealignment_thumb_max_dim = 320;
    // How many frames the pre-alignment pass decodes concurrently.
    //
    // That pass is a decode loop and nothing else: measured at 12MP the decode
    // is 750ms per frame, the thumbnail 7ms, and the NCC search itself is below
    // the timer's resolution. Overlapping the decodes is the only lever, and it
    // cannot change the result -- the iterations share nothing and the estimate
    // is deterministic.
    //
    // A decoded 12MP frame is 48MB, so 3 in flight is ~150MB. Raise it only if
    // the device has headroom; 1 restores the serial loop exactly.
    int   prealign_decode_concurrency = 3;
    // Take the pre-alignment transform from the frame the analysis loop has
    // already decoded, instead of running a separate pass that decodes every
    // frame again purely to build a 320px thumbnail.
    //
    // Measured at 12MP: that pass is 750ms of decode per frame against 7ms of
    // thumbnail and an NCC search below the timer's resolution, so it is a
    // decode loop and nothing else. Integrated, an 8-frame burst spends ~52ms
    // instead of ~3900ms and the stage stops existing as a separate step.
    //
    // Requires global_prealignment_choose_reference to be off, because picking
    // the reference needs every frame's transform before the loop starts. With
    // it off the reference is frame 0, and from_reference[k] reduces to
    // to_first[k] exactly, so the inline result is identical to the pass it
    // replaces -- same two thumbnails, same search, only computed later.
    bool  prealign_use_decoded_frames = true;

    // Robustness (Eq. 5: R = s·exp(-d²/σ²) - t). Match configs/default.yaml.
    bool  robustness_enabled = true;
    bool  robustness_save_mask = true;
    // Structure map (core/structure_map.h): per frame, reference included, write a
    // colour structure-tensor map beside the DNG (<stem>_structure_fNN[_ref].ppm; the
    // app saves them to Photos). Hue = edge orientation, saturation = coherence,
    // brightness = strength (burst-wide scale from the reference). Off by default.
    bool  structure_map_save = false;
    float structure_map_sigma = 1.5f;   // tensor integration scale, half-res px
    // ISA-style PER-CHANNEL robustness: a separate weight per R/G/B channel
    // (clamp(s*exp(-d_c^2/sigma_c^2)-t)) instead of the Wronski Eq.6 single
    // channel-summed weight. Each output channel is then merged with its own
    // weight. OFF by default: it can introduce colour fringing (one channel
    // rejected while another is kept), which is exactly why the paper collapses
    // the channels via the L2 norm. CPU path honours it; the Metal (device)
    // robustness/merge path does not yet (see rob_make_mask / the merge kernel).
    bool  robustness_per_channel = false;

    // Perceptual-space robustness (reworked mask). The sensor is Poisson-Gaussian
    // (var = alpha*x + beta), and the human eye is near-logarithmic, so a fixed
    // colour difference in LINEAR space is neither a fixed amount of noise nor a
    // fixed amount of perceived error -- a misalignment that is glaring in the
    // shadows produces a tiny linear d and slips under the mask, while a harmless
    // highlight difference produces a large linear d and is over-rejected. The
    // square root is the variance-stabilising transform for this sensor model AND
    // a good perceptual curve, so computing the local std and the colour distance
    // on g = sqrt(max(x,0)) fixes both at once: one threshold then means one
    // perceptual / one-sigma error everywhere. When on, the guide is transformed
    // to sqrt space before the local statistics, and the mask's noise term is the
    // matching sqrt-space variance (delta method for y=sqrt(x): var(y) =
    // var(x)/(4x) = (alpha*x+beta)/(4x), x reconstructed as the square of the
    // sqrt-space local mean). Distinct from the 1.4 robustness_guide_sqrt path,
    // which indexes the LINEAR noise curve by mean^2 and omits that 1/(4x)
    // Jacobian. Off by default; changes which pixels merge -- measure.
    bool  robustness_perceptual_sqrt = false;

    // Debug: split the accumulated mask by which motion prior each pixel used,
    // writing _robustness_s1.pgm and _robustness_s2.pgm alongside the combined
    // one. s1 is the strict prior, applied where the flow field varies sharply
    // (the r_Mt test) or the tile is aperture-limited; s2 is the permissive
    // default. The two split masks sum exactly to the combined mask.
    //
    // Off by default: it costs one extra full-resolution float buffer per
    // comparison frame while the mask is being built.

    float r_t  = 0.12f;
    float r_s1 = 2.0f;
    float r_s2 = 12.0f;
    // M (Wronski et al. Eq. 7): max-minus-min flow displacement over a 3x3
    // tile neighbourhood, literal raw span -- no detrending. A rigid rotation
    // by theta has a flow gradient of exactly theta everywhere, so M comes out
    // uniform across the whole frame under rotation alone (measured 0.790 at 1
    // degree, 1.580 at 2, on a 12MP geometry with tile 16), which is worth
    // knowing when tuning r_Mt against a rotating handheld burst -- a burst
    // that rotates by more than ~1 degree pushes the whole frame onto the
    // strict prior s1 regardless of whether any tile is actually misaligned.
    float r_Mt = 0.8f;

    // Algorithm 6 as the IPOL article reads it: R is allocated as
    // Zeros(H,W) -- RAW resolution -- and gets there by Dodgson-quadratic
    // upscaling the guide-resolution (H/2,W/2) local statistics, warping
    // the comparison frame's stats by the flow in the process, THEN
    // computing d^2/sigma^2/R per raw pixel, and only then applying the
    // 5x5 local-min (so the min spans 5x5 RAW px, not 5x5 guide px = 10x10
    // raw). This port has always computed d/sigma/R directly at guide
    // resolution instead (matching Wronski's own text and the 460-main
    // reference; the IPOL/python-p reference implements the upscale via
    // cuda_uspcale_dogson). The upscale itself already existed here
    // (robustness.cpp's upscale_warp_stats / the Metal rob_dogson kernel)
    // but was never wired into compute_robustness -- this toggle wires it
    // in. The statistics stay guide-resolution either way; only where the
    // ratio is EVALUATED and where the local-min RUNS changes.
    //
    // Restricted to grey_method == Decimate: that path's flow field is
    // already the coarser of the two, so the guide-resolution mask on top
    // compounds two sources of lost precision; FFT's flow already carries
    // native raw-tile-grid granularity, so the case for this is weaker
    // there.
    //
    // Off by default: ~4x the pixel count for R and the new upscale
    // buffers, and merge.cpp's R-sampling coordinate math has to know
    // which resolution R actually is this run (it reads it off the mask's
    // own dimensions rather than trusting this flag, because this path
    // silently falls back to guide resolution when the hires ref stats
    // are missing).
    // Replace the analytic robustness mask (Wronski Eq. 5-9) with the learned
    // one in robustness_nn.h. Off by default: the analytic mask is the
    // reference behaviour and the network is only as good as the bursts it
    // was trained on. Falls back automatically when the model is missing or
    // fails to load, so enabling it can never leave the pipeline without a
    // mask.
    //
    // Motivation, measured (tools/rob_nn, synthetic bursts with ground-truth
    // motion built from real raws): the analytic mask separates harmful from
    // harmless pixels with AUC 0.638 and cannot exceed ~26% detection at any
    // threshold, because it pins most pixels at exactly R = 1. The network
    // reaches AUC 0.926 and 73% detection at a 10% false-reject budget.
    bool use_neural_robustness = false;

    // Handheld-Multi-Frame-Super-Resolution-1.4 parity: build the robustness
    // GUIDE as sqrt(raw) (a variance-stabilizing transform) instead of the
    // linear channel average, exactly as 1.4's cuda_compute_guide_image does.
    // This equalizes the per-channel noise units and makes the noise nearly
    // brightness-flat, which is 1.4's defining robustness change over the
    // python-z/paper implementation. It is COUPLED to the noise model: the
    // robustness noise curves must be regenerated in the sqrt domain (a
    // SEPARATE cache from the linear curves SNR/kernel tuning share), and the
    // brightness used to index them is the guide mean SQUARED (the guide is
    // now sqrt(latent), so latent = mean^2). All of that is handled behind
    // this one flag. No visible toggle; flip via the tuning dict if it ever
    // misbehaves on device. Only the robustness path changes.
    //
    // Set to FALSE to match 460-main exactly: the robustness guide is then the
    // plain linear per-2x2-quad channel average (no sqrt VST), and the noise
    // curves are the linear-domain fast-MC curves indexed by brightness
    // directly (not mean^2). This flag gates the guide transfer curve, the
    // noise-LUT domain, and the mean^2 index on both the CPU and the Metal
    // paths (robustness_guide_sqrt_active()).
    bool robustness_guide_sqrt = false;

    // --- Guide colour processing (IPOL-author suggestion) -------------------
    // Render the robustness GUIDE as a real display RGB before d/sigma are
    // measured, so the colour distance d separates true mismatches from noise
    // instead of being dominated by camera-native channel imbalance. Mirrors
    // raw2rgb.postprocess(): white balance -> camera->sRGB matrix -> curve.
    //
    // The port's loader PRE-whitens the raw (site *= wb[c]/wb[1]), so the guide
    // is white-balanced already; guide_white_balance just keeps it (skips the
    // 1.4-parity un-prewhiten) rather than re-applying it. guide_color_matrix
    // applies cfg.cam_to_srgb (the same camera->linear-sRGB matrix the ISP uses,
    // derived from the DNG colour matrix). guide_curve overrides the transfer
    // curve; -1 = auto (follow robustness_guide_sqrt: sqrt when on, else linear).
    //
    // NOISE-MODEL CAVEAT: the noise curves are calibrated in the sqrt(raw) guide
    // domain, per channel. WB rescales channels and the colour matrix mixes
    // them, so with either on the LUT no longer matches -- run this with the
    // noise model disabled (debug_noise_model_disabled), where sigma is measured
    // contrast and d measured colour distance in the SAME processed space. All
    // default off / -1, so the guide is byte-identical until a flag is flipped.
    // Per-pixel motion scale s (Wronski Eq. 5/8). The paper evaluates the
    // motion prior M -- and therefore s -- PER PIXEL; the port (following the
    // IPOL code) computes one s per alignment tile and fetches it by nearest
    // tile index (S[pidx]), so a whole 16px tile shares one s. Since s2=12
    // amplifies exp(-d^2/sigma^2) and saturates R, that broadcasts one R over
    // the tile ("the whole tile got the same R"). With this on, s is sampled
    // BILINEARLY from the per-tile S field at each pixel, so it varies smoothly
    // -- the per-pixel s the paper specifies, without the tile-block seam. The
    // per-tile S is still measured on the correct (grey) grid; only its
    // consumption becomes per-pixel. Off by default. Does not by itself reject
    // a smooth aperture slide (M stays low there) -- pair with a lower r_s2.

    // Real-RGB guide. Its own switch and its own code path -- NOT the
    // guide_white_balance / guide_color_matrix / guide_curve combination below,
    // which are independent 1.4-parity escape hatches that each toggle one
    // stage. This asks a single question instead: build the robustness guide in
    // display RGB rather than sensor space, so the colour distance is measured
    // between two pictures rather than between two sets of sensor readings.
    //
    //   white balance kept (applied if the raw did not arrive prewhitened)
    //   camera -> linear sRGB via cam_to_srgb
    //   IEC sRGB transfer curve
    //
    // When on it OVERRIDES all three flags below, so the two schemes can never
    // half-apply each other.
    //
    // Cost, stated plainly: the noise curves are calibrated in the sqrt-raw
    // guide domain, so sigma_sq no longer describes this guide's noise. WB gains
    // scale R and B noise by ~2x and the matrix mixes channels, which correlates
    // the per-channel noise the sigma_ms_sq sum assumes is independent. Run this
    // with the noise model off, or treat r_t as needing its own tuning.
    bool real_rgb_guide = false;
    bool guide_white_balance = false;  // keep WB in the guide (skip un-prewhiten)
    bool guide_color_matrix = false;   // apply cfg.cam_to_srgb to the guide RGB
    int  guide_curve = -1;             // -1 auto, 0 none, 1 sqrt, 2 gamma, 3 srgb

    // Sample the robustness mask bilinearly instead of nearest.
    //
    // R lives on the guide lattice -- 2016x1512 for a 4032x3024 raw, one value
    // per 2x2 Bayer quad -- while the merge writes at Config::scale, 8064x6048.
    // Sampled nearest, one R value therefore governs a 4x4 block of output
    // pixels as a hard step, and the weight field is piecewise constant on that
    // grid. A doubled edge is a few output pixels across, so a nearest-sampled
    // mask cannot express the correction at the scale the artifact occurs, and
    // its own 4x4 steps are a candidate for the blocky look this whole effort
    // started from.
    //
    // Bilinear sampling adds no information -- it cannot make R resolve an edge
    // it never saw -- but it removes the quantisation, and it is the bilinear
    // interpolation of R to full resolution, evaluated where it is used rather
    // than materialised into a 4x-larger buffer that would say the same thing.
    //
    // It cannot resurrect a rejection. Eq. 9's 5x5 local minimum has already
    // dilated every zero by two guide pixels in each direction, which is 8
    // output pixels, so the four taps around any originally-rejected pixel are
    // all zero and a one-guide-pixel ramp only ever appears outside the region
    // Eq. 5-8 actually rejected.
    //
    // What it does change: the comment it replaces defended the invariant that
    // "R grades the same tile the merge fetches", since the flow is per-tile and
    // nearest. That is true, and it is the blockiness of the FLOW that is the
    // defect -- this stage exists because one vector per tile cannot represent
    // the motion -- not the smoothness of the mask. Kept as a flag so the two
    // can be compared rather than assumed, and so 1.4's blocky-R behaviour is
    // still reachable.
    // 460-parity: 460 fetches R with nearest (per-tile, blocky) sampling in the
    // merge gather. false reproduces that; true is the port's smoother variant.
    //
    // DEFAULT false (nearest). R is a REJECTION mask (0 = drop this comparison
    // pixel), and Eq. 9's 5x5 local-min deliberately DILATES the R=0 regions to
    // leave a safety margin around ghosts. Bilinear fetch smooths the 0<->1
    // boundary, so the outer ring of a rejected region gets a fractional weight
    // and re-admits the misaligned comparison content the mask was there to
    // exclude -- a visible ghost/doubling, and it erodes the Eq. 9 margin. The
    // asymmetry is the point: over-rejecting a clean pixel costs invisible SNR,
    // under-rejecting a misaligned one is visible. So nearest (hard boundary) is
    // correct for a rejection mask; this matched 460/IPOL and was measured to add
    // misalignment when turned on. Build 75 flipped it true by mistake; reverted.
    bool merge_robustness_bilinear = false;

    // MFM step 3, literal: compute R at the GUIDE (half) resolution and
    // BILINEARLY upsample it to the merge grid. Routes robustness to the guide-res
    // mask (robustness_raw_resolution_active() -> false, so R is computed per
    // guide pixel on the guide stats, not the raw-res Dodgson stats) and sets the
    // merge's bilinear R fetch, which IS the upsample: the 48 MP merge maps each
    // output pixel back to the ~3 MP guide-res R and interpolates. We default to
    // the full-res/nearest mask (measured +2.49 dB). KNOWN ISSUE: this mechanism
    // (guide-res mask + merge bilinear fetch) previously showed black
    // tile-boundary lines; the cause is NOT yet pinned (it is not geometry
    // rejection -- that is off by default), so this may still exhibit them until
    // reproduced in the harness. Off by default; for A/B.
    bool robustness_guide_res_bilinear = false;

    // Sample the half-res guide statistics with a CUBIC B-SPLINE (MFM's
    // SampleBicubic) when Dodgson-upscaling+warping them for the robustness
    // comparison, instead of our default Dodgson approximate-quadratic. Same
    // smooth-sub-pixel class (both avoid blocky nearest fetches); cubic B-spline
    // is a slightly higher-order, blurrier smoothing spline. Applied to BOTH the
    // reference and comparison stats so they stay sampled the same way. The paper
    // (Algorithm 6) specifies Dodgson, so this is a MFM divergence, off by
    // default. Does not reject sub-pixel ghosts (it's a sampling-smoothness
    // choice, not a rejection one); for A/B.
    bool robustness_bicubic_guide = false;

    // Build the robustness guide from compute_grey_fft instead of the
    // decimated Bayer guide, which makes R FULL RESOLUTION with no upscale
    // anywhere in the chain.
    //
    // The decimated guide is 3 channels at half resolution -- one R, the mean of
    // two G, one B per 2x2 quad -- because that is all a CFA quad holds. R
    // therefore lives on a 2016x1512 lattice for a 4032x3024 raw while the merge
    // writes 8064x6048, so one R value governs a 4x4 block of output pixels and
    // the mask cannot express a correction at the scale a doubled edge occupies.
    // robustness_raw_resolution_enabled does not fix that: it Dodgson-upscales
    // the same half-resolution statistics (upscale_warp_stats), buying positions
    // rather than information.
    //
    // compute_grey_fft already produces what is wanted, and the pipeline already
    // computes it when grey_method == FFT -- for alignment only, then discards
    // it. It zeroes the outer half of the spectrum on both axes, which is where
    // the CFA checkerboard lives, and inverse-transforms: a full-resolution,
    // single-channel, phase-correct image with no demosaic and no resampling.
    //
    // What this costs, none of it hidden:
    //
    //   - BANDWIDTH, not sampling. The low pass is a brick wall at half Nyquist,
    //     so the guide carries a half-resolution image's bandwidth sampled at
    //     full resolution. It improves where the weight can be PLACED, not how
    //     fine a structure the statistics can resolve.
    //   - ONE channel instead of three, so Eq. 6's d^2 is a single measurement
    //     rather than a sum over R, G and B: roughly sqrt(3) less SNR in the
    //     decision.
    //   - The guide is LINEAR, not sqrt(raw), so the noise curve must be indexed
    //     by brightness directly. See robustness_guide_sqrt_active().
    //   - The noise is FILTERED and therefore correlated, with its variance
    //     scaled by the fraction of spectrum kept. See
    //     robustness_fft_guide_noise_energy.
    bool robustness_fft_guide = false;

    // Fraction of white-noise variance surviving compute_grey_fft's low pass.
    // Zeroing the outer half of the spectrum on each axis keeps the central
    // quarter, and for white input the variance scales by the kept fraction, so
    // 0.25 is the analytic value -- the same role kGaussian5x5NoiseEnergy plays
    // for the 5x5 blur in robustness.cpp. Exposed rather than hardcoded because
    // the brick wall is ideal only in theory: the transform is on a finite,
    // non-periodic image, so the realised factor should be CALIBRATED against
    // the measured local variance of a flat patch rather than trusted.
    float robustness_fft_guide_noise_energy = 0.25f;

    bool robustness_raw_resolution_enabled = false;
    // True when the raw-resolution path should actually run this call --
    // single place both conditions live, so robustness.cpp, merge.cpp and
    // the Metal dispatch code in metal_gpu.mm can't drift out of step on
    // which one gates it.
    // Whether the guide is built from the full-resolution FFT grey.
    //
    // robustness_raw_resolution_enabled reaches this too, and that is the point:
    // it used to be silently discarded. The old predicate required the Decimate
    // grey, because the only raw-resolution route it knew was the Dodgson
    // upscale of the half-res statistics, and that upscale assumes the guide is
    // half res. grey_method defaults to FFT, so the toggle flipped a bool that
    // the predicate then threw away and the setting did nothing at all in the
    // shipping configuration -- a dead switch rather than a reported conflict.
    //
    // With the FFT grey there is no conflict to report: the guide is ALREADY at
    // raw resolution, so asking for raw-resolution R means using it directly,
    // with no upscale anywhere. That is strictly more information than the
    // Dodgson route, which only ever bought positions.
    // SINGLE ROBUSTNESS PATH (460-main / IPOL Algorithm 6). The robustness mask is
    // ALWAYS built from 460's 3-channel half-res guide image (ComputeGuideImage),
    // ALWAYS with 460's 3x3 local statistics, and ALWAYS Dodgson-x2 upscaled and
    // flow-warped to raw resolution. The guide/resolution/domain is no longer
    // config-dependent -- the FFT single-channel guide, the sqrt guide domain, and
    // the guide-resolution (non-upscaled) path are all retired so the mask cannot
    // silently change with a toggle. (The old flags robustness_fft_guide,
    // robustness_raw_resolution_enabled, robustness_guide_sqrt are left in the
    // struct for preference compatibility but no longer select anything here.)
    bool robustness_fft_guide_active() const {
        return false;  // retired: the guide is always 460's 3-channel RGB guide
    }
    // The Dodgson-upscale route specifically. Every consumer of this means "the
    // reference statistics were upscaled and live in means_hires/stds_hires",
    // which is true of that route and only that route -- the FFT guide needs no
    // hires buffers because its own statistics are already full resolution, and
    // the ordinary guide-resolution code path produces raw-resolution R from
    // them without knowing anything has changed.
    bool robustness_raw_resolution_active() const {
        // ALWAYS the Dodgson-x2 upscale+warp path for a Bayer burst: the half-res
        // 3-channel guide statistics are upscaled and flow-warped to raw resolution
        // (Algorithm 6). This is now the single robustness path, no longer tied to
        // robustness_raw_resolution_enabled. Grey (non-Bayer) input needs no upscale
        // -- its guide is already full-resolution -- so it stays false there.
        // robustness_guide_res_bilinear (MFM's step 3) instead computes R at the
        // GUIDE resolution and bilinearly upsamples it to the merge grid (the merge
        // fetches it bilinearly), so it opts out of the raw-res path.
        return bayer_mode && !robustness_guide_res_bilinear;
    }
    // The guide is always linear (460-main), never sqrt. Retired alongside the FFT
    // guide; the noise curve is indexed by brightness directly.
    bool robustness_guide_sqrt_active() const {
        return false;
    }
    // ImageStackAlignator's rule for unreliable matches, in the author's own
    // words: "if we cannot determine a precise shift for a given patch due to
    // missing feature (or aperture) then no shift is applied at all." When a
    // tile's block match at any pyramid level is ambiguous -- best and
    // second-best cost within flow_reject_1d_ambiguity_ratio, the same test
    // that already feeds the match_ambiguous flag -- the found offset is
    // DISCARDED and the tile keeps its seed: the upsampled previous-level
    // flow, or the global initial estimate at the coarsest level.
    //
    // This acts on the flow itself, unlike flow_reject_ambiguous_enabled's
    // soft demotion to s1 downstream -- which is inert under rotation, where
    // M saturates and every tile is on s1 already. Motivating measured case
    // (ok/ burst, frame 6, flat shadow): a candidate at (82,-154) beat the
    // sane parent (88,112) at cost 0.4546 vs 0.4968 -- ratio 1.093, inside
    // the 1.10 ambiguity window. This rule keeps the parent there.
    //
    // Off by default: changes which flow gets computed for every ambiguous
    // tile at every level, on CPU and Metal -- A/B against the default
    // before adopting.
    // Sample the per-tile flow BILINEARLY between tile centres wherever it is
    // consumed -- merge, Eq. 6's d, upscale_warp_stats, the raw-resolution
    // mask -- instead of taking the containing tile's vector. Removes the
    // piecewise-constant staircase that rotation turns into a visible tile
    // grid. See FlowField::sample_bilinear for why rotation and not
    // translation. All consumers switch together (incl. the merge's robustness
    // map sample) or the mask would grade a correspondence the merge never
    // fetches.
    //
    // DEFAULT FALSE = 1.4 / HDR+ parity, and it is the intended behaviour: 1.4
    // consumes the flow NEAREST-per-tile in both the merge (alignments[py,px])
    // and the robustness warp (cuda_warp_dogson: patch = x//tile_size), and
    // nearest-samples R. That is not a limitation -- it is what lets robustness
    // WORK under rotation. Bilinear made each pixel's warp approximate the true
    // rotation, so the aligned comp matched the reference (d small) and R kept
    // it -- but the raw-scale residual of that approximation still merged,
    // surfacing as tile-shaped ghosting R never rejected. Nearest keeps the
    // tile-constant warp visible to R: at the tile edges the warp is wrong, d is
    // large, R drops, and the reference shows through instead of a smeared-but-
    // wrong merge. Rejection is the mechanism; bilinear disabled it.

    // Overlapping tiles for alignment (the IPOL author's suggestion): instead of
    // Ts=16 at stride 16, use Ts=16 at stride 8 (a 50% overlap). After the
    // normal coarse-to-fine align, the finest flow is RE-MEASURED on a grid at
    // stride Ts/2 -- twice as many tiles, each block-matched on its own Ts-wide
    // window centred on the cell and seeded by the coarse flow. Motion that
    // varies inside a 16px tile is then captured instead of averaged. The flow
    // field returned is 2x denser; the pipeline consumes it at tile_size/2, so
    // every downstream stage (merge, robustness) samples the same denser grid.
    // Runs on the CPU in align() for both align backends, so no GPU kernel
    // changes are needed -- the Metal merge/robustness just get a 2x flow buffer
    // and the halved tile size. Off by default.
    // Local search radius (grey px) for the overlapping re-measurement. The
    // seed is the already-refined coarse flow, so a small window suffices.


    bool  align_ambiguous_fallback_enabled = false;

    // Frame discard: drop a comparison frame that cannot be aligned. The
    // per-frame alignment confidence = the fraction of robustness-mask samples
    // confidently accepted (R > 0.25); below frame_discard_min_fraction the
    // frame is dropped from the merge (motion blur, a hand over the lens, a
    // scene change, motion beyond the search range). It reuses the mask pass
    // that already runs (one scalar, no buffer) and routes the drop through the
    // existing no-contribution path, so it REMOVES merge work -- never adds RAM
    // or GPU. OFF by default. See pipeline_paths.cpp.
    bool  frame_discard_enabled = false;
    float frame_discard_min_fraction = 0.25f;

    // Forward-backward consistency check IN alignment (not robustness): after the
    // forward flow (ref->comp) is produced, align comp->ref independently and, for
    // each tile, sample the backward flow at the forward-predicted destination. The
    // round-trip error e_FB = ||F(x) + B(x+F(x))|| is large exactly where the match
    // is a blunder -- a bad block match, unstable ICA, an occlusion, or a repeated
    // pattern the two directions disagree on. Parallax and the sub-pixel offsets SR
    // feeds on cancel in both directions, so they are NOT flagged (this is why it is
    // safe where the removed ISA shift-consensus was not -- see isa-shift-consensus).
    //
    // The backward pass is a full second align() with the frames swapped, so it runs
    // on whichever backend align() uses (GPU on device, CPU in the harness). ~2x
    // alignment cost; OFF by default.
    bool  flow_fb_consistency_enabled = false;
    // Relative gate (the standard Sundaram form): a tile is a blunder when
    //   e_FB^2 > alpha*(||F||^2 + ||B||^2) + beta   (beta in grey-px^2).
    // alpha tolerates error that grows with motion magnitude; beta is the floor that
    // keeps small still-frame flows from being flagged on noise. Tuned so sub-pixel
    // offsets (SR signal) stay well under the gate and only ~>1.5px contradictions
    // trip it.
    float flow_fb_alpha = 0.05f;
    float flow_fb_beta = 1.0f;
    // Flagged tiles are not dropped (rejection is net-harmful below ~1.6px flow error
    // -- see refine-subpixel-is-sr-signal). They are REPLACED by the component-wise
    // median of the CONSISTENT tiles in a (2r+1)^2 window -- the neighbour-consensus
    // flow fix (tile-reject-domain-retrain) with FB as the detector. A flagged tile
    // with no consistent neighbour in range keeps its forward flow.
    int   flow_fb_fill_radius = 2;

    // Multi-frame trajectory consensus for the per-tile flow (Cheng et al.,
    // doi:10.1038/nmeth.2472 -- cryo-EM patch-trajectory motion correction,
    // adapted). The reference aligner measures each frame's shift to the
    // reference independently; this additionally measures the ADJACENT-frame
    // ("chain") shifts and solves, per tile, a robust over-determined system
    // for the trajectory ref->f. The redundancy -- direct ref->f vs chained
    // ref->(f-1)->f -- lets a single block-match BLUNDER (a repeated-pattern
    // mis-lock, an occlusion) be out-voted and corrected, while genuine
    // parallax stays (it is consistent across the direct and chained paths, so
    // the solve keeps it). A detected blunder tile falls back to the consensus;
    // clean tiles keep the refined sub-pixel flow untouched (the SR signal).
    // See core/flow_consensus.*. A pre-pass over the burst builds the coarse
    // measurements before the main align/merge loop -- extra decode + block
    // match, but bounded extra RAM (a rolling pair of greys + the tiny flow
    // fields). OFF by default; it changes the displacement field.
    bool  flow_consensus_enabled = false;
    // A tile's refined flow is replaced by the consensus only when the two
    // disagree by more than this (grey px, Euclidean) -- i.e. a blunder, not a
    // sub-pixel refinement. Lower corrects more aggressively.
    float flow_consensus_reject_px = 3.0f;
    // Coarse block-match search radius (grey px) for the pre-pass measurements,
    // around the per-frame thumbnail pre-align seed.
    int   flow_consensus_search_radius = 6;
    // Cauchy robust scale (grey px) in the trajectory IRLS: residuals past ~this
    // are treated as outliers. Larger = more forgiving.
    float flow_consensus_robust_c = 1.5f;

    // Test switch from the aperture experiments: force merge robustness to zero
    // only when a tile is one-dimensional and its aligned guide residual is
    // high. This does not repair flow; it rejects unsafe 1D tiles.
    // A tile is considered one-dimensional when lambda2/lambda1 is below this
    // ratio. Higher catches more edge-like tiles; lower limits rejection to
    // very purely one-dimensional tiles.
    float flow_regularize_aperture_ratio = 0.15f;
    // Regularize the ICA solve. Two independent guards, both on by default:
    //
    //   damping -- add lambda = ratio*l1 - l2 to the Hessian diagonal when the
    //     eigenvalue ratio falls below flow_regularize_aperture_ratio, capping
    //     the effective condition number at 1/ratio. A 1D edge has one large
    //     eigenvalue and one at the noise level; inverting that unregularized
    //     hands the unconstrained direction a step of B/l2 with l2 ~ 0, driven
    //     entirely by noise. Measured on a synthetic edge at ts=16: l1 = 8.03,
    //     l2 = 0.0125, step gain 80x along the aperture axis. Damping drops
    //     that to 0.83x while costing the well-constrained axis 13%.
    //     Fires only below the ratio, so well-conditioned tiles are untouched.
    //
    //   step clamp -- bound one iteration's displacement to the level's block
    //     matching search radius. Damping does not cover the other failure:
    //     a low-gradient tile whose temporal residual is real rather than
    //     noise (occlusion, subject motion, a large incoming misalignment) is
    //     near-isotropic, so no damping applies, yet the step scales as
    //     residual/gradient. Measured at 5.1px for a 30x residual. The clamp
    //     bounds ICA to what the search that preceded it could have reached.
    // 460-parity: 460 takes a plain undamped Gauss-Newton ICA step with no
    // aperture-eigenvalue damping and no per-iteration step clamp. false
    // reproduces that; true was the port's LM-damped variant (above).
    bool  ica_regularize_enabled = false;
    // Legacy setting kept for old saved app preferences. The current 1D reject
    // gate uses flow_reject_1d_residual_threshold instead.
    float flow_reject_1d_ambiguity_ratio = 1.10f;
    // Produce and consume the block-matching ambiguity flag: a tile is marked
    // when its second-best match costs less than ambiguity_ratio times the best,
    // i.e. the cost surface has two near-equal minima.
    //
    // This is the only signal in the pipeline that does not come from the image
    // residual. Block matching picks the offset that minimises L1, and the
    // robustness mask then scores that offset by the difference it produces --
    // so an error created by minimising the difference is invisible to a test
    // that measures it. On repetitive structure the wrong period matches nearly
    // as well as the right one, and it is selected precisely because it looked
    // good. Measured on the ok/ burst: tiles whose neighbours disagree by 8-128
    // px still merge at R ~ 0.74, because d^2/sigma^2 there is only ~0.74.
    //
    // The cost surface breaks that circularity -- two near-equal minima are
    // visible whatever either one scores.
    //
    // Accumulated down the pyramid rather than overwritten per level: a wrong
    // match at the coarsest level is 8 px x 32 abs factor = 256 raw px of error,
    // so the flag has to survive from where the mistake is made to where the
    // mask is applied. upscale_flow_460 already propagates it.
    // 460-parity: 460 has no ambiguous-match -> r_s1 demotion step at all. false
    // reproduces that (the port-only rejection described above is disabled).
    bool  flow_reject_ambiguous_enabled = false;
    // A 1D tile is rejected only when enough pixels in that tile have
    // d^2/sigma^2 above this threshold after noise correction. 2.5 means the
    // aligned-frame difference is about sqrt(2.5)=1.58 expected std-devs.
    // Scales the estimated sensor noise variance subtracted before the HF
    // loss ratio. >1 assumes more noise, so less of the local variance counts
    // as signal and fewer areas are flagged as high-frequency detail; <1 is
    // more aggressive. 1.0 leaves the estimate as measured.
    // Minimum texture SNR: signal variance must exceed this multiple of the
    // noise floor before a pixel is treated as real high-frequency detail.
    // loss landed, then a hardcoded kMinTextureSnr = 4; configurable again.
    // High-frequency artifact rejection (Wronski et al., "High Frequency
    // Artifacts Removal"). Block matching cannot resolve repetitive fine
    // texture -- the aperture problem -- so it locks onto the wrong period and
    // produces blocky artifacts. Rejected only where BOTH hold:
    //
    //   1. the patch is almost entirely high-frequency: most of its local
    //      variance disappears under a low-pass filter, and
    //   2. the alignment vector field varies a lot locally -- the same r_Mt
    //      test that drives the motion prior, as the paper specifies.
    //
    // Both are needed. Hair and fur are high-frequency but track cleanly, so
    // condition 2 spares them. A flat noisy wall has unstable flow but no real
    // high-frequency signal, so condition 1 spares it.
    //
    // Off by default: it changes which pixels merge, so enable it deliberately.
    bool  hf_artifact_removal_enabled = false;
    // loss = 1 - variance_lowpass / variance_original, both noise-corrected.
    // Above this the patch counts as high-frequency. Reference points measured
    // on typical content: flat wall ~0.04, face ~0.19, brick ~0.83,
    // checkerboard ~0.92.
    float hf_variance_loss_threshold = 0.75f;
    // The patch is skipped unless its signal variance exceeds this multiple of
    // the estimated sensor noise variance. This is what stops ISO 6400 noise
    // reading as high-frequency detail, and it scales with brightness through
    // the noise model rather than being a fixed number.
    float hf_min_texture_snr = 4.0f;

    // Geometry-aware rejection: a second test on top of Wronski's R that rejects
    // pixels where the per-tile TRANSLATION flow is provably a poor model of the
    // local motion. The flow field's gradient G (central difference of
    // neighbouring tile vectors) predicts how the true motion varies inside the
    // tile: E(p) = G_x*u + G_y*v at pixel offset (u,v) from the tile centre.
    // Weighted by the reference image gradient (only errors on edges are
    // visible), the test rejects where |grad I| * |E| exceeds the threshold:
    //   R := 0 where |grad I| * |E| > motion_geom_reject_threshold.
    // Under pure translation G ~ 0 so E ~ 0 and nothing is rejected; under
    // rotation neighbouring tiles differ, E grows toward the tile edges, and the
    // pixels the per-tile warp gets wrong are dropped (falling back to the
    // reference) instead of merging as a ghost. Validated on APC bursts:
    // rejecting the top ~20% by this metric leaves the rest at the noise floor.
    // A rejection ("hiding") fix -- it discards misaligned samples rather than
    // aligning them. Off by default.
    bool  motion_geom_reject_enabled = false;
    // intensity units (|grad I|*|E|). At a strong rotation edge the metric is
    // only ~0.02-0.03 on the sqrt guide, so this must be LOW to reject anything:
    // ~0.02 rejects ~15%, 0.03 ~10%, 0.06 ~3% (near-inert). Lower = cleaner but
    // drops more burst samples.
    // 0.0045, matching the value the Settings screen ships and the one the
    // refinement's guidance channels are evaluated at. It was 0.02 here while
    // Sources/CameraModel.swift defaulted to 0.0045, so every off-device
    // harness measured a nearly inert geometry test while the app ran a far
    // stricter one.
    float motion_geom_reject_threshold = 0.0045f;
    // Exposure-invariant geometry rejection. The absolute form above weights the
    // within-tile error |E| by the ABSOLUTE reference gradient |grad I|, which
    // shrinks in dim scenes (sqrt guide: a scene at 1/4 the light has ~half the
    // gradient for the same edge), so the same misalignment drops under the fixed
    // threshold in low light and merges as a ghost while being caught in good
    // light. Relative mode weights by CONTRAST instead -- |grad g|/g (~Weber
    // contrast), which is the same for an edge regardless of exposure -- so one
    // threshold catches the misalignment at any light level. The raw gradient has
    // the noise floor subtracted first (k * sigma_noise) so dividing by a small
    // brightness in a dark, noisy flat region does not amplify noise into false
    // rejections. motion_geom_reject_threshold_relative is unitless*px and needs
    // its own value (the absolute threshold's units no longer apply).
    bool  motion_geom_relative = true;
    float motion_geom_noise_floor_mult = 1.5f;
    float motion_geom_reject_threshold_relative = 0.04f;

    // RCam-form robustness (robustness.cpp raw-res path + Metal twins). The EXACT
    // MFM ComputeFrameWeight, reverse-engineered from the real Super Res Zoom
    // shader source, in LINEAR guide space. Per channel, then averaged:
    //   d2_c   = (comp_c - ref_c)^2                           (filtered guide samples)
    //   noise  = ref_noise_c + cur_noise_c ~ 2*noise_var[ch]  (Var(X-Y)=Var X+Var Y)
    //   num_c  = max(0, d2_c - noise)                         (HARD noise subtraction)
    //   pv     = 2 * min(var_ref, var_comp)                   (RCam's single .w, doubled)
    //   den_c  = max(pv, noise)
    //   distance = rcam_mult * mean_c( num_c / den_c ) * boost
    //   boost    = rcam_boost where (std_ref > rcam_tex_gate*min_std AND flow irregular) else 1
    //   w        = clamp( exp2( min(rcam_thresh - distance, 0) ), 0, 1 )
    // RCam constants: mult=1, thresh=0 (additive inside exp2), boost=6, tex_gate=5.
    // Every variance/noise term is first multiplied by rcam_filter_var_scale (the
    // guide's filter variance reduction); the squared difference is NOT. This is the
    // PRODUCTION operator, not the published HHSR paper form: there is NO Wiener
    // shrink -- the noise is subtracted hard and clamped at 0, and each channel's
    // distance is normalised by max(2*measured_var, noise) then averaged. std_comp
    // needs the comparison frame's local variance, so RCam warps comp_vars too (one
    // extra hires buffer -- opt-in RAM). APPROXIMATIONS vs the APK: RCam stores one
    // guide variance per pixel (.w) and broadcasts it over channels; we use the
    // per-channel mean of our 3-channel stats as that one scalar. The UNBLOCKER
    // (compiled variance-loss stage), the green-only sign-bit mode, and the border
    // MirrorUVs are omitted. The exact soft 5x5 dilation (sum/3) is approximated by
    // rcam_dilate_soft. The comparison stats are sampled with RCam's SampleBicubic
    // (cubic B-spline). Off by default. MEASURED (earlier sqrt-space form): the
    // single-frame mask catches ~58% of visible ghosts but not the sub-pixel band
    // (needs flow / consensus). Two further readable pieces exist below:
    //   * rcam_green_k -- the green-difference aliasing tolerance. RCam raises the
    //     allowed deviation (std_dev) using |Gr - Gb| between the two Bayer
    //     greens, so aliased detail is not rejected. Our guide has already merged
    //     the two greens into one channel before robustness runs, so the exact
    //     |Gr - Gb| is unavailable without plumbing a 4th guide channel through
    //     the whole stats chain; this reproduces its FUNCTION from the RGB guide,
    //     using the green channel's local high-frequency content as the aliasing
    //     indicator. It can only RAISE std_dev (never darken an aligned pixel).
    //     Default 0 = off (no change), so it is an opt-in adaptation, not a
    //     bit-faithful port.
    //   * rcam_dilate_soft -- the soft mask spread. Wronski's Eq.9 hard 5x5 min
    //     over-erodes clean detail (measured ~2 dB on the shipping guide); RCam
    //     spreads the mask more gently. This blends the hard min with the
    //     pre-dilation value: 1.0 = the hard min (today's behaviour), <1 softens
    //     the spread. The exact compiled form is not recovered; this is the
    //     tunable soft analogue. Applies to the RCam path only.
    // All constants are Pixel-sensor-calibrated in the APK; these defaults are
    // starting values and need on-device A/B. Off by default.
    bool  robustness_rcam_enabled = false;
    float rcam_mult = 1.0f;        // kDistanceMultiplier (RCam = 1)
    float rcam_thresh = 0.0f;      // kRejectionThreshold, additive inside exp2 (RCam = 0)
    float rcam_boost = 6.0f;       // extra_motion_robustness_boost in irregular+high-detail tiles (RCam = 6)
    float rcam_tex_gate = 5.0f;    // boost only where ref std > this * noise std (RCam = 5)
    float rcam_irr_gate = 0.5f;    // boost only where per-tile flow irregularity > this (raw px); A/B on device
    float rcam_green_k = 0.0f;     // green-diff aliasing tolerance (RGB-guide adaptation); 0 = off
    float rcam_dilate_soft = 1.0f; // soft 5x5 dilation: 1 = hard min (Eq.9), <1 softens the spread
    // kFilterVarianceScale: scales the noise model AND the measured variances (NOT
    // d^2) to the guide's post-filter domain. RCam's literal value for the RGB
    // bicubic path is 0.0898866 (green-only 0.211665). Defaulted to 1.0 (off)
    // because our ref/comp variances are already measured on the filtered guide, so
    // RCam's 0.0898866 would double-count and over-reject; set it to RCam's value
    // only if you confirm our variances are raw-domain. It is in the formula at
    // RCam's exact positions, so the operator SHAPE matches regardless of the value.
    float rcam_filter_var_scale = 1.0f;
    float rcam_alias_k = 4.0f;     // (unused; kept for config compatibility)

    // ====================================================================
    // RCam MFM EXACT robustness (MFM_robustness_exact_instructions.md).
    // When robustness_rcam_enabled is true this path REPLACES everything else
    // (the standard s*exp(-d^2/sigma^2) Eq.5-9 mask, the learned mask, AND the
    // earlier rcam approximation above). It is a self-contained reimplementation
    // of RCam's ComputeFrameWeight, verbatim from the recovered shader, built on
    // its own dedicated 4-channel guide (rgb + signed variance) in SQUARE-ROOT
    // color space. Pipeline map, section by section, in robustness.cpp:
    //   §2  compute_rcam_guide       -- sqrt guide, 1-2-1 mean, green-only sign
    //                                   flag, clip guard; ref guide pre-filtered.
    //   §3  rcam_noise_lut           -- reconstructed noise model; the robustness
    //                                   operator runs noise-blind (rob_noise=0,
    //                                   the measured device) while the guide's
    //                                   green-only decision uses the real value.
    //   §4  median3x3_tile_flow (pipeline_paths) + compute_flow_irregularity
    //                                   -- 3x3 flow median (shared with merge) and
    //                                   the local-motion-extent boost gate.
    //   §5  compute_robustness_rcam_mfm -- the ComputeFrameWeight operator.
    //   §7  robustness_rcam_dilate   -- the (sum25 - deadzone)/div dilation.
    // Defaults are RCam's measured constants; it is bit-faithful to the spec
    // where our pipeline allows (the structural non-matches -- the single packed
    // guide variance, the unblocker (zero on-device), per-frame flowScaleOffset,
    // the 2x dilation downsample -- are noted at each site). Off by default.
    float rcam_mfm_green_factor    = 3.0f;        // §2.7 green-only trigger: green_var > factor*green_noise
    float rcam_mfm_clip_point      = 1.0f;        // §2.8 sqrt-space green clip; center_green>=this -> poison ref
    float rcam_mfm_k_rgb           = 0.0898866f;  // §3.5 kFilterVarianceScale, RGB bicubic path
    float rcam_mfm_k_green         = 0.211665f;   // §3.5 kFilterVarianceScale, green-only path
    float rcam_mfm_k_rgb_biquad    = 0.0976597f;  // §3.5 kFilterVarianceScale, RGB biquadratic (REJECTION_ONLY)
    float rcam_mfm_k_green_biquad  = 0.25f;       // §3.5 kFilterVarianceScale, green-only biquadratic (REJECTION_ONLY)
    // ---- RCam ComputeGuideImage o_gauss_cov: the MERGE KERNEL covariance (structure-
    // tensor -> ConstructGaussianCovariance), NOT the robustness mask. When on (and
    // robustness_rcam_enabled) the merge kernel is built from the RCam structure tensor
    // instead of estimate_kernels. The six covariance_parameters are PER-SHOT in RCam
    // (derived at runtime from zoom x ISO/gain); these defaults are the realshot2 clean
    // 2x-SRZ green-path capture -- re-tune for a different zoom/ISO. Opt-in: this is a
    // merge-critical change and the constants are shot-specific.
    bool  rcam_mfm_kernel          = false;
    float rcam_cov_shrinked_sigma    = 6.0f;        // cov_parameters1.x (precision eigenvalue, sharpen along gradient)
    float rcam_cov_stretched_sigma   = 1.33333f;    // cov_parameters1.y (widen along the edge)
    float rcam_cov_gradient_clip     = 0.001f;      // cov_parameters1.z (denoise gradient threshold)
    float rcam_cov_base_sigma        = 4.0f;        // cov_parameters1.w (isotropic default)
    float rcam_cov_blurred_sigma     = 1.1630679f;  // cov_parameters2.x (widest, flat/undercovered)
    float rcam_cov_gradient_transition = 86.18796f; // cov_parameters2.y
    // Offset-unit calibration: RCam's merge consumes rr as exp2(-0.5 o^T rr o); our merge
    // is exp(-0.5 o^T P o). We set P = ln2 * rcam_cov_scale * rr so the exp2 kernel is
    // reproduced (scale=1) and the absolute kernel SIZE can be tuned if RCam's merge
    // offset units differ from ours.
    float rcam_cov_scale             = 1.0f;
    float rcam_mfm_rob_noise       = 0.0f;        // §3.6 robustness-operator noise scale (0=device, 1=paper LUT)
    float rcam_mfm_mult_rgb        = 0.07f;       // §5.9 color_difference_multiplier, RGB
    float rcam_mfm_mult_green      = 0.35f;       // §5.9 color_difference_multiplier, green-only
    float rcam_mfm_boost           = 6.0f;        // §5.8 extra_motion_robustness_boost
    float rcam_mfm_boost_var_mult  = 25.0f;       // §5.8 motion_robustness_boost_variance_threshold
    // MFM Unblocker (UnblockerRaw16Halide port; rcam_unblocker_map in robustness.cpp).
    // Per alignment tile of the COMPARISON frame (8x8-green window at the tile's
    // flow-displaced centre): V_inner = population variance of the raw green plane,
    // V_outer = that of its 3x3 box-averaged copy, noise_var = beta + alpha*mean;
    //   m = sqrt(max(V_outer - 4 noise_var, 0) / (V_inner * 128/9))
    //   unblocker = clamp(scale * (m - offset), 0, 1)
    // gated by the same flow.z test as the motion boost (0 where the local flow
    // spread is below rcam_mfm_motion_thresh), and fused per pixel BEFORE the §7
    // dilate as keep = min(1 - unblocker, frame_weight). Replaces HF artifact
    // rejection on the RCam path (the two are exclusive). RCam's build constants
    // (scale 0.2, offset 0.45) are INERT by construction: m <= sqrt(9/128) = 0.265 <
    // 0.45, and even at offset 0 the cap would be 0.2 * 0.265 = 0.053. Our defaults make
    // it act: m^2 * 128/9 = V_blur / V_raw (noise aside), so offset 0.15 starts where the
    // 3x3 blur keeps >= 32% of the tile's variance (mostly low-frequency structure) and
    // scale 8 reaches full rejection at the structural maximum m = 0.265 (all of it kept:
    // purely low-frequency content -- under irregular flow, where per-tile flow on such
    // weakly textured tiles is unreliable).
    bool  rcam_unblocker_enabled     = false;
    float rcam_unblocker_scale       = 8.0f;
    float rcam_unblocker_offset      = 0.15f;
    float rcam_mfm_motion_thresh   = 1.9236641e-4f; // §5.2/5.8 motion threshold (UV); converted to raw px as x tile_size x (4128/16) so the boost arms at RCam's flow GRADIENT independent of grid density/sensor res
    float rcam_mfm_dilate_deadzone = 0.2f;        // §7 dead-zone subtracted from the 25-neighbour rejection sum
    float rcam_mfm_dilate_div      = 2.0f;        // §7 divisor after the dead-zone
    // §7 2x downsample: dilate AND halve the mask (guide-res -> quarter-Bayer), then
    // nearest-upsample back. DEFAULT OFF: the recovered DilateMask shader does a plain
    // same-resolution 5x5 dilate (gather at tex_coord +-{0.5,1.5} texels, no 2x on the
    // coordinate), so dilate_2x=false is the byte-for-byte match. true = the coarser
    // per-2x2-block variant (an earlier RE assumption; keep for A/B). The raw-res path
    // forces this off regardless.
    bool  rcam_mfm_dilate_2x       = false;
    // Monte-Carlo noise model (the paste's §3-§6). OFF (default): the guide's
    // green-only gate uses the reconstructed affine stand-in and the operator runs
    // noise-blind (rcam_mfm_rob_noise, default 0 = the measured device). ON:
    // build the real noise LUT from the DNG NoiseProfile (S=noise_alpha, O=noise_beta
    // per channel) propagated through WB gain + clip + sqrt + the two-green average
    // by Monte Carlo (build_rcam_noise_lut, fixed seed so host==device), then (a)
    // the guide green-only gate reads 2*LUT(luma,row1).g and (b) the operator
    // subtracts (LUT.row0 + LUT.row1)*kFilterVarianceScale at full strength -- the
    // paper's noise-corrected rejection, which lets the ×6 boost's variance test
    // actually gate (min_variance > 0) and protects calm textured regions. In this
    // mode rcam_mfm_rob_noise is ignored (the LUT is applied fully). Requires
    // robustness_rcam_enabled.
    bool  rcam_mfm_noise_model     = false;
    // Run the §5 operator on the Metal GPU twin (rob_rcam_mfm) instead of the
    // CPU reference. The guides are still built on the host (compute_rcam_guide)
    // and the §7 dilation still runs on the CPU (robustness_rcam_dilate) -- only
    // the per-pixel ComputeFrameWeight loop moves to the GPU. The kernel is looked
    // up lazily, so if it is unavailable the path falls back to the CPU operator.
    // Off by default: the CPU operator is the verified reference and runs on device
    // as-is. The Metal kernel is unverified until a device/CI build compiles it.
    bool  rcam_mfm_gpu             = true;
    // With rcam_mfm_gpu: also build each COMPARISON guide on the GPU (rob_rcam_guide +
    // rob_rcam_prefilter, twins of compute_rcam_guide) instead of on the host -- removes
    // ~100+ ms of CPU work and the guide upload per frame. Same math in the same order;
    // Metal fast-math may differ from the CPU in the last bit. Off = the host guide.
    bool  rcam_mfm_gpu_guide       = true;
    // Compute the rcam robustness mask at the INPUT-FRAME (raw) resolution instead of
    // the ~3MP guide -- the paper's Algorithm 6 literally: the 3x3 statistics are
    // computed on the guide, then Dodgson x2 upscaled + flow-warped to raw res, where R
    // and the 5x5 local-min are computed (one robustness weight per raw pixel = 4x the
    // guide detail; the merge reads it through its existing raw-resolution path). compg
    // is prefiltered to match the reference guide (paper uses the same ComputeGuideImage
    // for G1/Gn) so the sharp Dodgson sampling + 5x5 keep aligned content at R=1. ~49MB
    // mask/frame (12MP), fits the normal merge -- no band-streaming. DEFAULT ON: when
    // rcam robustness is enabled the statistics are upsampled+warped to the input-frame
    // resolution and R + §7 run there (better-localized rejection at 4x the guide grid).
    // Turn OFF to revert to the pure guide-res operator (R + dilate on the ~3MP guide,
    // bilinear-upsampled by the merge). NOTE: forces the non-resident merge on device
    // (metal_frames_begin refuses residency for raw-res). Requires robustness_rcam_enabled.
    bool  rcam_mfm_raw_res         = true;
    // Output -> input geometry of the merge (all modes; not a user setting). On (default): output pixel hr sits at its
    // centre, (hr + 0.5) / scale - 0.5 in raw pixel-centre coordinates (raw pixel j at j), the standard resampling
    // convention: the output covers exactly the input's field of view, both borders sample 0.25 raw px inside the
    // frame (at 2x), and every output pixel is 0.25 raw px from one raw pixel and 0.75 from the other, so the nearest
    // read of a raw-resolution mask (and the flow tile taken from that mask pixel) is never a tie. Off: the Python /
    // IPOL reference's hr / scale (output pixel 0 on raw pixel 0's centre): the grid sits 0.25 raw px off, odd output
    // rows / columns at 2x land exactly between two raw pixels (ties broken toward + always), and the last output row /
    // column samples on the frame edge, where e.g. blue has no sample in the 3x3 window (missing blue, a yellow edge).
    // Identical at scale 1. Kept as a flag only for A/B tests.
    bool  merge_center_sample        = true;
    // RCam path: also write <stem>_reference.dng, the reference frame alone through the same merge (same
    // kernels, robustness settings, output size and DNG encoding). Done as a second pass after the output is
    // written, with the reference fed in as both frames: the copy aligns at zero motion and lands on exactly
    // the reference's own samples, so every output pixel is the reference's value. Requires robustness_rcam_enabled.
    bool  rcam_save_reference        = false;
    // RCam MFM Robustness = RCam 6.3.017 MFM's exact robustness (core/rob63s; replaces the operator above when
    // robustness_rcam_enabled). rob63s_mask_uv: set by the pipeline when it runs -- the per-frame mask is RCam 6.3's
    // dilated weight at guide resolution (raw / 2) and the merge reads it as RCam 6.3's merge shader does
    // (rob63s_fetch_shared.h). Not a user setting.
    bool  rob63s_mask_uv             = false;
    // RCam 6.3 robustness: the unblocker (RCam's variance-loss guard on irregular-motion tiles). On = RCam 6.3 exactly
    // (it always runs it); off = an all-zero unblocker map, so the rejection weight is RCam's operator alone
    // (weight = min(1 - unblocker, w) = w).
    bool  rcam63_unblocker           = true;
    // RCam robustness: run the 6.3 passes on the EXACT GPU model (every texture fetch, sqrt, divide and exp2 emulated
    // with the measured tables of mfm63_alu.bin: RCam's run bit for bit, slow) instead of the FAST kernels (the same
    // passes in native GPU math with float filtering, no tables; last-bit differences). Off by default (fast).
    bool  rcam63_rob_exact           = false;
    // Debug (Settings "Debug: RCam Robustness"): run the 6.3 passes on the CPU instead of Metal (same code; for telling a
    // GPU problem from an input problem on the phone), and write each burst's robustness data (shot parameters, every
    // frame's flow texture, rejection and dilated masks, exposure gains) to this folder ("" = none).
    bool  rcam63_rob_cpu             = false;
    std::string rob63s_dump_dir;
    // "RCam 6.3 Alignment (exact)" (tuning key "rcam63_align"; only with the RCam robustness, robustness_rcam_enabled):
    // the comparison frames are aligned by RCam 6.3.017 MFM's own aligner (core/rcam63/align, rob63s::align_frame) in
    // place of this app's: half-resolution grey from a 3x3 tent over the Bayer quad sums, 16 / 32 / 64 gray-px tiles by
    // RCam's SNR rule (the alignment tile picker does not apply), the shot's 6.3 tile layout, and ALWAYS RCam 8.4's
    // per-frame grid jitter (its table + rule on the 6.3 flow stride; rob63s::grid_jitter; RCam 6.3 has none). The
    // robustness and the merge then read 6.3's flow texture as RCam 6.3 does, through each frame's flow_scale_offset;
    // with the jitter at 0 (PC: ROB63S_JITTER0) the masks are RCam 6.3's end to end. The pipeline turns it off without
    // the RCam robustness, and turns off the options that read this app's tile flow (its own grid offset mechanism, flow
    // refinements, flow consensus / FB confidence, NN mask refiners, global pre-alignment). If the 6.3
    // aligner cannot run, the burst fails with the reason (no other aligner stands in). CPU, as RCam (Halide).
    bool  rcam63_align_enabled       = false;
    // The 6.3 aligner's tile size (tuning key "rcam63_align_tile"; NOT RCam): 0 = RCam 6.3's SNR rule
    // (mfm_align_tile_size), else forced 16 / 32 / 64. The app sets 64 for Night mode and Astrophotography.
    int   rcam63_align_tile          = 0;
    // "RCam 8.4 Alignment (exact)" (tuning key "rcam84_align"; inside rcam63_align_enabled, default on): RCam 8.4.167's
    // aligner (core/rcam84/align, the 8.4 replica's, bit-exact) replaces RCam 6.3's: int16 gray with the [1 2 1] tent
    // and the black FMA, the exposure gain X_base / X_k, LK steps clamped to 1 px, the global-motion candidate between
    // levels, the final regrid on the frame's offset grid (8.4's tables) with its 3x3 median, then ConvertAlignment's
    // second median; 8.4's merge tile layout and flow_scale_offset. Same tile choice (rcam63_align_tile / SNR rule). Off =
    // RCam 6.3's aligner + 8.4's grid jitter as before. CPU, as RCam (Halide).
    bool  rcam84_align_enabled       = true;
    // "Fix 8.4 Flow Lookup" (tuning "rcam84_lookup_fix"): RCam 8.4's rejection / merge read the 8.4 flow texture through
    // flow_scale_offset = (grid jitter / GW, GH) only, while its aligner measured tile t over a window centred on
    // 8 t + layout.ox + 7.5 - jitter (12 MP: layout (-12, -16)); every pixel then takes the vector of a tile 8 / 12 grey px
    // up-left (tile-border artifacts, extra misalignment under rotation). On: the lookup adds the layout origin and half
    // window, so each pixel reads the tile whose window is centred on it (default). Off = RCam 8.4 exactly. Used by the 8.4
    // alignment in this app's merge (rob63s::align_frame) and by RCam 8.4 MFSR (mfm84::EngineOptions::flow_lookup_centred).
    bool  rcam84_lookup_fix          = true;
    // RCam 8.4 merge (tuning "rcam84_merge", default on; needs rob84s_enabled): RCam 8.4.167 MFM's own guide-pass
    // structure tensor + kernel covariance, merge pass, accumulated mask and normalise (rob84s.h) replace this app's
    // kernels and merge; bit-identical to the 8.4 replica on the same frames and flow. Off = the app's merge.
    bool  rcam84_merge_enabled       = true;
    // set by the pipeline when the shot runs the 8.4 merge: this app's merge passes are skipped (not a setting)
    bool  rcam84_merge_active        = false;
    // Robustness (tuning "rcam_rejection", default on). Off = every frame is merged at full weight everywhere: the
    // RCam robustness masks (6.3 and 8.4) are replaced by 255 after they are computed, before the merge reads them;
    // same alignment and merge. Astrophotography always keeps it on.
    bool  rcam_rejection_enabled     = true;
    // CNN Robustness (tuning "rob_cnn", default off; core/rob_cnn): a small learned network grades each comparison frame
    // per guide pixel from the reference's and the frame's guides at the merge's displacement, after removing the
    // expected noise, and its weight replaces the 6.3 / 8.4 robustness mask (written where Robustness off writes 255;
    // the 8.4 mask gets its 2 x 2 mean). Same alignment and merge. Ignored with Robustness off; astro keeps it off.
    bool  rob_cnn_enabled            = false;
    // "Handheld MFSR Merge" (tuning "ssr_merge", default off; core/ssr, MIT): the whole burst through the 2026
    // revision of Lafenetre's handheld multi-frame super-resolution (Wronski et al. 2019), reproduced stage for stage
    // (core/ssr/ssr_engine.h), in place of this app's alignment, robustness and merge. Reference = frame 0; 1x / 2x
    // (Config::scale). Reads the frames' sensor values (Image::dn: both loaders keep them while this is on) and the
    // DNG NoiseProfile (noise_profile_raw). A failure fails the burst with the reason. Not in Astrophotography.
    bool  ssr_merge_enabled          = false;
    // "Handheld MFSR Grid Offset" (tuning "ssr_grid_offset", default off = the merge exactly as published): with
    // ssr_merge_enabled, every comparison frame is aligned on a tile grid shifted by its own offset (core/grid_offset.h,
    // whole guide px, up to half the 8 px flow-grid step) and the merge reads its flow through the same shift, so tile
    // border steps fall in a different place in every frame and average out (ssr::Input::grid_offset).
    bool  ssr_grid_offset_enabled    = false;
    // Handheld MFSR kernel overrides (tuning "ssr_k_detail" / "ssr_k_denoise"; <= 0 = the merge's own per-shot value,
    // the published behaviour): the fusion kernel's base size and its widening in flat areas (ssr::Input::k_detail)
    float ssr_k_detail               = -1.0f;
    float ssr_k_denoise              = -1.0f;
    // "RCam 8.4 MFSR" (tuning "mfsr84", default off; core/rcam84/mfsr84_pipeline.h): the whole burst through the
    // RCam 8.4.167 MFM engine (core/rcam84/mfm/mfm84_engine.h, the same code as the 8.4 reference program: shot-level
    // frame selection, alignment, robustness, merge and resolve), in place of this app's alignment, robustness and merge.
    // Always a 2x DNG: the full frame merged onto the 2x output grid (e.g. 4032 x 3024 -> 8064 x 6048), the first 8
    // frames. Reads RCam's tuning from the user-imported library (mfsr84_lib_path) and the GPU-model tables
    // (rcam_rob84_alu_path). A failure fails the burst with the reason (no fallback). Not in Astrophotography.
    bool  mfsr84_enabled             = false;
    std::string mfsr84_lib_path;
    // its tuning (Settings): every value < 0 = RCam's own per-shot value (the exact path). mfsr84_rob in the order of
    // mfsr84_rob_name() (core/rcam84/mfsr84_pipeline.h): tuning keys "mfsr84_rob_<name>"; k_detail / k_denoise: tuning
    // keys "mfsr84_k_detail" / "mfsr84_k_denoise" (the merge kernel's base size and its widening in flat areas)
    float mfsr84_rob[15]             = {-1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1};
    float mfsr84_k_detail            = -1.0f;
    float mfsr84_k_denoise           = -1.0f;
    // tuning "mfsr84_resolve" (default true = RCam's resolve, the exact path); false = the merge without the resolve
    // (mfm84::EngineOptions::resolve: the merged colour everywhere, no demosaic blend where few frames merged)
    bool  mfsr84_resolve             = true;
    // tuning "mfsr84_save_reference" (default off): also <stem>_reference.dng, the selected base frame alone through the
    // same engine and settings (core/rcam84/mfsr84_pipeline.h)
    bool  mfsr84_save_reference      = false;
    // "RCam 9.8 MFSR" (tuning "mfsr98", default off; core/rcam98/mfsr98_pipeline.h): the whole burst through the RCam 9.8
    // MFM engine (own code, every tuning number embedded: no library import), a 2x DNG; the fast kernels on Metal
    // (tuning "mfsr98_exact": the exact GPU model, which needs mfm84_alu.bin / rcam_rob84_alu_path). Takes precedence
    // over mfsr84_enabled. No fallback. Not in Astrophotography. Tuning "mfsr98_resolve" (default true = the exact path); "mfsr98_save_reference" (default off):
    // also <stem>_reference.dng, the selected base frame alone through the same engine and settings.
    bool  mfsr98_enabled             = false;
    bool  mfsr98_resolve             = true;
    bool  mfsr98_save_reference      = false;
    bool  mfsr98_exact               = false;
    // "Fix 9.8 Flow Lookup" (tuning "mfsr98_lookup_fix", default on): RCam 9.8, like 8.4, looks each pixel's motion up
    // through flow_scale_offset = grid jitter / GW only, so every pixel takes the vector of the tile whose window is
    // centred about (layout origin + half window) grey px up-left of it ((8, 6) for the 2x crop, (8, 12) at 12 MP).
    // On = mfm98::EngineOptions::flow_lookup_centred (each pixel reads the tile centred on it). Off = RCam 9.8 exactly.
    bool  mfsr98_lookup_fix          = true;
    // its tuning (Settings): every value < 0 = the reference's own per-shot value. mfsr98_rob in the order of
    // mfsr98_rob_name() (core/rcam98/mfsr98_pipeline.h): tuning keys "mfsr98_rob_<name>"; k_detail / k_denoise: tuning
    // keys "mfsr98_k_detail" / "mfsr98_k_denoise" (the merge kernel's base size and its widening in flat areas)
    float mfsr98_rob[15]             = {-1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1};
    float mfsr98_k_detail            = -1.0f;
    float mfsr98_k_denoise           = -1.0f;
    // Forward-Backward Check (tuning "align_fb_check", default off; this app's own, RCam has none; with the RCam
    // aligner, 6.3 or 8.4): each frame is also aligned the other way (the reference to the frame, same aligner and
    // layout). A flow tile whose shift, followed by the backward shift where it lands, does not come back within
    // align_fb_tolerance raw px of its start gets no shift at all (0). Roughly doubles the alignment time.
    bool  align_fb_check_enabled     = false;
    float align_fb_tolerance         = 1.0f;   // raw px (tuning "align_fb_tolerance")
    // Robustness Values (RobValues above): the 6.3 and 8.4 rejection constants; astro always uses the defaults
    RobValues rcam63_rob = RobValues::defaults63();
    // Biquadratic Sampling (tuning "rcam_biquadratic", default off): the 6.3 and 8.4 robustness samples the reference's
    // filtered guide and the aligned alternate frame with the Dodgson biquadratic of |texel| (3 x 3, RCam 8.4's
    // SampleBiquadraticAbsolute) instead of the B-spline bicubic (4 x 4). Only the sampling changes: same sqrt guide,
    // noise LUT and constants. Astrophotography always keeps the bicubic.
    bool  rcam_biquadratic_enabled   = false;
    RobValues rcam84_rob = RobValues::defaults84();
    // Resources/rcam63/mfm63_alu.bin in the app bundle (the GPU-model tables; empty: environment variable ROB63_ALU, PC).
    std::string rcam_rob63_alu_path;
    // "Newer Robustness (8.4)" (tuning key "rcam84_robustness"; only with the RCam robustness): the per-frame weight
    // is RCam 8.4.167 MFM's (core/rob84s, the 8.4 replica's passes) on the SAME flow texture the 6.3 path grades, at
    // quarter resolution, read by the merge with the 8.4 merge shader's rule. Off = RCam 6.3's (rob63s) as before.
    bool  rob84s_enabled             = false;
    // Resources/rcam84/mfm84_alu.bin in the app bundle (8.4 GPU-model tables; empty: environment variable ROB84_ALU, PC).
    std::string rcam_rob84_alu_path;
    // "Reject High-Frequency Artifacts" (tuning key "rcam_hf_reject"; the RCam robustness, 6.3 and 8.4): the paper's
    // High Frequency Artifacts Removal on top of the RCam rejection. A guide pixel whose REFERENCE patch is almost all
    // high frequency (hf_artifact_map: noise-corrected 5x5 low-pass variance loss > rcam_hf_loss_threshold, where the
    // texture SNR > rcam_hf_texture_snr) AND whose flow is irregular (the flow texture's local flow variation above the
    // RCam motion-prior threshold, the test that drives the motion boost) is fully rejected before the dilate.
    bool  rcam_hf_reject_enabled     = false;
    float rcam_hf_loss_threshold     = 0.75f;   // 0..1 (1 = never)
    float rcam_hf_texture_snr        = 4.0f;    // signal variance / noise variance needed before a patch is tested
    // The burst's lowest ISO (RCam's exposure normalisation X = exposure ms x ISO / min ISO); 0 = unknown: the pair's
    // lower ISO. Set by the burst entry points (DNG paths, captured frames).
    double rcam_rob_min_iso          = 0.0;
    // The reference DNG's AsShotNeutral as its exact rationals (RCam's AwbInfo gains are f32(1 / neutral)); set by the
    // DNG loader for the reference frame. Without it rob63s uses 1 / white_balance.
    bool   has_as_shot_neutral       = false;
    double as_shot_neutral[3]        = {1.0, 1.0, 1.0};
    // "RawLens MFSR merge" (tuning key "rawlens_mfsr"): the whole burst through RawLens's own MFSR (core/rawlens,
    // core/rawlens_pipeline.h; Vulkan via MoltenVK) in place of this app's alignment, robustness and merge: continuous
    // B-spline motion + soft rejection, minimum kernel width 0.64 px, colour-difference reconstruction (R/B kernels
    // 1.5x wider at 2x), RawLens app tuning. Reference = frame 0; 1x and 2x (Config::scale). The other merge options
    // do not apply to it. If it cannot run, the standard merge produces the DNG (the status says why).
    bool  rawlens_mfsr_enabled       = false;
    // MFSR alignment tile size: 0 = RawLens's SNR rule (64 / 32 / 16), else 16 / 32 / 64. Not in Settings.
    int   rawlens_mfsr_tile_size     = 0;
    // The bundled folder of the MFSR SPIR-V modules (app bundle "spv"; core/rawlens/srp/spv).
    std::string rawlens_spv_dir;
    // Set only by the pipeline on that second pass (no profile report, no side files). Not a tuning knob.
    bool  internal_reference_pass    = false;
    // Like rcam_mfm_raw_res, but the guide statistics are Dodgson x2 upscaled +
    // flow-warped all the way to the MERGE-OUTPUT grid (scale x the input frame, e.g.
    // ~48MP at scale 2) and R + the 5x5 ComputeLocalMin are computed per OUTPUT pixel
    // -- one robustness weight for every merged pixel, which the merge then reads 1:1
    // (nearest). Same operator as the raw-res path, only the target grid is finer
    // (8x the guide detail vs 4x for raw-res). Mutually exclusive with rcam_mfm_raw_res:
    // when BOTH are set this one wins (raw-res is ignored) -- they target different grids
    // and cannot both drive the mask at once. Heavier: ~195MB mask/frame at 48MP, built
    // transiently per comparison frame (forces the non-resident merge path, like raw-res).
    // Off by default. Requires robustness_rcam_enabled.
    bool  rcam_mfm_merge_res       = false;
    // Bilinearly upsample the GUIDE-res rcam mask to the merge-output grid: R and the
    // 5x5 are still computed on the ~3MP guide (unchanged), but the merge samples that
    // guide-res mask BILINEARLY per output pixel instead of nearest -- so every one of
    // the ~48MP output pixels gets a distinct (interpolated) rejection weight rather
    // than one weight per ~4x4 block. Zero extra memory (interpolated at fetch time).
    // This is the merge's existing bilinear fetch (= merge_robustness_bilinear) exposed
    // as a rcam toggle. Only applies to the guide-res mask (ignored when
    // rcam_mfm_raw_res is on, which already has a per-raw-pixel mask). Off by default
    // (nearest). Requires robustness_rcam_enabled.
    bool  rcam_mfm_bilinear_upscale = false;
    // Extra darkening pass: apply one additional HARD 5x5 ComputeLocalMin
    // (R_hat(p) = min over the 5x5 window around p) ON TOP of the §7 result, on either
    // rcam branch (guide-res or raw-res). Because min(window) <= center, turning this on
    // can only lower weights -- it grows every rejection into its 5x5 neighbourhood, so
    // the mask always gets DARKER (never brighter). Off by default. Requires
    // robustness_rcam_enabled.
    bool  rcam_mfm_min5x5         = false;
    // Size n of the hard ComputeLocalMin window used by the rcam resample-path §7
    // min AND the rcam_mfm_min5x5 extra-darkening pass: R_hat(p) = min over the
    // n x n neighbourhood. 5 = the paper's literal 5x5; larger (6,10,20,...) grows
    // each rejection into a wider neighbourhood (darker, more conservative). Spans
    // exactly n samples/axis, centred. Clamped to >= 1. Implemented separably so
    // large n stays cheap. Only affects the rcam path.
    int   rcam_mfm_min_window     = 5;
    // RCam's #ifdef REJECTION_ONLY variant of BaseFrameRefColor + Rejection: sample
    // the guide-res reference AND the warped comparison with SampleBiquadraticAbsolute
    // (Dodgson biquadratic -- RCam's shader calls it "a slightly sharper alternative to
    // bicubic") instead of the smoothing cubic B-spline, and use the biquadratic
    // kFilterVarianceScale pair (rcam_mfm_k_rgb_biquad/k_green_biquad = 0.0976597/0.25)
    // in place of the bicubic pair. Sharper sampling = larger d at a given sub-pixel flow
    // error, so slight misalignments are more likely to be rejected. Only affects the
    // GUIDE-RES path (both upsample toggles off); the raw/merge-res paths already Dodgson-
    // sample. Off by default (bicubic B-spline = the exact non-REJECTION_ONLY match).
    // Requires robustness_rcam_enabled.
    bool  rcam_mfm_rejection_only = false;
    // Motion-field bilinear interpolation for the RCam path. Block matching gives one
    // vector per tile; read nearest, the warp is piecewise constant and rotation /
    // sub-pixel motion leave a staircase at every tile boundary. ON: the per-tile
    // vectors are bilinearly interpolated between tile centres (tile t's centre at raw
    // (t+0.5)*tile_size, edge-clamped; FlowField::sample_bilinear / rcam_tile_bilinear /
    // flow_sample_bilinear) into one smooth per-pixel field, and BOTH consumers fetch
    // it: the merge's sample placement (kernel regression) AND every rcam mask warp
    // (the MFM operator on CPU + Metal incl. its motion extent, the guide-res
    // fallback, the raw-res stats warp, rob_make_mask), so the mask grades exactly the
    // fetch the merge performs. OFF (default): both take the containing tile's vector
    // (RCam's alt_flow_texture is NEAREST). Dense / affine flow still take precedence.
    // Requires robustness_rcam_enabled -- see rcam_flow_bilinear_active().
    bool  rcam_mfm_flow_bilinear = false;
    // Structure match (RCam robustness add-on, off by default): compare the reference's
    // structure tensor (core/structure_map.h) with the comparison frame's tensor at the
    // flow-warped location -- edge-direction mismatch weighted by how edge-like both are
    // (sqrt(coh_r coh_c) |sin dtheta|), plus |log| of the signal-strength ratio, both on
    // the noise-subtracted tensors and only where either side has structure clearly
    // above noise (trace > noise_k x the noise trace). The factor
    //   S = exp(-0.5 ((D_strength / tau_strength)^2 + (D_angle / tau_angle)^2))
    // is local-min spread over rcam_structure_min_window half-res px and MULTIPLIES the
    // finished RCam mask (guide-, raw- or merge-res). Catches moved / appeared /
    // re-textured content and multi-pixel misalignment; a sub-pixel slip of an edge
    // leaves the tensor unchanged by construction.
    bool  rcam_structure_match = false;
    float rcam_structure_sigma = 1.5f;         // tensor integration scale, half-res px
    float rcam_structure_tau_strength = 0.7f;  // |log strength ratio| at 1 std (0.7 ~ 2x)
    float rcam_structure_tau_angle = 0.35f;    // coherence-weighted |sin dtheta| at 1 std (~20 deg)
    float rcam_structure_noise_k = 1.f;        // structure must exceed k x noise trace to count
    int   rcam_structure_min_window = 3;       // local-min spread of S (half-res px; 1 = off)
    bool rcam_flow_bilinear_active() const {
        return robustness_enabled && robustness_rcam_enabled && rcam_mfm_flow_bilinear;
    }

    // Edge-misalignment rejection. Attenuates the robustness weight ONLY where
    // the reference and the (flow-warped) comparison actually disagree at an
    // edge: it measures the sub-pixel shift along the edge normal and a genuine
    // doubled edge, so a correctly aligned edge -- however sharp -- is kept at
    // full weight (unlike motion_geom_reject, which rejects a fraction of clean
    // thin lines). Every term is a DIFFERENCE between the two frames, with the
    // gradient only a multiplier, so it cannot manufacture a rejection from edge
    // strength alone. Soft weights 1/(1+(z/z0)^2). Off by default.
    bool  edge_misalign_enabled = false;
    float edge_misalign_edge_snr = 4.0f;   // edge must clear this * noise sigma
    int   edge_misalign_radius = 3;        // normal-profile half-length (<=4)
    float edge_misalign_shift_z = 2.0f;    // shift-damage scale
    float edge_misalign_ghost_z = 3.0f;    // secondary-peak-excess scale
    float edge_misalign_min_conf = 0.0f;   // floor on the confidence

    // Learned refinement of the analytic mask (kRobustnessRefineChannels
    // above; robustness_nn.h's *_refine_* entry points; tools/rob_refine).
    // Runs on top of everything else -- Eq. 5-9, the s1/s2 prior, the
    // ambiguous-match demotion, motion_geom_reject above and Eq. 9's minimum
    // -- and can only take mask away:
    //
    //     R_final = R * (1 - refine_max_reduction * (1 - q_keep))
    //
    // R == 0 therefore stays 0 whatever the network says, and no pixel loses
    // more than refine_max_reduction of its weight. Off by default, and
    // falls back to leaving R untouched whenever the model is missing or
    // fails to load, so enabling it can never leave the pipeline maskless.
    bool  robustness_refine_nn_enabled = false;
    // The build-105 "new" darken-only mask refiner (tools/nn_mask_refine, core/
    // rob_mask_nn.h). A tiny 9-feature net trained on synthetic bursts with
    // deliberately corrupted alignment vectors; measured +6.4% merged-MSE on
    // held-out synthetic data. Computes its features from the full-res FFT grey
    // in the net's own grayscale training domain (so no retrain), and its key
    // input is a multi-frame CONSENSUS (mean of all aligned comparison greys)
    // -- the outlier signal the analytic mask lacks -- so it needs the
    // consensus pre-pass. Darken-only: R' = R * g, g in [0,1]. OFF by default;
    // distinct from robustness_refine_nn_enabled (the older 47-feature net).
    bool  rob_mask_nn_enabled = false;
    // Consensus refiner (core/cref.h): a ~2.2k-weight CNN that refines the finished
    // robustness mask (Wronski / Alg. 6 or RCam) from each frame's fine structure vs the
    // reference AND vs the leave-one-out consensus of the other aligned frames (which
    // separates sub-pixel slips from aliasing), able to lower or raise the mask. Needs
    // the consensus pre-pass (decodes + aligns every frame twice) and host-side masks.
    // No-op until trained weights are compiled in (core/cref_weights.h). OFF by default.
    bool  cref_enabled = false;
    // Demosaiced-reference fallback (core/ref_demosaic.h). Where the comparison
    // frames are rejected the output is the reference alone, built per colour from
    // its own Bayer sites -> colour fringes / zipper. With this on, the reference
    // is demosaiced once per burst (edge-directed) and its merge contribution is
    // blended toward the kernel-weighted demosaiced RGB by t = smoothstep(lo, hi,
    // share), share = the reference's fraction of the pixel's total merge weight
    // (1 = everything rejected; ~1/N = every frame merged). Below lo the merge is
    // bit-identical. Works with the Wronski and RCam masks. OFF by default.
    // HF-artifact NN (core/hfnn.h): a ~1.4k-weight CNN that replaces the HF artifact
    // rejection rule -- only where the reference is HF / repeated-pattern texture
    // (variance loss > hfnn_gate, soft over +-0.1) it decides from this frame's warped
    // grey vs the reference, the tile-flow disagreement and the texture measure whether
    // the frame is misaligned there. No multi-frame consensus, so no pre-pass / second
    // alignment. Forces hf_artifact_removal_enabled off for the burst. OFF by default;
    // a no-op until trained weights are compiled in (core/hfnn_weights.h).
    bool  hfnn_enabled = false;
    float hfnn_gate = 0.35f;
    // Logit offset subtracted from the network output: + = stricter (rejects more),
    // - = more lenient. 0 = the validated operating point baked into the weights
    // (pattern px: RCam catch 82% / false 20%, Wronski 79% / 21%).
    float hfnn_strictness = 0.f;
    // Misalignment-artifact NN (core/mann.h): a ~2.6k-weight CNN that runs ONLY on tiles
    // whose flow is irregular (3x3 tile-flow spread M above the RCam motion threshold x
    // mann_gate, soft over 0.75-1.25x) and decides there from low-pass variance loss
    // (reference, comparison, difference, pair) and local structure whether the frame
    // leaves a shifted / doubled edge or a tile stair (aperture problem). No consensus,
    // no second alignment. Forces hf_artifact_removal_enabled, hfnn_enabled and the
    // MFM Unblocker off for the burst. OFF by default. Trained weights in
    // core/mann_weights.h (runs/mann1 best, 60-min budget on 148 bursts incl. edge scenes).
    bool  mann_enabled = false;
    float mann_gate = 1.0f;          // x the motion threshold (lower = more tiles checked)
    float mann_strictness = 0.f;     // logit offset: + rejects more, - fewer
    // Forward-backward flow confidence (core/fb_confidence.h): per tile, the backward
    // displacement comparison -> reference is measured at the forward destination and
    // the round-trip error e (raw px; across-edge part only, noise-corrected) becomes
    // C = exp(-e^2 / (2 tau^2)), which MULTIPLIES the robustness mask after every other
    // mask stage (Wronski, RCam, NN refiners). tau 0.75: e 0.3 -> 0.92, 1.5 -> 0.14,
    // 4 -> 0. Local mode (default): a few LK steps per tile from the comparison side,
    // no pyramid, one float per tile. fb_conf_full: an independent backward align()
    // (~2x alignment time, one transient pyramid). OFF by default.
    bool  fb_conf_enabled = false;
    bool  fb_conf_full = false;
    float fb_conf_tau_px = 0.75f;
    int   fb_conf_iters = 6;
    float fb_conf_noise_k = 2.0f;    // x the noise-only expected error^2 subtracted
    int   fb_conf_subdiv = 4;        // check each tile in subdiv x subdiv patches (1 = whole tile)
    // Burst consensus (core/burst_consensus.h): after all frames are aligned, a tile's
    // shift in one frame is trusted only if the OTHER frames agree -- each frame's camera
    // motion (robust affine) is removed, and the tile's remaining local motion must lie
    // on the smooth path the other frames (and the reference at 0) trace over time.
    // Disagreement d (raw px, across-edge only, noise-corrected) -> C = exp(-d^2/2tau^2)
    // multiplied into that frame's mask before the merge. Vectors only: no extra
    // alignment, no extra images. Forces the banded merge (online merges frames before
    // all vectors exist). OFF by default.
    bool  fb_consensus_enabled = false;
    // Forward-backward + consensus: count the FULL disagreement, including slides ALONG an
    // edge (default: only the across-edge part, weighted by the local structure). Along a
    // straight uniform edge that part is unmeasurable, so this also rejects good edges.
    bool  fb_conf_along_edges = false;
    float fb_consensus_tau_px = 0.75f;
    bool  ref_demosaic_fallback = false;
    // RCam robustness: the reference is fully demosaiced exactly where no comparison frame contributed any merge weight
    // (a hard rule; every other pixel keeps the plain merge). Turns the fallback above on with that rule.
    bool  ref_demosaic_hard = false;
    // RCam robustness: drop comparison frames that are blurrier than the reference (core/blur_gate.h): a frame whose
    // fine-detail energy is below blur_drop_ratio x the reference's is not aligned or merged.
    bool  blur_drop_enabled = false;
    float blur_drop_ratio = 0.8f;
    float ref_demosaic_share_lo = 0.5f;
    float ref_demosaic_share_hi = 0.9f;
    // How the demosaiced reference is resampled onto the output grid where the fallback applies. On (default): a
    // clamped Catmull-Rom (bicubic) interpolation of the full-resolution demosaic at the output pixel's sample point,
    // each channel clamped to its 2x2 neighbours (sharp, no overshoot halos). Off: weighted by the merge's own 3x3
    // kernels, which at 2x are so narrow that each output pixel is nearly a copy of the nearest raw pixel (blocky).
    bool  ref_demosaic_bicubic = true;
    // The demosaic is built and used when either rule is on: the soft share rule (ref_demosaic_fallback) or the hard
    // no-comparison-weight rule (ref_demosaic_hard). A pixel's blend toward it is the larger of the two rules' weights.
    bool ref_demosaic_active() const { return (ref_demosaic_fallback || ref_demosaic_hard) && bayer_mode; }
    // tools/robust_nn: learned refinement R = sigmoid(logit(R0) + delta) of the
    // finished analytic mask, ~2.3k params (core/robust_nn_shared.h + _weights.h).
    // Trained on synthetic RAW bursts with exact ground-truth correspondence,
    // Ships v13 (round 1): trained on bursts built from real DNG scenes through
    // the app's own aligner / analytic mask / merge, against a GEOMETRIC ground-
    // truth mask (reject any sample whose misalignment paints a visible ghost, keep
    // every correctly aligned sample incl. aliased ones), misalignment-averse loss.
    // 93.4% agreement with that mask on clear pixels of held-out bursts. One fused Metal
    // kernel at guide resolution, features in threadgroup memory; ~36 MB extra
    // on a 12 MP burst. Bayer + linear guide only; declines (mask unchanged)
    // otherwise. OFF by default.
    // Match every comparison frame's brightness to the reference before alignment, robustness and merge,
    // from the frames' own exposure metadata: gain = (shutter x ISO of the reference) / (shutter x ISO of the
    // frame), one gain for all channels. Bursts whose exposure changes mid-burst (auto-exposure on the ZSL
    // ring, other camera apps: MEASURED 1/2000 s -> 1/2200 s inside one burst) otherwise read as misaligned
    // everywhere. Locked bursts have equal metadata -> gain exactly 1 -> untouched; no metadata -> untouched.
    // (A first version estimated per-site gains from image medians; camera motion biased them by several %
    // per channel and created the very mismatch it was meant to remove.)
    bool  exposure_match_enabled = true;
    bool  robust_nn_enabled = false;
    // v15 (tools/robust_nn, opt-in, needs robust_nn_enabled): pixel-seeing refinement over
    // its own v14 base, banded kernels rnn15_*. ~3x v14's mask-step GPU work and ~25 MB of
    // band buffers on a 12 MP burst; falls back to v14 whenever it cannot run.
    bool  robust_nn_v15_enabled = false;
    // Decisiveness of robust_nn: R' = clamp((R - below) / (above - below), 0, 1).
    // The net hedges (~0.3 on ghosts, ~0.7 on good samples) and the merge's
    // normalisation turns a 0.3 leak across several frames into most of the
    // pixel, so its output is sharpened to hard reject / full trust.
    // above <= below disables it (raw network output).
    // v17, v21 and v22 (same network size as v14) are tuned for the same cutoffs; v14 was tuned with exact 0/1 output:
    // below 0.20 -> 0, above 0.90 -> 1 (the setting at which it beat
    // v13 on missed misalignments, partial ghost weight, small shifts, rotations and over-rejection at once).
    float robust_nn_reject_below = 0.20f;
    float robust_nn_accept_above = 0.90f;
    // kappa. 1.0 lets the network veto a pixel outright; the default keeps a
    // quarter of the weight even where it is most certain, because the cost
    // of a wrong rejection (a correctly aligned, aliased, high-frequency
    // pixel silently dropped from the burst) is a permanent loss of the
    // detail super-resolution exists to recover, while the cost of a missed
    // artifact is one subtly doubled edge.
    float robustness_refine_max_reduction = 1.0f;
    // Dead zone on 1 - q_keep. Below this the pixel is left EXACTLY as the
    // analytic mask produced it, bit for bit.
    //
    // This is the sparsity control, and 0.2 is measured rather than guessed.
    // The network's target is the inverse-MSE optimal merge weight, which is
    // a little below 1 almost everywhere, so without a dead zone the stage
    // touches the whole frame for almost no benefit -- and a reduction applied
    // uniformly to every comparison frame is close to inert anyway, since the
    // merge normalises num/den and only the differences between frames
    // survive. Swept on eight held-out frames (tools/rob_refine/eval_refine.py),
    // at kappa 0.75, against the excess merged-pixel MSE the analytic mask
    // alone incurs:
    //
    //   dead   pixels moved   false rejection   share of the available gain
    //   0.00        100 %          0.01 %                100 %
    //   0.05         71 %          0.01 %                 98 %
    //   0.10         16 %          0.01 %                 89 %
    //   0.20        3.1 %          0.01 %                 77 %
    //   0.35        1.2 %          0.01 %                 63 %
    //
    // 0.2 buys three quarters of the benefit by touching three percent of the
    // frame, which is the trade this stage was asked for. Lower it to act more
    // broadly, raise it to act only on the strongest cases.
    float robustness_refine_deadzone = 0.05f;
    // Local flow disagreement, raw px, below which the learned refinement is
    // skipped and R is returned unchanged. 0 disables the gate.
    //
    // Measured on the merged image against a known ground truth: attenuating is
    // net harmful below ~1 px of per-tile flow error (-2.16 dB at 0.70 px) and
    // helpful above it (+3.12 dB at 3.09 px). See RefineParams::gate_px for why
    // -- briefly, this is a super-resolution merge and a sub-pixel offset is
    // information, which the R* target cannot represent.
    float robustness_refine_gate_px = 0.80f;
    // The same test asked of the NEIGHBOURHOOD rather than the pixel, which is
    // the form that actually removes the low-error regression: the per-pixel
    // gate alone recovered +0.94 dB of it and left -1.22 dB, because a frame at
    // 0.8 px mean error still has ~23% of its pixels above the per-pixel
    // threshold and those are the costly ones. See RefineParams::reg_gate_px.
    // 0 disables. One-sided: it can only leave R alone.
    float robustness_refine_regional_gate_px = 1.00f;

    // The accumulated-robustness adaptive denoiser was removed; the reference
    // merge no longer enlarges its kernel from the accumulated robustness.
    // How the burst is merged. 0 = pick by working-set size, 1 = force banded
    // (accumulate a band at a time, every frame resident across the merge),
    // 2 = force online (one full-size accumulator, each frame released as soon
    // as it is merged, so the working set is flat in frame count).
    //
    // Not simply "online is better": the online accumulator scales with OUTPUT
    // pixels, so at 2x it costs four times what it does at 1x and loses to
    // banding until the burst is long. 0 compares the two and picks.
    int   merge_arch = 0;
    // Windows D3D11 GPU merge backend (core/d3d11_merge.cpp). When true and a
    // D3D11 compute device is available, the comparison-frame merge accumulation
    // runs on the GPU (e.g. an AMD Radeon) instead of the CPU; the reference pass
    // stays on the CPU, and any unsupported frame config silently falls back to
    // the CPU accumulate. Results are close to but NOT bit-identical to the CPU /
    // Metal paths. No effect on Apple (Metal) or where no D3D11 GPU exists.
    bool  merge_backend_d3d11 = false;
    // Total frames in the burst, filled in by the pipeline rather than tuned.
    // The reference-kernel enlargement is derived from this and the accumulated
    // robustness, so there is no threshold to set. 0 means unknown, which
    // disables the enlargement rather than guessing.
    int   burst_frame_count = 0;

    // Merge / steerable kernels.
    KernelShape  kernel = KernelShape::Steerable;
    // Merge-kernel selection law. Python 1.4 defaults to 'linear' (a continuous
    // anisotropy ramp); 460-main uses 'hard_threshold' (snap past A=1.95). They
    // coincide at A==1 and A==2 and differ only for moderately anisotropic tiles.
    SelectionLaw selection = SelectionLaw::Linear;
    // Merge-kernel structure tensor from 16 gradients instead of 4 (core/tensor16_shared.h):
    // RCam's ComputeStructureTensorFromGreen -- per Bayer quad, four green-derived gradients
    // (blue site, red site, two green diagonals) at each of 2x2 positions, averaged and
    // rotated 45 degrees -- on GAT-domain greens, in the standard estimator's units, then the
    // usual compute_k / covariance. Not RCam's covariance or merge kernel (rcam_mfm_kernel).
    // Bayer only; off = the 2x2-cell gradients of the quad-averaged grey (4 gradients).
    bool  kernel_tensor16 = true;
    // Coarse gradient-overlay frame gate (core/frame_gate.h). At the coarsest pyramid level
    // only, each comparison frame's gradient image is aligned to the reference's with the
    // pipeline's own block matching (radius frame_drop_radius) and laid over it tile by tile.
    // A structured tile whose edges still do not coincide (normalized gradient correlation
    // below frame_drop_tile_score) means rotation or parallax; the frame is dropped from the
    // merge when more than frame_drop_max_bad_pct % of the structured tiles are like that
    // (0 = any one). At least frame_drop_min_frames frames (reference included) are merged.
    bool  frame_drop_enabled = false;
    int   frame_drop_radius = 9;
    float frame_drop_tile_score = 0.7f;
    float frame_drop_max_bad_pct = 0.f;
    int   frame_drop_min_frames = 2;
    bool  snr_auto_tune = true; // Python always runs update_snr_config
    float k_detail  = 0.17f;  // SNR lerp [0.33, 0.25] when snr_auto_tune
    float k_denoise = 0.0f;   // SNR lerp [5.0, 3.0] when snr_auto_tune
    float D_th      = 0.76f;  // overwritten by SNR lerp [0.81, 0.71]
    float D_tr      = 1.12f;  // overwritten by SNR lerp [1.24, 1.0]
    float k_stretch = 4.0f;
    float k_shrink  = 2.0f;

    CFA cfa;

    // JPEG / preview rendering. Never affects the linear DNG, which is always
    // written from the unmodified merge.
    IspParams isp;
    // Raw AsShot-style gains (cam_mul), same as Python camera_whitebalance.
    // Load applies k = wb[c]/wb[G]; robustness guide undoes with wb[c] (raw).
    float white_balance[3] = {1.f, 1.f, 1.f};
    // True after load_raw applies per-channel black + WB like Python utils_dng.
    // Merge output is then already white-balanced — preview/bake/DNG AsShot must
    // not apply those gains again (use 1,1,1 for display / private tag).
    bool  raw_prewhitened = false;
    // Ref-frame blacks (per color R,G,B) + white; reused for all burst frames.
    bool  has_black_levels = false;
    float black_levels[3] = {0.f, 0.f, 0.f};
    float white_level = 0.f;

    int   orientation = 1;
    bool  has_color_matrix = false;
    float color_matrix[9] = {1,0,0, 0,1,0, 0,0,1};
    bool  has_cam_to_srgb = false;
    float cam_to_srgb[9] = {1,0,0, 0,1,0, 0,0,1};
    bool  bake_srgb = false;
    // Codec for the output DNG image strip. All three are lossless -- the
    // decoded uint16 samples are identical to the bit -- so this trades only
    // file size against write cost, never quality.
    //
    // Measured on a 48MP merge (8064x6048x3, 292.6MB of samples), encode cost
    // on a 12-core desktop:
    //   NONE     292.6MB   no CPU at all, but every byte hits the filesystem
    //   LJPEG    172.6MB   -41%. 2.94s single-threaded, 0.50s across 12 cores
    //                      (strips are independent streams, so it scales);
    //                      decode 0.75s. Costs some CPU against NONE and saves
    //                      120MB of writes -- and of dirty pages, which is what
    //                      jetsam actually counts on iOS.
    //   DEFLATE  256.8MB   only at zlib level 6; at the Z_BEST_SPEED this used
    //                      to run it produced 294.6MB -- LARGER than
    //                      uncompressed -- for ~8.6s of unparallelizable CPU,
    //                      because level 1 cannot model 16-bit sensor noise.
    //                      Strictly worse than LJPEG on both axes; kept only
    //                      for reading old files and for comparison.
    enum DngCodec : int {
        DNG_CODEC_NONE    = 0,   // Compression = 1
        DNG_CODEC_LJPEG   = 1,   // Compression = 7  (lossless JPEG, SOF3)
        DNG_CODEC_DEFLATE = 2,   // Compression = 8  (Adobe Deflate / ZIP)
    };
    int   dng_codec = DNG_CODEC_LJPEG;
    // Store the output DNG UN-white-balanced (real AsShotNeutral) instead of
    // baking the WB gains into the pixels. The pipeline merges in
    // pre-white-balanced space (Python utils_dng order), so gains of R~2.06 /
    // B~1.84 were applied BEFORE the 16-bit ceiling: any red highlight above
    // ~0.49 of raw full scale clipped at the DNG write even though the sensor
    // never clipped it -- about 1.05 stops of red and 0.9 of blue headroom lost
    // vs the input DNGs, with a magenta cast where it clipped. With this on the
    // encoder divides each channel by its gain before the clamp and the writer
    // emits AsShotNeutral=1/gain (its existing non-prewhitened branch), so
    // editors apply WB in float and their highlight recovery sees everything the
    // sensor saw. The merge is untouched -- only the container changes -- and the
    // app's JPEG/preview re-multiplies the gains on load (self-describing via the
    // private WB tag), so it renders bit-identically.
    bool  dng_store_unwhitened = true;
    // Render the exported JPEG/PNG identically to Python 1.4's postprocess
    // (raw2rgb.py): camera->linear-sRGB matrix -> clip -> unsharp(r=3,a=1.5) ->
    // clip -> sRGB, no tone-map / preset LUT. Bypasses the calibrated
    // Lightroom-fitted render. See render_match_python14. Only affects the
    // JPEG/preview, never the DNG.
    bool  jpeg_match_python14 = false;
    // Direct RAW app path: full-res streaming can reload the captured uint16 RAW
    // file instead of spilling/reloading an extra normalized-float cache copy.
    bool  stream_comp_raw_from_loader = false;

    std::string camera_make;
    std::string camera_model;
    // Capture-time EXIF, read from AVCapturePhoto's own metadata on capture.
    // 0 / empty = not available; the writer omits that tag rather than emitting
    // a false zero. Embedded in the output DNG's Exif sub-IFD so "which phone /
    // lens / ISO / shutter speed was this shot with" survives in the file.
    float capture_iso = 0.f;               // ISOSpeedRatings
    float capture_exposure_seconds = 0.f;  // ExposureTime
    float capture_f_number = 0.f;          // FNumber
    float capture_focal_length_mm = 0.f;   // FocalLength
    std::string capture_lens_model;
    std::string capture_datetime;          // "YYYY:MM:DD HH:MM:SS", EXIF format

    int num_threads = 0;      // 0 => hardware_concurrency
    bool use_gpu = false;     // opt-in Vulkan compute merge (experimental)
    std::string debug_string_capture;  // captured metadata (e.g., NoiseProfile), written to .log file
};

inline f32 clampf(f32 v, f32 lo, f32 hi) { return v < lo ? lo : (v > hi ? hi : v); }

inline int round_pixel4a_noise_curve_iso(f32 iso) {
    if (!std::isfinite(iso) || iso <= 0.f)
        iso = 100.f;
    const double n = std::round(std::log2((double)iso / 100.0));
    int rounded = (int)std::lround(100.0 * std::pow(2.0, n));
    if (rounded < 50) rounded = 50;
    if (rounded > 3200) rounded = 3200;
    return rounded;
}

inline void apply_pixel4a_noise_profile(Config& cfg, f32 iso) {
    constexpr f32 kPixel4aAlphaIso100 = 1.80710882e-4f;
    constexpr f32 kPixel4aBetaIso100  = 3.1937599182128e-6f;
    if (!std::isfinite(iso) || iso <= 0.f)
        iso = 100.f;
    const f32 scale = iso / 100.f;
    // Pixel 4a uses the same profile for all channels (no per-channel differentiation).
    const f32 a = kPixel4aAlphaIso100 * scale;
    const f32 b = kPixel4aBetaIso100 * scale * scale;
    for (int c = 0; c < 3; ++c) {
        cfg.alpha_dng[c] = a;
        cfg.beta_dng[c] = b;
    }
    cfg.has_noise_profile = true;
}

inline f32 smoothstepf(f32 edge0, f32 edge1, f32 x) {
    if (edge1 <= edge0) return x >= edge1 ? 1.f : 0.f;
    f32 t = clampf((x - edge0) / (edge1 - edge0), 0.f, 1.f);
    return t * t * (3.f - 2.f * t);
}

} // namespace hhsr
