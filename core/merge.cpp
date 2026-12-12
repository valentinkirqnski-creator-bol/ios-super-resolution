#include "stages.h"
#include "parallel.h"
#include "linalg.h"
#include "grid_offset.h"
#include "rob63s/rob63s.h"
#include "rob63s_fetch_shared.h"
#include "ref_demosaic.h"
#ifdef __APPLE__
#include "metal_gpu.h"
#endif
#ifdef _WIN32
#include "d3d11_merge.h"
#endif
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <chrono>
#include <functional>

namespace hhsr {

namespace {

// The accumulated-robustness adaptive denoiser (reference-kernel enlargement
// driven by the per-pixel accumulated robustness) was removed: the reference
// merge now always reconstructs with a fixed radius-1 kernel and no denoise
// power, so no extra spatial smoothing is applied on top of the multi-frame
// merge.

// Guard against singular/near-singular covariance inversions producing
// infinitely sharp kernels. That can leave R/B denominators at zero while G
// receives weight, showing up as green or black speckles.
static inline void soften_inv_cov(f32& ixx, f32& ixy, f32& iyy) {
    constexpr f32 k_max_abs = 32.f;
    f32 m = std::max(std::fabs(ixx), std::max(std::fabs(iyy), std::fabs(ixy)));
    if (!(m > k_max_abs) || !std::isfinite(m)) {
        if (!std::isfinite(ixx) || !std::isfinite(ixy) || !std::isfinite(iyy)) {
            ixx = 2.f;
            ixy = 0.f;
            iyy = 2.f;
        }
        return;
    }
    f32 s = k_max_abs / m;
    ixx *= s;
    ixy *= s;
    iyy *= s;
}

static inline int cuda_round_to_int(f32 x) {
    return (int)std::lround(x);
}

static inline f32 sample_robustness_bilinear(const Image& robustness, f32 y, f32 x, int ch = 0) {
    if (robustness.h <= 0 || robustness.w <= 0) return 0.f;
    if (ch >= robustness.c) ch = robustness.c - 1;   // 1ch mask -> broadcast
    y = std::min(std::max(y, 0.f), (f32)(robustness.h - 1));
    x = std::min(std::max(x, 0.f), (f32)(robustness.w - 1));
    const int y0 = (int)std::floor(y);
    const int x0 = (int)std::floor(x);
    const int y1 = std::min(y0 + 1, robustness.h - 1);
    const int x1 = std::min(x0 + 1, robustness.w - 1);
    const f32 fy = y - (f32)y0;
    const f32 fx = x - (f32)x0;
    const f32 top = robustness.at(y0, x0, ch) +
                    (robustness.at(y0, x1, ch) - robustness.at(y0, x0, ch)) * fx;
    const f32 bot = robustness.at(y1, x0, ch) +
                    (robustness.at(y1, x1, ch) - robustness.at(y1, x0, ch)) * fx;
    return top + (bot - top) * fy;
}

// Bilinear cov sample + invert.
// ref (accumulate_ref): floor indices + modf fracs; invert_2x2 → I on singular.
// comp (accumulate): int() indices + modf fracs; raw 1/det.
static inline void interp_inv_cov(const CovField& covs, f32 kmap_i, f32 kmap_j,
                                  f32& ixx, f32& ixy, f32& iyy, bool raw_det,
                                  bool no_invert = false) {
    // math.modf: fractional part keeps sign of value
    f32 frac_x = kmap_j - std::trunc(kmap_j);
    f32 frac_y = kmap_i - std::trunc(kmap_i);
    int fx, fy;
    if (raw_det) {
        // Python accumulate: floor_x = max(int(kmap_j), 0) — no high clamp
        fx = std::max((int)kmap_j, 0);
        fy = std::max((int)kmap_i, 0);
    } else {
        // Python accumulate_ref: floor_x = int(max(math.floor(grey_pos), 0))
        fx = std::max((int)std::floor(kmap_j), 0);
        fy = std::max((int)std::floor(kmap_i), 0);
    }
    int cx = std::min(fx + 1, covs.w - 1), cy = std::min(fy + 1, covs.h - 1);

    const f32* tl = covs.at(fy, fx);
    const f32* tr = covs.at(fy, cx);
    const f32* bl = covs.at(cy, fx);
    const f32* br = covs.at(cy, cx);

    auto lerp2 = [&](int idx) {
        f32 top = tl[idx] + frac_x * (tr[idx] - tl[idx]);
        f32 bot = bl[idx] + frac_x * (br[idx] - bl[idx]);
        return top + frac_y * (bot - top);
    };
    f32 xx = lerp2(0), xy = lerp2(1), yy = lerp2(3);
    if (no_invert) {
        // RCam merge kernel: the field already holds the PRECISION (inverse covariance);
        // RCam bilinearly interpolates it and uses it directly (texture(kernel_covariance)
        // + UNPACK, no inversion). Return the interpolated precision as-is -- no invert, no
        // soften (RCam does neither).
        ixx = xx; ixy = xy; iyy = yy;
        return;
    }
    if (raw_det) {
        f32 det = xx * yy - xy * xy;
        if (std::fabs(det) > 1e-10f) {
            f32 inv_det = 1.f / det;
            ixx =  inv_det * yy;
            ixy = -inv_det * xy;
            iyy =  inv_det * xx;
        } else {
            ixx = 1.f;
            ixy = 0.f;
            iyy = 1.f;
        }
    } else {
        invert_sym_2x2(xx, xy, yy, ixx, ixy, iyy);
    }
    soften_inv_cov(ixx, ixy, iyy);
}

// Alg. 4 — matches handheld_super_resolution/merge.py accumulate().
// On Apple, merge_comp_band_metal runs the same math on GPU.
static void accumulate_comp(const Image& img, const FlowField& flow, const CovField& covs,
                            const Image& robustness, int tile_size,
                            Image& num, Image& den, int y0, const Config& cfg,
                            const Mask8* rob8 = nullptr, f32* fetch_out = nullptr) {
    const int band_h = num.h, Ws = num.w;
    const int lr_h = img.h, lr_w = img.w;
    const int nch = cfg.bayer_mode ? 3 : 1;
    const bool iso = (cfg.kernel == KernelShape::Iso);
    const f32 scale = cfg.scale;
    // rcam_mfm_merge_res: the mask is a compact 8-bit output-grid mask (Mask8),
    // read 1:1 at the output pixel (v/255). Avoids a 48MP fp32 mask in memory.
    const bool use_m8 = (rob8 && !rob8->empty());

    // Tile seam: the nearest flow tile is taken from the MASK PIXEL this output pixel
    // reads below, not int(lr / tile_size). At 2x lr is half-integer: for lr in
    // [k*ts - 0.5, k*ts) the mask fetch round(lr) lands in tile k while int(lr/ts) is
    // k-1, so the last output row/column of every tile was merged with tile k-1's vector
    // but weighted by a mask value (and any confidence folded into it) computed for
    // tile k -- a thin line of a wrongly placed tile survived exactly at the tile end.
    // Raw-res mask: tile of round(lr); guide mask: of raw 2g+0.5, g = round((lr-0.5)/2);
    // merge-res mask (1:1 output pixel): of raw (hr+0.5)/scale - 0.5. A bilinear mask
    // fetch blends pixels: the tile of the raw pixel the sample point lies in. lr is a
    // pixel-centre coordinate (raw pixel j spans [j - 0.5, j + 0.5)), so that is
    // floor((lr + 0.5 + off) / ts) -- also the pixel carrying the larger bilinear weight.
    // (It was int(lr / ts), which put [t*ts - 0.5, t*ts) in tile t - 1: at 2x the first
    // output row / column of every tile was merged with the previous tile's vector while
    // 75% of its mask weight came from a pixel graded with tile t's.) (Port +
    // generalisation of 3f8b669.)
    // Metal twin: merge_comp_contrib in HHSRKernels.metal.
    const bool rob_nearest = use_m8 ||
        !(cfg.merge_robustness_bilinear || cfg.robustness_guide_res_bilinear || cfg.rob63s_mask_uv ||
          (cfg.rcam_mfm_bilinear_upscale && !cfg.rcam_mfm_raw_res));
    // RCam robustness (core/rob63s, Config::rob63s_mask_uv): the guide-resolution dilated weight read as RCam 6.3's
    // merge shader reads it (rob63s_fetch_shared.h: the GPU fragment coordinate of the output pixel, 8-bit fixed point,
    // the integer bilinear rule and the measured filtered-unorm8 table). Metal twin: merge_comp_contrib.
    const std::vector<float>* r63_tail = nullptr;
    if (cfg.rob63s_mask_uv && !use_m8 && robustness.c == 1 &&
        robustness.data.size() == (size_t)robustness.h * robustness.w) {
        const std::vector<float>& t = rob63s::merge_tail(Ws, (int)std::lround((double)lr_h * (double)scale));
        if (!t.empty()) r63_tail = &t;
    }
    const bool rob_raw_dims = !use_m8 && robustness.h == lr_h && robustness.w == lr_w;
    const bool rob_guide = !use_m8 && !rob_raw_dims && cfg.bayer_mode;
    // off: the frame's flow-grid offset (FlowField::tile_off_x / y, raw px; 0 = the plain grid)
    auto seam_tile = [&](f32 lr, int hr, int rob_n, int nt, int off) -> int {
        if (!rob_nearest) return offset_tile(lr + 0.5f, off, tile_size, nt);
        f32 raw;
        if (use_m8) {
            raw = ((f32)hr + 0.5f) / scale - 0.5f;
        } else if (rob_guide) {
            const int g = std::min(rob_n - 1, std::max(0, (int)std::floor((lr - 0.5f) / 2.f + 0.5f)));
            raw = 2.f * (f32)g + 0.5f;
        } else {
            raw = (f32)std::min(rob_n - 1, std::max(0, (int)std::floor(lr + 0.5f)));
        }
        return offset_tile(raw, off, tile_size, nt);
    };
    const int rob_nh = use_m8 ? rob8->h : robustness.h, rob_nw = use_m8 ? rob8->w : robustness.w;
    // RCam 6.3's own flow texture (FlowField::rcam_tex: Config::rcam63_align_enabled, rob63s::align_frame; PC
    // verification rob63s::inject_flow): each output pixel takes the texel RCam 6.3's merge shader reads through THIS
    // frame's flow_scale_offset (its grid jitter) -- from the frame's texel tables (rob63s::texel_tail, rob63s_texel_x /
    // _y: the same buffer and code merge_comp_contrib reads on Metal), else rob63s::rcam_texel (the same values)
    const bool gtex = flow.rcam_tex && flow.rcam_tw == flow.nx && flow.rcam_th == flow.ny;
    const int out_h_g = (int)std::lround((double)lr_h * (double)scale);
    std::vector<float> gtex_tail;
    const float* gtex_t = (gtex && r63_tail && rob63s::texel_tail(flow, robustness.w, robustness.h, gtex_tail))
                              ? gtex_tail.data() : nullptr;
    std::vector<int> gtex_col;
    if (gtex && !gtex_t) {
        gtex_col.resize((size_t)Ws);
        for (int x = 0; x < Ws; ++x) gtex_col[(size_t)x] = rob63s::rcam_texel(x, Ws, flow.rcam_fso[0], flow.rcam_fso[2], flow.nx);
    }
    parallel_rows(band_h, cfg.num_threads, [&](int local_i) {
        const int hr_i = y0 + local_i;
        for (int hr_j = 0; hr_j < Ws; ++hr_j) {
            // Output pixel -> raw position in pixel-centre coordinates (raw pixel j at j). Config::merge_center_sample
            // (default): the output pixel's centre, (hr + 0.5) / scale - 0.5. Off: the Python reference's hr / scale.
            const bool ctr_s = cfg.merge_center_sample;
            const f32 lr_x = ctr_s ? ((f32)hr_j + 0.5f) / scale - 0.5f : (f32)hr_j / scale;
            const f32 lr_y = ctr_s ? ((f32)hr_i + 0.5f) / scale - 0.5f : (f32)hr_i / scale;

            const int px = gtex_t ? rob63s_texel_x(gtex_t, hr_j)
                         : gtex   ? gtex_col[(size_t)hr_j] : seam_tile(lr_x, hr_j, rob_nw, flow.nx, flow.tile_off_x);
            const int py = gtex_t ? rob63s_texel_y(gtex_t, hr_i)
                         : gtex   ? rob63s::rcam_texel(hr_i, out_h_g, flow.rcam_fso[1], flow.rcam_fso[3], flow.ny)
                                  : seam_tile(lr_y, hr_i, rob_nh, flow.ny, flow.tile_off_y);
            // Bilinear between tile centres: block matching gives one vector
            // per tile, and consuming it nearest makes the warp piecewise
            // constant, which rotation turns into a visible tile grid. The
            // mask samples the SAME way, so it still grades the fetch that
            // actually happens. See FlowField::sample_bilinear.
            f32 flowx, flowy;
            if (flow.has_dense()) {
                // Dense per-pixel flow (Config::dense_flow_enabled): the finest
                // correspondence, one vector per pixel. Takes precedence over the
                // tile/affine path; the mask samples it the same way below.
                flow.sample_dense(lr_y, lr_x, flowx, flowy);
            } else if (cfg.affine_flow_enabled && flow.has_affine()) {
                // Per-tile affine: displacement varies across the tile so
                // rotation/yaw/pitch warp correctly. At a tile centre this
                // equals flow.dx/dy(py,px), so flag-off behaviour is unchanged.
                flow.sample_affine(lr_y, lr_x, tile_size, flowx, flowy);
            } else if (cfg.rcam_flow_bilinear_active()) {
                // rcam_mfm_flow_bilinear: smooth per-pixel field (tile vectors
                // interpolated between tile centres) -- the same field the rcam
                // robustness operator warps with (rcam_tile_bilinear), so the mask
                // grades this exact fetch.
                flow.sample_bilinear(lr_y, lr_x, tile_size, flowx, flowy);
            } else {
                flowx = flow.dx(py, px);
                flowy = flow.dy(py, px);
            }

            // Which coordinate space R lives in is decided by R's ACTUAL
            // dimensions, not Config::robustness_raw_resolution_active():
            // the raw-resolution path returns an empty image when the hires
            // ref stats are missing and silently falls through to the
            // guide-resolution path, so the flag can say "raw" while the mask
            // handed to us is guide. Trusting the flag there would sample R
            // at half the correct position everywhere.
            f32 local_r[3];
            if (r63_tail) {   // RCam 6.3's exact read of its dilated weight
                const f32 v = rob63s_fetch_mt(robustness.data.data(), r63_tail->data(), robustness.w, robustness.h, hr_j, hr_i);
                local_r[0] = local_r[1] = local_r[2] = v;
                if (fetch_out) {   // the weight read + the displacement this merge applies (raw px)
                    f32* fo = fetch_out + ((size_t)local_i * Ws + hr_j) * 3;
                    fo[0] = v;
                    fo[1] = flowx;
                    fo[2] = flowy;
                }
            } else if (use_m8) {
                // rcam_mfm_merge_res: compact 8-bit output-grid mask, read 1:1.
                const int iy = std::min(rob8->h - 1, std::max(0, hr_i));
                const int ix = std::min(rob8->w - 1, std::max(0, hr_j));
                const f32 r = rob8->keep(iy, ix);
                local_r[0] = local_r[1] = local_r[2] = r;
            } else {
            // Which coordinate space R lives in is decided by R's ACTUAL
            // dimensions, not Config::robustness_raw_resolution_active():
            // the raw-resolution path returns an empty image when the hires
            // ref stats are missing and silently falls through to the
            // guide-resolution path, so the flag can say "raw" while the mask
            // handed to us is guide. Trusting the flag there would sample R
            // at half the correct position everywhere.
            const bool rob_is_raw = (robustness.h == lr_h && robustness.w == lr_w);
            f32 rob_y = lr_y, rob_x = lr_x;
            if (!rob_is_raw && cfg.bayer_mode) {
                rob_y = (lr_y - 0.5f) / 2.f;
                rob_x = (lr_x - 0.5f) / 2.f;
            }
            // Config::merge_robustness_bilinear documents why this is no longer
            // nearest by default, and what the nearest branch was protecting.
            // Per-channel robustness (ISA-style): one weight per R/G/B. A 1ch
            // mask broadcasts (local_r[*] equal). Indexed below by the raw
            // sample's CFA channel.
            const int rnc = robustness.c;
            // robustness_guide_res_bilinear: the guide-res mask bilinearly
            // upsampled to the merge grid IS this bilinear fetch.
            if (cfg.merge_robustness_bilinear || cfg.robustness_guide_res_bilinear ||
                (cfg.rcam_mfm_bilinear_upscale && !cfg.rcam_mfm_raw_res)) {
                for (int rc = 0; rc < 3; ++rc)
                    local_r[rc] = sample_robustness_bilinear(robustness, rob_y, rob_x, rc);
            } else {
                const int iy = std::min(robustness.h - 1,
                                        std::max(0, (int)std::floor(rob_y + 0.5f)));
                const int ix = std::min(robustness.w - 1,
                                        std::max(0, (int)std::floor(rob_x + 0.5f)));
                for (int rc = 0; rc < 3; ++rc)
                    local_r[rc] = robustness.at(iy, ix, rc < rnc ? rc : rnc - 1);
            }
            }

            f32 lr_mov_x = lr_x + flowx;
            f32 lr_mov_y = lr_y + flowy;
            // Global homography warp-then-refine: the comparison was warped into
            // the reference frame before align(), so the actual comp position is
            // H*(lr + residual_flow). Compose it back here (and the covariance is
            // then fetched at the correct comp position too).
            if (flow.has_global_h) {
                f32 hx, hy;
                apply_homography(flow.global_h, lr_mov_x, lr_mov_y, hx, hy);
                lr_mov_x = hx; lr_mov_y = hy;
            }
            if (cfg.rcam_mfm_kernel) {
                // RCam Merge MirrorUVs: reflect the warped sample back into the frame
                // (inset by the 3x3 footprint, [1, lr-2]) instead of skipping out-of-frame
                // samples, so border pixels still merge. One reflection per side, then
                // clamp. Reads the real mirrored pixel (correct CFA phase).
                auto mir = [](f32 v, f32 hi) {
                    if (v < 1.f) v = 2.f - v;
                    if (v > hi)  v = 2.f * hi - v;
                    return clampf(v, 1.f, hi);
                };
                // RCam's [1, lr-2] is in its pixel-edge frame (pixel j spans [j, j+1)); with centre sampling the
                // position is in centre coordinates, edge = lr + 0.5, so mirror there and convert back
                const f32 e = ctr_s ? 0.5f : 0.f;
                lr_mov_x = mir(lr_mov_x + e, (f32)(lr_w - 2)) - e;
                lr_mov_y = mir(lr_mov_y + e, (f32)(lr_h - 2)) - e;
            } else if (!(lr_mov_x >= (ctr_s ? -0.5f : 0.f) && lr_mov_x < (f32)lr_w - (ctr_s ? 0.5f : 0.f) &&
                         lr_mov_y >= (ctr_s ? -0.5f : 0.f) && lr_mov_y < (f32)lr_h - (ctr_s ? 0.5f : 0.f))) {
                continue;   // centre sampling: the frame's pixel extent in centre coordinates is [-0.5, n - 0.5)
            }

            f32 ixx = 0.f, ixy = 0.f, iyy = 0.f;
            if (!iso) {
                f32 kmap_j, kmap_i;
                if (cfg.bayer_mode) {
                    // 460-parity: a half-res grey cell g sits at coarse 2g+0.5,
                    // so g = (x-0.5)/2 (merge.py accumulate, and the ref path
                    // below). Was x/2 - 0.5 -- a 0.25-cell (0.5 raw-px) offset on
                    // every comparison-frame covariance fetch.
                    kmap_j = (lr_mov_x - 0.5f) / 2.f;
                    kmap_i = (lr_mov_y - 0.5f) / 2.f;
                } else {
                    kmap_j = lr_mov_x - 0.5f;
                    kmap_i = lr_mov_y - 0.5f;
                }
                interp_inv_cov(covs, kmap_i, kmap_j, ixx, ixy, iyy, /*raw_det=*/true,
                               /*no_invert=*/cfg.rcam_mfm_kernel);
            }

            // RCam SampleNeighborhoodRBF works in pixel-EDGE coordinates: it anchors at floor(coord) and measures
            // the kernel offset from each neighbour's centre, (j+0.5) - coord. Our position is in pixel-CENTRE
            // coordinates when centre sampling is on (edge coord = lr + 0.5), so the same rule is anchor
            // floor(lr + 0.5) and offset j - lr. Off (hr / scale): the old form, lr used as the edge coordinate.
            const bool gk = cfg.rcam_mfm_kernel;
            const f32 ctr = (gk && !ctr_s) ? 0.5f : 0.f;
            const f32 anc = ctr_s ? 0.5f : 0.f;
            const int center_j = gk ? (int)std::floor(lr_mov_x + anc) : cuda_round_to_int(lr_mov_x);
            const int center_i = gk ? (int)std::floor(lr_mov_y + anc) : cuda_round_to_int(lr_mov_y);

            f32 val[3] = {0, 0, 0}, acc[3] = {0, 0, 0};
            for (int di = -1; di <= 1; ++di) {
                for (int dj = -1; dj <= 1; ++dj) {
                    const int j = center_j + dj;
                    const int i = center_i + di;
                    if (!(j >= 0 && j < lr_w && i >= 0 && i < lr_h)) continue;

                    const int channel = cfg.bayer_mode ? cfg.cfa.p[i & 1][j & 1] : 0;
                    const f32 c = img.at(i, j);

                    const f32 dist_x = ((f32)j + ctr) - lr_mov_x;
                    const f32 dist_y = ((f32)i + ctr) - lr_mov_y;
                    f32 z;
                    if (iso) z = 2.f * (dist_x * dist_x + dist_y * dist_y);
                    else     z = ixx * dist_x * dist_x + 2.f * ixy * dist_x * dist_y + iyy * dist_y * dist_y;
                    z = std::max(0.f, z);
                    // RCam GetKernelWeight = exp2(-0.5*kd) + 5e-5. On the rcam-kernel path
                    // the stored covariance folds in ln2, so exp(-0.5*z) == exp2(...); add
                    // RCam's kEpsilon so far taps keep a tiny floor (matches the merge).
                    const f32 w = std::exp(-0.5f * z) + (cfg.rcam_mfm_kernel ? 5e-5f : 0.f);

                    const f32 lr_c = local_r[channel < 3 ? channel : 2];
                    val[channel] += w * lr_c * c;
                    acc[channel] += w * lr_c;
                }
            }
            for (int ch = 0; ch < nch; ++ch) {
                num.at(local_i, hr_j, ch) += val[ch];
                den.at(local_i, hr_j, ch) += acc[ch];
            }
        }
    });
}

// Catmull-Rom weights for the 4 taps x0-1 .. x0+2 at fraction t in [0, 1).
static inline void catmull_rom_w(f32 t, f32 w[4]) {
    w[0] = ((-t + 2.f) * t - 1.f) * t * 0.5f;
    w[1] = ((3.f * t - 5.f) * t * t + 2.f) * 0.5f;
    w[2] = ((-3.f * t + 4.f) * t + 1.f) * t * 0.5f;
    w[3] = (t - 1.f) * t * t * 0.5f;
}

// Steered upscale (Config::ref_demosaic_steered): the demosaiced reference (H x W x 3, raw pixel j at j + off) at
// (y, x) by second-order steering-kernel regression over the 7x7 raw pixels around the point. Weights
// exp(-0.5 d'Qd) with Q from steer_shape (core/ref_demosaic.h); the fit 1, dx, dy, dx^2, dx dy, dy^2 is solved once
// (Cholesky, ridge kSteerRidge on the non-constant terms) and applied to R, G and B alike; its constant term is the
// value. Each channel is clamped to its 2x2 nearest pixels (no overshoot halos). A singular fit (too few samples, e.g.
// a corner) falls back to the weighted mean. Metal twin: demo_steered in HHSRKernels.metal.
static inline void demo_steered(const Image& d, f32 y, f32 x, f32 off, bool have_p, f32 ixx, f32 ixy, f32 iyy,
                                f32 h, f32 out[3]) {
    f32 qxx, qxy, qyy;
    steer_shape(have_p, ixx, ixy, iyy, h, qxx, qxy, qyy);
    const int ci = (int)std::floor(y - off + 0.5f), cj = (int)std::floor(x - off + 0.5f);
    f32 M[6][6] = {};
    f32 R[6][3] = {};
    for (int di = -kSteerRadius; di <= kSteerRadius; ++di) {
        const int i = ci + di;
        if (i < 0 || i >= d.h) continue;
        for (int dj = -kSteerRadius; dj <= kSteerRadius; ++dj) {
            const int j = cj + dj;
            if (j < 0 || j >= d.w) continue;
            const f32 dx = ((f32)j + off) - x, dy = ((f32)i + off) - y;
            const f32 w = std::exp(-0.5f * (qxx * dx * dx + 2.f * qxy * dx * dy + qyy * dy * dy));
            if (!(w > 1e-6f)) continue;
            const f32 b[6] = {1.f, dx, dy, dx * dx, dx * dy, dy * dy};
            for (int r = 0; r < 6; ++r) {
                const f32 wb = w * b[r];
                for (int c = r; c < 6; ++c) M[r][c] += wb * b[c];
                for (int k = 0; k < 3; ++k) R[r][k] += wb * d.at(i, j, k);
            }
        }
    }
    const int y0 = std::min(d.h - 1, std::max(0, (int)std::floor(y - off)));
    const int x0 = std::min(d.w - 1, std::max(0, (int)std::floor(x - off)));
    const int y1 = std::min(d.h - 1, y0 + 1), x1 = std::min(d.w - 1, x0 + 1);
    const f32 S0 = M[0][0];
    f32 v[3];
    bool ok = S0 > 0.f;
    if (ok) {
        for (int r = 1; r < 6; ++r) M[r][r] += kSteerRidge * S0;
        // Cholesky M = L L' in place (lower triangle), then forward / back substitution for the three channels.
        f32 L[6][6] = {};
        for (int r = 0; r < 6 && ok; ++r) {
            for (int c = 0; c <= r; ++c) {
                f32 sum = M[c][r];   // upper triangle holds M
                for (int k = 0; k < c; ++k) sum -= L[r][k] * L[c][k];
                if (r == c) {
                    if (!(sum > 1e-7f * S0)) { ok = false; break; }
                    L[r][r] = std::sqrt(sum);
                } else {
                    L[r][c] = sum / L[c][c];
                }
            }
        }
        if (ok) {
            for (int k = 0; k < 3; ++k) {
                f32 z[6], a[6];
                for (int r = 0; r < 6; ++r) {
                    f32 sum = R[r][k];
                    for (int c = 0; c < r; ++c) sum -= L[r][c] * z[c];
                    z[r] = sum / L[r][r];
                }
                for (int r = 5; r >= 0; --r) {
                    f32 sum = z[r];
                    for (int c = r + 1; c < 6; ++c) sum -= L[c][r] * a[c];
                    a[r] = sum / L[r][r];
                }
                v[k] = a[0];
            }
        }
    }
    if (!ok) {
        if (S0 > 0.f) for (int k = 0; k < 3; ++k) v[k] = R[0][k] / S0;
        else for (int k = 0; k < 3; ++k) v[k] = d.at(y0, x0, k);
    }
    for (int k = 0; k < 3; ++k) {
        const f32 a = d.at(y0, x0, k), b = d.at(y0, x1, k), c = d.at(y1, x0, k), e = d.at(y1, x1, k);
        out[k] = std::min(std::max(v[k], std::min(std::min(a, b), std::min(c, e))),
                          std::max(std::max(a, b), std::max(c, e)));
    }
}

// The demosaiced reference (H x W x 3, pixel j at j) at (y, x) in raw pixel-centre coordinates: Catmull-Rom
// (bicubic), each channel clamped to the min / max of its 2x2 nearest pixels so sharp edges keep no overshoot.
// Border taps are clamped to the frame. Metal twin: demo_bicubic_clamped in HHSRKernels.metal.
static inline void demo_bicubic_clamped(const Image& d, f32 y, f32 x, f32 out[3]) {
    const f32 fy = std::floor(y), fx = std::floor(x);
    const int y0 = (int)fy, x0 = (int)fx;
    f32 wy[4], wx[4];
    catmull_rom_w(y - fy, wy);
    catmull_rom_w(x - fx, wx);
    int ys[4], xs[4];
    for (int i = 0; i < 4; ++i) {
        ys[i] = std::min(d.h - 1, std::max(0, y0 - 1 + i));
        xs[i] = std::min(d.w - 1, std::max(0, x0 - 1 + i));
    }
    for (int k = 0; k < 3; ++k) {
        f32 s = 0.f;
        for (int i = 0; i < 4; ++i) {
            f32 r = 0.f;
            for (int j = 0; j < 4; ++j) r += wx[j] * d.at(ys[i], xs[j], k);
            s += wy[i] * r;
        }
        const f32 a = d.at(ys[1], xs[1], k), b = d.at(ys[1], xs[2], k);
        const f32 c = d.at(ys[2], xs[1], k), e = d.at(ys[2], xs[2], k);
        out[k] = std::min(std::max(s, std::min(std::min(a, b), std::min(c, e))),
                          std::max(std::max(a, b), std::max(c, e)));
    }
}

// Alg. 11 — matches handheld_super_resolution/merge.py accumulate_ref().
static void accumulate_ref(const Image& img, const CovField& covs, const Image* acc_rob,
                           Image& num, Image& den, int y0, const Config& cfg) {
    const int band_h = num.h, Ws = num.w;
    const int lr_h = img.h, lr_w = img.w;
    const int nch = cfg.bayer_mode ? 3 : 1;
    const bool iso = (cfg.kernel == KernelShape::Iso);
    const f32 scale = cfg.scale;

    (void)acc_rob;  // Adaptive denoiser removed: the reference merge is a fixed
                    // radius-1 kernel with no accumulated-robustness enlargement.
    const Image* demo = cfg.ref_demosaic_active() ? merge_ref_demosaic() : nullptr;
    if (demo && (demo->h != lr_h || demo->w != lr_w)) demo = nullptr;

    parallel_rows(band_h, cfg.num_threads, [&](int local_i) {
        const int hr_i = y0 + local_i;
        for (int hr_j = 0; hr_j < Ws; ++hr_j) {
            // Same output -> raw mapping as accumulate_comp (Config::merge_center_sample: the pixel centre,
            // (hr + 0.5) / scale - 0.5; off: the Python reference's coarse_ref_sub_pos = output_pixel / scale).
            const bool ctr_s = cfg.merge_center_sample;
            const f32 coarse_x = ctr_s ? ((f32)hr_j + 0.5f) / scale - 0.5f : (f32)hr_j / scale;
            const f32 coarse_y = ctr_s ? ((f32)hr_i + 0.5f) / scale - 0.5f : (f32)hr_i / scale;

            const f32 additional_denoise_power = 1.f;
            const int rad = 1;

            f32 ixx = 0.f, ixy = 0.f, iyy = 0.f;
            if (!iso) {
                f32 kmap_j, kmap_i;
                if (cfg.bayer_mode) {
                    // Python: grey_pos = (coarse - 0.5) / 2
                    kmap_j = (coarse_x - 0.5f) / 2.f;
                    kmap_i = (coarse_y - 0.5f) / 2.f;
                } else {
                    // Python: grey_pos = coarse  (no -0.5)
                    kmap_j = coarse_x;
                    kmap_i = coarse_y;
                }
                interp_inv_cov(covs, kmap_i, kmap_j, ixx, ixy, iyy, /*raw_det=*/false,
                               /*no_invert=*/cfg.rcam_mfm_kernel);
            }

            // Python: center = round(coarse). RCam merge kernel (SampleNeighborhoodRBF, pixel-edge coordinates):
            // see accumulate_comp -- in centre coordinates anchor floor(coarse + 0.5), offset j - coarse.
            const bool gk = cfg.rcam_mfm_kernel;
            const f32 ctr = (gk && !ctr_s) ? 0.5f : 0.f;
            const f32 anc = ctr_s ? 0.5f : 0.f;
            const int center_j = gk ? (int)std::floor(coarse_x + anc) : cuda_round_to_int(coarse_x);
            const int center_i = gk ? (int)std::floor(coarse_y + anc) : cuda_round_to_int(coarse_y);

            f32 val[3] = {0, 0, 0}, acc[3] = {0, 0, 0};
            f32 dsum[3] = {0, 0, 0}, wsum = 0.f;   // demosaiced-reference fallback
            for (int di = -rad; di <= rad; ++di) {
                for (int dj = -rad; dj <= rad; ++dj) {
                    const int j = center_j + dj;
                    const int i = center_i + di;
                    if (!(j >= 0 && j < lr_w && i >= 0 && i < lr_h)) continue;

                    const int channel = cfg.bayer_mode ? cfg.cfa.p[i & 1][j & 1] : 0;
                    const f32 c = img.at(i, j);

                    const f32 dist_x = ((f32)j + ctr) - coarse_x;
                    const f32 dist_y = ((f32)i + ctr) - coarse_y;
                    f32 y;
                    if (iso) y = std::max(0.f, 2.f * (dist_x * dist_x + dist_y * dist_y));
                    else     y = std::max(0.f, ixx * dist_x * dist_x + 2.f * ixy * dist_x * dist_y +
                                                 iyy * dist_y * dist_y);
                    y /= additional_denoise_power;
                    // RCam GetKernelWeight: exp2(-0.5 kd) + 5e-5 (exp2 reconciled via the
                    // ln2-scaled precision on the rcam-kernel path).
                    const f32 w = std::exp(-0.5f * y) + (gk ? 5e-5f : 0.f);

                    val[channel] += c * w;
                    acc[channel] += w;
                    if (demo) {
                        for (int k = 0; k < 3; ++k) dsum[k] += w * demo->at(i, j, k);
                        wsum += w;
                    }
                }
            }

            // Demosaiced-reference fallback: the comparison frames are already in
            // num/den (the reference is always merged last), so the reference's share
            // of this pixel's weight is known. Blend its contribution toward the
            // demosaiced RGB at this sample point, with a common weight A for all three
            // channels so a fully-rejected pixel comes out as exactly that RGB.
            if (demo && nch == 3 && wsum > 0.f) {
                const f32 sacc = acc[0] + acc[1] + acc[2];
                const f32 dcomp = den.at(local_i, hr_j, 0) + den.at(local_i, hr_j, 1) +
                                  den.at(local_i, hr_j, 2);
                const f32 share = sacc / std::max(1e-30f, dcomp + sacc);
                // hard rule (Config::ref_demosaic_hard): fully demosaiced exactly where no comparison frame
                // contributed any weight; soft rule (ref_demosaic_fallback): by the reference's share. The larger wins.
                f32 t = (cfg.ref_demosaic_hard && dcomp <= 0.f) ? 1.f : 0.f;
                if (cfg.ref_demosaic_fallback)
                    t = std::max(t, ref_fallback_t(share, cfg.ref_demosaic_share_lo, cfg.ref_demosaic_share_hi));
                if (t > 0.f) {
                    f32 rgb[3];
                    if (cfg.ref_demosaic_steered)
                        demo_steered(*demo, coarse_y, coarse_x, ctr, !iso, ixx, ixy, iyy, cfg.ref_demosaic_steer_h,
                                     rgb);
                    else if (cfg.ref_demosaic_bicubic) demo_bicubic_clamped(*demo, coarse_y, coarse_x, rgb);
                    else for (int k = 0; k < 3; ++k) rgb[k] = dsum[k] / wsum;
                    const f32 A = sacc / 3.f;
                    for (int k = 0; k < 3; ++k) {
                        val[k] = (1.f - t) * val[k] + t * A * rgb[k];
                        acc[k] = (1.f - t) * acc[k] + t * A;
                    }
                }
            }

            // The reference frame always accumulates into the running merge.
            for (int ch = 0; ch < nch; ++ch) {
                num.at(local_i, hr_j, ch) += val[ch];
                den.at(local_i, hr_j, ch) += acc[ch];
            }
        }
    });
}

} // namespace

bool merge_comp_band(const Image& comp_raw, const FlowField& flow, const CovField& covs,
                     const Image& robustness, int tile_size,
                     Image& num_band, Image& den_band, int y0, const Config& cfg,
                     int frame_id, const Mask8* rob8) {
    // rcam_mfm_merge_res 8-bit output-grid mask: run the CPU accumulate (which reads
    // the Mask8). On device the frames are non-resident for merge_res, so comp_raw is
    // on the host. The GPU merge kernels read a float mask and don't handle Mask8.
    if (rob8 && !rob8->empty()) {
        accumulate_comp(comp_raw, flow, covs, robustness, tile_size, num_band, den_band, y0, cfg, rob8);
        return true;
    }
#ifdef __APPLE__
    // Metal GPU only — same Alg. 4 math as accumulate_comp (incl. per-pixel robustness).
    return merge_comp_band_metal(comp_raw, flow, covs, robustness, tile_size,
                                 num_band, den_band, y0, cfg, frame_id);
#else
#ifdef _WIN32
    // Windows D3D11 GPU merge (opt-in). Skipped for the Mask8 (merge-res) path --
    // the shader reads a float mask -- so that falls through to the CPU accumulate; and for the RCam 6.3 robustness
    // (its fetch is not in the shader).
    if (cfg.merge_backend_d3d11 && !cfg.rob63s_mask_uv && (!rob8 || rob8->empty()) && d3d11_merge_available() &&
        merge_comp_band_d3d11(comp_raw, flow, covs, robustness, tile_size,
                              num_band, den_band, y0, cfg, frame_id))
        return true;
#endif
    // PC verification (environment variable ROB63S_FETCH_DUMP = a directory): the RCam 6.3 frame weight the merge read
    // at every output pixel of this band, as float32, into <dir>/fetch_f<frame_id>.f32 at the band's row offset
    std::vector<f32> fetch;
    const char* fd = cfg.rob63s_mask_uv ? std::getenv("ROB63S_FETCH_DUMP") : nullptr;
    if (fd) fetch.assign((size_t)num_band.h * num_band.w * 3, std::nanf(""));
    accumulate_comp(comp_raw, flow, covs, robustness, tile_size, num_band, den_band, y0, cfg, rob8,
                    fd ? fetch.data() : nullptr);
    if (fd) {
        const std::string fn = std::string(fd) + "/fetch_f" + std::to_string(frame_id) + ".f32";
        FILE* f = std::fopen(fn.c_str(), "r+b");
        if (!f) f = std::fopen(fn.c_str(), "w+b");
        if (f) {
            std::fseek(f, (long)((size_t)y0 * num_band.w * 3 * sizeof(f32)), SEEK_SET);   // < 2 GB (48 MP x 12 B)
            std::fwrite(fetch.data(), sizeof(f32), fetch.size(), f);
            std::fclose(f);
        }
    }
    return true;
#endif
}

void merge_ref_band(const Image& ref_raw, const CovField& covs,
                    Image& num_band, Image& den_band, int y0, const Config& cfg,
                    const Image* acc_rob) {
#ifdef __APPLE__
    // Metal GPU only — same Alg. 11 math. Waits for this band (sync API).
    // pipeline_paths Apple path calls merge_ref_band_metal directly for async overlap.
    if (!merge_ref_band_metal(ref_raw, covs, num_band, den_band, y0, cfg, acc_rob) ||
        !metal_merge_wait_inflight()) {
        return;
    }
#else
    accumulate_ref(ref_raw, covs, acc_rob, num_band, den_band, y0, cfg);
#endif
}

void merge_comp(const Image& comp_raw, const FlowField& flow, const CovField& covs,
                const Image& robustness, int tile_size,
                Image& num, Image& den, const Config& cfg) {
    merge_comp_band(comp_raw, flow, covs, robustness, tile_size, num, den, 0, cfg);
}

void merge_ref(const Image& ref_raw, const CovField& covs,
               Image& num, Image& den, const Config& cfg, const Image* acc_rob) {
    merge_ref_band(ref_raw, covs, num, den, 0, cfg, acc_rob);
}

// Every field is a COUNT, so the order pixels are visited in cannot change the
// result -- which is what makes the chunked form below exactly equal to the
// serial one it replaces.
static void accumulate_diag_span(const f32* nump, const f32* denp,
                                 size_t first, size_t last, int c, AccumDiag& d) {
    const int nch = std::min(3, c);
    for (size_t p = first; p < last; ++p) {
        ++d.pixels;
        f32 dens[3] = {0, 0, 0};
        for (int ch = 0; ch < nch; ++ch) {
            f32 nv = nump[p * (size_t)c + (size_t)ch];
            f32 dv = denp[p * (size_t)c + (size_t)ch];
            dens[ch] = dv;
            if (!std::isfinite(nv)) ++d.num_nonfinite[ch];
            if (!std::isfinite(dv)) ++d.den_nonfinite[ch];
            else if (dv == 0.f) ++d.den_zero[ch];
            else if (dv > 0.f && dv < 1e-12f) ++d.den_tiny[ch];
        }
        if (nch >= 3) {
            if (dens[0] == 0.f && dens[1] == 0.f && dens[2] == 0.f) ++d.rgb_all_zero;
            else if (dens[0] == 0.f && dens[1] > 0.f && dens[2] == 0.f) ++d.only_green;
        }
    }
}

static void accumulate_diag_merge(AccumDiag& d, const AccumDiag& s) {
    d.pixels += s.pixels;
    for (int ch = 0; ch < 3; ++ch) {
        d.den_zero[ch] += s.den_zero[ch];
        d.den_tiny[ch] += s.den_tiny[ch];
        d.den_nonfinite[ch] += s.den_nonfinite[ch];
        d.num_nonfinite[ch] += s.num_nonfinite[ch];
    }
    d.only_green += s.only_green;
    d.rgb_all_zero += s.rgb_all_zero;
}

// Chunked and row-parallel.
//
// The online merge calls this over the WHOLE output -- 48.8M pixels, reading
// both accumulators -- where the banded path only ever saw one band. Serial and
// branch-heavy, that was several hundred milliseconds of a burst, spent on a
// diagnostic string and inside no profiler bucket.
//
// Exact, not approximate: the fields are counts and addition of counts is
// associative, so chunking and summing gives the same numbers in any order.
void accumulate_diag_ptr(const f32* nump, const f32* denp, size_t n,
                         int c, AccumDiag& d) {
    if (!nump || !denp || n == 0 || c <= 0) return;
    // Below this the dispatch costs more than the scan.
    constexpr size_t kSerialLimit = 1u << 16;
    if (n <= kSerialLimit) {
        accumulate_diag_span(nump, denp, 0, n, c, d);
        return;
    }
    const int nchunks = 16;
    const size_t chunk = (n + (size_t)nchunks - 1u) / (size_t)nchunks;
    std::vector<AccumDiag> parts((size_t)nchunks);
    parallel_rows(nchunks, 0, [&](int k) {
        const size_t first = (size_t)k * chunk;
        if (first >= n) return;
        const size_t last = std::min(n, first + chunk);
        accumulate_diag_span(nump, denp, first, last, c, parts[(size_t)k]);
    });
    for (const AccumDiag& p : parts) accumulate_diag_merge(d, p);
}

void accumulate_diag(const Image& num, const Image& den, AccumDiag& d) {
    accumulate_diag_ptr(num.data.data(), den.data.data(),
                        (size_t)num.h * (size_t)num.w, num.c, d);
}

std::string format_accum_diag(const AccumDiag& d) {
    if (d.pixels == 0) return "accum: empty";
    char buf[256];
    std::snprintf(buf, sizeof(buf),
        "accum den0 R/G/B=%zu/%zu/%zu onlyG=%zu all0=%zu nanDen=%zu",
        d.den_zero[0], d.den_zero[1], d.den_zero[2],
        d.only_green, d.rgb_all_zero,
        d.den_nonfinite[0] + d.den_nonfinite[1] + d.den_nonfinite[2]);
    return std::string(buf);
}

// ====================================================================================== least-squares SR merge
// Config::lsq_merge_enabled ("Least-Squares SR Merge"). The kernel merge above makes each output pixel a weighted
// average of the raw samples near it. This step refines that image y (three channels at every output pixel) toward
// the weighted least-squares fit of every frame's raw samples:
//   E(y) = sum over frames, sum over the frame's raw samples of  w * (bilinear(y_c, Q) - x)^2
// x = the raw sample (CFA colour c), Q = where it lands on the output grid (the merge's own flow for that frame,
// inverted per sample), w = the robustness weight the merge reads at that output pixel (the reference: 1).
// Steepest descent with an exact line search (the step that minimises E along the gradient), Config::lsq_merge_cycles
// iterations. y starts as the kernel merge, so output pixels no sample reaches keep their merged value.
namespace {

inline int lsq_clampi(int v, int lo, int hi) { return v < lo ? lo : (v > hi ? hi : v); }

// The merge's geometry for one frame (accumulate_comp): the flow vector and the robustness weight it uses at each
// output pixel. flow == nullptr: the reference (no motion, weight 1).
struct LsqGeom {
    const FlowField* flow = nullptr;
    const Image* rob = nullptr;
    const Mask8* rob8 = nullptr;
    const Config* cfg = nullptr;
    int Ws = 0, Hs = 0, lr_w = 0, lr_h = 0, ts = 16;
    f32 scale = 1.f;
    bool ctr = true;
    bool dense = false, affine = false, bil = false;
    const std::vector<float>* r63_tail = nullptr;
    bool use_m8 = false, rob_raw = false, rob_bilinear = false;
    std::vector<int> col_t, row_t;   // the flow tile / texel of each output column / row (tile flow)

    f32 lr_of(int o) const { return ctr ? ((f32)o + 0.5f) / scale - 0.5f : (f32)o / scale; }
    f32 out_of(f32 lr) const { return ctr ? (lr + 0.5f) * scale - 0.5f : lr * scale; }

    void init(const FlowField* f, const Image* r, const Mask8* r8, int lrh, int lrw, int ws, int hs, int tsz,
              const Config& c) {
        flow = f; rob = r; rob8 = r8; cfg = &c;
        lr_h = lrh; lr_w = lrw; Ws = ws; Hs = hs; ts = tsz;
        scale = c.scale;
        ctr = c.merge_center_sample;
        if (!flow) return;
        const Image& robustness = *rob;
        // the same selection as accumulate_comp
        use_m8 = rob8 && !rob8->empty();
        const bool rob_nearest = use_m8 ||
            !(c.merge_robustness_bilinear || c.robustness_guide_res_bilinear || c.rob63s_mask_uv ||
              (c.rcam_mfm_bilinear_upscale && !c.rcam_mfm_raw_res));
        if (c.rob63s_mask_uv && !use_m8 && robustness.c == 1 &&
            robustness.data.size() == (size_t)robustness.h * robustness.w) {
            const std::vector<float>& t = rob63s::merge_tail(Ws, (int)std::lround((double)lr_h * (double)scale));
            if (!t.empty()) r63_tail = &t;
        }
        rob_raw = !use_m8 && robustness.h == lr_h && robustness.w == lr_w;
        const bool rob_guide = !use_m8 && !rob_raw && c.bayer_mode;
        rob_bilinear = c.merge_robustness_bilinear || c.robustness_guide_res_bilinear ||
                       (c.rcam_mfm_bilinear_upscale && !c.rcam_mfm_raw_res);
        dense = flow->has_dense();
        affine = !dense && c.affine_flow_enabled && flow->has_affine();
        bil = !dense && !affine && c.rcam_flow_bilinear_active();
        if (dense || affine || bil) return;
        const int rob_nh = use_m8 ? rob8->h : robustness.h, rob_nw = use_m8 ? rob8->w : robustness.w;
        auto seam_tile = [&](f32 lr, int hr, int rob_n, int nt, int off) -> int {
            if (!rob_nearest) return offset_tile(lr + 0.5f, off, ts, nt);
            f32 raw;
            if (use_m8) {
                raw = ((f32)hr + 0.5f) / scale - 0.5f;
            } else if (rob_guide) {
                const int g = std::min(rob_n - 1, std::max(0, (int)std::floor((lr - 0.5f) / 2.f + 0.5f)));
                raw = 2.f * (f32)g + 0.5f;
            } else {
                raw = (f32)std::min(rob_n - 1, std::max(0, (int)std::floor(lr + 0.5f)));
            }
            return offset_tile(raw, off, ts, nt);
        };
        const bool gtex = flow->rcam_tex && flow->rcam_tw == flow->nx && flow->rcam_th == flow->ny;
        const int out_h_g = (int)std::lround((double)lr_h * (double)scale);
        std::vector<float> gtex_tail;
        const float* gtex_t = (gtex && r63_tail && rob63s::texel_tail(*flow, robustness.w, robustness.h, gtex_tail))
                                  ? gtex_tail.data() : nullptr;
        col_t.resize((size_t)Ws);
        row_t.resize((size_t)Hs);
        for (int x = 0; x < Ws; ++x)
            col_t[(size_t)x] = gtex_t ? rob63s_texel_x(gtex_t, x)
                             : gtex   ? rob63s::rcam_texel(x, Ws, flow->rcam_fso[0], flow->rcam_fso[2], flow->nx)
                                      : seam_tile(lr_of(x), x, rob_nw, flow->nx, flow->tile_off_x);
        for (int y = 0; y < Hs; ++y)
            row_t[(size_t)y] = gtex_t ? rob63s_texel_y(gtex_t, y)
                             : gtex   ? rob63s::rcam_texel(y, out_h_g, flow->rcam_fso[1], flow->rcam_fso[3], flow->ny)
                                      : seam_tile(lr_of(y), y, rob_nh, flow->ny, flow->tile_off_y);
    }

    // the displacement the merge applies at output pixel (X, Y): frame position = lr(X, Y) + (fx, fy)
    void flow_at(int X, int Y, f32& fx, f32& fy) const {
        if (!flow) { fx = fy = 0.f; return; }
        X = lsq_clampi(X, 0, Ws - 1);
        Y = lsq_clampi(Y, 0, Hs - 1);
        const f32 lx = lr_of(X), ly = lr_of(Y);
        if (dense) flow->sample_dense(ly, lx, fx, fy);
        else if (affine) flow->sample_affine(ly, lx, ts, fx, fy);
        else if (bil) flow->sample_bilinear(ly, lx, ts, fx, fy);
        else {
            fx = flow->dx(row_t[(size_t)Y], col_t[(size_t)X]);
            fy = flow->dy(row_t[(size_t)Y], col_t[(size_t)X]);
        }
    }

    // the robustness weight the merge reads at output pixel (X, Y) for CFA colour c
    f32 weight_at(int X, int Y, int c) const {
        if (!flow) return 1.f;
        X = lsq_clampi(X, 0, Ws - 1);
        Y = lsq_clampi(Y, 0, Hs - 1);
        if (r63_tail) return rob63s_fetch_mt(rob->data.data(), r63_tail->data(), rob->w, rob->h, X, Y);
        if (use_m8) return rob8->keep(lsq_clampi(Y, 0, rob8->h - 1), lsq_clampi(X, 0, rob8->w - 1));
        f32 ry = lr_of(Y), rx = lr_of(X);
        if (!rob_raw && cfg->bayer_mode) {
            ry = (ry - 0.5f) / 2.f;
            rx = (rx - 0.5f) / 2.f;
        }
        if (rob_bilinear) return sample_robustness_bilinear(*rob, ry, rx, c);
        const int iy = std::min(rob->h - 1, std::max(0, (int)std::floor(ry + 0.5f)));
        const int ix = std::min(rob->w - 1, std::max(0, (int)std::floor(rx + 0.5f)));
        return rob->at(iy, ix, c < rob->c ? c : rob->c - 1);
    }
};

// One frame's raw samples on the output grid, binned by the output row their bilinear footprint starts on.
struct LsqSamples {
    std::vector<float> qx, qy, w, x, r;
    std::vector<uint8_t> ch;
    std::vector<uint32_t> order, row_start;
    size_t n() const { return qx.size(); }
};

void lsq_build(const Image& img, const LsqGeom& g, const Config& cfg, LsqSamples& S) {
    const int H = img.h, W = img.w, Hs = g.Hs;
    // Raw rows in blocks: each block evaluates its samples once into its own buffers, then everything is laid out in
    // raw order and counting-sorted by output row, block-parallel (the result does not depend on the thread count).
    constexpr int kRowsPerBlock = 32;
    const int nb = (H + kRowsPerBlock - 1) / kRowsPerBlock;
    struct Block {
        std::vector<float> qx, qy, w, x;
        std::vector<uint8_t> ch;
        std::vector<uint32_t> hist;   // samples per output row (by the first row of the bilinear footprint)
    };
    std::vector<Block> blk((size_t)nb);
    parallel_rows(nb, cfg.num_threads, [&](int b) {
        Block& B = blk[(size_t)b];
        const int i0 = b * kRowsPerBlock, i1 = std::min(H, i0 + kRowsPerBlock);
        B.qx.reserve((size_t)(i1 - i0) * W);
        B.qy.reserve((size_t)(i1 - i0) * W);
        B.w.reserve((size_t)(i1 - i0) * W);
        B.x.reserve((size_t)(i1 - i0) * W);
        B.ch.reserve((size_t)(i1 - i0) * W);
        B.hist.assign((size_t)Hs, 0u);
        for (int i = i0; i < i1; ++i) {
            const f32* row = &img.at(i, 0);
            for (int j = 0; j < W; ++j) {
                const int c = (int)cfg.cfa.p[i & 1][j & 1];
                if (c < 0 || c > 2) continue;
                const f32 xv = row[j];
                if (!std::isfinite(xv)) continue;
                f32 qx = (f32)j, qy = (f32)i;
                if (g.flow) {
                    // The merge maps output pixel o to frame position lr(o) + f(o). Invert per sample by fixed-point
                    // steps q = j - f(o(q)) from the flow at the sample's own position, and keep the sample only if
                    // the flow of the output pixel it lands on maps back onto it (within half a raw pixel): where
                    // neighbouring tiles' vectors disagree (a rejected tile's failed vector, occlusion), a sample the
                    // merge never reads there must not enter that pixel under that pixel's weight.
                    f32 fx, fy;
                    g.flow_at((int)std::floor(g.out_of((f32)j) + 0.5f), (int)std::floor(g.out_of((f32)i) + 0.5f), fx,
                              fy);
                    bool ok = false;
                    for (int it = 0; it < 3 && !ok; ++it) {
                        qx = (f32)j - fx;
                        qy = (f32)i - fy;
                        f32 gx, gy;
                        g.flow_at((int)std::floor(g.out_of(qx) + 0.5f), (int)std::floor(g.out_of(qy) + 0.5f), gx, gy);
                        ok = std::fabs(gx - fx) <= 0.5f && std::fabs(gy - fy) <= 0.5f;
                        fx = gx;
                        fy = gy;
                    }
                    if (!ok) continue;
                }
                const f32 QX = g.out_of(qx), QY = g.out_of(qy);
                if (!(QX >= 0.f && QX <= (f32)(g.Ws - 1) && QY >= 0.f && QY <= (f32)(Hs - 1))) continue;
                const f32 w = g.weight_at((int)std::floor(QX + 0.5f), (int)std::floor(QY + 0.5f), c);
                if (!std::isfinite(w) || !(w > 0.f)) continue;
                B.qx.push_back(QX);
                B.qy.push_back(QY);
                B.w.push_back(w);
                B.x.push_back(xv);
                B.ch.push_back((uint8_t)c);
                ++B.hist[(size_t)std::min((int)QY, Hs - 2)];
            }
        }
    });
    // raw-order offsets of each block, and of each (output row, block) in the sorted order
    std::vector<size_t> base((size_t)nb + 1, 0);
    for (int b = 0; b < nb; ++b) base[(size_t)b + 1] = base[(size_t)b] + blk[(size_t)b].qx.size();
    const size_t n = base[(size_t)nb];
    S.row_start.assign((size_t)Hs + 1, 0u);
    for (int r = 0; r < Hs; ++r) {
        uint32_t s = 0;
        for (int b = 0; b < nb; ++b) s += blk[(size_t)b].hist[(size_t)r];
        S.row_start[(size_t)r + 1] = S.row_start[(size_t)r] + s;
    }
    // hist[r] becomes block b's first slot within row r (rows in parallel)
    parallel_rows(Hs, cfg.num_threads, [&](int r) {
        uint32_t o = S.row_start[(size_t)r];
        for (int b = 0; b < nb; ++b) {
            uint32_t& h = blk[(size_t)b].hist[(size_t)r];
            const uint32_t c = h;
            h = o;
            o += c;
        }
    });
    S.qx.resize(n); S.qy.resize(n); S.w.resize(n); S.x.resize(n); S.r.assign(n, 0.f); S.ch.resize(n);
    S.order.resize(n);
    parallel_rows(nb, cfg.num_threads, [&](int b) {
        Block& B = blk[(size_t)b];
        const size_t o = base[(size_t)b], m = B.qx.size();
        std::copy(B.qx.begin(), B.qx.end(), S.qx.begin() + (std::ptrdiff_t)o);
        std::copy(B.qy.begin(), B.qy.end(), S.qy.begin() + (std::ptrdiff_t)o);
        std::copy(B.w.begin(), B.w.end(), S.w.begin() + (std::ptrdiff_t)o);
        std::copy(B.x.begin(), B.x.end(), S.x.begin() + (std::ptrdiff_t)o);
        std::copy(B.ch.begin(), B.ch.end(), S.ch.begin() + (std::ptrdiff_t)o);
        for (size_t k = 0; k < m; ++k)
            S.order[B.hist[(size_t)std::min((int)B.qy[k], Hs - 2)]++] = (uint32_t)(o + k);
        B = Block();
    });
}

inline f32 lsq_bilinear(const Image& im, f32 QX, f32 QY, int c, int Ws, int Hs, int& x0, int& y0, f32& fx, f32& fy) {
    x0 = std::min((int)QX, Ws - 2);
    y0 = std::min((int)QY, Hs - 2);
    fx = QX - (f32)x0;
    fy = QY - (f32)y0;
    return (1.f - fy) * ((1.f - fx) * im.at(y0, x0, c) + fx * im.at(y0, x0 + 1, c)) +
           fy * ((1.f - fx) * im.at(y0 + 1, x0, c) + fx * im.at(y0 + 1, x0 + 1, c));
}

constexpr size_t kLsqChunk = 1u << 16;

// r = w (A y - x) for every sample; returns the frame's weighted squared error sum w (A y - x)^2
double lsq_residual(const Image& y, LsqSamples& S, const Config& cfg) {
    const size_t n = S.n();
    if (n == 0) return 0.0;
    const int nchunks = (int)((n + kLsqChunk - 1) / kLsqChunk);
    std::vector<double> part((size_t)nchunks, 0.0);
    parallel_rows(nchunks, cfg.num_threads, [&](int k) {
        const size_t a = (size_t)k * kLsqChunk, b = std::min(n, a + kLsqChunk);
        double e = 0.0;
        int x0, y0;
        f32 fx, fy;
        for (size_t s = a; s < b; ++s) {
            const f32 d = lsq_bilinear(y, S.qx[s], S.qy[s], S.ch[s], y.w, y.h, x0, y0, fx, fy) - S.x[s];
            S.r[s] = S.w[s] * d;
            e += (double)S.w[s] * (double)d * (double)d;
        }
        part[(size_t)k] = e;
    });
    double e = 0.0;
    for (double p : part) e += p;
    return e;
}

// G += A^T r (half the gradient of the frame's term), gathered by output row -- row Y takes the samples whose
// bilinear footprint starts on row Y or Y - 1, so every row is written by one thread (deterministic)
void lsq_gather_add(Image& G, const LsqSamples& S, const Config& cfg) {
    const int Hs = G.h, Ws = G.w;
    if (S.n() == 0) return;
    parallel_rows(Hs, cfg.num_threads, [&](int Y) {
        f32* gr = &G.at(Y, 0, 0);
        for (int b = Y - 1; b <= Y; ++b) {
            if (b < 0 || b > Hs - 2) continue;
            for (uint32_t t = S.row_start[(size_t)b]; t < S.row_start[(size_t)b + 1]; ++t) {
                const uint32_t s = S.order[t];
                const int x0 = std::min((int)S.qx[s], Ws - 2);
                const f32 fx = S.qx[s] - (f32)x0;
                const f32 fy = S.qy[s] - (f32)b;
                const f32 v = S.r[s] * ((b == Y) ? 1.f - fy : fy);
                const int c = S.ch[s];
                gr[(size_t)x0 * 3u + c] += v * (1.f - fx);
                gr[(size_t)(x0 + 1) * 3u + c] += v * fx;
            }
        }
    });
}

// sum w (A G)^2 over the frame's samples (the curvature along G)
double lsq_curvature(const Image& G, const LsqSamples& S, const Config& cfg) {
    const size_t n = S.n();
    if (n == 0) return 0.0;
    const int nchunks = (int)((n + kLsqChunk - 1) / kLsqChunk);
    std::vector<double> part((size_t)nchunks, 0.0);
    parallel_rows(nchunks, cfg.num_threads, [&](int k) {
        const size_t a = (size_t)k * kLsqChunk, b = std::min(n, a + kLsqChunk);
        double h = 0.0;
        int x0, y0;
        f32 fx, fy;
        for (size_t s = a; s < b; ++s) {
            const f32 ag = lsq_bilinear(G, S.qx[s], S.qy[s], S.ch[s], G.w, G.h, x0, y0, fx, fy);
            h += (double)S.w[s] * (double)ag * (double)ag;
        }
        part[(size_t)k] = h;
    });
    double h = 0.0;
    for (double p : part) h += p;
    return h;
}

// In-place normalised box filter of width 2h + 1 along x and then y, zero outside the image (a symmetric operator B,
// so B B is the symmetric tent filter of radius 2h and <G, B B G> = |B G|^2 >= 0). Rows / column strips in parallel.
void lsq_box(Image& G, int h, const Config& cfg) {
    if (h <= 0) return;
    const int H = G.h, W = G.w, C = G.c;
    const f32 inv = 1.f / (f32)(2 * h + 1);
    parallel_rows(H, cfg.num_threads, [&](int y) {
        f32* row = &G.at(y, 0, 0);
        std::vector<f32> src(row, row + (size_t)W * C);
        for (int c = 0; c < C; ++c) {
            double s = 0.0;
            for (int x = 0; x <= std::min(h, W - 1); ++x) s += src[(size_t)x * C + c];
            for (int x = 0; x < W; ++x) {
                row[(size_t)x * C + c] = (f32)s * inv;
                const int xa = x + h + 1, xr = x - h;
                if (xa < W) s += src[(size_t)xa * C + c];
                if (xr >= 0) s -= src[(size_t)xr * C + c];
            }
        }
    });
    constexpr int kStrip = 64;
    const int ns = (W + kStrip - 1) / kStrip;
    parallel_rows(ns, cfg.num_threads, [&](int st) {
        const int x0 = st * kStrip, x1 = std::min(W, x0 + kStrip);
        const size_t sw = (size_t)(x1 - x0) * C;
        std::vector<f32> col((size_t)H * sw);
        for (int y = 0; y < H; ++y) std::copy(&G.at(y, x0, 0), &G.at(y, x0, 0) + sw, &col[(size_t)y * sw]);
        std::vector<double> s(sw, 0.0);
        for (int y = 0; y <= std::min(h, H - 1); ++y)
            for (size_t k = 0; k < sw; ++k) s[k] += col[(size_t)y * sw + k];
        for (int y = 0; y < H; ++y) {
            f32* out = &G.at(y, x0, 0);
            for (size_t k = 0; k < sw; ++k) out[k] = (f32)s[k] * inv;
            const int ya = y + h + 1, yr = y - h;
            if (ya < H) for (size_t k = 0; k < sw; ++k) s[k] += col[(size_t)ya * sw + k];
            if (yr >= 0) for (size_t k = 0; k < sw; ++k) s[k] -= col[(size_t)yr * sw + k];
        }
    });
}

} // namespace

bool lsq_refine(Image& y, const Image& ref, const std::vector<LsqFrame>& frames, const LsqLoader& load,
                int tile_size, const Config& cfg, const std::function<void(int, int)>& progress, std::string* note) {
    if (!cfg.bayer_mode || y.c != 3 || y.h < 2 || y.w < 2 || ref.h <= 0 || ref.w <= 0) {
        if (note) *note = "least-squares SR merge: needs a Bayer burst";
        return false;
    }
    // Steepest descent on the whole burst's objective E(y) = sum over frames of sum w (A y - x)^2: per iteration one
    // pass over the frames for the residuals and the gradient G, one for the exact line search along the direction
    // d (G through a tent filter, below), then y -= alpha d with alpha the minimum of E on that line. Frames are rebuilt from the
    // loader in each pass, so only one frame's samples are held at a time.
    const int iters = std::max(1, std::min(8, cfg.lsq_merge_cycles));
    const int nf = 1 + (int)frames.size();
    // build frame fi (-1 = the reference) into S; false = the frame is not used
    int skipped = 0;
    std::vector<uint8_t> usable((size_t)nf, 1u);
    using lsq_clock = std::chrono::steady_clock;
    auto ms_since = [](lsq_clock::time_point t) {
        return std::chrono::duration<double, std::milli>(lsq_clock::now() - t).count();
    };
    double ms_load = 0.0, ms_build = 0.0, ms_solve = 0.0;
    auto build = [&](int fi, LsqSamples& S) -> bool {
        if (!usable[(size_t)(fi + 1)]) return false;
        const auto t0 = lsq_clock::now();
        LsqGeom geo;
        if (fi < 0) {
            geo.init(nullptr, nullptr, nullptr, ref.h, ref.w, y.w, y.h, tile_size, cfg);
            lsq_build(ref, geo, cfg, S);
            ms_build += ms_since(t0);
            return true;
        }
        const LsqFrame& f = frames[(size_t)fi];
        Image scratch;
        const Image* img = nullptr;
        // a global pre-alignment warp is not inverted here: such frames keep only their kernel-merge contribution
        if (f.flow && f.rob && !f.flow->has_global_h && load) img = load(f.index, scratch);
        ms_load += ms_since(t0);
        const auto t1 = lsq_clock::now();
        if (!img || img->h != ref.h || img->w != ref.w) {
            usable[(size_t)(fi + 1)] = 0u;
            ++skipped;
            return false;
        }
        geo.init(f.flow, f.rob, f.rob8, ref.h, ref.w, y.w, y.h, tile_size, cfg);
        lsq_build(*img, geo, cfg, S);
        ms_build += ms_since(t1);
        return true;
    };
    Image G(y.h, y.w, 3);
    const int total = iters * 2 * nf;
    int done = 0, steps = 0;
    std::string log;
    for (int it = 0; it < iters; ++it) {
        std::fill(G.data.begin(), G.data.end(), 0.f);
        double e = 0.0;
        size_t ns = 0;
        for (int fi = -1; fi < (int)frames.size(); ++fi) {
            if (progress) progress(done, total);
            ++done;
            LsqSamples S;
            if (!build(fi, S)) continue;
            const auto t0 = lsq_clock::now();
            e += lsq_residual(y, S, cfg);
            lsq_gather_add(G, S, cfg);
            ms_solve += ms_since(t0);
            ns += S.n();
        }
        // The descent direction is the gradient through the tent filter T = B B (radius 2h = two raw pixels, the
        // Bayer spacing of one colour): the raw gradient only touches the output pixels next to each colour's sample
        // sites, so where few frames contribute (the reference alone, under rejection) a plain step paints the CFA
        // mosaic into the image. d = T G is still a descent direction (T is positive semi-definite) and the exact
        // line search along it is alpha = <G, d> / sum w (A d)^2, with <G, d> = |B G|^2.
        const int bh = std::max(1, (int)std::lround(cfg.scale));
        lsq_box(G, bh, cfg);
        double gg = 0.0;
        for (f32 v : G.data) gg += (double)v * (double)v;
        lsq_box(G, bh, cfg);
        double hh = 0.0;
        for (int fi = -1; fi < (int)frames.size(); ++fi) {
            if (progress) progress(done, total);
            ++done;
            LsqSamples S;
            if (!build(fi, S)) continue;
            const auto t0 = lsq_clock::now();
            hh += lsq_curvature(G, S, cfg);
            ms_solve += ms_since(t0);
        }
        char b[200];
        if (!(gg > 0.0) || !(hh > 0.0) || ns == 0) {
            std::snprintf(b, sizeof b, "%siteration %d: no step", log.empty() ? "" : "; ", it + 1);
            log += b;
            break;
        }
        const double alpha = gg / hh;
        const f32 af = (f32)alpha;
        parallel_rows(y.h, cfg.num_threads, [&](int Y) {
            f32* yr = &y.at(Y, 0, 0);
            const f32* gr = &G.at(Y, 0, 0);
            for (size_t i = 0; i < (size_t)y.w * 3u; ++i) yr[i] -= af * gr[i];
        });
        ++steps;
        // E on the line: E(alpha) = E - 2 alpha <G, d> + alpha^2 sum w (A d)^2 (exact: A is linear)
        const double e1 = std::max(0.0, e - 2.0 * alpha * gg + alpha * alpha * hh);
        std::snprintf(b, sizeof b, "%siteration %d: rms %.5f -> %.5f (alpha %.3g)", log.empty() ? "" : "; ", it + 1,
                      std::sqrt(e / (double)ns), std::sqrt(e1 / (double)ns), alpha);
        log += b;
    }
    if (note) {
        char b[400];
        std::snprintf(b, sizeof b,
                      "least-squares SR merge: %d frames, %d of %d steps, %d skipped (%s) [load %.0f ms, samples %.0f "
                      "ms, solve %.0f ms]",
                      nf, steps, iters, skipped, log.c_str(), ms_load, ms_build, ms_solve);
        *note = b;
    }
    return steps > 0;
}

} // namespace hhsr
