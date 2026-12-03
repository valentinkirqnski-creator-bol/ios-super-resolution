// wr84_shared.h - the Wronski et al. kernel-regression merge of the app's commit 88759c3 (core/kernels.cpp
// estimate_kernels, core/merge.cpp accumulate_comp / accumulate_ref, pipeline_paths.cpp's num / den normalisation),
// as dual-language (Metal / C++) per-pixel functions over plain buffers, fed with GCam 8.4's flow and robustness
// masks (core/gcam84/sabre). Our own code (88759c3), no Google code.
//
// Compiled three ways, like gpu/sb84_*.h:
//   * Metal: Wronski84Kernels.metal, compiled at run time with fast math off (wr84_metal.mm);
//   * C++ through the msl_shim (tools/gcam84_wronski): Wronski84Kernels.metal compiled as C++, the PC mirror;
//   * plain C++ (wr84_merge.cpp, the CPU device and ground truth).
// The expressions are 88759c3's, operation by operation (same order, no contraction: the .metal sets fp contract off,
// the C++ is built with -ffp-contract=off / `#pragma clang fp contract(off)`), so the C++ build is bit-identical to
// 88759c3's own code on the same inputs (tools/gcam84_wronski/test_wr84.cpp proves it). Only the libm functions differ
// between targets: exp / sqrt are std::exp / std::sqrt on the CPU and in the shim (bit-identical) and
// metal::precise::exp / sqrt on the GPU (a few ulp from libm at most; 88759c3's own Metal twin used fast::exp).
//
// Inputs per frame (merge order, frame 0 = GCam's base = Wronski's reference):
//   raw     ushort  W x H     the frame's mosaic (DN) on the raw view (rect A), the SABRE engine's b_raw buffer
//   value of a sample at CFA site s = (y & 1) * 2 + (x & 1):  v = (float)DN * gs[s] + bs[s]
//           (gs / bs = the SABRE uniforms gains / black_levels_times_gains re-indexed by site: (DN - black) / (white -
//           black) x AWB gain x exposure ratio, the same normalisation 88759c3's loader + exposure match produce)
//   cov     float   GW x GH x 3   Wronski kernel covariance (xx, xy, yy) of THIS frame (88759c3: every frame,
//           reference included, gets its own estimate_kernels; a comparison frame's covariance is read at its warped
//           position), wr84_cov_pixel
//   flow    ushort  tw x th x 4   GCam 8.4's flow texture of the frame (fp16 uv), as the SABRE merge reads it
//   dil     uchar   QW x QH   GCam 8.4's dilated weight of the frame (the SABRE merge's frame weight), = Wronski's R
// Per output band: nd float OW x rows x 6 = num R G B, den R G B (88759c3's num / den images), then norm ushort x 4
// = the normalised RGBA16F texture the SABRE normalise pass writes (rgb = num / den, alpha = GCam's from the
// accumulated mask), so GCam's resolve / merge-count map / DNG / finishing run unchanged.
//
// Flow and mask mapping (wr84_gcam_fetch), per output pixel (ox, oy) of the band:
//   tcx = tox[ox], tcy = toy[oy]                      the GPU fragment coordinate of that output pixel (frag_tc)
//   texel = (nearest(tcx * fso.x + fso.z, tw), nearest(tcy * fso.y + fso.w, th))   = the SABRE merge's fetch, NEAREST,
//           fso = (GW / (8 tw), GH / (8 th), jx / GW, jy / GH): texel (i, j) covers gray px [8 i - jx', 8 i - jx' + 8)
//           with jx' = jx * 8 tw / GW ~ jx, the frame's grid jitter (default_grid_offset), i.e. raw px [16 i - 2 jx', ..+16)
//   (global pre-alignment on: + the frame's affine model at (tcx, tcy) in uv, exactly as the SABRE merge adds it)
//   flowx = h2f(texel.x) * W, flowy = h2f(texel.y) * H   uv -> raw px (= 2 x GCam's gray-px vector after the median /
//           fp16); positive = the frame's content is at reference position + flow (88759c3's lr_mov = lr + flow)
//   R = sample_u8(dil, tcx, tcy)                      the bilinear (GPU 8-bit sub-texel) fetch the SABRE merge weights
//           the frame with; used as 88759c3's local_r (one value for all three CFA channels)
// 88759c3's own coordinates are kept: output pixel (ox, oy) sits at raw (ox / scale, oy / scale) (pixel centres on
// integers, no +0.5): at scale 1 that is GCam's own pixel; at scale 2 the merge grid is 0.25 raw px (half an output px)
// up-left of GCam's 2x grid (88759c3's documented hr / scale convention). The flow and mask fetch use GCam's own
// coordinate of the output pixel.
#pragma once
#include "../sabre/gpu/sb84_passes.h"

#if defined(__METAL_VERSION__)
#define WR84_EXP(x) metal::precise::exp(x)
#define WR84_SQRT(x) metal::precise::sqrt(x)
#define WR84_TRUNC(x) metal::trunc(x)
#define WR84_FLOOR(x) metal::floor(x)
#define WR84_FABS(x) metal::fabs(x)
#define WR84_ISFINITE(x) metal::isfinite(x)
#define WR84_COPYSIGN(a, b) metal::copysign(a, b)
#define WR84_LROUND(x) ((int)metal::round(x))   // round half away from zero == std::lround (|x| < 2^31)
#else
#include <cmath>
#define WR84_EXP(x) std::exp(x)
#define WR84_SQRT(x) std::sqrt(x)
#define WR84_TRUNC(x) std::trunc(x)
#define WR84_FLOOR(x) std::floor(x)
#define WR84_FABS(x) std::fabs(x)
#define WR84_ISFINITE(x) std::isfinite(x)
#define WR84_COPYSIGN(a, b) std::copysign(a, b)
#define WR84_LROUND(x) ((int)std::lround(x))   // 88759c3 cuda_round_to_int
#endif

// ------------------------------------------------------------------ uniforms (float / int only: same layout in MSL and C++)
struct Wr84CovP {
    int W, H, GW, GH;           // raw view; covariance field GW x GH (= W / 2 x H / 2, one entry per Bayer quad)
    float gs[4], bs[4];         // per CFA site s = (y & 1) * 2 + (x & 1): value = DN * gs[s] + bs[s]
    int ry, rx, by, bx;         // positions of R and B in the 2x2 pattern
    int blue_top, diag;         // 88759c3 kernels.cpp t16_blue_top / t16_diag
    float alpha, beta;          // GAT noise model = 88759c3 Config::noise_alpha() / noise_beta()
    float k_detail, k_denoise, D_th, D_tr, k_stretch, k_shrink;
    int selection;              // 0 = SelectionLaw::HardThreshold, 1 = SelectionLaw::Linear (88759c3 default)
};
struct Wr84MergeP {
    int W, H, GW, GH;           // raw view, covariance field
    int OW, y0, rows;           // output grid width, band start row, band rows
    float scale;                // output / raw (88759c3 Config::scale): 1 or 2
    float gs[4], bs[4];         // this frame's sample values (see Wr84CovP)
    int ch[4];                  // CFA channel (0 R, 1 G, 2 B) of site s
    float fso[4];               // GCam flow_scale_offset of this frame (SABRE merge uniform)
    float pre[6];               // global pre-alignment (the app's, not Google's; Sb84MergeP::pre): flow += model(u, v)
    int pre_on;                 //   in texture units, as the SABRE merge / rejection; 0 = GCam's exact fetch
    int tw, th, QW, QH;         // flow texture, dilated-weight texture sizes
};
struct Wr84NormP {
    int OW, y0, rows, QW, QH;
    float a_scale, a_bias;      // alpha = accumulated x a_scale + a_bias (the SABRE normalise uniforms)
};

// ------------------------------------------------------------------ samples
inline float wr84_val(SB84_DEV const sb84_u16 *raw, int W, int i, int j, float g, float b) {
    const float d = (float)raw[(sb84_i64)i * W + j];
    const float p = d * g;
    return p + b;
}

// ------------------------------------------------------------------ kernel covariance (88759c3 core/kernels.cpp, t16 path)
// tensor16_shared.h t16_gat
inline float wr84_gat(float v, float alpha, float beta) {
    const float c = 0.375f * alpha * alpha + beta;
    const float t = alpha * v + c;
    return (2.f / alpha) * WR84_SQRT(t > 0.f ? t : 0.f);
}
// tensor16_shared.h t16_structure (Config::kernel_tensor16, 88759c3's default), the raw read through wr84_val
inline void wr84_t16_structure(SB84_DEV const sb84_u16 *raw, Wr84CovP P, int y, int x, SB84_THREAD float *S) {
    const int gh = P.GH, gw = P.GW;
    const int sr = P.ry * 2 + (1 - P.rx), sb = P.by * 2 + (1 - P.bx);   // sites of the green on R's / B's row
    float g0[9], g1[9];
    for (int dy = -1; dy <= 1; ++dy) {
        int qy = y + dy;
        qy = qy < 0 ? 0 : (qy > gh - 1 ? gh - 1 : qy);
        for (int dx = -1; dx <= 1; ++dx) {
            int qx = x + dx;
            qx = qx < 0 ? 0 : (qx > gw - 1 ? gw - 1 : qx);
            const float vGr = wr84_val(raw, P.W, 2 * qy + P.ry, 2 * qx + (1 - P.rx), P.gs[sr], P.bs[sr]);   // green on R's row
            const float vGb = wr84_val(raw, P.W, 2 * qy + P.by, 2 * qx + (1 - P.bx), P.gs[sb], P.bs[sb]);   // green on B's row
            const float Gr = wr84_gat(vGr, P.alpha, P.beta);
            const float Gb = wr84_gat(vGb, P.alpha, P.beta);
            const int idx = (dy + 1) * 3 + (dx + 1);
            g0[idx] = P.blue_top ? Gb : Gr;
            g1[idx] = P.blue_top ? Gr : Gb;
        }
    }
    float sxx = 0.f, syy = 0.f, sxy = 0.f;
    for (int sy = 0; sy < 2; ++sy) {
        for (int sx = 0; sx < 2; ++sx) {
            const float G00 = g0[sy * 3 + sx], G01 = g0[sy * 3 + sx + 1];
            const float G10 = g1[sy * 3 + sx], G11 = g1[sy * 3 + sx + 1];
            const float G20 = g0[(sy + 1) * 3 + sx], G21 = g0[(sy + 1) * 3 + sx + 1];
            const float G30 = g1[(sy + 1) * 3 + sx], G31 = g1[(sy + 1) * 3 + sx + 1];
            float b_dx, b_dy, r_dx, r_dy;
            if (P.diag) {
                b_dx = 0.5f * ((G11 - G01) + (G21 - G10)); b_dy = 0.5f * ((G01 - G10) + (G11 - G21));
                r_dx = 0.5f * ((G21 - G10) + (G30 - G20)); r_dy = 0.5f * ((G21 - G30) + (G10 - G20));
            } else {
                b_dx = 0.5f * ((G11 - G00) + (G20 - G10)); b_dy = 0.5f * ((G00 - G10) + (G11 - G20));
                r_dx = 0.5f * ((G21 - G11) + (G31 - G20)); r_dy = 0.5f * ((G21 - G31) + (G11 - G20));
            }
            const float g1_dx = 0.5f * (G21 - G00), g1_dy = 0.5f * (G01 - G20);
            const float g2_dx = 0.5f * (G31 - G10), g2_dy = 0.5f * (G11 - G30);
            sxx += b_dx * b_dx + r_dx * r_dx + g1_dx * g1_dx + g2_dx * g2_dx;
            syy += b_dy * b_dy + r_dy * r_dy + g1_dy * g1_dy + g2_dy * g2_dy;
            sxy += b_dx * b_dy + r_dx * r_dy + g1_dx * g1_dy + g2_dx * g2_dy;
        }
    }
    sxx /= 16.f; syy /= 16.f; sxy /= 16.f;
    const float c0 = 0.5f * (sxx + syy), c1 = 0.5f * (syy - sxx);
    const float nx = c0 + sxy, ny = c0 - sxy, nz = c1;
    S[0] = 2.f * nx;
    S[1] = -2.f * nz;
    S[2] = 2.f * ny;
}
// linalg.h real_polyroots_2 / eigen_val_2x2 / eigen_vect_2x2 / eigen_elmts_2x2
inline void wr84_eigen_2x2(float m00, float m01, float m10, float m11, SB84_THREAD float *l, SB84_THREAD float *e1,
                           SB84_THREAD float *e2) {
    {
        const float a = 1.f;
        const float b = -(m00 + m11);
        const float c = m00 * m11 - m01 * m10;
        const float delta = b * b - 4.f * a * c;
        const float r1 = (-b + WR84_SQRT(delta)) / (2.f * a);
        const float r2 = (-b - WR84_SQRT(delta)) / (2.f * a);
        if (WR84_FABS(r1) >= WR84_FABS(r2)) { l[0] = r1; l[1] = r2; }
        else { l[0] = r2; l[1] = r1; }
    }
    if (m01 == 0.f && m00 == m11) {
        e1[0] = 1.f; e1[1] = 0.f;
        e2[0] = 0.f; e2[1] = 1.f;
        return;
    }
    e1[0] = m00 + m01 - l[1];
    e1[1] = m10 + m11 - l[1];
    if (e1[0] == 0.f) {
        e1[1] = 1.f;
        e2[0] = 1.f;
        e2[1] = 0.f;
    } else if (e1[1] == 0.f) {
        e1[0] = 1.f;
        e2[0] = 0.f;
        e2[1] = 1.f;
    } else {
        const float norm_ = WR84_SQRT(e1[0] * e1[0] + e1[1] * e1[1]);
        e1[0] /= norm_;
        e1[1] /= norm_;
        const float sign = WR84_COPYSIGN(1.f, e1[0]);
        e2[1] = WR84_FABS(e1[0]);
        e2[0] = -e1[1] * sign;
    }
}
// kernels.cpp compute_k (460-main kernels.py)
inline void wr84_compute_k(float l1, float l2, Wr84CovP P, SB84_THREAD float &k1, SB84_THREAD float &k2) {
    const float A = 1.f + WR84_SQRT((l1 - l2) / (l1 + l2));
    const float D = sb84_min(1.f, sb84_max(0.f, 1.f - WR84_SQRT(l1) / P.D_tr + P.D_th));
    float kk1, kk2;
    if (P.selection == 0) {
        if (A > 1.95f) { kk1 = 1.f / P.k_shrink; kk2 = P.k_stretch; }
        else { kk1 = 1.f; kk2 = 1.f; }
    } else {
        if (l1 + l2 > 0.f && WR84_ISFINITE(A)) {
            kk1 = (2.f - A) + (A - 1.f) / P.k_shrink;
            kk2 = (2.f - A) + (A - 1.f) * P.k_stretch;
        } else { kk1 = 1.f; kk2 = 1.f; }
    }
    k1 = P.k_detail * ((1.f - D) * kk1 + D * P.k_denoise);
    k2 = P.k_detail * ((1.f - D) * kk2 + D * P.k_denoise);
}
// one covariance entry (quad (x, y)): (xx, xy, yy)
inline void wr84_cov_pixel(SB84_DEV const sb84_u16 *raw, Wr84CovP P, int y, int x, SB84_THREAD float *c3) {
    float S[3];
    wr84_t16_structure(raw, P, y, x, S);
    float l[2], e1[2], e2[2];
    wr84_eigen_2x2(S[0], S[1], S[1], S[2], l, e1, e2);
    float k1, k2;
    wr84_compute_k(l[0], l[1], P, k1, k2);
    const float k1s = k1 * k1, k2s = k2 * k2;
    c3[0] = k1s * e1[0] * e1[0] + k2s * e2[0] * e2[0];
    c3[1] = k1s * e1[0] * e1[1] + k2s * e2[0] * e2[1];
    c3[2] = k1s * e1[1] * e1[1] + k2s * e2[1] * e2[1];
}

// ------------------------------------------------------------------ merge (88759c3 core/merge.cpp)
// merge.cpp soften_inv_cov
inline void wr84_soften_inv_cov(SB84_THREAD float &ixx, SB84_THREAD float &ixy, SB84_THREAD float &iyy) {
    const float k_max_abs = 32.f;
    const float m = sb84_max(WR84_FABS(ixx), sb84_max(WR84_FABS(iyy), WR84_FABS(ixy)));
    if (!(m > k_max_abs) || !WR84_ISFINITE(m)) {
        if (!WR84_ISFINITE(ixx) || !WR84_ISFINITE(ixy) || !WR84_ISFINITE(iyy)) {
            ixx = 2.f;
            ixy = 0.f;
            iyy = 2.f;
        }
        return;
    }
    const float s = k_max_abs / m;
    ixx *= s;
    ixy *= s;
    iyy *= s;
}
inline float wr84_cov_lerp2(SB84_DEV const float *cov, int GW, int fy, int fx, int cy, int cx, float frac_x, float frac_y, int idx) {
    const float tl = cov[((sb84_i64)fy * GW + fx) * 3 + idx];
    const float tr = cov[((sb84_i64)fy * GW + cx) * 3 + idx];
    const float bl = cov[((sb84_i64)cy * GW + fx) * 3 + idx];
    const float br = cov[((sb84_i64)cy * GW + cx) * 3 + idx];
    const float top = tl + frac_x * (tr - tl);
    const float bot = bl + frac_x * (br - bl);
    return top + frac_y * (bot - top);
}
// merge.cpp interp_inv_cov (no_invert = false). raw_det: the comparison path (int() indices, raw 1 / det);
// otherwise the reference path (floor indices, invert_sym_2x2)
inline void wr84_interp_inv_cov(SB84_DEV const float *cov, int GW, int GH, float kmap_i, float kmap_j, SB84_THREAD float &ixx,
                                SB84_THREAD float &ixy, SB84_THREAD float &iyy, bool raw_det) {
    const float frac_x = kmap_j - WR84_TRUNC(kmap_j);
    const float frac_y = kmap_i - WR84_TRUNC(kmap_i);
    int fx, fy;
    if (raw_det) {
        fx = (int)kmap_j; fx = fx < 0 ? 0 : fx;
        fy = (int)kmap_i; fy = fy < 0 ? 0 : fy;
    } else {
        fx = (int)WR84_FLOOR(kmap_j); fx = fx < 0 ? 0 : fx;
        fy = (int)WR84_FLOOR(kmap_i); fy = fy < 0 ? 0 : fy;
    }
    const int cx = (fx + 1 < GW - 1) ? fx + 1 : GW - 1, cy = (fy + 1 < GH - 1) ? fy + 1 : GH - 1;
    const float xx = wr84_cov_lerp2(cov, GW, fy, fx, cy, cx, frac_x, frac_y, 0);
    const float xy = wr84_cov_lerp2(cov, GW, fy, fx, cy, cx, frac_x, frac_y, 1);
    const float yy = wr84_cov_lerp2(cov, GW, fy, fx, cy, cx, frac_x, frac_y, 2);
    if (raw_det) {
        const float det = xx * yy - xy * xy;
        if (WR84_FABS(det) > 1e-10f) {
            const float inv_det = 1.f / det;
            ixx = inv_det * yy;
            ixy = -inv_det * xy;
            iyy = inv_det * xx;
        } else {
            ixx = 1.f;
            ixy = 0.f;
            iyy = 1.f;
        }
    } else {   // linalg.h invert_2x2 (m00 xx, m01 xy, m10 xy, m11 yy), EPSILON_DIV 1e-10
        const float det = xx * yy - xy * xy;
        if (WR84_FABS(det) > 1e-10f) {
            const float det_i = 1.f / det;
            ixx = yy * det_i;
            ixy = -xy * det_i;
            iyy = xx * det_i;
        } else {
            ixx = 1.f;
            ixy = 0.f;
            iyy = 1.f;
        }
    }
    wr84_soften_inv_cov(ixx, ixy, iyy);
}

// GCam 8.4's flow vector (raw px) and robustness weight for the output pixel at fragment coordinate (tcx, tcy)
inline void wr84_gcam_fetch(sb84_alu_t alu, Wr84MergeP P, SB84_DEV const sb84_u16 *flow, SB84_DEV const sb84_u8 *dil, float tcx,
                            float tcy, SB84_THREAD float &flowx, SB84_THREAD float &flowy, SB84_THREAD float &r) {
    const int fxi = sb84_nearest_index(sb84_mad(tcx, P.fso[0], P.fso[2]), P.tw);
    const int fyi = sb84_nearest_index(sb84_mad(tcy, P.fso[1], P.fso[3]), P.th);
    const sb84_i64 fo = ((sb84_i64)fyi * P.tw + fxi) * 4;
    float fl0 = sb84_h2f((sb84_u32)flow[fo]), fl1 = sb84_h2f((sb84_u32)flow[fo + 1]);
    if (P.pre_on != 0) {   // global pre-alignment: the same total flow (model + residual tile flow) as sb84_merge_pixel
        fl0 = fl0 + sb84_mad(tcx, P.pre[0], sb84_mad(tcy, P.pre[1], P.pre[2]));
        fl1 = fl1 + sb84_mad(tcx, P.pre[3], sb84_mad(tcy, P.pre[4], P.pre[5]));
    }
    flowx = fl0 * (float)P.W;
    flowy = fl1 * (float)P.H;
    r = sb84_sample_u8(alu, dil, P.QW, P.QH, tcx, tcy);
}

// merge.cpp accumulate_comp for one output pixel (hr_j, hr_i), steerable kernel, Bayer, the default path of 88759c3
// (no dense / affine / bilinear flow, no homography, no gcam_sabre_kernel), with the flow vector and R given.
// nd: this pixel's num R G B, den R G B, added to as 88759c3 adds to num / den (nothing when the warped position
// leaves the frame).
inline void wr84_comp_core(SB84_DEV const sb84_u16 *raw, SB84_DEV const float *cov, Wr84MergeP P, int hr_i, int hr_j, float flowx,
                           float flowy, float r, SB84_THREAD float *nd) {
    const int lr_h = P.H, lr_w = P.W;
    const float lr_x = (float)hr_j / P.scale;
    const float lr_y = (float)hr_i / P.scale;
    const float lr_mov_x = lr_x + flowx;
    const float lr_mov_y = lr_y + flowy;
    if (!(lr_mov_x >= 0.f && lr_mov_x < (float)lr_w && lr_mov_y >= 0.f && lr_mov_y < (float)lr_h)) return;
    float ixx = 0.f, ixy = 0.f, iyy = 0.f;
    {
        const float kmap_j = (lr_mov_x - 0.5f) / 2.f;
        const float kmap_i = (lr_mov_y - 0.5f) / 2.f;
        wr84_interp_inv_cov(cov, P.GW, P.GH, kmap_i, kmap_j, ixx, ixy, iyy, true);
    }
    const int center_j = WR84_LROUND(lr_mov_x);
    const int center_i = WR84_LROUND(lr_mov_y);
    float val[3] = {0.f, 0.f, 0.f}, acc[3] = {0.f, 0.f, 0.f};
    for (int di = -1; di <= 1; ++di) {
        for (int dj = -1; dj <= 1; ++dj) {
            const int j = center_j + dj;
            const int i = center_i + di;
            if (!(j >= 0 && j < lr_w && i >= 0 && i < lr_h)) continue;
            const int s = (i & 1) * 2 + (j & 1);
            const int channel = P.ch[s];
            const float c = wr84_val(raw, lr_w, i, j, P.gs[s], P.bs[s]);
            const float dist_x = (float)j - lr_mov_x;
            const float dist_y = (float)i - lr_mov_y;
            float z = ixx * dist_x * dist_x + 2.f * ixy * dist_x * dist_y + iyy * dist_y * dist_y;
            z = sb84_max(0.f, z);
            const float w = WR84_EXP(-0.5f * z);
            const float lr_c = r;
            val[channel] += w * lr_c * c;
            acc[channel] += w * lr_c;
        }
    }
    for (int ch = 0; ch < 3; ++ch) {
        nd[ch] += val[ch];
        nd[3 + ch] += acc[ch];
    }
}
// the comparison frame's contribution to output pixel (hr_j, hr_i) with GCam 8.4's flow and robustness
inline void wr84_comp_pixel(sb84_alu_t alu, SB84_DEV const sb84_u16 *raw, SB84_DEV const float *cov, SB84_DEV const sb84_u16 *flow,
                            SB84_DEV const sb84_u8 *dil, Wr84MergeP P, int hr_i, int hr_j, float tcx, float tcy,
                            SB84_THREAD float *nd) {
    float flowx, flowy, r;
    wr84_gcam_fetch(alu, P, flow, dil, tcx, tcy, flowx, flowy, r);
    wr84_comp_core(raw, cov, P, hr_i, hr_j, flowx, flowy, r, nd);
}
// merge.cpp accumulate_ref for one output pixel (fixed radius 1, no denoise power, no demosaic fallback)
inline void wr84_ref_pixel(SB84_DEV const sb84_u16 *raw, SB84_DEV const float *cov, Wr84MergeP P, int hr_i, int hr_j,
                           SB84_THREAD float *nd) {
    const int lr_h = P.H, lr_w = P.W;
    const float coarse_x = (float)hr_j / P.scale;
    const float coarse_y = (float)hr_i / P.scale;
    const float additional_denoise_power = 1.f;
    float ixx = 0.f, ixy = 0.f, iyy = 0.f;
    {
        const float kmap_j = (coarse_x - 0.5f) / 2.f;
        const float kmap_i = (coarse_y - 0.5f) / 2.f;
        wr84_interp_inv_cov(cov, P.GW, P.GH, kmap_i, kmap_j, ixx, ixy, iyy, false);
    }
    const int center_j = WR84_LROUND(coarse_x);
    const int center_i = WR84_LROUND(coarse_y);
    float val[3] = {0.f, 0.f, 0.f}, acc[3] = {0.f, 0.f, 0.f};
    for (int di = -1; di <= 1; ++di) {
        for (int dj = -1; dj <= 1; ++dj) {
            const int j = center_j + dj;
            const int i = center_i + di;
            if (!(j >= 0 && j < lr_w && i >= 0 && i < lr_h)) continue;
            const int s = (i & 1) * 2 + (j & 1);
            const int channel = P.ch[s];
            const float c = wr84_val(raw, lr_w, i, j, P.gs[s], P.bs[s]);
            const float dist_x = (float)j - coarse_x;
            const float dist_y = (float)i - coarse_y;
            float y = sb84_max(0.f, ixx * dist_x * dist_x + 2.f * ixy * dist_x * dist_y + iyy * dist_y * dist_y);
            y /= additional_denoise_power;
            const float w = WR84_EXP(-0.5f * y);
            val[channel] += c * w;
            acc[channel] += w;
        }
    }
    for (int ch = 0; ch < 3; ++ch) {
        nd[ch] += val[ch];
        nd[3 + ch] += acc[ch];
    }
}

// ------------------------------------------------------------------ normalise
// 88759c3 pipeline_paths.cpp load_linear: cn = den > 0 ? num / den : 0 per channel, exported like the SABRE normalise
// pass (fp16 toward zero, RGBA16F); alpha = the SABRE normalise's own (accumulated mask x scale + bias).
inline void wr84_norm_pixel(sb84_alu_t alu, Wr84NormP P, SB84_DEV const sb84_u8 *accum, float tcx, float tcy,
                            SB84_THREAD const float *nd, SB84_THREAD sb84_u32 *out4) {
    for (int c = 0; c < 3; ++c) {
        const float d = nd[3 + c];
        const float cn = (d > 0.f) ? nd[c] / d : 0.f;
        out4[c] = sb84_f2h(cn, true);
    }
    const float al = sb84_sample_u8(alu, accum, P.QW, P.QH, tcx, tcy);
    const float alpha = sb84_mad(al, P.a_scale, P.a_bias);
    out4[3] = sb84_f2h(alpha, true);
}
