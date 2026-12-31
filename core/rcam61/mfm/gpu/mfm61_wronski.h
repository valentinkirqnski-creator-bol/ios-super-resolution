// mfm61_wronski.h - the Wronski merge inside the RCam 6.1 MFM engine (EngineOptions::wronski_merge, Settings "Wronski
// Merge"): the kernel merge of Wronski et al. 2019 as this app's earlier burst pipeline ran it (its port of
// handheld_super_resolution 1.4, merge.py accumulate / accumulate_ref and kernels.py; MIT, see
// core/rcam61/mfm/LICENSE-handheld-mfsr), with that pipeline's fixed settings:
//   * kernel covariance per raw quad of the frame: the 16-gradient structure tensor of the GAT-domain greens (generalised
//     Anscombe transform with the DNG noise profile), its eigen decomposition, the linear anisotropy ramp and the
//     detail / denoise blend: k_detail 0.17, k_denoise 1.0, k_stretch 3, k_shrink 1, D_th 0.76, D_tr 1.12 (no SNR
//     tuning);
//   * comparison frame: the covariance interpolated at the aligned position (bilinear, truncating fractions as merge.py
//     does) and inverted (1 / det, identity when |det| <= 1e-10), every precision entry capped at 32; weight
//     exp(-0.5 d^T P d) over the 3 x 3 raw pixels around round(position) (half away from zero), x the frame's robustness;
//     samples whose aligned position leaves the frame are skipped;
//   * base frame: the same at the undisplaced position (floor fractions, the same inversion), no robustness, no
//     reference boost or accumulated-robustness enlargement (unless wr_ref_kernel: the 6.1 base merge's enlargement);
//   * per channel sum(w v) / sum(w), 0 where no weight.
// Alignment and robustness are the 6.1 engine's:
//   * flow: the frame's 6.1 flow texture, looked up exactly like the 6.1 per-frame merge does (flow_scale_offset, with
//     the Tile Grid Offset when on, nearest texel at the 6.1 fragment coordinate), in raw pixels f x (W, H);
//   * per-frame robustness r: the 6.1 merge's frame weight at the output pixel (the dilated mask sampled at the
//     undisplaced position, 0 where the displaced position leaves the frame).
// The 6.1 base merge and denoise passes are not run, and nothing follows the merge: per channel num / den goes straight
// to that pipeline's DNG encoding (below), no resolve, sharpening, denoise or demosaic.
//
// Domain: the view as is (RGGB or BGGR), the frames' values normalised and white balanced relative to green:
// max(0, (v + 1e-4 - black) / (white - black) x wb[c] / wb[G]) (x the frame's 6.1 exposure gain X_base / X_k when not 1).
// Encoding (that pipeline's LinearRaw DNG rows, highlight headroom on: stored un-white-balanced): per channel
// u16(clamp(num / den x sg[c], 0, 1) x 65535 + 0.5), sg = wb[G] / wb[c] (G: 1); black 0, white 65535. Output pixel (x, y) of scale S reads raw position
// ((x + 0.5) / S - 0.5, (y + 0.5) / S - 0.5) (pixel centres; raw pixel j at j).
//
// Arithmetic: the exact path (CPU) is that pipeline's CPU code, operation for operation (IEEE float, no contraction,
// std::sqrt / std::exp / division); SB61_FAST (Metal, native CPU test build) uses the native functions.
//
// Buffers:
//   dn     ushort  W x H            the frame's view (sensor values)
//   dnl    float   4 x 65536        per view site (y & 1) * 2 + (x & 1) and sensor value: the domain value above
//   cov    float   gw x prows x 3   kernel covariance (xx, xy, yy) of quad rows [py0, py0 + prows)
//   flow   ushort  tw x th x 4      the frame's 6.1 flow texture (fp16); mask uchar GW x GH: its 6.1 dilated weight
//   out    ushort 3 per pixel of a band (viewport columns x band rows): the final encoding
// All frames are merged by one kernel, pixel by pixel: the per-channel sums never leave the registers. The frames' arrays
// lie in one buffer each (Sb61WrF: where a frame's part starts).
#pragma once
#include "mfm61_passes.h"

struct Sb61WrP {
    int W, H, gw, gh, ow, oh;   // view raw size, quad grid (W / 2 x H / 2), output size (S W x S H)
    int is_ref;                 // the base frame (no flow, no robustness)
    int py0, prows;             // covariance window: quad rows [py0, py0 + prows)
    int y0, rows;               // band: viewport rows [y0, y0 + rows)
    int GW, GH, tw, th;         // the 6.1 guide grid and flow texture
    int ry, rx, by, bx;         // view CFA: R at (ry, rx), B at (by, bx)
    int blue_top, diag;         // 16-gradient tensor: B on the top row (BGGR / GBRG), green at (0, 0) (GRBG / GBRG)
    int cfa[4];                 // channel (0 R, 1 G, 2 B) of view site (y & 1) * 2 + (x & 1); host side (shaders: sb61_wr_channel)
    float fso[4];               // the frame's 6.1 flow_scale_offset
    float rg[4];                // Rigid Flow (sb61_flow_at)
    float alpha, beta;          // GAT noise model: the mean of the DNG NoiseProfile's (S, O) over R, G, B
    float k_detail, k_denoise, D_th, D_tr, k_stretch, k_shrink;
    float scale;                // S
    float sg[3];                // encoding: per channel x this (wb[G] / wb[c]: the stored rows un-white-balanced)
    float rk_min, rk_mul;       // reference kernel (EngineOptions::wr_ref_kernel): see sb61_wr_fusion_pixel; rk_mul 0 = off
    int pad0;
};
// one frame of the band's merge: its values of the fields above, and where its arrays start (elements)
struct Sb61WrF {
    float fso[4], rg[4];
    int py0, prows;
    int dn_o, dnl_o, flow_o, mask_o, cov_o;
    int pad0;
};

// ------------------------------------------------------------------ maths
#if defined(__METAL_VERSION__)
inline float sb61_wr_sqrt(float x) { return metal::sqrt(x); }
inline float sb61_wr_exp(float x) { return metal::exp(x); }
inline float sb61_wr_trunc(float x) { return metal::trunc(x); }
inline float sb61_wr_copysign(float a, float b) { return metal::copysign(a, b); }
#else
inline float sb61_wr_sqrt(float x) { return std::sqrt(x); }
inline float sb61_wr_exp(float x) { return std::exp(x); }
inline float sb61_wr_trunc(float x) { return std::trunc(x); }
inline float sb61_wr_copysign(float a, float b) { return std::copysign(a, b); }
#endif
inline bool sb61_wr_finite(float x) { return ((sb61_fbits(x) >> 23) & 255u) != 255u; }
// std::lround for |x| < 2^23 (round half away from zero)
inline int sb61_wr_lround(float x) {
    const float t = sb61_wr_trunc(x);
    const float d = x - t;
    int i = (int)t;
    if (d >= 0.5f) ++i;
    else if (d <= -0.5f) --i;
    return i;
}

// the frame's domain value at view raw pixel (x, y)
inline float sb61_wr_raw(SB61_DEV const sb61_u16 *dn, SB61_DEV const float *dnl, int W, int x, int y) {
    return dnl[(((y & 1) << 1) | (x & 1)) * 65536 + (int)dn[y * W + x]];   // (a frame has far fewer than 2^31 samples)
}
// channel (0 R, 1 G, 2 B) of view site (y & 1) * 2 + (x & 1). By comparison, not from P.cfa: an array indexed by a variable
// keeps the whole parameter struct in the GPU's stack memory (measured on a Radeon: the merge 30 times slower)
inline int sb61_wr_channel(Sb61WrP P, int site) {
    return site == ((P.ry << 1) | P.rx) ? 0 : (site == ((P.by << 1) | P.bx) ? 2 : 1);
}
// generalised Anscombe transform (kernels.cpp apply_gat)
inline float sb61_wr_gat(float v, float alpha, float beta) {
    const float c = 0.375f * alpha * alpha + beta;
    const float t = alpha * v + c;
    return (2.0f / alpha) * sb61_wr_sqrt(t > 0.0f ? t : 0.0f);
}

// ------------------------------------------------------------------ kernel covariance (quad (ox, py0 + ly))
// 16-gradient structure tensor (tensor16_shared.h t16_structure), linalg.h eigen_elmts_2x2, kernels.cpp compute_k
// (linear selection) and the covariance construction
inline void sb61_wr_cov_pixel(Sb61WrP P, SB61_DEV const sb61_u16 *dn, SB61_DEV const float *dnl, int ox, int ly,
                              SB61_DEV float *out) {
    const int y = ly + P.py0, x = ox;
    const int gh = P.gh, gw = P.gw;
    float g0[9], g1[9];
    for (int dy = -1; dy <= 1; ++dy) {
        int qy = y + dy;
        qy = qy < 0 ? 0 : (qy > gh - 1 ? gh - 1 : qy);
        for (int dx = -1; dx <= 1; ++dx) {
            int qx = x + dx;
            qx = qx < 0 ? 0 : (qx > gw - 1 ? gw - 1 : qx);
            const float vGr = sb61_wr_raw(dn, dnl, P.W, 2 * qx + (1 - P.rx), 2 * qy + P.ry);   // green on R's row
            const float vGb = sb61_wr_raw(dn, dnl, P.W, 2 * qx + (1 - P.bx), 2 * qy + P.by);   // green on B's row
            const float Gr = sb61_wr_gat(vGr, P.alpha, P.beta);
            const float Gb = sb61_wr_gat(vGb, P.alpha, P.beta);
            const int idx = (dy + 1) * 3 + (dx + 1);
            g0[idx] = P.blue_top != 0 ? Gb : Gr;
            g1[idx] = P.blue_top != 0 ? Gr : Gb;
        }
    }
    float sxx = 0.0f, syy = 0.0f, sxy = 0.0f;
    for (int sy = 0; sy < 2; ++sy) {
        for (int sx = 0; sx < 2; ++sx) {
            const float G00 = g0[sy * 3 + sx], G01 = g0[sy * 3 + sx + 1];
            const float G10 = g1[sy * 3 + sx], G11 = g1[sy * 3 + sx + 1];
            const float G20 = g0[(sy + 1) * 3 + sx], G21 = g0[(sy + 1) * 3 + sx + 1];
            const float G30 = g1[(sy + 1) * 3 + sx], G31 = g1[(sy + 1) * 3 + sx + 1];
            float b_dx, b_dy, r_dx, r_dy;
            if (P.diag != 0) {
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
    sxx /= 16.0f; syy /= 16.0f; sxy /= 16.0f;
    // 45-degree rotation, the standard estimator's units and axes
    const float c0 = 0.5f * (sxx + syy), c1 = 0.5f * (syy - sxx);
    const float nx = c0 + sxy, ny = c0 - sxy, nz = c1;
    const float m00 = 2.0f * nx, m01 = -2.0f * nz, m11 = 2.0f * ny;
    const float m10 = m01;
    // eigen values: roots of l^2 + b l + c, l[0] the larger magnitude
    float l0, l1;
    {
        const float b = -(m00 + m11);
        const float c = m00 * m11 - m01 * m10;
        const float a = 1.0f;
        const float delta = b * b - 4.0f * a * c;
        const float r1 = (-b + sb61_wr_sqrt(delta)) / (2.0f * a);
        const float r2 = (-b - sb61_wr_sqrt(delta)) / (2.0f * a);
        if (sb61_fabs(r1) >= sb61_fabs(r2)) { l0 = r1; l1 = r2; }
        else { l0 = r2; l1 = r1; }
    }
    // eigen vectors
    float e1x, e1y, e2x, e2y;
    if (m01 == 0.0f && m00 == m11) {
        e1x = 1.0f; e1y = 0.0f;
        e2x = 0.0f; e2y = 1.0f;
    } else {
        e1x = m00 + m01 - l1;
        e1y = m10 + m11 - l1;
        if (e1x == 0.0f) {
            e1y = 1.0f;
            e2x = 1.0f;
            e2y = 0.0f;
        } else if (e1y == 0.0f) {
            e1x = 1.0f;
            e2x = 0.0f;
            e2y = 1.0f;
        } else {
            const float norm_ = sb61_wr_sqrt(e1x * e1x + e1y * e1y);
            e1x /= norm_;
            e1y /= norm_;
            const float sign = sb61_wr_copysign(1.0f, e1x);
            e2y = sb61_fabs(e1x);
            e2x = -e1y * sign;
        }
    }
    // compute_k (linear selection law)
    float k1, k2;
    {
        const float A = 1.0f + sb61_wr_sqrt((l0 - l1) / (l0 + l1));
        const float D = sb61_min(1.0f, sb61_max(0.0f, 1.0f - sb61_wr_sqrt(l0) / P.D_tr + P.D_th));
        float kk1, kk2;
        if (l0 + l1 > 0.0f && sb61_wr_finite(A)) {
            kk1 = (2.0f - A) + (A - 1.0f) / P.k_shrink;
            kk2 = (2.0f - A) + (A - 1.0f) * P.k_stretch;
        } else {
            kk1 = 1.0f;
            kk2 = 1.0f;
        }
        k1 = P.k_detail * ((1.0f - D) * kk1 + D * P.k_denoise);
        k2 = P.k_detail * ((1.0f - D) * kk2 + D * P.k_denoise);
    }
    const float k1s = k1 * k1, k2s = k2 * k2;
    const int o = (ly * gw + ox) * 3;
    out[o] = k1s * e1x * e1x + k2s * e2x * e2x;
    out[o + 1] = k1s * e1x * e1y + k2s * e2x * e2y;
    out[o + 2] = k1s * e1y * e1y + k2s * e2y * e2y;
}

// ------------------------------------------------------------------ covariance -> precision at a quad position
// merge.cpp interp_inv_cov (the plain kernel) + soften_inv_cov. raw_det: the comparison-frame rule (int() indices, 1 / det,
// identity when |det| <= 1e-10); otherwise the base-frame rule (floor indices, linalg.h invert_2x2: the same inverse)
inline void sb61_wr_precision(Sb61WrP P, SB61_DEV const float *cov, float kmap_i, float kmap_j, bool raw_det,
                              SB61_THREAD float *ixx, SB61_THREAD float *ixy, SB61_THREAD float *iyy) {
    const float frac_x = kmap_j - sb61_wr_trunc(kmap_j);
    const float frac_y = kmap_i - sb61_wr_trunc(kmap_i);
    int fx, fy;
    if (raw_det) {
        fx = (int)kmap_j; fx = fx < 0 ? 0 : fx;
        fy = (int)kmap_i; fy = fy < 0 ? 0 : fy;
    } else {
        fx = (int)sb61_floor(kmap_j); fx = fx < 0 ? 0 : fx;
        fy = (int)sb61_floor(kmap_i); fy = fy < 0 ? 0 : fy;
    }
    const int cx = P.gw - 1 < fx + 1 ? P.gw - 1 : fx + 1;   // std::min(fx + 1, w - 1)
    const int cy = P.gh - 1 < fy + 1 ? P.gh - 1 : fy + 1;
    // window rows (the engine sizes the window to cover every row a band reads)
    const int wy0 = sb61_clampi(fy - P.py0, 0, P.prows - 1), wy1 = sb61_clampi(cy - P.py0, 0, P.prows - 1);
    SB61_DEV const float *tl = cov + (wy0 * P.gw + fx) * 3;
    SB61_DEV const float *tr = cov + (wy0 * P.gw + cx) * 3;
    SB61_DEV const float *bl = cov + (wy1 * P.gw + fx) * 3;
    SB61_DEV const float *br = cov + (wy1 * P.gw + cx) * 3;
    float v[3];
    for (int q = 0; q < 3; ++q) {
        const float top = tl[q] + frac_x * (tr[q] - tl[q]);
        const float bot = bl[q] + frac_x * (br[q] - bl[q]);
        v[q] = top + frac_y * (bot - top);
    }
    const float xx = v[0], xy = v[1], yy = v[2];
    float a, b, c;
    if (raw_det) {
        const float det = xx * yy - xy * xy;
        if (sb61_fabs(det) > 1e-10f) {
            const float inv_det = 1.0f / det;
            a = inv_det * yy;
            b = -inv_det * xy;
            c = inv_det * xx;
        } else {
            a = 1.0f; b = 0.0f; c = 1.0f;
        }
    } else {
        const float det = xx * yy - xy * xy;
        if (sb61_fabs(det) > 1e-10f) {
            const float det_i = 1.0f / det;
            a = yy * det_i;
            b = -xy * det_i;
            c = xx * det_i;
        } else {
            a = 1.0f; b = 0.0f; c = 1.0f;
        }
    }
    // soften: every entry's magnitude capped at 32 (one common scale); non-finite -> (2, 0, 2)
    const float m = sb61_max(sb61_fabs(a), sb61_max(sb61_fabs(c), sb61_fabs(b)));
    if (!(m > 32.0f) || !sb61_wr_finite(m)) {
        if (!sb61_wr_finite(a) || !sb61_wr_finite(b) || !sb61_wr_finite(c)) {
            a = 2.0f; b = 0.0f; c = 2.0f;
        }
    } else {
        const float s = 32.0f / m;
        a *= s;
        b *= s;
        c *= s;
    }
    *ixx = a; *ixy = b; *iyy = c;
}

// ------------------------------------------------------------------ the 3 x 3 samples around (cj, ci), all inside the frame
// The border loop below for a window inside the frame, without its per-sample branches and channel-indexed arrays (slow on
// a GPU). In a Bayer layout the nine samples fall into four classes, each of one channel:
//     D V D        C: the centre, D: the diagonals, H / V: left and right / above and below
//     H C H        green centre: G = C + D, the other two channels are H and V
//     D V D        red / blue centre: G = H + V, its own channel C, the opposite one D
// Every channel adds its samples in the loop's order (row by row).
inline float sb61_wr_weight(float ixx, float ixy, float iyy, float dist_x, float dist_y) {
    float z = ixx * dist_x * dist_x + 2.0f * ixy * dist_x * dist_y + iyy * dist_y * dist_y;
    z = sb61_max(0.0f, z);
    return sb61_wr_exp(-0.5f * z);
}
inline void sb61_wr_window(Sb61WrP P, SB61_DEV const sb61_u16 *dn, SB61_DEV const float *dnl, float px, float py, int cj, int ci,
                           float ixx, float ixy, float iyy, float r, SB61_THREAD float *nd) {
    const float x0 = (float)(cj - 1) - px, x1 = (float)cj - px, x2 = (float)(cj + 1) - px;
    const float y0 = (float)(ci - 1) - py, y1 = (float)ci - py, y2 = (float)(ci + 1) - py;
    const int sx = cj & 1, sy = (ci & 1) << 1;                 // the centre's view site: sy | sx
    const int tc = (sy | sx) * 65536, th = (sy | (sx ^ 1)) * 65536, tv = ((sy ^ 2) | sx) * 65536, td = ((sy ^ 2) | (sx ^ 1)) * 65536;
    const int o0 = (ci - 1) * P.W + cj, o1 = o0 + P.W, o2 = o1 + P.W;
    float w0 = sb61_wr_weight(ixx, ixy, iyy, x0, y0), w1 = sb61_wr_weight(ixx, ixy, iyy, x1, y0), w2 = sb61_wr_weight(ixx, ixy, iyy, x2, y0);
    float w3 = sb61_wr_weight(ixx, ixy, iyy, x0, y1), w4 = sb61_wr_weight(ixx, ixy, iyy, x1, y1), w5 = sb61_wr_weight(ixx, ixy, iyy, x2, y1);
    float w6 = sb61_wr_weight(ixx, ixy, iyy, x0, y2), w7 = sb61_wr_weight(ixx, ixy, iyy, x1, y2), w8 = sb61_wr_weight(ixx, ixy, iyy, x2, y2);
    if (P.is_ref == 0) {
        w0 = w0 * r; w1 = w1 * r; w2 = w2 * r;
        w3 = w3 * r; w4 = w4 * r; w5 = w5 * r;
        w6 = w6 * r; w7 = w7 * r; w8 = w8 * r;
    }
    const float c0 = dnl[td + (int)dn[o0 - 1]], c1 = dnl[tv + (int)dn[o0]], c2 = dnl[td + (int)dn[o0 + 1]];
    const float c3 = dnl[th + (int)dn[o1 - 1]], c4 = dnl[tc + (int)dn[o1]], c5 = dnl[th + (int)dn[o1 + 1]];
    const float c6 = dnl[td + (int)dn[o2 - 1]], c7 = dnl[tv + (int)dn[o2]], c8 = dnl[td + (int)dn[o2 + 1]];
    const int chc = sb61_wr_channel(P, sy | sx), chh = sb61_wr_channel(P, sy | (sx ^ 1));
    const bool g = chc == 1;
    // green: C + D (0 2 4 6 8) or H + V (1 3 5 7); a: V (1 7) or C (4); b: H (3 5) or D (0 2 6 8)
    float gv, gw, av, aw, bv, bw;
    if (g) {
        gv = c0 * w0; gv = gv + c2 * w2; gv = gv + c4 * w4; gv = gv + c6 * w6; gv = gv + c8 * w8;
        gw = w0 + w2; gw = gw + w4; gw = gw + w6; gw = gw + w8;
        av = c1 * w1; av = av + c7 * w7;
        aw = w1 + w7;
        bv = c3 * w3; bv = bv + c5 * w5;
        bw = w3 + w5;
    } else {
        gv = c1 * w1; gv = gv + c3 * w3; gv = gv + c5 * w5; gv = gv + c7 * w7;
        gw = w1 + w3; gw = gw + w5; gw = gw + w7;
        av = c4 * w4;
        aw = w4;
        bv = c0 * w0; bv = bv + c2 * w2; bv = bv + c6 * w6; bv = bv + c8 * w8;
        bw = w0 + w2; bw = bw + w6; bw = bw + w8;
    }
    // a is red: green centre with red not beside it in the row, or a red centre
    const bool ar = g ? chh != 0 : chc == 0;
    nd[0] = ar ? av : bv; nd[1] = gv; nd[2] = ar ? bv : av;
    nd[3] = ar ? aw : bw; nd[4] = gw; nd[5] = ar ? bw : aw;
}

// ------------------------------------------------------------------ fusion: one frame at viewport pixel (x, y0 + y)
// nd: the frame's contributions n0 n1 n2 (sum of w x r x value per channel) and d0 d1 d2 (sum of w x r). tcx / tcy: the
// 6.1 fragment coordinates of the pixel (the engine's tox / toy), for the 6.1 lookups. Returns false when the frame adds
// nothing here (outside the frame; FAST also: rejected).
// mx, my: the pixel's place in the masks (sb61_wr_mask_at), the same for every frame
// accw: the 6.1 accumulated frame weights (sum of the comparison frames' weights / 25), read for the base frame with
// rk_mul > 0 only: below rk_min frames its precision is multiplied by rk_mul, as in sb61_merge_contrib
inline Sb61Fix sb61_wr_mask_at(float tc, int n) { return sb61_fixcoord(sb61_zoom_tc(tc), n); }
inline bool sb61_wr_fusion_pixel(sb61_alu_t alu, Sb61WrP P, SB61_DEV const sb61_u16 *dn, SB61_DEV const float *dnl,
                                 SB61_DEV const sb61_u16 *flow, SB61_DEV const sb61_u8 *mask, SB61_DEV const float *cov,
                                 SB61_DEV const sb61_u8 *accw, float tcx, float tcy, Sb61Fix mx, Sb61Fix my, int x, int vy, SB61_THREAD float *nd) {
    float r = 1.0f, flowx = 0.0f, flowy = 0.0f;
    if (P.is_ref == 0) {   // the 6.1 per-frame merge's weight and flow lookup
        const float zx = sb61_zoom_tc(tcx), zy = sb61_zoom_tc(tcy);
        r = sb61_sample_u8_at(alu, mask, P.GW, P.GH, mx, my, false);
#ifdef SB61_FAST
        if (r == 0.0f) return false;   // rejected: nothing else to read
#endif
        float f0, f1, lfv;
        sb61_flow_at(flow, zx, zy, P.fso, P.tw, P.th, P.GW, P.GH, P.rg, f0, f1, lfv);
        const float su = zx + f0, sv = zy + f1;
        const bool outside = sb61_fabs(su - 0.5f) > 0.5f || sb61_fabs(sv - 0.5f) > 0.5f;
        r *= outside ? 0.0f : 1.0f;
#ifdef SB61_FAST
        if (r == 0.0f) return false;
#endif
        flowx = f0 * (float)P.W;   // texture units -> raw pixels
        flowy = f1 * (float)P.H;
    }
    // output pixel -> raw position (pixel centres)
    const float lr_x = ((float)x + 0.5f) / P.scale - 0.5f;
    const float lr_y = ((float)vy + 0.5f) / P.scale - 0.5f;
    float px = lr_x, py = lr_y;
    float ixx, ixy, iyy;
    if (P.is_ref == 0) {
        px = lr_x + flowx;
        py = lr_y + flowy;
        if (!(px >= -0.5f && px < (float)P.W - 0.5f && py >= -0.5f && py < (float)P.H - 0.5f)) return false;
        sb61_wr_precision(P, cov, (py - 0.5f) / 2.0f, (px - 0.5f) / 2.0f, true, &ixx, &ixy, &iyy);
    } else {
        sb61_wr_precision(P, cov, (py - 0.5f) / 2.0f, (px - 0.5f) / 2.0f, false, &ixx, &ixy, &iyy);
        if (P.rk_mul > 0.0f && sb61_sample_u8_at(alu, accw, P.GW, P.GH, mx, my, false) * 25.0f < P.rk_min) {
            ixx *= P.rk_mul;
            ixy *= P.rk_mul;
            iyy *= P.rk_mul;
        }
    }
    const int cj = sb61_wr_lround(px), ci = sb61_wr_lround(py);
    if (cj >= 1 && cj < P.W - 1 && ci >= 1 && ci < P.H - 1) {
        sb61_wr_window(P, dn, dnl, px, py, cj, ci, ixx, ixy, iyy, r, nd);
        return true;
    }
    // at the frame's border: sample by sample
    float v0 = 0.0f, v1 = 0.0f, v2 = 0.0f, a0 = 0.0f, a1 = 0.0f, a2 = 0.0f;   // (no array: indexed by the channel it would live in stack memory)
    for (int di = -1; di <= 1; ++di) {
        for (int dj = -1; dj <= 1; ++dj) {
            const int j = cj + dj, i = ci + di;
            if (!(j >= 0 && j < P.W && i >= 0 && i < P.H)) continue;
            const int ch = sb61_wr_channel(P, ((i & 1) << 1) | (j & 1));
            const float c = sb61_wr_raw(dn, dnl, P.W, j, i);
            const float dist_x = (float)j - px;
            const float dist_y = (float)i - py;
            float z = ixx * dist_x * dist_x + 2.0f * ixy * dist_x * dist_y + iyy * dist_y * dist_y;
            z = sb61_max(0.0f, z);
            const float w = sb61_wr_exp(-0.5f * z);
            const float wr = P.is_ref == 0 ? w * r : w, wv = P.is_ref == 0 ? w * r * c : c * w;
            if (ch == 0) { v0 += wv; a0 += wr; }
            else if (ch == 1) { v1 += wv; a1 += wr; }
            else { v2 += wv; a2 += wr; }
        }
    }
    nd[0] = v0; nd[1] = v1; nd[2] = v2;
    nd[3] = a0; nd[4] = a1; nd[5] = a2;
    return true;
}

// ------------------------------------------------------------------ num / den -> the DNG rows
// pipeline_paths.cpp encode_band_rows_ptr (linear, not baked): cn = den > 0 ? num / den : 0; clampf(cn x sg, 0, 1);
// u16(v x 65535 + 0.5). A NaN (never from finite sums) is stored as 0.
inline void sb61_wr_resolve_pixel(Sb61WrP P, SB61_THREAD const float *num, SB61_THREAD const float *den,
                                  SB61_THREAD sb61_u32 *outv) {
    for (int c = 0; c < 3; ++c) {
        const float d = den[c];
        const float cn = d > 0.0f ? num[c] / d : 0.0f;
        float v = cn * P.sg[c];
        v = v < 0.0f ? 0.0f : (v > 1.0f ? 1.0f : v);
        if (v != v) v = 0.0f;
        outv[c] = (sb61_u32)(v * 65535.0f + 0.5f);
    }
}

// the band parameters with frame f's own fields in place
inline Sb61WrP sb61_wr_frame(Sb61WrP P, Sb61WrF f) {
    for (int i = 0; i < 4; ++i) {
        P.fso[i] = f.fso[i];
        P.rg[i] = f.rg[i];
    }
    P.py0 = f.py0;
    P.prows = f.prows;
    return P;
}
