// Metal compute kernels of the RCam 6.1 MFM (core/rcam61/mfm). The per-pixel code is mfm61_passes.h, the same source
// the CPU device runs (exact path) and the PC compiles as C++ through an msl shim (fast path mirror). Buffers only.
//
// This file is NOT compiled by Xcode into the default library: mfm61_metal.mm compiles mfm61_metal_src.h (this file with
// its headers inlined, core/rcam61 generator) at run time with "#define SB61_FAST 1" prepended (native math, float
// filtering, hardware fp16 conversions, no ALU tables). The four passes that make the robustness mask (guide, rejection,
// dilate, accumulated weights) are compiled a second time with "#define SB61_MASKS_ONLY 1" instead and fast math off: the
// reference's exact rounding rules, with the ALU tables. In them no product shares a statement with a sum it goes into,
// so the compiler has nothing to fuse.
//
// Binding convention: buffer(0) = parameters (setBytes), buffer(1) = ALU blob (unused by the fast kernels: any buffer),
// then the data buffers in argument order. Grids are 2-D (x = column, y = row), dispatched with dispatchThreads.
#if !defined(SB61_SHIM)
#include <metal_stdlib>
using namespace metal;
#endif

#if defined(SB61_FP_CONTRACT_OFF)
#pragma METAL fp contract(off)
#endif
#include "mfm61_passes.h"

// guide (mode 0 / 1) and / or kernel covariance (mode 1 / 2) of one frame: GW x GH
kernel void sb61_k_guide(constant Sb61GuideP &p [[buffer(0)]], device const uchar *alu [[buffer(1)]],
                         device const uchar *pk [[buffer(2)]], device const float *lut [[buffer(3)]],
                         device const float *tcx [[buffer(4)]], device const float *tcy [[buffer(5)]],
                         device ushort *guide [[buffer(6)]], device ushort *cov [[buffer(7)]],
                         uint2 gid [[thread_position_in_grid]]) {
    if ((int)gid.x >= p.GW || (int)gid.y >= p.GH) return;
    float o0[4], o1[3];
    sb61_guide_pixel(alu, p, pk, lut, (int)gid.x, (int)gid.y, tcx[gid.x], tcy[gid.y], o0, o1);
    const sb61_i64 i = (sb61_i64)gid.y * p.GW + gid.x;
    if (p.mode != 2)
        for (int c = 0; c < 4; ++c) guide[i * 4 + c] = (ushort)sb61_h(o0[c]);
    if (p.mode != 0)
        for (int c = 0; c < 3; ++c) cov[i * 3 + c] = (ushort)sb61_h(o1[c]);
}

// rejection of one comparison frame: GW x GH (R8 = 1 - weight)
kernel void sb61_k_reject(constant Sb61RejectP &p [[buffer(0)]], device const uchar *alu [[buffer(1)]],
                          device const ushort *bg [[buffer(2)]], device const ushort *ag [[buffer(3)]],
                          device const ushort *flow [[buffer(4)]], device const uchar *unb [[buffer(5)]],
                          device const float *lut [[buffer(6)]], device const float *tcx [[buffer(7)]],
                          device const float *tcy [[buffer(8)]], device uchar *rej [[buffer(9)]],
                          uint2 gid [[thread_position_in_grid]]) {
    if ((int)gid.x >= p.GW || (int)gid.y >= p.GH) return;
    rej[(sb61_i64)gid.y * p.GW + gid.x] = (uchar)sb61_reject_pixel(alu, p, bg, ag, flow, unb, lut, tcx[gid.x], tcy[gid.y],
                                                                                          tcx + p.GW + 4 * (int)gid.x, tcy + p.GH + 4 * (int)gid.y);
}

// dilate: GW x GH
kernel void sb61_k_dilate(constant Sb61DilateP &p [[buffer(0)]], device const uchar *alu [[buffer(1)]],
                          device const uchar *rej [[buffer(2)]], device const float *tcx [[buffer(3)]],
                          device const float *tcy [[buffer(4)]], device uchar *dil [[buffer(5)]],
                          uint2 gid [[thread_position_in_grid]]) {
    if ((int)gid.x >= p.GW || (int)gid.y >= p.GH) return;
    dil[(sb61_i64)gid.y * p.GW + gid.x] = (uchar)sb61_to_unorm8(sb61_dilate_pixel(alu, p, rej, tcx[gid.x], tcy[gid.y]));
}

// accumulated weights += dilated / weight scale: GW x GH
kernel void sb61_k_accum(constant Sb61AccumP &p [[buffer(0)]], device const uchar *alu [[buffer(1)]],
                         device const uchar *dil [[buffer(2)]], device const float *tcx [[buffer(3)]],
                         device const float *tcy [[buffer(4)]], device uchar *accw [[buffer(5)]],
                         uint2 gid [[thread_position_in_grid]]) {
    if ((int)gid.x >= p.GW || (int)gid.y >= p.GH) return;
    const sb61_i64 i = (sb61_i64)gid.y * p.GW + gid.x;
    accw[i] = (uchar)sb61_accum_pixel(alu, p, dil, tcx[gid.x], tcy[gid.y], (uint)accw[i]);
}

#if !defined(SB61_MASKS_ONLY)   // the exact mask library (mfm61_metal.mm) ends here
// one comparison frame into the six fp16 accumulators of a band: viewport columns x rows [y0, y0 + rows)
kernel void sb61_k_merge(constant Sb61MergeP &p [[buffer(0)]], device const uchar *alu [[buffer(1)]],
                         device const uchar *pk [[buffer(2)]], device const ushort *cov [[buffer(3)]],
                         device const uchar *dil [[buffer(4)]], device const ushort *flow [[buffer(5)]],
                         device const float *tox [[buffer(6)]], device const float *toy [[buffer(7)]],
                         device ushort *acc [[buffer(8)]], uint2 gid [[thread_position_in_grid]]) {
    if ((int)gid.x >= p.VW || (int)gid.y >= p.rows) return;
    const int vy = p.y0 + (int)gid.y;
    float col[3], wts[3];
    sb61_merge_contrib(alu, p, pk, cov, dil, flow, dil, tox[gid.x], toy[vy], col, wts);
#ifdef SB61_FAST
    if (wts[0] == 0.0f && wts[1] == 0.0f && wts[2] == 0.0f) return;   // nothing to add (rejected or outside the frame)
#endif
    const sb61_i64 i = ((sb61_i64)(p.VY + vy - p.r0) * p.TWs + p.VX + (int)gid.x) * 6;
    for (int c = 0; c < 3; ++c) {
        acc[i + c] = (ushort)sb61_blend_add16((uint)acc[i + c], col[c]);
        acc[i + 3 + c] = (ushort)sb61_blend_add16((uint)acc[i + 3 + c], wts[c]);
    }
}

// the base frame into a band: (base colour + accumulated colour) / (base weight + accumulated weight) -> planes
kernel void sb61_k_basemerge(constant Sb61MergeP &p [[buffer(0)]], device const uchar *alu [[buffer(1)]],
                             device const uchar *pk [[buffer(2)]], device const ushort *cov0 [[buffer(3)]],
                             device const uchar *accw [[buffer(4)]], device const float *tox [[buffer(5)]],
                             device const float *toy [[buffer(6)]], device const ushort *acc [[buffer(7)]],
                             device ushort *pl [[buffer(8)]], uint2 gid [[thread_position_in_grid]]) {
    if ((int)gid.x >= p.VW || (int)gid.y >= p.rows) return;
    const int vy = p.y0 + (int)gid.y;
    const float tcx = tox[gid.x], tcy = toy[vy];
    float col[3], wts[3];
    sb61_merge_contrib(alu, p, pk, cov0, accw, (device const ushort *)acc, accw, tcx, tcy, col, wts);
    const sb61_i64 o = (sb61_i64)(p.VY + vy - p.r0) * p.TWs + p.VX + (int)gid.x;
    const float wcx = sb61_mad(tcx, p.its[0], p.ito[0]), wcy = sb61_mad(tcy, p.its[1], p.ito[1]);
    for (int c = 0; c < 3; ++c) {
        const float s = sb61_band_nearest(acc, p.TWs, p.THs, p.r0, p.rows_buf, 6, 3 + c, wcx, wcy);
        const float tw = s + wts[c];
        const float sr = sb61_q16(sb61_g_rcp(alu, tw)), sa = sb61_q16(col[c]);
        pl[o * 3 + c] = (ushort)sb61_blend_alpha_color16(sr, sa, (uint)acc[o * 6 + c]);
    }
}

// bilateral denoise pass (planes -> planes) or the final pass (planes -> merged u16 rows of the viewport image)
kernel void sb61_k_denoise(constant Sb61DenoiseP &p [[buffer(0)]], device const uchar *alu [[buffer(1)]],
                           device const ushort *in [[buffer(2)]], device const uchar *accw [[buffer(3)]],
                           device const float *tox [[buffer(4)]], device const float *toy [[buffer(5)]],
                           device ushort *out [[buffer(6)]], uint2 gid [[thread_position_in_grid]]) {
    if ((int)gid.x >= p.VW || (int)gid.y >= p.rows) return;
    const int vy = p.y0 + (int)gid.y;
    float o[3];
    uint v[3];
    sb61_denoise_pixel(alu, p, in, accw, tox[gid.x], toy[vy], o, v);
    if (p.final_out) {
        const sb61_i64 i = ((sb61_i64)gid.y * p.VW + gid.x) * 3;
        for (int c = 0; c < 3; ++c) out[i + c] = (ushort)v[c];
    } else {
        const sb61_i64 i = ((sb61_i64)(p.VY + vy - p.ro0) * p.TWs + p.VX + (int)gid.x) * 3;
        for (int c = 0; c < 3; ++c) out[i + c] = (ushort)sb61_h(o[c]);
    }
}

#if !defined(SB61_NO_WRONSKI)
// ------------------------------------------------------------------ Wronski merge (EngineOptions::wronski_merge)
// mfm61_wronski.h: per band the kernel covariance of every frame's quad-row window, then all frames merged and encoded in
// one pass. The Metal device compiles these only when the merge is on
// (SB61_NO_WRONSKI defined otherwise: the source is then the 6.1 kernels alone).
#include "mfm61_wronski.h"

// kernel covariance of one frame: quad rows [py0, py0 + prows) x gw
kernel void sb61_k_wr_cov(constant Sb61WrP &p [[buffer(0)]], device const uchar *alu [[buffer(1)]],
                          device const ushort *dn [[buffer(2)]], device const float *dnl [[buffer(3)]],
                          device float *cov [[buffer(4)]], uint2 gid [[thread_position_in_grid]]) {
    if ((int)gid.x >= p.gw || (int)gid.y >= p.prows) return;
    sb61_wr_cov_pixel(p, dn, dnl, (int)gid.x, (int)gid.y, cov);
}

// all frames of a band -> merged u16 rows: fr[0 .. n - 2] the comparison frames in order, fr[n - 1] the base frame
kernel void sb61_k_wr_merge(constant Sb61WrP &p [[buffer(0)]], device const uchar *alu [[buffer(1)]],
                            device const ushort *dn [[buffer(2)]], device const float *dnl [[buffer(3)]],
                            device const ushort *flow [[buffer(4)]], device const uchar *mask [[buffer(5)]],
                            device const float *cov [[buffer(6)]], device const float *tox [[buffer(7)]],
                            device const float *toy [[buffer(8)]], device ushort *out [[buffer(9)]],
                            constant Sb61WrF *fr [[buffer(10)]], constant int &n [[buffer(11)]],
                            device const uchar *accw [[buffer(12)]], uint2 gid [[thread_position_in_grid]]) {
    if ((int)gid.x >= p.ow || (int)gid.y >= p.rows) return;
    const int x = (int)gid.x, vy = p.y0 + (int)gid.y;
    const float tcx = tox[gid.x], tcy = toy[vy];
    const Sb61Fix mx = sb61_wr_mask_at(tcx, p.GW), my = sb61_wr_mask_at(tcy, p.GH);
    float num[3] = {0.0f, 0.0f, 0.0f}, den[3] = {0.0f, 0.0f, 0.0f}, nd[6];
    for (int k = 0; k + 1 < n; ++k) {
        const Sb61WrF f = fr[k];
        Sb61WrP q = sb61_wr_frame(p, f);
        q.is_ref = 0;
        if (!sb61_wr_fusion_pixel(alu, q, dn + f.dn_o, dnl + f.dnl_o, flow + f.flow_o, mask + f.mask_o, cov + f.cov_o, accw, tcx, tcy,
                                  mx, my, x, vy, nd))
            continue;
        for (int c = 0; c < 3; ++c) {
            num[c] = num[c] + nd[c];
            den[c] = den[c] + nd[3 + c];
        }
    }
    {
        const Sb61WrF f = fr[n - 1];
        Sb61WrP q = sb61_wr_frame(p, f);
        q.is_ref = 1;
        if (sb61_wr_fusion_pixel(alu, q, dn + f.dn_o, dnl + f.dnl_o, flow, mask, cov + f.cov_o, accw, tcx, tcy, mx, my, x, vy, nd))
            for (int c = 0; c < 3; ++c) {
                num[c] = num[c] + nd[c];
                den[c] = den[c] + nd[3 + c];
            }
    }
    uint v[3];
    sb61_wr_resolve_pixel(p, num, den, v);
    const int i = ((int)gid.y * p.ow + x) * 3;
    for (int c = 0; c < 3; ++c) out[i + c] = (ushort)v[c];
}
// mfm61_srmerge.h: the SR merge's passes over a window of output rows
#include "mfm61_srmerge.h"

kernel void sb61_k_sr_green(constant Sb61SrP &p [[buffer(0)]], device const ushort *dn [[buffer(1)]],
                            device const float *dnl [[buffer(2)]], device float *g [[buffer(3)]],
                            uint2 gid [[thread_position_in_grid]]) {
    if ((int)gid.x >= p.w.W || (int)gid.y >= p.nr) return;
    g[(int)gid.y * p.w.W + (int)gid.x] = sb61_sr_green(p, dn, dnl, (int)gid.x, (int)gid.y);
}
kernel void sb61_k_sr_colour(constant Sb61SrP &p [[buffer(0)]], device const ushort *dn [[buffer(1)]],
                             device const float *dnl [[buffer(2)]], device const float *g [[buffer(3)]],
                             device float *rgb [[buffer(4)]], uint2 gid [[thread_position_in_grid]]) {
    if ((int)gid.x >= p.w.W || (int)gid.y >= p.nr) return;
    sb61_sr_colour(p, dn, dnl, g, (int)gid.x, (int)gid.y, rgb);
}
kernel void sb61_k_sr_enlarge(constant Sb61SrP &p [[buffer(0)]], device const float *rgb [[buffer(1)]],
                              device float *y [[buffer(2)]], uint2 gid [[thread_position_in_grid]]) {
    if ((int)gid.x >= p.w.ow || (int)gid.y >= p.w.rows) return;
    sb61_sr_enlarge(p, rgb, (int)gid.x, (int)gid.y, y);
}
// fr, n: as for sb61_k_wr_merge
kernel void sb61_k_sr_gradient(constant Sb61SrP &p [[buffer(0)]], device const uchar *alu [[buffer(1)]],
                               device const ushort *dn [[buffer(2)]], device const float *dnl [[buffer(3)]],
                               device const ushort *flow [[buffer(4)]], device const uchar *mask [[buffer(5)]],
                               device const float *tox [[buffer(6)]], device const float *toy [[buffer(7)]],
                               device const float *y [[buffer(8)]], device float *g [[buffer(9)]],
                               constant Sb61WrF *fr [[buffer(10)]], constant int &n [[buffer(11)]],
                               uint2 gid [[thread_position_in_grid]]) {
    if ((int)gid.x >= p.w.ow || (int)gid.y >= p.w.rows) return;
    const int x = (int)gid.x, ly = (int)gid.y;
    const float tcx = tox[x], tcy = toy[p.w.y0 + ly];
    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f;
    for (int k = 0; k < n; ++k) {
        const Sb61WrF f = fr[k];
        Sb61WrP q = sb61_wr_frame(p.w, f);
        q.is_ref = k + 1 == n ? 1 : 0;
        float e = 0.0f;
        int c = 0;
        if (!sb61_sr_gradient(alu, p, q, dn + f.dn_o, dnl + f.dnl_o, flow + f.flow_o, mask + f.mask_o, y, tcx, tcy, x, ly, &e, &c))
            continue;
        s0 += c == 0 ? e : 0.0f;
        s1 += c == 1 ? e : 0.0f;
        s2 += c == 2 ? e : 0.0f;
    }
    const int i = (ly * p.w.ow + x) * 3;
    g[i] = s0;
    g[i + 1] = s1;
    g[i + 2] = s2;
}
kernel void sb61_k_sr_tent_x(constant Sb61SrP &p [[buffer(0)]], device const float *in [[buffer(1)]],
                             device float *out [[buffer(2)]], uint2 gid [[thread_position_in_grid]]) {
    if ((int)gid.x >= p.w.ow || (int)gid.y >= p.w.rows) return;
    sb61_sr_tent(p, in, (int)gid.x, (int)gid.y, false, out);
}
kernel void sb61_k_sr_tent_y(constant Sb61SrP &p [[buffer(0)]], device const float *in [[buffer(1)]],
                             device float *out [[buffer(2)]], uint2 gid [[thread_position_in_grid]]) {
    if ((int)gid.x >= p.w.ow || (int)gid.y >= p.w.rows) return;
    sb61_sr_tent(p, in, (int)gid.x, (int)gid.y, true, out);
}
kernel void sb61_k_sr_step(constant Sb61SrP &p [[buffer(0)]], device const float *s [[buffer(1)]],
                           device float *y [[buffer(2)]], uint2 gid [[thread_position_in_grid]]) {
    if ((int)gid.x >= p.w.ow || (int)gid.y >= p.w.rows) return;
    const int i = ((int)gid.y * p.w.ow + (int)gid.x) * 3;
    for (int c = 0; c < 3; ++c) y[i + c] = y[i + c] - p.a * s[i + c];
}
// one thread per row out0 + gid.y: <a, b> and <b, c> of the row
kernel void sb61_k_sr_sums(constant Sb61SrP &p [[buffer(0)]], device const float *a [[buffer(1)]],
                           device const float *b [[buffer(2)]], device const float *c [[buffer(3)]],
                           device float *out [[buffer(4)]], uint2 gid [[thread_position_in_grid]]) {
    if (gid.x != 0 || (int)gid.y >= p.outn) return;
    const int o = (p.out0 + (int)gid.y) * p.w.ow * 3;
    float s = 0.0f, t = 0.0f;
    for (int x = 0; x < p.w.ow * 3; ++x) {
        s += a[o + x] * b[o + x];
        t += b[o + x] * c[o + x];
    }
    out[(int)gid.y * 2] = s;
    out[(int)gid.y * 2 + 1] = t;
}
kernel void sb61_k_sr_encode(constant Sb61SrP &p [[buffer(0)]], device const float *y [[buffer(1)]],
                             device ushort *out [[buffer(2)]], uint2 gid [[thread_position_in_grid]]) {
    if ((int)gid.x >= p.w.ow || (int)gid.y >= p.outn) return;
    uint v[3];
    sb61_sr_encode(p, y, (int)gid.x, (int)gid.y, v);
    const int i = ((int)gid.y * p.w.ow + (int)gid.x) * 3;
    for (int c = 0; c < 3; ++c) out[i + c] = (ushort)v[c];
}
#endif

#if defined(SB61_LEARNED)
// ------------------------------------------------------------------ Learned Robustness (EngineOptions::learned_rob)
// mfm61_learned.h: the network's inputs for one window. Compiled only for a device made for it
#include "mfm61_learned.h"
kernel void sb61_k_lr_load(constant Sb61LrP &p [[buffer(0)]], device const ushort *dr [[buffer(1)]],
                         device const ushort *dc [[buffer(2)]],
                         device const ushort *flow [[buffer(3)]],
                         device const float *tcx [[buffer(4)]],
                         device const float *tcy [[buffer(5)]],
                         device ushort *rc [[buffer(6)]],
                         uint2 gid [[thread_position_in_grid]]) {
    const Sb61LrP q = p;
    const int x = (int)gid.x, y = (int)gid.y;
    if (x < q.w && y < q.h) sb61_lr_load(q, dr, dc, flow, tcx, tcy, x, y, rc);
}
kernel void sb61_k_lr_sh(constant Sb61LrP &p [[buffer(0)]], device const ushort *rc [[buffer(1)]],
                         device float *work [[buffer(2)]],
                         uint2 gid [[thread_position_in_grid]]) {
    const Sb61LrP q = p;
    const int x = (int)gid.x, y = (int)gid.y;
    if (x < q.w && y < q.h) sb61_lr_sh(q, rc, x, y, work);
}
kernel void sb61_k_lr_sv(constant Sb61LrP &p [[buffer(0)]], device const ushort *rc [[buffer(1)]],
                         device float *work [[buffer(2)]],
                         uint2 gid [[thread_position_in_grid]]) {
    const Sb61LrP q = p;
    const int x = (int)gid.x, y = (int)gid.y;
    if (x < q.w && y < q.h) sb61_lr_sv(q, rc, x, y, work);
}
kernel void sb61_k_lr_base(constant Sb61LrP &p [[buffer(0)]], device const ushort *rc [[buffer(1)]],
                         device float *work [[buffer(2)]],
                         uint2 gid [[thread_position_in_grid]]) {
    const Sb61LrP q = p;
    const int x = (int)gid.x, y = (int)gid.y;
    if (x < q.w && y < q.h) sb61_lr_base(q, rc, x, y, work);
}
kernel void sb61_k_lr_lh(constant Sb61LrP &p [[buffer(0)]], device float *work [[buffer(1)]],
                         uint2 gid [[thread_position_in_grid]]) {
    const Sb61LrP q = p;
    const int x = (int)gid.x, y = (int)gid.y;
    if (x < q.w && y < q.h) sb61_lr_lh(q, x, y, work);
}
kernel void sb61_k_lr_lv(constant Sb61LrP &p [[buffer(0)]], device float *work [[buffer(1)]],
                         device ushort *out [[buffer(2)]],
                         uint2 gid [[thread_position_in_grid]]) {
    const Sb61LrP q = p;
    const int x = (int)gid.x, y = (int)gid.y;
    if (x < q.w && y < q.h) sb61_lr_lv(q, x, y, work, out);
}
kernel void sb61_k_lr_rh(constant Sb61LrP &p [[buffer(0)]], device float *work [[buffer(1)]],
                         uint2 gid [[thread_position_in_grid]]) {
    const Sb61LrP q = p;
    const int x = (int)gid.x, y = (int)gid.y;
    if (x < q.w && y < q.h) sb61_lr_rh(q, x, y, work);
}
kernel void sb61_k_lr_rv(constant Sb61LrP &p [[buffer(0)]], device float *work [[buffer(1)]],
                         device ushort *out [[buffer(2)]],
                         uint2 gid [[thread_position_in_grid]]) {
    const Sb61LrP q = p;
    const int x = (int)gid.x, y = (int)gid.y;
    if (x < q.w && y < q.h) sb61_lr_rv(q, x, y, work, out);
}
kernel void sb61_k_lr_ph(constant Sb61LrP &p [[buffer(0)]], device float *work [[buffer(1)]],
                         uint2 gid [[thread_position_in_grid]]) {
    const Sb61LrP q = p;
    const int x = (int)gid.x, y = (int)gid.y;
    if (x < q.w && y < q.h) sb61_lr_ph(q, x, y, work);
}
kernel void sb61_k_lr_pv(constant Sb61LrP &p [[buffer(0)]], device const ushort *rc [[buffer(1)]],
                         device float *work [[buffer(2)]],
                         device ushort *out [[buffer(3)]],
                         uint2 gid [[thread_position_in_grid]]) {
    const Sb61LrP q = p;
    const int x = (int)gid.x, y = (int)gid.y;
    if (x < q.w && y < q.h) sb61_lr_pv(q, rc, x, y, work, out);
}
kernel void sb61_k_lr_qh(constant Sb61LrP &p [[buffer(0)]], device float *work [[buffer(1)]],
                         uint2 gid [[thread_position_in_grid]]) {
    const Sb61LrP q = p;
    const int x = (int)gid.x, y = (int)gid.y;
    if (x < q.w && y < q.h) sb61_lr_qh(q, x, y, work);
}
kernel void sb61_k_lr_qv(constant Sb61LrP &p [[buffer(0)]], device float *work [[buffer(1)]],
                         device ushort *out [[buffer(2)]],
                         uint2 gid [[thread_position_in_grid]]) {
    const Sb61LrP q = p;
    const int x = (int)gid.x, y = (int)gid.y;
    if (x < q.w && y < q.h) sb61_lr_qv(q, x, y, work, out);
}
kernel void sb61_k_lr_point(constant Sb61LrP &p [[buffer(0)]], device const ushort *rc [[buffer(1)]],
                         device const float *work [[buffer(2)]],
                         device const ushort *flow [[buffer(3)]],
                         device const float *tv [[buffer(4)]],
                         device const float *tcx [[buffer(5)]],
                         device const float *tcy [[buffer(6)]],
                         device ushort *out [[buffer(7)]],
                         uint2 gid [[thread_position_in_grid]]) {
    const Sb61LrP q = p;
    const int x = (int)gid.x, y = (int)gid.y;
    if (x < q.w && y < q.h) sb61_lr_point(q, rc, work, flow, tv, tcx, tcy, x, y, out);
}
#endif
#endif   // !SB61_MASKS_ONLY
