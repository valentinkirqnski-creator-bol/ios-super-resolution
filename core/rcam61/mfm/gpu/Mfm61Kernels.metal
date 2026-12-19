// Metal compute kernels of the RCam 6.1 MFM (core/rcam61/mfm). The per-pixel code is mfm61_passes.h, the same source
// the CPU device runs (exact path) and the PC compiles as C++ through an msl shim (fast path mirror). Buffers only.
//
// This file is NOT compiled by Xcode into the default library: mfm61_metal.mm compiles mfm61_metal_src.h (this file with
// its headers inlined, core/rcam61 generator) at run time with "#define SB61_FAST 1" prepended (native math, float
// filtering, hardware fp16 conversions, no ALU tables).
//
// Binding convention: buffer(0) = parameters (setBytes), buffer(1) = ALU blob (unused by the fast kernels: any buffer),
// then the data buffers in argument order. Grids are 2-D (x = column, y = row), dispatched with dispatchThreads.
#if !defined(SB61_SHIM)
#include <metal_stdlib>
using namespace metal;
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
    sb61_guide_pixel(alu, p, pk, lut, tcx[gid.x], tcy[gid.y], o0, o1);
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
    rej[(sb61_i64)gid.y * p.GW + gid.x] = (uchar)sb61_to_unorm8(sb61_reject_pixel(alu, p, bg, ag, flow, unb, lut, tcx[gid.x], tcy[gid.y]));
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

#if !defined(SB61_NO_HHSR)
// ------------------------------------------------------------------ Handheld MFSR merge (EngineOptions::hhsr_merge)
// mfm61_hhsr.h: per band, for every frame the precision matrices of its guide-row window, then its fusion into num / den;
// last the band's num / den -> the final encoding. The Metal device compiles these only when the merge is on
// (SB61_NO_HHSR defined otherwise: the source is then the 6.1 kernels alone).
#include "mfm61_hhsr.h"

// precision matrices of one frame: merge-domain guide rows [py0, py0 + prows) x gw
kernel void sb61_k_hh_precision(constant Sb61HhP &p [[buffer(0)]], device const uchar *alu [[buffer(1)]],
                                device const ushort *dn [[buffer(2)]], device const float *dnl [[buffer(3)]],
                                device const float *lut [[buffer(4)]], device float *prec [[buffer(5)]],
                                uint2 gid [[thread_position_in_grid]]) {
    if ((int)gid.x >= p.gw || (int)gid.y >= p.prows) return;
    sb61_hh_precision_pixel(p, dn, dnl, lut, (int)gid.x, (int)gid.y, prec);
}

// one frame into the band's num / den: viewport columns x rows [y0, y0 + rows)
kernel void sb61_k_hh_fusion(constant Sb61HhP &p [[buffer(0)]], device const uchar *alu [[buffer(1)]],
                             device const ushort *dn [[buffer(2)]], device const float *dnl [[buffer(3)]],
                             device const ushort *flow [[buffer(4)]], device const uchar *mask [[buffer(5)]],
                             device const float *prec [[buffer(6)]], device const float *tox [[buffer(7)]],
                             device const float *toy [[buffer(8)]], device float *num [[buffer(9)]],
                             device float *den [[buffer(10)]], uint2 gid [[thread_position_in_grid]]) {
    if ((int)gid.x >= p.ow || (int)gid.y >= p.rows) return;
    const int vy = p.y0 + (int)gid.y;
    float nd[6];
    if (!sb61_hh_fusion_pixel(alu, p, dn, dnl, flow, mask, prec, tox[gid.x], toy[vy], (int)gid.x, vy, nd)) return;
    const sb61_i64 o = ((sb61_i64)gid.y * p.ow + gid.x) * 3;
    for (int c = 0; c < 3; ++c) {
        num[o + c] = num[o + c] + nd[c];
        den[o + c] = den[o + c] + nd[3 + c];
    }
}

// the band's num / den -> merged u16 rows (the 6.1 final pass's encoding)
kernel void sb61_k_hh_resolve(constant Sb61HhP &p [[buffer(0)]], device const uchar *alu [[buffer(1)]],
                              device const float *num [[buffer(2)]], device const float *den [[buffer(3)]],
                              device ushort *out [[buffer(4)]], uint2 gid [[thread_position_in_grid]]) {
    if ((int)gid.x >= p.ow || (int)gid.y >= p.rows) return;
    const sb61_i64 i = ((sb61_i64)gid.y * p.ow + gid.x) * 3;
    uint v[3];
    sb61_hh_resolve_pixel(p, num, den, i, v);
    for (int c = 0; c < 3; ++c) out[i + c] = (ushort)v[c];
}
#endif
