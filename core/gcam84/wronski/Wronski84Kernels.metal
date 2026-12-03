// Metal compute kernels of the Wronski merge on GCam 8.4 (core/gcam84/wronski). The per-pixel code is wr84_shared.h, the
// same source the CPU device runs (wr84_merge.cpp) and the PC mirror compiles as C++ through its msl_shim
// (tools/gcam84_wronski). Buffers only.
//
// NOT compiled by Xcode into the default library: wr84_metal.mm compiles wr84_metal_src.h (this file with its headers
// inlined, tools/gcam84_wronski/gen_metal_src.py) at run time with fast math OFF.
//
// Binding convention: buffer(0) = parameters (setBytes), then the data buffers in the order of the arguments.
// Grids are 2-D (x = column, y = row), dispatched with dispatchThreads.
#if !defined(SB84_SHIM)
#include <metal_stdlib>
using namespace metal;
#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 320
#pragma METAL fp math_mode(safe)
#pragma METAL fp contract(off)
#endif
#pragma clang fp contract(off)
#endif

#include "wr84_shared.h"

// kernel covariance of one frame: GW x GH entries (xx, xy, yy)
kernel void wr84_k_cov(constant Wr84CovP &p [[buffer(0)]], device const ushort *raw [[buffer(1)]], device float *cov [[buffer(2)]],
                       uint2 gid [[thread_position_in_grid]]) {
    if ((int)gid.x >= p.GW || (int)gid.y >= p.GH) return;
    float c3[3];
    wr84_cov_pixel(raw, p, (int)gid.y, (int)gid.x, c3);
    const sb84_i64 i = ((sb84_i64)gid.y * p.GW + gid.x) * 3;
    cov[i] = c3[0];
    cov[i + 1] = c3[1];
    cov[i + 2] = c3[2];
}

// one comparison frame into the band's num / den (6 floats per output pixel)
kernel void wr84_k_comp(constant Wr84MergeP &p [[buffer(0)]], device const uchar *alu [[buffer(1)]],
                        device const ushort *raw [[buffer(2)]], device const float *cov [[buffer(3)]],
                        device const ushort *flow [[buffer(4)]], device const uchar *dil [[buffer(5)]],
                        device const float *tcx [[buffer(6)]], device const float *tcy [[buffer(7)]], device float *nd [[buffer(8)]],
                        uint2 gid [[thread_position_in_grid]]) {
    if ((int)gid.x >= p.OW || (int)gid.y >= p.rows) return;
    const int hr_i = p.y0 + (int)gid.y, hr_j = (int)gid.x;
    const sb84_i64 i = ((sb84_i64)gid.y * p.OW + gid.x) * 6;
    float a[6];
    for (int c = 0; c < 6; ++c) a[c] = nd[i + c];
    wr84_comp_pixel(alu, raw, cov, flow, dil, p, hr_i, hr_j, tcx[hr_j], tcy[hr_i], a);
    for (int c = 0; c < 6; ++c) nd[i + c] = a[c];
}

// the reference frame into the band's num / den (after every comparison frame, as 88759c3)
kernel void wr84_k_ref(constant Wr84MergeP &p [[buffer(0)]], device const ushort *raw [[buffer(1)]],
                       device const float *cov [[buffer(2)]], device float *nd [[buffer(3)]], uint2 gid [[thread_position_in_grid]]) {
    if ((int)gid.x >= p.OW || (int)gid.y >= p.rows) return;
    const int hr_i = p.y0 + (int)gid.y, hr_j = (int)gid.x;
    const sb84_i64 i = ((sb84_i64)gid.y * p.OW + gid.x) * 6;
    float a[6];
    for (int c = 0; c < 6; ++c) a[c] = nd[i + c];
    wr84_ref_pixel(raw, cov, p, hr_i, hr_j, a);
    for (int c = 0; c < 6; ++c) nd[i + c] = a[c];
}

// normalise the band: RGBA16F (the SABRE normalised texture's format)
kernel void wr84_k_norm(constant Wr84NormP &p [[buffer(0)]], device const uchar *alu [[buffer(1)]],
                        device const uchar *accum [[buffer(2)]], device const float *tcx [[buffer(3)]],
                        device const float *tcy [[buffer(4)]], device const float *nd [[buffer(5)]], device ushort *norm [[buffer(6)]],
                        uint2 gid [[thread_position_in_grid]]) {
    if ((int)gid.x >= p.OW || (int)gid.y >= p.rows) return;
    const sb84_i64 i = (sb84_i64)gid.y * p.OW + gid.x;
    float a[6];
    for (int c = 0; c < 6; ++c) a[c] = nd[i * 6 + c];
    uint o4[4];
    wr84_norm_pixel(alu, p, accum, tcx[gid.x], tcy[p.y0 + (int)gid.y], a, o4);
    for (int c = 0; c < 4; ++c) norm[i * 4 + c] = (ushort)o4[c];
}
