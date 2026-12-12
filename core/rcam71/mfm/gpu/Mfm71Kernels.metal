// Metal compute kernels of the RCam 7.1.015 MFM merge (core/rcam71/mfm). The per-pixel code is sb71_passes.h on the
// 8.4 port's exact GPU model (sb84_gpu_model.h / sb84_passes.h), the same source the PC mirror runs
// (tools/rcam71_mfm compiles THIS file as C++ through tools/rcam84_mfm/msl_shim and proves bit-identity with the CPU
// emulation of mfm71.cpp). Buffers only: no textures, samplers, render targets or hardware fp16 conversions.
//
// NOT compiled by Xcode into the default library (fast math would change the results): mfm71_metal.mm compiles
// mfm71_metal_src.h (this file with its headers inlined, tools/rcam71_mfm/gen_metal_src71.py) at run time with fast
// math OFF.
//
// Binding convention: buffer(0) = parameters (setBytes), buffer(1) = ALU blob, then the data buffers in the order of
// the arguments. Grids are 2-D (x = column, y = row), dispatched with dispatchThreads.
#if !defined(SB84_SHIM)
#include <metal_stdlib>
using namespace metal;
#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 320
#pragma METAL fp math_mode(safe)
#pragma METAL fp contract(off)
#endif
#pragma clang fp contract(off)
#endif

#include "sb71_passes.h"

// guide + kernel covariance of one frame: GW x GH
kernel void sb71_k_guide(constant Sb71GuideP &p [[buffer(0)]], device const uchar *alu [[buffer(1)]],
                         device const ushort *raw [[buffer(2)]], device const float *lut [[buffer(3)]],
                         device const float *tcx [[buffer(4)]], device const float *tcy [[buffer(5)]],
                         device ushort *guide [[buffer(6)]], device uint *cov [[buffer(7)]],
                         uint2 gid [[thread_position_in_grid]]) {
    if ((int)gid.x >= p.GW || (int)gid.y >= p.GH) return;
    uint g4[4];
    uint cc = 0u;
    sb71_guide_pixel(alu, p, raw, lut, tcx[gid.x], tcy[gid.y], g4, cc);
    const sb84_i64 i = (sb84_i64)gid.y * p.GW + gid.x;
    for (int c = 0; c < 4; ++c) guide[i * 4 + c] = (ushort)g4[c];
    cov[i] = cc;
}

// base reference filter of the reference frame's guide: GW x GH
kernel void sb71_k_baseref(constant Sb71BaseRefP &p [[buffer(0)]], device const uchar *alu [[buffer(1)]],
                           device const ushort *guide0 [[buffer(2)]], device const float *tcx [[buffer(3)]],
                           device const float *tcy [[buffer(4)]], device ushort *out [[buffer(5)]],
                           uint2 gid [[thread_position_in_grid]]) {
    if ((int)gid.x >= p.GW || (int)gid.y >= p.GH) return;
    uint o4[4];
    sb71_baseref_pixel(alu, p, guide0, tcx[gid.x], tcy[gid.y], o4);
    const sb84_i64 i = (sb84_i64)gid.y * p.GW + gid.x;
    for (int c = 0; c < 4; ++c) out[i * 4 + c] = (ushort)o4[c];
}

// rejection of one alternate frame: GW x GH
kernel void sb71_k_reject(constant Sb71RejectP &p [[buffer(0)]], device const uchar *alu [[buffer(1)]],
                          device const ushort *baseref [[buffer(2)]], device const ushort *alt [[buffer(3)]],
                          device const ushort *flow [[buffer(4)]], device const uchar *unb [[buffer(5)]],
                          device const float *lut [[buffer(6)]], device const float *tcx [[buffer(7)]],
                          device const float *tcy [[buffer(8)]], device uchar *rej [[buffer(9)]],
                          uint2 gid [[thread_position_in_grid]]) {
    if ((int)gid.x >= p.GW || (int)gid.y >= p.GH) return;
    rej[(sb84_i64)gid.y * p.GW + gid.x] = (uchar)sb71_reject_pixel(alu, p, baseref, alt, flow, unb, lut, tcx[gid.x], tcy[gid.y]);
}

// dilate (7.1: half resolution): GW x GH
kernel void sb71_k_dilate(constant Sb71DilateP &p [[buffer(0)]], device const uchar *alu [[buffer(1)]],
                          device const uchar *rej [[buffer(2)]], device const float *tcx [[buffer(3)]],
                          device const float *tcy [[buffer(4)]], device uchar *dil [[buffer(5)]],
                          uint2 gid [[thread_position_in_grid]]) {
    if ((int)gid.x >= p.GW || (int)gid.y >= p.GH) return;
    dil[(sb84_i64)gid.y * p.GW + gid.x] = (uchar)sb71_dilate_pixel(alu, p, rej, tcx[gid.x], tcy[gid.y]);
}

// accumulated mask += texture(dilated) / weight_scale: GW x GH
kernel void sb71_k_accum(constant Sb71AccumP &p [[buffer(0)]], device const uchar *alu [[buffer(1)]],
                         device const uchar *dil [[buffer(2)]], device const float *tcx [[buffer(3)]],
                         device const float *tcy [[buffer(4)]], device uchar *accum [[buffer(5)]],
                         uint2 gid [[thread_position_in_grid]]) {
    if ((int)gid.x >= p.GW || (int)gid.y >= p.GH) return;
    const sb84_i64 i = (sb84_i64)gid.y * p.GW + gid.x;
    accum[i] = (uchar)sb71_accum_pixel(alu, p, dil, tcx[gid.x], tcy[gid.y], (uint)accum[i]);
}

// one frame into the six fp16 accumulators of output rows [y0, y0 + rows) (OW wide: the raw grid or grid_scale x it)
kernel void sb71_k_merge(constant Sb71MergeP &p [[buffer(0)]], device const uchar *alu [[buffer(1)]],
                         device const ushort *raw [[buffer(2)]], device const uint *cov [[buffer(3)]],
                         device const uchar *dil [[buffer(4)]], device const ushort *flow [[buffer(5)]],
                         device const float *tcx [[buffer(6)]], device const float *tcy [[buffer(7)]],
                         device ushort *acc [[buffer(8)]], uint2 gid [[thread_position_in_grid]]) {
    if ((int)gid.x >= p.OW || (int)gid.y >= p.rows) return;
    const int y = p.y0 + (int)gid.y;
    const sb84_i64 i = ((sb84_i64)y * p.OW + gid.x) * 6;
    uint a6[6];
    for (int c = 0; c < 6; ++c) a6[c] = (uint)acc[i + c];
    sb71_merge_pixel(alu, p, raw, cov, dil, flow, tcx[gid.x], tcy[y], a6);
    for (int c = 0; c < 6; ++c) acc[i + c] = (ushort)a6[c];
}

// normalise raw rows [y0, y0 + rows): RGBA16F
kernel void sb71_k_norm(constant Sb71NormP &p [[buffer(0)]], device const uchar *alu [[buffer(1)]],
                        device const uchar *accum [[buffer(2)]], device const float *tcx [[buffer(3)]],
                        device const float *tcy [[buffer(4)]], device const ushort *acc [[buffer(5)]],
                        device ushort *norm [[buffer(6)]], uint2 gid [[thread_position_in_grid]]) {
    if ((int)gid.x >= p.W || (int)gid.y >= p.rows) return;
    const int y = p.y0 + (int)gid.y;
    const sb84_i64 i = (sb84_i64)y * p.W + gid.x;
    uint a6[6], o4[4];
    for (int c = 0; c < 6; ++c) a6[c] = (uint)acc[i * 6 + c];
    sb71_norm_pixel(alu, p, accum, tcx[gid.x], tcy[y], a6, o4);
    for (int c = 0; c < 4; ++c) norm[i * 4 + c] = (ushort)o4[c];
}
