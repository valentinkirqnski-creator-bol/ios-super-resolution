// Metal compute kernels of the GCam 6.3.017 SABRE port (core/gcam63/sabre). The per-pixel code is sb_passes.h /
// sb_gpu_model.h, the same source the PC mirror runs (tools/gcam63_sabre compiles THIS file as C++ through its
// msl_shim and proves bit-identity with the reference program). Buffers only: no textures, samplers, render
// targets or hardware fp16 conversions -- every texture-unit / export rule is done in software, exactly.
//
// This file is NOT compiled by Xcode into the default library (fast math would change the results): it ships as
// a resource (folder "sabre63_gpu") and sabre63_metal.mm compiles it at run time with fast math OFF after
// inlining the #include "..." headers.
//
// Binding convention: buffer(0) = parameters (setBytes), buffer(1) = ALU blob, then the data buffers in the
// order of the arguments. Grids are 2-D (x = column, y = row), dispatched with dispatchThreads.
#if !defined(SB_SHIM)
#include <metal_stdlib>
using namespace metal;
#if !defined(SB_FAST)   // the exact GPU model: no fast math, no contraction (the fast variant leaves both to the compiler)
#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 320
#pragma METAL fp math_mode(safe)
#pragma METAL fp contract(off)
#endif
#pragma clang fp contract(off)
#endif
#endif

#include "sb_passes.h"

kernel void sb_k_guide(constant SbGuideP &p [[buffer(0)]], device const uchar *alu [[buffer(1)]],
                       device const ushort *raw [[buffer(2)]], device const float *lut [[buffer(3)]],
                       device const float *tcx [[buffer(4)]], device const float *tcy [[buffer(5)]],
                       device ushort *guide [[buffer(6)]], device uint *cov [[buffer(7)]],
                       uint2 gid [[thread_position_in_grid]]) {
    if ((int)gid.x >= p.GW || (int)gid.y >= p.GH) return;
    uint g4[4];
    uint cc = 0u;
    sb_guide_pixel(alu, p, raw, lut, tcx[gid.x], tcy[gid.y], g4, cc);
    const sb_i64 i = (sb_i64)gid.y * p.GW + gid.x;
    for (int c = 0; c < 4; ++c) guide[i * 4 + c] = (ushort)g4[c];
    cov[i] = cc;
}

kernel void sb_k_baseref(constant SbBaseRefP &p [[buffer(0)]], device const uchar *alu [[buffer(1)]],
                         device const ushort *guide0 [[buffer(2)]], device const float *tcx [[buffer(3)]],
                         device const float *tcy [[buffer(4)]], device ushort *out [[buffer(5)]],
                         uint2 gid [[thread_position_in_grid]]) {
    if ((int)gid.x >= p.GW || (int)gid.y >= p.GH) return;
    uint o4[4];
    sb_baseref_pixel(alu, p, guide0, tcx[gid.x], tcy[gid.y], o4);
    const sb_i64 i = (sb_i64)gid.y * p.GW + gid.x;
    for (int c = 0; c < 4; ++c) out[i * 4 + c] = (ushort)o4[c];
}

kernel void sb_k_reject(constant SbRejectP &p [[buffer(0)]], device const uchar *alu [[buffer(1)]],
                        device const ushort *baseref [[buffer(2)]], device const ushort *alt [[buffer(3)]],
                        device const ushort *flow [[buffer(4)]], device const uchar *unb [[buffer(5)]],
                        device const float *lut [[buffer(6)]], device const float *tcx [[buffer(7)]],
                        device const float *tcy [[buffer(8)]], device uchar *rej [[buffer(9)]],
                        uint2 gid [[thread_position_in_grid]]) {
    if ((int)gid.x >= p.GW || (int)gid.y >= p.GH) return;
    rej[(sb_i64)gid.y * p.GW + gid.x] = (uchar)sb_reject_pixel(alu, p, baseref, alt, flow, unb, lut, tcx[gid.x], tcy[gid.y]);
}

kernel void sb_k_dilate(constant SbDilateP &p [[buffer(0)]], device const uchar *alu [[buffer(1)]],
                        device const uchar *rej [[buffer(2)]], device const float *tcx [[buffer(3)]],
                        device const float *tcy [[buffer(4)]], device uchar *dil [[buffer(5)]],
                        uint2 gid [[thread_position_in_grid]]) {
    if ((int)gid.x >= p.GW || (int)gid.y >= p.GH) return;
    dil[(sb_i64)gid.y * p.GW + gid.x] = (uchar)sb_dilate_pixel(alu, p, rej, tcx[gid.x], tcy[gid.y]);
}

// grid: GW x GH (any 2-D shape covering n = GW * GH with x + y * GW)
kernel void sb_k_accum(constant SbAccumP &p [[buffer(0)]], device const uchar *alu [[buffer(1)]],
                       device const uchar *dil [[buffer(2)]], device uchar *accum [[buffer(3)]],
                       constant int &gw [[buffer(4)]], uint2 gid [[thread_position_in_grid]]) {
    const sb_i64 i = (sb_i64)gid.y * gw + gid.x;
    if ((int)gid.x >= gw || i >= (sb_i64)p.n) return;
    accum[i] = (uchar)sb_accum_pixel(alu, p.scale, (uint)dil[i], (uint)accum[i]);
}

// one frame into the six fp16 accumulators of the output band rows [y0, y0 + rows)
kernel void sb_k_merge(constant SbMergeP &p [[buffer(0)]], device const uchar *alu [[buffer(1)]],
                       device const ushort *raw [[buffer(2)]], device const uint *cov [[buffer(3)]],
                       device const uchar *dil [[buffer(4)]], device const ushort *flow [[buffer(5)]],
                       device const float *tcx [[buffer(6)]], device const float *tcy [[buffer(7)]],
                       device ushort *acc [[buffer(8)]], uint2 gid [[thread_position_in_grid]]) {
    if ((int)gid.x >= p.OW || (int)gid.y >= p.rows) return;
    const sb_i64 i = ((sb_i64)gid.y * p.OW + gid.x) * 6;
    uint a6[6];
    for (int c = 0; c < 6; ++c) a6[c] = (uint)acc[i + c];
    sb_merge_pixel(alu, p, raw, cov, dil, flow, tcx[gid.x], tcy[p.y0 + (int)gid.y], a6);
    for (int c = 0; c < 6; ++c) acc[i + c] = (ushort)a6[c];
}

kernel void sb_k_norm(constant SbNormP &p [[buffer(0)]], device const uchar *alu [[buffer(1)]],
                      device const uchar *accum [[buffer(2)]], device const float *tcx [[buffer(3)]],
                      device const float *tcy [[buffer(4)]], device const ushort *acc [[buffer(5)]],
                      device ushort *norm [[buffer(6)]], uint2 gid [[thread_position_in_grid]]) {
    if ((int)gid.x >= p.OW || (int)gid.y >= p.rows) return;
    const sb_i64 i = (sb_i64)gid.y * p.OW + gid.x;
    uint a6[6], o4[4];
    for (int c = 0; c < 6; ++c) a6[c] = (uint)acc[i * 6 + c];
    sb_norm_pixel(alu, p, accum, tcx[gid.x], tcy[p.y0 + (int)gid.y], a6, o4);
    for (int c = 0; c < 4; ++c) norm[i * 4 + c] = (ushort)o4[c];
}
