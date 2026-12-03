// Metal compute kernels of the GCam 8.4.167 SABRE port (core/gcam84/sabre). The per-pixel code is sb84_passes.h /
// sb84_gpu_model.h, the same source the PC mirror runs (tools/gcam84_sabre compiles THIS file as C++ through its
// msl_shim and proves bit-identity with the reference program sabre84.exe). Buffers only: no textures, samplers,
// render targets or hardware fp16 conversions -- every texture-unit / export rule is done in software, exactly.
//
// This file is NOT compiled by Xcode into the default library (fast math would change the results): sabre84_metal.mm
// compiles sabre84_metal_src.h (this file with its headers inlined, tools/gcam84_sabre/gen_metal_src.py) at run time
// with fast math OFF.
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

#include "sb84_passes.h"

// guide (+ kernel covariance) of one frame: GW x GH
kernel void sb84_k_guide(constant Sb84GuideP &p [[buffer(0)]], device const uchar *alu [[buffer(1)]],
                         device const ushort *raw [[buffer(2)]], device const float *lut [[buffer(3)]],
                         device const float *tcx [[buffer(4)]], device const float *tcy [[buffer(5)]],
                         device ushort *guide [[buffer(6)]], device uint *cov [[buffer(7)]],
                         uint2 gid [[thread_position_in_grid]]) {
    if ((int)gid.x >= p.GW || (int)gid.y >= p.GH) return;
    uint g4[4];
    uint cc = 0u;
    sb84_guide_pixel(alu, p, raw, lut, tcx[gid.x], tcy[gid.y], g4, cc);
    const sb84_i64 i = (sb84_i64)gid.y * p.GW + gid.x;
    for (int c = 0; c < 4; ++c) guide[i * 4 + c] = (ushort)g4[c];
    cov[i] = cc;
}

// base reference filter of guide 0: GW x GH
kernel void sb84_k_baseref(constant Sb84BaseRefP &p [[buffer(0)]], device const uchar *alu [[buffer(1)]],
                           device const ushort *guide0 [[buffer(2)]], device const float *tcx [[buffer(3)]],
                           device const float *tcy [[buffer(4)]], device ushort *out [[buffer(5)]],
                           uint2 gid [[thread_position_in_grid]]) {
    if ((int)gid.x >= p.GW || (int)gid.y >= p.GH) return;
    uint o4[4];
    sb84_baseref_pixel(alu, p, guide0, tcx[gid.x], tcy[gid.y], o4);
    const sb84_i64 i = (sb84_i64)gid.y * p.GW + gid.x;
    for (int c = 0; c < 4; ++c) out[i * 4 + c] = (ushort)o4[c];
}

// rejection of one alternate frame: GW x GH
kernel void sb84_k_reject(constant Sb84RejectP &p [[buffer(0)]], device const uchar *alu [[buffer(1)]],
                          device const ushort *baseref [[buffer(2)]], device const ushort *alt [[buffer(3)]],
                          device const ushort *flow [[buffer(4)]], device const uchar *unb [[buffer(5)]],
                          device const float *lut [[buffer(6)]], device const float *tcx [[buffer(7)]],
                          device const float *tcy [[buffer(8)]], device uchar *rej [[buffer(9)]],
                          uint2 gid [[thread_position_in_grid]]) {
    if ((int)gid.x >= p.GW || (int)gid.y >= p.GH) return;
    rej[(sb84_i64)gid.y * p.GW + gid.x] = (uchar)sb84_reject_pixel(alu, p, baseref, alt, flow, unb, lut, tcx[gid.x], tcy[gid.y]);
}

// dilate: QW x QH (quarter resolution), reads the GW x GH rejection
kernel void sb84_k_dilate(constant Sb84DilateP &p [[buffer(0)]], device const uchar *alu [[buffer(1)]],
                          device const uchar *rej [[buffer(2)]], device const float *tqx [[buffer(3)]],
                          device const float *tqy [[buffer(4)]], device uchar *dil [[buffer(5)]],
                          uint2 gid [[thread_position_in_grid]]) {
    if ((int)gid.x >= p.QW || (int)gid.y >= p.QH) return;
    dil[(sb84_i64)gid.y * p.QW + gid.x] = (uchar)sb84_dilate_pixel(alu, p, rej, tqx[gid.x], tqy[gid.y]);
}

// accumulated mask += texture(dilated) / weight_scale: QW x QH
kernel void sb84_k_accum(constant Sb84AccumP &p [[buffer(0)]], device const uchar *alu [[buffer(1)]],
                         device const uchar *dil [[buffer(2)]], device const float *tqx [[buffer(3)]],
                         device const float *tqy [[buffer(4)]], device uchar *accum [[buffer(5)]],
                         uint2 gid [[thread_position_in_grid]]) {
    if ((int)gid.x >= p.QW || (int)gid.y >= p.QH) return;
    const sb84_i64 i = (sb84_i64)gid.y * p.QW + gid.x;
    accum[i] = (uchar)sb84_accum_pixel(alu, p, dil, tqx[gid.x], tqy[gid.y], (uint)accum[i]);
}

// one frame into the six fp16 accumulators of the output band rows [y0, y0 + rows)
kernel void sb84_k_merge(constant Sb84MergeP &p [[buffer(0)]], device const uchar *alu [[buffer(1)]],
                         device const ushort *raw [[buffer(2)]], device const uint *cov [[buffer(3)]],
                         device const uchar *dil [[buffer(4)]], device const ushort *flow [[buffer(5)]],
                         device const float *tcx [[buffer(6)]], device const float *tcy [[buffer(7)]],
                         device ushort *acc [[buffer(8)]], uint2 gid [[thread_position_in_grid]]) {
    if ((int)gid.x >= p.OW || (int)gid.y >= p.rows) return;
    const sb84_i64 i = ((sb84_i64)gid.y * p.OW + gid.x) * 6;
    uint a6[6];
    for (int c = 0; c < 6; ++c) a6[c] = (uint)acc[i + c];
    sb84_merge_pixel(alu, p, raw, cov, dil, flow, tcx[gid.x], tcy[p.y0 + (int)gid.y], a6);
    for (int c = 0; c < 6; ++c) acc[i + c] = (ushort)a6[c];
}

// normalise the band: RGBA16F
kernel void sb84_k_norm(constant Sb84NormP &p [[buffer(0)]], device const uchar *alu [[buffer(1)]],
                        device const uchar *accum [[buffer(2)]], device const float *tcx [[buffer(3)]],
                        device const float *tcy [[buffer(4)]], device const ushort *acc [[buffer(5)]],
                        device ushort *norm [[buffer(6)]], uint2 gid [[thread_position_in_grid]]) {
    if ((int)gid.x >= p.OW || (int)gid.y >= p.rows) return;
    const sb84_i64 i = (sb84_i64)gid.y * p.OW + gid.x;
    uint a6[6], o4[4];
    for (int c = 0; c < 6; ++c) a6[c] = (uint)acc[i * 6 + c];
    sb84_norm_pixel(alu, p, accum, tcx[gid.x], tcy[p.y0 + (int)gid.y], a6, o4);
    for (int c = 0; c < 4; ++c) norm[i * 4 + c] = (ushort)o4[c];
}
