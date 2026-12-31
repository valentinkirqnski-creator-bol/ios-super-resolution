// Metal compute kernels of the RCam 7.1.015 MFM merge (core/rcam71/mfm). The per-pixel code is sb71_passes.h and
// sb71_resolve.h. Buffers only: no textures, samplers or render targets.
//
// NOT compiled by Xcode: mfm71_metal.mm compiles mfm71_metal_src.h (this file with its headers inlined,
// tools/rcam71_mfm/gen_metal_src71.py) at run time with SB84_FAST (native math).
//
// Binding convention: buffer(0) = parameters (setBytes), buffer(1) = ALU blob, then the data buffers in the order of
// the arguments. Grids are 2-D (x = column, y = row), dispatched with dispatchThreads.
#if !defined(SB84_SHIM)
#include <metal_stdlib>
using namespace metal;
#endif

#include "sb71_passes.h"
#include "sb71_resolve.h"

// guide + kernel covariance of one frame: GW x GH
kernel void sb71_k_guide(constant Sb71GuideP &p [[buffer(0)]], device const uchar *alu [[buffer(1)]],
                         device const ushort *raw [[buffer(2)]], device const float *lut [[buffer(3)]],
                         device const float *tcx [[buffer(4)]], device const float *tcy [[buffer(5)]],
                         device ushort *guide [[buffer(6)]], device uint *cov [[buffer(7)]],
                         uint2 gid [[thread_position_in_grid]]) {
    if ((int)gid.x >= p.GW || (int)gid.y >= p.GH) return;
    uint g4[4];
    uint cc = 0u;
    sb71_guide_pixel(alu, p, raw + (sb84_i64)p.frame * ((sb84_i64)p.W * p.H), lut, tcx[gid.x], tcy[gid.y], g4, cc);
    const int i = (int)gid.y * p.GW + gid.x;
    for (int c = 0; c < 4; ++c) guide[i * 4 + c] = (ushort)g4[c];
    cov[(sb84_i64)p.frame * ((sb84_i64)p.GW * p.GH) + i] = cc;
}

// base reference filter of the reference frame's guide: GW x GH
kernel void sb71_k_baseref(constant Sb71BaseRefP &p [[buffer(0)]], device const uchar *alu [[buffer(1)]],
                           device const ushort *guide0 [[buffer(2)]], device const float *tcx [[buffer(3)]],
                           device const float *tcy [[buffer(4)]], device ushort *out [[buffer(5)]],
                           uint2 gid [[thread_position_in_grid]]) {
    if ((int)gid.x >= p.GW || (int)gid.y >= p.GH) return;
    uint o4[4];
    sb71_baseref_pixel(alu, p, guide0, tcx[gid.x], tcy[gid.y], o4);
    const int i = (int)gid.y * p.GW + gid.x;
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
    rej[(int)gid.y * p.GW + gid.x] = (uchar)sb71_reject_pixel(alu, p, baseref, alt, flow + (sb84_i64)p.frame * ((sb84_i64)p.tw * p.th * 4), unb, lut, tcx[gid.x], tcy[gid.y]);
}

// dilate (7.1: half resolution): GW x GH
kernel void sb71_k_dilate(constant Sb71DilateP &p [[buffer(0)]], device const uchar *alu [[buffer(1)]],
                          device const uchar *rej [[buffer(2)]], device const float *tcx [[buffer(3)]],
                          device const float *tcy [[buffer(4)]], device uchar *dil [[buffer(5)]],
                          uint2 gid [[thread_position_in_grid]]) {
    if ((int)gid.x >= p.GW || (int)gid.y >= p.GH) return;
    dil[(sb84_i64)p.frame * ((sb84_i64)p.GW * p.GH) + (int)gid.y * p.GW + gid.x] = (uchar)sb71_dilate_pixel(alu, p, rej, tcx[gid.x], tcy[gid.y]);
}

// accumulated mask += texture(dilated) / weight_scale: GW x GH
kernel void sb71_k_accum(constant Sb71AccumP &p [[buffer(0)]], device const uchar *alu [[buffer(1)]],
                         device const uchar *dil [[buffer(2)]], device const float *tcx [[buffer(3)]],
                         device const float *tcy [[buffer(4)]], device uchar *accum [[buffer(5)]],
                         uint2 gid [[thread_position_in_grid]]) {
    if ((int)gid.x >= p.GW || (int)gid.y >= p.GH) return;
    const int i = (int)gid.y * p.GW + gid.x;
    accum[i] = (uchar)sb71_accum_pixel(alu, p, dil + (sb84_i64)p.frame * ((sb84_i64)p.GW * p.GH), tcx[gid.x], tcy[gid.y], (uint)accum[i]);
}

// output rows [y0, y0 + rows): every frame into the six accumulators (reference first, then merge order), normalised to
// RGBA16F. The same sums, in the same order and rounding, as one pass per frame over the whole picture, without the
// picture-sized accumulators. raw / cov / dil / flow hold all frames, one after the other.
kernel void sb71_k_band(constant Sb71BandP &p [[buffer(0)]], device const uchar *alu [[buffer(1)]],
                        device const Sb71MergeP *fr [[buffer(2)]], device const ushort *raw [[buffer(3)]],
                        device const uint *cov [[buffer(4)]], device const uchar *dil [[buffer(5)]],
                        device const ushort *flow [[buffer(6)]], device const float *mzx [[buffer(7)]],
                        device const float *mzy [[buffer(8)]], device const uchar *accum [[buffer(9)]],
                        device const float *tcx [[buffer(10)]], device const float *tcy [[buffer(11)]],
                        device ushort *norm [[buffer(12)]], uint2 gid [[thread_position_in_grid]]) {
    if ((int)gid.x >= p.OW || (int)gid.y >= p.rows) return;
    const int y = p.y0 + (int)gid.y;
    float a6[6] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    const Sb84Fix mx = sb84_fixcoord(mzx[gid.x], p.GW), my = sb84_fixcoord(mzy[y], p.GH);   // in every frame's mask
    for (int k = 0; k < p.n; ++k) {
        const Sb71MergeP f = fr[k];
        sb71_merge_pixel(alu, f, raw + (sb84_i64)k * p.raw_n, cov + (sb84_i64)k * p.half_n, dil + (sb84_i64)k * p.half_n,
                         flow + (sb84_i64)k * p.flow_n, mzx[gid.x], mzy[y], mx, my, a6);
    }
    Sb71NormP np;
    np.a_scale = p.a_scale; np.a_bias = p.a_bias; np.W = p.OW; np.GW = p.GW; np.GH = p.GH; np.y0 = p.y0; np.rows = p.rows;
    uint o4[4];
    sb71_norm_pixel(alu, np, accum, tcx[gid.x], tcy[y], a6, o4);
    const int i = ((int)gid.y * p.OW + gid.x) * 4;
    for (int c = 0; c < 4; ++c) norm[i + c] = (ushort)o4[c];
}

// ---- resolve of the strip (sb71_resolve.h): own-colour mosaic, greens at green sites, greens everywhere, output rows
kernel void sb71_k_res_mosaic(constant Sb71ResP &p [[buffer(0)]], device const ushort *norm [[buffer(1)]],
                              device short *m [[buffer(2)]], uint2 gid [[thread_position_in_grid]]) {
    m[(int)gid.y * p.PW + gid.x] = (short)sb71_res_mosaic(p, norm, (int)gid.x - SB71_RH, p.y0 - SB71_RH + (int)gid.y);
}
kernel void sb71_k_res_green(constant Sb71ResP &p [[buffer(0)]], device const short *m [[buffer(1)]],
                             device short *g [[buffer(2)]], uint2 gid [[thread_position_in_grid]]) {
    g[(int)gid.y * p.PW + gid.x] = (short)sb71_res_green(p, m, (int)gid.x - SB71_RH, p.y0 - SB71_RH + (int)gid.y);
}
kernel void sb71_k_res_cross(constant Sb71ResP &p [[buffer(0)]], device const short *m [[buffer(1)]],
                             device const short *g [[buffer(2)]], device short *gx [[buffer(3)]],
                             uint2 gid [[thread_position_in_grid]]) {
    gx[(int)gid.y * p.PW + gid.x] = (short)sb71_res_cross(p, m, g, (int)gid.x - SB71_RH, p.y0 - SB71_RH + (int)gid.y);
}
kernel void sb71_k_res_out(constant Sb71ResP &p [[buffer(0)]], device const ushort *norm [[buffer(1)]],
                           device const short *m [[buffer(2)]], device const short *gx [[buffer(3)]],
                           device ushort *out [[buffer(4)]], uint2 gid [[thread_position_in_grid]]) {
    int v[3];
    sb71_res_out(p, norm, m, gx, (int)gid.x, p.y0 + (int)gid.y, v);
    const int i = ((int)gid.y * p.OW + gid.x) * 3;
    for (int c = 0; c < 3; ++c) out[i + c] = (ushort)v[c];
}
