// Metal compute kernels of the Wronski et al. port: the Slang shaders of
// Downloads/wronskietalplusunblocker (handheld_super_resolution/shaders/*.slang), the Halide alignment
// (alignment/*.cpp) and the Python glue (grey, flow texture, output resolve). The per-pixel / per-tile
// code is wr_shaders_shared.h + wr_align_shared.h, the same source the PC path runs; this file only binds
// resources. Binding convention (wr_metal.mm, wr_gpu_burst.h): parameters at buffer(0), data buffers at
// buffer(1..) and textures at texture(0..) in the order of the arguments below.
#include <metal_stdlib>
using namespace metal;

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 320
// IEEE arithmetic for these kernels (MSL 3.2+): no fast-math folding of the error-free sums in
// wr_conv121, no FMA contraction, exact division -- closer to the PC parity path. Older compilers use the
// library's default (fast) math.
#pragma METAL fp math_mode(safe)
#pragma METAL fp contract(off)
#endif

#include "wr_align_shared.h"
#include "wr_sabre_shared.h"

// ================================================================ shaders (Slang)

// guide_image.slang computeGuide: raw (r32Float, RGGB) -> local stats (rgba32Float, half size)
kernel void wr_k_guide(constant WrGuideParams& p [[buffer(0)]],
                       texture2d<float> raw [[texture(0)]],
                       texture2d<float, access::write> out [[texture(1)]],
                       uint2 gid [[thread_position_in_grid]]) {
    if ((int)gid.x >= p.out_w || (int)gid.y >= p.out_h) return;
    const WrV4 v = wr_guide(raw, (int)gid.x, (int)gid.y, p);
    out.write(float4(v.x, v.y, v.z, v.w), gid);
}

// guide_image.slang blurLocalStats
kernel void wr_k_blur(constant WrGuideParams& p [[buffer(0)]],
                      texture2d<float> stats [[texture(0)]],
                      texture2d<float, access::write> out [[texture(1)]],
                      uint2 gid [[thread_position_in_grid]]) {
    if ((int)gid.x >= p.out_w || (int)gid.y >= p.out_h) return;
    const WrV4 v = wr_blur_local_stats((int)gid.x, (int)gid.y, p.out_w, p.out_h, stats, p.filter);
    out.write(float4(v.x, v.y, v.z, v.w), gid);
}

// rejection_mask.slang computeRejectionCoeff (unblocker: r32Float score grid, linear clamp sampling)
kernel void wr_k_reject(constant WrRejectParams& p [[buffer(0)]],
                        texture2d<float> ref_stats [[texture(0)]],
                        texture2d<float> mov_stats [[texture(1)]],
                        texture2d<float> flow [[texture(2)]],
                        texture2d<float> noise_lut [[texture(3)]],
                        texture2d<float, access::write> out [[texture(4)]],
                        texture2d<float> unblocker [[texture(5)]],
                        uint2 gid [[thread_position_in_grid]]) {
    if ((int)gid.x >= p.w || (int)gid.y >= p.h) return;
    const float r = wr_rejection((int)gid.x, (int)gid.y, ref_stats, mov_stats, flow, noise_lut, unblocker, p);
    out.write(float4(r, 0.f, 0.f, 0.f), gid);
}

// 5x5min.slang min5x5AndAccumulate: out = 5x5 minimum; accumulated rejection += out
kernel void wr_k_min5_acc(constant WrPlaneParams& p [[buffer(0)]],
                          texture2d<float> src [[texture(0)]],
                          texture2d<float, access::write> out [[texture(1)]],
                          texture2d<float, access::read_write> accumulated [[texture(2)]],
                          uint2 gid [[thread_position_in_grid]]) {
    if ((int)gid.x >= p.w || (int)gid.y >= p.h) return;
    const float m = wr_min5x5((int)gid.x, (int)gid.y, p.w, p.h, src);
    out.write(float4(m, 0.f, 0.f, 0.f), gid);
    const float a = accumulated.read(gid).x;
    accumulated.write(float4(a + m, 0.f, 0.f, 0.f), gid);
}

// precision_matrices.slang computePrecisionMatrices
kernel void wr_k_prec(constant WrPrecisionParams& p [[buffer(0)]],
                      texture2d<float> raw [[texture(0)]],
                      texture2d<float> noise_lut [[texture(1)]],
                      texture2d<float, access::write> out [[texture(2)]],
                      uint2 gid [[thread_position_in_grid]]) {
    if ((int)gid.x >= p.w || (int)gid.y >= p.h) return;
    const WrV4 v = wr_precision((int)gid.x, (int)gid.y, raw, noise_lut, p);
    out.write(float4(v.x, v.y, v.z, v.w), gid);
}

// fusion.slang fusion: adds one frame to num / den (3 floats per output pixel) of the rows
// [band_y0, band_y0 + band_h); one thread per output pixel, so no two threads touch one entry.
// accumulated: the accumulated rejection, sampled only for the reference (p.is_reference).
kernel void wr_k_fusion(constant WrFusionParams& p [[buffer(0)]],
                        device float* num [[buffer(1)]],
                        device float* den [[buffer(2)]],
                        texture2d<float> raw [[texture(0)]],
                        texture2d<float> flow [[texture(1)]],
                        texture2d<float> precision [[texture(2)]],
                        texture2d<float> robustness [[texture(3)]],
                        texture2d<float> accumulated [[texture(4)]],
                        uint2 gid [[thread_position_in_grid]]) {
    if ((int)gid.x >= p.out_w || (int)gid.y >= p.band_h) return;
    float n[3], d[3];
    wr_fusion((int)gid.x, p.band_y0 + (int)gid.y, raw, flow, precision, robustness, accumulated, p, n, d);
    const uint i = (gid.y * (uint)p.out_w + gid.x) * 3u;
    num[i] = num[i] + n[0];
    num[i + 1] = num[i + 1] + n[1];
    num[i + 2] = num[i + 2] + n[2];
    den[i] = den[i] + d[0];
    den[i + 1] = den[i + 1] + d[1];
    den[i + 2] = den[i + 2] + d[2];
}

// ================================================================ SABRE 6.3 robustness (wr_sabre_shared.h)

// guide of one frame: RGGB raw -> (colour, signed variance), half-rounded, rgba32Float
kernel void wr_k_sabre_guide(constant WrSabreParams& p [[buffer(0)]],
                             texture2d<float> raw [[texture(0)]],
                             texture2d<float> lut [[texture(1)]],
                             texture2d<float, access::write> out [[texture(2)]],
                             uint2 gid [[thread_position_in_grid]]) {
    if ((int)gid.x >= p.gw || (int)gid.y >= p.gh) return;
    const WrV4 v = wr_sabre_guide(raw, lut, (int)gid.x, (int)gid.y, p);
    out.write(float4(v.x, v.y, v.z, v.w), gid);
}

// filtered base guide (B-spline of absolute values, green-only sign kept)
kernel void wr_k_sabre_base(constant WrSabreParams& p [[buffer(0)]],
                            texture2d<float> guide [[texture(0)]],
                            texture2d<float, access::write> out [[texture(1)]],
                            uint2 gid [[thread_position_in_grid]]) {
    if ((int)gid.x >= p.gw || (int)gid.y >= p.gh) return;
    const WrV4 v = wr_sabre_base(guide, (int)gid.x, (int)gid.y, p.gw, p.gh);
    out.write(float4(v.x, v.y, v.z, v.w), gid);
}

// rejection: the 8-bit (1 - weight) of one comparison frame (edge-shift inputs at buffers 1..3)
kernel void wr_k_sabre_reject(constant WrSabreParams& p [[buffer(0)]],
                              device const float* grey_ref [[buffer(1)]],
                              device const float* gn [[buffer(2)]],
                              device const float* warped [[buffer(3)]],
                              texture2d<float> base [[texture(0)]],
                              texture2d<float> alt [[texture(1)]],
                              texture2d<float> flow [[texture(2)]],
                              texture2d<float> unblocker [[texture(3)]],
                              texture2d<float> lut [[texture(4)]],
                              texture2d<float, access::write> out [[texture(5)]],
                              uint2 gid [[thread_position_in_grid]]) {
    if ((int)gid.x >= p.gw || (int)gid.y >= p.gh) return;
    const float r = wr_sabre_reject((int)gid.x, (int)gid.y, base, alt, flow, unblocker, lut, grey_ref, gn, warped, p);
    out.write(float4(r, 0.f, 0.f, 0.f), gid);
}

// edge shift, once: normal gradient of the reference alignment grey
kernel void wr_k_es_ref(constant WrSabreParams& p [[buffer(0)]],
                        device const float* grey [[buffer(1)]],
                        device float* gn [[buffer(2)]],
                        uint2 gid [[thread_position_in_grid]]) {
    if ((int)gid.x >= p.gw || (int)gid.y >= p.gh) return;
    gn[(int)gid.y * p.gw + (int)gid.x] = wr_es_normal_grad(grey, p.gw, p.gh, (int)gid.x, (int)gid.y);
}

// edge shift, per frame: the comparison grey warped by the tile flow (grey px)
kernel void wr_k_es_warp(constant WrSabreParams& p [[buffer(0)]],
                         device const float* mov [[buffer(1)]],
                         device const float* fdx [[buffer(2)]],
                         device const float* fdy [[buffer(3)]],
                         device float* warped [[buffer(4)]],
                         texture2d<float> flow [[texture(0)]],
                         uint2 gid [[thread_position_in_grid]]) {
    if ((int)gid.x >= p.gw || (int)gid.y >= p.gh) return;
    warped[(int)gid.y * p.gw + (int)gid.x] = wr_es_warp(mov, p.gw, p.gh, fdx, fdy, flow, p, (int)gid.x, (int)gid.y);
}

// dilation: the merge weight of the frame; accumulated rejection += it
kernel void wr_k_sabre_dilate(constant WrSabreParams& p [[buffer(0)]],
                              texture2d<float> rej [[texture(0)]],
                              texture2d<float, access::write> out [[texture(1)]],
                              texture2d<float, access::read_write> accumulated [[texture(2)]],
                              uint2 gid [[thread_position_in_grid]]) {
    if ((int)gid.x >= p.gw || (int)gid.y >= p.gh) return;
    const float m = wr_sabre_dilate((int)gid.x, (int)gid.y, p.gw, p.gh, rej, p.dilate_divisor);
    out.write(float4(m, 0.f, 0.f, 0.f), gid);
    const float a = accumulated.read(gid).x;
    accumulated.write(float4(a + m, 0.f, 0.f, 0.f), gid);
}

// ================================================================ input / output glue

// get_raw_arrays + cfa_to_rggb: CFA raw upload buffer (w x h floats) -> RGGB raw texture, with the
// per-site multiplier (BurstInput::site_div) of the source site.
kernel void wr_k_unpack(constant WrUnpackParams& p [[buffer(0)]],
                        device const float* src [[buffer(1)]],
                        texture2d<float, access::write> raw [[texture(0)]],
                        uint2 gid [[thread_position_in_grid]]) {
    if ((int)gid.x >= p.w || (int)gid.y >= p.h) return;
    const int sx = p.fx != 0 ? p.w - 1 - (int)gid.x : (int)gid.x;
    const int sy = p.fy != 0 ? p.h - 1 - (int)gid.y : (int)gid.y;
    const int site = (sy & 1) * 2 + (sx & 1);
    const float m = site == 0 ? p.m0 : (site == 1 ? p.m1 : (site == 2 ? p.m2 : p.m3));
    const float v = src[sy * p.w + sx] * m;
    raw.write(float4(wr_expo_gain(v, p.gain, p.cap), 0.f, 0.f, 0.f), gid);
}

// constant fill of a texture (accumulated rejection = 0, unit rejection mask = 1, zero flow)
kernel void wr_k_fill(constant WrFillParams& p [[buffer(0)]],
                      texture2d<float, access::write> out [[texture(0)]],
                      uint2 gid [[thread_position_in_grid]]) {
    if ((int)gid.x >= p.w || (int)gid.y >= p.h) return;
    out.write(float4(p.value, p.value, p.value, p.value), gid);
}

// output rows of one chunk: num / den, NaN -> 0, clip [0, 1], rggb_to_cfa (x / y flips); out holds
// p.h rows of p.ow x 3 floats, output row r <- source row (fy ? src_row0 + h - 1 - r : src_row0 + r),
// which lies in the num / den band starting at source row band_row0.
kernel void wr_k_resolve(constant WrResolveParams& p [[buffer(0)]],
                         device const float* num [[buffer(1)]],
                         device const float* den [[buffer(2)]],
                         device float* out [[buffer(3)]],
                         uint2 gid [[thread_position_in_grid]]) {
    if ((int)gid.x >= p.ow || (int)gid.y >= p.h) return;
    const int r = (int)gid.y;
    const int sr = p.fy != 0 ? p.src_row0 + p.h - 1 - r : p.src_row0 + r;
    const int sx = p.fx != 0 ? p.ow - 1 - (int)gid.x : (int)gid.x;
    const int si = ((sr - p.band_row0) * p.ow + sx) * 3;
    const int oi = (r * p.ow + (int)gid.x) * 3;
    out[oi] = wr_resolve(num[si], den[si]);
    out[oi + 1] = wr_resolve(num[si + 1], den[si + 1]);
    out[oi + 2] = wr_resolve(num[si + 2], den[si + 2]);
}

// accumulated rejection -> CFA-oriented buffer (rggb_to_cfa)
kernel void wr_k_acc_out(constant WrFlipParams& p [[buffer(0)]],
                         device float* out [[buffer(1)]],
                         texture2d<float> acc [[texture(0)]],
                         uint2 gid [[thread_position_in_grid]]) {
    if ((int)gid.x >= p.w || (int)gid.y >= p.h) return;
    const int sx = p.fx != 0 ? p.w - 1 - (int)gid.x : (int)gid.x;
    const int sy = p.fy != 0 ? p.h - 1 - (int)gid.y : (int)gid.y;
    out[(int)gid.y * p.w + (int)gid.x] = acc.read(uint2((uint)sx, (uint)sy)).x;
}

// ================================================================ grey + pyramid (Python grey, downsample_generator.cpp)

// decimate_2x2 quad mean of the RGGB raw texture -> (w x h) = raw / 2
kernel void wr_k_quad(constant WrPlaneParams& p [[buffer(0)]],
                      device float* out [[buffer(1)]],
                      texture2d<float> raw [[texture(0)]],
                      uint2 gid [[thread_position_in_grid]]) {
    if ((int)gid.x >= p.w || (int)gid.y >= p.h) return;
    const uint x = gid.x * 2u, y = gid.y * 2u;
    out[(int)gid.y * p.w + (int)gid.x] = wr_quad(raw.read(uint2(x, y)).x, raw.read(uint2(x + 1u, y)).x,
                                                 raw.read(uint2(x, y + 1u)).x, raw.read(uint2(x + 1u, y + 1u)).x);
}

// [1,2,1]/4 along y (scipy convolve1d axis 0, mode nearest)
kernel void wr_k_conv_v(constant WrPlaneParams& p [[buffer(0)]],
                        device const float* src [[buffer(1)]],
                        device float* out [[buffer(2)]],
                        uint2 gid [[thread_position_in_grid]]) {
    if ((int)gid.x >= p.w || (int)gid.y >= p.h) return;
    const int x = (int)gid.x, y = (int)gid.y;
    const int ym = y > 0 ? y - 1 : 0, yp = y < p.h - 1 ? y + 1 : p.h - 1;
    out[y * p.w + x] = wr_conv121(src[ym * p.w + x], src[y * p.w + x], src[yp * p.w + x]);
}

// [1,2,1]/4 along x, clipped to [0, 1] when p.flag (compute_grey_images)
kernel void wr_k_conv_h(constant WrPlaneParams& p [[buffer(0)]],
                        device const float* src [[buffer(1)]],
                        device float* out [[buffer(2)]],
                        uint2 gid [[thread_position_in_grid]]) {
    if ((int)gid.x >= p.w || (int)gid.y >= p.h) return;
    const int x = (int)gid.x, y = (int)gid.y;
    const int xm = x > 0 ? x - 1 : 0, xp = x < p.w - 1 ? x + 1 : p.w - 1;
    const float r = wr_conv121(src[y * p.w + xm], src[y * p.w + x], src[y * p.w + xp]);
    out[y * p.w + x] = p.flag != 0 ? wr_clip01(r) : r;
}

// one halving step: (w x h) -> (ow x oh)
kernel void wr_k_halve(constant WrPlaneParams& p [[buffer(0)]],
                       device const float* src [[buffer(1)]],
                       device float* dst [[buffer(2)]],
                       uint2 gid [[thread_position_in_grid]]) {
    if ((int)gid.x >= p.ow || (int)gid.y >= p.oh) return;
    dst[(int)gid.y * p.ow + (int)gid.x] = wr_halve(src, p.w, p.h, (int)gid.x, (int)gid.y);
}

// ================================================================ alignment (Halide generators)

// gradients.cpp: gx, gy of a reference level
kernel void wr_k_grad(constant WrPlaneParams& p [[buffer(0)]],
                      device const float* im [[buffer(1)]],
                      device float* gx [[buffer(2)]],
                      device float* gy [[buffer(3)]],
                      uint2 gid [[thread_position_in_grid]]) {
    if ((int)gid.x >= p.w || (int)gid.y >= p.h) return;
    const WrF2 g = wr_grad(im, p.w, p.h, (int)gid.x, (int)gid.y);
    const int i = (int)gid.y * p.w + (int)gid.x;
    gx[i] = g.x;
    gy[i] = g.y;
}

// gradients.cpp: per complete tile sums of gx^2, gx gy, gy^2
kernel void wr_k_tensor(constant WrTileParams& p [[buffer(0)]],
                        device const float* gx [[buffer(1)]],
                        device const float* gy [[buffer(2)]],
                        device float* sxx [[buffer(3)]],
                        device float* sxy [[buffer(4)]],
                        device float* syy [[buffer(5)]],
                        uint2 gid [[thread_position_in_grid]]) {
    if ((int)gid.x >= p.cols || (int)gid.y >= p.rows) return;
    const WrV4 t = wr_tile_tensor(gx, gy, p.w, p.ts, (int)gid.x, (int)gid.y);
    const int i = (int)gid.y * p.cols + (int)gid.x;
    sxx[i] = t.x;
    sxy[i] = t.y;
    syy[i] = t.z;
}

// block_matching.cpp: one tile per thread
kernel void wr_k_bm(constant WrTileParams& p [[buffer(0)]],
                    device const float* ref [[buffer(1)]],
                    device const float* mov [[buffer(2)]],
                    device const float* idx [[buffer(3)]],
                    device const float* idy [[buffer(4)]],
                    device float* odx [[buffer(5)]],
                    device float* ody [[buffer(6)]],
                    uint2 gid [[thread_position_in_grid]]) {
    if ((int)gid.x >= p.cols || (int)gid.y >= p.rows) return;
    const int i = (int)gid.y * p.cols + (int)gid.x;
    const WrF2 f = wr_bm_tile(ref, mov, p.w, p.h, (int)gid.x, (int)gid.y, p.ts, p.radius, p.l2, idx[i], idy[i]);
    odx[i] = f.x;
    ody[i] = f.y;
}

// ica.cpp: one iteration, one tile per thread
kernel void wr_k_ica(constant WrTileParams& p [[buffer(0)]],
                     device const float* ref [[buffer(1)]],
                     device const float* gx [[buffer(2)]],
                     device const float* gy [[buffer(3)]],
                     device const float* sxx [[buffer(4)]],
                     device const float* sxy [[buffer(5)]],
                     device const float* syy [[buffer(6)]],
                     device const float* mov [[buffer(7)]],
                     device const float* idx [[buffer(8)]],
                     device const float* idy [[buffer(9)]],
                     device float* odx [[buffer(10)]],
                     device float* ody [[buffer(11)]],
                     uint2 gid [[thread_position_in_grid]]) {
    if ((int)gid.x >= p.cols || (int)gid.y >= p.rows) return;
    const int i = (int)gid.y * p.cols + (int)gid.x;
    const WrF2 f = wr_ica_tile(ref, gx, gy, mov, p.w, p.h, (int)gid.x, (int)gid.y, p.ts, sxx[i], sxy[i], syy[i],
                               idx[i], idy[i]);
    odx[i] = f.x;
    ody[i] = f.y;
}

// flow_transfer.cpp: one target tile per thread
kernel void wr_k_transfer(constant WrTransferParams& p [[buffer(0)]],
                          device const float* sdx [[buffer(1)]],
                          device const float* sdy [[buffer(2)]],
                          device const float* ref [[buffer(3)]],
                          device const float* mov [[buffer(4)]],
                          device float* odx [[buffer(5)]],
                          device float* ody [[buffer(6)]],
                          uint2 gid [[thread_position_in_grid]]) {
    if ((int)gid.x >= p.cols || (int)gid.y >= p.rows) return;
    const WrF2 f = wr_transfer_tile(sdx, sdy, p.src_cols, p.src_rows, ref, mov, p.w, p.h, (int)gid.x, (int)gid.y, p.ts,
                                    p.stride, p.spacing, p.flow_scale, p.offx, p.offy);
    const int i = (int)gid.y * p.cols + (int)gid.x;
    odx[i] = f.x;
    ody[i] = f.y;
}

// flow_median.cpp (fw = fh = 1) / prepare_flow's median of flow / [width, height]
kernel void wr_k_median(constant WrMedianParams& p [[buffer(0)]],
                        device const float* idx [[buffer(1)]],
                        device const float* idy [[buffer(2)]],
                        device float* odx [[buffer(3)]],
                        device float* ody [[buffer(4)]],
                        uint2 gid [[thread_position_in_grid]]) {
    if ((int)gid.x >= p.w || (int)gid.y >= p.h) return;
    const int i = (int)gid.y * p.w + (int)gid.x;
    odx[i] = wr_median9(idx, p.w, p.h, (int)gid.x, (int)gid.y, p.fw);
    ody[i] = wr_median9(idy, p.w, p.h, (int)gid.x, (int)gid.y, p.fh);
}

// prepare_flow: flow texture (u, v, hypot of the 3x3 spreads, 0)
kernel void wr_k_flowtex(constant WrPlaneParams& p [[buffer(0)]],
                         device const float* mu [[buffer(1)]],
                         device const float* mv [[buffer(2)]],
                         texture2d<float, access::write> out [[texture(0)]],
                         uint2 gid [[thread_position_in_grid]]) {
    if ((int)gid.x >= p.w || (int)gid.y >= p.h) return;
    const int x = (int)gid.x, y = (int)gid.y;
    const float z = wr_hypot(wr_spread3(mu, p.w, p.h, x, y), wr_spread3(mv, p.w, p.h, x, y));
    out.write(float4(mu[y * p.w + x], mv[y * p.w + x], z, 0.f), gid);
}
