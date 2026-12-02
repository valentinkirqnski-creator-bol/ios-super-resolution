// CPU run of core/wronski/WronskiKernels.metal through msl_shim -- see shim_kernels.h.
// Build with -I tools/wronski/msl_shim -I core/wronski (the .metal includes <metal_stdlib> and the shared
// headers); __METAL_VERSION__ selects the Metal branch of wr_shaders_shared.h / wr_align_shared.h.
// wr_common.h (std::thread) comes before the shim, which defines `thread` / `device` / `constant` away.
#include "../../core/wronski/wr_common.h"
#include "shim_kernels.h"

#define __METAL_VERSION__ 230
#include "../../core/wronski/WronskiKernels.metal"

namespace mshim {

using metal::uint2;

namespace {
// one kernel dispatch over a w x h grid (rows across threads; every thread writes only its own outputs)
template <class F>
void grid(int w, int h, F f) {
    wr::parallel_for(h, [&](int y) {
        for (int x = 0; x < w; ++x) f(uint2((unsigned)x, (unsigned)y));
    });
}
}  // namespace

void k_guide(const WrGuideParams& p, TexStore& raw, TexStore& out) {
    grid(p.out_w, p.out_h, [&](uint2 g) { wr_k_guide(p, &raw, &out, g); });
}
void k_blur(const WrGuideParams& p, TexStore& stats, TexStore& out) {
    grid(p.out_w, p.out_h, [&](uint2 g) { wr_k_blur(p, &stats, &out, g); });
}
void k_reject(const WrRejectParams& p, TexStore& ref_stats, TexStore& mov_stats, TexStore& flow, TexStore& noise_lut,
              TexStore& out, TexStore& unblocker) {
    grid(p.w, p.h, [&](uint2 g) { wr_k_reject(p, &ref_stats, &mov_stats, &flow, &noise_lut, &out, &unblocker, g); });
}
void k_min5_acc(const WrPlaneParams& p, TexStore& src, TexStore& out, TexStore& accumulated) {
    grid(p.w, p.h, [&](uint2 g) { wr_k_min5_acc(p, &src, &out, &accumulated, g); });
}
void k_prec(const WrPrecisionParams& p, TexStore& raw, TexStore& noise_lut, TexStore& out) {
    grid(p.w, p.h, [&](uint2 g) { wr_k_prec(p, &raw, &noise_lut, &out, g); });
}
void k_fusion(const WrFusionParams& p, float* num, float* den, TexStore& raw, TexStore& flow, TexStore& precision,
              TexStore& robustness, TexStore& accumulated) {
    grid(p.out_w, p.band_h,
         [&](uint2 g) { wr_k_fusion(p, num, den, &raw, &flow, &precision, &robustness, &accumulated, g); });
}
void k_unpack(const WrUnpackParams& p, const float* src, TexStore& raw) {
    grid(p.w, p.h, [&](uint2 g) { wr_k_unpack(p, src, &raw, g); });
}
void k_fill(const WrFillParams& p, TexStore& out) {
    grid(p.w, p.h, [&](uint2 g) { wr_k_fill(p, &out, g); });
}
void k_resolve(const WrResolveParams& p, const float* num, const float* den, float* out) {
    grid(p.ow, p.h, [&](uint2 g) { wr_k_resolve(p, num, den, out, g); });
}
void k_acc_out(const WrFlipParams& p, float* out, TexStore& acc) {
    grid(p.w, p.h, [&](uint2 g) { wr_k_acc_out(p, out, &acc, g); });
}
void k_quad(const WrPlaneParams& p, float* out, TexStore& raw) {
    grid(p.w, p.h, [&](uint2 g) { wr_k_quad(p, out, &raw, g); });
}
void k_conv_v(const WrPlaneParams& p, const float* in, float* out) {
    grid(p.w, p.h, [&](uint2 g) { wr_k_conv_v(p, in, out, g); });
}
void k_conv_h(const WrPlaneParams& p, const float* in, float* out) {
    grid(p.w, p.h, [&](uint2 g) { wr_k_conv_h(p, in, out, g); });
}
void k_halve(const WrPlaneParams& p, const float* src, float* dst) {
    grid(p.ow, p.oh, [&](uint2 g) { wr_k_halve(p, src, dst, g); });
}
void k_grad(const WrPlaneParams& p, const float* im, float* gx, float* gy) {
    grid(p.w, p.h, [&](uint2 g) { wr_k_grad(p, im, gx, gy, g); });
}
void k_tensor(const WrTileParams& p, const float* gx, const float* gy, float* sxx, float* sxy, float* syy) {
    grid(p.cols, p.rows, [&](uint2 g) { wr_k_tensor(p, gx, gy, sxx, sxy, syy, g); });
}
void k_bm(const WrTileParams& p, const float* ref, const float* mov, const float* idx, const float* idy, float* odx,
          float* ody) {
    grid(p.cols, p.rows, [&](uint2 g) { wr_k_bm(p, ref, mov, idx, idy, odx, ody, g); });
}
void k_ica(const WrTileParams& p, const float* ref, const float* gx, const float* gy, const float* sxx, const float* sxy,
           const float* syy, const float* mov, const float* idx, const float* idy, float* odx, float* ody) {
    grid(p.cols, p.rows, [&](uint2 g) { wr_k_ica(p, ref, gx, gy, sxx, sxy, syy, mov, idx, idy, odx, ody, g); });
}
void k_transfer(const WrTransferParams& p, const float* sdx, const float* sdy, const float* ref, const float* mov,
                float* odx, float* ody) {
    grid(p.cols, p.rows, [&](uint2 g) { wr_k_transfer(p, sdx, sdy, ref, mov, odx, ody, g); });
}
void k_median(const WrMedianParams& p, const float* idx, const float* idy, float* odx, float* ody) {
    grid(p.w, p.h, [&](uint2 g) { wr_k_median(p, idx, idy, odx, ody, g); });
}
void k_flowtex(const WrPlaneParams& p, const float* mu, const float* mv, TexStore& out) {
    grid(p.w, p.h, [&](uint2 g) { wr_k_flowtex(p, mu, mv, &out, g); });
}

void k_sabre_guide(const WrSabreParams& p, TexStore& raw, TexStore& lut, TexStore& out) {
    grid(p.gw, p.gh, [&](uint2 g) { wr_k_sabre_guide(p, &raw, &lut, &out, g); });
}
void k_sabre_base(const WrSabreParams& p, TexStore& guide, TexStore& out) {
    grid(p.gw, p.gh, [&](uint2 g) { wr_k_sabre_base(p, &guide, &out, g); });
}
void k_sabre_reject(const WrSabreParams& p, const float* grey_ref, const float* gn, const float* warped,
                    TexStore& base, TexStore& alt, TexStore& flow, TexStore& unb, TexStore& lut, TexStore& out) {
    grid(p.gw, p.gh,
         [&](uint2 g) { wr_k_sabre_reject(p, grey_ref, gn, warped, &base, &alt, &flow, &unb, &lut, &out, g); });
}
void k_es_ref(const WrSabreParams& p, const float* grey, float* gn) {
    grid(p.gw, p.gh, [&](uint2 g) { wr_k_es_ref(p, grey, gn, g); });
}
void k_es_warp(const WrSabreParams& p, const float* mov, const float* fdx, const float* fdy, float* warped,
               TexStore& flow) {
    grid(p.gw, p.gh, [&](uint2 g) { wr_k_es_warp(p, mov, fdx, fdy, warped, &flow, g); });
}
void k_sabre_dilate(const WrSabreParams& p, TexStore& rej, TexStore& out, TexStore& acc) {
    grid(p.gw, p.gh, [&](uint2 g) { wr_k_sabre_dilate(p, &rej, &out, &acc, g); });
}

}  // namespace mshim
