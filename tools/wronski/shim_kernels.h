// The Metal kernels of core/wronski/WronskiKernels.metal run on the CPU through msl_shim
// (shim_kernels.cpp compiles the .metal source as C++); one call = one dispatch over its grid, with the
// same arguments as the kernel (parameters, then buffers, then textures).
#pragma once

#include "msl_shim/shim_tex.h"

struct WrGuideParams;
struct WrRejectParams;
struct WrPrecisionParams;
struct WrFusionParams;
struct WrUnpackParams;
struct WrPlaneParams;
struct WrTileParams;
struct WrTransferParams;
struct WrMedianParams;
struct WrFillParams;
struct WrResolveParams;
struct WrFlipParams;
struct WrSabreParams;

namespace mshim {

void k_guide(const WrGuideParams& p, TexStore& raw, TexStore& out);
void k_blur(const WrGuideParams& p, TexStore& stats, TexStore& out);
void k_reject(const WrRejectParams& p, TexStore& ref_stats, TexStore& mov_stats, TexStore& flow, TexStore& noise_lut,
              TexStore& out, TexStore& unblocker);
void k_min5_acc(const WrPlaneParams& p, TexStore& src, TexStore& out, TexStore& accumulated);
void k_prec(const WrPrecisionParams& p, TexStore& raw, TexStore& noise_lut, TexStore& out);
void k_fusion(const WrFusionParams& p, float* num, float* den, TexStore& raw, TexStore& flow, TexStore& precision,
              TexStore& robustness, TexStore& accumulated);
void k_unpack(const WrUnpackParams& p, const float* src, TexStore& raw);
void k_fill(const WrFillParams& p, TexStore& out);
void k_resolve(const WrResolveParams& p, const float* num, const float* den, float* out);
void k_acc_out(const WrFlipParams& p, float* out, TexStore& acc);
void k_quad(const WrPlaneParams& p, float* out, TexStore& raw);
void k_conv_v(const WrPlaneParams& p, const float* in, float* out);
void k_conv_h(const WrPlaneParams& p, const float* in, float* out);
void k_halve(const WrPlaneParams& p, const float* src, float* dst);
void k_grad(const WrPlaneParams& p, const float* im, float* gx, float* gy);
void k_tensor(const WrTileParams& p, const float* gx, const float* gy, float* sxx, float* sxy, float* syy);
void k_bm(const WrTileParams& p, const float* ref, const float* mov, const float* idx, const float* idy, float* odx,
          float* ody);
void k_ica(const WrTileParams& p, const float* ref, const float* gx, const float* gy, const float* sxx, const float* sxy,
           const float* syy, const float* mov, const float* idx, const float* idy, float* odx, float* ody);
void k_transfer(const WrTransferParams& p, const float* sdx, const float* sdy, const float* ref, const float* mov,
                float* odx, float* ody);
void k_median(const WrMedianParams& p, const float* idx, const float* idy, float* odx, float* ody);
void k_flowtex(const WrPlaneParams& p, const float* mu, const float* mv, TexStore& out);
void k_sabre_guide(const WrSabreParams& p, TexStore& raw, TexStore& lut, TexStore& out);
void k_sabre_base(const WrSabreParams& p, TexStore& guide, TexStore& out);
void k_sabre_reject(const WrSabreParams& p, const float* grey_ref, const float* gn, const float* warped,
                    TexStore& base, TexStore& alt, TexStore& flow, TexStore& unb, TexStore& lut, TexStore& out);
void k_es_ref(const WrSabreParams& p, const float* grey, float* gn);
void k_es_warp(const WrSabreParams& p, const float* mov, const float* fdx, const float* fdy, float* warped,
               TexStore& flow);
void k_sabre_dilate(const WrSabreParams& p, TexStore& rej, TexStore& out, TexStore& acc);

}  // namespace mshim
