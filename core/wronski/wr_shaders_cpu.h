// CPU twin of the Metal shaders (core/wronski/WronskiKernels.metal): runs wr_shaders_shared.h on
// plain memory with emulated texture sampling (bilinear / nearest, clamp-to-edge, texel centres at
// +0.5). Used on the PC for parity against the reference and as the fallback when Metal is absent.
#pragma once

#include "wr_prep.h"
#include "wr_shaders_shared.h"
#include "wr_sabre_shared.h"

namespace wr {

struct Tex4 {  // RGBA float texture, row-major
    int w = 0, h = 0;
    std::vector<float> d;
    Tex4() = default;
    Tex4(int w_, int h_) : w(w_), h(h_), d((size_t)w_ * h_ * 4, 0.f) {}
    WrV4 at(int x, int y) const {
        const float* p = &d[((size_t)y * w + x) * 4];
        WrV4 r = {p[0], p[1], p[2], p[3]};
        return r;
    }
    void set(int x, int y, WrV4 v) {
        float* p = &d[((size_t)y * w + x) * 4];
        p[0] = v.x; p[1] = v.y; p[2] = v.z; p[3] = v.w;
    }
};

// The shader-side mapping of a flow texture (wr_shaders_shared.h).
inline WrFlowMap flow_map(const FlowTex& f) {
    WrFlowMap m = {f.mode, f.guide_w, f.guide_h, f.w, f.h, f.flip_x, f.flip_y,
                   f.scale_u, f.scale_v, f.offset_u, f.offset_v};
    return m;
}

// noise_lut.py: (2, points, 4) texture + uv mapping.
struct NoiseLut {
    Tex4 tex;
    float offset_u = 0, offset_v = 0, scale_u = 1, scale_v = 1;
};
NoiseLut make_noise_lut(const float* texture_2_points_4, int points);
NoiseLut zero_noise_lut();

Tex4 compute_local_stats(const Plane& raw, float k_green_diff_impact);
Tex4 blur_local_stats(const Tex4& stats, int filter);
// unblocker: the score grid of the reference (unblocker.py, wr_prep.h UnblockerGrid).
Plane rejection_coeff(const Tex4& ref_stats, const Tex4& mov_stats, const FlowTex& flow, const NoiseLut& lut,
                      int filter, bool noise_correction, float R_mult, float R_threshold, float M_th, float k_std,
                      float R_boost, const UnblockerGrid& unblocker, float unblocker_motion_threshold);
Plane min5x5(const Plane& r);
// 5x5min.slang min5x5AndAccumulate: the 5x5 minimum, also added to `accumulated` (same size).
Plane min5x5_accumulate(const Plane& r, Plane& accumulated);
Tex4 precision_matrices(const Plane& raw, const NoiseLut& lut, const WrPrecisionParams& params);

// SABRE 6.3 robustness (wr_sabre_shared.h). lut: the 10 x 1 SABRE noise LUT (wr_noise.h).
Tex4 sabre_guide(const Plane& rggb, const Tex4& lut, const WrSabreParams& p);
Tex4 sabre_base(const Tex4& guide);
// 8-bit 1 - weight per guide pixel (values k / 255). grey_ref / gn / warped: edge-shift planes (guide grid),
// required when p.es_enabled.
Plane sabre_reject(const Tex4& base, const Tex4& alt, const FlowTex& flow, const UnblockerGrid& unblocker,
                   const Tex4& lut, const WrSabreParams& p, const Plane* grey_ref = nullptr, const Plane* gn = nullptr,
                   const Plane* warped = nullptr);
// edge shift: normal gradient of the reference grey (once), the comparison grey warped by the tile flow
// (flow.pdx / pdy), and the edge-shift weights alone (debug)
Plane es_normal_grad(const Plane& grey_ref);
Plane es_warp(const Plane& grey_mov, const FlowTex& flow, const WrSabreParams& p);
Plane es_weights(const Plane& grey_ref, const Plane& gn, const Plane& warped, const WrSabreParams& p);
// dilated merge weight (k / 255), also added to `accumulated`
Plane sabre_dilate_accumulate(const Plane& rej, Plane& accumulated, float divisor = 3.0f);
// Adds one frame's contribution to output rows [band_y0, band_y0 + band_h) of num/den (3 floats per pixel).
// accumulated / is_reference / frame_t / boost: fusion.slang's reference fallback (accumulated is only
// read when is_reference).
void fusion_accumulate(const Plane& raw, const FlowTex& flow, const Tex4& precision, const Plane& robustness,
                       int out_w, int out_h, int band_y0, int band_h, float* num, float* den,
                       const Plane* accumulated = nullptr, bool is_reference = false, float frame_t = 4.f,
                       float reference_fallback_boost = 2.f);

}  // namespace wr
