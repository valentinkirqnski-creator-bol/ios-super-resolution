#pragma once
// Demosaiced-reference fallback (Config::ref_demosaic_fallback).
//
// Where every comparison frame is rejected, the merge output is the reference
// alone, and accumulate_ref builds each colour only from that colour's own Bayer
// sites in a 3x3 window: R and B come from 1-4 off-centre samples, so edges get
// colour fringes and zipper. With the toggle on, the reference is demosaiced once
// per burst (edge-directed, colour-difference interpolation with soft V/H and
// diagonal direction weighting) and the reference step of the merge blends its
// contribution toward the kernel-weighted demosaiced RGB, by how much of the
// pixel's merge weight the reference supplies alone. Pixels where comparison
// frames contributed keep the plain merge (bit-identical below the blend start).
#include "types.h"

#include <algorithm>
#include <cmath>

namespace hhsr {

// Full-resolution RGB (H x W x 3) in the same units as the input Bayer plane.
// Empty if the input is not a single-plane Bayer frame.
Image demosaic_ref_rgb(const Image& raw, const Config& cfg);

// Merge-side state, one burst at a time. merge.cpp reads it in accumulate_ref
// (CPU); on Apple the plane is uploaded as half RGB for the Metal ref merge.
void merge_set_ref_demosaic(Image&& rgb);
void merge_clear_ref_demosaic();
const Image* merge_ref_demosaic();

// Steered upscale (Config::ref_demosaic_steered): the steering kernel's precision matrix (raw pixels) from the
// merge kernel's precision (ixx, ixy, iyy) at the sample point. The merge kernel supplies the edge orientation (its
// largest-precision eigenvector = across the edge) and elongation rho (precision eigenvalue ratio, at most about
// k_stretch x k_shrink); the elongation is raised to kSteerGamma and capped at kSteerMaxRatio, and the shape keeps a
// unit determinant scaled by h: sigma_across = h / rho'^(1/4), sigma_along = h * rho'^(1/4). have_p false (isotropic
// merge kernel) or a degenerate matrix: a round kernel of sigma h. Shared by CPU (merge.cpp) and mirrored on Metal.
constexpr float kSteerGamma = 2.5f;      // merge elongation 3 -> 15.6
constexpr float kSteerMaxRatio = 16.f;   // precision ratio cap: sigma along / across <= 4
constexpr int   kSteerRadius = 3;        // 7x7 raw-pixel window
constexpr float kSteerRidge = 1e-3f;     // ridge on the slope / curvature terms, x the summed weight
inline void steer_shape(bool have_p, float ixx, float ixy, float iyy, float h,
                        float& qxx, float& qxy, float& qyy) {
    float rho = 1.f, c = 1.f, s = 0.f;
    if (have_p) {
        const float tr = ixx + iyy, det = ixx * iyy - ixy * ixy;
        if (tr > 0.f && det > 0.f && std::isfinite(tr) && std::isfinite(det)) {
            const float hd = 0.5f * (ixx - iyy);
            const float disc = std::sqrt(hd * hd + ixy * ixy);
            const float mu1 = 0.5f * tr + disc, mu2 = 0.5f * tr - disc;
            if (mu2 > 0.f) {
                rho = mu1 / mu2;
                const float th = 0.5f * std::atan2(2.f * ixy, ixx - iyy);
                c = std::cos(th);
                s = std::sin(th);
            }
        }
    }
    const float rp = std::min(std::pow(std::max(rho, 1.f), kSteerGamma), kSteerMaxRatio);
    const float q = std::sqrt(std::sqrt(rp));
    const float hh = std::max(h, 0.05f);
    const float sc = hh / q, sa = hh * q;
    const float pc = 1.f / (sc * sc), pa = 1.f / (sa * sa);   // across, along
    qxx = pc * c * c + pa * s * s;
    qyy = pc * s * s + pa * c * c;
    qxy = (pc - pa) * c * s;
}

// Blend weight from the reference's share of the pixel's total merge weight:
// smoothstep(lo, hi, share). Shared by CPU and (mirrored) Metal.
inline float ref_fallback_t(float share, float lo, float hi) {
    if (!(hi > lo)) return share >= lo ? 1.f : 0.f;
    float t = (share - lo) / (hi - lo);
    t = t < 0.f ? 0.f : (t > 1.f ? 1.f : t);
    return t * t * (3.f - 2.f * t);
}

}  // namespace hhsr
