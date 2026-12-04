// alg6_84.h - "Robustness: Algorithm 6" (NOT Google's): the IPOL / Wronski et al. robustness (Lafenetre et al.,
// "Handheld Burst Super-Resolution Meets Multi-Exposure Satellite Imagery", Algorithm 6 ComputeRobustness), replacing
// the whole SABRE robustness (rejection, unblocker, dilate) of the GCam 8.4 engine. Our own code (the Monte Carlo
// noise curves are 88759c3's robustness.cpp port of fast_monte_carlo.py).
//
// What is kept from the 8.4 engine: its frames, flow (the same texel the merge fetches, + the pre-alignment model when
// on) and its per-frame normalisation: guide value = raw * gains[k][c] + blt[k][c] = (raw - black) * WB[c] * X0 / Xk
// / (white - black), i.e. GCam's white balance and exposure equalisation. The output replaces the dilated frame weight
// the merge (SABRE's or the Wronski merge) multiplies a frame by; it is at RAW resolution (W x H u8).
//
// Per comparison frame n, literally as printed:
//   G1, Gn          half-resolution 3-channel guides (R, mean of the two greens, B), linear, normalised as above
//   mu^, sigma^     3x3 local mean / variance of G1;  mu_p, sigma_p of Gn (population, clamped borders)
//   s(p)            per flow tile: M = max - min of the flow (raw px) over the 3x3 tile neighbourhood, per axis;
//                   sqrt(Mx^2 + My^2) > Mt -> s1, else s2
//   per raw pixel   sigma_p, mu_p: Dodgson x2 approximating-quadratic upsample + warp by the flow (out of frame -> R 0);
//                   mu^ upsampled at the pixel itself; d_p = |mu_p - mu^|;
//                   sigma^2 = sum_c max(sigma_t(mu_p)^2, sigma_p^2);  d^2 = sum_c (d_p^2 / (d_p^2 + d_t(mu_p)^2))^2 d_p^2
//                   R = clamp(s * exp(-d^2 / sigma^2) - t, 0, 1)
//   r               5 x 5 local min of R (raw resolution)
// Noise curves sigma_t, d_t: Monte Carlo (fast_monte_carlo.py, 88759c3's seeded NumPy MT19937) on the DNG NoiseProfile
// (S, O), per guide channel in the guide's units: alpha_c = G_c S w_c, beta_c = G_c^2 O w_c with G_c the reference
// frame's white-balance gain of that channel and w_c = 1/2 for the averaged green (1 for R, B).
#pragma once
#include <cstdint>
#include <string>
#include <vector>

namespace alg6_84 {

struct Params {
    float t = 0.12f;    // 88759c3 r_t
    float s1 = 2.0f;    // strict (irregular flow)
    float s2 = 12.0f;   // permissive
    float Mt = 0.8f;    // raw px
};

struct Shot {
    int W = 0, H = 0;          // raw size (even)
    int swz = 0;               // the engine's Bayer swizzle: texture quad (TL, TR, BL, BR) -> uniform order R, G, G, B
    float noise_s = 0.f, noise_o = 0.f;   // DNG NoiseProfile of the base frame (normalised units)
    float wb[4] = {1, 1, 1, 1};           // reference frame's white-balance gains, uniform order R, G, G, B
    int tw = 0, th = 0;        // flow texture size
    int threads = 0;           // 0 = min(hardware, 6)
};

struct FrameIn {
    const uint16_t *raw = nullptr;        // W x H
    float gains[4] = {0, 0, 0, 0}, blt[4] = {0, 0, 0, 0};   // the engine's per-frame normalisation (uniform order)
    const uint16_t *flow = nullptr;       // tw x th x 4 fp16 (uv), the engine's flow texture of this frame
    float fso[4] = {0, 0, 0, 0};          // flow_scale_offset of this frame (the merge's texel fetch)
    bool pre_on = false;
    float pre[6] = {0, 0, 0, 0, 0, 0};    // pre-alignment model in uv (as the merge adds it)
    const float *tcx = nullptr, *tcy = nullptr;   // fragment coordinate of raw column x / row y (W / H entries)
};

struct FrameStats {
    double mean_r = 0.0;        // mean output weight
    double frac_s1 = 0.0;       // fraction of flow tiles on the strict prior
    double frac_oob = 0.0;      // fraction of raw pixels warped out of the frame
};

class Robustness {
public:
    // reference frame: guide + local mean; the three noise curves (cached across shots by (alpha, beta))
    bool begin(const Shot &shot, const Params &prm, const uint16_t *raw0, const float gains0[4], const float blt0[4],
               std::string *why);
    // comparison frame: r (W x H, u8 = round(255 r)) into out
    bool frame(const FrameIn &in, uint8_t *out, FrameStats *st, std::string *why);
    void release();
    // the noise curve values used for channel c (0 R, 1 G, 2 B) at bin i (0..1000), for reports / tests
    float sigma_t(int c, int i) const;
    float d_t(int c, int i) const;

private:
    Shot S_;
    Params P_;
    int GW_ = 0, GH_ = 0;
    std::vector<float> ref_mean_;                  // GW x GH x 3
    std::vector<float> std_c_[3], diff_c_[3];      // 1001 each
};

}  // namespace alg6_84
