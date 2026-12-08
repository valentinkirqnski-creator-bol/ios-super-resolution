// GCam 8.4 AE runner, our re-implementation: AE parameters from the blueline tuning, ComputeAeResults (0x2981948,
// re-exposure mode): shot TET range (0x2985a5c, 0x29858e8), ComputeInitialAeResult (0x29821b0: weight maps,
// RunAe short/long), safe underexposure (0x29830d0 / ComputeSafeUnderexposure 0x2a66398), FinalizeAe (0x29827b4).
// Constants are decoded from the shipped instructions / read from the library (addresses at each use).
//
// NIGHT SIGHT VARIANT (gcam84_repro/night): a copy of gcam84_repro/finish/src/f84_ae_run.cpp with the
// AeShotParams of an HDR+ Night Sight shot (n84_opts.h): ux_mode 4 -> max HDR ratio of the CaptureTuning lambda
// for kSeeInTheDark (0x2979b7c/0x2979b80, 17.94), relighting_expected false -> the TetToAvgLdrValue flag
// (s0_flag) clear, and FinalizeAe's night exposure adjustment (0x2982ba8 -> 0x299ca10) for ux_mode 4.
// With night_options().night == false it is the normal finishing unchanged.
#include "f84_ae_internal.h"
#include "f84_ae_core.h"
#include "f84_ae_ldr.h"
#include "f84_ae_run.h"
#include "n84_opts.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>

namespace f84 {
namespace ae {

namespace {
float bits_f(uint32_t u) { float f; std::memcpy(&f, &u, 4); return f; }
float movf(const Lib& lib, std::initializer_list<uint64_t> a) { return bits_f((uint32_t)lib.mov_seq(std::vector<uint64_t>(a))); }
float fmovf(const Lib& lib, uint64_t a) {
    float f = NAN;
    Lib::fmov_imm(lib.insn(a), f);
    return f;
}
inline float fmaxnm(float a, float b) {
    if (std::isnan(a)) return b;
    if (std::isnan(b)) return a;
    return a > b ? a : b;
}
inline float fminnm(float a, float b) {
    if (std::isnan(a)) return b;
    if (std::isnan(b)) return a;
    return a < b ? a : b;
}
inline float m_exp2f(float x) { return (float)std::exp2((double)x); }
inline float m_powf(float x, float y) { return (float)std::pow((double)x, (double)y); }
inline float m_cbrtf(float x) { return (float)std::cbrt((double)x); }
// FUN 0x2a673c0: clamp to [r0, r1] (NaN -> r0)
inline float clamp_range(float x, const float r[2]) { return r[0] <= x ? (x <= r[1] ? x : r[1]) : r[0]; }
// (l > p && p > 0) ? p : l   (fcmp l, p; fccmp p, #0, #4, gt; fcsel gt)
inline float portrait_or_long(float p, float l) { return (l > p && p > 0.0f) ? p : l; }

// Night exposure adjustment (0x299ca10, called by FinalizeAe for ux_mode 4).
//   EV boost v(lb): piecewise linear over the 11 (log brightness, stops) knots at 0xb0049c (std::map, upper_bound
//   lookup; clamped to the end values); lg' = clamp(lg * 2^v); R = max(lg / sh, max_hdr_ratio);
//   w = clamp((lg / sh - 1) / 9.3, 0, 1); sh' = (lg' / R) * w + sh * (1 - w); then blended with strength a
//   (a = s4 > 0 ? s4 : 1) and both clamped to the shot range.  Float ops in the shipped order.
void night_adjust(const Lib& lib, float* plg, float* psh, float lb, float mhr, const float range[2], float s4) {
    if (*plg < *psh) *psh = *plg;
    float key[11], val[11];
    for (int i = 0; i < 11; ++i) {
        key[i] = lib.at<float>(0xb0049c + 8 * i);
        val[i] = lib.at<float>(0xb0049c + 8 * i + 4);
    }
    const float sh0 = *psh, lg0 = *plg;
    const float one = 1.0f;
    const float r = lg0 / sh0;
    int ub = 0;                                   // upper_bound(lb): first key > lb
    while (ub < 11 && !(key[ub] > lb)) ++ub;
    float v;
    if (ub == 11) v = val[10];
    else if (ub == 0) v = val[0];
    else {
        const float t = (lb - key[ub - 1]) / (key[ub] - key[ub - 1]);
        v = val[ub] * t + val[ub - 1] * (one - t);
    }
    const float R = r > mhr ? r : mhr;
    float lg1 = clamp_range(lg0 * m_exp2f(v), range);
    *plg = lg1;
    const float k93 = movf(lib, {0x299cbb4, 0x299cbbc});          // 9.3
    const float tt = (r + -1.0f) / k93;
    float w = tt;
    if (tt > one) w = one;
    if (tt < 0.0f) w = 0.0f;
    float sh1 = (lg1 / R) * w + (*psh) * (one - w);
    *psh = sh1;
    const float m = lg1 < sh1 ? lg1 : sh1;
    const float a = s4 > 0.0f ? s4 : one;
    const float b = one - a;
    *psh = b * sh0 + a * m;
    *plg = b * lg0 + a * (*plg);
    *plg = clamp_range(*plg, range);
    *psh = clamp_range(*psh, range);
}
}  // namespace

// =============================================================================================================
bool ae_params_load(const Lib& lib, AeParams* p) {
    // GetTuning (blueline) writers of the Tuning fields
    p->tuning0 = movf(lib, {0x297720c, 0x2977210});            // Tuning+0x000 = 17.6108
    const float t104 = movf(lib, {0x2977264});                 // Tuning+0x104 = 26.5 (max post-capture gain)
    const float t108 = movf(lib, {0x2976908});                 // Tuning+0x108 = 26.5
    const float t10c = movf(lib, {0x2974340});                 // Tuning+0x10c = 102  (max overall gain)
    const float t150 = movf(lib, {0x2977260});                 // Tuning+0x150 = 200
    p->saturation[0] = lib.at<float>(0x366060);                // Tuning+0x2b8 (str d0 at 0x29744fc, d0 = [0x366060])
    p->saturation[1] = lib.at<float>(0x366064);                // Tuning+0x2bc = 1.67
    // AE params (0x2979a88)
    const float num = movf(lib, {0x2979aa4, 0x2979ab0});       // 10.974895
    const float eighth = fmovf(lib, 0x2979acc);                // 0.125
    const float k08 = movf(lib, {0x2979ac4, 0x2979ad0});       // 0.8
    p->device_min = ((num / p->tuning0) * eighth) * k08;
    p->device_max = t10c * t150;
    p->max_hdr_ratio = fmovf(lib, 0x2979b88);                  // 11.5 (0x2979b78: AE modes other than 4 / 5)
    if (night_options().night) {
        const NightOptions& no = night_options();
        // CaptureTuning max_hdr_ratio lambda (0x2979b78): ux 4 -> movz/movk 0x2979b7c/0x2979b80, ux 5 -> 0x2979b84/0x2979b8c
        if (no.ux_mode == 4) p->max_hdr_ratio = movf(lib, {0x2979b7c, 0x2979b80});        // 17.94
        else if (no.ux_mode == 5) p->max_hdr_ratio = movf(lib, {0x2979b84, 0x2979b8c});   // 9.3
        p->s0_flag = no.relighting;                            // AeShotParams+0x4d -> AvgLdrValueToTet w7 -> TetToAvgLdrValue
    }
    p->post_capture_gain[0] = t104;                            // runner +0x19c / +0x1a0 (selected by +0x182)
    p->post_capture_gain[1] = t108;
    p->max_overall_gain = t10c;
    p->safe_ue_headroom = movf(lib, {0x2ce5c84, 0x2ce5c88});   // 1.1 (static of 0x2ce6a3c)
    p->hdr_adj_offset = movf(lib, {0x2a66780, 0x2a66784});     // -0.32
    p->hdr_adj_scale = movf(lib, {0x2a66788, 0x2a6678c});      // 0.099999994
    p->highlight_min_ratio = fmovf(lib, 0x2982a18);            // 24
    p->raise_tol = movf(lib, {0x2985d84, 0x2985d88});          // 1.01 (log only)
    return p->tuning0 > 0 && p->device_min > 0 && p->device_max > 0 && p->max_hdr_ratio > 0 &&
           p->safe_ue_headroom > 0 && p->highlight_min_ratio > 0;
}

// =============================================================================================================
// shot TET range (0x2985a5c) for the re-exposure options (post-capture gain p1, max overall gain p2)
void shot_tet_range(const AeParams& P, const AeFrame& f, float* shot_min, float* shot_max) {
    const float dmin = P.device_min;
    const float tet = f.exposure_ms * f.gain;
    float smin = (dmin > tet) ? dmin : tet;                      // (tet < dmin || flag) -> dmin
    float e = f.exposure_ms;
    if (f.tb_exposure_ms > 0.0f || f.tb_factor > 1) {
        const float x = e / (float)f.tb_factor;
        const float s1 = f.tb_exposure_ms > 0.0f ? f.tb_exposure_ms : f.exposure_ms;   // s1 at the call
        const float c = m_cbrtf((x * x) * s1);                  // 0x2a66088
        e = c > x ? c : x;
    }
    const float p1 = P.post_capture_gain[P.use_post_capture_gain1 ? 1 : 0];
    float a = (e * f.gain) * p1;
    const float b = e * P.max_overall_gain;
    float smax = a < b ? a : b;
    if (smax < smin) smax = smin;                                // "Raising shot_max_tet ... shot_min_tet"
    if (smax < dmin) smax = dmin;                                // "... device_min_tet"
    *shot_min = smin;
    *shot_max = smax;
}

// =============================================================================================================
int count_blocks(int extent) {
    int v = extent + 15;
    if (v < 0) v = extent + 30;
    return v >> 4;
}

namespace {
inline int mirror_image(int i, int n) {
    const int p = 2 * n;
    int m = i % p;
    if (m < 0) m += p;
    return m < n ? m : p - 1 - m;
}
}  // namespace

void count_clipped_pixels_raw16(const uint16_t* raw, int w, int h, ptrdiff_t row_stride, int white, uint16_t* out,
                                int bw, int bh) {
    for (int c = 0; c < 4; ++c) {
        const int py = c >> 1, px = c & 1;
        const int pw = (w - px + 1) / 2, ph = (h - py + 1) / 2;
        for (int by = 0; by < bh; ++by)
            for (int bx = 0; bx < bw; ++bx) {
                int n = 0;
                for (int j = 0; j < 8; ++j) {
                    const int yy = 2 * mirror_image(by * 8 + j, ph) + py;
                    const uint16_t* row = raw + (ptrdiff_t)yy * row_stride;
                    for (int i = 0; i < 8; ++i) {
                        const int xx = 2 * mirror_image(bx * 8 + i, pw) + px;
                        n += (int)row[xx] >= white;
                    }
                }
                out[((size_t)c * bh + by) * bw + bx] = (uint16_t)n;
            }
    }
}

float safe_underexposure(const AeFrame& f) {
    const int w = f.raw_w, h = f.raw_h;
    const int bw = count_blocks(w), bh = count_blocks(h);
    std::vector<uint16_t> counts((size_t)bw * bh * 4);
    count_clipped_pixels_raw16(f.raw, w, h, f.raw_stride, f.white_level, counts.data(), bw, bh);
    uint8_t perm[4] = {0, 1, 2, 3};
    if (f.bayer == 4) { perm[0] = 2; perm[1] = 3; perm[2] = 0; perm[3] = 1; }
    else if (f.bayer == 3) { perm[0] = 1; perm[1] = 0; perm[2] = 3; perm[3] = 2; }
    else if (f.bayer == 2) { perm[0] = 3; perm[1] = 2; perm[2] = 1; perm[3] = 0; }
    static const float kOnes[2 * 2 * 4] = {1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1};
    const float* gm = f.gain_map ? f.gain_map : kOnes;
    const int gw = f.gain_map ? f.gm_w : 2, gh = f.gain_map ? f.gm_h : 2;
    const float sx = 16.0f / (float)w, sy = 16.0f / (float)h;
    float best = std::numeric_limits<float>::infinity();
    for (int c = 0; c < 4; ++c) {
        const int p = perm[c];
        const float g = f.wb[p];
        for (int by = 0; by < bh; ++by) {
            const float y0 = sy * (float)by;
            const float y1 = fminnm(sy + y0, 1.0f);
            for (int bx = 0; bx < bw; ++bx) {
                if (counts[((size_t)c * bh + by) * bw + bx] == 0) continue;
                const float x0 = sx * (float)bx;
                const float x1 = fminnm(sx + x0, 1.0f);
                const float a = gm_sample(gm, gw, gh, x0, y0, p);
                const float b = gm_sample(gm, gw, gh, x0, y1, p);
                const float cc = gm_sample(gm, gw, gh, x1, y0, p);
                const float d = gm_sample(gm, gw, gh, x1, y1, p);
                const float m0 = d < cc ? d : cc;
                const float m1 = b < a ? b : a;
                const float m = m0 < m1 ? m0 : m1;
                const float v = g * m;
                best = v < best ? v : best;
            }
        }
    }
    return fmaxnm(best, 1.0f);
}

// =============================================================================================================
bool compute_ae(const Lib& lib, const AeParams& P, const MeterInput& in, const AeFrame& f, float ae[26],
                AeTrace* tr) {
    // AeResults defaults (ComputeInitialAeResult 0x29821b0: 0x60 bytes from rodata + fmov -1, +0x60 = 1)
    {
        const uint64_t src[5] = {0x36bbf0, 0x368140, 0x36b7f0, 0x368a30, 0x367e50};
        for (int k = 0; k < 5; ++k)
            for (int j = 0; j < 4; ++j) ae[4 * k + j] = lib.at<float>(src[k] + 4 * j);
        for (int j = 20; j < 24; ++j) ae[j] = -1.0f;
        ae[24] = 1.0f;
        ae[25] = 0.0f;
    }
    SplitHdr s;
    if (!build_split_hdr(lib, in, &s)) return false;
    Training trn;
    if (!training_load(lib, &trn)) return false;
    std::vector<float> wm[2];
    for (int k = 0; k < 2; ++k)
        if (!weight_map(lib, k, s.w, s.h, &wm[k])) return false;
    // shot / device ranges
    float smin, smax;
    shot_tet_range(P, f, &smin, &smax);
    const float dmax = (smax <= P.device_max) ? P.device_max : smax;       // 0x29858e8
    const float range[2] = {P.device_min, dmax};
    // RunDualAe
    for (int k = 0; k < 2; ++k) {
        RunResult r;
        if (!run_ae_T(lib, k, P.tuning0, s, wm[k].data(), trn, &r)) return false;
        int ne = 0;
        r.tet = avg_ldr_value_to_tet(lib, r.T, r.log_brightness, r.resid, k, s, wm[k].data(), range, P.saturation,
                                     P.fine_search, P.s0_flag, &ne);
        float* o = ae + 7 * k;
        o[0] = r.tet;
        o[2] = r.ratio;
        o[3] = r.T;
        o[4] = r.max_sim;
        o[5] = r.log_brightness;
        o[6] = r.resid;
        if (tr) tr->n_evals[k] = ne;
    }
    ae[14] = ae[7] * ae[9];
    // safe underexposure (0x29830d0)
    {
        const float mn = ae[0] <= ae[7] ? ae[0] : ae[7];
        const float q = smin / mn;
        float su = 1.0f;
        if (P.safe_ue && q > 1.0f) su = safe_underexposure(f);
        ae[24] = su;
        const float hd = ae[24] * P.safe_ue_headroom;                        // 0x2ce6a3c
        const float t = smin / hd;
        smin = (t <= P.device_min) ? P.device_min : t;
    }
    const float hl = P.highlight ? ((ae[0] <= smin) ? smin : ae[0]) : 0.0f;
    const float srange[2] = {smin, smax};
    if (tr) {
        tr->shot_min = smin; tr->shot_max = smax; tr->device_max = dmax; tr->highlight_param = hl;
    }
    // FinalizeAe (0x29827b4)
    {
        float p = ae[14];
        const float l0 = ae[7];
        float cand = portrait_or_long(p, l0);
        cand = cand < ae[0] ? cand : ae[0];
        const float e = m_exp2f(P.ev_offset);
        float sh = clamp_range(e * cand, srange);
        float lg = clamp_range(e * l0, srange);
        dark_scores(lib, lg, s, wm[0].data(), P.saturation, &ae[22], &ae[23]);
        const float mhr = P.max_hdr_ratio;
        {   // 0x2a66754
            const float ratio = lg / sh;
            if (mhr < ratio) {
                float y = (ae[23] + P.hdr_adj_offset) / P.hdr_adj_scale;
                float yy = y <= 1.0f ? y : 1.0f;
                y = 0.0f <= y ? yy : 0.0f;
                const float x = ratio / mhr;
                const float up = m_powf(x, y);
                const float dn = m_powf(x, 1.0f - y);
                sh = sh * up;
                lg = lg / dn;
            }
        }
        if (p > 0.0f) p = p * (lg / l0);
        if (hl > 0.0f) {
            const float d = fmaxnm(mhr, P.highlight_min_ratio);
            float v = lg / d;
            v = v > hl ? v : hl;
            if (v < sh) sh = v;
        }
        // FinalizeAe 0x2982ad0..0x2982cc0: AE options +0x14/+0x18 are 0 (runner fields unset) -> the ux_mode
        // predicate 0x299e218 (ux 4, absl flag off) -> night exposure adjustment 0x299ca10; options +0x10 = -1
        // (blend strength <= 0 -> 1).
        if (night_options().night && night_options().ux_mode == 4) {
            const float old_lg = lg;
            night_adjust(lib, &lg, &sh, ae[5], mhr, srange, -1.0f);
            if (p > 0.0f) {
                p = p * (lg / old_lg);
                if (p < srange[0]) p = srange[0];
            }
        }
        ae[21] = tet_to_avg_ldr_value(lib, lg, ae[12], ae[13], s, 1, 1, wm[1].data(), P.saturation, P.s0_flag);
        const float m = portrait_or_long(p, lg);
        if (m < sh) sh = m;
        ae[1] = sh;
        ae[8] = lg;
        ae[15] = p;
    }
    return true;
}

}  // namespace ae
}  // namespace f84
