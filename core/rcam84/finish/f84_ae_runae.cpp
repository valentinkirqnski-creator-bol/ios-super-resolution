// RCam 8.4 RunAe (ae.cc 0x2983ac4) up to the target LDR value: query feature (HdrImageToWeightedAeSamples +
// histogram features), kNN over the AE training exemplars within a log-brightness window (binary search on the
// sorted exemplars), similarity-weighted mean of their T values, and for the long exposure the exemplar
// "ratio" factor and the histogram residual.  Our re-implementation; constants from the library.
#include "f84_ae_core.h"

#include <algorithm>
#include <cmath>
#include <cstring>

namespace f84 {
namespace ae {

namespace {
float movf(const Lib& lib, uint64_t a, uint64_t b) {
    const uint32_t u = (uint32_t)lib.mov_seq({a, b});
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}
float fmaxnm_(float a, float b) {   // AArch64 fmaxnm (NaN operand -> the other)
    if (std::isnan(a)) return b;
    if (std::isnan(b)) return a;
    if (a == 0.0f && b == 0.0f) return std::signbit(a) ? b : a;
    return a > b ? a : b;
}
}  // namespace

bool run_ae_T(const Lib& lib, int which, float tet_scale, const SplitHdr& s, const float* wmap, const Training& tr,
              RunResult* r, Feature* feat_out) {
    const Consts* K = consts(lib);
    if (!K || which < 0 || which > 1) return false;
    const bool lng = which == 1;
    // output defaults (0x36bbf0 {0, 0, 0, -1}, 0x364810 {-1, -999}, -1)
    *r = RunResult();
    r->tet = 0; r->ratio = 0; r->T = -1.0f; r->max_sim = -1.0f; r->log_brightness = -999.0f; r->resid = -1.0f;
    // weights of the kept exemplars: w = max(b + (a / (max_sim + 0.001)) * sim, 0)^2
    const float wa = lng ? 2.0f : movf(lib, 0x2983b7c, 0x2983b80);    // 1.6129032 (short)
    const float wb = lng ? -1.0f : movf(lib, 0x2983b84, 0x2983b94);   // -0.61290324 (short)
    const float eps = movf(lib, 0x29844ec, 0x29844f0);                 // 0.001
    Feature f;
    std::memset(&f, 0, sizeof(f));
    f.fraction_clipped = -1.0f;
    WHist H[3];
    if (!weighted_samples(lib, tet_scale, s, wmap, H, &f.mean_log, &f.log_brightness)) return false;
    hist_features(lib, H, f.hist);
    f.fraction_clipped = s.fraction_clipped;
    f.flag = s.has_faces;
    r->log_brightness = f.log_brightness;
    if (feat_out) *feat_out = f;
    const TrainingMode& M = tr.mode[which];
    float T = 128.0f, ratio = 0.0f;
    float max_pos = 0.0f;
    if (M.count == 0) {
        T = 128.0f;   // "No AE training examples; using default T value"
    } else {
        // exemplars with |lb - query lb| inside the window: [lower_bound(lb - win), upper_bound(lb + win))
        const float win = K->run_lb_win[which];
        const float lo_key = f.log_brightness - win, hi_key = win + f.log_brightness;
        int lo = 0, n = M.count;
        while (n != 0) {   // first i with !(lo_key <= inst[i].lb)  ... RCam: keeps left half when lo_key <= mid.lb
            const int half = n >> 1;
            if (lo_key <= M.inst[lo + half].log_brightness) {
                n = half;
            } else {
                lo = lo + half + 1;
                n = n - half - 1;
            }
        }
        int hi = 0;
        n = M.count;
        while (n != 0) {
            const int half = n >> 1;
            if (M.inst[hi + half].log_brightness <= hi_key) {
                hi = hi + half + 1;
                n = n - half - 1;
            } else {
                n = half;
            }
        }
        const float rel = K->run_rel_thr[which];
        float max_all = 0.0f;
        std::vector<std::pair<int, float>> kept;
        for (int i = lo; i < hi; ++i) {
            if (M.tags) {
                int32_t tag;
                std::memcpy(&tag, M.tags + (size_t)i * 0x8c + 0x80, 4);
                if (tag == 0) continue;
            }
            const float sim = compare_exemplars(lib, f, M.inst[i], which);
            if (!(sim <= max_all)) max_all = sim;
            float base;
            if (M.inst[i].f14 <= 0.0f) {
                base = max_all;
            } else {
                if (!(sim <= max_pos)) max_pos = sim;
                base = (max_all <= max_pos) ? max_all : max_pos;
            }
            if (sim < rel * base) continue;
            kept.emplace_back(i, sim);
        }
        r->max_sim = max_all;
        if (max_all == 0.0f) {
            T = 128.0f;   // "No similar examples"
        } else {
            float sw = 0.0f, st = 0.0f;
            const float thr = rel * max_all;
            const float a_inv = wa * (1.0f / (max_all + eps));
            for (auto& e : kept) {
                if (e.second < thr) continue;
                float w = fmaxnm_(wb + a_inv * e.second, 0.0f);
                w = w * w;
                sw = sw + w;
                st = st + w * M.inst[e.first].T;
            }
            T = st * (1.0f / fmaxnm_(sw, eps));
        }
        if (0.0f < max_pos && lng) {
            float s26 = 0.0f, s33 = 0.0f, s36 = 0.0f;
            const float thr = rel * max_pos;
            const float a_inv = wa * (1.0f / (max_pos + eps));
            for (auto& e : kept) {
                const float f14 = M.inst[e.first].f14;
                if (!(f14 > 0.0f) || e.second < thr) continue;
                const float w = fmaxnm_(wb + a_inv * e.second, 0.0f);
                s26 = s26 + f14 * w;
                s33 = s33 + w * M.inst[e.first].T;
                s36 = s36 + w;
            }
            const float inv36 = 1.0f / fmaxnm_(s36, eps);
            const float f14m = s26 * inv36;
            const float p = (float)std::pow((double)((s33 * inv36) / T), (double)movf(lib, 0x29840c4, 0x29840d0));
            const float hi_c = movf(lib, 0x29840e0, 0x29840e8), lo_c = movf(lib, 0x29840e4, 0x29840ec);
            float c = (hi_c < p) ? lib.at<float>(0x36f538) : p;   // RCam selects the rodata 1.3 when above
            if (p < lo_c) c = lo_c;
            ratio = fmaxnm_(f14m * c, 1.0f);
        } else {
            ratio = lng ? movf(lib, 0x2984220, 0x2984224) : 0.0f;   // 1.16
        }
    }
    if (M.count == 0) ratio = 0.0f;
    r->T = T;
    r->ratio = ratio;
    r->resid = lng ? long_residual(lib, f) : -1.0f;
    return true;
}

}  // namespace ae
}  // namespace f84
