// Own clean-room C++ of the RCam 9.8 MFM merge (started from core/rcam84/mfm; the 9.8 changes are noted inline).
// select98.cpp - see select98.h.
// Build: -std=c++17 -O2 -ffp-contract=off (no fused multiply-add anywhere: every float op is rounded on its own).
#include "select98.h"
#include "tuning98.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>
// Bit-exactness: IEEE float / double, no contraction of a*b+c (PC: -ffp-contract=off; Xcode: these pragmas).
#if defined(__clang__)
#pragma clang fp contract(off)
#pragma STDC FP_CONTRACT OFF
#endif

namespace rcam98 {
namespace select {

// ================================================================================================ tuning
Tuning default_select98_tuning() {
    using namespace rcam98::tune;
    Tuning t;
    for (int i = 0; i < 4; ++i) t.center_rect[i] = kSelCenterRect[i];
    t.blur_exposure_ms = kSelBlurExposureMs;
    t.interval_lo = kSelIntervalLo; t.interval_hi = kSelIntervalHi;
    t.score_half = kSelScoreHalf; t.blur_floor = kSelBlurFloor; t.blur_exponent = kSelBlurExponent;
    t.temporal_slope = kSelTemporalSlope; t.temporal_scale = kSelTemporalScale;
    t.temporal_floor = kSelTemporalFloor; t.temporal_one = kSelTemporalOne;
    t.ns_to_ms = kSelNsToMs; t.time_norm_ms = kSelTimeNormMs; t.time_one = kSelTimeOne; t.time_div = kSelTimeDiv;
    t.zsl_ns_per_ms = kSelZslNsPerMs; t.zsl_half = kSelZslHalf; t.zsl_ms_per_ns = kSelZslMsPerNs;
    t.zsl_reference_window_ns = kSelZslReferenceWindowNs;
    for (int m = 0; m < 4; ++m) { t.keep_count[m] = kSelKeepCount[m]; t.tet_factor[m] = kSelTetFactor[m]; }
    t.night_ux_mode = kSelNightUxMode; t.mfm_min_valid = kSelMfmMinValid; t.mfm_min_valid_night = kSelMfmMinValidNight;
    t.spatial_rgb_zoom = kSelSpatialRgbZoom;
    for (int i = 0; i < 3; ++i) { t.close_table_key[i] = kSelCloseKey[i]; t.close_table_val[i] = kSelCloseVal[i]; }
    t.close_ms_to_ns = kSelCloseMsToNs;
    t.ok = true;
    return t;
}

const char* drop_reason_name(DropReason r) {
    switch (r) {
        case DropReason::kTetMismatch: return "tet_mismatch";
        case DropReason::kFlashMismatch: return "flash_mismatch";
        case DropReason::kExcess: return "excess_lowest_score";
        default: return "none";
    }
}

// ================================================================================================ helpers
namespace {

inline float tet_of(float e, float a, float d) {
    float x = e * a;
    return x * d;
}
inline float actual_tet(const Frame& f) { return tet_of(f.exposure_ms, f.analog_gain, f.digital_gain); }
inline float requested_tet(const Frame& f) {
    if (f.requested_exposure_ms < 0) return actual_tet(f);
    return tet_of(f.requested_exposure_ms, f.requested_analog_gain < 0 ? f.analog_gain : f.requested_analog_gain,
                  f.requested_digital_gain < 0 ? f.digital_gain : f.requested_digital_gain);
}
inline bool has_data(const Frame& f) { return f.raw != nullptr && f.width > 0 && f.height > 0; }
inline float fmaxnm(float a, float b) { return std::fmax(a, b); }   // IEEE maxNum (NaN loses), as FMAXNM
inline float fminnm(float a, float b) { return std::fmin(a, b); }
// FCVTAS: float -> int64, round to nearest, ties away from zero, saturating, NaN -> 0
inline int64_t fcvtas(double v) {
    if (std::isnan(v)) return 0;
    if (v >= 9.2233720368547758e18) return std::numeric_limits<int64_t>::max();
    if (v <= -9.2233720368547758e18) return std::numeric_limits<int64_t>::min();
    return (int64_t)std::round(v);
}
// green CFA positions (readout order index) per bayer pattern
inline void green_pair(int bayer, int* a, int* b) {
    if (bayer == 3 || bayer == 4) { *a = 0; *b = 3; }   // GRBG, GBRG
    else { *a = 1; *b = 2; }                            // RGGB, BGGR (and default)
}
// Two-green average of the black levels, in RCam's operand order.
inline float green_black(const Frame& f, int bayer) {
    const float* b = f.black;
    float p, q;
    if (bayer == 4) { p = b[0]; q = b[3]; }
    else if (bayer == 3) { p = b[3]; q = b[0]; }
    else if (bayer == 2) { p = b[1]; q = b[2]; }
    else { p = b[2]; q = b[1]; }
    return (p + q) * 0.5f;
}

}  // namespace

// ================================================================================================ sharpness
Sharpness measure_sharpness(const Frame& f, const Shot& shot, const Rect& req, float max_tet, const Tuning& t) {
    Sharpness r;
    if (!has_data(f)) return r;
    const int W = f.width, H = f.height;
    // default window: centre of the frame (normalised rect * size, rounded half away from zero)
    Rect c;
    c.x0 = (int)fcvtas(t.center_rect[0] * (float)W);
    c.x1 = (int)fcvtas(t.center_rect[1] * (float)W);
    c.y0 = (int)fcvtas(t.center_rect[2] * (float)H);
    c.y1 = (int)fcvtas(t.center_rect[3] * (float)H);
    // requested rect clipped to the default window; empty -> the default window
    Rect m;
    m.x0 = std::max(req.x0, c.x0);
    m.x1 = std::min(req.x1, c.x1);
    m.y0 = std::max(req.y0, c.y0);
    m.y1 = std::min(req.y1, c.y1);
    if (!(m.x0 <= m.x1 && m.y0 <= m.y1)) m = Rect{0, 0, 0, 0};
    if (!(m.x1 > m.x0 && m.y1 > m.y0)) m = c;
    const int xa = m.x0 & ~3, xb = m.x1 & ~3;
    const int width = xb - xa;
    if (width <= 0) return r;
    const int ya = m.y0 & ~1, rows = (m.y1 & ~1) - ya;
    if (rows <= 0) return r;
    const int area_c = (c.x1 - c.x0) * (c.y1 - c.y0);
    const int area_m = (m.x1 - m.x0) * (m.y1 - m.y0);
    const int step = (area_c < 2 * area_m) ? 4 : 2;
    const int tasks = rows / step;
    const int white = shot.white_level;
    const float black = green_black(f, shot.bayer);
    const float range = (float)white - black;
    const float tet = actual_tet(f);
    float thr_f = range * tet;
    thr_f = thr_f / max_tet;
    thr_f = black + thr_f;
    int thr = (int)fcvtas(thr_f);
    if (!(white > thr)) thr = white;
    const uint16_t thr16 = (uint16_t)thr;
    const int odd = (shot.bayer == 1 || shot.bayer == 2) ? 1 : 0;   // green at odd columns of even rows
    uint64_t sq = 0, sum = 0;
    int32_t n_unclipped = 0, n_white = 0, n_total = 0;
    for (int k = 0; k < tasks; ++k) {
        const int y = ya + step * k;
        if (y + 1 >= H) break;
        const uint16_t* p0 = f.raw + (ptrdiff_t)y * f.stride + xa;
        const uint16_t* p1 = p0 + f.stride;
        int cnt = 0, unc = 0, wht = 0;
        for (int x = 2 - odd; x < width - 2; x += 2) {
            const uint32_t g0 = p0[x], gl = p1[x - 1], gr = p1[x + 1];
            uint16_t mx = (uint16_t)std::max(gl, g0);
            mx = (uint16_t)std::max<uint32_t>(gr, mx);
            const int smx = (int16_t)mx;
            ++cnt;
            if (smx == white) ++wht;
            uint32_t a = gl, b = g0, cc = gr;
            if (smx < (int)thr16) ++unc;
            else a = b = cc = 0;
            const uint32_t d1 = a - b, d2 = cc - b;
            sq += (uint32_t)(d2 * d2 + d1 * d1);
            sum += (uint32_t)(a + cc + b * 2u);
        }
        n_total += cnt * 4;
        n_unclipped += unc * 4;
        n_white += wht * 4;
    }
    // noise variance at the mean green level (two-green average of the per-CFA DNG model)
    int ga, gb;
    green_pair(shot.bayer, &ga, &gb);
    const float S = (f.noise_shot[ga] + f.noise_shot[gb]) * 0.5f;
    const float O = (f.noise_read[ga] + f.noise_read[gb]) * 0.5f;
    float mean = (float)(int64_t)sum / (float)n_unclipped;
    float xn = (mean - black) / range;
    float var = S * xn;
    var = var + O;
    if (n_white == n_total) {
        r.status = 2;
        return r;
    }
    if (sum == 0) {
        r.status = 3;
        return r;
    }
    const float tet2 = tet * tet;
    const float vu = var * (float)n_unclipped;
    r.saturated_fraction = (float)n_white / (float)n_total;
    r.sqr_gradient = ((float)(int64_t)sq / tet2) / (float)n_unclipped;
    float nt = range * vu;
    nt = range * nt;
    nt = nt / tet2;
    r.noise_term = nt / (float)n_unclipped;
    // gyro motion blur: only above blur_exposure_ms, from gyro samples a DNG burst does not have -> 0
    r.motion_blur_px = 0.0f;
    r.status = 1;
    return r;
}

// ================================================================================================ scores
std::vector<float> sharpness_scores(const std::vector<Sharpness>& m, const Tuning& t) {
    const size_t n = m.size();
    std::vector<float> score(n, std::numeric_limits<float>::quiet_NaN());
    std::vector<float> lo(n, 0), hi(n, 0);
    bool all_noise_below = true, all_have_blur = true;
    for (size_t i = 0; i < n; ++i) {
        if (m[i].status != 1) continue;
        const float s = m[i].sqr_gradient, nz = m[i].noise_term;
        all_noise_below = all_noise_below && (nz <= s);
        all_have_blur = all_have_blur && (m[i].motion_blur_px != 0.0f);
        float a = nz * t.interval_lo;
        float b = nz * t.interval_hi;
        lo[i] = s + a;
        hi[i] = s + b;
    }
    auto consensus = [&](size_t i) {
        // average centre of all intervals that overlap interval i (i included), in frame order
        float acc = 0.0f;
        int cnt = 0;
        for (size_t j = 0; j < n; ++j) {
            if (m[j].status != 1) continue;
            if (lo[i] < hi[i] && lo[j] < hi[i] && lo[j] < hi[j] && lo[i] < hi[j]) {
                acc = acc + (lo[j] + hi[j]);
                ++cnt;
            }
        }
        float v = acc * t.score_half;
        return v / (float)cnt;
    };
    for (size_t i = 0; i < n; ++i) {
        if (m[i].status == 0) continue;           // not measured: no entry
        if (m[i].status != 1) { score[i] = 0.0f; continue; }
        float s;
        if (all_have_blur && all_noise_below) {
            s = consensus(i);
            const float p = std::pow(fmaxnm(m[i].motion_blur_px, t.blur_floor), t.blur_exponent);
            s = s * p;
        } else if (all_noise_below) {
            s = consensus(i);
        } else if (all_have_blur) {
            s = std::pow(fmaxnm(m[i].motion_blur_px, t.blur_floor), t.blur_exponent);
        } else {
            s = m[i].sqr_gradient;
        }
        score[i] = s;
    }
    return score;
}

// ================================================================================================ selection
namespace {

inline float temporal_weight(float offset, const Tuning& t) {
    float w = std::fabs(offset) * t.temporal_slope;
    w = w * t.temporal_scale;
    w = w + t.temporal_one;
    return fmaxnm(w, t.temporal_floor);
}

// Sharpness-and-saturation part of the objective for frame i (score 0 when none).
inline float sharp_part(size_t i, const std::vector<Sharpness>& m, const std::vector<float>& score) {
    float s = std::isnan(score[i]) ? 0.0f : score[i];
    if (m[i].status != 0) s = s * (1.0f - m[i].saturated_fraction);
    return s;
}

// max over the burst of the TET (requested exposure for non-ZSL, actual for ZSL), Shasta frames excluded
float burst_max_tet(const std::vector<Frame>& fr, bool zsl) {
    float mx = 0.0f;
    if (!zsl) {
        for (const Frame& f : fr) {
            if (f.request_type == 3) continue;
            const float v = requested_tet(f);
            if (mx < v) mx = v;
        }
        return mx;
    }
    float all = 0.0f, non_shasta = 0.0f;
    for (const Frame& f : fr) {
        if (!has_data(f)) continue;
        const float v = actual_tet(f);
        all = (v <= all) ? all : v;
        if (f.burst_frame_type != 3) non_shasta = (v <= non_shasta) ? non_shasta : v;
    }
    return (non_shasta > 0.0f) ? non_shasta : all;
}

int argmax_first(const std::vector<float>& obj, const std::vector<bool>& cand) {
    int best = -1;
    for (size_t i = 0; i < obj.size(); ++i) {
        if (!cand[i]) continue;
        if (best < 0 || obj[best] < obj[i]) best = (int)i;
    }
    return best;
}

}  // namespace

std::vector<Dropped> zsl_frame_drops(const std::vector<Frame>& frames, int base, int method, int keep,
                                     const std::vector<float>& score, const Tuning& t, std::vector<bool>* alive) {
    std::vector<Dropped> out;
    const size_t n = frames.size();
    if (base < 0 || base >= (int)n) return out;
    std::vector<bool>& a = *alive;
    // DiscardFramesWithTetMismatch: TET outside [base / f, base * f]
    const float base_tet = actual_tet(frames[base]);
    const float fac = (method >= 0 && method < 4) ? t.tet_factor[method] : 0.0f;
    const float hi_t = base_tet * fac;
    const float lo_t = base_tet * (1.0f / fac);
    for (size_t i = 0; i < n; ++i) {
        if (!a[i]) continue;
        const float v = actual_tet(frames[i]);
        if (v < lo_t) { a[i] = false; out.push_back({(int)i, DropReason::kTetMismatch}); continue; }
        if (v > hi_t) { a[i] = false; out.push_back({(int)i, DropReason::kTetMismatch}); }
    }
    // DiscardFramesWithFlashMismatch (skipped when the base frame's flash state is 2)
    const int bf = frames[base].flash;
    if (bf != 2)
        for (size_t i = 0; i < n; ++i)
            if (a[i] && frames[i].flash != bf) { a[i] = false; out.push_back({(int)i, DropReason::kFlashMismatch}); }
    // excess frames: weight = temporal_weight(|i - base|) * score, drop the lowest (first on ties), base and
    // Shasta frames excluded
    int valid = 0;
    for (size_t i = 0; i < n; ++i) valid += a[i] ? 1 : 0;
    int to_drop = valid - keep;
    if (to_drop < 1) return out;
    std::vector<float> w(n);
    for (size_t i = 0; i < n; ++i) {
        const float s = (i < score.size() && !std::isnan(score[i])) ? score[i] : 0.0f;
        const int d = (int)i - base >= 0 ? (int)i - base : base - (int)i;
        w[i] = temporal_weight((float)d, t) * s;
    }
    while (to_drop-- > 0) {
        int worst = -1;
        for (size_t i = 0; i < n; ++i) {
            if ((int)i == base || !a[i] || frames[i].burst_frame_type == 3) continue;
            if (worst < 0 || w[i] < w[worst]) worst = (int)i;
        }
        if (worst < 0) break;
        a[worst] = false;
        out.push_back({worst, DropReason::kExcess});
    }
    return out;
}

int64_t zsl_reference_ns(const std::vector<Frame>& frames, const Shot& shot, const Tuning& t) {
    const size_t n = frames.size();
    if (n == 0) return -1;
    // shutter press (down, else up) when some frame lies within the window around it
    const int64_t press = shot.shutter_press_down_ns >= 1 ? shot.shutter_press_down_ns : shot.shutter_press_up_ns;
    if (press > 0) {
        int64_t best = std::numeric_limits<int64_t>::max();
        for (size_t i = 0; i < n; ++i) {
            int64_t d = press - frames[i].timestamp_ns;
            if (d < 0) d = -d;
            best = std::min(best, d);
        }
        if (best < t.zsl_reference_window_ns) return press;
    }
    if (shot.zsl) {
        const int h = shot.zsl_base_frame_index_hint;
        if (h >= 0 && h < (int)n && has_data(frames[h])) return frames[h].timestamp_ns;
        int last = -1;
        for (size_t i = 0; i < n; ++i)
            if (has_data(frames[i]) && (last < 0 || frames[last].timestamp_ns < frames[i].timestamp_ns)) last = (int)i;
        if (last >= 0) return frames[last].timestamp_ns;
    }
    return frames[0].timestamp_ns;
}

std::vector<bool> zsl_candidates(const std::vector<Frame>& frames, const Shot& shot, const Tuning& t, int64_t ref) {
    const size_t n = frames.size();
    std::vector<bool> c(n);
    // required: valid data (and not blank, and usable as base per the frame tracker: assumed for a DNG burst)
    for (size_t i = 0; i < n; ++i) c[i] = has_data(frames[i]);
    // skippable filters, each ignored when it would leave no candidate
    auto apply = [&](const std::vector<bool>& keep) {
        std::vector<bool> nc(n);
        bool any = false;
        for (size_t i = 0; i < n; ++i) {
            nc[i] = c[i] && keep[i];
            any = any || nc[i];
        }
        if (any) c = nc;
    };
    std::vector<bool> k(n);
    for (size_t i = 0; i < n; ++i) k[i] = frames[i].burst_frame_type != 3;   // FrameIsNotShasta
    apply(k);
    if (shot.shutter_press_up_ns > 0) {                                     // FrameBeforeMaxTimestamp
        for (size_t i = 0; i < n; ++i) {
            double v = (double)shot.frame_readout_time_ms * 1000000.0;
            v = v + (double)frames[i].timestamp_ns;
            v = v + (double)frames[i].exposure_ms * 1000000.0;
            k[i] = v <= (double)shot.shutter_press_up_ns;
        }
        apply(k);
    }
    if (ref > 0) {                                                           // FrameIsCloseToRoughIndex
        // allowed deviation (ms) interpolated over the exposure time of the last valid non-Shasta frame
        // (valid frames sorted by (timestamp, frame); the latest one that is not a Shasta frame)
        float x = 0.0f;
        std::vector<std::pair<int64_t, size_t>> byts;
        for (size_t i = 0; i < n; ++i)
            if (has_data(frames[i])) byts.push_back({frames[i].timestamp_ns, i});
        std::sort(byts.begin(), byts.end());
        for (size_t k = byts.size(); k-- > 0;)
            if (frames[byts[k].second].burst_frame_type != 3) { x = frames[byts[k].second].exposure_ms; break; }
        float dev;
        const float* kx = t.close_table_key;
        const float* kv = t.close_table_val;
        int ub = 0;
        while (ub < 3 && !(kx[ub] > x)) ++ub;
        if (ub == 0) dev = kv[0];
        else if (ub == 3) dev = kv[2];
        else {
            const float f = (x - kx[ub - 1]) / (kx[ub] - kx[ub - 1]);
            const float a = kv[ub] * f;
            const float b = kv[ub - 1] * (t.temporal_one - f);
            dev = a + b;
        }
        const float lim = dev * t.close_ms_to_ns;
        for (size_t i = 0; i < n; ++i) {
            int64_t d = frames[i].timestamp_ns - ref;
            if (d < 0) d = -d;
            k[i] = lim > (float)d;
        }
        apply(k);
    }
    // lens stationary / focused / AE locked / face / PD filters: uniform for a DNG burst
    return c;
}

// merge-method chooser: 1 MFM, 2 spatial Bayer, 3 spatial RGB
int choose_merge_method(const Shot& shot, const Tuning& t) {
    int method = shot.merge_method_override;
    if (method == 4) {
        if (shot.allow_spatial_rgb) method = (shot.zoom_factor < t.spatial_rgb_zoom) ? 2 : 3;
        else if (shot.shasta_enabled && shot.shasta_force) method = 2;
        else method = shot.allow_mfm ? 1 : 2;
    }
    return method;
}

int choose_base_frame(const std::vector<Frame>& frames, const Shot& shot, const std::vector<Sharpness>& m,
                      const std::vector<float>& score, const Tuning& t, std::vector<float>* objective,
                      std::vector<bool>* candidate) {
    const size_t n = frames.size();
    std::vector<float> obj(n, std::numeric_limits<float>::quiet_NaN());
    std::vector<bool> cand(n, false);
    std::vector<bool> alive(n);
    for (size_t i = 0; i < n; ++i) alive[i] = has_data(frames[i]);
    int base = -1;
    if (n == 0) return -1;
    if (shot.base_frame_override_index >= 0 && shot.base_frame_override_index < (int)n &&
        alive[shot.base_frame_override_index]) {
        base = shot.base_frame_override_index;
    } else if (!shot.zsl) {
        // ChooseBaseFrameNonZsl: frames ranked by timestamp; offset of frame i = max(rank-order index stored at i,
        // time since the first frame scaled so the whole burst spans at most time_norm_ms)
        // The ordering predicate "ta >= 1 && ta < tb" is not a strict weak order when timestamps < 1 occur, so the
        // result depends on the algorithm: reproduce the stable sort RCam runs on short ranges (2 elements: one
        // conditional swap; up to 128: straight insertion sort that moves an element left while pred(elem, left)).
        std::vector<int> order(n);
        for (size_t i = 0; i < n; ++i) order[i] = (int)i;
        auto pred = [&](int a, int b) {
            const int64_t ta = frames[a].timestamp_ns, tb = frames[b].timestamp_ns;
            return ta >= 1 && ta < tb;
        };
        if (n == 2) {
            if (pred(order[1], order[0])) std::swap(order[0], order[1]);
        } else if (n <= 128) {
            for (size_t i = 1; i < n; ++i) {
                const int v = order[i];
                size_t j = i;
                while (j > 0 && pred(v, order[j - 1])) {
                    order[j] = order[j - 1];
                    --j;
                }
                order[j] = v;
            }
        } else {
            std::stable_sort(order.begin(), order.end(), pred);   // > 128 frames: not reproduced exactly
        }
        const int64_t first = frames[order[0]].timestamp_ns;
        int64_t last = first;
        for (size_t k = n; k-- > 0;)
            if (frames[order[k]].timestamp_ns >= 1) { last = frames[order[k]].timestamp_ns; break; }
        float span = (float)(last - first);
        span = span * t.ns_to_ms;
        float k = t.time_norm_ms / span;
        k = fminnm(k, t.time_one);
        k = k / t.time_div;
        std::vector<float> offs(n);
        for (size_t i = 0; i < n; ++i) {
            const float rank = (float)(uint64_t)order[i];
            float v = (float)(frames[i].timestamp_ns - first);
            v = v * t.ns_to_ms;
            v = k * v;
            offs[i] = (v > rank) ? v : rank;
        }
        // candidate filters: frame has valid data; frame has a valid (non-Shasta) request type. The face and PD
        // filters reject every frame of a DNG burst and are skippable, so they leave the set unchanged.
        for (size_t i = 0; i < n; ++i) cand[i] = alive[i] && frames[i].request_type != 3 && frames[i].request_type != 4;
        for (size_t i = 0; i < n; ++i) {
            if (!cand[i]) continue;
            obj[i] = sharp_part(i, m, score) * temporal_weight(offs[i], t);
        }
        base = argmax_first(obj, cand);
    } else {
        // ChooseBaseFrameZsl: candidates (see zsl_candidates), objective = score x (1 - clipped fraction) x
        // temporal weight of the mid-exposure time relative to the reference time, in frame intervals
        const int64_t ref = zsl_reference_ns(frames, shot, t);
        cand = zsl_candidates(frames, shot, t, ref);
        float interval = std::max(shot.frame_readout_time_ms, frames[0].exposure_ms) * 1000.0f;
        if (n >= 2) {
            int64_t lo = frames[0].timestamp_ns, hi = lo;
            int c = 0;
            for (size_t i = 1; i < n; ++i) {
                if (frames[i].burst_frame_type == 3) continue;
                ++c;
                lo = std::min(lo, frames[i].timestamp_ns);
                hi = std::max(hi, frames[i].timestamp_ns);
            }
            if (c > 0) interval = (float)(((double)(hi - lo) * t.zsl_ms_per_ns) / (double)c);
        }
        for (size_t i = 0; i < n; ++i) {
            if (!cand[i]) continue;
            double a = (double)shot.frame_readout_time_ms * t.zsl_half;
            double b = (double)frames[i].exposure_ms * t.zsl_half;
            a = a * t.zsl_ns_per_ms;
            b = b * t.zsl_ns_per_ms;
            a = a + (double)frames[i].timestamp_ns;
            a = a + b;
            const int64_t mid = fcvtas(a);
            double d = (double)(mid - ref) * t.zsl_ms_per_ns;
            d = d / (double)interval;
            obj[i] = sharp_part(i, m, score) * temporal_weight((float)d, t);
        }
        base = argmax_first(obj, cand);
    }

    if (objective) *objective = obj;
    if (candidate) *candidate = cand;
    return base;
}

Result select98(const std::vector<Frame>& frames, const Shot& shot, const Tuning& t) {
    Result r;
    const size_t n = frames.size();
    r.sharpness.assign(n, Sharpness());
    r.score.assign(n, std::numeric_limits<float>::quiet_NaN());
    r.objective.assign(n, std::numeric_limits<float>::quiet_NaN());
    r.candidate.assign(n, false);
    if (!t.ok) return r;
    if (n == 0) {   // the method chooser and the gate still run (0 valid frames)
        r.merge_method = choose_merge_method(shot, t);
        r.min_valid_frames = (shot.ux_mode == t.night_ux_mode) ? t.mfm_min_valid_night : t.mfm_min_valid;
        if (r.merge_method == 1 && shot.merge_method_override == 4) r.merge_method = 2;
        r.use_mfm = r.merge_method == 1;
        return r;
    }
    std::vector<bool> alive(n);
    for (size_t i = 0; i < n; ++i) alive[i] = has_data(frames[i]);
    Rect crop = shot.crop;
    if (crop.x0 < 0) crop = Rect{0, frames[0].width, 0, frames[0].height};

    // ---- 1. sharpness of every frame with data (non-ZSL: as each payload frame arrives, Shasta requests skipped)
    r.max_tet = burst_max_tet(frames, shot.zsl);
    std::vector<bool> measure_now(n);
    if (shot.zsl && !(shot.base_frame_override_index >= 0 && shot.base_frame_override_index < (int)n &&
                      alive[shot.base_frame_override_index]))
        measure_now = zsl_candidates(frames, shot, t, zsl_reference_ns(frames, shot, t));   // objective measures these
    else
        for (size_t i = 0; i < n; ++i) measure_now[i] = alive[i] && (shot.zsl || frames[i].request_type != 3);
    for (size_t i = 0; i < n; ++i)
        if (measure_now[i]) r.sharpness[i] = measure_sharpness(frames[i], shot, crop, r.max_tet, t);
    r.score = sharpness_scores(r.sharpness, t);

    // ---- 2. base frame
    r.base = choose_base_frame(frames, shot, r.sharpness, r.score, t, &r.objective, &r.candidate);
    r.selection_score = r.score;

    // ---- 3. whole-frame drops (ZSL shots; a non-ZSL payload burst drops nothing here)
    int method = choose_merge_method(shot, t);
    if (shot.zsl && r.base >= 0) {
        // measure the frames the selection did not measure, rescore the whole burst, then drop
        std::vector<bool> tmp = alive;
        const int keep = (method >= 0 && method < 4) ? t.keep_count[method] : (int)n;
        // TET / flash drops come first (they do not use scores)
        zsl_frame_drops(frames, r.base, method, 1 << 30, r.score, t, &tmp);
        int valid = 0;
        for (size_t i = 0; i < n; ++i) valid += tmp[i] ? 1 : 0;
        if (valid > 1) {
            // max TET over the frames still holding data (after the drops)
            std::vector<Frame> held(frames);
            for (size_t i = 0; i < n; ++i)
                if (!tmp[i]) held[i].raw = nullptr;
            const float mt = burst_max_tet(held, true);
            for (size_t i = 0; i < n; ++i)
                if (tmp[i] && r.sharpness[i].status == 0)
                    r.sharpness[i] = measure_sharpness(frames[i], shot, crop, mt, t);
            std::vector<Sharpness> live(n);
            for (size_t i = 0; i < n; ++i)
                if (tmp[i]) live[i] = r.sharpness[i];
            r.score = sharpness_scores(live, t);
        }
        r.dropped = zsl_frame_drops(frames, r.base, method, keep, r.score, t, &alive);
    }

    // ---- 4. MFM gate
    r.valid_frames = 0;
    for (size_t i = 0; i < n; ++i) r.valid_frames += alive[i] ? 1 : 0;
    r.min_valid_frames = (shot.ux_mode == t.night_ux_mode) ? t.mfm_min_valid_night : t.mfm_min_valid;
    if (method == 1 && shot.merge_method_override == 4 && r.valid_frames < r.min_valid_frames) method = 2;
    r.merge_method = method;
    r.use_mfm = (method == 1);

    // ---- 5. merge order (caller of MergeRaw,): the valid frames in file order, rotated so that the
    //         base comes first (std::rotate): base, base+1, ..., last, first, ..., base-1
    if (r.base >= 0 && alive[r.base]) {
        std::vector<int> v;
        for (size_t i = 0; i < n; ++i)
            if (alive[i]) v.push_back((int)i);
        const size_t p = (size_t)(std::find(v.begin(), v.end(), r.base) - v.begin());
        std::rotate(v.begin(), v.begin() + p, v.end());
        r.merge_frames = v;
    }
    return r;
}

}  // namespace select
}  // namespace rcam98
