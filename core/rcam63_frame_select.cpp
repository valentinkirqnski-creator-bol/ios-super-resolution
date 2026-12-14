// RCam 6.3.017 frame selection (see rcam63_frame_select.h). Every rule, constant and rounding step is RCam's:
// sharpness.cc MeasureSharpnessRaw + its row worker, the post-pass that turns the measurements into scores,
// shot_zsl.cc ChooseBaseFrame_BkgThread_Zsl with base_frame_selector.cc (filters, candidate count, objective),
// shot.cc ReleaseBlurryFrames / ReleaseBlurriestFrame (MFM branch). Float operations in RCam's order, no
// contraction (PC: no FMA in the x86-64 baseline; Xcode: these pragmas).
#if defined(__clang__)
#pragma clang fp contract(off)
#pragma STDC FP_CONTRACT OFF
#endif
#include "rcam63_frame_select.h"
#include <algorithm>
#include <climits>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <cstddef>
#include <utility>

namespace hhsr {
namespace fs63 {

namespace {

constexpr float kDistW1 = -0.6666666865348816f;   // DAT_00270bc4
constexpr float kDistW2 = 0.009999999776482582f;  // DAT_00270b10
constexpr float kNoiseScaleFudge = 0.8999999761581421f;   // DAT_002707d8
constexpr float kBlurPow = 0.20000000298023224f;  // DAT_00270b60
constexpr float kMfmBlurRatio = 0.8500000238418579f;    // DAT_00270a38
constexpr double kNsToS = 1e-9;                   // DAT_002712f8
constexpr int64_t kCloseToRoughNs = 205000000;    // FrameIsCloseToRoughIndex
constexpr int kMfmKeepFrames = 9;
constexpr int kMfmMaxDiscard = 3;

// FUN_00a9a308: weight of a frame |d| frames away
inline float dist_weight(int d) {
    const int a = d < 0 ? -d : d;
    float v = (float)a * kDistW1;
    v = v * kDistW2;
    return v + 1.0f;
}

// fcvtzs (float -> int32, toward zero, saturating)
inline int f2i_sat(float v) {
    if (std::isnan(v)) return 0;
    if (v >= 2147483648.0f) return INT_MAX;
    if (v < -2147483648.0f) return INT_MIN;
    return (int)v;
}

// fcvtas (float -> int32, nearest, ties away from zero)
inline int f2i_round_away(float v) {
    if (std::isnan(v)) return 0;
    const float r = std::round(v);
    if (r >= 2147483648.0f) return INT_MAX;
    if (r < -2147483648.0f) return INT_MIN;
    return (int)r;
}

inline float frame_gain(const RawFrame& f) {   // FUN_00b449a0
    return f.exp_ms * f.analog_gain * f.digital_gain;
}

// FUN_00b3c8f0: std::sort of (key, frame) pairs by key, descending, as RCam's libc++ (pre-LLVM 14 __sort: sorting
// networks up to 5, insertion sort up to 6, median-of-3 quicksort above). The order of equal keys is that algorithm's.
using KeyIdx = std::pair<float, int>;
inline bool key_before(const KeyIdx& a, const KeyIdx& b) { return a.first > b.first; }

unsigned sort3(KeyIdx* x, KeyIdx* y, KeyIdx* z) {
    unsigned r = 0;
    if (!key_before(*y, *x)) {
        if (!key_before(*z, *y)) return r;
        std::swap(*y, *z);
        r = 1;
        if (key_before(*y, *x)) { std::swap(*x, *y); r = 2; }
        return r;
    }
    if (key_before(*z, *y)) { std::swap(*x, *z); return 1; }
    std::swap(*x, *y);
    r = 1;
    if (key_before(*z, *y)) { std::swap(*y, *z); r = 2; }
    return r;
}
unsigned sort4(KeyIdx* a, KeyIdx* b, KeyIdx* c, KeyIdx* d) {
    unsigned r = sort3(a, b, c);
    if (key_before(*d, *c)) {
        std::swap(*c, *d); ++r;
        if (key_before(*c, *b)) {
            std::swap(*b, *c); ++r;
            if (key_before(*b, *a)) { std::swap(*a, *b); ++r; }
        }
    }
    return r;
}
unsigned sort5(KeyIdx* a, KeyIdx* b, KeyIdx* c, KeyIdx* d, KeyIdx* e) {
    unsigned r = sort4(a, b, c, d);
    if (key_before(*e, *d)) {
        std::swap(*d, *e); ++r;
        if (key_before(*d, *c)) {
            std::swap(*c, *d); ++r;
            if (key_before(*c, *b)) {
                std::swap(*b, *c); ++r;
                if (key_before(*b, *a)) { std::swap(*a, *b); ++r; }
            }
        }
    }
    return r;
}
void insertion_sort_3(KeyIdx* first, KeyIdx* last) {
    KeyIdx* j = first + 2;
    sort3(first, first + 1, j);
    for (KeyIdx* i = j + 1; i != last; ++i) {
        if (key_before(*i, *j)) {
            KeyIdx t = *i;
            KeyIdx* k = j;
            j = i;
            do { *j = *k; j = k; } while (j != first && key_before(t, *--k));
            *j = t;
        }
        j = i;
    }
}
bool insertion_sort_incomplete(KeyIdx* first, KeyIdx* last) {
    switch (last - first) {
    case 0: case 1: return true;
    case 2: if (key_before(*(last - 1), *first)) std::swap(*first, *(last - 1)); return true;
    case 3: sort3(first, first + 1, last - 1); return true;
    case 4: sort4(first, first + 1, first + 2, last - 1); return true;
    case 5: sort5(first, first + 1, first + 2, first + 3, last - 1); return true;
    }
    KeyIdx* j = first + 2;
    sort3(first, first + 1, j);
    unsigned count = 0;
    for (KeyIdx* i = j + 1; i != last; ++i) {
        if (key_before(*i, *j)) {
            KeyIdx t = *i;
            KeyIdx* k = j;
            j = i;
            do { *j = *k; j = k; } while (j != first && key_before(t, *--k));
            *j = t;
            if (++count == 8) return ++i == last;
        }
        j = i;
    }
    return true;
}
void libcxx_sort(KeyIdx* first, KeyIdx* last) {
    const ptrdiff_t limit = 6;   // pair<float, int> is not trivially copy-assignable
    while (true) {
    restart:
        const ptrdiff_t len = last - first;
        switch (len) {
        case 0: case 1: return;
        case 2: if (key_before(*(last - 1), *first)) std::swap(*first, *(last - 1)); return;
        case 3: sort3(first, first + 1, last - 1); return;
        case 4: sort4(first, first + 1, first + 2, last - 1); return;
        case 5: sort5(first, first + 1, first + 2, first + 3, last - 1); return;
        }
        if (len <= limit) { insertion_sort_3(first, last); return; }
        KeyIdx* m = first;
        KeyIdx* lm1 = last - 1;
        unsigned n_swaps;
        {
            ptrdiff_t delta;
            if (len >= 1000) {
                delta = len / 2; m += delta; delta /= 2;
                n_swaps = sort5(first, first + delta, m, m + delta, lm1);
            } else {
                delta = len / 2; m += delta;
                n_swaps = sort3(first, m, lm1);
            }
        }
        KeyIdx* i = first;
        KeyIdx* j = lm1;
        if (!key_before(*i, *m)) {
            while (true) {
                if (i == --j) {
                    ++i;
                    j = last;
                    if (!key_before(*first, *--j)) {
                        while (true) {
                            if (i == j) return;
                            if (key_before(*first, *i)) { std::swap(*i, *j); ++n_swaps; ++i; break; }
                            ++i;
                        }
                    }
                    if (i == j) return;
                    while (true) {
                        while (!key_before(*first, *i)) ++i;
                        while (key_before(*first, *--j)) {}
                        if (i >= j) break;
                        std::swap(*i, *j); ++n_swaps; ++i;
                    }
                    first = i;
                    goto restart;
                }
                if (key_before(*j, *m)) { std::swap(*i, *j); ++n_swaps; break; }
            }
        }
        ++i;
        if (i < j) {
            while (true) {
                while (key_before(*i, *m)) ++i;
                while (!key_before(*--j, *m)) {}
                if (i > j) break;
                std::swap(*i, *j); ++n_swaps;
                if (m == i) m = j;
                ++i;
            }
        }
        if (i != m && key_before(*m, *i)) { std::swap(*i, *m); ++n_swaps; }
        if (n_swaps == 0) {
            const bool fs = insertion_sort_incomplete(first, i);
            if (insertion_sort_incomplete(i + 1, last)) {
                if (fs) return;
                last = i;
                continue;
            } else {
                if (fs) { first = ++i; continue; }
            }
        }
        if (i - first < last - i) { libcxx_sort(first, i); first = ++i; }
        else { libcxx_sort(i + 1, last); last = i; }
    }
}

// FUN_00aa8ec0: the middle row is all zero
bool frame_is_blank(const RawFrame& f) {
    if (!f.dn || f.w <= 0) return true;
    int h = f.h;
    if (h < 0) h += 1;
    const uint16_t* row = f.dn + (size_t)(h >> 1) * f.stride;
    for (int x = 0; x < f.w; ++x)
        if (row[x] != 0) return false;
    return true;
}

// FUN_00b3dc88
void post_pass(const std::vector<bool>& loaded, std::vector<Sharpness>& s) {
    const size_t n = s.size();
    bool all_le = true, all_nz = true;
    for (size_t k = 0; k < n; ++k)
        if (loaded[k] && s[k].measured && s[k].status == 1) {
            all_le = all_le && (s[k].v1 <= s[k].v0);
            all_nz = all_nz && (s[k].v4 != 0.0f);
        }
    for (size_t k = 0; k < n; ++k) {
        s[k].has_score = false;
        if (!(loaded[k] && s[k].measured && s[k].status == 1)) continue;
        float v;
        if (all_nz) {
            const float b = std::pow(std::fmax(s[k].v4, 4.0f), kBlurPow);
            v = all_le ? (s[k].v0 - s[k].v1) / b : s[k].v0 / b;
        } else {
            v = all_le ? s[k].v0 - s[k].v1 : s[k].v0;
        }
        s[k].score = v;
        s[k].has_score = true;
    }
}

}  // namespace

int bayer_enum(const Config& cfg) {
    const int a = cfg.cfa.p[0][0], b = cfg.cfa.p[0][1];
    const int c = cfg.cfa.p[1][0], d = cfg.cfa.p[1][1];
    const bool g_diag = (b == 1 && c == 1), g_anti = (a == 1 && d == 1);
    if (g_diag && a == 0 && d == 2) return 1;   // RGGB
    if (g_diag && a == 2 && d == 0) return 2;   // BGGR
    if (g_anti && b == 0 && c == 2) return 3;   // GRBG
    if (g_anti && b == 2 && c == 0) return 4;   // GBRG
    return 0;
}

void fill_meta(RawFrame& f, const Config& cfg, double shutter_s, double iso, double min_iso) {
    f.bayer = bayer_enum(cfg);
    if (f.bayer == 0) f.bayer = 5;
    f.white = (int)std::lround(cfg.white_level > 0.f ? cfg.white_level : 65535.f);
    for (int i = 0; i < 2; ++i)
        for (int j = 0; j < 2; ++j) {
            const int c = std::max(0, std::min(2, (int)cfg.cfa.p[i][j]));
            f.black[i * 2 + j] = cfg.has_black_levels ? cfg.black_levels[c] : 0.f;
            // DNG NoiseProfile, first plane, for every CFA site (as the 6.3 engine fills dng_noise_model_bayer)
            // (Settings > Calibrated Noise Model on: the device model of this site)
            f.noise_s[i * 2 + j] = cfg.has_device_noise ? cfg.device_noise_s[i * 2 + j] : cfg.alpha_dng[0];
            f.noise_o[i * 2 + j] = cfg.has_device_noise ? cfg.device_noise_o[i * 2 + j] : cfg.beta_dng[0];
        }
    f.exp_ms = (float)(shutter_s * 1000.0);
    f.analog_gain = (min_iso > 0.0 && iso > 0.0) ? (float)(iso / min_iso) : 1.f;
    f.digital_gain = 1.f;
}

Sharpness measure_sharpness_raw(const RawFrame& f, float max_gain, bool clip_to_max_gain) {
    Sharpness r;
    if (f.bayer == 5 || !f.dn) return r;   // "MeasureSharpnessRaw called with non-Bayer image": all zero
    const int W = f.w, H = f.h;
    const int x0 = (int)((unsigned)(W / 8) & 0xfffffffcu);
    const int x1 = (int)((unsigned)((W * 7) / 8) & 0xfffffffcu);
    const int y0 = (int)((unsigned)(H / 8) & 0xfffffffeu);
    const int y1 = (int)((unsigned)((H * 7) / 8) & 0xfffffffeu);
    const int width = x1 - x0;
    const int rows = y1 - y0;
    if (width <= 0 || rows <= 0) return r;

    // green noise model and black level: CFA sites 0 and 3 for GRBG / GBRG, 1 and 2 otherwise
    const int bayer = f.bayer;
    const int ga = (bayer == 3 || bayer == 4) ? 0 : 1;
    const int gb = (bayer == 3 || bayer == 4) ? 3 : 2;
    float model_s = (f.noise_s[ga] + f.noise_s[gb]) * 0.5f;
    float model_o = (f.noise_o[ga] + f.noise_o[gb]) * 0.5f;
    const float black = (f.black[ga] + f.black[gb]) * 0.5f;
    {   // FUN_01750b64: the [0,1] noise model to sensor units (in double)
        const float range = (float)f.white - black;
        const float rr = range * range;
        const double num = (double)rr + 0.0;
        const double q = num / ((double)range + 0.0);
        model_s = (float)(q * (double)model_s);
        model_o = (float)(num * (double)model_o);
    }
    const float g = frame_gain(f);
    const int white = f.white;
    const bool large = (uint64_t)(uint32_t)(white * white * 2) * (uint64_t)(int64_t)width > 0xffffffffull;
    float clipf;
    if (clip_to_max_gain) {
        float t = (float)white - black;
        t = g * t;
        t = t / max_gain;
        clipf = black + t;
    } else {
        clipf = (float)(white + 1);
    }
    const uint16_t clip = (uint16_t)f2i_sat(clipf);
    const int phase = ((unsigned)(bayer - 1) < 2u) ? 1 : 0;

    int64_t b8 = 0, c0 = 0;
    int32_t c8 = 0, d0 = 0, d8 = 0;
    const int tasks = (int)((unsigned)rows >> 3);
    const int i0 = 2 - phase;
    const bool any = i0 < width - 2;
    const uint32_t npx = any ? ((uint32_t)(phase + width - 5) >> 1) + 1u : 0u;
    for (int t = 0; t < tasks; ++t) {
        const int y = y0 + t * 8;
        const uint16_t* r0 = f.dn + (size_t)y * f.stride + x0;
        const uint16_t* r1 = f.dn + (size_t)(y + 1) * f.stride + x0;
        uint32_t row_sq = 0, row_sum = 0;
        uint64_t row_sq64 = 0, row_sum64 = 0;
        int32_t row_cnt = 0, row_sat = 0;
        for (uint32_t k = 0; k < npx; ++k) {
            const int i = i0 + 2 * (int)k;
            const uint16_t gv = r0[i], a = r1[i - 1], b = r1[i + 1];
            uint16_t m = a <= gv ? gv : a;
            m = b <= m ? m : b;
            if (white == (int)(int16_t)m) ++row_sat;
            if ((int)(int16_t)m < (int)clip) {
                const uint32_t da = (uint32_t)a - (uint32_t)gv, db = (uint32_t)b - (uint32_t)gv;
                const uint32_t sq = da * da + db * db;
                const uint32_t sm = (uint32_t)gv * 2u + (uint32_t)a + (uint32_t)b;
                if (large) { row_sq64 += (uint64_t)sq; row_sum64 += (uint64_t)sm; }
                else { row_sq += sq; row_sum += sm; }
                ++row_cnt;
            }
        }
        if (large) { b8 += (int64_t)row_sq64; c0 += (int64_t)row_sum64; }
        else { b8 += (int64_t)(int32_t)row_sq; c0 += (int64_t)(int32_t)row_sum; }
        c8 += row_cnt;
        d0 += row_sat;
        d8 += (int32_t)npx;
    }
    if (d0 == d8) { r.status = 2; return r; }
    if (c0 == 0) { r.status = 3; return r; }
    const float g2 = g * g;
    {
        float v = (float)b8 / g2;
        r.v0 = v / (float)c8;
    }
    {
        const float s1 = model_o * 4.0f;
        float s0 = s1 * (float)c8;
        const float s9 = model_s * kNoiseScaleFudge;
        const uint64_t bl = (uint64_t)(uint32_t)f2i_round_away(black);
        int64_t sig = c0 - (int64_t)(bl * (uint64_t)(int64_t)c8) * 4;
        if (sig < 0) sig = 0;
        s0 = s0 + s9 * (float)sig;
        s0 = s0 / g2;
        r.v1 = s0 / (float)c8;
    }
    r.v2 = (float)d0 / (float)d8;
    r.v4 = 0.f;   // EstimateCameraMotionBlur: no gyro samples -> false, the output stays 0
    r.status = 1;
    return r;
}

Selection select_frames(int n, const RawFrameFn& get, bool choose_base, bool drop_blurry, int rough,
                        int num_candidates) {
    Selection out;
    out.sharp.assign((size_t)std::max(0, n), Sharpness());
    out.objective.assign((size_t)std::max(0, n), -1.f);
    if (n <= 0) { out.ok = false; out.why = "no frames"; return out; }
    // Each frame is read once: its blank test and its sharpness are taken from the pixels right away and the pixels
    // are released, so at most one frame's view is held. The sharpness does not depend on the other frames (RCam
    // measures here with clip_to_max_gain false: clip level white + 1, the burst's max gain unused) nor on when it is
    // taken; only which frames count as measured does, and that follows RCam's order below.
    std::vector<RawFrame> fr((size_t)n);
    std::vector<bool> loaded((size_t)n, false), blank((size_t)n, true);
    std::vector<Sharpness> pre((size_t)n);
    for (int k = 0; k < n; ++k) {
        RawFrame& f = fr[(size_t)k];
        loaded[(size_t)k] = get(k, f) && f.dn != nullptr;
        if (!loaded[(size_t)k]) { out.unreadable.push_back(k); continue; }
        blank[(size_t)k] = frame_is_blank(f);
        pre[(size_t)k] = measure_sharpness_raw(f, 0.f, false);
        f.dn = nullptr;
        f.keep.reset();
    }
    auto valid = [&](int k) { return (bool)loaded[(size_t)k]; };
    std::vector<bool> released((size_t)n, false);
    auto present = [&](int k) { return valid(k) && !released[(size_t)k]; };
    int nvalid = 0;
    for (int k = 0; k < n; ++k) nvalid += valid(k) ? 1 : 0;
    auto measure = [&](int k) {
        Sharpness s = pre[(size_t)k];
        s.measured = true;
        out.sharp[(size_t)k] = s;
    };
    char line[256];

    int base = 0;
    if (choose_base) {
        std::vector<bool> cand((size_t)n, true);
        auto count = [&]() { int c = 0; for (bool b : cand) c += b ? 1 : 0; return c; };
        // required filters
        for (int k = 0; k < n; ++k) if (!valid(k)) cand[(size_t)k] = false;                 // FrameHasValidData
        if (count() == 0) { out.ok = false; out.why = "no base frame candidates (no valid frame)"; return out; }
        for (int k = 0; k < n; ++k) if (cand[(size_t)k] && blank[(size_t)k]) cand[(size_t)k] = false;   // FrameIsNotBlank
        if (count() == 0) { out.ok = false; out.why = "no base frame candidates (every frame blank)"; return out; }
        // skippable filters: FrameIsCloseToRoughIndex (lens / focus / AE state pass: not recorded per frame)
        if (rough >= 0 && rough < n) {
            const int64_t rts = fr[(size_t)rough].ts_ns;
            std::vector<bool> keep = cand;
            for (int k = 0; k < n; ++k) {
                if (!cand[(size_t)k]) continue;
                int64_t d = fr[(size_t)k].ts_ns - rts;
                if (d < 0) d = -d;
                if (!(d < kCloseToRoughNs)) cand[(size_t)k] = false;
            }
            if (count() == 0) cand = keep;
        }
        if (nvalid > 1) {
            int64_t tmin = fr[0].ts_ns, tmax = fr[0].ts_ns;
            for (int k = 1; k < n; ++k) { tmin = std::min(tmin, fr[(size_t)k].ts_ns); tmax = std::max(tmax, fr[(size_t)k].ts_ns); }
            const float interval = (float)(((double)(tmax - tmin) * kNsToS) / (double)(n - 1));
            const int64_t rts = fr[(size_t)((rough >= 0 && rough < n) ? rough : n - 1)].ts_ns;
            // num_base_frame_candidates frames nearest the rough base frame in time (FUN_00b3bc50)
            if (num_candidates > 0 && num_candidates < count()) {
                // key: Shot::AddObjectiveToZslBaseFrameSelector $_1 = -|timestamp - rough timestamp| (ns, as float)
                std::vector<KeyIdx> key((size_t)n);
                for (int k = 0; k < n; ++k) {
                    int64_t d = fr[(size_t)k].ts_ns - rts;
                    const int64_t nd = d < 0 ? d : -d;
                    key[(size_t)k] = {(float)nd, k};
                }
                libcxx_sort(key.data(), key.data() + key.size());
                for (size_t p = (size_t)num_candidates; p < key.size(); ++p) cand[(size_t)key[p].second] = false;
            }
            // objective (Shot::AddObjectiveToZslBaseFrameSelector $_0)
            for (int k = 0; k < n; ++k)
                if (cand[(size_t)k] && valid(k) && !out.sharp[(size_t)k].measured) measure(k);
            post_pass(loaded, out.sharp);
            int best = -1;
            float bestv = 0.f;
            for (int k = 0; k < n; ++k) {
                if (!cand[(size_t)k]) continue;
                const Sharpness& s = out.sharp[(size_t)k];
                float v = s.has_score ? s.score : 0.f;
                if (s.measured) v = v * (1.0f - s.v2);
                float d = (float)((double)(fr[(size_t)k].ts_ns - rts) * kNsToS);
                d = d / interval;
                float w;
                if (d <= 0.0f) { const float t = 0.5f - d; w = dist_weight(-f2i_sat(t)); }
                else { const float t = d + 0.5f; w = dist_weight(f2i_sat(t)); }
                v = v * w;
                out.objective[(size_t)k] = v;
                if (best < 0 || !(v <= bestv)) { best = k; bestv = v; }
            }
            if (best < 0) { out.ok = false; out.why = "base frame objective could not be computed"; return out; }
            base = best;
        } else {
            base = -1;
            for (int k = 0; k < n && base < 0; ++k) if (cand[(size_t)k]) base = k;
        }
        std::snprintf(line, sizeof(line), "base frame %d (rough %d)\n", base, rough);
        out.log += line;
    }
    out.base = base;

    if (drop_blurry && nvalid >= 2 && nvalid > kMfmKeepFrames) {
        // ComputeSharpnessOfRemainingFrames
        for (int k = 0; k < n; ++k)
            if (valid(k) && !out.sharp[(size_t)k].measured) measure(k);
        post_pass(loaded, out.sharp);
        // ReleaseBlurryFrames, MFM branch
        std::vector<float> sc((size_t)n);
        for (int k = 0; k < n; ++k) {
            const Sharpness& s = out.sharp[(size_t)k];
            const float v = s.has_score ? s.score : 0.f;
            sc[(size_t)k] = dist_weight(k - base) * v;
        }
        const int over = nvalid > 8 ? nvalid - kMfmKeepFrames : 0;
        const int todo = std::min(over, kMfmMaxDiscard);
        const float thresh = sc[(size_t)base] * kMfmBlurRatio;
        for (int i = 0; i < todo; ++i) {
            int pick = -1;
            float pv = 0.f;
            for (int k = 0; k < n; ++k) {
                if (k == base || !present(k)) continue;
                const float v = sc[(size_t)k];
                if (!(v <= thresh)) continue;
                if (pick != -1 && pv <= v) continue;
                pick = k;
                pv = v;
            }
            if (pick < 0) break;
            released[(size_t)pick] = true;
            out.dropped.push_back(pick);
            std::snprintf(line, sizeof(line), "discarded (blurry) frame %d out of %d (%d valid), score %.6g <= %.6g\n",
                          pick, n, nvalid, (double)pv, (double)thresh);
            out.log += line;
        }
    }
    for (int k = 0; k < n; ++k) {
        const Sharpness& s = out.sharp[(size_t)k];
        if (!s.measured) continue;
        std::snprintf(line, sizeof(line), "frame %d: status %d v0 %.9g v1 %.9g v2 %.9g score %.9g objective %.9g\n",
                      k, s.status, (double)s.v0, (double)s.v1, (double)s.v2, (double)s.score,
                      (double)out.objective[(size_t)k]);
        out.log += line;
    }
    out.order.clear();
    out.order.push_back(base);
    for (int k = 0; k < n; ++k)
        if (k != base && !released[(size_t)k]) out.order.push_back(k);
    return out;
}

}  // namespace fs63
}  // namespace hhsr
