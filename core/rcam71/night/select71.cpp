// select71.cpp - see select71.h.  Our own code; behaviour matched to RCam 7.1.015 by emulator fuzzing.
#include "select71.h"

#include <algorithm>
#include <climits>
#include <cmath>
#include <cstring>

#include "sr71_lib.h"

namespace sel71 {

static float arm_default_nan();
static float arm_nan_fix(float r, float a, float b);

// ------------------------------------------------------------------ constants from the library
bool load_select71_tuning(const std::string& lib_path, Tuning& t, std::string& err) {
    const sr71lib::Lib* L = sr71lib::get(lib_path, err);
    if (!L) return false;
    uint32_t a = 0;
    int64_t v = 0;
    double dv = 0;
    auto fail = [&](const char* what) { err = std::string("selection constant not found: ") + what +
                                        " (not the 7.1.015 library?)"; return false; };
    auto ldf = [&](uint32_t adrp, uint32_t ldr, float& out) {
        if (!L->adrp_ldr_target(adrp, ldr, a)) return false;
        out = L->f32(a);
        return true;
    };
    auto movi = [&](uint32_t va, int& out) { if (!L->mov_any(va, v)) return false; out = (int)v; return true; };
    auto fmv = [&](uint32_t va, float& out) { if (!L->fmov_imm_or_zero(va, dv)) return false; out = (float)dv; return true; };
    if (!ldf(0xce4ef8, 0xce4f00, t.green_noise_scale)) return fail("green noise scale");
    if (!movi(0xce4fc4, t.ftab_samples) || !movi(0xce4fc8, t.ftab_size)) return fail("noise table sizes");
    if (!ldf(0x19922d0, 0x19922d8, t.radical_scale)) return fail("radical inverse scale");
    if (!L->adrp_ldr_target(0x19922d4, 0x19922dc, a)) return fail("2 pi");
    t.two_pi = L->f64(a);
    if (!fmv(0xce4144, t.gyro_blur_exposure_ms)) return fail("gyro exposure");
    if (!ldf(0xce569c, 0xce56a4, t.interval_lo) || !ldf(0xce56a0, 0xce56a8, t.interval_hi)) return fail("intervals");
    if (!fmv(0xce5750, t.consensus_half) || !fmv(0xce5754, t.blur_floor)) return fail("score immediates");
    if (!ldf(0xce5744, 0xce5748, t.blur_exponent)) return fail("blur exponent");
    if (!ldf(0xc52c28, 0xc52c30, t.temporal_a) || !ldf(0xc52c2c, 0xc52c38, t.temporal_b)) return fail("temporal");
    if (!ldf(0xc2cadc, 0xc2cae0, t.mfm_blurry_ratio)) return fail("blurry ratio");
    {
        const uint32_t i = L->u32(0xc2cae4);                     // SUB w8, w0, #imm
        if ((i & 0xff800000u) != 0x51000000u) return fail("blurry keep");
        t.mfm_blurry_keep = (int)((i >> 10) & 0xfff);
    }
    if (!movi(0xc2caf0, t.mfm_blurry_max)) return fail("blurry max");
    if (!ldf(0xc2cd78, 0xc2cd7c, t.other_blurry_threshold)) return fail("blurry threshold");
    if (!L->adrp_ldr_target(0x113368c, 0x1133690, a)) return fail("keep table");
    t.keep_snr[0] = L->f32(a); t.keep_frames[0] = (int)L->u32(a + 4);
    t.keep_snr[1] = L->f32(a + 8); t.keep_frames[1] = (int)L->u32(a + 12);
    if (!L->cmp_imm(0xc36820, t.night_ux_mode)) return fail("night ux");
    if (!movi(0xc36824, t.mfm_min_valid) || !movi(0xc36828, t.mfm_min_valid_night)) return fail("merge gate: frames");
    if (!ldf(0xc368c4, 0xc368c8, t.mfm_min_zoom)) return fail("merge gate: zoom");
    if (!ldf(0xc31d40, 0xc31d44, t.tet_mismatch)) return fail("tet mismatch");
    t.ok = true;
    return true;
}

// ------------------------------------------------------------------ MeasureSharpnessRaw
namespace {

// second quasi-random coordinate of sample i (0x19922f4..0x1992324): XOR of direction numbers v_k for the set bits
// k of i, v_0 = 2^31, v_{k+1} = v_k | (v_k >> 1)
uint32_t quasi_u32(uint32_t i) {
    uint32_t r = 0, v = 0x80000000u;
    while (i) {
        if (i & 1u) r ^= v;
        i >>= 1;
        v |= v >> 1;
    }
    return r;
}

float f_fwd(float x) { return std::sqrt(std::fmax(x, 0.0f)); }   // fmaxnm then fsqrt
float f_inv(float x) { return x * x; }

// variance (in the sqrt domain) of sqrt(signal + noise) at sqrt-domain level k / (M - 1), M table entries
std::vector<float> noise_table(float S, float O, const Tuning& t) {
    const int N = t.ftab_samples, M = t.ftab_size;
    std::vector<float> z((size_t)std::max(N, 0), 0.0f);
    const int half = N >> 1;
    for (int i = 0; i < half; ++i) {
        const float u1 = ((float)i + 0.5f) / (float)half;
        const float u2 = (float)quasi_u32((uint32_t)i) * t.radical_scale;
        const float lg = (float)std::log((double)u1);            // logf (emulator / host: double-rounded)
        const float r = std::sqrt(lg * -2.0f);
        const float ang = (float)((double)u2 * t.two_pi);
        const float sn = (float)std::sin((double)ang), cs = (float)std::cos((double)ang);   // sincosf
        z[2 * (size_t)i] = r * sn;
        z[2 * (size_t)i + 1] = r * cs;
    }
    std::vector<float> tab((size_t)std::max(M, 0), 0.0f);
    const float fm1 = (float)(M - 1), fn = (float)N;
    for (int k = 0; k < M; ++k) {
        const float sig = f_inv((float)k / fm1);
        if (N < 1) { tab[k] = 0.0f / fn; continue; }
        const float sd = std::sqrt(O + std::fmax(sig, 0.0f) * S);
        float s = 0.0f;
        for (int j = 0; j < N; ++j) s = s + f_fwd(sig + sd * z[j]);
        const float mean = s / fn;
        float v = 0.0f;
        for (int j = 0; j < N; ++j) { const float d = f_fwd(sig + sd * z[j]) - mean; v = v + d * d; }
        tab[k] = v / fn;
    }
    return tab;
}

int32_t fcvt_s32(float x, bool away) {        // fcvtas / fcvtzs / fcvtms / fcvtps saturation semantics
    if (std::isnan(x)) return 0;
    const double r = away ? std::round((double)x) : (double)x;
    if (r >= 2147483647.0) return INT32_MAX;
    if (r <= -2147483648.0) return INT32_MIN;
    return (int32_t)r;
}
int32_t fcvt_floor(float x) { return std::isnan(x) ? 0 : fcvt_s32(std::floor(x), false); }
int32_t fcvt_ceil(float x) { return std::isnan(x) ? 0 : fcvt_s32(std::ceil(x), false); }

float table_eval(const std::vector<float>& T, float x) {
    const int m1 = (int)T.size() - 1;
    const float p = (float)m1 * x;
    int lo = fcvt_floor(p), hi = fcvt_ceil(p);
    lo = std::max(std::min(lo, m1), 0);
    hi = std::max(std::min(hi, m1), 0);
    const float tt = p - (float)lo;
    return T[(size_t)hi] * tt + T[(size_t)lo] * (1.0f - tt);
}

}  // namespace

Sharpness measure_sharpness(const uint16_t* raw, int W, int H, int stride, int white, int bayer, const FrameMd& md,
                            bool use_tet_clip, float max_tet, const Tuning& t, float gyro_blur) {
    Sharpness out;
    if (bayer == 5) return out;
    auto div8 = [](int v) { return (v < 0 ? v + 7 : v) >> 3; };
    const int x0 = div8(W) & ~3, x1 = div8(W * 7) & ~3;
    const int y0 = div8(H) & ~1, y1 = div8(H * 7) & ~1;
    const int ww = x1 - x0, wh = y1 - y0;
    if (ww < 1 || wh <= 0) return out;
    // green CFA sites: positions 1, 2 (RGGB / BGGR and anything else) or 0, 3 (GRBG / GBRG)
    int g1 = 1, g2 = 2;
    if (bayer == 3 || bayer == 4) { g1 = 0; g2 = 3; }
    const int odd = (unsigned)(bayer - 1) < 2u ? 1 : 0;
    const float S = ((md.noise[2 * g1] + md.noise[2 * g2]) * 0.5f) * t.green_noise_scale;
    const float O = (md.noise[2 * g1 + 1] + md.noise[2 * g2 + 1]) * 0.5f;
    const int black = fcvt_s32((md.black[g1] + md.black[g2]) * 0.5f, true);
    const float tet = (md.exposure_ms * md.analog_gain) * md.digital_gain;
    const bool wide = (int64_t)((uint64_t)(uint32_t)((uint32_t)white * (uint32_t)white << 1) * (uint64_t)(int64_t)ww) >
                      (int64_t)0xffffffffLL;
    float thr_f;
    if (use_tet_clip) thr_f = (tet * (float)(white - black)) / max_tet + (float)black;
    else thr_f = (float)(white + 1);
    const uint16_t thr = (uint16_t)fcvt_s32(thr_f, false);

    const std::vector<float> tab = noise_table(S, O, t);
    // L1: sqrt-domain level -> its noise variance (in sqrt-domain units^2), int16 slots read back as uint16
    std::vector<uint16_t> L1;
    const int n1 = 1 - black + white;
    const float range = (float)(white - black);
    if (n1 > 0) {
        L1.resize((size_t)n1);
        for (int i = 0; i < n1; ++i) {
            const float v = table_eval(tab, (float)i / range);
            L1[i] = (uint16_t)fcvt_s32((v * range) * range, true);
        }
    }
    // L2: raw value -> sqrt-domain level round(sqrt(max((v - black) / range, 0)) * range)
    std::vector<uint16_t> L2;
    const int n2 = white + 1;
    if (n2 > 0) {
        L2.resize((size_t)n2);
        const int nvec = n2 >= 4 ? (n2 & ~3) : 0;
        for (int i = 0; i < n2; ++i) {
            float x = (float)(i - black) / range;
            if (i < nvec) {      // NEON path: mask x > 0, fsqrt, * range, frinta, fcvtzu, xtn
                x = x > 0.0f ? x : 0.0f;
                const float y = std::sqrt(x) * range;
                const float rr = std::isnan(y) ? y : (float)std::round((double)y);
                uint32_t u;
                if (std::isnan(rr) || rr <= 0.0f) u = 0;
                else if (rr >= 4294967295.0f) u = 0xffffffffu;
                else u = (uint32_t)rr;
                L2[i] = (uint16_t)u;
            } else {             // scalar tail: fmaxnm, fsqrt, * range, fcvtas, strh
                const float y = std::sqrt(std::fmax(x, 0.0f)) * range;
                L2[i] = (uint16_t)fcvt_s32(y, true);
            }
        }
    }
    auto l1 = [&](uint32_t i) -> uint32_t { return i < L1.size() ? L1[i] : 0u; };   // RCam reads past the end
    auto l2 = [&](uint32_t i) -> uint32_t { return i < L2.size() ? L2[i] : 0u; };   // (undefined) - never in range

    int64_t grad = 0, sum = 0, noise = 0;
    int32_t unclipped = 0, whites = 0, total = 0;
    const int tasks = div8(wh);
    for (int k = 0; k < tasks; ++k) {
        const int y = y0 + 8 * k;
        const uint16_t* r0 = raw + (size_t)y * stride + x0;
        const uint16_t* r1 = raw + (size_t)(y + 1) * stride + x0;
        const int j0 = 2 - odd;
        int cnt = 0;
        int32_t uc = 0, wc = 0;
        if (j0 < ww - 2) cnt = (int)(((uint32_t)(odd + ww - 5) >> 1) + 1);
        if (wide) {
            uint64_t g = 0, s = 0, n = 0;
            for (int q = 0, j = j0; q < cnt; ++q, j += 2) {
                const uint32_t c = r0[j], l = r1[j - 1], r = r1[j + 1];
                uint32_t m = c < l ? l : c;
                m = m < r ? r : m;
                const int32_t ms = (int16_t)(uint16_t)m;
                if (ms == white) ++wc;
                if (ms >= (int32_t)thr) continue;
                const uint32_t sl = l2(l), sr = l2(r), sc = l2(c);
                s += (uint64_t)c * 2 + l + r;
                n += (uint64_t)l1(sl) + 2 * (uint64_t)l1(sc) + l1(sr);
                const uint32_t dl = sl - sc, dr = sr - sc;
                g += (uint64_t)(uint32_t)(dl * dl + dr * dr);
                ++uc;
            }
            grad += (int64_t)g; sum += (int64_t)s; noise += (int64_t)n;
        } else {
            uint32_t g = 0, s = 0, n = 0;
            for (int q = 0, j = j0; q < cnt; ++q, j += 2) {
                const uint32_t c = r0[j], l = r1[j - 1], r = r1[j + 1];
                uint32_t m = c < l ? l : c;
                m = m < r ? r : m;
                const int32_t ms = (int16_t)(uint16_t)m;
                if (ms == white) ++wc;
                if (ms >= (int32_t)thr) continue;
                const uint32_t sl = l2(l), sc = l2(c), sr = l2(r);
                s += (c << 1) + l + r;
                n += l1(sl) + (l1(sc) << 1) + l1(sr);
                const uint32_t dl = sl - sc, dr = sr - sc;
                g += dl * dl;
                g += dr * dr;
                ++uc;
            }
            grad += (int32_t)g; sum += (int32_t)s; noise += (int32_t)n;
        }
        total += cnt; unclipped += uc; whites += wc;
    }
    if (whites == total) { out.status = 2; return out; }
    if (sum == 0) { out.status = 3; return out; }
    out.status = 1;
    const float gq = arm_nan_fix((float)grad / tet, (float)grad, tet);
    out.sqr_gradient = arm_nan_fix(gq / (float)unclipped, gq, (float)unclipped);
    out.saturated = arm_nan_fix((float)whites / (float)total, (float)whites, (float)total);
    const float n1v = arm_nan_fix((float)noise / tet, (float)noise, tet);
    out.noise_term = arm_nan_fix(n1v / (float)unclipped, n1v, (float)unclipped);
    if (md.exposure_ms > t.gyro_blur_exposure_ms) out.motion_blur = gyro_blur;
    return out;
}

// ------------------------------------------------------------------ scores
// AArch64 (FPCR.DN = 0) returns the positive default NaN 0x7fc00000 for an invalid operation on non-NaN inputs; x86
// SSE returns 0xffc00000.  Results that can come out of such an operation are canonicalised.
static float arm_default_nan() { const uint32_t u = 0x7fc00000u; float f; std::memcpy(&f, &u, 4); return f; }
static float arm_nan_fix(float r, float a, float b) { return (std::isnan(r) && !std::isnan(a) && !std::isnan(b)) ? arm_default_nan() : r; }

void compute_scores(std::vector<FrameState>& f, const Tuning& t) {
    const size_t n = f.size();
    std::vector<float> lo(n, 0.0f), hi(n, 0.0f);
    bool all_noise_below = true, all_blur = true;
    auto eligible = [&](const FrameState& x) { return x.valid && x.measured && x.s.status == 1; };
    for (size_t i = 0; i < n; ++i) {
        if (!eligible(f[i])) continue;
        const float sq = f[i].s.sqr_gradient, nz = f[i].s.noise_term;
        all_noise_below = all_noise_below && !(nz > sq);      // fcmp + cset le: unordered counts as below
        all_blur = all_blur && (f[i].s.motion_blur != 0.0f);
        lo[i] = sq + nz * t.interval_lo;
        hi[i] = sq + nz * t.interval_hi;
    }
    if (n == 0) return;
    for (size_t i = 0; i < n; ++i) {
        f[i].has_score = false;
        if (!eligible(f[i])) continue;
        float sc;
        if (all_noise_below) {
            float acc = 0.0f;
            int cnt = 0;
            const float li = lo[i], hi_i = hi[i];
            if (!(li >= hi_i))                    // fcmp + b.ge: unordered enters the loop
                for (size_t j = 0; j < n; ++j)
                    if (lo[j] < hi_i && !(lo[j] >= hi[j]) && li < hi[j]) { acc = acc + (lo[j] + hi[j]); ++cnt; }
            sc = (acc * t.consensus_half) / (float)cnt;
            if (cnt == 0) sc = arm_default_nan();     // 0 / 0: ARM's default NaN (+), not x86's (-)
        } else {
            sc = f[i].s.sqr_gradient;
        }
        if (all_blur) {
            const float b = std::fmax(f[i].s.motion_blur, t.blur_floor);     // fmaxnm
            sc = (float)std::pow((double)b, (double)t.blur_exponent) * sc;    // powf (double-rounded)
        }
        f[i].score = sc;
        f[i].has_score = true;
    }
}

// ------------------------------------------------------------------ base frame
int base_candidates(int tuning_d0, bool extended, bool zsl, int absl_flag) {
    if (absl_flag > 0) return absl_flag;
    return (extended && !zsl) ? INT_MAX : tuning_d0;
}

static float temporal_weight(int d, const Tuning& t) {
    const int a = d < 0 ? -d : d;
    return (float)a * t.temporal_a * t.temporal_b + 1.0f;
}

static int find_sharpest(const std::vector<FrameState>& f, int last, const Tuning& t) {
    bool any_pd = false;
    for (const FrameState& x : f) any_pd = any_pd || x.pd;
    if (last < 0) return -1;
    int best_i = -1;
    float best = 0.0f;
    for (int i = 0; i <= last; ++i) {
        const FrameState& x = f[(size_t)i];
        if (!x.valid || (any_pd && !x.pd)) continue;
        float s = x.has_score ? x.score : 0.0f;
        if (x.measured) s = s * (1.0f - x.s.saturated);
        s = ((float)i * t.temporal_a * t.temporal_b + 1.0f) * s;
        if ((x.burst_type == 0 || x.burst_type == 1) && best < s) { best = s; best_i = i; }
    }
    return best_i;
}

int choose_base_frame(std::vector<FrameState>& f, int candidates, const Tuning& t) {
    if (f.empty()) return -1;
    const int n1 = (int)f.size() - 1;
    int last = std::min(n1, candidates - 1);
    if (last < 0) last = 0;
    int b = find_sharpest(f, last, t);
    if (b != -1) return b;
    bool any_pd = false;
    for (const FrameState& x : f) any_pd = any_pd || x.pd;
    if (any_pd) {                               // "Burst has PD, but no base frame candidates ... Releasing PD data."
        for (FrameState& x : f) x.pd = false;
        b = find_sharpest(f, last, t);
        if (b != -1) return b;
    }
    return find_sharpest(f, n1, t);             // "No valid images found in the ideal range!" -> whole burst
}

// ------------------------------------------------------------------ merge method
float crop_zoom(int x0, int x1, int y0, int y1, int aw, int ah) {
    const float zx = (float)aw / (float)(x1 - x0);
    const float zy = (float)ah / (float)(y1 - y0);
    return zy <= zx ? zx : zy;
}

bool should_use_mfm(int n_valid, int ux, float zoom, bool unzoomed_telephoto, const Tuning& t) {
    const int need = ux == t.night_ux_mode ? t.mfm_min_valid_night : t.mfm_min_valid;
    if (n_valid < need) return false;
    if (unzoomed_telephoto) return true;
    if (zoom < t.mfm_min_zoom && ux != t.night_ux_mode) return false;
    return true;
}

int merge_method(int override_method, bool allow_mfm, int n_valid, int ux, float zoom, bool unzoomed_telephoto,
                 const Tuning& t) {
    if (override_method != 3) return override_method;
    if (!allow_mfm) return 0;
    return should_use_mfm(n_valid, ux, zoom, unzoomed_telephoto, t) ? 2 : 0;
}

// ------------------------------------------------------------------ releases
static int count_valid(const std::vector<FrameState>& f) {
    int n = 0;
    for (const FrameState& x : f) n += x.valid ? 1 : 0;
    return n;
}

static int release_blurriest(std::vector<FrameState>& f, int base, const std::vector<float>& sharp, float thr) {
    int bi = -1;
    float bv = 0.0f;
    for (size_t i = 0; i < f.size(); ++i) {
        if ((uint32_t)i == (uint32_t)base || !f[i].valid) continue;
        const float v = sharp[i];
        if (v > thr) continue;                       // fcmp + b.gt: NaN stays a candidate
        if (bi == -1 || v < bv) { bi = (int)i; bv = v; }   // cset mi: a NaN best is never replaced
    }
    if (bi >= 0) f[(size_t)bi].valid = false;
    return bi;
}

std::vector<int> release_blurry(std::vector<FrameState>& f, int base, int ux, int method, int extra, const Tuning& t) {
    std::vector<int> rel;
    std::vector<float> sharp(f.size());
    for (size_t i = 0; i < f.size(); ++i)
        sharp[i] = temporal_weight((int)i - base, t) * (f[i].has_score ? f[i].score : 0.0f);
    int nv = count_valid(f);
    if (method == 2) {
        const float thr = sharp[(size_t)base] * t.mfm_blurry_ratio;
        const int over = count_valid(f) - t.mfm_blurry_keep;
        const int cnt = std::min(std::max(over, 0), t.mfm_blurry_max);
        if (over >= 1)
            for (int k = 0; k < cnt; ++k) {
                const int r = release_blurriest(f, base, sharp, thr);
                if (r == -1) break;
                rel.push_back(r);
            }
        return rel;
    }
    if (is_night_mode(ux)) return rel;                  // "Not discarding blurry frames in Night mode"
    int want = (int)((uint32_t)std::max(nv - extra, 0) / 6u) + extra;
    if (want >= nv) want = nv - 1;
    for (; want >= 1; --want) {
        const int r = release_blurriest(f, base, sharp, t.other_blurry_threshold);
        if (r != -1) rel.push_back(r);
    }
    return rel;
}

int least_sharp_keep(float snr, const Tuning& t) {
    // absl flags at their defaults: table enabled, cap -1 (none)
    int k;
    if (t.keep_snr[0] >= snr) k = t.keep_frames[0];
    else if (t.keep_snr[1] <= snr) k = t.keep_frames[1];
    else {
        const float a = (snr - t.keep_snr[0]) / (t.keep_snr[1] - t.keep_snr[0]);
        const float v = (1.0f - a) * (float)t.keep_frames[0] + a * (float)t.keep_frames[1];
        k = (int)std::lround((double)v);        // lroundf
    }
    return k;
}

std::vector<int> release_least_sharp(std::vector<FrameState>& f, int base, int ux, int method, float base_snr,
                                     const Tuning& t) {
    std::vector<int> rel;
    if (method != 2) return rel;
    const int nv = count_valid(f);
    int count = 0;
    if (ux != t.night_ux_mode) {
        const int keep = least_sharp_keep(base_snr, t);
        const int k = (keep <= nv && keep >= 1) ? keep : nv;
        count = std::max(nv - k, 0);
    }
    // 0xc2c5d0: repeatedly release the farther end (first valid before / last valid after the base)
    int lo = 0, hi = (int)f.size() - 1;
    for (int done = 0; done < count; ++done) {
        while (lo < base && !f[(size_t)lo].valid) ++lo;
        while (base < hi && !f[(size_t)hi].valid) --hi;
        const int pick = (base - lo <= hi - base) ? hi : lo;
        f[(size_t)pick].valid = false;
        rel.push_back(pick);
        if (lo == hi) break;
    }
    return rel;
}

bool tet_mismatch(float tet_frame, float tet_request, const Tuning& t) {
    return tet_frame / tet_request + -1.0f > t.tet_mismatch;
}

std::vector<int> merge_order(const std::vector<FrameState>& f, int base) {
    std::vector<int> v;
    for (size_t i = 0; i < f.size(); ++i) if (f[i].valid) v.push_back((int)i);
    auto it = std::find(v.begin(), v.end(), base);
    if (it != v.end()) std::rotate(v.begin(), it, v.end());
    return v;
}

}  // namespace sel71
