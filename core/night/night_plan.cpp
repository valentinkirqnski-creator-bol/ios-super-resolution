// night_plan.cpp - see night_plan.h. Our own code (the algorithm of RCam 8.4.167's Low Light planner,
// reproduced bit-exactly against the library on the PC; no RCam code). Float arithmetic follows RCam's operation
// order (single precision, no fused multiply-add: built with -ffp-contract=off); the absl::Duration parts use absl's
// integer / double algorithms.
#include "night_plan.h"

#include <algorithm>
#include <climits>
#include <cstdint>
#include <cmath>
#include <cstdio>
#include <cstring>

namespace nightmode {

const PlanTuning& default_tuning() {
    static const PlanTuning t = [] {
        PlanTuning p;
        // tripod schedule (the last exposure is max(Tuning+0x150, 4000) at run time)
        p.tripod_tbl = {{0.0f, 1.0f}, {1000.0f, 1.0f}, {1000.0f, 2.0f}, {4000.0f, 4.0f}, {4000.0f, 4.0f}};
        // handheld schedule without motion information
        p.default_tbl = {{0.0f, 1.0f},    {8.0f, 1.0f},    {8.0f, 4.0f},    {100.0f, 24.0f},
                         {200.0f, 42.0f}, {300.0f, 64.0f}, {400.0f, 86.0f}, {800.0f, 256.0f}};
        return p;
    }();
    return t;
}

// ------------------------------------------------------------------------------------------------ absl::Duration
// rep: hi = seconds (int64), lo = quarter nanoseconds [0, 4e9); infinite = (INT64_MAX / INT64_MIN, ~0u) as in absl
struct Dur { int64_t hi = 0; uint32_t lo = 0; };
static const int64_t kTicks = 4000000000LL;
static bool dur_inf(Dur d) { return d.lo == 0xffffffffu; }
static Dur dur_infinite(bool neg) { return neg ? Dur{INT64_MIN, 0xffffffffu} : Dur{INT64_MAX, 0xffffffffu}; }

static Dur dur_from_ticks(__int128 t) {
    int64_t hi = (int64_t)(t / kTicks);
    int64_t lo = (int64_t)(t % kTicks);
    if (lo < 0) { --hi; lo += kTicks; }
    return {hi, (uint32_t)lo};
}
// operator*(Duration, double): infinite in -> infinite out (sign of r xor sign of d); else absl ScaleDouble
static Dur dur_mul_d(Dur d, double r) {
    if (dur_inf(d) || !std::isfinite(r)) return dur_infinite(std::signbit(r) != (d.hi < 0));
    const double hi_doub = (double)d.hi * r;
    double lo_doub = (double)d.lo * r;
    double hi_int = 0;
    const double hi_frac = std::modf(hi_doub, &hi_int);
    lo_doub /= (double)kTicks;
    lo_doub += hi_frac;
    double lo_int = 0;
    const double lo_frac = std::modf(lo_doub, &lo_int);
    const double x = lo_frac * (double)kTicks;
    int64_t lo64 = (int64_t)(x < 0 ? std::ceil(x - 0.5) : std::floor(x + 0.5));
    // SafeAddRepHi(hi_int, lo_int) and SafeAddRepHi(hi64, lo64 / kTicks)
    const double c1 = hi_int + lo_int;
    if (c1 >= 9.2233720368547758e18) return dur_infinite(false);
    if (c1 <= -9.2233720368547758e18) return dur_infinite(true);
    int64_t hi64 = (int64_t)c1;
    const double c2 = (double)hi64 + (double)(lo64 / kTicks);
    if (c2 >= 9.2233720368547758e18) return dur_infinite(false);
    if (c2 <= -9.2233720368547758e18) return dur_infinite(true);
    hi64 = (int64_t)c2;
    lo64 %= kTicks;
    if (lo64 < 0) { --hi64; lo64 += kTicks; }
    return {hi64, (uint32_t)lo64};
}
static Dur dur_mul_i(Dur d, int64_t n) {
    if (dur_inf(d)) return dur_infinite((n < 0) != (d.hi < 0));
    return dur_from_ticks(((__int128)d.hi * kTicks + d.lo) * n);
}
static Dur dur_add(Dur a, Dur b) {
    if (dur_inf(a)) return a;
    if (dur_inf(b)) return b;
    int64_t hi = a.hi + b.hi;
    uint32_t lo = a.lo;
    if (lo >= kTicks - b.lo) { ++hi; lo = (uint32_t)(lo - kTicks); }
    lo += b.lo;
    return {hi, lo};
}
static bool dur_lt(Dur a, Dur b) { return a.hi != b.hi ? a.hi < b.hi : a.lo < b.lo; }
static double dur_ms(Dur d) {
    if (dur_inf(d)) return d.hi < 0 ? -INFINITY : INFINITY;
    return ((double)d.hi * 4e9 + (double)d.lo) / 4e6;
}
static const Dur kMs{0, 4000000};

// ------------------------------------------------------------------------------------------------ stages
float scene_motion(const PlanTuning& t, const PlanInput& in) {
    if (!in.motion_ef_enabled) return -1.0f;                 // default motion struct: expired -> -1
    if (!(in.motion_speed >= 0.0f)) return -1.0f;            // viewfinder results expired, LiveHdr speed invalid
    const float a = (float)std::hypot((double)t.hyp_w, (double)t.hyp_h);
    const float b = (float)std::hypot((double)t.motion_res[0], (double)t.motion_res[1]);
    return in.motion_speed * (a / b);
}

static void push(TetModel& m, float e, float g) { if (m.n < 16) { m.e[m.n] = e; m.g[m.n] = g; ++m.n; } }

TetModel payload_tet_model(const PlanTuning& t, float motion, int ux_mode, bool tripod) {
    TetModel m;
    const float t150 = t.max_exp_ms, t10c = t.max_gain;
    if (tripod) {
        for (size_t i = 0; i + 1 < t.tripod_tbl.size(); ++i) push(m, t.tripod_tbl[i].first, t.tripod_tbl[i].second);
        push(m, std::fmax(t150, t.tripod_tbl.back().first), t.tripod_tbl.back().second);
        push(m, std::fmax(t150, t.inf_exp), std::fmax(t10c, t.inf_gain));
        return m;
    }
    if (ux_mode != 4) return m;                              // only Night mode (ux_mode 4)
    if (motion < 0.0f) {                                     // default schedule
        for (auto& p : t.default_tbl) push(m, p.first, p.second);
        push(m, std::fmax(t150, t.inf_exp), std::fmax(t10c, t.inf_gain));
        return m;
    }
    // GenerateTetModelFromMotion
    float p[6];
    p[0] = ((t.motion_k / t.t0) * t.eighth) * t.k08;
    p[1] = t150;
    p[2] = t.mm_blur_px;
    p[3] = t.mm_gain_limit_exp;
    p[4] = t.mm_gain_at_max_exp;
    p[5] = t10c;
    const float lim = (motion == 0.0f) ? INFINITY : p[2] / motion;
    float E = (p[1] < lim) ? p[1] : lim;
    if (lim < p[0]) E = p[0];
    const bool valid = !(p[3] > p[5]) && !(p[0] > p[1]) && !(p[4] < p[3]) && !(p[4] > p[5]);
    push(m, t.default_tbl[0].first, t.default_tbl[0].second);    // (0, 1)
    push(m, E, 1.0f);
    if (valid) {
        push(m, E, p[3]);
        push(m, p[1], p[4]);
        push(m, p[1], p[5]);
    } else {
        push(m, E, p[5]);
    }
    push(m, std::fmax(p[1], t.inf_exp), std::fmax(p[5], t.inf_gain));
    return m;
}

// FactorizeTetInternal
struct FacOpts { float min_exp, max_exp, max_gain; bool b0c, b0d; };

static void factorize_internal(const PlanTuning& t, const TetModel& m, const FacOpts& o, float tet, float ref,
                               float fps, float x, float& out_e, float& out_g) {
    const float s8 = o.min_exp, s14 = o.max_exp;
    float r = ref / tet;
    r = std::fmax(r, 1.0f);                                  // fmaxnm
    const float s15 = o.max_gain / r;
    float ce[16], cg[16];
    for (int i = 0; i < m.n; ++i) {
        const float e = m.e[i];
        float v = (e > s14) ? s14 : e;
        if (e < s8) v = s8;
        ce[i] = v;
        cg[i] = (m.g[i] < s15) ? m.g[i] : s15;
    }
    const float first_tet = cg[0] * ce[0];
    if (first_tet * t.tet_low_tol > tet) { out_e = s8; out_g = 1.0f; return; }   // "TET to factor ... below"
    float exp = ce[m.n - 1], g = cg[m.n - 1];
    if (m.n >= 2) {
        const float s5 = (first_tet > tet) ? first_tet : tet;
        for (int i = 1; i < m.n; ++i) {
            const float pe = ce[i - 1], pg = cg[i - 1], e = ce[i], gi = cg[i];
            const float s11 = pg * pe;
            if (s11 > s5) continue;
            const float s12 = e * gi;
            if (s12 < s5) continue;
            if (!(s11 > 0.0f) || !(s12 > 0.0f)) {
                exp = s5 / pg;
                g = pg;
            } else {
                float tt = 0.0f;
                if (!(std::fabs(s12 - s11) < t.log_eps)) tt = std::log(s5 / s11) / std::log(s12 / s11);
                float c = (tt > 1.0f) ? 1.0f : tt;
                if (tt < 0.0f) c = 0.0f;
                const float le = std::log(e / pe);
                const float lg = std::log(gi / pg);
                exp = pe * std::exp(le * c);
                g = pg * std::exp(lg * c);
            }
            break;
        }
    }
    if (o.b0d && fps > 0.0f && !(x < 1.0f)) {
        const float p = t.fps_ms / fps;
        if (p < exp) {
            const float n = (float)std::llround(exp / p);     // fcvtas
            float s0 = p * n, s1 = 0;
            bool sub = true;
            if (!(s0 > s14)) {
                s1 = g * (exp / s0);
                sub = !(s1 >= 1.0f);
            }
            if (sub) { s0 = s0 - p; s1 = g * (exp / s0); }
            if (!(s0 > s14 || s1 > s15)) { g = s1; exp = s0; }
        }
    }
    const float gg = (s15 < g) ? s15 : g;
    float e2 = (s14 < exp) ? s14 : exp;
    if (s8 > exp) e2 = s8;
    out_e = e2;
    out_g = std::fmax(gg, 1.0f);
}

// FactorizeTet
static void factorize(const PlanTuning& t, const TetModel& m, const FacOpts& o, float tet, float ref, float fps,
                      float x, float& out_e, float& out_g) {
    const float mx = o.max_exp * o.max_gain;
    float tc = (mx < tet) ? mx : tet;
    if (o.min_exp > tet) tc = o.min_exp;
    float e1, g1, e2, g2;
    factorize_internal(t, m, o, tet, ref, fps, x, e1, g1);
    factorize_internal(t, m, o, ref, ref, fps, x, e2, g2);
    if (e2 < e1 || !o.b0c) { out_e = e1; out_g = g1; return; }
    float e = (e2 > tc) ? tc : e2;
    float s8 = tc / e;
    if (o.b0d && fps > 0.0f && !(x < 1.0f)) {
        const float p = t.fps_ms / fps;
        if (p < e) {
            const float n = (float)std::llround(e / p);
            float s3 = p * n;
            float s4 = s8 * (e / s3);
            bool sub;
            if (s4 < 1.0f) sub = true;
            else sub = !(s3 <= o.max_exp);
            if (sub) { s3 = s3 - p; s4 = s8 * (e / s3); }
            if (!(s3 > o.max_exp || s4 > o.max_gain)) { e = s3; s8 = s4; }
        }
    }
    out_e = e;
    out_g = s8;
}

double max_capture_time_ms(const PlanTuning& t, const PlanInput& in, int keep) {
    const float base = in.tripod ? in.tripod_max_total_ms : t.max_shot_ms;
    Dur d1 = dur_mul_d(kMs, (double)base);
    const float nf = in.night_factor;
    if (!(nf > 0.0f)) return dur_ms(d1);
    const float e = (in.readout_ms <= in.md_exposure_ms) ? in.md_exposure_ms : in.readout_ms;
    Dur d2 = dur_mul_i(dur_mul_d(kMs, (double)e), (int64_t)keep);
    Dur dmin = dur_lt(d1, d2) ? d1 : d2;
    Dur a = dur_mul_d(dmin, (double)(1.0f - nf));
    Dur b = dur_mul_d(d1, (double)nf);
    return dur_ms(dur_add(a, b));
}

// ------------------------------------------------------------------------------------------------ burst build
struct Entry { PlanFrame f; int mn = 0, mx = 0, cnt = -1; };

static float frame_dur(const PlanInput& in, const Entry& e) {
    return (in.readout_ms <= e.f.exposure_ms) ? e.f.exposure_ms : in.readout_ms;
}
static double total_of(const PlanInput& in, const std::vector<Entry>& es) {     // double accumulator
    double tot = 0.0;
    for (auto& e : es)
        if (e.cnt > 0) tot = tot + (double)frame_dur(in, e) * (double)e.cnt;
    return tot;
}

static PlanFrame make_request(float exp, float gain, const PlanInput& in) {
    PlanFrame f;
    f.exposure_ms = exp;
    float maxa = 0.0f;
    if (in.max_analog_iso > 0.0f && in.min_iso > 0.0f) maxa = in.max_analog_iso / in.min_iso;
    f.analog_gain = (gain <= maxa) ? gain : maxa;
    f.digital_gain = gain / f.analog_gain;
    return f;
}

PlanResult plan(const PlanTuning& t, const PlanInput& in) {
    PlanResult R;
    if (!(in.short_tet > 0.0f) || !(in.long_tet > 0.0f)) { R.note = "invalid AE results"; return R; }
    // ---- tuning copy: max exposure capped by the options
    float max_exp = t.max_exp_ms;
    if (in.opt_max_exp_ms > 0.0f) max_exp = (max_exp <= in.opt_max_exp_ms) ? max_exp : in.opt_max_exp_ms;
    // ---- TetModel
    R.motion = scene_motion(t, in);
    const bool use_tripod = in.tripod && !in.has_md70;
    R.model = payload_tet_model(t, R.motion, in.ux_mode, use_tripod);
    if (R.model.n == 0) { R.note = "ux_mode not reproduced"; return R; }
    // ---- factorisation options (on the capped tuning copy)
    FacOpts o;
    o.min_exp = ((t.motion_k / t.t0) * t.eighth) * t.k08;
    o.max_exp = max_exp;
    o.max_gain = t.max_gain;
    o.b0c = true;
    o.b0d = t.fps_snap;
    // ---- merge method / keep count
    int method;
    if (in.merge_method_override != 4) method = in.merge_method_override;
    else if (in.allow_spatial_rgb) method = in.zoom < 1.5f ? 2 : 3;
    else method = in.allow_mfm ? 1 : 2;
    R.merge_method = method;
    int keep = in.opt_max_frames;
    if (keep < 1) keep = (method >= 0 && method < 4) ? t.keep_count[method] : t.keep_count[0];
    R.keep = keep;
    // ---- max capture time
    const float cap_full = (float)max_capture_time_ms(t, in, keep);
    float cap = cap_full;
    if (in.opt_max_total_ms > 0.0f) cap = (cap_full <= in.opt_max_total_ms) ? cap_full : in.opt_max_total_ms;
    R.max_capture_ms = cap;
    // ---- requests and ranges
    auto gen = [&](const FacOpts& oo, std::vector<Entry>& es) {
        float e, g;
        factorize(t, R.model, oo, in.short_tet, in.long_tet, in.md94, in.md98, e, g);
        es.clear();
        Entry en; en.f = make_request(e, g, in);
        es.push_back(en);
    };
    auto ranges = [&](std::vector<Entry>& es) {
        // max: distribute `keep` payload frames up to the options' max, leftover to the smallest count (no shasta
        // bracketing frames: every entry is a payload frame)
        std::vector<int> mx(es.size(), 0);
        int n1 = 0, tot = 0;
        bool progress = true;
        while (tot < keep && progress) {
            progress = false;
            for (size_t i = 0; i < es.size() && tot < keep; ++i)
                if (n1 < in.opt_max_short) { ++n1; ++mx[i]; ++tot; progress = true; }
        }
        while (tot < keep && !mx.empty()) {
            size_t k = 0;
            for (size_t i = 1; i < mx.size(); ++i) if (mx[i] < mx[k]) k = i;
            ++mx[k]; ++tot;
        }
        for (size_t i = 0; i < es.size(); ++i) {
            int mn = in.opt_min_short;
            if ((in.allow_mfm || in.merge_method_override == 1 || in.merge_method_override == 3 ||
                 in.allow_spatial_rgb) && mn < 7)
                mn = 6;
            es[i].mn = std::min(mn, mx[i]);
            es[i].mx = mx[i];
        }
    };
    auto greedy = [&](std::vector<Entry>& es) {
        const double lim = (double)(cap * t.fit_tol);
        double tot = total_of(in, es);
        if (!(tot < lim)) return;
        bool progress;
        do {
            progress = false;
            for (auto& e : es) {
                const double d = (double)frame_dur(in, e);
                if (!(tot + d > lim) && e.cnt >= 0 && e.cnt < e.mx) { ++e.cnt; tot = tot + d; progress = true; }
            }
        } while (progress && tot < lim);
    };
    std::vector<Entry> es;
    gen(o, es);
    ranges(es);
    bool done = false;
    for (auto& e : es) e.cnt = e.mx;
    if (total_of(in, es) <= (double)cap) done = true;
    if (!done) {
        for (auto& e : es) e.cnt = e.mn;
        if (total_of(in, es) < (double)cap) {
            greedy(es);
            const float rem = cap - (float)total_of(in, es);
            for (auto& e : es) {
                const float d = frame_dur(in, e);
                if (e.cnt >= 0 && std::fabs(rem - d) <= rem && e.cnt < e.mx) { ++e.cnt; break; }
            }
            if (total_of(in, es) <= (double)cap) done = true;
        }
    }
    if (!done) {
        //: the largest exposure with which the counts fit (double arithmetic as RCam)
        float newmax = 0.0f;
        {
            int n = 0;
            for (auto& e : es) n += std::max(e.cnt, 0);
            if (n != 0) {
                const double tot = total_of(in, es);
                if (!(tot > (double)cap)) {
                    newmax = es[0].f.exposure_ms;
                    for (size_t i = 1; i < es.size(); ++i)
                        if (newmax < es[i].f.exposure_ms) newmax = es[i].f.exposure_ms;
                } else {
                    std::vector<const Entry*> L;
                    for (auto& e : es) if (e.f.exposure_ms > in.readout_ms) L.push_back(&e);
                    std::stable_sort(L.begin(), L.end(), [](const Entry* a, const Entry* b) {
                        return a->f.exposure_ms > b->f.exposure_ms; });
                    if (!L.empty()) {
                        double excess = tot - (double)cap;
                        const double eps = (double)(cap * t.fit_eps);
                        double cur = (double)L[0]->f.exposure_ms;
                        int cnt = 0;
                        for (size_t i = 0; i < L.size(); ++i) {
                            const float next_e = (i + 1 < L.size()) ? L[i + 1]->f.exposure_ms : in.readout_ms;
                            cnt += std::max(L[i]->cnt, 0);
                            if (cnt == 0) { cur = (double)next_e; continue; }
                            const double d4 = (double)cnt;
                            const double d5 = cur - excess / d4;
                            const double d3 = (d5 < (double)next_e) ? (double)next_e : d5;
                            excess = excess - (cur - d3) * d4;
                            cur = d3;
                            if (!(excess > eps)) break;
                        }
                        newmax = (excess > eps) ? 0.0f : (float)cur;
                    }
                }
            }
        }
        if (!(newmax > 0.0f)) { R.note = "no max exposure fits the capture time"; return R; }
        FacOpts o2 = o;
        o2.max_exp = (newmax <= o.max_exp) ? newmax : o.max_exp;
        gen(o2, es);
        ranges(es);
        for (auto& e : es) e.cnt = e.mn;
        greedy(es);
    }
    // ---- emit round-robin
    bool any = true;
    while (any) {
        any = false;
        for (auto& e : es)
            if (e.cnt > 0) { R.frames.push_back(e.f); --e.cnt; any = true; }
    }
    // ---- post: digital gain forced to 1 unless the tuning applies it
    if (!t.apply_dgain)
        for (auto& f : R.frames) f.digital_gain = 1.0f;
    R.ok = true;
    return R;
}


// ------------------------------------------------------------------------------------------------ the app side
Shot plan_shot(const Metering& m, const Device& dev, float gyro_rad_s, bool tripod, const ImageMotion* image) {
    Shot s;
    if (!(dev.min_iso > 0) || !(dev.max_iso >= dev.min_iso) || !(dev.max_exposure_s > 0) ||
        !(dev.max_exposure_s >= dev.min_exposure_s)) {
        s.why = "no device exposure limits";
        return s;
    }
    if (!(m.exposure_s > 0) || !(m.iso > 0)) {
        s.why = "no metering (exposure / ISO)";
        return s;
    }
    // TET at gain 1 (= the lowest ISO): the auto exposure's exposure x ISO, corrected by how far the scene is from the
    // AE target (the AE stops short of its target in the dark, at its own longest preview exposure / highest ISO).
    // The correction is limited to +-4 EV.
    const double off = std::min(4.0, std::max(-4.0, (double)m.target_offset_ev));
    const double tet = m.exposure_s * 1000.0 * ((double)m.iso / (double)dev.min_iso) * std::exp2(-off);
    s.tet_ms = (float)tet;

    PlanInput in;
    in.short_tet = m.short_tet_ms > 0.0f ? std::min(m.short_tet_ms, s.tet_ms) : s.tet_ms;
    in.long_tet = s.tet_ms;
    in.md_exposure_ms = (float)(m.exposure_s * 1000.0);
    in.ux_mode = 4;
    in.allow_mfm = true;            // merged with the multi-frame merge
    in.opt_max_frames = kNightMaxFrames;
    in.night_factor = -1.0f;
    in.min_iso = dev.min_iso;
    in.max_analog_iso = dev.max_iso;
    in.tripod = tripod;
    in.tripod_max_total_ms = kNightTripodTotalMs;
    // motion: RCam's filtered motion speed is in px / ms of the 64 x 48 motion image; from the gyro: angular speed x
    // focal length (px of the 4032-wide frame) / 1000 = px / ms at full size, x hypot(64, 48) / hypot(4032, 3024)
    if (gyro_rad_s >= 0.0f && dev.focal_px > 0.0f) {
        const double full = (double)gyro_rad_s * (double)dev.focal_px / 1000.0;
        s.motion = (float)(full * std::hypot(64.0, 48.0) / std::hypot(4032.0, 3024.0));
    }
    // the picture's own motion: a subject faster than kSubjectMin leaves the tripod schedule and sets the speed
    const bool measured = image && image->ok;
    const float subject = measured && image->subject > 0.0f ? image->subject : 0.0f;
    if (subject > 0.0f) {
        tripod = false;
        in.tripod = false;
        s.motion = std::max(s.motion, (float)(subject * std::hypot(64.0, 48.0) / std::hypot(4032.0, 3024.0)));
    }
    in.motion_speed = s.motion;
    PlanTuning t = default_tuning();
    t.max_exp_ms = std::min(tripod ? kNightTripodMaxMs : kNightHandheldMaxMs, (float)(dev.max_exposure_s * 1000.0));
    t.max_gain = std::max(t.max_gain, std::min(kNightMaxIso, dev.max_iso) / dev.min_iso);
    const PlanResult r = plan(t, in);
    if (!r.ok || r.frames.empty()) {
        s.why = r.note.empty() ? "the planner produced no frames" : r.note;
        return s;
    }
    const PlanFrame& f = r.frames[0];          // one payload exposure: every frame is the same
    s.plan_exposure_ms = f.exposure_ms;
    s.plan_gain = f.analog_gain * f.digital_gain;
    const double want_s = (double)f.exposure_ms / 1000.0;
    const double e = std::min(std::max(want_s, dev.min_exposure_s), dev.max_exposure_s);
    // where the device caps the exposure, the rest of the planned TET goes into the ISO (then capped too)
    const double iso = (double)dev.min_iso * (double)s.plan_gain * (want_s / e);
    const double iso_c = std::min(std::max(iso, (double)dev.min_iso), (double)dev.max_iso);
    s.clamped = e != want_s || iso_c != iso;
    s.exposure_s = e;
    s.iso = (float)iso_c;
    s.frames = (int)r.frames.size();
    s.under_ev = (float)std::max(0.0, std::log2(tet / (e * 1000.0 * iso_c / (double)dev.min_iso)));
    if (!(s.under_ev > 0.05f)) s.under_ev = 0.0f;
    char b[320];
    std::snprintf(b, sizeof b, "Night plan: %d x %.1f ms at ISO %.0f%s (TET %.1f ms, %s, %.0f ms max capture), %.1f EV below the metering%s",
                  s.frames, e * 1000.0, iso_c, s.clamped ? " (device-capped)" : "", (double)s.tet_ms,
                  subject > 0.0f ? "moving subject" : tripod ? "tripod" : r.motion >= 0 ? "gyro motion" : "no motion input", (double)r.max_capture_ms,
                  (double)s.under_ev, m.short_tet_ms > 0.0f ? "" : " (highlights not measured)");
    s.note = b;
    s.ok = true;
    return s;
}

ImageMotion image_motion(const uint16_t* a, const uint16_t* b, int w, int h, int stride, const float black[4], int white,
                         double dt_ms) {
    ImageMotion r;
    const int gw = w / 8, gh = h / 8;
    if (!a || !b || gw < 96 || gh < 96 || stride < w || !(dt_ms > 1.0) || white <= 0) { r.note = "no usable frames"; return r; }
    // brightness at 1/8 size, square root (even noise)
    auto grey = [&](const uint16_t* raw) {
        std::vector<float> g((size_t)gw * gh);
        const float bl = 0.25f * (black[0] + black[1] + black[2] + black[3]), inv = 1.0f / std::max(1.0f, (float)white - bl);
        for (int y = 0; y < gh; ++y)
            for (int x = 0; x < gw; ++x) {
                uint32_t s = 0;
                for (int j = 0; j < 8; ++j) {
                    const uint16_t* p = raw + (size_t)(8 * y + j) * stride + 8 * x;
                    for (int i = 0; i < 8; ++i) s += p[i];
                }
                g[(size_t)y * gw + x] = std::sqrt(std::max(0.0f, ((float)s / 64.0f - bl) * inv) + 1e-4f);
            }
        // 1 2 1 both ways: without it fine texture, folded by the reduction, seems to move on its own
        std::vector<float> t(g);
        for (int y = 0; y < gh; ++y)
            for (int x = 1; x < gw - 1; ++x) {
                const float* p = &g[(size_t)y * gw + x];
                t[(size_t)y * gw + x] = 0.25f * (p[-1] + 2.0f * p[0] + p[1]);
            }
        for (int y = 1; y < gh - 1; ++y)
            for (int x = 0; x < gw; ++x) {
                const float* p = &t[(size_t)y * gw + x];
                g[(size_t)y * gw + x] = 0.25f * (p[-gw] + 2.0f * p[0] + p[gw]);
            }
        return g;
    };
    const std::vector<float> A = grey(a), B = grey(b);
    constexpr int kBlock = 16, kStep = 8, kReach = 7;     // 1/8-size pixels: up to 56 px of the frame beyond the shared shift
    // the noise: differences to the neighbours in the smoothest fifth of the picture
    std::vector<float> d;
    for (int y = 1; y < gh - 1; y += 3)
        for (int x = 1; x < gw - 1; x += 3) {
            const size_t i = (size_t)y * gw + x;
            d.push_back(std::fabs(A[i] - 0.25f * (A[i - 1] + A[i + 1] + A[i - gw] + A[i + gw])));
        }
    std::nth_element(d.begin(), d.begin() + d.size() / 5, d.end());
    const float noise = std::max(d[d.size() / 5] * 7.0f, 1.0e-3f);
    // the shared shift, up to 1/8 of the picture: at 1/64 size first, then at 1/8 size around it
    int sx = 0, sy = 0;
    {
        const int qw = gw / 8, qh = gh / 8;
        auto small = [&](const std::vector<float>& g) {
            std::vector<float> q((size_t)qw * qh);
            for (int y = 0; y < qh; ++y)
                for (int x = 0; x < qw; ++x) {
                    float s = 0;
                    for (int j = 0; j < 8; ++j)
                        for (int i = 0; i < 8; ++i) s += g[(size_t)(8 * y + j) * gw + 8 * x + i];
                    q[(size_t)y * qw + x] = s / 64.0f;
                }
            return q;
        };
        const std::vector<float> qa = small(A), qb = small(B);
        auto cost = [](const std::vector<float>& p, const std::vector<float>& q, int W, int H, int dx, int dy, int step) {
            double c = 0;
            int n = 0;
            for (int y = std::max(0, -dy); y < std::min(H, H - dy); y += step)
                for (int x = std::max(0, -dx); x < std::min(W, W - dx); x += step) {
                    const float e = std::fabs(p[(size_t)y * W + x] - q[(size_t)(y + dy) * W + x + dx]);
                    c += std::min(e, 0.08f);
                    ++n;
                }
            return c / std::max(1, n);
        };
        const int R = std::max(2, qw / 8);
        double best = 1e30;
        int cx0 = 0, cy0 = 0;
        for (int dy = -R; dy <= R; ++dy)
            for (int dx = -R; dx <= R; ++dx) {
                const double c = cost(qa, qb, qw, qh, dx, dy, 1);
                if (c < best) { best = c; cx0 = dx; cy0 = dy; }
            }
        best = 1e30;
        for (int step = 4; step >= 1; step -= 3) {   // +-12 in steps of 4, then +-3 in steps of 1
            const int ox = step == 4 ? 8 * cx0 : sx, oy = step == 4 ? 8 * cy0 : sy;
            best = 1e30;
            for (int j = -3; j <= 3; ++j)
                for (int i = -3; i <= 3; ++i) {
                    const double c = cost(A, B, gw, gh, ox + i * step, oy + j * step, 3);
                    if (c < best) { best = c; sx = ox + i * step; sy = oy + j * step; }
                }
        }
    }
    struct Block { int x, y; float dx, dy, best; std::vector<float> cost; };
    std::vector<Block> bl;
    const int cols = (gw - kBlock - 2 * kReach) / kStep + 1, rows = (gh - kBlock - 2 * kReach) / kStep + 1;
    std::vector<uint8_t> gone((size_t)cols * rows, 0);   // blocks that are nowhere in the second frame
    for (int y = kReach; y + kBlock + kReach <= gh; y += kStep)
        for (int x = kReach; x + kBlock + kReach <= gw; x += kStep) {
            if (x + sx < kReach || y + sy < kReach || x + sx + kBlock + kReach > gw || y + sy + kBlock + kReach > gh) continue;
            double sxx = 0, syy = 0, sxy = 0;
            for (int j = 1; j < kBlock - 1; ++j)
                for (int i = 1; i < kBlock - 1; ++i) {
                    const size_t k = (size_t)(y + j) * gw + x + i;
                    const double gx = 0.5 * (A[k + 1] - A[k - 1]), gy = 0.5 * (A[k + gw] - A[k - gw]);
                    sxx += gx * gx; syy += gy * gy; sxy += gx * gy;
                }
            const double tr = sxx + syy, det = sxx * syy - sxy * sxy;
            const double weak = 0.5 * tr - std::sqrt(std::max(0.0, 0.25 * tr * tr - det));   // structure in both directions
            if (!(weak > 98.0 * 4.0 * noise * noise)) continue;
            float cost[2 * kReach + 1][2 * kReach + 1];
            int bx = 0, by = 0;
            float best = 1e30f;
            for (int dy = -kReach; dy <= kReach; ++dy)
                for (int dx = -kReach; dx <= kReach; ++dx) {
                    float c = 0;
                    for (int j = 0; j < kBlock; ++j) {
                        const float *p = &A[(size_t)(y + j) * gw + x], *q = &B[(size_t)(y + j + dy + sy) * gw + x + dx + sx];
                        for (int i = 0; i < kBlock; ++i) c += (p[i] - q[i]) * (p[i] - q[i]);
                    }
                    cost[dy + kReach][dx + kReach] = c;
                    if (c < best) { best = c; bx = dx; by = dy; }
                }
            // found again only if what is left is not far above the noise, relative to the block's own contrast
            if (best > 256.0f * 2.0f * noise * noise * 2.0f + 0.2f * (float)tr) {
                if (best > 256.0f * 2.0f * noise * noise * 4.0f + 0.5f * (float)tr) gone[(size_t)((y - kReach) / kStep) * cols + (x - kReach) / kStep] = 1;
                continue;
            }
            Block o{x, y, (float)(bx + sx), (float)(by + sy), best, std::vector<float>(&cost[0][0], &cost[0][0] + (2 * kReach + 1) * (2 * kReach + 1))};
            auto fine = [](float l, float c, float h2) { const float q = l - 2.0f * c + h2; return q > 1e-12f ? std::min(0.5f, std::max(-0.5f, 0.5f * (l - h2) / q)) : 0.0f; };
            if (std::abs(bx) < kReach) o.dx += fine(cost[by + kReach][bx + kReach - 1], best, cost[by + kReach][bx + kReach + 1]);
            if (std::abs(by) < kReach) o.dy += fine(cost[by + kReach - 1][bx + kReach], best, cost[by + kReach + 1][bx + kReach]);
            bl.push_back(std::move(o));
        }
    r.blocks = (int)bl.size();
    if (bl.size() < 30) { r.note = "too little structure"; return r; }
    // the shared motion: shift + roll + scale as a plane per axis, refitted without the blocks that do not follow it
    std::vector<uint8_t> in(bl.size(), 1);
    double cx[3] = {0, 0, 0}, cy[3] = {0, 0, 0};
    {
        std::vector<float> vx, vy;
        for (auto& o : bl) { vx.push_back(o.dx); vy.push_back(o.dy); }
        std::nth_element(vx.begin(), vx.begin() + vx.size() / 2, vx.end());
        std::nth_element(vy.begin(), vy.begin() + vy.size() / 2, vy.end());
        cx[0] = vx[vx.size() / 2];
        cy[0] = vy[vy.size() / 2];
    }
    auto at = [&](const double c[3], const Block& o) { return c[0] + c[1] * (o.x - gw * 0.5) + c[2] * (o.y - gh * 0.5); };
    for (int pass = 0; pass < 4; ++pass) {
        const double lim = pass < 2 ? 0.75 : 0.35;
        double n = 0, S[6] = {0}, X[3] = {0}, Y[3] = {0};
        for (size_t i = 0; i < bl.size(); ++i) {
            const double ex = bl[i].dx - at(cx, bl[i]), ey = bl[i].dy - at(cy, bl[i]);
            in[i] = ex * ex + ey * ey < lim * lim;
            if (!in[i]) continue;
            const double u = bl[i].x - gw * 0.5, v = bl[i].y - gh * 0.5;
            n += 1; S[0] += u; S[1] += v; S[2] += u * u; S[3] += u * v; S[4] += v * v;
            X[0] += bl[i].dx; X[1] += u * bl[i].dx; X[2] += v * bl[i].dx;
            Y[0] += bl[i].dy; Y[1] += u * bl[i].dy; Y[2] += v * bl[i].dy;
        }
        if (n < 20) break;
        const double m[9] = {n, S[0], S[1], S[0], S[2], S[3], S[1], S[3], S[4]};
        const double c0 = m[4] * m[8] - m[5] * m[7], c1 = m[5] * m[6] - m[3] * m[8], c2 = m[3] * m[7] - m[4] * m[6];
        const double det = m[0] * c0 + m[1] * c1 + m[2] * c2;
        if (!(std::fabs(det) > 1e-3)) break;
        const double q[9] = {c0, m[2] * m[7] - m[1] * m[8], m[1] * m[5] - m[2] * m[4], c1, m[0] * m[8] - m[2] * m[6],
                             m[2] * m[3] - m[0] * m[5], c2, m[1] * m[6] - m[0] * m[7], m[0] * m[4] - m[1] * m[3]};
        for (int k = 0; k < 3; ++k) {
            cx[k] = (q[3 * k] * X[0] + q[3 * k + 1] * X[1] + q[3 * k + 2] * X[2]) / det;
            cy[k] = (q[3 * k] * Y[0] + q[3 * k + 1] * Y[1] + q[3 * k + 2] * Y[2]) / det;
        }
    }
    double hand = 0;
    for (auto& o : bl) hand += std::hypot(at(cx, o), at(cy, o));
    r.hand = (float)(8.0 * hand / (double)bl.size() / dt_ms);
    // the subject: blocks off the shared motion with a neighbour that moves alike
    std::vector<int> grid((size_t)cols * rows, -1);
    for (size_t i = 0; i < bl.size(); ++i) grid[(size_t)((bl[i].y - kReach) / kStep) * cols + (bl[i].x - kReach) / kStep] = (int)i;
    std::vector<float> sp;
    for (auto& o : bl) {
        const double ex = o.dx - at(cx, o), ey = o.dy - at(cy, o), e = std::hypot(ex, ey);
        if (e < 0.45) continue;
        // the shared motion must explain this block clearly worse than its own does
        const int hx = std::min(kReach, std::max(-kReach, (int)std::lround(at(cx, o)) - sx));
        const int hy = std::min(kReach, std::max(-kReach, (int)std::lround(at(cy, o)) - sy));
        float shared = 1e30f;
        for (int j = std::max(-kReach, hy - 1); j <= std::min(kReach, hy + 1); ++j)
            for (int i = std::max(-kReach, hx - 1); i <= std::min(kReach, hx + 1); ++i)
                if (std::hypot(i + sx - at(cx, o), j + sy - at(cy, o)) < 0.8) shared = std::min(shared, o.cost[(size_t)(j + kReach) * (2 * kReach + 1) + i + kReach]);
        const bool own = std::hypot(ex, ey) < 1.2 || shared > 1.5f * o.best + 60.0f * noise * noise;
        if (!own) continue;
        const int gx = (o.x - kReach) / kStep, gy = (o.y - kReach) / kStep;
        int alike = 0;
        for (int j = -1; j <= 1; ++j)
            for (int i = -1; i <= 1; ++i) {
                if ((!i && !j) || gx + i < 0 || gx + i >= cols || gy + j < 0 || gy + j >= rows) continue;
                const int k = grid[(size_t)(gy + j) * cols + gx + i];
                if (k < 0) continue;
                const double fx = bl[(size_t)k].dx - at(cx, bl[(size_t)k]), fy = bl[(size_t)k].dy - at(cy, bl[(size_t)k]);
                if (std::hypot(fx - ex, fy - ey) < 0.35 + 0.25 * e) ++alike;
            }
        if (alike >= 2) sp.push_back((float)e);
    }
    const size_t need = std::max<size_t>(6, bl.size() * 15 / 1000);
    r.subject_share = (float)sp.size() / (float)bl.size();
    if (sp.size() >= need) {
        std::nth_element(sp.begin(), sp.begin() + (sp.size() - 1) * 3 / 4, sp.end());
        const float px = 8.0f * sp[(sp.size() - 1) * 3 / 4];
        if (px >= kSubjectMinPx) r.subject = (float)(px / dt_ms);
    }
    // a part of the picture that is gone: too fast for the search (or something moved in front of it)
    size_t lost = 0;
    for (int y = 0; y < rows; ++y)
        for (int x = 0; x < cols; ++x) {
            if (!gone[(size_t)y * cols + x]) continue;
            int n = 0;
            for (int j = std::max(0, y - 1); j <= std::min(rows - 1, y + 1); ++j)
                for (int i = std::max(0, x - 1); i <= std::min(cols - 1, x + 1); ++i) n += gone[(size_t)j * cols + i];
            lost += n >= 4;
        }
    r.lost_share = (float)lost / (float)(bl.size() + lost);
    if (lost >= std::max<size_t>(12, need)) r.subject = std::max(r.subject, (float)(8.0 * kReach / dt_ms));
    r.ok = true;
    char s[200];
    std::snprintf(s, sizeof s, "picture motion over %.0f ms: hand %.3f, subject %.3f px/ms (%.1f %% of %d blocks, %.1f %% gone)", dt_ms,
                  (double)r.hand, (double)r.subject, 100.0 * r.subject_share, r.blocks, 100.0 * r.lost_share);
    r.note = s;
    return r;
}

float highlight_level(const uint16_t* raw, int w, int h, int stride, const float black[4], int white) {
    if (!raw || w < 64 || h < 64 || stride < w || white <= 0) return -1.0f;
    float inv[4];
    for (int i = 0; i < 4; ++i) {
        if (!((float)white - black[i] > 1.0f)) return -1.0f;
        inv[i] = 1.0f / (16.0f * ((float)white - black[i]));
    }
    constexpr int kBins = 1024;
    std::vector<uint32_t> hist(kBins, 0);
    uint32_t n = 0;
    for (int y = 0; y + 8 <= h; y += 8)
        for (int x = 0; x + 8 <= w; x += 8) {
            uint32_t s[4] = {0, 0, 0, 0};
            for (int j = 0; j < 8; ++j) {
                const uint16_t* p = raw + (size_t)(y + j) * stride + x;
                uint32_t* q = s + 2 * (j & 1);
                for (int i = 0; i < 8; i += 2) { q[0] += p[i]; q[1] += p[i + 1]; }
            }
            float m = 0.0f;
            for (int i = 0; i < 4; ++i) m = std::max(m, ((float)s[i] - 16.0f * black[i]) * inv[i]);
            ++hist[std::min(kBins - 1, (int)(m * (float)(kBins - 1) + 0.5f))];
            ++n;
        }
    const uint32_t above = n / 1000;
    uint32_t c = 0;
    for (int b = kBins - 1; b >= 0; --b)
        if ((c += hist[b]) > above) return (float)b / (float)(kBins - 1);
    return 0.0f;
}

double protected_exposure(double metered, double frame, float level) {
    if (!(metered > 0.0)) return metered;
    const double lo = metered / 8.0;
    if (!(frame > 0.0) || level < 0.0f) return metered;        // not measured
    if (level >= 0.98f) return lo;                             // clipped: the real level is unknown
    return std::min(metered, std::max(lo, frame * 0.9 / std::max((double)level, 1e-3)));
}

}  // namespace nightmode
