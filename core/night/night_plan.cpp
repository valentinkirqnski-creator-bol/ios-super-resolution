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
Shot plan_shot(const Metering& m, const Device& dev, float gyro_rad_s, bool tripod) {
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
                  tripod ? "tripod" : r.motion >= 0 ? "gyro motion" : "no motion input", (double)r.max_capture_ms,
                  (double)s.under_ev, m.short_tet_ms > 0.0f ? "" : " (highlights not measured)");
    s.note = b;
    s.ok = true;
    return s;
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
