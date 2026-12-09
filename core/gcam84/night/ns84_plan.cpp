// COPIED unchanged from C:/Users/valen/gcam84_repro/night/ns/src/ns84_plan.cpp (2026-12-09 21:1x; bit-exact vs Google / the JVM oracle) for
// the app's Night Sight / Astrophotography mode (core/nightsight84_app.h).
// ns84_plan.cpp - see ns84_plan.h.  Our own code written from the observed behaviour / disassembly of
// GCam 8.4.167 (no Google code); every constant is read from libgcastartup.so at run time (load_plan_tuning).
// Float arithmetic follows GCam's operation order (single precision, no fused multiply-add: build with
// -ffp-contract=off); the absl::Duration parts use absl's integer / double algorithms.
#include "ns84_plan.h"

#include <algorithm>
#include <cmath>
#include <climits>
#include <cstring>

#include "ns84_lib.h"

namespace ns84plan {

using ns84lib::Lib;

// ------------------------------------------------------------------------------------------------ constants
static bool pair_at(const Lib& L, uint32_t adrp, uint32_t ldr, std::pair<float, float>& p) {
    uint32_t a;
    if (!L.adrp_ldr_target(adrp, ldr, a)) return false;
    p = {L.f32(a), L.f32(a + 4)};
    return true;
}
static bool movf(const Lib& L, uint32_t a, uint32_t b, float& f) {
    uint64_t v = 0;
    if (!L.movz(a, v)) return false;
    if (b && !L.movk(b, v)) return false;
    uint32_t u = (uint32_t)v;
    std::memcpy(&f, &u, 4);
    return true;
}
static bool fmovf(const Lib& L, uint32_t a, float& f) {
    double d;
    if (!L.fmov_imm(a, d)) return false;
    f = (float)d;
    return true;
}

bool load_plan_tuning(const std::string& lib_path, PlanTuning& t, std::string& err, const std::string& device) {
    const Lib* L = ns84lib::get(lib_path, err);
    if (!L) return false;
    bool ok = true;
    const bool pixel4 = device == "flame" || device == "coral";
    if (!pixel4 && device != "blueline" && device != "crosshatch") { err = "planner tuning: unknown device " + device; return false; }
    t.device = device;
    if (pixel4) ok &= movf(*L, 0x2977120, 0x2977124, t.t0);          // GetTuning flame / coral (main sensor): 18.28
    else ok &= movf(*L, 0x297720c, 0x2977210, t.t0);                  // GetTuning blueline / crosshatch: 17.6108
    {   // Tuning ctor: ldr d0 <- 0x363430 (adrp 0x29742d8 / ldr 0x29742dc) -> +0xd0 (motion metering resolution)
        uint32_t a;
        ok &= L->adrp_ldr_target(0x29742d8, 0x29742dc, a);
        if (ok) { std::memcpy(&t.motion_res[0], &L->d[a], 4); std::memcpy(&t.motion_res[1], &L->d[a + 4], 4); }
    }
    // Tuning+0x100: the blueline path stores wzr ("strb wzr, [x19, #0x100]" at 0x2976910) -> digital gain off
    if (L->u32(0x2976910) != 0x3904027fu) ok = false;   // strb wzr, [x19, #0x100]
    t.apply_dgain = false;
    ok &= movf(*L, 0x2974340, 0, t.max_gain);                         // Tuning+0x10c = 102
    if (pixel4) ok &= movf(*L, 0x2977104, 0x2977108, t.max_exp_ms);  // Tuning+0x150 = 333 (flame / coral)
    else ok &= movf(*L, 0x2977260, 0, t.max_exp_ms);                  // Tuning+0x150 = 200 (blueline / crosshatch)
    {   int64_t one = 0; ok &= L->mov_imm(0x29767f8, one); t.fps_snap = one != 0; }   // Tuning+0x154 = 1
    {   // Tuning ctor: ldr q0 <- 0x36beb0 (adrp 0x2974390 / ldr 0x29743a4), stored at +0x184
        uint32_t a; ok &= L->adrp_ldr_target(0x2974390, 0x29743a4, a);
        if (ok) t.max_shot_ms = L->f32(a);
    }
    ok &= movf(*L, 0x29731e0, 0x29731e4, t.motion_k);                 // 10.974895 (GetPayloadBurstTetModel ux 4)
    ok &= fmovf(*L, 0x29731f4, t.eighth);                             // 0.125
    ok &= movf(*L, 0x29731ec, 0x29731f8, t.k08);                      // 0.8
    {   std::pair<float, float> p; ok &= pair_at(*L, 0x2973210, 0x2973214, p);   // (4, 40)
        t.mm_blur_px = p.first; t.mm_gain_limit_exp = p.second; }
    ok &= movf(*L, 0x2973218, 0, t.mm_gain_at_max_exp);               // 80
    {   // tables
        static const uint32_t def[][2] = {{0x29734b8, 0x29734bc}, {0x29734d4, 0x29734d8}, {0x29734ec, 0x29734f0},
                                          {0x2973504, 0x2973508}, {0x297351c, 0x2973520}, {0x2973534, 0x2973538},
                                          {0x297354c, 0x2973550}, {0x2973564, 0x2973568}};
        static const uint32_t tri[][2] = {{0x29735d4, 0x29735d8}, {0x29735f0, 0x29735f4}, {0x2973608, 0x297360c},
                                          {0x2973620, 0x2973624}};
        t.default_tbl.clear(); t.tripod_tbl.clear();
        for (auto& a : def) { std::pair<float, float> p; ok &= pair_at(*L, a[0], a[1], p); t.default_tbl.push_back(p); }
        for (auto& a : tri) { std::pair<float, float> p; ok &= pair_at(*L, a[0], a[1], p); t.tripod_tbl.push_back(p); }
        float e4000 = 0, g4 = 0;
        ok &= movf(*L, 0x297363c, 0, e4000);
        ok &= movf(*L, 0x297364c, 0, g4);
        t.tripod_tbl.push_back({e4000, g4});      // (fmaxnm(Tuning+0x150, 4000), 4) - the exposure is taken at run time
    }
    ok &= movf(*L, 0x297357c, 0x2973584, t.inf_exp);                  // 99999
    ok &= movf(*L, 0x29734c0, 0, t.inf_gain);                         // 256
    ok &= movf(*L, 0x2a5d4cc, 0x2a5d4d0, t.tet_low_tol);              // 0.9999
    ok &= movf(*L, 0x2a5d674, 0x2a5d678, t.log_eps);                  // 1e-4
    ok &= movf(*L, 0x2a5d750, 0, t.fps_ms);                           // 1000
    ok &= fmovf(*L, 0x28086fc, t.shasta_default);                     // 4
    {   // keep count per merge method: jump table 0x88bbbf, base 0x1ef4bc4 (select84 reads the same)
        const uint8_t* jt = &L->d[0x88bbbf];
        int64_t dflt = 0;
        ok &= L->mov_imm(0x1ef4bbc, dflt);                             // "mov w0, #6" before the branch
        for (int m = 0; m < 4; ++m) {
            const uint32_t at = 0x1ef4bc4 + 4u * jt[m];
            int64_t v = 0;
            t.keep_count[m] = L->mov_imm(at, v) ? (int)v : (int)dflt;  // targets without a mov keep the default
        }
    }
    {   uint64_t v = 0;                                                // hypot(4032, 3024) operands (f64 movz/movk)
        double d;
        ok &= L->movz(0x1ecba88, v) && L->movk(0x1ecba90, v); std::memcpy(&d, &v, 8); t.hyp_w = (float)d;
        v = 0; ok &= L->movz(0x1ecba8c, v) && L->movk(0x1ecba94, v); std::memcpy(&d, &v, 8); t.hyp_h = (float)d;
    }
    t.fit_tol = 0; t.fit_eps = 0;
    {   // 1.000001 in 0x2807e00 and 1e-6 in 0x2807184 (literal loads)
        ok &= movf(*L, 0x2807e14, 0x2807e18, t.fit_tol);
        ok &= movf(*L, 0x2807348, 0x280734c, t.fit_eps);
    }
    if (!ok) { err = "planner constants not found (not libgcastartup.so 8.4.167?)"; return false; }
    t.ok = true;
    return true;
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
    if (ux_mode != 4) return m;                              // only Night Sight (ux_mode 4) is reproduced
    if (motion < 0.0f) {                                     // default schedule 0x297349c
        for (auto& p : t.default_tbl) push(m, p.first, p.second);
        push(m, std::fmax(t150, t.inf_exp), std::fmax(t10c, t.inf_gain));
        return m;
    }
    // GenerateTetModelFromMotion 0x299d978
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

// FactorizeTetInternal 0x2a5d408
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

// FactorizeTet 0x2a5d280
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
static double total_of(const PlanInput& in, const std::vector<Entry>& es) {     // double accumulator (0x2807ffc..)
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
    f.type = 1;
    return f;
}

PlanResult plan(const PlanTuning& t, const PlanInput& in) {
    PlanResult R;
    if (!(in.short_tet > 0.0f) || !(in.long_tet > 0.0f)) { R.note = "invalid AE results"; return R; }
    if (in.shasta_enabled) { R.note = "shasta bracketing not reproduced"; return R; }
    // ---- tuning copy: max exposure capped by the options
    float max_exp = t.max_exp_ms;
    if (in.opt_max_exp_ms > 0.0f) max_exp = (max_exp <= in.opt_max_exp_ms) ? max_exp : in.opt_max_exp_ms;
    // ---- TetModel
    R.motion = scene_motion(t, in);
    const bool use_tripod = in.tripod && !in.has_md70;
    R.model = payload_tet_model(t, R.motion, in.ux_mode, use_tripod);
    if (R.model.n == 0) { R.note = "ux_mode not reproduced"; return R; }
    // ---- factorisation options (0x297425c on the capped tuning copy)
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
    else if (in.shasta_enabled && in.shasta_force) method = 2;
    else method = in.allow_sabre ? 1 : 2;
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
        // max: distribute `keep` frames (types 1 / 3 up to the options' max), leftover to the smallest count
        std::vector<int> mx(es.size(), 0);
        int n1 = 0, n3 = 0, tot = 0;
        bool progress = true;
        while (tot < keep && progress) {
            progress = false;
            for (size_t i = 0; i < es.size() && tot < keep; ++i) {
                if (es[i].f.type == 3) { if (n3 < in.opt_max_brk) { ++n3; ++mx[i]; ++tot; progress = true; } }
                else if (es[i].f.type == 1) { if (n1 < in.opt_max_short) { ++n1; ++mx[i]; ++tot; progress = true; } }
            }
        }
        while (tot < keep && !mx.empty()) {
            size_t k = 0;
            for (size_t i = 1; i < mx.size(); ++i) if (mx[i] < mx[k]) k = i;
            ++mx[k]; ++tot;
        }
        for (size_t i = 0; i < es.size(); ++i) {
            int mn;
            if (es[i].f.type == 3) mn = in.opt_min_brk;
            else if (es[i].f.type == 1) {
                mn = in.opt_min_short;
                if ((in.allow_sabre || in.merge_method_override == 1 || in.merge_method_override == 3 ||
                     in.allow_spatial_rgb) && mn < 7)
                    mn = 6;
            } else mn = 0;
            es[i].mn = std::min(mn, mx[i]);
            es[i].mx = mx[i];
        }
    };
    auto greedy = [&](std::vector<Entry>& es) {             // 0x2807e00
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
        // 0x2807184: the largest exposure with which the counts fit (double arithmetic as GCam)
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
    // ---- emit round-robin (0x29075c0)
    bool any = true;
    while (any) {
        any = false;
        for (auto& e : es)
            if (e.cnt > 0) { R.frames.push_back(e.f); --e.cnt; any = true; }
    }
    // ---- post (BuildPayloadBurstSpec): digital gain forced to 1 unless Tuning+0x100
    if (!t.apply_dgain)
        for (auto& f : R.frames) f.digital_gain = 1.0f;
    R.ok = true;
    return R;
}

}  // namespace ns84plan
