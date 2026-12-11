// ns71_plan.cpp - see ns71_plan.h.  Our own code written from the observed behaviour / disassembly of
// RCam 7.1.015 (no Google code); every constant is read from libgcastartup.so at run time (load_plan_tuning).
// Float arithmetic follows RCam's operation order in single precision (build with -ffp-contract=off); the
// comparisons keep the AArch64 condition semantics of each FCMP + branch / select (NaN behaviour included).
#include "ns71_plan.h"

#include <algorithm>
#include <climits>
#include <cmath>
#include <cstring>

#include "ns71_lib.h"

namespace ns71plan {

using ns71lib::Lib;

// ------------------------------------------------------------------------------------------------ helpers
// AArch64 FCMP conditions (unordered = either operand NaN)
static inline bool un(float a, float b) { return std::isnan(a) || std::isnan(b); }
static inline bool c_mi(float a, float b) { return a < b; }                    // less
static inline bool c_gt(float a, float b) { return a > b; }                    // greater
static inline bool c_hi(float a, float b) { return a > b || un(a, b); }        // greater or unordered
static inline bool c_ls(float a, float b) { return a <= b; }                   // less or equal
static inline bool c_lt(float a, float b) { return a < b || un(a, b); }        // less or unordered
static inline bool c_le(float a, float b) { return a <= b || un(a, b); }       // less, equal or unordered
static inline bool c_ge(float a, float b) { return a >= b; }                   // greater or equal
static inline bool c_pl(float a, float b) { return !(a < b); }                 // not less
// FMAX (NaN propagating), FMAXNM / FMINNM (number preferred); +0 > -0
static float fmax_a(float a, float b) {
    if (std::isnan(a)) return a;
    if (std::isnan(b)) return b;
    if (a == 0.0f && b == 0.0f) return std::signbit(a) ? b : a;
    return a > b ? a : b;
}
static float fmaxnm_a(float a, float b) {
    if (std::isnan(a)) return std::isnan(b) ? a : b;
    if (std::isnan(b)) return a;
    return fmax_a(a, b);
}
static float fminnm_a(float a, float b) {
    if (std::isnan(a)) return std::isnan(b) ? a : b;
    if (std::isnan(b)) return a;
    if (a == 0.0f && b == 0.0f) return std::signbit(a) ? a : b;
    return a < b ? a : b;
}
// FCVTZS (W): round toward zero, saturating, NaN -> 0
static int32_t fcvtzs(float x) {
    if (std::isnan(x)) return 0;
    if (x >= 2147483648.0f) return INT32_MAX;
    if (x <= -2147483648.0f) return INT32_MIN;
    return (int32_t)x;
}
// RCam's round-half-away: x > 0 ? (int)(x + 0.5) : -(int)(0.5 - x)   (the "x > 0" test is FCMP + B.LE)
static int32_t round_ha(float x) {
    if (!c_le(x, 0.0f)) return fcvtzs(x + 0.5f);
    return (int32_t)(0u - (uint32_t)fcvtzs(0.5f - x));
}
// libm: the emulator oracle evaluates logf / expf in double and rounds (bionic's logf / expf can differ by 1 ulp)
static float logf_(float x) { return (float)std::log((double)x); }
static float expf_(float x) { return (float)std::exp((double)x); }
static float bits(uint32_t u) { float f; std::memcpy(&f, &u, 4); return f; }

// ------------------------------------------------------------------------------------------------ constants
static bool ldr_f(const Lib& L, uint32_t adrp, uint32_t ldr, float& f) {
    uint32_t a;
    if (!L.adrp_ldr_target(adrp, ldr, a)) return false;
    f = L.f32(a);
    return true;
}
static bool ldr_pair(const Lib& L, uint32_t adrp, uint32_t ldr, std::pair<float, float>& p) {
    uint32_t a;
    if (!L.adrp_ldr_target(adrp, ldr, a)) return false;
    p = {L.f32(a), L.f32(a + 4)};
    return true;
}
static bool movf(const Lib& L, uint32_t a, uint32_t b, float& f) {
    uint64_t v = 0;
    if (!L.movz(a, v)) return false;
    if (b && !L.movk(b, v)) return false;
    f = bits((uint32_t)v);
    return true;
}
static bool fmovf(const Lib& L, uint32_t a, float& f) {
    double d;
    if (!L.fmov_imm(a, d)) return false;
    f = (float)d;
    return true;
}
static bool movi(const Lib& L, uint32_t a, int& v) {
    int64_t x;
    if (!L.mov_imm(a, x)) return false;
    v = (int)x;
    return true;
}
static bool movw_plus(const Lib& L, uint32_t mov, uint32_t addsub, float& f) {   // mov w9, #imm ; add/sub w9, #imm
    int64_t v, d;
    if (!L.mov_imm(mov, v) || !L.addsub_imm(addsub, d)) return false;
    f = bits((uint32_t)(v + d));
    return true;
}

bool load_plan_tuning(const std::string& lib_path, PlanTuning& t, std::string& err, const std::string& device) {
    const Lib* L = ns71lib::get(lib_path, err);
    if (!L) return false;
    const bool p4 = device == "flame" || device == "coral";
    if (!p4 && device != "blueline" && device != "crosshatch") { err = "planner tuning: unknown device " + device; return false; }
    t = PlanTuning();
    t.device = device;
    bool ok = true;
    int fail_line = 0;
#define CK(x) do { if (!(x)) { if (!fail_line) fail_line = __LINE__; ok = false; } } while (0)
    // ---- GetTuning (0x125e6cc, per device) and the Tuning ctor 0xc02aa4
    if (p4) {
        CK(movf(*L, 0x125f754, 0x125f758, t.t0));                  // str [x19] at 0x125f760
        CK(movf(*L, 0x125f73c, 0x125f740, t.max_exp));             // str [x19, #0xc8] at 0x125f748
    } else {
        CK(movf(*L, 0x125f7f8, 0x125f7fc, t.t0));                  // str [x1], #0x10 at 0x125f80c
        CK(movf(*L, 0x125f848, 0, t.max_exp));                     // str [x19, #0xc8] at 0x125f854
    }
    {   uint32_t tb; CK(L->adrp_add_target(0x125e54c, 0x125e550, tb));   // lens facing per sensor id
        if (ok) t.lens_facing = L->i32(tb + 0); }
    CK(L->u32(0x125f1d4) == 0xb900b27fu);                           // str wzr, [x19, #0xb0]
    t.allow_dgain = 0.0f;
    {   uint32_t q; CK(L->adrp_ldr_target(0xc02ae8, 0xc02aec, q));   // ctor: q -> +0xb0 (1, 16.6, 16.6, 102)
        if (ok) t.max_gain = L->f32(q + 12); }
    {   uint64_t v = 0; CK(L->movz(0xc02af0, v) && L->movk(0xc02af4, v) && L->movk(0xc02af8, v) && L->movk(0xc02afc, v));
        t.noise_k = bits((uint32_t)(v >> 32)); }                       // str x8, [x19, #0xc0]: (9.3, 66217)
    {   int one = 0; CK(movi(*L, 0x125f030, one)); t.antibanding = one != 0; }   // strb w9, [x19, #0xcc]
    CK(ldr_f(*L, 0x125e580, 0x125e590, t.thr[0]));                 // stp s11, s10, [x19, #0xe8]
    CK(ldr_f(*L, 0x125e584, 0x125e594, t.thr[1]));
    CK(ldr_f(*L, 0x125e588, 0x125e598, t.thr[2]));                 // stp s9, s8, [x19, #0xf0]
    CK(ldr_f(*L, 0x125e58c, 0x125e59c, t.thr[3]));
    {   uint32_t q; CK(L->adrp_ldr_target(0xc02b34, 0xc02b3c, q));   // ctor: q -> +0xf0 (.., .., 6000, 16000)
        if (ok) { t.max_handheld_ms = L->f32(q + 8); t.tripod_max_exp = L->f32(q + 12); } }
    CK(fmovf(*L, 0xce6414, t.ux4_gain_scale));                       // ux adjust: fmul by 2.5
    // ---- options 0x126010c / GetPayloadBurstTetModel 0x125d850 / tripod 0x125dd34 / motion 0x127d600
    CK(ldr_f(*L, 0x1260124, 0x1260128, t.motion_k));
    CK(fmovf(*L, 0x1260140, t.eighth));
    CK(ldr_f(*L, 0x1260130, 0x1260134, t.k08));
    {   std::pair<float, float> p; CK(ldr_pair(*L, 0x125d948, 0x125d950, p)); t.mm_blur = p.first; t.mm_gain_limit = p.second; }
    CK(movf(*L, 0x125d954, 0, t.mm_gain_at_max));
    {   static const uint32_t ux4[][2] = {{0x125daf0, 0x125daf4}, {0x125db08, 0x125db0c}, {0x125db20, 0x125db24},
                                          {0x125db38, 0x125db3c}, {0x125db50, 0x125db54}, {0x125db68, 0x125db6c},
                                          {0x125db78, 0x125db84}, {0x125db88, 0x125db8c}};
        static const uint32_t tri[][2] = {{0x125dd50, 0x125dd54}, {0x125dd68, 0x125dd6c}, {0x125dd7c, 0x125dd84},
                                          {0x125dd88, 0x125dd8c}};
        for (auto& a : ux4) { std::pair<float, float> p; CK(ldr_pair(*L, a[0], a[1], p)); t.ux4_tbl.push_back(p); }
        for (auto& a : tri) { std::pair<float, float> p; CK(ldr_pair(*L, a[0], a[1], p)); t.tripod_tbl.push_back(p); }
    }
    CK(ldr_f(*L, 0x125dda0, 0x125dda4, t.tripod_e4000));
    CK(movf(*L, 0x125ddd4, 0, t.tripod_g4));
    CK(ldr_f(*L, 0x125dba0, 0x125dba4, t.inf_exp));
    CK(ldr_f(*L, 0x125dba8, 0x125dbac, t.inf_gain));
    {   std::pair<float, float> p; CK(ldr_pair(*L, 0x127d6e4, 0x127d6e8, p)); t.zero_one[0] = p.first; t.zero_one[1] = p.second; }
    { int64_t v = 0; CK(L->mov_imm(0x127d6fc, v)); t.one = bits((uint32_t)v); }   // mov w9, #0x3f800000 (orr)
    {   float a = 0, b = 0, c = 0, d = 0;                               // motion-model / tripod finals = the ux-4 ones
        CK(ldr_f(*L, 0x127d768, 0x127d774, a) && ldr_f(*L, 0x127d758, 0x127d75c, b));
        CK(ldr_f(*L, 0x125dda8, 0x125ddac, c) && ldr_f(*L, 0x125ddc4, 0x125ddc8, d));
        CK(a == t.inf_exp && c == t.inf_exp && b == t.inf_gain && d == t.inf_gain); }
    // ---- FactorizeTet 0x12886e0 / 0x128887c
    CK(ldr_f(*L, 0x1288934, 0x1288938, t.tet_low_tol));
    CK(ldr_f(*L, 0x1288ae4, 0x1288ae8, t.log_eps));
    CK(fmovf(*L, 0x1288aa8, t.period_50));
    CK(ldr_f(*L, 0x1288a9c, 0x1288aa0, t.period_60));
    {   float a = 0, b = 0; CK(fmovf(*L, 0x1288794, a) && ldr_f(*L, 0x1288788, 0x128878c, b));
        CK(a == t.period_50 && b == t.period_60); }
    // ---- gyro max exposure 0x125e1e8
    CK(ldr_f(*L, 0x125e214, 0x125e21c, t.gy_k09));
    CK(ldr_f(*L, 0x125e228, 0x125e244, t.gy_1000));
    CK(movf(*L, 0x125e224, 0, t.gy_e1000));
    CK(movw_plus(*L, 0x125e27c, 0x125e290, t.gy_exp[0][0]));        // rear + OIS: 500, 333.33
    CK(movf(*L, 0x125e29c, 0x125e2a0, t.gy_exp[0][1]));
    CK(movw_plus(*L, 0x125e2ac, 0x125e2c8, t.gy_exp[1][0]));        // rear, no OIS: 400, 250
    CK(movw_plus(*L, 0x125e2d4, 0x125e2d8, t.gy_exp[1][1]));
    CK(movw_plus(*L, 0x125e2ac, 0x125e2f0, t.gy_exp[2][0]));        // front: 350, 150
    CK(movf(*L, 0x125e2fc, 0, t.gy_exp[2][1]));
    // ---- frame count 0xc51114 / build 0xc2e41c
    CK(ldr_f(*L, 0xc51334, 0xc51338, t.fc_signal));
    CK(movi(*L, 0xc51358, t.fc_min));
    {   uint64_t v = 0; CK(L->movz(0xc513a4, v) && L->movk(0xc513a8, v)); t.fc_div6 = (int64_t)(int32_t)(uint32_t)v; }
    {   int a = 0, b = 0; CK(movi(*L, 0xc2e8b0, a) && movi(*L, 0xc2ee6c, b) && a == b); t.min_frames = b;
        const int g = L->i32(0x3edf54);                                 // global read through GOT 0x23c9250
        t.min_frames_mfm = g > a ? g : a; }
    // ---- noise model functor (Tuning+0x10 std::function, operator() at vtable+0x30)
    if (!p4) {                                                          // 0x1261fc8
        t.noise_kind = 1;
        t.ch_a[0] = 0;
        CK(L->cmp_imm(0x1261ff8, t.ch_a[1]));
        CK(ldr_f(*L, 0x1261fc8, 0x1261fe4, t.nA[0]) && ldr_f(*L, 0x1261fcc, 0x1261fe8, t.nA[1]));
        CK(ldr_f(*L, 0x1261fd0, 0x1261fec, t.nA[2]) && ldr_f(*L, 0x1261fd4, 0x1261ff0, t.nA[3]));
        CK(ldr_f(*L, 0x1262000, 0x1262010, t.nB[0]) && ldr_f(*L, 0x1262004, 0x1262014, t.nB[1]));
        CK(ldr_f(*L, 0x1262008, 0x1262018, t.nB[2]) && ldr_f(*L, 0x126200c, 0x126201c, t.nB[3]));
    } else {                                                            // 0x12621a4, captured table built at 0x125f764
        t.noise_kind = 2;
        auto q2 = [&](uint32_t a1, uint32_t l1, uint32_t a2, uint32_t l2, double* o) {
            uint32_t x, y;
            if (!L->adrp_ldr_target(a1, l1, x) || !L->adrp_ldr_target(a2, l2, y)) return false;
            o[0] = L->f64(x); o[1] = L->f64(x + 8); o[2] = L->f64(y); o[3] = L->f64(y + 8);
            return true;
        };
        CK(q2(0x125f774, 0x125f778, 0x125f77c, 0x125f780, t.fA));   // functor +0x08
        CK(q2(0x125f784, 0x125f788, 0x125f78c, 0x125f790, t.fB));   // +0x30
        CK(q2(0x125f794, 0x125f79c, 0x125f7a0, 0x125f7a8, t.fC));   // +0x50
        CK(q2(0x125f7ac, 0x125f7b4, 0x125f7b8, 0x125f7c0, t.fD));   // +0x70
        CK(movf(*L, 0x125f7c4, 0, t.fk));                             // +0x28
    }
    if (!ok) { err = "planner constants not found (not libgcastartup.so 7.1.015?), check at ns71_plan.cpp:" + std::to_string(fail_line); return false; }
#undef CK
    t.ok = true;
    return true;
}

// ------------------------------------------------------------------------------------------------ stages
float gyro_max_exposure(const PlanTuning& t, float tripod_max_exp, float gyro, float cap, bool has_ois) {
    float x = gyro;
    if (c_mi(gyro, 0.0f)) x = t.thr[3];
    const float s1 = t.thr[1] * t.gy_k09;
    float sp[4], ex[4];
    sp[0] = c_mi(s1, t.thr[0]) ? t.thr[0] : s1;
    ex[0] = c_gt(tripod_max_exp, t.gy_1000) ? tripod_max_exp : t.gy_e1000;
    sp[1] = t.thr[1]; ex[1] = t.gy_e1000;
    const int k = t.lens_facing == 1 ? (has_ois ? 0 : 1) : 2;
    sp[2] = t.thr[2]; ex[2] = t.gy_exp[k][0];
    sp[3] = t.thr[3]; ex[3] = t.gy_exp[k][1];
    // std::sort by speed (keys distinct for the shipped tunings)
    int idx[4] = {0, 1, 2, 3};
    std::stable_sort(idx, idx + 4, [&](int a, int b) { return c_mi(sp[a], sp[b]); });
    float S[4], E[4];
    for (int i = 0; i < 4; ++i) { S[i] = sp[idx[i]]; E[i] = ex[idx[i]]; }
    float v;
    if (c_ge(S[0], x)) v = E[0];
    else if (c_ls(S[3], x)) v = E[3];
    else {
        int lo = 0, len = 4;                     // upper_bound: first speed > x
        while (len != 0) {
            const int half = len >> 1;
            if (c_gt(S[lo + half], x)) len = half;
            else { lo = lo + half + 1; len = len - half - 1; }
        }
        const int u = lo;                         // 1..3
        const float t_ = (x - S[u - 1]) / (S[u] - S[u - 1]);
        v = E[u] * t_ + E[u - 1] * (1.0f - t_);
    }
    if (!c_ls(cap, 0.0f)) v = c_gt(v, cap) ? cap : v;
    return v;
}

static void push(TetModel& m, float e, float g) { if (m.n < 16) { m.e[m.n] = e; m.g[m.n] = g; ++m.n; } }

TetModel payload_tet_model(const PlanTuning& t, float max_exp, float max_gain, float motion, bool tripod_schedule) {
    TetModel m;
    if (tripod_schedule) {                                   // 0x125dd34
        for (auto& p : t.tripod_tbl) push(m, p.first, p.second);
        push(m, fmaxnm_a(max_exp, t.tripod_e4000), t.tripod_g4);
        push(m, fmax_a(max_exp, t.inf_exp), fmax_a(max_gain, t.inf_gain));
        return m;
    }
    if (c_lt(motion, 0.0f)) {                                // ux 4 fixed schedule
        for (auto& p : t.ux4_tbl) push(m, p.first, p.second);
        push(m, fmax_a(max_exp, t.inf_exp), fmax_a(max_gain, t.inf_gain));
        return m;
    }
    // GenerateTetModelFromMotion 0x127d600 with MotionTetModelOptions from 0x125d904
    float p[6];
    p[0] = ((t.motion_k / t.t0) * t.eighth) * t.k08;
    p[1] = max_exp;
    p[2] = t.mm_blur;
    p[3] = t.mm_gain_limit;
    p[4] = t.mm_gain_at_max;
    p[5] = max_gain;
    const float lim = p[2] / motion;
    const float m1 = c_mi(lim, p[1]) ? lim : p[1];
    const float E = c_mi(p[0], m1) ? m1 : p[0];
    const bool valid = !c_hi(p[3], p[5]) && !c_lt(p[4], p[3]) && !c_hi(p[4], p[5]);
    push(m, t.zero_one[0], t.zero_one[1]);
    push(m, E, t.one);
    if (valid) {
        push(m, E, p[3]);
        push(m, p[1], p[4]);
        push(m, p[1], p[5]);
    } else {
        push(m, E, p[5]);
    }
    push(m, fmax_a(p[1], t.inf_exp), fmax_a(p[5], t.inf_gain));
    return m;
}

// FactorizeTet options (0x126010c)
struct FacOpts { float min_exp, max_exp, max_analog, max_gain; bool b10, antibanding, b12; };

// FactorizeTetInternal 0x128887c -> (exposure, analog, digital)
static void factorize_internal(const PlanTuning& t, const TetModel& m, const FacOpts& o, float tet, float ref,
                               int flicker, float& out_e, float& out_a, float& out_d) {
    const float s8 = o.min_exp, s12 = o.max_exp;
    const float r = fmaxnm_a(ref / tet, 1.0f);
    const float s14 = o.max_gain / r;
    const float s5 = c_mi(s14, o.max_analog) ? s14 : o.max_analog;
    float ce[16] = {0}, cg[16] = {0};
    for (int i = 0; i < m.n; ++i) {
        float v = c_mi(m.e[i], s12) ? m.e[i] : s12;
        v = c_gt(v, s8) ? v : s8;
        ce[i] = v;
        cg[i] = c_mi(m.g[i], s14) ? m.g[i] : s14;
    }
    const float first = cg[0] * ce[0];
    if (!c_le(first * t.tet_low_tol, tet)) { out_e = s8; out_a = 1.0f; out_d = 1.0f; return; }  // "TET to factor .. below"
    const float x = c_gt(first, tet) ? first : tet;
    float exp = ce[m.n - 1], gain = cg[m.n - 1];
    for (int i = 1; i < m.n; ++i) {
        const float pe = ce[i - 1], pg = cg[i - 1], e = ce[i], g = cg[i];
        const float s15 = pg * pe;
        if (c_lt(x, s15)) continue;
        const float s13 = e * g;
        if (!c_ls(x, s13)) continue;
        if (c_ls(s15, 0.0f) || c_ls(s13, 0.0f)) {            // a waypoint with TET 0
            exp = x / pg;
            gain = pg;
        } else {
            float c = 0.0f;
            if (!c_lt(std::fabs(s13 - s15), t.log_eps)) c = logf_(x / s15) / logf_(s13 / s15);
            c = fmaxnm_a(fminnm_a(c, 1.0f), 0.0f);
            const float le = logf_(e / pe);
            const float lg = logf_(g / pg);
            exp = pe * expf_(le * c);
            gain = pg * expf_(lg * c);
        }
        break;
    }
    if ((flicker | 1) == 3 && o.antibanding) {
        const float P = flicker == 2 ? t.period_50 : t.period_60;
        if (!c_le(exp, P)) {
            float s1 = P * (float)round_ha(exp / P);
            float s2 = 0.0f;
            bool sub;
            if (c_gt(s1, s12)) sub = true;
            else { s2 = (exp / s1) * gain; sub = !c_pl(s2, 1.0f); }
            if (sub) { s1 = s1 - P; s2 = (exp / s1) * gain; }
            if (!(c_hi(s1, s12) || c_hi(s2, s14))) { gain = s2; exp = s1; }
        }
    }
    float dig = 1.0f;
    float g6 = gain;
    if (!c_ls(g6, s5)) {
        const float s0 = c_mi(s14, g6) ? s14 : g6;
        dig = s0 / s5;
        g6 = s5;
    }
    float e0 = c_gt(s12, exp) ? exp : s12;
    e0 = c_gt(e0, s8) ? e0 : s8;
    out_e = e0;
    out_a = fmaxnm_a(c_mi(g6, s5) ? g6 : s5, 1.0f);
    out_d = dig;
}

// FactorizeTet 0x12886e0
static void factorize(const PlanTuning& t, const TetModel& m, const FacOpts& o, float tet, float ref, int flicker,
                      float& out_e, float& out_a, float& out_d) {
    float e1, a1, d1, e2, a2, d2;
    factorize_internal(t, m, o, tet, ref, flicker, e1, a1, d1);
    factorize_internal(t, m, o, ref, ref, flicker, e2, a2, d2);
    if (c_mi(e2, e1) || !o.b10) { out_e = e1; out_a = a1; out_d = d1; return; }
    float E = c_gt(e2, tet) ? tet : e2;
    float G = tet / E;
    if ((flicker | 1) == 3 && o.antibanding) {
        const float P = flicker == 2 ? t.period_50 : t.period_60;
        if (c_mi(P, E)) {
            const float q = E / P;
            float s5 = P * (float)round_ha(q);
            float s6 = 0.0f;
            bool sub;
            const bool pos = !c_le(q, 0.0f);
            if (pos ? !c_le(s5, o.max_exp) : c_gt(s5, o.max_exp)) sub = true;
            else { s6 = G * (E / s5); sub = !c_pl(s6, 1.0f); }
            if (sub) { s5 = s5 - P; s6 = G * (E / s5); }
            if (!(c_hi(s5, o.max_exp) || c_hi(s6, o.max_gain))) { E = s5; G = s6; }
        }
    }
    const float A = c_mi(G, o.max_analog) ? G : o.max_analog;
    out_e = E;
    out_a = A;
    out_d = G / A;
}

// noise model functor (Tuning+0x10): (channel, analog, digital) -> (scale, offset)
static void noise_functor(const PlanTuning& t, int c, float a, float d, float& scale, float& offset) {
    if (t.noise_kind == 1) {
        const float* k = (c == t.ch_a[0] || c == t.ch_a[1]) ? t.nA : t.nB;   // (k5, k2, k4, k3)
        const float s6 = a * a, s7 = d * d;
        scale = k[1] + d * (a * k[0]);
        offset = s7 * (k[3] + s6 * k[2]);
    } else {
        const double kd = (double)t.fk;
        const float s4 = (float)(t.fA[c] * kd);
        const float s0 = (float)((t.fC[c] * kd) * kd);
        scale = d * (a * s4) + (float)t.fB[c];
        offset = (d * d) * ((a * a) * s0 + (float)t.fD[c]);
    }
}

int noise_frame_count(const PlanTuning& t, const PlanInput& in, float analog, float digital) {
    float ms = 0.0f, mo = 0.0f;
    if (t.noise_kind != 0) {
        for (int c = 0; c < 4; ++c) {
            float s, o;
            noise_functor(t, c, analog, digital, s, o);
            ms = c_mi(ms, s) ? s : ms;
            mo = c_mi(mo, o) ? o : mo;
        }
    } else {                                                  // metering frame's DNG noise model, gain-scaled
        float s1 = fmaxnm_a(in.dng_noise[0], 0.0f), s2 = fmaxnm_a(in.dng_noise[1], 0.0f);
        for (int c = 1; c < 4; ++c) {
            s1 = c_mi(s1, in.dng_noise[2 * c]) ? in.dng_noise[2 * c] : s1;
            s2 = c_mi(s2, in.dng_noise[2 * c + 1]) ? in.dng_noise[2 * c + 1] : s2;
        }
        const float r = (analog * digital) / (in.md_analog * in.md_digital);
        const float r2 = r * r;
        const double d1 = (double)r2 / (double)r;
        ms = (float)((double)s1 * d1);
        mo = (float)((double)s2 * (double)r2);
    }
    float v = mo + ms * t.fc_signal;
    v = t.noise_k * v;
    v = v * (in.long_tet / in.short_tet);
    const int N = in.max_payload_frames;
    const int lo3 = N < t.fc_min ? N : t.fc_min;
    int cnt = round_ha(v);
    cnt = cnt < N ? cnt : N;
    const int lo = lo3 < cnt ? cnt : lo3;
    if (lo >= N) return lo;
    for (int m = lo; m < N; ++m) {                            // smallest m with m - m / 6 >= lo (1/6 margin)
        const int64_t p = (int64_t)m * t.fc_div6;
        const int q = (int)((uint64_t)p >> 32) + (int)((uint64_t)p >> 63);
        if (m - q >= lo) return m;
    }
    return N;
}

PlanResult plan(const PlanTuning& t, const PlanInput& in) {
    PlanResult R;
    if (in.ux_mode != 4) { R.note = "only ux_mode 4 (Night Sight) is reproduced"; return R; }
    if (in.zsl) { R.note = "BuildPayloadBurstSpec is illegal for ZSL shots"; return R; }
    if (!c_gt(in.short_tet, 0.0f) || !c_gt(in.long_tet, 0.0f)) { R.note = "invalid AE results"; return R; }
    // ---- per-shot Tuning (StartShotCapture)
    float tripod_max_exp = t.tripod_max_exp;
    if (c_gt(in.tripod_max_exposure_ms, 0.0f)) tripod_max_exp = in.tripod_max_exposure_ms;
    const float max_gain = t.max_gain * t.ux4_gain_scale;
    const float cap_exp = in.exposure_range_max_ms;
    const float max_exp = in.tripod ? gyro_max_exposure(t, tripod_max_exp, 0.0f, cap_exp, in.has_ois)
                                    : gyro_max_exposure(t, tripod_max_exp, in.gyro_rad_per_s, cap_exp, in.has_ois);
    R.max_exp_ms = max_exp;
    R.max_gain = max_gain;
    // ---- scene motion (Shot ctor)
    float motion = in.motion_pix_per_ms;
    if (in.motion_ef) motion = c_gt(motion, 0.0f) ? motion : 0.0f;
    R.motion = motion;
    // ---- TetModel
    R.model = payload_tet_model(t, max_exp, max_gain, motion, in.tripod && !(in.num_faces > 0));
    // ---- options + factorisation
    FacOpts o;
    o.min_exp = ((t.motion_k / t.t0) * t.eighth) * t.k08;
    o.max_exp = max_exp;
    o.max_analog = (in.iso_min >= 1 && in.max_analog_iso >= 1) ? (float)in.max_analog_iso / (float)in.iso_min : 0.0f;
    o.max_gain = max_gain;
    o.b10 = true;
    o.antibanding = t.antibanding;
    o.b12 = true;
    float E, A, D;
    factorize(t, R.model, o, in.short_tet, in.long_tet, in.scene_flicker, E, A, D);
    // ---- frame count
    const int nc = noise_frame_count(t, in, A, D);
    R.noise_count = nc;
    int n = in.max_payload_frames < nc ? in.max_payload_frames : nc;
    if (in.frame_count_override > 0) n = in.frame_count_override;
    // ---- capture-time fit (motion_ef)
    const float cap = in.tripod ? in.tripod_max_total_ms : t.max_handheld_ms;
    R.max_capture_ms = cap;
    if (in.motion_ef && c_gt(E * (float)n, cap)) {
        int k = round_ha(cap / E);
        const int floor_ = (in.allow_mfm || in.merge_method_override == 2) ? t.min_frames_mfm : t.min_frames;
        k = k < n ? k : n;
        n = k < floor_ ? floor_ : k;
        const float newmax = cap / (float)n;
        FacOpts o2 = o;
        o2.max_exp = c_mi(max_exp, newmax) ? max_exp : newmax;
        factorize(t, R.model, o2, in.short_tet, in.long_tet, in.scene_flicker, E, A, D);
        R.refit = true;
    }
    if (t.allow_dgain == 0.0f) D = 1.0f;
    for (int i = 0; i < n; ++i) R.frames.push_back(PlanFrame{E, A, D});
    R.ok = true;
    return R;
}

}  // namespace ns71plan
