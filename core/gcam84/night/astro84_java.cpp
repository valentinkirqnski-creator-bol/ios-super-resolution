// COPIED unchanged from C:/Users/valen/gcam84_repro/night/astro/src/astro84_java.cpp (2026-12-09 21:1x; bit-exact vs Google / the JVM oracle) for
// the app's Night Sight / Astrophotography mode (core/nightsight84_app.h).
// astro84_java.cpp - see astro84_java.h.  Each function cites the classes.dex method it reproduces; the control flow
// follows the dex bytecode (jadx --decompilation-mode fallback), not jadx's structured output, which inverts the
// eam.r "o >= 1.0" branch.
#include "astro84_java.h"
#include "ns84_lib.h"
#include <cmath>
#include <cstring>

namespace astro84 {

static int32_t float_to_int_bits(float v) {      // Float.floatToIntBits (canonical NaN)
    if (std::isnan(v)) return 0x7fc00000;
    int32_t b; std::memcpy(&b, &v, 4); return b;
}
int java_float_compare(float a, float b) {
    if (a < b) return -1;
    if (a > b) return 1;
    const int32_t x = float_to_int_bits(a), y = float_to_int_bits(b);
    return x == y ? 0 : (x < y ? -1 : 1);
}
bool java_range_contains(float lo, float hi, float v) {   // android.util.Range.contains (compareTo)
    return java_float_compare(v, lo) >= 0 && java_float_compare(v, hi) <= 0;
}
static int64_t jsub(int64_t a, int64_t b) { return (int64_t)((uint64_t)a - (uint64_t)b); }   // Java long wrap

// ---- hnl -------------------------------------------------------------------------------------------------------
void Hysteresis::add(float v, int64_t t) {
    if (d >= 0 && java_range_contains(lo, hi, v)) {
        f = f + 1 < JavaConsts::hnl_max_count ? f + 1 : JavaConsts::hnl_max_count;
        e = t;
        return;
    }
    d = t; f = 0; e = -1;
}
void Hysteresis::reset() { f = 0; d = -1; e = -1; }
bool Hysteresis::active(int64_t t) const {
    if (f >= JavaConsts::hnl_max_count && jsub(t, d) >= JavaConsts::hnl_min_ns && e > -1)
        return jsub(t, e) <= JavaConsts::hnl_recent_ns;
    return false;
}

// ---- Tuning+0x174 PhysicalStabilityParams (libgcastartup.so) ---------------------------------------------------
bool load_stability(const std::string& lib_path, Stability& s, std::string& err) {
    const ns84lib::Lib* L = ns84lib::get(lib_path, err);
    if (!L) return false;
    // JNI accessors: Tuning_physical_stability_params_get 0x11eb764 "add x0, x2, #0x174";
    // PhysicalStabilityThresholds tripod 0x11eb6d8 "ldr s0, [x2, #4]", braced 0x11eb6e0 "ldr s0, [x2, #8]";
    // PhysicalStabilityParams_thresholds_get 0x11eb718 "mov x0, x2" (thresholds at +0);
    // max_handheld 0x11eb720 "ldr s0, [x2, #0x10]"
    const uint32_t w_add = L->u32(0x11eb764), w_tri = L->u32(0x11eb6d8), w_br = L->u32(0x11eb6e0),
                   w_thr = L->u32(0x11eb718), w_mh = L->u32(0x11eb720);
    auto ldr_s_off = [](uint32_t w, uint32_t& off) {    // LDR St, [Xn, #imm] (unsigned offset, 32-bit)
        if ((w & 0xffc00000u) != 0xbd400000u) return false;
        off = ((w >> 10) & 0xfff) * 4; return true;
    };
    if ((w_add & 0xffc003ffu) != 0x91000040u || w_thr != 0xaa0203e0u) { err = "stability accessor layout"; return false; }
    const uint32_t base = (w_add >> 10) & 0xfff;            // 0x174
    uint32_t o_tri, o_br, o_mh;
    if (!ldr_s_off(w_tri, o_tri) || !ldr_s_off(w_br, o_br) || !ldr_s_off(w_mh, o_mh)) { err = "stability getters"; return false; }
    // Tuning ctor 0x29742b0: x25 = this + 0x104 (0x29742f8); q1 <- [adrp 0x2974368 + ldr 0x297436c] and
    // q0 <- [adrp 0x2974390 + ldr 0x29743a4]; "stp q1, q0, [x25, #0x70]" (0x29743c0) -> Tuning+0x174 .. +0x193
    if (L->u32(0x29742f8) != 0x91041019u) { err = "tuning ctor x25"; return false; }
    const uint32_t w_stp = L->u32(0x29743c0);
    if ((w_stp & 0xffc07fffu) != 0xad000321u || ((w_stp >> 10) & 0x1f) != 0) { err = "tuning ctor stp"; return false; }
    const uint32_t stp_off = 0x104 + (((w_stp >> 15) & 0x7f) * 16);   // 0x174
    uint32_t q1, q0;
    if (!L->adrp_ldr_target(0x2974368, 0x297436c, q1) || !L->adrp_ldr_target(0x2974390, 0x29743a4, q0)) {
        err = "tuning ctor data"; return false;
    }
    auto tuning_f32 = [&](uint32_t toff, float& v) {
        if (toff >= stp_off && toff + 4 <= stp_off + 16) { v = L->f32(q1 + (toff - stp_off)); return true; }
        if (toff >= stp_off + 16 && toff + 4 <= stp_off + 32) { v = L->f32(q0 + (toff - stp_off - 16)); return true; }
        return false;
    };
    if (!tuning_f32(base + o_tri, s.tripod_speed) || !tuning_f32(base + o_br, s.braced_speed) ||
        !tuning_f32(base + o_mh, s.max_handheld_ms)) { err = "stability offsets outside the ctor store"; return false; }
    return true;
}

// ---- device config ---------------------------------------------------------------------------------------------
DeviceConfig pixel4() {
    DeviceConfig c;
    c.cuttle_extended = true;          // dep: s(ddm.A, true)
    c.thr_front = 2.948064E7f;         // et.H: m(ddq.b, 2.948064E7f)
    c.thr_rear = 2.380845E7f;          // et.H: m(ddq.c, 2.380845E7f)
    c.max_burst_size = 15;             // dep: o(ddm.i, 15)
    c.has_max_exp = false;             // dep: r(ddm.C, null)
    c.recompute_ae = true;             // dep: s(ddm.as, true)
    c.has_psaf = true; c.psaf_frame_count = 2;   // et.H: l(ddm.c, 2)
    c.shasta_psl = true;               // et.H: s(ddm.K, true)
    c.shasta_regular = true;           // et.H: s(ddm.L, true)
    c.shasta_portrait = true;          // et.H: s(ddx.C, true)
    c.sabre_allowed = true;            // et.H: s(ddm.O, true)
    c.spatial_rgb = true;              // et.H: s(ddm.P, true)
    c.sabre_unzoomed_tele = false;     // dep: s(ddm.R, false)
    c.sabre_unzoomed_ns = false;       // dep: s(ddm.S, false)
    c.wiener_force = false;            // dep: s(ddm.Q, false)
    c.cuttle_sky = true;               // dep: s(ddm.B, true)
    return c;
}

// ---- gzy lambda gzx --------------------------------------------------------------------------------------------
void StabilityTracker::reset() {
    if (has_l) l.reset();
    if (has_m) m.reset();
}
StabilityTracker::Out StabilityTracker::step(float a3, float braced, float a5, int64_t t_add, int64_t t_eval) {
    const float lim = braced * JavaConsts::braced_scale;
    // cmpg-float (dex 0x57efb2) + if-gez: NaN -> no detector
    if (!has_l && a3 < lim) { has_l = true; l = Hysteresis(); l.lo = a3; l.hi = lim; }
    if (!has_m) { has_m = true; m = Hysteresis(); m.lo = 0.0f; m.hi = a3; }
    if (has_l) l.add(a5, t_add);
    if (has_m) m.add(a5, t_add);
    Out o;
    if (has_m) o.tripod = m.active(t_eval);
    else o.tripod = a5 < 0.0f ? false : a5 <= a3;
    o.braced = has_l ? l.active(t_eval) : false;
    return o;
}

// ---- eam -------------------------------------------------------------------------------------------------------
bool dark_enough(int64_t exposure_ns, int iso, int boost, float threshold) {
    float p = (float)exposure_ns * JavaConsts::exp_scale;
    p = p * (float)iso;
    p = p * (float)boost;
    return p > threshold * JavaConsts::thr_scale;       // cmpl-float (dex 0x4abb0e) + if-lez: NaN -> not dark
}

void TripodState::r(const Env& env, bool z, bool z2, Facing facing, bool z3, bool z4) {
    ev = Ev();
    if (!env.cuttle_extended) return;                   // ead.g
    h = z;
    bool z5 = false;
    if (facing == Facing::FRONT || env.astro_pref == 0 || env.hlv_a) { h = false; z2 = false; }
    ev.fired = true;
    ev.b_arg = h && !z4;                                // listener b(h && !z4)
    if (!z3) { h = false; z2 = false; }
    // cmpg-float (classes.dex 0x4ab758: NaN -> +1) + if-gez: "if (o cmpg 1.0) >= 0 goto L79" - a NaN o takes the
    // hold-off branch like o >= 1 (jadx prints cmpg and cmpl alike, so the opcode was read from the dex)
    const bool o_ge = std::isnan(env.o) || env.o >= JavaConsts::o_min;
    if (!o_ge) {
        z5 = h; h = false; j = env.now; z2 = false;
    } else if (j > -1 && jsub(env.now, j) / 1000000000LL < JavaConsts::holdoff_s) {
        h = false; z2 = false;
    } else {
        j = -1;
    }
    if (z4) i = h;
    ev.a_h = h; ev.a_z2 = z2; ev.a_z5 = z5; ev.a_nz4 = !z4;
}

bool TripodState::g(const Env& env, int64_t exposure_ns, int iso, int boost, float threshold, bool tripod,
                    bool braced, Facing facing, bool long_exposure) {
    ev = Ev();
    if (frozen) return false;
    bool z4 = false, z5 = false;
    if (dark_enough(exposure_ns, iso, boost, threshold)) {
        if (tripod) z4 = true;
        else if (braced) z5 = true;
    }
    r(env, z4, z5, facing, long_exposure, false);
    return true;
}

// ---- ebd -------------------------------------------------------------------------------------------------------
void FaceTracker::frame(const std::vector<int>& ids, int64_t dt) {
    std::vector<std::pair<int, int64_t>> n;
    for (int id : ids) {
        int64_t prev = 0;
        for (auto& p : t) if (p.first == id) { prev = p.second; break; }
        bool dup = false;
        for (auto& p : n) if (p.first == id) { p.second = (int64_t)((uint64_t)prev + (uint64_t)dt); dup = true; }
        if (!dup) n.push_back({id, (int64_t)((uint64_t)prev + (uint64_t)dt)});
    }
    t.swap(n);
}
bool FaceTracker::any_tracked_1s() const {
    for (auto& p : t) if (p.second >= JavaConsts::face_ns) return true;
    return false;
}

// ---- ebi.G / ebi.j ---------------------------------------------------------------------------------------------
ShotOut build_shot(const DeviceConfig& dc, const ShotInput& in) {
    ShotOut o;
    const bool ns = in.mode == 2;
    // "sabre": allow_sabre = SABRE_ALLOWED && mode != PORTRAIT && (zoom >= 1.2 && !spatial_rgb || NS && unzoomed_ns
    //          || sensor 4 && unzoomed_tele); allow_spatial_rgb = spatial_rgb; wiener_force -> override 0
    const bool z8 = !std::isnan(in.zoom) && in.zoom >= 1.2f && !dc.spatial_rgb;   // cmpl-float (dex 0x4b0258) + if-ltz
    const bool z6 = ns && dc.sabre_unzoomed_ns;
    const bool z9 = in.sensor_type == 4 && dc.sabre_unzoomed_tele;
    o.allow_sabre = dc.sabre_allowed && in.mode != 1 && (z8 || z6 || z9);
    o.allow_spatial_rgb = dc.spatial_rgb;
    o.set_override0 = dc.wiener_force;
    // "shasta" (switch on the mode ordinal)
    o.shasta_enabled = in.mode == 0 ? dc.shasta_regular : in.mode == 1 ? dc.shasta_portrait : in.mode == 2 ? dc.shasta_psl : false;
    if (ns) {
        o.motion_ef_enabled = true;
        o.set_total = true; o.tripod_max_total_ms = in.max_handheld_ms;
        if (dc.cuttle_extended && in.tripod_h && in.lens_facing == 1) {
            o.device_on_tripod = true;
            if (in.downsample_z4) o.downsample_by_2 = true;     // (+ AeShotParams target size, not modelled)
            o.shasta_enabled = false;
            if (in.face_tracked_1s) {
                o.tripod_max_total_ms = JavaConsts::face_total_ms;
                o.set_tripod_max_exp = true; o.tripod_max_exposure_ms = JavaConsts::face_max_exp_ms;
            } else {
                o.tripod_max_total_ms = INFINITY;
            }
        }
        if (dc.has_psaf && dc.psaf_frame_count > 0) { o.set_psaf = true; o.psaf_frame_count = dc.psaf_frame_count; }
    }
    o.optimize_sky = dc.cuttle_sky;    // "finalize" (all modes)
    // ebi.j (gzp payload call: shasta_zsl = false, bool = eam.m() ? true : null)
    o.recompute_ae = in.tripod_h ? true : dc.recompute_ae;
    o.max_frame_count = ns ? dc.max_burst_size : -1;
    if (ns && dc.has_max_exp) { o.set_max_exp = true; o.max_exp_ms = dc.max_exp_ms; }
    return o;
}

}  // namespace astro84
