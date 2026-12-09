// COPIED from C:/Users/valen/gcam84_repro/sabre/src/mopt84.cpp (the reference program sabre84, our own clean-room C++,
// snapshot 2026-12-03 20:20) for the app; see core/gcam84/sabre/README.md "Changes to the copied files".
// mopt84.cpp - see mopt84.h. Google's values are read from libgcastartup.so 8.4.167 at run time (lib84.h, LIB):
// the map initialiser lists of the MergeOptions() and Tuning() constructors, the ShotParams() / LiveHdrMetadata()
// defaults, and the immediates of the merge-method chooser and of the motion-speed scaling. Each read checks the
// instruction it decodes, so a different library fails loudly instead of yielding wrong numbers.
#include "mopt84.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>

#include "lib84.h"
// Bit-exactness: IEEE float / double, no contraction of a*b+c (PC: -ffp-contract=off; Xcode: these pragmas).
#if defined(__clang__)
#pragma clang fp contract(off)
#pragma STDC FP_CONTRACT OFF
#endif

namespace sabre84 {

namespace {
// APP CHANGE: the reference prints and exits(3); here the library's error flag is set (the engine checks LIB.bad
// after building the MergeOptions and fails the run); the values computed afterwards are not used
void fail(const char *what, uint32_t va) {
    char b[96];
    std::snprintf(b, sizeof b, "mopt84: unexpected instruction for %s", what);
    LIB.flag(b, va);
}
uint32_t ins(uint32_t va) { return (uint32_t)LIB.i32(va); }
// ADRP xd at a: page address
uint64_t adrp(uint32_t a, int rd) {
    const uint32_t i = ins(a);
    if ((i & 0x9f000000u) != 0x90000000u || (int)(i & 31) != rd) fail("adrp", a);
    int64_t imm = (int64_t)((((i >> 5) & 0x7ffff) << 2) | ((i >> 29) & 3));
    if (imm & (1 << 20)) imm -= (1 << 21);
    return ((uint64_t)a & ~0xfffull) + (uint64_t)(imm << 12);
}
// ADD xd, xn, #imm12 (no shift)
uint32_t add_imm(uint32_t a) {
    const uint32_t i = ins(a);
    if ((i & 0xffc00000u) != 0x91000000u) fail("add", a);
    return (i >> 10) & 0xfff;
}
// LDR (unsigned offset): d (8 bytes) or q (16 bytes) SIMD&FP registers
uint32_t ldr_fp_off(uint32_t a, int bytes) {
    const uint32_t i = ins(a);
    const uint32_t want = bytes == 8 ? 0xfd400000u : 0x3dc00000u;
    if ((i & 0xffc00000u) != want) fail("ldr d/q", a);
    return ((i >> 10) & 0xfff) * (uint32_t)bytes;
}
// "mov w2, #n" = the element count of std::map's initializer_list constructor call
int count_w2(uint32_t a) {
    const uint32_t i = ins(a);
    if ((i & 31) != 2) fail("mov w2", a);
    return (int)LIB.movz_u32(a);
}
// "mov xN, #imm16, lsl #s" (MOVZ 64-bit) followed by "movk xN, #imm16, lsl #s"
uint64_t movz_movk_u64(uint32_t a, uint32_t b) {
    const uint32_t i = ins(a), j = ins(b);
    if ((i & 0xff800000u) != 0xd2800000u || (j & 0xff800000u) != 0xf2800000u) fail("movz/movk x", a);
    uint64_t v = (uint64_t)((i >> 5) & 0xffff) << (16 * ((i >> 21) & 3));
    const int sh = 16 * ((j >> 21) & 3);
    return (v & ~(0xffffull << sh)) | ((uint64_t)((j >> 5) & 0xffff) << sh);
}
double as_f64(uint64_t b) { double d; std::memcpy(&d, &b, 8); return d; }

// std::map built from an initializer_list of n (float, T) pairs at va: unique keys, first one wins, ascending
template <class T>
std::vector<std::pair<float, T>> map_from(uint64_t va, int n) {
    std::vector<std::pair<float, T>> m;
    for (int k = 0; k < n; ++k) {
        const float x = LIB.f32((uint32_t)(va + 8 * k));
        const int32_t yb = LIB.i32((uint32_t)(va + 8 * k + 4));   // APP: range-checked read
        T y; std::memcpy(&y, &yb, 4);
        if (std::none_of(m.begin(), m.end(), [&](const std::pair<float, T> &p) { return !(p.first < x) && !(x < p.first); }))
            m.push_back({x, y});
    }
    std::sort(m.begin(), m.end(), [](const std::pair<float, T> &a, const std::pair<float, T> &b) { return a.first < b.first; });
    return m;
}

// ---- addresses (ELF vaddrs) of what we decode; README.md lists them
// MergeOptions() 0x2971b7c: curves +0x00/+0x18 from one (x, int) pair, +0x30/+0x48 from one (x, float) pair
constexpr uint32_t kMoIntAdrp = 0x2971ba0, kMoIntLdr = 0x2971bb4, kMoIntN0 = 0x2971bfc, kMoIntN1 = 0x2971c64;
constexpr uint32_t kMoFltAdrp = 0x2971cb8, kMoFltLdr = 0x2971cbc, kMoFltN2 = 0x2971ccc, kMoFltN3 = 0x2971d2c;
// Tuning() 0x29742b0: its MergeOptions at Tuning+0x198, the four curves re-assigned from initializer lists
constexpr uint32_t kTuC0Adrp = 0x297449c, kTuC0Add = 0x29744a0, kTuC0N = 0x29744cc;
constexpr uint32_t kTuC1Adrp = 0x2974558, kTuC1Ldr = 0x297455c, kTuC1N = 0x297456c;
constexpr uint32_t kTuC2Adrp = 0x29745c8, kTuC2Ldr = 0x29745cc, kTuC2N = 0x29745dc;
constexpr uint32_t kTuC3Str = 0x2974648, kTuC3N = 0x2974644;     // "str xzr, [sp, #...]": the pair (0, 0)
// ShotParams() (JNI new_ShotParams 0x11eb188): +0x114..+0x11b from one 8-byte literal, +0x138/+0x13c from another,
// merge_method_override +0x11c = "mov w10, #imm"
constexpr uint32_t kSp114Adrp = 0x11eb22c, kSp114Ldr = 0x11eb230;
constexpr uint32_t kSp138Adrp = 0x11eb248, kSp138Ldr = 0x11eb24c;
constexpr uint32_t kSpOverrideMov = 0x11eb264;
// LiveHdrMetadata() (JNI 0x11e6314): +0x1c..+0x2b from a 16-byte literal (filtered_motion_speed_pix_per_ms = +0x20)
constexpr uint32_t kLhAdrp = 0x11e6324, kLhLdr = 0x11e632c;
// merge-method chooser 0x1ef4c0c: spatial-RGB zoom threshold (fmov)
constexpr uint32_t kChooserZoomFmov = 0x1ef4c2c;
// 0x1ecb9d4: motion speed x hypot(W0, H0) / hypot(sensor), W0/H0 doubles built by movz/movk
constexpr uint32_t kRefWMovz = 0x1ecba88, kRefWMovk = 0x1ecba90, kRefHMovz = 0x1ecba8c, kRefHMovk = 0x1ecba94;
}  // namespace

MergeOptions84 default_merge_options84() {
    MergeOptions84 m;
    const uint64_t ti = adrp(kMoIntAdrp, 8) + ldr_fp_off(kMoIntLdr, 8);
    const uint64_t tf = adrp(kMoFltAdrp, 8) + ldr_fp_off(kMoFltLdr, 8);
    m.align_tile_curve = map_from<int>(ti, count_w2(kMoIntN0));
    m.merge_tile_curve = map_from<int>(ti, count_w2(kMoIntN1));
    m.c2 = map_from<float>(tf, count_w2(kMoFltN2));
    m.c3 = map_from<float>(tf, count_w2(kMoFltN3));
    // the ctor leaves +0x60/+0x64/+0x68/+0xb0/+0xc0 zero; the reference harness then sets method 1 and +0xc0 = -1
    m.rect_c_union = false; m.alignment_override = 0; m.alignment_debug = false;
    m.method = 1; m.motion_speed = -1.0f;
    m.source = "default ctor";
    return m;
}

MergeOptions84 real_merge_options84(int sensor_w, int sensor_h, bool allow_sabre, bool allow_spatial_rgb, float zoom) {
    MergeOptions84 m;
    // ---- curves: the shot's Tuning (GetTuning's device modules do not touch Tuning+0x198..+0x1f8)
    m.align_tile_curve = map_from<int>(adrp(kTuC0Adrp, 8) + add_imm(kTuC0Add), count_w2(kTuC0N));
    m.merge_tile_curve = map_from<int>(adrp(kTuC1Adrp, 8) + ldr_fp_off(kTuC1Ldr, 8), count_w2(kTuC1N));
    m.c2 = map_from<float>(adrp(kTuC2Adrp, 8) + ldr_fp_off(kTuC2Ldr, 8), count_w2(kTuC2N));
    {
        const uint32_t i = ins(kTuC3Str);   // str xzr, [sp, #imm]: the one pair is all-zero bits
        if ((i & 0xffc0001fu) != 0xf900001fu) fail("str xzr", kTuC3Str);
        if (count_w2(kTuC3N) != 1) fail("c3 count", kTuC3N);
        m.c3 = {{0.0f, 0.0f}};
    }
    // ---- ShotParams fields the app cannot set (not in the SWIG interface): GCam's defaults
    const uint64_t p114 = adrp(kSp114Adrp, 10) + ldr_fp_off(kSp114Ldr, 8);
    const uint64_t p138 = adrp(kSp138Adrp, 10) + ldr_fp_off(kSp138Ldr, 8);
    const uint8_t sp11b = LIB.u8(p114 + 7);   // APP: range-checked read
    const int32_t sp13c = LIB.i32((uint32_t)p138 + 4);
    const int override_ = (int)LIB.movz_u32(kSpOverrideMov);
    // +0x60: 0x2a5b8d8 maps ShotParams+0x13c == 3 to 2; the flag is "!= 2"
    const int rect_enum = sp13c == 3 ? 2 : sp13c;
    m.rect_c_union = rect_enum != 2;
    // +0x64 / +0x68: ShotParams+0x11b || absl flag; absl flag. Both absl bool flags are false by default (GCam's
    // flag getter 0x2d85ab8 run in the emulator) and the app has no JNI to set flags.
    m.alignment_override = sp11b ? 1 : 0;
    m.alignment_debug = false;
    // +0xb0: merge-method chooser 0x1ef4c0c (shasta off: GCam's default); the SABRE gate (>= 4 valid frames) is
    // applied by frame selection
    if (override_ != 4) m.method = override_;
    else if (allow_spatial_rgb) m.method = zoom < LIB.fmov_imm_f32(kChooserZoomFmov) ? 2 : 3;
    else m.method = allow_sabre ? 1 : 2;
    // +0xc0: base frame live_hdr.filtered_motion_speed_pix_per_ms (a DNG frame has GCam's default); when >= 0 it
    // is scaled by hypot(W0, H0) / hypot(sensor) (double hypot, float ratio), else -1
    const uint64_t lh = adrp(kLhAdrp, 9) + ldr_fp_off(kLhLdr, 16);
    const float speed = LIB.f32((uint32_t)lh + 4);
    if (speed >= 0.0f) {
        const float r0 = (float)std::hypot(as_f64(movz_movk_u64(kRefWMovz, kRefWMovk)), as_f64(movz_movk_u64(kRefHMovz, kRefHMovk)));
        const float r1 = (float)std::hypot((double)sensor_w, (double)sensor_h);
        m.motion_speed = speed * (r0 / r1);
    } else {
        m.motion_speed = -1.0f;
    }
    m.source = "real shot";
    return m;
}

int merge_tile_size84(const MergeOptions84 &m, float snr) {
    const auto &c = m.merge_tile_curve;
    if (c.empty()) return 0;
    size_t ub = 0;
    while (ub < c.size() && !(c[ub].first > snr)) ++ub;       // upper_bound
    int v;
    if (ub == c.size()) v = c.back().second;
    else if (ub == 0) v = c.front().second;
    else {
        const float t = (snr - c[ub - 1].first) / (c[ub].first - c[ub - 1].first);
        const float a = (1.0f - t) * (float)c[ub - 1].second, b = t * (float)c[ub].second;
        v = (int)std::lroundf(a + b);                         // fcvtas
    }
    return 1 << ((int)std::log2((double)v) & 31);
}

namespace {
template <class T> std::string curve_str(const std::vector<std::pair<float, T>> &c) {
    std::string s = "{";
    char b[64];
    for (size_t i = 0; i < c.size(); ++i) {
        std::snprintf(b, sizeof b, "%s%.9g: %.9g", i ? ", " : "", c[i].first, (double)c[i].second);
        s += b;
    }
    return s + "}";
}
template <class T> std::string curve_json(const std::vector<std::pair<float, T>> &c) {
    std::string s = "[";
    char b[64];
    for (size_t i = 0; i < c.size(); ++i) {
        std::snprintf(b, sizeof b, "%s[%.9g, %.9g]", i ? ", " : "", c[i].first, (double)c[i].second);
        s += b;
    }
    return s + "]";
}
}  // namespace

std::string describe84(const MergeOptions84 &m) {
    char b[512];
    std::snprintf(b, sizeof b, "MergeOptions (%s): align tile %s, merge tile %s, c2 %s, c3 %s, rect_c_union %d, "
                  "alignment_override %d, alignment_debug %d, method %d, motion_speed %.9g",
                  m.source.c_str(), curve_str(m.align_tile_curve).c_str(), curve_str(m.merge_tile_curve).c_str(),
                  curve_str(m.c2).c_str(), curve_str(m.c3).c_str(), (int)m.rect_c_union, m.alignment_override,
                  (int)m.alignment_debug, m.method, m.motion_speed);
    return b;
}

std::string to_json84(const MergeOptions84 &m) {
    char b[1024];
    std::snprintf(b, sizeof b, "{\"source\": \"%s\", \"align_tile_curve\": %s, \"merge_tile_curve\": %s, \"c2\": %s, "
                  "\"c3\": %s, \"rect_c_union\": %d, \"alignment_override\": %d, \"alignment_debug\": %d, \"method\": %d, "
                  "\"motion_speed\": %.9g}", m.source.c_str(), curve_json(m.align_tile_curve).c_str(),
                  curve_json(m.merge_tile_curve).c_str(), curve_json(m.c2).c_str(), curve_json(m.c3).c_str(),
                  (int)m.rect_c_union, m.alignment_override, (int)m.alignment_debug, m.method, m.motion_speed);
    return b;
}

}  // namespace sabre84
