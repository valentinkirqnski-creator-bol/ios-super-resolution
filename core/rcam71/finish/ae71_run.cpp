// RCam 7.1.015 FinishImage AE: runner (AeRunnerImpl::RunAe 0x126325c), FinalizeAe 0x12669e4, dark score 0x126b34c,
// AdjustAeForCuttlefish 0x127d280, AeResults assembly and the FinishRawParams AE fields (see ae71_ae.h).
// Float semantics follow the shipped AArch64 code (no FMA, fcsel compare-selects as written, fminnm / fmaxnm,
// libm calls evaluated in double and rounded to float like the oracle's libm).
#include "ae71_ae.h"
#include "ae71_internal.h"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <mutex>

namespace f71 {
namespace ae71 {

namespace {

// ------------------------------------------------------------------------------------------- immediate decoding
// "mov wN, #imm" in any of its encodings that RCam uses for 32-bit constants: MOVZ [+ MOVK] or ORR (bitmask imm)
bool movz_movk32(const Lib& lib, std::initializer_list<uint64_t> addrs, uint32_t* v) {
    uint32_t r = 0;
    bool first = true;
    for (uint64_t a : addrs) {
        const uint32_t w = lib.insn(a);
        if (((w >> 23) & 0x3f) != 0x25) return false;   // move wide
        const uint32_t opc = (w >> 29) & 3, hw = (w >> 21) & 3, imm = (w >> 5) & 0xffff;
        if (hw > 1) return false;
        if (first) {
            if (opc != 2) return false;                 // MOVZ
            r = imm << (16 * hw);
            first = false;
        } else {
            if (opc != 3) return false;                 // MOVK
            r = (r & ~(0xffffu << (16 * hw))) | (imm << (16 * hw));
        }
    }
    *v = r;
    return !first;
}
bool orr_imm32_w(uint32_t w, uint32_t* v) {           // ORR Wd, WZR, #bitmask
    if ((w & 0xff8003e0u) != 0x320003e0u) return false;
    const uint32_t immr = (w >> 16) & 0x3f, imms = (w >> 10) & 0x3f;
    int len = -1;
    for (int i = 5; i >= 0; --i)
        if (!((imms >> i) & 1)) { len = i; break; }
    if (len < 1) return false;
    const uint32_t esize = 1u << len, levels = esize - 1;
    const uint32_t S = imms & levels, R = immr & levels;
    if (S == levels) return false;
    const uint64_t emask = (esize >= 64) ? ~0ull : ((1ull << esize) - 1);
    const uint64_t welem = ((S + 1 >= 64) ? ~0ull : ((1ull << (S + 1)) - 1)) & emask;
    const uint64_t rot = R ? (((welem >> R) | (welem << (esize - R))) & emask) : welem;
    uint64_t out = 0;
    for (uint32_t i = 0; i < 32; i += esize) out |= rot << i;
    *v = (uint32_t)out;
    return true;
}
bool mov32(const Lib& lib, uint64_t a, uint32_t* v) {   // single-instruction 32-bit immediate (MOVZ or ORR)
    return movz_movk32(lib, {a}, v) || orr_imm32_w(lib.insn(a), v);
}
bool fmov_ok(const Lib& lib, uint64_t a, float* v) {
    const float f = fmov_f32(lib, a);
    if (std::isnan(f)) return false;
    *v = f;
    return true;
}

// ------------------------------------------------------------------------------------------------- addresses
// AE params 0x1260180
constexpr uint64_t kDevMinNum = 0x2538a4;     // 10.974895
constexpr uint64_t kDevMinEighth = 0x126019c; // fmov s2, #0.125
constexpr uint64_t kDevMinScale = 0x2532f4;   // 0.8
// runner / FinalizeAe / dark score
constexpr uint64_t kInf = 0x253188;           // safe underexposure start (+inf)
constexpr uint64_t kLog101 = 0x253338;        // 1.01 (log-only thresholds of AdjustTetRanges)
constexpr uint64_t kHdrOffset = 0x253764;     // -0.32
constexpr uint64_t kHdrScale = 0x2531b0;      // 0.1
constexpr uint64_t k999 = 0x253264;           // AeResults+4 (< 3 metering frames)
constexpr uint64_t kInv255 = 0x253158;
constexpr uint64_t kNegInv255 = 0x253538;
constexpr uint64_t k255 = 0x253510;
// dark-score LUT generator 0x126fbb8 (MOVZ / MOVK pairs) and its index vector
constexpr uint64_t kLutC2[2] = {0x126fbd0, 0x126fbe0};   // 1/255
constexpr uint64_t kLutC3[2] = {0x126fbd4, 0x126fbe4};
constexpr uint64_t kLutC4[2] = {0x126fbd8, 0x126fbe8};
constexpr uint64_t kLutC5[2] = {0x126fbdc, 0x126fbec};   // 65535
constexpr uint64_t kLutIdx0 = 0x179ae0;                  // u16 x4 {0, 1, 2, 3}
// AdjustAeForCuttlefish 0x127d280
constexpr uint64_t kNightTab[3] = {0x17d3e0, 0x17d9d0, 0x17d7b0};   // 3 x 16 bytes -> 6 (key, value) pairs
constexpr uint64_t kNightMhr = 0x2535bc;      // 1.56
constexpr uint64_t kNightFace = 0x253888;     // 0.3
constexpr uint64_t kNightOff = 0x2535a0;      // -50
constexpr uint64_t kNightScale = 0x25345c;    // 82
constexpr uint64_t kNightK = 0x2533dc;        // -0.15
constexpr uint64_t kNight9 = 0x127d3d0;       // fmov s2, #9.0
constexpr uint64_t kNightM1 = 0x127d3f4;      // fmov s1, #-1.0
constexpr uint64_t kNight3 = 0x127d460;       // fmov s5, #3.0
// AeResults defaults (ComputeAeResults 0x12645bc)
constexpr uint64_t kDef00 = 0x17dd90, kDef30 = 0x17a790, kDef40 = 0x17b9d0, kDef58 = 0x1792f8;
// runner config flags 0xe4952c: mov w9, #0x101; mov w10, #1; strh w9 / strb w10: AdjustTetRanges, safe underexposure, post-capture gain 0
constexpr uint64_t kCfgFlags01 = 0xe4952c, kCfgFlag2 = 0xe49530;

// ---- Tuning ('blueline', GetTuning 0xc02d78): the instruction / data word that produced each field
struct TuningSrc {
    uint64_t t0[2];        // +0x000 MOVZ/MOVK
    uint64_t tb4, tb8;     // +0x0b4 / +0x0b8
    uint64_t tbc, tc0;     // +0x0bc / +0x0c0
    uint64_t tc8;          // +0x0c8
    uint64_t t100;         // +0x100 / +0x104
    uint64_t t270;         // +0x270 / +0x274
    uint64_t t2b0;         // +0x2b0
};

struct RunConsts {
    // tuning
    float t0, tb4, tb8, tbc, tc0, tc8, t100, t104, t270, t274;
    uint32_t t2b0;
    // AE params
    float devmin_num, eighth, devmin_scale;
    bool cfg_adjust, cfg_safe, cfg_pcg0;
    // runner / finalize
    float inf, log101, hdr_off, hdr_scale, c999, inv255, ninv255, c255;
    uint8_t dark_lut[256];
    float night_key[6], night_val[6];
    float night_mhr, night_face, night_off, night_scale, night_k, night_9, night_m1, night_3;
    uint8_t def00[16], def30[16], def40[16], def58[8];
};

bool load_tuning(const Lib& lib, RunConsts& k);

void smooth_curve(float scale, uint16_t* curve, int n, int max_value, int r) {
    std::vector<uint16_t> tmp((size_t)(n > 0 ? n : 0));
    auto store = [&](int i, float v) {
        int q = fcvtzs(v);
        if (max_value <= q) q = max_value;
        tmp[i] = (uint16_t)(q < 0 ? 0 : q);
    };
    for (int i = 0; i < r; ++i) {
        int s = 0;
        for (int k = 0; k <= 2 * i; ++k) s += curve[k];
        store(i, (((float)s * scale) / (float)(2 * i + 1)) + 0.5f);
    }
    if (r < n - r) {
        const float k = scale / (float)(2 * r + 1);
        for (int i = r; i < n - r; ++i) {
            int s = 0;
            for (int j = i - r; j <= i + r; ++j) s += curve[j];
            store(i, k * (float)s + 0.5f);
        }
    }
    for (int i = n - r; i < n; ++i) {
        if (i < 0) continue;
        int s = 0;
        for (int j = 2 * i - n + 1; j <= n - 1; ++j) s += curve[j];
        store(i, (((float)s * scale) / (float)(2 * (n - 1 - i) + 1)) + 0.5f);
    }
    if (n > 0) std::memcpy(curve, tmp.data(), (size_t)n * 2);
}

bool build_dark_lut(const Lib& lib, uint8_t lut[256]) {
    uint32_t b2, b3, b4, b5;
    if (!movz_movk32(lib, {kLutC2[0], kLutC2[1]}, &b2) || !movz_movk32(lib, {kLutC3[0], kLutC3[1]}, &b3) ||
        !movz_movk32(lib, {kLutC4[0], kLutC4[1]}, &b4) || !movz_movk32(lib, {kLutC5[0], kLutC5[1]}, &b5))
        return false;
    const float c2 = bits2f(b2), c3 = bits2f(b3), c4 = bits2f(b4), c5 = bits2f(b5);
    uint16_t idx0[4];
    lib.read(kLutIdx0, idx0, sizeof idx0);
    uint16_t t[256];
    for (int it = 0; it < 64; ++it)
        for (int l = 0; l < 4; ++l) {
            const uint16_t i = (uint16_t)((idx0[l] + 4 * it) & 0xff);   // bic #0xff, lsl #8
            float v = (c3 - (float)i * c2) / c4;
            v = fminnm(v, 1.0f);
            v = (v > 0.0f) ? v : 0.0f;                                  // fcmgt #0 + and
            t[4 * it + l] = (uint16_t)fcvtzu(v * c5);
        }
    smooth_curve(1.0f, t, 256, 0xffff, 8);
    smooth_curve(1.0f, t, 256, 0xffff, 8);
    for (int i = 0; i < 256; ++i) lut[i] = (uint8_t)(t[i] >> 8);
    return true;
}

bool load_run_consts(const Lib& lib, RunConsts& k) {
    bool ok = load_tuning(lib, k);
    k.devmin_num = rd_f32(lib, kDevMinNum);
    ok = fmov_ok(lib, kDevMinEighth, &k.eighth) && ok;
    k.devmin_scale = rd_f32(lib, kDevMinScale);
    {   // 0xe4952c: strh 0x101 -> config +0 / +1, strb 1 -> +2
        uint32_t f01 = 0, f2 = 0;
        ok = mov32(lib, kCfgFlags01, &f01) && mov32(lib, kCfgFlag2, &f2) && ok;
        k.cfg_adjust = (f01 & 0xff) != 0;
        k.cfg_safe = ((f01 >> 8) & 0xff) != 0;
        k.cfg_pcg0 = (f2 & 0xff) != 0;
    }
    k.inf = rd_f32(lib, kInf);
    k.log101 = rd_f32(lib, kLog101);
    k.hdr_off = rd_f32(lib, kHdrOffset);
    k.hdr_scale = rd_f32(lib, kHdrScale);
    k.c999 = rd_f32(lib, k999);
    k.inv255 = rd_f32(lib, kInv255);
    k.ninv255 = rd_f32(lib, kNegInv255);
    k.c255 = rd_f32(lib, k255);
    ok = build_dark_lut(lib, k.dark_lut) && ok;
    {
        float tab[12];
        for (int i = 0; i < 3; ++i) lib.read(kNightTab[i], tab + 4 * i, 16);
        // std::sort by key (comparator 0xbe5cec: a.key < b.key); insertion sort gives the same order for distinct keys
        std::pair<float, float> p[6];
        for (int i = 0; i < 6; ++i) p[i] = {tab[2 * i], tab[2 * i + 1]};
        for (int i = 1; i < 6; ++i)
            for (int j = i; j > 0 && p[j].first < p[j - 1].first; --j) std::swap(p[j], p[j - 1]);
        for (int i = 0; i < 6; ++i) { k.night_key[i] = p[i].first; k.night_val[i] = p[i].second; }
    }
    k.night_mhr = rd_f32(lib, kNightMhr);
    k.night_face = rd_f32(lib, kNightFace);
    k.night_off = rd_f32(lib, kNightOff);
    k.night_scale = rd_f32(lib, kNightScale);
    k.night_k = rd_f32(lib, kNightK);
    ok = fmov_ok(lib, kNight9, &k.night_9) && fmov_ok(lib, kNightM1, &k.night_m1) &&
         fmov_ok(lib, kNight3, &k.night_3) && ok;
    lib.read(kDef00, k.def00, 16);
    lib.read(kDef30, k.def30, 16);
    lib.read(kDef40, k.def40, 16);
    lib.read(kDef58, k.def58, 8);
    return ok;
}

const RunConsts* run_consts(const Lib& lib) {
    static std::once_flag once;
    static RunConsts k;
    static bool ok = false;
    std::call_once(once, [&] { ok = load_run_consts(lib, k); });
    return ok ? &k : nullptr;
}

// The AE exemplars, copied out of the library image.  training_load() points into lib.image(), and the app opens the
// 7.1 library per shot and frees it when the finishing returns (rcam71_jpeg.cpp): a cache of those pointers read the
// freed image of the previous shot (SIGSEGV in run_ae on the 2nd / 3rd Night Sight or astro shot of a session).
// The library is md5-checked, so the exemplars are the same for every shot: copied once (~1.2 MB), kept.
const Training* cached_training(const Lib& lib) {
    static std::mutex mu;
    static Training t;
    static std::vector<uint8_t> store;
    static bool loaded = false, ok = false;
    std::lock_guard<std::mutex> g(mu);
    if (!loaded) {
        loaded = true;
        Training n;
        ok = training_load(lib, &n);
        if (ok) {
            size_t total = 0;
            for (const TrainingMode& m : n.mode)
                total += (size_t)m.count * (0x5c + (m.tags ? 0x8c : 0));
            store.assign(total, 0);
            size_t off = 0;
            for (TrainingMode& m : n.mode) {
                const size_t ni = (size_t)m.count * 0x5c, nt = m.tags ? (size_t)m.count * 0x8c : 0;
                if (ni) std::memcpy(store.data() + off, m.inst, ni);
                m.inst = store.data() + off;
                off += ni;
                if (m.tags) {
                    std::memcpy(store.data() + off, m.tags, nt);
                    m.tags = store.data() + off;
                    off += nt;
                }
            }
            t = n;
        }
    }
    return ok ? &t : nullptr;
}

// cbrtf of Android's libm (bionic = FreeBSD msun s_cbrtf.c), which libgcastartup.so imports (PLT 0x1a8ee90)
float bionic_cbrtf(float x) {
    const uint32_t B1 = 709958130, B2 = 642849266;
    uint32_t hx = f2bits(x);
    const uint32_t sign = hx & 0x80000000u;
    hx ^= sign;
    if (hx >= 0x7f800000u) return x + x;
    float t;
    if (hx < 0x00800000u) {
        if (hx == 0) return x;
        t = bits2f(0x4b800000u) * x;   // 2^24
        const uint32_t high = f2bits(t);
        t = bits2f(sign | ((high & 0x7fffffffu) / 3 + B2));
    } else {
        t = bits2f(sign | (hx / 3 + B1));
    }
    double T = t, r;
    const double xd = x;
    r = (T * T) * T;
    T = (T * ((xd + xd) + r)) / ((xd + r) + r);
    r = (T * T) * T;
    T = (T * ((xd + xd) + r)) / ((xd + r) + r);
    return (float)T;
}

inline float frame_tet(const AeInput& in) {   // 0xce7dc0
    return (in.exposure_time_ms * in.analog_gain) * in.digital_gain;
}

}  // namespace

bool run_dark_lut(const Lib& lib, uint8_t lut[256]) { return build_dark_lut(lib, lut); }

// =============================================================================================================
// Dark score 0x126b34c (tet, SplitHdrImage, weight image (empty or AeHelper+0xf0, channel 0), saturation)
float dark_score(const Lib& lib, float tet, const SplitHdr& s, const float* wmap2ch, const float saturation[2]) {
    const RunConsts* K = run_consts(lib);
    if (!K) return 0.0f;
    const int w = s.w, h = s.h;
    std::vector<uint8_t> ldr((size_t)3 * std::max(w * h, 0), 0);
    const ExposeHqCurves* curves = exposehq_cached_curves(lib);
    const float scale = tet / s.tet;
    float sw = 0.0f, swl = 0.0f;
    for (int k = 0; k < 2; ++k) {
        expose_hq(lib, scale, s.view[k].data(), w, h, (ptrdiff_t)3 * w, 0x7fff, s.awb_gains, s.awb_ccm, saturation,
                  ldr.data(), (ptrdiff_t)3 * w, curves);
        for (int y = 0; y < h; ++y)
            for (int x = 0; x < w; ++x) {
                const size_t o = (size_t)y * w + x;
                const uint8_t* p = &ldr[3 * o];
                uint32_t m = p[2];
                if (m <= p[1]) m = p[1];
                if (m <= p[0]) m = p[0];
                const float mf = (float)s.mask[o];
                float wt = (k == 0) ? mf * K->inv255 : mf * K->ninv255 + 1.0f;
                if (wmap2ch) wt = wmap2ch[2 * o] * wt;
                const float l = (float)K->dark_lut[m];
                sw = sw + wt;
                swl = swl + wt * l;
            }
    }
    const float r = swl / (fmaxnm(sw, 1.0f) * K->c255);
    return fmaxnm(fminnm(r, 1.0f), 0.0f);
}

// AdjustAeForCuttlefish 0x127d280 (s0 short-run log brightness, s1 AeResults+0, s2 max_hdr_ratio, s3 / s4 shot TET
// range, w0 has faces, x1 &long, x2 &short)
void adjust_ae_for_cuttlefish(const Lib& lib, float logb, float avg_ldr, float mhr, float lo, float hi,
                              bool has_faces, float* lg, float* sh) {
    const RunConsts* K = run_consts(lib);
    if (!K) return;
    {
        const float a = *lg, b = *sh;
        if (a < b) { *lg = b; *sh = a; }           // fcmp s1, s2; b.pl
    }
    const float L = *lg;
    const float ratio = L / *sh;
    const float m = mhr * K->night_mhr;
    const float s13 = (m < ratio) ? ratio : m;  // fcsel s13, s14, s0, mi
    float v;
    if (K->night_key[0] >= logb) {               // b.ge
        v = K->night_val[0];
    } else if (!(K->night_key[5] > logb)) {      // b.ls
        v = K->night_val[5];
    } else {
        int base = 0;
        uint64_t n = 6;
        do {
            const uint64_t half = n >> 1;
            const int i = base + (int)half;
            if (K->night_key[i] > logb) {
                n = half;
            } else {
                base = i + 1;
                n = n - half - 1;
            }
        } while (n != 0);
        const float k0 = K->night_key[base - 1], v0 = K->night_val[base - 1];
        const float k1 = K->night_key[base], v1 = K->night_val[base];
        const float t = (logb - k0) / (k1 - k0);
        v = v1 * t + v0 * (1.0f - t);
    }
    const float e = m_exp2f(v);
    float nl = L * e;
    nl = (nl < hi) ? nl : hi;                    // fcsel mi
    nl = (nl > lo) ? nl : lo;                    // fcsel gt
    float wr = (ratio + K->night_m1) / mhr;
    float wl = (logb + K->night_9) / K->night_9;
    float q = (avg_ldr + K->night_off) / K->night_scale;
    wr = fminnm(wr, 1.0f);
    wl = fminnm(wl, 1.0f);
    *lg = nl;
    float r2 = nl / s13;
    wr = fmaxnm(wr, 0.0f);
    wl = fmaxnm(wl, 0.0f);
    r2 = wr * r2;
    const float omw = 1.0f - wr;
    const float face = has_faces ? K->night_face : 1.0f;
    const float oml = 1.0f - wl;
    q = fmaxnm(fminnm(q, 1.0f), 0.0f);
    const float s7 = *sh;
    const float s6 = q * K->night_k;
    const float a1 = omw * s7;
    const float q2 = q + q;
    const float s4 = q * s6;
    const float s5 = K->night_3 - q2;
    const float nsh = a1 + r2;
    const float s1 = s4 * s5;
    *sh = nsh;
    float ex = face * s1;
    ex = oml * ex;
    const float g = m_exp2f(ex);
    *lg = g * *lg;
    *sh = g * *sh;
    if (*lg < *sh) *sh = *lg;                    // csel x8, x20, x19, mi
    float a = *lg;
    a = (a < hi) ? a : hi;
    a = (a > lo) ? a : lo;
    *lg = a;
    float b = *sh;
    b = (b < hi) ? b : hi;
    b = (b > lo) ? b : lo;
    *sh = b;
}

// Count of clipped pixels per 8x8 quad block of each Bayer plane (16x16 raw pixels), raw16 view (0x1949388)
namespace {
inline int mirror_image(int i, int n) {
    const int p = 2 * n;
    int m = i % p;
    if (m < 0) m += p;
    return m < n ? m : p - 1 - m;
}
}  // namespace
void count_clipped_raw16(const uint16_t* raw, int w, int h, ptrdiff_t row_stride, int white, uint16_t* out, int bw,
                         int bh) {
    for (int c = 0; c < 4; ++c) {
        const int py = c >> 1, px = c & 1;
        const int pw = (w - px + 1) / 2, ph = (h - py + 1) / 2;
        for (int by = 0; by < bh; ++by)
            for (int bx = 0; bx < bw; ++bx) {
                int n = 0;
                for (int j = 0; j < 8; ++j) {
                    const int yy = 2 * mirror_image(by * 8 + j, ph) + py;
                    const uint16_t* row = raw + (ptrdiff_t)yy * row_stride;
                    for (int i = 0; i < 8; ++i) {
                        const int xx = 2 * mirror_image(bx * 8 + i, pw) + px;
                        n += (int)row[xx] >= white;
                    }
                }
                out[((size_t)c * bh + by) * bw + bx] = (uint16_t)n;
            }
    }
}

namespace {
int count_blocks(int extent) {   // (extent + 15) >> 4 with the runner's signed rounding
    int v = extent + 15;
    if (v < 0) v = extent + 30;
    return v >> 4;
}
}  // namespace

// Safe underexposure (runner 0x126325c post-pass loop): minimum over clipped blocks of the bilinear gain-map minimum
// at the block's corners times the channel's WB gain; 1 if that is <= 1
float safe_underexposure(const uint16_t* counts, int bw, int bh, int crop_w, int crop_h, const float* gm, int gw,
                         int gh, const float wb[4], int bayer, float inf) {
    uint8_t perm[4] = {0, 1, 2, 3};
    if (bayer == 4) { perm[0] = 2; perm[1] = 3; perm[2] = 0; perm[3] = 1; }
    else if (bayer == 3) { perm[0] = 1; perm[1] = 0; perm[2] = 3; perm[3] = 2; }
    else if (bayer == 2) { perm[0] = 3; perm[1] = 2; perm[2] = 1; perm[3] = 0; }
    const int gw1 = gw - 1, gh1 = gh - 1;
    const float fgw1 = (float)gw1, fgh1 = (float)gh1;
    const ptrdiff_t xs = 4, ys = (ptrdiff_t)gw * 4;
    float best = inf;
    auto clampi = [](int v, int hi) {           // csel (v <= hi ? v : hi) + bic asr #31
        int r = (v <= hi) ? v : hi;
        return r < 0 ? 0 : r;
    };
    for (int c = 0; c < 4; ++c) {
        const int p = perm[c];
        const float g = wb[p];
        const float* G = gm + p;
        for (int by = 0; by < bh; ++by) {
            const float sty = 16.0f / (float)crop_h;
            const float a = sty * (float)by;
            const float fy0 = a * fgh1;
            const float b = fminnm(sty + a, 1.0f);
            const int iy0 = (int)fcvtzs(fy0);
            const float fy1 = b * fgh1;
            const int ya = clampi(iy0, gh1), yb = clampi(iy0 + 1, gh1);
            const int iy1 = (int)fcvtzs(fy1);
            const int yc = clampi(iy1, gh1), yd = clampi(iy1 + 1, gh1);
            const float ty0 = fy0 - (float)ya, ty1 = fy1 - (float)yc;
            for (int bx = 0; bx < bw; ++bx) {
                if (counts[((size_t)c * bh + by) * bw + bx] == 0) continue;
                const float stx = 16.0f / (float)crop_w;
                const float ax = stx * (float)bx;
                const float fx0 = ax * fgw1;
                const int ix0 = (int)fcvtzs(fx0);
                const float bxx = fminnm(stx + ax, 1.0f);
                const float fx1 = bxx * fgw1;
                const int xa = clampi(ix0, gw1), xb = clampi(ix0 + 1, gw1);
                const int ix1 = (int)fcvtzs(fx1);
                const int xc = clampi(ix1, gw1), xd = clampi(ix1 + 1, gw1);
                const float tx0 = fx0 - (float)xa, tx1 = fx1 - (float)xc;
                const float ux0 = 1.0f - tx0, ux1 = 1.0f - tx1;
                auto at = [&](int y, int x) { return G[y * ys + x * xs]; };
                const float P00 = (1.0f - ty0) * (at(ya, xb) * tx0 + at(ya, xa) * ux0) +
                                  ty0 * (at(yb, xb) * tx0 + at(yb, xa) * ux0);
                const float P01 = (1.0f - ty1) * (at(yc, xa) * ux0 + tx0 * at(yc, xb)) +
                                  ty1 * (ux0 * at(yd, xa) + tx0 * at(yd, xb));
                const float P10 = (1.0f - ty0) * (ux1 * at(ya, xc) + tx1 * at(ya, xd)) +
                                  ty0 * (ux1 * at(yb, xc) + tx1 * at(yb, xd));
                const float P11 = (1.0f - ty1) * (ux1 * at(yc, xc) + tx1 * at(yc, xd)) +
                                  ty1 * (ux1 * at(yd, xc) + tx1 * at(yd, xd));
                const float m1 = (P10 <= P11) ? P10 : P11;
                const float m0 = (P00 <= P01) ? P00 : P01;
                const float m = (m0 <= m1) ? m0 : m1;
                const float v = g * m;
                best = (best <= v) ? best : v;
            }
        }
    }
    return (best <= 1.0f) ? 1.0f : best;
}

// FinalizeAe 0x12669e4
struct FinalizeIn {
    float shot_min, shot_max;      // s0, s1
    float dmin, dmax;              // AeHelper+0x08 / +0x0c
    float max_hdr_ratio;           // AeHelper+0x10
    float saturation[2];           // AeHelper+0x18
    float ev_offset;               // AeShotParams+0x3c
    int32_t ux_mode;               // AeShotParams+0x48
    float ovr[4];                  // FrameMetadata overrides 0x12650c4: max_hdr_ratio, touch, short, long
    bool has_faces;                // metering frame faces vector non-empty
    int num_metering_frames;       // AeHelper+0xb0
};
bool finalize_ae(const Lib& lib, const FinalizeIn& f, const SplitHdr& s, const Unconstrained& u, AeResults* r,
                 std::string* err) {
    const RunConsts* K = run_consts(lib);
    if (!K) return false;
    if (f.shot_max < f.shot_min) { if (err) *err = "FinalizeAe: TET range for shot is inverted"; return false; }
    if (f.dmax < f.shot_min || f.shot_max < f.dmin) {
        if (err) *err = "FinalizeAe: TET range for device and shot have no overlap";
        return false;
    }
    const float s0 = r->short_run[0], l0 = r->long_run[0];
    if (s0 == 0.0f || l0 == 0.0f) { if (err) *err = "FinalizeAe: original AE results missing"; return false; }
    const float lo = (f.shot_min <= f.dmin) ? f.dmin : f.shot_min;
    const float hi = (f.dmax <= f.shot_max) ? f.dmax : f.shot_max;
    const float mn = (s0 <= l0) ? s0 : l0;
    const float e = m_exp2f(f.ev_offset);
    float sh = e * mn;
    if (hi <= sh) sh = hi;
    if (sh <= lo) sh = lo;
    float lg = e * l0;
    if (hi <= lg) lg = hi;
    if (lg <= lo) lg = lo;
    float mhr = f.max_hdr_ratio;
    if (0.0f < f.ovr[0]) mhr = f.ovr[0];        // (--clean_live_hdr false)
    const float ratio = lg / sh;
    r->dark_score = dark_score(lib, lg, s, nullptr, f.saturation);
    const float d1 = dark_score(lib, lg, s, u.wmap[0].data(), f.saturation);
    r->dark_score_weighted = d1;
    if (!(ratio <= mhr)) {
        const float excess = ratio / mhr;
        float wgt = fminnm((d1 + K->hdr_off) / K->hdr_scale, 1.0f);
        if (wgt <= 0.0f) wgt = 0.0f;
        const float up = m_powf(excess, wgt);
        const float dn = m_powf(excess, 1.0f - wgt);
        lg = lg / dn;
        sh = sh * up;
    }
    bool overridden = false;
    if (0.0f < f.ovr[2] && 0.0f < f.ovr[3]) {   // (--clean_live_hdr false)
        sh = f.ovr[2];
        lg = f.ovr[3];
        if (lg < sh) sh = lg;                   // "short_tet can not be > long_tet; clamping short TET."
        if (sh < lo) {                          // "short TET override is below the minimum; clamping!"
            sh = (lo <= sh) ? sh : lo;
            lg = (lo <= lg) ? lg : lo;
        }
        overridden = true;                      // (above-maximum cases are only logged)
    }
    const float* wl = u.wmap[1].data();
    r->avg_ldr_long = tet_to_avg_ldr(lib, s, 1, 1, wl, f.saturation, lg, r->long_run[3], r->long_run[4]);
    if (!overridden) {
        // 0x127e7c8: ux_mode == 4 && !--flag(0x24cd0e0)  ||  --flag(0x24cd0e8): both flags false by default
        const bool night = f.ux_mode == 4;
        if (night) {
            adjust_ae_for_cuttlefish(lib, r->short_run[3], r->avg_ldr_long, mhr, lo, hi, f.has_faces, &lg, &sh);
            r->avg_ldr_long = tet_to_avg_ldr(lib, s, 1, 1, wl, f.saturation, lg, r->long_run[3], r->long_run[4]);
        }
    }
    // absl short / long TET override flags (default <= 0): no change
    r->short_tet = sh;
    r->long_tet = lg;
    if (f.num_metering_frames < 3) r->x04 = K->c999;
    return true;
}

// =============================================================================================================
namespace {
bool fail(std::string* err, const char* m) {
    if (err) *err = m;
    return false;
}
}  // namespace
}  // namespace ae71

bool compute_ae(const Lib& lib, const AeInput& in, AeResults* out, std::string* err) {
    using namespace ae71;
    const RunConsts* K = run_consts(lib);
    if (!K) return fail(err, "AE constants / tuning could not be decoded from the library");
    const Training* tr = cached_training(lib);
    if (!tr) return fail(err, "AE training data could not be read from the library");
    // ---- ComputeAeResults defaults (also RCam's result when the AE fails)
    AeResults R;
    {
        float d[4];
        std::memcpy(d, K->def00, 16);
        R.avg_ldr_long = d[0]; R.x04 = d[1]; R.short_tet = d[2]; R.long_tet = d[3];
        R.dark_score = -1.0f; R.dark_score_weighted = -1.0f;
        std::memcpy(d, K->def30, 16);
        R.safe_underexposure = d[0]; R.elapsed_s = d[1]; R.short_run[0] = d[2]; R.short_run[1] = d[3];
        std::memcpy(d, K->def40, 16);
        R.short_run[2] = d[0]; R.short_run[3] = d[1]; R.short_run[4] = d[2]; R.long_run[0] = d[3];
        R.long_run[1] = -999.0f; R.long_run[2] = -999.0f;
        std::memcpy(d, K->def58, 8);
        R.long_run[3] = d[0]; R.long_run[4] = d[1];
        R.num_faces = -1;
    }
    const AeResults defaults = R;
    auto gfail = [&](const std::string& m) {   // RCam-side failure: AeResults = defaults
        *out = defaults;
        if (err) *err = m;
        return false;
    };
    if (!in.raw || in.raw_w <= 0 || in.raw_h <= 0) return gfail("AE requires non-empty raw image.");
    if (!in.gain_map || in.gm_w <= 0 || in.gm_h <= 0) return fail(err, "missing SpatialGainMap is not supported");
    if (in.has_faces) return fail(err, "faces are not supported");
    {   // FrameMetadata check 0x1989b74 (ErrorIfLessOrEqual 0x19b5bd0, ErrorIfLess 0x19b5ab4, range 0x19b5980;
        // NaN passes every check, as fcmp unordered does)
        const float bl_max = rd_f32(lib, 0x253518);   // 65535
        std::string m;
        if (in.exposure_time_ms <= 0.0f) m = "actual_exposure_time_ms";
        else if (in.analog_gain < 1.0f) m = "actual_analog_gain";
        else if (in.digital_gain < 1.0f) m = "applied_digital_gain";
        else if (in.post_raw_digital_gain < 1.0f) m = "post_raw_digital_gain";
        else if ((float)in.tb_factor <= 0.0f) m = "temporal_binning_factor";
        else if (in.timestamp_ns == 0) m = "timestamp_ns == 0";
        else {
            int32_t ct;
            float g[4];
            std::memcpy(&ct, in.awb, 4);
            std::memcpy(g, in.awb + 4, 16);
            bool wb_ok = ct == 0 || (uint32_t)(ct - 300) <= 0x2454u;   // 0x198243c
            for (int i = 0; i < 4 && wb_ok; ++i) wb_ok = g[i] > 0.0f && !(g[i] > 16.0f);
            if (!wb_ok) m = "wb invalid.";
        }
        for (int i = 0; i < 4 && m.empty(); ++i)
            if (in.black_levels[i] < -1.0f || in.black_levels[i] > bl_max) m = "black_levels_bayer";
        if (m.empty() && ((float)in.sensor_id < 0.0f || (float)in.sensor_id > 7.0f)) m = "sensor_id";
        if (m.empty() && in.exposure_time_boost != -1.0f && in.exposure_time_boost < 1.0f) m = "exposure_time_boost";
        if (!m.empty()) return gfail("FrameMetadata check for AE failed: " + m);
    }

    // ---- AE params 0x1260180 / runner config
    const float tet_scale = K->t0;                                                   // runner+0x1dc
    const float dmin0 = ((K->devmin_num / K->t0) * K->eighth) * K->devmin_scale;     // +0x1e0
    const float dmax0 = K->tbc * K->tc8;                                             // +0x1e4
    const float vign[2] = {K->t100, K->t104};                                        // +0x1e8
    const float max_gain = K->tbc;                                                   // +0x1f0
    const float pcg[2] = {K->tb4, K->tb8};                                           // +0x1f4 / +0x1f8
    const float mhr = K->tc0;                                                        // +0x1fc
    const float sat[2] = {K->t270, K->t274};                                         // +0x200

    // ---- overrides 0x12650c4 (FrameMetadata+0xdc)
    float ovr[4] = {in.ovr_max_hdr_ratio, in.ovr_touch_scale, 0.0f, 0.0f};
    if (0.0f < in.ovr_e0 && 0.0f < in.ovr_e4 && 0.0f < in.ovr_short_tet && 0.0f < in.ovr_long_tet) {
        ovr[2] = in.ovr_short_tet;
        ovr[3] = in.ovr_long_tet;
    }

    float dmin = dmin0, dmax = dmax0, shot_min = dmin0, shot_max = dmax0;
    if (K->cfg_adjust) {
        const float tet = frame_tet(in);
        shot_min = (tet < dmin) ? dmin : tet;                                         // 0x12630ac
        // GetExposureTimeMsForAe: TB path if (FM+0x14 > 0 && tb > 0) || (!(FM+0x14 > 0) && tb > 1); otherwise the
        // exposure time (tb < 1 with FM+0x14 > 0 is logged as invalid)
        const bool tbe = in.tb_exposure_time_ms > 0.0f;
        float e = in.exposure_time_ms;
        if (tbe ? in.tb_factor > 0 : in.tb_factor > 1) {
            const float b = tbe ? in.tb_exposure_time_ms : in.exposure_time_ms;   // fcsel gt
            const float a = in.exposure_time_ms / (float)in.tb_factor;
            const float c = bionic_cbrtf((a * a) * b);                              // 0x128f9f8
            e = (c > a) ? c : a;
        }
        {                                                                            // 0x1263198
            const float g = K->cfg_pcg0 ? pcg[0] : pcg[1];
            const float s0 = g * (e * (in.analog_gain * in.digital_gain));
            const float s1 = max_gain * e;
            shot_max = (s0 < s1) ? s0 : s1;
        }
        if (shot_max < shot_min) shot_max = shot_min;                                // raising rules
        if (shot_max < dmin) shot_max = dmin;
        if (dmax < shot_max) dmax = shot_max;
    }

    // ---- AeHelper: metering (crop = AeShotParams crop), SplitHdrImage
    MeterInput mi;
    mi.raw = in.raw;
    mi.raw_w = in.raw_w;
    mi.raw_h = in.raw_h;
    mi.raw_row_stride = in.raw_row_stride;
    mi.white_level = in.white_level;
    mi.bayer_pattern = in.bayer_pattern;
    mi.exposure_time_ms = in.exposure_time_ms;
    mi.analog_gain = in.analog_gain;
    mi.digital_gain = in.digital_gain;
    std::memcpy(mi.awb, in.awb, 0x3c);
    std::memcpy(mi.black_levels, in.black_levels, 16);
    mi.has_faces = in.has_faces;
    mi.has_crop = true;
    std::memcpy(mi.crop, in.crop, 16);
    mi.gain_map = in.gain_map;
    mi.gm_w = in.gm_w;
    mi.gm_h = in.gm_h;
    mi.gm_vignette_applied = in.gm_vignette_applied;
    mi.vignette[0] = vign[0];
    mi.vignette[1] = vign[1];
    SplitHdr s;
    if (!build_split_hdr(lib, mi, &s)) return gfail("metering / SplitHdrImage failed");

    // ---- ComputeUnconstrainedAe
    CuaParams cp;
    cp.touch_weight_scale = ovr[1];
    cp.device_min_tet = dmin;
    cp.device_max_tet = dmax;
    cp.tet_scale = tet_scale;
    cp.saturation[0] = sat[0];
    cp.saturation[1] = sat[1];
    cp.fine_convergence = false;   // AeHelper+0x70: factory argument 0 from the runner
    cp.keep_all_matches = false;
    cp.crop_enabled = true;
    std::memcpy(cp.crop, in.crop, 16);
    cp.num_metering_frames = 1;
    cp.num_faces = 0;
    Unconstrained u;
    if (!compute_unconstrained(lib, cp, s, *tr, &u)) return gfail("ComputeUnconstrainedAe failed");
    for (int k = 0; k < 5; ++k) {
        const RunResult& a = u.run[0];
        const RunResult& b = u.run[1];
        const float va[5] = {a.tet, a.T, a.max_sim, a.log_brightness, a.resid};
        const float vb[5] = {b.tet, b.T, b.max_sim, b.log_brightness, b.resid};
        R.short_run[k] = va[k];
        R.long_run[k] = vb[k];
    }
    R.num_faces = u.num_faces;
    R.elapsed_s = 0.0f;   // +0x34: RunDualAe wall-clock time (not reproducible)

    // ---- safe underexposure post-pass
    if (K->cfg_adjust && !in.skip_safe_underexposure && K->cfg_safe) {
        const float um = (R.short_run[0] <= R.long_run[0]) ? R.short_run[0] : R.long_run[0];
        if (um < shot_min) {
            int rect[4];
            if (!aem_fastcrop_rect(in.raw_w, in.raw_h, in.crop, rect)) return gfail("FastCrop failed");
            const int cw = rect[1] - rect[0], ch = rect[3] - rect[2];
            const uint16_t* cr = in.raw + (ptrdiff_t)rect[2] * in.raw_row_stride + rect[0];
            const int bw = count_blocks(cw), bh = count_blocks(ch);
            std::vector<uint16_t> counts((size_t)bw * bh * 4);
            count_clipped_raw16(cr, cw, ch, in.raw_row_stride, in.white_level, counts.data(), bw, bh);
            std::vector<float> rg((size_t)in.gm_w * in.gm_h * 4);
            aem_resize_and_crop(in.gain_map, in.gm_w, in.gm_h, in.crop, rg.data(), in.gm_w, in.gm_h);
            float wb[4];
            std::memcpy(wb, in.awb + 4, 16);
            const float su = safe_underexposure(counts.data(), bw, bh, cw, ch, rg.data(), in.gm_w, in.gm_h, wb,
                                                in.bayer_pattern, K->inf);
            float q = shot_min / su;
            if (q <= dmin) q = dmin;
            shot_min = q;
            R.safe_underexposure = su;
        }
    }

    // ---- FinalizeAe
    FinalizeIn f;
    f.shot_min = shot_min;
    f.shot_max = shot_max;
    f.dmin = dmin;
    f.dmax = dmax;
    f.max_hdr_ratio = mhr;
    f.saturation[0] = sat[0];
    f.saturation[1] = sat[1];
    f.ev_offset = in.ev_offset;
    f.ux_mode = in.ux_mode;
    std::memcpy(f.ovr, ovr, 16);
    f.has_faces = in.has_faces;
    f.num_metering_frames = 1;
    {
        std::string e2;
        if (!finalize_ae(lib, f, s, u, &R, &e2)) return gfail(e2);
    }
    R.timestamps_ns.assign(1, in.timestamp_ns);
    *out = R;
    return true;
}

bool ae_frp(const Lib& lib, const AeInput& in, const AeResults& r, AeFrp* o, std::string* err) {
    using namespace ae71;
    const RunConsts* K = run_consts(lib);
    if (!K) return fail(err, "AE constants / tuning could not be decoded from the library");
    const float tet = frame_tet(in);
    const float s = r.short_tet, l = r.long_tet;
    o->x688 = K->t0 * tet;
    o->x6dc = (s * (l / s)) / s;
    o->x6d8 = s / tet;
    o->x6d0 = K->t2b0;
    o->x6e0 = r.dark_score;
    o->x6d4 = r.safe_underexposure;
    return true;
}

namespace ae71 {
namespace {
// ---- Tuning decode.  Writers of the fields of the Tuning object FinishImage hands to RunAe / the FRP builder, found
// with an emulator write-watch (harness/ae71_hk_tun.py): the Tuning ctor 0xc02aa4 (defaults), its sub-object ctor
// 0x125d280 (+0x190) and the per-device setter of GetTuning ('blueline' branch, 0x125ec48.. / 0x125f7f8..), then the
// copy into FinishImage's object (0x1260c60 / 0x12610d4).
constexpr uint64_t kT0[2] = {0x125f7f8, 0x125f7fc};   // +0x000 mov w8, #0xe2f1; movk w8, #0x418c, lsl #16 (17.61)
constexpr uint64_t kTb4 = 0x125f84c;                  // +0x0b4 mov w9, #0x41d40000 (26.5)
constexpr uint64_t kTb8 = 0x125f1cc;                  // +0x0b8 mov w8, #0x41d40000 (26.5)
constexpr uint64_t kTbcData = 0x17e01c;               // +0x0bc ctor: q0 = [0x17e010] stored at +0xb0 (102)
constexpr uint64_t kTc0[2] = {0xc02af0, 0xc02af4};   // +0x0c0 ctor: mov x8, #0xcccd; movk #0x4114 (9.3)
constexpr uint64_t kTc8 = 0x125f848;                  // +0x0c8 mov w8, #0x43480000 (200)
constexpr uint64_t kT100 = 0x125f034;                 // +0x100/+0x104 fmov v1.2s, #1.0 (str d1 at 0x125f058)
constexpr uint64_t kT270Data = 0x179f18;              // +0x270/+0x274 ldr d0 (1.0, 1.67) (str d0 at 0x126026c)
constexpr uint64_t kT2b0 = 0x125d298;                 // +0x2b0 sub-object ctor: mov w9, #1; str w9, [x0, #0x120]
bool load_tuning(const Lib& lib, RunConsts& k) {
    uint32_t b0, bb4, bb8, bc0, bc8;
    bool ok = movz_movk32(lib, {kT0[0], kT0[1]}, &b0);
    ok = mov32(lib, kTb4, &bb4) && ok;
    ok = mov32(lib, kTb8, &bb8) && ok;
    ok = movz_movk32(lib, {kTc0[0], kTc0[1]}, &bc0) && ok;
    ok = mov32(lib, kTc8, &bc8) && ok;
    ok = fmov_ok(lib, kT100, &k.t100) && ok;
    ok = mov32(lib, kT2b0, &k.t2b0) && ok;
    k.t0 = bits2f(b0);
    k.tb4 = bits2f(bb4);
    k.tb8 = bits2f(bb8);
    k.tbc = rd_f32(lib, kTbcData);
    k.tc0 = bits2f(bc0);
    k.tc8 = bits2f(bc8);
    k.t104 = k.t100;
    k.t270 = rd_f32(lib, kT270Data);
    k.t274 = rd_f32(lib, kT270Data + 4);
    return ok;
}
}  // namespace
}  // namespace ae71

}  // namespace f71
