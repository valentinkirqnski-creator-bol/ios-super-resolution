// RCam 7.1.015 Low Light AWB featurization (FeaturizeImageHalideF 0xca68fc), clean-room reproduction ported from
// the 8.4.167 replica (the algorithm notes below are 8.4's, with 8.4 addresses; 7.1 operation orders are in the
// code, e.g. tu = ((lG - lR) - first) / bin). See awb71_feat.h. Built with -ffp-contract=off; float arithmetic follows AArch64 semantics
// (correctly rounded FMA where the shipped code fuses, default NaN / NaN propagation as on the device).
//
// Algorithm (both pipelines are serial Halide code; addresses are of the soft variant 0x1f47edc unless noted):
//  1. Chroma histogram of the masked image (row loop 0x1f49a30, x loop 0x1f4aa5c / 0x1f4ac40 / 0x1f4aea0; rows
//     outside the mask's y range use the clamped copies 0x1f48cb4 / 0x1f4b298):
//       for y, for x (serial, row-major):  m = (float)mask(x, y);  R = I0*m, G = I1*m, B = I2*m
//       lR, lG, lB = halide_log(v == 0 ? 2^-23 : v)       (log < 0 -> NaN; the log row is computed 8 lanes at a time)
//       tu = (lG - (lR + first)) / bin,  tv = (lG - (lB + first)) / bin
//       valid = ((R*G)*B != 0) ? 1 : 0
//       soft: iu = floor(tu) & 63, iv = floor(tv) & 63, fu = tu - floor(tu), fv likewise;
//             4 planes P[k][iu][iv] = fma(w_k, valid, P[k][iu][iv]) with
//             w = ((1-fv)(1-fu), fv(1-fu), (1-fv)fu, fv fu)   (planes = corners (0,0), (0,+1), (+1,0), (+1,+1));
//             combine 0x1f4bc1c: H[u][v] = ((P0[u][v] + P1[u][v-1]) + P2[u-1][v]) + P3[u-1][v-1] (indices mod 64)
//       hard (0x1f43efc): iu = (int)rint(tu) & 63 (round half even), iv likewise; H[iu][iv] += valid (u32 counts)
//  2. Deviation image (0x1f4c108): for c, y, x with edge-clamped neighbours (cx, cy) of the 3x3 window
//     (dy outer, dx inner, centre included): wgt = (uint8)(mask(x,y) * mask(cx,cy)) (8-bit product, wraps),
//       num = fma(|I_c(cx,cy) - I_c(x,y)|, (float)wgt, num),  cnt += wgt (u32),
//       D_c(x,y) = num / fmax((float)cnt, 2^-23)
//  3. Same histogram as 1 of D (no mask: R, G, B = D0, D1, D2): row loop 0x1f4de38 (soft) -> H1.
//  4. Totals (0x1f4be18 / 0x1f4e658): 4 x 4 partial sums S[g][l] = sum over rows u = 4i + g (i = 0..15) and columns
//     v = 4q + l (q = 0..15) of H, serial in (i, q); total = S[0][0] + S[0][1] + ... + S[3][3] (serial).
//     Hard: u32 sum (wrapping), then (float)(int32).
//  5. out[0] = H0 / fmax(T0, 2^-23), out[1] = H1 / fmax(T1, 2^-23)  (hard: (float)(int32)count / ...).
#include "awb71_feat.h"

#include <cmath>
#include <cstring>

namespace f71 {
namespace awb {

namespace {

inline float bf(uint32_t u) { float f; std::memcpy(&f, &u, 4); return f; }
inline uint32_t fb(float f) { uint32_t u; std::memcpy(&u, &f, 4); return u; }

// ---- AArch64 scalar float semantics (FPCR default: round to nearest, no flush-to-zero, default NaN 0x7fc00000
// for invalid operations, NaN operands propagated quieted in the architectural priority order)
inline bool isnan_b(uint32_t b) { return (b & 0x7F800000u) == 0x7F800000u && (b & 0x7FFFFFu); }
inline bool issnan_b(uint32_t b) { return isnan_b(b) && !(b & 0x400000u); }
const uint32_t kDefaultNaN = 0x7FC00000u;
// FPProcessNaNs (2 operands)
inline bool nan2(float a, float b, float& r) {
    const uint32_t x = fb(a), y = fb(b);
    if (issnan_b(x)) r = bf(x | 0x400000u);
    else if (issnan_b(y)) r = bf(y | 0x400000u);
    else if (isnan_b(x)) r = a;
    else if (isnan_b(y)) r = b;
    else return false;
    return true;
}
inline float dnan(float r) { return std::isnan(r) ? bf(kDefaultNaN) : r; }
inline float a_add(float a, float b) { float r; return nan2(a, b, r) ? r : dnan(a + b); }
inline float a_sub(float a, float b) { float r; return nan2(a, b, r) ? r : dnan(a - b); }
inline float a_mul(float a, float b) { float r; return nan2(a, b, r) ? r : dnan(a * b); }
inline float a_div(float a, float b) { float r; return nan2(a, b, r) ? r : dnan(a / b); }
inline float a_abd(float a, float b) { return bf(fb(a_sub(a, b)) & 0x7FFFFFFFu); }   // FABD: |a - b|, sign cleared
// FMAX (NaN operands propagated, +0 > -0)
inline float a_max(float a, float b) {
    float r;
    if (nan2(a, b, r)) return r;
    if (a == 0.f && b == 0.f) return std::signbit(a) ? b : a;
    return a > b ? a : b;
}
// correctly rounded single-precision fused multiply-add x * y + z (product exact in double; TwoSum error term
// breaks the one double-rounding case, a double sum lying exactly on a float rounding midpoint)
inline float fma_exact(float x, float y, float z) {
    const double p = (double)x * (double)y;
    const double s = p + (double)z;
    if (!std::isfinite(s) || !std::isfinite(p)) return (float)s;
    const double bb = s - p;
    const double e = (p - (s - bb)) + ((double)z - bb);
    const float r = (float)s;
    const double dr = (double)r;
    if (e == 0.0 || dr == s || !std::isfinite(r)) return r;
    const float o = std::nextafter(r, s > dr ? INFINITY : -INFINITY);
    if (!std::isfinite(o) || s - dr != (double)o - s) return r;        // not a midpoint
    const bool up = e > 0;                                                // exact value s + e
    return up ? (r > o ? r : o) : (r < o ? r : o);
}
// FMLA lane: FPMulAdd(addend, op1, op2)
inline float a_fma(float addend, float op1, float op2) {
    const uint32_t a = fb(addend), x = fb(op1), y = fb(op2);
    const bool inf_zero = (std::isinf(op1) && op2 == 0.f) || (op1 == 0.f && std::isinf(op2));
    if (isnan_b(a) && !issnan_b(a) && inf_zero) return bf(kDefaultNaN);
    if (issnan_b(a)) return bf(a | 0x400000u);
    if (issnan_b(x)) return bf(x | 0x400000u);
    if (issnan_b(y)) return bf(y | 0x400000u);
    if (isnan_b(a)) return addend;
    if (isnan_b(x)) return op1;
    if (isnan_b(y)) return op2;
    return dnan(fma_exact(op1, op2, addend));
}
// AArch64 FCVTZS (float -> int32, toward zero, saturating, NaN -> 0)
inline int32_t arm_fcvtzs(float x) {
    if (std::isnan(x)) return 0;
    if (x >= 2147483648.f) return 2147483647;
    if (x < -2147483648.f) return (-2147483647 - 1);
    return (int32_t)x;
}

// ---- instruction decoders for constants the compiler materialised in code
uint32_t movi32(uint32_t w) {        // MOVI (vector, 32-bit shifted immediate)
    const uint32_t imm8 = (((w >> 16) & 7) << 5) | ((w >> 5) & 31);
    const unsigned cmode = (w >> 12) & 15;
    return imm8 << (8 * ((cmode >> 1) & 3));
}
bool is_movi32(uint32_t w) { return (w & 0xBFF80C00u) == 0x0F000400u && ((w >> 12) & 9) == 0 && !((w >> 29) & 1); }
// FMOV (vector, immediate, single precision): VFPExpandImm(imm8)
bool fmov_vec(uint32_t w, float& out) {
    if ((w & 0xBFF8FC00u) != 0x0F00F400u) return false;
    const uint32_t imm8 = (((w >> 16) & 7) << 5) | ((w >> 5) & 31);
    const uint32_t a = imm8 >> 7, b = (imm8 >> 6) & 1, cd = (imm8 >> 4) & 3, efgh = imm8 & 15;
    out = bf((a << 31) | ((b ^ 1) << 30) | (b ? (0x1Fu << 25) : 0u) | (cd << 23) | (efgh << 19));
    return true;
}
// AND (immediate, 32-bit) with a low-bits mask (N = 0, immr = 0): returns the mask or 0
uint32_t and_lowmask(uint32_t w) {
    if ((w & 0xFFC00000u) != 0x12000000u || ((w >> 16) & 63) != 0) return 0;
    const unsigned imms = (w >> 10) & 63;
    return imms < 31 ? ((1u << (imms + 1)) - 1) : 0;
}

// Halide halide_log as compiled in both pipelines (range reduction to [0.75, 1.5), even/odd polynomial, FMA).
// v: the value after the zero patch. Negative v -> 1.0 for the arithmetic, NaN result.
inline float h_log(const FeatConsts& k, float v) {
    const bool neg = v < 0.f;
    const float xs = neg ? k.one : v;
    const int32_t xi = (int32_t)fb(xs);
    const int32_t nm = (int32_t)((uint32_t)xi & k.mant_mask);
    const int32_t ne = 0x7F - (nm >> 22);
    const float red = bf(((uint32_t)ne << 23) | (uint32_t)nm);
    const float x1 = red + k.mone;
    const float x2 = x1 * x1;
    float ev = fma_exact(x2, k.lc[0], k.lc[1]);
    ev = fma_exact(x2, ev, k.lc[2]);
    ev = fma_exact(x2, ev, k.lc[3]);
    float od = fma_exact(-x2, k.lc[4], k.lc[5]);            // fmls: c5 - x2 * c4
    od = fma_exact(x2, od, k.lc[6]);
    od = fma_exact(x2, od, k.lc[7]);
    float r = fma_exact(x1, x2 * ev, x1);
    r = fma_exact(x2, od, r);
    const float e = (float)((xi >> 23) - ne);
    r = fma_exact(e, k.ln2, r);
    return neg ? bf(k.nan_bits) : r;
}

inline float zpatch(const FeatConsts& k, float v) { return v == 0.f ? k.eps : v; }

// the two log-chroma coordinates of one pixel (R, G, B already masked)
inline void chroma(const FeatConsts& k, float R, float G, float B, float first, float bin, float& tu, float& tv) {
    const float lr = h_log(k, zpatch(k, R)), lg = h_log(k, zpatch(k, G)), lb = h_log(k, zpatch(k, B));
    tu = a_div(a_sub(a_sub(lg, lr), first), bin);         // 7.1: ((lG - lR) - first) / bin  (0xca9270..)
    tv = a_div(a_sub(a_sub(lg, lb), first), bin);
}

// 3x3 mask-weighted mean absolute deviation (0x1f4c108)
void deviation(const FeatConsts& k, const float* img, const uint8_t* mask, int w, int h, float* D) {
    const size_t n = (size_t)w * h;
    auto cl = [](int v, int hi) { return v < 0 ? 0 : (v > hi ? hi : v); };
    for (int c = 0; c < 3; ++c) {
        const float* I = img + c * n;
        for (int y = 0; y < h; ++y)
            for (int x = 0; x < w; ++x) {
                const uint8_t m0 = mask[(size_t)y * w + x];
                const float i0 = I[(size_t)y * w + x];
                uint32_t cnt = 0;
                float num = 0.f;
                for (int dy = -1; dy <= 1; ++dy) {
                    const int cy = cl(y + dy, h - 1);
                    for (int dx = -1; dx <= 1; ++dx) {
                        const int cx = cl(x + dx, w - 1);
                        const uint8_t wg = (uint8_t)(m0 * mask[(size_t)cy * w + cx]);
                        cnt += wg;
                        num = a_fma(num, a_abd(I[(size_t)cy * w + cx], i0), (float)wg);
                    }
                }
                D[c * n + (size_t)y * w + x] = a_div(num, a_max((float)cnt, k.eps));
            }
    }
}

// hard splat: integer counts
void hard_hist(const FeatConsts& k, const float* img, const uint8_t* mask, int w, int h, float first, float bin,
               uint32_t* H) {
    const int nb = k.bins, wm = nb - 1;
    const size_t n = (size_t)w * h;
    std::memset(H, 0, sizeof(uint32_t) * nb * nb);
    for (int y = 0; y < h; ++y)
        for (int x = 0; x < w; ++x) {
            const size_t p = (size_t)y * w + x;
            float R = img[p], G = img[n + p], B = img[2 * n + p];
            if (mask) {
                const float m = (float)mask[p];
                R = a_mul(R, m);
                G = a_mul(G, m);
                B = a_mul(B, m);
            }
            float tu, tv;
            chroma(k, R, G, B, first, bin, tu, tv);
            const int iu = arm_fcvtzs(std::nearbyint(tu)) & wm, iv = arm_fcvtzs(std::nearbyint(tv)) & wm;
            if (a_mul(a_mul(R, G), B) != 0.f) H[(size_t)iu * nb + iv] += 1;
        }
}

}  // namespace

bool feat_load(const Lib& lib, FeatConsts& k, std::string& err) {
    auto movf = [&](uint64_t a, uint64_t b) { return bf((uint32_t)lib.mov_seq({a, b})); };
    // FeaturizeImageHalideF 0xca68fc: halide_log constants (mov/movk pairs at 0xca7340.., kept in stack slots)
    k.lc[0] = movf(0xCA7344, 0xCA735C);
    k.lc[1] = movf(0xCA7364, 0xCA7370);
    k.lc[2] = movf(0xCA7378, 0xCA7388);
    k.lc[3] = movf(0xCA7390, 0xCA73A0);
    k.lc[4] = movf(0xCA73A8, 0xCA73BC);
    k.lc[5] = movf(0xCA73C4, 0xCA73D4);
    k.lc[6] = movf(0xCA73DC, 0xCA73EC);
    k.lc[7] = movf(0xCA73F4, 0xCA7404);
    k.ln2 = movf(0xCA740C, 0xCA7414);
    k.mant_mask = (uint32_t)lib.mov_seq({0xCA7340});
    k.nan_bits = (uint32_t)lib.mov_seq({0xCA7424});
    const uint32_t we = lib.insn(0xCA74D4);
    if (!is_movi32(we)) { err = "feat_load: no MOVI at the eps site"; return false; }
    k.eps = bf(movi32(we));
    float f1, fm1;
    if (!fmov_vec(lib.insn(0xCA733C), f1) || !fmov_vec(lib.insn(0xCA726C), fm1)) {
        err = "feat_load: FMOV immediates not found";
        return false;
    }
    k.one = f1;
    k.mone = fm1;
    const uint32_t m1 = and_lowmask(lib.insn(0xCA9298)), m2 = and_lowmask(lib.insn(0xCA929C));
    if (!m1 || m1 != m2) { err = "feat_load: bin wrap mask not found"; return false; }
    k.bins = (int)m1 + 1;
    if (k.mant_mask != 0x807FFFFFu || k.nan_bits != 0x7FC00000u || k.bins != 64 || k.one != 1.f || k.mone != -1.f ||
        k.eps != bf(0x34000000u)) {
        err = "feat_load: unexpected constants (library mismatch?)";
        return false;
    }
    return true;
}

void feat_hard(const FeatConsts& k, const float* img, const uint8_t* mask, int w, int h, float first, float bin,
               float* out, float* dev) {
    const int nb = k.bins;
    const size_t pl = (size_t)nb * nb;
    std::vector<uint32_t> H0(pl), H1(pl);
    std::vector<float> D;
    hard_hist(k, img, mask, w, h, first, bin, H0.data());
    float* Dp = dev;
    if (!Dp) {
        D.resize((size_t)3 * w * h);
        Dp = D.data();
    }
    deviation(k, img, mask, w, h, Dp);
    hard_hist(k, Dp, nullptr, w, h, first, bin, H1.data());
    uint32_t s0 = 0, s1 = 0;
    for (size_t i = 0; i < pl; ++i) {
        s0 += H0[i];
        s1 += H1[i];
    }
    const float t0 = a_max((float)(int32_t)s0, k.eps), t1 = a_max((float)(int32_t)s1, k.eps);
    for (size_t i = 0; i < pl; ++i) {
        out[i] = a_div((float)(int32_t)H0[i], t0);
        out[pl + i] = a_div((float)(int32_t)H1[i], t1);
    }
}

}  // namespace awb
}  // namespace f71
