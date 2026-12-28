// RCam 7.1.015 Low Light AWB (FFCC): AwbStatsRawHalide 0xc7cdbc, clean-room C++ reproduction (ported from the
// 8.4.167 replica: addresses 0x1f..... below are of the 8.4 build, the schedule is the same in 7.1).
// Built with -ffp-contract=off: the two fused multiply-adds of the gain-map interpolation are explicit Fma helpers;
// every float operation follows AArch64 semantics (NaN propagation order, default NaN 0x7fc00000, -0 < +0 in
// FMIN / FMAX). Operation order established with a dynamic symbolic dataflow trace of the reference's code in the
// emulator (tests/symtrace.py via tests/stats_trace.py) and black-box calls (tests/stats_emu.py).
//
// Stages (Halide; addresses inside 0x1f16134):
//   0x1f17ef4  per gain-map row j, per output column bx (4 channels interleaved, 4 lanes = 1 column):
//              fx = f(bx) / rx, fl = frintm(fx), i = fcvtzs(fl), i0 = max(min(i, gw-1), 0),
//              i1 = max(min(i + 1, gw-1), 0); G = (1/white) * (scale * gm); r = fma(fx - fl, G[i1], fma(G[i0], fl - fx, G[i0]))
//   0x1f1829c  per output row by: u8 mask of the quads (all 4 samples in ((u16)dark, (u16)bright)), u16 count and
//              u32 per-plane sums of the valid quads per block
//   0x1f19238  mean = f(sum) / f(max(count, 1)); y-interpolation of the gain rows (same index rule) with weights
//              (fl - fy) + 1 and fy - fl; v = min(g * max(mean - black, 0), 1); G1 + G2; 5-tap plus median
//              (min / max network), G * 0.5.
#include "awb71_stats.h"

#include <cmath>
#include <cstring>
#include <vector>

namespace f71 {
namespace awb {

namespace {

inline float bf(uint32_t u) { float f; std::memcpy(&f, &u, 4); return f; }
inline uint32_t fb(float f) { uint32_t u; std::memcpy(&u, &f, 4); return u; }

// ---- AArch64 scalar float semantics
inline bool isnan_b(uint32_t b) { return (b & 0x7F800000u) == 0x7F800000u && (b & 0x7FFFFFu); }
inline bool issnan_b(uint32_t b) { return isnan_b(b) && !(b & 0x400000u); }
const uint32_t kDefaultNaN = 0x7FC00000u;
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
inline float qnan1(float a) { return bf(fb(a) | 0x400000u); }
inline float Add(float a, float b) { float r; return nan2(a, b, r) ? r : dnan(a + b); }
inline float Sub(float a, float b) { float r; return nan2(a, b, r) ? r : dnan(a - b); }
inline float Mul(float a, float b) { float r; return nan2(a, b, r) ? r : dnan(a * b); }
inline float Div(float a, float b) { float r; return nan2(a, b, r) ? r : dnan(a / b); }
inline float Min(float a, float b) {      // FMIN
    float r;
    if (nan2(a, b, r)) return r;
    if (a == 0.f && b == 0.f) return std::signbit(a) ? a : b;
    return a < b ? a : b;
}
inline float Max(float a, float b) {      // FMAX
    float r;
    if (nan2(a, b, r)) return r;
    if (a == 0.f && b == 0.f) return std::signbit(a) ? b : a;
    return a > b ? a : b;
}
// correctly rounded single-precision x * y + z
inline float fma_exact(float x, float y, float z) {
    const double p = (double)x * (double)y;   // exact
    const double s = p + (double)z;
    if (!std::isfinite(s) || !std::isfinite(p)) return (float)s;
    const double bb = s - p;
    const double e = (p - (s - bb)) + ((double)z - bb);   // s + e == p + z exactly
    const float r = (float)s;
    const double dr = (double)r;
    if (e == 0.0 || dr == s || !std::isfinite(r)) return r;
    const float o = std::nextafter(r, s > dr ? INFINITY : -INFINITY);
    if (!std::isfinite(o) || s - dr != (double)o - s) return r;   // not a tie in double: rounding of s is right
    const bool up = e > 0;
    return up ? (r > o ? r : o) : (r < o ? r : o);
}
// FPMulAdd(addend, op1, op2) = addend + op1 * op2 (FMLA lane)
inline float Fma(float addend, float op1, float op2) {
    const uint32_t a = fb(addend), x = fb(op1), y = fb(op2);
    const bool inf_zero = (std::isinf(op1) && op2 == 0.f) || (op1 == 0.f && std::isinf(op2));
    if (isnan_b(a) && !issnan_b(a) && inf_zero) return bf(kDefaultNaN);
    if (issnan_b(a)) return bf(a | 0x400000u);
    if (issnan_b(x)) return bf(x | 0x400000u);
    if (issnan_b(y)) return bf(y | 0x400000u);
    if (isnan_b(a)) return addend;
    if (isnan_b(x)) return op1;
    if (isnan_b(y)) return op2;
    if (inf_zero) return bf(kDefaultNaN);
    return dnan(fma_exact(op1, op2, addend));
}
inline float Floor(float a) { return std::isnan(a) ? qnan1(a) : std::floor(a); }   // FRINTM
inline int64_t FcvtmsW(float x) {   // FCVTMS (32-bit): floor, saturating, NaN -> 0
    if (std::isnan(x)) return 0;
    const float f = std::floor(x);
    if (f >= 2147483648.f) return 2147483647;
    if (f < -2147483648.f) return (-2147483647 - 1);
    return (int64_t)f;
}
inline int32_t Cvtzs(float x) {      // FCVTZS: toward zero, saturating, NaN -> 0
    if (std::isnan(x)) return 0;
    if (x >= 2147483648.f) return 2147483647;
    if (x < -2147483648.f) return (-2147483647 - 1);
    return (int32_t)x;
}

// ---- instruction decoders for constants the compiler materialised in code
bool movi32(uint32_t w, uint32_t& out) {     // MOVI (vector, 32-bit shifted immediate, Q = 1)
    if ((w & 0xBFF89C00u) != 0x0F000400u) return false;   // op = 0, cmode = 0xx0
    const uint32_t imm8 = (((w >> 16) & 7) << 5) | ((w >> 5) & 31);
    const unsigned cmode = (w >> 12) & 15;
    out = imm8 << (8 * ((cmode >> 1) & 3));
    return true;
}
bool fmov_vec(uint32_t w, float& out) {      // FMOV (vector, immediate), single precision
    if ((w & 0xBFF8FC00u) != 0x0F00F400u) return false;
    const uint32_t imm8 = (((w >> 16) & 7) << 5) | ((w >> 5) & 31);
    const uint32_t a = imm8 >> 7, b = (imm8 >> 6) & 1, cd = (imm8 >> 4) & 3;
    const uint32_t exp = ((b ^ 1) << 7) | (b ? 0x7Cu : 0u) | cd;
    out = bf((a << 31) | (exp << 23) | ((imm8 & 15) << 19));
    return true;
}

inline uint16_t u16(int v) { return (uint16_t)(uint32_t)v; }

// plane (2 * dy + dx) of the gain-map channels R, G(R row), G(B row), B for the RCam CFA enum
void cfa_planes(int bayer, int p[4]) {
    static const int t[4][4] = {{0, 1, 2, 3},    // 1 RGGB
                                {3, 2, 1, 0},    // 2 BGGR
                                {1, 0, 3, 2},    // 3 GRBG
                                {2, 3, 0, 1}};   // other: GBRG
    const int r = bayer == 1 ? 0 : bayer == 2 ? 1 : bayer == 3 ? 2 : 3;
    for (int i = 0; i < 4; ++i) p[i] = t[r][i];
}

// clamped bilinear source indices and weights of one output coordinate
struct Tap {
    int i0, i1;
    float t, n;      // t = f - fl, n = fl - f
};
// 7.1: x uses f = b / ratio, y uses f = b * (1 / ratio) (inv = true, the reciprocal hoisted by Halide)
inline Tap tap(int b, float ratio, int g, bool inv = false) {
    const float f = inv ? Mul((float)b, Div(1.0f, ratio)) : Div((float)b, ratio);
    const float fl = Floor(f);
    const int32_t i = Cvtzs(fl);
    Tap r;
    const int32_t i1 = (int32_t)((uint32_t)i + 1u);
    r.i0 = std::max(std::min(i, g - 1), 0);
    r.i1 = std::max(std::min(i1, g - 1), 0);
    r.t = Sub(f, fl);
    r.n = Sub(fl, f);
    return r;
}

// Halide's 5-tap median network: c centre, l left, r right, d down, u up
inline float med5(float c, float l, float r, float d, float u) {
    const float p = Min(Max(c, l), Max(r, d));
    const float q = Max(Min(c, l), Min(r, d));
    return Max(Min(Max(p, q), u), Min(p, q));
}

}  // namespace

bool stats_load(const Lib& lib, StatsConsts& k, std::string& err) {
    // 0xc7d054: FMOV s0, #1.0 (numerator of 1 / white); 0xc7ecb0: FMOV v1.4s, #1.0 (upper clamp);
    // 0xc883ec: MOVI v5.4s, #0x3f, lsl #24 (0.5, G average)
    if (!Lib::fmov_imm(lib.insn(0xC7D054), k.one)) { err = "stats_load: FMOV #1.0 not found"; return false; }
    if (!fmov_vec(lib.insn(0xC7ECB0), k.clamp_hi)) { err = "stats_load: vector FMOV not found"; return false; }
    uint32_t h;
    if (!movi32(lib.insn(0xC883EC), h)) { err = "stats_load: MOVI 0.5 not found"; return false; }
    k.half = bf(h);
    if (k.one != 1.f || k.clamp_hi != 1.f || k.half != 0.5f) { err = "stats_load: unexpected constants"; return false; }
    return true;
}

bool stats_raw(const StatsConsts& k, const uint16_t* raw, int w, int h, int stride, const float* gm, int gw, int gh,
               const float black[4], const StatsArgs& a, float* out) {
    const int ow = a.ow, oh = a.oh, bw = a.block_w, bh = a.block_h;
    // ---- Halide bounds checks of the wrapper (access_out_of_bounds -> error)
    if (ow < 8 || oh < 1 || gw < 1 || gh < 1) return false;
    {
        // 7.1 (no 32-sample minimum row span as in 8.4): raw columns [2 x0, xe), rows [2 y0, ye) inside the raw
        const int64_t xe = 2 * ((int64_t)a.x0 + (int64_t)bw * ow);     // one past the last raw column used
        const int64_t xs = 2 * (int64_t)a.x0;
        const int64_t ye = 2 * ((int64_t)a.y0 + (int64_t)bh * oh);
        const int64_t ys = 2 * (int64_t)a.y0;
        if (xs < 0 || xe > w || ys < 0 || ye > h) return false;
    }
    const uint16_t dark = u16(a.dark), bright = u16(a.bright);
    int pl[4];
    cfa_planes(a.bayer, pl);

    // ---- block sums (u32) and counts (u16) of the valid quads
    const size_t nb = (size_t)ow * oh;
    std::vector<uint32_t> S(4 * nb, 0u);
    std::vector<uint16_t> C(nb, 0);
    for (int by = 0; by < oh; ++by) {
        for (int bx = 0; bx < ow; ++bx) {
            uint32_t s[4] = {0, 0, 0, 0};
            uint16_t n = 0;
            for (int qy = 0; qy < bh; ++qy) {
                const int y = 2 * (a.y0 + bh * by + qy);
                const uint16_t* r0 = raw + (size_t)y * stride;
                const uint16_t* r1 = r0 + stride;
                for (int qx = 0; qx < bw; ++qx) {
                    const int x = 2 * (a.x0 + bw * bx + qx);
                    const uint16_t v[4] = {r0[x], r0[x + 1], r1[x], r1[x + 1]};
                    bool ok = true;
                    for (int p = 0; p < 4; ++p) ok = ok && v[p] > dark && v[p] < bright;
                    if (!ok) continue;
                    for (int p = 0; p < 4; ++p) s[p] += v[p];
                    ++n;
                }
            }
            for (int p = 0; p < 4; ++p) S[p * nb + (size_t)by * ow + bx] = s[p];
            C[(size_t)by * ow + bx] = n;
        }
    }

    // ---- gain map: x-interpolated rows (task 0xc7eb44, one parfor call per channel, one task per buffer row r).
    // 7.1: the row buffer is indexed by the unclamped y tap (rows r and r + 1 of floor(fy)); buffer row r holds
    // gain-map row clamp(r, 0, gh - 1). Rows 0 <= r < gh (steady state of Halide's loop partition): vectors of 4
    // columns with fx = f(x) / rx, plus, when ow % 4 != 0, the last vector [ow - 4, ow) recomputed with
    // fx = f(x) * (1 / rx) (0xc7ec98..0xc7ed94); rows r >= gh (or < 0): every vector with f(x) / rx (0xc7eda4..).
    const float inv_white = Div(k.one, (float)u16(a.white));     // white & 0xffff, UCVTF
    const float rx = Div((float)(ow - 1), (float)(gw - 1));
    const float ry = Div((float)(oh - 1), (float)(gh - 1));
    auto xrow = [&](int64_t r, int bx, int c) -> float {
        const int j = (int)std::max<int64_t>(std::min<int64_t>(r, gh - 1), 0);
        const bool tail = r >= 0 && r < gh && (ow & 3) != 0 && bx >= ow - 4;
        const Tap t = tap(bx, rx, gw, tail);
        const float g0 = Mul(inv_white, Mul(a.scale, gm[((size_t)j * gw + t.i0) * 4 + c]));
        const float g1 = Mul(inv_white, Mul(a.scale, gm[((size_t)j * gw + t.i1) * 4 + c]));
        return Fma(Fma(g0, g0, t.n), t.t, g1);
    };
    const float iry = Div(k.one, ry);

    // ---- per block normalised values v[k] (k = R, G1, G2, B); G1 + G2 summed
    std::vector<float> V(3 * nb);
    for (int by = 0; by < oh; ++by) {
        const float fy = Mul((float)by, iry);                   // final task 0xc7fe10: fy = y * (1 / ry)
        const float fl = Floor(fy);
        const int64_t r0i = FcvtmsW(fy);                         // FCVTMS: buffer row, not clamped
        const float ty = Sub(fy, fl), wy = Add(Sub(fl, fy), k.one);
        for (int bx = 0; bx < ow; ++bx) {
            const size_t b = (size_t)by * ow + bx;
            const uint16_t n = C[b];
            const float rn = Div(k.one, (float)(n ? n : 1));     // 7.1: mean = f(S) * (1 / f(max(n, 1)))
            float v[4];
            for (int c = 0; c < 4; ++c) {
                const float r0 = xrow(r0i, bx, c);
                const float r1 = xrow(r0i + 1, bx, c);
                const float g = Fma(Mul(ty, r1), wy, r0);
                const int p = pl[c];
                const float mean = Mul((float)S[p * nb + b], rn);
                const float x = Max(Sub(mean, black[p]), 0.f);
                v[c] = Min(Mul(g, x), k.clamp_hi);
            }
            V[b] = v[0];
            V[nb + b] = Add(v[1], v[2]);
            V[2 * nb + b] = v[3];
        }
    }

    // ---- 5-tap plus median, edge clamped
    for (int c = 0; c < 3; ++c) {
        const float* P = &V[c * nb];
        for (int by = 0; by < oh; ++by) {
            const int yu = by > 0 ? by - 1 : 0, yd = by + 1 < oh ? by + 1 : oh - 1;
            for (int bx = 0; bx < ow; ++bx) {
                const int xl = bx > 0 ? bx - 1 : 0, xr_ = bx + 1 < ow ? bx + 1 : ow - 1;
                float m = med5(P[(size_t)by * ow + bx], P[(size_t)by * ow + xl], P[(size_t)by * ow + xr_],
                               P[(size_t)yd * ow + bx], P[(size_t)yu * ow + bx]);
                if (c == 1) m = Mul(m, k.half);
                out[c * nb + (size_t)by * ow + bx] = m;
            }
        }
    }
    return true;
}

bool stats_caller_args(const StatsConfig& c, int raw_w, int raw_h, int frame_white, int bayer, const float black[4],
                       StatsArgs& a, std::string& err) {
    if (c.white_level == 255) {                 // config sentinel (AwbStats::Run 0xc61c90)
        err = "AwbStats is not configured to consume RAW sensor";
        return false;
    }
    if (c.white_level != frame_white) {
        err = "Input white level does not match with the configured sensor bit depth";
        return false;
    }
    // block size: min(floor(w/2 / grid_w), floor(h/2 / grid_h)) rounded down to even, at most 256 (C division)
    int bs = std::min((raw_w / 2) / c.grid_w, (raw_h / 2) / c.grid_h) & ~1;
    if (bs > 256) bs = 256;
    auto origin = [&](int n, int g) {           // centred origin in quads
        const int r = (n - 2 * bs * g) / 2;     // samples, truncating division
        int e = r & ~1;
        if (e < 0) e |= 1;
        return e >> 1;                          // arithmetic shift
    };
    a.white = c.white_level;
    a.bayer = bayer;
    a.bright = c.bright;
    a.dark = c.dark;
    a.block_w = a.block_h = bs;
    a.x0 = origin(raw_w, c.grid_w);
    a.y0 = origin(raw_h, c.grid_h);
    a.ow = c.grid_w;
    a.oh = c.grid_h;
    // s0 = white / (white - max(black[0..3])): FCMP + FCSEL mi chain (a NaN black[1..3] is never selected, a NaN
    // black[0] is kept)
    float mx = black[0];
    for (int i = 1; i < 4; ++i)
        if (mx < black[i]) mx = black[i];
    const float wf = (float)frame_white;
    a.scale = Div(wf, Sub(wf, mx));
    return true;
}

}  // namespace awb
}  // namespace f71
