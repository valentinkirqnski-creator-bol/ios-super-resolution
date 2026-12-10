// RCam 8.4 finishing reproduction (back half): constants, log-linear helpers, exposure fusion, dimming,
// RunLocalTonemapping driver, Dehaze, global tone curve, 3D LUT.  Our own re-implementation; see f84_back.h.
#include "f84_back.h"
#include "f84_lib.h"
#include "f84_par.h"

#include <algorithm>
#include <cmath>
#include <cstring>

namespace f84 {

namespace {

inline int16_t w16(int64_t v) { return (int16_t)(uint16_t)(v & 0xffff); }
inline int rh(int a, int b) { return (a + b + 1) >> 1; }   // srhadd / urhadd
inline int hh(int a, int b) { return (a + b) >> 1; }       // shadd / uhadd (floor)
inline int clampi(int v, int lo, int hi) { return v < lo ? lo : (v > hi ? hi : v); }
inline float bits_f(uint32_t u) { float f; std::memcpy(&f, &u, 4); return f; }
// float log2 as the emulated libm evaluates it: double log2 of the float argument, rounded to float
inline float flog2(float x) { return (float)std::log2((double)x); }

// AArch64 MOVI/MVNI (vector, 16-bit lanes, "imm8, lsl #0|8") decoder -> lane value
bool movi16(uint32_t w, int& v) {
    // MOVI/MVNI Vd.8H|4H, #imm8, LSL #amt : 0 Q op 0111100000 abc cmode 01 defgh Rd ; cmode = 10x0 (16-bit)
    if ((w & 0x9FF80400u) != 0x0F000400u) return false;
    const uint32_t cmode = (w >> 12) & 0xF;
    if ((cmode & 0xD) != 0x8) return false;
    const uint32_t imm8 = (((w >> 16) & 7) << 5) | ((w >> 5) & 0x1F);
    const int sh = (cmode & 2) ? 8 : 0;
    const bool inv = (w >> 29) & 1;
    uint32_t val = (imm8 << sh) & 0xFFFF;
    if (inv) val = (~val) & 0xFFFF;
    v = (int)(int16_t)(uint16_t)val;
    return true;
}

}  // namespace

// ============================================================== constants
bool back_load_consts(const Lib& L, BackConsts& k, std::string& err) {
    auto f = [&](uint64_t a, uint64_t b) { return bits_f((uint32_t)L.mov_seq({a, b})); };
    // RunLocalTonemapping level gating + hce slope (MOVZ/MOVK pairs in 0x20f03d4)
    k.lcf_lo = f(0x20f0740, 0x20f0748);
    k.lcf_hi = f(0x20f074c, 0x20f0754);
    k.dhs_lo = f(0x20f0794, 0x20f0798);
    k.dhs_hi = f(0x20f079c, 0x20f07a0);
    k.hce_k = f(0x20f07c8, 0x20f07d0);
    // lcf gain ends: MOVI v.4h #0xa6 (Begin lcf task) and MOVZ w13, #0x133
    int g0 = 0;
    if (!movi16(L.insn(0x20fa798), g0)) { err = "lcf gain lo decode"; return false; }
    k.lcf_gain_lo = g0;
    k.lcf_gain_hi = (int)L.mov_seq({0x20fa264});
    // Dimming
    if (!Lib::fmov_imm(L.insn(0x20efbc0), k.dim_strength)) { err = "dimming strength decode"; return false; }
    k.dim_k = f(0x210bbe0, 0x210bbe4);
    int t = 0, m = 0;
    if (!movi16(L.insn(0x210df58), t) || !movi16(L.insn(0x210de34), m)) { err = "dimming movi decode"; return false; }
    k.dim_thr = -t;          // mvni #0x16 -> -23 added before max(.,0)
    k.dim_max = m;           // 0x1000
    k.dim_ceil = (int)L.mov_seq({0x20f18f0});
    // Dehaze (0x1ff7420)
    k.dh_c[0] = f(0x1ff7758, 0x1ff775c);                 // 0.001 (histogram fraction)
    k.dh_c[1] = bits_f((uint32_t)L.mov_seq({0x1ff77a4}));  // 172 (dark clamp)
    k.dh_c[2] = f(0x1ff77e4, 0x1ff77e8);                 // 0.6
    k.dh_c[3] = f(0x1ff77f0, 0x1ff77fc);                 // 1.2
    k.dh_c[4] = f(0x1ff77f8, 0x1ff7800);                 // 4095
    k.dh_c[5] = f(0x1ff7828, 0x1ff7830);                 // -0.001
    k.dh_c[6] = f(0x1ff7810, 0x1ff7814);                 // 0.996
    k.dh_c[7] = f(0x1ff78ac, 0x1ff78b0);                 // 0.97
    k.dh_c[8] = L.at<float>(0x36f538);                   // 1.3 (gain clamp)
    k.dh_c[9] = f(0x1ff7934, 0x1ff7950);                 // 1/4095
    if (!Lib::fmov_imm(L.insn(0x1ff7954), k.dh_c[10])) { err = "dehaze 1.5 decode"; return false; }
    k.dh_c[11] = f(0x1ff7894, 0x1ff7898);                // 3137 (white fallback)
    k.dh_log_off = L.at<double>(0x363c58);
    k.dh_log_mul = L.at<double>(0x366038);
    k.dh_white_fallback = L.at<int32_t>(L.reloc_ptr(0x2e9e4e8));
    // GuidedUpsample ordered dither (16 x 128)
    k.dither = L.vec<uint8_t>(0x579dc0, 2048);
    // GuidedUpsample Q12 YUV->RGB coefficients (MOVZ w9 immediates broadcast as int16 lanes)
    const uint64_t cadr[4] = {0x2045e00, 0x2045e08, 0x2045e10, 0x2045e18};
    for (int i = 0; i < 4; ++i) k.yuv2rgb[i] = (int)(int16_t)(uint16_t)L.mov_seq({cadr[i]});
    if (!(k.lcf_lo > 0 && k.lcf_hi > k.lcf_lo && k.dhs_hi > k.dhs_lo && k.lcf_gain_hi > k.lcf_gain_lo &&
          k.dim_k > 1 && k.dim_max == 4096 && k.yuv2rgb[0] > 0 && k.yuv2rgb[3] > 0 && k.dh_c[4] == 4095.f && k.dh_white_fallback == 4095)) {
        err = "back constants sanity check failed (wrong library?)";
        return false;
    }
    return true;
}

// ============================================================== log-linear
int ll_decode(int v) {
    const int16_t s = (int16_t)v;
    const int a = std::abs((int)s) & 0xffff;
    const int e = ((a + 0x200) & 0xffff) >> 8;
    const int16_t p = (int16_t)(uint16_t)(e < 16 ? (1u << e) : 0u);       // ushl of u16 lane 1 by e
    const int m = a & 0xff;
    const int16_t t = (int16_t)(uint16_t)((((int32_t)p * m) + 128) >> 8);  // smull + rshrn #8 (low 16 bits)
    const int16_t r = (int16_t)(t + p);
    if (s > 256) return r;
    if (s < -256) return (int16_t)(-r);
    return (s + 16) >> 5;
}

int ll_encode(int L) {
    const int16_t l = (int16_t)L;
    const int a = std::abs((int)l) & 0xffff;
    int z = 16;
    for (int b = 15; b >= 0; b--)
        if ((a >> b) & 1) { z = 15 - b; break; }
    const int sh = z - 7;
    const int mant = (sh >= 0 ? ((a << sh) & 0xffff) : (a >> (-sh))) & 0xff;
    const int16_t v18 = (int16_t)(uint16_t)(((uint32_t)(-(z << 8)) & 0xffff) | (uint32_t)mant);
    const int16_t v20 = (int16_t)(v18 + 0xd00);
    const int16_t alt = (int16_t)(-3328 - v18);
    const int16_t sel = l > 0 ? v20 : alt;
    const int16_t small = (int16_t)(l << 5);
    return v18 > -3072 ? sel : small;
}

namespace {

// fused log-linear luma key of a pixel (Begin): rh(rh(max, min), max) on decoded values, re-encoded
inline int fusion_key(int r, int g, int b) {
    const int lr = ll_decode(r), lg = ll_decode(g), lb = ll_decode(b);
    const int mx = std::max(std::max(lr, lg), lb), mn = std::min(std::min(lr, lg), lb);
    const int key = (int16_t)rh((int16_t)rh(mx, mn), mx);
    return clampi(ll_encode(key), 0, 4095);
}

// 2x pyramid down, 1-D: [3 5 5 3]/16 by an averaging tree (srhadd / shadd), on taps x[2i-1 .. 2i+2]
inline int down4(int A, int B, int C, int D) {
    const int m = rh(B, C), o = hh(A, D);
    const int t = rh(o, m), t2 = rh(o, t);
    return hh(m, t2);
}

void pyr_down(const int16_t* in, int W, int H, int16_t* out, int GW, int GH) {
    std::vector<int16_t> rows((size_t)GH * W);
    for (int j = 0; j < GH; j++) {
        const int y0 = clampi(2 * j - 1, 0, H - 1), y1 = clampi(2 * j, 0, H - 1), y2 = clampi(2 * j + 1, 0, H - 1),
                  y3 = clampi(2 * j + 2, 0, H - 1);
        for (int x = 0; x < W; x++)
            rows[(size_t)j * W + x] = (int16_t)down4(in[(size_t)y0 * W + x], in[(size_t)y1 * W + x],
                                                     in[(size_t)y2 * W + x], in[(size_t)y3 * W + x]);
    }
    for (int j = 0; j < GH; j++) {
        const int16_t* r = &rows[(size_t)j * W];
        for (int i = 0; i < GW; i++) {
            const int x0 = clampi(2 * i - 1, 0, W - 1), x1 = clampi(2 * i, 0, W - 1), x2 = clampi(2 * i + 1, 0, W - 1),
                      x3 = clampi(2 * i + 2, 0, W - 1);
            out[(size_t)j * GW + i] = (int16_t)down4(r[x0], r[x1], r[x2], r[x3]);
        }
    }
}

// bilinear 2x up of the coarse level at fine pixel (x, y), averaging tree (9/3/3/1 weights)
inline int pyr_up_at(const int16_t* g, int GW, int GH, int x, int y) {
    const int j = y >> 1, i = x >> 1;
    const int jn = clampi((y & 1) ? j + 1 : j - 1, 0, GH - 1), in_ = clampi((x & 1) ? i + 1 : i - 1, 0, GW - 1);
    const int jc = clampi(j, 0, GH - 1), ic = clampi(i, 0, GW - 1);
    const int a = g[(size_t)jc * GW + ic], b = g[(size_t)jc * GW + in_], c = g[(size_t)jn * GW + ic],
              d = g[(size_t)jn * GW + in_];
    return hh(a, rh(rh(b, c), rh(hh(b, c), rh(a, d))));
}

// negative-detail gain of exposure k: 1 + hce * ((n - k) * (1/n)), fused multiply-add as RCam computes it
inline float hce_factor(float hce, int k, int n) {
    const float inv = 1.0f / (float)n;
    const float t = (float)(n - k) * inv;
    return std::fmaf(hce, t, 1.0f);
}

inline int lcf_post(const BackConsts& K, int f, int m) {
    const int F = (256 - m) * K.lcf_gain_lo + m * K.lcf_gain_hi;
    const int G = (F + 8) >> 4;
    int a = std::min(std::abs(f), 65535);
    a = std::min(std::max(a, 16), 290);
    int t;
    if (a < 32) t = (int16_t)((a << 4) - 256);
    else if (a < 160) t = 256;
    else t = (int)((uint32_t)(146324 - 504 * a) >> 8);
    const int32_t factor = (int32_t)((int16_t)(256 - t)) * 16 + (int32_t)((uint32_t)(128 + G * t) >> 8);
    const int16_t fac16 = (int16_t)factor;
    return (int16_t)((2048 + (int32_t)f * fac16) >> 12);
}

inline int dhs_post(int f) {
    const uint32_t b = (uint16_t)std::abs(f);
    uint32_t bb;
    if (b < 400) bb = b;
    else if (b < 550) bb = (60203u + 106u * b) >> 8;
    else bb = (128u + 215u * b) >> 8;
    return (int16_t)((int16_t)bb * (f < 0 ? -1 : 1));
}

// fused Laplacian detail of level g (2n channels: n exposures then n weights) against coarse g1
void fuse_level(const BackConsts& K, const int16_t* g, int W, int H, const int16_t* g1, int GW, int GH, int n,
                int lcf, const uint8_t* lmap, int dhs, float hce, int16_t* lp) {
    const size_t N = (size_t)W * H, GN = (size_t)GW * GH;
    std::vector<float> fac(n);
    for (int k = 0; k < n; k++) fac[k] = hce_factor(hce, k, n);
    parallel_rows(H, [&](int y) {
        for (int x = 0; x < W; x++) {
            const size_t p = (size_t)y * W + x;
            int64_t acc = 0;
            for (int k = 0; k < n; k++) {
                const int l = w16((int)g[k * N + p] - pyr_up_at(g1 + k * GN, GW, GH, x, y));
                int lk = l;
                if (l < 0) lk = (int)std::trunc((float)l * fac[k]);
                acc += (int64_t)g[(n + k) * N + p] * lk;
            }
            int f = w16((acc + 2048) >> 12);
            if (lcf) f = lcf_post(K, f, lmap[p]);
            if (dhs) f = dhs_post(f);
            lp[p] = (int16_t)f;
        }
    });
}

}  // namespace

void fusion_begin(const BackConsts& K, const int16_t* rgb, int W, int H, const int16_t* tc, const int16_t* wc, int n,
                  int apply_lcf, const uint8_t* lcf_map, int apply_dhs, int16_t* lp_out, int16_t* g1_out,
                  float hce_str) {
    const size_t N = (size_t)W * H;
    std::vector<int16_t> g0((size_t)2 * n * N);
    for (size_t p = 0; p < N; p++) {
        const int key = fusion_key(rgb[p], rgb[N + p], rgb[2 * N + p]);
        for (int k = 0; k < n; k++) {
            g0[k * N + p] = tc[(size_t)k * 4096 + key];
            g0[(n + k) * N + p] = wc[(size_t)k * 4096 + key];
        }
    }
    const int GW = (W + 1) / 2, GH = (H + 1) / 2;
    for (int c = 0; c < 2 * n; c++) pyr_down(&g0[c * N], W, H, g1_out + (size_t)c * GW * GH, GW, GH);
    fuse_level(K, g0.data(), W, H, g1_out, GW, GH, n, apply_lcf, lcf_map, apply_dhs, hce_str, lp_out);
}

void fusion_continue(const BackConsts& K, const int16_t* g, int W, int H, int n, int apply_lcf, const uint8_t* lcf_map,
                     int apply_dhs, int16_t* lp_out, int16_t* g1_out, float hce_str) {
    const size_t N = (size_t)W * H;
    const int GW = (W + 1) / 2, GH = (H + 1) / 2;
    for (int c = 0; c < 2 * n; c++) pyr_down(g + c * N, W, H, g1_out + (size_t)c * GW * GH, GW, GH);
    fuse_level(K, g, W, H, g1_out, GW, GH, n, apply_lcf, lcf_map, apply_dhs, hce_str, lp_out);
}

namespace {
inline int fused_value(const int16_t* g, size_t N, size_t p, int n) {
    int64_t s = 0;
    for (int k = 0; k < n; k++) s += (int64_t)g[(n + k) * N + p] * g[k * N + p];
    return w16((s + 2048) >> 12);
}
}  // namespace

void fusion_fuse(const int16_t* g, int W, int H, int n, int16_t* out) {
    const size_t N = (size_t)W * H;
    for (size_t p = 0; p < N; p++) out[p] = (int16_t)fused_value(g, N, p, n);
}

void fusion_partial_fuse(const int16_t* g, int W, int H, int n, float amount, int16_t* out) {
    const size_t N = (size_t)W * H;
    const float qf = amount * 65535.0f;
    const uint32_t q = (uint32_t)(qf >= 2147483648.0f ? 0x7fffffff : (qf <= -2147483648.0f ? 0 : (int32_t)qf)) & 0xffff;
    const uint32_t qi = q ^ 0xffff;
    for (size_t p = 0; p < N; p++) {
        const uint32_t fz = ((uint16_t)fused_value(g, N, p, n)) ^ 0x8000u;
        for (int k = 0; k < 2 * n; k++) {
            const uint16_t e = (uint16_t)g[k * N + p];
            if (k < n) {
                uint32_t t = (uint32_t)(e ^ 0x8000u) * qi + fz * q + 0x8000u;
                t = (t + (t >> 16)) >> 16;
                out[k * N + p] = (int16_t)(uint16_t)(t ^ 0x8000u);
            } else {
                out[k * N + p] = (int16_t)e;
            }
        }
    }
}

void fusion_collapse(const int16_t* coarse, int GW, int GH, const int16_t* l, int W, int H, int16_t* out) {
    for (int y = 0; y < H; y++)
        for (int x = 0; x < W; x++) {
            const size_t p = (size_t)y * W + x;
            out[p] = w16((int)l[p] + pyr_up_at(coarse, GW, GH, x, y));
        }
}

// ============================================================== dimming
namespace {
// 5-tap [1 2 2 2 1]/8 by an unsigned averaging tree on taps c-2 .. c+2
inline int blur5(int m2, int m1, int c0, int p1, int p2) {
    return hh(rh(c0, p1), rh(rh(m1, m2), hh(m1, p2)));
}
}  // namespace

void dimming_halide(const BackConsts& K, const int16_t* rgb, int W, int H, const uint16_t* se_q8, float strength,
                    int16_t* out) {
    const size_t N = (size_t)W * H;
    std::vector<int> se(N), bv(N);
    for (size_t p = 0; p < N; p++) {
        const int r = rgb[p], g = rgb[N + p], b = rgb[2 * N + p];
        const int mx = std::max(std::max(r, g), b), mn = std::min(std::min(r, g), b);
        const int key = clampi((int16_t)rh((int16_t)rh(mx, mn), mx), 0, 4095);
        se[p] = se_q8[key];
    }
    for (int y = 0; y < H; y++)
        for (int x = 0; x < W; x++) {
            auto S = [&](int yy) { return se[(size_t)clampi(yy, 0, H - 1) * W + x]; };
            bv[(size_t)y * W + x] = blur5(S(y - 2), S(y - 1), S(y), S(y + 1), S(y + 2));
        }
    const int mult = (int)std::nearbyint(strength * K.dim_k);
    for (int y = 0; y < H; y++)
        for (int x = 0; x < W; x++) {
            auto B = [&](int xx) { return bv[(size_t)y * W + clampi(xx, 0, W - 1)]; };
            const int b = blur5(B(x - 2), B(x - 1), B(x), B(x + 1), B(x + 2));
            int d = std::abs(se[(size_t)y * W + x] - b) - K.dim_thr;
            d = (int16_t)(uint16_t)d;
            if (d < 0) d = 0;
            int v = (int)((uint32_t)(d * (mult & 0xffff)) & 0xffff);
            v = (v + 2) >> 2;
            out[(size_t)y * W + x] = (int16_t)std::min(v, K.dim_max);
        }
}

namespace {
struct Tap { int start; std::vector<int> q; };
float tent(float x) { const float v = 1.0f - std::fabs(x); return v > 0.f ? v : 0.f; }
std::vector<Tap> build_taps(int n_in, int n_out) {
    const float scale = (float)n_out / (float)n_in;
    const float sm = std::min(scale, 1.0f);
    const int R = (int)(4.0 / (double)sm);
    std::vector<Tap> taps(n_out);
    std::vector<float> wv;
    std::vector<int> q;
    for (int o = 0; o < n_out; o++) {
        const float c = ((float)o + 0.5f) / scale + -0.5f;
        const long ci = (long)c;
        const long lo = std::max<long>(ci - R, 0), hi = std::min<long>(ci + R, (long)n_in - 1);
        wv.clear();
        float sum = 0.f;
        for (long j = lo; j <= hi; j++) {
            const float v = tent(((float)j - c) * sm);
            wv.push_back(v);
            sum = sum + v;
        }
        const float kq = 64.0f / sum;
        q.assign(wv.size(), 0);
        long first = hi, last = lo;
        for (size_t i = 0; i < wv.size(); i++) {
            const long r = std::lround(kq * wv[i]);
            q[i] = (int)std::max<long>(-128, std::min<long>(127, r));
            const long j = lo + (long)i;
            if (q[i] != 0) { first = std::min(first, j); last = std::max(last, j); }
        }
        Tap& t = taps[o];
        if (last < first) { t.start = (int)ci; t.q = {64}; continue; }
        t.start = (int)first;
        t.q.assign(q.begin() + (first - lo), q.begin() + (last - lo) + 1);
        size_t best = 0;
        int s = 0;
        for (size_t i = 0; i < t.q.size(); i++) {
            if (std::abs(t.q[i]) > std::abs(t.q[best])) best = i;
            s += t.q[i];
        }
        t.q[best] += 64 - s;
    }
    return taps;
}
}  // namespace

void resample_tent_i16(const int16_t* src, int w, int h, int16_t* dst, int ow, int oh) {
    const std::vector<Tap> tx = build_taps(w, ow), ty = build_taps(h, oh);
    std::vector<int16_t> mid((size_t)oh * w);
    std::vector<int> acc(w);
    for (int o = 0; o < oh; o++) {
        const Tap& t = ty[o];
        std::fill(acc.begin(), acc.end(), 0);
        for (size_t i = 0; i < t.q.size(); i++) {
            const int16_t* r = src + (size_t)(t.start + (int)i) * w;
            for (int x = 0; x < w; x++) acc[x] += t.q[i] * r[x];
        }
        for (int x = 0; x < w; x++) mid[(size_t)o * w + x] = (int16_t)clampi((acc[x] + 32) >> 6, -32768, 32767);
    }
    for (int y = 0; y < oh; y++)
        for (int o = 0; o < ow; o++) {
            const Tap& t = tx[o];
            int a = 0;
            for (size_t i = 0; i < t.q.size(); i++) a += t.q[i] * mid[(size_t)y * w + t.start + (int)i];
            dst[(size_t)y * ow + o] = (int16_t)clampi((a + 32) >> 6, -32768, 32767);
        }
}

// ============================================================== EndExposureFusion
void fusion_end(const int16_t* rgb, int W, int H, const int16_t* dmap, int ceil, const int16_t* coarse, int GW, int GH,
                const int16_t* l0, const int16_t* g2l, int16_t* out) {
    // gamma_to_linear extended to 4501 entries with the slope of its last 31 entries
    std::vector<int> ext(4501);
    const int16_t slope = (int16_t)(g2l[4095] - g2l[4064]);
    const float inv31 = bits_f(0x3d042108);
    for (int i = 0; i < 4501; i++) {
        const int ii = i > 4095 ? i : 4095;
        float v = (float)(ii - 4095) * (float)slope;
        v = v * inv31;
        v = std::nearbyint(v);
        v = std::min(v, 65535.0f);
        v = std::max(v, 0.0f);
        ext[i] = (uint16_t)(g2l[std::min(i, 4095)] + (int)v);
    }
    const size_t N = (size_t)W * H;
    parallel_rows(H, [&](int y) {
        for (int x = 0; x < W; x++) {
            const size_t p = (size_t)y * W + x;
            int T = w16((int)l0[p] + pyr_up_at(coarse, GW, GH, x, y));
            T = w16(T - std::min((int)dmap[p], ceil));
            T = clampi(T, 0, 4500);
            const int G = w16(ext[T] << 2);
            const int lr = ll_decode(rgb[p]), lg = ll_decode(rgb[N + p]), lb = ll_decode(rgb[2 * N + p]);
            const int mx = std::max(std::max(lr, lg), lb), mn = std::min(std::min(lr, lg), lb);
            const int K = (int16_t)rh((int16_t)rh(mx, mn), mx);
            const int Kp = std::max(K, 1);
            const int Gm = std::max(std::max(G, K), 1);
            const int lin[3] = {lr, lg, lb};
            for (int c = 0; c < 3; c++) {
                const int64_t acc = (Kp >> 1) + (int64_t)lin[c] * Gm;
                int64_t q = acc / Kp;
                if ((acc % Kp) != 0 && acc < 0) q -= 1;    // floor division
                q = (q + 2) >> 2;
                out[c * N + p] = (int16_t)std::min<int64_t>(std::max<int64_t>(q, 0), 4095);
            }
        }
    });
}

void resize_lcf_map(const uint8_t* src, int sw, int sh, int W, int H, uint8_t* out) {
    for (int y = 0; y < H; y++) {
        const int sy = clampi(H ? (H / 2 + y * sh) / H : 0, 0, sh - 1);
        for (int x = 0; x < W; x++) {
            const int sx = clampi(W ? (W / 2 + x * sw) / W : 0, 0, sw - 1);
            out[(size_t)y * W + x] = src[(size_t)sy * sw + sx];
        }
    }
}

// ============================================================== RunLocalTonemapping driver
void run_local_tonemapping(const BackConsts& K, const int16_t* rgb, int W, int H, const LtmParams& P, int16_t* out) {
    const int n = P.n;
    float f = flog2((float)std::min(W, H) + (float)std::min(W, H));
    if (!(f > 1.0f)) f = std::max(f, 1.0f);
    float ip;
    const float frac = std::modf(f, &ip);
    const int nlev = (int)ip + (frac > 0.0f ? 1 : 0);
    auto clamp01 = [](float v) { return v > 1.0f ? 1.0f : (v < 0.0f ? 0.0f : v); };
    float b = clamp01(flog2(P.hce_param) + -1.0f);
    auto level_a = [&](float s) { return clamp01((flog2(s) + 3.0f) * K.hce_k); };
    auto in_r = [](float s, float lo, float hi) { return lo <= s && s <= hi; };

    std::vector<std::vector<int16_t>> lap(nlev);
    std::vector<int> lw(nlev + 2), lh(nlev + 2);
    lw[0] = W; lh[0] = H;
    std::vector<uint8_t> map;
    // level 0 (Begin)
    float s = 1.0f / (float)std::max(W, H);
    int lcf = in_r(s, K.lcf_lo, K.lcf_hi), dhs = in_r(s, K.dhs_lo, K.dhs_hi);
    map.assign((size_t)W * H, 0);
    if (lcf) resize_lcf_map(P.lcf_map, P.lcf_w, P.lcf_h, W, H, map.data());
    float a = level_a(s);
    lw[1] = (W + 1) / 2; lh[1] = (H + 1) / 2;
    lap[0].resize((size_t)W * H);
    std::vector<int16_t> g((size_t)2 * n * lw[1] * lh[1]);
    fusion_begin(K, rgb, W, H, P.tonemap, P.weight, n, lcf, map.data(), dhs, lap[0].data(), g.data(), a * 0.5f * b);
    for (int i = 1; i < nlev; i++) {
        const int w = lw[i], h = lh[i];
        if (i == nlev - 1 && frac > 0.0f) {
            std::vector<int16_t> pf(g.size());
            fusion_partial_fuse(g.data(), w, h, n, 1.0f - frac, pf.data());
            g.swap(pf);
        }
        s = 1.0f / (float)std::max(w, h);
        lcf = in_r(s, K.lcf_lo, K.lcf_hi);
        dhs = in_r(s, K.dhs_lo, K.dhs_hi);
        map.assign((size_t)w * h, 0);
        if (lcf) resize_lcf_map(P.lcf_map, P.lcf_w, P.lcf_h, w, h, map.data());
        a = level_a(s);
        lw[i + 1] = (w + 1) / 2; lh[i + 1] = (h + 1) / 2;
        lap[i].resize((size_t)w * h);
        std::vector<int16_t> gn((size_t)2 * n * lw[i + 1] * lh[i + 1]);
        fusion_continue(K, g.data(), w, h, n, lcf, map.data(), dhs, lap[i].data(), gn.data(), (a * 0.5f) * b);
        g.swap(gn);
    }
    // coarsest: fuse (n >= 2) or take the single exposure
    std::vector<int16_t> coarse((size_t)lw[nlev] * lh[nlev]);
    if (n >= 2) fusion_fuse(g.data(), lw[nlev], lh[nlev], n, coarse.data());
    else std::copy(g.begin(), g.begin() + coarse.size(), coarse.begin());
    for (int i = nlev - 1; i >= 1; i--) {
        std::vector<int16_t> c2((size_t)lw[i] * lh[i]);
        fusion_collapse(coarse.data(), lw[i + 1], lh[i + 1], lap[i].data(), lw[i], lh[i], c2.data());
        coarse.swap(c2);
    }
    // dimming map: DimmingHalide, box-tent down by max(max(W,H)/64, 2), up again
    std::vector<uint16_t> q8(4096);
    for (int i = 0; i < 4096; i++) {
        const int v = (int)(int64_t)std::round(P.se_index[i] * 256.0f);   // fcvtas
        q8[i] = (uint16_t)(v >= 0x10000 ? 0xffff : (v < 0 ? 0 : v));
    }
    std::vector<int16_t> dm((size_t)W * H), dmr((size_t)W * H);
    dimming_halide(K, rgb, W, H, q8.data(), K.dim_strength, dm.data());
    int fct = std::max(W, H) / 64;
    if (fct < 3) fct = 2;
    const int dw = W / fct, dh = H / fct;
    std::vector<int16_t> small((size_t)dw * dh);
    resample_tent_i16(dm.data(), W, H, small.data(), dw, dh);
    resample_tent_i16(small.data(), dw, dh, dmr.data(), W, H);
    fusion_end(rgb, W, H, dmr.data(), K.dim_ceil, coarse.data(), lw[1], lh[1], lap[0].data(), P.gamma_to_linear, out);
}

// ============================================================== Dehaze, global curve, 3D LUT
void dehaze(const BackConsts& K, int16_t* img, int W, int H, float haze, float strength) {
    const size_t N = (size_t)W * H;
    const float* c = K.dh_c;
    std::vector<int64_t> h1(0x204, 0), h2(0x3bf, 0);
    for (size_t p = 0; p < N; p++) {
        const int r = img[p], g = img[N + p], b = img[2 * N + p];
        int s = r + g + b;
        s = s < 0x204 ? s : 0x203;
        if (s < 0) s = 0;
        h1[s]++;
        const int mx = std::max(std::max(r, g), b);
        int bin = mx < 0x1000 ? mx - 0xc41 : 0x3be;
        if (mx <= 0xc40) bin = 0;
        h2[bin]++;
    }
    for (size_t i = 1; i < h1.size(); i++) h1[i] += h1[i - 1];
    for (size_t i = 1; i < h2.size(); i++) h2[i] += h2[i - 1];
    // dark level: first bin whose cumulative count exceeds the fraction of all pixels
    const int thr1 = (int)((float)h1[0x203] * c[0]);
    float dark = 0.0f;
    for (int i = 0; i < 0x204; i++)
        if (thr1 < h1[i]) {
            const float v = (float)i / 3.0f;
            dark = v > c[1] ? c[1] : (v < 0.0f ? 0.0f : v);
            break;
        }
    const float a = (dark * c[2]) * strength;
    const float pk = ((dark * c[3]) + haze * c[4]) * strength;
    const float pm = pk + c[5];
    const float x0 = pm < a ? pm : a;
    // white level: highest bin whose cumulative count is below the fraction of the max-channel histogram
    const int thr2 = (int)((float)h2[0x3be] * c[6]);
    float white = c[4];
    if (thr2 <= h2[0x3be]) {
        long kk = 0x3bd;
        for (;;) {
            if (kk + 1 < 2) { white = c[11]; break; }
            const int64_t v = h2[kk];
            kk--;
            if (!(v >= thr2)) { white = (float)((int)kk + 0xc42); break; }
        }
    }
    float gain = ((1.0f / white) * c[4]) * c[7];
    {
        const float g0 = gain;
        gain = g0 > c[8] ? c[8] : g0;
        if (g0 < 1.0f) gain = 1.0f;
    }
    const float d = pk - x0;
    const float k60 = c[4] / ((d * d) + ((c[4] - pk) * (d + d)));
    const float y59 = d * (d * k60);
    const float slope = (c[4] - y59) / (c[4] - pk);
    std::vector<float> tab(4096);
    for (int i = 0; i < 4096; i++) {
        const float x = (float)i;
        float y = 0.0f;
        if (!(x0 > x)) {
            if (pk <= x) y = y59 + slope * (x - pk);
            else { const float t1 = x - x0; y = t1 * (k60 * t1); }
        }
        float q = y * c[9];
        q = (q + q) + -1.0f;
        const float t = 1.0f - std::fabs(q);
        const float sm = ((x0 * ((t * t) * (3.0f - (t + t)))) * c[10]);
        const float xx = x > 1.0f ? x : 1.0f;
        const float s12 = (1.0f / xx) * (y + sm);
        float w = 0.0f;
        if (i > 0) {
            w = (float)((std::log2((double)i) + K.dh_log_off) * K.dh_log_mul);
            w = w > 1.0f ? 1.0f : (w < 0.0f ? 0.0f : w);
        }
        tab[i] = ((gain * w) + (1.0f - w)) * s12;
    }
    for (size_t p = 0; p < N; p++) {
        const int s = (int)img[p] + img[N + p] + img[2 * N + p];
        int idx;
        if (s <= -4) idx = 0;
        else if (s < 0x2fff) idx = (s + 1) / 3;
        else idx = K.dh_white_fallback;
        idx = std::min(std::max(idx, 0), 4095);
        const float fct = tab[idx];
        for (int ch = 0; ch < 3; ch++) {
            // table entry 0 is NaN in the emulated run (libm log2(0) -> NaN there): fcvtas(NaN) = 0
            const float v = idx == 0 ? 0.0f : fct * (float)img[ch * N + p];
            img[ch * N + p] = (int16_t)(uint16_t)(int64_t)std::round(v);   // fcvtas
        }
    }
}

void global_tonemap(int16_t* v, size_t n, const int16_t* lut) {
    for (size_t i = 0; i < n; i++) {
        int x = v[i];
        x = x < 0x1000 ? x : 4095;
        if (x < 0) x = 0;
        v[i] = lut[x];
    }
}

void apply_lut3d(const int16_t* in, int W, int H, const int16_t* lut, int16_t* out) {
    const size_t N = (size_t)W * H;
    auto lerp = [](int lo, int hi, int t) { return (int)w16(lo + ((int)w16(hi - lo) * t + 64 >> 7)); };
    for (size_t p = 0; p < N; p++) {
        int q[3];
        for (int c = 0; c < 3; c++) q[c] = std::min((3 * (int)in[c * N + p] + 2) >> 2, 3072);
        const int i0q = clampi(q[0], 0, 3072);
        const int idx[3] = {i0q >> 7, clampi(q[1] >> 7, 0, 24), clampi(q[2] >> 7, 0, 24)};
        const int fr[3] = {i0q & 127, q[1] & 127, q[2] & 127};
        const int nx[3] = {std::min(idx[0] + 1, 24), std::min(idx[1] + 1, 24), std::min(idx[2] + 1, 24)};
        for (int oc = 0; oc < 3; oc++) {
            const int16_t* L = lut + (size_t)oc * 25 * 25 * 25;
            auto G = [&](int a, int b, int c) { return (int)L[((size_t)c * 25 + b) * 25 + a]; };
            const int c00 = lerp(G(idx[0], idx[1], idx[2]), G(nx[0], idx[1], idx[2]), fr[0]);
            const int c10 = lerp(G(idx[0], nx[1], idx[2]), G(nx[0], nx[1], idx[2]), fr[0]);
            const int c01 = lerp(G(idx[0], idx[1], nx[2]), G(nx[0], idx[1], nx[2]), fr[0]);
            const int c11 = lerp(G(idx[0], nx[1], nx[2]), G(nx[0], nx[1], nx[2]), fr[0]);
            const int c0 = lerp(c00, c10, fr[1]), c1 = lerp(c01, c11, fr[1]);
            out[oc * N + p] = (int16_t)lerp(c0, c1, fr[2]);
        }
    }
}

}  // namespace f84
