// gpu71.h (app copy of the 7.1 reference's gpu.h) - small emulation layer for the fixed-function parts of a GLES 3.1 GPU that the MFM 6.3
// passes depend on: fp16 / unorm conversions, texture addressing (nearest, bilinear, gather) with
// clamp-to-edge, fragment texture coordinates and blending.  All numeric conventions are switchable
// so they can be calibrated against the reference dumps (see README.md).
#pragma once
#include <cmath>
#include <cstdint>
#include <cstring>
#include <functional>
#include <thread>
#include <vector>
#include <algorithm>

#include "../../../rcam84/mfm/gpu/sb84_gpu_model.h"

namespace rcam71m {  // app: the 7.1 merge internals (global names of the reference clash with rcam63 / rcam84)

namespace gpu {

// ------------------------------------------------------------------ settings
struct Settings {
    int sub_bits = 8;          // fixed-point fraction bits of filtered texture coordinates
    int sub_round = 2;         // 0: truncate to the fixed-point grid, 1: round to nearest
    int lerp_mode = 5;         // fp32 textures: 5 = measured AMD rule (see sample_linear_), 4 = exact then RNE, 0..3 older guesses
    int coord_mode = 6;        // fragment tex_coord: 0 (x+0.5)/W, 1 (x+0.5)*(1/W), 2 barycentric (2*(x+.5)*(1/2W))
    int f16_rtz = 1;           // colour export to fp16 targets: 0 round-to-nearest-even, 1 toward zero
    int blend_f16_src = 1;     // fp16 blending: 1 = source is converted to fp16 before the add
    int use_fma = 0;           // shader a*b+c fused
    int unorm_mode = 0;        // float -> unorm8: 0 round(x*255), 1 trunc(x*255+0.5) (same except ties)
    int coord_dbl = 1;
    int filt_q16 = 3;
    int ulp_off = 0;           // coord_mode 5: tex_coord offset in ulps          // filtered fp16-texture results rounded to fp16: 1 RNE, 2 RTZ         // texture unit forms u*size exactly (double) instead of in fp32
};
extern Settings S;

// ------------------------------------------------------------------ measured ALU (the reference PC's GPU)
// App: the measured tables are NOT loaded from the reference's gpu_tables/*.npy (160 MB of float tables). They are the
// same tables the app's RCam 8.4 MFM uses (the 7.1 and 8.4 references share this gpu.h and its gpu_tables), read from
// Resources/rcam84/mfm84_alu.bin through core/rcam84/mfm/gpu/sb84_gpu_model.h, whose sb84_g_sqrt / g_rsq / g_rcp /
// g_exp2 and unorm filter tables return the reference's gpu::g_* bits for every float input (proven exhaustively by
// tools/rcam84_mfm make_alu_blob84 against these tables). The blob is inflated once per shot (lib71_alu_load) and freed
// with the library (lib71_release).
struct AluTables {
    std::vector<uint8_t> blob;            // inflated mfm84_alu.bin
    const uint8_t *alu = nullptr;         // = blob.data()
    const float *unorm8_filt = nullptr;   // float[65281]  filtered unorm8 q -> float
    const float *unorm10_filt = nullptr;  // float[130945] filtered unorm10 q -> float
    bool ok = false, exp_ok = false;
};
extern AluTables ALU;
inline float g_sqrt(float x) {
    if (!ALU.ok) return std::sqrt(x);
    return sb84_g_sqrt(ALU.alu, x);
}
inline float g_rsq(float x) {
    if (!ALU.ok) return 1.0f / std::sqrt(x);
    return sb84_g_rsq(ALU.alu, x);
}
inline float g_rcp(float x) {
    if (!ALU.ok) return 1.0f / x;
    return sb84_g_rcp(ALU.alu, x);
}
// exp2: correctly rounded value corrected by the measured +-1 ulp deviations of the GPU (x in -[2^-40, 64));
// sb84_g_exp2's correctly rounded part is exact integer arithmetic (no libm), the reference's (float)exp2((double)x)
inline float g_exp2(float x) {
    if (!ALU.exp_ok) return (float)std::exp2((double)x);
    return sb84_g_exp2(ALU.alu, x);
}
inline float g_div(float a, float b) { return ALU.ok ? a * g_rcp(b) : a / b; }

// ------------------------------------------------------------------ helpers
inline float MAD(float a, float b, float c) { return S.use_fma ? std::fmaf(a, b, c) : a * b + c; }
inline uint32_t fbits(float f) { uint32_t u; std::memcpy(&u, &f, 4); return u; }
inline float bitsf(uint32_t u) { float f; std::memcpy(&f, &u, 4); return f; }

inline float h2f(uint16_t h) {
    const uint32_t s = (uint32_t)(h & 0x8000) << 16;
    uint32_t e = (h >> 10) & 0x1f, m = h & 0x3ff;
    if (e == 0) {
        if (m == 0) return bitsf(s);
        float v = std::ldexp((float)m, -24);
        return s ? -v : v;
    }
    if (e == 31) return bitsf(s | 0x7f800000u | (m << 13));
    return bitsf(s | ((e + 112) << 23) | (m << 13));
}

// float -> half; rtz = round toward zero, otherwise round to nearest even.
inline uint16_t f2h(float f, bool rtz) {
    const uint32_t u = fbits(f);
    const uint16_t s = (uint16_t)((u >> 16) & 0x8000);
    const uint32_t a = u & 0x7fffffffu;
    if (a >= 0x7f800000u) return (uint16_t)(s | 0x7c00 | (a > 0x7f800000u ? 0x200 : 0));
    if (a >= 0x477ff000u) {   // >= 65520 rounds to inf (RNE); rtz saturates to max
        if (rtz) return (uint16_t)(s | 0x7bff);
        return (uint16_t)(s | 0x7c00);
    }
    const int e = (int)(a >> 23) - 127;
    if (e < -25) return s;
    uint32_t mant = (a & 0x7fffff) | 0x800000;   // 24 bits
    int shift;
    uint16_t he;
    if (e < -14) { shift = 13 + (-14 - e); he = 0; }
    else { shift = 13; he = (uint16_t)(e + 15); }
    uint32_t q = mant >> shift, rem = mant & ((1u << shift) - 1), half = 1u << (shift - 1);
    if (!rtz && (rem > half || (rem == half && (q & 1)))) q++;
    uint32_t r;
    if (he == 0) r = q;                                   // subnormal (q may carry into normal)
    else r = ((uint32_t)he << 10) + (q - 0x400);           // carry propagates into exponent
    if (!rtz && he != 0 && r >= 0x7c00) r = 0x7c00;
    return (uint16_t)(s | r);
}
inline float q16(float f) { return h2f(f2h(f, S.f16_rtz != 0)); }
inline float q16n(float f) { return h2f(f2h(f, false)); }

inline float clamp01(float x) { return x < 0.f ? 0.f : (x > 1.f ? 1.f : x); }
// unorm render targets (measured on this GPU): the shader output is exported as fp16 (round toward
// zero) and then converted to unorm with round-to-nearest-even
inline uint8_t to_unorm8(float x) {
    x = h2f(f2h(clamp01(x), true));
    return (uint8_t)std::nearbyint((double)x * 255.0);
}
inline uint16_t to_unorm10(float x) { x = h2f(f2h(clamp01(x), true)); return (uint16_t)std::nearbyint((double)x * 1023.0); }

// round-toward-zero of a double to float
inline float rtz_f(double v) {
    float r = (float)v;
    if (std::fabs((double)r) > std::fabs(v)) r = std::nextafter(r, 0.0f);
    return r;
}
// fragment texture coordinate of pixel centre x on an axis of size n
inline float frag_tc(int x, int n) {
    switch (S.coord_mode) {
    case 6: {   // AMD (this PC) attribute interpolation, measured: per 2x2 quad, truncating fp32
        const double a = (double)rtz_f(1.0 / (2.0 * (double)n));
        float i = rtz_f(((double)(x & ~1) + 0.5) * a);
        if (x & 1) i = rtz_f((double)i + a);
        return i * 2.0f;
    }
    case 1: return ((float)x + 0.5f) * (1.0f / (float)n);
    case 2: { float i = ((float)x + 0.5f) * (1.0f / (2.0f * (float)n)); return i * 2.0f; }
    case 3: return std::nextafter(((float)x + 0.5f) / (float)n, 0.0f);
    case 5: { float t = ((float)x + 0.5f) / (float)n; int k = S.ulp_off; while (k < 0) { t = std::nextafter(t, 0.0f); ++k; } while (k > 0) { t = std::nextafter(t, 2.0f); --k; } return t; }
    case 4: return std::nextafter(std::nextafter(((float)x + 0.5f) / (float)n, 0.0f), 0.0f);
    default: return ((float)x + 0.5f) / (float)n;
    }
}

// ------------------------------------------------------------------ textures
// Values are stored as the shader would read them (fp16 decoded, unorm / 255 ...), c channels.
struct Tex {
    int w = 0, h = 0, c = 4;
    int f16 = 0;               // stored format is fp16
    int unorm = 0;             // stored format is unorm with this max (255, 1023); 0 = float
    std::vector<float> v;
    void init(int W, int H, int C, float val = 0.f) { w = W; h = H; c = C; v.assign((size_t)W * H * C, val); }
    const float *px(int x, int y) const {
        x = x < 0 ? 0 : (x >= w ? w - 1 : x);
        y = y < 0 ? 0 : (y >= h ? h - 1 : y);
        return &v[((size_t)y * w + x) * c];
    }
    float *pxw(int x, int y) { return &v[((size_t)y * w + x) * c]; }
};

// coordinate -> fixed point (integer texel index + fraction) for filtered / gathered fetches
inline void fixcoord(float u, int n, int &i0, float &fr) {
    const float sc = (float)(1 << S.sub_bits);
    const double xs = S.coord_dbl ? ((double)u * n - 0.5) * sc : (double)(u * (float)n - 0.5f) * sc;
    const long long q = S.sub_round == 2 ? (long long)std::nearbyint(xs) : S.sub_round ? (long long)std::floor(xs + 0.5) : (long long)std::floor(xs);
    i0 = (int)(q >> S.sub_bits);           // arithmetic shift == floor for negatives
    fr = (float)(q & ((1 << S.sub_bits) - 1)) / sc;
}

// nearest texel of u: the texture unit floors the EXACT product u * size (not its fp32 rounding; found on the 7.1
// non-Android 2x merge, a flow coordinate 3.7e-6 tile below a boundary whose fp32 product rounds up onto it).
// fl(u * n) can only round up across an integer, so k - 1 when the exact u * n - k (fma) is negative.
inline int floor_exact_mul(float u, int n) {
    const float k = std::floor(u * (float)n);
    return (int)k - (std::fma(u, (float)n, -k) < 0.0f ? 1 : 0);
}
inline void sample_nearest(const Tex &t, float u, float v, float *out) {
    int x = floor_exact_mul(u, t.w), y = floor_exact_mul(v, t.h);
    const float *p = t.px(x, y);
    for (int k = 0; k < t.c; ++k) out[k] = p[k];
}

inline void sample_linear_(const Tex &t, float u, float v, float *out);
inline void sample_linear_exact(const Tex &t, float u, float v, double *out);
inline void sample_linear(const Tex &t, float u, float v, float *out) {
    double out_d[4] = {0, 0, 0, 0};
    if (t.f16 && (S.filt_q16 == 3 || S.filt_q16 == 4)) sample_linear_exact(t, u, v, out_d);
    else sample_linear_(t, u, v, out);
    if (t.f16 && (S.filt_q16 == 3 || S.filt_q16 == 4)) {
        // measured on this GPU (gpu_probe/filter*.py): the exactly weighted sum of the fp16 texels is truncated
        // to 20 bits below its leading bit and then rounded up to 17 significant bits
        for (int k = 0; k < t.c; ++k) {
            const double x = (double)out_d[k];
            if (x == 0.0 || !std::isfinite(x)) { out[k] = (float)x; continue; }
            int e; std::frexp(x, &e);                      // x = m * 2^e, m in [0.5, 1)
            const double g = std::ldexp(1.0, e - 1 - 20), q = std::ldexp(1.0, e - 1 - 16);
            const double tr = std::floor(x / g) * g;
            out[k] = (float)(std::ceil(tr / q) * q);
        }
    } else if (t.f16 && S.filt_q16) for (int k = 0; k < t.c; ++k) out[k] = h2f(f2h(out[k], S.filt_q16 == 2));
}
inline void sample_linear_exact(const Tex &t, float u, float v, double *out) {
    int x0, y0; float fx, fy;
    fixcoord(u, t.w, x0, fx);
    fixcoord(v, t.h, y0, fy);
    const float *a = t.px(x0, y0), *b = t.px(x0 + 1, y0), *c = t.px(x0, y0 + 1), *d = t.px(x0 + 1, y0 + 1);
    const double w00 = (1.0 - fx) * (1.0 - fy), w10 = (double)fx * (1.0 - fy), w01 = (1.0 - fx) * (double)fy, w11 = (double)fx * fy;
    // measured on this GPU (gpu_probe/f16_bilerp_study.py, 7.3 M samples exact): the texels that get a non-zero
    // weight are aligned to the largest of them (max |t| = m * 2^E, m in [0.5, 1)) and truncated toward zero to
    // multiples of 2^(E - 23); the weighted sum of the aligned texels is then exact
    const double wt[4] = {w00, w10, w01, w11};
    const float *tx[4] = {a, b, c, d};
    for (int k = 0; k < t.c; ++k) {
        double mx = 0.0;
        bool fin = true;
        for (int i = 0; i < 4; ++i) {
            if (!std::isfinite(tx[i][k])) fin = false;
            if (wt[i] > 0.0) mx = std::max(mx, std::fabs((double)tx[i][k]));
        }
        if (S.filt_q16 == 4 || !fin || mx == 0.0) {
            out[k] = (double)a[k] * w00 + (double)b[k] * w10 + (double)c[k] * w01 + (double)d[k] * w11;
            continue;
        }
        int E; std::frexp(mx, &E);
        const double q = std::ldexp(1.0, E - 23);
        double s = 0.0;
        for (int i = 0; i < 4; ++i) s += std::trunc((double)tx[i][k] / q) * q * wt[i];
        out[k] = s;
    }
}
inline void sample_linear_(const Tex &t, float u, float v, float *out) {
    int x0, y0; float fx, fy;
    fixcoord(u, t.w, x0, fx);
    fixcoord(v, t.h, y0, fy);
    const float *a = t.px(x0, y0), *b = t.px(x0 + 1, y0), *c = t.px(x0, y0 + 1), *d = t.px(x0 + 1, y0 + 1);
    if (t.unorm && S.sub_bits == 8) {
        // measured on this GPU: unorm filtering is exact in integers with 8-bit weights, the result is
        // rounded (to nearest even) to 8 fractional bits of the unorm code, then converted to float
        const long long kx = (long long)std::lround(fx * 256.0f), ky = (long long)std::lround(fy * 256.0f);
        const double sc = (double)t.unorm;
        for (int k = 0; k < t.c; ++k) {
            const long long na = std::llround(a[k] * sc), nb = std::llround(b[k] * sc), nc = std::llround(c[k] * sc), nd = std::llround(d[k] * sc);
            const long long Sx = (na * (256 - kx) + nb * kx) * (256 - ky) + (nc * (256 - kx) + nd * kx) * ky;
            // fractional bits of the filtered unorm code: 8 for unorm8, 7 for unorm10 (measured)
            const double fb = t.unorm == 1023 ? 128.0 : 256.0;
            const double q = std::nearbyint((double)Sx / (65536.0 / fb));
            const float *tab = t.unorm == 1023 ? ALU.unorm10_filt : ALU.unorm8_filt;
            out[k] = !tab ? (float)(q / (sc * fb)) : tab[(size_t)q];
        }
        return;
    }
    if (S.lerp_mode == 0) {
        const float w00 = (1.f - fx) * (1.f - fy), w10 = fx * (1.f - fy), w01 = (1.f - fx) * fy, w11 = fx * fy;
        for (int k = 0; k < t.c; ++k) out[k] = a[k] * w00 + b[k] * w10 + c[k] * w01 + d[k] * w11;
    } else if (S.lerp_mode == 2) {   // separable, fused lerps
        for (int k = 0; k < t.c; ++k) {
            const float top = std::fmaf(fx, b[k] - a[k], a[k]), bot = std::fmaf(fx, d[k] - c[k], c[k]);
            out[k] = std::fmaf(fy, bot - top, top);
        }
    } else if (S.lerp_mode == 3) {   // separable with (1-f) weights, fused
        for (int k = 0; k < t.c; ++k) {
            const float top = std::fmaf(fx, b[k], (1.f - fx) * a[k]), bot = std::fmaf(fx, d[k], (1.f - fx) * c[k]);
            out[k] = std::fmaf(fy, bot, (1.f - fy) * top);
        }
    } else if (S.lerp_mode == 5) {
        // fp32 filtering, measured on this GPU (gpu_probe/f32_filter_study.py; 99.996 % 1-D, 99.96-99.98 % 2-D, the
        // misses are results a binade or more below the largest texel): the exact weighted sum x is floored (two's
        // complement) to 5 bits below its 24-bit mantissa; positive results then round to nearest with ties toward
        // zero, negative results are truncated toward zero
        const long double w00 = (1.0L - fx) * (1.0L - fy), w10 = (long double)fx * (1.0L - fy), w01 = (1.0L - fx) * (long double)fy, w11 = (long double)fx * fy;
        for (int k = 0; k < t.c; ++k) {
            const long double x = (long double)a[k] * w00 + (long double)b[k] * w10 + (long double)c[k] * w01 + (long double)d[k] * w11;
            if (x == 0.0L || !std::isfinite((double)x)) { out[k] = (float)x; continue; }
            int er; std::frexp((double)x, &er);
            const long double gq = std::ldexp(1.0L, er - 29);
            const long double q = std::floor(x / gq) * gq;
            if (q == 0.0L) { out[k] = 0.0f; continue; }
            int e2; std::frexp((double)std::fabs((double)q), &e2);
            const long double u = std::ldexp(1.0L, e2 - 24);
            const long double r = q > 0 ? std::floor(q / u + 15.0L / 32.0L) * u : -std::floor(-q / u) * u;
            out[k] = (float)r;
        }
    } else if (S.lerp_mode == 4) {   // weights in double, single rounding
        const double w00 = (1.0 - fx) * (1.0 - fy), w10 = (double)fx * (1.0 - fy), w01 = (1.0 - fx) * (double)fy, w11 = (double)fx * fy;
        for (int k = 0; k < t.c; ++k) out[k] = (float)((double)a[k] * w00 + (double)b[k] * w10 + (double)c[k] * w01 + (double)d[k] * w11);
    } else {
        for (int k = 0; k < t.c; ++k) {
            const float top = a[k] + (b[k] - a[k]) * fx, bot = c[k] + (d[k] - c[k]) * fx;
            out[k] = top + (bot - top) * fy;
        }
    }
}

// textureGather component 0: returns x=(x0,y1) y=(x1,y1) z=(x1,y0) w=(x0,y0)
inline void gather(const Tex &t, float u, float v, float out[4], int comp = 0) {
    int x0, y0; float fx, fy;
    fixcoord(u, t.w, x0, fx);
    fixcoord(v, t.h, y0, fy);
    out[0] = t.px(x0, y0 + 1)[comp];
    out[1] = t.px(x0 + 1, y0 + 1)[comp];
    out[2] = t.px(x0 + 1, y0)[comp];
    out[3] = t.px(x0, y0)[comp];
}

// ------------------------------------------------------------------ threads
inline void parallel_rows(int n, const std::function<void(int)> &body) {
    const int nt = std::max(1, std::min(n, (int)std::thread::hardware_concurrency()));
    std::vector<std::thread> th;
    for (int t = 0; t < nt; ++t)
        th.emplace_back([&, t] { for (int i = t; i < n; i += nt) body(i); });
    for (auto &x : th) x.join();
}

}  // namespace gpu

}  // namespace rcam71m
