// RCam 7.1.015 sky processing: GuidedFilterGenerated Halide pipeline (7.1.015 the 7.1 library 0x196d28c, called by
// guided_filter_wrapper.cc 0x196bf34; copied from the 8.4.167 replica n84_sky_gf, where it is 0x267a778, vision/filters/manifold_guided_filter, called from guided_filter_wrapper.cc 0x2677234).
// 7.1.015 differences from the 8.4 replica were found with harness/sky71x_gfprobe.py (every halide_malloc'ed
// intermediate of the reference's pipeline dumped in the emulator) and the par_for task bodies (0x19801c0 L32,
// 0x1980760 iD3, inline z / a code at 0x1974c28 / 0x19750b4 / 0x19751b0); checked by tests/t_sky71_fuzz.py gf.
// Written from our own reading of the shipped machine code + intermediate-buffer dumps of the emulated pipeline;
// no the reference code is copied.  Only one frame (temporal extent 1) is supported, which is how RefineSkyMask calls it.
//
// Notation: s = spatial_scale, ts = temporal_scale, fma(a,b,c) = a*b+c with ONE rounding (the ARM code uses
// fmadd/fmla there); every other op is a single IEEE float op (build with -ffp-contract=off).
// mirror(i, n): Halide mirror_image (..., 1, 0 | 0, 1, ..., n-1 | n-1, n-2, ...): m = i mod 2n (euclidean),
// m < n ? m : 2n-1-m.
//
//  0. Grid: nx = max(ceil(W / s), 1), ny = max(ceil(H / s), 1)  (float division, fcvtps); one time node.
//  1. Tent kernels per axis (scale q = s for x, y; q = ts for t), K = ceil(q + q) taps, node j:
//       start_j = ceil(fma(j - 0.5, q, -0.5));  w_j[k] = 1 - min(|(1/q) * (((float)(start_j + k) - (j + 0.5)*q) + 0.5)|, 1)
//  2. reference_ycbcr (u8 RGB -> float, constants = BT.601 full-range coefficient * (1.f/255.f)):
//       Y  = fma(B, 0.114', fma(R, 0.299', G * 0.587'))
//       Cb = fma(G, -0.331264', fma(B, 0.5', R * -0.168736'))      (7.1.015 order; 8.4 differs)
//       Cr = fma(B, -0.081312', fma(R, 0.5', G * -0.418688'))      (7.1.015 order; 8.4 differs)
//  3. data_cat channels 1..13 = Y, Cb, Cr, YY, YCb, YCr, CbCb, CbCr, CrCr, I, IY, ICb, ICr (plain products);
//     channel 0 = 1 (the weight).
//  4. WeightedTrilinearDownsample, separable, unnormalised, each output an fma chain from 0 over the taps in order:
//       x pass: X[c][y][jx] = sum_k w_jx[k] * v,  v = conf(mirror x) * data_c(mirror x)  (c = 0: v = conf)
//       t pass: T = sum_k w_t[k] * X  (every tap maps to frame 0)
//       y pass: G[c][jy][jx] = sum_k w_jy[k] * T[c][mirror y][jx], taps split head / middle / tail with the
//               middle (>= 8 taps) 8-lane vectorised (see the code; 7.1.015 only)
//  5. Per node (no x/y mixing):  inv = 1 / max(G0, 2^-23);  m_c = G_c * inv;
//       cov_ij = m_(ij) - m_i*m_j  (Y,Cb,Cr pairs);  covYY = l^2 + max(covYY, 0), covCbCb / covCrCr with c^2
//       LDL^T:  iD1 = 1/c00;  L21 = c01*iD1;  L31 = c02*iD1;  iD2 = 1/fma(-L21, c01, c11)
//               Q = L21*c00;  L32 = iD2 * fma(-L31, Q, c12)                       (7.1.015)
//               iD3 = 1/fma(L32, fma(L31, Q, -c12), fma(-L31, c02, c22))           (7.1.015)
//       r_c = fma(-mI, m_c, m_(Ic));   z1 = r1;  z2 = fma(-L21, z1, r2);  z3 = fma(-L32, z2, fma(-L31, z1, r3))
//       a3 = z3*iD3;  a2 = fma(z2, iD2, -(L32*a3));  a1 = fma(-L31, a3, fma(-L21, a2, z1*iD1))      (7.1.015)
//       B = mI - fma(aCr, mCr, fma(aY, mY, aCb*mCb))
//     down_transform_cat = (B, aY, aCb, aCr).
//  6. Upsample each of the 4 maps to W x H, x first (all grid rows) then y.  A linear stage n_in -> n_out:
//       lo(i) = clamp(floor(u(i) - 0.5), 0, n_in-1), hi = clamp(lo+1, 0, n_in-1),
//       frac = clamp(u(i) - lo, 0.5, 1.5) - 0.5,  out(i) = fma(1-frac, in[lo], frac*in[hi])
//     smooth_upsample: three stages per axis, n -> 4n -> 16n -> W (resp. H):
//       x4 stages: lo = floor(fma(i, 0.25, -0.375)), u = fma(i, 0.25, 0.125)
//       last stage, f = max(trunc(s/16), 1), r = 1/f: lo = floor(fma(r, i+0.5, -0.5)), u - lo = fma(r, i+0.5, -lo)
//     (the temporal upsampling stage in between is the identity for one frame).
//     !smooth_upsample: one stage per axis n -> W with r = 1/s (same formulas as the last smooth stage).
//  7. output = fma(Cr, aCr, fma(Y, aY, Cb*aCb)) + B.
// Constants: only plain algorithm constants (YCbCr coefficients, 0.5, 2^-23, 0.25 ...); no the reference tables.
#include "sky71_gf.h"

#include <algorithm>
#include <cmath>
#include <cstring>

namespace f71 {
namespace sky {

namespace {

GfDebugFn g_debug;

inline void dbg(const char* name, const std::vector<float>& v, std::vector<int> shape) {
    if (g_debug) g_debug(name, v, shape);
}

inline float fmaxa(float a, float b) {  // AArch64 FMAX (NaN propagating)
    if (std::isnan(a) || std::isnan(b)) return std::nanf("");
    return a > b ? a : b;
}
inline float fmina(float a, float b) {
    if (std::isnan(a) || std::isnan(b)) return std::nanf("");
    return a < b ? a : b;
}
inline int cvt_ceil(float v) {  // FCVTPS (saturating, NaN -> 0)
    if (std::isnan(v)) return 0;
    const float c = std::ceil(v);
    if (c >= 2147483648.f) return 2147483647;
    if (c < -2147483648.f) return (int)0x80000000;
    return (int)c;
}
inline int cvt_floor(float v) {  // FCVTMS / FRINTM+FCVTZS
    if (std::isnan(v)) return 0;
    const float c = std::floor(v);
    if (c >= 2147483648.f) return 2147483647;
    if (c < -2147483648.f) return (int)0x80000000;
    return (int)c;
}
inline int cvt_trunc(float v) {  // FCVTZS
    if (std::isnan(v)) return 0;
    if (v >= 2147483648.f) return 2147483647;
    if (v < -2147483648.f) return (int)0x80000000;
    return (int)v;
}
inline int clampi(int v, int lo, int hi) { return v < lo ? lo : (v > hi ? hi : v); }
inline int mirror(int i, int n) {
    if (i >= 0 && i < n) return i;
    const long long P = 2LL * n;
    long long m = (long long)i % P;
    if (m < 0) m += P;
    long long r = m < n ? m : P - 1 - m;
    return clampi((int)r, 0, n - 1);
}

struct Kernel {
    int n = 0, K = 0;
    std::vector<int> start;
    std::vector<float> w;  // n x K
};

Kernel make_kernel(float q, int n) {
    Kernel k;
    k.n = n;
    k.K = std::max(cvt_ceil(q + q), 0);
    k.start.resize(n);
    k.w.resize((size_t)n * k.K);
    const float inv = 1.0f / q;
    for (int j = 0; j < n; ++j) {
        const float fj = (float)j;
        const int st = cvt_ceil(std::fmaf(fj + -0.5f, q, -0.5f));
        k.start[j] = st;
        const float c = (fj + 0.5f) * q;
        for (int t = 0; t < k.K; ++t) {
            float v = (float)(st + t) - c;
            v = v + 0.5f;
            v = inv * v;
            v = std::fabs(v);
            v = fmina(v, 1.0f);
            k.w[(size_t)j * k.K + t] = 1.0f - v;
        }
    }
    return k;
}

// One linear upsampling stage description: per output index lo, hi, frac.
struct Stage {
    int n_in = 0, n_out = 0;
    std::vector<int> lo, hi;
    std::vector<float> w1, w0;  // frac and 1 - frac
};

Stage make_stage_x4(int n_in, int n_out) {
    Stage s;
    s.n_in = n_in;
    s.n_out = n_out;
    s.lo.resize(n_out); s.hi.resize(n_out); s.w1.resize(n_out); s.w0.resize(n_out);
    for (int i = 0; i < n_out; ++i) {
        const float fi = (float)i;
        const int lo = clampi(cvt_floor(std::fmaf(fi, 0.25f, -0.375f)), 0, n_in - 1);
        const int hi = clampi(lo + 2, 1, n_in) - 1;
        float u = std::fmaf(fi, 0.25f, 0.125f) - (float)lo;
        u = fmaxa(fmina(u, 1.5f), 0.5f) + -0.5f;
        s.lo[i] = lo; s.hi[i] = hi; s.w1[i] = u; s.w0[i] = 1.0f - u;
    }
    return s;
}

Stage make_stage_r(int n_in, int n_out, float r) {
    Stage s;
    s.n_in = n_in;
    s.n_out = n_out;
    s.lo.resize(n_out); s.hi.resize(n_out); s.w1.resize(n_out); s.w0.resize(n_out);
    for (int i = 0; i < n_out; ++i) {
        const float fi = (float)i + 0.5f;
        const int lo = clampi(cvt_floor(std::fmaf(r, fi, -0.5f)), 0, n_in - 1);
        const int hi = clampi(lo + 2, 1, n_in) - 1;
        float u = std::fmaf(r, fi, -(float)lo);
        u = fmaxa(fmina(u, 1.5f), 0.5f) + -0.5f;
        s.lo[i] = lo; s.hi[i] = hi; s.w1[i] = u; s.w0[i] = 1.0f - u;
    }
    return s;
}

inline float interp(const Stage& s, int i, float a_lo, float a_hi) {
    return std::fmaf(s.w0[i], a_lo, s.w1[i] * a_hi);
}

// in: [rows][n_in] -> out [rows][n_out] (x stage)
void stage_x(const Stage& s, const std::vector<float>& in, int rows, std::vector<float>& out) {
    out.assign((size_t)rows * s.n_out, 0.f);
    for (int r = 0; r < rows; ++r) {
        const float* a = &in[(size_t)r * s.n_in];
        float* o = &out[(size_t)r * s.n_out];
        for (int i = 0; i < s.n_out; ++i) o[i] = interp(s, i, a[s.lo[i]], a[s.hi[i]]);
    }
}

// in: [n_in][cols] -> out [n_out][cols] (y stage)
void stage_y(const Stage& s, const std::vector<float>& in, int cols, std::vector<float>& out) {
    out.assign((size_t)s.n_out * cols, 0.f);
    for (int i = 0; i < s.n_out; ++i) {
        const float* a = &in[(size_t)s.lo[i] * cols];
        const float* b = &in[(size_t)s.hi[i] * cols];
        float* o = &out[(size_t)i * cols];
        for (int x = 0; x < cols; ++x) o[x] = interp(s, i, a[x], b[x]);
    }
}

}  // namespace

void set_guided_filter_debug(GfDebugFn fn) { g_debug = std::move(fn); }

bool guided_filter(const float* input, const float* confidence, const uint8_t* ref, int W, int H, float s, float ts,
                   float luma_smoothness, float chroma_smoothness, bool smooth, float* output, std::string& err) {
    if (W < 1 || H < 1) { err = "bad size"; return false; }
    if (!(s >= 1.0f) || !(ts >= 1.0f)) { err = "UnnormalizedLinearDownsampleY: scale must be >= 1"; return false; }
    int f = 1;
    float rf = 1.0f;
    if (smooth) {
        const float q = s * 0.0625f;
        if (s < 16.0f || std::fmaf(-std::floor(q), 16.0f, s) != 0.0f) {
            err = "SmoothUpsampleY: scale must be >= 16 and a multiple of 16.";
            return false;
        }
        f = std::max(cvt_trunc(q), 1);
        rf = 1.0f / (float)f;
    }
    const size_t N = (size_t)W * H;
    for (size_t p = 0; p < N; ++p)
        if (!(confidence[p] >= 0.0f)) { err = "WeightedTrilinearDownsample: confidence must be >= 0."; return false; }

    const int nx = std::max(cvt_ceil((float)W / s), 1);
    const int ny = std::max(cvt_ceil((float)H / s), 1);
    const Kernel kx = make_kernel(s, nx), ky = make_kernel(s, ny), kt = make_kernel(ts, 1);

    // ---- 2. reference_ycbcr
    const float cRY = 0.299f * (1.0f / 255.0f), cGY = 0.587f * (1.0f / 255.0f), cBY = 0.114f * (1.0f / 255.0f);
    const float cRCb = -0.168736f * (1.0f / 255.0f), cGCb = -0.331264f * (1.0f / 255.0f);
    const float cHalf = 0.5f * (1.0f / 255.0f);
    const float cGCr = -0.418688f * (1.0f / 255.0f), cBCr = -0.081312f * (1.0f / 255.0f);
    std::vector<float> ycc(3 * N);
    for (size_t p = 0; p < N; ++p) {
        const float R = (float)ref[p], G = (float)ref[N + p], Bv = (float)ref[2 * N + p];
        ycc[p] = std::fmaf(Bv, cBY, std::fmaf(R, cRY, G * cGY));
        // 7.1.015: different contraction order than 8.4 for Cb / Cr
        ycc[N + p] = std::fmaf(G, cGCb, std::fmaf(Bv, cHalf, R * cRCb));
        ycc[2 * N + p] = std::fmaf(Bv, cBCr, std::fmaf(R, cHalf, G * cGCr));
    }
    dbg("reference_ycbcr", ycc, {3, H, W});

    // ---- 3. data_cat (channels 1..13; 0 is the weight)
    const int NC = 14;
    std::vector<float> dc((size_t)NC * N, 0.f);
    {
        const float* Y = &ycc[0];
        const float* Cb = &ycc[N];
        const float* Cr = &ycc[2 * N];
        for (size_t p = 0; p < N; ++p) {
            const float y = Y[p], b = Cb[p], r = Cr[p], I = input[p];
            float* d = &dc[p];
            d[1 * N] = y; d[2 * N] = b; d[3 * N] = r;
            d[4 * N] = y * y; d[5 * N] = y * b; d[6 * N] = y * r;
            d[7 * N] = b * b; d[8 * N] = b * r; d[9 * N] = r * r;
            d[10 * N] = I; d[11 * N] = I * y; d[12 * N] = I * b; d[13 * N] = I * r;
        }
    }

    // ---- 4. downsample: x pass, t pass, y pass
    std::vector<float> X((size_t)NC * H * nx);
    for (int c = 0; c < NC; ++c)
        for (int y = 0; y < H; ++y) {
            const float* cf = &confidence[(size_t)y * W];
            const float* dd = &dc[(size_t)c * N + (size_t)y * W];
            for (int j = 0; j < nx; ++j) {
                float acc = 0.f;
                const float* w = &kx.w[(size_t)j * kx.K];
                for (int k = 0; k < kx.K; ++k) {
                    const int xi = mirror(kx.start[j] + k, W);
                    const float cv = cf[xi];
                    const float v = c == 0 ? cv : cv * dd[xi];
                    acc = std::fmaf(w[k], v, acc);
                }
                X[((size_t)c * H + y) * nx + j] = acc;
            }
        }
    dbg("down_x", X, {NC, H, nx});
    std::vector<float> T(X.size());
    for (size_t i = 0; i < X.size(); ++i) {
        float acc = 0.f;
        for (int k = 0; k < kt.K; ++k) acc = std::fmaf(kt.w[k], X[i], acc);
        T[i] = acc;
    }
    // 7.1.015 y pass: the taps are split into a head (source y < 0, mirrored), a middle (0 <= y < H) and a tail
    // (y >= H, mirrored), each an fma chain continuing the accumulator; a middle of >= 8 taps is LLVM-vectorised:
    // lanes {acc, 0, 0, 0} and {0, 0, 0, 0} take taps 8i+0..3 / 8i+4..7 (fmla), then
    // ((l0 + l2) + (l1 + l3)) of the lane sums v1 + v2, then the remaining (n mod 8) taps as scalar fmas.
    std::vector<float> Gd((size_t)NC * ny * nx);
    for (int c = 0; c < NC; ++c)
        for (int j = 0; j < ny; ++j) {
            const float* w = &ky.w[(size_t)j * ky.K];
            const int st = ky.start[j], K = ky.K;
            int k0 = 0;                                   // first middle tap
            while (k0 < K && st + k0 < 0) ++k0;
            int k1 = k0;                                  // end of the middle
            while (k1 < K && st + k1 < H) ++k1;
            for (int x = 0; x < nx; ++x) {
                auto Tv = [&](int k) { return T[((size_t)c * H + mirror(st + k, H)) * nx + x]; };
                float acc = 0.f;
                for (int k = 0; k < k0; ++k) acc = std::fmaf(w[k], Tv(k), acc);
                const int nmid = k1 - k0;
                int k = k0;
                if (nmid >= 8) {
                    float v2[4] = {acc, 0.f, 0.f, 0.f}, v1[4] = {0.f, 0.f, 0.f, 0.f};
                    const int nv = nmid & ~7;
                    for (; k < k0 + nv; k += 8)
                        for (int l = 0; l < 4; ++l) {
                            v2[l] = std::fmaf(w[k + l], Tv(k + l), v2[l]);
                            v1[l] = std::fmaf(w[k + 4 + l], Tv(k + 4 + l), v1[l]);
                        }
                    float v0[4];
                    for (int l = 0; l < 4; ++l) v0[l] = v1[l] + v2[l];
                    const float a = v0[0] + v0[2], b = v0[1] + v0[3];
                    acc = a + b;
                }
                for (; k < k1; ++k) acc = std::fmaf(w[k], Tv(k), acc);
                for (k = k1; k < K; ++k) acc = std::fmaf(w[k], Tv(k), acc);
                Gd[((size_t)c * ny + j) * nx + x] = acc;
            }
        }
    dbg("down", Gd, {NC, ny, nx});

    // ---- 5. per-node solve
    const int NG = nx * ny;
    std::vector<float> tr((size_t)4 * NG);
    std::vector<float> dbg_inv(NG), dbg_m((size_t)13 * NG), dbg_cov((size_t)6 * NG), dbg_ldl((size_t)6 * NG),
        dbg_z((size_t)3 * NG);
    const float l2 = luma_smoothness * luma_smoothness, c2 = chroma_smoothness * chroma_smoothness;
    for (int jy = 0; jy < ny; ++jy)
        for (int jx = 0; jx < nx; ++jx) {
            const int g = jy * nx + jx;
            auto G = [&](int c) { return Gd[(size_t)c * NG + g]; };
            const float inv = 1.0f / fmaxa(G(0), 0x1p-23f);
            float m[14];
            for (int c = 1; c < 14; ++c) m[c] = G(c) * inv;
            const float mY = m[1], mCb = m[2], mCr = m[3], mI = m[10];
            float c00 = m[4] - mY * mY, c01 = m[5] - mY * mCb, c02 = m[6] - mY * mCr;
            float c11 = m[7] - mCb * mCb, c12 = m[8] - mCb * mCr, c22 = m[9] - mCr * mCr;
            c00 = l2 + fmaxa(c00, 0.f);
            c11 = c2 + fmaxa(c11, 0.f);
            c22 = c2 + fmaxa(c22, 0.f);
            const float iD1 = 1.0f / c00;
            const float L21 = c01 * iD1, L31 = c02 * iD1;
            const float iD2 = 1.0f / std::fmaf(-L21, c01, c11);
            const float P = L31 * c00;
            // 7.1.015 (8.4: P = L31 * c00, L32 = iD2 * fma(-L21, P, c12), iD3 = 1 / (c22 + fma(-L31, c02, L32 * fma(L21, P, -c12))))
            const float Q = L21 * c00;
            (void)P;
            const float L32 = iD2 * std::fmaf(-L31, Q, c12);
            const float iD3 = 1.0f / std::fmaf(L32, std::fmaf(L31, Q, -c12), std::fmaf(-L31, c02, c22));
            const float r1 = std::fmaf(-mI, mY, m[11]), r2 = std::fmaf(-mI, mCb, m[12]),
                        r3 = std::fmaf(-mI, mCr, m[13]);
            const float z1 = r1, z2 = std::fmaf(-L21, z1, r2), z3 = std::fmaf(-L32, z2, std::fmaf(-L31, z1, r3));   // 7.1.015 (8.4: r3 - fma(L31, z1, L32 * z2))
            const float a3 = z3 * iD3;
            // 7.1.015: a2 = fma(z2, iD2, -(L32 a3)) for every node (no vector / scalar split as in 8.4),
            //          a1 = fma(-L31, a3, fma(-L21, a2, z1 iD1))  (8.4: z1 iD1 - fma(L21, a2, L31 a3))
            const float a2 = std::fmaf(z2, iD2, -(L32 * a3));
            const float a1 = std::fmaf(-L31, a3, std::fmaf(-L21, a2, z1 * iD1));
            const float B = mI - std::fmaf(a3, mCr, std::fmaf(a1, mY, a2 * mCb));
            tr[(size_t)0 * NG + g] = B;
            tr[(size_t)1 * NG + g] = a1;
            tr[(size_t)2 * NG + g] = a2;
            tr[(size_t)3 * NG + g] = a3;
            if (g_debug) {
                dbg_inv[g] = inv;
                for (int c = 1; c < 14; ++c) dbg_m[(size_t)(c - 1) * NG + g] = m[c];
                const float cv[6] = {c00, c01, c02, c11, c12, c22};
                const float lv[6] = {iD1, L21, L31, iD2, L32, iD3};
                for (int c = 0; c < 6; ++c) { dbg_cov[(size_t)c * NG + g] = cv[c]; dbg_ldl[(size_t)c * NG + g] = lv[c]; }
                dbg_z[g] = z1; dbg_z[NG + g] = z2; dbg_z[2 * NG + g] = z3;
            }
        }
    if (g_debug) {
        dbg("inv_down_confidence", dbg_inv, {ny, nx});
        dbg("means", dbg_m, {13, ny, nx});
        dbg("cov_ref", dbg_cov, {6, ny, nx});
        dbg("ldl", dbg_ldl, {6, ny, nx});
        dbg("z", dbg_z, {3, ny, nx});
        dbg("down_transform_cat", tr, {4, ny, nx});
    }

    // ---- 6. upsample (x then y)
    std::vector<Stage> sx, sy;
    if (smooth) {
        sx.push_back(make_stage_x4(nx, 4 * nx));
        sx.push_back(make_stage_x4(4 * nx, 16 * nx));
        sx.push_back(make_stage_r(16 * nx, W, rf));
        sy.push_back(make_stage_x4(ny, 4 * ny));
        sy.push_back(make_stage_x4(4 * ny, 16 * ny));
        sy.push_back(make_stage_r(16 * ny, H, rf));
    } else {
        const float r = 1.0f / s;
        sx.push_back(make_stage_r(nx, W, r));
        sy.push_back(make_stage_r(ny, H, r));
    }
    std::vector<float> up[4];
    for (int c = 0; c < 4; ++c) {
        std::vector<float> cur(tr.begin() + (size_t)c * NG, tr.begin() + (size_t)(c + 1) * NG), nxt;
        for (const Stage& st : sx) { stage_x(st, cur, ny, nxt); cur.swap(nxt); }
        for (const Stage& st : sy) { stage_y(st, cur, W, nxt); cur.swap(nxt); }
        up[c].swap(cur);
    }
    if (g_debug) {
        std::vector<float> all;
        for (int c = 0; c < 4; ++c) all.insert(all.end(), up[c].begin(), up[c].end());
        dbg("upsampled", all, {4, H, W});
    }

    // ---- 7. apply
    for (size_t p = 0; p < N; ++p) {
        const float Y = ycc[p], Cb = ycc[N + p], Cr = ycc[2 * N + p];
        output[p] = std::fmaf(Cr, up[3][p], std::fmaf(Y, up[1][p], Cb * up[2][p])) + up[0][p];
    }
    return true;
}

}  // namespace sky
}  // namespace f71
