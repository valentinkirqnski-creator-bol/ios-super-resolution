// GCam 8.4.167 Night Sight AWB colour transform, clean-room reproduction. See n84_awb_ct.h.
// Built with -ffp-contract=off: every fused multiply-add of Google's code is an explicit std::fma / std::fmaf.
#include "n84_awb_ct.h"

#include <algorithm>
#include <cmath>
#include <cstring>

namespace f84 {
namespace awb {

namespace {

inline float bf(uint32_t u) { float f; std::memcpy(&f, &u, 4); return f; }
inline uint32_t fb(float f) { uint32_t u; std::memcpy(&u, &f, 4); return u; }
inline double bd(uint64_t u) { double f; std::memcpy(&f, &u, 8); return f; }

// libm as Google's code calls it (the emulator oracle: correctly rounded double then float)
inline float libm_logf(float x) { return (float)std::log((double)x); }
inline float libm_expf(float x) { return (float)std::exp((double)x); }

// AArch64 FMAX / FMIN (NaN propagating, +0 > -0)
inline float arm_fmax(float a, float b) {
    if (std::isnan(a) || std::isnan(b)) return bf(0x7FC00000u);
    if (a == 0.f && b == 0.f) return std::signbit(a) ? b : a;
    return a > b ? a : b;
}
// AArch64 FCVTZS (float -> int32, round toward zero, saturating, NaN -> 0)
inline int32_t arm_fcvtzs(float x) {
    if (std::isnan(x)) return 0;
    if (x >= 2147483648.f) return 2147483647;
    if (x < -2147483648.f) return (-2147483647 - 1);
    return (int32_t)x;
}

// ---- reading constants from the library -------------------------------------------------------------------
float movf(const Lib& lib, uint64_t a, uint64_t b) { return bf((uint32_t)lib.mov_seq({a, b})); }

// target of ADRP at a + LDR/ADD at b, with SIMD&FP LDR scaling (q = 16 bytes)
uint64_t adrp_lit(const Lib& lib, uint64_t a, uint64_t b) {
    const uint32_t w = lib.insn(a), y = lib.insn(b);
    int64_t imm = (int64_t)((((w >> 5) & 0x7FFFF) << 2) | ((w >> 29) & 3));
    if (imm & (1 << 20)) imm -= (1 << 21);
    const uint64_t page = (a & ~0xFFFull) + (uint64_t)(imm << 12);
    uint64_t lo = (y >> 10) & 0xFFF;
    if (((y >> 24) & 0x3F) == 0x3D) {                       // LDR (SIMD&FP, unsigned offset)
        const unsigned scale = ((y >> 30) & 3) | (((y >> 23) & 1) << 2);
        lo <<= scale;
    } else if ((y & 0x3B000000u) == 0x39000000u) {
        lo <<= (y >> 30);
    }
    return page + lo;
}

// LDR (SIMD&FP or GP, unsigned offset) at b whose base register was set by the nearest preceding ADRP (scan back)
uint64_t ldr_lit_scan(const Lib& lib, uint64_t b, uint64_t lo_limit) {
    const uint32_t y = lib.insn(b);
    const unsigned rn = (y >> 5) & 31;
    for (uint64_t a = b - 4; a >= lo_limit; a -= 4) {
        const uint32_t w = lib.insn(a);
        if ((w & 0x9F000000u) == 0x90000000u && (w & 31) == rn) return adrp_lit(lib, a, b);
    }
    return 0;
}

// MOVI (vector, 32-bit shifted immediate) value of one lane
uint32_t movi32(uint32_t w) {
    const uint32_t imm8 = (((w >> 16) & 7) << 5) | ((w >> 5) & 31);
    const unsigned cmode = (w >> 12) & 15;
    return imm8 << (8 * ((cmode >> 1) & 3));
}

// AArch64 DecodeBitMasks for a 64-bit logical immediate (ORR alias "mov xN, #imm")
uint64_t logic_imm64(uint32_t w) {
    const unsigned N = (w >> 22) & 1, immr = (w >> 16) & 63, imms = (w >> 10) & 63;
    const unsigned v = (N << 6) | (~imms & 63);
    int len = 6;
    while (len >= 0 && !((v >> len) & 1)) --len;
    const unsigned esize = 1u << len, levels = esize - 1;
    const unsigned S = imms & levels, R = immr & levels;
    uint64_t welem = (S + 1 >= 64) ? ~0ull : ((1ull << (S + 1)) - 1);
    if (R) welem = ((welem >> R) | (welem << (esize - R))) & (esize == 64 ? ~0ull : ((1ull << esize) - 1));
    uint64_t out = 0;
    for (unsigned i = 0; i < 64; i += esize) out |= welem << i;
    return out;
}

// ---- Eigen float kernels (exact op order of the compiled code) --------------------------------------------
// Eigen pexp_float as compiled in 0x1f0d608 (FMA, 4-step pldexp, pmax(.., x))
float eigen_pexp(const ColorTransform& c, float x0) {
    float x = std::min(x0, c.ex_hi);
    x = std::max(x, c.ex_lo);
    if (std::isnan(x0)) x = x0;
    const float m = std::floor(std::fmaf(c.ex_log2e, x, c.ex_p5));
    float r = std::fmaf(c.ex_c1, m, x);
    r = std::fmaf(c.ex_c2, m, r);
    const float r2 = r * r;
    float y = std::fmaf(c.ex_p0, r, c.ex_p1);
    float y1 = std::fmaf(c.ex_p3, r, c.ex_p4);
    y = std::fmaf(r, y, c.ex_p2);
    const float r3 = r * r2;
    y1 = std::fmaf(r, y1, c.ex_p5);
    float y2 = r + 1.f;
    y1 = std::fmaf(r3, y, y1);
    y2 = std::fmaf(r2, y1, y2);
    float mm = std::min(std::max(m, c.ex_mlo), c.ex_mhi);
    const int32_t mi = arm_fcvtzs(mm);
    const int32_t b = mi >> 2;
    const int32_t e = mi + b * -3;
    const float fbv = bf((uint32_t)((b << 23) + 0x3F800000));
    const float fe = bf((uint32_t)((e << 23) + 0x3F800000));
    float res = y2 * fbv;
    res = res * fbv;
    res = res * fbv;
    res = res * fe;
    return arm_fmax(res, x0);
}

}  // namespace

// ---- RBF kernel 0x1f0d608 ----------------------------------------------------------------------------------
void ct_kernel(const ColorTransform& c, const float* A, int na, const float* B, int nb, bool normalise,
               std::vector<float>& K) {
    std::vector<float> nA(na), nB(nb);
    for (int r = 0; r < na; ++r) nA[r] = A[r] * A[r] + A[na + r] * A[na + r];
    for (int q = 0; q < nb; ++q) nB[q] = B[q] * B[q] + B[nb + q] * B[nb + q];
    const int n = na * nb;
    std::vector<float> M(n);
    for (int q = 0; q < nb; ++q)
        for (int r = 0; r < na; ++r) M[q * na + r] = (0.f + nA[r]) + nB[q];
    // M -= alpha * A B^T (Eigen lazy product: 16-byte aligned row packets use fmla, other rows fmul + fadd)
    for (int q = 0; q < nb; ++q) {
        const int st = std::min((int)((-(int64_t)q * na) & 3), na);
        const int en = st + ((na - st) & ~3);
        for (int r = 0; r < na; ++r) {
            float d;
            if (r >= st && r < en) d = std::fmaf(B[nb + q], A[na + r], A[r] * B[q]);
            else d = A[r] * B[q] + A[na + r] * B[nb + q];
            M[q * na + r] = M[q * na + r] - c.k_alpha * d;
        }
    }
    const int n4 = n & ~3;
    for (int i = 0; i < n; ++i) {
        const float v = M[i];
        M[i] = i < n4 ? arm_fmax(v, 0.f) : (v < 0.f ? 0.f : v);
        M[i] = std::sqrt(M[i]);
    }
    for (int r = 0; r < na; ++r) {
        float mn = M[r];
        for (int q = 1; q < nb; ++q) mn = std::min(mn, M[q * na + r]);
        for (int q = 0; q < nb; ++q) M[q * na + r] = M[q * na + r] - mn;
    }
    K.resize(n);
    for (int i = 0; i < n; ++i) {
        const float e = (-M[i]) / c.sigma;
        K[i] = i < n4 ? eigen_pexp(c, e) : libm_expf(e);
    }
    if (!normalise) return;
    const int na4 = na & ~3;
    for (int r = 0; r < na; ++r) {
        float s = K[r];
        if (r < na4) {
            const int x15 = (nb - 1) & ~3;
            int rest = 1;
            if (x15 - 2 >= 0) {
                for (int j = 1; j < x15 + 1; j += 4)
                    s = s + ((K[j * na + r] + K[(j + 1) * na + r]) + (K[(j + 2) * na + r] + K[(j + 3) * na + r]));
                rest = x15 + 1;
            }
            for (int q = rest; q < nb; ++q) s = s + K[q * na + r];
        } else {
            for (int q = 1; q < nb; ++q) s = s + K[q * na + r];
        }
        for (int q = 0; q < nb; ++q) K[q * na + r] = K[q * na + r] / s;
    }
}

namespace {

// Eigen redux sum of a contiguous float vector starting `off` elements after a 16-byte aligned base
float redux_sum(const float* v, int n, int off) {
    const int st = std::min((int)((-off) & 3), n);
    const int asz = ((n - st) / 4) * 4, asz2 = ((n - st) / 8) * 8;
    if (asz == 0) {
        float r = v[0];
        for (int i = 1; i < n; ++i) r = r + v[i];
        return r;
    }
    float p0[4], p1[4];
    for (int l = 0; l < 4; ++l) p0[l] = v[st + l];
    if (asz > 4) {
        for (int l = 0; l < 4; ++l) p1[l] = v[st + 4 + l];
        for (int i = st + 8; i < st + asz2; i += 8)
            for (int l = 0; l < 4; ++l) { p0[l] = p0[l] + v[i + l]; p1[l] = p1[l] + v[i + 4 + l]; }
        for (int l = 0; l < 4; ++l) p0[l] = p1[l] + p0[l];
        if (asz > asz2)
            for (int l = 0; l < 4; ++l) p0[l] = p0[l] + v[st + asz2 + l];
    }
    float r = (p0[0] + p0[1]) + (p0[2] + p0[3]);
    for (int i = 0; i < st; ++i) r = r + v[i];
    for (int i = st + asz; i < n; ++i) r = r + v[i];
    return r;
}

// Eigen lazy-product dot (0x1f157b4): packets from element 0, unaligned loads, no peel
float dot_packet(const float* a, const float* b, int n) {
    if (n < 4) {
        float r = a[0] * b[0];
        for (int i = 1; i < n; ++i) r = r + a[i] * b[i];
        return r;
    }
    float p0[4], p1[4];
    for (int l = 0; l < 4; ++l) p0[l] = a[l] * b[l];
    const int n4 = (n / 4) * 4, n8 = (n / 8) * 8;
    if (n >= 8) {
        for (int l = 0; l < 4; ++l) p1[l] = a[4 + l] * b[4 + l];
        for (int i = 8; i < n8; i += 8)
            for (int l = 0; l < 4; ++l) {
                p0[l] = p0[l] + a[i + l] * b[i + l];
                p1[l] = p1[l] + a[i + 4 + l] * b[i + 4 + l];
            }
        for (int l = 0; l < 4; ++l) p0[l] = p1[l] + p0[l];
        if (n4 > n8)
            for (int l = 0; l < 4; ++l) p0[l] = p0[l] + a[n8 + l] * b[n8 + l];
    }
    float r = (p0[0] + p0[1]) + (p0[2] + p0[3]);
    for (int i = n4; i < n; ++i) r = r + a[i] * b[i];
    return r;
}

}  // namespace

// ---- RBF map (LUT lambda 0x1f0bfd4 -> 0x1f0e324) ------------------------------------------------------------
void ct_rbf_eval(const ColorTransform& c, const float p[2], float out[2]) {
    std::vector<float> k;
    const float P[2] = {p[0], p[1]};
    ct_kernel(c, P, 1, c.X.data(), c.n, true, k);
    for (int q = 0; q < 2; ++q) {
        float acc = k[0] * c.W[q * c.n];
        for (int i = 1; i < c.n; ++i) acc = acc + k[i] * c.W[q * c.n + i];
        out[q] = acc + p[q];
    }
}

void ct_build_lut(ColorTransform& c, int n, float vmin, float vmax) {
    c.lut_n = n;
    c.lut_min = vmin;
    c.lut_max = vmax;
    c.lut_step = (vmax - vmin) / (float)(n - 1);
    c.lut.assign((size_t)2 * n * n, 0.f);
    const float fn = (float)n;
    for (float si = 0.f; si < fn; si = si + 1.f) {
        const float vi = c.lut_step * si + vmin;
        const int i = arm_fcvtzs(si);
        for (float sj = 0.f; sj < fn; sj = sj + 1.f) {
            const float vj = c.lut_step * sj + vmin;
            const float p[2] = {vi, vj};
            float o[2];
            ct_rbf_eval(c, p, o);
            const int j = arm_fcvtzs(sj);
            c.lut[(size_t)j * n + i] = o[0];
            c.lut[(size_t)n * n + (size_t)j * n + i] = o[1];
        }
    }
}

// ---- ForwardTransform: Halide pipeline 0x1f4f148 -------------------------------------------------------------
namespace {

// Halide halide_log as compiled (range reduction to [0.75, 1.5), even/odd polynomial with FMA)
float h_log(const ColorTransform& c, float x) {
    const int32_t xi = (int32_t)fb(x);
    const int32_t noexp = xi & (int32_t)c.hl_mask;
    const int32_t ne = 0x7F - (noexp >> 22);
    const float red = bf((uint32_t)((ne << 23) | noexp));
    const float x1 = red + -1.f;
    const float x2 = x1 * x1;
    float ev = std::fmaf(c.hl_c[0], x2, c.hl_c[1]);
    float od = std::fmaf(-c.hl_c[4], x2, c.hl_c[5]);          // fmls: c5 - x2 * c4'
    ev = std::fmaf(ev, x2, c.hl_c[2]);
    od = std::fmaf(od, x2, c.hl_c[6]);
    ev = std::fmaf(ev, x2, c.hl_c[3]);
    od = std::fmaf(od, x2, c.hl_c[7]);
    float r = std::fmaf(x1, x2 * ev, x1);
    r = std::fmaf(x2, od, r);
    const float e = (float)((xi >> 23) - ne);
    r = std::fmaf(e, c.hl_ln2, r);
    return x < 0.f ? bf(0x7FC00000u) : r;
}

// Halide fast_exp(-v) as compiled
float h_exp_neg(const ColorTransform& c, float v) {
    const float k = std::floor(v * c.hx_mlog2e);
    const float x = std::fmaf(k, c.hx_mln2, -v);
    const float x2 = x * x;
    const float ev = std::fmaf(c.hx_c[0], x2, c.hx_c[2]);
    float p = std::fmaf(x, x2 * ev, x);
    const float od = std::fmaf(c.hx_c[1], x2, c.hx_c[3]);
    p = std::fmaf(x2, od, p);
    int32_t ki = arm_fcvtzs(k);
    ki = std::max(std::min(ki, 128), -127);
    const float t = bf((uint32_t)((ki << 23) + 0x3F800000));
    return std::fmaf(t, p, t);
}

}  // namespace

void ct_forward(const ColorTransform& c, const float* in, float* out, int n, float arg) {
    if (c.type == 0) {                       // 0x1f0c078: copy (not used by the blueline helper)
        std::memcpy(out, in, sizeof(float) * 3 * (size_t)n);
        return;
    }
    const int N = c.lut_n;
    const float lmin = c.lut_min;
    const float inv = 1.f / c.lut_step;
    const float* L0 = c.lut.data();
    const float* L1 = c.lut.data() + (size_t)N * N;
    for (int k = 0; k < n; ++k) {
        const float R = in[k], G = in[n + k], B = in[2 * n + k];
        auto patch = [&](float v) { return v == 0.f ? c.hl_eps : v; };
        const float lr = h_log(c, patch(R)), lg = h_log(c, patch(G)), lb = h_log(c, patch(B));
        const float tu = arm_fmax(lg - (lmin + lr), 0.f) * inv;
        const float tv = arm_fmax(lg - (lmin + lb), 0.f) * inv;
        const float fu_f = std::floor(tu), fv_f = std::floor(tv);
        const int32_t iu = arm_fcvtzs(fu_f), iv = arm_fcvtzs(fv_f);
        const float fu = tu - (float)iu, fv = tv - (float)iv;
        auto cl = [&](int32_t i) { return std::max(0, std::min(i, N - 1)); };
        const int u0 = cl(iu), u1 = cl(iu + 1), v0 = cl(iv), v1 = cl(iv + 1);
        float vals[2];
        const float* Ls[2] = {L0, L1};
        for (int q = 0; q < 2; ++q) {
            const float* L = Ls[q];
            const float a0 = std::fmaf(1.f - fu, L[v0 * N + u0], fu * L[v0 * N + u1]);
            const float a1 = std::fmaf(1.f - fu, L[v1 * N + u0], fu * L[v1 * N + u1]);
            vals[q] = std::fmaf(1.f - fv, a0, fv * a1);
        }
        const float Rn = G * h_exp_neg(c, vals[0]);
        const float Bn = G * h_exp_neg(c, vals[1]);
        float mx = arm_fmax(arm_fmax(arm_fmax(arm_fmax(G, R), B), Rn), Bn);
        const float prod = ((1.f * R) * G) * B;
        const float m = (!(mx >= arg) && !(prod == 0.f)) ? 1.f : 0.f;
        out[k] = Rn * m;
        out[n + k] = G * m;
        out[2 * n + k] = Bn * m;
    }
}

// ---- BackwardTransform: TinySolver on the RBF map -------------------------------------------------------------
void ct_functor(const ColorTransform& c, const float y[2], const double x[2], double r[2], double* J) {
    const int n = c.n;
    const float p[2] = {(float)x[0], (float)x[1]};
    std::vector<float> K;
    ct_kernel(c, p, 1, c.X.data(), n, false, K);
    const float s = redux_sum(K.data(), n, 0);
    std::vector<float> Kn(n);
    for (int i = 0; i < n; ++i) Kn[i] = K[i] / s;
    for (int q = 0; q < 2; ++q) {
        float acc = Kn[0] * c.W[q * n];
        for (int i = 1; i < n; ++i) acc = acc + Kn[i] * c.W[q * n + i];
        const float f = acc + p[q];
        r[q] = (double)(f - y[q]);
    }
    if (!J) return;
    std::vector<float> E(2 * n), V(2 * n);
    for (int i = 0; i < n; ++i) {
        const float d0 = p[0] - c.X[i], d1 = p[1] - c.X[n + i];
        const float d = std::sqrt(d0 * d0 + d1 * d1);
        V[i] = (d0 * K[i]) / d;
        V[n + i] = (d1 * K[i]) / d;
    }
    const float sV[2] = {redux_sum(V.data(), n, 0), redux_sum(V.data() + n, n, n)};
    for (int a = 0; a < 2; ++a)
        for (int i = 0; i < n; ++i) E[a * n + i] = V[a * n + i] - Kn[i] * sV[a];
    const float cf = -1.f / (s * c.sigma);
    float M[2][2];
    for (int a = 0; a < 2; ++a)
        for (int q = 0; q < 2; ++q) M[a][q] = cf * dot_packet(E.data() + a * n, c.W.data() + q * n, n);
    M[0][0] = M[0][0] + 1.f;
    M[0][1] = M[0][1] + 0.f;
    M[1][0] = M[1][0] + 0.f;
    M[1][1] = M[1][1] + 1.f;
    // J (residual r, parameter a) = M[a][r]; column-major J[a * 2 + r]
    J[0] = M[0][0];
    J[1] = M[0][1];
    J[2] = M[1][0];
    J[3] = M[1][1];
}

void ct_backward(const ColorTransform& c, const float in[2], float out[2]) {
    if (c.type == 0) { out[0] = in[0]; out[1] = in[1]; return; }
    if (c.type != 3) { out[0] = out[1] = 0.f; return; }
    const int n = c.n;
    const float y[2] = {in[0], in[1]};
    double x[2];
    for (int q = 0; q < 2; ++q) {
        const float m = redux_sum(c.W.data() + q * n, n, q * n) / (float)n;
        x[q] = (double)(y[q] - m);
    }
    double scal[2], jtj[2][2], g[2], cost, gmax;
    auto update = [&](bool first) {
        double r[2], J[4];
        ct_functor(c, y, x, r, J);
        const double e[2] = {-r[0], -r[1]};
        if (first)
            for (int a = 0; a < 2; ++a)
                scal[a] = 1.0 / (std::sqrt(J[a * 2] * J[a * 2] + J[a * 2 + 1] * J[a * 2 + 1]) + 1.0);
        double Js[2][2];                         // Js[r][a]
        for (int rr = 0; rr < 2; ++rr)
            for (int a = 0; a < 2; ++a) Js[rr][a] = J[a * 2 + rr] * scal[a];
        for (int a = 0; a < 2; ++a)
            for (int b = 0; b < 2; ++b) jtj[a][b] = Js[0][a] * Js[0][b] + Js[1][a] * Js[1][b];
        for (int a = 0; a < 2; ++a) g[a] = Js[0][a] * e[0] + Js[1][a] * e[1];
        gmax = std::fabs(g[1]) > std::fabs(g[0]) ? std::fabs(g[1]) : std::fabs(g[0]);
        cost = (e[0] * e[0] + e[1] * e[1]) * 0.5;
    };
    update(true);
    if (gmax < c.ts_gtol || cost < c.ts_cost) {
        out[0] = (float)x[0];
        out[1] = (float)x[1];
        return;
    }
    double u = 1.0 / c.ts_radius, v = 2.0;
    for (int it = 1; it < c.ts_maxit;) {
        double A[2][2] = {{jtj[0][0], jtj[0][1]}, {jtj[1][0], jtj[1][1]}};
        for (int i = 0; i < 2; ++i) {
            const double dg = std::min(std::max(jtj[i][i], c.ts_dmin), c.ts_dmax);
            const double l = std::sqrt(u * dg);
            A[i][i] = jtj[i][i] + l * l;
        }
        // Eigen LDLT<Lower> 2 x 2 with diagonal pivoting
        const bool t0 = std::fabs(A[1][1]) > std::fabs(A[0][0]);
        if (t0) std::swap(A[0][0], A[1][1]);
        double L10 = A[1][0];
        if (std::fabs(A[0][0]) > 0.0) L10 = L10 / A[0][0];
        const double tmp = A[0][0] * L10;
        const double D1 = A[1][1] - L10 * tmp, D0 = A[0][0];
        double b0 = g[0], b1 = g[1];
        if (t0) std::swap(b0, b1);
        b1 = b1 - L10 * b0;
        b0 = std::fabs(D0) > c.ts_dblmin ? b0 / D0 : 0.0;
        b1 = std::fabs(D1) > c.ts_dblmin ? b1 / D1 : 0.0;
        b0 = b0 - L10 * b1;
        if (t0) std::swap(b0, b1);
        const double step[2] = {b0, b1};
        const double dx[2] = {step[0] * scal[0], step[1] * scal[1]};
        const double ptol = c.ts_ptol * (std::sqrt(x[0] * x[0] + x[1] * x[1]) + c.ts_ptol);
        if (std::sqrt(dx[0] * dx[0] + dx[1] * dx[1]) < ptol) break;
        const double xn[2] = {dx[0] + x[0], dx[1] + x[1]};
        double fn[2];
        ct_functor(c, y, xn, fn, nullptr);
        const double cost_change = (cost + cost) - (fn[0] * fn[0] + fn[1] * fn[1]);
        double w[2];
        for (int rr = 0; rr < 2; ++rr) w[rr] = (g[rr] + g[rr]) - std::fma(jtj[rr][1], step[1], jtj[rr][0] * step[0]);
        const double model = step[0] * w[0] + step[1] * w[1];
        const double rho = cost_change / model;
        double fac, nv;
        if (rho > 0) {
            x[0] = xn[0];
            x[1] = xn[1];
            if (std::fabs(cost_change) < c.ts_ftol) break;
            update(false);
            if (gmax < c.ts_gtol || cost < c.ts_cost) break;
            const double t = (rho + rho) + -1.0;
            fac = 1.0 - t * (t * t);
            fac = std::fmax(fac, c.ts_third);
            nv = 2.0;
        } else {
            if (std::fabs(cost_change) < c.ts_ftol) break;
            fac = v;
            nv = v + v;
        }
        ++it;
        if (it >= c.ts_maxit) break;
        u = u * fac;
        v = nv;
    }
    out[0] = (float)x[0];
    out[1] = (float)x[1];
}

// ---- RBF fit 0x1f0c928: ridge regression by Eigen 3.4 JacobiSVD<MatrixXf> (ColPivHouseholderQR preconditioner,
// ThinU | ThinV) least squares, float, exact op order of the compiled Eigen code -----------------------------------
namespace {

struct Mat {                      // column-major float matrix
    int r = 0, c = 0;
    std::vector<float> d;
    Mat() {}
    Mat(int r_, int c_) : r(r_), c(c_), d((size_t)r_ * c_, 0.f) {}
    float& operator()(int i, int j) { return d[(size_t)j * r + i]; }
    float operator()(int i, int j) const { return d[(size_t)j * r + i]; }
    float* col(int j) { return d.data() + (size_t)j * r; }
};

struct FitConst { float flt_min, eps, sqrt_eps, prec; };

// Eigen 3.4 row-major GEMV kernel (0x1133c18) as used by applyHouseholderOnTheLeft: res[j] = sum_k B(k, j) x[k]
// over the columns j of a block (depth = block rows). Rows of the GEMV (= columns j) in blocks of 8 / 4 / 2 with
// full packets (FMA lanes, predux) + scalar tail (fmul, fadd); single rows also use a half packet (2 lanes).
void gemv_t(const float* B, int ld, int depth, int nout, const float* x, float* res) {
    auto one = [&](const float* colp, bool half) {
        int k = 0;
        float cc = 0.f;
        if (depth >= 4) {
            float acc[4] = {0.f, 0.f, 0.f, 0.f};
            for (; k + 4 <= depth; k += 4)
                for (int l = 0; l < 4; ++l) acc[l] = std::fmaf(colp[k + l], x[k + l], acc[l]);
            cc = (acc[0] + acc[1]) + (acc[2] + acc[3]);
        }
        if (half && k + 2 <= depth) {
            float h[2] = {0.f, 0.f};
            for (; k + 2 <= depth; k += 2)
                for (int l = 0; l < 2; ++l) h[l] = std::fmaf(colp[k + l], x[k + l], h[l]);
            cc = cc + (h[0] + h[1]);
        }
        for (; k < depth; ++k) cc = cc + colp[k] * x[k];
        return cc;
    };
    // res (zero-initialised by the caller) += alpha (1) * cc
    int i = 0;
    for (; i < nout - 7; i += 8)
        for (int q = 0; q < 8; ++q) res[i + q] = res[i + q] + one(B + (size_t)(i + q) * ld, false);
    for (; i < nout - 3; i += 4)
        for (int q = 0; q < 4; ++q) res[i + q] = res[i + q] + one(B + (size_t)(i + q) * ld, false);
    for (; i < nout - 1; i += 2)
        for (int q = 0; q < 2; ++q) res[i + q] = res[i + q] + one(B + (size_t)(i + q) * ld, false);
    for (; i < nout; ++i) res[i] = res[i] + one(B + (size_t)i * ld, true);
}

// makeHouseholderInPlace on v[0..n): returns tau, beta; writes the essential part to v[1..n)
void make_householder(const FitConst& k, float* v, int n, float& tau, float& beta) {
    const float c0 = v[0];
    const float tsq = n > 1 ? dot_packet(v + 1, v + 1, n - 1) : 0.f;
    if (tsq <= k.flt_min) {
        tau = 0.f;
        beta = c0;
        for (int i = 1; i < n; ++i) v[i] = 0.f;
        return;
    }
    float b = std::sqrt(tsq + c0 * c0);
    b = c0 < 0.f ? b : -b;
    const float den = c0 - b;
    for (int i = 1; i < n; ++i) v[i] = v[i] / den;
    tau = (b - c0) / b;
    beta = b;
}

// applyHouseholderOnTheLeft on the block M(r0.., c0.., rows = 1 + ne, all remaining columns)
void apply_householder_left(Mat& M, int r0, int c0, const float* ess, int ne, float tau) {
    const int cols = M.c - c0;
    if (cols <= 0) return;
    if (ne == 0) {
        for (int j = 0; j < cols; ++j) M(r0, c0 + j) = M(r0, c0 + j) * (1.f - tau);
        return;
    }
    if (tau == 0.f) return;
    std::vector<float> tmp(cols, 0.f);
    if (cols == 1) tmp[0] = dot_packet(ess, &M(r0 + 1, c0), ne) + tmp[0];
    else gemv_t(&M(r0 + 1, c0), M.r, ne, cols, ess, tmp.data());
    for (int j = 0; j < cols; ++j) tmp[j] = M(r0, c0 + j) + tmp[j];
    for (int j = 0; j < cols; ++j) M(r0, c0 + j) = M(r0, c0 + j) - tau * tmp[j];
    std::vector<float> tv(ne);
    for (int i = 0; i < ne; ++i) tv[i] = tau * ess[i];
    for (int j = 0; j < cols; ++j)
        for (int i = 0; i < ne; ++i) M(r0 + 1 + i, c0 + j) = M(r0 + 1 + i, c0 + j) - tv[i] * tmp[j];
}

// ColPivHouseholderQR::computeInPlace (Eigen 3.4)
void colpiv_qr(const FitConst& K, Mat& qr, std::vector<float>& h, std::vector<int>& perm) {
    const int rows = qr.r, cols = qr.c, size = std::min(rows, cols);
    std::vector<float> nd(cols), nu(cols);
    for (int j = 0; j < cols; ++j) nu[j] = nd[j] = std::sqrt(dot_packet(qr.col(j), qr.col(j), rows));
    h.assign(size, 0.f);
    std::vector<int> trans(size);
    for (int k = 0; k < size; ++k) {
        int best = k;
        float bv = nu[k];
        for (int j = k + 1; j < cols; ++j)
            if (nu[j] > bv) { bv = nu[j]; best = j; }
        trans[k] = best;
        if (best != k) {
            for (int i = 0; i < rows; ++i) std::swap(qr(i, k), qr(i, best));
            std::swap(nu[k], nu[best]);
            std::swap(nd[k], nd[best]);
        }
        float tau, beta;
        make_householder(K, &qr(k, k), rows - k, tau, beta);
        qr(k, k) = beta;
        h[k] = tau;
        apply_householder_left(qr, k, k + 1, &qr(k + 1, k), rows - k - 1, tau);
        for (int j = k + 1; j < cols; ++j) {
            if (nu[j] == 0.f) continue;
            float t = std::fabs(qr(k, j)) / nu[j];
            t = (t + 1.f) * (1.f - t);
            t = arm_fmax(t, 0.f);
            const float rr = nu[j] / nd[j];
            const float t2 = (rr * rr) * t;
            if (t2 <= K.sqrt_eps) {
                nd[j] = std::sqrt(dot_packet(&qr(k + 1, j), &qr(k + 1, j), rows - k - 1));
                nu[j] = nd[j];
            } else {
                nu[j] = nu[j] * std::sqrt(t);
            }
        }
    }
    perm.resize(cols);
    for (int j = 0; j < cols; ++j) perm[j] = j;
    for (int k = 0; k < size; ++k) std::swap(perm[k], perm[trans[k]]);
}

void rot_rows(Mat& M, int p, int q, float c, float s) {
    if (c == 1.f && s == 0.f) return;
    for (int j = 0; j < M.c; ++j) {
        const float x = M(p, j), y = M(q, j);
        M(p, j) = c * x + s * y;
        M(q, j) = c * y - s * x;
    }
}
// applyOnTheRight(p, q, (c, s)): rotation (c, -s) of the columns p, q
void rot_cols(Mat& M, int p, int q, float c, float s) {
    if (c == 1.f && s == 0.f) return;
    for (int i = 0; i < M.r; ++i) {
        const float x = M(i, p), y = M(i, q);
        M(i, p) = c * x - s * y;
        M(i, q) = s * x + c * y;
    }
}

void real_2x2_jacobi(const FitConst& K, const Mat& w, int p, int q, float& cl, float& sl, float& cr, float& sr) {
    float m00 = w(p, p), m01 = w(p, q), m10 = w(q, p), m11 = w(q, q);
    float c1, s1;
    if (std::fabs(m10 - m01) < K.flt_min) {
        c1 = 1.f;
        s1 = 0.f;
    } else {
        const float u = (m11 + m00) / (m10 - m01);
        const float tmp = std::sqrt(u * u + 1.f);
        s1 = 1.f / tmp;
        c1 = u / tmp;
    }
    if (!(c1 == 1.f && s1 == 0.f)) {
        const float n00 = c1 * m00 + s1 * m10, n01 = c1 * m01 + s1 * m11, n11 = c1 * m11 - s1 * m01;
        m00 = n00;
        m01 = n01;
        m11 = n11;
    }
    const float ay = std::fabs(m01), deno = ay + ay;
    if (deno < K.flt_min) {
        cr = 1.f;
        sr = 0.f;
    } else {
        const float sg = m01 / ay;
        const float tau = (m00 - m11) / deno;
        float wv = std::sqrt(tau * tau + 1.f);
        wv = tau > 0.f ? wv : -wv;
        const float t = 1.f / (tau + wv);
        const float sign_t = t > 0.f ? 1.f : -1.f;
        const float n = 1.f / std::sqrt(t * t + 1.f);
        sr = (std::fabs(t) * (sg * -sign_t)) * n;
        cr = n;
    }
    cl = c1 * cr + s1 * sr;
    sl = s1 * cr - c1 * sr;
}

}  // namespace

bool ct_fit(ColorTransform& c, std::string& err) {
    const int n = c.n;
    const FitConst K{c.fit_flt_min, c.fit_eps, c.fit_sqrt_eps, c.fit_prec};
    // K = normalised RBF kernel of the unit points; D = Y - X centred by its column mean
    std::vector<float> Kx;
    ct_kernel(c, c.X.data(), n, c.X.data(), n, true, Kx);
    std::vector<float> D(2 * n);
    for (int i = 0; i < 2 * n; ++i) D[i] = c.Y[i] - c.X[i];
    const float mean[2] = {redux_sum(D.data(), n, 0) / (float)n, redux_sum(D.data() + n, n, n) / (float)n};
    // A = [K; lambda I] (2n x n), rhs = [D - mean; 0] (2n x 2)
    Mat A(2 * n, n), R(2 * n, 2);
    for (int j = 0; j < n; ++j)
        for (int i = 0; i < n; ++i) A(i, j) = Kx[(size_t)j * n + i];
    for (int j = 0; j < n; ++j)
        for (int i = 0; i < n; ++i) A(n + i, j) = (i == j ? 1.f : 0.f) * c.lambda;
    for (int q = 0; q < 2; ++q)
        for (int i = 0; i < n; ++i) R(i, q) = D[q * n + i] - mean[q];
    // ---- JacobiSVD::compute
    float scale = 0.f;
    for (float v : A.d) {
        if (std::isnan(v)) { scale = v; break; }
        scale = std::max(scale, std::fabs(v));
    }
    if (!std::isfinite(scale)) { err = "ct_fit: non-finite kernel matrix"; return false; }
    if (scale == 0.f) scale = 1.f;
    Mat qr = A;
    for (float& v : qr.d) v = v / scale;
    std::vector<float> h;
    std::vector<int> perm;
    colpiv_qr(K, qr, h, perm);
    Mat work(n, n), U(2 * n, n), V(n, n);
    for (int j = 0; j < n; ++j)
        for (int i = 0; i <= j; ++i) work(i, j) = qr(i, j);
    for (int i = 0; i < n; ++i) U(i, i) = 1.f;
    for (int k = 0; k < n; ++k) {
        const int ak = n - k - 1;
        apply_householder_left(U, ak, 0, &qr(ak + 1, ak), 2 * n - ak - 1, h[ak]);
    }
    for (int i = 0; i < n; ++i) V(perm[i], i) = 1.f;
    float maxd = std::fabs(work(0, 0));
    for (int i = 1; i < n; ++i) {
        const float a = std::fabs(work(i, i));
        maxd = maxd < a ? a : maxd;
    }
    for (bool finished = false; !finished;) {
        finished = true;
        for (int p = 1; p < n; ++p)
            for (int q = 0; q < p; ++q) {
                float thr = K.prec * maxd;
                thr = std::fmax(thr, K.flt_min);
                if (std::fabs(work(p, q)) > thr || std::fabs(work(q, p)) > thr) {
                    finished = false;
                    float cl, sl, cr, sr;
                    real_2x2_jacobi(K, work, p, q, cl, sl, cr, sr);
                    rot_rows(work, p, q, cl, sl);
                    rot_cols(U, p, q, cl, -sl);
                    rot_cols(work, p, q, cr, sr);
                    rot_cols(V, p, q, cr, sr);
                    const float a = std::fabs(work(p, p)), b = std::fabs(work(q, q));
                    const float m = a < b ? b : a;
                    maxd = maxd < m ? m : maxd;
                }
            }
    }
    std::vector<float> S(n);
    for (int i = 0; i < n; ++i) {
        const float a = work(i, i);
        S[i] = std::fabs(a);
        if (a < 0.f)
            for (int r = 0; r < 2 * n; ++r) U(r, i) = -U(r, i);
    }
    for (float& v : S) v = scale * v;
    int nz = n;
    for (int i = 0; i < n; ++i) {
        int pos = i;
        float mv = S[i];
        for (int j = i + 1; j < n; ++j)
            if (S[j] > mv) { mv = S[j]; pos = j; }
        if (mv == 0.f) { nz = i; break; }
        if (pos != i) {
            std::swap(S[i], S[pos]);
            for (int r = 0; r < 2 * n; ++r) std::swap(U(r, i), U(r, pos));
            for (int r = 0; r < n; ++r) std::swap(V(r, i), V(r, pos));
        }
    }
    // ---- solve: W = V_r diag(1 / S_r) U_r^T rhs + mean
    const float thr = std::fmax(S[0] * ((float)std::max(1, n) * K.eps), K.flt_min);
    int i = nz - 1;
    while (i >= 0 && S[i] < thr) --i;
    const int rank = i + 1;
    // U_r^T rhs by the gebp kernel: packet (4) and half-packet (2) rows accumulate with FMA, leftover rows unfused
    const int fused = 4 * (rank / 4) + 2 * ((rank % 4) / 2);
    Mat T(rank, 2);
    for (int r = 0; r < rank; ++r)
        for (int q = 0; q < 2; ++q) {
            float acc = 0.f;
            for (int k = 0; k < 2 * n; ++k)
                acc = r < fused ? std::fmaf(U(k, r), R(k, q), acc) : acc + U(k, r) * R(k, q);
            T(r, q) = acc;
        }
    for (int r = 0; r < rank; ++r) {
        const float inv = 1.f / S[r];
        for (int q = 0; q < 2; ++q) T(r, q) = inv * T(r, q);
    }
    // V_r T: Eigen lazy product (16-byte aligned row packets FMA from 0, other rows fmul + fadd)
    c.W.assign(2 * n, 0.f);
    for (int q = 0; q < 2; ++q) {
        const int st = std::min((int)((-(int64_t)q * n) & 3), n);
        const int en = st + ((n - st) & ~3);
        for (int r = 0; r < n; ++r) {
            float acc;
            if (r >= st && r < en) {
                acc = 0.f;
                for (int k = 0; k < rank; ++k) acc = std::fmaf(T(k, q), V(r, k), acc);
            } else {
                acc = rank > 0 ? V(r, 0) * T(0, q) : 0.f;
                for (int k = 1; k < rank; ++k) acc = acc + V(r, k) * T(k, q);
            }
            c.W[q * n + r] = mean[q] + acc;
        }
    }
    return true;
}

// ---- constants / init ----------------------------------------------------------------------------------------

bool ct_load_consts(const Lib& lib, ColorTransform& c, std::string& err) {
    // Eigen pexp in the RBF kernel 0x1f0d608 (mov/movk pairs at 0x1f0de3c..)
    c.ex_hi = movf(lib, 0x1F0DE3C, 0x1F0DE44);
    c.ex_lo = movf(lib, 0x1F0DE40, 0x1F0DE48);
    c.ex_log2e = movf(lib, 0x1F0DE50, 0x1F0DE5C);
    c.ex_c1 = movf(lib, 0x1F0DE58, 0x1F0DE60);
    c.ex_c2 = movf(lib, 0x1F0DE68, 0x1F0DE74);
    c.ex_p0 = movf(lib, 0x1F0DE70, 0x1F0DE78);
    c.ex_p1 = movf(lib, 0x1F0DE80, 0x1F0DE8C);
    c.ex_p3 = movf(lib, 0x1F0DE88, 0x1F0DE90);
    c.ex_p4 = movf(lib, 0x1F0DE98, 0x1F0DEA4);
    c.ex_p2 = movf(lib, 0x1F0DEA0, 0x1F0DEA8);
    c.ex_mlo = bf((uint32_t)lib.mov_seq({0x1F0DEB0}));
    c.ex_mhi = bf((uint32_t)lib.mov_seq({0x1F0DEB8}));
    c.ex_p5 = bf(movi32(lib.insn(0x1F0DEDC)));                 // movi v23.4s, #0x3f, lsl #24 (0.5)
    c.k_alpha = bf((uint32_t)lib.mov_seq({0x1F0DA78}));          // GEMM alpha (2.0)
    // Halide halide_log / fast_exp of the LUT pipeline 0x1f4f148
    c.hl_c[0] = movf(lib, 0x1F4FA18, 0x1F4FA20);
    c.hl_c[1] = movf(lib, 0x1F4FA24, 0x1F4FA44);
    c.hl_c[2] = movf(lib, 0x1F4FA48, 0x1F4FA5C);
    c.hl_c[3] = movf(lib, 0x1F4FA60, 0x1F4FA78);
    c.hl_c[4] = movf(lib, 0x1F4FA7C, 0x1F4FA8C);
    c.hl_c[5] = movf(lib, 0x1F4FA90, 0x1F4FAA4);
    c.hl_c[6] = movf(lib, 0x1F4FBF4, 0x1F4FBF8);
    c.hl_c[7] = movf(lib, 0x1F4FC00, 0x1F4FC04);
    c.hl_ln2 = movf(lib, 0x1F4FC10, 0x1F4FC14);
    c.hl_mask = (uint32_t)lib.mov_seq({0x1F4FA10});
    c.hl_eps = bf(movi32(lib.insn(0x1F4FCDC)));
    c.hx_mlog2e = movf(lib, 0x1F4FC2C, 0x1F4FC30);
    c.hx_mln2 = movf(lib, 0x1F4FC3C, 0x1F4FC40);
    c.hx_c[0] = movf(lib, 0x1F4FC4C, 0x1F4FC50);
    c.hx_c[2] = movf(lib, 0x1F4FC5C, 0x1F4FC60);
    c.hx_c[1] = movf(lib, 0x1F4FC6C, 0x1F4FC70);
    c.hx_c[3] = movf(lib, 0x1F4FC90, 0x1F4FC94);
    // ceres TinySolver options as set up in 0x1f0e42c
    const uint64_t qa = adrp_lit(lib, 0x1F0E460, 0x1F0E468);   // {function_tolerance, cost_threshold}
    const uint64_t qb = adrp_lit(lib, 0x1F0E46C, 0x1F0E470);   // {gradient_tolerance, parameter_tolerance}
    const uint64_t qc = adrp_lit(lib, 0x1F0E484, 0x1F0E48C);   // {initial_trust_region_radius, -1}
    c.ts_ftol = lib.at<double>(qa);
    c.ts_cost = lib.at<double>(qa + 8);
    c.ts_gtol = lib.at<double>(qb);
    c.ts_ptol = lib.at<double>(qb + 8);
    c.ts_radius = lib.at<double>(qc);
    c.ts_maxit = (int)lib.mov_seq({0x1F0E474});
    c.ts_dmin = lib.at<double>(adrp_lit(lib, 0x1F0E670, 0x1F0E678));
    c.ts_dmax = lib.at<double>(adrp_lit(lib, 0x1F0E674, 0x1F0E67C));
    c.ts_dblmin = bd(lib.mov_seq({0x1F0E6A8}));
    c.ts_third = bd((logic_imm64(lib.insn(0x1F0EA38)) & 0x0000FFFFFFFFFFFFull) |
                    (lib.mov_seq({0x1F0EA40}) & 0xFFFF000000000000ull));
    // fit tolerances: makeHouseholder (FLT_MIN), JacobiSVD::rank (eps), ColPivHouseholderQR (sqrt eps),
    // JacobiSVD sweep precision (2 eps)
    c.fit_flt_min = bf((uint32_t)lib.mov_seq({0x1133504}));
    c.fit_eps = bf((uint32_t)lib.mov_seq({0x1F11534}));
    c.fit_sqrt_eps = bf((uint32_t)lib.mov_seq({0x11322D4, 0x1132300}));
    c.fit_prec = bf((uint32_t)lib.mov_seq({0x112F318}));
    // sanity checks against the expected values (cheap guard against a wrong library build)
    if (!(c.ex_c1 == -0.693359375f && c.ex_p5 == 0.5f && c.k_alpha == 2.f && c.hl_mask == 0x807FFFFFu &&
          c.hl_eps == bf(0x34000000u) && c.ts_maxit == 50 && c.ts_radius == 1e4 && c.ts_dmax == 1e32 &&
          c.ts_third == 1.0 / 3 && c.fit_flt_min == bf(0x00800000u) && c.fit_eps == bf(0x34000000u) &&
          c.fit_sqrt_eps == bf(0x39B504F3u) && c.fit_prec == bf(0x34800000u))) {
        err = "ct_load_consts: unexpected constant values in the library";
        return false;
    }
    return true;
}

bool ct_init_points(const Lib& lib, ColorTransform& c, const std::vector<float>& X, const std::vector<float>& Y,
                    std::string& err) {
    if (!ct_load_consts(lib, c, err)) return false;
    c.type = (int)lib.mov_seq({0x1EF74C4});                       // CreateAwbHdrPlusHelper: mov w3, #3
    c.n = (int)X.size() / 2;
    c.X = X;
    c.Y = Y;
    c.sigma = movf(lib, 0x1F05A5C, 0x1F05A64);                    // CreateColorTransform -> 0x1f0c928 s0 (0.3)
    c.lambda = movf(lib, 0x1F05A60, 0x1F05A68);                   // s1 (0.1)
    if (c.type != 3 || c.n < 2 || (int)Y.size() != 2 * c.n) {
        err = "ct_init: unsupported transform type / point count";
        return false;
    }
    if (!ct_fit(c, err)) return false;
    const float vmax16 = movf(lib, 0x1EF7B04, 0x1EF7B08);         // 16383.0 (helper ctor -> CreateColorTransform s0)
    const int lutn = (int)lib.mov_seq({0x1F05BE0});               // mov w0, #0x40
    const float vmin = libm_logf(1.f / vmax16);                   // 0x1f05bbc: logf(1 / s8), logf(s8)
    const float vmax = libm_logf(vmax16);
    ct_build_lut(c, lutn, vmin, vmax);
    return true;
}

bool ct_init(const Lib& lib, ColorTransform& c, std::string& err) {
    // unit calibration = blueline golden reference (GetGoldenReference 0x1f57988, blueline branch): the first 7
    // (r, b) pairs, each an 8-byte literal loaded by "ldr d0, [xN, #lo]"; X = (logf(1 / r), logf(1 / b)) (0x1efbdf4)
    static const uint64_t kGoldLdr[7] = {0x1F59E60, 0x1F59EB0, 0x1F59F68, 0x1F5A01C, 0x1F5A0D0, 0x1F5A188, 0x1F5A240};
    const int n = 7;
    std::vector<float> X(2 * n), Y(2 * n);
    for (int i = 0; i < n; ++i) {
        const uint64_t a = ldr_lit_scan(lib, kGoldLdr[i], 0x1F57988);
        if (!a) { err = "ct_init: golden reference literal not found"; return false; }
        const float r = lib.at<float>(a), b = lib.at<float>(a + 4);
        X[i] = libm_logf(1.f / r);
        X[n + i] = libm_logf(1.f / b);
    }
    // reference points (0x1efc0e4): 3 q-literals + 1 d-literal = 7 (u, v) pairs
    const uint64_t ya[4] = {adrp_lit(lib, 0x1EFC148, 0x1EFC150), adrp_lit(lib, 0x1EFC14C, 0x1EFC154),
                            adrp_lit(lib, 0x1EFC158, 0x1EFC15C), adrp_lit(lib, 0x1EFC160, 0x1EFC168)};
    for (int i = 0; i < n; ++i) {
        const uint64_t a = ya[i / 2] + 8 * (i % 2);
        Y[i] = lib.at<float>(a);
        Y[n + i] = lib.at<float>(a + 4);
    }
    return ct_init_points(lib, c, X, Y, err);
}

}  // namespace awb
}  // namespace f84
