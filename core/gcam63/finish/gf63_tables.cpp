// See gf63_tables.h. Build with -ffp-contract=off: the float operation order is the reference's.
#ifdef __clang__
#pragma clang fp contract(off)
#endif
#include "gf63_tables.h"

#include <algorithm>
#include <cmath>
#include <cstring>

#include "gf63_util.h"

// ------------------------------------------------------------------------------------------- 1 RgbRawToYuv
float gf63_halide_fast_log(float x) {   // gf_common.cpp halide_fast_log
    const float xm = (x > 0.0f) ? x : 1.0f;
    const uint32_t b = gf_f2bits(xm);
    const uint32_t m = b & 0x807fffffu;
    const int32_t e7 = 0x7f - ((int32_t)m >> 22);
    const uint32_t rb = (m & ~(0x7fu << 23)) | (((uint32_t)e7 & 0x7f) << 23);
    const float r = gf_bits2f(rb) + -1.0f;
    const float r2 = r * r;
    float a = gf_fma(r2, gf_bits2f(0x3d5162f5), gf_bits2f(0x3e19502f));
    a = gf_fma(r2, a, gf_bits2f(0x3e4c9a1f));
    a = gf_fma(r2, a, gf_bits2f(0x3eaaaacd));
    a = r2 * a;
    float res = gf_fma(a, r, r);
    float c = gf_fma(-r2, gf_bits2f(0x3df18a20), gf_bits2f(0xbe2caabc));
    c = gf_fma(r2, c, gf_bits2f(0xbe7fe8f6));
    c = gf_fma(r2, c, gf_bits2f(0xbf000012));
    res = gf_fma(r2, c, res);
    const int32_t ex = ((int32_t)b >> 23) - e7;
    res = gf_fma((float)ex, gf_bits2f(0x3f317218), res);
    if (x < 0.0f) return gf_bits2f(0x7fc00000u);
    if (x <= 0.0f) return -INFINITY;
    return res;
}

void gf63_yuv_fixed(const float g[3], const float black[3], int shift[3], int mant[3], int bg[3]) {
    for (int c = 0; c < 3; ++c) {
        const float l2 = gf63_halide_fast_log(g[c]);
        float s = std::ceil(l2 * gf_bits2f(0x3fb8aa3b));
        s = gf_fmax_a(gf_fmin_a(s, 16.0f), 0.0f);
        shift[c] = gf_fcvtzs(s);
    }
    for (int c = 0; c < 3; ++c) {
        const float gm = g[c] * 65536.0f;
        float m = gm / (float)(1 << shift[c]);
        m = gf_fmax_a(gf_fmin_a(m, gf_bits2f(0x477ffe80)), -0.5f);
        mant[c] = gf_fcvtzs(m + 0.5f);
        const float bgf = black[c] * g[c];
        float b = std::nearbyint(bgf);
        b = gf_fmax_a(gf_fmin_a(b, 32767.0f), -32768.0f);
        bg[c] = gf_fcvtzs(b);
    }
}

// ------------------------------------------------------------------------------------------- 2 / 4 denoise
void gf63_denoise_q(float shot, float read, const float strength[3], const float revert[3], int shot_q[3],
                    int read_q[3], unsigned rev_q[3]) {
    const float ks[3] = {512.0f, 72.0f, 10.125f};
    const float kr[3] = {2.0f, 0.28125f, gf_bits2f(0x3d220000)};
    for (int k = 0; k < 3; ++k) {
        const float s2 = strength[k] * strength[k];
        const float st = gf_fmax_a(s2 * shot, 0.0f), rt = gf_fmax_a(s2 * read, 0.0f);
        const float sv = ks[k] * st;
        const float sq = gf_fmax_a(gf_fmin_a(std::nearbyint(sv), 32767.0f), -32768.0f);
        shot_q[k] = (int)(int16_t)gf_fcvtzs(sq);
        float rq;
        if (k == 0) { const float rr = rt + rt; rq = std::nearbyint(rr); }
        else { const float rr = kr[k] * rt; rq = std::nearbyint(rr); }
        rq = gf_fmax_a(rq, -2147483648.0f);
        read_q[k] = rq >= 2147483648.0f ? GF_INT_MAX : gf_fcvtzs(rq);
        const float rv = gf_fmax_a(gf_fmin_a(revert[k], 1.0f), 0.0f);
        const float rv2 = 65535.0f * rv;
        rev_q[k] = (unsigned)(uint16_t)gf_fcvtzs(rv2);
    }
}

void gf63_chroma_q(const float* shot3x3, const float* read3, const float strength[3], int shot_q[3], int read_q[3],
                   unsigned* rU, unsigned* rV) {
    const float eps = gf_bits2f(0x358637bd);
    auto ratio = [&](float den) {
        const float q = read3[0] / gf_fmax_a(den, eps);
        const float sq = std::sqrt(q);
        float v = sq * 256.0f;
        v = gf_fmax_a(gf_fmin_a(std::nearbyint(v), 65535.0f), 0.0f);
        return (unsigned)(uint16_t)gf_fcvtzs(v);
    };
    *rU = ratio(read3[1]);
    *rV = ratio(read3[2]);
    const float ks[3] = {256.0f, 36.0f, 5.0625f}, kr[3] = {1.0f, 0.140625f, gf_bits2f(0x3ca20000)};
    const float shot = shot3x3[0];
    for (int k = 0; k < 3; ++k) {
        const float s2 = strength[k] * strength[k];
        const float st = gf_fmax_a(shot * s2, 0.0f), rt = gf_fmax_a(read3[0] * s2, 0.0f);
        const float sv = ks[k] * st;
        const float sq = gf_fmax_a(gf_fmin_a(std::nearbyint(sv), 32767.0f), -32768.0f);
        shot_q[k] = (int)(int16_t)gf_fcvtzs(sq);
        float rq;
        if (k == 0) rq = std::nearbyint(rt);
        else { const float rr = kr[k] * rt; rq = std::nearbyint(rr); }
        rq = gf_fmax_a(rq, -2147483648.0f);
        read_q[k] = rq >= 2147483648.0f ? GF_INT_MAX : gf_fcvtzs(rq);
    }
}

// ------------------------------------------------------------------------------------------- 6 gain map
void gf63_gainmap_tables(const float* gm, int gw, int gh, int W, int H, float rate_x, float rate_y,
                         std::vector<float>& gx, std::vector<int>& rab, std::vector<float>& rwf) {
    gx.assign((size_t)3 * gh * W, 0.f);
    for (int c = 0; c < 3; ++c)
        for (int r = 0; r < gh; ++r)
            for (int x = 0; x < W; ++x) {
                const float t = rate_x * (float)x;
                const float fl = std::floor(t);
                const int i0 = gf_fcvtzs(fl);
                const float fr = t - (float)i0;
                const float w0a = (float)i0 - t;
                const float w0 = w0a + 1.0f;
                const int a = std::min(std::max(i0, 0), gw - 1), b = std::min(std::max(i0 + 1, 0), gw - 1);
                const float* row = gm + ((size_t)c * gh + r) * gw;
                const float frb = fr * row[b];
                gx[((size_t)c * gh + r) * W + x] = gf_fma(row[a], w0, frb);
            }
    rab.assign((size_t)2 * H, 0);
    rwf.assign((size_t)2 * H, 0.f);
    for (int y = 0; y < H; ++y) {
        const float t = rate_y * (float)y;
        const int i0 = gf_fcvtzs(std::floor(t));
        const float fr = t - (float)i0;
        const float w0a = (float)i0 - t;
        const float w0 = w0a + 1.0f;
        rab[2 * y] = std::min(std::max(i0, 0), gh - 1);
        rab[2 * y + 1] = std::min(std::max(i0 + 1, 0), gh - 1);
        rwf[2 * y] = w0;
        rwf[2 * y + 1] = fr;
    }
}

// ------------------------------------------------------------------------------------------- 8 fusion
void gf63_fusion_levels(int W, int H, int* nlev, float* frac) {
    // log2 of an exact float; (float)log2(double) is the correctly rounded float log2, independent of the platform's
    // log2f (pc/t_units: equals the reference's MinGW std::log2(float) for every low-res min side <= 4096; the first
    // differences, 4165 / 8330 / 16660, are near-ties where MinGW's log2f is 1 ulp off)
    const float a = (float)std::min(W, H) * 0.5f;
    float f = (float)std::log2((double)a);
    if (f <= 1.0f) f = 1.0f;
    float ip;
    const float fr = std::modf(f, &ip);
    *nlev = (int)ip + (fr > 0.0f ? 1 : 0);
    *frac = fr;
}
uint32_t gf63_fusion_pfuse_q(float amount) {
    const float t = amount * 65535.0f;
    return (uint32_t)gf_fcvtzs(t) & 0xffffu;
}
void gf63_g2l_ext(const uint16_t* g2l, uint16_t ext[4501]) {
    const int16_t slope = (int16_t)(g2l[4095] - g2l[4064]);
    for (int i = 0; i < 4501; ++i) {
        const int ii = i > 4095 ? i : 4095;
        float v = (float)(ii - 4095) * (float)slope;
        v = v * gf_bits2f(0x3d042108);
        v = gf_fmax_a(gf_fmin_a(std::nearbyint(v), 65535.0f), 0.0f);
        const int base = g2l[std::min(i, 4095)];
        ext[i] = (uint16_t)(base + gf_fcvtzs(v));
    }
}

// ------------------------------------------------------------------------------------------- 9 Dehaze
bool gf63_dehaze_gain(const int32_t hist_in[512], int64_t npix, float strength, float haze, const Gf63LibConsts& k,
                      float gain[4096]) {
    if (!(strength > 0.0f)) return false;
    int32_t hist[512];
    std::memcpy(hist, hist_in, sizeof hist);
    for (int i = 1; i < 512; ++i) hist[i] += hist[i - 1];
    const float ah = haze + k.dh_off;
    float a = ah / k.dh_div;
    a = std::fmax(std::fmin(a, 1.0f), 0.0f);
    const float tn = (float)(int32_t)npix * k.dh_frac;
    const int thr = gf_fcvtzs(tn);
    float dark = 0.0f;
    for (int i = 0; i < 512; ++i)
        if (hist[i] > thr) {
            dark = std::fmax(std::fmin((float)i / 3.0f, k.dh_dmax), 0.0f);
            break;
        }
    const float s = strength * 0.75f;
    const float base = (1.0f - s) * 0.0f;
    const float ak3 = a * k.dh_k3;
    const float ak3w = ak3 * k.dh_wh;
    const float dk2 = dark * k.dh_k2;
    float p = s * (ak3w + dk2);
    float q = s * (dark * k.dh_k1);
    p = base + p;
    q = base + q;
    const float t = p + k.dh_eps;
    const float x0 = (t < q) ? t : q;
    const float d = p - x0, r = k.dh_wh - p;
    const float dd = d * d, d2 = d + d;
    const float rd2 = r * d2;
    const float den = dd + rd2;
    const float kk = k.dh_wh / den;
    const float dk = d * kk;
    const float kd2 = d * dk;
    const float m = (k.dh_wh - kd2) / r;
    for (int i = 0; i < 4096; ++i) {
        const float fi = (float)i;
        float v;
        if (x0 > fi) v = 0.0f;
        else if (p > fi) { const float u = fi - x0; const float ku = kk * u; v = u * ku; }
        else { const float u = fi - p; const float mu = m * u; v = kd2 + mu; }
        const float inv = 1.0f / (fi < 1.0f ? 1.0f : fi);
        gain[i] = inv * v;
    }
    return true;
}

// ------------------------------------------------------------------------------------------- 12 GuidedUpsample
float gf63_gu_fast_exp(float x) {   // st_guided.cpp gu_fast_exp
    const float kf = std::floor(x * gf_bits2f(0x3fb8aa3b));
    const int k = gf_fcvtzs(kf);
    float r = gf_fma(kf, gf_bits2f(0xbf317200), x);
    r = gf_fma(kf, gf_bits2f(0xb5bfbe8e), r);
    const float r2 = r * r;
    float a = gf_fma(r2, gf_bits2f(0x39a797f3), gf_bits2f(0x3c0b192a));
    float b = gf_fma(r2, gf_bits2f(0x3a9c2e66), gf_bits2f(0x3d2a66bc));
    a = gf_fma(r2, a, gf_bits2f(0x3e2aae1f));
    b = gf_fma(r2, b, gf_bits2f(0x3effffde));
    a = r2 * a;
    float e = gf_fma(r2, b, 1.0f);
    const float rr = gf_fma(a, r, r);
    e = e + rr;
    const int be = k + 127;
    e = e * gf_bits2f((uint32_t)be << 23);
    if (be >= 255) return INFINITY;
    if (be <= 0) return 0.0f;
    return e;
}
static float gu_fast_log(float x) {   // st_guided.cpp gu_fast_log
    const float xm = (x <= 0.0f) ? 1.0f : x;
    const uint32_t bits = gf_f2bits(xm);
    const uint32_t m = bits & 0x807fffffu;
    const int32_t e7 = 0x7f - ((int32_t)m >> 22);
    const uint32_t rb = (m & ~(0x7fu << 23)) | (((uint32_t)e7 & 0x7f) << 23);
    const float r = gf_bits2f(rb) + -1.0f;
    const float r2 = r * r;
    const float s4 = gf_fma(r2, gf_bits2f(0x3d5162f5), gf_bits2f(0x3e19502f));
    const float t0 = gf_bits2f(0x3df18a20) * r2;
    float l0 = gf_bits2f(0xbe2caabc) - t0;
    const float t1 = s4 * r2;
    float l1 = t1 + gf_bits2f(0x3e4c9a1f);
    l0 = gf_fma(l0, r2, gf_bits2f(0xbe7fe8f6));
    l1 = gf_fma(l1, r2, gf_bits2f(0x3eaaaacd));
    l0 = gf_fma(l0, r2, gf_bits2f(0xbf000012));
    l1 = gf_fma(l1, r2, gf_bits2f(0x3f800000));
    const float p0 = r2 * l0, p1 = r * l1;
    float res = p0 + p1;
    const int32_t ex = ((int32_t)bits >> 23) - e7;
    res = gf_fma((float)ex, gf_bits2f(0x3f317218), res);
    if (x < 0.0f) return gf_bits2f(0x7fc00000u);
    if (x <= 0.0f) return -INFINITY;
    return res;
}
float gf63_gu_range_coef(float sigma) {   // st_guided.cpp gu_range_coef
    const float L = gu_fast_log(sigma);
    const float s2 = L * gf_bits2f(0x4038aa3b);
    const float kf = std::floor(s2);
    const int k = gf_fcvtzs(kf);
    float r = gf_fma(kf, gf_bits2f(0xbf317200), L + L);
    r = gf_fma(kf, gf_bits2f(0xb5bfbe8e), r);
    const float q = r * r;
    float a = gf_fma(q, gf_bits2f(0x39a797f3), gf_bits2f(0x3c0b192a));
    float b = gf_fma(q, gf_bits2f(0x3a9c2e66), gf_bits2f(0x3d2a66bc));
    a = gf_fma(q, a, gf_bits2f(0x3e2aae1f));
    b = gf_fma(q, b, gf_bits2f(0x3effffde));
    a = q * a;
    float e = gf_fma(q, b, 1.0f);
    const float rr = gf_fma(a, r, r);
    e = e + rr;
    const int be = k + 127;
    e = e * gf_bits2f((uint32_t)be << 23);
    float c = gf_bits2f(0xbfb8aa3b) / e;
    if (be >= 255) c = -0.0f;
    if (be <= 0) c = -INFINITY;
    return c;
}
void gf63_gu_consts(float luma_sigma, float bil_sigma, int factor, const float* curves, float K[9], float* crange,
                    int scX[12], int scS[9], int scI[9]) {
    const float ss = luma_sigma / (float)factor;
    const float ss2 = ss * ss;
    for (int dy = -1; dy <= 1; dy++)
        for (int dx = -1; dx <= 1; dx++) {
            const float num = (float)(dx * dx + dy * dy) * -0.5f;
            K[(dy + 1) * 3 + dx + 1] = gf63_gu_fast_exp(num / ss2);
        }
    *crange = gf63_gu_range_coef(bil_sigma);
    auto knot = [](float c) {
        const float v = c * 4095.0f;
        return (int16_t)gf_fcvtzs(gf_fmax_a(gf_fmin_a(std::nearbyint(v), 32767.0f), -32768.0f));
    };
    for (int c = 0; c < 3; c++) {
        int16_t X[4], Y[4];
        for (int k = 0; k < 4; k++) { X[k] = knot(curves[c * 4 + k]); Y[k] = knot(curves[12 + c * 4 + k]); }
        for (int k = 0; k < 4; k++) scX[c * 4 + k] = X[k];
        for (int k = 0; k < 3; k++) {
            int16_t dx = (int16_t)(X[k + 1] - X[k]);
            if (dx <= 1) dx = 1;
            const float fdx = (float)dx;
            const float dy = (float)(int16_t)(Y[k + 1] - Y[k]);
            const float dy256 = dy * 256.0f;
            const float s = dy256 / fdx;
            const float dyx = dy * (float)X[k];
            const float q = dyx / fdx;
            const float ic = (float)Y[k] - q;
            scS[c * 3 + k] = (int16_t)gf_fcvtzs(gf_fmax_a(gf_fmin_a(std::nearbyint(s), 32767.0f), -32768.0f));
            scI[c * 3 + k] = (int16_t)gf_fcvtzs(gf_fmax_a(gf_fmin_a(std::nearbyint(ic), 32767.0f), -32768.0f));
        }
    }
}

// ------------------------------------------------------------------------------------------- RAISR
namespace {

float sinf_cr(float x) { return (float)std::sin((double)x); }

void kernel_table(const Gf63LibConsts& k, int n_in, int n_out, float scale, float sharp, int* S_out,
                  std::vector<int>& base_out, std::vector<int>& w_out) {
    const float us = k.rs_unit / scale;
    const int inv = (int)std::rint(us);
    const float sm = std::fmin(scale, k.r_one);
    const float lob = k.rs_lobes / sm;
    const int S = (int)std::ceil(lob + k.r_one);
    const int n = 2 * S + 1;
    base_out.resize(n_out);
    w_out.resize((size_t)n_out * n);
    const int lo_b = S, hi_b = n_in - S - 1;
    std::vector<float> raw(n + 2), nrm(n + 2);
    const float s16f = (sharp + sharp) + k.r_one, s7 = -sharp;
    for (int x = 0; x < n_out; x++) {
        const int c = (2 * x + 1) * inv;
        int base = (c - 0x8000) >> 16;
        base = std::max(std::min(base, hi_b), lo_b);
        const int half = c >> 1;
        for (int tt = -S - 1; tt <= S + 1; tt++) {
            const int j = base + tt;
            const int d = ((j << 15) | 0x4000) - half;
            const float v = sm * (float)d;
            const float x1 = v * k.rs_unit_px;
            float a = sinf_cr(v * k.rs_pi_unit);
            a = (std::fabs(x1) < k.rs_eps) ? k.r_one : a / x1;
            const float x3 = v * k.rs_third_unit;
            float b = sinf_cr(v * k.rs_pi3_unit);
            b = (std::fabs(x3) < k.rs_eps) ? k.r_one : b / x3;
            raw[tt + S + 1] = (v >= k.rs_nlim && v <= k.rs_lim) ? a * b : 0.f;
        }
        const float* core = &raw[1];
        float s;
        if (n >= 8) {
            const int nv = n & ~7;
            float a0[4] = {0, 0, 0, 0}, a1[4] = {0, 0, 0, 0};
            for (int i = 0; i < nv; i += 8)
                for (int l = 0; l < 4; l++) { a0[l] = a0[l] + core[i + l]; a1[l] = a1[l] + core[i + 4 + l]; }
            float v4[4];
            for (int l = 0; l < 4; l++) v4[l] = a1[l] + a0[l];
            const float e0 = v4[0] + v4[2], e1 = v4[1] + v4[3];
            s = e0 + e1;
            for (int i = nv; i < n; i++) s = s + core[i];
        } else {
            s = 0.f;
            for (int i = 0; i < n; i++) s = s + core[i];
        }
        for (int i = 0; i < n + 2; i++) nrm[i] = raw[i] / s;
        int* row = &w_out[(size_t)x * n];
        int64_t tot = 0;
        for (int i = 0; i < n; i++) {
            const float c1 = s16f * nrm[i + 1];
            const float wv = gf_fma(nrm[i + 2], s7, gf_fma(nrm[i], s7, c1));
            const float wq = wv * k.rs_q;
            row[i] = (int32_t)std::rint(wq);
            tot += row[i];
        }
        row[S] += (int32_t)((int64_t)(1 << 20) - tot);
        base_out[x] = base - S;
    }
    *S_out = S;
}

void resize_coords(int n_out, int n_in, std::vector<int>& t) {
    const int num = (n_out >> 1) + n_in * 65536;
    const int s = num / n_out;
    t.assign((size_t)4 * n_out, 0);
    for (int x = 0; x < n_out; x++) {
        const int pos = x * s + (s >> 1);
        t[x] = std::min(std::max((pos - 0x8000) >> 16, 0), n_in - 1);
        t[n_out + x] = std::min(std::max((pos + 0x8000) >> 16, 0), n_in - 1);
        const int tt = (pos >> 8) & 0xff;
        t[2 * n_out + x] = tt ^ 0x7f;
        t[3 * n_out + x] = tt ^ 0x80;
    }
}

}  // namespace

bool gf63_raisr_tabs(const Gf63LibConsts& k, int iw, int ih, int ow, int oh, Gf63RaisrTabs& t) {
    if (iw < 1 || ih < 1 || ow != 2 * iw || oh != 2 * ih) return false;
    const float ab = k.r_angle_base / (float)(int16_t)k.r_num_angles;
    t.angle_off = (int)(ab + k.r_angle_base);
    // selection thresholds (raisr_select_filters)
    const float t0 = k.r_thr[0], t1 = k.r_thr[1], t2 = k.r_thr[2], t3 = k.r_thr[3];
    const float srng = t1 - t0;
    t.s_lo = (uint8_t)(int)gf_fma(srng, k.r_third, t0);
    t.s_hi = (uint8_t)(int)gf_fma(srng, k.r_two_thirds, t0);
    const float c0f = t2 * k.r_coh_full, csf = (t3 - t2) * k.r_coh_scale;
    const int c0 = (int)c0f, cs = (int)csf;
    t.c_lo = (uint8_t)(c0 + cs);
    t.c_hi = (uint8_t)(c0 + 2 * cs);
    // grain amplitudes (raisr_resample)
    const float scale = (float)ow / (float)iw;
    float s = (scale - 2.0f) * 0.5f;
    s = std::fmin(std::fmax(s, 0.f), 1.0f);
    const float k0s = k.r_grain_k0[0] * s, k1s = k.r_grain_k0[1] * s;
    const float p0 = k.r_grain_base[0] - k0s, p1 = k.r_grain_base[1] - k1s;
    const float cm = s * k.r_grain_c_mul;
    const float p2 = cm + k.r_grain_c_add;
    t.amp_f = (int)std::lround(p0 * k.r_grain_scale);
    t.amp_m = (int)std::lround(p1 * k.r_grain_scale);
    t.amp_c = (int)std::lround(p2 * k.r_grain_scale);
    // Lanczos (ResampleRgb, sharpen 0)
    int Sy = 0, Sx = 0;
    kernel_table(k, ih, oh, (float)oh / (float)ih, 0.0f, &Sy, t.ybase, t.yw);
    kernel_table(k, iw, ow, (float)ow / (float)iw, 0.0f, &Sx, t.xbase, t.xw);
    if (Sx != Sy) return false;
    t.n = 2 * Sx + 1;
    resize_coords(ow, iw, t.rsx);
    resize_coords(oh, ih, t.rsy);
    return true;
}
