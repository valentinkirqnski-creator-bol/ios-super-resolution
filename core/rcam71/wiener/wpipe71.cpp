// wpipe71.cpp - see wpipe71.h.  Our own code; the algorithm follows the HDR+ merge (Hasinoff et al. 2016, sec. 5)
// and the open-source Halide apps/fft recipe; the exact operation order was established by tracing the pipeline in
// the emulator (../SPEC.md).
#include "wpipe71.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstring>
#include <thread>

#include "wfft16.h"

namespace wiener71 {

static inline uint32_t f2u(float f) { uint32_t u; std::memcpy(&u, &f, 4); return u; }
static inline float u2f(uint32_t u) { float f; std::memcpy(&f, &u, 4); return f; }

// ARM ARM FPRecipEstimate (8-bit estimate), single precision, FZ = 0, RN.
float arm_frecpe(float x) {
    const uint32_t b = f2u(x), sign = b & 0x80000000u;
    int exp = (int)((b >> 23) & 0xff);
    uint64_t frac = b & 0x7fffffu;
    if (exp == 0xff) {
        if (frac) return u2f(b | 0x400000u);   // quiet NaN
        return u2f(sign);                      // +-inf -> +-0
    }
    if (exp == 0 && frac == 0) return u2f(sign | 0x7f800000u);
    // |x| < 2^-128: overflow to infinity (RN)
    if ((b & 0x7fffffffu) < 0x00200000u) return u2f(sign | 0x7f800000u);
    // 52-bit fraction as in the double-precision formulation
    uint64_t fr = frac << 29;
    if (exp == 0) {
        if (((fr >> 51) & 1) == 0) {
            exp = -1;
            fr = (fr << 2) & ((1ull << 52) - 1);
        } else {
            fr = (fr << 1) & ((1ull << 52) - 1);
        }
    }
    const uint32_t scaled = 256u | (uint32_t)((fr >> 44) & 0xff);
    int rexp = 253 - exp;
    // RecipEstimate
    const uint32_t a = scaled * 2 + 1, bq = (1u << 19) / a, est = (bq + 1) >> 1;   // 256..511
    uint64_t rfr = (uint64_t)(est & 0xff) << 44;
    if (rexp == 0) {
        rfr = (1ull << 51) | (rfr >> 1);
    } else if (rexp == -1) {
        rfr = (1ull << 50) | (rfr >> 2);
        rexp = 0;
    }
    return u2f(sign | ((uint32_t)(rexp & 0xff) << 23) | (uint32_t)(rfr >> 29));
}

// FPRecipStepFused: 2 - a * b, fused; (inf, 0) -> 2
float arm_frecps(float a, float b) {
    if ((std::isinf(a) && b == 0.0f) || (a == 0.0f && std::isinf(b))) return 2.0f;
    return std::fmaf(-a, b, 2.0f);
}

// Halide's float log (polynomial; the pipeline uses it for the bit shift log2(0x10000 / (white + 1)))
static float halide_log(float x) {
    const uint32_t bits = f2u(x);
    uint32_t m = bits & 0x807fffffu;
    const uint32_t b22 = (m >> 22) & 1u;
    const uint32_t e0 = 127u - b22;
    m = (m & ~(0x7fu << 23)) | ((e0 & 0x7fu) << 23);
    const float s2 = u2f(m) + -1.0f;
    const float s6 = s2 * s2;
    float p = std::fmaf(s6, u2f(0x3d5162f5u), u2f(0x3e19502fu));
    float q = std::fmaf(s6, u2f(0xbdf18a20u), u2f(0xbe2caabcu));
    p = std::fmaf(s6, p, u2f(0x3e4c9a1fu));
    q = std::fmaf(s6, q, u2f(0xbe7fe8f6u));
    p = std::fmaf(s6, p, u2f(0x3eaaaacdu));
    q = std::fmaf(s6, q, u2f(0xbf000012u));
    p = s6 * p;
    float r = std::fmaf(p, s2, s2);
    r = std::fmaf(s6, q, r);
    const int e = (int)((int32_t)bits >> 23) - (int)e0;
    return std::fmaf((float)e, u2f(0x3f317218u), r);
}

static int pipeline_shift(int white) {
    // floor division of 0x10000 by (white + 1), clamped to >= 1 for the log
    const int d = white + 1;
    int q = 0x10000 / d;
    if ((0x10000 % d != 0) && ((0x10000 < 0) != (d < 0))) q -= 1;
    const int qc = q > 1 ? q : 1;
    float l;
    if (q < 0) l = NAN;
    else if (q < 1) l = -INFINITY;
    else l = halide_log((float)qc);
    const float v = l * u2f(0x3fb8aa3bu);
    if (std::isnan(v)) return 0;
    const double fl = std::floor((double)v);
    const int32_t s = fl < -2147483648.0 ? INT32_MIN : (fl > 2147483647.0 ? INT32_MAX : (int32_t)fl);
    return (int)(uint16_t)s;   // stored as a halfword
}

static inline int mirror(int i, int n) {
    if (i < 0) i = -1 - i;
    if (i >= n) i = 2 * n - 1 - i;
    return std::min(std::max(i, 0), n - 1);
}

static inline uint16_t fcvtzu16(float v) {
    // FCVTZU (to u32, saturating; NaN -> 0) then XTN to 16 bits
    uint32_t u;
    if (std::isnan(v) || v <= 0.0f) u = 0;
    else if (v >= 4294967296.0f) u = 0xffffffffu;
    else u = (uint32_t)v;
    return (uint16_t)u;
}

struct Pre {
    int N = 0, shift = 0, PW = 0, PH = 0, OW = 0, OH = 0;
    float P = 1, maxg = 1, m1 = 0, m2 = 0;
    std::vector<float> gn;
    std::vector<int32_t> bo;                // [c][f]
    std::vector<uint16_t> w2;               // [f][8][16]
    Twiddle16 Wg;
    float g0 = 1, dc_add = 0, N256 = 0;
};

static inline uint16_t window_px(uint16_t v, int32_t bo, uint16_t w, int shift) {
    const uint32_t t = (uint32_t)bo + (uint32_t)(uint16_t)((uint32_t)v << shift);
    const uint32_t p = t * (uint32_t)w;
    return (uint16_t)((p + 0x8000u) >> 16);
}

static void tile(const PipeArgs &a, const Pre &pr, int tx, int ty, uint16_t *out, PipeDebug *dbg) {
    const int N = pr.N;
    const bool rec = dbg && dbg->enable && dbg->tx == tx && dbg->ty == ty;
    const int ntx = a.tiles_x, nty = a.tiles_y;
    // windowed base, all channels
    uint16_t wb[4][16][16];
    float sumsq[4];
    for (int c = 0; c < 4; c++) {
        const int cy = c >> 1, cx = c & 1;
        for (int y = 0; y < 16; y++) {
            const int py = mirror(ty * 8 + a.plane_oy + y, pr.PH);
            const uint16_t *row = a.frames[0] + (size_t)(2 * py + cy) * a.stride;
            const uint16_t *w2 = &pr.w2[((size_t)0 * 8 + (y < 8 ? y : 15 - y)) * 16];
            for (int x = 0; x < 16; x++) {
                const int px = mirror(tx * 8 + a.plane_ox + x, pr.PW);
                wb[c][y][x] = window_px(row[2 * px + cx], pr.bo[c * N + 0], w2[x], pr.shift);
            }
        }
        float col[16];
        for (int x = 0; x < 16; x++) {
            float s = (float)((uint32_t)wb[c][1][x] * wb[c][1][x]);
            for (int y = 2; y < 16; y++) s = s + (float)((uint32_t)wb[c][y][x] * wb[c][y][x]);
            col[x] = (float)((uint32_t)wb[c][0][x] * wb[c][0][x]) + s;
        }
        float s = col[0];
        for (int x = 1; x < 16; x++) s = s + col[x];
        sumsq[c] = 0.0f + s;
    }
    // signal level per channel (base frame)
    float level[4];
    const float den_l = pr.m2 * ((pr.P * pr.gn[0]) * 16.0f);
    for (int c = 0; c < 4; c++) level[c] = std::max(std::sqrt(sumsq[c]) / den_l - a.black[c] / a.burst_gains[0], 0.0f);
    // mismatch per alternate frame (channel independent)
    std::vector<float> tmis(N, 0.0f);
    const float thr_den = std::max(a.mismatch_hi - a.mismatch_lo, 1e-6f);
    const size_t fstride = (size_t)3 * nty * ntx;
    for (int f = 1; f < N; f++) {
        float acc = 0.0f;
        for (int c = 0; c < 4; c++)
            acc = std::fmaf(a.noise_var_scale,
                            std::max(std::fmaf(a.shot_noise[c * N + f], level[c], a.read_noise[c * N + f]), 0.0f), acc);
        const float d = a.alignment[f * fstride + (size_t)2 * nty * ntx + (size_t)ty * ntx + tx];
        const float d2 = d * d;
        const float r = d2 / std::max(d2 + acc / a.gain, 1e-6f);
        tmis[f] = std::max(std::min((r - a.mismatch_lo) / thr_den, 1.0f), 0.0f);
    }
    std::vector<float> var(N), psd(N), cf(N), mf(N);
    Cx T0[9][16], Tf[9][16], acc[9][16];
    float fin[16][16];
    for (int c = 0; c < 4; c++) {
        const int cy = c >> 1, cx = c & 1;
        const float tt = pr.m1 * pr.P;
        for (int f = 0; f < N; f++) {
            const float t = pr.gn[f] * tt;
            var[f] = (t * t) * std::max(std::fmaf(a.shot_noise[c * N + f], level[c], a.read_noise[c * N + f]), 0.0f);
            psd[f] = var[f] * 256.0f;
        }
        for (int f = 1; f < N; f++) {
            const float strength = std::fmaf(a.min_temporal_strength - a.temporal_strength, tmis[f], a.temporal_strength);
            cf[f] = std::fmaf(strength, psd[0] + psd[f], 1e-6f);
            mf[f] = std::fmaf(a.merge_factor_min_temporal - a.merge_factor, tmis[f], a.merge_factor);
        }
        float s22 = 0.0f, smf = 0.0f;
        for (int f = 1; f < N; f++) s22 = std::fmaf(mf[f], mf[f] * psd[f], s22);
        for (int f = 1; f < N; f++) smf = smf + mf[f];
        const float nm = (float)N - smf;
        const float psd_sp = std::fmaf(a.spatial_strength, std::fmaf(nm, nm * psd[0], s22), 1e-6f);

        float in[16][16];
        for (int y = 0; y < 16; y++)
            for (int x = 0; x < 16; x++) in[y][x] = (float)wb[c][y][x];
        r2c16(in, T0);
        if (rec) {
            dbg->level[c] = level[c];
            dbg->psd_sp[c] = psd_sp;
            for (int y = 0; y < 16; y++)
                for (int x = 0; x < 16; x++) dbg->win_base.push_back(wb[c][y][x]);
            for (int k = 0; k < 9; k++)
                for (int n = 0; n < 16; n++) { dbg->dft_base.push_back(T0[k][n].re); dbg->dft_base.push_back(T0[k][n].im); }
            for (int f = 0; f < N; f++) { dbg->var.push_back(var[f]); dbg->cf.push_back(cf[f]); dbg->mf.push_back(mf[f]); }
        }
        for (int k = 0; k < 9; k++)
            for (int n = 0; n < 16; n++) acc[k][n] = T0[k][n];
        for (int f = 1; f < N; f++) {
            const int ax = (int)std::nearbyint(a.alignment[f * fstride + (size_t)ty * ntx + tx]);
            const int ay = (int)std::nearbyint(a.alignment[f * fstride + (size_t)nty * ntx + (size_t)ty * ntx + tx]);
            const int pxo = tx * 8 + ax + a.plane_ox, pyo = ty * 8 + ay + a.plane_oy;
            for (int y = 0; y < 16; y++) {
                const int py = mirror(pyo + y, pr.PH);
                const uint16_t *row = a.frames[f] + (size_t)(2 * py + cy) * a.stride;
                const uint16_t *w2 = &pr.w2[((size_t)f * 8 + (y < 8 ? y : 15 - y)) * 16];
                for (int x = 0; x < 16; x++) {
                    const int px = mirror(pxo + x, pr.PW);
                    const uint16_t v = window_px(row[2 * px + cx], pr.bo[c * N + f], w2[x], pr.shift);
                    in[y][x] = (float)v;
                    if (rec) dbg->win_alt.push_back(v);
                }
            }
            r2c16(in, Tf, 0, 2);   // the alternate-frame transform contracts im of pass 2 as fma(xr, wi, xi * wr)
            if (rec)
                for (int k = 0; k < 9; k++)
                    for (int n = 0; n < 16; n++) { dbg->dft_alt.push_back(Tf[k][n].re); dbg->dft_alt.push_back(Tf[k][n].im); }
            for (int k = 0; k < 9; k++)
                for (int n = 0; n < 16; n++) {
                    const float dr = T0[k][n].re - Tf[k][n].re, di = T0[k][n].im - Tf[k][n].im;
                    const float d2 = std::fmaf(dr, dr, di * di);
                    const float den = d2 + cf[f];
                    const float e = arm_frecpe(den);
                    const float w = e * (arm_frecps(e, den) * d2);
                    acc[k][n].re = acc[k][n].re + std::fmaf(w, dr, Tf[k][n].re);
                    acc[k][n].im = acc[k][n].im + std::fmaf(w, di, Tf[k][n].im);
                }
        }
        acc[0][0].re = acc[0][0].re + pr.dc_add;
        if (rec)
            for (int k = 0; k < 9; k++)
                for (int n = 0; n < 16; n++) { dbg->filtered.push_back(acc[k][n].re); dbg->filtered.push_back(acc[k][n].im); }
        Cx F[9][16];
        for (int k = 0; k < 9; k++)
            for (int n = 0; n < 16; n++) {
                const float ar = acc[k][n].re, ai = acc[k][n].im;
                const float m2v = std::fmaf(ar, ar, ai * ai);
                const float den = m2v + psd_sp;
                const float e = arm_frecpe(den);
                const float w = e * (arm_frecps(e, den) * m2v);
                F[k][n] = {ar * w, ai * w};
            }
        F[0][0] = acc[0][0];   // the DC bin (carrying the +0.5 output offset) is not filtered spatially
        if (rec)
            for (int k = 0; k < 9; k++)
                for (int n = 0; n < 16; n++) { dbg->spatial.push_back(F[k][n].re); dbg->spatial.push_back(F[k][n].im); }
        std::vector<Cx> cdbg;
        if (rec) g_c2r_dbg = &cdbg;
        c2r16(F, fin, pr.Wg, pr.g0, 2, 2);
        g_c2r_dbg = nullptr;
        if (rec) for (auto &v : cdbg) { dbg->c2r.push_back(v.re); dbg->c2r.push_back(v.im); }
        if (rec)
            for (int y = 0; y < 16; y++)
                for (int x = 0; x < 16; x++) dbg->out.push_back(fin[y][x]);
        uint16_t *op = out + (size_t)c * pr.OW * pr.OH;
        for (int y = 0; y < 16; y++) {
            uint16_t *orow = op + (size_t)(ty * 8 + y) * pr.OW + tx * 8;
            for (int x = 0; x < 16; x++) orow[x] = (uint16_t)(orow[x] + fcvtzu16(fin[y][x]));
        }
    }
}

bool run_wiener_pipeline(const PipeArgs &a, std::vector<uint16_t> &out, PipeDebug *dbg) {
    Pre pr;
    pr.N = (int)a.frames.size();
    const int N = pr.N;
    if (N < 1 || a.tiles_x < 1 || a.tiles_y < 1 || (int)a.burst_gains.size() != N) return false;
    if ((int)a.shot_noise.size() != 4 * N || (int)a.read_noise.size() != 4 * N) return false;
    if (a.alignment.size() != (size_t)N * 3 * a.tiles_x * a.tiles_y) return false;
    pr.PW = a.width / 2;
    pr.PH = a.height / 2;
    pr.OW = a.tiles_x * 8 + 8;
    pr.OH = a.tiles_y * 8 + 8;
    pr.shift = pipeline_shift(a.white_level);
    pr.P = (float)(1 << pr.shift);
    float mg = -INFINITY;
    for (int f = 0; f < N; f++) mg = std::max(mg, a.burst_gains[f]);
    pr.maxg = mg;
    pr.gn.resize(N);
    for (int f = 0; f < N; f++) pr.gn[f] = a.burst_gains[f] / mg;
    // black offset [c][f] = rint(black[c] * fma(1 / g, 2^k, -2^k))
    pr.bo.resize(4 * N);
    for (int c = 0; c < 4; c++)
        for (int f = 0; f < N; f++) {
            const float r = 1.0f / a.burst_gains[f];
            const float v = std::nearbyint(a.black[c] * std::fmaf(r, pr.P, -pr.P));
            pr.bo[c * N + f] = (std::isnan(v) ? 0 : (v >= 2147483648.0f ? INT32_MAX : (v < -2147483648.0f ? INT32_MIN : (int32_t)v)));
        }
    // window weights in Q16 per frame (rows 0..7; rows 8..15 mirror)
    pr.w2.resize((size_t)N * 8 * 16);
    for (int f = 0; f < N; f++)
        for (int y = 0; y < 8; y++)
            for (int x = 0; x < 16; x++) {
                float v = std::nearbyint(((a.window[x] * a.window[y]) * pr.gn[f]) * 65536.0f);
                v = std::max(std::min(v, 65535.0f), 0.0f);
                pr.w2[((size_t)f * 8 + y) * 16 + x] = (uint16_t)(uint32_t)v;
            }
    // window mean and rms
    {
        float s1 = 0.0f, s2 = 0.0f;
        for (int y = 0; y < 16; y++)
            for (int x = 0; x < 16; x++) {
                s1 = std::fmaf(a.window[x], a.window[y], s1);
                const float p = a.window[x] * a.window[y];
                s2 = std::fmaf(p, p, s2);
            }
        pr.m1 = s1 * 0.00390625f;
        pr.m2 = std::sqrt(s2 * 0.00390625f);
    }
    pr.N256 = (float)(N * 256);
    {
        Twiddle16 t;
        t.make(+1, 1.0f, false);
        const float mgg = mg * a.gain;
        for (int n = 0; n < 10; n++) {
            pr.Wg.re[n] = ((mgg * t.re[n]) / pr.P) / pr.N256;
            pr.Wg.im[n] = ((mgg * t.im[n]) / pr.P) / pr.N256;
        }
        pr.g0 = mg * ((a.gain / pr.P) / pr.N256);
        pr.dc_add = (pr.N256 * 0.5f) / (a.gain / pr.P);
    }
    if (dbg) {
        dbg->shift = pr.shift;
        dbg->m1 = pr.m1;
        dbg->m2 = pr.m2;
    }
    out.assign((size_t)4 * pr.OW * pr.OH, 0);
    // two passes over tile rows (even, odd) so concurrently processed rows never overlap
    int nth = a.threads > 0 ? a.threads : (int)std::thread::hardware_concurrency();
    if (nth < 1) nth = 1;
    for (int pass = 0; pass < 2; pass++) {
        std::vector<int> rows;
        for (int ty = pass; ty < a.tiles_y; ty += 2) rows.push_back(ty);
        std::atomic<int> next(0);
        auto work = [&]() {
            for (;;) {
                const int i = next.fetch_add(1);
                if (i >= (int)rows.size()) break;
                for (int tx = 0; tx < a.tiles_x; tx++) tile(a, pr, tx, rows[i], out.data(), dbg);
            }
        };
        std::vector<std::thread> th;
        const int n = std::min(nth, (int)rows.size());
        for (int k = 1; k < n; k++) th.emplace_back(work);
        work();
        for (auto &t : th) t.join();
    }
    return true;
}

}  // namespace wiener71
