// resolve71.cpp - see resolve71.h. Our own C++: the integer demosaic is the FuzeFrame reproduction of RCam 7.1's
// resolve demosaic (core/rcam71/mfm/cpu/resolve71.cpp there), reading this app's merge instead of RCam's texture.
#include "resolve71.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <thread>
#include <vector>

namespace rcam71 {
namespace {

// ------------------------------------------------------------------------------------------------ helpers
inline int32_t wrap16(int32_t v) { return (int32_t)(int16_t)(uint16_t)(uint32_t)v; }
inline int32_t sat16(int32_t v) { return std::min(32767, std::max(-32768, v)); }
inline int32_t avg_up(int32_t a, int32_t b) { return (a + b + 1) >> 1; }    // rounding halving add
inline int32_t avg_dn(int32_t a, int32_t b) { return (a + b) >> 1; }        // truncating halving add
inline uint32_t absdiff16(int32_t a, int32_t b) { return (uint32_t)std::abs(a - b) & 0xFFFFu; }
inline int clz16(uint32_t v) {
    v &= 0xFFFFu;
    return v ? __builtin_clz(v) - 16 : 16;
}
inline int clz32(uint32_t v) { return v ? __builtin_clz(v) : 32; }
// shift of a 16-bit lane by the signed low byte of `amount`: left if positive, arithmetic right if negative;
// 16 or more to the left gives 0, 16 or more to the right gives the sign.
inline int32_t shift16(int32_t x, int32_t amount) {
    x = wrap16(x);
    int s = (int8_t)(uint8_t)(uint32_t)amount;
    if (s >= 0) return s >= 16 ? 0 : wrap16((int32_t)((uint32_t)(uint16_t)x << s));
    s = -s;
    return s >= 16 ? (x < 0 ? -1 : 0) : (x >> s);
}
// ARM float min / max: a NaN operand gives NaN.
inline float arm_min(float a, float b) {
    if (std::isnan(a) || std::isnan(b)) return NAN;
    return a < b ? a : b;
}
inline float arm_max(float a, float b) {
    if (std::isnan(a) || std::isnan(b)) return NAN;
    return a > b ? a : b;
}
// float -> int16 mosaic value: round to nearest even, clamp, NaN -> 0
inline int32_t to_dn16(float f) {
    float r = std::nearbyint(f);
    if (std::isnan(r)) return 0;
    r = std::min(r, 32767.0f);
    r = std::max(r, -32768.0f);
    return (int32_t)r;
}

enum { SITE_R = 0, SITE_G = 1, SITE_B = 2 };
inline int site_of(int y, int x) {
    const bool yo = (y & 1) != 0, xo = (x & 1) != 0;
    return (!yo && !xo) ? SITE_R : ((yo && xo) ? SITE_B : SITE_G);
}

// "half-step log2" of a non-negative 16-bit value: 2 * floor(log2 v) + the bit just below the leading one
// (written as 30 - 2*clz + next bit); 0 gives -2.
inline int32_t half_log2(int32_t v) {
    const int c = clz16((uint32_t)v);
    const int32_t next = shift16(v, c - 14) & 1;
    return 30 - 2 * c + next;
}

// Colour-difference correction shared by every interpolation: `est` is a directional estimate of the wanted
// channel, `ref_est` the same estimate made on the reference channel and `ref` the reference value at the
// pixel. The reference residual (ref - ref_est) is added, attenuated by the ratio of the estimate to the
// largest of the values involved, in half-octave steps (a factor 1.5 for the odd half step).
inline int32_t residual_correct(int32_t est, int32_t ref_est, int32_t ref) {
    // 7.1: the attenuation is half the log2 ratio of the squares (floor log2 of 32-bit squares, -1 for 0),
    // with no 1.5 step and no -15 cap (8.4 uses half-step logs of the values)
    const int32_t top = std::max(std::max(std::max(ref_est, ref), est), 0);
    const int32_t e = std::max(est, 0);
    const int32_t lt = top > 0 ? 31 - __builtin_clz((uint32_t)(top * top)) : -1;
    const int32_t le = e > 0 ? 31 - __builtin_clz((uint32_t)(e * e)) : -1;
    const int32_t k = wrap16(lt - le) >> 1;
    const int32_t t = shift16(sat16(ref - ref_est), -k);
    return sat16(est + t);
}

// Weighted pick between two sides by their reference distances d1, d2 (already halved): start from the
// closer side and move toward the other by 2^-(log2 ratio of min to sum).
inline int32_t side_weight_shift(uint32_t d1, uint32_t d2) {
    return clz16((d1 + d2) & 0xFFFFu) - clz16(std::min(d1, d2));
}
inline int32_t toward(int32_t nearv, int32_t farv, int32_t shift) { return wrap16(nearv + shift16(wrap16(farv - nearv), shift)); }

// Interpolate a colour at a pixel from two opposite neighbours (first, second) with colour values c1, c2 and
// reference (green) values g1, g2; `ref` is the reference value at the pixel.
inline int32_t pair_estimate(int32_t ref, int32_t c1, int32_t c2, int32_t g1, int32_t g2) {
    const uint32_t d1 = absdiff16(ref, g1) >> 1, d2 = absdiff16(ref, g2) >> 1;
    const bool second_closer = d1 > d2;
    const int32_t cn = second_closer ? c2 : c1, cf = second_closer ? c1 : c2;
    const int32_t gn = second_closer ? g2 : g1, gf = second_closer ? g1 : g2;
    const int32_t s = side_weight_shift(d1, d2);
    return residual_correct(toward(cn, cf, s), toward(gn, gf, s), ref);
}

// Blend of two directional estimates by squared gradients: base = estimate of the smoother direction,
// plus the difference to the other one scaled by about min(q) / (q1 + q2).
inline int32_t gradient_mix(int32_t est1, uint32_t grad1, int32_t est2, uint32_t grad2) {
    const uint32_t q1 = (grad1 * grad1) >> 1, q2 = (grad2 * grad2) >> 1;
    const bool two_rougher = q2 > q1;
    const int32_t base = two_rougher ? est1 : est2, other = two_rougher ? est2 : est1;
    int32_t s = wrap16(clz32(q1 + q2) - clz32(std::min(q1, q2)));
    s = std::max(std::min(s, 15), -15);
    return wrap16(base + shift16(wrap16(other - base), s));
}

// ------------------------------------------------------------------------------------------------ strip worker
struct Plane {
    int y0 = 0, x0 = 0, rows = 0, cols = 0;
    std::vector<int32_t> v;
    void init(int yy, int xx, int r, int c) { y0 = yy; x0 = xx; rows = r; cols = c; v.assign((size_t)r * c, 0); }
    int32_t& at(int y, int x) { return v[(size_t)(y - y0) * cols + (x - x0)]; }
    int32_t operator()(int y, int x) const {  // clamped read (only the never-output border is affected)
        const int r = std::min(std::max(y - y0, 0), rows - 1), c = std::min(std::max(x - x0, 0), cols - 1);
        return v[(size_t)r * cols + c];
    }
};


struct Job {
    const float* rgbf = nullptr;      // float RGB (0..1), or
    const uint16_t* rgb16 = nullptr;  // 16-bit RGB rows
    int W = 0, H = 0;
    float mul[3] = {1, 1, 1};         // value -> integer scale, per channel
    uint32_t keep = 0;                // 16-bit green weight
    // noise constants of the two green phases: [0] = G on R rows, [1] = G on B rows
    int32_t read_i[2] = {0, 0};       // rint(4 * max(read_noise, 0)), int32 saturating
    int32_t shot_i[2] = {0, 0};       // int16 clamp(rint(1024 * max(shot_noise, 0)))
    float load(int y, int x, int c) const {
        const size_t i = ((size_t)y * (size_t)W + (size_t)x) * 3 + (size_t)c;
        return (rgbf ? rgbf[i] : (float)rgb16[i]) * mul[c];
    }
};

inline int32_t sat_add32(int32_t a, int32_t b) {
    const int64_t s = (int64_t)a + b;
    return (int32_t)std::min<int64_t>(INT32_MAX, std::max<int64_t>(INT32_MIN, s));
}
// half-step log2 of a 32-bit value: 2*floor(log2 v) + the bit just below the leading one; v <= 0 gives -1
inline int32_t half_log2_32(int32_t v) {
    if (v <= 0) return -1;
    const int p = 31 - __builtin_clz((uint32_t)v);
    const int next = p >= 1 ? (int)(((uint32_t)v >> (p - 1)) & 1u) : 0;
    return 2 * p + next;
}

inline uint32_t green_weight(float keep) {
    float w = keep * 65536.0f;
    w = arm_min(w, 65535.0f);
    w = arm_max(w, 0.0f);
    if (std::isnan(w)) return 0;
    return (uint32_t)(int32_t)w;  // truncation
}

// Computes the int16 demosaic (R, G, B) of rows [ys, ye) into dem (3 values per pixel, row stride drs).

void demosaic_strip(const Job& k, int ys, int ye, int16_t* dem, ptrdiff_t drs) {
    const int P = 8;
    const int Y0 = ys - P, NR = (ye - ys) + 2 * P, X0 = -P, NC = k.W + 2 * P;
    Plane M, G;
    M.init(Y0, X0, NR, NC);
    G.init(Y0, X0, NR, NC);
    // 1. mosaic (RGGB at (0, 0)): each pixel keeps its own colour; reads clamp to the image
    for (int y = Y0; y < Y0 + NR; ++y) {
        const int yi = std::min(std::max(y, 0), k.H - 1);
        for (int x = X0; x < X0 + NC; ++x) {
            const int xi = std::min(std::max(x, 0), k.W - 1);
            M.at(y, x) = to_dn16(k.load(yi, xi, site_of(y, x)));
        }
    }
    // 2. greens at G sites: blend of the own value and avg(own, 4 diagonal greens), 16-bit weight
    for (int y = Y0; y < Y0 + NR; ++y)
        for (int x = X0; x < X0 + NC; ++x) {
            if (site_of(y, x) != SITE_G) {
                G.at(y, x) = M(y, x);
                continue;
            }
            const int32_t c = M(y, x);
            const int32_t sum = 4 * c + M(y - 1, x - 1) + M(y - 1, x + 1) + M(y + 1, x - 1) + M(y + 1, x + 1);
            const uint32_t avg_u = ((uint32_t)wrap16((sum + 4) >> 3) & 0xFFFFu) ^ 0x8000u;
            const uint32_t own_u = ((uint32_t)c & 0xFFFFu) ^ 0x8000u;
            const uint32_t t = k.keep * own_u + (65535u - k.keep) * avg_u + 32768u;
            const int32_t L = wrap16((int32_t)(((t + (t >> 16)) >> 16) ^ 0x8000u));
            // 7.1: pull back toward the raw green by d^2 / (d^2 + noise variance), in half-octave steps
            const int ph = (y & 1);  // 0: G on an R row, 1: G on a B row (output grid is RGGB)
            const int32_t diff = wrap16(c - L);
            const int32_t var = sat_add32((std::max(L, 0) * k.shot_i[ph]) >> 8, k.read_i[ph]);
            const int32_t d2 = diff * diff;
            const int32_t tot = sat_add32(d2, var);
            int32_t sh = wrap16(half_log2_32(tot) - half_log2_32(d2)) >> 1;
            sh = std::min(sh, 15);
            G.at(y, x) = wrap16(L + shift16(diff, -sh));
        }
    // 3. green at R and B sites (C = own colour). The G plane still holds the raw colour at R/B sites, but only
    //    green positions are read below; results go to a separate plane and are merged afterwards.
    Plane Gx;
    Gx.init(Y0, X0, NR, NC);
    for (int y = Y0; y < Y0 + NR; ++y)
        for (int x = X0; x < X0 + NC; ++x) {
            if (site_of(y, x) == SITE_G) continue;
            const int32_t C = M(y, x);
            const int32_t Cw = M(y, x - 2), Ce = M(y, x + 2), Cn = M(y - 2, x), Cs = M(y + 2, x);
            const int32_t Wg = G(y, x - 1), Eg = G(y, x + 1), Ng = G(y - 1, x), Sg = G(y + 1, x);
            const int32_t Xnw = M(y - 1, x - 1), Xne = M(y - 1, x + 1), Xsw = M(y + 1, x - 1), Xse = M(y + 1, x + 1);
            const int32_t Gl_n = G(y - 1, x - 2), Gr_n = G(y - 1, x + 2), Gl_s = G(y + 1, x - 2), Gr_s = G(y + 1, x + 2);
            const int32_t Gt_w = G(y - 2, x - 1), Gt_e = G(y - 2, x + 1), Gb_w = G(y + 2, x - 1), Gb_e = G(y + 2, x + 1);
            // horizontal: centre mix and one-sided mixes, the side whose mix is closer to the centre mix leads
            const int32_t mid_h = avg_up(avg_up(Wg, Eg), C);
            const int32_t east = avg_up(avg_up(C, Ce), Eg), west = avg_up(avg_up(Cw, C), Wg);
            const uint32_t dE = absdiff16(mid_h, east) >> 1, dW = absdiff16(mid_h, west) >> 1;
            const bool h_east = dW > dE;
            const int32_t sh_h = side_weight_shift(dW, dE);
            const int32_t g_h = toward(h_east ? Eg : Wg, h_east ? Wg : Eg, sh_h);
            const int32_t r_h = toward(h_east ? east : west, h_east ? west : east, sh_h);
            // vertical
            const int32_t mid_v = avg_up(avg_up(Ng, Sg), C);
            const int32_t south = avg_up(avg_up(C, Cs), Sg), north = avg_up(avg_up(Cn, C), Ng);
            const uint32_t dS = absdiff16(mid_v, south) >> 1, dN = absdiff16(mid_v, north) >> 1;
            const bool v_south = dN > dS;
            const int32_t sh_v = side_weight_shift(dN, dS);
            const int32_t g_v = toward(v_south ? Sg : Ng, v_south ? Ng : Sg, sh_v);
            const int32_t r_v = toward(v_south ? south : north, v_south ? north : south, sh_v);
            const int32_t H_est = residual_correct(g_h, r_h, mid_h);
            const int32_t V_est = residual_correct(g_v, r_v, mid_v);
            // gradients: across rows (top vs bottom) and across columns (left vs right) of a 5x5 mix
            const int32_t cen_h = avg_up(avg_up(Wg, Eg), C);
            const int32_t cen_v = avg_up(avg_up(Ng, Sg), C);
            const int32_t top = avg_up(avg_up(Xnw, Xne), Ng), bot = avg_up(avg_up(Xsw, Xse), Sg);
            const int32_t top2 = avg_up(avg_up(Gt_w, Gt_e), Cn), bot2 = avg_up(avg_up(Gb_w, Gb_e), Cs);
            const int32_t left = avg_up(avg_up(Xnw, Xsw), Wg), right = avg_up(avg_up(Xne, Xse), Eg);
            const int32_t left2 = avg_up(avg_up(Gl_n, Gl_s), Cw), right2 = avg_up(avg_up(Gr_n, Gr_s), Ce);
            const int32_t outer_tb = avg_up(top2, bot2);
            const int32_t outer_lr = avg_up(left2, right2);
            const int32_t up = avg_up(avg_up(avg_up(top2, cen_h), top), avg_up(avg_up(cen_h, bot2), bot));
            const int32_t across = avg_up(avg_up(avg_up(left2, cen_v), left), avg_up(avg_up(cen_v, right2), right));
            uint32_t grad_tb = ((absdiff16(top, bot) >> 1) + (absdiff16(cen_h, outer_tb) >> 2)) & 0xFFFFu;
            uint32_t grad_lr = ((absdiff16(left, right) >> 1) + (absdiff16(cen_v, outer_lr) >> 2)) & 0xFFFFu;
            const uint32_t fine_tb = (absdiff16(avg_up(avg_up(top, bot), cen_h), up) +
                                      absdiff16(cen_h, avg_up(top, bot))) & 0xFFFFu;
            const uint32_t fine_lr = (absdiff16(avg_up(avg_up(left, right), cen_v), across) +
                                      absdiff16(cen_v, avg_up(left, right))) & 0xFFFFu;
            grad_tb = (grad_tb + (fine_tb >> 3)) & 0xFFFFu;
            grad_lr = (grad_lr + (fine_lr >> 3)) & 0xFFFFu;
            // vertical estimate leads when the column gradient (left vs right) is the larger one
            Gx.at(y, x) = gradient_mix(V_est, grad_tb, H_est, grad_lr);
        }
    for (int y = Y0; y < Y0 + NR; ++y)
        for (int x = X0; x < X0 + NC; ++x)
            if (site_of(y, x) != SITE_G) G.at(y, x) = Gx(y, x);
    // 4. R and B at the other sites; R/B rows: own colour on the even/odd rows
    for (int y = ys; y < ye; ++y)
        for (int x = 0; x < k.W; ++x) {
            const int st = site_of(y, x);
            const int32_t g = G(y, x);
            int32_t out_rb[2];
            for (int ch = 0; ch < 2; ++ch) {  // 0: R, 1: B
                const int own = ch == 0 ? SITE_R : SITE_B;
                if (st == own) {
                    out_rb[ch] = M(y, x);
                    continue;
                }
                if (st == SITE_G) {
                    const bool own_row = ch == 0 ? ((y & 1) == 0) : ((y & 1) != 0);
                    if (own_row)
                        out_rb[ch] = pair_estimate(g, M(y, x - 1), M(y, x + 1), G(y, x - 1), G(y, x + 1));
                    else
                        out_rb[ch] = pair_estimate(g, M(y - 1, x), M(y + 1, x), G(y - 1, x), G(y + 1, x));
                    continue;
                }
                // the other colour's site: two diagonal estimates blended by raw colour gradients
                const int32_t c0 = M(y, x);
                const int32_t cnw = M(y - 1, x - 1), cse = M(y + 1, x + 1), csw = M(y + 1, x - 1), cne = M(y - 1, x + 1);
                const int32_t e1 = pair_estimate(g, cnw, cse, G(y - 1, x - 1), G(y + 1, x + 1));
                const int32_t e2 = pair_estimate(g, csw, cne, G(y + 1, x - 1), G(y - 1, x + 1));
                const uint32_t g1 = (absdiff16(c0, cnw) + absdiff16(c0, cse) + 1) >> 1;
                const uint32_t g2 = (absdiff16(c0, csw) + absdiff16(c0, cne) + 1) >> 1;
                out_rb[ch] = gradient_mix(e1, g1, e2, g2);
            }
            int16_t* o = dem + (ptrdiff_t)(y - ys) * drs + (ptrdiff_t)x * 3;
            o[0] = (int16_t)out_rb[0];
            o[1] = (int16_t)g;
            o[2] = (int16_t)out_rb[1];
        }
}

Job make_job(const ResolveParams& p) {
    Job k;
    k.keep = green_weight(p.green_imbalance);
    for (int i = 0; i < 2; ++i) {
        float r = arm_max(p.read_noise[i], 0.0f) * 4.0f;
        r = std::nearbyint(r);
        k.read_i[i] = std::isnan(r) ? 0 : (r >= 2147483648.0f ? INT32_MAX : (int32_t)std::max(r, -2147483648.0f));
        float q = arm_max(p.shot_noise[i], 0.0f) * 1024.0f;
        q = std::nearbyint(q);
        q = arm_min(q, 32767.0f);
        q = arm_max(q, -32768.0f);
        k.shot_i[i] = std::isnan(q) ? 0 : (int32_t)q;
    }
    return k;
}

template <class F>
void run_parallel(int n, int threads, F&& fn) {
    unsigned nt = threads > 0 ? (unsigned)threads : std::max(1u, std::thread::hardware_concurrency());
    nt = std::min<unsigned>(nt, (unsigned)std::max(n, 1));
    if (nt <= 1) {
        for (int i = 0; i < n; ++i) fn(i);
        return;
    }
    std::vector<std::thread> pool;
    for (unsigned t = 0; t < nt; ++t)
        pool.emplace_back([&, t]() {
            for (int i = (int)t; i < n; i += (int)nt) fn(i);
        });
    for (auto& th : pool) th.join();
}

constexpr int kStrip = 64;   // rows per work item
constexpr int kHalo = 8;     // rows of context the demosaic reads beyond its strip

}  // namespace

float resolve_green_curve(float snr) {
    if (snr <= kResolveGreenCurveX[0]) return kResolveGreenCurveY[0];
    if (kResolveGreenCurveX[1] <= snr) return kResolveGreenCurveY[1];
    const float f = (snr - kResolveGreenCurveX[0]) / (kResolveGreenCurveX[1] - kResolveGreenCurveX[0]);
    const float a = kResolveGreenCurveY[0] * (1.0f - f);
    const float b = kResolveGreenCurveY[1] * f;
    return b + a;
}

float resolve_blend(float n_eff) {
    const float range = kResolveBlendEnd - kResolveBlendStart;
    const float b = kResolveBlendEnd / range - range * n_eff;
    return std::min(std::max(b, 0.0f), 1.0f);
}

ResolveParams resolve_params(float snr, float green_S, float green_O) {
    ResolveParams p;
    p.green_imbalance = resolve_green_curve(snr);
    // the noise model at the integer scale: shot x scale, read x scale^2 (RCam's NoiseModel gain scaling)
    const float s = kResolveScale;
    for (int i = 0; i < 2; ++i) {
        p.shot_noise[i] = (float)((double)green_S * (double)s);
        p.read_noise[i] = (float)((double)green_O * (double)s * (double)s);
    }
    p.scale = s;
    return p;
}

float resolve_mean_signal_level(const float* bayer, int W, int H, int green_col_on_even_rows) {
    const int xs = (W / 8) & ~3, xe = (W * 7 / 8) & ~3;
    const int ys = (H / 8) & ~1, ye = (H * 7 / 8) & ~1;
    if (xe <= xs || ye <= ys) return 0.0f;
    double acc = 0.0;
    long long n = 0;
    for (int y = ys; y < ye; y += 8) {
        const float* row = bayer + (size_t)y * (size_t)W;
        for (int x = xs + (green_col_on_even_rows & 1); x < xe; x += 2) {
            acc += std::sqrt(std::max(row[x], 0.0f));
            ++n;
        }
    }
    if (!n) return 0.0f;
    const double m = acc / (double)n;
    return (float)(m * m);
}

float resolve_snr(float msl, float green_S, float green_O) {
    const float var = green_O + green_S * msl;
    return var > 0.0f ? msl / std::sqrt(var) : 0.0f;
}

void resolve_demosaic_rows(const float* rgb, int W, int H, int ys, int ye, const ResolveParams& p, int16_t* dem,
                           int threads) {
    if (W <= 0 || H <= 0 || ye <= ys) return;
    Job k = make_job(p);
    k.rgbf = rgb;
    k.W = W;
    k.H = H;
    for (int c = 0; c < 3; ++c) k.mul[c] = p.scale;
    const int n = (ye - ys + kStrip - 1) / kStrip;
    run_parallel(n, threads, [&](int i) {
        const int a = ys + i * kStrip, b = std::min(ye, a + kStrip);
        demosaic_strip(k, a, b, dem + (size_t)(a - ys) * (size_t)W * 3, (ptrdiff_t)W * 3);
    });
}

RowResolver::RowResolver(int W, int H, const ResolveParams& p, const float row_gains[3], NeffRow neff, Emit emit,
                         int threads)
    : W_(W), H_(H), threads_(threads), p_(p), neff_(std::move(neff)), emit_(std::move(emit)) {
    for (int c = 0; c < 3; ++c) {
        g_[c] = row_gains[c] > 0.0f ? row_gains[c] : 1.0f;
        ig_[c] = 1.0f / g_[c];
    }
}

bool RowResolver::push(const uint16_t* rows, int n) {
    if (!ok_ || n <= 0) return ok_;
    buf_.insert(buf_.end(), rows, rows + (size_t)n * (size_t)W_ * 3);
    in_ += n;
    if (in_ >= H_) return process(H_, true);
    return process(in_ - kHalo, false);
}

bool RowResolver::finish() {
    if (!ok_) return false;
    if (out_ < in_) return process(in_, true);
    return ok_;
}

// Resolves rows [out_, upto) and emits them. Needs rows up to upto + kHalo (or the image end when last).
bool RowResolver::process(int upto, bool last) {
    (void)last;
    upto = std::min(upto, in_);
    if (upto <= out_) return ok_;
    const auto t0 = std::chrono::steady_clock::now();
    const int nrows = upto - out_;
    const size_t rowlen = (size_t)W_ * 3;
    // demosaic window: rows [w0, w1) of the image, starting on an even row so the RGGB phase is the image's
    int w0 = std::max(0, out_ - kHalo);
    if (w0 & 1) --w0;
    w0 = std::max(w0, base_);
    const int w1 = std::min(in_, upto + kHalo);
    Job k = make_job(p_);
    k.rgb16 = buf_.data() + (size_t)(w0 - base_) * rowlen;
    k.W = W_;
    k.H = w1 - w0;
    for (int c = 0; c < 3; ++c) k.mul[c] = ig_[c] / 65535.0f * p_.scale;

    std::vector<uint16_t> out((size_t)nrows * rowlen);
    const int nstrips = (nrows + kStrip - 1) / kStrip;
    std::vector<long long> cnt(nstrips, 0);
    run_parallel(nstrips, threads_, [&](int si) {
        const int a = out_ + si * kStrip, b = std::min(upto, a + kStrip);
        std::vector<float> bl((size_t)(b - a) * (size_t)W_), ne((size_t)W_);
        bool any = false;
        for (int y = a; y < b; ++y) {
            neff_(y, ne.data());
            float* br = bl.data() + (size_t)(y - a) * (size_t)W_;
            for (int x = 0; x < W_; ++x) {
                br[x] = resolve_blend(ne[x]);
                any |= br[x] > 0.0f;
            }
        }
        const uint16_t* src = buf_.data() + (size_t)(a - base_) * rowlen;
        uint16_t* dst = out.data() + (size_t)(a - out_) * rowlen;
        std::memcpy(dst, src, (size_t)(b - a) * rowlen * sizeof(uint16_t));
        if (!any) return;
        std::vector<int16_t> dem((size_t)(b - a) * rowlen);
        demosaic_strip(k, a - w0, b - w0, dem.data(), (ptrdiff_t)rowlen);
        const float inv = 1.0f / p_.scale;
        long long nres = 0;
        for (int y = a; y < b; ++y) {
            const float* br = bl.data() + (size_t)(y - a) * (size_t)W_;
            const size_t ro = (size_t)(y - a) * rowlen;
            for (int x = 0; x < W_; ++x) {
                const float bw = br[x];
                if (!(bw > 0.0f)) continue;
                ++nres;
                for (int c = 0; c < 3; ++c) {
                    const size_t i = ro + (size_t)x * 3 + (size_t)c;
                    const float m = (float)src[i] * (1.0f / 65535.0f) * ig_[c];
                    const float d = (float)dem[i] * inv;
                    float v = m + bw * (d - m);
                    v = std::min(std::max(v * g_[c], 0.0f), 1.0f);
                    dst[i] = (uint16_t)(v * 65535.0f + 0.5f);
                }
            }
        }
        cnt[si] = nres;
    });
    for (long long c : cnt) resolved_ += c;
    total_ += (long long)nrows * W_;
    out_ = upto;
    // keep the rows the next window can still read (kHalo + 1 for the even start)
    const int keep_from = std::max(base_, out_ - kHalo - 1);
    if (keep_from > base_) {
        buf_.erase(buf_.begin(), buf_.begin() + (ptrdiff_t)((size_t)(keep_from - base_) * rowlen));
        base_ = keep_from;
    }
    ms_ += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    if (!emit_(out.data(), nrows)) ok_ = false;
    return ok_;
}

}  // namespace rcam71
