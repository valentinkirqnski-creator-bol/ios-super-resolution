// resolve71.cpp - see resolve71.h and SPEC.md. Our own C++; the demosaic is the 8.4 reproduction (resolve84.cpp)
// with the 7.1 green step at G sites; the output stage follows the 7.1 code (fused multiply-adds).
#include "resolve71.h"
#include "lib71.h"

#include <algorithm>
#include <cfloat>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <thread>
#include <vector>

namespace rcam71m {  // app: the 7.1 merge internals (global names of the reference clash with rcam63 / rcam84)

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
// half bits -> float the way Google's code does it: sign, exponent and mantissa moved into place and the
// exponent rebiased by +112, with no special case (zero/subnormal -> tiny normal, inf/NaN -> 65536 * (1 + m/1024)).
inline float half_to_float(uint16_t h) {
    uint32_t bits = (((uint32_t)h << 16) & 0x80000000u) | (((uint32_t)h << 13) & 0x0FFFE000u);
    bits += 0x38000000u;
    float f;
    std::memcpy(&f, &bits, 4);
    return f;
}
// float -> int16 mosaic value: round to nearest even, clamp, NaN -> 0
inline int32_t to_dn16(float f) {
    float r = std::nearbyint(f);
    if (std::isnan(r)) return 0;
    r = std::min(r, 32767.0f);
    r = std::max(r, -32768.0f);
    return (int32_t)r;
}
// float -> uint16 output: round to nearest even, clamp to [0, 65535] (NaN -> 0)
inline uint16_t to_u16(float f) {
    float r = std::nearbyint(f);
    r = arm_min(r, 65535.0f);
    r = arm_max(r, 0.0f);
    if (std::isnan(r)) return 0;
    return (uint16_t)r;
}

inline void cfa_offset(int bayer, int& oy, int& ox) {
    switch (bayer) {
        case 2: oy = 1; ox = 1; break;
        case 3: oy = 0; ox = 1; break;
        case 4: oy = 1; ox = 0; break;
        default: oy = 0; ox = 0;
    }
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
    const uint16_t* tex;
    int W, H;
    ptrdiff_t ps, rs;
    int oy, ox;
    float scale;
    uint32_t keep;  // 16-bit green weight
    // noise constants of the two green phases: [0] = G on R rows (CFA index 1 for RGGB), [1] = G on B rows
    int32_t read_i[2];   // rint(4 * max(sg^2 * read_noise_var, 0)), int32 saturating
    int32_t shot_i[2];   // int16 clamp(rint(1024 * max(shot_noise_factor * sg, 0)))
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
    // 1. mosaic: each pixel keeps its own CFA colour; texture reads clamp to the image
    for (int y = Y0; y < Y0 + NR; ++y) {
        const int yi = std::min(std::max(y + k.oy, 0), k.H - 1);
        for (int x = X0; x < X0 + NC; ++x) {
            const int xi = std::min(std::max(x + k.ox, 0), k.W - 1);
            const uint16_t h = k.tex[yi * k.rs + xi * k.ps + site_of(y, x)];
            M.at(y, x) = to_dn16(half_to_float(h) * k.scale);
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

Job make_job(const uint16_t* tex, int W, int H, ptrdiff_t rs, const ResolveParams71& p) {
    Job k;
    k.tex = tex;
    k.W = W;
    k.H = H;
    k.ps = 4;
    k.rs = rs;
    cfa_offset(p.bayer, k.oy, k.ox);
    const float white = (float)(int16_t)(uint16_t)(uint32_t)p.white;
    k.scale = white * p.safe_gain;
    k.keep = green_weight(p.green_imbalance);
    const float sg2 = p.safe_gain * p.safe_gain;
    for (int i = 0; i < 2; ++i) {
        float r = sg2 * p.read_noise[1 + i];
        r = arm_max(r, 0.0f) * 4.0f;
        r = std::nearbyint(r);
        k.read_i[i] = std::isnan(r) ? 0 : (r >= 2147483648.0f ? INT32_MAX : (int32_t)std::max(r, -2147483648.0f));
        float q = p.shot_noise[1 + i] * p.safe_gain;
        q = arm_max(q, 0.0f) * 1024.0f;
        q = std::nearbyint(q);
        q = arm_min(q, 32767.0f);
        q = arm_max(q, -32768.0f);
        k.shot_i[i] = std::isnan(q) ? 0 : (int32_t)q;
    }
    return k;
}

template <class F>
void run_strips(int height, int threads, F&& fn) {
    const int strip = 64;
    const int n = (height + strip - 1) / strip;
    unsigned nt = threads > 0 ? (unsigned)threads : std::max(1u, std::thread::hardware_concurrency());
    nt = std::min<unsigned>(nt, (unsigned)std::max(n, 1));
    auto work = [&](unsigned t0) {
        for (int s = (int)t0; s < n; s += (int)nt) fn(s * strip, std::min(height, (s + 1) * strip));
    };
    if (nt <= 1) {
        work(0);
        return;
    }
    std::vector<std::thread> pool;
    for (unsigned t = 0; t < nt; ++t) pool.emplace_back(work, t);
    for (auto& th : pool) th.join();
}

}  // namespace

void resolve71_demosaic(const uint16_t* tex, int W, int H, ptrdiff_t rs, const ResolveParams71& p, int16_t* dem,
                        int threads) {
    if (W <= 0 || H <= 0) return;
    const Job k = make_job(tex, W, H, rs, p);
    run_strips(H, threads, [&](int ys, int ye) { demosaic_strip(k, ys, ye, dem + (ptrdiff_t)ys * W * 3, (ptrdiff_t)W * 3); });
}

void resolve71(const uint16_t* tex, int W, int H, ptrdiff_t rs, const ResolveParams71& p, uint16_t* out, ptrdiff_t ops,
               ptrdiff_t ors, ptrdiff_t ocs, int threads) {
    if (W <= 0 || H <= 0) return;
    const Job k = make_job(tex, W, H, rs, p);
    const float inv = 1.0f / k.scale;
    const float black = (float)(int16_t)(uint16_t)(uint32_t)p.black;
    const float range = (float)(int16_t)(uint16_t)(uint32_t)(p.white - p.black);
    run_strips(H, threads, [&](int ys, int ye) {
        std::vector<int16_t> dem((size_t)(ye - ys) * W * 3);
        demosaic_strip(k, ys, ye, dem.data(), (ptrdiff_t)W * 3);
        for (int y = ys; y < ye; ++y) {
            const int yi = std::min(std::max(y + k.oy, 0), H - 1);
            for (int x = 0; x < W; ++x) {
                const int xi = std::min(std::max(x + k.ox, 0), W - 1);
                const uint16_t* px = tex + yi * rs + xi * 4;
                float b = std::fmaf(p.blend_scale, half_to_float(px[3]), p.blend_bias);
                b = arm_max(arm_min(b, 1.0f), 0.0f);
                const int16_t* d = dem.data() + (size_t)(y - ys) * W * 3 + (size_t)x * 3;
                for (int c = 0; c < 3; ++c) {
                    const float m = half_to_float(px[c]);
                    const float t = std::fmaf(inv, (float)d[c], -m);
                    float v = std::fmaf(b, t, m);
                    v = v * p.final_gains[c];
                    v = std::fmaf(v, range, black);
                    out[y * ors + x * ops + c * ocs] = to_u16(v);
                }
            }
        }
    });
}

void unresolved71(const uint16_t* tex, int W, int H, ptrdiff_t rs, const ResolveParams71& p, uint16_t* out, ptrdiff_t ops,
                  ptrdiff_t ors, ptrdiff_t ocs, int threads) {
    if (W <= 0 || H <= 0) return;
    int oy = 0, ox = 0;
    cfa_offset(p.bayer, oy, ox);
    const float black = (float)(int16_t)(uint16_t)(uint32_t)p.black;
    const float range = (float)(int16_t)(uint16_t)(uint32_t)(p.white - p.black);
    run_strips(H, threads, [&](int ys, int ye) {
        for (int y = ys; y < ye; ++y) {
            const int yi = std::min(std::max(y + oy, 0), H - 1);
            for (int x = 0; x < W; ++x) {
                const int xi = std::min(std::max(x + ox, 0), W - 1);
                const uint16_t* px = tex + yi * rs + xi * 4;
                for (int c = 0; c < 3; ++c) {   // resolve71 with b = 0: fma(0, t, m) == m
                    float v = half_to_float(px[c]);
                    v = v * p.final_gains[c];
                    v = std::fmaf(v, range, black);
                    out[y * ors + x * ops + c * ocs] = to_u16(v);
                }
            }
        }
    });
}

// ARM FRECPE (single precision, FPCR defaults): 8-bit reciprocal estimate, as the 7.1 decimate uses it
static float frecpe_arm(float x) {
    uint32_t b;
    std::memcpy(&b, &x, 4);
    const uint32_t sign = b >> 31;
    int e = (int)((b >> 23) & 0xFF);
    uint32_t f = b & 0x7FFFFF;
    if (e == 0xFF) return f ? NAN : (sign ? -0.0f : 0.0f);
    if (e == 0 && f == 0) return sign ? -INFINITY : INFINITY;
    if (e == 0) {  // denormal input
        if (!((f >> 22) & 1)) { e = -1; f = (f & 0x1FFFFF) << 2; }
        else f = (f & 0x3FFFFF) << 1;
    }
    const uint32_t scaled = 256u | ((f >> 15) & 0xFFu);
    const uint32_t a = scaled * 2 + 1, q = (1u << 19) / a, r = (q + 1) / 2;
    int re = 253 - e;
    if (re > 254) return sign ? -FLT_MAX : FLT_MAX;  // (round-to-nearest overflow gives inf; unreachable here)
    uint32_t fr = (r & 0xFFu) << 15;
    if (re == 0) fr = (1u << 22) | (fr >> 1);
    else if (re == -1) { fr = (1u << 21) | (fr >> 2); re = 0; }
    const uint32_t ob = (sign << 31) | ((uint32_t)re << 23) | fr;
    float o;
    std::memcpy(&o, &ob, 4);
    return o;
}

// DecimateMergeMaskHalide (7.1): like 8.4 but the reciprocal is FRECPE + one FRECPS Newton step:
//   s = (((a(y, x+2) + a(y+2, x)) + a(y, x)) + a(y+2, x+2)) * 0.25 (y = 4i, x = 4j; this grouping differs from 8.4's),
//   e = frecpe(s); n = fma(-e, s, 2); out = rint(256 * (e * n))
void merge_count71(const uint16_t* tex, int W, int H, uint16_t* out, int MCW, int MCH) {
    auto alpha = [&](int y, int x) {
        y = std::min(std::max(y, 0), H - 1);
        x = std::min(std::max(x, 0), W - 1);
        return half_to_float(tex[((size_t)y * W + x) * 4 + 3]);
    };
    for (int i = 0; i < MCH; ++i)
        for (int j = 0; j < MCW; ++j) {
            float s = alpha(4 * i, 4 * j + 2) + alpha(4 * i + 2, 4 * j);
            s = s + alpha(4 * i, 4 * j);
            s = s + alpha(4 * i + 2, 4 * j + 2);
            s = s * 0.25f;
            const float e = frecpe_arm(s);
            // FRECPS: 2 - e*s fused; (inf, 0) pairs give 2
            const float n = (std::isinf(e) && s == 0.0f) || (e == 0.0f && std::isinf(s)) ? 2.0f : std::fmaf(-e, s, 2.0f);
            float r = e * n;
            r = r * 256.0f;
            out[(size_t)i * MCW + j] = to_u16(r);
        }
}

bool load_resolve71_tuning(const LibData& lib, ResolveTuning71* t, std::string& err) {
    *t = ResolveTuning71();
    try {
        for (int k = 0; k < 2; ++k) {
            t->curve_x[k] = lib.f32(va71::kResGreenCurve + 8 * k);
            t->curve_y[k] = lib.f32(va71::kResGreenCurve + 8 * k + 4);
        }
        t->blend_start = lib.f32(va71::kResBlendRange);
        t->blend_end = lib.f32(va71::kResBlendRange + 4);
        t->noise_scale = lib.f32(va71::kResNoiseScale);
        t->black = (int)lib.mov_imm_u32(va71::kResBlackMov);
        t->white = (int)lib.mov_imm_u32(va71::kResWhiteMov);
    } catch (...) {
        err = "resolve71 tuning: library read failed";
        return false;
    }
    if (!(t->curve_x[1] > t->curve_x[0]) || !(t->blend_end > t->blend_start) || !(t->noise_scale > 0) ||
        t->black < 0 || t->white <= t->black || t->white > 32767) {
        err = "resolve71 tuning: unexpected values (wrong library?)";
        return false;
    }
    t->ok = true;
    return true;
}

float resolve71_curve(const ResolveTuning71& t, float x) {
    if (x <= t.curve_x[0]) return t.curve_y[0];
    if (t.curve_x[1] <= x) return t.curve_y[1];
    const float f = (x - t.curve_x[0]) / (t.curve_x[1] - t.curve_x[0]);
    const float a = t.curve_y[0] * (1.0f - f);
    const float b = t.curve_y[1] * f;
    return b + a;
}

float resolve71_safe_gain(bool ae_valid, float ae_f8, float exp_ms, float again, float dgain) {
    if (!ae_valid) return 1.0f;
    float tet = exp_ms * again;
    tet = tet * dgain;
    return std::fmin(ae_f8 / tet, 1.0f);  // minNum
}

namespace {
// NoiseModel scaling by a gain g (0x19856e8): shot * (g^2 / g), read * g^2, in double from float(g * g)
void scale_noise(float& S, float& O, float g) {
    const float gg = g * g;
    const double ratio = ((double)gg + 0.0) / ((double)g + 0.0);
    S = (float)(ratio * (double)S);
    O = (float)(((double)gg + 0.0) * (double)O);
}
}  // namespace

bool resolve71_params_from_shot(const ResolveShot71& s, const ResolveTuning71& t, ResolveParams71* p, std::string& err) {
    if (!t.ok) { err = "resolve71: tuning not loaded"; return false; }
    ResolveParams71 q;
    q.bayer = s.bayer;
    const float R = s.wb_gains_rggb[0], Gr = s.wb_gains_rggb[1], Gb = s.wb_gains_rggb[2], B = s.wb_gains_rggb[3];
    // final gains (0x1132f64)
    q.final_gains[0] = 1.0f / R;
    q.final_gains[1] = 1.0f / ((Gr + Gb) * 0.5f);
    q.final_gains[2] = 1.0f / B;
    // base-frame noise models per readout position, scaled by the AWB gain of the colour there (0x1132f8c),
    // then by the noise scale (MfmResolve wrapper)
    float gpos[4];
    switch (s.bayer) {
        case 2: gpos[0] = B; gpos[1] = Gb; gpos[2] = Gr; gpos[3] = R; break;   // BGGR
        case 3: gpos[0] = Gr; gpos[1] = R; gpos[2] = B; gpos[3] = Gb; break;   // GRBG
        case 4: gpos[0] = Gb; gpos[1] = B; gpos[2] = R; gpos[3] = Gr; break;   // GBRG
        default: gpos[0] = R; gpos[1] = Gr; gpos[2] = Gb; gpos[3] = B; break;  // RGGB
    }
    for (int i = 0; i < 4; ++i) {
        float S = s.noise_s[i], O = s.noise_o[i];
        scale_noise(S, O, gpos[i]);
        scale_noise(S, O, t.noise_scale);
        q.shot_noise[i] = S;
        q.read_noise[i] = O;
    }
    const float range = t.blend_end - t.blend_start;
    q.blend_scale = -(range * (float)s.num_frames);
    q.blend_bias = t.blend_end / range;
    q.green_imbalance = resolve71_curve(t, s.snr);
    q.safe_gain = s.safe_gain;
    q.black = t.black;
    q.white = t.white;
    *p = q;
    return true;
}

}  // namespace rcam71

}  // namespace rcam71m
