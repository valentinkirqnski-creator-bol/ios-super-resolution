// COPIED from C:/Users/valen/gcam84_repro/sabre/resolve/resolve84.cpp (the reference program sabre84, our own clean-room C++,
// snapshot 2026-12-03 20:20) for the app; see core/gcam84/sabre/README.md "Changes to the copied files".
// resolve84.cpp - see resolve84.h and SPEC.md.
//
// The integer stages work on 16-bit lanes in Google's pipeline. Here every value is held in an int32 and the
// helpers below make the 16-bit behaviour explicit: wrap16 (plain 16-bit add/sub), sat16 (saturating add/sub),
// the rounding / truncating halving averages, unsigned absolute differences, count-leading-zeros based
// "log" weights, and a variable shift whose amount is the signed low byte of a 16-bit lane.
#include "resolve84.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <thread>
#include <vector>
// Bit-exactness: IEEE float / double, no contraction of a*b+c (PC: -ffp-contract=off; Xcode: these pragmas).
#if defined(__clang__)
#pragma clang fp contract(off)
#pragma STDC FP_CONTRACT OFF
#endif

namespace gcam84 {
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
    const int32_t top = std::max(std::max(std::max(ref_est, ref), est), 0);
    const int32_t d = wrap16(half_log2(std::max(est, 0)) - half_log2(top));
    const int32_t k = std::max(d >> 1, -15);
    int32_t t = shift16(sat16(ref - ref_est), k);
    t = wrap16(t + (wrap16((d & 1) * t) >> 1));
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
    int ty0 = 0;    // APP: first texture row held at tex (band processing); 0 = the whole texture
};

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
            const uint16_t h = k.tex[(ptrdiff_t)(yi - k.ty0) * k.rs + xi * k.ps + site_of(y, x)];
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
            G.at(y, x) = wrap16((int32_t)(((t + (t >> 16)) >> 16) ^ 0x8000u));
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
            const int32_t mid_h = avg_up(avg_dn(Wg, Eg), C);
            const int32_t east = avg_up(avg_dn(C, Ce), Eg), west = avg_up(avg_dn(Cw, C), Wg);
            const uint32_t dE = absdiff16(mid_h, east) >> 1, dW = absdiff16(mid_h, west) >> 1;
            const bool h_east = dW > dE;
            const int32_t sh_h = side_weight_shift(dW, dE);
            const int32_t g_h = toward(h_east ? Eg : Wg, h_east ? Wg : Eg, sh_h);
            const int32_t r_h = toward(h_east ? east : west, h_east ? west : east, sh_h);
            // vertical
            const int32_t mid_v = avg_up(avg_dn(Ng, Sg), C);
            const int32_t south = avg_up(avg_dn(C, Cs), Sg), north = avg_up(avg_dn(Cn, C), Ng);
            const uint32_t dS = absdiff16(mid_v, south) >> 1, dN = absdiff16(mid_v, north) >> 1;
            const bool v_south = dN > dS;
            const int32_t sh_v = side_weight_shift(dN, dS);
            const int32_t g_v = toward(v_south ? Sg : Ng, v_south ? Ng : Sg, sh_v);
            const int32_t r_v = toward(v_south ? south : north, v_south ? north : south, sh_v);
            const int32_t H_est = residual_correct(g_h, r_h, mid_h);
            const int32_t V_est = residual_correct(g_v, r_v, mid_v);
            // gradients: across rows (top vs bottom) and across columns (left vs right) of a 5x5 mix
            const int32_t cen_h = avg_dn(avg_up(Wg, Eg), C);
            const int32_t cen_v = avg_dn(avg_up(Ng, Sg), C);
            const int32_t top = avg_dn(avg_up(Xnw, Xne), Ng), bot = avg_dn(avg_up(Xsw, Xse), Sg);
            const int32_t top2 = avg_dn(avg_up(Gt_w, Gt_e), Cn), bot2 = avg_dn(avg_up(Gb_w, Gb_e), Cs);
            const int32_t left = avg_dn(avg_up(Xnw, Xsw), Wg), right = avg_dn(avg_up(Xne, Xse), Eg);
            const int32_t left2 = avg_dn(avg_up(Gl_n, Gl_s), Cw), right2 = avg_dn(avg_up(Gr_n, Gr_s), Ce);
            const int32_t outer_tb = avg_up(top2, bot2);
            const int32_t outer_lr = avg_up(left2, right2);
            const int32_t up = avg_up(avg_up(avg_dn(top2, cen_h), top), avg_up(avg_dn(cen_h, bot2), bot));
            const int32_t across = avg_up(avg_up(avg_dn(left2, cen_v), left), avg_up(avg_dn(cen_v, right2), right));
            uint32_t grad_tb = ((absdiff16(top, bot) >> 1) + (absdiff16(cen_h, outer_tb) >> 2)) & 0xFFFFu;
            uint32_t grad_lr = ((absdiff16(left, right) >> 1) + (absdiff16(cen_v, outer_lr) >> 2)) & 0xFFFFu;
            const uint32_t fine_tb = (absdiff16(avg_up(avg_dn(top, bot), cen_h), up) +
                                      absdiff16(cen_h, avg_up(top, bot))) & 0xFFFFu;
            const uint32_t fine_lr = (absdiff16(avg_up(avg_dn(left, right), cen_v), across) +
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

Job make_job(const uint16_t* tex, int W, int H, ptrdiff_t ps, ptrdiff_t rs, const ResolveParams& p) {
    Job k;
    k.tex = tex;
    k.W = W;
    k.H = H;
    k.ps = ps;
    k.rs = rs;
    cfa_offset(p.bayer, k.oy, k.ox);
    k.scale = p.demosaic_scale;
    k.keep = green_weight(p.green_keep);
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

// ------------------------------------------------------------------------------------------------ public API
void resolve84_demosaic(const uint16_t* tex, int width, int height, ptrdiff_t tex_px_stride, ptrdiff_t tex_row_stride,
                        const ResolveParams& p, int16_t* dem, ptrdiff_t dem_row_stride, int threads) {
    if (width <= 0 || height <= 0) return;
    const Job k = make_job(tex, width, height, tex_px_stride, tex_row_stride, p);
    run_strips(height, threads, [&](int ys, int ye) {
        demosaic_strip(k, ys, ye, dem + (ptrdiff_t)ys * dem_row_stride, dem_row_stride);
    });
}

namespace {
// APP: output rows [ys, ye) of the resolve; tex holds texture rows from k.ty0 on (band processing). The reference's
// body, with the strips of [ys, ye) (64 rows each; any partition gives the same rows: every strip pads its own
// 8-row halo) and out pointing at row ys.
void resolve_rows_impl(const Job& k, const ResolveParams& p, int width, int height, ptrdiff_t tex_px_stride,
                       ptrdiff_t tex_row_stride, int ys0, int ye0, uint16_t* out, ptrdiff_t out_px_stride,
                       ptrdiff_t out_row_stride, ptrdiff_t out_channel_stride, int threads) {
    const uint16_t* tex = k.tex;
    const float inv = 1.0f / p.demosaic_scale;
    const float white = (float)(int16_t)(uint16_t)(uint32_t)p.white;
    float range[3];
    for (int c = 0; c < 3; ++c) range[c] = white - p.final_black[c];
    run_strips(ye0 - ys0, threads, [&](int s0, int s1) {
        const int ys = ys0 + s0, ye = ys0 + s1;
        std::vector<int16_t> dem((size_t)(ye - ys) * width * 3);
        demosaic_strip(k, ys, ye, dem.data(), (ptrdiff_t)width * 3);
        for (int y = ys; y < ye; ++y) {
            const int yi = std::min(std::max(y + k.oy, 0), height - 1);
            for (int x = 0; x < width; ++x) {
                const int xi = std::min(std::max(x + k.ox, 0), width - 1);
                const uint16_t* px = tex + (ptrdiff_t)(yi - k.ty0) * tex_row_stride + xi * tex_px_stride;
                float b = p.blend_scale * half_to_float(px[3]);
                b = b + p.blend_bias;
                b = arm_max(arm_min(b, 1.0f), 0.0f);
                const float nb = 1.0f - b;
                const int16_t* d = dem.data() + (size_t)(y - ys) * width * 3 + (size_t)x * 3;
                for (int c = 0; c < 3; ++c) {
                    const float merged = half_to_float(px[c]);
                    const float dm = inv * (float)d[c];
                    const float m1 = nb * merged;
                    const float m2 = b * dm;
                    float v = m1 + m2;
                    v = v * p.final_gain[c];
                    v = v * range[c];
                    v = p.final_black[c] + v;
                    out[(ptrdiff_t)(y - ys0) * out_row_stride + x * out_px_stride + c * out_channel_stride] = to_u16(v);
                }
            }
        }
    });
}
}  // namespace

void resolve84_strided(const uint16_t* tex, int width, int height, ptrdiff_t tex_px_stride, ptrdiff_t tex_row_stride,
                       const ResolveParams& p, uint16_t* out, ptrdiff_t out_px_stride, ptrdiff_t out_row_stride,
                       ptrdiff_t out_channel_stride, int threads) {
    if (width <= 0 || height <= 0) return;
    const Job k = make_job(tex, width, height, tex_px_stride, tex_row_stride, p);
    resolve_rows_impl(k, p, width, height, tex_px_stride, tex_row_stride, 0, height, out, out_px_stride, out_row_stride,
                      out_channel_stride, threads);
}

void resolve84_rows(const uint16_t* tex, int tex_y0, int width, int height, ptrdiff_t tex_px_stride,
                    ptrdiff_t tex_row_stride, const ResolveParams& p, int ys, int ye, uint16_t* out,
                    ptrdiff_t out_px_stride, ptrdiff_t out_row_stride, int threads) {
    if (width <= 0 || height <= 0 || ye <= ys) return;
    Job k = make_job(tex, width, height, tex_px_stride, tex_row_stride, p);
    k.ty0 = tex_y0;
    resolve_rows_impl(k, p, width, height, tex_px_stride, tex_row_stride, ys, ye, out, out_px_stride, out_row_stride, 1,
                      threads);
}

// APP (not Google): the resolve with the demosaic blend weight forced to 0 and no demosaic (so no green-imbalance step):
// out = to_u16(final_black[c] + ((merged * final_gain[c]) * range[c])), the same texture pixel (CFA phase offset, edge
// clamp), the same float operations in the same order and the same rounding as resolve_rows_impl with b = 0
// (nb * merged = merged, b * dm = 0). For merges whose texture is already a full-colour estimate (the Wronski merge).
void resolve84_rows_passthrough(const uint16_t* tex, int tex_y0, int width, int height, ptrdiff_t tex_px_stride,
                                ptrdiff_t tex_row_stride, const ResolveParams& p, int ys, int ye, uint16_t* out,
                                ptrdiff_t out_px_stride, ptrdiff_t out_row_stride) {
    if (width <= 0 || height <= 0 || ye <= ys) return;
    int oy = 0, ox = 0;
    cfa_offset(p.bayer, oy, ox);
    const float white = (float)(int16_t)(uint16_t)(uint32_t)p.white;
    float range[3];
    for (int c = 0; c < 3; ++c) range[c] = white - p.final_black[c];
    for (int y = ys; y < ye; ++y) {
        const int yi = std::min(std::max(y + oy, 0), height - 1);
        for (int x = 0; x < width; ++x) {
            const int xi = std::min(std::max(x + ox, 0), width - 1);
            const uint16_t* px = tex + (ptrdiff_t)(yi - tex_y0) * tex_row_stride + xi * tex_px_stride;
            for (int c = 0; c < 3; ++c) {
                float v = half_to_float(px[c]);
                v = v * p.final_gain[c];
                v = v * range[c];
                v = p.final_black[c] + v;
                out[(ptrdiff_t)(y - ys) * out_row_stride + x * out_px_stride + c] = to_u16(v);
            }
        }
    }
}

void resolve84_rows_needed(const ResolveParams& p, int height, int ys, int ye, int* r0, int* r1) {
    int oy = 0, ox = 0;
    cfa_offset(p.bayer, oy, ox);
    *r0 = std::min(std::max(ys - 8 + oy, 0), height - 1);
    *r1 = std::min(std::max(ye + 7 + oy, 0), height - 1) + 1;
}

void resolve84(const uint16_t* tex, int width, int height, ptrdiff_t tex_px_stride, ptrdiff_t tex_row_stride,
               const ResolveParams& p, uint16_t* out, ptrdiff_t out_px_stride, ptrdiff_t out_row_stride, int threads) {
    resolve84_strided(tex, width, height, tex_px_stride, tex_row_stride, p, out, out_px_stride, out_row_stride, 1,
                      threads);
}

void decimate_merge_count84(const uint16_t* tex, int width, int height, ptrdiff_t tex_px_stride,
                            ptrdiff_t tex_row_stride, uint16_t* out, int out_width, int out_height,
                            ptrdiff_t out_row_stride) {
    decimate_merge_count84_rows(tex, 0, width, height, tex_px_stride, tex_row_stride, out, out_width, 0, out_height,
                                out_row_stride);
}

// APP: output rows [i0, i1) into out (row i0 first); tex holds texture rows from tex_y0 on (rows 4 i .. 4 i + 2,
// clamped to the texture, must be inside)
void decimate_merge_count84_rows(const uint16_t* tex, int tex_y0, int width, int height, ptrdiff_t tex_px_stride,
                                 ptrdiff_t tex_row_stride, uint16_t* out, int out_width, int i0, int i1,
                                 ptrdiff_t out_row_stride) {
    auto alpha = [&](int y, int x) {
        y = std::min(std::max(y, 0), height - 1);
        x = std::min(std::max(x, 0), width - 1);
        return half_to_float(tex[(ptrdiff_t)(y - tex_y0) * tex_row_stride + x * tex_px_stride + 3]);
    };
    for (int i = i0; i < i1; ++i)
        for (int j = 0; j < out_width; ++j) {
            float s = alpha(4 * i, 4 * j) + alpha(4 * i, 4 * j + 2);
            s = s + alpha(4 * i + 2, 4 * j);
            s = s + alpha(4 * i + 2, 4 * j + 2);
            s = s * 0.25f;
            float r = 1.0f / s;
            r = r * 256.0f;
            out[(ptrdiff_t)(i - i0) * out_row_stride + j] = to_u16(r);
        }
}

// ------------------------------------------------------------------------------------------------ parameters
namespace {
struct Elf {
    // APP CHANGE: the bytes are a view (load_mem: the engine's mapping of the md5-checked library, no second copy of
    // the 99 MB file); load(path) reads the file into `own` as the reference did
    struct View {
        const unsigned char* p = nullptr;
        size_t n = 0;
        size_t size() const { return n; }
        const unsigned char* data() const { return p; }
        const unsigned char& operator[](size_t i) const { return p[i]; }
    };
    std::vector<unsigned char> own;
    View d;
    struct Seg { uint64_t vaddr, off, filesz; };
    std::vector<Seg> segs;
    bool load(const std::string& path) {
        FILE* f = std::fopen(path.c_str(), "rb");
        if (!f) return false;
        std::fseek(f, 0, SEEK_END);
        long n = std::ftell(f);
        std::fseek(f, 0, SEEK_SET);
        if (n < 64) { std::fclose(f); return false; }
        own.resize((size_t)n);
        size_t got = std::fread(own.data(), 1, own.size(), f);
        std::fclose(f);
        if (got != own.size()) return false;
        return load_mem(own.data(), own.size());
    }
    bool load_mem(const unsigned char* p, size_t n) {
        d.p = p;
        d.n = n;
        if (n < 64 || std::memcmp(d.data(), "\x7f" "ELF", 4) != 0 || d[4] != 2) return false;
        uint64_t phoff;
        uint16_t phentsize, phnum;
        std::memcpy(&phoff, &d[0x20], 8);
        std::memcpy(&phentsize, &d[0x36], 2);
        std::memcpy(&phnum, &d[0x38], 2);
        for (int i = 0; i < phnum; ++i) {
            const size_t o = (size_t)(phoff + (uint64_t)i * phentsize);
            if (o + 0x38 > d.size()) return false;
            uint32_t type;
            std::memcpy(&type, &d[o], 4);
            if (type != 1) continue;
            Seg s;
            std::memcpy(&s.off, &d[o + 0x08], 8);
            std::memcpy(&s.vaddr, &d[o + 0x10], 8);
            std::memcpy(&s.filesz, &d[o + 0x20], 8);
            segs.push_back(s);
        }
        return !segs.empty();
    }
    bool f32(uint64_t va, float* v) const {
        for (const Seg& s : segs)
            if (va >= s.vaddr && va + 4 <= s.vaddr + s.filesz && s.off + (va - s.vaddr) + 4 <= d.size()) {
                std::memcpy(v, &d[(size_t)(s.off + (va - s.vaddr))], 4);
                return true;
            }
        return false;
    }
};
// vaddrs in libgcastartup.so 8.4.167 (see SPEC.md for how they were located)
const uint64_t VA_BLEND_RANGE = 0x364c98;  // demosaic_blend_start, demosaic_blend_end
const uint64_t VA_SNR_CURVE = 0xaf941c;    // 3 x (snr, value)
const int SNR_CURVE_NODES = 3;
}  // namespace

namespace {
bool resolve_tuning_from(const Elf& e, ResolveTuning* t);
}  // namespace

bool load_resolve_tuning(const std::string& path, ResolveTuning* t) {
    *t = ResolveTuning();
    Elf e;
    if (!e.load(path)) return false;
    return resolve_tuning_from(e, t);
}

// APP: the same from the library's bytes (the engine's md5-checked mapping)
bool load_resolve_tuning_mem(const uint8_t* lib, size_t n, ResolveTuning* t) {
    *t = ResolveTuning();
    Elf e;
    if (!e.load_mem(lib, n)) return false;
    return resolve_tuning_from(e, t);
}

namespace {
bool resolve_tuning_from(const Elf& e, ResolveTuning* t) {
    if (!e.f32(VA_BLEND_RANGE, &t->demosaic_blend_start) || !e.f32(VA_BLEND_RANGE + 4, &t->demosaic_blend_end))
        return false;
    t->curve_n = SNR_CURVE_NODES;
    for (int i = 0; i < SNR_CURVE_NODES; ++i)
        if (!e.f32(VA_SNR_CURVE + 8 * i, &t->curve_snr[i]) || !e.f32(VA_SNR_CURVE + 8 * i + 4, &t->curve_val[i]))
            return false;
    // sanity: finite, increasing keys, increasing blend range
    for (int i = 0; i < t->curve_n; ++i)
        if (!std::isfinite(t->curve_snr[i]) || !std::isfinite(t->curve_val[i]) || (i && !(t->curve_snr[i] > t->curve_snr[i - 1])))
            return false;
    if (!(t->demosaic_blend_end > t->demosaic_blend_start)) return false;
    t->ok = true;
    return true;
}
}  // namespace

float resolve_curve_lookup(const ResolveTuning& t, float x) {
    if (t.curve_n <= 0) return 0.0f;
    // first node with key > x (std::map upper_bound)
    int ub = 0;
    while (ub < t.curve_n && !(t.curve_snr[ub] > x)) ++ub;
    if (ub == t.curve_n) return t.curve_val[t.curve_n - 1];
    if (ub == 0) return t.curve_val[0];
    const float k0 = t.curve_snr[ub - 1], v0 = t.curve_val[ub - 1], k1 = t.curve_snr[ub], v1 = t.curve_val[ub];
    const float f = (x - k0) / (k1 - k0);
    const float a = v0 * (1.0f - f);
    const float b = v1 * f;
    return b + a;
}

float awb_gain_from_neutral(double neutral) { return (float)(1.0 / neutral); }

float resolve_safe_gain(bool ae_valid, float ae_float4, float exp_time_ms, float analog_gain, float applied_digital_gain) {
    if (!ae_valid) return 1.0f;
    float tet = exp_time_ms * analog_gain;
    tet = tet * applied_digital_gain;
    const float r = ae_float4 / tet;
    return std::fmin(r, 1.0f);  // minNum: a NaN operand yields the other one
}

bool resolve_params_from_shot(const ResolveShot& s, const ResolveTuning& t, ResolveParams* p) {
    const float start = t.demosaic_blend_start, end = t.demosaic_blend_end;
    if (!(end > start)) return false;
    ResolveParams q;
    q.bayer = s.bayer;
    // black levels from CFA readout order to R, G (mean of the two greens), B
    const float* b = s.black_levels_bayer;
    float br, bg1, bg2, bb;
    switch (s.bayer) {
        case 2: br = b[3]; bg1 = b[1]; bg2 = b[2]; bb = b[0]; break;   // BGGR
        case 3: br = b[1]; bg1 = b[3]; bg2 = b[0]; bb = b[2]; break;   // GRBG
        case 4: br = b[2]; bg1 = b[0]; bg2 = b[3]; bb = b[1]; break;   // GBRG
        default: br = b[0]; bg1 = b[2]; bg2 = b[1]; bb = b[3]; break;  // RGGB
    }
    const float scale_f = (float)s.gray_scale;
    q.final_black[0] = scale_f * br;
    q.final_black[1] = ((bg1 + bg2) * 0.5f) * scale_f;
    q.final_black[2] = scale_f * bb;
    // final gains: inverse AWB gains, the two greens averaged first
    const float* g = s.wb_gains_rggb;
    q.final_gain[0] = 1.0f / g[0];
    q.final_gain[1] = 1.0f / ((g[1] + g[2]) * 0.5f);
    q.final_gain[2] = 1.0f / g[3];
    const int white_scaled = s.gray_scale * s.white_level;
    q.white = white_scaled;
    q.demosaic_scale = (float)white_scaled * s.safe_gain;
    const float range = end - start;
    q.blend_scale = (float)s.num_frames * -range;
    q.blend_bias = end / range;
    q.green_keep = resolve_curve_lookup(t, s.snr);
    *p = q;
    return true;
}

}  // namespace gcam84
