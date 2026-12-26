// resolve61.cpp - see resolve61.h. The integer stages model 16-bit lanes in int32, as the 9.8 reproduction did.
#include "resolve61.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdlib>
#include <cstring>

#include "cpu/par61.h"
#if defined(__clang__)
#pragma clang fp contract(off)
#pragma STDC FP_CONTRACT OFF
#endif

namespace mfm61 {
namespace {

inline int32_t wrap16(int32_t v) { return (int32_t)(int16_t)(uint16_t)(uint32_t)v; }
inline int32_t sat16(int32_t v) { return std::min(32767, std::max(-32768, v)); }
inline int32_t avg_up(int32_t a, int32_t b) { return (a + b + 1) >> 1; }
inline int32_t avg_dn(int32_t a, int32_t b) { return (a + b) >> 1; }
inline uint32_t absdiff16(int32_t a, int32_t b) { return (uint32_t)std::abs(a - b) & 0xFFFFu; }
inline int clz32(uint32_t v) { return v ? __builtin_clz(v) : 32; }
inline int clz16(uint32_t v) { return clz32(v & 0xFFFFu) - 16; }
// a 16-bit lane shifted left (amount > 0) or arithmetically right; amounts here stay within -32 .. 32
inline int32_t shift16(int32_t x, int32_t s) {
    x = wrap16(x);
    const int l = std::min(std::max(s, 0), 16), r = std::min(std::max(-s, 0), 15);
    return s >= 0 ? wrap16((int32_t)((uint32_t)(uint16_t)x << l)) : (x >> r);
}
// 2 * floor(log2 v) + the bit below the leading one; 0 gives -2
inline int32_t half_log2(int32_t v) {
    const int c = clz16((uint32_t)v);
    return 30 - 2 * c + (shift16(v, c - 14) & 1);
}
inline int32_t residual_correct(int32_t est, int32_t ref_est, int32_t ref) {
    const int32_t top = std::max(std::max(std::max(ref_est, ref), est), 0);
    const int32_t d = wrap16(half_log2(std::max(est, 0)) - half_log2(top));
    const int32_t k = std::max(d >> 1, -15);
    int32_t t = shift16(sat16(ref - ref_est), k);
    t = wrap16(t + (wrap16((d & 1) * t) >> 1));
    return sat16(est + t);
}
inline int32_t side_weight_shift(uint32_t d1, uint32_t d2) {
    return clz16(std::max((d1 + d2) & 0xFFFFu, 1u)) - clz16(std::min(d1, d2));
}
inline int32_t toward(int32_t n, int32_t f, int32_t s) { return wrap16(n + shift16(wrap16(f - n), s)); }
inline int32_t pair_estimate(int32_t ref, int32_t c1, int32_t c2, int32_t g1, int32_t g2) {
    const uint32_t d1 = absdiff16(ref, g1) >> 1, d2 = absdiff16(ref, g2) >> 1;
    const bool two = d1 > d2;
    const int32_t s = side_weight_shift(d1, d2);
    return residual_correct(toward(two ? c2 : c1, two ? c1 : c2, s), toward(two ? g2 : g1, two ? g1 : g2, s), ref);
}
inline int32_t gradient_mix(int32_t est1, uint32_t grad1, int32_t est2, uint32_t grad2) {
    const uint32_t q1 = (grad1 * grad1) >> 1, q2 = (grad2 * grad2) >> 1;
    const bool two_rougher = q2 > q1;
    const int32_t base = two_rougher ? est1 : est2, other = two_rougher ? est2 : est1;
    int32_t s = wrap16(clz32(std::max(q1 + q2, 1u)) - clz32(std::min(q1, q2)));
    s = std::max(std::min(s, 15), -15);
    return wrap16(base + shift16(wrap16(other - base), s));
}
inline uint32_t outer9(uint32_t a) { return (((a >> 2) * 9u) & 0xFFFFu) >> 3; }

// green at a red / blue site
inline int32_t green_at(const int32_t *m, const int32_t *g, int S) {
    const int32_t C = m[0], Cw = m[-2], Ce = m[2], Cn = m[-2 * S], Cs = m[2 * S];
    const int32_t Wg = g[-1], Eg = g[1], Ng = g[-S], Sg = g[S];
    const int32_t Xnw = m[-S - 1], Xne = m[-S + 1], Xsw = m[S - 1], Xse = m[S + 1];
    const int32_t mid_h = avg_up(avg_dn(Wg, Eg), C);
    const int32_t east = avg_up(avg_dn(C, Ce), Eg), west = avg_up(avg_dn(Cw, C), Wg);
    const uint32_t dE = absdiff16(mid_h, east) >> 1, dW = absdiff16(mid_h, west) >> 1;
    const bool he = dW > dE;
    const int32_t sh = side_weight_shift(dW, dE);
    const int32_t g_h = toward(he ? Eg : Wg, he ? Wg : Eg, sh), r_h = toward(he ? east : west, he ? west : east, sh);
    const int32_t mid_v = avg_up(avg_dn(Ng, Sg), C);
    const int32_t south = avg_up(avg_dn(C, Cs), Sg), north = avg_up(avg_dn(Cn, C), Ng);
    const uint32_t dS = absdiff16(mid_v, south) >> 1, dN = absdiff16(mid_v, north) >> 1;
    const bool vs = dN > dS;
    const int32_t sv = side_weight_shift(dN, dS);
    const int32_t g_v = toward(vs ? Sg : Ng, vs ? Ng : Sg, sv), r_v = toward(vs ? south : north, vs ? north : south, sv);
    const int32_t H = residual_correct(g_h, r_h, mid_h), V = residual_correct(g_v, r_v, mid_v);
    const int32_t cen_h = avg_dn(avg_up(Wg, Eg), C), cen_v = avg_dn(avg_up(Ng, Sg), C);
    const int32_t top = avg_dn(avg_up(Xnw, Xne), Ng), bot = avg_dn(avg_up(Xsw, Xse), Sg);
    const int32_t top2 = avg_dn(avg_up(g[-2 * S - 1], g[-2 * S + 1]), Cn), bot2 = avg_dn(avg_up(g[2 * S - 1], g[2 * S + 1]), Cs);
    const int32_t left = avg_dn(avg_up(Xnw, Xsw), Wg), right = avg_dn(avg_up(Xne, Xse), Eg);
    const int32_t left2 = avg_dn(avg_up(g[-S - 2], g[S - 2]), Cw), right2 = avg_dn(avg_up(g[-S + 2], g[S + 2]), Ce);
    uint32_t tb = ((absdiff16(top, bot) >> 1) + outer9(absdiff16(cen_h, avg_up(top2, bot2)))) & 0xFFFFu;
    uint32_t lr = ((absdiff16(left, right) >> 1) + outer9(absdiff16(cen_v, avg_up(left2, right2)))) & 0xFFFFu;
    tb = (tb + (absdiff16(cen_h, avg_up(top, bot)) >> 3)) & 0xFFFFu;
    lr = (lr + (absdiff16(cen_v, avg_up(left, right)) >> 3)) & 0xFFFFu;
    return gradient_mix(V, tb, H, lr);
}

}  // namespace

void resolve61_demosaic_tile(const int32_t *M, int nx, int ny, int sy, int sx, uint32_t keep, int32_t *G, int32_t *out) {
    const int P = 4, S = nx + 2 * P;
    auto at = [&](int y, int x) { return (ptrdiff_t)(y + P) * S + (x + P); };
    // rows of the red parity hold red at the red column parity; the other rows hold blue at the other column parity
    auto red_row = [&](int y) { return ((y - sy) & 1) == 0; };
    // first column >= x0 of the row's red / blue sites (rb) or of its green sites
    auto first = [&](int y, int x0, bool rb) {
        const int c = red_row(y) ? (sx & 1) : ((sx + 1) & 1);
        const int want = rb ? c : c ^ 1;
        return x0 + (((x0 & 1) != want) ? 1 : 0);
    };
    // the greens, evened out with their four diagonal greens
    for (int y = -3; y < ny + 3; ++y) {
        const int32_t *m = M + at(y, 0);
        int32_t *g = G + at(y, 0);
        for (int x = first(y, -3, false); x < nx + 3; x += 2) {
            const int32_t c = m[x];
            const int32_t sum = 4 * c + m[x - S - 1] + m[x - S + 1] + m[x + S - 1] + m[x + S + 1];
            const uint32_t avg_u = ((uint32_t)wrap16((sum + 4) >> 3) & 0xFFFFu) ^ 0x8000u, own_u = ((uint32_t)c & 0xFFFFu) ^ 0x8000u;
            const uint64_t t = (uint64_t)keep * own_u + (uint64_t)(65536u - keep) * avg_u + 32768u;
            g[x] = wrap16((int32_t)(((uint32_t)(t >> 16)) ^ 0x8000u));
        }
    }
    for (int y = -1; y < ny + 1; ++y) {   // reads greens of green sites only
        const int32_t *m = M + at(y, 0);
        int32_t *g = G + at(y, 0);
        for (int x = first(y, -1, true); x < nx + 1; x += 2) g[x] = green_at(m + x, g + x, S);
    }
    for (int y = 0; y < ny; ++y) {
        const int32_t *m = M + at(y, 0), *g = G + at(y, 0);
        int32_t *o = out + (ptrdiff_t)y * nx * 3;
        const int own = red_row(y) ? 0 : 2, opp = 2 - own;   // the colour measured in this row, and the other one
        for (int x = first(y, 0, false); x < nx; x += 2) {
            o[x * 3 + own] = pair_estimate(g[x], m[x - 1], m[x + 1], g[x - 1], g[x + 1]);
            o[x * 3 + 1] = g[x];
            o[x * 3 + opp] = pair_estimate(g[x], m[x - S], m[x + S], g[x - S], g[x + S]);
        }
        for (int x = first(y, 0, true); x < nx; x += 2) {
            const int32_t c0 = m[x], nw = m[x - S - 1], se = m[x + S + 1], sw = m[x + S - 1], ne = m[x - S + 1];
            const int32_t e1 = pair_estimate(g[x], nw, se, g[x - S - 1], g[x + S + 1]);
            const int32_t e2 = pair_estimate(g[x], sw, ne, g[x + S - 1], g[x - S + 1]);
            const uint32_t g1 = (absdiff16(c0, nw) + absdiff16(c0, se) + 1) >> 1, g2 = (absdiff16(c0, sw) + absdiff16(c0, ne) + 1) >> 1;
            o[x * 3 + own] = c0;
            o[x * 3 + 1] = g[x];
            o[x * 3 + opp] = gradient_mix(e1, g1, e2, g2);
        }
    }
}

void Resolve61::red_site(int bayer, int &oy, int &ox) {
    oy = bayer == 2 || bayer == 4 ? 1 : 0;
    ox = bayer == 2 || bayer == 3 ? 1 : 0;
}

float Resolve61::green_keep(float snr) {   // 9.8's curve: SNR 5 -> 0, 20 -> 0.5, 40 -> 1
    if (!(snr > 5.0f)) return 0.0f;
    if (snr >= 40.0f) return 1.0f;
    return snr < 20.0f ? 0.5f * ((snr - 5.0f) / 15.0f) : 0.5f + 0.5f * ((snr - 20.0f) / 20.0f);
}

Resolve61::Resolve61(const Setup &s, Sink sink) : s_(s), sink_(std::move(sink)) {
    // 9.8's scale is 16380 per 1.0; less when a white-balanced channel can exceed 2.0 (its int16 would clip highlights)
    const float smin = std::min(s.sg[0], std::min(s.sg[1], s.sg[2]));
    scale_ = std::min(16380.0f, 32767.0f * smin);
    for (int c = 0; c < 3; ++c) {
        to_dem_[c] = scale_ / ((s.white - s.black) * s.sg[c]);
        from_dem_[c] = ((s.white - s.black) * s.sg[c]) / scale_;
    }
    keep_ = (uint32_t)std::min(65535.0f, std::max(0.0f, green_keep(s.snr) * 65536.0f));
    auto axis = [](const float *t, int n, int g, std::vector<int> &i, std::vector<float> &f) {
        i.resize((size_t)n);
        f.resize((size_t)n);
        for (int k = 0; k < n; ++k) {
            const float u = std::min((float)(g - 1), std::max(0.0f, t[k] * (float)g - 0.5f));
            i[(size_t)k] = std::max(0, std::min(g - 2, (int)u));
            f[(size_t)k] = u - (float)i[(size_t)k];
        }
    };
    axis(s.tox, s.W, s.GW, gx_, fx_);
    axis(s.toy, s.H, s.GH, gy_, fy_);
}

double Resolve61::changed_fraction() const { return (double)worked_ / std::max(1.0, (double)s_.W * s_.H); }

void Resolve61::tile(int tx, int ty, int nx, int ny, uint16_t *out, std::vector<int32_t> &mem) const {
    const int P = kHalo, S = nx + 2 * P;
    const size_t area = (size_t)S * (ny + 2 * P);
    mem.resize(area * 2 + (size_t)nx * ny * 3);
    int32_t *M = mem.data(), *G = M + area, *D = G + area;
    for (int y = -P; y < ny + P; ++y) {
        const int yi = std::min(std::max(ty + y, 0), s_.H - 1);
        const uint16_t *r = &in_[(size_t)(yi - in_y0_) * s_.W * 3];
        const bool yo = ((ty + y - s_.oy) & 1) != 0;
        int32_t *m = M + (size_t)(y + P) * S;
        for (int x = -P; x < nx + P; ++x) {
            const int xi = std::min(std::max(tx + x, 0), s_.W - 1);
            const bool xo = ((tx + x - s_.ox) & 1) != 0;
            const int c = (yo ? 1 : 0) + (xo ? 1 : 0);
            m[x + P] = (int32_t)std::min(32767.0f, std::max(-32768.0f, std::nearbyint(((float)r[xi * 3 + c] - s_.black) * to_dem_[c])));
        }
    }
    resolve61_demosaic_tile(M, nx, ny, s_.oy - ty, s_.ox - tx, keep_, G, D);
    const float unit = 25.0f / 255.0f;
    for (int y = 0; y < ny; ++y) {
        const uint8_t *a0 = s_.acc + (size_t)gy_[(size_t)(ty + y)] * s_.GW, *a1 = a0 + s_.GW;
        const float fy = fy_[(size_t)(ty + y)];
        const int32_t *d = D + (size_t)y * nx * 3;
        uint16_t *o = out + (size_t)y * s_.W * 3;
        for (int x = 0; x < nx; ++x) {
            const int i = gx_[(size_t)(tx + x)];
            const float fx = fx_[(size_t)(tx + x)];
            const float t = (float)a0[i] + fx * ((float)a0[i + 1] - (float)a0[i]), u = (float)a1[i] + fx * ((float)a1[i + 1] - (float)a1[i]);
            const float frames = 1.0f + unit * (t + fy * (u - t));   // the base frame + the others
            const float b = std::min(1.0f, 4.0f - frames);           // 9.8: all demosaic up to 3 frames, none from 4 on
            if (!(b > 0.0f)) continue;
            for (int c = 0; c < 3; ++c) {
                const float v = (1.0f - b) * (float)o[x * 3 + c] + b * (s_.black + (float)d[x * 3 + c] * from_dem_[c]);
                o[x * 3 + c] = (uint16_t)std::min(s_.white, std::max(0.0f, std::nearbyint(v)));
            }
        }
    }
}

bool Resolve61::flush(int y_to) {
    if (y_to <= done_) return true;
    const int rows = y_to - done_, W = s_.W, y0 = done_;
    out_.resize((size_t)rows * W * 3);
    const int nty = (rows + kTile - 1) / kTile, ntx = (W + kTile - 1) / kTile;
    std::atomic<long long> worked{0};
    par61::rows(nty, 1, [&](int a, int e) {
        std::vector<int32_t> mem;
        for (int j = a; j < e; ++j) {
            const int ty = y0 + j * kTile, ny = std::min(kTile, y_to - ty);
            uint16_t *o = &out_[(size_t)(ty - y0) * W * 3];
            std::memcpy(o, &in_[(size_t)(ty - in_y0_) * W * 3], (size_t)ny * W * 6);
            const int g0 = gy_[(size_t)ty], g1 = gy_[(size_t)(ty + ny - 1)] + 1;
            for (int i = 0; i < ntx; ++i) {
                const int tx = i * kTile, nx = std::min(kTile, W - tx);
                int lo = 255;
                for (int g = g0; g <= g1; ++g)
                    for (int h = gx_[(size_t)tx]; h <= gx_[(size_t)(tx + nx - 1)] + 1; ++h) lo = std::min<int>(lo, s_.acc[(size_t)g * s_.GW + h]);
                if (lo * 25 >= 3 * 255) continue;   // 4 frames or more everywhere
                tile(tx, ty, nx, ny, o + (size_t)tx * 3, mem);
                worked += (long long)nx * ny;
            }
        }
    });
    worked_ += worked;
    done_ = y_to;
    return sink_(out_.data(), y0, rows);
}

bool Resolve61::push(const uint16_t *rgb, int rows) {
    const size_t row = (size_t)s_.W * 3;
    const int keep = std::max(in_y0_, std::max(0, done_ - kHalo));   // rows nothing reads any more leave first
    if (keep > in_y0_) {
        std::memmove(in_.data(), in_.data() + (size_t)(keep - in_y0_) * row, (size_t)(in_y1_ - keep) * row * 2);
        in_y0_ = keep;
    }
    in_.resize((size_t)(in_y1_ - in_y0_ + rows) * row);
    std::memcpy(in_.data() + (size_t)(in_y1_ - in_y0_) * row, rgb, (size_t)rows * row * 2);
    in_y1_ += rows;
    return flush(in_y1_ >= s_.H ? s_.H : std::max(done_, in_y1_ - kHalo));
}

}  // namespace mfm61
