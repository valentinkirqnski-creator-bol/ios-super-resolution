// FRONT stage: LumaDenoise (GCam 8.4 LumaDenoiseHalide equivalent, our own code).
//
// Pyramid: L0 = edge-clamped input, L(k+1) = 2x decimation of Lk with the separable 8-tap half-band filter
// [-3 -7 17 57 57 17 -7 -3] / 128 (vertical then horizontal, each sat16((sum + 64) >> 7); output i reads inputs
// 2i-3 .. 2i+4).  Levels 3..1 are processed coarse to fine:
//   R3 = L3;  Rk = Lk + tent_up(F(k+1) - L(k+1))  (k = 2, 1)
//   Ak = patch filter(Rk, step 2), Bk = patch filter(Ak, step 1), Fk = lerp(Bk, Rk, revert weight)
// Level 0 works on a band-pass residual: G = 3x3 [1 2 1] blur of F1 (halving adds),
//   R0 = L0 + tent_up((F1 - L1) - G), A0 / B0 = patch filters of R0 (noise threshold from the input L0),
//   F0 = lerp(B0, R0, w0), out = F0 + tent_up(G), except where the input exceeds 28670 (input passed through).
// Patch filter (step s): for each of the 8 neighbours o in {-s,0,s}^2 \ 0 a patch distance d(o) = rounding-average
// tree of the 9 absolute differences |P(p+q) - P(p+q+o)| (q in {-s,0,s}^2); noise threshold
// T = sqrt16(sat8(((max(g,0) * shot_q) >> 8) * m0) + sat8(read_q * m1)) with the Q8 strength maps (m0, m1) at
// ((x << k) >> 2, (y << k) >> 2) and a half-float style integer square root; weights 2 (axial) / 1 (diagonal) for
// d <= T (strict set) and for (d >> 1) <= T (loose set); the strict set is used when its count + 4 exceeds the
// outlier threshold; result = sat16(((sum + 4 * centre) * recip[n] + 0x4000) >> 15), n = count + 4,
// recip[n] = (65536 + n) / (2n).  Pass A uses shot/read row 0, pass B row 1.  Revert weight per pixel from the
// map m0 (> 2048, > 1024, > 512, else): revert * 23170.121, min(revert, 2) * 32767.5, revert * 46340.242,
// clamp(revert, 0, 1) * 65535 (truncated); Halide u16 lerp on the 0x8000-biased values.
#include "f84_front.h"
#include "f84_front_grid.h"
#include "f84_par.h"

#include <cstring>

namespace f84 {

using namespace fr;

namespace {

struct Rect {
    int x0, y0, x1, y1;   // [x0, x1) x [y0, y1)
};

Rect grow(const Rect& r, int m) { return {r.x0 - m, r.y0 - m, r.x1 + m, r.y1 + m}; }
Rect unite(const Rect& a, const Rect& b) {
    return {std::min(a.x0, b.x0), std::min(a.y0, b.y0), std::max(a.x1, b.x1), std::max(a.y1, b.y1)};
}
// coarse window read by tent_up over the fine window r
Rect tent_src(const Rect& r) { return {(r.x0 >> 1) - 1, (r.y0 >> 1) - 1, ((r.x1 - 1) >> 1) + 2, ((r.y1 - 1) >> 1) + 2}; }
// fine window read by the 8-tap decimation for the coarse window r
Rect d8_src(const Rect& r) { return {2 * r.x0 - 3, 2 * r.y0 - 3, 2 * r.x1 + 3, 2 * r.y1 + 3}; }
Grid make(const Rect& r) { return Grid(r.x0, r.y0, r.x1 - r.x0, r.y1 - r.y0); }

const int TAPS[8] = {-3, -7, 17, 57, 57, 17, -7, -3};

Grid down8(const Grid& in, const Rect& o) {
    const Rect s = d8_src(o);
    Grid v(s.x0, o.y0, s.x1 - s.x0, o.y1 - o.y0);   // vertical pass
    for (int j = o.y0; j < o.y1; ++j) {
        const int16_t* r[8];
        for (int t = 0; t < 8; ++t) r[t] = &in.d[(size_t)(2 * j - 3 + t - in.y0) * in.w + (s.x0 - in.x0)];
        int16_t* dst = &v.ref(s.x0, j);
        for (int x = 0; x < v.w; ++x) {
            int32_t a = 64;
            for (int t = 0; t < 8; ++t) a += TAPS[t] * r[t][x];
            dst[x] = sat16(a >> 7);
        }
    }
    Grid out = make(o);
    for (int j = o.y0; j < o.y1; ++j) {
        const int16_t* src = &v.ref(s.x0, j);
        int16_t* dst = &out.ref(o.x0, j);
        for (int i = o.x0; i < o.x1; ++i) {
            const int16_t* p = src + (2 * i - 3 - s.x0);
            int32_t a = 64;
            for (int t = 0; t < 8; ++t) a += TAPS[t] * p[t];
            dst[i - o.x0] = sat16(a >> 7);
        }
    }
    return out;
}

struct Maps {
    const uint16_t* p0;
    const uint16_t* p1;
    int w, h;
    // level-k coordinates [a, b) -> clamped map indices
    void idx(int k, int a, int b, int n, std::vector<int>& out) const {
        out.resize(b - a);
        for (int x = a; x < b; ++x) out[x - a] = std::min(std::max((x * (1 << k)) >> 2, 0), n - 1);
    }
};

inline uint32_t urh(uint32_t a, uint32_t b) { return (a + b + 1) >> 1; }

inline int32_t satmul8(int32_t a, uint32_t m) {   // (a * m) >> 8 with the high word clamped to 127
    const int64_t p = (int64_t)a * (int64_t)m;
    const int64_t hi = p >> 32;
    const uint32_t lo = (uint32_t)p;
    return (int32_t)(((uint32_t)std::min<int64_t>(hi, 127) << 24) | (lo >> 8));
}

inline uint32_t sqrt16(int32_t T) {
    const uint32_t u = (uint32_t)T;
    const int z = u ? __builtin_clz(u) : 32;
    const int sh = z - 21;
    const uint32_t m = (sh >= 0 ? (u << sh) : (uint32_t)(T >> -sh)) & 0xffff;
    const uint32_t e = (0x7c00u - ((uint32_t)z << 10)) & 0xffff;
    const uint32_t ex = e >> 11;
    const uint32_t man = (m & 0x3ff) | (e & 0x400);
    const uint32_t one = ex < 16 ? (1u << ex) & 0xffff : 0;
    return (one + ((man * one) >> 11)) & 0xffff;
}

struct PassParams {
    int16_t sq;
    int32_t rq;
    uint16_t thr;
};

// one patch-filter pass with step s over the window o (I must cover o grown by 2s); guide: intensity image for the
// noise threshold (nullptr: the centre of I)
Grid blf(const Grid& I, const Grid* guide, int s, const PassParams& pp, const Maps& mp, int k, const Rect& o,
         const uint16_t* recip) {
    Grid out = make(o);
    std::vector<int> mx, my;
    mp.idx(k, o.x0, o.x1, mp.w, mx);
    mp.idx(k, o.y0, o.y1, mp.h, my);
    // absolute-difference images for the base offsets (s,0), (0,s), (s,s), (-s,s); a negated offset -b reads
    // d_b(q - b).  Processed in bands of rows.
    const int BAND = 32;
    const int ox[4] = {s, 0, s, -s}, oy[4] = {0, s, s, s};
    const int wt[4] = {2, 2, 1, 1};
    const int dw = (o.x1 - o.x0) + 4 * s;
    const int nbands = (o.y1 - o.y0 + BAND - 1) / BAND;
    parallel_chunks(nbands, 1, [&](int b0, int b1) {
    std::vector<uint16_t> dimg[4];
    for (int b = 0; b < 4; ++b) dimg[b].assign((size_t)dw * (BAND + 4 * s), 0);
    for (int yb = o.y0 + b0 * BAND; yb < o.y0 + b1 * BAND && yb < o.y1; yb += BAND) {
        const int ye = std::min(yb + BAND, o.y1);
        const int dy0 = yb - 2 * s, dy1 = ye + 2 * s, dx0 = o.x0 - 2 * s;
        for (int b = 0; b < 4; ++b) {
            for (int y = dy0; y < dy1; ++y) {
                const int y2 = y + oy[b];
                if (y2 < I.y0 || y2 >= I.y0 + I.h || y < I.y0 || y >= I.y0 + I.h) continue;
                uint16_t* dr = &dimg[b][(size_t)(y - dy0) * dw];
                const int16_t* r1 = &I.d[(size_t)(y - I.y0) * I.w];
                const int16_t* r2 = &I.d[(size_t)(y2 - I.y0) * I.w];
                const int xa = std::max(dx0, std::max(I.x0, I.x0 - ox[b]));
                const int xb = std::min(dx0 + dw, std::min(I.x0 + I.w, I.x0 + I.w - ox[b]));
                for (int x = xa; x < xb; ++x)
                    dr[x - dx0] = (uint16_t)std::abs((int)r1[x - I.x0] - (int)r2[x + ox[b] - I.x0]);
            }
        }
        for (int y = yb; y < ye; ++y) {
            const uint16_t* m0r = mp.p0 + (size_t)my[y - o.y0] * mp.w;
            const uint16_t* m1r = mp.p1 + (size_t)my[y - o.y0] * mp.w;
            const int16_t* crow = I.d.data() + ((ptrdiff_t)(y - I.y0) * I.w - I.x0);
            const int16_t* grow_ = guide ? guide->d.data() + ((ptrdiff_t)(y - guide->y0) * guide->w - guide->x0) : crow;
            int16_t* dst = &out.ref(o.x0, y);
            for (int x = o.x0; x < o.x1; ++x) {
                const int32_t c = crow[x];
                const int32_t g = grow_[x];
                const int32_t sh = (std::max(g, 0) * (int32_t)pp.sq) >> 8;
                const int mi = mx[x - o.x0];
                const int32_t T32 = sqadd32(satmul8(sh, m0r[mi]), satmul8(pp.rq, m1r[mi]));
                const uint32_t T = sqrt16(T32);
                int32_t sA = 0, sB = 0;
                int nA = 0, nB = 0;
                for (int b = 0; b < 4; ++b) {
                    for (int sg = 0; sg < 2; ++sg) {
                        // neighbour o = +base (sg 0) or -base (sg 1); difference at q: d_b(q) or d_b(q - base)
                        const int sx = sg ? -ox[b] : 0, sy = sg ? -oy[b] : 0;
                        const uint16_t* base = &dimg[b][(size_t)(y + sy - dy0) * dw + (x + sx - dx0)];
                        auto d = [&](int qx, int qy) -> uint32_t { return base[(ptrdiff_t)qy * dw + qx]; };
                        const uint32_t d0 = d(-s, -s), d1 = d(s, -s), d2 = d(0, -s), d3 = d(-s, s), d4 = d(s, s),
                                       d5 = d(0, s), d6 = d(-s, 0), d7 = d(s, 0), d8 = d(0, 0);
                        const uint32_t D = urh(urh(urh(urh(d0, d1), d2), urh(urh(d3, d4), d5)), urh(urh(d6, d7), d8));
                        const int nx = sg ? -ox[b] : ox[b], ny = sg ? -oy[b] : oy[b];
                        const int32_t v = I.at(x + nx, y + ny);
                        if (D <= T) { sA += wt[b] * v; nA += wt[b]; }
                        if ((D >> 1) <= T) { sB += wt[b] * v; nB += wt[b]; }
                    }
                }
                const bool useA = (uint32_t)(nA + 4) > pp.thr;
                int n = (useA ? nA : nB) + 4;
                n = std::min(std::max(n, 1), 16);
                const int64_t tot = (int64_t)(useA ? sA : sB) + 4 * c;
                dst[x - o.x0] = sat16l((tot * recip[n] + 0x4000) >> 15);
            }
        }
    }
    });
    return out;
}

inline int16_t lerp16(int16_t a, int16_t b, uint32_t w) {
    const uint32_t A = (uint16_t)a ^ 0x8000u, Bv = (uint16_t)b ^ 0x8000u;
    const uint32_t t = A * (65535u - w) + Bv * w + 0x8000u;
    return (int16_t)(uint16_t)((((t + (t >> 16)) >> 16) & 0xffff) ^ 0x8000u);
}

inline uint32_t revert_w(uint16_t m, const uint16_t w[4]) {
    return m > 2048 ? w[0] : m > 1024 ? w[1] : m > 512 ? w[2] : w[3];
}

// B <- lerp(B, R, w(map0)) in place
void revert(Grid& Bg, const Grid& R, const Maps& mp, int k, const uint16_t w[4]) {
    std::vector<int> mx, my;
    mp.idx(k, Bg.x0, Bg.x0 + Bg.w, mp.w, mx);
    mp.idx(k, Bg.y0, Bg.y0 + Bg.h, mp.h, my);
    for (int y = Bg.y0; y < Bg.y0 + Bg.h; ++y) {
        const uint16_t* m0r = mp.p0 + (size_t)my[y - Bg.y0] * mp.w;
        for (int x = Bg.x0; x < Bg.x0 + Bg.w; ++x)
            Bg.ref(x, y) = lerp16(Bg.at(x, y), R.at(x, y), revert_w(m0r[mx[x - Bg.x0]], w));
    }
}

inline int16_t tent(const Grid& D, int x, int y) {
    const int j = y >> 1, i = x >> 1;
    const int xn = (x & 1) ? i + 1 : i - 1, yn = (y & 1) ? j + 1 : j - 1;
    const int16_t A = D.at(i, j), B = D.at(xn, j), C = D.at(i, yn), E = D.at(xn, yn);
    return hadd(A, rhadd(rhadd(B, C), rhadd(hadd(B, C), rhadd(A, E))));
}

// D = sat(F - Lc) over the coarse window read by tent_up(r)
Grid coarse_diff(const Grid& F, const Grid& Lc, const Rect& r) {
    Grid D = make(tent_src(r));
    for (int y = D.y0; y < D.y0 + D.h; ++y)
        for (int x = D.x0; x < D.x0 + D.w; ++x) D.ref(x, y) = sqsub16(F.at(x, y), Lc.at(x, y));
    return D;
}

Grid add_tent(const Grid& L, const Grid& D, const Rect& r) {
    Grid R = make(r);
    for (int y = r.y0; y < r.y1; ++y)
        for (int x = r.x0; x < r.x1; ++x) R.ref(x, y) = sqadd16(L.at(x, y), tent(D, x, y));
    return R;
}

}  // namespace

bool luma_denoise(const int16_t* in, int W, int H, const uint16_t* smap, int SW, int SH, const float shot[8],
                  const float read[8], const float outlier[5], const float revert_f[5], int16_t* out) {
    if (!in || !out || !smap || W <= 0 || H <= 0 || SW <= 0 || SH <= 0) return false;
    uint16_t recip[17];
    recip[0] = 0;
    for (int n = 1; n <= 16; ++n) recip[n] = (uint16_t)((65536 + n) / (2 * n));
    // per-level parameters (GCam's float -> integer conversions)
    PassParams pa[4], pb[4];
    uint16_t wv[4][4];
    for (int k = 0; k < 4; ++k) {
        PassParams* pp[2] = {&pa[k], &pb[k]};
        for (int r = 0; r < 2; ++r) {
            float v = rne(a_fmax(shot[4 * r + k], 0.0f) * 256.0f);
            v = a_fmax(a_fmin(v, 32767.0f), -32768.0f);
            pp[r]->sq = (int16_t)fcvtzs(v);
            float q = rne(a_fmax(read[4 * r + k], 0.0f));
            q = a_fmax(q, -2147483648.0f);
            pp[r]->rq = q >= 2147483648.0f ? INT32_MAX : fcvtzs(q);
        }
        float t = rne(outlier[k] * 16.0f);
        t = a_fmax(a_fmin(t, 65535.0f), 0.0f);
        pa[k].thr = pb[k].thr = (uint16_t)fcvtzs(t);
        const float rv = revert_f[k];
        wv[k][0] = (uint16_t)fcvtzs(a_fmax(a_fmin(rv * 23170.121f, 65535.0f), 0.0f));
        wv[k][1] = (uint16_t)fcvtzs(a_fmax(a_fmin(rv, 2.0f), 0.0f) * 32767.5f);
        wv[k][2] = (uint16_t)fcvtzs(a_fmax(a_fmin(rv * 46340.242f, 65535.0f), 0.0f));
        wv[k][3] = (uint16_t)fcvtzs(a_fmax(a_fmin(rv, 1.0f), 0.0f) * 65535.0f);
    }
    const Maps mp{smap, smap + (size_t)SW * SH, SW, SH};
    // windows, fine to coarse (intermediate levels are evaluated wherever the next stage reads them)
    const Rect OUT{0, 0, W, H};
    const Rect rB0 = OUT, rA0 = grow(rB0, 2), rR0 = grow(rA0, 4);
    const Rect rG = tent_src(rR0);   // also covers tent_src(OUT)
    const Rect rF1 = grow(rG, 1);
    const Rect rA1 = grow(rF1, 2), rR1 = grow(rA1, 4);
    const Rect rF2 = tent_src(rR1);
    const Rect rA2 = grow(rF2, 2), rR2 = grow(rA2, 4);
    const Rect rF3 = tent_src(rR2);
    const Rect rA3 = grow(rF3, 2), rR3 = grow(rA3, 4);
    const Rect rL3 = rR3;
    const Rect rL2 = unite(unite(rR2, rF2), d8_src(rL3));
    const Rect rL1 = unite(unite(rR1, rG), d8_src(rL2));
    const Rect rL0 = unite(rR0, d8_src(rL1));
    // pyramid
    const Grid L0 = clamp_window(in, W, H, rL0.x0, rL0.y0, rL0.x1 - rL0.x0, rL0.y1 - rL0.y0);
    const Grid L1 = down8(L0, rL1);
    const Grid L2 = down8(L1, rL2);
    const Grid L3 = down8(L2, rL3);
    Grid F3, F2, F1;
    {
        const Grid A = blf(L3, nullptr, 2, pa[3], mp, 3, rA3, recip);
        F3 = blf(A, nullptr, 1, pb[3], mp, 3, rF3, recip);
        revert(F3, L3, mp, 3, wv[3]);
    }
    {
        const Grid R = add_tent(L2, coarse_diff(F3, L3, rR2), rR2);
        const Grid A = blf(R, nullptr, 2, pa[2], mp, 2, rA2, recip);
        F2 = blf(A, nullptr, 1, pb[2], mp, 2, rF2, recip);
        revert(F2, R, mp, 2, wv[2]);
    }
    {
        const Grid R = add_tent(L1, coarse_diff(F2, L2, rR1), rR1);
        const Grid A = blf(R, nullptr, 2, pa[1], mp, 1, rA1, recip);
        F1 = blf(A, nullptr, 1, pb[1], mp, 1, rF1, recip);
        revert(F1, R, mp, 1, wv[1]);
    }
    // level 0: band-pass residual around the blurred level-1 result
    Grid G = make(rG), Dd = make(rG);
    for (int y = rG.y0; y < rG.y1; ++y)
        for (int x = rG.x0; x < rG.x1; ++x) {
            auto h = [&](int yy) { return rhadd(hadd(F1.at(x - 1, yy), F1.at(x + 1, yy)), F1.at(x, yy)); };
            const int16_t g = hadd(rhadd(h(y - 1), h(y + 1)), h(y));
            G.ref(x, y) = g;
            Dd.ref(x, y) = sqsub16(sqsub16(F1.at(x, y), L1.at(x, y)), g);
        }
    const Grid R0 = add_tent(L0, Dd, rR0);
    const Grid A0 = blf(R0, &L0, 2, pa[0], mp, 0, rA0, recip);
    Grid F0 = blf(A0, &L0, 1, pb[0], mp, 0, rB0, recip);
    revert(F0, R0, mp, 0, wv[0]);
    for (int y = 0; y < H; ++y) {
        int16_t* dst = out + (size_t)y * W;
        for (int x = 0; x < W; ++x) {
            const int16_t l = L0.at(x, y);
            dst[x] = l > 28670 ? l : sqadd16(F0.at(x, y), tent(G, x, y));
        }
    }
    return true;
}

}  // namespace f84
