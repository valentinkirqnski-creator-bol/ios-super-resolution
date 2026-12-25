// ra63_align.cpp - see align63core.h and SPEC.md.
#include "align63core.h"

#include "par61.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <stdexcept>

namespace ra63 {

namespace {

inline int clampi(int v, int lo, int hi) { return v < lo ? lo : (v > hi ? hi : v); }
inline float fmaf_(float a, float b, float c) { return std::fma(a, b, c); }
inline float bits2f(uint32_t b) { float f; std::memcpy(&f, &b, 4); return f; }
inline uint32_t f2bits(float f) { uint32_t b; std::memcpy(&b, &f, 4); return b; }
inline int16_t s16(int v) { return (int16_t)(uint16_t)(uint32_t)v; }       // two's complement narrow
// ARM FMIN/FMAX (no NaNs reach here; signed zeros: min(-0,+0) = -0, max = +0). Equal values have equal bits except for
// the sign of zero, so or / and of the bits picks the right one without a branch
inline float fmin_(float a, float b) {
    const float e = bits2f(f2bits(a) | f2bits(b)), m = a < b ? a : b;
    return a == b ? e : m;
}
inline float fmax_(float a, float b) {
    const float e = bits2f(f2bits(a) & f2bits(b)), m = a > b ? a : b;
    return a == b ? e : m;
}
// frinti / frintn in the default rounding mode: round half to even
inline float rint_even(float v) { return std::nearbyint(v); }

// --------------------------------------------------- schedule (Build...) ---
int add_factor(float reach) { return 1 << ((int)std::log2(2.0f * reach) & 31); }

float max_resolvable(const std::vector<Entry> &e) {
    float best = 0.f, cum = 1.f;
    for (const auto &x : e) {
        const float v = cum * x.reach;
        if (!(v <= best)) best = v;
        cum = cum * (float)x.factor;
    }
    return best;
}

void push(std::vector<Entry> &e, bool lk, int T, int n) {
    Entry x;
    x.lk = lk; x.T = T; x.n = n;
    x.reach = lk ? 0.5f : (float)n;
    x.factor = add_factor(x.reach);
    x.level = 0;
    x.box[0] = x.box[1] = 0; x.box[2] = x.box[3] = -1;
    x.active = false;
    e.push_back(x);
}

std::vector<Entry> make_schedule(const AlignParams &p) {
    std::vector<Entry> e;
    int tile = p.tile_size;
    if (p.lk_iters_finest > 0) push(e, true, tile, p.lk_iters_finest);
    push(e, false, tile, 1);
    const float maxd = (float)p.max_displacement;
    if (max_resolvable(e) < maxd) {
        int cap = 64;
        do {
            int t = std::min(cap, tile);
            if (t < 9) t = 8;
            if (p.lk_iters_coarser > 0) push(e, true, t, p.lk_iters_coarser);
            const float mr = max_resolvable(e);
            const int radius = (maxd <= mr + mr) ? 1 : 3;
            push(e, false, t, radius);
            cap = (radius + 1) ? cap / (radius + 1) : 0;
            tile = t;
        } while (max_resolvable(e) < maxd);
    }
    return e;
}

void entry_box(const Entry &e, int x0, int y0, int x1, int y1, int box[4]) {
    const int r = (int)std::ceil(e.reach);                 // fcvtps
    const double s = (double)e.T;
    const int span = e.T - e.T + 1;                        // stride - size + 1
    box[0] = (int)std::ceil((double)(x0 + r) / s);         // fcvtps
    box[1] = (int)std::ceil((double)(y0 + r) / s);
    box[2] = (int)std::floor((double)(span - r + x1) / s) - 1;  // fcvtms
    box[3] = (int)std::floor((double)(span - r + y1) / s) - 1;
}

bool box_empty(const int b[4]) { return b[2] < b[0] || b[3] < b[1]; }

inline int round_away(double v) { return (int)std::lround(v); }   // fcvtas

// one factor-2 pyramid step: 3x3 tent [2,4,2] x [2,4,2] at input (2 X, 2 Y), + 32 >> 6, input clamped (exact integers,
// so the separable form gives the same sums)
void tent_half(const Gray16 &in, Gray16 &o) {
    o.px.resize((size_t)o.w * o.h);
    const int iw = in.w;
    // output columns whose three taps lie inside the input
    int xa = 0, xb = o.w;
    while (xa < xb && 2 * (o.x0 + xa) - 1 - in.x0 < 0) ++xa;
    while (xb > xa && 2 * (o.x0 + xb - 1) + 1 - in.x0 >= iw) --xb;
    par61::rows(o.h, 16, [&](int ya, int yb) {
        std::vector<uint32_t> V((size_t)iw);
        uint32_t *v = V.data();
        for (int y = ya; y < yb; ++y) {
            const int cy = 2 * (o.y0 + y) - in.y0;
            const uint16_t *r0 = &in.px[(size_t)clampi(cy - 1, 0, in.h - 1) * iw];
            const uint16_t *r1 = &in.px[(size_t)clampi(cy, 0, in.h - 1) * iw];
            const uint16_t *r2 = &in.px[(size_t)clampi(cy + 1, 0, in.h - 1) * iw];
            for (int x = 0; x < iw; ++x) v[x] = 2u * r0[x] + 4u * r1[x] + 2u * r2[x];
            uint16_t *d = &o.px[(size_t)y * o.w];
            auto edge = [&](int x) {
                const int cx = 2 * (o.x0 + x) - in.x0;
                d[x] = (uint16_t)((2u * v[clampi(cx - 1, 0, iw - 1)] + 4u * v[clampi(cx, 0, iw - 1)] +
                                   2u * v[clampi(cx + 1, 0, iw - 1)] + 32u) >> 6);
            };
            for (int x = 0; x < xa; ++x) edge(x);
            const uint32_t *c = v + (2 * (o.x0 + xa) - in.x0);
            for (int x = 0; x < xb - xa; ++x)
                d[xa + x] = (uint16_t)((2u * c[2 * x - 1] + 4u * c[2 * x] + 2u * c[2 * x + 1] + 32u) >> 6);
            for (int x = xb; x < o.w; ++x) edge(x);
        }
    });
}

// sum of absolute differences of two T x T blocks
inline uint32_t sad_block(const uint16_t *a, int sa, const uint16_t *b, int sb, int T) {
    uint32_t s = 0;
    for (int r = 0; r < T; ++r, a += sa, b += sb)
        for (int c = 0; c < T; ++c) s += (uint32_t)std::abs((int)a[c] - (int)b[c]);
    return s;
}

}  // namespace

// ------------------------------------------------- gray conversion params ---
// The pipeline derives three integers from (black levels, gain, white level) in
// scalar float code (Halide's polynomial log/exp), see SPEC.md section 4.
void gray_params(const float black[4], float gain, int white, int &k, int &B, int &M) {
    const int den = 4 * (white + 1);
    const float x = 4096.0f / (float)den;
    // ---- Halide fast log(x)
    const bool special = (x == 0.0f) || (den < 0);
    uint32_t bits = special ? 0x3f800000u : f2bits(x);
    uint32_t w8 = bits & 0x807fffffu;
    const int w10 = 0x7f - ((int32_t)w8 >> 22);
    w8 = (w8 & ~(0x7fu << 23)) | ((uint32_t)(w10 & 0x7f) << 23);
    float t = bits2f(w8) + -1.0f;
    const float t2 = t * t;
    float p = fmaf_(t2, bits2f(0x3d5162f5), bits2f(0x3e19502f));
    p = fmaf_(t2, p, bits2f(0x3e4c9a1f));
    float q = fmaf_(t2, bits2f(0xbdf18a20), bits2f(0xbe2caabc));
    p = fmaf_(t2, p, bits2f(0x3eaaaacd));
    q = fmaf_(t2, q, bits2f(0xbe7fe8f6));
    p = t2 * p;
    q = fmaf_(t2, q, bits2f(0xbf000012));
    float r = fmaf_(p, t, t);
    const int e = ((int32_t)bits >> 23) - w10;
    r = fmaf_(t2, q, r);
    r = fmaf_((float)e, bits2f(0x3f317218), r);
    if (special) r = (x < 0.0f) ? bits2f(0x7fc00000) : -INFINITY;
    r = r * bits2f(0x3fb8aa3b);                 // -> log2
    float fl = std::floor(r);
    fl = std::min(fl, 0.0f);                    // fmin with 0
    fl = std::max(fl, -65535.0f);               // fmax with -65535
    k = (int)(-fl);
    // ---- Halide fast exp: 2^k
    const float kf = (float)(uint32_t)k;
    float s6 = kf * bits2f(0x3102e400);
    const float s22 = s6 * s6;
    float s7 = fmaf_(s22, bits2f(0x39a797f3), bits2f(0x3c0b192a));
    float s16 = fmaf_(s22, bits2f(0x3a9c2e66), bits2f(0x3d2a66bc));
    s7 = fmaf_(s22, s7, bits2f(0x3e2aae1f));
    s16 = fmaf_(s22, s16, bits2f(0x3effffde));
    s7 = s22 * s7;
    s16 = fmaf_(s22, s16, 1.0f);
    s6 = fmaf_(s7, s6, s6);
    s6 = s16 + s6;
    const uint32_t eb = (uint32_t)(k + 127);
    s6 = s6 * bits2f(eb << 23);
    if (!(eb < 0xff)) s6 = INFINITY;
    // ---- black offset (same units as the quad sum after the shift)
    const float bsum = black[0] + ((black[1] + black[2]) + black[3]);
    B = (int16_t)(int)rint_even(bsum / s6);
    // ---- Q11 multiplier
    float m = x * s6;
    m = m * gain;
    m = m * 2048.0f;
    m = rint_even(m);
    m = std::min(m, 32767.0f);
    m = std::max(m, -32768.0f);
    M = (int16_t)(int)m;
}

// ---------------------------------------------------------- raw -> gray ---
// DownsampleRaw16ToGrayHalide.  Quad sums Q (u16), vertical [1 2 1] (u16 wrap),
// rounding shift by k (u32), horizontal [1 2 1] + 8 >> 4 (u32 -> u16),
// then gain about the black level in Q11, clamp [0, 4095].
Gray16 raw_to_gray(const RawFrame &f, float gain, int white, int gx0, int gy0, int gw, int gh) {
    int k, B, M;
    gray_params(f.black, gain, white, k, B, M);
    const int qx0 = f.x0 / 2, qy0 = f.y0 / 2;
    const int qx1 = qx0 + f.width / 2 - 1, qy1 = qy0 + f.height / 2 - 1;
    // sample accessor in absolute raw coordinates (all three layouts feed the same arithmetic)
    auto sample = [&](int rx, int ry) -> uint32_t {
        rx -= f.x0; ry -= f.y0;
        if (f.format == RawFormat::RAW10) {
            const int stride = f.stride ? f.stride : f.width / 4 * 5;
            const uint8_t *g = f.data10 + (size_t)ry * stride + (size_t)(rx >> 2) * 5;
            return ((uint32_t)g[rx & 3] << 2) | ((g[4] >> (2 * (rx & 3))) & 3u);
        }
        if (f.format == RawFormat::PLANAR16) {
            const int pw = f.width / 2, ph = f.height / 2;
            const int plane = (ry & 1) * 2 + (rx & 1);
            return f.data[(size_t)plane * pw * ph + (size_t)(ry >> 1) * pw + (rx >> 1)];
        }
        const int stride = f.stride ? f.stride : f.width;
        return f.data[(size_t)ry * stride + rx];
    };
    const int nq = qx1 - qx0 + 1;
    // one row of quad sums (u16), columns qx0 .. qx1
    auto quad_row = [&](int qy, uint16_t *q) {
        if (f.format == RawFormat::RAW10 && (f.x0 & 3) == 0 && (nq & 1) == 0) {
            const int stride = f.stride ? f.stride : f.width / 4 * 5;
            const uint8_t *a = f.data10 + (size_t)(2 * qy - f.y0) * stride, *b = a + stride;
            for (int i = 0; i < nq / 2; ++i, a += 5, b += 5) {
                const uint32_t la = a[4], lb = b[4];
                q[2 * i] = (uint16_t)((((uint32_t)a[0] + a[1] + b[0] + b[1]) << 2) + (la & 3u) + ((la >> 2) & 3u) +
                                      (lb & 3u) + ((lb >> 2) & 3u));
                q[2 * i + 1] = (uint16_t)((((uint32_t)a[2] + a[3] + b[2] + b[3]) << 2) + ((la >> 4) & 3u) + (la >> 6) +
                                          ((lb >> 4) & 3u) + (lb >> 6));
            }
            return;
        }
        for (int i = 0; i < nq; ++i) {
            const int rx = 2 * (qx0 + i), ry = 2 * qy;
            q[i] = (uint16_t)(sample(rx, ry) + sample(rx, ry + 1) + sample(rx + 1, ry) + sample(rx + 1, ry + 1));
        }
    };
    const uint32_t rnd = k > 0 ? (1u << (k - 1)) : 0u;
    Gray16 g;
    g.x0 = gx0; g.y0 = gy0; g.w = gw; g.h = gh;
    g.px.resize((size_t)gw * gh);
    par61::rows(gh, 16, [&](int ya, int yb) {
        std::vector<uint16_t> Q((size_t)nq * 3);   // the last three quad rows read
        int have[3] = {INT32_MIN, INT32_MIN, INT32_MIN};
        auto row = [&](int qy) -> const uint16_t * {
            const int s = (qy - qy0) % 3;
            if (have[s] != qy) { quad_row(qy, &Q[(size_t)s * nq]); have[s] = qy; }
            return &Q[(size_t)s * nq];
        };
        std::vector<uint32_t> Vq((size_t)nq), Vp((size_t)gw + 2);   // vertical pass; padded columns gx0-1 .. gx0+gw
        for (int y = ya; y < yb; ++y) {
            const int qy = gy0 + y;
            const uint16_t *q0 = row(clampi(qy - 1, qy0, qy1)), *q1 = row(clampi(qy, qy0, qy1)), *q2 = row(clampi(qy + 1, qy0, qy1));
            uint32_t *vq = Vq.data(), *V = Vp.data();
            for (int i = 0; i < nq; ++i) vq[i] = ((uint32_t)(uint16_t)(q0[i] + 2u * q1[i] + q2[i]) + rnd) >> k;
            for (int i = 0; i < gw + 2; ++i) V[i] = vq[clampi(gx0 - 1 + i, qx0, qx1) - qx0];
            uint16_t *d = &g.px[(size_t)y * gw];
            for (int x = 0; x < gw; ++x) {
                const uint32_t H = V[x] + 2u * V[x + 1] + V[x + 2] + 8u;
                const int G = s16((int)((H >> 4) & 0xffffu));
                const int D = s16(G - B);
                const int Tq = s16((int)((uint32_t)(D * M + 1024) >> 11));
                int out = s16(B + Tq);
                out = std::min(out, 4095);
                out = std::max(out, 0);
                d[x] = (uint16_t)out;
            }
        }
    });
    return g;
}

// ------------------------------------------------------- gray pyramid ---
Gray16 downsample(const Gray16 &in, int factor, int ox0, int oy0, int ow, int oh) {
    Gray16 o;
    o.x0 = ox0; o.y0 = oy0; o.w = ow; o.h = oh;
    if (factor == 2) {
        tent_half(in, o);
    } else if (factor == 4) {
        Gray16 mid;
        mid.x0 = 2 * ox0 - 1; mid.y0 = 2 * oy0 - 1; mid.w = 2 * ow + 1; mid.h = 2 * oh + 1;
        tent_half(in, mid);
        tent_half(mid, o);
    } else {
        throw std::runtime_error("unsupported pyramid factor");
    }
    return o;
}

// ---------------------------------------------------- ImageGradientHalide ---
// g = sat16(floor((8n + 6) / 12)), n = 8(I(+1) - I(-1)) - (I(+2) - I(-2)), edges replicated
Grad16 image_gradient(const Gray16 &I) {
    Grad16 g;
    g.x0 = I.x0; g.y0 = I.y0; g.w = I.w; g.h = I.h;
    g.gx.resize((size_t)I.w * I.h);
    g.gy.resize((size_t)I.w * I.h);
    // |8 n + 6| < 2^23: floor(v / 12) through an unsigned division of the value shifted up by 12 x 2^20
    auto q = [](int n) -> int16_t {
        const int d = (int)((uint32_t)(8 * n + 6 + 12 * (1 << 20)) / 12u) - (1 << 20);
        return (int16_t)std::min(std::max(d, -32768), 32767);
    };
    const int w = I.w, h = I.h;
    par61::rows(h, 16, [&](int ya, int yb) {
        for (int y = ya; y < yb; ++y) {
            const uint16_t *r = &I.px[(size_t)y * w];
            const uint16_t *m1 = &I.px[(size_t)clampi(y - 1, 0, h - 1) * w], *p1 = &I.px[(size_t)clampi(y + 1, 0, h - 1) * w];
            const uint16_t *m2 = &I.px[(size_t)clampi(y - 2, 0, h - 1) * w], *p2 = &I.px[(size_t)clampi(y + 2, 0, h - 1) * w];
            int16_t *gx = &g.gx[(size_t)y * w], *gy = &g.gy[(size_t)y * w];
            auto edge = [&](int x) {
                auto a = [&](int i) { return (int)r[clampi(i, 0, w - 1)]; };
                gx[x] = q(8 * (a(x + 1) - a(x - 1)) - (a(x + 2) - a(x - 2)));
            };
            const int e0 = std::min(2, w), e1 = std::max(e0, w - 2);
            for (int x = 0; x < e0; ++x) edge(x);
            for (int x = e0; x < e1; ++x) gx[x] = q(8 * ((int)r[x + 1] - (int)r[x - 1]) - ((int)r[x + 2] - (int)r[x - 2]));
            for (int x = e1; x < w; ++x) edge(x);
            for (int x = 0; x < w; ++x) gy[x] = q(8 * ((int)p1[x] - (int)m1[x]) - ((int)p2[x] - (int)m2[x]));
        }
    });
    return g;
}

// ------------------------------------------------- GradientProductsHalide ---
// Per tile: column sums (fused chains down the rows) then a sum over columns;
// the order depends on T (SPEC.md section 8).  Planes:
// P0 = sum gx^2/(64T^2), P1 = sum gy^2/(64T^2), P2 = sum gx gy/(64T^2),
// P3 = sum gx I/(8T^2),  P4 = sum gy I/(8T^2).
void products(const Gray16 &I, const Grad16 &g, int T, const int box[4], std::vector<float> &out) {
    const int nx = box[2] - box[0] + 1, ny = box[3] - box[1] + 1;
    out.assign((size_t)5 * std::max(nx, 0) * std::max(ny, 0), 0.f);
    if (nx <= 0 || ny <= 0) return;
    const float inv64 = 1.0f / (float)(64 * T * T), inv8 = 1.0f / (float)(8 * T * T);
    const size_t np = (size_t)nx * ny;
    par61::rows(ny, 4, [&](int ja, int jb) {
        std::vector<float> buf((size_t)T * 8);
        float *col[5], *fx = &buf[(size_t)T * 5], *fy = fx + T, *fi = fy + T;
        for (int k = 0; k < 5; ++k) col[k] = &buf[(size_t)T * k];
        for (int j = ja; j < jb; ++j)
            for (int i = 0; i < nx; ++i) {
                const int x0 = T * (box[0] + i), y0 = T * (box[1] + j);
                std::fill(buf.begin(), buf.begin() + (long)T * 5, 0.0f);
                for (int rr = 0; rr < T; ++rr) {
                    const int r = T == 16 && rr < 2 ? 1 - rr : rr;   // T = 16: rows 1, 0, 2 .. 15
                    const size_t o = (size_t)(y0 + r - g.y0) * g.w + (x0 - g.x0);
                    const int16_t *gx = &g.gx[o], *gy = &g.gy[o];
                    const uint16_t *iv = &I.px[(size_t)(y0 + r - I.y0) * I.w + (x0 - I.x0)];
                    for (int c = 0; c < T; ++c) { fx[c] = (float)gx[c]; fy[c] = (float)gy[c]; fi[c] = (float)iv[c]; }
                    const float *A[5] = {fx, fy, fx, fx, fy}, *B[5] = {fx, fy, fy, fi, fi};
                    for (int k = 0; k < 5; ++k) {
                        const float *a = A[k], *b = B[k];
                        float *acc = col[k];
                        if (T == 16 && rr == 0) for (int c = 0; c < T; ++c) acc[c] = a[c] * b[c];   // fmul (row 1)
                        else for (int c = 0; c < T; ++c) acc[c] = fmaf_(a[c], b[c], acc[c]);
                    }
                }
                const size_t ti = (size_t)j * nx + i;
                for (int k = 0; k < 5; ++k) {
                    const float *cc = col[k];
                    float s;
                    if (T == 8 || T == 64) {
                        s = 0.0f;
                        for (int c = 0; c < T; ++c) s = s + cc[c];
                    } else {
                        s = cc[1];
                        for (int c = 2; c < T; ++c) s = s + cc[c];
                        s = cc[0] + s;
                    }
                    out[(size_t)k * np + ti] = s * (k < 3 ? inv64 : inv8);
                }
            }
    });
}

// ------------------------------------------------------------ L1 search ---
float recip_estimate_nr(float x) {
    // ARM FRECPE (8-bit table-free estimate) followed by one FRECPS step
    const uint32_t b = f2bits(x);
    const uint32_t sign = b >> 31, exp = (b >> 23) & 0xff, frac = b & 0x7fffff;
    if (exp == 0 || exp >= 253) throw std::runtime_error("recip_estimate_nr: operand out of range");
    const uint32_t scaled = 256u | (frac >> 15);
    const uint32_t a = scaled * 2 + 1;
    const uint32_t bb = (1u << 19) / a;
    const uint32_t r = (bb + 1) >> 1;
    const uint32_t rexp = 253 - exp;
    const float r0 = bits2f((sign << 31) | (rexp << 23) | ((r & 0xff) << 15));
    const float step = fmaf_(-r0, x, 2.0f);         // FRECPS: 2 - r0*x, fused
    return r0 * step;
}

void l1_search(const Gray16 &base, const Gray16 &alt, const TileField &init, int T, int radius,
               const int box[4], TileField &out) {
    out.reset(box[0], box[1], box[2] - box[0] + 1, box[3] - box[1] + 1);
    const int n = 2 * radius + 1;
    std::vector<uint32_t> cost((size_t)n * n);
    const float inv_area = recip_estimate_nr((float)(T * T));
    for (int ty = box[1]; ty <= box[3]; ++ty)
        for (int tx = box[0]; tx <= box[2]; ++tx) {
            const int ix = (int)rint_even(init.clamped(0, tx, ty));
            const int iy = (int)rint_even(init.clamped(1, tx, ty));
            const int ox = T * tx, oy = T * ty;
            for (int a = 0; a < n; ++a)
                for (int b2 = 0; b2 < n; ++b2) {
                    const int sx = ox + ix + b2 - radius, sy = oy + iy + a - radius;
                    uint32_t s = 0;
                    for (int r = 0; r < T; ++r)
                        for (int c = 0; c < T; ++c)
                            s += (uint32_t)std::abs(base.at(ox + c, oy + r) - alt.clamped(sx + c, sy + r));
                    cost[(size_t)a * n + b2] = s;
                }
            int best = 0;
            for (int q = 1; q < n * n; ++q)
                if (cost[q] < cost[best]) best = q;
            const int ky = best / n, kx = best % n;
            const uint32_t c0 = cost[best];
            auto vertex = [&](bool interior, uint32_t cm, uint32_t cp) -> float {
                if (!interior) return 0.f;
                const float den = (float)(uint32_t)(cm + cp) - ((float)c0 + (float)c0);
                const float half = den * 0.5f;
                float v = 0.f;
                if (std::fabs(half) > 1e-6f) v = (half - (float)(uint32_t)(cp - c0)) / den;
                return std::max(std::min(v, 0.5f), -0.5f);
            };
            const float sxp = vertex(kx > 0 && kx < n - 1, kx > 0 ? cost[(size_t)ky * n + kx - 1] : 0,
                                     kx < n - 1 ? cost[(size_t)ky * n + kx + 1] : 0);
            const float syp = vertex(ky > 0 && ky < n - 1, ky > 0 ? cost[(size_t)(ky - 1) * n + kx] : 0,
                                     ky < n - 1 ? cost[(size_t)(ky + 1) * n + kx] : 0);
            out.at(0, tx, ty) = sxp + (float)(ix + kx - radius);
            out.at(1, tx, ty) = syp + (float)(iy + ky - radius);
            out.at(2, tx, ty) = (float)c0 * inv_area;
        }
}

// ------------------------------------------------- Lucas-Kanade refine ---
// BlockLucasKanadeHalide: one call per tile row and iteration; tiles independent.
void lk_iterate(const Grad16 &g, const std::vector<float> &prod, const int box[4], const Gray16 &alt,
                int T, TileField &field) {
    const int nx = box[2] - box[0] + 1, ny = box[3] - box[1] + 1;
    if (nx <= 0 || ny <= 0) return;
    const float inv = 1.0f / (float)(8 * T * T);
    std::vector<uint16_t> aw((size_t)T * T);
    const size_t np = (size_t)nx * ny;
    for (int ty = box[1]; ty <= box[3]; ++ty)
        for (int tx = box[0]; tx <= box[2]; ++tx) {
            const float vx = field.at(0, tx, ty), vy = field.at(1, tx, ty);
            // Q16 unsigned bilinear warp of the alt tile
            const float flx = std::floor(vx), fly = std::floor(vy);
            const float fx = vx - flx, fy = vy - fly;
            const float omx = (flx - vx) + 1.0f, omy = (fly - vy) + 1.0f;
            auto wq = [](float w) -> uint32_t {
                float v = w * 65536.0f;
                v = std::min(v, 65535.0f);
                v = std::max(v, 0.0f);
                return (uint32_t)(int)v;
            };
            const uint32_t W11 = wq(fx * fy), W01 = wq(omx * fy), W10 = wq(fx * omy), W00 = wq(omx * omy);
            const int ix = (int)std::max(std::min(flx, 32767.0f), -32768.0f);
            const int iy = (int)std::max(std::min(fly, 32767.0f), -32768.0f);
            const int ox = T * tx, oy = T * ty;
            for (int r = 0; r < T; ++r)
                for (int c = 0; c < T; ++c) {
                    const int x = ox + c + ix, y = oy + r + iy;
                    uint32_t s = (uint32_t)alt.clamped(x, y) * W00;
                    s += (uint32_t)alt.clamped(x + 1, y) * W10;
                    s += (uint32_t)alt.clamped(x, y + 1) * W01;
                    s += (uint32_t)alt.clamped(x + 1, y + 1) * W11;
                    uint32_t v = (s + 32768u) >> 16;
                    aw[(size_t)r * T + c] = (uint16_t)std::min<uint32_t>(v, 65535u);
                }
            // 8 accumulators: row parity x lane (column mod 4); each a fused chain
            // over its rows (ascending) and columns (ascending, step 4)
            float sx[2][4], sy[2][4];
            for (int p = 0; p < 2; ++p)
                for (int l = 0; l < 4; ++l) {
                    float ax = 0.0f, ay = 0.0f;
                    for (int r = p; r < T; r += 2)
                        for (int c = l; c < T; c += 4) {
                            const float a = (float)aw[(size_t)r * T + c];
                            ax = fmaf_(a, (float)g.ax(ox + c, oy + r), ax);
                            ay = fmaf_(a, (float)g.ay(ox + c, oy + r), ay);
                        }
                    sx[p][l] = ax; sy[p][l] = ay;
                }
            auto comb = [](float s[2][4]) {
                float t = s[0][1] + s[0][2];
                t = t + s[0][3];
                t = t + s[1][0];
                t = t + s[1][1];
                t = t + s[1][2];
                t = t + s[1][3];
                return s[0][0] + t;
            };
            const float Sx = comb(sx), Sy = comb(sy);
            const size_t ti = (size_t)(ty - box[1]) * nx + (tx - box[0]);
            const float P0 = prod[ti], P1 = prod[np + ti], P2 = prod[2 * np + ti];
            const float P3 = prod[3 * np + ti], P4 = prod[4 * np + ti];
            const float s3 = fmaf_(inv, Sx, -P3);           // FNMSUB: inv*Sx - P3
            const float s4 = fmaf_(inv, Sy, -P4);
            const float den = fmaf_(P1, P0, -(P2 * P2)) + 1.0f;
            const float dx = fmaf_(P2, s4, -(P1 * s3)) / den;
            const float dy = fmaf_(P2, s3, -(P0 * s4)) / den;
            field.at(0, tx, ty) = vx + dx;
            field.at(1, tx, ty) = vy + dy;
        }
}

// ------------------------------------------ global (histogram) estimate ---
void global_estimate(const TileField &f, float &gx, float &gy) {
    const int R = 64, N = 2 * R + 1;
    std::vector<float> hist((size_t)N * N, 0.f);
    auto vote = [&](float v) -> int {
        int r = v > 0.0f ? (int)(v + 0.5f) : -(int)(0.5f - v);
        if (r > R) r = R;          // min with 64
        if (r < -R) r = -R;        // max with -64
        return r;
    };
    for (int ty = f.y0; ty < f.y0 + f.h; ++ty)
        for (int tx = f.x0; tx < f.x0 + f.w; ++tx) {
            const int vx = vote(f.at(0, tx, ty));
            const int vy = vote(f.at(1, tx, ty));
            float &h = hist[(size_t)(vy + R) * N + (vx + R)];
            h = h + 1.0f;
        }
    float peak = 0.f, px = 0.f, py = 0.f, sumx = 0.f, sumy = 0.f;
    for (int y = -R; y <= R; ++y)
        for (int x = -R; x <= R; ++x) {
            const float h = hist[(size_t)(y + R) * N + (x + R)];
            if (h > peak) { peak = h; px = (float)x; py = (float)y; }
            sumx = (float)x * h + sumx;
            sumy = h * (float)y + sumy;
        }
    if (10.0f <= peak) {
        gx = px; gy = py;
    } else {
        const float n = (float)(f.w * f.h);
        gx = sumx / n; gy = sumy / n;
    }
}

// ---------------------------------------------------- UpsampleAlignment ---
// base/alt are read through a translation (bdx, bdy): the shipped code moves
// the buffers' mins, so absolute coordinate X maps to X - d.
void upsample_select(const TileField &coarse, int rate, const Gray16 &base, const Gray16 &alt,
                     int bdx, int bdy, int stride, int T, float ext_x, float ext_y, float scale,
                     float bias, const int box[4], TileField &out) {
    out.reset(box[0], box[1], box[2] - box[0] + 1, box[3] - box[1] + 1);
    const int lox = base.x0 + bdx, loy = base.y0 + bdy;
    const int mxx = lox + base.w - T - 1, mxy = loy + base.h - T - 1;
    const float inv_area = 1.0f / (float)(64 * (T / 8) * (T / 8));
    par61::rows(out.h, 4, [&](int ja, int jb) {
    for (int fy = box[1] + ja; fy < box[1] + jb; ++fy)
        for (int fx = box[0]; fx <= box[2]; ++fx) {
            const int ox = clampi(stride * fx, lox, mxx), oy = clampi(stride * fy, loy, mxy);
            const uint16_t *pb = &base.px[(size_t)(oy - bdy - base.y0) * base.w + (ox - bdx - base.x0)];
            int sx[3], sy[3], ns = 0;   // positions already measured: the same position has the same sum
            float sv[3];
            auto sad = [&](float vx, float vy) -> float {
                const int ax = clampi(ox + (int)rint_even(vx), lox, mxx);
                const int ay = clampi(oy + (int)rint_even(vy), loy, mxy);
                for (int k = 0; k < ns; ++k)
                    if (sx[k] == ax && sy[k] == ay) return sv[k];
                const float s = (float)sad_block(pb, base.w, &alt.px[(size_t)(ay - bdy - alt.y0) * alt.w + (ax - bdx - alt.x0)], alt.w, T);
                if (ns < 3) { sx[ns] = ax; sy[ns] = ay; sv[ns] = s; ++ns; }
                return s;
            };
            // Halide integer division rounds toward -infinity (tile indices can be negative
            // when MFM translates the raw buffer by the crop offset)
            auto fdiv = [](int a, int b) { int q = a / b; if ((a % b != 0) && ((a < 0) != (b < 0))) --q; return q; };
            const int py = fdiv(fy, rate), px = fdiv(fx, rate);
            const float cy = (float)(py * rate) + (float)(rate - 1) / 2.0f;
            const float cx = (float)(px * rate) + (float)(rate - 1) / 2.0f;
            const int ny = (float)fy < cy ? py - 1 : py + 1;
            const int nxx = (float)fx < cx ? px - 1 : px + 1;
            const int cand[3][2] = {{px, py}, {nxx, py}, {px, ny}};
            float c[3], vx[3], vy[3];
            for (int k = 0; k < 3; ++k) {
                vx[k] = scale * coarse.clamped(0, cand[k][0], cand[k][1]);
                vy[k] = scale * coarse.clamped(1, cand[k][0], cand[k][1]);
                c[k] = sad(vx[k], vy[k]);
            }
            int idx = c[0] > c[1] ? 1 : 0;
            float best = fmin_(c[0], c[1]);
            if (best > c[2]) idx = 2;
            best = fmin_(best, c[2]);
            float bx = vx[idx], by = vy[idx];
            if (bias >= 0.0f) {
                const float ce = bias * sad(ext_x, ext_y);
                if (ce < best) { bx = ext_x; by = ext_y; }
                best = fmin_(best, ce);
            }
            out.at(0, fx, fy) = bx;
            out.at(1, fx, fy) = by;
            out.at(2, fx, fy) = inv_area * best;
        }
    });
}

// --------------------------------------------------------- MedianFilter3x3 ---
namespace {
inline float median9(float v0, float v1, float v2, float v3, float v4, float v5, float v6, float v7, float v8) {
    // the exact min/max network of MedianFilter3x3Halide (v = row-major 3x3)
    const float t0 = fmax_(v0, v1), t1 = fmax_(v2, v3), t2 = fmin_(t0, t1);
    const float t3 = fmin_(v0, v1), t4 = fmin_(v2, v3), t5 = fmax_(t3, t4);
    const float t6 = fmin_(t2, t5);
    const float t7 = fmax_(v6, v7), t8 = fmax_(v4, v5), t9 = fmin_(t7, t8);
    const float t10 = fmin_(v4, v5), t11 = fmin_(v6, v7), t12 = fmax_(t10, t11);
    const float t13 = fmin_(t9, t12), t14 = fmax_(t6, t13);
    const float t15 = fmax_(t0, t1), t16 = fmax_(t7, t8), t17 = fmin_(t15, t16);
    const float t18 = fmin_(t14, t17);
    const float t19 = fmin_(t3, t4), t20 = fmin_(t10, t11), t21 = fmax_(t19, t20);
    const float t22 = fmax_(t2, t5), t23 = fmax_(t9, t12), t24 = fmin_(t22, t23);
    const float t25 = fmax_(t21, t24);
    const float t26 = fmax_(t18, t25), t27 = fmin_(t18, t25);
    const float t28 = fmax_(v8, t27);
    return fmin_(t26, t28);
}
}  // namespace

void median3x3(const TileField &in, int ox0, int oy0, int ow, int oh, TileField &out) {
    out.reset(ox0, oy0, ow, oh);
    par61::rows(oh, 8, [&](int ya, int yb) {
        std::vector<float> pad((size_t)(ow + 2) * 3);   // the three input rows, clamped columns ox0 - 1 .. ox0 + ow
        for (int c = 0; c < 3; ++c)
            for (int y = ya; y < yb; ++y) {
                float *r[3];
                for (int a = 0; a < 3; ++a) {
                    r[a] = &pad[(size_t)(ow + 2) * a];
                    for (int x = 0; x < ow + 2; ++x) r[a][x] = in.clamped(c, ox0 - 1 + x, oy0 + y - 1 + a);
                }
                float *d = &out.p[c][(size_t)y * ow];
                const float *r0 = r[0], *r1 = r[1], *r2 = r[2];
                for (int x = 0; x < ow; ++x) {
                    d[x] = median9(r0[x], r0[x + 1], r0[x + 2], r1[x], r1[x + 1], r1[x + 2], r2[x], r2[x + 1], r2[x + 2]);
                }
            }
    });
}

// --------------------------------------------------------------- pyramid ---
BasePyramid build_base(const RawFrame &base, const AlignParams &prm) {
    BasePyramid bp;
    bp.ent = make_schedule(prm);
    const int gx0 = base.x0 / 2, gy0 = base.y0 / 2, gw = base.width / 2, gh = base.height / 2;
    bp.gray.push_back(raw_to_gray(base, base.gain, prm.white_level, gx0, gy0, gw, gh));
    bp.grad.push_back(Grad16());
    int x0 = gx0, y0 = gy0, x1 = gx0 + gw - 1, y1 = gy0 + gh - 1;
    int level = 0;
    bp.prod.resize(bp.ent.size());
    for (size_t u = 0; u < bp.ent.size(); ++u) {
        Entry &E = bp.ent[u];
        if (u > 0 && bp.ent[u - 1].factor > 1) {
            const double f = bp.ent[u - 1].factor;
            x0 = round_away(x0 / f); y0 = round_away(y0 / f);
            x1 = round_away(x1 / f); y1 = round_away(y1 / f);
            bp.gray.push_back(downsample(bp.gray.back(), bp.ent[u - 1].factor, x0, y0, x1 - x0 + 1, y1 - y0 + 1));
            bp.grad.push_back(Grad16());
            ++level;
        }
        E.level = level;
        entry_box(E, x0, y0, x1, y1, E.box);
        if (box_empty(E.box)) break;
        E.active = true;
        if (E.lk) {
            bp.grad[level] = image_gradient(bp.gray[level]);
            products(bp.gray[level], bp.grad[level], E.T, E.box, bp.prod[u]);
        }
    }
    bp.levels = (int)bp.gray.size();
    return bp;
}

// -------------------------------------------------------------- AlignAlt ---
Flow align_frame(const BasePyramid &bp, const RawFrame &alt, const AlignParams &prm, StageDump *dump) {
    const auto &ent = bp.ent;
    const Gray16 &g0 = bp.gray[0];
    Flow out;
    out.stride = prm.flow_stride;
    out.gray_x0 = g0.x0; out.gray_y0 = g0.y0; out.gray_w = g0.w; out.gray_h = g0.h;
    const int S = prm.flow_stride, cap = prm.tile_size;
    int ow = prm.out_w, oh = prm.out_h;
    if (ow <= 0 || oh <= 0) { ow = (g0.w + S - 1) / S; oh = (g0.h + S - 1) / S; }
    const int ox0 = prm.out_x0, oy0 = prm.out_y0;
    if (ent.empty() || !ent[0].active) {
        out.field.reset(ox0, oy0, ow, oh);                // all zeros
        return out;
    }
    // number of entries taking part: the prefix with non-empty boxes
    size_t n = 0;
    while (n < ent.size() && ent[n].active) ++n;
    // alt gray pyramid over the base ROIs
    std::vector<Gray16> ag;
    ag.push_back(raw_to_gray(alt, alt.gain, prm.white_level, g0.x0, g0.y0, g0.w, g0.h));
    for (size_t u = 1; u < n; ++u)
        if (ent[u].level != ent[u - 1].level) {
            const Gray16 &B = bp.gray[ent[u].level];
            ag.push_back(downsample(ag.back(), ent[u - 1].factor, B.x0, B.y0, B.w, B.h));
        }
    if (dump) dump->alt_gray = ag;
    // coarse -> fine over the entries
    TileField cur;
    cur.reset(0, 0, 1, 1);                                // the 1x1x3 zero buffer
    TileField init = cur;
    for (int i = (int)n - 1; i >= 0; --i) {
        const Entry &E = ent[i];
        const Gray16 &B = bp.gray[E.level], &A = ag[E.level];
        if (!E.lk) {
            l1_search(B, A, init, E.T, E.n, E.box, cur);
            if (dump) dump->lk_iter.push_back({});
        } else {
            cur.reset(E.box[0], E.box[1], E.box[2] - E.box[0] + 1, E.box[3] - E.box[1] + 1);
            for (int ty = init.y0; ty < init.y0 + init.h; ++ty)
                for (int tx = init.x0; tx < init.x0 + init.w; ++tx)
                    if (tx >= cur.x0 && tx < cur.x0 + cur.w && ty >= cur.y0 && ty < cur.y0 + cur.h)
                        for (int c = 0; c < 3; ++c) cur.at(c, tx, ty) = init.at(c, tx, ty);
            std::vector<TileField> its;
            for (int it = 0; it < E.n; ++it) {
                lk_iterate(bp.grad[E.level], bp.prod[i], E.box, A, E.T, cur);
                if (dump) its.push_back(cur);
            }
            if (dump) dump->lk_iter.push_back(its);
        }
        if (dump) { dump->init.push_back(init); dump->result.push_back(cur); dump->entry_index.push_back(i); }
        if (i == 0) break;
        // hand-over to the next finer entry F = ent[i-1]
        const Entry &F = ent[i - 1];
        const float f = (float)F.factor;
        if (F.T == F.factor * E.T) {
            init = cur;
            if (f != 1.0f)
                for (int c = 0; c < 2; ++c)
                    for (auto &v : init.p[c]) v = f * v;
        } else {
            float gxe, gye;
            global_estimate(cur, gxe, gye);
            const int rate = F.T ? (F.factor * E.T) / F.T : 0;
            upsample_select(cur, rate, bp.gray[F.level], ag[F.level], 0, 0, F.T, F.T, f * gxe, f * gye, f, 1.0f,
                            F.box, init);
        }
    }
    // ---- final regrid onto the flow grid (second UpsampleAlignment call)
    const Entry &E0 = ent[0];
    const int T0 = E0.T;
    const int tile = std::min(2 * S, cap);
    const int shift = (cap - tile) / 2;
    int box[4];
    box[0] = std::max(ox0, (int)std::ceil((double)(T0 * E0.box[0]) / S));
    box[1] = std::max(oy0, (int)std::ceil((double)(T0 * E0.box[1]) / S));
    box[2] = std::min(ox0 + ow - 1, (int)std::floor((double)(T0 + (S - cap) + E0.box[2] * T0) / S) - 1);
    box[3] = std::min(oy0 + oh - 1, (int)std::floor((double)(T0 + (S - cap) + E0.box[3] * T0) / S) - 1);
    if (box[2] < box[0] || box[3] < box[1])
        throw std::runtime_error("flow output grid does not overlap the aligned area (RCam fails the same way)");
    TileField up;
    upsample_select(cur, S ? T0 / S : 0, g0, ag[0], -shift, -shift, S, tile, 0.f, 0.f, 1.0f, -1.0f, box, up);
    if (dump) dump->regrid = up;
    median3x3(up, ox0, oy0, ow, oh, out.field);
    // plane-2 normalisation (AlignBurst): finest entry LK -> x(-1); L1 -> 1/s
    const float s = (alt.gain * 4096.0f) / (float)(prm.white_level + 1);
    const float k2 = E0.lk ? -1.0f : 1.0f / s;
    if (std::fabs(k2 + -1.0f) > 1e-6f)
        for (auto &v : out.field.p[2]) v = k2 * v;
    return out;
}

// ------------------------------------------------------ ConvertAlignment ---
uint16_t float_to_half_wrap(float v) {
    // ConvertAlignmentHalide's float->half: exponent rebias by integer subtraction,
    // mantissa truncated, |v| < 2^-14 -> +0, NO overflow handling (exponent wraps).
    const uint32_t u = f2bits(v);
    const uint32_t sign = (u >> 16) & 0x8000u;
    const int e2 = (int)((u >> 23) & 0xff) - 127 + 15;
    if (e2 <= 0) return 0;
    return (uint16_t)(sign | ((((u & 0x7fffffffu) >> 13) - (112u << 10)) & 0x7fffu));
}

std::vector<uint16_t> to_flow_texture(const Flow &f, float scale_x, float scale_y, bool use_median) {
    const TileField &F = f.field;
    const int W = F.w, H = F.h;
    const int EW = W + 2, EH = H + 2;
    std::vector<float> Mx((size_t)EW * EH), My((size_t)EW * EH);
    auto src = [&](int c, int x, int y) {
        x = clampi(x, 0, W - 1); y = clampi(y, 0, H - 1);
        return F.p[c][(size_t)y * W + x];
    };
    float v[9];
    for (int y = -1; y <= H; ++y)
        for (int x = -1; x <= W; ++x)
            for (int c = 0; c < 2; ++c) {
                float m;
                if (use_median) {
                    int k = 0;
                    for (int a = -1; a <= 1; ++a)
                        for (int b = -1; b <= 1; ++b) v[k++] = src(c, x + b, y + a);
                    m = median9(v[0], v[1], v[2], v[3], v[4], v[5], v[6], v[7], v[8]);
                } else {
                    m = src(c, x, y);
                }
                (c ? My : Mx)[(size_t)(y + 1) * EW + (x + 1)] = m * (c ? scale_y : scale_x);
            }
    std::vector<uint16_t> tex((size_t)W * H * 4);
    for (int y = 0; y < H; ++y)
        for (int x = 0; x < W; ++x) {
            float lox = 0, hix = 0, loy = 0, hiy = 0;
            for (int a = 0; a < 3; ++a)
                for (int b = 0; b < 3; ++b) {
                    const float mx = Mx[(size_t)(y + a) * EW + (x + b)];
                    const float my = My[(size_t)(y + a) * EW + (x + b)];
                    if (a == 0 && b == 0) { lox = hix = mx; loy = hiy = my; continue; }
                    lox = fmin_(lox, mx); hix = fmax_(hix, mx);
                    loy = fmin_(loy, my); hiy = fmax_(hiy, my);
                }
            const float ex = hix - lox, ey = hiy - loy;
            const float z = std::sqrt(fmaf_(ex, ex, ey * ey));   // fmadd: ex*ex + (ey*ey rounded)
            uint16_t *t = &tex[((size_t)y * W + x) * 4];
            t[0] = float_to_half_wrap(Mx[(size_t)(y + 1) * EW + (x + 1)]);
            t[1] = float_to_half_wrap(My[(size_t)(y + 1) * EW + (x + 1)]);
            t[2] = float_to_half_wrap(z);
            t[3] = 0;
        }
    return tex;
}

}  // namespace ra63
