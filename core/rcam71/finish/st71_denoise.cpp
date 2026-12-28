// Stage LumaDenoise: RCam 7.1.015 the 7.1 library, Halide pipeline at 0x11f81c0 (closure body 0x11f96b4).
//
// the reference's signature, as the pipeline reads it (x0 is the user context; names are from the pipeline's error
// strings):
//   x1  input          halide_buffer_t  i16 [H][W]    luma, any extent (accesses are clamped to it)
//   x2, x3                                            not read
//   x4  strength       halide_buffer_t  f32 [4]       per pyramid level, 0 = finest
//   x5  revert_factor  halide_buffer_t  f32 [4]       per level
//   x6  output_i$3     halide_buffer_t  i16 [OH][OW]  constraints OW % 128 == 0, OH % 16 == 0
//   s0  shot noise (float), s1 read noise (float)
// The call log shows x7 == x6; that is a stale register.
//
// Level parameters (float32; sat16f = fmin 32767 / fmax -32768 / fcvtzs; sat32r = sat32_rounded in f71_common.h):
//   s2 = st_k^2;  sh = fmax(s2 * shot, 0);  rd = fmax(s2 * read, 0)
//   levels 1..3: filter A = (sat16f(rint(64 sh)), sat32r(rint(0.25 rd))), filter B = (sat16f(rint(256 sh)), sat32r(rint(rd)))
//   level 0:     filter A = (sat16f(rint(32 sh)), sat32r(rint(0.125 rd))), filter B = (sat16f(rint(128 sh)), sat32r(rint(0.5 rd)))
//   rev_k = fcvtzu(clamp(revert_factor_k, 0, 1) * 65535), NaN -> 0
// Pyramid (only the input is clamped; everything else is on Halide's infinite domain):
//   L0 = input;  L_{k+1}(i, j) = (sum of the aligned 2x2 block (2i..2i+1, 2j..2j+1) of L_k + 2) >> 2
//   coarse to fine, k = 3, 2, 1, 0:
//     I_3 = L_3;  I_k = sqadd16(L_k, up(sqsub16(O_{k+1}, L_{k+1})))
//       up: vertical weights (1,3) / (3,1), then horizontal (1,3) / (3,1), (sum + 8) >> 4, truncated to 16 bits
//     if st_k > 0:  G = filterA(I_k);  F = filterB(G);  O_k = lerp(F, I_k, rev_k)   else O_k = I_k
//       lerp on biased u16 values: t = F' (65535 - w) + I' w + 0x8000;  (t + (t >> 16)) >> 16
//   output = O_0
// Filter on levels 1..3 (nlm8, step 2 for A, step 1 for B): the 8 neighbours at +-step.
//   T = sqadd32((max(c, 0) * shot_q) >> 8, read_q)
//   Patch distance per neighbour, taps +-1: per row r = urhadd(urhadd(|dx-1|, |dx+1|), |dx0|);
//   d = (r_0 + urhadd(r_-1, r_+1) + 1) >> 1;  D2 = d * d as u32
//   accept A: T >= (int32)D2;  accept B: T >= D2 >> 2;  use set A when it holds >= 1 neighbour
//   n = count + 1 (the centre), sum = sum of accepted samples + c
//   out = sat16(int32((int32(sum * recip[n]) + 0x4000)) >> 15), recip[n] = (32768 + n / 2) / n
// Filter on level 0 (pair filter, step 2 for A, step 1 for B): 4 symmetric pairs (s,0), (s,s), (s,-s), (0,s).
//   The sample is srhadd(P(-d), P(+d)).  The patch tap is |P - srhadd(P(-d), P(+d))|, combined as above.
//   An accepted pair has weight 2.  Use set A when its count != 0.  n = count | 1.
//
// NaN strength: when the maximum strength is NaN, the reference skips initialising the reciprocal table and the revert
// factors and reads whatever is on the stack (its output then depends on earlier calls).  That case cannot be
// reproduced.  Here a level with !(st_k > 0), NaN included, is passed through.
#include "f71_common.h"
#include "f71_par.h"
#include "st71_stages.h"

namespace f71 {
using namespace fc;

namespace {

// A plane on the padded domain: index (y, x) <-> absolute coordinate (y - m, x - m) at this level.
struct Pl {
    int w = 0, h = 0;
    std::vector<int16_t> d;
    Pl() {}
    Pl(int w_, int h_) : w(w_), h(h_), d((size_t)w_ * h_) {}
    int16_t at(int y, int x) const {   // clamped access (only reached in the garbage border)
        y = std::min(std::max(y, 0), h - 1);
        x = std::min(std::max(x, 0), w - 1);
        return d[(size_t)y * w + x];
    }
    int16_t& ref(int y, int x) { return d[(size_t)y * w + x]; }
};

struct FiltP { int32_t shot_q, read_q; };

void level_params(float st, float shot, float read, int k, FiltP& A, FiltP& B) {
    float s2 = st * st;
    float sh = a_fmax(s2 * shot, 0.0f);
    float rd = a_fmax(s2 * read, 0.0f);
    float ka, kb, ra, rb;
    if (k == 0) { ka = 32.0f; kb = 128.0f; ra = 0.125f; rb = 0.5f; }
    else { ka = 64.0f; kb = 256.0f; ra = 0.25f; rb = 1.0f; }
    A.shot_q = sat16_float(frinti(ka * sh));
    B.shot_q = sat16_float(frinti(kb * sh));
    A.read_q = sat32_rounded(frinti(ra * rd));
    B.read_q = sat32_rounded(frinti(rb * rd));
}

uint32_t rev_q(float rv) {
    float v = a_fmax(a_fmin(rv, 1.0f), 0.0f);
    return fcvtzu(v * 65535.0f);
}

inline int32_t urh(int32_t a, int32_t b) { return (a + b + 1) >> 1; }

inline int16_t out16(int64_t s, int n) {
    n = std::min(std::max(n, 1), 9);
    const int64_t r = (32768 + n / 2) / n;
    int32_t v = wrap32((int64_t)wrap32(s * r) + 0x4000) >> 15;
    return sat16(v);
}

inline int32_t thresh(int16_t c, const FiltP& p) {
    int32_t t = ((int32_t)std::max<int16_t>(c, 0) * p.shot_q) >> 8;
    return sat32((int64_t)t + p.read_q);
}

// Both filters are evaluated per pixel on the plane's interior.  The outer BORDER pixels are copied
// unfiltered: they are garbage, but they lie far outside the receptive field of the output window.
const int BORDER = 4;

// The patch distance of a neighbour offset is a 3x3 aggregate of per-pixel taps: per row r = urh(urh(t(x-1), t(x+1)),
// t(x)), then d = (r(y) + urh(r(y-1), r(y+1)) + 1) >> 1.  Each tap and each row value is computed once per row band
// and reused by the 3x3 neighbourhood (app speed; the same integer operations as evaluating them per pixel, so the
// result is identical).  Bands of rows run in parallel.
//   tap(i, off): the tap value at flat index i;  smp(i, off): the neighbour sample;  wgt: its weight (1 or 2)
template <class Tap, class Smp>
void nlm_band(const Pl& P, Pl& O, const FiltP& prm, const ptrdiff_t* offs, int noff, Tap tap, Smp smp, int wgt,
              bool pair_rule) {
    const int w = P.w, h = P.h;
    const int16_t* p = P.d.data();
    const int X0 = BORDER, X1 = w - BORDER, nx = X1 - X0;
    par_rows(h - 2 * BORDER, [&](int r0, int r1) {
        const int Y0 = BORDER + r0, Y1 = BORDER + r1;
        // ring of 3 row-value rows per offset (rows y-1, y, y+1), u16 (taps and row values are <= 65535)
        std::vector<uint16_t> ring((size_t)noff * 3 * nx), trow((size_t)nx + 2);
        std::vector<int32_t> sA(nx), sB(nx), nA(nx), nB(nx);
        auto make_row = [&](int k, int yy) {   // row values of offset k on row yy -> ring slot yy % 3
            const ptrdiff_t off = offs[k];
            const size_t base = (size_t)yy * w + (X0 - 1);
            for (int i = 0; i < nx + 2; ++i) trow[i] = (uint16_t)tap(base + i, off);
            uint16_t* r = &ring[((size_t)k * 3 + (size_t)(yy % 3)) * nx];
            for (int i = 0; i < nx; ++i) r[i] = (uint16_t)urh(urh(trow[i], trow[i + 2]), trow[i + 1]);
        };
        for (int k = 0; k < noff; ++k) { make_row(k, Y0 - 1); make_row(k, Y0); }
        for (int y = Y0; y < Y1; ++y) {
            std::fill(sA.begin(), sA.end(), 0); std::fill(sB.begin(), sB.end(), 0);
            std::fill(nA.begin(), nA.end(), 0); std::fill(nB.begin(), nB.end(), 0);
            const int16_t* prow = p + (size_t)y * w + X0;
            for (int k = 0; k < noff; ++k) {
                make_row(k, y + 1);
                const uint16_t* rm = &ring[((size_t)k * 3 + (size_t)((y - 1) % 3)) * nx];
                const uint16_t* rc = &ring[((size_t)k * 3 + (size_t)(y % 3)) * nx];
                const uint16_t* rp = &ring[((size_t)k * 3 + (size_t)((y + 1) % 3)) * nx];
                const ptrdiff_t off = offs[k];
                const size_t base = (size_t)y * w + X0;
                for (int i = 0; i < nx; ++i) {
                    const int32_t d = ((int32_t)rc[i] + urh(rm[i], rp[i]) + 1) >> 1;
                    const uint32_t D2 = (uint32_t)d * (uint32_t)d;
                    const int32_t t = thresh(prow[i], prm);
                    const int32_t sm = smp(base + i, off);
                    const int32_t a = ((int64_t)t >= (int64_t)(int32_t)D2) ? wgt : 0;
                    const int32_t b = ((int64_t)t >= (int64_t)(D2 >> 2)) ? wgt : 0;
                    sA[i] += a * sm; nA[i] += a;
                    sB[i] += b * sm; nB[i] += b;
                }
            }
            int16_t* orow = O.d.data() + (size_t)y * w + X0;
            for (int i = 0; i < nx; ++i) {
                const int16_t c = prow[i];
                if (!pair_rule) {
                    const bool use = nA[i] >= 1;
                    orow[i] = out16((int64_t)(use ? sA[i] : sB[i]) + c, (use ? nA[i] : nB[i]) + 1);
                } else {
                    const bool use = nA[i] != 0;
                    orow[i] = out16((int64_t)(use ? sA[i] : sB[i]) + c, (use ? nA[i] : nB[i]) | 1);
                }
            }
        }
    }, 32);
}

// levels 1..3
Pl nlm8(const Pl& P, const FiltP& prm, int step) {
    Pl O = P;
    const int16_t* p = P.d.data();
    const int w = P.w;
    ptrdiff_t offs[8];
    int n = 0;
    for (int dy = -step; dy <= step; dy += step)
        for (int dx = -step; dx <= step; dx += step)
            if (dy || dx) offs[n++] = (ptrdiff_t)dy * w + dx;
    nlm_band(P, O, prm, offs, 8,
             [p](size_t i, ptrdiff_t off) { return std::abs((int32_t)p[i] - (int32_t)p[i + off]); },
             [p](size_t i, ptrdiff_t off) { return (int32_t)p[i + off]; }, 1, false);
    return O;
}

// level 0
Pl nlm_pair(const Pl& P, const FiltP& prm, int step) {
    Pl O = P;
    const int16_t* p = P.d.data();
    const int w = P.w;
    const int pairs[4][2] = {{step, 0}, {step, step}, {step, -step}, {0, step}};
    ptrdiff_t offs[4];
    for (int k = 0; k < 4; ++k) offs[k] = (ptrdiff_t)pairs[k][0] * w + pairs[k][1];
    auto mid = [p](size_t i, ptrdiff_t off) { return (int32_t)rhadd(p[i - off], p[i + off]); };
    nlm_band(P, O, prm, offs, 4,
             [p, mid](size_t i, ptrdiff_t off) { return std::abs((int32_t)p[i] - mid(i, off)); },
             mid, 2, true);
    return O;
}

Pl lerp(const Pl& F, const Pl& I, uint32_t wq) {
    Pl O(F.w, F.h);
    par_rows(O.h, [&](int r0, int r1) {
    for (size_t i = (size_t)r0 * O.w; i < (size_t)r1 * O.w; ++i) {
        const uint64_t a = (uint64_t)((int32_t)F.d[i] + 32768), b = (uint64_t)((int32_t)I.d[i] + 32768);
        const uint64_t t = a * (65535u - wq) + b * wq + 0x8000u;
        O.d[i] = (int16_t)(int32_t)((((t + (t >> 16)) >> 16) & 0xffff) - 32768);
    }
    });
    return O;
}

Pl down(const Pl& a) {
    Pl o(a.w / 2, a.h / 2);
    par_rows(o.h, [&](int r0, int r1) {
    for (int y = r0; y < r1; ++y)
        for (int x = 0; x < o.w; ++x) {
            int32_t s = (int32_t)a.d[(size_t)(2 * y) * a.w + 2 * x] + a.d[(size_t)(2 * y) * a.w + 2 * x + 1] +
                        a.d[(size_t)(2 * y + 1) * a.w + 2 * x] + a.d[(size_t)(2 * y + 1) * a.w + 2 * x + 1];
            o.d[(size_t)y * o.w + x] = (int16_t)((s + 2) >> 2);
        }
    });
    return o;
}

// fine + up(sqsub16(Oc, Lc))
Pl up_add(const Pl& fine, const Pl& Oc, const Pl& Lc) {
    const int cw = Oc.w, ch = Oc.h;
    std::vector<int32_t> D((size_t)cw * ch);
    for (size_t i = 0; i < D.size(); ++i) D[i] = sqsub16(Oc.d[i], Lc.d[i]);
    auto Dat = [&](int j, int i) {
        j = std::min(std::max(j, 0), ch - 1);
        i = std::min(std::max(i, 0), cw - 1);
        return D[(size_t)j * cw + i];
    };
    Pl O(fine.w, fine.h);
    par_rows(fine.h, [&](int r0, int r1) {
    for (int y = r0; y < r1; ++y) {
        const int j = y >> 1;
        for (int x = 0; x < fine.w; ++x) {
            const int i = x >> 1;
            auto V = [&](int ii) {
                return (y & 1) ? 3 * Dat(j, ii) + Dat(j + 1, ii) : Dat(j - 1, ii) + 3 * Dat(j, ii);
            };
            const int32_t u = (x & 1) ? (3 * V(i) + V(i + 1) + 8) >> 4 : (V(i - 1) + 3 * V(i) + 8) >> 4;
            O.d[(size_t)y * fine.w + x] = sqadd16(fine.d[(size_t)y * fine.w + x], wrap16(u));
        }
    }
    });
    return O;
}

}  // namespace

int luma_denoise(const int16_t* in, int W, int H, const float strength[4], const float revert_factor[4],
                 float shot_noise, float read_noise, int16_t* out, int OW, int OH) {
    return luma_denoise_rows(in, W, H, strength, revert_factor, shot_noise, read_noise, out, OW, OH, 0, OH);
}

// Output rows [y0, y1) only (y0, y1 multiples of 16; the other rows of out are not written).  The padded domain is
// the window's rows +- M on the same absolute grid (y0 % 8 == 0 keeps every level's 2x2 blocks aligned), and M is far
// wider than the receptive field, so the rows are identical to the whole-image call's.
int luma_denoise_rows(const int16_t* in, int W, int H, const float strength[4], const float revert_factor[4],
                      float shot_noise, float read_noise, int16_t* out, int OW, int OH, int y0, int y1) {
    if (W < 1 || H < 1 || OW < 1 || OH < 1) return -1;
    if (OW % 128 != 0 || OH % 16 != 0) return -8;
    if (y0 < 0 || y1 > OH || y0 > y1 || y0 % 16 != 0 || (y1 % 16 != 0 && y1 != OH)) return -9;
    if (y0 == y1) return 0;
    const int WH = y1 - y0;
    // Padded domain [-M, OW + M) x [-M, OH + M).  M is a multiple of 8, so the 2x2 blocks of every level stay
    // aligned to the absolute coordinates, and it is far wider than the pipeline's receptive field (~130 px).
    // The clamped-access garbage that starts at the padded border never reaches the output window.
    const int M = 256;
    Pl L[4];
    L[0] = Pl(OW + 2 * M, WH + 2 * M);
    for (int y = 0; y < L[0].h; ++y) {
        const int sy = std::min(std::max(y0 + y - M, 0), H - 1);
        for (int x = 0; x < L[0].w; ++x) L[0].ref(y, x) = in[(size_t)sy * W + std::min(std::max(x - M, 0), W - 1)];
    }
    for (int k = 0; k < 3; ++k) L[k + 1] = down(L[k]);
    Pl O;
    for (int k = 3; k >= 0; --k) {
        Pl I = (k == 3) ? L[3] : up_add(L[k], O, L[k + 1]);
        if (!(strength[k] > 0.0f)) {
            O = std::move(I);
            continue;
        }
        FiltP A, B;
        level_params(strength[k], shot_noise, read_noise, k, A, B);
        Pl G = (k > 0) ? nlm8(I, A, 2) : nlm_pair(I, A, 2);
        Pl F = (k > 0) ? nlm8(G, B, 1) : nlm_pair(G, B, 1);
        O = lerp(F, I, rev_q(revert_factor[k]));
    }
    for (int y = 0; y < WH; ++y)
        std::memcpy(out + (size_t)(y0 + y) * OW, &O.d[(size_t)(y + M) * O.w + M], sizeof(int16_t) * OW);
    return 0;
}

}  // namespace f71
