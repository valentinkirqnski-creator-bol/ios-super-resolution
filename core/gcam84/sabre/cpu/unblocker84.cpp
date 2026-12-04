// COPIED from C:/Users/valen/gcam84_repro/sabre/unblocker/unblocker84.cpp (the reference program sabre84, our own clean-room C++,
// snapshot 2026-12-03 20:20) for the app; see core/gcam84/sabre/README.md "Changes to the copied files".
// unblocker84.cpp - see unblocker84.h and SPEC.md.
//
// All stages work on the Bayer quad grid (PW x PH = W/2 x H/2); every read outside it is reflected with the edge
// sample repeated (q = -1 -> 0, q = PW -> PW-1), per quad, so the CFA phase never changes.
//   1. greens g1, g2 of each quad; their rounded mean  L = (g1 + g2 + 1) >> 1
//   2. low-pass of L: vertical   V = (((L[y-1] + L[y+1]) >> 1) + L[y] + 1) >> 1
//                     horizontal Bq = (((V[x-1] + V[x+1] + 1) >> 1) + V[x]) >> 1
//   3. per tile (tile x tile quads): A = the 2*tile^2 greens, B = the tile^2 low-pass values
//        var = floor((N*sum(x^2) - sum(x)^2 + N^2/2) / N^2),  meanA = floor((sum + N/2) / N)
//        noise = read + shot * max(meanA - black, 0)                (one rounding: fused)
//        num   = varA - 4 * noise                                   (fused)
//        u     = varB == 0 ? (num > 0 ? scale : 0) : scale * (sqrt(max(num, 0) / (varB * 128/9)) - offset)
//        score = trunc(255 * clamp(u, 0, 1))
//   4. output = separable [1 2 1] blur of the score grid; the scores of the ring of tiles just outside the grid
//      (tile -1 and tile OW / OH) are computed by step 3 from the reflected quads like any other tile:
//        vertical   C = (((S[y-1] + S[y+1]) >> 1) + S[y] + 1) >> 1
//        horizontal O = (((C[x-1] + C[x+1] + 1) >> 1) + C[x]) >> 1
#include "unblocker84.h"

#include <algorithm>
#include <cmath>
// Bit-exactness: IEEE float / double, no contraction of a*b+c (PC: -ffp-contract=off; Xcode: these pragmas).
#if defined(__clang__)
#pragma clang fp contract(off)
#pragma STDC FP_CONTRACT OFF
#endif

namespace sabre84 {

namespace {

inline int reflect(int q, int n) {          // edge-repeating reflection, any distance
    const int p = 2 * n;
    q %= p;
    if (q < 0) q += p;
    return q < n ? q : p - 1 - q;
}

inline int64_t floor_div(int64_t a, int64_t b) {
    int64_t q = a / b;
    if ((a % b != 0) && ((a < 0) != (b < 0))) --q;
    return q;
}

inline int halve_dn(int a, int b) { return (a + b) >> 1; }       // floor((a+b)/2)
inline int halve_up(int a, int b) { return (a + b + 1) >> 1; }   // floor((a+b+1)/2)

}  // namespace

void unblocker84_sized(const uint16_t* raw, int W, int H, ptrdiff_t stride, const Unblocker84Params& p,
                       int OW, int OH, uint8_t* out) {
    const int PW = W / 2, PH = H / 2, T = p.tile;
    if (OW <= 0 || OH <= 0) return;
    if (PW <= 0 || PH <= 0 || T <= 0) {
        std::fill(out, out + (size_t)OW * OH, 0);
        return;
    }
    // green sites inside a quad, (x, y)
    const int g1x = p.green_on_even ? 0 : 1, g1y = 0;
    const int g2x = p.green_on_even ? 1 : 0, g2y = 1;

    // Tiles -1 .. OW (x) and -1 .. OH (y) are scored: the outer ring only feeds the final blur.  They cover quads
    // q0 .. q0 + R - 1 with q0 = -T (tiles beyond the image read reflected quads); the low-pass needs one more quad
    // on each side.
    const int SW = OW + 2, SH = OH + 2;
    const int RW = SW * T, RH = SH * T, q0 = -T;
    const int LW = RW + 2, LH = RH + 2;                       // L / V planes cover quads q0-1 .. q0+R
    std::vector<int> g1v((size_t)RW * RH), g2v((size_t)RW * RH), Lp((size_t)LW * LH), Vp((size_t)LW * RH);
    std::vector<int> colx(LW), rowy(LH);
    for (int i = 0; i < LW; ++i) colx[i] = reflect(q0 - 1 + i, PW);
    for (int j = 0; j < LH; ++j) rowy[j] = reflect(q0 - 1 + j, PH);
    for (int j = 0; j < LH; ++j) {
        const int qy = rowy[j];
        const uint16_t* r1 = raw + (ptrdiff_t)(2 * qy + g1y) * stride;
        const uint16_t* r2 = raw + (ptrdiff_t)(2 * qy + g2y) * stride;
        for (int i = 0; i < LW; ++i) {
            const int qx = colx[i];
            const int a = r1[2 * qx + g1x], b = r2[2 * qx + g2x];
            Lp[(size_t)j * LW + i] = halve_up(a, b);
            if (i >= 1 && i <= RW && j >= 1 && j <= RH) {
                g1v[(size_t)(j - 1) * RW + (i - 1)] = a;
                g2v[(size_t)(j - 1) * RW + (i - 1)] = b;
            }
        }
    }
    for (int j = 0; j < RH; ++j)
        for (int i = 0; i < LW; ++i) {
            const int up = Lp[(size_t)j * LW + i], mid = Lp[(size_t)(j + 1) * LW + i], dn = Lp[(size_t)(j + 2) * LW + i];
            Vp[(size_t)j * LW + i] = halve_up(halve_dn(up, dn), mid);
        }

    const int64_t NA = 2LL * T * T, NB = (int64_t)T * T;
    const float k_white = 128.0f / 9.0f;    // variance of white noise through stage 1+2 is 9/128 of the input's
    std::vector<uint8_t> score((size_t)SW * SH);             // tile (tx, ty) at [(ty + 1) * SW + tx + 1]
    for (int ty = 0; ty < SH; ++ty)
        for (int tx = 0; tx < SW; ++tx) {
            int64_t sa = 0, qa = 0, sb = 0, qb = 0;
            for (int y = ty * T; y < ty * T + T; ++y) {
                const int* r1 = &g1v[(size_t)y * RW];
                const int* r2 = &g2v[(size_t)y * RW];
                const int* rv = &Vp[(size_t)y * LW + 1];
                for (int x = tx * T; x < tx * T + T; ++x) {
                    const int64_t a = r1[x], b = r2[x];
                    const int64_t c = halve_dn(halve_up(rv[x - 1], rv[x + 1]), rv[x]);
                    sa += a + b;
                    qa += a * a + b * b;
                    sb += c;
                    qb += c * c;
                }
            }
            const int64_t varA = floor_div(NA * qa - sa * sa + NA * NA / 2, NA * NA);
            const int64_t varB = floor_div(NB * qb - sb * sb + NB * NB / 2, NB * NB);
            const int64_t meanA = floor_div(sa + NA / 2, NA);
            float sig = (float)meanA - p.black_level_green;
            sig = sig > 0.0f ? sig : 0.0f;
            const float noise = std::fmaf(p.shot_noise_factor, sig, p.read_noise_var);
            const float num = std::fmaf(noise, -4.0f, (float)varA);
            float u;
            if (varB == 0) {
                u = num > 0.0f ? p.scale : 0.0f;
            } else {
                const float den = (float)varB * k_white;
                u = p.scale * (std::sqrt((num > 0.0f ? num : 0.0f) / den) - p.offset);
            }
            u = u < 1.0f ? u : 1.0f;
            u = u > 0.0f ? u : 0.0f;
            score[(size_t)ty * SW + tx] = (uint8_t)(int)(u * 255.0f);
        }

    auto S = [&](int x, int y) { return (int)score[(size_t)(y + 1) * SW + (x + 1)]; };
    for (int ty = 0; ty < OH; ++ty)
        for (int tx = 0; tx < OW; ++tx) {
            auto col = [&](int x) { return halve_up(halve_dn(S(x, ty - 1), S(x, ty + 1)), S(x, ty)); };
            out[(size_t)ty * OW + tx] = (uint8_t)halve_dn(halve_up(col(tx - 1), col(tx + 1)), col(tx));
        }
}

void unblocker84(const uint16_t* raw, int W, int H, ptrdiff_t stride, const Unblocker84Params& p,
                 std::vector<uint8_t>& out, int& OW, int& OH) {
    const int T = p.tile > 0 ? p.tile : 1;
    OW = (W / 2 + T - 1) / T;
    OH = (H / 2 + T - 1) / T;
    out.assign((size_t)std::max(OW, 0) * std::max(OH, 0), 0);
    unblocker84_sized(raw, W, H, stride, p, OW, OH, out.data());
}

Unblocker84Params unblocker84_params_from_dng(Cfa84 cfa, const float black[4], int white, const float S[4],
                                              const float O[4], int tile, float scale, float offset) {
    // green sites in quad raster order (0:(0,0) 1:(1,0) 2:(0,1) 3:(1,1))
    const bool goe = (cfa == Cfa84::GRBG || cfa == Cfa84::GBRG);
    const int ga = goe ? 0 : 1, gb = goe ? 3 : 2;
    Unblocker84Params p;
    p.tile = tile;
    p.scale = scale;
    p.offset = offset;
    p.green_on_even = goe;
    p.black_level_green = (black[ga] + black[gb]) * 0.5f;
    const float range = (float)white - p.black_level_green;
    const float s_g = (S[ga] + S[gb]) / 2.0f;
    const float o_g = (O[ga] + O[gb]) / 2.0f;
    p.shot_noise_factor = s_g * range;
    p.read_noise_var = o_g * (range * range);
    return p;
}

}  // namespace sabre84
