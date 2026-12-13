// COPIED from scratchpad/mfm63_repro/src/unblocker.cpp (the reference program, our own clean-room C++), wrapped in
// namespace mfm63 for the app; see core/rcam63/mfm/README.md for every change.
// unblocker.cpp - see unblocker.h.  Stages (all integer except the per-tile score):
//  1. mosaic read with the quad index mirrored at the borders (CFA phase kept);
//  2. average green per quad, (g1 + g2 + 1) >> 1;
//  3. blur of the average green: rounding-halving [1 2 1] vertically, then horizontally;
//  4. per tile of tile x tile quads: window A = the 2*tile^2 individual greens, window B = the tile^2 blurred
//     averages; integer variances Var = floor((N*S2 - S^2 + N^2/2) / N^2), mean_A = floor((S + N/2) / N);
//     score = clamp(scale * (sqrt(max(VarA - 4 * (noise_offset + noise_scale * max(meanA - black, 0)), 0)
//                                  / (VarB * 128/9)) - offset), 0, 1) * 255, truncated (VarB == 0: scale if the
//     numerator is positive, else 0);
//  5. output = the same rounding-halving [1 2 1] blur (vertical, then horizontal) of the tile scores; the scores
//     of tiles -1 and OW are computed the same way from the mirrored mosaic.
#include "unblocker.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>

#include "../../../parallel.h"
// Bit-exactness: IEEE float / double, no contraction of a*b+c (PC: -ffp-contract=off; Xcode: these pragmas).
#if defined(__clang__)
#pragma clang fp contract(off)
#pragma STDC FP_CONTRACT OFF
#endif

namespace mfm63 {

namespace {
inline int mirror(int q, int n) {
    if (n <= 0) return 0;
    const int p = 2 * n;
    q %= p;
    if (q < 0) q += p;
    return q < n ? q : p - 1 - q;
}
inline int halve(int a, int b) { return (a + b + 1) >> 1; }
inline long long fdiv(long long n, long long d) {
    long long q = n / d;
    if ((n % d != 0) && ((n < 0) != (d < 0))) --q;
    return q;
}
}  // namespace

void unblocker_core(const uint16_t *raw, int W, int H, const UnblockerParams &p, std::vector<uint8_t> &out, int &OW, int &OH) {
    const int PW = W / 2, PH = H / 2, T = p.tile;
    OW = (PW + T - 1) / T;
    OH = (PH + T - 1) / T;
    const int ga_x = p.green_on_even ? 0 : 1, ga_y = 0;        // first green site in the quad
    const int gb_x = p.green_on_even ? 1 : 0, gb_y = 1;        // second green site
    // Speed (same values): the mirrored quad indices are tabulated once instead of a modulo per read, the average
    // green of a quad is computed once instead of three times, and rows / tile rows run on the thread pool. Every
    // value is integer up to the per-tile score, which is computed per tile exactly as before, so the order in which
    // the rows run changes nothing.
    // vertical then horizontal rounding-halving blur over quads -T-1 .. (O+1)*T
    const int qx0 = -T - 1, qy0 = -T - 1, QW = (OW + 2) * T + 2, QH = (OH + 2) * T + 2;
    std::vector<int> mxq((size_t)QW), myq((size_t)QH + 2);   // raw X / Y of the quad's (0,0) site
    for (int i = 0; i < QW; ++i) mxq[(size_t)i] = 2 * mirror(qx0 + i, PW);
    for (int j = 0; j < QH + 2; ++j) myq[(size_t)j] = 2 * mirror(qy0 - 1 + j, PH);
    // AG (average green) of quads qy0-1 .. qy0+QH (rows), qx0 .. qx0+QW-1 (columns)
    std::vector<int> ag((size_t)QW * (QH + 2));
    hhsr::parallel_rows(QH + 2, 0, [&](int j) {
        const uint16_t *ra = raw + (size_t)(myq[(size_t)j] + ga_y) * W + ga_x;
        const uint16_t *rb = raw + (size_t)(myq[(size_t)j] + gb_y) * W + gb_x;
        int *o = &ag[(size_t)j * QW];
        for (int i = 0; i < QW; ++i) {
            const int X = mxq[(size_t)i];
            o[i] = (int)(((long long)ra[X] + (long long)rb[X] + 1) >> 1);
        }
    });
    std::vector<int> vb((size_t)QW * QH);
    hhsr::parallel_rows(QH, 0, [&](int j) {   // quad row qy = qy0 + j: AG rows qy - 1, qy + 1, qy = ag rows j, j + 2, j + 1
        const int *up = &ag[(size_t)j * QW], *dn = &ag[(size_t)(j + 2) * QW], *md = &ag[(size_t)(j + 1) * QW];
        int *o = &vb[(size_t)j * QW];
        for (int i = 0; i < QW; ++i) o[i] = halve(halve(up[i], dn[i]), md[i]);
    });
    auto VB = [&](int qx, int qy) { return vb[(size_t)(qy - qy0) * QW + (qx - qx0)]; };
    auto BL = [&](int qx, int qy) { return (long long)halve(halve(VB(qx - 1, qy), VB(qx + 1, qy)), VB(qx, qy)); };
    const int SW = OW + 2, SH = OH + 2;
    std::vector<int> score((size_t)SW * SH);
    const long long NA = 2LL * T * T, NB = (long long)T * T;
    hhsr::parallel_rows(OH + 2, 0, [&](int tyi) {   // tile rows in parallel (each writes its own score row)
        const int ty = tyi - 1;
        for (int tx = -1; tx <= OW; ++tx) {
            long long SA = 0, SA2 = 0, SB = 0, SB2 = 0;
            for (int y = 0; y < T; ++y) {
                const int qy = ty * T + y;
                const int Y = myq[(size_t)(qy - qy0 + 1)];
                const uint16_t *r0 = raw + (size_t)Y * W, *r1 = raw + (size_t)(Y + 1) * W;
                for (int x = 0; x < T; ++x) {
                    const int qx = tx * T + x;
                    const int X = mxq[(size_t)(qx - qx0)];
                    // window A reads the quad's two green sites. RCam reads (1,0) and (0,1) whatever green_on_even says:
                    // the greens of its BGGR shader variant (and RGGB), but red and blue on a GRBG / GBRG sensor, whose
                    // "green" variance then fires the unblocker almost everywhere. Same values for BGGR / RGGB.
                    const long long a = r0[X + ga_x], b = r1[X + gb_x], c = BL(qx, qy);
                    SA += a + b; SA2 += a * a + b * b;
                    SB += c; SB2 += c * c;
                }
            }
            const long long varA = fdiv(NA * SA2 - SA * SA + NA * NA / 2, NA * NA);
            const long long varB = fdiv(NB * SB2 - SB * SB + NB * NB / 2, NB * NB);
            const long long meanA = fdiv(SA + NA / 2, NA);
            const float denom = (float)varB * (128.0f / 9.0f);
            float sig = (float)meanA - p.black;
            sig = sig > 0.0f ? sig : 0.0f;
            const float nvar = std::fmaf(p.noise_scale, sig, p.noise_offset);
            const float num0 = std::fmaf(nvar, -4.0f, (float)varA);
            const float num = num0 > 0.0f ? num0 : 0.0f;
            float u;
            if (varB == 0) u = num0 > 0.0f ? p.scale : 0.0f;
            else u = p.scale * (std::sqrt(num / denom) - p.offset);
            u = u < 1.0f ? u : 1.0f;
            u = u > 0.0f ? u : 0.0f;
            score[(size_t)(ty + 1) * SW + (tx + 1)] = (int)(u * 255.0f);
        }
    });
    out.assign((size_t)OW * OH, 0);
    auto SC = [&](int x, int y) { return score[(size_t)(y + 1) * SW + (x + 1)]; };
    for (int ty = 0; ty < OH; ++ty)
        for (int tx = 0; tx < OW; ++tx) {
            auto vc = [&](int x) { return halve(halve(SC(x, ty - 1), SC(x, ty + 1)), SC(x, ty)); };
            out[(size_t)ty * OW + tx] = (uint8_t)halve(halve(vc(tx - 1), vc(tx + 1)), vc(tx));
        }

}

}  // namespace mfm63
