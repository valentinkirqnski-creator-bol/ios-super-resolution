// Stage: 17x17x17 3D LUT on 12-bit int16 RGB (RCam Apply3DLutHalide equivalent).
// Grid step 256: cell index i = clamp(v >> 8, 0, 16), neighbour min(i + 1, 16), fraction f = v & 0xff (8 bits, taken
// from the raw value even when the index is clamped).  Interpolation is separable in int16 wrap-around arithmetic with
// rounding (d*f + 128) >> 8 at every step: first along one axis for the 4 corner pairs, then a bilinear step
// written as a + d1 + ((c - a - d1 + d2) * f2 + 128) >> 8.
#include "st71_lf_common.h"
#include "st71_lf.h"

namespace f71lf {

static inline int16_t lerp8(int16_t a, int16_t b, int f) {
    int16_t d = (int16_t)(b - a);
    return (int16_t)(a + (int16_t)(((int32_t)d * f + 128) >> 8));
}

// lut: planar int16 [3][17][17][17] with dim0 (fastest) .. dim2; lut(d0,d1,d2,c)
void apply_lut3d(const int16_t* in, int W, int H, const int16_t* lut, int16_t* out) {
    static const int P[6][3] = {{0, 1, 2}, {0, 2, 1}, {1, 0, 2}, {1, 2, 0}, {2, 0, 1}, {2, 1, 0}};
    const int* pm = P[0];   // lut dim d <- input channel d
    const int* qo = P[0];   // interpolate along dim 0 (R), then 1 (G), then 2 (B)
    const size_t n = (size_t)W * H;
    auto L = [&](int i0, int i1, int i2, int c) { return lut[(((size_t)c * 17 + i2) * 17 + i1) * 17 + i0]; };
    for (size_t p = 0; p < n; ++p) {
        int idx[3], nx[3], fr[3];
        for (int dd = 0; dd < 3; ++dd) {
            int v = in[pm[dd] * n + p];
            int i = v >> 8;
            i = std::min(i, 16);
            i = std::max(i, 0);
            idx[dd] = i;
            nx[dd] = std::min(i + 1, 16);
            fr[dd] = v & 0xff;
        }
        int A = qo[0], B1 = qo[1], B2 = qo[2];
        for (int c = 0; c < 3; ++c) {
            int16_t cr[2][2];
            for (int b1 = 0; b1 < 2; ++b1)
                for (int b2 = 0; b2 < 2; ++b2) {
                    int i0[3], i1[3];
                    for (int dd = 0; dd < 3; ++dd) { i0[dd] = idx[dd]; }
                    i0[B1] = b1 ? nx[B1] : idx[B1];
                    i0[B2] = b2 ? nx[B2] : idx[B2];
                    for (int dd = 0; dd < 3; ++dd) i1[dd] = i0[dd];
                    i1[A] = nx[A];
                    cr[b1][b2] = lerp8(L(i0[0], i0[1], i0[2], c), L(i1[0], i1[1], i1[2], c), fr[A]);
                }
            int16_t v4 = cr[0][0], v5 = cr[1][0], v6 = cr[0][1], v7 = cr[1][1];
            int16_t d1 = (int16_t)(((int32_t)(int16_t)(v5 - v4) * fr[B1] + 128) >> 8);
            int16_t d2 = (int16_t)(((int32_t)(int16_t)(v7 - v6) * fr[B1] + 128) >> 8);
            int16_t e = (int16_t)(v6 - v4 - d1 + d2);
            out[c * n + p] = (int16_t)(v4 + d1 + (int16_t)(((int32_t)e * fr[B2] + 128) >> 8));
        }
    }
}

}  // namespace f71lf
