// Stage RgbRawToYuv: RCam 7.1.015 the 7.1 library, Halide pipeline at 0x120f9e0 (closure body 0x1210f58).
//
// the reference's signature, as the pipeline reads it (x0 is the user context; only x1..x4 are read):
//   x1  raw     halide_buffer_t  u16 [3][H][W]   R, G, B planes, any extent (accesses are clamped to it)
//   x2  black   halide_buffer_t  f32 [>=3]       per-channel black level
//   x3  gains   halide_buffer_t  f32 [>=3]       per-channel gain
//   x4  output  halide_buffer_t  i16 [3][OH][OW] Y, U, V; constraints OW % 128 == 0, OH % 16 == 0
// The call log also shows x5 = 5, values in x6/x7 and s0..s7.  These are stale registers from the caller
// (ProcessRaw 0x117d7b4), not arguments.
//
// Per-channel fixed-point parameters (float32 arithmetic; clamps are NaN-propagating fmin/fmax and the final
// fcvtzs maps NaN to 0):
//   shift = fcvtzs(clamp(floor(fast_log(g) * 1.442695f), 0, 16))
//   mant  = fcvtzs(clamp(rint((g * 32768) / (float)(1 << shift)), 0, 65535))
//   bint  = fcvtzs(clamp(ceil(black - 32767 / g), 0, 65535))                 (u16)
//   resid = fcvtzs(clamp(rint(g * (black - (float)bint)), -32768, 32767))
// Per pixel (raw coordinates clamped to the input extent):
//   v = uqsub16(raw, bint);  v = min(v << shift, 65535);  q = sqxtn16(((v * mant + 0x4000) >> 15) - resid)
//   Y = sqshrn((591 B + 5859 G + 1742 R + 4096) >> 13)
//   U = sqshrn((5808 B - 1331 R - 4477 G + 4096) >> 13)
//   V = sqshrn(((R << 13) + 4096 - 7441 G - 751 B) >> 13)
//   U and V are zeroed where !(Y > 0).
// Output: Y as is.  U and V are the 3x3 median of the masked U/V, on the infinite domain: neighbours outside the
// output come from clamped raw coordinates, not from the output edge.  the reference uses a min/max network, and I
// checked with the 0/1 principle that it is a true median.
#include "f71_common.h"
#include "f71_par.h"
#include "st71_stages.h"

namespace f71 {
using namespace fc;

namespace {
struct ChanParams { int shift, mant, bint, resid; };

ChanParams chan_params(float black, float g) {
    ChanParams p;
    float s = std::floor(halide_fast_log(g) * bits2f(0x3fb8aa3b));
    p.shift = fcvtzs(a_fmax(a_fmin(s, 16.0f), 0.0f));
    float m = frinti((g * 32768.0f) / (float)(1 << p.shift));
    p.mant = fcvtzs(a_fmax(a_fmin(m, 65535.0f), 0.0f));
    float b = std::ceil(black - bits2f(0x46fffe00) / g);   // 32767 / g
    p.bint = fcvtzs(a_fmax(a_fmin(b, 65535.0f), 0.0f));
    float r = frinti(g * (black - (float)p.bint));
    p.resid = fcvtzs(a_fmax(a_fmin(r, 32767.0f), -32768.0f));
    return p;
}

// the median of 9 (same value as nth_element; a fixed compare-exchange network: Paeth / Devillard's opt_med9)
inline void cx(int16_t& a, int16_t& b) { const int16_t lo = std::min(a, b), hi = std::max(a, b); a = lo; b = hi; }
inline int16_t median9(int16_t* p) {
    cx(p[1], p[2]); cx(p[4], p[5]); cx(p[7], p[8]); cx(p[0], p[1]); cx(p[3], p[4]); cx(p[6], p[7]);
    cx(p[1], p[2]); cx(p[4], p[5]); cx(p[7], p[8]); cx(p[0], p[3]); cx(p[5], p[8]); cx(p[4], p[7]);
    cx(p[3], p[6]); cx(p[1], p[4]); cx(p[2], p[5]); cx(p[4], p[7]); cx(p[4], p[2]); cx(p[6], p[4]);
    cx(p[4], p[2]);
    return p[4];
}
}  // namespace

int rgb_raw_to_yuv(const uint16_t* raw, int W, int H, const float black[3], const float gains[3], int16_t* out,
                   int OW, int OH) {
    if (W < 1 || H < 1 || OW < 1 || OH < 1) return -1;
    if (OW % 128 != 0 || OH % 16 != 0) return -8;
    ChanParams cp[3];
    for (int c = 0; c < 3; ++c) cp[c] = chan_params(black[c], gains[c]);
    const size_t ip = (size_t)W * H, op = (size_t)OW * OH;
    // Y, U, V on the window [-1, OW] x [-1, OH]
    const int EW = OW + 2, EH = OH + 2;
    std::vector<int16_t> Y((size_t)EW * EH), U((size_t)EW * EH), V((size_t)EW * EH);
    par_rows(OH + 2, [&](int r0, int r1) {
    for (int y = r0 - 1; y < r1 - 1; ++y) {
        const int sy = std::min(std::max(y, 0), H - 1);
        for (int x = -1; x <= OW; ++x) {
            const int sx = std::min(std::max(x, 0), W - 1);
            int32_t q[3];
            for (int c = 0; c < 3; ++c) {
                int64_t v = (int64_t)raw[c * ip + (size_t)sy * W + sx] - cp[c].bint;
                if (v < 0) v = 0;
                v = std::min<int64_t>(v << cp[c].shift, 65535);
                q[c] = sat16(((v * cp[c].mant + 0x4000) >> 15) - cp[c].resid);
            }
            const int32_t R = q[0], G = q[1], B = q[2];
            int16_t yy = sat16((591 * B + 5859 * G + 1742 * R + 4096) >> 13);
            int16_t uu = sat16((5808 * B - 1331 * R - 4477 * G + 4096) >> 13);
            int16_t vv = sat16((R * 8192 + 4096 - 7441 * G - 751 * B) >> 13);
            if (!(yy > 0)) { uu = 0; vv = 0; }
            const size_t o = (size_t)(y + 1) * EW + (x + 1);
            Y[o] = yy; U[o] = uu; V[o] = vv;
        }
    }
    });
    par_rows(OH, [&](int r0, int r1) {
    for (int y = r0; y < r1; ++y)
        for (int x = 0; x < OW; ++x) {
            const size_t o = (size_t)y * OW + x;
            out[o] = Y[(size_t)(y + 1) * EW + (x + 1)];
            int16_t nu[9], nv[9];
            int k = 0;
            for (int j = 0; j < 3; ++j)
                for (int i = 0; i < 3; ++i, ++k) {
                    nu[k] = U[(size_t)(y + j) * EW + (x + i)];
                    nv[k] = V[(size_t)(y + j) * EW + (x + i)];
                }
            out[op + o] = median9(nu);
            out[2 * op + o] = median9(nv);
        }
    });
    return 0;
}

}  // namespace f71
