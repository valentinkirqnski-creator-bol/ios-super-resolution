// FRONT stage: RgbRawToYuv1x (GCam 8.4 RgbRawToYuv1xHalide equivalent, our own implementation).
//
// Per channel c (fixed point set up from black_levels[c], channel_gains[c]):
//   shift = clamp(floor(fast_log(g) / ln2), 0, 16)        mant = clamp(rint(g / 2^shift * 32768), 0, 65535)
//   boff  = clamp(ceil(black - 32767 / g), 0, 65535)       off  = sat_i32(rint(g * (boff - black) * 32768))
//   d = sat_u16(sat_u16(raw - boff) << shift);  p = min(d * mant, 2^31-1) + off;  v = rshr(p, 15)
//   highlight knee: v > 29490 -> 29490 + rshr(v - 29490, 3);  v16 = sat16(v)
//   spatial gain (Q12 gain map, bilinear: x pass in float to a Q12 table, y pass in Q12 integers):
//   v' = sat16(rshr(v16 * gm_q12, 12))
// Y = sat16(rshr(1742 R + 5859 G + 591 B, 13)), U = sat16(rshr(5808 B - 4477 G - 1331 R, 13)),
// V = sat16(R + rshr(-7441 G - 751 B, 13)); U = V = 0 where Y <= 0.
// Output (OW x OH >= input, padded): raw is sampled at clamped coordinates, the gain map at the output coordinate;
// the chroma planes are then 3x3-median filtered (neighbours outside the output computed the same way).
#include "f84_front.h"
#include "f84_front_common.h"

namespace f84 {

using namespace fr;

static inline int32_t rshr(int64_t p, int n) { return (int32_t)((p + (1ll << (n - 1))) >> n); }

void front_yuv_setup(const float black[4], const float gains[4], YuvChannelFixed out[3]) {
    for (int c = 0; c < 3; ++c) {
        const float g = gains[c], b = black[c];
        float l = halide_fast_log(g);
        float s = std::floor(l / bits2f(0x3f317218));
        s = a_fmax(a_fmin(s, 16.0f), 0.0f);
        const int sh = fcvtzs(s);
        float m = (g / (float)(1 << sh)) * 32768.0f;
        m = a_fmax(a_fmin(rne(m), 65535.0f), 0.0f);
        float bo = b + (-32767.0f / g);
        bo = a_fmax(a_fmin(std::ceil(bo), 65535.0f), 0.0f);
        const int boff = fcvtzs(bo);
        float o = g * (((float)(uint16_t)boff - b) + 0.0f) * 32768.0f;
        o = rne(o);
        o = a_fmax(o, -2147483648.0f);
        int32_t off = fcvtzs(o);
        if (!(o < 2147483648.0f)) off = INT32_MAX;
        out[c].shift = sh;
        out[c].mant = (uint16_t)fcvtzs(m);
        out[c].boff = (uint16_t)boff;
        out[c].off = off;
    }
}

// Q12 x-upsampled gain map row table for gain-map row j, output columns x0..x0+n-1
static void gm_xrow(const float* gmc, int gw, int j, float rate_x, int x0, int n, int16_t* dst) {
    const float* row = gmc + (size_t)j * gw;
    for (int i = 0; i < n; ++i) {
        const int x = x0 + i;
        const float fx = (float)x * rate_x;
        const int ix = (int)std::floor(fx);
        const int i0 = std::min(std::max(ix, 0), gw - 1);
        const int i1 = std::min(std::max(ix + 1, 0), gw - 1);
        const float w = fx - (float)fcvtzs(std::floor(fx));
        float v = row[i1] * w + row[i0] * (1.0f - w);
        v = rne(v * 4096.0f);
        v = a_fmax(a_fmin(v, 32767.0f), -32768.0f);
        dst[i] = (int16_t)fcvtzs(v);
    }
}

void rgb_raw_to_yuv_1x(const uint16_t* raw, int W, int H, const float black[4], const float gains[4],
                       const float* gain_map, int gw, int gh, float rate_x, float rate_y, int16_t* out, int OW,
                       int OH) {
    YuvChannelFixed fx[3];
    front_yuv_setup(black, gains, fx);
    const size_t ip = (size_t)W * H;
    // x-upsampled Q12 gain map, columns -1..OW (OW+2), per channel and gain-map row
    const int TW = OW + 2;
    std::vector<int16_t> tab((size_t)3 * gh * TW);
    for (int c = 0; c < 3; ++c)
        for (int j = 0; j < gh; ++j)
            gm_xrow(gain_map + (size_t)c * gw * gh, gw, j, rate_x, -1, TW, &tab[((size_t)c * gh + j) * TW]);
    // full Y/U/V on the extended grid [-1, OW] x [-1, OH]
    const int EW = OW + 2, EH = OH + 2;
    std::vector<int16_t> Y((size_t)EW * EH), U((size_t)EW * EH), V((size_t)EW * EH);
    for (int ey = 0; ey < EH; ++ey) {
        const int y = ey - 1;
        const float fy = (float)y * rate_y;
        const int iy = (int)std::floor(fy);
        const int j0 = std::min(std::max(iy, 0), gh - 1), j1 = std::min(std::max(iy + 1, 0), gh - 1);
        float wf = (fy - (float)fcvtzs(std::floor(fy))) * 4096.0f;
        wf = a_fmax(a_fmin(wf, 32767.0f), -32768.0f);
        const int16_t wy = (int16_t)fcvtzs(wf);
        const int sy = std::min(std::max(y, 0), H - 1);
        for (int ex = 0; ex < EW; ++ex) {
            const int x = ex - 1;
            const int sx = std::min(std::max(x, 0), W - 1);
            int32_t v[3];
            for (int c = 0; c < 3; ++c) {
                const uint16_t r = raw[c * ip + (size_t)sy * W + sx];
                uint32_t d = r > fx[c].boff ? (uint32_t)(r - fx[c].boff) : 0u;
                d = std::min<uint32_t>(d << fx[c].shift, 65535u);   // shift <= 16: fits in 32 bits
                uint64_t p = (uint64_t)d * fx[c].mant;
                if (p > 0x7fffffffu) p = 0x7fffffffu;
                const int32_t q = (int32_t)((int64_t)p + fx[c].off);
                int32_t a = rshr(q, 15);
                if (a > 29490) a = 29490 + rshr((int64_t)rshr(q, 15) - 29490, 3);
                const int16_t a16 = sat16(a);
                const int16_t* t0 = &tab[((size_t)c * gh + j0) * TW];
                const int16_t* t1 = &tab[((size_t)c * gh + j1) * TW];
                const int16_t g0 = t0[ex], g1 = t1[ex];
                const int16_t diff = (int16_t)(g1 - g0);
                const int16_t gq = (int16_t)(g0 + (int16_t)(((int32_t)diff * wy + 2048) >> 12));
                v[c] = sat16(rshr((int64_t)a16 * gq, 12));
            }
            const int R = v[0], G = v[1], Bv = v[2];
            const int16_t y16 = sat16(rshr((int64_t)1742 * R + 5859 * G + 591 * Bv, 13));
            int16_t u16 = sat16(rshr((int64_t)5808 * Bv - 4477 * G - 1331 * R, 13));
            int16_t v16 = sat16(R + rshr((int64_t)-7441 * G - 751 * Bv, 13));
            if (!(y16 > 0)) { u16 = 0; v16 = 0; }
            const size_t o = (size_t)ey * EW + ex;
            Y[o] = y16; U[o] = u16; V[o] = v16;
        }
    }
    const size_t op = (size_t)OW * OH;
    auto med9 = [](int16_t* a) {
        std::nth_element(a, a + 4, a + 9);
        return a[4];
    };
    for (int y = 0; y < OH; ++y)
        for (int x = 0; x < OW; ++x) {
            const size_t o = (size_t)y * OW + x;
            out[o] = Y[(size_t)(y + 1) * EW + x + 1];
            int16_t bu[9], bv[9];
            int k = 0;
            for (int dy = 0; dy < 3; ++dy)
                for (int dx = 0; dx < 3; ++dx) {
                    const size_t e = (size_t)(y + dy) * EW + x + dx;
                    bu[k] = U[e]; bv[k] = V[e]; ++k;
                }
            out[op + o] = med9(bu);
            out[2 * op + o] = med9(bv);
        }
}

}  // namespace f84
