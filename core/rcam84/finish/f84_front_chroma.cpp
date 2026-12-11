// FRONT stage: ChromaDenoise (RCam 8.4 ChromaDenoiseHalide equivalent, our own code).
// Fine-to-coarse 3-level pyramid on U and V with the (unfiltered) luma plane as guide: filter, downsample the
// filtered image, filter, ...; then add the upsampled coarse corrections back.  Levels 0, 1: 5x3 window on a step-2
// grid (dx in {-4..4}, dy in {-2,0,2}); level 2: 9x5 on the step-2 grid.  Joint distance a^2 + b^2 + c^2 with
// a = min(sat_u16((|dU| * rU) >> 8), 37837), b likewise for V, c = min(|dY|, 37837); threshold
// T = sat_add((max(Ycentre, 0) * shot_q) >> 8, read_q) (per-pixel strength map applied, see chroma_threshold);
// strict set (dist <= T) used when it holds more than 1 (2 at level 2) samples, else the loose set
// (dist >> 2 <= T); result = sat_s16((sum * recip[min(n, cap)] + 0x4000) >> 15).
#include "f84_front.h"
#include "f84_front_grid.h"

namespace f84 {

using namespace fr;

int g_chroma_variant = 0;
int g_cnthr[3] = {0, 0, 2};

void chroma_level_params(float shot, const float read3[3], const float strength[3], int16_t shot_q[3],
                         int32_t read_q[3], uint16_t* rU, uint16_t* rV) {
    const float eps = bits2f(0x358637bd);
    auto ratio = [&](float den) {
        float v = std::sqrt(read3[0] / a_fmax(den, eps)) * 256.0f;
        v = a_fmax(a_fmin(rne(v), 65535.0f), 0.0f);
        return (uint16_t)fcvtzs(v);
    };
    *rU = ratio(read3[1]);
    *rV = ratio(read3[2]);
    const float ks[3] = {256.0f, 36.0f, 5.0625f}, kr[3] = {1.0f, 0.140625f, bits2f(0x3ca20000)};
    for (int k = 0; k < 3; ++k) {
        const float s2 = strength[k] * strength[k];
        const float st = a_fmax(s2 * shot, 0.0f), rt = a_fmax(read3[0] * s2, 0.0f);
        const float sq = a_fmax(a_fmin(rne(ks[k] * st), 32767.0f), -32768.0f);
        shot_q[k] = (int16_t)fcvtzs(sq);
        float rq = rne(k == 0 ? rt : kr[k] * rt);
        rq = a_fmax(rq, -2147483648.0f);
        read_q[k] = rq >= 2147483648.0f ? INT32_MAX : fcvtzs(rq);
    }
}

struct SMap {   // strength map planes at a pyramid level (Q8), evaluated with clamping
    const uint16_t* p0;
    const uint16_t* p1;
    int w, h, stride;
    int shift;   // level coordinate -> map coordinate shift
    uint16_t s0(int x, int y) const {
        x = std::min(std::max(shift >= 0 ? x >> shift : x * (1 << -shift), 0), w - 1);
        y = std::min(std::max(shift >= 0 ? y >> shift : y * (1 << -shift), 0), h - 1);
        return p0[(size_t)y * stride + x];
    }
    uint16_t s1(int x, int y) const {
        x = std::min(std::max(shift >= 0 ? x >> shift : x * (1 << -shift), 0), w - 1);
        y = std::min(std::max(shift >= 0 ? y >> shift : y * (1 << -shift), 0), h - 1);
        return p1[(size_t)y * stride + x];
    }
};

static inline int32_t chroma_threshold(int16_t cy, int16_t shot_q, int32_t read_q, uint16_t m0, uint16_t m1) {
    if (g_chroma_variant == 1) {   // test hook: ignore the strength maps
        return sqadd32((std::max<int32_t>(cy, 0) * shot_q) >> 8, read_q);
    }
    const int32_t s = (int32_t)(((int64_t)((std::max<int32_t>(cy, 0) * shot_q) >> 8) * m0) >> 8);
    const int32_t r = (int32_t)(((int64_t)read_q * m1) >> 8);
    return sqadd32(s, r);
}

static void chroma_blf(const Grid& Y, const Grid& U, const Grid& V, int16_t shot_q, int32_t read_q, uint16_t rU,
                       uint16_t rV, const SMap& sm, int x0, int y0, int w, int h, Grid& oU, Grid& oV, int ry, int rx,
                       int sx_, int sy_, int nthr, int ncap) {
    oU = Grid(x0, y0, w, h);
    oV = Grid(x0, y0, w, h);
    const uint32_t CL = 0x93cd;
    for (int y = y0; y < y0 + h; ++y)
        for (int x = x0; x < x0 + w; ++x) {
            const int16_t cy = Y.at(x, y), cu = U.at(x, y), cv = V.at(x, y);
            const int32_t T = chroma_threshold(cy, shot_q, read_q, sm.s0(x, y), sm.s1(x, y));
            int32_t sAu = 0, sAv = 0, sBu = 0, sBv = 0, nA = 0, nB = 0;
            for (int j = -ry; j <= ry; ++j)
                for (int i = -rx; i <= rx; ++i) {
                    const int sx = x + sx_ * i, sy = y + sy_ * j;
                    const int16_t su = U.at(sx, sy), sv = V.at(sx, sy), syy = Y.at(sx, sy);
                    const uint32_t du = (uint32_t)std::abs((int)cu - (int)su), dv = (uint32_t)std::abs((int)cv - (int)sv);
                    const uint32_t dyy = (uint32_t)std::abs((int)cy - (int)syy);
                    const uint32_t a = std::min<uint32_t>(std::min<uint32_t>((du * rU) >> 8, 65535u), CL);
                    const uint32_t b = std::min<uint32_t>(std::min<uint32_t>((dv * rV) >> 8, 65535u), CL);
                    const uint32_t c = std::min<uint32_t>(dyy, CL);
                    const uint32_t dist = a * a + b * b + c * c;
                    if ((int64_t)dist <= T) { sAu += su; sAv += sv; nA++; }
                    if ((int64_t)(dist >> 2) <= T) { sBu += su; sBv += sv; nB++; }
                }
            const bool useA = nA > nthr;
            const int n = std::min(useA ? nA : nB, ncap);
            const uint32_t rc = (uint32_t)((65536 + n) / (2 * std::max(n, 1))) & 0xffff;
            const int32_t su_ = useA ? sAu : sBu, sv_ = useA ? sAv : sBv;
            oU.ref(x, y) = sat16((int32_t)(((int64_t)su_ * rc + 0x4000) >> 15));
            oV.ref(x, y) = sat16((int32_t)(((int64_t)sv_ * rc + 0x4000) >> 15));
        }
}

void chroma_denoise(const int16_t* yuv, int W, int H, const uint16_t* smap, int SW, int SH, int log2_dec,
                    float shot, const float read3[3], const float strength[3], int16_t* uv_out) {
    int16_t sq[3];
    int32_t rq[3];
    uint16_t rU, rV;
    chroma_level_params(shot, read3, strength, sq, rq, &rU, &rV);
    const size_t n = (size_t)W * H;
    const int W1 = (W + 1) / 2, H1 = (H + 1) / 2, W2 = (W1 + 1) / 2, H2 = (H1 + 1) / 2;
    const int a2 = 2, b2 = a2 + 8, a1 = 2 * b2 + 1, b1 = a1 + 8, a0 = 2 * b1 + 1, b0 = a0 + 8;
    const size_t sp = (size_t)SW * SH;
    SMap m0{smap, smap + sp, SW, SH, SW, log2_dec}, m1 = m0, m2 = m0;
    m1.shift = log2_dec - 1; m2.shift = log2_dec - 2;
    (void)m1; (void)m2;
    Grid Y0 = clamp_window(yuv, W, H, -b0, -b0, W + 2 * b0, H + 2 * b0);
    Grid U0 = clamp_window(yuv + n, W, H, -b0, -b0, W + 2 * b0, H + 2 * b0);
    Grid V0 = clamp_window(yuv + 2 * n, W, H, -b0, -b0, W + 2 * b0, H + 2 * b0);
    Grid FU0, FV0;
    chroma_blf(Y0, U0, V0, sq[0], rq[0], rU, rV, m0, -a0, -a0, W + 2 * a0, H + 2 * a0, FU0, FV0, 1, 2, 2, 2, g_cnthr[0], 15);
    Grid Y1 = down2_84(Y0, -b1, -b1, W1 + 2 * b1, H1 + 2 * b1);
    Grid U1 = down2_84(FU0, -b1, -b1, W1 + 2 * b1, H1 + 2 * b1), V1 = down2_84(FV0, -b1, -b1, W1 + 2 * b1, H1 + 2 * b1);
    Grid FU1, FV1;
    SMap l1 = m0; l1.shift = log2_dec - 1;
    chroma_blf(Y1, U1, V1, sq[1], rq[1], rU, rV, l1, -a1, -a1, W1 + 2 * a1, H1 + 2 * a1, FU1, FV1, 1, 2, 2, 2, g_cnthr[1], 15);
    Grid Y2 = down2_84(Y1, -b2, -b2, W2 + 2 * b2, H2 + 2 * b2);
    Grid U2 = down2_84(FU1, -b2, -b2, W2 + 2 * b2, H2 + 2 * b2), V2 = down2_84(FV1, -b2, -b2, W2 + 2 * b2, H2 + 2 * b2);
    Grid FU2, FV2;
    SMap l2 = m0; l2.shift = log2_dec - 2;
    chroma_blf(Y2, U2, V2, sq[2], rq[2], rU, rV, l2, -a2, -a2, W2 + 2 * a2, H2 + 2 * a2, FU2, FV2, 2, 4, 2, 2, g_cnthr[2], 45);
    auto finish = [&](const Grid& F0, const Grid& F1, const Grid& L1, const Grid& F2, const Grid& L2, int16_t* dst) {
        Grid F1w(-1, -1, W1 + 2, H1 + 2);
        for (int y = F1w.y0; y < F1w.y0 + F1w.h; ++y)
            for (int x = F1w.x0; x < F1w.x0 + F1w.w; ++x) F1w.ref(x, y) = F1.at(x, y);
        Grid O1 = add_up_tent(F1w, F2, L2);
        Grid F0w(0, 0, W, H);
        for (int y = 0; y < H; ++y)
            for (int x = 0; x < W; ++x) F0w.ref(x, y) = F0.at(x, y);
        Grid O0 = add_up_tent(F0w, O1, L1);
        std::memcpy(dst, O0.d.data(), sizeof(int16_t) * n);
    };
    finish(FU0, FU1, U1, FU2, U2, uv_out);
    finish(FV0, FV1, V1, FV2, V2, uv_out + n);
}

}  // namespace f84
