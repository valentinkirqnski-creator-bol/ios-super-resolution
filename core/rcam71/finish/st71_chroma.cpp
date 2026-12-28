// Stage ChromaDenoise: RCam 7.1.015 the 7.1 library, Halide pipeline at 0x11aa054.  Its parallel per-tile
// body is 0x11abc1c; the stage log names that body.
//
// the reference's signature, as the pipeline reads it (x0 is the user context; x1, x4..x7 are null-checked):
//   x1  input        halide_buffer_t  i16 [3][H][W]     Y, U, V, any extent (accesses are clamped to it)
//   x2, x3                                              not read
//   x4  shot noise   halide_buffer_t  f32 [3][3]        only element [0][0] is read
//   x5  read noise   halide_buffer_t  f32 [3]           per channel Y, U, V
//   x6  strength     halide_buffer_t  f32 [4]           per level; levels 0..2 are read, [3] is unused
//   x7  output       halide_buffer_t  i16 [2][OH][OW]   U, V (channel min 1); constraints OW, OH even
//
// Parameters (float32; NaN-propagating fmin/fmax; fcvtzs maps NaN to 0):
//   rU = fcvtzs(clamp(rint(256 * sqrt(read0 / fmax(read1, 1e-6))), 0, 65535)), rV likewise with read2
//   level k (k = 0, 1, 2): s2 = st_k^2;  sh = fmax(shot00 * s2, 0);  rd = fmax(read0 * s2, 0)
//     shot_q = fcvtzs(clamp(rint(ks_k * sh), -32768, 32767)), ks = {256, 36, 5.0625}
//     read_q = sat32r(rint(kr_k * rd)), kr = {1 (no multiply), 0.140625, 0.019775390625}
//   recip[n] = (65536 + n) / (2n) for n = 1..45, computed at run time by the pipeline
// Pyramid (the same as RCam 6.3; only the input is clamped):
//   level 0 filters (Y0, U0, V0) -> (FU0, FV0);  Y1 = down(Y0), U1 = down(FU0), V1 = down(FV0);
//   level 1 filters -> (FU1, FV1);  Y2 = down(Y1), U2 = down(FU1), V2 = down(FV1);  level 2 filters -> FU2, FV2
//   down: rows rhadd(rhadd(r[2y-1], r[2y+1]), r[2y]), then columns the same way around 2x
//   out = F0 + up(F1 + up(F2 - L2) - L1), all sqadd16/sqsub16; up is a rhadd-interpolation (see add_up)
// Filter (joint Y/U/V range filter on the step-2 grid; c = the centre, s = a sample):
//   a = min(uqshrn((|dU| * rU) >> 8), 37837), b likewise for V, cY = min(|dY|, 37837)   (|.| = u16 sabd)
//   dist = a^2 + b^2 + cY^2 as u32;  T = sqadd32((max(Yc, 0) * shot_q) >> 8, read_q)
//   levels 0 and 1: 5x3 window (dx in {-4,-2,0,2,4}, dy in {-2,0,2}), one set: accept T >= (int32)dist,
//     n = clamp(count, 1, 15).  This is new in 7.1.  6.3 had a second, looser set as a fallback.
//   level 2: 9x5 window (dx in -8..8 step 2, dy in -4..4 step 2), two sets:
//     A: T >= (int32)dist, B: T >= dist >> 2;  use A when its count > 2;  n = clamp(count, 1, 45)
//   out = sqshrn((sum * recip[n] + 0x4000) >> 15) with int32 arithmetic
//   dist can exceed 2^31.  The A test is a signed cmge, so such a far sample counts as accepted, as in the reference's code.
#include "f71_common.h"
#include "st71_stages.h"

namespace f71 {
using namespace fc;

namespace {

const uint32_t CL = 0x93cd;   // 37837

Grid down2(const Grid& in, int x0, int y0, int w, int h) {
    Grid rows(in.x0, y0, in.w, h);
    for (int y = y0; y < y0 + h; ++y) {
        const int16_t *a = in.row(2 * y - 1), *b = in.row(2 * y + 1), *c = in.row(2 * y);
        int16_t* r = rows.row(y);
        for (int x = in.x0; x < in.x0 + in.w; ++x) r[x] = rhadd(rhadd(a[x], b[x]), c[x]);
    }
    Grid out(x0, y0, w, h);
    for (int y = y0; y < y0 + h; ++y) {
        const int16_t* r = rows.row(y);
        int16_t* o = out.row(y);
        for (int x = x0; x < x0 + w; ++x) o[x] = rhadd(rhadd(r[2 * x - 1], r[2 * x + 1]), r[2 * x]);
    }
    return out;
}

// fine + up(cf - co) on fine's window (saturating)
Grid add_up(const Grid& fine, const Grid& cf, const Grid& co) {
    Grid out(fine.x0, fine.y0, fine.w, fine.h);
    auto D = [&](int i, int j) { return sqsub16(cf.at(i, j), co.at(i, j)); };
    for (int y = fine.y0; y < fine.y0 + fine.h; ++y)
        for (int x = fine.x0; x < fine.x0 + fine.w; ++x) {
            const int j = y >> 1, i = x >> 1;
            int16_t v;
            if (!(y & 1)) v = (x & 1) ? rhadd(D(i, j), D(i + 1, j)) : D(i, j);
            else if (!(x & 1)) v = rhadd(D(i, j), D(i, j + 1));
            else v = rhadd(rhadd(D(i, j), D(i + 1, j)), rhadd(D(i, j + 1), D(i + 1, j + 1)));
            out.ref(x, y) = sqadd16(fine.at(x, y), v);
        }
    return out;
}

struct LevelCfg { int ry, rx, ncap; bool two_sets; int nthr; };

void chroma_filter(const Grid& Y, const Grid& U, const Grid& V, int32_t shot_q, int32_t read_q, uint32_t rU,
                   uint32_t rV, int x0, int y0, int w, int h, const LevelCfg& cfg, Grid& oU, Grid& oV) {
    oU = Grid(x0, y0, w, h);
    oV = Grid(x0, y0, w, h);
    for (int y = y0; y < y0 + h; ++y)
        for (int x = x0; x < x0 + w; ++x) {
            const int32_t cy = Y.at(x, y), cu = U.at(x, y), cv = V.at(x, y);
            const int32_t T = sat32((int64_t)((std::max(cy, 0) * shot_q) >> 8) + read_q);
            int32_t sAu = 0, sAv = 0, sBu = 0, sBv = 0, nA = 0, nB = 0;
            for (int j = -cfg.ry; j <= cfg.ry; ++j) {
                const int sy = y + 2 * j;
                const int16_t *ru = U.row(sy), *rv = V.row(sy), *ry = Y.row(sy);
                for (int i = -cfg.rx; i <= cfg.rx; ++i) {
                    const int sx = x + 2 * i;
                    const int32_t su = ru[sx], sv = rv[sx], syy = ry[sx];
                    const uint32_t du = (uint32_t)std::abs(cu - su), dv = (uint32_t)std::abs(cv - sv);
                    const uint32_t a = std::min(std::min((du * rU) >> 8, 65535u), CL);
                    const uint32_t b = std::min(std::min((dv * rV) >> 8, 65535u), CL);
                    const uint32_t c = std::min((uint32_t)std::abs(cy - syy), CL);
                    const uint32_t dist = a * a + b * b + c * c;
                    if (T >= (int32_t)dist) { sAu += su; sAv += sv; nA++; }
                    if (cfg.two_sets && (int64_t)T >= (int64_t)(dist >> 2)) { sBu += su; sBv += sv; nB++; }
                }
            }
            const bool useA = !cfg.two_sets || nA > cfg.nthr;
            const int n = std::min(std::max(useA ? nA : nB, 1), cfg.ncap);
            const int64_t rc = (65536 + n) / (2 * n);
            const int32_t su_ = useA ? sAu : sBu, sv_ = useA ? sAv : sBv;
            oU.ref(x, y) = sat16(wrap32((int64_t)wrap32((int64_t)su_ * rc) + 0x4000) >> 15);
            oV.ref(x, y) = sat16(wrap32((int64_t)wrap32((int64_t)sv_ * rc) + 0x4000) >> 15);
        }
}

void level_params(const float* shot3x3, const float* read, const float* strength, int32_t shot_q[3],
                  int32_t read_q[3], uint32_t* rU, uint32_t* rV) {
    const float eps = bits2f(0x358637bd);   // 1e-6
    auto ratio = [&](float den) {
        float v = std::sqrt(read[0] / a_fmax(den, eps)) * 256.0f;
        v = a_fmax(a_fmin(frinti(v), 65535.0f), 0.0f);
        return (uint32_t)fcvtzs(v) & 0xffffu;
    };
    *rU = ratio(read[1]);
    *rV = ratio(read[2]);
    const float ks[3] = {256.0f, 36.0f, 5.0625f}, kr[3] = {1.0f, 0.140625f, bits2f(0x3ca20000)};
    for (int k = 0; k < 3; ++k) {
        const float s2 = strength[k] * strength[k];
        const float sh = a_fmax(shot3x3[0] * s2, 0.0f), rd = a_fmax(read[0] * s2, 0.0f);
        shot_q[k] = fcvtzs(a_fmax(a_fmin(frinti(ks[k] * sh), 32767.0f), -32768.0f));
        read_q[k] = sat32_rounded(frinti(k == 0 ? rd : kr[k] * rd));
    }
}

}  // namespace

int chroma_denoise(const int16_t* yuv, int W, int H, const float shot3x3[9], const float read[3],
                   const float strength[4], int16_t* uv_out, int OW, int OH) {
    if (W < 1 || H < 1 || OW < 1 || OH < 1) return -1;
    if (OW % 2 != 0 || OH % 2 != 0) return -8;
    int32_t sq[3], rq[3];
    uint32_t rU, rV;
    level_params(shot3x3, read, strength, sq, rq, &rU, &rV);
    const size_t ip = (size_t)W * H, op = (size_t)OW * OH;
    const int W1 = OW / 2, H1 = OH / 2, W2 = (W1 + 1) / 2, H2 = (H1 + 1) / 2;
    // window margins: filter reach (8, 4 on level 2; 4, 2 on levels 0, 1), down2 reach 1, add_up reach 1
    const int a2 = 4, b2 = a2 + 8, a1 = 2 * b2 + 2, b1 = a1 + 8, a0 = 2 * b1 + 2, b0 = a0 + 8;
    const LevelCfg L01 = {1, 2, 15, false, 0}, L2 = {2, 4, 45, true, 2};
    Grid Y0 = clamp_window(yuv, W, H, -b0, -b0, OW + 2 * b0, OH + 2 * b0);
    Grid U0 = clamp_window(yuv + ip, W, H, -b0, -b0, OW + 2 * b0, OH + 2 * b0);
    Grid V0 = clamp_window(yuv + 2 * ip, W, H, -b0, -b0, OW + 2 * b0, OH + 2 * b0);
    Grid FU0, FV0, FU1, FV1, FU2, FV2;
    chroma_filter(Y0, U0, V0, sq[0], rq[0], rU, rV, -a0, -a0, OW + 2 * a0, OH + 2 * a0, L01, FU0, FV0);
    Grid Y1 = down2(Y0, -b1, -b1, W1 + 2 * b1, H1 + 2 * b1);
    Grid U1 = down2(FU0, -b1, -b1, W1 + 2 * b1, H1 + 2 * b1), V1 = down2(FV0, -b1, -b1, W1 + 2 * b1, H1 + 2 * b1);
    chroma_filter(Y1, U1, V1, sq[1], rq[1], rU, rV, -a1, -a1, W1 + 2 * a1, H1 + 2 * a1, L01, FU1, FV1);
    Grid Y2 = down2(Y1, -b2, -b2, W2 + 2 * b2, H2 + 2 * b2);
    Grid U2 = down2(FU1, -b2, -b2, W2 + 2 * b2, H2 + 2 * b2), V2 = down2(FV1, -b2, -b2, W2 + 2 * b2, H2 + 2 * b2);
    chroma_filter(Y2, U2, V2, sq[2], rq[2], rU, rV, -a2, -a2, W2 + 2 * a2, H2 + 2 * a2, L2, FU2, FV2);
    auto finish = [&](const Grid& F0, const Grid& F1, const Grid& Lv1, const Grid& F2, const Grid& Lv2, int16_t* dst) {
        Grid F1w(-1, -1, W1 + 2, H1 + 2);
        for (int y = F1w.y0; y < F1w.y0 + F1w.h; ++y)
            for (int x = F1w.x0; x < F1w.x0 + F1w.w; ++x) F1w.ref(x, y) = F1.at(x, y);
        Grid O1 = add_up(F1w, F2, Lv2);
        Grid F0w(0, 0, OW, OH);
        for (int y = 0; y < OH; ++y)
            for (int x = 0; x < OW; ++x) F0w.ref(x, y) = F0.at(x, y);
        Grid O0 = add_up(F0w, O1, Lv1);
        std::memcpy(dst, O0.d.data(), sizeof(int16_t) * op);
    };
    finish(FU0, FU1, U1, FU2, U2, uv_out);
    finish(FV0, FV1, V1, FV2, V2, uv_out + op);
    return 0;
}

}  // namespace f71
