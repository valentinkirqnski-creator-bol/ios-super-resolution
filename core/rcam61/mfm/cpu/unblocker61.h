// unblocker61.h - RCam 6.1.009 MFM unblocker (unblocker.cc 0x1cfc08 -> 0x1ce1c0 -> Halide pipeline 0x219234 /
// 0x2163b4), clean-room. Same variance-loss detector as the 6.3 reference, with the
// 6.1 parameters: tile 8 raw px (4 Bayer quads), scale / offset from 0xd55c58 / 0xd55c5c, green noise model
//   range = (white << 4) - (black_g1 + black_g2) * 8, noise_scale = range * (S_g1 + S_g2) / 2,
//   noise_offset = range^2 * (O_g1 + O_g2) / 2   (0x1cfc08).
#pragma once
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <vector>

namespace ra61u {

struct Unb61Params {
    int tile = 4;               // quads
    bool green_on_even = false;
    float scale = 0.2f, offset = 0.05f;
    float noise_scale = 0.f, noise_offset = 0.f;
    float black = 0.f;          // subtracted from window-A mean (data units)
    int shift = 4;              // data = v10 << shift
};

namespace unb_detail {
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
}  // namespace unb_detail

// 6.1 algorithm (Halide 0x219234, per-row task 0x21a0b4; score loop 0x21b8ac):
//  1. demosaic_green at raw resolution, x16 domain: green sites v << 4, others (N + S + E + W) * 4; the mosaic is
//     read with the quad index mirrored at the borders (CFA phase kept);
//  2. downsampled = (2x2 box sum + 2) >> 2 per quad; B = rounding-halving [1 2 1] blur (vertical, then horizontal);
//  3. per 8x8-raw-px tile: float sums (row-major, sequential) of A = demosaic_green (64) and B (4x4 quads):
//     var = fmsub(mean, mean, sum2 / N) clamped >= 0; sig = max(meanA - black16, 0);
//     x = max(sqrt(varA) - sqrt(fma(nscale, sig, noff)), 0); sdB = sqrt(varB);
//     r = sdB != 0 ? fma(scale, (x / sdB) * K, -offset) : (x != 0 ? scale : 0); u8 = (int)clamp(r * 255, 0, 255);
//  4. output = rounding-halving [1 2 1] blur of the scores (tiles -1 and OW computed from the mirrored mosaic).
struct Unb61 {
    float scale = 0.2f, offset = 0.05f, K = 0.f, k255 = 255.f;
    float nscale = 0.f, noff = 0.f, black16 = 0.f;
    bool green_on_even = false;  // green CFA sites at (x + y) even
    int tile = 8;                // raw px
};

inline void unblocker61f(const uint16_t *raw, int W, int H, const Unb61 &p, std::vector<uint8_t> &out, int &OW, int &OH,
                         std::vector<int> *scores_out = nullptr) {
    using namespace unb_detail;
    const int PW = W / 2, PH = H / 2, T = p.tile, TQ = T / 2;
    OW = (W + T - 1) / T;
    OH = (H + T - 1) / T;
    auto R = [&](int x, int y) -> int {
        const int qx = (x >= 0 ? x / 2 : -((-x + 1) / 2)), qy = (y >= 0 ? y / 2 : -((-y + 1) / 2));
        const int X = 2 * mirror(qx, PW) + (x - 2 * qx), Y = 2 * mirror(qy, PH) + (y - 2 * qy);
        return raw[(size_t)Y * W + X];
    };
    auto isg = [&](int x, int y) { return (((x + y) & 1) == 0) == p.green_on_even; };
    // demosaic_green over raw [-T-4, W+T+4)
    const int M = T + 4, GW = W + 2 * M, GH = H + 2 * M;
    std::vector<int> g((size_t)GW * GH);
    for (int y = -M; y < H + M; ++y)
        for (int x = -M; x < W + M; ++x) {
            int v;
            if (isg(x, y)) v = (R(x, y) << 4) & 0xffff;
            else v = ((R(x, y - 1) + R(x, y + 1) + R(x - 1, y) + R(x + 1, y)) * 4) & 0xffff;
            g[(size_t)(y + M) * GW + (x + M)] = v;
        }
    auto Gv = [&](int x, int y) { return g[(size_t)(y + M) * GW + (x + M)]; };
    // downsampled quads [-M/2, PW + M/2)
    const int MQ = M / 2, DW = PW + 2 * MQ, DH = PH + 2 * MQ;
    std::vector<int> d((size_t)DW * DH);
    for (int qy = -MQ; qy < PH + MQ; ++qy)
        for (int qx = -MQ; qx < PW + MQ; ++qx)
            d[(size_t)(qy + MQ) * DW + qx + MQ] = (Gv(2 * qx, 2 * qy) + Gv(2 * qx + 1, 2 * qy) + Gv(2 * qx, 2 * qy + 1) + Gv(2 * qx + 1, 2 * qy + 1) + 2) >> 2;
    auto D = [&](int qx, int qy) { return d[(size_t)(qy + MQ) * DW + qx + MQ]; };
    auto VB = [&](int qx, int qy) { return halve(halve(D(qx, qy - 1), D(qx, qy + 1)), D(qx, qy)); };
    auto B = [&](int qx, int qy) { return halve(halve(VB(qx - 1, qy), VB(qx + 1, qy)), VB(qx, qy)); };
    const int SW = OW + 2, SH = OH + 2;
    std::vector<int> score((size_t)SW * SH);
    const float NA = (float)(T * T), NB = (float)((T * T) >> 2);
    for (int ty = -1; ty <= OH; ++ty)
        for (int tx = -1; tx <= OW; ++tx) {
            float sA = 0, sA2 = 0, sB = 0, sB2 = 0;
            for (int y = 0; y < T; ++y)
                for (int x = 0; x < T; ++x) {
                    const unsigned v = (unsigned)Gv(tx * T + x, ty * T + y);
                    sA = sA + (float)v;
                    sA2 = sA2 + (float)(int)(v * v);
                }
            for (int y = 0; y < TQ; ++y)
                for (int x = 0; x < TQ; ++x) {
                    const unsigned v = (unsigned)B(tx * TQ + x, ty * TQ + y);
                    sB = sB + (float)v;
                    sB2 = sB2 + (float)(int)(v * v);
                }
            const float mA = sA / NA, qA = sA2 / NA, mB = sB / NB, qB = sB2 / NB;
            float varA = std::fmaf(-mA, mA, qA), varB = std::fmaf(-mB, mB, qB);
            float sig = mA - p.black16;
            sig = std::fmax(sig, 0.0f); varA = std::fmax(varA, 0.0f); varB = std::fmax(varB, 0.0f);
            const float nv = std::fmaf(p.nscale, sig, p.noff);
            float x = std::sqrt(varA) - std::sqrt(nv);
            float sdB = std::sqrt(varB);
            sdB = std::fmax(sdB, 0.0f); x = std::fmax(x, 0.0f);
            const float q = (x / sdB) * p.K;
            float r = x == 0.0f ? x : p.scale;
            const float r2 = std::fmaf(p.scale, q, -p.offset);
            r = sdB == 0.0f ? r : r2;
            r = r * p.k255;
            r = std::fmin(r, p.k255);
            r = std::fmax(r, 0.0f);
            score[(size_t)(ty + 1) * SW + (tx + 1)] = (int)r;
        }
    if (scores_out) *scores_out = score;
    out.assign((size_t)OW * OH, 0);
    auto SC = [&](int x, int y) { return score[(size_t)(y + 1) * SW + (x + 1)]; };
    for (int ty = 0; ty < OH; ++ty)
        for (int tx = 0; tx < OW; ++tx) {
            auto vc = [&](int x) { return halve(halve(SC(x, ty - 1), SC(x, ty + 1)), SC(x, ty)); };
            out[(size_t)ty * OW + tx] = (uint8_t)halve(halve(vc(tx - 1), vc(tx + 1)), vc(tx));
        }
}

}  // namespace ra61u
