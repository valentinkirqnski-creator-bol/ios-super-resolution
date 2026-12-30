// area71.cpp - see area71.h
#include "area71.h"

#include <algorithm>
#include <atomic>
#include <cmath>

#include "f71_par.h"

namespace f71 {
namespace {
constexpr int kTile = 96, kPad = 48, kQ = 4;   // kQ: colour is smoothed at a quarter of the size
constexpr float kFull = 2.0f, kNone = 6.0f;   // frames in the merge: full strength up to the first, nothing from the second on
}  // namespace

float denoise_few_frames(uint16_t* rgb, int w, int h, const AreaDenoise& p) {
    if (!rgb || w < 64 || h < 64 || p.frames < 2 || p.gw < 2 || p.gh < 2 || p.others.size() != (size_t)p.gw * p.gh ||
        !(p.noise_s > 0.0) || !(p.white > p.black) || !(p.strength > 0.0f)) return 0.0f;
    const float none = std::min(kNone, 0.75f * (float)p.frames), full = std::min(kFull, 0.5f * none);
    if (!(none > 1.05f)) return 0.0f;
    // strength per map cell; the highest frame count around it decides nothing, the lowest does (soft borders)
    std::vector<float> act(p.others.size());
    for (size_t i = 0; i < act.size(); ++i) act[i] = std::min(1.0f, std::max(0.0f, (none - (1.0f + p.others[i])) / (none - full)));
    auto strength = [&](int x, int y) {
        const float u = std::min((float)p.gw - 1.001f, std::max(0.0f, ((float)x + 0.5f) * p.gw / w - 0.5f));
        const float v = std::min((float)p.gh - 1.001f, std::max(0.0f, ((float)y + 0.5f) * p.gh / h - 0.5f));
        const int i = (int)u, j = (int)v;
        const float a = u - i, b = v - j;
        const float* q = &act[(size_t)j * p.gw + i];
        return (q[0] * (1 - a) + q[1] * a) * (1 - b) + (q[p.gw] * (1 - a) + q[p.gw + 1] * a) * b;
    };
    const int tx = (w + kTile - 1) / kTile, ty = (h + kTile - 1) / kTile;
    std::vector<int> work;
    for (int j = 0; j < ty; ++j)
        for (int i = 0; i < tx; ++i) {
            const int gx0 = std::max(0, i * kTile * p.gw / w - 1), gx1 = std::min(p.gw - 1, (i + 1) * kTile * p.gw / w + 1);
            const int gy0 = std::max(0, j * kTile * p.gh / h - 1), gy1 = std::min(p.gh - 1, (j + 1) * kTile * p.gh / h + 1);
            bool any = false;
            for (int y = gy0; y <= gy1 && !any; ++y)
                for (int x = gx0; x <= gx1; ++x)
                    if (act[(size_t)y * p.gw + x] > 0.02f) { any = true; break; }
            if (any) work.push_back(j * tx + i);
        }
    if (work.empty()) return 0.0f;
    const std::vector<uint16_t> src(rgb, rgb + (size_t)w * h * 3);   // tiles read their neighbours' untouched samples
    // white balanced x -> noise of one frame is 1 (per channel its own curve)
    const float inv = 1.0f / (p.white - p.black);
    float s[3], c0[3];
    for (int c = 0; c < 3; ++c) { s[c] = (float)p.noise_s; c0[c] = (float)(p.noise_o / p.noise_s + 0.375 * p.noise_s); }
    const float wsc = 1.0f / std::sqrt(p.gain[0]), wsb = 1.0f / std::sqrt(p.gain[2]);
    par_rows((int)work.size(), [&](int a, int b) {
        constexpr int N = kTile + 2 * kPad, L = N / kQ;
        std::vector<float> f((size_t)N * N * 6 + (size_t)L * L * 5);
        float *Y = f.data(), *U = Y + N * N, *V = U + N * N, *Ys = V + N * N, *t = Ys + N * N, *Yc = t + N * N;
        float *ly = Yc + N * N, *lu = ly + L * L, *lv = lu + L * L, *fu = lv + L * L, *fv = fu + L * L;
        auto blur = [&](const float* q, float* o) {   // 1 4 6 4 1
            for (int y = 0; y < N; ++y)
                for (int x = 0; x < N; ++x) {
                    const float* r = q + y * N;
                    auto g = [&](int k) { return r[std::min(N - 1, std::max(0, x + k))]; };
                    t[y * N + x] = (6 * g(0) + 4 * (g(-1) + g(1)) + g(-2) + g(2)) / 16.0f;
                }
            for (int y = 0; y < N; ++y)
                for (int x = 0; x < N; ++x) {
                    auto g = [&](int k) { return t[std::min(N - 1, std::max(0, y + k)) * N + x]; };
                    o[y * N + x] = (6 * g(0) + 4 * (g(-1) + g(1)) + g(-2) + g(2)) / 16.0f;
                }
        };
        for (int k = a; k < b; ++k) {
            const int x0 = work[(size_t)k] % tx * kTile, y0 = work[(size_t)k] / tx * kTile;
            const int x1 = std::min(w, x0 + kTile), y1 = std::min(h, y0 + kTile);
            for (int y = 0; y < N; ++y)
                for (int x = 0; x < N; ++x) {
                    const int X = std::min(w - 1, std::max(0, x0 - kPad + x)), Yy = std::min(h - 1, std::max(0, y0 - kPad + y));
                    const uint16_t* q = &src[((size_t)Yy * w + X) * 3];
                    float g[3];
                    for (int c = 0; c < 3; ++c) {
                        const float v = ((float)q[c] - p.black) * inv + c0[c];
                        g[c] = v > 0.0f ? 2.0f * std::sqrt(v / s[c]) : 0.0f;
                    }
                    // red and blue on green's scale (balanced): a grey surface has U = V = 0 but for the black offsets
                    const float r = g[0] / wsc, bl = g[2] / wsb;
                    const int i = y * N + x;
                    Y[i] = 0.25f * r + 0.5f * g[1] + 0.25f * bl;
                    U[i] = r - g[1];
                    V[i] = bl - g[1];
                }
            // a single pixel far from all its neighbours is brought to the edge of their range
            for (int y = 0; y < N; ++y)
                for (int x = 0; x < N; ++x) {
                    const int i = y * N + x;
                    if (x < 1 || y < 1 || x > N - 2 || y > N - 2) { Yc[i] = Y[i]; continue; }
                    float lo[2] = {1e30f, 1e30f}, hi[2] = {-1e30f, -1e30f};   // the two lowest and highest around it
                    for (int d : {-N - 1, -N, -N + 1, -1, 1, N - 1, N, N + 1}) {
                        const float v = Y[i + d];
                        if (v < lo[0]) { lo[1] = lo[0]; lo[0] = v; } else if (v < lo[1]) lo[1] = v;
                        if (v > hi[0]) { hi[1] = hi[0]; hi[0] = v; } else if (v > hi[1]) hi[1] = v;
                    }
                    Yc[i] = std::min(hi[1], std::max(lo[1], Y[i]));
                }
            blur(Yc, Ys);
            // colour at a quarter of the size: 17 x 17 places, the brightness as guide
            for (int y = 0; y < L; ++y)
                for (int x = 0; x < L; ++x) {
                    float a3[3] = {0, 0, 0};
                    for (int j = 0; j < kQ; ++j)
                        for (int l = 0; l < kQ; ++l) {
                            const int q = (y * kQ + j) * N + x * kQ + l;
                            a3[0] += Y[q]; a3[1] += U[q]; a3[2] += V[q];
                        }
                    ly[y * L + x] = a3[0] / (kQ * kQ); lu[y * L + x] = a3[1] / (kQ * kQ); lv[y * L + x] = a3[2] / (kQ * kQ);
                }
            const int m0 = kPad / kQ - 2, m1 = L - m0;
            for (int y = m0; y < m1; ++y)
                for (int x = m0; x < m1; ++x) {
                    const int i = y * L + x;
                    float su = 0, sv = 0, sw = 0;
                    for (int j = std::max(-8, -y); j <= std::min(8, L - 1 - y); ++j)
                        for (int l = std::max(-8, -x); l <= std::min(8, L - 1 - x); ++l) {
                            const int q = i + j * L + l;
                            const float d = ly[q] - ly[i], du = lu[q] - lu[i], dv = lv[q] - lv[i];
                            const float e = (float)(j * j + l * l) * 0.02f + d * d * 1.2f + (du * du + dv * dv) * 0.09f;
                            if (e > 6.0f) continue;
                            const float g = std::exp(-e);
                            su += g * lu[q]; sv += g * lv[q]; sw += g;
                        }
                    fu[i] = su / sw;
                    fv[i] = sv / sw;
                }
            for (int y = y0; y < y1; ++y)
                for (int x = x0; x < x1; ++x) {
                    const float m = strength(x, y) * p.strength;
                    if (!(m > 0.0f)) continue;
                    const int cx = x - x0 + kPad, cy = y - y0 + kPad, i = cy * N + cx;
                    // colour: from the four quarter-size places around, those of like brightness first
                    const float qx = ((float)cx + 0.5f) / kQ - 0.5f, qy = ((float)cy + 0.5f) / kQ - 0.5f;
                    const int ix = (int)qx, iy = (int)qy;
                    float su = 0, sv = 0, sw = 0;
                    for (int j = 0; j < 2; ++j)
                        for (int l = 0; l < 2; ++l) {
                            const int q = (iy + j) * L + ix + l;
                            const float d = ly[q] - Ys[i];
                            const float g = (l ? qx - ix : 1 - qx + ix) * (j ? qy - iy : 1 - qy + iy) / (1.0f + d * d) + 1e-6f;
                            su += g * fu[q]; sv += g * fv[q]; sw += g;
                        }
                    const float uo = su / sw, vo = sv / sw;
                    // brightness: patches of 3 x 3 in 11 x 11
                    float sy = 0, syw = 0;
                    for (int j = -5; j <= 5; ++j)
                        for (int l = -5; l <= 5; ++l) {
                            const int q = i + j * N + l;
                            float d = 0;
                            for (int r = -1; r <= 1; ++r)
                                for (int z = -1; z <= 1; ++z) { const float e = Yc[q + r * N + z] - Yc[i + r * N + z]; d += e * e; }
                            const float ds = Ys[q] - Ys[i];
                            const float e = std::max(0.0f, d / 9.0f - 0.8f) * 0.9f + ds * ds * 0.6f;
                            if (e > 6.0f) continue;
                            const float g = std::exp(-e);
                            sy += g * Yc[q]; syw += g;
                        }
                    const float yo = Y[i] + m * (0.85f * (sy / syw) + 0.15f * Yc[i] - Y[i]);
                    // back: colour goes all the way, brightness keeps a little grain
                    const uint16_t* q0 = &src[((size_t)y * w + x) * 3];
                    float g[3], u = 0, v = 0;
                    for (int c = 0; c < 3; ++c) {
                        const float z = ((float)q0[c] - p.black) * inv + c0[c];
                        g[c] = z > 0.0f ? 2.0f * std::sqrt(z / s[c]) : 0.0f;
                    }
                    u = g[0] / wsc - g[1];
                    v = g[2] / wsb - g[1];
                    u += m * (uo - u);
                    v += m * (vo - v);
                    const float gg = yo - 0.25f * (u + v), o3[3] = {std::max(0.0f, gg + u) * wsc, std::max(0.0f, gg), std::max(0.0f, gg + v) * wsb};
                    uint16_t* o = rgb + ((size_t)y * w + x) * 3;
                    for (int c = 0; c < 3; ++c)
                        o[c] = (uint16_t)std::min(65535.0f, std::max(0.0f, (0.25f * o3[c] * o3[c] * s[c] - c0[c]) * (p.white - p.black) + p.black + 0.5f));
                }
        }
    }, 1);
    return (float)work.size() / (float)(tx * ty);
}

}  // namespace f71
