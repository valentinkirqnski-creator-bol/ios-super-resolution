// RCam 8.4 AE metering -> SplitHdrImage, our re-implementation (see f84_ae_internal.h).
//   AeInput (ae_input.cc 0x29864f0) -> ResampleBayerToRgb (split_hdr_image.cc 0x2989ce8; per-row body 0x298b418)
//   -> block statistics 0x2988ea8 -> black / gain-map normalisation 0x29899c8 -> CreateFromFrame 0x29869a4
//   (RMS 0x298a6b4, quantisation 0x2987028).  No FMA in any of them (checked); conversions: fcvtas (round half
//   away from zero) for the sample positions and the 15-bit quantisation, truncation for the block mask.
#include "f84_ae_internal.h"

#include <algorithm>
#include <cmath>
#include <cstring>

namespace f84 {
namespace ae {

namespace {
int32_t rnd_away(float v) {   // fcvtas
    if (std::isnan(v)) return 0;
    double d = (double)v;
    double r = d >= 0 ? std::floor(d + 0.5) : -std::floor(-d + 0.5);
    if (r >= 2147483647.0) return INT32_MAX;
    if (r <= -2147483648.0) return INT32_MIN;
    return (int32_t)r;
}
int32_t trunc_i(float v) {    // fcvtzs
    if (std::isnan(v)) return 0;
    if (v >= 2147483648.0f) return INT32_MAX;
    if (v <= -2147483648.0f) return INT32_MIN;
    return (int32_t)v;
}
void bounds(int nout, int size, std::vector<int>* b) {
    b->resize((size_t)nout + 1);
    const float inv = 1.0f / (float)nout;
    for (int i = 0; i <= nout; ++i) {
        int v = rnd_away(inv * (float)(int32_t)((uint32_t)size * (uint32_t)i)) & ~1;
        v = std::min(v, size);
        (*b)[(size_t)i] = std::max(v, 0);
    }
}
// 3x3 matrix product with the shipped operation order: o[i][j] = (L[i][0]*R[0][j] + L[i][1]*R[1][j]) + L[i][2]*R[2][j]
void mat3(const float L[9], const float R[9], float o[9]) {
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j) o[i * 3 + j] = (L[i * 3] * R[j] + L[i * 3 + 1] * R[3 + j]) + L[i * 3 + 2] * R[6 + j];
}
uint16_t q15(float v) {
    const int32_t i = rnd_away(v);
    return (uint16_t)std::min(std::max(i, 0), 0x7fff);
}
}  // namespace

void halfres_size(int w, int h, int* hw, int* hh) {
    const int mx = std::max(w, h);
    if (mx < 0x21c) {
        *hw = w / 2;
        *hh = h / 2;
    } else if (w < h) {
        *hh = 180;
        *hw = h != 0 ? (w * 180) / h : 0;
    } else {
        *hw = 180;
        *hh = w != 0 ? (h * 180) / w : 0;
    }
}

float bayer_to_rgb(const MeterInput& in, int hw, int hh, std::vector<float>* rgb) {
    const int W = in.raw_w, H = in.raw_h;
    const uint16_t white = (uint16_t)in.white_level;
    std::vector<int> yb, xb;
    bounds(hh, H, &yb);
    bounds(hw, W, &xb);
    const size_t plane = (size_t)hw * (size_t)hh;
    rgb->assign(plane * 3, 0.0f);
    std::vector<uint32_t> se((size_t)W), so((size_t)W);
    int64_t clipped = 0, total = 0;
    for (int r = 0; r < hh; ++r) {
        std::fill(se.begin(), se.end(), 0u);
        std::fill(so.begin(), so.end(), 0u);
        const int y0 = yb[(size_t)r], y1 = yb[(size_t)r + 1];
        const int d = y1 - y0;
        int n = d / 2;
        if (n > 1) n = 2;
        if (d > 1) {
            const float invn = 1.0f / (float)n;
            for (int k = 0; k < n; ++k) {
                const float t = invn * ((float)k + 0.5f);
                const float yf = t * (float)y1 + (1.0f - t) * (float)y0;
                const int yr = rnd_away(yf);
                const uint16_t* p0 = in.raw + (ptrdiff_t)(yr & ~1) * in.raw_stride;
                const uint16_t* p1 = in.raw + (ptrdiff_t)(yr | 1) * in.raw_stride;
                for (int x = 0; x < W; ++x) {
                    se[(size_t)x] += p0[x];
                    so[(size_t)x] += p1[x];
                }
                for (int x = 0; x + 1 < W; x += 2) {
                    const uint16_t m = std::max(std::max(p0[x], p0[x + 1]), std::max(p1[x], p1[x + 1]));
                    if (white <= m) ++clipped;
                }
            }
        }
        for (int c = 0; c < hw; ++c) {
            const int x0 = xb[(size_t)c], x1 = xb[(size_t)c + 1];
            uint32_t s00 = 0, s01 = 0, s10 = 0, s11 = 0;
            for (int x = x0; x < x1; x += 2) {
                s00 += se[(size_t)x];
                s10 += so[(size_t)x];
                if (x + 1 < x1) {
                    s01 += se[(size_t)x + 1];
                    s11 += so[(size_t)x + 1];
                }
            }
            int cnt = 0;
            if (d > 1) cnt = ((x1 - x0) * n) / 2;
            total += cnt;
            const float inv = 1.0f / (float)std::max(cnt, 1);
            const float a00 = inv * (float)s00, a01 = inv * (float)s01, a10 = inv * (float)s10, a11 = inv * (float)s11;
            float R, G, B;
            switch (in.bayer) {
                case 1: R = a00; G = (a01 + a10) * 0.5f; B = a11; break;
                case 2: R = a11; G = (a10 + a01) * 0.5f; B = a00; break;
                case 3: R = a01; G = (a00 + a11) * 0.5f; B = a10; break;
                default: R = a10; G = (a11 + a00) * 0.5f; B = a01; break;
            }
            const size_t o = (size_t)r * hw + c;
            (*rgb)[o] = R;
            (*rgb)[o + plane] = G;
            (*rgb)[o + 2 * plane] = B;
        }
    }
    return total != 0 ? (1.0f / (float)total) * (float)clipped : 0.0f;
}

void block_stats(const std::vector<float>& rgb, int W, int H, MeterFrame* fr) {
    const int OW = fr->tw, OH = fr->th;
    const size_t plane = (size_t)W * (size_t)H;
    const size_t n = (size_t)OW * (size_t)std::max(OH, 0);
    fr->f1.assign(n * 3, 0.0f);
    fr->f2.assign(n * 3, 0.0f);
    fr->m1.assign(n, 0);
    std::vector<int> xb((size_t)OW + 1), yb((size_t)std::max(OH, 0) + 1);
    for (int i = 0; i <= OW; ++i) xb[(size_t)i] = OW != 0 ? (i * W) / OW : 0;
    for (int j = 0; j <= OH; ++j) yb[(size_t)j] = OH != 0 ? (j * H) / OH : 0;
    for (int j = 0; j < OH; ++j) {
        const int y0 = yb[(size_t)j];
        int y1 = yb[(size_t)j + 1];
        y1 = (y1 <= y0) ? y0 + 1 : std::min(y1, H);
        for (int i = 0; i < OW; ++i) {
            const int x0 = xb[(size_t)i];
            int x1 = xb[(size_t)i + 1];
            x1 = (x1 <= x0) ? x0 + 1 : std::min(x1, W);
            const int cnt = (x1 - x0) * (y1 - y0);
            float S0 = 0, S1 = 0, S2 = 0;
            for (int y = y0; y < y1; ++y)
                for (int x = x0; x < x1; ++x) {
                    const size_t p = (size_t)y * W + x;
                    S0 = rgb[p] + S0;
                    S1 = rgb[p + plane] + S1;
                    S2 = rgb[p + 2 * plane] + S2;
                }
            const float inv = 1.0f / (float)cnt;
            const float thr = (inv * S0 + inv * S1) + inv * S2;
            float B0 = 0, B1 = 0, B2 = 0, D0 = 0, D1 = 0, D2 = 0;
            int nb = 0;
            for (int y = y0; y < y1; ++y)
                for (int x = x0; x < x1; ++x) {
                    const size_t p = (size_t)y * W + x;
                    const float a = rgb[p], b = rgb[p + plane], c = rgb[p + 2 * plane];
                    if (thr < (a + b) + c) {
                        B0 = a + B0; B1 = b + B1; B2 = c + B2;
                        ++nb;
                    } else {
                        D0 = a + D0; D1 = b + D1; D2 = c + D2;
                    }
                }
            const int nd = cnt - nb;
            const size_t o = (size_t)j * OW + i;
            float* f1 = &fr->f1[o * 3];
            float* f2 = &fr->f2[o * 3];
            if (nd != 0 && nb != 0) {
                const float ib = 1.0f / (float)nb, id = 1.0f / (float)nd;
                f1[0] = ib * B0; f1[1] = ib * B1; f1[2] = ib * B2;
                f2[0] = id * D0; f2[1] = id * D1; f2[2] = id * D2;
                fr->m1[o] = (uint8_t)trunc_i(inv * (float)(nb * 255));
            } else {
                const float s0 = nd == 0 ? B0 : D0, s1 = nd == 0 ? B1 : D1, s2 = nd == 0 ? B2 : D2;
                f1[0] = f2[0] = inv * s0;
                f1[1] = f2[1] = inv * s1;
                f1[2] = f2[2] = inv * s2;
                fr->m1[o] = 0x80;
            }
        }
    }
}

// bilinear sample of a 4-channel interleaved gain map at normalised (u, v), corner aligned (0x2ca176c)
float gm_sample(const float* gm, int gw, int gh, float u, float v, int c) {
    const float x = (float)(gw - 1) * u, y = (float)(gh - 1) * v;
    const int ix = (int)x, iy = (int)y;
    const int gxm = gw - 1, gym = gh - 1;
    const int x0 = ix < 0 ? 0 : std::min(ix, gxm);
    const int x1 = ix + 1 < 0 ? 0 : std::min(ix + 1, gxm);
    const int y0 = iy < 0 ? 0 : std::min(iy, gym);
    const int y1 = iy + 1 < 0 ? 0 : std::min(iy + 1, gym);
    const float fy = y - (float)iy, fx = x - (float)ix;
    auto G = [&](int xx, int yy) { return gm[((size_t)yy * gw + xx) * 4 + c]; };
    return (1.0f - fy) * ((1.0f - fx) * G(x0, y0) + fx * G(x1, y0)) + fy * ((1.0f - fx) * G(x0, y1) + fx * G(x1, y1));
}

void normalize_frame(MeterFrame* fr, const float black[3], const float* gm, int gw, int gh) {
    const int H = fr->th, W = fr->tw;
    if (H < 1) return;
    const float hy = 0.5f / (float)H, hx = 0.5f / (float)W;
    for (int j = 0; j < H; ++j) {
        const float v = hy + (hy + hy) * (float)j;
        for (int i = 0; i < W; ++i) {
            const float u = hx + (hx + hx) * (float)i;
            float g[3];
            g[0] = gm_sample(gm, gw, gh, u, v, 0);
            g[1] = (gm_sample(gm, gw, gh, u, v, 1) + gm_sample(gm, gw, gh, u, v, 2)) * 0.5f;
            g[2] = gm_sample(gm, gw, gh, u, v, 3);
            const size_t o = ((size_t)j * W + i) * 3;
            for (int c = 0; c < 3; ++c) {
                float& a1 = fr->f1[o + c];
                float& a2 = fr->f2[o + c];
                const float b = black[c];
                if (b < a2 || b + b < a1) {
                    const float v1 = (a1 - b) * g[c];
                    const float v2 = g[c] * (a2 - b);
                    a1 = v1 > 0.0f ? v1 : 0.0f;
                    a2 = v2 > 0.0f ? v2 : 0.0f;
                } else {
                    float vv = ((a1 + a2) * 0.5f - b) * g[c];
                    vv = vv > 0.0f ? vv : 0.0f;
                    a1 = vv;
                    a2 = vv;
                }
            }
        }
    }
}

bool create_split_hdr(const MeterFrame& fr, const MeterInput& in, SplitHdr* out) {
    const int W = fr.tw, H = fr.th;
    float frac = fr.fraction;
    if (frac < 0.0f || 1.0f < frac) frac = 0.0f;   // RCam logs "fraction_pixels_clipped was not computed ..."
    // RMS per channel of the mask-weighted blend (0x298a6b4)
    const float k255 = 0.003921569f;
    float tot[3] = {0, 0, 0};
    for (int y = 0; y < H; ++y) {
        float rs[3] = {0, 0, 0};
        for (int x = 0; x < W; ++x) {
            const size_t o = (size_t)y * W + x;
            const float fa = (float)fr.m1[o], fb = (float)(fr.m1[o] ^ 0xff);
            for (int c = 0; c < 3; ++c) {
                const float v = (fr.f1[o * 3 + c] * fa + fr.f2[o * 3 + c] * fb) * k255;
                rs[c] = rs[c] + v * v;
            }
        }
        for (int c = 0; c < 3; ++c) tot[c] = rs[c] + tot[c];
    }
    const float np = (float)(H * W);
    float rms[3];
    for (int c = 0; c < 3; ++c) rms[c] = std::sqrt(tot[c] / np);
    // AwbInfo gains (R, (Gr + Gb) / 2, B)
    const float gR = in.wb[0], gG = (in.wb[1] + in.wb[2]) * 0.5f, gB = in.wb[3];
    float m = gG * rms[1];
    if (m <= rms[0] * gR) m = rms[0] * gR;
    float t = gB * rms[2];
    if (t <= m) t = m;
    const float m16 = t != 0.0f ? t * 16.0f : 16.0f;
    const float vs = 32767.0f / m16;
    const float D[9] = {gR, 0, 0, 0, gG, 0, 0, 0, gB};
    const float S[9] = {vs, 0, 0, 0, vs, 0, 0, 0, vs};
    float A[9], T[9];
    mat3(in.ccm, D, A);
    mat3(A, S, T);
    out->w = W;
    out->h = H;
    const size_t n = (size_t)W * (size_t)std::max(H, 0);
    for (int k = 0; k < 4; ++k) out->view[k].assign(n * 3, 0);
    out->mask.assign(fr.m1.begin(), fr.m1.begin() + (ptrdiff_t)n);
    auto quant = [&](const std::vector<float>& f, std::vector<uint16_t>& v, std::vector<uint16_t>& vt) {
        for (size_t o = 0; o < n; ++o) {
            const float r = f[o * 3], g = f[o * 3 + 1], b = f[o * 3 + 2];
            v[o * 3 + 0] = q15(r * vs);
            v[o * 3 + 1] = q15(g * vs);
            v[o * 3 + 2] = q15(b * vs);
            vt[o * 3 + 0] = q15((r * T[0] + g * T[1]) + b * T[2]);
            vt[o * 3 + 1] = q15((r * T[3] + g * T[4]) + b * T[5]);
            vt[o * 3 + 2] = q15((r * T[6] + g * T[7]) + b * T[8]);
        }
    };
    quant(fr.f2, out->view[1], out->view[3]);
    quant(fr.f1, out->view[0], out->view[2]);
    out->tet = (in.tet * (float)fr.white_minus_black) / m16;
    out->has_faces = in.has_faces ? 1 : 0;
    out->fraction_clipped = frac;
    out->awb_ct = in.awb_ct;
    std::memcpy(out->awb_gains, in.wb, sizeof(out->awb_gains));
    std::memcpy(out->awb_ccm, in.ccm, sizeof(out->awb_ccm));
    out->view_scale = vs;
    std::memcpy(out->T, T, sizeof(T));
    std::memcpy(out->rms, rms, sizeof(rms));
    return true;
}

bool build_split_hdr(const Lib& lib, const MeterInput& in, SplitHdr* out) {
    (void)lib;
    if (!in.raw || in.raw_w <= 0 || in.raw_h <= 0 || in.bayer < 1 || in.bayer > 4) return false;
    if (!in.gain_map || in.gm_w < 1 || in.gm_h < 1) return false;   // RCam: "A non-empty SGM must be provided"
    int hw, hh;
    halfres_size(in.raw_w, in.raw_h, &hw, &hh);
    std::vector<float> rgb;
    MeterFrame fr;
    fr.fraction = bayer_to_rgb(in, hw, hh, &rgb);
    fr.tw = 40;
    fr.th = rnd_away(((1.0f / (float)in.raw_w) * (float)in.raw_h) * 40.0f);
    block_stats(rgb, hw, hh, &fr);
    float b[3];
    const float* bl = in.black;
    switch (in.bayer) {
        case 4: b[0] = bl[2]; b[1] = (bl[0] + bl[3]) * 0.5f; b[2] = bl[1]; break;
        case 3: b[0] = bl[1]; b[1] = (bl[3] + bl[0]) * 0.5f; b[2] = bl[2]; break;
        case 2: b[0] = bl[3]; b[1] = (bl[1] + bl[2]) * 0.5f; b[2] = bl[0]; break;
        default: b[0] = bl[0]; b[1] = (bl[2] + bl[1]) * 0.5f; b[2] = bl[3]; break;
    }
    normalize_frame(&fr, b, in.gain_map, in.gm_w, in.gm_h);
    float mb = b[0];
    if (mb <= b[1]) mb = b[1];
    if (mb <= b[2]) mb = b[2];
    fr.white_minus_black = (int)((float)in.white_level - mb);
    return create_split_hdr(fr, in, out);
}

}  // namespace ae
}  // namespace f84
