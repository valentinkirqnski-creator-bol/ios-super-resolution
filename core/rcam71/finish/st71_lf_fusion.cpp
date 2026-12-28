// Stages: HDR+ style exposure fusion of synthetic exposures (RCam Begin/Continue/PartialFuse/Fuse/
// CollapseLaplacianPyramid/EndExposureFusion Halide pipelines, driven by RunHdrAndLcaRaw).
//
// Level-0 ("begin"): luma-like key L = min(((min(R,G,B) + 3*max(R,G,B) + 2) >> 2) as u16, 4095);
// n exposures e_k = tonemap_curves[k][L]; weights w_k = weight_curves[k][L] (k < n-1), w_{n-1} = 4096 - sum.
// Gaussian level 1 of the 2n-1 channels [e_0..e_{n-1}, w_0..w_{n-2}]: 4x4 kernel
//   [2 4 4 2; 4 6 6 4; 4 6 6 4; 2 4 4 2] / 64 over rows/cols 2j-1..2j+2 (edge clamp), round (+32)>>6.
// Laplacian l_k = e_k - up(g1_k), up = bilinear 9/3/3/1 (+8)>>4 towards the nearer coarse neighbours.
// Fused detail f = (sum_k w_k l_k + 2048) >> 12, then optional local-contrast gain (lcf) and
// optional detail compression (dhs), see fuse_post().
#include "st71_lf_common.h"
#include "st71_lf.h"

namespace f71lf {

static inline int clampi(int v, int lo, int hi) { return v < lo ? lo : (v > hi ? hi : v); }

// 2x pyramid downsample of one plane (W x H) into (OW x OH)
void pyr_down(const int16_t* in, int W, int H, int16_t* out, int OW, int OH) {
    static const int K[4] = {2, 4, 4, 2};   // separable profile is not exact; use the 2D table below
    static const int K2[4][4] = {{2, 4, 4, 2}, {4, 6, 6, 4}, {4, 6, 6, 4}, {2, 4, 4, 2}};
    (void)K;
    for (int j = 0; j < OH; ++j)
        for (int i = 0; i < OW; ++i) {
            int32_t s = 0;
            for (int dy = 0; dy < 4; ++dy) {
                int y = clampi(2 * j - 1 + dy, 0, H - 1);
                for (int dx = 0; dx < 4; ++dx) {
                    int x = clampi(2 * i - 1 + dx, 0, W - 1);
                    s += K2[dy][dx] * in[(size_t)y * W + x];
                }
            }
            out[(size_t)j * OW + i] = (int16_t)((s + 32) >> 6);
        }
}

// bilinear 2x upsample value at fine pixel (x, y) from coarse plane g (GW x GH)
static inline int32_t pyr_up_at(const int16_t* g, int GW, int GH, int x, int y) {
    int j = y >> 1, i = x >> 1;
    int jn = (y & 1) ? j + 1 : j - 1, in_ = (x & 1) ? i + 1 : i - 1;
    j = clampi(j, 0, GH - 1); jn = clampi(jn, 0, GH - 1);
    i = clampi(i, 0, GW - 1); in_ = clampi(in_, 0, GW - 1);
    int32_t a = g[(size_t)j * GW + i], b = g[(size_t)j * GW + in_], c = g[(size_t)jn * GW + i], d = g[(size_t)jn * GW + in_];
    return (9 * a + 3 * b + 3 * c + d + 8) >> 4;
}

// local-contrast gain and detail compression applied to the fused detail f
static inline int16_t fuse_post(int16_t f, int lcf_on, int m, int dhs_on) {
    int16_t fp = f;
    if (lcf_on) {
        int F = (256 - m) * 246 + m * 307;
        int G = (F + 8) >> 4;
        int a = std::abs((int)f);
        if (a > 65535) a = 65535;
        a = std::min(a, 290);
        a = std::max(a, 16);
        int t;
        if (a < 32) t = (int16_t)((a << 4) - 256);
        else if (a < 160) t = 256;
        else t = (int)((uint32_t)(146324 - 504 * a) >> 8);
        int32_t factor = (int32_t)((int16_t)(256 - t)) * 16 + (int32_t)((uint32_t)(128 + G * t) >> 8);
        int16_t fac16 = (int16_t)factor;
        fp = (int16_t)((2048 + (int32_t)f * fac16) >> 12);
    }
    if (dhs_on) {
        uint16_t b = (uint16_t)std::abs((int)fp);
        uint32_t bb;
        if (b < 400) bb = b;
        else if (b < 550) bb = (60203u + 106u * b) >> 8;
        else bb = (128u + 215u * b) >> 8;
        int16_t sgn = fp < 0 ? -1 : 1;
        fp = (int16_t)((int16_t)bb * sgn);
    }
    return fp;
}

void fusion_begin(const int16_t* rgb, int W, int H, const int16_t* tc, const int16_t* wc, int nexp, int lcf_on,
                  const uint8_t* lcf_map, int dhs_on, int16_t* lp_out, int16_t* g1_out, int GW, int GH) {
    const size_t n = (size_t)W * H, gn = (size_t)GW * GH;
    const int nch = 2 * nexp - 1;
    std::vector<int16_t> g0((size_t)nch * n);
    for (size_t p = 0; p < n; ++p) {
        int r = rgb[p], g = rgb[n + p], b = rgb[2 * n + p];
        int mn = std::min(std::min(r, g), b), mx = std::max(std::max(r, g), b);
        uint16_t L16 = (uint16_t)((mn + 3 * mx + 2) >> 2);
        int L = std::min<int>(L16, 4095);
        for (int k = 0; k < nexp; ++k) g0[k * n + p] = tc[(size_t)k * 4096 + L];
        for (int k = 0; k + 1 < nexp; ++k) g0[(nexp + k) * n + p] = wc[(size_t)k * 4096 + L];
    }
    for (int c = 0; c < nch; ++c) pyr_down(&g0[c * n], W, H, g1_out + c * gn, GW, GH);
    for (int y = 0; y < H; ++y)
        for (int x = 0; x < W; ++x) {
            size_t p = (size_t)y * W + x;
            int32_t s = 0, wsum = 0;
            for (int k = 0; k < nexp; ++k) {
                int32_t w;
                if (k + 1 < nexp) { w = g0[(nexp + k) * n + p]; wsum += w; }
                else w = (int16_t)(4096 - wsum);
                int16_t l = (int16_t)(g0[k * n + p] - pyr_up_at(g1_out + k * gn, GW, GH, x, y));
                s += w * l;
            }
            int16_t f = (int16_t)((s + 2048) >> 12);
            lp_out[p] = fuse_post(f, lcf_on, lcf_map ? lcf_map[p] : 255, dhs_on);
        }
}

}  // namespace f71lf

namespace f71lf {

// Coarser levels ("continue"): input is a Gaussian level with 2n-1 channels [e_0..e_{n-1}, w_0..w_{n-2}].
void fusion_continue(const int16_t* g, int W, int H, int nexp, int lcf_on, const uint8_t* lcf_map, int dhs_on,
                     int16_t* lp_out, int16_t* g1_out, int GW, int GH) {
    const size_t n = (size_t)W * H, gn = (size_t)GW * GH;
    const int nch = 2 * nexp - 1;
    for (int c = 0; c < nch; ++c) pyr_down(g + c * n, W, H, g1_out + c * gn, GW, GH);
    for (int y = 0; y < H; ++y)
        for (int x = 0; x < W; ++x) {
            size_t p = (size_t)y * W + x;
            int32_t s = 0, wsum = 0;
            for (int k = 0; k < nexp; ++k) {
                int32_t w;
                if (k + 1 < nexp) { w = g[(nexp + k) * n + p]; wsum += w; }
                else w = (int16_t)(4096 - wsum);
                int16_t l = (int16_t)(g[k * n + p] - pyr_up_at(g1_out + k * gn, GW, GH, x, y));
                s += w * l;
            }
            int16_t f = (int16_t)((s + 2048) >> 12);
            lp_out[p] = fuse_post(f, lcf_on, lcf_map ? lcf_map[p] : 255, dhs_on);
        }
}

}  // namespace f71lf

namespace f71lf {

static inline int16_t fused_at(const int16_t* g, size_t n, size_t p, int nexp) {
    int32_t s = 0;
    uint16_t wsum = 0;
    for (int k = 0; k < nexp; ++k) {
        int32_t w;
        if (k + 1 < nexp) { w = g[(nexp + k) * n + p]; wsum = (uint16_t)(wsum + (uint16_t)w); }
        else w = (int16_t)(4096 - wsum);
        s += w * g[k * n + p];
    }
    return (int16_t)(uint16_t)((uint32_t)(s + 0x800) >> 12);
}

// Coarsest level: weighted average of the exposures, (sum w_k e_k + 2048) >> 12
void fusion_fuse(const int16_t* g, int W, int H, int nexp, int16_t* out) {
    const size_t n = (size_t)W * H;
    for (size_t p = 0; p < n; ++p) out[p] = fused_at(g, n, p, nexp);
}

// Pull every exposure towards the fused value by fuse_amount (16-bit lerp, weight q = trunc(a * 65535)):
// e' = lerp_u16(e ^ 0x8000, f ^ 0x8000, q) ^ 0x8000, lerp_u16(x, y, q) = t + (t >> 16) >> 16,
// t = x * (65535 - q) + y * q + 32768.  Weight channels are copied.
void fusion_partial_fuse(const int16_t* g, int W, int H, int nexp, float amount, int16_t* out) {
    const size_t n = (size_t)W * H;
    const uint32_t q = (uint32_t)fcvtzs(amount * 65535.0f) & 0xffff;
    const uint32_t qi = q ^ 0xffff;
    for (size_t p = 0; p < n; ++p) {
        uint32_t f = (uint16_t)fused_at(g, n, p, nexp) ^ 0x8000u;
        for (int k = 0; k < 2 * nexp - 1; ++k) {
            uint16_t e = (uint16_t)g[k * n + p];
            if (k < nexp) {
                uint32_t t = (uint32_t)(e ^ 0x8000u) * qi + f * q + 0x8000u;
                t = (t + (t >> 16)) >> 16;
                out[k * n + p] = (int16_t)(uint16_t)(t ^ 0x8000u);
            } else {
                out[k * n + p] = (int16_t)e;
            }
        }
    }
}

}  // namespace f71lf

namespace f71lf {

// Collapse one Laplacian level: out = l + up(coarse) (int16 wrap-around)
void fusion_collapse(const int16_t* coarse, int GW, int GH, const int16_t* l, int W, int H, int16_t* out) {
    for (int y = 0; y < H; ++y)
        for (int x = 0; x < W; ++x) {
            size_t p = (size_t)y * W + x;
            out[p] = (int16_t)(l[p] + pyr_up_at(coarse, GW, GH, x, y));
        }
}

}  // namespace f71lf

namespace f71lf {

// Final level: tone-mapped key T = clamp(l0 + up(coarse), 0, 4500) (gamma domain), back to linear through the
// gamma_to_linear LUT extended to 4501 entries by linear extrapolation of its last 31-entry slope, then every
// colour channel is scaled by max(lin(T), key) / key:  out = max(clamp(floor((in * max(lin,key) + key/2) / key), 0, 4095), in),
// key = max(u16((min + 3*max + 2) >> 2), 1).
void fusion_end(const int16_t* rgb, int W, int H, const int16_t* coarse, int GW, int GH, const int16_t* l0,
                const uint16_t* g2l, int16_t* out) {
    uint16_t ext[4501];
    const int16_t slope = (int16_t)(g2l[4095] - g2l[4064]);
    for (int i = 0; i < 4501; ++i) {
        int ii = i > 4095 ? i : 4095;
        float v = (float)(ii - 4095) * (float)slope;
        v = v * bits2f(0x3d042108);
        v = a_fmax(a_fmin(std::nearbyint(v), 65535.0f), 0.0f);
        int base = g2l[std::min(i, 4095)];
        ext[i] = (uint16_t)(base + fcvtzs(v));
    }
    const size_t n = (size_t)W * H;
    for (int y = 0; y < H; ++y)
        for (int x = 0; x < W; ++x) {
            size_t p = (size_t)y * W + x;
            int16_t T = (int16_t)(l0[p] + pyr_up_at(coarse, GW, GH, x, y));
            int t = std::max(std::min((int)T, 4500), 0);
            int32_t lin = (int16_t)ext[t];
            int r = rgb[p], g = rgb[n + p], b = rgb[2 * n + p];
            int mn = std::min(std::min(r, g), b), mx = std::max(std::max(r, g), b);
            uint16_t key = (uint16_t)((mn + 3 * mx + 2) >> 2);
            if (key < 1) key = 1;
            int32_t half = key >> 1, den = key;
            if (lin < (int32_t)key) lin = key;   // the gain never drops below 1
            for (int c = 0; c < 3; ++c) {
                int32_t num = (int32_t)rgb[c * n + p] * (int16_t)lin + half;
                int32_t q = num / den;
                int32_t rem = num - q * den;
                q += rem >> 31;
                q = std::min(q, 4095);
                q = std::max(q, 0);
                q = std::max(q, (int32_t)rgb[c * n + p]);   // never below the input (input may be 4096)
                out[c * n + p] = (int16_t)q;
            }
        }
}

}  // namespace f71lf

namespace f71lf {

// nearest-neighbour resize of the local-contrast map (u8) to a pyramid level
static void lcf_map_resize(const uint8_t* src, int Ws, int Hs, int W, int H, std::vector<uint8_t>& out) {
    out.assign((size_t)W * H, 0);
    for (int y = 0; y < H; ++y) {
        int sy = H ? (H / 2 + y * Hs) / H : 0;
        sy = std::max(0, std::min(sy, Hs - 1));
        for (int x = 0; x < W; ++x) {
            int sx = W ? (W / 2 + x * Ws) / W : 0;
            sx = std::max(0, std::min(sx, Ws - 1));
            out[(size_t)y * W + x] = src[(size_t)sy * Ws + sx];
        }
    }
}

// RunHdrAndLcaRaw equivalent: full exposure-fusion local tone mapping of a 12-bit linear RGB image.
// thr = {lcf_lo, lcf_hi, dhs_lo, dhs_hi}: a level with scale s = 1/max(w,h) gets local-contrast gain when
// lcf_lo <= s <= lcf_hi and detail compression when dhs_lo <= s <= dhs_hi (constants read from the library).
void fusion_run(const int16_t* rgb, int W, int H, const int16_t* tc, const int16_t* wc, int nexp, const uint16_t* g2l,
                const uint8_t* lcf_src, int Ws, int Hs, const float thr[4], int16_t* out) {
    float f = std::log2(std::min(W, H) * 0.5f);
    if (f <= 1.0f) f = 1.0f;
    float ip;
    float frac = std::modf(f, &ip);
    const int nlev = (int)ip + (frac > 0.0f ? 1 : 0);
    const int nch = 2 * nexp - 1;
    auto inr = [](float s, float lo, float hi) { return lo <= s && s <= hi; };
    std::vector<std::vector<int16_t>> lap(nlev);
    std::vector<int> lw(nlev + 1), lh(nlev + 1);
    lw[0] = W; lh[0] = H;
    std::vector<uint8_t> map;
    // level 0
    {
        float s = 1.0f / (float)std::max(W, H);
        int lcf = inr(s, thr[0], thr[1]), dhs = inr(s, thr[2], thr[3]);
        if (lcf) lcf_map_resize(lcf_src, Ws, Hs, W, H, map);
        lw[1] = (W + 1) / 2; lh[1] = (H + 1) / 2;
        lap[0].resize((size_t)W * H);
    }
    std::vector<int16_t> g((size_t)nch * lw[1] * lh[1]);
    {
        float s = 1.0f / (float)std::max(W, H);
        int lcf = inr(s, thr[0], thr[1]), dhs = inr(s, thr[2], thr[3]);
        fusion_begin(rgb, W, H, tc, wc, nexp, lcf, lcf ? map.data() : nullptr, dhs, lap[0].data(), g.data(), lw[1], lh[1]);
    }
    for (int i = 1; i < nlev; ++i) {
        int w = lw[i], h = lh[i];
        if (i == nlev - 1 && frac > 0.0f) {
            std::vector<int16_t> pf(g.size());
            fusion_partial_fuse(g.data(), w, h, nexp, 1.0f - frac, pf.data());
            g.swap(pf);
        }
        float s = 1.0f / (float)std::max(w, h);
        int lcf = inr(s, thr[0], thr[1]), dhs = inr(s, thr[2], thr[3]);
        if (lcf) lcf_map_resize(lcf_src, Ws, Hs, w, h, map);
        lw[i + 1] = (w + 1) / 2; lh[i + 1] = (h + 1) / 2;
        lap[i].resize((size_t)w * h);
        std::vector<int16_t> gn((size_t)nch * lw[i + 1] * lh[i + 1]);
        fusion_continue(g.data(), w, h, nexp, lcf, lcf ? map.data() : nullptr, dhs, lap[i].data(), gn.data(), lw[i + 1], lh[i + 1]);
        g.swap(gn);
    }
    std::vector<int16_t> coarse((size_t)lw[nlev] * lh[nlev]);
    fusion_fuse(g.data(), lw[nlev], lh[nlev], nexp, coarse.data());
    for (int i = nlev - 1; i >= 1; --i) {
        std::vector<int16_t> c2((size_t)lw[i] * lh[i]);
        fusion_collapse(coarse.data(), lw[i + 1], lh[i + 1], lap[i].data(), lw[i], lh[i], c2.data());
        coarse.swap(c2);
    }
    fusion_end(rgb, W, H, coarse.data(), lw[1], lh[1], lap[0].data(), g2l, out);
}

}  // namespace f71lf
