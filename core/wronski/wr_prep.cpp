// Port of the Python preparation steps of Downloads/wronskietal -- see wr_prep.h.
#include "wr_prep.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>

#include "wr_align_shared.h"
#include "wr_pipeline.h"   // cfa_flips

namespace wr {

namespace {

// numpy interp for the SNR knots (left / right clamped)
double interp(double x, const std::vector<std::pair<double, double>>& k) {
    if (x <= k.front().first) return k.front().second;
    if (x >= k.back().first) return k.back().second;
    for (size_t i = 1; i < k.size(); ++i)
        if (x <= k[i].first) {
            const double t = (x - k[i - 1].first) / (k[i].first - k[i - 1].first);
            return k[i - 1].second + t * (k[i].second - k[i - 1].second);
        }
    return k.back().second;
}

}  // namespace

static Plane decimate(const Plane& im, bool clip) {
    const int gw = im.w / 2, gh = im.h / 2;
    Plane g(gw, gh);
    parallel_for(gh, [&](int y) {
        for (int x = 0; x < gw; ++x)
            g.at(x, y) = wr_quad(im.at(2 * x, 2 * y), im.at(2 * x + 1, 2 * y), im.at(2 * x, 2 * y + 1),
                                 im.at(2 * x + 1, 2 * y + 1));
    });
    Plane v(gw, gh);  // axis 0 (rows) first
    parallel_for(gh, [&](int y) {
        const int ym = std::max(y - 1, 0), yp = std::min(y + 1, gh - 1);
        for (int x = 0; x < gw; ++x) v.at(x, y) = wr_conv121(g.at(x, ym), g.at(x, y), g.at(x, yp));
    });
    parallel_for(gh, [&](int y) {
        for (int x = 0; x < gw; ++x) {
            const int xm = std::max(x - 1, 0), xp = std::min(x + 1, gw - 1);
            const float r = wr_conv121(v.at(xm, y), v.at(x, y), v.at(xp, y));
            g.at(x, y) = clip ? wr_clip01(r) : r;
        }
    });
    return g;
}

Plane decimate_2x2(const Plane& im) { return decimate(im, false); }

Plane grey_decimating(const Plane& im) { return decimate(im, true); }

namespace {

// numpy float32 sum of n contiguous values (pairwise_sum: n < 8 serial from 0, n == 8 four-level tree).
inline float np_sum_row(const float* a, int n) {
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
    if (n < 8) {
        float r = 0.f;
        for (int i = 0; i < n; ++i) r += a[i];
        return r;
    }
    // n == 8 (the only other tile width used here)
    return ((a[0] + a[1]) + (a[2] + a[3])) + ((a[4] + a[5]) + (a[6] + a[7]));
}

// unblocker._tile_stats: tiles.mean(axis=(1, 3)), tiles.std(axis=(1, 3)) of the T x T tiles of the
// top-left rows*T x cols*T crop, float32. numpy reduces each tile as the sum over its rows (in order)
// of the pairwise sum of the row; std = sqrt(sum((x - mean)^2) / n) in the same order (population std).
// (Verified bit-exact against numpy 2.4 on random data.)
void tile_stats(const Plane& img, int T, int rows, int cols, Plane* mean, Plane& stdv) {
    if (mean) *mean = Plane(cols, rows);
    stdv = Plane(cols, rows);
    const float n = (float)(T * T);
    parallel_for(rows, [&](int r) {
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
        float sq[8];
        for (int c = 0; c < cols; ++c) {
            float s = 0.f;
            for (int i = 0; i < T; ++i) s = s + np_sum_row(&img.d[(size_t)(r * T + i) * img.w + (size_t)c * T], T);
            const float m = s / n;
            float q = 0.f;
            for (int i = 0; i < T; ++i) {
                const float* row = &img.d[(size_t)(r * T + i) * img.w + (size_t)c * T];
                for (int k = 0; k < T; ++k) {
                    const float x = row[k] - m;
                    sq[k] = x * x;
                }
                q = q + np_sum_row(sq, T);
            }
            if (mean) mean->at(c, r) = m;
            stdv.at(c, r) = std::sqrt(q / n);
        }
    });
}

}  // namespace

UnblockerGrid compute_unblocker(const Plane& ref, bool enabled, const double alpha[4], const double beta[4],
                                float t, float s, float fallback_value) {
    const int TS = 8;
    const int W = ref.w, H = ref.h;
    const int rows = H / TS, cols = W / TS;
    UnblockerGrid g;
    if (!enabled || rows == 0 || cols == 0) {
        g.score = Plane(std::max(1, cols), std::max(1, rows), 0.f);
    } else {
        // RGGB stack as upstream builds it: (ref[::2, ::2], ref[::2, 1::2], ref[1::2, ::2], ref[1::2, ::2])
        const int w2 = W / 2, h2 = H / 2;
        auto G1 = [&](int i, int j) { return ref.at(2 * j + 1, 2 * i); };   // ref[::2, 1::2][i, j]
        auto G2 = [&](int i, int j) { return ref.at(2 * j, 2 * i + 1); };   // ref[1::2, ::2][i, j]
        Plane green(W, H);
        parallel_for(h2, [&](int i) {
            const int im = std::max(i - 1, 0), ip = std::min(i + 1, h2 - 1);   // np.pad mode "edge"
            for (int j = 0; j < w2; ++j) {
                const int jm = std::max(j - 1, 0), jp = std::min(j + 1, w2 - 1);
                const float g1 = G1(i, j), g2 = G2(i, j);
                // green at red sites: left G1, top G2, G1, G2; at blue sites: G2, G1, right G2, bottom G1
                const float gr = (((G1(i, jm) + G2(im, j)) + g1) + g2) / 4.f;
                const float gb = (((g2 + g1) + G2(i, jp)) + G1(ip, j)) / 4.f;
                green.at(2 * j, 2 * i) = gr;
                green.at(2 * j + 1, 2 * i) = g1;
                green.at(2 * j, 2 * i + 1) = g2;
                green.at(2 * j + 1, 2 * i + 1) = gb;
            }
        });
        Plane hr_mean, hr_std, coarse;
        tile_stats(green, TS, rows, cols, &hr_mean, hr_std);
        {
            Plane lr = decimate_2x2(green);
            green = Plane();
            tile_stats(lr, TS / 2, rows, cols, nullptr, coarse);
        }
        // EXIF plane order R, G1, B, G2; Python floats, applied to the float32 arrays as float32
        const float ga = (float)((alpha[1] + alpha[3]) * 0.5), gbeta = (float)((beta[1] + beta[3]) * 0.5);
        const float fb = fallback_value;
        g.score = Plane(cols, rows, 0.f);
        for (size_t k = 0; k < g.score.d.size(); ++k) {
            float fine;
            {
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
                const float prod = hr_mean.d[k] * ga;
                const float noise_std = std::sqrt(gbeta + prod);
                fine = hr_std.d[k] - noise_std;
                fine = fine < 0.f ? 0.f : fine;   // clip(min=0), NaN kept
            }
            const float co = coarse.d[k];
            float sc;
            if (co != 0.f) {   // NaN counts as texture, like numpy's coarse != 0
                const float ratio = fine / co;
                sc = fb * ratio;
                sc = sc / s;
                sc = sc - t;
                sc = sc < 0.f ? 0.f : (sc > 1.f ? 1.f : sc);   // np.clip, NaN kept
            } else {
                sc = fine > 0.f ? fb : 0.f;
            }
            g.score.d[k] = sc;
        }
    }
    // texel centres on 8x8 tiles; edges beyond the cropped tiles clamp (Python floats -> float2)
    g.uv_scale_u = (float)((double)W / (TS * g.score.w));
    g.uv_scale_v = (float)((double)H / (TS * g.score.h));
    return g;
}

UnblockerGrid compute_unblocker_sabre(const Plane& ref, bool enabled, const double alpha[4], const double beta[4],
                                      float scale, float offset) {
    const int W = ref.w, H = ref.h, PW = W / 2, PH = H / 2;
    const int OW = (W + 7) / 8, OH = (H + 7) / 8;
    UnblockerGrid g;
    g.score = Plane(OW, OH, 0.f);
    g.uv_scale_u = (float)((double)W / (8.0 * OW));
    g.uv_scale_v = (float)((double)H / (8.0 * OH));
    if (!enabled || PW == 0 || PH == 0) return g;

    // 12-bit DN mosaic (black 0, white 4095)
    std::vector<int> dn((size_t)W * H);
    parallel_for(H, [&](int y) {
        for (int x = 0; x < W; ++x) {
            const float v = std::nearbyint(ref.at(x, y) * 4095.0f);
            dn[(size_t)y * W + x] = v < 0.f ? 0 : (v > 4095.f ? 4095 : (int)v);
        }
    });
    auto reflect = [](int q, int n) {   // mirror with the edge sample repeated
        while (q < 0 || q >= n) q = q < 0 ? -q - 1 : 2 * n - 1 - q;
        return q;
    };
    auto I = [&](int x, int y) {   // mosaic read, reflection on the quad index (CFA phase kept)
        const int X = 2 * reflect(x >> 1, PW) + (x & 1), Y = 2 * reflect(y >> 1, PH) + (y & 1);
        return dn[(size_t)Y * W + X];
    };
    // RGGB: green where x and y parities differ
    auto dg = [&](int x, int y) {
        if ((x & 1) != (y & 1)) return 16 * I(x, y);
        return 4 * (I(x - 1, y) + I(x + 1, y) + I(x, y - 1) + I(x, y + 1));
    };
    auto avg = [](int a, int b) { return (a + b + 1) >> 1; };

    // planes over the window the tiles -1 .. OW / -1 .. OH need
    const int t0 = -1, tx1 = OW, ty1 = OH;   // tile range, inclusive
    // demosaic_green at raw x in [8 t0 - 2, 8 tx1 + 10)
    const int gx0 = 8 * t0 - 2, gy0 = 8 * t0 - 2, gxn = 8 * (tx1 - t0 + 1) + 12, gyn = 8 * (ty1 - t0 + 1) + 12;
    std::vector<int> G((size_t)gxn * gyn);
    parallel_for(gyn, [&](int j) {
        for (int i = 0; i < gxn; ++i) G[(size_t)j * gxn + i] = dg(gx0 + i, gy0 + j);
    });
    auto Gat = [&](int x, int y) { return G[(size_t)(y - gy0) * gxn + (x - gx0)]; };
    // downsampled (half res) at X in [4 t0 - 1, ...)
    const int dx0 = gx0 / 2, dy0 = gy0 / 2, dxn = gxn / 2, dyn = gyn / 2;
    std::vector<int> D((size_t)dxn * dyn);
    parallel_for(dyn, [&](int j) {
        for (int i = 0; i < dxn; ++i) {
            const int X = dx0 + i, Y = dy0 + j;
            D[(size_t)j * dxn + i] = avg(avg(Gat(2 * X, 2 * Y), Gat(2 * X + 1, 2 * Y)), avg(Gat(2 * X, 2 * Y + 1), Gat(2 * X + 1, 2 * Y + 1)));
        }
    });
    auto Dat = [&](int X, int Y) { return D[(size_t)(Y - dy0) * dxn + (X - dx0)]; };
    // [1,2,1] x [1,2,1] blur (vertical pairs first)
    auto vcol = [&](int X, int Y) { return avg(avg(Dat(X, Y - 1), Dat(X, Y + 1)), Dat(X, Y)); };
    auto blur = [&](int X, int Y) { return avg(avg(vcol(X - 1, Y), vcol(X + 1, Y)), vcol(X, Y)); };

    // noise model in 16x DN: R = 16 * (white - black)
    const float R = 16.0f * 4095.0f;
    const float a_g = ((float)alpha[1] + (float)alpha[3]) * 0.5f, b_g = ((float)beta[1] + (float)beta[3]) * 0.5f;
    const float n_scale = R * a_g, n_offset = R * (R * b_g);

    const int wn = tx1 - t0 + 1, hn = ty1 - t0 + 1;
    std::vector<int> wt((size_t)wn * hn);
    parallel_for(hn, [&](int j) {
        const int ty = t0 + j;
        for (int i = 0; i < wn; ++i) {
            const int tx = t0 + i;
            float sa = 0.f, sa2 = 0.f, sb = 0.f, sb2 = 0.f;
            for (int yy = 0; yy < 8; ++yy)
                for (int xx = 0; xx < 8; ++xx) {
                    const long long v = Gat(8 * tx + xx, 8 * ty + yy);
                    sa += (float)v;
                    sa2 += (float)(v * v);   // exact 64-bit square (GCam 6.1's int32 wrap not reproduced)
                }
            for (int yy = 0; yy < 4; ++yy)
                for (int xx = 0; xx < 4; ++xx) {
                    const long long v = blur(4 * tx + xx, 4 * ty + yy);
                    sb += (float)v;
                    sb2 += (float)(v * v);
                }
            const float ma = sa / 64.0f, ea2 = sa2 / 64.0f, mb = sb / 16.0f, eb2 = sb2 / 16.0f;
            const float var_a = std::fmax(std::fma(-ma, ma, ea2), 0.0f);
            const float var_b = std::fmax(std::fma(-mb, mb, eb2), 0.0f);
            const float n_var = std::fma(n_scale, ma, n_offset);
            const float sd_a = std::sqrt(var_a), sd_n = std::sqrt(n_var), sd_b = std::sqrt(var_b);
            const float excess = std::fmax(sd_a - sd_n, 0.0f);
            int u8;
            if (sd_b != 0.0f) {
                float u = scale * (excess / sd_b - offset);
                u = std::fmin(std::fmax(u, 0.0f), 1.0f) * 255.0f;
                u8 = (int)u;   // truncation
            } else {
                u8 = excess != 0.0f ? (int)(255.0f * scale) : 0;
            }
            wt[(size_t)j * wn + i] = u8;
        }
    });
    auto Wat = [&](int tx, int ty) { return wt[(size_t)(ty - t0) * wn + (tx - t0)]; };
    for (int ty = 0; ty < OH; ++ty)
        for (int tx = 0; tx < OW; ++tx) {
            auto wv = [&](int x) { return avg(avg(Wat(x, ty - 1), Wat(x, ty + 1)), Wat(x, ty)); };
            const int b = avg(avg(wv(tx - 1), wv(tx + 1)), wv(tx));
            g.score.at(tx, ty) = (float)b / 255.0f;
        }
    return g;
}

GcamTileLayout gcam_tile_layout(int gw, int gh, int tile, int stride) {
    // tile counts and centring offsets (GCam 6.3 tile-layout routine; arguments gray w, gray h, tile, stride)
    GcamTileLayout L;
    L.tile = tile;
    L.stride = stride;
    const int lap = stride - tile;
    const int pad = tile - ((lap == 0 || stride < tile) ? 1 : 0);
    int tw = stride != 0 ? (gw + pad + 3) / stride : 0, th = stride != 0 ? (gh + pad + 1) / stride : 0;
    if (tw < 2) tw = 1;
    if (th < 2) th = 1;
    auto half_toward_zero = [](int v) { return (v < 0 ? v + 1 : v) >> 1; };
    auto offsets = [&](int w_tiles, int h_tiles, int& ox, int& oy, int& rx, int& ry) {
        rx = (lap + gw) - w_tiles * stride;   // uncovered remainder (negative: overhang)
        ry = (lap + gh) - h_tiles * stride;
        ox = half_toward_zero(rx);
        oy = half_toward_zero(ry);
    };
    int ox, oy, rx, ry;
    offsets(tw, th, ox, oy, rx, ry);
    // nudge by one quad away from the overhang and round down to multiples of 4 (x) / 2 (y)
    {
        const int nx = (-2 < rx ? 2 : -2) + ox, ny = (-2 < ry ? 1 : -1) + oy;
        L.off_x = (nx < 0 ? nx + 3 : nx) & ~3;
        L.off_y = (ny < 0 ? ny + 1 : ny) & ~1;
    }
    L.tiles_w = tw;
    L.tiles_h = th;
    if (th & 1) {   // MergeRaw: an odd row count gets one more row, offsets recomputed ...
        L.tiles_h = th + 1;
        offsets(tw, L.tiles_h, ox, oy, rx, ry);
        // ... and rounded to multiples of (4, 2) towards the sign
        auto round_to = [](int off, int m) {
            int s = (off < 0 ? -1 : 1) * m;
            if (s < 0) s += 1;
            return ((off + (s >> 1)) / m) * m;
        };
        L.off_x = round_to(ox, 4);
        L.off_y = round_to(oy, 2);
    }
    return L;
}

FlowTex gcam_flow_geometry(const GcamTileLayout& L, int gw, int gh, const int cfa[2][2]) {
    FlowTex t;
    t.mode = 1;
    t.w = L.tiles_w;
    t.h = L.tiles_h;
    t.scale_u = (float)gw / (float)(L.tile + L.stride * (L.tiles_w - 1));
    t.scale_v = (float)gh / (float)(L.tile + L.stride * (L.tiles_h - 1));
    t.offset_u = (float)(-L.off_x) / (float)gw;
    t.offset_v = (float)(-L.off_y) / (float)gh;
    t.guide_w = gw;
    t.guide_h = gh;
    const bool fx = (cfa[0][0] == 2) || (cfa[0][0] == 1 && cfa[0][1] == 0);   // BGGR, GBRG
    const bool fy = (cfa[0][0] == 2) || (cfa[0][0] == 1 && cfa[0][1] == 2);   // BGGR, GRBG
    t.flip_x = fx ? 1 : 0;
    t.flip_y = fy ? 1 : 0;
    t.threshold_grid_w = gw;
    return t;
}

float half_to_float(uint16_t h) {
    const int s = (h >> 15) & 1, e = (h >> 10) & 31, m = h & 1023;
    float v;
    if (e == 0) v = std::ldexp((float)m, -24);
    else if (e == 31) v = m ? NAN : INFINITY;
    else v = std::ldexp((float)(m | 1024), e - 25);
    return s ? -v : v;
}

FlowTex gcam_flow_tex(const std::vector<uint16_t>& halves, const GcamTileLayout& L, int gw, int gh, const int cfa[2][2]) {
    FlowTex t = gcam_flow_geometry(L, gw, gh, cfa);
    t.rgba.resize(halves.size());
    for (size_t i = 0; i < halves.size(); ++i) t.rgba[i] = half_to_float(halves[i]);
    return t;
}

void normalized_to_dn(const Plane& p, const float black[4], float white, std::vector<uint16_t>& dn) {
    dn.resize((size_t)p.w * p.h);
    parallel_for(p.h, [&](int y) {
        for (int x = 0; x < p.w; ++x) {
            const int s = (y & 1) * 2 + (x & 1);
            const double v = std::nearbyint((double)p.at(x, y) * ((double)white - black[s]) + black[s]);
            dn[(size_t)y * p.w + x] = (uint16_t)(v < 0 ? 0 : (v > 65535 ? 65535 : v));
        }
    });
}

void tex_geometry(FlowTex& t, int gw, int gh) {
    const int TS = 16, ST = 8;
    t.h = (gh - TS) / ST + 1;
    t.w = (gw - TS) / ST + 1;
    t.mode = 0;
    t.guide_w = gw;
    t.guide_h = gh;
    t.threshold_grid_w = t.w;
    // create_flow_texture (Python floats = double, passed to the shader as float)
    const double tw_px = (double)ST * t.w, th_px = (double)ST * t.h;
    t.scale_u = (float)(gw / tw_px);
    t.scale_v = (float)(gh / th_px);
    const double edge = 0.5 * (TS - ST);
    t.offset_u = (float)(edge / gw);
    t.offset_v = (float)(edge / gh);
}

FlowTex zero_flow_tex(int gw, int gh) {
    FlowTex t;
    tex_geometry(t, gw, gh);
    t.rgba.assign((size_t)t.w * t.h * 4, 0.f);
    return t;
}

FlowTex prepare_flow(const Flow& f, int gw, int gh) {
    FlowTex t;
    tex_geometry(t, gw, gh);
    if (f.tiles_x() != t.w || f.tiles_y() != t.h) return FlowTex();
    const int W = t.w, H = t.h;
    // flow / [width, height] in float32, scipy median_filter size (3, 3, 1) mode nearest (the exact median
    // of the 9 values), then the hypot of the 3x3 max - min spread of the filtered flow
    Plane mu(W, H), mv(W, H);
    const float fw = (float)gw, fh = (float)gh;
    t.pdx.assign((size_t)W * H, 0.f);
    t.pdy.assign((size_t)W * H, 0.f);
    for (int y = 0; y < H; ++y)
        for (int x = 0; x < W; ++x) {
            mu.at(x, y) = wr_median9(f.dx.d.data(), W, H, x, y, fw);
            mv.at(x, y) = wr_median9(f.dy.d.data(), W, H, x, y, fh);
            t.pdx[(size_t)y * W + x] = wr_median9(f.dx.d.data(), W, H, x, y, 1.0f);
            t.pdy[(size_t)y * W + x] = wr_median9(f.dy.d.data(), W, H, x, y, 1.0f);
        }
    t.rgba.assign((size_t)W * H * 4, 0.f);
    for (int y = 0; y < H; ++y)
        for (int x = 0; x < W; ++x) {
            float* o = &t.rgba[((size_t)y * W + x) * 4];
            o[0] = mu.at(x, y);
            o[1] = mv.at(x, y);
            o[2] = wr_hypot(wr_spread3(mu.d.data(), W, H, x, y), wr_spread3(mv.d.data(), W, H, x, y));
            o[3] = 0.f;
        }
    return t;
}

double estimate_image_snr(const Plane& im, const float al[4], const float be[4]) {
    // r = [::2, ::2] (alpha[0]), g1 = [::2, 1::2] (alpha[1]), g2 = [1::2, ::2] (alpha[3]), b = [1::2, 1::2] (alpha[2])
    const int idx[2][2] = {{0, 1}, {3, 2}};
    double top = 0, bot = 0;
    for (int y = 0; y < im.h; ++y)
        for (int x = 0; x < im.w; ++x) {
            const float v = im.at(x, y);
            if (!(v > 0.f && v < 1.f)) continue;
            const int c = idx[y & 1][x & 1];
            const float var = al[c] * v + be[c];      // float32 in numpy
            top += (double)v * v;
            bot += var;
        }
    return std::sqrt(top / bot);
}

SnrParams resolve_snr(double snr, const std::vector<int>& radii) {
    SnrParams p;
    p.tile_size = snr < 0.5 ? 32 : (snr < 2.7 ? 64 : 16);
    // AlignmentConfig.derive_tile_sizes (Fraction arithmetic; radii + 1 are small integers)
    p.tile_sizes = {p.tile_size};
    double cap = 64;
    for (size_t l = 1; l < radii.size(); ++l) {
        const double t = std::max(8.0, std::min((double)p.tile_sizes.back(), cap));
        p.tile_sizes.push_back((int)t);
        cap /= radii[l] + 1;
    }
    p.sigma_detail = interp(snr, {{8, 0.33}, {16, 0.25}});
    p.k_denoise = interp(snr, {{6, 5.0}, {12, 4.0}, {30, 3.0}});
    p.D_th = interp(snr, {{1, 0.01}, {4, 0.002}, {14, 0.001}, {30, 0.001}});
    p.D_tr = interp(snr, {{1, 0.02}, {3, 0.015}, {12, 0.009}, {30, 0.006}});
    p.k_stretch = interp(snr, {{16, 4.0}});
    p.k_shrink = interp(snr, {{16, 2.2}});
    return p;
}

bool cfa_to_rggb(Plane& img, const int cfa[2][2]) {
    auto is = [&](int a, int b, int c, int d) { return cfa[0][0] == a && cfa[0][1] == b && cfa[1][0] == c && cfa[1][1] == d; };
    const int W = img.w, H = img.h;
    if (is(0, 1, 1, 2)) return true;
    Plane o(W, H);
    if (is(2, 1, 1, 0)) {          // BGGR: flip both axes
        for (int y = 0; y < H; ++y)
            for (int x = 0; x < W; ++x) o.at(x, y) = img.at(W - 1 - x, H - 1 - y);
    } else if (is(1, 0, 2, 1)) {   // GBRG: flip x
        for (int y = 0; y < H; ++y)
            for (int x = 0; x < W; ++x) o.at(x, y) = img.at(W - 1 - x, y);
    } else if (is(1, 2, 0, 1)) {   // GRBG: flip y
        for (int y = 0; y < H; ++y)
            for (int x = 0; x < W; ++x) o.at(x, y) = img.at(x, H - 1 - y);
    } else {
        return false;
    }
    img = std::move(o);
    return true;
}

UnblockerGrid compute_unblocker_gcam63(const Plane& ref_cfa, const int cfa[2][2], const float black[4], float white,
                                       double noise_s, double noise_o, bool enabled, float scale, float offset) {
    const int W = ref_cfa.w, H = ref_cfa.h, QW = W / 2, QH = H / 2, T = 8;   // T in quads (16 raw px)
    const int OW = std::max(1, (QW + T - 1) / T), OH = std::max(1, (QH + T - 1) / T);
    UnblockerGrid g;
    g.score = Plane(OW, OH, 0.f);
    g.uv_scale_u = 1.f;
    g.uv_scale_v = 1.f;
    if (!enabled || QW < 1 || QH < 1) return g;

    // reference back in DN (the loader normalised (raw - black) / (white - black) per site)
    std::vector<int32_t> dn((size_t)W * H);
    for (int y = 0; y < H; ++y)
        for (int x = 0; x < W; ++x) {
            const float b = black[(y & 1) * 2 + (x & 1)];
            const float v = std::nearbyint(ref_cfa.at(x, y) * (white - b) + b);
            dn[(size_t)y * W + x] = (int32_t)std::min(65535.f, std::max(0.f, v));
        }
    const bool green_even = cfa[0][0] == 1;          // GRBG / GBRG: greens at (0,0), (1,1)
    const int g1x = green_even ? 0 : 1, g2x = green_even ? 1 : 0;
    auto mirror = [](int q, int n) {
        const int p = 2 * n;
        q %= p;
        if (q < 0) q += p;
        return q < n ? q : p - 1 - q;
    };
    auto site = [&](int qx, int qy, int sx, int sy) -> int64_t {
        return dn[(size_t)(2 * mirror(qy, QH) + sy) * W + (2 * mirror(qx, QW) + sx)];
    };
    auto halve = [](int64_t a, int64_t b) { return (a + b + 1) >> 1; };
    auto floordiv = [](int64_t n, int64_t d) {
        int64_t q = n / d;
        if ((n % d != 0) && ((n < 0) != (d < 0))) --q;
        return q;
    };
    auto avg_green = [&](int qx, int qy) { return halve(site(qx, qy, g1x, 0), site(qx, qy, g2x, 1)); };

    // blurred average green over quads -T-1 .. (O+1)T: [1 2 1] vertical, then horizontal
    const int bx0 = -T - 1, by0 = -T - 1, BW = (OW + 2) * T + 2, BH = (OH + 2) * T + 2;
    std::vector<int64_t> vblur((size_t)BW * BH);
    for (int j = 0; j < BH; ++j)
        for (int i = 0; i < BW; ++i) {
            const int qx = bx0 + i, qy = by0 + j;
            vblur[(size_t)j * BW + i] = halve(halve(avg_green(qx, qy - 1), avg_green(qx, qy + 1)), avg_green(qx, qy));
        }
    auto vb = [&](int qx, int qy) { return vblur[(size_t)(qy - by0) * BW + (qx - bx0)]; };
    auto blur = [&](int qx, int qy) { return halve(halve(vb(qx - 1, qy), vb(qx + 1, qy)), vb(qx, qy)); };

    const float black_g = black[g1x];                // green site of row 0
    const float range = white - black_g;
    const float nscale = (float)noise_s * range;
    const float noffset = ((float)noise_o * range) * range;
    const int SW = OW + 2, SH = OH + 2;
    std::vector<int64_t> tile_score((size_t)SW * SH);
    const int64_t NA = 2LL * T * T, NB = (int64_t)T * T;
    for (int ty = -1; ty <= OH; ++ty)
        for (int tx = -1; tx <= OW; ++tx) {
            int64_t sa = 0, sa2 = 0, sb = 0, sb2 = 0;
            for (int y = 0; y < T; ++y)
                for (int x = 0; x < T; ++x) {
                    const int qx = tx * T + x, qy = ty * T + y;
                    // the 128 greens of window A are the quad sites (1,0) and (0,1) for every CFA (GCam's choice)
                    const int64_t a = site(qx, qy, 1, 0), b = site(qx, qy, 0, 1), c = blur(qx, qy);
                    sa += a + b;
                    sa2 += a * a + b * b;
                    sb += c;
                    sb2 += c * c;
                }
            const int64_t var_a = floordiv(NA * sa2 - sa * sa + NA * NA / 2, NA * NA);
            const int64_t var_b = floordiv(NB * sb2 - sb * sb + NB * NB / 2, NB * NB);
            const int64_t mean_a = floordiv(sa + NA / 2, NA);
            const float sig = std::max((float)mean_a - black_g, 0.f);
            const float num0 = std::fmaf(std::fmaf(nscale, sig, noffset), -4.f, (float)var_a);
            float u;
            if (var_b == 0) {
                u = num0 > 0.f ? scale : 0.f;
            } else {
                const float num = num0 > 0.f ? num0 : 0.f;
                u = scale * (std::sqrt(num / ((float)var_b * (128.f / 9.f))) - offset);
            }
            u = std::min(1.f, std::max(0.f, u));
            tile_score[(size_t)(ty + 1) * SW + (tx + 1)] = (int64_t)(u * 255.f);
        }
    auto sc = [&](int x, int y) { return tile_score[(size_t)(y + 1) * SW + (x + 1)]; };
    bool fx = false, fy = false;
    cfa_flips(cfa, fx, fy);
    for (int ty = 0; ty < OH; ++ty)
        for (int tx = 0; tx < OW; ++tx) {
            auto vcol = [&](int x) { return halve(halve(sc(x, ty - 1), sc(x, ty + 1)), sc(x, ty)); };
            const int64_t v = halve(halve(vcol(tx - 1), vcol(tx + 1)), vcol(tx));
            // the engine samples in the RGGB-flipped orientation: reverse the grid along each flipped axis
            const int ox = fx ? OW - 1 - tx : tx, oy = fy ? OH - 1 - ty : ty;
            g.score.at(ox, oy) = (float)v / 255.f;
        }
    return g;
}

}  // namespace wr
