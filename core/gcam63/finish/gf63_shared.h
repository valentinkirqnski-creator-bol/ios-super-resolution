// GCam 6.3.017 finishing port: per-pixel kernel bodies, written ONCE for Metal and for the CPU run of the same
// source (gf63_cpu.cpp / msl_shim). Every function computes one output element from explicit buffers, so the GPU
// grid and the CPU loops evaluate the identical expression (bit-identical by construction; see gf63_util.h for the
// floating-point rules). Re-expressed from our reference gcam63_finish_repro/src (stage files named per section);
// windows / sizes are the reference's, materialised level by level.
//
// Parameter structs: 4-byte scalars and arrays of them only (same layout in C++ and MSL); passed at buffer(0).
#pragma once
#include "gf63_util.h"

// ------------------------------------------------------------------------------------------- windows
// An int16 image on [x0, x0 + w) x [y0, y0 + h) (row-major, stride w). clamp != 0: the pipeline input -- reads
// outside are clamped to the edge (x0 = y0 = 0); otherwise the level was materialised on a window large enough.
struct GfWin {
    int x0, y0, w, h, clamp;
};
GF_FN int gf_widx(GfWin wn, int x, int y) {
    int xr = x - wn.x0, yr = y - wn.y0;
    if (wn.clamp) {
        xr = gf_clampi(xr, 0, wn.w - 1);
        yr = gf_clampi(yr, 0, wn.h - 1);
    }
    return yr * wn.w + xr;
}

// ------------------------------------------------------------------------------------------- 1 RgbRawToYuv
// Banded: the crop rows [raw_y0, raw_y0 + raw_rows) of the merged image (interleaved u16 RGB, raw_stride elements
// per row, columns from the crop's x0) sit in a staging buffer.
// Padding (x >= W or y >= H up to PW x PH): GCam's RgbRawToYuv reads the merged BUFFER beyond the crop, clamped to
// the buffer's last column / row (XA, YA = the extent available from the crop origin, capped at PW, PH); with the
// rect-A image alone (XA = W, YA = H) that is the crop's edge repeat. README "Crop".
struct GfYuvP {
    int W, H, PW, PH;            // crop size, padded YUV size (multiple of 128 x 16)
    int XA, YA;                  // source extent from the crop origin: min(PW, buffer w - x0), min(PH, buffer h - y0)
    int y0, rows;                // Y rows of this band
    int raw_y0, raw_rows, raw_stride;
    int sh[3], mt[3], bg[3];     // fixed-point gains (rgb_gain_fixed)
    int k, SW, SH, bi0, brows;   // box downsample (UV): log2 factor, output size, output rows of this band
};
// one pixel of the crop (sx in [0, W), sy in [0, H)) -> Y, U, V
GF_FN void gf_yuv_px(GF_DEV const ushort* raw, GF_THR const GfYuvP& p, int sx, int sy, GF_THR short& Yo,
                     GF_THR short& Uo, GF_THR short& Vo) {
    GF_DEV const ushort* px = raw + (sy - p.raw_y0) * p.raw_stride + sx * 3;
    int v[3];
    for (int c = 0; c < 3; ++c) {
        const uint r = (uint)px[c];
        uint s = r << (uint)p.sh[c];
        if (s > 65535u) s = 65535u;
        uint t = (s * (uint)p.mt[c] + 0x8000u) >> 16;
        if (t > 0x7fffu) t = 0x7fffu;
        const short q = (short)((int)(short)t - (int)(short)p.bg[c]);
        v[c] = gf_clampi((int)q, -2047, 4095);
    }
    const int Y = v[0] * 0xd9b + v[1] * 0x2dc6 + v[2] * 0x49f + 0x400;
    const int U = v[2] * 0x1be7 - v[0] * 0x665 - v[1] * 0x1583 + 0x400;
    const int V = v[0] * 0x275c - v[1] * 0x23c0 - v[2] * 0x39c + 0x400;
    const short y16 = gf_sat16(Y >> 11);
    short u16 = gf_sat16(U >> 11), v16 = gf_sat16(V >> 11);
    if (u16 < -32767) u16 = -32767;
    if (v16 < -32767) v16 = -32767;
    if (!(y16 > 0)) { u16 = 0; v16 = 0; }
    Yo = y16; Uo = u16; Vo = v16;
}
GF_FN short gf_yuv_y_at(GF_DEV const ushort* raw, GF_THR const GfYuvP& p, int x, int r) {
    const int y = p.y0 + r;
    short Y, U, V;
    gf_yuv_px(raw, p, gf_mini(x, p.XA - 1), gf_mini(y, p.YA - 1), Y, U, V);
    return Y;
}
// BoxDownsample of U (ch 1) or V (ch 2) straight from the merged image: the padded YUV repeats the crop's edge, so
// clamping into the padded image and then into the crop equals clamping into the crop.
GF_FN short gf_box_uv_at(GF_DEV const ushort* raw, GF_THR const GfYuvP& p, int j, int i, int ch) {
    const int F = 1 << p.k;
    int s2 = 0;
    for (int cc = 0; cc < F; ++cc) {
        const int sx = gf_clampi(F * j + cc - F / 2, 0, p.W - 1);
        int s = 0;
        for (int r = 0; r < F; ++r) {
            const int sy = gf_clampi(F * i - F / 2 + r, 0, p.H - 1);
            short Y, U, V;
            gf_yuv_px(raw, p, sx, sy, Y, U, V);
            s += ch == 1 ? (int)U : (int)V;
        }
        s2 += (s + F / 2) >> p.k;
    }
    return (short)((s2 + F / 2) >> p.k);
}

// ------------------------------------------------------------------------------------------- 3 BoxDownsample (plane)
struct GfBoxP {
    int W, H, k, OW, OH;
};
GF_FN short gf_box_plane_at(GF_DEV const short* in, GF_THR const GfBoxP& p, int j, int i) {
    const int F = 1 << p.k;
    int s2 = 0;
    for (int cc = 0; cc < F; ++cc) {
        const int sx = gf_clampi(F * j + cc - F / 2, 0, p.W - 1);
        int s = 0;
        for (int r = 0; r < F; ++r) {
            const int sy = gf_clampi(F * i - F / 2 + r, 0, p.H - 1);
            s += (int)in[sy * p.W + sx];
        }
        s2 += (s + F / 2) >> p.k;
    }
    return (short)((s2 + F / 2) >> p.k);
}

// ------------------------------------------------------------------------------------------- 2 / 4 pyramid denoise
// st_denoise.cpp / st_chroma.cpp / gf_grid.h
struct GfBlfP {
    GfWin in;
    int ox0, oy0, ow, oh;
    int radius, blend31, shot_q, read_q;
    uint rev_q;
};
GF_FN ushort gf_lerp_u16(ushort a, ushort b, ushort w) {
    const uint t = (uint)a * (uint)(ushort)(~w) + (uint)b * (uint)w + 0x8000u;
    return (ushort)((t + (t >> 16)) >> 16);
}
GF_FN short gf_blf_at(GF_DEV const short* in, GF_THR const GfBlfP& p, int x, int y) {
    const int N = 2 * p.radius + 1, nmax = N * N, cthr = p.radius + 1;
    const short c = in[gf_widx(p.in, x, y)];
    const int T = gf_sqadd32((gf_maxi((int)c, 0) * p.shot_q) >> 8, p.read_q);
    int sA = 0, sB = 0, nA = 0, nB = 0;
    for (int dy = -p.radius; dy <= p.radius; ++dy)
        for (int dx = -p.radius; dx <= p.radius; ++dx) {
            const short a = in[gf_widx(p.in, x + dx, y + dy)], b = in[gf_widx(p.in, x - dx, y - dy)];
            short s;
            if (p.blend31) {
                const short d = (short)(gf_rhadd(a, b) - a);
                s = (short)(a + (short)(d >> 1));
            } else {
                s = gf_rhadd(a, b);
            }
            const uint dd = (uint)gf_absi((int)c - (int)s);
            const uint d2 = dd * dd;
            if (T >= 0 && d2 <= (uint)T) { sA += s; nA++; }
            if (T >= 0 && (d2 >> 2) <= (uint)T) { sB += s; nB++; }
        }
    const bool useA = nA > cthr;
    const int sum = useA ? sA : sB;
    const int n = gf_mini(useA ? nA : nB, nmax);
    const uint rc = (uint)((65536 + n) / (2 * gf_maxi(n, 1))) & 0xffffu;
    const short res = gf_sat16(gf_mul_rshr15(sum, rc));
    const ushort o = gf_lerp_u16((ushort)((ushort)res ^ 0x8000u), (ushort)((ushort)c ^ 0x8000u), (ushort)p.rev_q);
    return (short)(ushort)(o ^ 0x8000u);
}

struct GfDownP {
    GfWin in;
    int ox0, oy0, ow, oh;
};
// 2x down: rows rhadd(rhadd(r[2y-1], r[2y+1]), r[2y]) then the same over columns
GF_FN short gf_down2_rows(GF_DEV const short* in, GF_THR const GfDownP& p, int x, int y) {
    return gf_rhadd(gf_rhadd(in[gf_widx(p.in, x, 2 * y - 1)], in[gf_widx(p.in, x, 2 * y + 1)]),
                    in[gf_widx(p.in, x, 2 * y)]);
}
GF_FN short gf_down2_at(GF_DEV const short* in, GF_THR const GfDownP& p, int x, int y) {
    return gf_rhadd(gf_rhadd(gf_down2_rows(in, p, 2 * x - 1, y), gf_down2_rows(in, p, 2 * x + 1, y)),
                    gf_down2_rows(in, p, 2 * x, y));
}

struct GfAddUpP {
    GfWin fine, cf, co;
    int ox0, oy0, ow, oh;
};
GF_FN short gf_addup_d(GF_DEV const short* cf, GF_DEV const short* co, GF_THR const GfAddUpP& p, int i, int j) {
    return gf_sqsub16(cf[gf_widx(p.cf, i, j)], co[gf_widx(p.co, i, j)]);
}
GF_FN short gf_addup_at(GF_DEV const short* fine, GF_DEV const short* cf, GF_DEV const short* co,
                        GF_THR const GfAddUpP& p, int x, int y) {
    const int j = y >> 1, i = x >> 1;
    short v;
    if (!(y & 1)) {
        v = (x & 1) ? gf_rhadd(gf_addup_d(cf, co, p, i, j), gf_addup_d(cf, co, p, i + 1, j)) : gf_addup_d(cf, co, p, i, j);
    } else if (!(x & 1)) {
        v = gf_rhadd(gf_addup_d(cf, co, p, i, j), gf_addup_d(cf, co, p, i, j + 1));
    } else {
        v = gf_rhadd(gf_rhadd(gf_addup_d(cf, co, p, i, j), gf_addup_d(cf, co, p, i + 1, j)),
                     gf_rhadd(gf_addup_d(cf, co, p, i, j + 1), gf_addup_d(cf, co, p, i + 1, j + 1)));
    }
    return gf_sqadd16(fine[gf_widx(p.fine, x, y)], v);
}

// chroma joint bilateral (Y guide, U, V share one window)
struct GfCBlfP {
    GfWin in;
    int ox0, oy0, ow, oh;
    int ry, rx, sx, sy, nthr, ncap, shot_q, read_q;
    uint rU, rV;
};
GF_FN void gf_cblf_at(GF_DEV const short* Y, GF_DEV const short* U, GF_DEV const short* V, GF_THR const GfCBlfP& p,
                      int x, int y, GF_THR short& ou, GF_THR short& ov) {
    const uint CL = 0x93cdu;
    const int ci = gf_widx(p.in, x, y);
    const short cy = Y[ci], cu = U[ci], cv = V[ci];
    const int T = gf_sqadd32((gf_maxi((int)cy, 0) * p.shot_q) >> 8, p.read_q);
    int sAu = 0, sAv = 0, sBu = 0, sBv = 0, nA = 0, nB = 0;
    for (int j = -p.ry; j <= p.ry; ++j)
        for (int i = -p.rx; i <= p.rx; ++i) {
            const int si = gf_widx(p.in, x + p.sx * i, y + p.sy * j);
            const short su = U[si], sv = V[si], syy = Y[si];
            const uint du = (uint)gf_absi((int)cu - (int)su), dv = (uint)gf_absi((int)cv - (int)sv);
            const uint dyy = (uint)gf_absi((int)cy - (int)syy);
            uint a = (du * p.rU) >> 8;
            a = a > 65535u ? 65535u : a;
            a = a > CL ? CL : a;
            uint b = (dv * p.rV) >> 8;
            b = b > 65535u ? 65535u : b;
            b = b > CL ? CL : b;
            const uint c = dyy > CL ? CL : dyy;
            const uint dist = a * a + b * b + c * c;
            if (T >= 0 && dist <= (uint)T) { sAu += su; sAv += sv; nA++; }
            if (T >= 0 && (dist >> 2) <= (uint)T) { sBu += su; sBv += sv; nB++; }
        }
    const bool useA = nA > p.nthr;
    const int n = gf_mini(useA ? nA : nB, p.ncap);
    const uint rc = (uint)((65536 + n) / (2 * gf_maxi(n, 1))) & 0xffffu;
    ou = gf_sat16(gf_mul_rshr15(useA ? sAu : sBu, rc));
    ov = gf_sat16(gf_mul_rshr15(useA ? sAv : sBv, rc));
}

// ------------------------------------------------------------------------------------------- 5 + 6 colour (fused)
// ApplyColorMatrix (YUV -> RGB) then ApplyGainMapAndCcm, both per pixel. gx: gain map upsampled along x
// ([c][gy][x], CPU), per row: gain-map rows a, b and weights w0, fr (CPU).
struct GfCmGmP {
    int W, H, gh;
    float m1[9];
    int lo1[3], hi1[3];
    float m2[9];                 // ccm * precision gain
    float white, wp;             // white, white * precision gain
};
GF_FN void gf_cmgm_at(GF_DEV const short* yuv, GF_DEV const float* gx, GF_DEV const int* rab,
                      GF_DEV const float* rwf, GF_THR const GfCmGmP& p, int x, int y, GF_THR short* o) {
    const int n = p.W * p.H, i = y * p.W + x;
    const float a = (float)yuv[i], b = (float)yuv[n + i], c2 = (float)yuv[2 * n + i];
    int rgb[3];
    for (int c = 0; c < 3; ++c) {
        float acc = p.m1[3 + c] * b;
        acc = gf_fma(p.m1[c], a, acc);
        acc = gf_fma(p.m1[6 + c], c2, acc);
        float r = gf_rint(acc);
        r = gf_fmax_a(gf_fmin_a(r, 32767.0f), -32768.0f);
        int v = gf_fcvtzs(r);
        v = gf_mini(v, p.hi1[c]);
        v = gf_maxi(v, p.lo1[c]);
        rgb[c] = (int)(short)v;
    }
    const int ra = rab[2 * y], rb = rab[2 * y + 1];
    const float w0 = rwf[2 * y], fr = rwf[2 * y + 1];
    float v[3];
    for (int c = 0; c < 3; ++c) {
        const float ga = gx[(c * p.gh + ra) * p.W + x], gb = gx[(c * p.gh + rb) * p.W + x];
        const float fgb = fr * gb;
        const float g = gf_fma(ga, w0, fgb);
        const float gi = g * (float)rgb[c];
        v[c] = gf_fmin_a(gi, p.white);
    }
    for (int c = 0; c < 3; ++c) {
        const float t1 = p.m2[3 + c] * v[1];
        const float t2 = gf_fma(p.m2[c], v[0], t1);
        const float acc = gf_fma(p.m2[6 + c], v[2], t2);
        const float r = gf_fmax_a(gf_fmin_a(acc, p.wp), 0.0f);
        o[c] = (short)(ushort)((uint)gf_fcvtzs(gf_rint(r)) & 0xffffu);
    }
}

// ------------------------------------------------------------------------------------------- 8 exposure fusion
// st_fusion.cpp
struct GfFusP {
    int W, H, GW, GH, nexp, nch;
    int lcf_on, dhs_on, Ws, Hs;
    uint q;                      // partial fuse weight
};
GF_FN int gf_fus_key(int r, int g, int b) {
    const int mn = gf_mini(gf_mini(r, g), b), mx = gf_maxi(gf_maxi(r, g), b);
    return (int)(ushort)((mn + 3 * mx + 2) >> 2);
}
// level 0 channels [e_0..e_{n-1}, w_0..w_{n-2}] of one pixel
GF_FN short gf_fus_g0_at(GF_DEV const short* rgb, GF_DEV const short* tc, GF_DEV const short* wc,
                         GF_THR const GfFusP& p, int x, int y, int ch) {
    const int n = p.W * p.H, i = y * p.W + x;
    const int L = gf_mini(gf_fus_key(rgb[i], rgb[n + i], rgb[2 * n + i]), 4095);
    return ch < p.nexp ? tc[ch * 4096 + L] : wc[(ch - p.nexp) * 4096 + L];
}
GF_CST int GF_K44[16] = {2, 4, 4, 2, 4, 6, 6, 4, 4, 6, 6, 4, 2, 4, 4, 2};
GF_FN short gf_pyr_down_at(GF_DEV const short* in, int W, int H, int i, int j) {
    int s = 0;
    for (int dy = 0; dy < 4; ++dy) {
        const int y = gf_clampi(2 * j - 1 + dy, 0, H - 1);
        for (int dx = 0; dx < 4; ++dx) {
            const int x = gf_clampi(2 * i - 1 + dx, 0, W - 1);
            s += GF_K44[dy * 4 + dx] * (int)in[y * W + x];
        }
    }
    return (short)((s + 32) >> 6);
}
GF_FN int gf_pyr_up_at(GF_DEV const short* g, int GW, int GH, int x, int y) {
    int j = y >> 1, i = x >> 1;
    int jn = (y & 1) ? j + 1 : j - 1, in_ = (x & 1) ? i + 1 : i - 1;
    j = gf_clampi(j, 0, GH - 1); jn = gf_clampi(jn, 0, GH - 1);
    i = gf_clampi(i, 0, GW - 1); in_ = gf_clampi(in_, 0, GW - 1);
    const int a = g[j * GW + i], b = g[j * GW + in_], c = g[jn * GW + i], d = g[jn * GW + in_];
    return (9 * a + 3 * b + 3 * c + d + 8) >> 4;
}
GF_FN short gf_fuse_post(short f, int lcf_on, int m, int dhs_on) {
    short fp = f;
    if (lcf_on) {
        const int F = (256 - m) * 246 + m * 307;
        const int G = (F + 8) >> 4;
        int a = gf_absi((int)f);
        if (a > 65535) a = 65535;
        a = gf_mini(a, 290);
        a = gf_maxi(a, 16);
        int t;
        if (a < 32) t = (int)(short)((a << 4) - 256);
        else if (a < 160) t = 256;
        else t = (int)((uint)(146324 - 504 * a) >> 8);
        const int factor = (int)((short)(256 - t)) * 16 + (int)((uint)(128 + G * t) >> 8);
        const short fac16 = (short)factor;
        fp = (short)((2048 + (int)f * (int)fac16) >> 12);
    }
    if (dhs_on) {
        const uint b = (uint)(ushort)gf_absi((int)fp);
        uint bb;
        if (b < 400u) bb = b;
        else if (b < 550u) bb = (60203u + 106u * b) >> 8;
        else bb = (128u + 215u * b) >> 8;
        const int sgn = fp < 0 ? -1 : 1;
        fp = (short)((int)(short)bb * sgn);
    }
    return fp;
}
// Laplacian level + fused detail of one pixel (Begin / Continue)
GF_FN short gf_fus_lap_at(GF_DEV const short* g, GF_DEV const short* g1, GF_DEV const uchar* lcf,
                          GF_THR const GfFusP& p, int x, int y) {
    const int n = p.W * p.H, gn = p.GW * p.GH, i = y * p.W + x;
    int s = 0, wsum = 0;
    for (int k = 0; k < p.nexp; ++k) {
        int w;
        if (k + 1 < p.nexp) { w = g[(p.nexp + k) * n + i]; wsum += w; }
        else w = (int)(short)(4096 - wsum);
        const short l = (short)((int)g[k * n + i] - gf_pyr_up_at(g1 + k * gn, p.GW, p.GH, x, y));
        s += w * (int)l;
    }
    const short f = (short)((s + 2048) >> 12);
    int m = 255;
    if (p.lcf_on) {   // nearest resize of the local-contrast map to this level
        int sy = (p.H / 2 + y * p.Hs) / p.H, sx = (p.W / 2 + x * p.Ws) / p.W;
        sy = gf_clampi(sy, 0, p.Hs - 1);
        sx = gf_clampi(sx, 0, p.Ws - 1);
        m = lcf[sy * p.Ws + sx];
    }
    return gf_fuse_post(f, p.lcf_on, m, p.dhs_on);
}
GF_FN short gf_fused_at(GF_DEV const short* g, int n, int i, int nexp) {
    int s = 0;
    uint wsum = 0;
    for (int k = 0; k < nexp; ++k) {
        int w;
        if (k + 1 < nexp) { w = g[(nexp + k) * n + i]; wsum = (wsum + (uint)(ushort)w) & 0xffffu; }
        else w = (int)(short)(4096 - (int)wsum);
        s += w * (int)g[k * n + i];
    }
    return (short)(ushort)(((uint)(s + 0x800) >> 12) & 0xffffu);
}
GF_FN short gf_fus_pfuse_at(GF_DEV const short* g, GF_THR const GfFusP& p, int x, int y, int ch) {
    const int n = p.W * p.H, i = y * p.W + x;
    const ushort e = (ushort)g[ch * n + i];
    if (ch >= p.nexp) return (short)e;
    const uint f = (uint)(ushort)gf_fused_at(g, n, i, p.nexp) ^ 0x8000u;
    const uint qi = p.q ^ 0xffffu;
    uint t = ((uint)e ^ 0x8000u) * qi + f * p.q + 0x8000u;
    t = (t + (t >> 16)) >> 16;
    return (short)(ushort)((t ^ 0x8000u) & 0xffffu);
}
GF_FN short gf_fus_collapse_at(GF_DEV const short* coarse, GF_DEV const short* l, GF_THR const GfFusP& p, int x, int y) {
    return (short)((int)l[y * p.W + x] + gf_pyr_up_at(coarse, p.GW, p.GH, x, y));
}
GF_FN void gf_fus_end_at(GF_DEV const short* rgb, GF_DEV const short* coarse, GF_DEV const short* l0,
                         GF_DEV const ushort* ext, GF_THR const GfFusP& p, int x, int y, GF_THR short* o) {
    const int n = p.W * p.H, i = y * p.W + x;
    const short T = (short)((int)l0[i] + gf_pyr_up_at(coarse, p.GW, p.GH, x, y));
    const int t = gf_clampi((int)T, 0, 4500);
    int lin = (int)(short)ext[t];
    const int r = rgb[i], g = rgb[n + i], b = rgb[2 * n + i];
    int key = gf_fus_key(r, g, b);
    if (key < 1) key = 1;
    const int hk = key >> 1, den = key;
    if (lin < key) lin = key;
    for (int c = 0; c < 3; ++c) {
        const int in_c = rgb[c * n + i];
        const int num = in_c * (int)(short)lin + hk;
        int q = num / den;
        const int rem = num - q * den;
        q += rem >> 31;
        q = gf_mini(q, 4095);
        q = gf_maxi(q, 0);
        q = gf_maxi(q, in_c);
        o[c] = (short)q;
    }
}

// ------------------------------------------------------------------------------------------- 9 - 11 (fused)
// Dehaze apply (gain table from the CPU histogram pass), global curve, 3D LUT, ApplyColorMatrix (RGB -> YUV)
struct GfPostP {
    int W, H, dehaze_on, gcurve_n;
    float m[9];
    int lo[3], hi[3];
};
GF_FN short gf_lerp8(short a, short b, int f) {
    const short d = (short)(b - a);
    return (short)(a + (short)(((int)d * f + 128) >> 8));
}
GF_FN short gf_lut3d_c(GF_DEV const short* lut, GF_THR const int* idx, GF_THR const int* nx, GF_THR const int* fr, int c) {
    // interpolate along R (dim 0) for the 4 (G, B) corners, then bilinear along G, B (st_lut3d.cpp)
    short cr[4];
    for (int b1 = 0; b1 < 2; ++b1)
        for (int b2 = 0; b2 < 2; ++b2) {
            const int i1 = b1 ? nx[1] : idx[1], i2 = b2 ? nx[2] : idx[2];
            const short va = lut[((c * 17 + i2) * 17 + i1) * 17 + idx[0]];
            const short vb = lut[((c * 17 + i2) * 17 + i1) * 17 + nx[0]];
            cr[b1 * 2 + b2] = gf_lerp8(va, vb, fr[0]);
        }
    const short v4 = cr[0], v5 = cr[2], v6 = cr[1], v7 = cr[3];
    const short d1 = (short)(((int)(short)(v5 - v4) * fr[1] + 128) >> 8);
    const short d2 = (short)(((int)(short)(v7 - v6) * fr[1] + 128) >> 8);
    const short e = (short)(v6 - v4 - d1 + d2);
    return (short)(v4 + d1 + (short)(((int)e * fr[2] + 128) >> 8));
}
GF_FN void gf_post_at(GF_DEV const short* tm, GF_DEV const float* gain, GF_DEV const ushort* gcurve,
                      GF_DEV const short* lut, GF_THR const GfPostP& p, int x, int y, GF_THR short* o) {
    const int n = p.W * p.H, i = y * p.W + x;
    int v[3] = {tm[i], tm[n + i], tm[2 * n + i]};
    if (p.dehaze_on) {
        const int s3 = v[0] + v[1] + v[2] + 1;
        const int idx = gf_clampi(s3 / 3, 0, 4095);
        const float g = gain[idx];
        for (int c = 0; c < 3; ++c) {
            const float fv = g * (float)v[c];
            v[c] = (int)(short)(int)GF_ROUND_AWAY(fv);   // lroundf, then the int16 store
        }
    }
    for (int c = 0; c < 3; ++c) {   // global curve: lut[(uint16)v] with the index clamped to the table
        const short sv = (short)v[c];
        v[c] = sv < 0 ? (int)(short)gcurve[0] : (int)(short)gcurve[gf_mini((int)sv, p.gcurve_n - 1)];
    }
    int idx[3], nx[3], fr[3];
    for (int d = 0; d < 3; ++d) {
        const int vv = v[d];
        const int ii = gf_clampi(vv >> 8, 0, 16);
        idx[d] = ii;
        nx[d] = gf_mini(ii + 1, 16);
        fr[d] = vv & 0xff;
    }
    float l[3];
    for (int c = 0; c < 3; ++c) l[c] = (float)gf_lut3d_c(lut, idx, nx, fr, c);
    for (int c = 0; c < 3; ++c) {
        float acc = p.m[3 + c] * l[1];
        acc = gf_fma(p.m[c], l[0], acc);
        acc = gf_fma(p.m[6 + c], l[2], acc);
        float r = gf_rint(acc);
        r = gf_fmax_a(gf_fmin_a(r, 32767.0f), -32768.0f);
        int q = gf_fcvtzs(r);
        q = gf_mini(q, p.hi[c]);
        q = gf_maxi(q, p.lo[c]);
        o[c] = (short)q;
    }
}

// ------------------------------------------------------------------------------------------- 12 GuidedUpsample
// st_guided.cpp (factor 4). Luma: two local regressions on the low-res sqrt guide (planes b_lo, b_hi, a_lo, a_hi,
// min, max per low pixel; variant 1 = full 128-row tiles, 0 = generic / last partial tile), upsampled x4 and
// blended at full res, then a-trous sharpening; chroma: half-res joint bilateral.
struct GfGuP {
    int w, h, GW, GH, OW, OH;    // low-res, guide (padded), output
    int LX0, LY0, LW;            // low-res plane window: columns [LX0, LX0 + LW)
    int prow0, prows, var;       // plane rows stored [prow0, prow0 + prows), variant
    int fast_x0, fast_x1;
    int FW, y0, rows;            // band: L0 width (OW + 14), output rows [y0, y0 + rows)
    int HW, HH;                  // half-res chroma
    float K[9];
    float crange;
    int scX[12], scS[9], scI[9]; // sharpen curves: knots X[3][4], slopes [3][3], intercepts [3][3]
};
GF_FN short gf_gu_q(int v) {   // sqrt-domain guide value of an int16 sample
    const float f = (float)v;
    const float s = gf_sqrt(gf_fmax_a(f, 0.0f));
    const float t = s * 128.0f;
    return gf_sat16(gf_fcvtzs(t));
}
GF_FN short gf_gu_gfull(GF_DEV const short* guide, GF_THR const GfGuP& p, int y, int x) {
    y = gf_clampi(y, 0, p.GH - 1);
    x = gf_clampi(x, 0, p.GW - 1);
    return gf_gu_q(guide[y * p.GW + x]);
}
GF_FN short gf_gu_glow(GF_DEV const short* dsg, GF_THR const GfGuP& p, int y, int x) {
    y = gf_clampi(y, 0, p.h - 1);
    x = gf_clampi(x, 0, p.w - 1);
    return gf_gu_q(dsg[y * p.w + x]);
}
GF_FN short gf_gu_low(GF_DEV const short* dsy, GF_THR const GfGuP& p, int c, int y, int x) {
    y = gf_clampi(y, 0, p.h - 1);
    x = gf_clampi(x, 0, p.w - 1);
    return dsy[(c * p.h + y) * p.w + x];
}
// the 6 low-res planes of low pixel (lx, ly) for p.var; out[0..5] = b_lo, b_hi, a_lo, a_hi, min, max
GF_FN void gf_gu_lowreg_at(GF_DEV const short* dsg, GF_DEV const short* dsy, GF_THR const GfGuP& p, int lx, int ly,
                           GF_THR float* out) {
    int mn = 32767, mx = -32768;
    for (int dy = -2; dy <= 2; dy++)
        for (int dx = -2; dx <= 2; dx++) {
            const int v = gf_gu_glow(dsg, p, ly + dy, lx + dx);
            mn = gf_mini(mn, v);
            mx = gf_maxi(mx, v);
        }
    const float fmn = (float)mn + -0.1f, fmx = (float)mx + 0.1f;
    const float r = gf_recip_nr(fmx - fmn);
    int g[9], yv[9];
    for (int k = 0; k < 9; k++) {
        const int dy = k / 3 - 1, dx = k % 3 - 1;
        g[k] = gf_gu_glow(dsg, p, ly + dy, lx + dx);
        yv[k] = gf_gu_low(dsy, p, 0, ly + dy, lx + dx);
    }
    const bool fastv = p.var == 1 && lx >= p.fast_x0 && lx < p.fast_x1;
    for (int m = 0; m < 2; m++) {
        float wt[9], gf[9], gg[9], yf[9], gy[9];
        for (int k = 0; k < 9; k++) {
            const float dg = fmx - (float)g[k];
            const float t = r * dg;
            wt[k] = m == 0 ? p.K[k] * t : gf_fma(-t, p.K[k], p.K[k]);
            gf[k] = (float)g[k];
            gg[k] = (float)(g[k] * g[k]);
            yf[k] = (float)yv[k];
            gy[k] = (float)(g[k] * yv[k]);
        }
        float Sw, S1, S2, Sy, Sgy;
        if (!fastv) {   // generic loop
            Sw = wt[1] + wt[2];
            Sw = Sw + wt[3]; Sw = Sw + wt[4]; Sw = Sw + wt[5];
            Sw = wt[0] + Sw;
            Sw = Sw + wt[6]; Sw = Sw + wt[7]; Sw = Sw + wt[8];
            Sw = Sw + 1e-4f;
            S1 = wt[1] * gf[1];
            S1 = gf_fma(wt[0], gf[0], S1);
            for (int k = 2; k <= 5; k++) S1 = gf_fma(wt[k], gf[k], S1);
            for (int k = 6; k <= 8; k++) { const float pr = wt[k] * gf[k]; S1 = S1 + pr; }
            S2 = wt[1] * gg[1];
            S2 = gf_fma(wt[0], gg[0], S2);
            for (int k = 2; k <= 8; k++) S2 = gf_fma(wt[k], gg[k], S2);
            S2 = S2 + 1e-8f;
            Sy = 0.0f; Sgy = 0.0f;
            for (int k = 0; k < 9; k++) {
                Sy = gf_fma(wt[k], yf[k], Sy);
                Sgy = gf_fma(wt[k], gy[k], Sgy);
            }
        } else {       // vectorised interior loop of full tiles: neighbour order 1, 0, 2..8, all fused
            Sw = wt[1] + wt[2];
            for (int k = 3; k < 9; k++) Sw = Sw + wt[k];
            const float sw2 = Sw + 1e-4f;
            Sw = wt[0] + sw2;
            S1 = wt[1] * gf[1]; S2 = wt[1] * gg[1]; Sy = wt[1] * yf[1]; Sgy = wt[1] * gy[1];
            S1 = gf_fma(wt[0], gf[0], S1); S2 = gf_fma(wt[0], gg[0], S2);
            Sy = gf_fma(wt[0], yf[0], Sy); Sgy = gf_fma(wt[0], gy[0], Sgy);
            for (int k = 2; k <= 8; k++) {
                S1 = gf_fma(wt[k], gf[k], S1); S2 = gf_fma(wt[k], gg[k], S2);
                Sy = gf_fma(wt[k], yf[k], Sy); Sgy = gf_fma(wt[k], gy[k], Sgy);
            }
            S2 = S2 + 1e-8f;
        }
        const float s2sy = S2 * Sy, swsg2 = Sw * S2, swsgy = Sw * Sgy;
        const float nb = gf_fma(-S1, Sgy, s2sy);
        const float det = gf_fma(-S1, S1, swsg2);
        const float na = gf_fma(-S1, Sy, swsgy);
        out[m] = gf_div(nb, det);       // b
        out[2 + m] = gf_div(na, det);   // a
    }
    out[4] = fmn;
    out[5] = fmx;
}
// x4 bilinear of plane pl at low row jrow, full-res column x
GF_FN float gf_gu_ux(GF_DEV const float* P, GF_THR const GfGuP& p, int pl, int jrow, int x) {
    const int jx = gf_fdiv(x, 4);
    const float f = (float)(x - 4 * jx) * 0.25f, gw = 1.0f - f;
    GF_DEV const float* row = P + (pl * p.prows + (jrow - p.prow0)) * p.LW;
    const float fb = f * row[jx + 1 - p.LX0];
    return gf_fma(gw, row[jx - p.LX0], fb);
}
// 12-bit luma L0 at full-res (x, y) from the regression planes
GF_FN short gf_gu_l0_at(GF_DEV const short* guide, GF_DEV const float* P, GF_THR const GfGuP& p, int x, int y) {
    const int j = gf_fdiv(y, 4), ph = y - 4 * j;
    const float e = (float)ph * 0.25f, el = 1.0f - e;
    float v[6];
    for (int pl = 0; pl < 6; pl++) {
        const float u0 = gf_gu_ux(P, p, pl, j, x), u1 = gf_gu_ux(P, p, pl, j + 1, x);
        const float eu1 = e * u1;
        v[pl] = gf_fma(el, u0, eu1);
    }
    const float G = (float)gf_gu_gfull(guide, p, y, x);
    const float Y0 = gf_fma(v[2], G, v[0]);
    const float Y1 = gf_fma(v[3], G, v[1]);
    const float d = v[5] - v[4], xn = G - v[4];
    const float r0e = gf_frecpe(d);
    const float st = gf_frecps(r0e, d) * xn;
    float t = r0e * st;
    t = gf_fmax_a(gf_fmin_a(t, 1.0f), 0.0f);
    const float Yv = gf_fma(t, Y1, gf_fma(-t, Y0, Y0));
    const short Y16 = gf_f2s16(gf_rint(Yv));
    return (short)((gf_mini((int)Y16, 32763) + 4) >> 3);
}
// a-trous blur step s: vertical rh(rh(p, p+2s), p+s) then the same horizontally; in (iw x ih) -> (iw-2s x ih-2s)
struct GfBlurP {
    int iw, ih, s;
};
GF_FN short gf_gu_blur_at(GF_DEV const short* in, int iw, int s, int x, int y) {
    short v[3];
    for (int k = 0; k < 3; k++) {
        const int xx = x + (k == 0 ? 0 : (k == 1 ? 2 * s : s));
        const short a = in[y * iw + xx], b = in[(y + 2 * s) * iw + xx], c = in[(y + s) * iw + xx];
        v[k] = gf_rhadd(gf_rhadd(a, b), c);
    }
    return gf_rhadd(gf_rhadd(v[0], v[1]), v[2]);
}
GF_FN short gf_gu_curve(GF_THR const GfGuP& p, int c, short d) {
    const short a = (short)(d < 0 ? -(int)d : (int)d);
    const int s = a < p.scX[c * 4 + 1] ? 0 : (a < p.scX[c * 4 + 2] ? 1 : 2);
    const int v = (p.scS[c * 3 + s] * (int)a) >> 8;
    short vv = gf_sat16(v);
    vv = (short)(vv + p.scI[c * 3 + s]);
    return (short)(d < 0 ? -(int)vv : (int)vv);
}
GF_FN int gf_rh32(int a, int b) { return (int)(((uint)(a + b) << 15) + 0x8000u) >> 16; }
GF_FN int gf_gu_up2(GF_DEV const short* Pl, int HW, int y, int x) {
    const int r0 = y >> 1, r1 = (y + 1) >> 1, c0 = x >> 1, c1 = (x + 1) >> 1;
    const int a = Pl[r0 * HW + c0], b = Pl[r0 * HW + c1], c = Pl[r1 * HW + c0], d = Pl[r1 * HW + c1];
    return gf_rh32(gf_rh32(a, c), gf_rh32(b, d));
}
GF_FN uchar gf_gu_ch(int v, int dt) {
    const int hs = v >> 16;
    uint h = hs >= 0xfff ? 0xfffu : ((uint)v >> 16);
    if (h & 0x8000u) h = 0u;
    const uint o = ((h + (uint)dt) >> 4) & 0xfffu;
    return (uchar)(o > 255u ? 255u : o);
}
// final RGB of output pixel (x, y): sharpened 12-bit luma from the band's L0 / L1 / L2 (L3 computed here),
// 2x chroma upsample, YUV -> RGB, dither
GF_FN void gf_gu_out_at(GF_DEV const short* L0, GF_DEV const short* L1, GF_DEV const short* L2,
                        GF_DEV const short* CU, GF_DEV const short* CV, GF_DEV const uchar* dith,
                        GF_THR const GfGuP& p, int x, int yy, GF_THR uchar* o) {
    const int W1 = p.FW - 2, W2 = p.FW - 6;
    const short l0 = L0[(yy + 7) * p.FW + x + 7], l1 = L1[(yy + 6) * W1 + x + 6], l2 = L2[(yy + 4) * W2 + x + 4];
    const short l3 = gf_gu_blur_at(L2, W2, 4, x, yy);
    short acc = l3;
    acc = (short)(acc + gf_gu_curve(p, 2, (short)(l2 - l3)));
    acc = (short)(acc + gf_gu_curve(p, 1, (short)(l1 - l2)));
    acc = (short)(acc + gf_gu_curve(p, 0, (short)(l0 - l1)));
    const uint Y12 = (uint)gf_clampi((int)acc, 0, 4095);
    const int y = p.y0 + yy;
    const int C1 = gf_gu_up2(CV, p.HW, y, x), C2 = gf_gu_up2(CU, p.HW, y, x);
    const uint a = (Y12 << 16) + 0x8000u;
    const int dt = dith[(y & 15) * 128 + (x & 127)];
    o[0] = gf_gu_ch((int)(a + (uint)(C1 * 10488)), dt);
    o[1] = gf_gu_ch((int)(a + (uint)(C1 * -3118) + (uint)(C2 * -1760)), dt);
    o[2] = gf_gu_ch((int)(a + (uint)(C2 * 17432)), dt);
}
GF_FN short gf_gu_lerp16(short a, short b, int f) {
    const int d = (int)(short)(b - a);
    return (short)(a + (short)((f * d) >> 8));
}
// low plane (0: sqrt guide, 1/2: U/V) upsampled to half res at half coords (hy, hx), hy/hx >= -1
GF_FN short gf_gu_uphalf(GF_DEV const short* dsg, GF_DEV const short* dsy, GF_THR const GfGuP& p, int c, int hy, int hx) {
    const int jy = gf_fdiv(hy, 2), fy = (hy - 2 * jy) * 128, jx = gf_fdiv(hx, 2), fx = (hx - 2 * jx) * 128;
    short l00, l01, l10, l11;
    if (c == 0) {
        l00 = gf_gu_glow(dsg, p, jy, jx); l01 = gf_gu_glow(dsg, p, jy, jx + 1);
        l10 = gf_gu_glow(dsg, p, jy + 1, jx); l11 = gf_gu_glow(dsg, p, jy + 1, jx + 1);
    } else {
        l00 = gf_gu_low(dsy, p, c, jy, jx); l01 = gf_gu_low(dsy, p, c, jy, jx + 1);
        l10 = gf_gu_low(dsy, p, c, jy + 1, jx); l11 = gf_gu_low(dsy, p, c, jy + 1, jx + 1);
    }
    const short t0 = gf_gu_lerp16(l00, l01, fx), t1 = gf_gu_lerp16(l10, l11, fx);
    return gf_gu_lerp16(t0, t1, fy);
}
GF_FN void gf_gu_chroma_at(GF_DEV const short* guide, GF_DEV const short* dsg, GF_DEV const short* dsy,
                           GF_THR const GfGuP& p, int hx, int hy, GF_THR short& ou, GF_THR short& ov) {
    const int gc = gf_rhadd(gf_rhadd(gf_gu_gfull(guide, p, 2 * hy, 2 * hx), gf_gu_gfull(guide, p, 2 * hy + 1, 2 * hx)),
                            gf_rhadd(gf_gu_gfull(guide, p, 2 * hy, 2 * hx + 1), gf_gu_gfull(guide, p, 2 * hy + 1, 2 * hx + 1)));
    float sw = 0.0f, su = 0.0f, sv = 0.0f;
    for (int dy = 0; dy < 3; dy++)
        for (int dx = 0; dx < 3; dx++) {
            const int yy = hy + dy - 1, xx = hx + dx - 1;
            const short u0 = gf_gu_uphalf(dsg, dsy, p, 0, yy, xx);
            const short u1 = gf_gu_uphalf(dsg, dsy, p, 1, yy, xx);
            const short u2 = gf_gu_uphalf(dsg, dsy, p, 2, yy, xx);
            const uint d = (uint)gf_absi(gc - (int)u0) & 0xffffu;
            const float fd = (float)(d * d);
            int e = gf_fcvtzs(gf_fma(p.crange, fd, -0.5f));
            e = gf_maxi(e, -17);
            const float wr = gf_bits2f(((uint)e << 23) + 0x3f800000u);
            const float wv = p.K[dy * 3 + dx] * wr;
            su = gf_fma(wv, (float)u1, su);
            sv = gf_fma(wv, (float)u2, sv);
            sw = sw + wv;
        }
    const float r = gf_recip_nr(sw);
    const float ur = su * r, vr = sv * r;
    ou = (short)gf_fcvtzs(gf_fmax_a(gf_fmin_a(gf_rint(ur), 32767.0f), -32768.0f));
    ov = (short)gf_fcvtzs(gf_fmax_a(gf_fmin_a(gf_rint(vr), 32767.0f), -32768.0f));
}

// ------------------------------------------------------------------------------------------- RAISR (2x)
// gcam63_finish_repro/raisr/raisr.cpp. Constants from the library (gf63_tables.cpp).
struct GfRaisrP {
    int w, h, ow, oh;            // input / output
    int wr, wg, wb;              // gray weights
    int num_angles, angle_off, atan_c0, atan_c1, nf;
    float four, fhalf, one, eps, f255, f127, gw_gain, gw_max, gw_bias;
    int s_lo, s_hi, c_lo, c_hi;  // selection thresholds
    int gx0, gy0, gw_, gh_;      // grain grid window (coarse or mid, per dispatch)
    int cx0, cy0, cw, ch;        // input grain grid window (mid dispatch: coarse; final: mid)
    int hash[5], amp, ci;        // hash constants / amplitude of the level being computed
    int hashf[5], ampf;          // fine level (final kernel)
    int n, R;                    // Lanczos taps, rounding
};
GF_FN uchar gf_r_gray(int r, int g, int b, GF_THR const GfRaisrP& p) {
    return (uchar)((uint)(ushort)(r * p.wr + g * p.wg + b * p.wb) >> 8);
}
GF_FN int gf_r_I(GF_DEV const uchar* g, GF_THR const GfRaisrP& p, int y, int x) {
    return (int)g[gf_clampi(y, 0, p.h - 1) * p.w + gf_clampi(x, 0, p.w - 1)];
}
// Roberts-cross products at product-domain (x', y'), component k
GF_FN short gf_r_P(GF_DEV const uchar* g, GF_THR const GfRaisrP& p, int y, int x, int k) {
    const int a = gf_r_I(g, p, y + 1, x + 1) - gf_r_I(g, p, y, x), b = gf_r_I(g, p, y + 1, x) - gf_r_I(g, p, y, x + 1);
    if (k == 0) return gf_s16((a >> 1) * a);
    if (k == 1) return gf_s16((b >> 1) * b);
    return gf_s16((a >> 1) * b);
}
GF_FN short gf_r_hh(GF_DEV const uchar* g, GF_THR const GfRaisrP& p, int y, int x, int k) {
    return gf_s16(((int)gf_r_P(g, p, y, x, k) >> 1) + ((int)gf_r_P(g, p, y, x - 1, k) >> 2) +
                  ((int)gf_r_P(g, p, y, x + 1, k) >> 2));
}
GF_FN short gf_r_T(GF_DEV const uchar* g, GF_THR const GfRaisrP& p, int y, int x, int k) {
    return gf_s16(((int)gf_r_hh(g, p, y, x, k) >> 1) + ((int)gf_r_hh(g, p, y - 1, x, k) >> 2) +
                  ((int)gf_r_hh(g, p, y + 1, x, k) >> 2));
}
GF_FN void gf_r_feat_at(GF_DEV const uchar* g, GF_THR const GfRaisrP& p, int x, int y, GF_THR uchar* f3,
                        GF_THR uchar& gwm) {
    const int i = y * p.w + x;
    const int y1 = gf_mini(y + 1, p.h - 1), x1 = gf_mini(x + 1, p.w - 1);
    const int a = (int)g[y1 * p.w + x1] - (int)g[i], b = (int)g[y1 * p.w + x] - (int)g[y * p.w + x1];
    const int m = gf_s16((a >> 1) * (a >> 1) + (b >> 1) * (b >> 1));
    float sm = 0.0f;
    if (m > 0) sm = gf_sqrt((float)m + (float)m);
    sm = gf_fminnm(sm, p.f255);
    sm = gf_fmaxnm(sm, 0.0f);
    f3[0] = (uchar)(int)sm;
    const float P = (float)gf_r_T(g, p, y, x, 0), Q = (float)gf_r_T(g, p, y, x, 1), C = (float)gf_r_T(g, p, y, x, 2);
    const float pq = P - Q;
    const float c4 = C * p.four;
    const float cc4 = C * c4;
    const float D = gf_sqrt(gf_fma(pq, pq, cc4));
    const float s = P + Q;
    const float sp = s + D;
    const float l1 = (sp > 0.0f) ? gf_sqrt(sp * p.fhalf) : 0.0f;
    const float smd = s - D;
    const float l2 = (D < s) ? gf_sqrt(smd * p.fhalf) : 0.0f;
    const float c2 = C + C;
    const bool lt = Q < P;
    const float qp = Q - P;
    const float vx = lt ? (pq + D) : c2;
    const float vy = lt ? c2 : (qp + D);
    const float l12 = l1 - l2;
    const float num = l12 * p.f255;
    const float l2o = l2 + p.one;
    const float den = l1 + l2o;
    float coh = gf_div(num, den);
    coh = gf_fmaxnm(gf_fminnm(coh, p.f255), 0.0f);
    f3[1] = (uchar)(int)coh;
    const float dif = vx - vy, sum = vx + vy;
    const float mx = gf_fmaxnm(GF_FABS(vx - vy), GF_FABS(sum));
    const float sc = gf_div(p.f127, mx + p.eps);
    const float scd = sc * dif, scs = sc * sum;
    const int W = (int)scd, U = (int)scs;
    const int au = gf_absi(U), aw = gf_absi(W);
    const bool lo = (ushort)au < (ushort)aw;
    const int mn = lo ? au : aw;
    const int t1 = ((mn * p.atan_c1 + p.atan_c0) >> 7) & 0x1ff;
    int at = ((t1 * mn) >> 7) & 0x1ff;
    const bool pos = ((W > 0) != (U > 0)) != lo;
    if (!pos) at = -at;
    const int a8 = (p.angle_off + (lo ? 128 : 0) + at) & 0xff;
    f3[2] = (uchar)((a8 * (int)(ushort)p.num_angles) >> 8);
    const float lm = s - D;
    float v = 0.0f;
    if (lm > 0.0f) {
        const float sq = gf_sqrt(lm * p.fhalf);
        v = sq * p.gw_gain;
    }
    v = gf_fminnm(v, p.gw_max) + p.gw_bias;
    gwm = (uchar)(int)v;
}
GF_FN short gf_r_hash(int X, int Y, GF_THR const int* hp, int amp) {
    const uint hh = (((uint)X * (uint)hp[0]) ^ ((uint)Y * (uint)hp[1])) & 0xffffu;
    const uint inner = (hh * (uint)hp[2] + (uint)hp[3]) & 0xffffu;
    const uint t = (hh * inner) & 0xffffu;
    const short nn = gf_s16((int)((t & 0xffu) + (t >> 8) + ((t >> 6) & 0xffu)) + hp[4]);
    return (short)((int)gf_s16((int)nn * amp) >> 8);
}
GF_FN short gf_r_grid(GF_DEV const short* c, GF_THR const GfRaisrP& p, int x, int y) {
    return c[(y - p.cy0) * p.cw + (x - p.cx0)];
}
GF_FN short gf_r_hx(GF_DEV const short* c, GF_THR const GfRaisrP& p, int X, int yc) {
    const int x = X >> 1;
    if (!(X & 1)) return gf_r_grid(c, p, x, yc);
    const short a = gf_r_grid(c, p, x, yc), b = gf_r_grid(c, p, x + 1, yc), l = gf_r_grid(c, p, x - 1, yc),
                r = gf_r_grid(c, p, x + 2, yc);
    return (short)((int)gf_s16((int)gf_s16((int)gf_s16(a + b) * p.ci) - l - r) >> 4);
}
// fine(X, Y) = up2(c)(X, Y) + noise(X, Y) (raisr.cpp upsample_add)
GF_FN short gf_r_upadd(GF_DEV const short* c, GF_THR const GfRaisrP& p, int X, int Y, GF_THR const int* hp, int amp) {
    const int y = Y >> 1;
    short v;
    if (!(Y & 1)) {
        v = gf_r_hx(c, p, X, y);
    } else {
        const short a = gf_r_hx(c, p, X, y), b = gf_r_hx(c, p, X, y + 1), u = gf_r_hx(c, p, X, y - 1),
                    d = gf_r_hx(c, p, X, y + 2);
        v = (short)((int)gf_s16((int)gf_s16((int)gf_s16(a + b) * p.ci) - u - d) >> 4);
    }
    return gf_s16(v + gf_r_hash(X, Y, hp, amp));
}
GF_FN int gf_r_lerp_u8(int a, int b, int wa, int wb) {
    const int q = a * wa + b * wb + 128;
    return ((q + (q >> 8)) >> 8) & 0xff;
}
GF_FN void gf_r_final_at(GF_DEV const uchar* gray, GF_DEV const uchar* feat, GF_DEV const uchar* gwm,
                         GF_DEV const short* filt, GF_DEV const short* mgrid, GF_DEV const uchar* tmp,
                         GF_DEV const int* xbase, GF_DEV const int* xw, GF_DEV const int* rsx, GF_DEV const int* rsy,
                         GF_THR const GfRaisrP& p, int X, int Y, GF_THR uchar* o) {
    const int w = p.w, h = p.h, n = w * h;
    // filter selection (features upsampled 2x with a one-low-res-pixel shift)
    const int kx = X >> 1, ky = Y >> 1;
    const int xa = gf_clampi(kx - 1, 0, w - 1), xb = (X & 1) ? gf_clampi(kx, 0, w - 1) : xa;
    const int ra = gf_clampi(ky - 1, 0, h - 1), rb = (Y & 1) ? gf_clampi(ky, 0, h - 1) : ra;
    const int hs0 = ((int)feat[ra * w + xa] + (int)feat[ra * w + xb]) >> 1;
    const int hs1 = ((int)feat[rb * w + xa] + (int)feat[rb * w + xb]) >> 1;
    const int hc0 = ((int)feat[n + ra * w + xa] + (int)feat[n + ra * w + xb]) >> 1;
    const int hc1 = ((int)feat[n + rb * w + xa] + (int)feat[n + rb * w + xb]) >> 1;
    const int S = (hs0 + hs1) >> 1, Cc = (hc0 + hc1) >> 1;
    const int sb = S < p.s_lo ? 0 : (S > p.s_hi ? 2 : 1);
    const int cb = Cc < p.c_lo ? 0 : (Cc > p.c_hi ? 6 : 3);
    int s = (int)(uchar)((sb + cb) * p.num_angles + (int)feat[2 * n + ra * w + gf_clampi(kx - 1, 0, w - 1)]);
    if (s > p.nf - 1) s = p.nf - 1;
    // filter application (5x5 on the input gray)
    const int ph = 2 * (Y & 1) + (X & 1);
    GF_DEV const short* f = filt + (ph * p.nf + s) * 25;
    const int by = ky - 2, bx = kx - 2;
    int acc = 0;
    for (int r = 0; r < 5; r++) {
        const int row = gf_clampi(by + r, 0, h - 1) * w;
        for (int c = 0; c < 5; c++) acc += (int)f[r * 5 + c] * (int)gray[row + gf_clampi(bx + c, 0, w - 1)];
    }
    const int luma = (int)gf_sat8(acc >> 12);
    // grain: fine noise level from the mid grid, weight map resized to the output grid
    const short fine = gf_r_upadd(mgrid, p, X, Y, p.hashf, p.ampf);
    const int hp0 = gf_r_lerp_u8(gwm[rsy[Y] * w + rsx[X]], gwm[rsy[Y] * w + rsx[p.ow + X]], rsx[2 * p.ow + X],
                                 rsx[3 * p.ow + X]);
    const int hp1 = gf_r_lerp_u8(gwm[rsy[p.oh + Y] * w + rsx[X]], gwm[rsy[p.oh + Y] * w + rsx[p.ow + X]],
                                 rsx[2 * p.ow + X], rsx[3 * p.ow + X]);
    const int wt = gf_r_lerp_u8(hp0, hp1, rsy[2 * p.oh + Y], rsy[3 * p.oh + Y]);
    const int gr = (int)gf_s16((int)fine * wt) >> 9;
    const int grained = (int)gf_sat8(luma + gr);
    // cheap Lanczos (horizontal pass over the vertical pass result), luma replacement
    int cheap[3];
    GF_DEV const int* wx = xw + X * p.n;
    for (int c = 0; c < 3; c++) {
        int a = 0;
        for (int t = 0; t < p.n; t++) a += wx[t] * (int)tmp[(Y * w + gf_clampi(xbase[X] + t, 0, w - 1)) * 3 + c];
        cheap[c] = (int)gf_sat8((a + p.R) >> 20);
    }
    const int g2 = (int)gf_r_gray(cheap[0], cheap[1], cheap[2], p);
    const int d = grained - g2;
    for (int c = 0; c < 3; c++) o[c] = gf_sat8(cheap[c] + d);
}
