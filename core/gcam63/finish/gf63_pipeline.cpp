// See gf63_pipeline.h. Level windows follow gcam63_finish_repro/src (st_denoise.cpp, st_chroma.cpp, st_fusion.cpp,
// st_guided.cpp, raisr/raisr.cpp); each level is materialised on the reference's window, so every element is
// computed by the same expression (bit-identical); memory is bounded by banding the input (stage 1) and the
// full-resolution GuidedUpsample (bands of whole 128-row tiles) and by syncing before big frees.
#ifdef __clang__
#pragma clang fp contract(off)
#endif
#include "gf63_pipeline.h"

#include <algorithm>
#include <cstring>
#include <vector>

#include "gf63_jpeg.h"
#include "gf63_shared.h"
#include "gf63_tables.h"

namespace {

struct Run {
    Gf63Dev& dev;
    std::string& err;
    bool ok = true;

    int buf(size_t bytes) {
        const int id = dev.alloc(bytes);
        if (!id) { ok = false; if (err.empty()) err = "device allocation failed (" + std::to_string(bytes) + " bytes)"; }
        return id;
    }
    void rel(int& id) {
        if (id) dev.release(id);
        id = 0;
    }
    template <class P>
    void go(Gf63Kernel k, const P& p, int gw, int gh, std::initializer_list<Gf63Bind> b) {
        if (!ok || gw <= 0 || gh <= 0) return;
        dev.dispatch(k, &p, sizeof(P), gw, gh, b.begin(), (int)b.size());
    }
    bool sync() {
        if (!ok) return false;
        if (!dev.sync(err)) { ok = false; if (err.empty()) err = "device error"; }
        return ok;
    }
    int upload(const void* data, size_t bytes) {   // CPU-filled buffer (call before dispatches that use it)
        const int id = buf(bytes);
        if (id) std::memcpy(dev.ptr(id), data, bytes);
        return id;
    }
};

Gf63Bind B(int id, size_t off = 0) { return Gf63Bind{id, off}; }
GfWin win(int x0, int y0, int w, int h, int clamp = 0) {
    GfWin r;
    r.x0 = x0; r.y0 = y0; r.w = w; r.h = h; r.clamp = clamp;
    return r;
}
int fdiv(int a, int b) { return gf_fdiv(a, b); }

}  // namespace

bool gf63_pipeline_run(Gf63Dev& dev, const uint16_t* merged, int mw, int mh, const Gf63Params& P,
                       const Gf63LibConsts& K, std::vector<uint8_t>& jpeg_out, int* out_w, int* out_h,
                       std::string& err, const Gf63DumpFn* dump) {
    Run R{dev, err};
    const int W = P.crop_x1 - P.crop_x0, H = P.crop_y1 - P.crop_y0;
    const int PW = P.yuv_ow, PH = P.yuv_oh, k = P.box_log2, F = 1 << k;
    const int SW = W >> k, SH = H >> k, SN = SW * SH;
    if (P.crop_x0 < 0 || P.crop_y0 < 0 || P.crop_x1 > mw || P.crop_y1 > mh || W < 64 || H < 64 || PW < W || PH < H ||
        k != 2 || P.gu_factor != 4 || P.nexp < 1 || P.g2l.size() < 4096 || P.gcurve.empty() ||
        P.lut3d.size() != (size_t)3 * 17 * 17 * 17 || (int)P.tc.size() < 4096 * P.nexp ||
        (int)P.wc.size() < 4096 * (P.nexp - 1) || (int)P.gainmap.size() != 3 * P.gm_w * P.gm_h ||
        (int)P.lcf.size() != P.lcf_w * P.lcf_h) {
        err = "unsupported or inconsistent finishing parameters";
        return false;
    }
    const bool raisr = P.final_w > 0 && (P.final_w != W || P.final_h != H);
    if (raisr && (P.final_w != 2 * W || P.final_h != 2 * H)) {
        err = "final size must be the crop size or exactly 2x (RAISR 2x)";
        return false;
    }
    auto dumpbuf = [&](const char* name, int id, size_t bytes) {
        if (dump && *dump && R.sync()) (*dump)(name, dev.ptr(id), bytes);
    };

    // ------------------------------------------------------------------ 1 RgbRawToYuv (Y) + U, V box-downsampled
    int sh[3], mt[3], bg[3];
    gf63_yuv_fixed(P.yuv_gains, P.yuv_black, sh, mt, bg);
    int bY = R.buf((size_t)PW * PH * 2);
    int bSmall = R.buf((size_t)3 * SN * 2);   // box-downsampled Y (after denoise), U, V; later the denoised YUV
    {
        const int BR = 256;   // band rows (multiple of F)
        // GCam reads the merged buffer beyond the crop for the 128 x 16 padding (clamped to the buffer edge)
        const int XA = std::min(PW, mw - P.crop_x0), YA = std::min(PH, mh - P.crop_y0);
        int bStage = R.buf((size_t)(BR + PH - H + F) * XA * 3 * 2);
        for (int b0 = 0; R.ok && b0 < H; b0 += BR) {
            const int b1 = std::min(b0 + BR, H);
            const int r0 = std::max(0, b0 - F / 2), r1 = b1 == H ? YA : std::min(H, b1 + F / 2);
            uint16_t* st = (uint16_t*)dev.ptr(bStage);
            for (int r = r0; r < r1; r++)
                std::memcpy(st + (size_t)(r - r0) * XA * 3, merged + ((size_t)(P.crop_y0 + r) * mw + P.crop_x0) * 3,
                            (size_t)XA * 3 * 2);
            GfYuvP q;
            std::memset(&q, 0, sizeof q);
            q.W = W; q.H = H; q.PW = PW; q.PH = PH; q.XA = XA; q.YA = YA;
            q.y0 = b0;
            q.rows = (b1 == H ? PH : b1) - b0;
            q.raw_y0 = r0; q.raw_rows = r1 - r0; q.raw_stride = XA * 3;
            for (int c = 0; c < 3; c++) { q.sh[c] = sh[c]; q.mt[c] = mt[c]; q.bg[c] = bg[c]; }
            q.k = k; q.SW = SW; q.SH = SH;
            q.bi0 = (b0 + F - 1) / F;
            q.brows = std::min(SH, (b1 + F - 1) / F) - q.bi0;
            R.go(GF_K_YUV_Y, q, PW, q.rows, {B(bStage), B(bY)});
            R.go(GF_K_BOX_UV, q, SW, q.brows, {B(bStage), B(bSmall)});
            R.sync();   // the staging buffer is rewritten by the next band
        }
        R.rel(bStage);
    }
    if (!R.ok) return false;
    dumpbuf("yuv_y", bY, (size_t)PW * PH * 2);

    // ------------------------------------------------------------------ 2 LumaDenoise (3-level pyramid)
    int bYd = 0;
    {
        int sq[3], rq[3];
        unsigned vq[3];
        gf63_denoise_q(P.luma_shot, P.luma_read, P.luma_strength, P.luma_revert, sq, rq, vq);
        const int W1 = (PW + 1) / 2, H1 = (PH + 1) / 2, W2 = (W1 + 1) / 2, H2 = (H1 + 1) / 2;
        const int a2 = 2, b2 = a2 + 3, a1 = 2 * b2 + 1, b1 = a1 + 2, a0 = 2 * b1 + 1;
        auto blf = [&](GfWin in, int inb, GfWin o, int radius, int blend, int lvl) {
            GfBlfP q;
            q.in = in; q.ox0 = o.x0; q.oy0 = o.y0; q.ow = o.w; q.oh = o.h;
            q.radius = radius; q.blend31 = blend; q.shot_q = sq[lvl]; q.read_q = rq[lvl]; q.rev_q = vq[lvl];
            const int ob = R.buf((size_t)o.w * o.h * 2);
            R.go(GF_K_BLF, q, o.w, o.h, {B(inb), B(ob)});
            return ob;
        };
        auto down = [&](GfWin in, int inb, GfWin o) {
            GfDownP q;
            q.in = in; q.ox0 = o.x0; q.oy0 = o.y0; q.ow = o.w; q.oh = o.h;
            const int ob = R.buf((size_t)o.w * o.h * 2);
            R.go(GF_K_DOWN2, q, o.w, o.h, {B(inb), B(ob)});
            return ob;
        };
        const GfWin wY = win(0, 0, PW, PH, 1);
        const GfWin wF0 = win(-a0, -a0, PW + 2 * a0, PH + 2 * a0), wL1 = win(-b1, -b1, W1 + 2 * b1, H1 + 2 * b1);
        const GfWin wF1 = win(-a1, -a1, W1 + 2 * a1, H1 + 2 * a1), wL2 = win(-b2, -b2, W2 + 2 * b2, H2 + 2 * b2);
        const GfWin wF2 = win(-a2, -a2, W2 + 2 * a2, H2 + 2 * a2), wO1 = win(-1, -1, W1 + 2, H1 + 2);
        int bF0 = blf(wY, bY, wF0, 1, 0, 0);
        R.rel(bY);
        int bL1 = down(wF0, bF0, wL1);
        int bF1 = blf(wL1, bL1, wF1, 2, 1, 1);
        int bL2 = down(wF1, bF1, wL2);
        int bF2 = blf(wL2, bL2, wF2, 3, 1, 2);
        int bO1 = R.buf((size_t)wO1.w * wO1.h * 2);
        {
            GfAddUpP q;
            q.fine = wF1; q.cf = wF2; q.co = wL2;
            q.ox0 = wO1.x0; q.oy0 = wO1.y0; q.ow = wO1.w; q.oh = wO1.h;
            R.go(GF_K_ADDUP, q, q.ow, q.oh, {B(bF1), B(bF2), B(bL2), B(bO1)});
        }
        bYd = R.buf((size_t)PW * PH * 2);
        {
            GfAddUpP q;
            q.fine = wF0; q.cf = wO1; q.co = wL1;
            q.ox0 = 0; q.oy0 = 0; q.ow = PW; q.oh = PH;
            R.go(GF_K_ADDUP, q, PW, PH, {B(bF0), B(bO1), B(bL1), B(bYd)});
        }
        R.rel(bF0); R.rel(bL1); R.rel(bF1); R.rel(bL2); R.rel(bF2); R.rel(bO1);
        R.sync();
    }
    if (!R.ok) return false;
    dumpbuf("luma_dn", bYd, (size_t)PW * PH * 2);

    // ------------------------------------------------------------------ 3 BoxDownsample (denoised Y)
    {
        GfBoxP q;
        q.W = PW; q.H = PH; q.k = k; q.OW = SW; q.OH = SH;
        R.go(GF_K_BOX_PLANE, q, SW, SH, {B(bYd), B(bSmall, 0)});
    }
    dumpbuf("box", bSmall, (size_t)3 * SN * 2);

    // ------------------------------------------------------------------ 4 ChromaDenoise (in place on planes 1, 2)
    {
        int sq[3], rq[3];
        unsigned rU, rV;
        gf63_chroma_q(P.chroma_shot, P.chroma_read, P.chroma_strength, sq, rq, &rU, &rV);
        const int W1 = (SW + 1) / 2, H1 = (SH + 1) / 2, W2 = (W1 + 1) / 2, H2 = (H1 + 1) / 2;
        const int a2 = 2, b2 = a2 + 8, a1 = 2 * b2 + 1, b1 = a1 + 8, a0 = 2 * b1 + 1;
        const GfWin w0c = win(0, 0, SW, SH, 1);
        const GfWin wF0 = win(-a0, -a0, SW + 2 * a0, SH + 2 * a0), wL1 = win(-b1, -b1, W1 + 2 * b1, H1 + 2 * b1);
        const GfWin wF1 = win(-a1, -a1, W1 + 2 * a1, H1 + 2 * a1), wL2 = win(-b2, -b2, W2 + 2 * b2, H2 + 2 * b2);
        const GfWin wF2 = win(-a2, -a2, W2 + 2 * a2, H2 + 2 * a2), wO1 = win(-1, -1, W1 + 2, H1 + 2);
        const size_t sb = (size_t)SN * 2;
        auto cblf = [&](GfWin in, Gf63Bind y, Gf63Bind u, Gf63Bind v, GfWin o, int ry, int rx, int nthr, int ncap,
                        int lvl, int& ou, int& ov) {
            GfCBlfP q;
            q.in = in; q.ox0 = o.x0; q.oy0 = o.y0; q.ow = o.w; q.oh = o.h;
            q.ry = ry; q.rx = rx; q.sx = 2; q.sy = 2; q.nthr = nthr; q.ncap = ncap;
            q.shot_q = sq[lvl]; q.read_q = rq[lvl]; q.rU = rU; q.rV = rV;
            ou = R.buf((size_t)o.w * o.h * 2);
            ov = R.buf((size_t)o.w * o.h * 2);
            R.go(GF_K_CBLF, q, o.w, o.h, {y, u, v, B(ou), B(ov)});
        };
        auto down = [&](GfWin in, Gf63Bind inb, GfWin o) {
            GfDownP q;
            q.in = in; q.ox0 = o.x0; q.oy0 = o.y0; q.ow = o.w; q.oh = o.h;
            const int ob = R.buf((size_t)o.w * o.h * 2);
            R.go(GF_K_DOWN2, q, o.w, o.h, {inb, B(ob)});
            return ob;
        };
        int FU0, FV0, FU1, FV1, FU2, FV2;
        cblf(w0c, B(bSmall, 0), B(bSmall, sb), B(bSmall, 2 * sb), wF0, 1, 2, 1, 15, 0, FU0, FV0);
        int Y1 = down(w0c, B(bSmall, 0), wL1), U1 = down(wF0, B(FU0), wL1), V1 = down(wF0, B(FV0), wL1);
        cblf(wL1, B(Y1), B(U1), B(V1), wF1, 1, 2, 1, 15, 1, FU1, FV1);
        int Y2 = down(wL1, B(Y1), wL2), U2 = down(wF1, B(FU1), wL2), V2 = down(wF1, B(FV1), wL2);
        cblf(wL2, B(Y2), B(U2), B(V2), wF2, 2, 4, 2, 45, 2, FU2, FV2);
        auto finish = [&](int F0b, int F1b, int L1b, int F2b, int L2b, size_t dst_off) {
            int O1 = R.buf((size_t)wO1.w * wO1.h * 2);
            GfAddUpP q;
            q.fine = wF1; q.cf = wF2; q.co = wL2;
            q.ox0 = wO1.x0; q.oy0 = wO1.y0; q.ow = wO1.w; q.oh = wO1.h;
            R.go(GF_K_ADDUP, q, q.ow, q.oh, {B(F1b), B(F2b), B(L2b), B(O1)});
            GfAddUpP q2;
            q2.fine = wF0; q2.cf = wO1; q2.co = wL1;
            q2.ox0 = 0; q2.oy0 = 0; q2.ow = SW; q2.oh = SH;
            R.go(GF_K_ADDUP, q2, SW, SH, {B(F0b), B(O1), B(L1b), B(bSmall, dst_off)});
            R.rel(O1);
        };
        finish(FU0, FU1, U1, FU2, U2, sb);
        finish(FV0, FV1, V1, FV2, V2, 2 * sb);
        for (int* b : {&FU0, &FV0, &FU1, &FV1, &FU2, &FV2, &Y1, &U1, &V1, &Y2, &U2, &V2}) R.rel(*b);
    }
    dumpbuf("chroma_dn", bSmall, (size_t)3 * SN * 2);

    // ------------------------------------------------------------------ 5 + 6 YUV -> RGB, gain map + CCM
    int bRgb2 = R.buf((size_t)3 * SN * 2);
    {
        std::vector<float> gx, rwf;
        std::vector<int> rab;
        gf63_gainmap_tables(P.gainmap.data(), P.gm_w, P.gm_h, SW, SH, P.gm_rate_x, P.gm_rate_y, gx, rab, rwf);
        int bGx = R.upload(gx.data(), gx.size() * 4), bRab = R.upload(rab.data(), rab.size() * 4),
            bRwf = R.upload(rwf.data(), rwf.size() * 4);
        GfCmGmP q;
        q.W = SW; q.H = SH; q.gh = P.gm_h;
        for (int i = 0; i < 9; i++) { q.m1[i] = P.cm1[i]; q.m2[i] = P.ccm[i] * P.gm_pgain; }
        for (int c = 0; c < 3; c++) { q.lo1[c] = P.cm1_lo[c]; q.hi1[c] = P.cm1_hi[c]; }
        q.white = P.gm_white;
        q.wp = P.gm_white * P.gm_pgain;
        R.go(GF_K_CMGM, q, SW, SH, {B(bSmall), B(bGx), B(bRab), B(bRwf), B(bRgb2)});
        R.rel(bGx); R.rel(bRab); R.rel(bRwf);
    }
    dumpbuf("ccm", bRgb2, (size_t)3 * SN * 2);

    // ------------------------------------------------------------------ 7 / 8 exposure fusion
    int bTm = R.buf((size_t)3 * SN * 2);
    {
        const int nexp = P.nexp, nch = 2 * nexp - 1;
        int nlev;
        float frac;
        gf63_fusion_levels(SW, SH, &nlev, &frac);
        const float* thr = K.fusion_thr;
        auto flags = [&](int w, int h, int& lcf, int& dhs) {
            const float s = 1.0f / (float)std::max(w, h);
            lcf = thr[0] <= s && s <= thr[1];
            dhs = thr[2] <= s && s <= thr[3];
        };
        int bTc = R.upload(P.tc.data(), (size_t)4096 * nexp * 2);
        int bWc = R.upload(P.wc.data(), std::max<size_t>((size_t)4096 * (nexp - 1) * 2, 2));
        int bLcf = R.upload(P.lcf.data(), P.lcf.size());
        std::vector<int> lw(nlev + 2), lh(nlev + 2), lap(nlev, 0);
        lw[0] = SW; lh[0] = SH;
        for (int i = 0; i <= nlev; i++) { lw[i + 1] = (lw[i] + 1) / 2; lh[i + 1] = (lh[i] + 1) / 2; }
        auto fp = [&](int i) {
            GfFusP q;
            std::memset(&q, 0, sizeof q);
            q.W = lw[i]; q.H = lh[i]; q.GW = lw[i + 1]; q.GH = lh[i + 1]; q.nexp = nexp; q.nch = nch;
            flags(lw[i], lh[i], q.lcf_on, q.dhs_on);
            q.Ws = P.lcf_w; q.Hs = P.lcf_h;
            return q;
        };
        // level 0 (Begin)
        int g = R.buf((size_t)nch * SN * 2);
        {
            GfFusP q = fp(0);
            R.go(GF_K_FUS_G0, q, SW, SH * nch, {B(bRgb2), B(bTc), B(bWc), B(g)});
        }
        for (int i = 0; i < nlev; i++) {
            GfFusP q = fp(i);
            if (i == nlev - 1 && i > 0 && frac > 0.0f) {   // PartialFuse before the last level
                q.q = gf63_fusion_pfuse_q(1.0f - frac);
                int pf = R.buf((size_t)nch * lw[i] * lh[i] * 2);
                R.go(GF_K_FUS_PFUSE, q, lw[i], lh[i] * nch, {B(g), B(pf)});
                R.rel(g);
                g = pf;
            }
            int gn = R.buf((size_t)nch * lw[i + 1] * lh[i + 1] * 2);
            R.go(GF_K_PYR_DOWN, q, lw[i + 1], lh[i + 1] * nch, {B(g), B(gn)});
            lap[i] = R.buf((size_t)lw[i] * lh[i] * 2);
            R.go(GF_K_FUS_LAP, q, lw[i], lh[i], {B(g), B(gn), B(bLcf), B(lap[i])});
            R.rel(g);
            g = gn;
        }
        int coarse = R.buf((size_t)lw[nlev] * lh[nlev] * 2);
        {
            GfFusP q = fp(nlev);
            R.go(GF_K_FUS_FUSE, q, lw[nlev], lh[nlev], {B(g), B(coarse)});
            R.rel(g);
        }
        for (int i = nlev - 1; i >= 1; --i) {
            GfFusP q = fp(i);
            int c2 = R.buf((size_t)lw[i] * lh[i] * 2);
            R.go(GF_K_FUS_COLLAPSE, q, lw[i], lh[i], {B(coarse), B(lap[i]), B(c2)});
            R.rel(coarse);
            R.rel(lap[i]);
            coarse = c2;
        }
        std::vector<uint16_t> ext(4501);   // heap: the iOS processing queue's thread stack is 512 KB
        gf63_g2l_ext(P.g2l.data(), ext.data());
        int bExt = R.upload(ext.data(), ext.size() * sizeof(uint16_t));
        {
            GfFusP q = fp(0);
            R.go(GF_K_FUS_END, q, SW, SH, {B(bRgb2), B(coarse), B(lap[0]), B(bExt), B(bTm)});
        }
        R.rel(coarse); R.rel(lap[0]); R.rel(bExt); R.rel(bTc); R.rel(bWc); R.rel(bLcf);
        R.rel(bRgb2);
        R.sync();
    }
    if (!R.ok) return false;
    dumpbuf("fusion", bTm, (size_t)3 * SN * 2);

    // ------------------------------------------------------------------ 9 - 11 Dehaze, global curve, 3D LUT, RGB->YUV
    int bOut2 = R.buf((size_t)3 * SN * 2);
    {
        std::vector<float> gain_v(4096);   // heap: the iOS processing queue's thread stack is 512 KB
        float* gain = gain_v.data();
        int dh = 0;
        if (P.dehaze_strength > 0.0f) {   // histogram of R+G+B (C++ in GCam too)
            std::vector<int32_t> hist(512, 0);
            const int16_t* tm = (const int16_t*)dev.ptr(bTm);
            for (int i = 0; i < SN; i++) {
                int s = (int)tm[i] + tm[SN + i] + tm[2 * SN + i];
                s = std::max(std::min(s, 511), 0);
                hist[s]++;
            }
            dh = gf63_dehaze_gain(hist.data(), SN, P.dehaze_strength, P.dehaze_haze, K, gain) ? 1 : 0;
        }
        if (!dh) std::fill(gain, gain + 4096, 0.f);
        int bGain = R.upload(gain, gain_v.size() * sizeof(float));
        int bCurve = R.upload(P.gcurve.data(), P.gcurve.size() * 2);
        int bLut = R.upload(P.lut3d.data(), P.lut3d.size() * 2);
        GfPostP q;
        q.W = SW; q.H = SH; q.dehaze_on = dh; q.gcurve_n = (int)P.gcurve.size();
        for (int i = 0; i < 9; i++) q.m[i] = P.cm2[i];
        for (int c = 0; c < 3; c++) { q.lo[c] = P.cm2_lo[c]; q.hi[c] = P.cm2_hi[c]; }
        R.go(GF_K_POST, q, SW, SH, {B(bTm), B(bGain), B(bCurve), B(bLut), B(bOut2)});
        R.rel(bGain); R.rel(bCurve); R.rel(bLut); R.rel(bTm);
    }
    dumpbuf("post", bOut2, (size_t)3 * SN * 2);

    // ------------------------------------------------------------------ 12 GuidedUpsample (+ sharpening) -> u8 RGB
    int bGu = 0;
    {
        const int OW = W, OH = H, M = 7;
        GfGuP g;
        std::memset(&g, 0, sizeof g);
        g.w = SW; g.h = SH; g.GW = PW; g.GH = PH; g.OW = OW; g.OH = OH;
        g.LX0 = -2; g.LY0 = -2;
        const int LX1 = fdiv(OW + M - 1, 4) + 2, LY1 = fdiv(OH + M - 1, 4) + 2;
        g.LW = LX1 - g.LX0;
        const int LH = LY1 - g.LY0;
        g.fast_x0 = 6; g.fast_x1 = 6 + 8 * std::max(0, (SW - 7) / 8);
        g.FW = OW + 2 * M;
        g.HW = OW / 2 + 1; g.HH = OH / 2 + 1;
        gf63_gu_consts(P.gu_luma_sigma, P.gu_bil_sigma, P.gu_factor, P.gu_curves, g.K, &g.crange, g.scX, g.scS, g.scI);
        int bDith = R.upload(K.dither, sizeof K.dither);
        const size_t sb = (size_t)SN * 2;
        // half-res chroma
        int bCU = R.buf((size_t)g.HW * g.HH * 2), bCV = R.buf((size_t)g.HW * g.HH * 2);
        R.go(GF_K_GU_CHROMA, g, g.HW, g.HH, {B(bYd), B(bSmall, 0), B(bOut2, 0), B(bCU), B(bCV)});
        // regression planes: variant 1 (full 128-row tiles) on all low rows, variant 0 (last partial tile) on its rows
        const int nfull = OH / 128, rem = OH % 128;
        int bP1 = 0, bP0 = 0;
        GfGuP g1 = g, g0 = g;
        if (nfull > 0) {
            g1.var = 1; g1.prow0 = g.LY0; g1.prows = LH;
            bP1 = R.buf((size_t)6 * g.LW * LH * 4);
            R.go(GF_K_GU_LOWREG, g1, g.LW, LH, {B(bSmall, 0), B(bOut2, 0), B(bP1)});
        }
        if (rem > 0) {
            const int ty = nfull * 128;
            g0.var = 0; g0.prow0 = fdiv(ty - M, 4); g0.prows = fdiv(OH + M - 1, 4) + 1 - g0.prow0 + 1;
            bP0 = R.buf((size_t)6 * g.LW * g0.prows * 4);
            R.go(GF_K_GU_LOWREG, g0, g.LW, g0.prows, {B(bSmall, 0), B(bOut2, 0), B(bP0)});
        }
        (void)sb;
        bGu = R.buf((size_t)OW * OH * 3);
        const int TB = 8;   // tiles per band
        const int maxrows = std::min(OH, TB * 128);
        int bL0 = R.buf((size_t)g.FW * (maxrows + 14) * 2), bL1 = R.buf((size_t)(g.FW - 2) * (maxrows + 12) * 2),
            bL2 = R.buf((size_t)(g.FW - 6) * (maxrows + 8) * 2);
        for (int y0 = 0; R.ok && y0 < OH;) {
            const bool full = y0 < nfull * 128;
            const int rows = full ? std::min(TB * 128, nfull * 128 - y0) : rem;
            GfGuP q = full ? g1 : g0;
            q.y0 = y0; q.rows = rows;
            const int bP = full ? bP1 : bP0;
            R.go(GF_K_GU_L0, q, q.FW, rows + 14, {B(bYd), B(bP), B(bL0)});
            GfBlurP b1;
            b1.iw = q.FW; b1.ih = rows + 14; b1.s = 1;
            R.go(GF_K_GU_BLUR, b1, b1.iw - 2, b1.ih - 2, {B(bL0), B(bL1)});
            GfBlurP b2;
            b2.iw = q.FW - 2; b2.ih = rows + 12; b2.s = 2;
            R.go(GF_K_GU_BLUR, b2, b2.iw - 4, b2.ih - 4, {B(bL1), B(bL2)});
            R.go(GF_K_GU_OUT, q, OW, rows, {B(bL0), B(bL1), B(bL2), B(bCU), B(bCV), B(bDith), B(bGu)});
            y0 += rows;
        }
        R.rel(bL0); R.rel(bL1); R.rel(bL2); R.rel(bP0); R.rel(bP1); R.rel(bCU); R.rel(bCV); R.rel(bDith);
        R.rel(bYd); R.rel(bSmall); R.rel(bOut2);
        R.sync();
    }
    if (!R.ok) return false;
    dumpbuf("guided", bGu, (size_t)W * H * 3);

    // ------------------------------------------------------------------ RAISR 2x
    int bFinal = bGu, FWo = W, FHo = H;
    if (raisr) {
        const int iw = W, ih = H, ow = 2 * W, oh = 2 * H;
        Gf63RaisrTabs t;
        if (!gf63_raisr_tabs(K, iw, ih, ow, oh, t)) { err = "RAISR tables"; return false; }
        GfRaisrP q;
        std::memset(&q, 0, sizeof q);
        q.w = iw; q.h = ih; q.ow = ow; q.oh = oh;
        q.wr = K.r_gray_w[0]; q.wg = K.r_gray_w[1]; q.wb = K.r_gray_w[2];
        q.num_angles = K.r_num_angles; q.angle_off = t.angle_off; q.atan_c0 = K.r_atan_c0; q.atan_c1 = K.r_atan_c1;
        q.nf = K.r_n_filters;
        q.four = K.r_four; q.fhalf = K.r_half; q.one = K.r_one; q.eps = K.r_eps; q.f255 = K.r_f255; q.f127 = K.r_f127;
        q.gw_gain = K.r_gw_gain; q.gw_max = K.r_gw_max; q.gw_bias = K.r_gw_bias;
        q.s_lo = t.s_lo; q.s_hi = t.s_hi; q.c_lo = t.c_lo; q.c_hi = t.c_hi;
        q.ci = K.r_interp_center;
        q.n = t.n; q.R = K.rs_round;
        const size_t n = (size_t)iw * ih;
        int bGray = R.buf(n), bFeat = R.buf(3 * n), bGw = R.buf(n);
        R.go(GF_K_R_GRAY, q, iw, ih, {B(bGu), B(bGray)});
        R.go(GF_K_R_FEAT, q, iw, ih, {B(bGray), B(bFeat), B(bGw)});
        // grain noise pyramid windows (raisr_add_grain)
        const int mx0 = -2, my0 = -2;
        const int mw_ = ((ow - 1) >> 1) - mx0 + 3, mh_ = ((oh - 1) >> 1) - my0 + 3;
        const int cx0 = (mx0 >> 1) - 2, cy0 = (my0 >> 1) - 2;
        const int cw = ((mx0 + mw_ - 1) >> 1) - cx0 + 3, chh = ((my0 + mh_ - 1) >> 1) - cy0 + 3;
        int bC = R.buf((size_t)cw * chh * 2), bM = R.buf((size_t)mw_ * mh_ * 2);
        {
            GfRaisrP a = q;
            a.gx0 = cx0; a.gy0 = cy0; a.gw_ = cw; a.gh_ = chh;
            for (int j = 0; j < 5; j++) a.hash[j] = K.r_hash[0][j];
            a.amp = t.amp_c;
            R.go(GF_K_R_GRAIN_C, a, cw, chh, {B(bC)});
            GfRaisrP m = q;
            m.gx0 = mx0; m.gy0 = my0; m.gw_ = mw_; m.gh_ = mh_;
            m.cx0 = cx0; m.cy0 = cy0; m.cw = cw; m.ch = chh;
            for (int j = 0; j < 5; j++) m.hash[j] = K.r_hash[1][j];
            m.amp = t.amp_m;
            R.go(GF_K_R_GRAIN_M, m, mw_, mh_, {B(bC), B(bM)});
        }
        R.rel(bC);
        int bYb = R.upload(t.ybase.data(), t.ybase.size() * 4), bYw = R.upload(t.yw.data(), t.yw.size() * 4);
        int bTmp = R.buf((size_t)oh * iw * 3);
        R.go(GF_K_R_LZ_V, q, iw * 3, oh, {B(bGu), B(bYb), B(bYw), B(bTmp)});
        R.rel(bYb); R.rel(bYw);
        int bXb = R.upload(t.xbase.data(), t.xbase.size() * 4), bXw = R.upload(t.xw.data(), t.xw.size() * 4);
        int bRsx = R.upload(t.rsx.data(), t.rsx.size() * 4), bRsy = R.upload(t.rsy.data(), t.rsy.size() * 4);
        int bFilt = R.upload(K.r_filters.data(), K.r_filters.size() * 2);
        bFinal = R.buf((size_t)ow * oh * 3);
        {
            GfRaisrP f = q;
            f.cx0 = mx0; f.cy0 = my0; f.cw = mw_; f.ch = mh_;
            for (int j = 0; j < 5; j++) f.hashf[j] = K.r_hash[2][j];
            f.ampf = t.amp_f;
            R.go(GF_K_R_FINAL, f, ow, oh,
                 {B(bGray), B(bFeat), B(bGw), B(bFilt), B(bM), B(bTmp), B(bXb), B(bXw), B(bRsx), B(bRsy), B(bFinal)});
        }
        for (int* b : {&bGray, &bFeat, &bGw, &bM, &bTmp, &bXb, &bXw, &bRsx, &bRsy, &bFilt, &bGu}) R.rel(*b);
        FWo = ow;
        FHo = oh;
        R.sync();
        if (!R.ok) return false;
    }

    // ------------------------------------------------------------------ JPEG (CPU, byte-exact encoder)
    if (!R.sync()) return false;
    if (dump && *dump) (*dump)("final_rgb", dev.ptr(bFinal), (size_t)FWo * FHo * 3);
    gf63_jpeg_encode(K, (const uint8_t*)dev.ptr(bFinal), FWo, FHo, P.jpeg_quality, jpeg_out);
    R.rel(bFinal);
    R.sync();
    if (out_w) *out_w = FWo;
    if (out_h) *out_h = FHo;
    return R.ok;
}
