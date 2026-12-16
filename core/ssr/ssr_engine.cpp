// ssr_engine.cpp - the SSR merge driver (ssr_engine.h): the reference's super_resolution.main, stage for stage.
#include "ssr_engine.h"

#include "../grid_offset.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>

namespace hhsr {
namespace ssr {

namespace {

double now_ms() {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

// a device buffer owned by the run
struct Buf {
    Dev* dev = nullptr;
    void* p = nullptr;
    size_t bytes = 0;
    Buf() = default;
    Buf(const Buf&) = delete;
    Buf& operator=(const Buf&) = delete;
    ~Buf() { reset(); }
    void reset() {
        if (dev && p) dev->release(p);
        p = nullptr;
        bytes = 0;
    }
    bool make(Dev& d, size_t n, const char* what, std::string* why) {
        reset();
        dev = &d;
        p = d.alloc(n, why);
        if (!p) {
            if (why) *why = std::string("device buffer ") + what + " (" + std::to_string((unsigned long long)n) +
                            " B): " + *why;
            return false;
        }
        bytes = n;
        return true;
    }
    template <typename T> T* as() const { return static_cast<T*>(p); }
};

bool fail(std::string* why, const std::string& s) {
    if (why) *why = s;
    return false;
}

// g shifted by (sx, sy) guide px, edges repeated: out(x, y) = g(x + sx, y + sy). Same size, so the flow grid keeps
// its fw x fh tiles; tile t of the shifted grey covers guide columns 8 t + sx .. 8 t + sx + 15.
Plane shift_plane(const Plane& g, int sx, int sy) {
    Plane o(g.w, g.h);
    for (int y = 0; y < g.h; ++y) {
        const int yy = std::min(g.h - 1, std::max(0, y + sy));
        for (int x = 0; x < g.w; ++x) o.at(x, y) = g.at(std::min(g.w - 1, std::max(0, x + sx)), yy);
    }
    return o;
}

}  // namespace

bool run(const Input& in, Dev& dev, const Sink& sink, const Progress& progress, Output& out, std::string* why) {
    const double t_start = now_ms();
    const Meta& m = in.meta;
    const int W = m.w, H = m.h, n = in.frames;
    char line[512];
    auto logf = [&](const char* s) { out.log += s; out.log += '\n'; };
    auto report = [&](const char* what, float f) { if (progress) progress(what, f); };
    if (n < 1) return fail(why, "no frames");
    if (W < 64 || H < 64 || (W & 1) || (H & 1)) return fail(why, "raw size must be even and at least 64 x 64");
    if (in.scale != 1 && in.scale != 2) return fail(why, "scale must be 1 or 2");
    const int flip = cfa_flip(m.cfa);
    if (flip < 0) return fail(why, "unsupported CFA (needs a 2 x 2 Bayer pattern)");
    if (!(m.white > m.black[0] && m.white > m.black[1] && m.white > m.black[2] && m.white > m.black[3]))
        return fail(why, "white level must exceed the black levels");
    if (!in.load) return fail(why, "no frame loader");
    const bool flip_h = flip == 1 || flip == 2, flip_v = flip == 1 || flip == 3;
    const size_t N = (size_t)W * H;
    Meta mr = m;   // the RGGB-flipped frame's description (normalise without a further flip)

    // ---- frames: sensor values, flipped to RGGB, on the device
    std::vector<Buf> dn((size_t)n);
    std::vector<uint16_t> sensor(N);
    auto load = [&](int k) -> bool {
        std::string e;
        if (!in.load(k, sensor.data(), &e)) return fail(why, "frame " + std::to_string(k) + ": " + e);
        if (!dn[(size_t)k].make(dev, N * 2, "frame", why)) return false;
        uint16_t* d = dn[(size_t)k].as<uint16_t>();
        for (int y = 0; y < H; ++y) {
            const uint16_t* s = &sensor[(size_t)(flip_v ? H - 1 - y : y) * W];
            uint16_t* o = d + (size_t)y * W;
            if (flip_h) for (int x = 0; x < W; ++x) o[x] = s[W - 1 - x];
            else std::memcpy(o, s, (size_t)W * 2);
        }
        return true;
    };
    Buf dnl;
    if (!dnl.make(dev, (size_t)4 * 65536 * 4, "DN table", why)) return false;
    dn_table(mr, dnl.as<float>());

    // ---- reference: SNR, parameters, grey pyramid, unblocker, noise LUT
    report("SSR: reference", 0.02f);
    if (!load(0)) return false;
    std::vector<float> norm(N);
    normalise(dn[0].as<uint16_t>(), mr, 0, norm.data());
    out.snr = estimate_snr(norm.data(), W, H, m.alpha, m.beta);
    Resolved r = resolve(out.snr, n);
    out.auto_k_detail = r.sigma_detail;
    out.auto_k_denoise = r.k_denoise;
    if (in.k_detail > 0.0) r.sigma_detail = in.k_detail;     // Input::k_detail / k_denoise (the app's overrides)
    if (in.k_denoise > 0.0) r.k_denoise = in.k_denoise;
    out.params = r;
    Plane gref = grey(norm.data(), W, H);
    Pyramid pref = build_pyramid(gref, r, true);
    std::vector<float> score;
    int ucols = 0, urows = 0;
    unblocker_scores(norm.data(), W, H, m.alpha, m.beta, score, &ucols, &urows);
    const int utile = 16;
    const bool unb_tiles = H / utile > 0 && W / utile > 0;
    double aw[4], bw[4];
    for (int i = 0; i < 4; ++i) {
        aw[i] = m.alpha[i] * m.wb[i];
        bw[i] = m.beta[i] * (m.wb[i] * m.wb[i]);
    }
    Buf lut, unb;
    if (!lut.make(dev, (size_t)kLutRows * kLutPoints * 4 * 4, "noise LUT", why)) return false;
    noise_lut(aw, bw, lut.as<float>());
    if (!unb.make(dev, std::max<size_t>(1, score.size()) * 4, "unblocker", why)) return false;
    if (!score.empty()) std::memcpy(unb.p, score.data(), score.size() * 4);
    std::snprintf(line, sizeof line, "SSR: %d frames %d x %d (CFA flip %d), snr %.4f, tiles %d %d %d %d %d, sigma %.4g "
                  "k_denoise %.4g D_th %.4g D_tr %.4g, device %s", n, W, H, flip, out.snr, r.tiles[0], r.tiles[1],
                  r.tiles[2], r.tiles[3], r.tiles[4], r.sigma_detail, r.k_denoise, r.D_th, r.D_tr, dev.name());
    logf(line);
    if (in.k_detail > 0.0 || in.k_denoise > 0.0) {
        std::snprintf(line, sizeof line, "SSR: kernel overrides: k_detail %.4g (own %.4g), k_denoise %.4g (own %.4g)",
                      r.sigma_detail, out.auto_k_detail, r.k_denoise, out.auto_k_denoise);
        logf(line);
    }

    // ---- uniforms (Python doubles cast to f32, as the reference's dispatch does)
    SsrP P{};
    P.W = W; P.H = H;
    P.gw = W / 2; P.gh = H / 2;
    P.fw = (gref.w - 16) / 8 + 1; P.fh = (gref.h - 16) / 8 + 1;
    P.uw = std::max(1, ucols); P.uh = std::max(1, urows);
    P.dw = std::max(1, P.gw / 2); P.dh = std::max(1, P.gh / 2);
    P.ow = W * in.scale; P.oh = H * in.scale;
    P.soft = 1; P.lut_w = kLutPoints;
    P.noise_off_x = (float)(-0.5 / (kLutPoints - 1)); P.noise_off_y = (float)(-0.5 - 2);
    P.noise_scale_x = (float)((double)(kLutPoints - 1) / kLutPoints); P.noise_scale_y = (float)(1.0 / kLutRows);
    P.flow_off_x = (float)(0.5 * (16 - 8) / gref.w); P.flow_off_y = (float)(0.5 * (16 - 8) / gref.h);
    P.flow_scale_x = (float)((double)gref.w / (8.0 * P.fw)); P.flow_scale_y = (float)((double)gref.h / (8.0 * P.fh));
    P.unb_off_x = 0.f; P.unb_off_y = 0.f;
    P.unb_scale_x = unb_tiles ? (float)((double)W / ((W / utile) * utile)) : 1.f;
    P.unb_scale_y = unb_tiles ? (float)((double)H / ((H / utile) * utile)) : 1.f;
    // the reference's r_offset is the last comparison frame's mask offset; (0, 0) with no comparison frame
    P.r_off_x = n > 1 ? (float)(-1.0 / (4 * P.dw)) : 0.f;
    P.r_off_y = n > 1 ? (float)(-1.0 / (4 * P.dh)) : 0.f;
    P.r_scale_x = 1.f; P.r_scale_y = 1.f;
    const double mscale = 2016.0 / P.gw;   // M_th and the unblocker threshold are calibrated for a 2016 px guide
    P.gvt = 3.f;
    P.rp_x = (float)0.07; P.rp_y = (float)0.35; P.rp_z = (float)(1e-4 * mscale); P.rp_w = 25.f;
    P.r_boost = 6.f; P.unb_motion_th = (float)(1e-4 * mscale);
    P.frame_t = 4.f; P.ref_boost = 2.f;
    P.pp1_x = (float)(r.k_shrink / r.sigma_detail);
    P.pp1_y = (float)(1.0 / (r.k_stretch * r.sigma_detail));
    P.pp1_z = (float)r.D_th;
    P.pp1_w = (float)(1.0 / r.sigma_detail);
    P.pp2_x = (float)(1.0 / (r.sigma_detail * r.k_denoise));
    P.pp2_y = (float)(1.0 / r.D_tr);
    P.k_var_green = 0.25f; P.k_var_rgb = (float)0.0976597;
    P.py0 = 0; P.prows = P.gh;
    if (P.fw < 1 || P.fh < 1) return fail(why, "frame too small for the 16 px alignment grid");

    const size_t NG = (size_t)P.gw * P.gh, ND = (size_t)P.dw * P.dh;
    const size_t NF = (size_t)P.fw * P.fh * 4;
    Buf st, ref_stats, rej, acc;
    if (!st.make(dev, NG * 16, "stats", why) || !ref_stats.make(dev, NG * 16, "reference stats", why) ||
        !rej.make(dev, NG * 4, "rejection", why) || !acc.make(dev, ND * 4, "accumulated rejection", why))
        return false;
    {
        P.is_ref = 1;
        void* b0[] = {dn[0].p, dnl.p, lut.p, st.p};
        void* b1[] = {st.p, ref_stats.p};
        if (!dev.dispatch(Kern::Guide, P.gw, P.gh, P, b0, 4, why) || !dev.dispatch(Kern::Blur, P.gw, P.gh, P, b1, 2, why) ||
            !dev.sync(why))
            return false;
    }
    const double t_ref = now_ms();

    // ---- pass 1: per comparison frame, alignment (CPU) then guide, rejection, dilation (device)
    std::vector<Buf> flowtex((size_t)n), dil((size_t)n);
    std::vector<std::vector<float>> vmin_row((size_t)n), vmax_row((size_t)n);
    // per frame flow-grid origin in uv (Input::grid_offset; else the reference's 4 / gw, 4 / gh for every frame)
    std::vector<float> foff_x((size_t)n, P.flow_off_x), foff_y((size_t)n, P.flow_off_y);
    double ms_align = 0, ms_dev1 = 0;
    if (in.grid_offset) logf("SSR: per-frame grid offset on");
    for (int k = 1; k < n; ++k) {
        report("SSR: aligning", 0.05f + 0.55f * (float)(k - 1) / (float)std::max(1, n - 1));
        if (!load(k)) return false;
        const double ta = now_ms();
        normalise(dn[(size_t)k].as<uint16_t>(), mr, 0, norm.data());
        Plane gk = grey(norm.data(), W, H);
        int sx = 0, sy = 0;
        if (in.grid_offset) {
            int ox = 0, oy = 0;
            rcam_grid_offset_raw(k, ox, oy, 16);   // raw px, even; guide px = half (at most +-4, half the 8 px step)
            sx = ox / 2;
            sy = oy / 2;
        }
        Flow f;
        if (sx != 0 || sy != 0) {
            // both greys shifted by the same amount: the displacement of a tile is unchanged, only the grid moves
            const Pyramid pref_k = build_pyramid(shift_plane(gref, sx, sy), r, true);
            const Pyramid pk = build_pyramid(shift_plane(gk, sx, sy), r, false);
            f = align(pref_k, pk, r);
            foff_x[(size_t)k] = (float)((0.5 * (16 - 8) + sx) / gref.w);
            foff_y[(size_t)k] = (float)((0.5 * (16 - 8) + sy) / gref.h);
        } else {
            const Pyramid pk = build_pyramid(gk, r, false);
            f = align(pref, pk, r);
        }
        if (in.grid_offset) {
            std::snprintf(line, sizeof line, "SSR: frame %d grid offset %+d %+d guide px", k, sx, sy);
            logf(line);
        }
        std::vector<float> tex;
        prepare_flow(f, gref.w, gref.h, tex);
        if (tex.size() != NF) return fail(why, "flow texture size mismatch");
        ms_align += now_ms() - ta;
        if (!flowtex[(size_t)k].make(dev, NF * 4, "flow", why) || !dil[(size_t)k].make(dev, ND * 4, "mask", why))
            return false;
        std::memcpy(flowtex[(size_t)k].p, tex.data(), NF * 4);
        auto& lo = vmin_row[(size_t)k];
        auto& hi = vmax_row[(size_t)k];
        lo.assign((size_t)P.fh, 0.f);
        hi.assign((size_t)P.fh, 0.f);
        bool finite = true;
        for (int y = 0; y < P.fh; ++y) {
            float a = tex[(size_t)y * P.fw * 4 + 1], b = a;
            for (int x = 0; x < P.fw; ++x) {
                const float v = tex[((size_t)y * P.fw + x) * 4 + 1];
                finite = finite && std::isfinite(v);
                a = std::min(a, v);
                b = std::max(b, v);
            }
            lo[(size_t)y] = a;
            hi[(size_t)y] = b;
        }
        if (!finite) return fail(why, "frame " + std::to_string(k) + ": non-finite flow");
        const double td = now_ms();
        SsrP Pk = P;
        Pk.is_ref = 0;
        Pk.flow_off_x = foff_x[(size_t)k];
        Pk.flow_off_y = foff_y[(size_t)k];
        void* b0[] = {dn[(size_t)k].p, dnl.p, lut.p, st.p};
        void* b1[] = {ref_stats.p, st.p, flowtex[(size_t)k].p, lut.p, unb.p, rej.p};
        void* b2[] = {rej.p, dil[(size_t)k].p, acc.p};
        if (!dev.dispatch(Kern::Guide, P.gw, P.gh, Pk, b0, 4, why) ||
            !dev.dispatch(Kern::Reject, P.gw, P.gh, Pk, b1, 6, why) ||
            !dev.dispatch(Kern::Dilate, P.dw, P.dh, Pk, b2, 3, why) || !dev.sync(why))
            return false;
        ms_dev1 += now_ms() - td;
    }
    st.reset();
    ref_stats.reset();
    rej.reset();
    norm.clear();
    norm.shrink_to_fit();
    pref = Pyramid();
    gref = Plane();
    const double t_pass1 = now_ms();

    // ---- pass 2: output bands
    const size_t row_bytes = (size_t)P.ow * 3 * 4;
    const int band = in.band_rows > 0 ? std::min(P.oh, in.band_rows)
                                      : std::max(8, std::min(P.oh, (int)((48u << 20) / (2 * row_bytes))));
    const int nbands = (P.oh + band - 1) / band;
    Buf zero_flow, num, den;
    if (!zero_flow.make(dev, NF * 4, "zero flow", why) || !num.make(dev, row_bytes * band, "numerator", why) ||
        !den.make(dev, row_bytes * band, "denominator", why))
        return false;
    // precision window (guide rows) of frame k for output rows [y0, y1)
    auto window = [&](int k, int y0, int y1, int* wy0, int* wy1) {
        const double v0 = (y0 + 0.5) / P.oh, v1 = (y1 - 0.5) / P.oh;
        double lo = 0, hi = 0;
        if (k > 0) {
            int f0 = (int)std::floor((v0 - foff_y[(size_t)k]) * P.flow_scale_y * P.fh) - 1;
            int f1 = (int)std::floor((v1 - foff_y[(size_t)k]) * P.flow_scale_y * P.fh) + 1;
            f0 = std::min(P.fh - 1, std::max(0, f0));
            f1 = std::min(P.fh - 1, std::max(0, f1));
            lo = vmin_row[(size_t)k][(size_t)f0];
            hi = vmax_row[(size_t)k][(size_t)f0];
            for (int f = f0; f <= f1; ++f) {
                lo = std::min(lo, (double)vmin_row[(size_t)k][(size_t)f]);
                hi = std::max(hi, (double)vmax_row[(size_t)k][(size_t)f]);
            }
        }
        const double a = std::floor((v0 + lo) * P.gh - 0.5) - 2, b = std::floor((v1 + hi) * P.gh - 0.5) + 3;
        *wy0 = (int)std::min<double>(P.gh - 1, std::max<double>(0, a));
        *wy1 = (int)std::min<double>(P.gh - 1, std::max<double>(0, b));
    };
    int max_rows = 1;
    for (int bi = 0; bi < nbands; ++bi) {
        const int y0 = bi * band, y1 = std::min(P.oh, y0 + band);
        for (int k = 0; k < n; ++k) {
            int a, b;
            window(k, y0, y1, &a, &b);
            max_rows = std::max(max_rows, b - a + 1);
        }
    }
    Buf prec;
    if (!prec.make(dev, (size_t)max_rows * P.gw * 16, "precision window", why)) return false;
    std::vector<float> rows((size_t)band * P.ow * 3);
    double ms_dev2 = 0, ms_out = 0;
    for (int step = 0; step < nbands; ++step) {
        report("SSR: merging", 0.6f + 0.4f * (float)step / (float)nbands);
        const int bi = flip_v ? nbands - 1 - step : step;   // sensor orientation, top to bottom
        const int y0 = bi * band, y1 = std::min(P.oh, y0 + band), cnt = y1 - y0;
        std::memset(num.p, 0, row_bytes * cnt);
        std::memset(den.p, 0, row_bytes * cnt);
        const double td = now_ms();
        // the reference's order: comparison frames 1 .. n - 1, then the reference
        for (int j = 1; j <= n; ++j) {
            const int k = j < n ? j : 0;
            int a, b;
            window(k, y0, y1, &a, &b);
            SsrP Q = P;
            Q.is_ref = k == 0 ? 1 : 0;
            Q.flow_off_x = foff_x[(size_t)k];
            Q.flow_off_y = foff_y[(size_t)k];
            Q.py0 = a;
            Q.prows = b - a + 1;
            Q.band_y0 = y0;
            void* bp[] = {dn[(size_t)k].p, dnl.p, lut.p, prec.p};
            void* bf[] = {dn[(size_t)k].p, dnl.p, k ? flowtex[(size_t)k].p : zero_flow.p, prec.p,
                          k ? dil[(size_t)k].p : acc.p, acc.p, num.p, den.p};
            if (!dev.dispatch(Kern::Precision, P.gw, Q.prows, Q, bp, 4, why) ||
                !dev.dispatch(Kern::Fusion, P.ow, cnt, Q, bf, 8, why))
                return false;
        }
        if (!dev.sync(why)) return false;
        ms_dev2 += now_ms() - td;
        const double to = now_ms();
        const float* nu = num.as<float>();
        const float* de = den.as<float>();
        for (int i = 0; i < cnt; ++i) {
            const int y = flip_v ? y1 - 1 - i : y0 + i;   // RGGB-domain row of sensor row (sensor_y0 + i)
            const float* nr = nu + (size_t)(y - y0) * P.ow * 3;
            const float* dr = de + (size_t)(y - y0) * P.ow * 3;
            float* o = &rows[(size_t)i * P.ow * 3];
            for (int x = 0; x < P.ow; ++x) {
                const int sx = flip_h ? P.ow - 1 - x : x;
                for (int c = 0; c < 3; ++c) o[(size_t)x * 3 + c] = nr[(size_t)sx * 3 + c] / dr[(size_t)sx * 3 + c];
            }
        }
        const int sensor_y0 = flip_v ? P.oh - y1 : y0;
        std::string e;
        if (!sink(rows.data(), sensor_y0, cnt, &e)) return fail(why, "output: " + e);
        ms_out += now_ms() - to;
    }
    // accumulated rejection, sensor orientation
    out.w = P.ow;
    out.h = P.oh;
    out.mw = P.dw;
    out.mh = P.dh;
    out.acc.assign(ND, 0.f);
    {
        const float* a = acc.as<float>();
        for (int y = 0; y < P.dh; ++y)
            for (int x = 0; x < P.dw; ++x)
                out.acc[(size_t)y * P.dw + x] =
                    a[(size_t)(flip_v ? P.dh - 1 - y : y) * P.dw + (flip_h ? P.dw - 1 - x : x)];
    }
    std::snprintf(line, sizeof line, "SSR: output %d x %d in %d bands of %d rows (precision window <= %d guide rows); "
                  "ms: reference %.0f, align %.0f, device pass 1 %.0f, device pass 2 %.0f, output %.0f, total %.0f",
                  P.ow, P.oh, nbands, band, max_rows, t_ref - t_start, ms_align, ms_dev1, ms_dev2, ms_out,
                  now_ms() - t_start);
    logf(line);
    (void)t_pass1;
    report("SSR: done", 1.f);
    return true;
}

}  // namespace ssr
}  // namespace hhsr
