// test_wr84 - bit-identity and comparison harness of the Wronski merge on GCam 8.4 (core/gcam84/wronski).
// Runs the app's SABRE 8.4 engine (PC mirror: ShimDevice84) on a burst; at the engine's on_debug hook (every merge input
// after GCam's alignment + robustness, before the merge) it runs, on those exact inputs:
//   (1) the module's CPU passes (wr84_merge.cpp, the C++ branch of wr84_shared.h),
//   (2) the module's Metal kernels through msl_shim (wr84_shim_*), band by band through wr84::merge_band,
//   (3) the ORIGINAL 88759c3 code (ref_88759c3.cpp: estimate_kernels, tune_config_snr + its Monte Carlo noise std,
//       accumulate_comp, accumulate_ref, the num / den normalisation) with GCam's flow as 88759c3 FlowField and GCam's
//       mask as 88759c3 R,
// and compares them bit for bit: SNR / D_th / D_tr, every frame's kernel covariance, num / den of the whole merge, the
// normalised texture (CPU vs shim). Scale 1: 88759c3's own fetch paths are fed the per-pixel GCam flow (dense FlowField,
// one vector per raw pixel = per output pixel) and the per-pixel GCam weight (raw-resolution R). Scale 2 (--x2-bands):
// the module core vs 88759c3 accumulate_comp's tile-flow + merge-res Mask8 path (each output pixel's vector and weight
// chosen by 88759c3's own seam rule) on sample bands, and the full GCam-fetch path CPU vs shim at scale 2.
// After the engine finishes, GCam's resolve (parameters rebuilt from the run and checked by resolving the SABRE
// normalised texture back to the engine's own output) turns the Wronski texture into the u16 output; --pipe streams
// the SABRE and Wronski images + both self-merges (reference frame only) to stdout for compare_wr84.py.
// usage: test_wr84 --burst DIR --lib libgcastartup.so --alu sabre84_alu.bin [--x2-bands Y0,Y1,..] [--pipe] [--no-ref88]
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <io.h>
#include <string>
#include <thread>
#include <vector>

#include "../../core/gcam84/sabre/cpu/resolve84.h"
#include "../../core/gcam84/sabre/sabre84_engine.h"
#include "../../core/gcam84/wronski/wr84_merge.h"
#include "../gcam84_sabre/shim_device.h"
#include "ref_88759c3.h"
#include "wr84_shim_device.h"

namespace {

double now_s() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
uint32_t bits(float f) { uint32_t u; std::memcpy(&u, &f, 4); return u; }

struct Cmp {
    std::string name;
    unsigned long long n = 0, diff = 0;
    double maxabs = 0;
    std::string first;
    explicit Cmp(const std::string &s) : name(s) {}
    void f(float a, float b, size_t at) {
        ++n;
        if (bits(a) == bits(b)) return;
        if (diff++ == 0) {
            char t[160];
            std::snprintf(t, sizeof t, " first at %zu: %.9g vs %.9g", at, (double)a, (double)b);
            first = t;
        }
        const double d = std::fabs((double)a - (double)b);
        if (d > maxabs || std::isnan(d)) maxabs = std::isnan(d) ? INFINITY : d;
    }
    void u(unsigned a, unsigned b, size_t at) {
        ++n;
        if (a == b) return;
        if (diff++ == 0) first = " first at " + std::to_string(at) + ": " + std::to_string(a) + " vs " + std::to_string(b);
        maxabs = std::max(maxabs, std::fabs((double)a - (double)b));
    }
    bool report() const {
        std::fprintf(stderr, "  %-58s %12llu values  %s", name.c_str(), n, diff ? "DIFFER" : "BIT-IDENTICAL");
        if (diff) std::fprintf(stderr, " (%llu differ, max |d| %.3g%s)", diff, maxabs, first.c_str());
        std::fprintf(stderr, "\n");
        return diff == 0;
    }
};
bool g_all_ok = true;
void rep(const Cmp &c) { if (!c.report()) g_all_ok = false; }

// gpu::frag_tc (sabre84_engine.cpp tc_table), for the 2x grid of the scale-2 test
float rtz_f(double v) {
    float r = (float)v;
    if (std::fabs((double)r) > std::fabs(v)) r = std::nextafter(r, 0.0f);
    return r;
}
float frag_tc(int x, int n) {
    const double a = (double)rtz_f(1.0 / (2.0 * (double)n));
    float i = rtz_f(((double)(x & ~1) + 0.5) * a);
    if (x & 1) i = rtz_f((double)i + a);
    return i * 2.0f;
}
std::vector<float> tc_table(int n) {
    std::vector<float> t((size_t)n);
    for (int x = 0; x < n; ++x) t[(size_t)x] = frag_tc(x, n);
    return t;
}
wr84::SbBuf84 B(const void *p, size_t bytes) {
    wr84::SbBuf84 b;
    b.cpu = (void *)p;
    b.handle = (void *)p;
    b.bytes = bytes;
    return b;
}
int bayer_from_mp(const Sb84MergeP &p) {
    if (p.type_off_x == 1 && p.type_off_y == 1) return 1;
    if (p.type_off_x == 0 && p.type_off_y == 1) return 3;
    if (p.type_off_x == 1 && p.type_off_y == 0) return 4;
    return 2;
}
void site_of_bayer(int bayer, int site[4]) {   // shot84.cpp setup_shot84
    switch (bayer) {
    case 2: site[0] = 3; site[1] = 2; site[2] = 1; site[3] = 0; break;
    case 3: site[0] = 1; site[1] = 0; site[2] = 3; site[3] = 2; break;
    case 4: site[0] = 2; site[1] = 3; site[2] = 0; site[3] = 1; break;
    default: site[0] = 0; site[1] = 1; site[2] = 2; site[3] = 3; break;
    }
}
void write_rec(const char *name, int w, int h, int c, int elem, const void *data) {   // --pipe record
    const size_t n = (size_t)w * h * c * elem;
    char hdr[64] = {0};
    std::snprintf(hdr, sizeof hdr, "%s", name);
    int dims[4] = {w, h, c, elem};
    std::fwrite(hdr, 1, 64, stdout);
    std::fwrite(dims, 4, 4, stdout);
    std::fwrite(data, 1, n, stdout);
}

struct State {
    std::vector<int> x2_bands;
    bool ref88 = true;
    float noise_s = 0, noise_o = 0;
    // outputs of the hook
    int OW = 0, OH = 0, NF = 0;
    std::vector<uint16_t> wr_norm, wr_self_norm, sb_self_norm;
    wr84::Derived d;
    double t_cov = 0, t_merge = 0, t_norm = 0;
};
State S;
bool g_prealign = false;
wr84::Params g_prm;
std::string g_mode = "1x";

void hook(const sabre84::DebugView84 &v) {
    const int NF = v.NF, W = v.W, H = v.H, OW = v.OW, OH = v.OH;
    const int scale = OW / W;
    S.OW = OW; S.OH = OH; S.NF = NF;
    std::fprintf(stderr, "on_debug: %d frames, raw %dx%d, guide %dx%d, quarter %dx%d, out %dx%d (scale %d)\n", NF, W, H, v.GW, v.GH,
                 v.QW, v.QH, OW, OH, scale);
    // ---------------------------------------------------------------- setup
    wr84::ShotIn in;
    in.W = W; in.H = H; in.OW = OW; in.OH = OH; in.scale = scale;
    in.bayer = bayer_from_mp(v.mp[0]);
    in.tw = v.mp[0].tw; in.th = v.mp[0].th; in.QW = v.QW; in.QH = v.QH;
    in.noise_s = S.noise_s; in.noise_o = S.noise_o;
    site_of_bayer(in.bayer, in.site);
    for (int k = 0; k < NF; ++k) {
        std::array<float, 4> g, b, f;
        for (int i = 0; i < 4; ++i) { g[(size_t)i] = v.mp[(size_t)k].gains[i]; b[(size_t)i] = v.mp[(size_t)k].blt[i]; f[(size_t)i] = v.mp[(size_t)k].fso[i]; }
        in.gains.push_back(g); in.blt.push_back(b); in.fso.push_back(f);
        std::array<float, 6> pr;
        for (int i = 0; i < 6; ++i) pr[(size_t)i] = v.mp[(size_t)k].pre[i];
        in.pre.push_back(pr);
        in.pre_on.push_back(v.mp[(size_t)k].pre_on);
    }
    in.a_scale = v.np.a_scale; in.a_bias = v.np.a_bias;
    const wr84::Params prm = g_prm;   // the toggle's defaults (user values) unless --k
    wr84::Setup su;
    std::string why;
    double t0 = now_s();
    if (!wr84::make_setup(in, prm, v.raw[0], su, &why)) { std::fprintf(stderr, "make_setup: %s\n", why.c_str()); std::exit(2); }
    S.d = su.d;
    std::fprintf(stderr, "setup %.2f s: bayer %d, GAT alpha %.9g beta %.9g, brightness %.9g sigma %.9g SNR %.9g -> D_th %.9g D_tr %.9g; "
                 "k_detail %.3g k_denoise %.3g k_stretch %.3g k_shrink %.3g\n", now_s() - t0, in.bayer, (double)su.d.alpha,
                 (double)su.d.beta, (double)su.d.brightness, (double)su.d.sigma, (double)su.d.snr, (double)su.d.D_th,
                 (double)su.d.D_tr, (double)prm.k_detail, (double)prm.k_denoise, (double)prm.k_stretch, (double)prm.k_shrink);
    const size_t npx = (size_t)W * H;
    auto normalised = [&](int k, std::vector<float> &img) {   // the merge's input plane of frame k (88759c3 Image)
        img.resize(npx);
        const Wr84MergeP &P = su.merge[(size_t)k];
        for (int y = 0; y < H; ++y)
            for (int x = 0; x < W; ++x) {
                const int s = (y & 1) * 2 + (x & 1);
                img[(size_t)y * W + x] = wr84_val(v.raw[(size_t)k], W, y, x, P.gs[s], P.bs[s]);
            }
    };
    ref88::Shot rs;
    rs.W = W; rs.H = H; rs.scale = scale;
    for (int i = 0; i < 4; ++i) rs.cfa[i] = su.merge[0].ch[i];
    for (int c = 0; c < 3; ++c) { rs.alpha_dng[c] = S.noise_s; rs.beta_dng[c] = S.noise_o; }
    rs.k_detail = prm.k_detail; rs.k_denoise = prm.k_denoise; rs.k_stretch = prm.k_stretch; rs.k_shrink = prm.k_shrink;
    rs.D_th = su.d.D_th; rs.D_tr = su.d.D_tr; rs.selection = prm.selection;
    std::vector<float> img;
    if (S.ref88) {   // 88759c3 tune_config_snr on the normalised reference
        normalised(0, img);
        float kd, kn, dth, dtr, br;
        t0 = now_s();
        ref88::tune_snr(rs, img.data(), kd, kn, dth, dtr, br);
        std::fprintf(stderr, "88759c3 tune_config_snr %.2f s: brightness %.9g D_th %.9g D_tr %.9g (its own k_detail %.9g k_denoise %.9g "
                     "-- not used: the toggle's k are fixed)\n", now_s() - t0, (double)br, (double)dth, (double)dtr, (double)kd, (double)kn);
        Cmp c("SNR tuning: brightness, D_th, D_tr vs 88759c3");
        c.f(su.d.brightness, br, 0); c.f(su.d.D_th, dth, 1); c.f(su.d.D_tr, dtr, 2);
        rep(c);
    }
    // ---------------------------------------------------------------- kernel covariance
    const int GW = W / 2, GH = H / 2;
    const size_t ncov = (size_t)GW * GH * 3;
    std::vector<std::vector<float>> cov((size_t)NF);
    auto shim = wr84::make_shim_device();
    {
        Cmp c_shim("covariance: CPU vs Metal-via-shim (all frames)"), c_ref("covariance: CPU vs 88759c3 estimate_kernels (all frames)");
        std::vector<float> cs(ncov), c4;
        for (int k = 0; k < NF; ++k) {
            cov[(size_t)k].assign(ncov, 0.f);
            t0 = now_s();
            wr84::cov_cpu(su.cov[(size_t)k], v.raw[(size_t)k], cov[(size_t)k].data());
            S.t_cov += now_s() - t0;
            std::fill(cs.begin(), cs.end(), 0.f);
            shim->cov(su.cov[(size_t)k], B(v.raw[(size_t)k], npx * 2), B(cs.data(), ncov * 4));
            for (size_t i = 0; i < ncov; ++i) c_shim.f(cov[(size_t)k][i], cs[i], i);
            if (S.ref88) {
                normalised(k, img);
                int gw = 0, gh = 0;
                ref88::estimate_kernels(rs, img.data(), c4, gw, gh);
                if (gw != GW || gh != GH) { std::fprintf(stderr, "88759c3 covariance size %dx%d\n", gw, gh); std::exit(2); }
                for (size_t i = 0; i < (size_t)GW * GH; ++i) {
                    c_ref.f(cov[(size_t)k][i * 3], c4[i * 4], i * 3);
                    c_ref.f(cov[(size_t)k][i * 3 + 1], c4[i * 4 + 1], i * 3 + 1);
                    c_ref.f(cov[(size_t)k][i * 3 + 2], c4[i * 4 + 3], i * 3 + 2);
                }
            }
        }
        rep(c_shim);
        if (S.ref88) rep(c_ref);
    }
    std::vector<wr84::SbBuf84> braw, bcov, bflow, bdil;
    for (int k = 0; k < NF; ++k) {
        braw.push_back(B(v.raw[(size_t)k], npx * 2));
        bcov.push_back(B(cov[(size_t)k].data(), ncov * 4));
        bflow.push_back(B(k ? v.flow[(size_t)k] : nullptr, (size_t)in.tw * in.th * 8));
        bdil.push_back(B(k ? v.dil[(size_t)k] : nullptr, (size_t)v.QW * v.QH));
    }
    const wr84::SbBuf84 balu = B(v.alu, 16), baccum = B(v.accum, (size_t)v.QW * v.QH);
    const size_t opx = (size_t)OW * OH;
    // ---------------------------------------------------------------- the whole merge, CPU (one band = the frame)
    std::vector<float> nd(opx * 6, 0.f);
    t0 = now_s();
    for (int k = 1; k < NF; ++k) {
        Wr84MergeP P = su.merge[(size_t)k];
        P.y0 = 0; P.rows = OH;
        wr84::comp_band_cpu(P, v.alu, v.raw[(size_t)k], cov[(size_t)k].data(), v.flow[(size_t)k], v.dil[(size_t)k], v.tox, v.toy, nd.data());
    }
    {
        Wr84MergeP P = su.merge[0];
        P.y0 = 0; P.rows = OH;
        wr84::ref_band_cpu(P, v.raw[0], cov[0].data(), nd.data());
    }
    S.t_merge = now_s() - t0;
    if (S.ref88 && scale == 1) {   // 88759c3 accumulate_comp (dense GCam flow, raw-res GCam R) + accumulate_ref
        std::vector<float> num(opx * 3, 0.f), den(opx * 3, 0.f), dense(npx * 2), rob(npx), c4((size_t)GW * GH * 4);
        auto to_c4 = [&](int k) {
            for (size_t i = 0; i < (size_t)GW * GH; ++i) {
                c4[i * 4] = cov[(size_t)k][i * 3]; c4[i * 4 + 1] = cov[(size_t)k][i * 3 + 1];
                c4[i * 4 + 2] = cov[(size_t)k][i * 3 + 1]; c4[i * 4 + 3] = cov[(size_t)k][i * 3 + 2];
            }
        };
        t0 = now_s();
        for (int k = 1; k < NF; ++k) {
            normalised(k, img);
            to_c4(k);   // = 88759c3's own covariance (checked above)
            const Wr84MergeP &P = su.merge[(size_t)k];
            for (int y = 0; y < H; ++y)
                for (int x = 0; x < W; ++x) {
                    float fx, fy, r;
                    wr84_gcam_fetch(v.alu, P, v.flow[(size_t)k], v.dil[(size_t)k], v.tox[x], v.toy[y], fx, fy, r);
                    dense[((size_t)y * W + x) * 2] = fx;
                    dense[((size_t)y * W + x) * 2 + 1] = fy;
                    rob[(size_t)y * W + x] = r;
                }
            ref88::Flow fl;
            fl.dense = dense.data(); fl.dense_w = W; fl.dense_h = H; fl.tile_size = 16;
            ref88::comp_band(rs, img.data(), c4.data(), GW, GH, fl, rob.data(), nullptr, OW, OH, 0, OH, num.data(), den.data());
        }
        normalised(0, img);
        to_c4(0);
        ref88::ref_band(rs, img.data(), c4.data(), GW, GH, OW, 0, OH, num.data(), den.data());
        std::fprintf(stderr, "88759c3 merge (CPU, %d frames) %.1f s\n", NF, now_s() - t0);
        Cmp c("merge num + den (whole image): module CPU vs 88759c3");
        for (size_t p = 0; p < opx; ++p)
            for (int ch = 0; ch < 3; ++ch) {
                c.f(nd[p * 6 + ch], num[p * 3 + ch], p * 6 + ch);
                c.f(nd[p * 6 + 3 + ch], den[p * 3 + ch], p * 6 + 3 + ch);
            }
        rep(c);
        std::vector<float> rgb(opx * 3);
        ref88::normalise(num.data(), den.data(), opx, rgb.data());
        Cmp cn("normalised colour (before fp16 export): module vs 88759c3");
        for (size_t p = 0; p < opx; ++p)
            for (int ch = 0; ch < 3; ++ch) {
                const float d = nd[p * 6 + 3 + ch];
                cn.f((d > 0.f) ? nd[p * 6 + ch] / d : 0.f, rgb[p * 3 + ch], p * 3 + ch);
            }
        rep(cn);
    }
    // ---------------------------------------------------------------- normalise (CPU) + the banded shim run
    S.wr_norm.assign(opx * 4, 0);
    t0 = now_s();
    {
        Wr84NormP N = su.norm;
        N.y0 = 0; N.rows = OH;
        wr84::norm_band_cpu(N, v.alu, v.accum, v.tox, v.toy, nd.data(), S.wr_norm.data());
    }
    S.t_norm = now_s() - t0;
    {
        Cmp c_nd("num + den per band: Metal-via-shim (merge_band) vs CPU"), c_n("normalised RGBA16F: Metal-via-shim vs CPU");
        const int BR = 256;
        std::vector<float> ndb((size_t)OW * BR * 6);
        std::vector<uint16_t> nb((size_t)OW * BR * 4);
        for (int y0 = 0; y0 < OH; y0 += BR) {
            const int rows = std::min(BR, OH - y0);
            if (!wr84::merge_band(*shim, su, y0, rows, balu, braw, bcov, bflow, bdil, baccum, B(v.tox, OW * 4), B(v.toy, OH * 4),
                                  B(ndb.data(), ndb.size() * 4), B(nb.data(), nb.size() * 2), &why)) {
                std::fprintf(stderr, "merge_band: %s\n", why.c_str());
                std::exit(2);
            }
            for (size_t i = 0; i < (size_t)OW * rows * 6; ++i) c_nd.f(ndb[i], nd[(size_t)y0 * OW * 6 + i], (size_t)y0 * OW * 6 + i);
            for (size_t i = 0; i < (size_t)OW * rows * 4; ++i) c_n.u(nb[i], S.wr_norm[(size_t)y0 * OW * 4 + i], (size_t)y0 * OW * 4 + i);
        }
        rep(c_nd);
        rep(c_n);
    }
    {   // empty-output statistics of the Wronski merge (the engine's guard needs a Wronski form)
        size_t zero_den[3] = {0, 0, 0}, any_zero = 0;
        for (size_t p = 0; p < opx; ++p) {
            bool z = false;
            for (int ch = 0; ch < 3; ++ch) if (!(nd[p * 6 + 3 + ch] > 0.f)) { ++zero_den[ch]; z = true; }
            any_zero += z;
        }
        std::fprintf(stderr, "Wronski den == 0: R %zu G %zu B %zu (pixels with any channel 0: %zu of %zu)\n", zero_den[0], zero_den[1],
                     zero_den[2], any_zero, opx);
    }
    // ---------------------------------------------------------------- self-merges (reference frame only), for the shift metric
    {
        std::fill(nd.begin(), nd.end(), 0.f);
        Wr84MergeP P = su.merge[0];
        P.y0 = 0; P.rows = OH;
        wr84::ref_band_cpu(P, v.raw[0], cov[0].data(), nd.data());
        S.wr_self_norm.assign(opx * 4, 0);
        Wr84NormP N = su.norm;
        N.y0 = 0; N.rows = OH;
        wr84::norm_band_cpu(N, v.alu, v.accum, v.tox, v.toy, nd.data(), S.wr_self_norm.data());
        // SABRE: the base frame's merge pass alone + its normalise
        S.sb_self_norm.assign(opx * 4, 0);
        const sb84_u16 *raw0 = v.raw[0];
        const sb84_u32 *cov0 = (const sb84_u32 *)v.cov[0];
        std::vector<std::thread> th;
        const int nt = (int)std::max(1u, std::thread::hardware_concurrency());
        for (int t = 0; t < nt; ++t)
            th.emplace_back([&, t] {
                for (int y = t; y < OH; y += nt)
                    for (int x = 0; x < OW; ++x) {
                        sb84_u32 a6[6] = {0, 0, 0, 0, 0, 0}, o4[4];
                        sb84_merge_pixel(v.alu, v.mp[0], raw0, cov0, v.accum, nullptr, v.tox[x], v.toy[y], a6);
                        sb84_norm_pixel(v.alu, v.np, v.accum, v.tox[x], v.toy[y], a6, o4);
                        for (int c = 0; c < 4; ++c) S.sb_self_norm[((size_t)y * OW + x) * 4 + c] = (uint16_t)o4[c];
                    }
            });
        for (auto &x : th) x.join();
    }
    std::vector<float>().swap(nd);
    // ---------------------------------------------------------------- scale 2 on sample bands
    if (!S.x2_bands.empty()) {
        const int OW2 = 2 * W, OH2 = 2 * H;
        wr84::ShotIn in2 = in;
        in2.scale = 2; in2.OW = OW2; in2.OH = OH2;
        wr84::Setup s2;
        if (!wr84::make_setup(in2, prm, v.raw[0], s2, &why)) { std::fprintf(stderr, "make_setup 2x: %s\n", why.c_str()); std::exit(2); }
        const std::vector<float> tox2 = tc_table(OW2), toy2 = tc_table(OH2);
        // (a) full GCam-fetch path at scale 2: CPU vs shim
        Cmp c2("scale 2, GCam fetch: num + den + RGBA16F, shim vs CPU");
        // (b) the core vs 88759c3 accumulate_comp tile flow + Mask8 (merge-res) path
        Cmp c3("scale 2, tile flow + Mask8 R: module core vs 88759c3");
        const int ts = 16, nx = (W + ts - 1) / ts, ny = (H + ts - 1) / ts;
        std::vector<std::vector<float>> tiles((size_t)NF);
        for (int k = 1; k < NF; ++k) {   // the tile field: GCam's vector at each tile centre
            tiles[(size_t)k].resize((size_t)nx * ny * 2);
            for (int ty = 0; ty < ny; ++ty)
                for (int tx = 0; tx < nx; ++tx) {
                    const int x = std::min(W - 1, tx * ts + ts / 2), y = std::min(H - 1, ty * ts + ts / 2);
                    float fx, fy, r;
                    wr84_gcam_fetch(v.alu, su.merge[(size_t)k], v.flow[(size_t)k], v.dil[(size_t)k], v.tox[x], v.toy[y], fx, fy, r);
                    tiles[(size_t)k][((size_t)ty * nx + tx) * 2] = fx;
                    tiles[(size_t)k][((size_t)ty * nx + tx) * 2 + 1] = fy;
                }
        }
        std::vector<uint8_t> m8((size_t)OW2 * OH2);
        std::vector<float> c4((size_t)GW * GH * 4);
        rs.scale = 2;
        for (int y0 : S.x2_bands) {
            const int rows = std::min(256, OH2 - y0);
            if (rows <= 0) continue;
            const size_t bn = (size_t)OW2 * rows;
            std::vector<float> a(bn * 6, 0.f), b(bn * 6, 0.f);
            std::vector<uint16_t> na(bn * 4), nb(bn * 4);
            for (int k = 1; k < NF; ++k) {
                Wr84MergeP P = s2.merge[(size_t)k];
                P.y0 = y0; P.rows = rows;
                wr84::comp_band_cpu(P, v.alu, v.raw[(size_t)k], cov[(size_t)k].data(), v.flow[(size_t)k], v.dil[(size_t)k], tox2.data(),
                                    toy2.data(), a.data());
            }
            {
                Wr84MergeP P = s2.merge[0];
                P.y0 = y0; P.rows = rows;
                wr84::ref_band_cpu(P, v.raw[0], cov[0].data(), a.data());
                Wr84NormP N = s2.norm;
                N.y0 = y0; N.rows = rows;
                wr84::norm_band_cpu(N, v.alu, v.accum, tox2.data(), toy2.data(), a.data(), na.data());
            }
            if (!wr84::merge_band(*shim, s2, y0, rows, balu, braw, bcov, bflow, bdil, baccum, B(tox2.data(), OW2 * 4),
                                  B(toy2.data(), OH2 * 4), B(b.data(), b.size() * 4), B(nb.data(), nb.size() * 2), &why)) {
                std::fprintf(stderr, "merge_band 2x: %s\n", why.c_str());
                std::exit(2);
            }
            for (size_t i = 0; i < bn * 6; ++i) c2.f(b[i], a[i], i);
            for (size_t i = 0; i < bn * 4; ++i) c2.u(nb[i], na[i], i);
            if (!S.ref88) continue;
            std::vector<float> m(bn * 6, 0.f), num(bn * 3, 0.f), den(bn * 3, 0.f);
            for (int k = 1; k < NF; ++k) {
                // Mask8: GCam's weight of each 2x output pixel, quantised as 88759c3's merge-res mask (rows of this band)
                for (int y = y0; y < y0 + rows; ++y)
                    for (int x = 0; x < OW2; ++x)
                        m8[(size_t)y * OW2 + x] = (uint8_t)std::lround(
                            255.0f * sb84_sample_u8(v.alu, v.dil[(size_t)k], v.QW, v.QH, tox2[(size_t)x], toy2[(size_t)y]));
                const Wr84MergeP &P = s2.merge[(size_t)k];
                for (int r = 0; r < rows; ++r) {
                    const int hr_i = y0 + r;
                    // 88759c3 seam_tile for the Mask8 path: raw = (hr + 0.5) / scale - 0.5, tile = floor(raw / ts) clamped
                    const float rawy = ((float)hr_i + 0.5f) / 2.0f - 0.5f;
                    const int py = std::min(ny - 1, std::max(0, (int)std::floor(rawy / (float)ts)));
                    for (int x = 0; x < OW2; ++x) {
                        const float rawx = ((float)x + 0.5f) / 2.0f - 0.5f;
                        const int px = std::min(nx - 1, std::max(0, (int)std::floor(rawx / (float)ts)));
                        const float fx = tiles[(size_t)k][((size_t)py * nx + px) * 2], fy = tiles[(size_t)k][((size_t)py * nx + px) * 2 + 1];
                        const float rr = (float)m8[(size_t)hr_i * OW2 + x] * (1.f / 255.f);
                        wr84_comp_core(v.raw[(size_t)k], cov[(size_t)k].data(), P, hr_i, x, fx, fy, rr, &m[((size_t)r * OW2 + x) * 6]);
                    }
                }
                normalised(k, img);
                for (size_t i = 0; i < (size_t)GW * GH; ++i) {
                    c4[i * 4] = cov[(size_t)k][i * 3]; c4[i * 4 + 1] = cov[(size_t)k][i * 3 + 1];
                    c4[i * 4 + 2] = cov[(size_t)k][i * 3 + 1]; c4[i * 4 + 3] = cov[(size_t)k][i * 3 + 2];
                }
                ref88::Flow fl;
                fl.nx = nx; fl.ny = ny; fl.tile_size = ts; fl.tile = tiles[(size_t)k].data();
                ref88::comp_band(rs, img.data(), c4.data(), GW, GH, fl, nullptr, m8.data(), OW2, OH2, y0, rows, num.data(), den.data());
            }
            {
                Wr84MergeP P = s2.merge[0];
                for (int r = 0; r < rows; ++r)
                    for (int x = 0; x < OW2; ++x) wr84_ref_pixel(v.raw[0], cov[0].data(), P, y0 + r, x, &m[((size_t)r * OW2 + x) * 6]);
                normalised(0, img);
                for (size_t i = 0; i < (size_t)GW * GH; ++i) {
                    c4[i * 4] = cov[0][i * 3]; c4[i * 4 + 1] = cov[0][i * 3 + 1]; c4[i * 4 + 2] = cov[0][i * 3 + 1]; c4[i * 4 + 3] = cov[0][i * 3 + 2];
                }
                ref88::ref_band(rs, img.data(), c4.data(), GW, GH, OW2, y0, rows, num.data(), den.data());
            }
            for (size_t p = 0; p < bn; ++p)
                for (int ch = 0; ch < 3; ++ch) {
                    c3.f(m[p * 6 + ch], num[p * 3 + ch], p * 6 + ch);
                    c3.f(m[p * 6 + 3 + ch], den[p * 3 + ch], p * 6 + 3 + ch);
                }
            std::fprintf(stderr, "scale 2 band %d (+%d rows) done\n", y0, rows);
        }
        rep(c2);
        if (S.ref88) rep(c3);
    }
}

}  // namespace

int main(int argc, char **argv) {
    std::string burst, lib, alu;
    bool pipe = false;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        auto nx = [&]() { return i + 1 < argc ? std::string(argv[++i]) : std::string(); };
        if (a == "--burst") burst = nx();
        else if (a == "--lib") lib = nx();
        else if (a == "--alu") alu = nx();
        else if (a == "--pipe") pipe = true;
        else if (a == "--no-ref88") S.ref88 = false;
        else if (a == "--prealign") g_prealign = true;
        else if (a == "--k") {   // k_detail,k_denoise,k_stretch,k_shrink
            const std::string l = nx();
            std::sscanf(l.c_str(), "%f,%f,%f,%f", &g_prm.k_detail, &g_prm.k_denoise, &g_prm.k_stretch, &g_prm.k_shrink);
        }
        else if (a == "--mode") g_mode = nx();
        else if (a == "--x2-bands") {
            const std::string l = nx();
            size_t p = 0;
            while (p < l.size()) {
                const size_t q = l.find(',', p);
                S.x2_bands.push_back(std::atoi(l.substr(p, q == std::string::npos ? std::string::npos : q - p).c_str()));
                if (q == std::string::npos) break;
                p = q + 1;
            }
        } else { std::fprintf(stderr, "unknown argument %s\n", a.c_str()); return 1; }
    }
    if (burst.empty() || lib.empty() || alu.empty()) { std::fprintf(stderr, "usage: test_wr84 --burst DIR --lib LIB --alu ALU [--x2-bands ..] [--pipe]\n"); return 1; }
    std::vector<sabre84::RawFrame> frames;
    std::vector<std::string> files;
    std::string why;
    if (!sabre84::read_burst_dir(burst, 8, frames, files, &why)) { std::fprintf(stderr, "%s\n", why.c_str()); return 1; }
    sabre84::EngineOptions opt;
    opt.lib_path = lib;
    opt.alu_path = alu;
    opt.mode = g_mode == "zoom2x" ? sabre84::Mode::Zoom2x : g_mode == "zoom2x_2xgrid" ? sabre84::Mode::Zoom2x2xGrid
             : g_mode == "2x" ? sabre84::Mode::Full2x : sabre84::Mode::X1;
    opt.prealign = g_prealign;
    opt.keep_rgb = true;
    opt.verify_stride = 0;
    opt.on_selected = [&](const sabre84::RawFrame &b, int) { S.noise_s = (float)b.noise_s; S.noise_o = (float)b.noise_o; };
    opt.on_debug = hook;
    std::vector<uint16_t> sb_norm;   // SABRE's own normalised texture (to validate the rebuilt resolve parameters)
    opt.on_norm = [&](int y0, int rows, const uint16_t *nb) {
        if (sb_norm.empty()) sb_norm.resize((size_t)S.OW * S.OH * 4);
        std::memcpy(&sb_norm[(size_t)y0 * S.OW * 4], nb, (size_t)rows * S.OW * 8);
    };
    sabre84::ShimDevice84 dev;
    sabre84::EngineResult res;
    const double t0 = now_s();
    if (!sabre84::run_sabre84(frames, files, opt, dev, res)) { std::fprintf(stderr, "engine: %s\n", res.why.c_str()); return 2; }
    std::fprintf(stderr, "engine %.1f s (incl. the tests at the hook); module CPU timings on this PC: covariance %.2f s (%d frames), "
                 "merge %.2f s, normalise %.2f s\n", now_s() - t0, S.t_cov, S.NF, S.t_merge, S.t_norm);
    // ---------------------------------------------------------------- GCam's resolve of the Wronski texture
    gcam84::ResolveTuning rt;
    if (!gcam84::load_resolve_tuning(lib, &rt)) { std::fprintf(stderr, "resolve tuning\n"); return 2; }
    gcam84::ResolveShot rsh;
    rsh.bayer = res.bayer; rsh.white_level = res.base.white; rsh.gray_scale = std::max(0x4000 / (res.base.white + 1), 1);
    rsh.num_frames = res.frames; rsh.snr = res.snr; rsh.safe_gain = 1.0f;
    for (int c = 0; c < 4; ++c) { rsh.wb_gains_rggb[c] = res.wb[c]; rsh.black_levels_bayer[c] = res.base.black[c]; }
    gcam84::ResolveParams rp;
    if (!gcam84::resolve_params_from_shot(rsh, rt, &rp)) { std::fprintf(stderr, "resolve params\n"); return 2; }
    const int OW = res.OW, OH = res.OH;
    const size_t opx = (size_t)OW * OH;
    auto resolve = [&](const std::vector<uint16_t> &tex, std::vector<uint16_t> &out, bool blend) {
        gcam84::ResolveParams p = rp;
        if (!blend) { p.blend_scale = 0.0f; p.blend_bias = 0.0f; }   // b = 0: merged colour only
        out.assign(opx * 3, 0);
        gcam84::resolve84(tex.data(), OW, OH, 4, (ptrdiff_t)OW * 4, p, out.data(), 3, (ptrdiff_t)OW * 3, 0);
    };
    std::vector<uint16_t> chk;
    resolve(sb_norm, chk, true);
    {
        Cmp c("rebuilt resolve parameters: resolve(SABRE texture) vs the engine's output");
        for (size_t i = 0; i < opx * 3; ++i) c.u(chk[i], res.rgb[i], i);
        rep(c);
    }
    std::vector<uint16_t>().swap(sb_norm);
    std::vector<uint16_t> wr, wr_self, sb_self;
    resolve(S.wr_norm, wr, true);
    resolve(S.wr_self_norm, wr_self, true);
    resolve(S.sb_self_norm, sb_self, true);
    std::vector<uint16_t> wr_noblend;
    resolve(S.wr_norm, wr_noblend, false);
    {
        size_t nd = 0;
        for (size_t i = 0; i < opx * 3; ++i) nd += wr[i] != wr_noblend[i];
        std::fprintf(stderr, "resolve's low-merge-count demosaic blend changes %.3f%% of the Wronski output values\n", 100.0 * nd / (opx * 3.0));
    }
    std::fprintf(stderr, "%s\n", g_all_ok ? "ALL COMPARISONS BIT-IDENTICAL" : "SOME COMPARISONS DIFFER");
    if (pipe) {
        _setmode(_fileno(stdout), _O_BINARY);
        float meta[12] = {(float)res.black, (float)res.white, res.wb[0], res.wb[1], res.wb[2], res.wb[3], (float)res.bayer,
                          (float)res.frames, S.d.snr, S.d.D_th, S.d.D_tr, 0};
        write_rec("meta", 12, 1, 1, 4, meta);
        write_rec("sabre", OW, OH, 3, 2, res.rgb.data());
        write_rec("wronski", OW, OH, 3, 2, wr.data());
        write_rec("wronski_noblend", OW, OH, 3, 2, wr_noblend.data());
        std::vector<uint16_t> g((size_t)opx);
        for (size_t i = 0; i < opx; ++i) g[i] = sb_self[i * 3 + 1];
        write_rec("sabre_self_g", OW, OH, 1, 2, g.data());
        for (size_t i = 0; i < opx; ++i) g[i] = wr_self[i * 3 + 1];
        write_rec("wronski_self_g", OW, OH, 1, 2, g.data());
        std::fflush(stdout);
    }
    return g_all_ok ? 0 : 3;
}
