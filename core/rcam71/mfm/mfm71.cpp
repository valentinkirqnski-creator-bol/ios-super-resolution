// mfm71.cpp - the pipeline of our RCam 7.1.015 MFM reproduction (see mfm71.h, ../SPEC.md).
//   shot setup (shot71) -> alignment of every alternate frame (rcam71_align) -> unblocker of the reference (unblocker71)
//   -> per frame: guide + kernel covariance (raw R16UI view), [base: base reference filter], rejection, dilate,
//   accumulated mask, merge accumulation -> alpha copy, normalise (multiplicative blend) -> resolve + merge-count map.
// The GPU passes run either on a GPU device (Options::device, mfm71_device.h: Metal on the phone, gpu/Mfm71Kernels.metal)
// or as the CPU emulation with the reference PC's GPU arithmetic (gpu71.h, passes71.h), multithreaded over rows
// (Options::threads). Both give bit-identical results (PC proof: the .metal compiled as C++, tools/rcam71_mfm).
// Started from the 8.4 replica's mfm84.cpp; the 7.1 differences are listed in ../SPEC.md.
//
// The per-frame passes are one function (Core::pass) used by the batch merge (merge(), the reference's frame loop) and
// by the streaming merge (StreamMerge71), so both run the same arithmetic in the same order.
#include "mfm71.h"
#include "mfm71_device.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <functional>
#include <thread>

#include "cpu/resolve71.h"
#include "cpu/unblocker71.h"
#include "cpu/rcam71_align.h"
#include "cpu/gpu71.h"
#include "cpu/lib71.h"
#include "cpu/npy71.h"
#include "cpu/passes71.h"
#include "cpu/shot71.h"

using namespace rcam71m;   // the merge internals (cpu/*: namespace rcam71m in the app)

namespace mfm71 {
namespace {
double now_ms() { return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

void par_rows(int n, int threads, const std::function<void(int)> &body) {
    const int nt = std::max(1, std::min(n, threads > 0 ? threads : (int)std::thread::hardware_concurrency()));
    std::atomic<int> next{0};
    std::vector<std::thread> th;
    for (int t = 0; t < nt; ++t)
        th.emplace_back([&] { for (int i; (i = next.fetch_add(1)) < n;) body(i); });
    for (auto &x : th) x.join();
}

// app: the library (by path, no built-in locations) and the GPU model tables (Resources/rcam84/mfm84_alu.bin)
bool prepare(const Options &opt, std::string &err) {
    if (!(opt.view_zoom >= 1.0f && opt.view_zoom <= 8.0f)) { err = "view_zoom out of range [1, 8]"; return false; }
    if (opt.view_zoom != 1.0f && !opt.non_android) { err = "view_zoom needs the non-Android merge shader"; return false; }
    if (opt.grid_scale != 1 && opt.grid_scale != 2) { err = "grid_scale must be 1 or 2"; return false; }
    if (opt.grid_scale != 1 && (opt.view_zoom != 1.0f || opt.zoom != 1.0)) { err = "grid_scale 2 needs view_zoom 1 and zoom 1"; return false; }
    if (!(opt.grid_kernel_width_g >= 1.0f && opt.grid_kernel_width_g <= 4.0f && opt.grid_kernel_width_rb >= 1.0f &&
          opt.grid_kernel_width_rb <= 4.0f)) { err = "grid kernel widths out of range [1, 4]"; return false; }
    if (LIB.bytes.empty()) {
        const std::string lp = opt.lib_path.empty() ? find_library() : opt.lib_path;
        if (lp.empty() || !LIB.load(lp)) { err = "cannot read libgcastartup.so 7.1.015 (" + lp + ")"; return false; }
    }
    if (!alu71_load(opt.gpu_tables, err)) return false;
    if (const char *e = std::getenv("SABRE71_VARIANTS"))   // diagnosis: guide_rgbvar,dilate_div,merge_acc
        std::sscanf(e, "%d,%d,%d", &s71::V().guide_rgbvar, &s71::V().dilate_div, &s71::V().merge_acc);
    return true;
}

void dump_u8(const Options &o, const std::string &name, const std::vector<uint8_t> &v, int w, int h) {
    if (o.dump_dir.empty()) return;
    npy_save(o.dump_dir + "/" + name + ".npy", "|u1", {(size_t)h, (size_t)w}, v.data(), v.size());
}
void dump_tex16(const Options &o, const std::string &name, const gpu::Tex &t) {
    if (o.dump_dir.empty() || o.dump_lite) return;
    std::vector<uint16_t> h(t.v.size());
    for (size_t i = 0; i < h.size(); ++i) h[i] = gpu::f2h(t.v[i], true);
    npy_save(o.dump_dir + "/" + name + ".npy", "<f2", {(size_t)t.h, (size_t)t.w, (size_t)t.c}, h.data(), h.size() * 2);
}
// unorm8 additive blend: source exported to fp16 (toward zero), exact sum, round to nearest even
uint8_t blend_add_u8(uint8_t a, float src) {
    const double sum = ((double)a / 255.0 + (double)gpu::h2f(gpu::f2h(src, true))) * 255.0;
    return (uint8_t)std::min(255.0, std::nearbyint(sum));
}

// the raw view (crop) of one frame, as the reference's view loop builds it
void make_view(const Frame &f, int cx0, int cy0, int cw, int ch, int bayer, RawFrame &r) {
    r.w = cw; r.h = ch;
    r.px.resize((size_t)cw * ch);
    const int st = f.stride ? f.stride : f.width;
    for (int y = 0; y < ch; ++y) std::memcpy(&r.px[(size_t)y * cw], &f.raw[(size_t)(y + cy0) * st + cx0], (size_t)cw * 2);
    for (int c = 0; c < 4; ++c) r.black[c] = f.black[c];
    r.white = f.white; r.exp_s = f.exposure_s; r.iso = f.iso;
    for (int c = 0; c < 3; ++c) r.neutral[c] = f.as_shot_neutral[c];
    r.noise_s = f.noise_s; r.noise_o = f.noise_o;
    r.nz4 = f.nz4;
    for (int k = 0; k < 4; ++k) { r.nz_s[k] = f.nz_s[k]; r.nz_o[k] = f.nz_o[k]; }
    if (bayer == 2) { r.cfa[0][0] = 2; r.cfa[0][1] = 1; r.cfa[1][0] = 1; r.cfa[1][1] = 0; }
    else { r.cfa[0][0] = 0; r.cfa[0][1] = 1; r.cfa[1][0] = 1; r.cfa[1][1] = 2; }
}

// app: Options::align_tile (FuzeFrame "Alignment Tile", NOT RCam) after the shot setup, as the 8.4 engine does
void force_align_tile(const Options &opt, Shot71 &s, Result &res) {
    res.align_tile_rcam = s.align_tile;
    if (opt.align_tile == 16 || opt.align_tile == 32 || opt.align_tile == 64) s.align_tile = opt.align_tile;
}

rcam71::AlignParams align_params(const Shot71 &s) {
    rcam71::AlignParams prm;
    prm.tile_size = s.align_tile; prm.flow_stride = s.flow_stride; prm.white_level = s.white;
    prm.out_w = s.layout.tw; prm.out_h = s.layout.th; prm.out_x0 = 0; prm.out_y0 = 0;
    return prm;
}
// frame i's raw as RCam hands it to AlignBurst
rcam71::RawFrame align_raw(const Shot71 &s, const RawFrame &f, int i) {
    rcam71::RawFrame r;
    r.format = rcam71::RawFormat::RAW16;
    r.data = f.px.data(); r.width = s.W; r.height = s.H; r.stride = s.W;
    r.x0 = -2 * s.layout.ox; r.y0 = -2 * s.layout.oy;   // raw buffer min RCam hands to AlignBurst
    for (int c = 0; c < 4; ++c) r.black[c] = f.black[c];
    r.gain = s.X[0] / s.X[i];
    r.jx = s.jx[i]; r.jy = s.jy[i];
    return r;
}
void flow_tex(const Shot71 &s, const std::vector<uint16_t> &ft, gpu::Tex &flow) {
    flow.init(s.layout.tw, s.layout.th, 4);
    flow.f16 = 1;
    for (size_t i = 0; i < flow.v.size(); ++i) flow.v[i] = gpu::h2f(ft[i]);
}
}  // namespace

std::string find_library() {   // app: no built-in locations (the app passes the imported library's path)
    if (const char *e = std::getenv("RCAM71_LIB")) if (*e) return e;
    return "";
}

void release_library() { lib71_release(); }

// ---------------------------------------------------------------------------------------------------- merge core
// Everything of one merge after the shot setup: constants, unblocker, noise LUT, accumulators, the per-frame passes
// and normalise + resolve (the reference's code, moved here unchanged).
struct Core {
    const Options *opt = nullptr;
    int TH = 0;
    Shot71 s;
    int W = 0, H = 0, GW = 0, GH = 0, bayer = 2;
    int OW = 0, OH = 0;             // merge output grid (Options::grid_scale x the raw view; = W x H otherwise)
    bool rggb = false;
    float rts[4], gts[4], b25[4], b15[4], nsb[4];
    float kprec[3] = {1.0f, 1.0f, 1.0f};   // merge kernel inverse covariance x this per output channel (app, 2x grid)
    float fr2016 = 0;
    std::vector<uint16_t> acc;      // merge accumulators (OW x OH): rgb + weight r (RGBA16F), weights g b (RG16F), fp16 bits
    std::vector<uint8_t> accum;     // accumulated mask (GW x GH, unorm8)
    gpu::Tex baseref, unb, lut;
    float ref_noise_s = 0, ref_noise_o = 0;
    float ref_nz_s[4] = {0, 0, 0, 0}, ref_nz_o[4] = {0, 0, 0, 0};   // per CFA site (= the pair without a device model)
    // app (streaming merge, more frames than RCam merges): see StreamMerge71
    bool fold = false;
    std::vector<float> host_acc;
    // GPU path (Options::device): the same passes as Mfm71Kernels.metal dispatches over device buffers
    MfmDevice71 *dev = nullptr;
    struct Bufs {
        Buf71 alu, tcx, tcy, tgx, tgy, raw, guide, cov, baseref, rej, dil, accum, acc, flow, lut, unb, norm, mzx, mzy;
    } g;
    // merge pass texture coordinates (non-Android: zoomed by mvp_matrix_tex; else = frag_tc), per column / row
    std::vector<float> mzx, mzy;
    int uw = 0, uh = 0;
    std::string gpu_note;           // why the CPU emulation runs although a device was given

    Core() = default;
    Core(const Core &) = delete;
    Core &operator=(const Core &) = delete;
    ~Core() { gpu_release(); }
    void gpu_release() {
        if (!dev) return;
        for (Buf71 *b : {&g.alu, &g.tcx, &g.tcy, &g.tgx, &g.tgy, &g.raw, &g.guide, &g.cov, &g.baseref, &g.rej, &g.dil, &g.accum,
                         &g.acc, &g.flow, &g.lut, &g.unb, &g.norm, &g.mzx, &g.mzy})
            if (*b) dev->release(*b);
    }
    uint16_t *accp() { return dev ? (uint16_t *)g.acc.cpu : acc.data(); }
    // device buffers of the whole merge; false (CPU emulation, gpu_note says why) when they cannot be allocated
    bool gpu_init(MfmDevice71 &d) {
        dev = &d;
        const size_t WH = (size_t)W * H, OWH = (size_t)OW * OH, G = (size_t)GW * GH;
        auto A = [&](Buf71 &b, size_t n) { b = dev->alloc(n); return (bool)b; };
        const bool ok = A(g.alu, gpu::ALU.blob.size()) && A(g.tcx, (size_t)OW * 4) && A(g.tcy, (size_t)OH * 4) &&
                        A(g.tgx, (size_t)GW * 4) && A(g.tgy, (size_t)GH * 4) && A(g.raw, WH * 2) && A(g.guide, G * 8) &&
                        A(g.cov, G * 4) && A(g.baseref, G * 8) && A(g.rej, G) && A(g.dil, G) && A(g.accum, G) &&
                        A(g.acc, OWH * 12) && A(g.flow, std::max<size_t>(16, (size_t)s.layout.tw * s.layout.th) * 8) &&
                        A(g.lut, 10 * 4 * 4) && A(g.mzx, (size_t)OW * 4) && A(g.mzy, (size_t)OH * 4);
        if (!ok) {
            gpu_note = std::string("CPU emulation (") + d.name() + ": out of GPU memory)";
            gpu_release();
            dev = nullptr;
            return false;
        }
        std::memcpy(g.alu.cpu, gpu::ALU.blob.data(), gpu::ALU.blob.size());
        float *t;
        t = (float *)g.tcx.cpu; for (int x = 0; x < OW; ++x) t[x] = gpu::frag_tc(x, OW);   // normalise (output grid)
        t = (float *)g.tcy.cpu; for (int y = 0; y < OH; ++y) t[y] = gpu::frag_tc(y, OH);
        t = (float *)g.tgx.cpu; for (int x = 0; x < GW; ++x) t[x] = gpu::frag_tc(x, GW);
        t = (float *)g.tgy.cpu; for (int y = 0; y < GH; ++y) t[y] = gpu::frag_tc(y, GH);
        std::memcpy(g.mzx.cpu, mzx.data(), (size_t)OW * 4);
        std::memcpy(g.mzy.cpu, mzy.data(), (size_t)OH * 4);
        std::memset(g.accum.cpu, 0, G);
        std::memset(g.acc.cpu, 0, OWH * 12);
        (void)WH;
        return true;
    }

    void init(const Options &o) {
        opt = &o;
        TH = o.threads;
        W = s.W; H = s.H; GW = s.GW; GH = s.GH; bayer = s.bayer;
        const int S = o.grid_scale;
        OW = S * W; OH = S * H;
        mzx.resize((size_t)OW); mzy.resize((size_t)OH);
        if (S > 1) {
            // output tile q (W x H): RCam's merge shader with M = diag(1/S, 1/S, 1, 1), translation (q + 0.5) / S - 0.5
            // (S = 2: m = 0.5, t = -0.25 / +0.25, all exact), at the tile's own fragment coordinate
            const float m = 1.0f / (float)S;
            for (int x = 0; x < OW; ++x)
                mzx[x] = s71::zoom_tc(gpu::frag_tc(x % W, W), m, ((float)(x / W) + 0.5f) / (float)S - 0.5f);
            for (int y = 0; y < OH; ++y)
                mzy[y] = s71::zoom_tc(gpu::frag_tc(y % H, H), m, ((float)(y / H) + 0.5f) / (float)S - 0.5f);
        } else {
            const float vz = o.non_android ? 1.0f / o.view_zoom : 1.0f;
            for (int x = 0; x < W; ++x) mzx[x] = o.non_android ? s71::zoom_tc(gpu::frag_tc(x, W), vz) : gpu::frag_tc(x, W);
            for (int y = 0; y < H; ++y) mzy[y] = o.non_android ? s71::zoom_tc(gpu::frag_tc(y, H), vz) : gpu::frag_tc(y, H);
        }
        const float fW = (float)W, fH = (float)H;
        const float r4[4] = {fW, fH, 1.0f / fW, 1.0f / fH};                                    // raw view
        const float g4[4] = {(float)GW, (float)GH, 1.0f / (float)GW, 1.0f / (float)GH};        // half res
        const float a25[4] = {2.5f / fW, 2.5f / fH, 1.0f - 2.5f / fW, 1.0f - 2.5f / fH};
        const float a15[4] = {1.5f / fW, 1.5f / fH, 1.0f - 1.5f / fW, 1.0f - 1.5f / fH};
        const float n4[4] = {9.0f / 10.0f, 0.0f / 1.0f, 0.5f / 10.0f, 0.5f / 1.0f};
        for (int i = 0; i < 4; ++i) { rts[i] = r4[i]; gts[i] = g4[i]; b25[i] = a25[i]; b15[i] = a15[i]; nsb[i] = n4[i]; }
        rggb = bayer == 1;
        if (S > 1) {   // app: Options::grid_kernel_width_* (1 = RCam's kernels)
            const float wg = o.grid_kernel_width_g, wrb = o.grid_kernel_width_rb;
            kprec[1] = 1.0f / (wg * wg);
            kprec[0] = kprec[2] = 1.0f / (wrb * wrb);
        }
        dev = nullptr;
        if (o.device) {
            if (!gpu::ALU.ok) gpu_note = "CPU emulation (GPU model tables not loaded)";
            else if (s71::V().guide_rgbvar || s71::V().dilate_div || s71::V().merge_acc) gpu_note = "CPU emulation (SABRE71_VARIANTS)";
            else gpu_init(*o.device);
        }
        if (!dev) acc.assign((size_t)OW * OH * 6, 0);
        accum.assign((size_t)GW * GH, 0);
        fr2016 = LIB.f32(va71::kFlowRef) / (float)GW;
    }

    // unblocker + noise LUT of the reference frame
    void reference(const RawFrame &ref) {
        float S4[4], O4[4];
        for (int c = 0; c < 4; ++c) { S4[c] = site_noise_s(ref, c); O4[c] = site_noise_o(ref, c); }   // per CFA site
        Unblocker71Params up = unblocker71_params_from_dng((Cfa71)bayer, ref.black, ref.white, S4, O4, 8,
                                                          s.unb_scale, s.unb_offset);
        up.round_bits = 0xFF;   // 7.1: every halving add rounds up (8.4.167: 0x66)
        std::vector<uint8_t> u8;
        int ubw, ubh;
        unblocker71(ref.px.data(), W, H, W, up, u8, ubw, ubh);
        unb.init(ubw, ubh, 1);
        unb.unorm = 255;
        for (size_t i = 0; i < u8.size(); ++i) unb.v[i] = (float)u8[i] / 255.0f;
        dump_u8(*opt, "unblocker", u8, ubw, ubh);
        // noise LUT (reference frame, 10 x 1 RGBA32F)
        lut.init(10, 1, 4);
        lut.v = noise_lut71(ref, s.wb);
        if (dev) {
            uw = unb.w; uh = unb.h;
            g.unb = dev->alloc((size_t)uw * uh);
            if (g.unb) std::memcpy(g.unb.cpu, u8.data(), u8.size());
            std::memcpy(g.lut.cpu, lut.v.data(), 10 * 4 * 4);
        }
        if (!opt->dump_dir.empty()) npy_save(opt->dump_dir + "/lut.npy", "<f4", {1, 10, 4}, lut.v.data(), lut.v.size() * 4);
        ref_noise_s = (float)ref.noise_s;
        ref_noise_o = (float)ref.noise_o;
        for (int k = 0; k < 4; ++k) { ref_nz_s[k] = site_noise_s(ref, k); ref_nz_o[k] = site_noise_o(ref, k); }
    }

    // the GPU passes of merge-order frame k (k = 0: guide + base reference filter + merge; k >= 1: guide, rejection,
    // dilate, accumulated mask, merge)
    bool pass(int k, const RawFrame &fr, const gpu::Tex &flowk, Result &res, double tg, std::string &err) {
        if (dev) return pass_gpu(k, fr, flowk, res, tg, err);
        s71::RawTex rt{fr.px.data(), W, H};
        // guide (half res) + kernel covariance (RGB10_A2)
        s71::GuideP gp;
        {
            for (int i = 0; i < 4; ++i) { gp.ts[i] = rts[i]; gp.gains[i] = s.gains[k][i]; gp.blt[i] = s.blt[k][i]; }
            const float *p = s.p;
            const float c1[4] = {1.0f / (p[0] / p[5]), 1.0f / (p[0] * p[4]), p[2], 1.0f / p[0]};
            const float c2[4] = {1.0f / (p[0] * p[1]), 1.0f / p[3], 0, 0};
            const float a = 1.0f / (p[9] - p[8]), bb = 1.0f / (p[13] - p[12]);
            const float rgf[4] = {a * -p[8], a, (1.0f / (p[11] - p[10])) * -p[10], 1.0f / (p[11] - p[10])};
            for (int i = 0; i < 4; ++i) { gp.border[i] = b25[i]; gp.nsb[i] = nsb[i]; gp.cov1[i] = c1[i]; gp.cov2[i] = c2[i]; gp.cov_rg_f[i] = rgf[i]; }
            gp.cov_b_f[0] = bb * -p[12]; gp.cov_b_f[1] = bb;
            gp.force_rgb = s.force_rgb ? 1.0f : 0.0f;
        }
        gpu::Tex guide, cov;
        guide.init(GW, GH, 4); cov.init(GW, GH, 3); cov.unorm = 1023;
        par_rows(GH, TH, [&](int y) {
            const float tcy = gpu::frag_tc(y, GH);
            for (int x = 0; x < GW; ++x) {
                float o[4], c[3];
                s71::guide_pixel(rt, lut, gp, rggb, gpu::frag_tc(x, GW), tcy, o, c);
                float *g = guide.pxw(x, y);
                for (int i = 0; i < 4; ++i) g[i] = gpu::h2f(gpu::f2h(o[i], true));
                float *cv = cov.pxw(x, y);
                for (int i = 0; i < 3; ++i) cv[i] = (float)gpu::to_unorm10(c[i]) / 1023.0f;
            }
        });
        guide.f16 = 1;
        if (!opt->dump_dir.empty() && !opt->dump_lite) {
            dump_tex16(*opt, "guide_f" + std::to_string(k), guide);
            std::vector<uint16_t> cc(cov.v.size());
            for (size_t i = 0; i < cc.size(); ++i) cc[i] = (uint16_t)std::lround(cov.v[i] * 1023.0f);
            npy_save(opt->dump_dir + "/cov_f" + std::to_string(k) + ".npy", "<u2", {(size_t)GH, (size_t)GW, 3}, cc.data(), cc.size() * 2);
        }
        gpu::Tex dil;
        if (k == 0) {
            baseref.init(GW, GH, 4);
            par_rows(GH, TH, [&](int y) {
                const float tcy = gpu::frag_tc(y, GH);
                for (int x = 0; x < GW; ++x) {
                    float o[4];
                    s71::base_ref_pixel(guide, gts, gpu::frag_tc(x, GW), tcy, o);
                    float *b = baseref.pxw(x, y);
                    for (int i = 0; i < 4; ++i) b[i] = gpu::h2f(gpu::f2h(o[i], true));
                }
            });
            baseref.f16 = 1;
            dump_tex16(*opt, "baseref", baseref);
        } else {
            // rejection (half res, R8 = 1 - weight)
            s71::RejectP rp;
            for (int i = 0; i < 4; ++i) { rp.ts[i] = gts[i]; rp.fso[i] = s.fso[k][i]; rp.nsb[i] = nsb[i]; rp.border[i] = b15[i]; }
            rp.unb_scale[0] = s.unb_uv_scale[0]; rp.unb_scale[1] = s.unb_uv_scale[1];
            rp.unb_thresh = fr2016 * LIB.f32(va71::kUnbThresh);
            rp.boost = s.p[16]; rp.boost_var = s.p[17]; rp.motion_thresh = fr2016 * s.p[18];
            rp.cdm[0] = s.p[14]; rp.cdm[1] = s.p[15];
            std::vector<uint8_t> rej((size_t)GW * GH);
            par_rows(GH, TH, [&](int y) {
                const float tcy = gpu::frag_tc(y, GH);
                for (int x = 0; x < GW; ++x)
                    rej[(size_t)y * GW + x] = gpu::to_unorm8(s71::rejection_pixel(baseref, guide, flowk, unb, lut, rp, gpu::frag_tc(x, GW), tcy));
            });
            gpu::Tex rtex; rtex.init(GW, GH, 1); rtex.unorm = 255;
            for (size_t i = 0; i < rej.size(); ++i) rtex.v[i] = (float)rej[i] / 255.0f;
            // dilate (7.1: half res)
            std::vector<uint8_t> dl((size_t)GW * GH);
            par_rows(GH, TH, [&](int y) {
                const float tcy = gpu::frag_tc(y, GH);
                for (int x = 0; x < GW; ++x) dl[(size_t)y * GW + x] = gpu::to_unorm8(s71::dilate_pixel(rtex, gts, gpu::frag_tc(x, GW), tcy));
            });
            dil.init(GW, GH, 1); dil.unorm = 255;
            for (size_t i = 0; i < dl.size(); ++i) dil.v[i] = (float)dl[i] / 255.0f;
            // accumulated mask: += texture(dilated) / weight_scale (unorm8 additive blend), half res
            par_rows(GH, TH, [&](int y) {
                const float tcy = gpu::frag_tc(y, GH);
                for (int x = 0; x < GW; ++x) {
                    float d[4];
                    gpu::sample_linear(dil, gpu::frag_tc(x, GW), tcy, d);
                    uint8_t &a = accum[(size_t)y * GW + x];
                    a = blend_add_u8(a, gpu::g_div(d[0], s.weight_scale));
                }
            });
            dump_u8(*opt, "rej_f" + std::to_string(k), rej, GW, GH);
            dump_u8(*opt, "dil_f" + std::to_string(k), dl, GW, GH);
            dump_u8(*opt, "accum_f" + std::to_string(k), accum, GW, GH);
            if (opt->keep_masks) {
                if ((int)res.rejection.size() <= k) { res.rejection.resize((size_t)k + 1); res.dilated.resize((size_t)k + 1); }
                res.rejection[k] = std::move(rej);
                res.dilated[k] = std::move(dl);
            }
        }
        // merge accumulation (OW x OH: the raw grid, or Options::grid_scale x it)
        s71::MergeP mp;
        for (int i = 0; i < 4; ++i) { mp.ts[i] = rts[i]; mp.gains[i] = s.gains[k][i]; mp.blt[i] = s.blt[k][i]; mp.fso[i] = s.fso[k][i]; mp.border[i] = b15[i]; }
        mp.cov_rg[0] = s.p[8]; mp.cov_rg[1] = s.p[9] - s.p[8]; mp.cov_rg[2] = s.p[10]; mp.cov_rg[3] = s.p[11] - s.p[10];
        mp.cov_b[0] = s.p[12]; mp.cov_b[1] = s.p[13] - s.p[12];
        mp.frame_w = k ? 1.0f : 0.0f;
        mp.rggb = rggb;
        for (int c = 0; c < 3; ++c) mp.kprec[c] = kprec[c];
        par_rows(OH, TH, [&](int y) {
            const float tcy = mzy[y];
            for (int x = 0; x < OW; ++x) {
                float col[3], wts[3];
                s71::merge_pixel(rt, cov, k ? &dil : nullptr, flowk, mp, mzx[x], tcy, col, wts);
                uint16_t *A = &acc[((size_t)y * OW + x) * 6];
                const float src[6] = {col[0], col[1], col[2], wts[0], wts[1], wts[2]};
                for (int i = 0; i < 6; ++i) A[i] = gpu::f2h(s71::blend_add16(gpu::h2f(A[i]), src[i]), true);
            }
        });
        if (!opt->dump_dir.empty() && std::getenv("SABRE71_DUMP_MERGE"))   // accumulators after each frame (diagnosis)
            npy_save(opt->dump_dir + "/mergeacc_f" + std::to_string(k) + ".npy", "<f2", {(size_t)OH, (size_t)OW, 6}, acc.data(), acc.size() * 2);
        if (opt->verbose) std::printf("frame %d done (%.0f ms)\n", k, now_ms() - tg);
        return true;
    }

    // pass() on the device: the same uniforms, the kernels of Mfm71Kernels.metal, one command buffer per frame
    bool pass_gpu(int k, const RawFrame &fr, const gpu::Tex &flowk, Result &res, double tg, std::string &err) {
        if (!g.unb) { err = std::string("GPU (") + dev->name() + "): out of GPU memory (unblocker)"; return false; }
        if ((size_t)flowk.w * flowk.h * 8 > g.flow.bytes || flowk.c != 4) { err = "internal: flow texture size"; return false; }
        const size_t G = (size_t)GW * GH;
        std::memcpy(g.raw.cpu, fr.px.data(), (size_t)W * H * 2);
        {
            uint16_t *f = (uint16_t *)g.flow.cpu;
            for (size_t i = 0; i < flowk.v.size(); ++i) f[i] = gpu::f2h(flowk.v[i], true);   // fp16 values: exact
        }
        Sb71GuideP gp;
        std::memset(&gp, 0, sizeof gp);
        {
            for (int i = 0; i < 4; ++i) { gp.ts[i] = rts[i]; gp.gains[i] = s.gains[k][i]; gp.blt[i] = s.blt[k][i]; }
            const float *p = s.p;
            const float c1[4] = {1.0f / (p[0] / p[5]), 1.0f / (p[0] * p[4]), p[2], 1.0f / p[0]};
            const float c2[4] = {1.0f / (p[0] * p[1]), 1.0f / p[3], 0, 0};
            const float a = 1.0f / (p[9] - p[8]), bb = 1.0f / (p[13] - p[12]);
            const float rgf[4] = {a * -p[8], a, (1.0f / (p[11] - p[10])) * -p[10], 1.0f / (p[11] - p[10])};
            for (int i = 0; i < 4; ++i) { gp.border[i] = b25[i]; gp.nsb[i] = nsb[i]; gp.cov1[i] = c1[i]; gp.cov2[i] = c2[i]; gp.cov_rg_f[i] = rgf[i]; }
            gp.cov_b_f[0] = bb * -p[12]; gp.cov_b_f[1] = bb;
            gp.force_rgb = s.force_rgb ? 1.0f : 0.0f;
            gp.W = W; gp.H = H; gp.GW = GW; gp.GH = GH; gp.rggb = rggb ? 1 : 0;
        }
        dev->guide(gp, g.alu, g.raw, g.lut, g.tgx, g.tgy, g.guide, g.cov);
        if (k == 0) {
            Sb71BaseRefP bp;
            std::memset(&bp, 0, sizeof bp);
            for (int i = 0; i < 4; ++i) bp.ts[i] = gts[i];
            bp.GW = GW; bp.GH = GH;
            dev->baseref(bp, g.alu, g.guide, g.tgx, g.tgy, g.baseref);
        } else {
            Sb71RejectP rp;
            std::memset(&rp, 0, sizeof rp);
            for (int i = 0; i < 4; ++i) { rp.ts[i] = gts[i]; rp.fso[i] = s.fso[k][i]; rp.nsb[i] = nsb[i]; rp.border[i] = b15[i]; }
            rp.unb_scale[0] = s.unb_uv_scale[0]; rp.unb_scale[1] = s.unb_uv_scale[1];
            rp.unb_thresh = fr2016 * LIB.f32(va71::kUnbThresh);
            rp.boost = s.p[16]; rp.boost_var = s.p[17]; rp.motion_thresh = fr2016 * s.p[18];
            rp.cdm[0] = s.p[14]; rp.cdm[1] = s.p[15];
            rp.GW = GW; rp.GH = GH; rp.tw = flowk.w; rp.th = flowk.h; rp.uw = uw; rp.uh = uh;
            dev->reject(rp, g.alu, g.baseref, g.guide, g.flow, g.unb, g.lut, g.tgx, g.tgy, g.rej);
            Sb71DilateP dp;
            std::memset(&dp, 0, sizeof dp);
            for (int i = 0; i < 4; ++i) dp.ts[i] = gts[i];
            dp.GW = GW; dp.GH = GH;
            dev->dilate(dp, g.alu, g.rej, g.tgx, g.tgy, g.dil);
            Sb71AccumP ap;
            std::memset(&ap, 0, sizeof ap);
            ap.scale = s.weight_scale; ap.GW = GW; ap.GH = GH;
            dev->accum(ap, g.alu, g.dil, g.tgx, g.tgy, g.accum);
        }
        Sb71MergeP mp;
        std::memset(&mp, 0, sizeof mp);
        for (int i = 0; i < 4; ++i) { mp.ts[i] = rts[i]; mp.gains[i] = s.gains[k][i]; mp.blt[i] = s.blt[k][i]; mp.fso[i] = s.fso[k][i]; mp.border[i] = b15[i]; }
        mp.cov_rg[0] = s.p[8]; mp.cov_rg[1] = s.p[9] - s.p[8]; mp.cov_rg[2] = s.p[10]; mp.cov_rg[3] = s.p[11] - s.p[10];
        mp.cov_b[0] = s.p[12]; mp.cov_b[1] = s.p[13] - s.p[12];
        mp.frame_w = k ? 1.0f : 0.0f;
        mp.W = W; mp.H = H; mp.GW = GW; mp.GH = GH; mp.tw = flowk.w; mp.th = flowk.h; mp.rggb = rggb ? 1 : 0;
        mp.y0 = 0; mp.rows = OH; mp.OW = OW;
        for (int c = 0; c < 3; ++c) mp.kprec[c] = kprec[c];
        dev->merge(mp, g.alu, g.raw, g.cov, g.dil, g.flow, g.mzx, g.mzy, g.acc);
        dev->commit();
        std::string why;
        if (!dev->wait(&why)) { err = std::string("GPU (") + dev->name() + "): " + why; return false; }
        // results the host reads (masks, dumps)
        if (!opt->dump_dir.empty() && !opt->dump_lite) {
            npy_save(opt->dump_dir + "/guide_f" + std::to_string(k) + ".npy", "<f2", {(size_t)GH, (size_t)GW, 4}, g.guide.cpu, G * 8);
            std::vector<uint16_t> cc(G * 3);
            const uint32_t *cv = (const uint32_t *)g.cov.cpu;
            for (size_t i = 0; i < G; ++i)
                for (int c = 0; c < 3; ++c) cc[i * 3 + c] = (uint16_t)((cv[i] >> (10 * c)) & 1023u);
            npy_save(opt->dump_dir + "/cov_f" + std::to_string(k) + ".npy", "<u2", {(size_t)GH, (size_t)GW, 3}, cc.data(), cc.size() * 2);
            if (k == 0) npy_save(opt->dump_dir + "/baseref.npy", "<f2", {(size_t)GH, (size_t)GW, 4}, g.baseref.cpu, G * 8);
        }
        if (k > 0) {
            const uint8_t *rj = (const uint8_t *)g.rej.cpu, *dl = (const uint8_t *)g.dil.cpu;
            if (!opt->dump_dir.empty()) {
                dump_u8(*opt, "rej_f" + std::to_string(k), std::vector<uint8_t>(rj, rj + G), GW, GH);
                dump_u8(*opt, "dil_f" + std::to_string(k), std::vector<uint8_t>(dl, dl + G), GW, GH);
                const uint8_t *ac = (const uint8_t *)g.accum.cpu;
                dump_u8(*opt, "accum_f" + std::to_string(k), std::vector<uint8_t>(ac, ac + G), GW, GH);
            }
            if (opt->keep_masks) {
                if ((int)res.rejection.size() <= k) { res.rejection.resize((size_t)k + 1); res.dilated.resize((size_t)k + 1); }
                res.rejection[k].assign(rj, rj + G);
                res.dilated[k].assign(dl, dl + G);
            }
        }
        if (!opt->dump_dir.empty() && std::getenv("SABRE71_DUMP_MERGE"))
            npy_save(opt->dump_dir + "/mergeacc_f" + std::to_string(k) + ".npy", "<f2", {(size_t)OH, (size_t)OW, 6}, g.acc.cpu, (size_t)OW * OH * 12);
        if (opt->verbose) std::printf("frame %d done on the GPU (%.0f ms)\n", k, now_ms() - tg);
        return true;
    }

    // app (streaming merge only): the fp16 accumulators added to a float accumulator and restarted (see StreamMerge71)
    void fold_acc() {
        const size_t n = (size_t)OW * OH * 6;
        uint16_t *a = accp();
        if (host_acc.empty()) host_acc.assign(n, 0.0f);
        for (size_t i = 0; i < n; ++i) host_acc[i] += gpu::h2f(a[i]);
        std::fill(a, a + n, (uint16_t)0);
    }

    // normalise (NF = frames merged) + resolve + merge-count map + result fields
    bool finish(int NF, Result &res, std::string &err, double t0, double tg) {
        if (dev) {   // the accumulated mask back to the host (the CPU normalise and Result::accumulated read it)
            const uint8_t *ac = (const uint8_t *)g.accum.cpu;
            accum.assign(ac, ac + (size_t)GW * GH);
        }
        if (!opt->dump_dir.empty() && !opt->dump_lite && !fold) {
            const uint16_t *ap = accp();
            std::vector<float> a32((size_t)OW * OH * 6);
            for (size_t i = 0; i < a32.size(); ++i) a32[i] = gpu::h2f(ap[i]);
            npy_save(opt->dump_dir + "/merge_acc_f32.npy", "<f4", {(size_t)OH, (size_t)OW, 6}, a32.data(), a32.size() * 4);
        }
        // ---------------------------------------------------------------- normalise (dehomogenise)
        // alpha copied to an R16F texture (exact), then (1 / max(w, 1e-7), alpha) blended multiplicatively onto the colour
        // accumulator: rgb = dst * src, alpha = src (glBlendFuncSeparate(ZERO, SRC_COLOR, ONE, ZERO))
        gpu::Tex acctex; acctex.init(GW, GH, 1); acctex.unorm = 255;
        for (size_t i = 0; i < accum.size(); ++i) acctex.v[i] = (float)accum[i] / 255.0f;
        const float a_scale = s.weight_scale / (float)NF, a_bias = 1.0f / (float)NF;
        if (fold) fold_acc();
        std::vector<uint16_t> norm;
        const uint16_t *normp = nullptr;
        if (dev && !fold) {   // normalise on the device (folded: the float sums are on the host, normalised below)
            g.norm = dev->alloc((size_t)OW * OH * 8);
            if (g.norm) {
                Sb71NormP np;
                std::memset(&np, 0, sizeof np);
                np.a_scale = a_scale; np.a_bias = a_bias; np.W = OW; np.GW = GW; np.GH = GH; np.y0 = 0; np.rows = OH;
                dev->norm(np, g.alu, g.accum, g.tcx, g.tcy, g.acc, g.norm);
                dev->commit();
                std::string why;
                if (!dev->wait(&why)) { err = std::string("GPU (") + dev->name() + "): " + why; return false; }
                normp = (const uint16_t *)g.norm.cpu;
            }
        }
        const uint16_t *acc16 = accp();
        if (!normp) {
        norm.resize((size_t)OW * OH * 4);
        par_rows(OH, TH, [&](int y) {
            const float tcy = gpu::frag_tc(y, OH);
            for (int x = 0; x < OW; ++x) {
                const float tcx = gpu::frag_tc(x, OW);
                float A[6];
                if (!fold) {
                    const uint16_t *A16 = &acc16[((size_t)y * OW + x) * 6];
                    for (int i = 0; i < 6; ++i) A[i] = gpu::h2f(A16[i]);
                } else {   // app: the float sums of the folded accumulators (NOT RCam; only past StreamMerge71's group)
                    const float *Af = &host_acc[((size_t)y * OW + x) * 6];
                    for (int i = 0; i < 6; ++i) A[i] = Af[i];
                }
                float al[4];
                gpu::sample_linear(acctex, tcx, tcy, al);
                const float alpha = al[0] * a_scale + a_bias;
                uint16_t *o = &norm[((size_t)y * OW + x) * 4];
                for (int c = 0; c < 3; ++c) {
                    const float inv = gpu::h2f(gpu::f2h(gpu::g_rcp(std::max(A[3 + c], 0.0000001f)), true));
                    o[c] = gpu::f2h(A[c] * inv, true);
                }
                o[3] = gpu::f2h(alpha, true);
            }
        });
        normp = norm.data();
        }
        std::vector<uint16_t>().swap(acc);
        std::vector<float>().swap(host_acc);
        res.gpu = dev != nullptr;
        if (dev) {   // every device buffer but the normalised image
            res.gpu_info = dev->info();
            if (!g.norm) res.gpu_info += " (normalise on the CPU)";
            Buf71 keep = g.norm;
            g.norm = Buf71();
            gpu_release();
            g.norm = keep;
        } else if (opt->device) {
            res.gpu_info = gpu_note;
        }
        res.t_gpu = now_ms() - tg;
        if (!opt->dump_dir.empty() && !opt->dump_lite) npy_save(opt->dump_dir + "/norm_f16.npy", "<u2", {(size_t)OH, (size_t)OW, 4}, normp, (size_t)OW * OH * 8);
        // ---------------------------------------------------------------- resolve + merge-count map (CPU Halide in RCam)
        double tr = now_ms();
        rcam71::ResolveTuning71 rt;
        if (!rcam71::load_resolve71_tuning(LIB, &rt, err)) return false;
        rcam71::ResolveShot71 rs;
        rs.bayer = bayer;
        rs.num_frames = NF;
        for (int c = 0; c < 4; ++c) {
            rs.wb_gains_rggb[c] = s.wb[c];
            rs.noise_s[c] = ref_nz_s[c];   // per readout position; the DNG gives one (S, O) for all of them
            rs.noise_o[c] = ref_nz_o[c];
        }
        rs.snr = s.snr;
        rs.safe_gain = opt->safe_gain;
        rcam71::ResolveParams71 rp;
        if (!rcam71::resolve71_params_from_shot(rs, rt, &rp, err)) return false;
        if (opt->verbose)
            std::fprintf(stderr, "resolve: green %.9g blend %.9g %.9g sg %.9g shot %.9g %.9g %.9g %.9g read %.9g %.9g %.9g %.9g "
                         "gains %.9g %.9g %.9g black %d white %d\n", rp.green_imbalance, rp.blend_scale, rp.blend_bias,
                         rp.safe_gain, rp.shot_noise[0], rp.shot_noise[1], rp.shot_noise[2], rp.shot_noise[3], rp.read_noise[0],
                         rp.read_noise[1], rp.read_noise[2], rp.read_noise[3], rp.final_gains[0], rp.final_gains[1],
                         rp.final_gains[2], rp.black, rp.white);
        if (opt->on_unresolved) {   // app: the merge before the resolve (freed before Result::rgb is allocated)
            std::vector<uint16_t> un((size_t)OW * OH * 3, 0);
            rcam71::unresolved71(normp, OW, OH, (ptrdiff_t)OW * 4, rp, un.data(), 3, (ptrdiff_t)OW * 3, 1, TH);
            opt->on_unresolved(un.data(), OW, OH, rp.black, rp.white, s.wb);
        }
        res.rgb.assign((size_t)OW * OH * 3, 0);
        rcam71::resolve71(normp, OW, OH, (ptrdiff_t)OW * 4, rp, res.rgb.data(), 3, (ptrdiff_t)OW * 3, 1, TH);
        const int MCW = OW / 4, MCH = OH / 4;
        res.merge_count.assign((size_t)MCW * MCH, 0);
        rcam71::merge_count71(normp, OW, OH, res.merge_count.data(), MCW, MCH);
        if (dev && g.norm) dev->release(g.norm);
        std::vector<uint16_t>().swap(norm);
        res.t_resolve = now_ms() - tr;
        if (!opt->dump_dir.empty()) {
            npy_save(opt->dump_dir + "/rgb_u16.npy", "<u2", {(size_t)OH, (size_t)OW, 3}, res.rgb.data(), res.rgb.size() * 2);
            npy_save(opt->dump_dir + "/merge_count_u16.npy", "<u2", {(size_t)MCH, (size_t)MCW}, res.merge_count.data(), res.merge_count.size() * 2);
        }
        // ---------------------------------------------------------------- result
        res.W = OW; res.H = OH; res.MCW = MCW; res.MCH = MCH; res.GW = GW; res.GH = GH;
        res.black = rp.black; res.white = rp.white;
        for (int i = 0; i < 4; ++i) { res.rectA[i] = s.rectA[i]; res.rectB[i] = s.rectB[i]; res.wb[i] = s.wb[i]; }
        res.msl = s.msl; res.snr = s.snr; res.frames = NF; res.force_rgb = s.force_rgb; res.align_tile = s.align_tile; res.merge_tile = s.merge_tile;
        {
            double m = 0;
            for (uint16_t v : res.merge_count) m += v;
            res.mean_frames_merged = res.merge_count.empty() ? 0.0 : m / (double)res.merge_count.size() / 256.0;
        }
        res.accumulated = std::move(accum);
        res.weight_scale = s.weight_scale;
        res.t_total = now_ms() - t0;
        return true;
    }
};

// ---------------------------------------------------------------------------------------------------- batch merge
bool merge(const std::vector<Frame> &in, const Options &opt, Result &res, std::string &err) {
    const double t0 = now_ms();
    const int TH = opt.threads;
    if (in.empty()) { err = "no frames"; return false; }
    if (!prepare(opt, err)) return false;
    const int SW = in[0].width, SH = in[0].height;
    const int bayer = in[0].bayer;
    if (bayer != 1 && bayer != 2) { err = "7.1 SABRE supports only RGGB / BGGR mosaics (bayer " + std::to_string(bayer) + ")"; return false; }
    for (auto &f : in)
        if (f.width != SW || f.height != SH || f.bayer != bayer || !f.raw) { err = "frames differ in size / CFA"; return false; }
    int cx0, cy0, cw, ch;
    mode_crop71(SW, SH, opt.zoom, cx0, cy0, cw, ch);
    // ---------------------------------------------------------------- views (merge order, cropped)
    const int NF = (int)in.size();
    std::vector<RawFrame> frames(NF);
    for (int k = 0; k < NF; ++k) {
        make_view(in[k], cx0, cy0, cw, ch, bayer, frames[k]);
        if (opt.release_input) opt.release_input(k);   // app: the caller may free frame k's input now (memory)
    }
    // ---------------------------------------------------------------- shot setup
    Core c;
    c.s = setup_shot71(frames, SW, SH, cx0, cy0, bayer, opt.merge_tile, in[0].has_awb ? in[0].awb_gains : nullptr,
                       opt.snr_scale);
    force_align_tile(opt, c.s, res);
    const Shot71 &s = c.s;
    const int W = s.W, H = s.H, GW = s.GW;
    (void)W; (void)H;
    if (opt.verbose)
        std::printf("view %dx%d at (%d,%d), %d frames, msl %.9g snr %.9g, layout %d %d %d %d %d %d, align tile %d, force rgb %d\n",
                    s.W, s.H, cx0, cy0, NF, s.msl, s.snr, s.layout.tw, s.layout.th, s.layout.tile, s.layout.stride, s.layout.ox,
                    s.layout.oy, s.align_tile, (int)s.force_rgb);
    if (!opt.dump_dir.empty()) {
        std::filesystem::create_directories(opt.dump_dir);
        FILE *j = std::fopen((opt.dump_dir + "/ours_uniforms.json").c_str(), "w");
        std::fprintf(j, "{\"msl\": %.9g, \"snr\": %.9g, \"merge_tile\": %d, \"layout\": [%d, %d, %d, %d, %d, %d], \"draws\": [",
                     s.msl, s.snr, s.merge_tile, s.layout.tw, s.layout.th, s.layout.tile, s.layout.stride, s.layout.ox, s.layout.oy);
        for (size_t i = 0; i < s.draws.size(); ++i) {
            std::fprintf(j, "%s{\"prog\": %d, \"u\": {", i ? ", " : "", s.draws[i].prog);
            bool first = true;
            for (auto &kv : s.draws[i].u) {
                std::fprintf(j, "%s\"%s\": [", first ? "" : ", ", kv.first.c_str()); first = false;
                for (size_t q = 0; q < kv.second.size(); ++q) std::fprintf(j, "%s%.9g", q ? ", " : "", kv.second[q]);
                std::fprintf(j, "]");
            }
            std::fprintf(j, "}}");
        }
        std::fprintf(j, "]}\n");
        std::fclose(j);
    }
    res.t_setup = now_ms() - t0;
    // ---------------------------------------------------------------- alignment of every alternate frame
    double ta = now_ms();
    std::vector<gpu::Tex> flow(NF);
    {
        const rcam71::AlignParams prm = align_params(s);
        std::vector<rcam71::RawFrame> raw(NF);
        for (int i = 0; i < NF; ++i) raw[i] = align_raw(s, frames[i], i);
        const rcam71::BasePyramid bp = rcam71::build_base(raw[0], prm);
        flow[0].init(4, 4, 4, 0.0f);   // the reference frame's flow texture: 4 x 4 zeros
        flow[0].f16 = 1;
        std::vector<std::vector<uint16_t>> ft(NF);
        par_rows(NF - 1, TH, [&](int i) {
            const rcam71::Flow f = rcam71::align_frame(bp, raw[i + 1], prm);
            ft[i + 1] = rcam71::to_flow_texture(f, 1.0f / (float)GW, 1.0f / (float)s.GH, true);
        });
        for (int k = 1; k < NF; ++k) {
            flow_tex(s, ft[k], flow[k]);
            if (!opt.dump_dir.empty())
                npy_save(opt.dump_dir + "/flow_f" + std::to_string(k) + ".npy", "<u2", {(size_t)s.layout.th, (size_t)s.layout.tw, 4}, ft[k].data(), ft[k].size() * 2);
        }
    }
    res.t_align = now_ms() - ta;
    // ---------------------------------------------------------------- unblocker + noise LUT (reference frame)
    c.init(opt);
    c.reference(frames[0]);
    // ---------------------------------------------------------------- GPU passes, frame by frame
    double tg = now_ms();
    res.rejection.assign(NF, {});
    res.dilated.assign(NF, {});
    for (int k = 0; k < NF; ++k) {
        if (!c.pass(k, frames[k], flow[k], res, tg, err)) return false;
        std::vector<uint16_t>().swap(frames[k].px);   // app: frame k's view is not read again (memory)
        gpu::Tex().v.swap(flow[k].v);
    }
    (void)TH;
    return c.finish(NF, res, err, t0, tg);
}

// ---------------------------------------------------------------------------------------------------- streaming merge
struct StreamMerge71::Impl {
    Options opt;
    Core c;
    int planned = 0, min_iso = 0, NF = 0;
    int SW = 0, SH = 0, bayer = 0, cx0 = 0, cy0 = 0, cw = 0, ch = 0;
    RawFrame base;                      // the reference's view (kept: only its metadata is read after begin)
    rcam71::AlignParams prm;
    rcam71::BasePyramid bp;
    Result res;                         // masks / timings collected while frames arrive
    double t0 = 0, tg = 0;
    static const int kGroup = 15;       // RCam 7.1 merges at most 15 frames
};

StreamMerge71::StreamMerge71() : d(new Impl) {}
StreamMerge71::~StreamMerge71() = default;
int StreamMerge71::frames() const { return d->NF; }
float StreamMerge71::snr() const { return d->c.s.snr; }

bool StreamMerge71::begin(const Frame &f, int planned_frames, int min_iso, const Options &opt, std::string &err) {
    d.reset(new Impl);   // (Core owns device buffers: a fresh Impl, not an assignment)
    Impl &I = *d;
    I.t0 = now_ms();
    I.opt = opt;
    I.opt.dump_dir.clear();
    if (!f.raw) { err = "no base frame"; return false; }
    if (planned_frames < 2) { err = "planned frames < 2"; return false; }
    if (opt.grid_scale != 1) { err = "grid_scale 2: batch merge only"; return false; }
    if (!prepare(I.opt, err)) return false;
    I.SW = f.width; I.SH = f.height; I.bayer = f.bayer;
    if (I.bayer != 1 && I.bayer != 2) { err = "7.1 SABRE supports only RGGB / BGGR mosaics (bayer " + std::to_string(I.bayer) + ")"; return false; }
    mode_crop71(I.SW, I.SH, I.opt.zoom, I.cx0, I.cy0, I.cw, I.ch);
    I.planned = planned_frames;
    I.min_iso = min_iso > 0 ? min_iso : f.iso;
    make_view(f, I.cx0, I.cy0, I.cw, I.ch, I.bayer, I.base);
    {
        std::vector<RawFrame> one(1);
        one[0] = I.base;
        I.c.s = setup_shot71(one, I.SW, I.SH, I.cx0, I.cy0, I.bayer, I.opt.merge_tile, f.has_awb ? f.awb_gains : nullptr,
                             I.opt.snr_scale, I.planned, I.min_iso);
    }
    force_align_tile(I.opt, I.c.s, I.res);
    I.res.t_setup = now_ms() - I.t0;
    double ta = now_ms();
    I.prm = align_params(I.c.s);
    I.bp = rcam71::build_base(align_raw(I.c.s, I.base, 0), I.prm);
    I.res.t_align += now_ms() - ta;
    I.c.init(I.opt);
    I.c.reference(I.base);
    // more frames than RCam ever merges (planned > 15): RCam's six fp16 accumulators (round toward zero) cannot hold
    // sums of hundreds of frames, so every 15 frames the fp16 accumulator is added to a float accumulator and
    // restarted, as the 8.4 stream does (NOT Google's; planned <= 15: RCam's arithmetic unchanged)
    I.c.fold = I.planned > Impl::kGroup;
    I.tg = now_ms();
    gpu::Tex flow0;
    flow0.init(4, 4, 4, 0.0f);   // the reference frame's flow texture: 4 x 4 zeros
    flow0.f16 = 1;
    if (!I.c.pass(0, I.base, flow0, I.res, I.tg, err)) return false;
    std::vector<uint16_t>().swap(I.base.px);   // the aligner's base pyramid and the unblocker / LUT are built
    I.NF = 1;
    return true;
}

bool StreamMerge71::add(const Frame &f, std::string &err) {
    Impl &I = *d;
    if (I.NF == 0) { err = "begin() first"; return false; }
    if (I.NF >= I.planned) { err = "more frames than planned"; return false; }
    if (!f.raw || f.width != I.SW || f.height != I.SH || f.bayer != I.bayer) { err = "frame differs in size / CFA"; return false; }
    const int k = I.NF;
    RawFrame v;
    make_view(f, I.cx0, I.cy0, I.cw, I.ch, I.bayer, v);
    shot71_frame(I.c.s, k, v, I.min_iso);
    double ta = now_ms();
    const rcam71::Flow fl = rcam71::align_frame(I.bp, align_raw(I.c.s, v, k), I.prm);
    gpu::Tex flow;
    flow_tex(I.c.s, rcam71::to_flow_texture(fl, 1.0f / (float)I.c.s.GW, 1.0f / (float)I.c.s.GH, true), flow);
    I.res.t_align += now_ms() - ta;
    if (!I.c.pass(k, v, flow, I.res, I.tg, err)) return false;
    I.NF = k + 1;
    if (I.c.fold && I.NF % Impl::kGroup == 0) I.c.fold_acc();
    return true;
}

bool StreamMerge71::finish(Result &res, std::string &err) {
    Impl &I = *d;
    if (I.NF < 2) { err = "fewer than 2 frames merged"; return false; }
    res = std::move(I.res);
    const bool ok = I.c.finish(I.NF, res, err, I.t0, I.tg);
    I.bp = rcam71::BasePyramid();
    return ok;
}

}  // namespace mfm71
