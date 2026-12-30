// mfm71.cpp - see mfm71.h.
#include "mfm71.h"
#include "mfm71_device.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstring>
#include <mutex>
#include <thread>

#ifdef __APPLE__
#include <pthread/qos.h>
#endif

#include "cpu/frag71.h"
#include "cpu/lib71.h"
#include "cpu/rcam71_align.h"
#include "cpu/resolve71.h"
#include "cpu/shot71.h"
#include "cpu/unblocker71.h"
#include "gpu/sb71_passes.h"
#include "gpu/sb71_resolve.h"

using namespace rcam71m;

namespace mfm71 {
namespace {

double now_s() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

// the device's buffers of one merge, all released at the end
struct Bufs {
    MfmDevice71 &dev;
    std::vector<Buf71> all;
    bool ok = true;
    explicit Bufs(MfmDevice71 &d) : dev(d) {}
    ~Bufs() {
        std::string w;
        dev.wait(&w);
        for (Buf71 &b : all) dev.release(b);
    }
    Buf71 make(size_t bytes) {
        const Buf71 b = dev.alloc(bytes);
        if (b) all.push_back(b);
        else ok = false;
        return b;
    }
};

// frames 1 .. n - 1 aligned on several cores, in order of need
class Aligner {
public:
    std::vector<std::vector<uint16_t>> flow;   // per frame: tw x th x 4 half floats
    Aligner(int n, std::function<std::vector<uint16_t>(int)> job) : flow((size_t)n), done_((size_t)n, 0), n_(n), job_(std::move(job)) {
        const int cores = (int)std::max(1u, std::thread::hardware_concurrency());
        for (int t = 0; t < std::min(n - 1, cores); ++t) th_.emplace_back([this] { work(); });
    }
    ~Aligner() {
        next_ = n_;
        for (std::thread &t : th_) t.join();
    }
    bool wait(int k, std::string &err) {
        std::unique_lock<std::mutex> lk(mu_);
        cv_.wait(lk, [&] { return done_[(size_t)k] || !err_.empty(); });
        err = err_;
        return err_.empty();
    }

private:
    void work() {
#ifdef __APPLE__
        pthread_set_qos_class_self_np(QOS_CLASS_USER_INITIATED, 0);
#endif
        for (int k; (k = next_.fetch_add(1)) < n_;) {
            std::string e;
            try {
                flow[(size_t)k] = job_(k);
            } catch (const std::exception &x) { e = std::string("alignment: ") + x.what(); }
            std::lock_guard<std::mutex> lk(mu_);
            if (!e.empty()) err_ = e;
            done_[(size_t)k] = 1;
            cv_.notify_all();
        }
    }
    std::vector<char> done_;
    std::atomic<int> next_{1};
    int n_;
    std::function<std::vector<uint16_t>(int)> job_;
    std::mutex mu_;
    std::condition_variable cv_;
    std::string err_;
    std::vector<std::thread> th_;
};

struct LibGuard {
    ~LibGuard() { lib71_release(); }
};

bool run(const std::vector<Frame> &in, const Options &opt, MfmDevice71 &dev, Result &res, std::string &err) {
    const auto fail = [&](const std::string &m) { err = m; return false; };
    const double t0 = now_s();
    const int N = (int)in.size(), S = opt.scale;
    if (N < 1) return fail("no frames");
    if (S != 1 && S != 2) return fail("scale must be 1 or 2");
    const int W = in[0].width, H = in[0].height, bayer = in[0].bayer;
    if (bayer != 1 && bayer != 2) return fail("the 7.1 merge knows RGGB and BGGR sensors only");
    if (W < 64 || H < 64 || (W & 3) || (H & 3)) return fail("unsupported frame size");
    for (const Frame &f : in)
        if (!f.raw || f.width != W || f.height != H || f.bayer != bayer) return fail("frames differ in size / CFA");
    LibGuard guard;
    if (!LIB.load(opt.lib_path)) return fail("cannot read the 7.1 library");

    // ---- the frames' samples go into one device buffer, which the aligner reads too
    const size_t raw_n = (size_t)W * H;
    Bufs B(dev);
    const Buf71 b_raw = B.make(raw_n * 2 * (size_t)N);
    if (!b_raw) return fail("out of memory (raw frames)");
    uint16_t *const raw = (uint16_t *)b_raw.cpu;
    std::vector<RawFrame> fr((size_t)N);
    int min_iso = in[0].iso;
    for (int k = 0; k < N; ++k) {
        const Frame &f = in[(size_t)k];
        std::memcpy(raw + raw_n * (size_t)k, f.raw, raw_n * 2);
        if (opt.release_input) opt.release_input(k);
        RawFrame &r = fr[(size_t)k];
        r.w = W; r.h = H;
        r.view = raw + raw_n * (size_t)k;
        for (int c = 0; c < 4; ++c) r.black[c] = f.black[c];
        r.white = f.white; r.exp_s = f.exposure_s; r.iso = f.iso;
        for (int c = 0; c < 3; ++c) r.neutral[c] = f.as_shot_neutral[c];
        r.noise_s = f.noise_s; r.noise_o = f.noise_o;
        r.cfa[0][0] = bayer == 2 ? 2 : 0; r.cfa[0][1] = r.cfa[1][0] = 1; r.cfa[1][1] = bayer == 2 ? 0 : 2;
        min_iso = std::min(min_iso, f.iso);
    }
    // ---- shot setup
    Shot71 s = setup_shot71(std::vector<RawFrame>(fr.begin(), fr.begin() + 1), W, H, 0, 0, bayer, 0, nullptr, 1.0f, N, min_iso);
    for (int k = 1; k < N; ++k) shot71_frame(s, k, fr[(size_t)k], min_iso);
    const int GW = s.GW, GH = s.GH, OW = S * W, OH = S * H, tw = std::max(4, s.layout.tw), th = std::max(4, s.layout.th);
    const size_t G = (size_t)GW * GH, flow_n = (size_t)tw * th * 4;
    res.W = OW; res.H = OH; res.GW = GW; res.GH = GH;
    res.msl = s.msl; res.snr = s.snr; res.frames = N; res.align_tile = s.align_tile; res.weight_scale = s.weight_scale;
    if (tw != s.layout.tw || th != s.layout.th) return fail("picture too small");

    // ---- alignment in the background
    rcam71::AlignParams prm;
    prm.tile_size = s.align_tile; prm.flow_stride = s.flow_stride; prm.white_level = s.white;
    prm.out_w = s.layout.tw; prm.out_h = s.layout.th;
    prm.rigid = opt.rigid_flow;
    res.roll.assign(opt.rigid_flow ? (size_t)N : 0, 0.0f);
    const auto align_raw = [&](int i) {
        rcam71::RawFrame r;
        r.format = rcam71::RawFormat::RAW16;
        r.data = fr[(size_t)i].view; r.width = W; r.height = H; r.stride = W;
        r.x0 = -2 * s.layout.ox; r.y0 = -2 * s.layout.oy;
        for (int c = 0; c < 4; ++c) r.black[c] = fr[(size_t)i].black[c];
        r.gain = s.X[0] / s.X[(size_t)i];
        r.jx = s.jx[(size_t)i]; r.jy = s.jy[(size_t)i];
        return r;
    };
    rcam71::BasePyramid pyramid;
    std::once_flag pyramid_once;
    Aligner aligner(N, [&](int k) {
        std::call_once(pyramid_once, [&] { pyramid = rcam71::build_base(align_raw(0), prm); });
        const rcam71::Flow f = rcam71::align_frame(pyramid, align_raw(k), prm);
        if (opt.rigid_flow) res.roll[(size_t)k] = f.roll * 57.29578f;
        return rcam71::to_flow_texture(f, 1.0f / (float)GW, 1.0f / (float)GH, true);
    });

    // ---- reference frame: unblocker map, noise table
    float S4[4], O4[4];
    for (int c = 0; c < 4; ++c) { S4[c] = site_noise_s(fr[0], c); O4[c] = site_noise_o(fr[0], c); }
    Unblocker71Params up = unblocker71_params_from_dng((Cfa71)bayer, fr[0].black, fr[0].white, S4, O4, 8, s.unb_scale, s.unb_offset);
    up.round_bits = 0xFF;
    std::vector<uint8_t> unb;
    int uw = 0, uh = 0;
    unblocker71(raw, W, H, W, up, unb, uw, uh);
    const std::vector<float> lut = noise_lut71(fr[0], s.wb);

    const Buf71 b_alu = B.make(16), b_tcx = B.make((size_t)OW * 4), b_tcy = B.make((size_t)OH * 4), b_mzx = B.make((size_t)OW * 4),
                b_mzy = B.make((size_t)OH * 4), b_tgx = B.make((size_t)GW * 4), b_tgy = B.make((size_t)GH * 4), b_lut = B.make(lut.size() * 4),
                b_unb = B.make(unb.size()), b_guide = B.make(G * 8), b_base = B.make(G * 8), b_rej = B.make(G), b_accum = B.make(G),
                b_cov = B.make(G * 4 * (size_t)N), b_dil = B.make(G * (size_t)N), b_flow = B.make(flow_n * 2 * (size_t)N),
                b_fr = B.make(sizeof(Sb71MergeP) * (size_t)N);
    if (!B.ok) return fail("out of memory (robustness)");
    const auto tc = [](const Buf71 &b, int n) { for (int i = 0; i < n; ++i) ((float *)b.cpu)[i] = frag_tc(i, n); };
    tc(b_tcx, OW); tc(b_tcy, OH); tc(b_tgx, GW); tc(b_tgy, GH);
    const auto mz = [S](const Buf71 &b, int n) {   // the merge's coordinate; 2x grid: output tile q of the picture's own grid
        for (int i = 0; i < S * n; ++i)
            ((float *)b.cpu)[i] = S == 1 ? frag_tc(i, n) : zoom_tc(frag_tc(i % n, n), 1.0f / (float)S, ((float)(i / n) + 0.5f) / (float)S - 0.5f);
    };
    mz(b_mzx, W); mz(b_mzy, H);
    std::memcpy(b_lut.cpu, lut.data(), lut.size() * 4);
    std::memcpy(b_unb.cpu, unb.data(), unb.size());
    std::memset(b_accum.cpu, 0, G);
    std::memset(b_flow.cpu, 0, flow_n * 2);   // the reference frame does not move
    const float *p = s.p;
    const float fr2016 = LIB.f32(va71::kFlowRef) / (float)GW, unb_thresh = LIB.f32(va71::kUnbThresh);
    const float rts[4] = {(float)W, (float)H, 1.0f / (float)W, 1.0f / (float)H}, gts[4] = {(float)GW, (float)GH, 1.0f / (float)GW, 1.0f / (float)GH};
    const auto border = [&](float px, float *o) { o[0] = px / (float)W; o[1] = px / (float)H; o[2] = 1.0f - px / (float)W; o[3] = 1.0f - px / (float)H; };
    const float nsb[4] = {9.0f / 10.0f, 0.0f, 0.5f / 10.0f, 0.5f};
    // Rigid Flow: tile stride and the centre of tile 0 in guide px (align_frame's tiles; pixel g covers [g, g + 1))
    const auto rigid = [&](int k, float *o) {
        const int cap = s.align_tile, tile = std::min(2 * s.flow_stride, cap), shift = (cap - tile) / 2;
        o[0] = opt.rigid_flow && k > 0 ? (float)s.flow_stride : 0.0f;
        o[1] = 0.5f * (float)tile + (float)(shift - s.jx[(size_t)k] + s.layout.ox);
        o[2] = 0.5f * (float)tile + (float)(shift - s.jy[(size_t)k] + s.layout.oy);
        o[3] = 0.0f;
    };
    Sb71MergeP *const mp = (Sb71MergeP *)b_fr.cpu;
    for (int k = 0; k < N; ++k) {
        Sb71MergeP &m = mp[k];
        std::memset(&m, 0, sizeof m);
        for (int i = 0; i < 4; ++i) { m.ts[i] = rts[i]; m.gains[i] = s.gains[(size_t)k][i]; m.blt[i] = s.blt[(size_t)k][i]; m.fso[i] = s.fso[(size_t)k][i]; }
        border(1.5f, m.border);
        m.cov_rg[0] = p[8]; m.cov_rg[1] = p[9] - p[8]; m.cov_rg[2] = p[10]; m.cov_rg[3] = p[11] - p[10];
        m.cov_b[0] = p[12]; m.cov_b[1] = p[13] - p[12];
        m.frame_w = k ? 1.0f : 0.0f;
        m.W = W; m.H = H; m.GW = GW; m.GH = GH; m.tw = tw; m.th = th; m.rggb = bayer == 1 ? 1 : 0;
        m.OW = OW; m.rows = OH;
        rigid(k, m.rg);
    }
    res.t_setup = now_s() - t0;

    // ---- robustness, frame by frame (Sb71..P::frame: its part of the buffers that hold all frames)
    const double t1 = now_s();
    for (int k = 0; k < N; ++k) {
        if (opt.progress) opt.progress("aligning, robustness", 0.05f + 0.55f * (float)k / (float)N);
        if (k > 0) {
            const double tw0 = now_s();
            if (!aligner.wait(k, err)) return false;
            res.t_wait_align += now_s() - tw0;
            const std::vector<uint16_t> &f = aligner.flow[(size_t)k];
            if (f.size() != flow_n) return fail("internal: flow size");
            std::memcpy((uint16_t *)b_flow.cpu + flow_n * (size_t)k, f.data(), flow_n * 2);
        }
        Sb71GuideP gp;
        std::memset(&gp, 0, sizeof gp);
        for (int i = 0; i < 4; ++i) { gp.ts[i] = rts[i]; gp.gains[i] = s.gains[(size_t)k][i]; gp.blt[i] = s.blt[(size_t)k][i]; gp.nsb[i] = nsb[i]; }
        border(2.5f, gp.border);
        const float a = 1.0f / (p[9] - p[8]), bb = 1.0f / (p[13] - p[12]), ag = 1.0f / (p[11] - p[10]);
        gp.cov1[0] = 1.0f / (p[0] / p[5]); gp.cov1[1] = 1.0f / (p[0] * p[4]); gp.cov1[2] = p[2]; gp.cov1[3] = 1.0f / p[0];
        gp.cov2[0] = 1.0f / (p[0] * p[1]); gp.cov2[1] = 1.0f / p[3];
        gp.cov_rg_f[0] = a * -p[8]; gp.cov_rg_f[1] = a; gp.cov_rg_f[2] = ag * -p[10]; gp.cov_rg_f[3] = ag;
        gp.cov_b_f[0] = bb * -p[12]; gp.cov_b_f[1] = bb;
        gp.force_rgb = s.force_rgb ? 1.0f : 0.0f;
        gp.W = W; gp.H = H; gp.GW = GW; gp.GH = GH; gp.rggb = bayer == 1 ? 1 : 0;
        gp.frame = k;
        dev.run(kGuide71, &gp, sizeof gp, {b_alu, b_raw, b_lut, b_tgx, b_tgy, b_guide, b_cov}, GW, GH);
        if (k == 0) {
            Sb71BaseRefP bp;
            std::memset(&bp, 0, sizeof bp);
            for (int i = 0; i < 4; ++i) bp.ts[i] = gts[i];
            bp.GW = GW; bp.GH = GH;
            dev.run(kBaseRef71, &bp, sizeof bp, {b_alu, b_guide, b_tgx, b_tgy, b_base}, GW, GH);
        } else {
            Sb71RejectP rp;
            std::memset(&rp, 0, sizeof rp);
            for (int i = 0; i < 4; ++i) { rp.ts[i] = gts[i]; rp.fso[i] = s.fso[(size_t)k][i]; rp.nsb[i] = nsb[i]; }
            border(1.5f, rp.border);
            rp.unb_scale[0] = s.unb_uv_scale[0]; rp.unb_scale[1] = s.unb_uv_scale[1];
            rp.unb_thresh = fr2016 * unb_thresh;
            rp.boost = p[16]; rp.boost_var = p[17]; rp.motion_thresh = fr2016 * p[18];
            rp.cdm[0] = p[14]; rp.cdm[1] = p[15];
            rp.GW = GW; rp.GH = GH; rp.tw = tw; rp.th = th; rp.uw = uw; rp.uh = uh;
            rp.frame = k;
            rigid(k, rp.rg);
            dev.run(kReject71, &rp, sizeof rp, {b_alu, b_base, b_guide, b_flow, b_unb, b_lut, b_tgx, b_tgy, b_rej}, GW, GH);
            Sb71DilateP dp;
            std::memset(&dp, 0, sizeof dp);
            for (int i = 0; i < 4; ++i) dp.ts[i] = gts[i];
            dp.GW = GW; dp.GH = GH; dp.frame = k;
            dev.run(kDilate71, &dp, sizeof dp, {b_alu, b_rej, b_tgx, b_tgy, b_dil}, GW, GH);
            Sb71AccumP ap;
            std::memset(&ap, 0, sizeof ap);
            ap.scale = s.weight_scale; ap.GW = GW; ap.GH = GH; ap.frame = k;
            dev.run(kAccum71, &ap, sizeof ap, {b_alu, b_dil, b_tgx, b_tgy, b_accum}, GW, GH);
        }
        dev.commit();
    }
    std::string why;
    if (!dev.wait(&why)) return fail(why);
    res.accumulated.assign((const uint8_t *)b_accum.cpu, (const uint8_t *)b_accum.cpu + G);
    res.t_passes = now_s() - t1;

    // ---- the picture, strip by strip: merge + normalise, resolve; one strip on the GPU while the other is written
    const double t2 = now_s();
    rcam71::ResolveTuning71 rt;
    if (!rcam71::load_resolve71_tuning(LIB, &rt, err)) return false;
    rcam71::ResolveShot71 rs;
    rs.bayer = bayer; rs.num_frames = N; rs.snr = s.snr;
    for (int c = 0; c < 4; ++c) { rs.wb_gains_rggb[c] = s.wb[c]; rs.noise_s[c] = S4[c]; rs.noise_o[c] = O4[c]; }
    rcam71::ResolveParams71 q;
    if (!rcam71::resolve71_params_from_shot(rs, rt, &q, err)) return false;
    res.black = q.black; res.white = q.white;
    Sb71ResP r;
    std::memset(&r, 0, sizeof r);
    r.OW = OW; r.OH = OH; r.PW = OW + 2 * SB71_RH;
    r.oy = r.ox = bayer == 2 ? 1 : 0;
    r.scale = (float)q.white * q.safe_gain; r.inv = 1.0f / r.scale;
    r.keep = (sb84_u32)std::min(65535.0f, std::max(0.0f, q.green_imbalance * 65536.0f));
    for (int i = 0; i < 2; ++i) {
        r.read_i[i] = (int)std::min(2147483520.0f, std::nearbyint(std::max(0.0f, q.safe_gain * q.safe_gain * q.read_noise[1 + i]) * 4.0f));
        r.shot_i[i] = (int)std::min(32767.0f, std::nearbyint(std::max(0.0f, q.shot_noise[1 + i] * q.safe_gain) * 1024.0f));
    }
    r.blend_scale = q.blend_scale; r.blend_bias = q.blend_bias;
    for (int c = 0; c < 3; ++c) r.gains[c] = q.final_gains[c];
    r.black = (float)q.black; r.range = (float)(q.white - q.black);
    if (opt.on_size && !opt.on_size()) return fail("stopped");

    const int R = std::max(16, opt.band_rows), strips = (OH + R - 1) / R;
    const size_t plane = (size_t)r.PW * (size_t)(R + 2 * SB71_RH) * 2;
    const Buf71 b_norm = B.make((size_t)OW * (size_t)(R + 2 * SB71_RH + 1) * 8), b_m = B.make(plane), b_g = B.make(plane), b_gx = B.make(plane);
    const Buf71 b_out[2] = {B.make((size_t)OW * R * 6), strips > 1 ? B.make((size_t)OW * R * 6) : Buf71()};
    if (!B.ok) return fail("out of memory (merge)");
    const auto rows_of = [&](int i) { return std::min(R, OH - i * R); };
    const auto enqueue = [&](int i) {
        Sb71ResP rp = r;
        rp.y0 = i * R; rp.rows = rows_of(i);
        const int na = std::max(0, rp.y0 - SB71_RH + r.oy), nb = std::min(OH, rp.y0 + rp.rows + SB71_RH + r.oy);
        rp.ny0 = na;
        Sb71BandP bp;
        std::memset(&bp, 0, sizeof bp);
        bp.a_scale = s.weight_scale / (float)N; bp.a_bias = 1.0f / (float)N;
        bp.n = N; bp.OW = OW; bp.y0 = na; bp.rows = nb - na; bp.GW = GW; bp.GH = GH;
        bp.raw_n = (int)raw_n; bp.half_n = (int)G; bp.flow_n = (int)flow_n;
        dev.run(kBand71, &bp, sizeof bp, {b_alu, b_fr, b_raw, b_cov, b_dil, b_flow, b_mzx, b_mzy, b_accum, b_tcx, b_tcy, b_norm}, OW, bp.rows);
        const int ph = rp.rows + 2 * SB71_RH;
        dev.run(kResMosaic71, &rp, sizeof rp, {b_norm, b_m}, r.PW, ph);
        dev.run(kResGreen71, &rp, sizeof rp, {b_m, b_g}, r.PW, ph);
        dev.run(kResCross71, &rp, sizeof rp, {b_m, b_g, b_gx}, r.PW, ph);
        dev.run(kResOut71, &rp, sizeof rp, {b_norm, b_m, b_gx, b_out[i & 1]}, OW, rp.rows);
        dev.commit();
    };
    enqueue(0);
    for (int i = 0; i < strips; ++i) {
        if (i + 1 < strips) enqueue(i + 1);
        if (!dev.wait_oldest(&why)) return fail(why);
        const double tr = now_s();
        if (opt.on_rows && !opt.on_rows((const uint16_t *)b_out[i & 1].cpu, i * R, rows_of(i))) return fail("the picture could not be written");
        res.t_rows += now_s() - tr;
        if (opt.progress) opt.progress("merging", 0.6f + 0.4f * (float)(i + 1) / (float)strips);
    }
    if (!dev.wait(&why)) return fail(why);
    res.t_merge = now_s() - t2 - res.t_rows;
    res.t_total = now_s() - t0;
    res.info = dev.info();
    return true;
}

}  // namespace

bool merge(const std::vector<Frame> &frames, const Options &opt, MfmDevice71 &dev, Result &res, std::string &err) {
    res = Result();
    try {
        return run(frames, opt, dev, res, err);
    } catch (const std::exception &e) {   // a library that is not 7.1.015, out of memory
        err = e.what();
        return false;
    }
}

}  // namespace mfm71
