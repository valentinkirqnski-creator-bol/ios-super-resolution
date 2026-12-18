// RCam 9.8 MFSR: the app side (frames in, 2x DNG + mask out). See mfsr98_pipeline.h.
#include "mfsr98_pipeline.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <functional>
#include <memory>
#include <mutex>

#include "../rob63s/rob63s.h"
#include "mfm/mfm98_engine.h"
#include "mfm/extflow98.h"
#if defined(__APPLE__)
#include "mfm/mfm98_metal.h"
#else
#include "mfm/mfm98_cpu.h"
#endif

namespace hhsr {

namespace {

const char* const kRobNames[kMfsr98RobCount] = {"mult_rgb",  "mult_green", "boost",       "boost_var",   "motion_factor",
                                                "unb_factor", "unb_scale",  "unb_offset",  "fvs_green",   "fvs_rgb",
                                                "green_ratio", "dilate_bias", "dilate_div", "noise_mult", "wscale_mult"};

std::mutex g_mu;
float g_last_k[2] = {0, 0};
bool g_last_k_ok = false;

std::string fmt_g(double v) {
    char b[32];
    std::snprintf(b, sizeof b, "%.4g", v);
    return b;
}

// the device runs the fast kernels (Metal only; the CPU device of other builds is the exact model)
bool use_fast(const Config& c) {
#if defined(__APPLE__)
    return !c.mfsr98_exact;
#else
    (void)c;
    return false;
#endif
}

// the 9.8 engine's robustness switch: RCam 9.8 MFSR Robustness and Robustness both on
bool rob_on(const Config& c) { return c.rcam_rejection_enabled && c.mfsr98_robustness; }

// "RCam 9.8 MFSR 6.3 Robustness" (Config::mfsr98_rob63): RCam 6.3's robustness (core/rob63s) grades the 9.8 engine's
// comparison frames. rob63s runs on the engine's own view of the frames (its sensor values, black / white levels, CFA,
// AsShotNeutral, the NoiseProfile's first pair, exposure time and ISO, the merged frames' lowest ISO) and on the flow
// texture + flow_scale_offset the 9.8 merge reads: that texture already holds the 9.8 aligner's median-filtered flow
// (RCam 6.3 runs that median in its flow conversion instead), so the 6.3 rejection sees exactly the displacement the
// merge applies. Given that texture its masks are RCam 6.3's bit for bit (exact passes; Bit-Exact Robustness off = the
// fast 6.3 kernels). None of this app's additions to the 6.3 robustness: its own values, its unblocker, bicubic
// sampling, no CNN / high-frequency / 8.4 robustness.
class Rob63Outer : public mfm98::OuterRobustness98 {
public:
    explicit Rob63Outer(const Config& c) : cfg_(c) {}
    const char* name() const override { return "6.3 robustness"; }
    bool init(const mfm98::RawFrame& base, const uint16_t* px, int W, int H, int min_iso, std::string* why) override {
        shot_.reset();
        Config& c = cfg_;
        c.bayer_mode = true;
        c.scale = 1.0f;   // (rob63s builds the app merge's fetch table for W x scale; the 9.8 merge reads none)
        c.rob84s_enabled = false;
        c.rob_cnn_enabled = false;
        c.rcam_hf_reject_enabled = false;
        c.rcam63_align_enabled = false;
        c.align_fb_check_enabled = false;
        c.rcam_biquadratic_enabled = false;
        c.rcam63_unblocker = true;
        c.rcam_rejection_enabled = true;
        c.rcam63_rob = RobValues::defaults63();
        c.rcam_rob_min_iso = (double)min_iso;
        for (int i = 0; i < 2; ++i)
            for (int j = 0; j < 2; ++j) c.cfa.p[i][j] = (uint8_t)std::max(0, std::min(2, base.cfa[i][j]));
        bool seen[3] = {false, false, false};
        for (int s = 0; s < 4; ++s) {   // per colour: its first CFA site's black level
            const int col = c.cfa.p[s >> 1][s & 1];
            if (!seen[col]) { c.black_levels[col] = base.black[s]; seen[col] = true; }
        }
        for (int s = 0; s < 4; ++s)
            if (base.black[s] != c.black_levels[c.cfa.p[s >> 1][s & 1]]) {
                if (why) *why = "the two green sites have different black levels";
                return false;
            }
        c.has_black_levels = true;
        c.white_level = (float)base.white;
        c.has_as_shot_neutral = true;
        for (int i = 0; i < 3; ++i) c.as_shot_neutral[i] = base.neutral[i];
        c.alpha_dng[0] = (float)base.noise_s;
        c.beta_dng[0] = (float)base.noise_o;
        shot_ = rob63s::init_shot(frame_image(base, px, W, H), c, why);
        return shot_ != nullptr;
    }
    bool frame(int, const mfm98::RawFrame& f, const uint16_t* px, int W, int H, const uint16_t* flow_tex, int tw, int th,
               const float fso[4], uint8_t* mask, int mw, int mh, std::string* why) override {
        if (!shot_) { if (why) *why = "not set up"; return false; }
        FlowField fl;
        rob63s::flow_from_texture(std::make_shared<const std::vector<uint16_t>>(flow_tex, flow_tex + (size_t)tw * th * 4), tw,
                                  th, fso, W, H, fl);
        // (tile size: only checked; the texture's own flow_scale_offset places every texel)
        const Image q = rob63s::frame_weight(frame_image(f, px, W, H), *shot_, fl, 16, cfg_);
        if (q.w != mw || q.h != mh || q.data.size() != (size_t)mw * mh) {
            if (why) *why = q.h > 0 ? std::string("mask size") : rob63s::last_error();
            return false;
        }
        for (size_t i = 0; i < q.data.size(); ++i) mask[i] = (uint8_t)std::lround(q.data[i] * 255.0f);   // code / 255 -> code
        return true;
    }

private:
    static Image frame_image(const mfm98::RawFrame& f, const uint16_t* px, int W, int H) {
        Image im;
        im.h = H;
        im.w = W;
        im.c = 1;
        im.dn = std::make_shared<const std::vector<uint16_t>>(px, px + (size_t)W * H);
        im.shutter_s = f.exp_s;
        im.iso = (double)f.iso;
        im.exposure = (f32)(f.exp_s * (double)f.iso);
        return im;
    }
    Config cfg_;
    std::shared_ptr<rob63s::Shot> shot_;
};

// ", tuned: ..." for the DNG's Software tag when any value is not the reference's own
std::string tuning_text(const Config& c) {
    std::string s;
    if (rob_on(c) && c.mfsr98_rob63) s += "6.3 robustness";
    for (int i = 0; i < kMfsr98RobCount; ++i)
        if (c.mfsr98_rob[i] >= 0.0f) s += std::string(s.empty() ? "" : " ") + kRobNames[i] + " " + fmt_g(c.mfsr98_rob[i]);
    if (c.mfsr98_k_detail > 0.0f) s += std::string(s.empty() ? "" : " ") + "k_detail " + fmt_g(c.mfsr98_k_detail);
    if (c.mfsr98_k_denoise > 0.0f) s += std::string(s.empty() ? "" : " ") + "k_denoise " + fmt_g(c.mfsr98_k_denoise);
    if (!rob_on(c)) s += std::string(s.empty() ? "" : " ") + "robustness off";
    if (!c.mfsr98_resolve) s += std::string(s.empty() ? "" : " ") + "no resolve";
    if (c.mfsr98_lookup_fix && !c.mfsr98_ext_flow) s += std::string(s.empty() ? "" : " ") + "flow lookup fix";
    if (c.mfsr98_ext_flow) s += std::string(s.empty() ? "" : " ") + "external flow model";
    return s.empty() ? s : ", tuned: " + s;
}

bool resources_ok(const Config& c, std::string* why) {
    const char* m = !use_fast(c) && c.rcam_rob84_alu_path.empty() ? "mfm84_alu.bin is missing from the app bundle" : nullptr;
    if (m && why) *why = m;
    return m == nullptr;
}

// the engine's accumulated mask as the fraction of frames merged (the engine's own formula, mfm98_engine.cpp:
// frac = a / 255 * weight_scale / (N - 1) in float, u8(rint(clip(frac) * 255))), nearest-upscaled to W x H, as PGM
bool write_mask_pgm(const std::vector<uint8_t>& acc, int qw, int qh, float weight_scale, int frames, int W, int H,
                    const std::string& dng_path) {
    if (acc.size() != (size_t)qw * qh || qw <= 0 || qh <= 0 || frames < 2 || W <= 0 || H <= 0) return false;
    std::vector<uint8_t> m(acc.size());
    for (size_t i = 0; i < acc.size(); ++i) {
        const float f = (((float)acc[i] / 255.0f) * weight_scale) / (float)(frames - 1);
        const float fc = std::min(1.0f, std::max(0.0f, f));
        m[i] = (uint8_t)std::min(255.0f, std::max(0.0f, std::nearbyint(fc * 255.0f)));
    }
    std::string path = dng_path;
    const std::string suf = ".dng";
    if (path.size() >= suf.size() && path.compare(path.size() - suf.size(), suf.size(), suf) == 0)
        path.replace(path.size() - suf.size(), suf.size(), "_robustness.pgm");
    else
        path += "_robustness.pgm";
    FILE* f = std::fopen(path.c_str(), "wb");
    if (!f) return false;
    std::fprintf(f, "P5\n%d %d\n255\n", W, H);
    std::vector<uint8_t> row((size_t)W);
    bool ok = true;
    for (int y = 0; y < H && ok; ++y) {
        const int sy = std::min(qh - 1, (int)((int64_t)y * qh / H));
        for (int x = 0; x < W; ++x) row[(size_t)x] = m[(size_t)sy * qw + std::min(qw - 1, (int)((int64_t)x * qw / W))];
        ok = std::fwrite(row.data(), 1, row.size(), f) == row.size();
    }
    ok = (std::fclose(f) == 0) && ok;
    if (!ok) std::remove(path.c_str());
    return ok;
}

// re-reads frame k (input index) with its pixels, for the reference pass (the engine consumes the frames' pixels)
using ReloadFn = std::function<bool(int, mfm98::RawFrame&, std::string*)>;

std::unique_ptr<mfm98::MfmDevice98> make_device(bool fast, std::string* err) {
#if defined(__APPLE__)
    return mfm98::make_metal_device(err, fast);   // fast kernels, or the exact GPU model
#else
    (void)err;
    (void)fast;
    return std::unique_ptr<mfm98::MfmDevice98>(new mfm98::CpuDevice98());
#endif
}

// <stem>_reference.dng beside dng_path
std::string reference_path(const std::string& dng_path) {
    namespace fs = std::filesystem;
    const fs::path p(dng_path);
    return (p.parent_path() / (p.stem().string() + "_reference.dng")).string();
}

// frames: decoded raw frames in capture order; files: their DNGs (empty for captured frames); tags: IFD0 tags of the
// output (empty with files: the selected base DNG's own); reload: frame k again (Config::mfsr98_save_reference)
Image run(std::vector<mfm98::RawFrame>& frames, const std::vector<std::string>& files, const std::vector<mfm98::DngTag>& tags,
          const ReloadFn& reload, const Config& cfg, const std::string& dng_path, const ProgressFn& progress,
          std::string* why) {
    auto fail = [&](const std::string& m) {
        if (why) *why = m;
        return Image();
    };
    const std::string ref_dng = reference_path(dng_path);
    std::remove(ref_dng.c_str());   // never a file of an earlier run beside this output
    mfm98::EngineOptions o;
    o.alu_path = cfg.rcam_rob84_alu_path;
    o.mode = mfm98::Mode::Full2x;
    o.max_frames = 8;
    o.frame_selection = true;
    o.resolve = cfg.mfsr98_resolve;
    o.fast = use_fast(cfg);
    o.flow_lookup_centred = cfg.mfsr98_lookup_fix;   // off = the exact path (the reference reads the flow this way)
    if (cfg.mfsr98_ext_flow) {   // External Flow Model: the user's Core ML model in place of the 9.8 aligner (no fallback)
#if defined(__APPLE__)
        if (cfg.mfsr98_ext_flow_path.empty())
            return fail(cfg.mfsr98_ext_flow_error.empty() ? std::string("External Flow Model: no model found") : cfg.mfsr98_ext_flow_error);
        if (progress) progress("RCam 9.8 MFSR: loading the external flow model", 0.045f);
        std::string e;
        std::shared_ptr<mfm98::FlowTileRunner98> runner = mfm98::make_coreml_flow_runner98(cfg.mfsr98_ext_flow_path, &e);
        if (!runner) return fail("External Flow Model: " + e);
        o.dense_flow = mfm98::make_tiled_plane_flow98(runner, "External Flow Model");
#else
        return fail("External Flow Model needs Core ML (Apple devices only)");
#endif
    }
    o.rob.enabled = rob_on(cfg);
    if (o.rob.enabled && cfg.mfsr98_rob63) o.outer_rob = std::make_shared<Rob63Outer>(cfg);
    float* rv[kMfsr98RobCount] = {&o.rob.mult_rgb,   &o.rob.mult_green, &o.rob.boost,       &o.rob.boost_var,
                                  &o.rob.motion_factor, &o.rob.unb_factor, &o.rob.unb_scale, &o.rob.unb_offset,
                                  &o.rob.fvs_green,  &o.rob.fvs_rgb,    &o.rob.green_ratio, &o.rob.dilate_bias,
                                  &o.rob.dilate_div, &o.rob.noise_mult, &o.rob.wscale_mult};
    for (int i = 0; i < kMfsr98RobCount; ++i) *rv[i] = cfg.mfsr98_rob[i] >= 0.0f ? cfg.mfsr98_rob[i] : -1.0f;
    o.kern.k_detail = cfg.mfsr98_k_detail > 0.0f ? cfg.mfsr98_k_detail : -1.0f;
    o.kern.k_denoise = cfg.mfsr98_k_denoise > 0.0f ? cfg.mfsr98_k_denoise : -1.0f;
    o.dng_path = dng_path;
    o.dng_tags = tags;
    o.software = std::string("RCam 9.8 MFSR, 2x") + (o.fast ? "" : ", exact") + tuning_text(cfg);
    o.save_masks = false;   // the app's mask is written below (<stem>_robustness.pgm, the format Settings exports)
    std::vector<uint8_t> acc;
    int qw = 0, qh = 0;
    if (cfg.robustness_save_mask)
        o.on_mask = [&](const char* kind, int, const uint8_t* px, int w, int h) {
            if (std::strcmp(kind, "accum") != 0) return;
            acc.assign(px, px + (size_t)w * h);
            qw = w;
            qh = h;
        };
    o.progress = [&](const std::string& s, float f) { if (progress) progress("RCam 9.8 MFSR: " + s, 0.05f + 0.93f * f); };
    std::string err;
    std::unique_ptr<mfm98::MfmDevice98> dev = make_device(o.fast, &err);
    if (!dev) return fail("Metal: " + err);
    mfm98::EngineResult r;
    if (!mfm98::run_mfm98(frames, files, o, *dev, r)) {
        std::printf("RCam 9.8 MFSR failed: %s\n%s\n", r.why.c_str(), r.diag.c_str());
        return fail(r.why.empty() ? std::string("unknown error") : r.why);
    }
    dev.reset();   // the reference pass below makes its own device (GPU memory of this run released first)
    {
        std::lock_guard<std::mutex> lk(g_mu);
        g_last_k[0] = r.k_rcam[0];
        g_last_k[1] = r.k_rcam[1];
        g_last_k_ok = true;
    }
    std::printf("%s", r.diag.c_str());
    if (cfg.robustness_save_mask && progress)
        progress(write_mask_pgm(acc, qw, qh, r.weight_scale, r.frames, r.W, r.H, dng_path) ? "Wrote robustness mask"
                                                                                          : "Robustness mask could not be written",
                 0.99f);
    char line[320];
    using ER = mfm98::EngineResult;   // where the time went (merge = waiting for the GPU's merge + resolve bands)
    std::snprintf(line, sizeof line, "RCam 9.8 MFSR: %d frames %dx%d -> %dx%d, base frame %d, SNR %.2f, k_detail %.3g k_denoise %.3g, %.1f s "
                  "(setup %.1f, align + robustness %.1f, merge %.1f, CPU resolve %.1f, write %.1f, checks %.1f)",
                  r.frames, r.W, r.H, r.OW, r.OH, r.base_index, (double)r.snr, (double)r.k_used[0], (double)r.k_used[1], r.seconds,
                  r.t[ER::kTSelect] + r.t[ER::kTSetup] + r.t[ER::kTGuide0], r.t[ER::kTAlignWait] + r.t[ER::kTFrames],
                  r.t[ER::kTMerge], r.t[ER::kTResolve], r.t[ER::kTWrite], r.t[ER::kTVerify] + r.t[ER::kTDiag]);
    if (progress) progress(line, 0.995f);
    Image preview(r.PH, r.PW, 3);
    for (size_t i = 0; i < preview.data.size() && i < r.preview.size(); ++i) preview.data[i] = (f32)r.preview[i] / 255.0f;
    if (cfg.mfsr98_save_reference) {
        // the selected base frame alone through the same engine + settings: fed in twice with frame selection off, the
        // copy aligns at zero motion and adds only the base frame's own samples
        const int b = r.base_index;
        std::string e2;
        bool ok = b >= 0 && b < (int)frames.size() && reload && reload(b, frames[(size_t)b], &e2);
        if (!ok && e2.empty()) e2 = "cannot re-read the base frame";
        if (ok) {
            std::vector<mfm98::RawFrame> two(2, frames[(size_t)b]);
            std::vector<mfm98::RawFrame>().swap(frames);   // only the base frame is needed any more
            std::vector<std::string> files2;
            if (!files.empty()) files2.assign(2, files[(size_t)b]);
            mfm98::EngineOptions ro = o;
            ro.frame_selection = false;
            ro.dense_flow = nullptr;   // the base frame against its own copy: the 9.8 aligner (zero motion), no model run
            ro.dng_path = ref_dng;
            ro.on_mask = nullptr;
            ro.on_rgb = nullptr;
            ro.software = std::string("RCam 9.8 MFSR, 2x") + (o.fast ? "" : ", exact") + ", reference frame alone (frame " + std::to_string(b + 1) + ")" + tuning_text(cfg);
            ro.progress = [&](const std::string& s, float f) { if (progress) progress("Reference frame: " + s, f); };
            std::unique_ptr<mfm98::MfmDevice98> d2 = make_device(ro.fast, &e2);
            mfm98::EngineResult r2;
            ok = d2 && mfm98::run_mfm98(two, files2, ro, *d2, r2);
            if (d2 && !ok) e2 = r2.why.empty() ? std::string("unknown error") : r2.why;
        }
        if (!ok) std::remove(ref_dng.c_str());
        if (progress) progress(ok ? "Wrote reference frame DNG (frame " + std::to_string(b + 1) + ")" : "Reference frame DNG failed: " + e2, 0.999f);
    }
    if (progress) progress("Done", 1.f);
    return preview;
}

}  // namespace

const char* mfsr98_rob_name(int i) { return i >= 0 && i < kMfsr98RobCount ? kRobNames[i] : ""; }

bool mfsr98_last_kernel_values(float k[2]) {
    std::lock_guard<std::mutex> lk(g_mu);
    if (!g_last_k_ok) return false;
    k[0] = g_last_k[0];
    k[1] = g_last_k[1];
    return true;
}

Image process_burst_mfsr98_paths(const std::vector<std::string>& paths, const Config& cfg, const std::string& dng_path,
                                 const ProgressFn& progress, std::string* why) {
    if (paths.size() < 2) { if (why) *why = "needs at least 2 frames"; return Image(); }
    if (!resources_ok(cfg, why)) return Image();
    // the first 8 files in burst order (the reference program sorts its folder by name = capture order)
    const size_t n = std::min<size_t>(paths.size(), 8);
    std::vector<mfm98::RawFrame> frames(n);
    for (size_t k = 0; k < n; ++k) {
        if (progress) progress("RCam 9.8 MFSR: reading frame " + std::to_string(k + 1), 0.04f * (float)k / (float)n);
        if (!mfm98::read_raw_frame(paths[k], frames[k])) { if (why) *why = "cannot read " + paths[k]; return Image(); }
    }
    const std::vector<std::string> used(paths.begin(), paths.begin() + (long)n);
    const ReloadFn reload = [&used](int k, mfm98::RawFrame& f, std::string* e) {
        if (mfm98::read_raw_frame(used[(size_t)k], f)) return true;
        if (e) *e = "cannot read " + used[(size_t)k];
        return false;
    };
    return run(frames, used, std::vector<mfm98::DngTag>(), reload, cfg, dng_path, progress, why);
}

Image process_burst_mfsr98_loader(int frame_count, const RawFrameLoaderFn& loader, const Config& cfg_in,
                                  const std::string& dng_path, const ProgressFn& progress, std::string* why) {
    auto fail = [&](const std::string& m) {
        if (why) *why = m;
        return Image();
    };
    if (frame_count < 2 || !loader) return fail("needs at least 2 frames");
    if (!resources_ok(cfg_in, why)) return Image();
    const int n = std::min(frame_count, 8);
    Config work = cfg_in;
    work.burst_frame_count = frame_count;
    std::vector<mfm98::RawFrame> frames((size_t)n);
    int W = 0, H = 0;
    // frame k's pixels, exposure time and ISO into f (the metadata below is the burst's, set once)
    auto load_px = [&](int k, Config& lc, bool first, mfm98::RawFrame& f) -> std::string {
        Image im = loader(k, lc, first, H, W);
        if (im.h <= 0 || im.w <= 0) return "frame " + std::to_string(k + 1) + " could not be decoded";
        if (first) { H = im.h; W = im.w; }
        if (im.h != H || im.w != W) return "frame " + std::to_string(k + 1) + " differs in size from the first";
        if (!im.dn || im.dn->size() != (size_t)W * H) return "frame " + std::to_string(k + 1) + ": its sensor values are missing";
        if (!(im.shutter_s > 0.0) || !(im.iso > 0.0)) return "frame " + std::to_string(k + 1) + " has no exposure time / ISO";
        f.w = W;
        f.h = H;
        f.px.assign(im.dn->begin(), im.dn->end());
        f.exp_s = im.shutter_s;
        f.iso = (int)std::lround(im.iso);
        return std::string();
    };
    for (int k = 0; k < n; ++k) {
        if (progress) progress("RCam 9.8 MFSR: reading frame " + std::to_string(k + 1), 0.04f * (float)k / (float)n);
        Config c = work;
        Config& lc = k == 0 ? work : c;   // the first frame fills `work` with the burst's metadata
        const std::string e = load_px(k, lc, k == 0, frames[(size_t)k]);
        if (!e.empty()) return fail(e);
    }
    // the reference's metadata (the loader filled `work` with the first frame's): what the reference program reads from
    // the DNG -- per-site black levels, white level, AsShotNeutral, the NoiseProfile's first pair, the CFA
    if (!work.has_black_levels || !(work.white_level > 0.f)) return fail("no black / white levels");
    if (work.noise_profile_pairs < 1) return fail("needs the DNG NoiseProfile");
    double neutral[3];
    for (int c = 0; c < 3; ++c) {
        double v = work.has_as_shot_neutral ? work.as_shot_neutral[c] : 0.0;
        if (!(v > 0.0) || !std::isfinite(v)) {   // no AsShotNeutral: 1 / the camera white balance (as core/rob84s)
            const double w = (double)work.white_balance[c];
            if (!(w > 0.0) || !std::isfinite(w)) return fail("no white balance");
            v = 1.0 / w;
        }
        neutral[c] = v;
    }
    for (mfm98::RawFrame& f : frames) {
        for (int i = 0; i < 2; ++i)
            for (int j = 0; j < 2; ++j) {
                const int c = std::max(0, std::min(2, (int)work.cfa.p[i][j]));
                f.cfa[i][j] = c;
                f.black[i * 2 + j] = work.black_levels[c];
            }
        f.white = (int)std::lround(work.white_level);
        for (int c = 0; c < 3; ++c) f.neutral[c] = neutral[c];
        f.noise_s = work.noise_profile_raw[0];
        f.noise_o = work.noise_profile_raw[1];
    }
    // IFD0 tags of the output from the capture: camera, orientation, colour matrix, AsShotNeutral
    std::vector<mfm98::DngTag> tags;
    if (!work.camera_make.empty()) tags.push_back(mfm98::dng_tag_ascii(271, work.camera_make));
    if (!work.camera_model.empty()) {
        tags.push_back(mfm98::dng_tag_ascii(272, work.camera_model));
        tags.push_back(mfm98::dng_tag_ascii(50708, (work.camera_make.empty() ? std::string() : work.camera_make + " ") +
                                                       work.camera_model));
    }
    tags.push_back(mfm98::dng_tag_short(274, {(uint16_t)std::max(1, std::min(8, work.orientation))}));
    if (work.has_color_matrix) {
        std::vector<int32_t> m;
        for (int i = 0; i < 9; ++i) {
            m.push_back((int32_t)std::lround(work.color_matrix[i] * 10000.0));
            m.push_back(10000);
        }
        tags.push_back(mfm98::dng_tag_srational(50721, m));
        tags.push_back(mfm98::dng_tag_short(50778, {21}));   // D65 (the capture metadata does not name it)
    }
    {
        std::vector<uint32_t> nn;
        for (int c = 0; c < 3; ++c) {
            nn.push_back((uint32_t)std::llround(neutral[c] * 1000000000.0));
            nn.push_back(1000000000u);
        }
        tags.push_back(mfm98::dng_tag_rational(50728, nn));
    }
    tags.push_back(mfm98::dng_tag_short(50831, {1}));   // ColorimetricReference
    // the reference pass: frame k's pixels again (the engine consumed them; its metadata fields are kept)
    const ReloadFn reload = [&](int k, mfm98::RawFrame& f, std::string* e) {
        Config c = work;
        const std::string m = load_px(k, c, false, f);
        if (m.empty()) return true;
        if (e) *e = m;
        return false;
    };
    return run(frames, std::vector<std::string>(), tags, reload, work, dng_path, progress, why);
}

}  // namespace hhsr
