// RCam 8.4 MFSR: the app side (frames in, 2x DNG + mask out). See mfsr84_pipeline.h.
#include "mfsr84_pipeline.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <memory>
#include <mutex>

#include "mfm/mfm84_engine.h"
#if defined(__APPLE__)
#include "mfm/mfm84_metal.h"
#else
#include "mfm/mfm84_cpu.h"
#endif

namespace hhsr {

namespace {

const char* const kRobNames[kMfsr84RobCount] = {"mult_rgb",  "mult_green", "boost",       "boost_var",   "motion_factor",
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

// ", tuned: ..." for the DNG's Software tag when any value is not RCam's own
std::string tuning_text(const Config& c) {
    std::string s;
    for (int i = 0; i < kMfsr84RobCount; ++i)
        if (c.mfsr84_rob[i] >= 0.0f) s += std::string(s.empty() ? "" : " ") + kRobNames[i] + " " + fmt_g(c.mfsr84_rob[i]);
    if (c.mfsr84_k_detail > 0.0f) s += std::string(s.empty() ? "" : " ") + "k_detail " + fmt_g(c.mfsr84_k_detail);
    if (c.mfsr84_k_denoise > 0.0f) s += std::string(s.empty() ? "" : " ") + "k_denoise " + fmt_g(c.mfsr84_k_denoise);
    if (!c.rcam_rejection_enabled) s += std::string(s.empty() ? "" : " ") + "robustness off";
    if (!c.mfsr84_resolve) s += std::string(s.empty() ? "" : " ") + "no resolve";
    return s.empty() ? s : ", tuned: " + s;
}

bool resources_ok(const Config& c, std::string* why) {
    const char* m = c.mfsr84_lib_path.empty()
                        ? "RCam 8.4 MFSR needs the RCam 8.4 library: import it in Settings > Robustness > RCam 8.4 MFSR"
                        : c.rcam_rob84_alu_path.empty() ? "mfm84_alu.bin is missing from the app bundle" : nullptr;
    if (m && why) *why = m;
    return m == nullptr;
}

// the engine's accumulated mask as the fraction of frames merged (the engine's own formula, mfm84_engine.cpp:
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

// frames: decoded raw frames in capture order; files: their DNGs (empty for captured frames); tags: IFD0 tags of the
// output (empty with files: the selected base DNG's own)
Image run(std::vector<mfm84::RawFrame>& frames, const std::vector<std::string>& files, const std::vector<mfm84::DngTag>& tags,
          const Config& cfg, const std::string& dng_path, const ProgressFn& progress, std::string* why) {
    auto fail = [&](const std::string& m) {
        if (why) *why = m;
        return Image();
    };
    mfm84::EngineOptions o;
    o.lib_path = cfg.mfsr84_lib_path;
    o.alu_path = cfg.rcam_rob84_alu_path;
    o.mode = mfm84::Mode::Full2x;
    o.max_frames = 8;
    o.frame_selection = true;
    o.resolve = cfg.mfsr84_resolve;
    o.rob.enabled = cfg.rcam_rejection_enabled;
    float* rv[kMfsr84RobCount] = {&o.rob.mult_rgb,   &o.rob.mult_green, &o.rob.boost,       &o.rob.boost_var,
                                  &o.rob.motion_factor, &o.rob.unb_factor, &o.rob.unb_scale, &o.rob.unb_offset,
                                  &o.rob.fvs_green,  &o.rob.fvs_rgb,    &o.rob.green_ratio, &o.rob.dilate_bias,
                                  &o.rob.dilate_div, &o.rob.noise_mult, &o.rob.wscale_mult};
    for (int i = 0; i < kMfsr84RobCount; ++i) *rv[i] = cfg.mfsr84_rob[i] >= 0.0f ? cfg.mfsr84_rob[i] : -1.0f;
    o.kern.k_detail = cfg.mfsr84_k_detail > 0.0f ? cfg.mfsr84_k_detail : -1.0f;
    o.kern.k_denoise = cfg.mfsr84_k_denoise > 0.0f ? cfg.mfsr84_k_denoise : -1.0f;
    o.dng_path = dng_path;
    o.dng_tags = tags;
    o.software = "RCam 8.4 MFSR, 2x" + tuning_text(cfg);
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
    o.progress = [&](const std::string& s, float f) { if (progress) progress("RCam 8.4 MFSR: " + s, 0.05f + 0.93f * f); };
    std::string err;
#if defined(__APPLE__)
    std::unique_ptr<mfm84::MfmDevice84> dev = mfm84::make_metal_device(&err, false);   // the exact GPU model
    if (!dev) return fail("Metal: " + err);
#else
    std::unique_ptr<mfm84::MfmDevice84> dev(new mfm84::CpuDevice84());
#endif
    mfm84::EngineResult r;
    if (!mfm84::run_mfm84(frames, files, o, *dev, r)) {
        std::printf("RCam 8.4 MFSR failed: %s\n%s\n", r.why.c_str(), r.diag.c_str());
        return fail(r.why.empty() ? std::string("unknown error") : r.why);
    }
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
    char line[200];
    std::snprintf(line, sizeof line, "RCam 8.4 MFSR: %d frames %dx%d -> %dx%d, base frame %d, SNR %.2f, k_detail %.3g k_denoise %.3g, %.1f s",
                  r.frames, r.W, r.H, r.OW, r.OH, r.base_index, (double)r.snr, (double)r.k_used[0], (double)r.k_used[1], r.seconds);
    if (progress) progress(line, 0.995f);
    Image preview(r.PH, r.PW, 3);
    for (size_t i = 0; i < preview.data.size() && i < r.preview.size(); ++i) preview.data[i] = (f32)r.preview[i] / 255.0f;
    if (progress) progress("Done", 1.f);
    return preview;
}

}  // namespace

const char* mfsr84_rob_name(int i) { return i >= 0 && i < kMfsr84RobCount ? kRobNames[i] : ""; }

bool mfsr84_last_kernel_values(float k[2]) {
    std::lock_guard<std::mutex> lk(g_mu);
    if (!g_last_k_ok) return false;
    k[0] = g_last_k[0];
    k[1] = g_last_k[1];
    return true;
}

Image process_burst_mfsr84_paths(const std::vector<std::string>& paths, const Config& cfg, const std::string& dng_path,
                                 const ProgressFn& progress, std::string* why) {
    if (paths.size() < 2) { if (why) *why = "needs at least 2 frames"; return Image(); }
    if (!resources_ok(cfg, why)) return Image();
    // the first 8 files in burst order (the reference program sorts its folder by name = capture order)
    const size_t n = std::min<size_t>(paths.size(), 8);
    std::vector<mfm84::RawFrame> frames(n);
    for (size_t k = 0; k < n; ++k) {
        if (progress) progress("RCam 8.4 MFSR: reading frame " + std::to_string(k + 1), 0.04f * (float)k / (float)n);
        if (!mfm84::read_raw_frame(paths[k], frames[k])) { if (why) *why = "cannot read " + paths[k]; return Image(); }
    }
    const std::vector<std::string> used(paths.begin(), paths.begin() + (long)n);
    return run(frames, used, std::vector<mfm84::DngTag>(), cfg, dng_path, progress, why);
}

Image process_burst_mfsr84_loader(int frame_count, const RawFrameLoaderFn& loader, const Config& cfg_in,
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
    std::vector<mfm84::RawFrame> frames((size_t)n);
    int W = 0, H = 0;
    for (int k = 0; k < n; ++k) {
        if (progress) progress("RCam 8.4 MFSR: reading frame " + std::to_string(k + 1), 0.04f * (float)k / (float)n);
        Config c = work;
        Config& lc = k == 0 ? work : c;   // the first frame fills `work` with the burst's metadata
        Image im = loader(k, lc, k == 0, H, W);
        if (im.h <= 0 || im.w <= 0) return fail("frame " + std::to_string(k + 1) + " could not be decoded");
        if (k == 0) { H = im.h; W = im.w; }
        if (im.h != H || im.w != W) return fail("frame " + std::to_string(k + 1) + " differs in size from the first");
        if (!im.dn || im.dn->size() != (size_t)W * H) return fail("frame " + std::to_string(k + 1) + ": its sensor values are missing");
        if (!(im.shutter_s > 0.0) || !(im.iso > 0.0)) return fail("frame " + std::to_string(k + 1) + " has no exposure time / ISO");
        mfm84::RawFrame& f = frames[(size_t)k];
        f.w = W;
        f.h = H;
        f.px.assign(im.dn->begin(), im.dn->end());
        f.exp_s = im.shutter_s;
        f.iso = (int)std::lround(im.iso);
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
    for (mfm84::RawFrame& f : frames) {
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
    std::vector<mfm84::DngTag> tags;
    if (!work.camera_make.empty()) tags.push_back(mfm84::dng_tag_ascii(271, work.camera_make));
    if (!work.camera_model.empty()) {
        tags.push_back(mfm84::dng_tag_ascii(272, work.camera_model));
        tags.push_back(mfm84::dng_tag_ascii(50708, (work.camera_make.empty() ? std::string() : work.camera_make + " ") +
                                                       work.camera_model));
    }
    tags.push_back(mfm84::dng_tag_short(274, {(uint16_t)std::max(1, std::min(8, work.orientation))}));
    if (work.has_color_matrix) {
        std::vector<int32_t> m;
        for (int i = 0; i < 9; ++i) {
            m.push_back((int32_t)std::lround(work.color_matrix[i] * 10000.0));
            m.push_back(10000);
        }
        tags.push_back(mfm84::dng_tag_srational(50721, m));
        tags.push_back(mfm84::dng_tag_short(50778, {21}));   // D65 (the capture metadata does not name it)
    }
    {
        std::vector<uint32_t> nn;
        for (int c = 0; c < 3; ++c) {
            nn.push_back((uint32_t)std::llround(neutral[c] * 1000000000.0));
            nn.push_back(1000000000u);
        }
        tags.push_back(mfm84::dng_tag_rational(50728, nn));
    }
    tags.push_back(mfm84::dng_tag_short(50831, {1}));   // ColorimetricReference
    return run(frames, std::vector<std::string>(), tags, work, dng_path, progress, why);
}

}  // namespace hhsr
