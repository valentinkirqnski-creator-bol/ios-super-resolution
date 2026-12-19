// RCam 6.1 MFM: the app side (frames in, DNG + masks out). See rcam61_pipeline.h.
#include "rcam61_pipeline.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <functional>
#include <memory>
#include <system_error>

#include "mfm/mfm61_cpu.h"
#include "mfm/mfm61_engine.h"
#if defined(__APPLE__)
#include "mfm/mfm61_metal.h"
#endif

namespace hhsr {

namespace {

// the fast GPU kernels: Metal builds with Exact off; everything else is the exact CPU device
bool use_fast(const Config& c) {
#if defined(__APPLE__)
    return !c.rcam61_exact;
#else
    (void)c;
    return false;
#endif
}

int out_scale(const Config& c) { return c.scale >= 1.5f ? 2 : 1; }

bool resources_ok(const Config& c, std::string* why) {
    if (!use_fast(c) && c.rcam61_alu_path.empty()) {
        if (why) *why = "mfm61_alu.bin is missing from the app bundle (needed by Exact)";
        return false;
    }
    return true;
}

// hhsr: the Metal device also compiles the Handheld MFSR merge kernels (Config::rcam61_hhsr_merge)
std::unique_ptr<mfm61::MfmDevice61> make_device(bool fast, bool hhsr, std::string* err) {
#if defined(__APPLE__)
    if (fast) return mfm61::make_metal_device61(err, hhsr);
#else
    (void)err;
    (void)fast;
    (void)hhsr;
#endif
    return std::unique_ptr<mfm61::MfmDevice61>(new mfm61::CpuDevice61());
}

std::string with_suffix(const std::string& dng_path, const std::string& suffix) {
    namespace fs = std::filesystem;
    const fs::path p(dng_path);
    return (p.parent_path() / (p.stem().string() + suffix)).string();
}

std::string software_text(const Config& c, bool reference_alone) {
    std::string s = std::string("RCam 6.1 MFM, ") + (out_scale(c) == 2 ? "2x" : "1x");
    if (c.rcam61_hhsr_merge) s += ", Handheld MFSR merge";
    if (!use_fast(c)) s += ", exact";
    if (c.rcam61_grid_offset && !reference_alone) s += ", tile grid offset";
    if (reference_alone) s += ", reference frame alone";
    return s;
}

// frame 0 again with its pixels (the engine consumed them): the Save Reference Frame pass
using ReloadFn = std::function<bool(mfm61::RawFrame&, std::string*)>;

// frames: decoded raw frames in capture order (frame 0 = the base frame); files: their DNGs (empty for captured frames);
// tags: IFD0 tags of the output (empty with files: the base DNG's own); crop_zoom: the engine's digital-zoom crop
Image run(std::vector<mfm61::RawFrame>& frames, const std::vector<std::string>& files, const std::vector<mfm61::DngTag>& tags,
          double crop_zoom, const ReloadFn& reload, const Config& cfg, const std::string& dng_path, const ProgressFn& progress,
          std::string* why) {
    auto fail = [&](const std::string& m) {
        if (why) *why = m;
        return Image();
    };
    const std::string ref_dng = with_suffix(dng_path, "_reference.dng");
    std::remove(ref_dng.c_str());   // never a file of an earlier run beside this output
    mfm61::EngineOptions o;
    o.scale = out_scale(cfg);
    o.crop_zoom = crop_zoom;
    o.fast = use_fast(cfg);
    o.alu_path = cfg.rcam61_alu_path;
    o.grid_offset = cfg.rcam61_grid_offset;
    o.hhsr_merge = cfg.rcam61_hhsr_merge;
    o.max_frames = cfg.rcam61_enabled ? kRcam61MaxFrames : 1;   // off: the base frame alone through the engine
    o.dng_path = dng_path;
    o.dng_tags = tags;
    o.software = software_text(cfg, !cfg.rcam61_enabled);
    if (cfg.robustness_save_mask && cfg.rcam61_enabled) o.mask_prefix = with_suffix(dng_path, "_robustness");
    o.progress = [&](const std::string& s, float f) { if (progress) progress("RCam 6.1 MFM: " + s, 0.05f + 0.9f * f); };
    std::string err;
    std::unique_ptr<mfm61::MfmDevice61> dev = make_device(o.fast, o.hhsr_merge, &err);
    if (!dev) return fail("Metal: " + err);
    mfm61::EngineResult r;
    if (!mfm61::run_mfm61(frames, files, o, *dev, r)) {
        std::printf("RCam 6.1 MFM failed: %s\n", r.why.c_str());
        return fail(r.why.empty() ? std::string("unknown error") : r.why);
    }
    dev.reset();   // the reference pass below makes its own device (this run's GPU memory released first)
    std::printf("%s", r.diag.c_str());
    if (cfg.robustness_save_mask && cfg.rcam61_enabled && progress)
        progress(r.frames < 2 ? std::string("Robustness mask: only one frame was merged")
                              : "Wrote robustness mask (" + std::to_string(r.mask_files.size()) + " file)",
                 0.96f);
    char line[400];
    using ER = mfm61::EngineResult;
    std::snprintf(line, sizeof line,
                  "RCam 6.1 MFM: %d of %d frames %dx%d -> %dx%d, SNR %.2f, %.1f s (setup %.1f, align %.1f + frame passes %.1f "
                  "(overlapped), %s %.1f, write %.1f)%s",
                  r.frames, r.frames_in, r.W, r.H, r.OW, r.OH, (double)r.snr, r.seconds, r.t[ER::kTSetup], r.t[ER::kTAlign],
                  r.t[ER::kTFrames], o.hhsr_merge ? "Handheld MFSR merge" : "merge + denoise", r.t[ER::kTMerge],
                  r.t[ER::kTWrite], o.fast ? "" : ", exact");
    if (progress) progress(line, 0.97f);
    Image preview(r.PH, r.PW, 3);
    for (size_t i = 0; i < preview.data.size() && i < r.preview.size(); ++i) preview.data[i] = (f32)r.preview[i] / 255.0f;
    if (cfg.rcam61_save_reference) {
        std::string e2;
        bool ok = false;
        if (!cfg.rcam61_enabled) {   // the output already is the base frame alone through the same engine
            std::error_code ec;
            ok = std::filesystem::copy_file(dng_path, ref_dng, std::filesystem::copy_options::overwrite_existing, ec);
            if (!ok) e2 = "cannot copy the DNG: " + ec.message();
        } else {
            std::vector<mfm61::RawFrame> one(1);
            std::vector<mfm61::RawFrame>().swap(frames);
            ok = reload && reload(one[0], &e2);
            if (!ok && e2.empty()) e2 = "cannot re-read the base frame";
            if (ok) {
                mfm61::EngineOptions ro = o;
                ro.max_frames = 1;
                ro.dng_path = ref_dng;
                ro.mask_prefix.clear();
                ro.software = software_text(cfg, true);
                ro.progress = [&](const std::string& s, float f) { if (progress) progress("Reference frame: " + s, f); };
                std::vector<std::string> files1;
                if (!files.empty()) files1.push_back(files[0]);
                std::unique_ptr<mfm61::MfmDevice61> d2 = make_device(ro.fast, ro.hhsr_merge, &e2);
                mfm61::EngineResult r2;
                ok = d2 && mfm61::run_mfm61(one, files1, ro, *d2, r2);
                if (d2 && !ok) e2 = r2.why.empty() ? std::string("unknown error") : r2.why;
            }
        }
        if (!ok) std::remove(ref_dng.c_str());
        if (progress) progress(ok ? std::string("Wrote reference frame DNG") : "Reference frame DNG failed: " + e2, 0.99f);
    }
    if (progress) progress("Done", 1.f);
    return preview;
}

}  // namespace

Image process_burst_rcam61_paths(const std::vector<std::string>& paths, const Config& cfg, const std::string& dng_path,
                                 const ProgressFn& progress, std::string* why) {
    if (paths.empty()) { if (why) *why = "no frames"; return Image(); }
    if (!resources_ok(cfg, why)) return Image();
    // the first frames in burst order (frame 0 = the base frame); Merge off: the base frame alone
    const size_t n = std::min<size_t>(paths.size(), cfg.rcam61_enabled ? (size_t)kRcam61MaxFrames : 1);
    std::vector<mfm61::RawFrame> frames(n);
    for (size_t k = 0; k < n; ++k) {
        if (progress) progress("RCam 6.1 MFM: reading frame " + std::to_string(k + 1), 0.05f * (float)k / (float)n);
        if (!mfm61::read_raw_frame(paths[k], frames[k])) { if (why) *why = "cannot read " + paths[k]; return Image(); }
    }
    const std::vector<std::string> used(paths.begin(), paths.begin() + (long)n);
    const ReloadFn reload = [&used](mfm61::RawFrame& f, std::string* e) {
        if (mfm61::read_raw_frame(used[0], f)) return true;
        if (e) *e = "cannot read " + used[0];
        return false;
    };
    return run(frames, used, std::vector<mfm61::DngTag>(), std::max(1.0, (double)cfg.input_crop_zoom), reload, cfg, dng_path,
               progress, why);
}

Image process_burst_rcam61_loader(int frame_count, const RawFrameLoaderFn& loader, const Config& cfg_in,
                                  const std::string& dng_path, const ProgressFn& progress, std::string* why) {
    auto fail = [&](const std::string& m) {
        if (why) *why = m;
        return Image();
    };
    if (frame_count < 1 || !loader) return fail("no frames");
    if (!resources_ok(cfg_in, why)) return Image();
    const int n = std::min(frame_count, cfg_in.rcam61_enabled ? kRcam61MaxFrames : 1);
    Config work = cfg_in;
    work.burst_frame_count = frame_count;
    std::vector<mfm61::RawFrame> frames((size_t)n);
    int W = 0, H = 0;
    // frame k's pixels, exposure time and ISO into f (the metadata below is the burst's, set once)
    auto load_px = [&](int k, Config& lc, bool first, mfm61::RawFrame& f) -> std::string {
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
        if (progress) progress("RCam 6.1 MFM: reading frame " + std::to_string(k + 1), 0.05f * (float)k / (float)n);
        Config c = work;
        Config& lc = k == 0 ? work : c;   // the first frame fills `work` with the burst's metadata
        const std::string e = load_px(k, lc, k == 0, frames[(size_t)k]);
        if (!e.empty()) return fail(e);
    }
    // the metadata the engine reads (the loader filled `work` with the first frame's): per-site black levels, white
    // level, AsShotNeutral, the NoiseProfile's first pair, the CFA
    if (!work.has_black_levels || !(work.white_level > 0.f)) return fail("no black / white levels");
    if (work.noise_profile_pairs < 1) return fail("needs the DNG NoiseProfile");
    double neutral[3];
    for (int c = 0; c < 3; ++c) {
        double v = work.has_as_shot_neutral ? work.as_shot_neutral[c] : 0.0;
        if (!(v > 0.0) || !std::isfinite(v)) {   // no AsShotNeutral: 1 / the camera white balance
            const double w = (double)work.white_balance[c];
            if (!(w > 0.0) || !std::isfinite(w)) return fail("no white balance");
            v = 1.0 / w;
        }
        neutral[c] = v;
    }
    auto set_meta = [&](mfm61::RawFrame& f) {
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
    };
    for (mfm61::RawFrame& f : frames) set_meta(f);
    // IFD0 tags of the output from the capture: camera, orientation, colour matrix, AsShotNeutral
    std::vector<mfm61::DngTag> tags;
    if (!work.camera_make.empty()) tags.push_back(mfm61::dng_tag_ascii(271, work.camera_make));
    if (!work.camera_model.empty()) {
        tags.push_back(mfm61::dng_tag_ascii(272, work.camera_model));
        tags.push_back(mfm61::dng_tag_ascii(50708, (work.camera_make.empty() ? std::string() : work.camera_make + " ") +
                                                       work.camera_model));
    }
    tags.push_back(mfm61::dng_tag_short(274, {(uint16_t)std::max(1, std::min(8, work.orientation))}));
    if (work.has_color_matrix) {
        std::vector<int32_t> m;
        for (int i = 0; i < 9; ++i) {
            m.push_back((int32_t)std::lround(work.color_matrix[i] * 10000.0));
            m.push_back(10000);
        }
        tags.push_back(mfm61::dng_tag_srational(50721, m));
        tags.push_back(mfm61::dng_tag_short(50778, {21}));   // D65 (the capture metadata does not name it)
    }
    {
        std::vector<uint32_t> nn;
        for (int c = 0; c < 3; ++c) {
            nn.push_back((uint32_t)std::llround(neutral[c] * 1000000000.0));
            nn.push_back(1000000000u);
        }
        tags.push_back(mfm61::dng_tag_rational(50728, nn));
    }
    tags.push_back(mfm61::dng_tag_short(50831, {1}));   // ColorimetricReference
    // the reference pass: frame 0's pixels again (the engine consumed them)
    const ReloadFn reload = [&](mfm61::RawFrame& f, std::string* e) {
        Config c = work;
        const std::string m = load_px(0, c, false, f);
        if (!m.empty()) {
            if (e) *e = m;
            return false;
        }
        set_meta(f);
        return true;
    };
    // the bridge's loader already returns the digital-zoom crop (Config::input_crop_zoom): the engine merges it whole
    return run(frames, std::vector<std::string>(), tags, 1.0, reload, work, dng_path, progress, why);
}

}  // namespace hhsr
