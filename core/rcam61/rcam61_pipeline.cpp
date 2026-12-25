// RCam 6.1 MFM: the app side (frames in, DNG + masks out). See rcam61_pipeline.h.
#include "rcam61_pipeline.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <functional>
#include <memory>
#include <mutex>
#include <system_error>

#include "../dng_writer.h"
#include "mfm/mfm61_cpu.h"
#include "mfm/mfm61_engine.h"
#if defined(__APPLE__)
#include "mfm/mfm61_metal.h"
#endif

namespace hhsr {

namespace {

// the debug log's engine report of the last burst (rcam61_take_report)
std::mutex g_report_mu;
std::string g_report;
void report_clear() {
    std::lock_guard<std::mutex> lk(g_report_mu);
    g_report.clear();
}
void report_add(const std::string& s) {
    std::lock_guard<std::mutex> lk(g_report_mu);
    g_report += s;
}
std::string report_ms(const char* what, double seconds) {
    char b[120];
    std::snprintf(b, sizeof b, "%s: %.1f ms\n", what, seconds * 1000.0);
    return b;
}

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

// wronski: the Metal device also compiles the Wronski merge kernels (Config::rcam61_hhsr_merge)
std::unique_ptr<mfm61::MfmDevice61> make_device(bool fast, bool wronski, std::string* err) {
#if defined(__APPLE__)
    if (fast) return mfm61::make_metal_device61(err, wronski);
#else
    (void)err;
    (void)fast;
    (void)wronski;
#endif
    return std::unique_ptr<mfm61::MfmDevice61>(new mfm61::CpuDevice61());
}

std::string with_suffix(const std::string& dng_path, const std::string& suffix) {
    namespace fs = std::filesystem;
    const fs::path p(dng_path);
    return (p.parent_path() / (p.stem().string() + suffix)).string();
}

// Every <stem>_robustness*.png beside the output, from any earlier run: imports reuse one output name in a shared
// folder, and builds before the accumulated-mask-only change wrote one PNG per frame there. The app saves the PNGs it
// finds next to the output, so without this an old run's per-frame masks went to Photos again with every new shot.
void remove_old_masks(const std::string& dng_path) {
    namespace fs = std::filesystem;
    const fs::path p(dng_path);
    const std::string prefix = p.stem().string() + "_robustness";
    std::error_code ec;
    fs::directory_iterator it(p.parent_path().empty() ? fs::path(".") : p.parent_path(), ec);
    if (ec) return;
    std::vector<fs::path> old;
    for (const fs::directory_entry& e : it) {
        const std::string n = e.path().filename().string();
        if (n.size() >= prefix.size() + 4 && n.compare(0, prefix.size(), prefix) == 0 &&
            n.compare(n.size() - 4, 4, ".png") == 0)
            old.push_back(e.path());
    }
    for (const fs::path& f : old) fs::remove(f, ec);
}

std::string software_text(const Config& c, bool reference_alone) {
    std::string s = std::string("RCam 6.1 MFM, ") + (out_scale(c) == 2 ? "2x" : "1x");
    if (c.rcam61_hhsr_merge) {
        s += ", Wronski merge";
        if (c.rcam61_wr_k_detail != 0.17f || c.rcam61_wr_k_denoise != 1.0f) {
            char b[96];
            std::snprintf(b, sizeof b, " (k_detail %.2f, k_denoise %.2f)", (double)c.rcam61_wr_k_detail,
                          (double)c.rcam61_wr_k_denoise);
            s += b;
        }
    }
    if (!use_fast(c)) s += ", exact";
    if (c.rcam61_grid_offset && !reference_alone) s += ", tile grid offset";
    if (c.rcam61_grid_offset && c.rcam61_grid_offset_fix3 && !reference_alone) s += ", frame 3 grid separated";
    if (c.rcam61_centred_lookup && !reference_alone) s += ", centred flow lookup";
    if (c.rcam61_prealign && !reference_alone) s += ", global pre-alignment";
    if (c.rcam61_rigid_flow && !reference_alone) s += ", rigid flow";
    if (c.rcam61_robustness_off && !reference_alone) s += ", robustness off";
    if (c.rcam61_green_impact != 10.0f && !reference_alone) {
        char b[64];
        std::snprintf(b, sizeof b, ", green difference impact %.1f", (double)c.rcam61_green_impact);
        s += b;
    }
    if (reference_alone) s += ", reference frame alone";
    return s;
}

// The Wronski merge's DNG (Config::rcam61_hhsr_merge, the output and the Save Reference Frame file): written the way that
// pipeline wrote its merge, pipeline_paths.cpp's DngStreamWriter::open: LinearRaw RGB16 in IFD0, black 0 / white 65535,
// the engine's rows as they are (camera RGB, un-white-balanced: highlight headroom on), AsShotNeutral = 1 / cam_mul,
// ColorMatrix1 = LibRaw's cam_xyz (D65), the cam_mul + rgb_cam private tag, make / model / orientation as LibRaw reports
// them, Exif from the capture fields, Config::dng_codec. No camera profile (forward matrices, hue / sat or look tables,
// baseline exposure): that pipeline wrote none. The engine itself writes no DNG then (EngineOptions::on_rgb feeds this).
struct WrDng {
    Config m;
    DngStreamWriter w;
    bool opened = false, failed = false;
    std::string path;
};
Config wr_meta(const Config& cfg, const mfm61::RawFrame& f) {
    Config m = cfg;
    m.camera_make = f.make;
    m.camera_model = f.model;
    m.orientation = f.orientation;
    m.has_color_matrix = f.has_cam_xyz;
    m.has_cam_to_srgb = f.has_rgb_cam;
    for (int i = 0; i < 9; ++i) {
        m.color_matrix[i] = f.cam_xyz[i];
        m.cam_to_srgb[i] = f.rgb_cam[i];
    }
    bool wb_ok = true;   // core/raw_io.cpp: impossible white balance -> 1, 1, 1
    for (int c = 0; c < 3; ++c) wb_ok = wb_ok && std::isfinite(f.cam_mul[c]) && f.cam_mul[c] > 0.f;
    for (int c = 0; c < 3; ++c) m.white_balance[c] = wb_ok ? f.cam_mul[c] : 1.f;
    m.raw_prewhitened = true;
    m.bake_srgb = false;
    m.dng_store_unwhitened = true;   // the engine stores the rows un-white-balanced
    return m;
}
// the engine's rows (EngineOptions::on_rgb) into d's file; r: the run's result (its output size, set before the rows)
void wr_attach(mfm61::EngineOptions& eo, WrDng& d, const std::string& path, const mfm61::EngineResult& r) {
    d.path = path;
    eo.dng_path.clear();
    eo.on_rgb = [&d, &r](int, int rows, const uint16_t* rgb) {
        if (d.failed) return;
        if (!d.opened) {
            const Config& m = d.m;
            const CaptureExif ex = DngStreamWriter::exif_from_config(m);
            const std::string model = m.camera_model.empty() ? std::string("HandheldSR-x2") : m.camera_model;
            const std::string make = m.camera_make.empty() ? std::string("HandheldSR") : m.camera_make;
            if (!d.w.open(d.path, r.OW, r.OH, model, m.orientation, m.has_color_matrix ? m.color_matrix : nullptr, m.white_balance,
                          m.bake_srgb, make, m.has_cam_to_srgb ? m.cam_to_srgb : nullptr,
                          m.raw_prewhitened && !dng_unwhiten_active(m, 3), m.dng_codec, &ex, m.num_threads)) {
                d.failed = true;
                return;
            }
            d.opened = true;
        }
        if (!d.w.write_rows(rgb, rows)) d.failed = true;
    };
}
// after the run: the file finished, or removed (false) when anything failed
bool wr_finish(WrDng& d, bool run_ok, std::string* why) {
    bool ok = run_ok && d.opened && !d.failed;
    if (d.opened) ok = d.w.close() && ok;
    if (!ok) {
        std::remove(d.path.c_str());
        if (run_ok && why) *why = "cannot write the DNG " + d.path;
    }
    return ok;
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
    remove_old_masks(dng_path);
    mfm61::EngineOptions o;
    o.scale = out_scale(cfg);
    o.crop_zoom = crop_zoom;
    o.fast = use_fast(cfg);
    o.alu_path = cfg.rcam61_alu_path;
    o.grid_offset = cfg.rcam61_grid_offset;
    o.grid_offset_fix3 = cfg.rcam61_grid_offset_fix3;
    o.centred_lookup = cfg.rcam61_centred_lookup;
    o.prealign = cfg.rcam61_prealign;
    o.rigid_flow = cfg.rcam61_rigid_flow;
    o.robustness_off = cfg.rcam61_robustness_off;
    o.green_impact = cfg.rcam61_green_impact;
    o.wronski_merge = cfg.rcam61_hhsr_merge;
    o.wr_k_detail = cfg.rcam61_wr_k_detail;
    o.wr_k_denoise = cfg.rcam61_wr_k_denoise;
    o.max_frames = cfg.rcam61_enabled ? kRcam61MaxFrames : 1;   // off: the base frame alone through the engine
    o.dng_path = dng_path;
    o.dng_tags = tags;
    o.software = software_text(cfg, !cfg.rcam61_enabled);
    if (cfg.robustness_save_mask && cfg.rcam61_enabled) o.mask_prefix = with_suffix(dng_path, "_robustness");
    o.progress = [&](const std::string& s, float f) { if (progress) progress("RCam 6.1 MFM: " + s, 0.05f + 0.9f * f); };
    std::string err;
    const double t_dev = mfm61::prof_now();
    std::unique_ptr<mfm61::MfmDevice61> dev = make_device(o.fast, o.wronski_merge, &err);
    report_add(report_ms(o.fast ? "Device setup + shader compilation" : "Device setup", mfm61::prof_now() - t_dev));
    if (!dev) return fail("Metal: " + err);
    mfm61::EngineResult r;
    const bool wr_dng = cfg.rcam61_hhsr_merge;
    WrDng wd;
    if (wr_dng) {
        wd.m = wr_meta(cfg, frames[0]);
        wr_attach(o, wd, dng_path, r);
    }
    const Config wr_m = wd.m;   // the Save Reference Frame pass writes with the same metadata
    const bool run_ok = mfm61::run_mfm61(frames, files, o, *dev, r);
    report_add(mfm61::engine_report(r, *dev) + "\nEngine diagnostics\n" + r.diag);
    std::string werr;
    if (wr_dng && !wr_finish(wd, run_ok, &werr)) {
        if (run_ok) return fail(werr);
    }
    if (!run_ok) {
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
                  r.t[ER::kTFrames], o.wronski_merge ? "Wronski merge" : "merge + denoise", r.t[ER::kTMerge],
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
                std::unique_ptr<mfm61::MfmDevice61> d2 = make_device(ro.fast, ro.wronski_merge, &e2);
                mfm61::EngineResult r2;
                WrDng wd2;
                if (wr_dng) {
                    wd2.m = wr_m;
                    wr_attach(ro, wd2, ref_dng, r2);
                }
                ok = d2 && mfm61::run_mfm61(one, files1, ro, *d2, r2);
                if (d2) report_add("\n--- Save Reference Frame pass ---\n" + mfm61::engine_report(r2, *d2));
                if (d2 && !ok) e2 = r2.why.empty() ? std::string("unknown error") : r2.why;
                if (wr_dng && d2) ok = wr_finish(wd2, ok, &e2) && ok;
            }
        }
        if (!ok) std::remove(ref_dng.c_str());
        if (progress) progress(ok ? std::string("Wrote reference frame DNG") : "Reference frame DNG failed: " + e2, 0.99f);
    }
    if (progress) progress("Done", 1.f);
    return preview;
}

}  // namespace

std::string rcam61_take_report() {
    std::lock_guard<std::mutex> lk(g_report_mu);
    std::string s;
    s.swap(g_report);
    return s;
}

Image process_burst_rcam61_paths(const std::vector<std::string>& paths, const Config& cfg, const std::string& dng_path,
                                 const ProgressFn& progress, std::string* why) {
    report_clear();
    if (paths.empty()) { if (why) *why = "no frames"; return Image(); }
    if (!resources_ok(cfg, why)) return Image();
    // the first frames in burst order (frame 0 = the base frame); Merge off: the base frame alone
    const size_t n = std::min<size_t>(paths.size(), cfg.rcam61_enabled ? (size_t)kRcam61MaxFrames : 1);
    std::vector<mfm61::RawFrame> frames(n);
    const double t_read = mfm61::prof_now();
    for (size_t k = 0; k < n; ++k) {
        if (progress) progress("RCam 6.1 MFM: reading frame " + std::to_string(k + 1), 0.05f * (float)k / (float)n);
        if (!mfm61::read_raw_frame(paths[k], frames[k])) { if (why) *why = "cannot read " + paths[k]; return Image(); }
    }
    report_add(report_ms("Reading the frames", mfm61::prof_now() - t_read));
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
    report_clear();
    if (frame_count < 1 || !loader) return fail("no frames");
    if (!resources_ok(cfg_in, why)) return Image();
    const int n = std::min(frame_count, cfg_in.rcam61_enabled ? kRcam61MaxFrames : 1);
    Config work = cfg_in;
    work.burst_frame_count = frame_count;
    std::vector<mfm61::RawFrame> frames((size_t)n);
    const double t_read = mfm61::prof_now();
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
    report_add(report_ms("Reading the frames", mfm61::prof_now() - t_read));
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
        f.noise_pairs = work.noise_profile_pairs;
        for (int i = 0; i < 6 && i < 2 * work.noise_profile_pairs; ++i) f.noise_prof[i] = work.noise_profile_raw[i];
        // the camera metadata the Wronski merge's DNG carries: the loader's (core/raw_io.cpp, LibRaw) fields
        f.make = work.camera_make;
        f.model = work.camera_model;
        f.orientation = work.orientation;
        f.has_cam_xyz = work.has_color_matrix;
        f.has_rgb_cam = work.has_cam_to_srgb;
        for (int i = 0; i < 9; ++i) {
            f.cam_xyz[i] = work.color_matrix[i];
            f.rgb_cam[i] = work.cam_to_srgb[i];
        }
        for (int c = 0; c < 3; ++c) f.cam_mul[c] = work.white_balance[c];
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
