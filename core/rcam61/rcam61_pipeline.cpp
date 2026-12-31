// RCam 6.1 MFM: the app side (frames in, DNG + masks out). See rcam61_pipeline.h.
#include "rcam61_pipeline.h"
#include "hot_pixels61.h"
#include "../rcam71/night/n71_hotpix.h"
#include "../rcam71/night/sr71.h"
#include "../rcam71/night/sr71_lib.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <ctime>
#include <filesystem>
#include <functional>
#include <memory>
#include <mutex>
#include <random>
#include <system_error>
#include <thread>

#include "../dng_writer.h"
#include "mfm/cpu/par61.h"
#include "mfm/frame_select63.h"
#include "mfm/mfm61_cpu.h"
#include "mfm/mfm61_engine.h"
#include "mfm/mfm61_io.h"
#include "../rcam71/finish/f71_lib.h"
#include "../rcam71/mfm/mfm71.h"
#include "../rcam71/mfm/mfm71_device.h"
#if defined(__APPLE__)
#include "mfm/mfm61_metal.h"
#endif

namespace hhsr {

namespace {

// the debug log's engine report of the last burst (rcam61_take_report)
std::mutex g_report_mu;
std::string g_report;
int g_base_index = 0;   // rcam61_last_base_index
int g_frames = 0;       // rcam61_last_frames
std::vector<float> g_counts;   // rcam61_last_counts
int g_counts_w = 0, g_counts_h = 0;
void report_clear() {
    std::lock_guard<std::mutex> lk(g_report_mu);
    g_report.clear();
    g_base_index = 0;
    g_counts.clear();
    g_counts_w = g_counts_h = 0;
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

// Sharpest Reference Frame: RCam 6.3's base frame rule over the burst's first 4 frames, frame 0 being the one nearest the
// shutter press (also in a zero-shutter-lag burst, newest first). RCam lets only frames within 205 ms of that one compete;
// these bursts are slower than that, so the rule gets the frames' order as their time: all of them (4; Night mode: the
// whole burst) compete and the distance
// weight counts frames, as it does at RCam's own steady frame rate. Reads the pixels, black / white levels, CFA, noise
// model, exposure and ISO of the frames.
int choose_base(const std::vector<mfm61::RawFrame>& frames, const Config& cfg) {
    const int n = (int)std::min<size_t>(frames.size(), (size_t)std::max(1, cfg.rcam61_sharp_base_frames));
    if (!cfg.rcam61_sharp_base || n < 2) return 0;
    const double t0 = mfm61::prof_now();
    int min_iso = frames[0].iso;
    for (const mfm61::RawFrame& f : frames) min_iso = std::min(min_iso, f.iso);
    const fs63::Selection s = fs63::select_frames(n, [&](int k, fs63::RawFrame& o) {
        const mfm61::RawFrame& f = frames[(size_t)k];
        if (f.w <= 0 || f.h <= 0 || f.px.size() != (size_t)f.w * f.h) return false;
        o.dn = f.px.data();
        o.w = f.w;
        o.h = f.h;
        o.stride = (size_t)f.w;
        const int a = f.cfa[0][0], b = f.cfa[0][1], c = f.cfa[1][0], d = f.cfa[1][1];
        o.bayer = b == 1 && c == 1 && a == 0 && d == 2 ? 1 : b == 1 && c == 1 && a == 2 && d == 0 ? 2
                  : a == 1 && d == 1 && b == 0 && c == 2 ? 3 : a == 1 && d == 1 && b == 2 && c == 0 ? 4 : 5;
        o.white = f.white;
        for (int i = 0; i < 4; ++i) {
            o.black[i] = f.black[i];
            o.noise_s[i] = (float)f.noise_s;
            o.noise_o[i] = (float)f.noise_o;
        }
        o.exp_ms = (float)(f.exp_s * 1000.0);
        o.analog_gain = min_iso > 0 ? (float)((double)f.iso / (double)min_iso) : 1.f;
        o.ts_ns = (int64_t)k * 1000000;
        return true;
    }, true, false, 0, n);
    const int base = s.ok && s.base >= 0 && s.base < n ? s.base : 0;
    std::string r = "Reference: frame " + std::to_string(base + 1) + " of the burst, the sharpest of the first " + std::to_string(n) + " (score:";
    char b[48];
    for (int k = 0; k < n; ++k) {
        std::snprintf(b, sizeof b, " %.4g", (double)s.objective[(size_t)k]);
        r += b;
    }
    report_add(r + ")\n" + (s.ok ? std::string() : "  not chosen: " + s.why + "\n") + report_ms("Choosing the reference", mfm61::prof_now() - t0));
    std::lock_guard<std::mutex> lk(g_report_mu);
    g_base_index = base;
    return base;
}

// element b to the front, the others in their order
template <class T>
void base_first(std::vector<T>& v, int b) {
    if (b > 0) std::rotate(v.begin(), v.begin() + b, v.begin() + b + 1);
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

// SR Merge: at 2x output only. It runs on the Wronski merge's setup (tables, kernels, DNG writer)
bool use_sr(const Config& c) { return c.rcam61_sr_merge && out_scale(c) == 2; }
bool use_wr(const Config& c) { return c.rcam61_hhsr_merge || use_sr(c); }

bool resources_ok(const Config& c, std::string* why) {
    if (!use_fast(c) && c.rcam61_alu_path.empty()) {
        if (why) *why = "mfm61_alu.bin is missing from the app bundle (needed by Exact)";
        return false;
    }
    return true;
}

// Learned Robustness: reads the sensor values the Wronski and SR merges keep
bool use_learned(const Config& c) { return c.rcam61_learned_rob && !c.rcam61_robustness_off && use_wr(c); }

// wronski: the Metal device also compiles the Wronski merge kernels (Config::rcam61_hhsr_merge); learned: those of the
// Learned Robustness inputs
std::unique_ptr<mfm61::MfmDevice61> make_device(bool fast, bool wronski, bool learned, std::string* err) {
#if defined(__APPLE__)
    if (fast) return mfm61::make_metal_device61(err, wronski, learned);
#else
    (void)err;
    (void)fast;
    (void)wronski;
    (void)learned;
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
    if (use_sr(c)) {
        s += ", SR merge";
    } else if (c.rcam61_hhsr_merge) {
        s += ", Wronski merge";
        if (c.rcam61_wr_k_detail != 0.17f || c.rcam61_wr_k_denoise != 1.0f) {
            char b[96];
            std::snprintf(b, sizeof b, " (k_detail %.2f, k_denoise %.2f)", (double)c.rcam61_wr_k_detail,
                          (double)c.rcam61_wr_k_denoise);
            s += b;
        }
    }
    if (c.rcam61_resolve) s += ", 9.8 resolve";
    if (c.rcam61_few_frame && c.rcam61_hhsr_merge && !use_sr(c) && out_scale(c) == 2 && !(reference_alone && c.rcam61_enabled)) s += c.rcam61_few_frame_all ? ", few-frame clean-up (whole photo)" : ", few-frame clean-up";
    if (!use_fast(c)) s += ", exact";
    if (c.rcam61_grid_offset && !reference_alone) s += ", tile grid offset";
    if (c.rcam61_grid_offset && c.rcam61_grid_offset_fix3 && !reference_alone) s += ", frame 3 grid separated";
    if (c.rcam61_centred_lookup && !reference_alone) s += ", centred flow lookup";
    if (c.rcam61_sharp_base) s += ", sharpest reference frame";
    if (c.rcam61_prealign && !reference_alone) s += ", global pre-alignment";
    if (c.rcam61_rigid_flow && !reference_alone) s += ", rigid flow";
    if (c.rcam61_robustness_off && !reference_alone) s += ", robustness off";
    if (use_learned(c) && !reference_alone) s += ", learned robustness";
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

// ---- RCam 7.1 Merge (Config::rcam71_merge)
enum class Run71 { kNotUsed, kDone, kFailed };   // kNotUsed: the frames are untouched, RCam 6.1 merges them

// the frames' centred crop for an engine zoom, as the 6.1 engine takes it
void crop_frame(mfm61::RawFrame& f, double zoom) {
    if (!(zoom > 1.0001)) return;
    const int w = (int)std::nearbyint(f.w / zoom / 4.0) * 4, h = (int)std::nearbyint(f.h / zoom / 4.0) * 4;
    const int x0 = (f.w - w) / 4 * 2, y0 = (f.h - h) / 4 * 2;
    std::vector<uint16_t> p((size_t)w * h);
    for (int y = 0; y < h; ++y) std::copy_n(&f.px[(size_t)(y + y0) * f.w + x0], w, &p[(size_t)y * w]);
    f.px.swap(p);
    f.w = w;
    f.h = h;
}

// frames in merge order -> the DNG (camera RGB, black 1024, white 16383), the mask PNG, the preview
Run71 run71(std::vector<mfm61::RawFrame>& frames, const std::vector<std::string>& files, const std::vector<mfm61::DngTag>& tags_in,
            double crop_zoom, const Config& cfg, const std::string& dng_path, const std::string& mask_path, bool reference_alone,
            const std::function<void(const std::string&, float)>& progress, Image* preview, std::string* why, std::string* line) {
    const auto unused = [&](const std::string& m) { *why = m; return Run71::kNotUsed; };
    const mfm61::RawFrame& f0 = frames[0];
    const int a = f0.cfa[0][0], b = f0.cfa[0][1], c = f0.cfa[1][0], d = f0.cfa[1][1];
    const int bayer = b == 1 && c == 1 && a == 0 && d == 2 ? 1 : b == 1 && c == 1 && a == 2 && d == 0 ? 2 : 0;
    if (cfg.rcam71_lib_path.empty()) return unused("the 7.1 library is not imported");
    if (!bayer) return unused("it does not know this camera's sensor layout");
    if (!(crop_zoom > 1.0001) && ((f0.w & 3) || (f0.h & 3))) return unused("unsupported frame size");
    const double t_dev = mfm61::prof_now();
    std::string err;
    {   // md5-checked before its tuning is read by address
        f71::Lib check;
        if (!check.open(cfg.rcam71_lib_path, err)) return unused(err);
    }
    std::unique_ptr<mfm71::MfmDevice71> dev = mfm71::make_metal_device71(&err);
    if (!dev) return unused("Metal: " + err);
    report_add(report_ms("RCam 7.1: library check, shader compilation", mfm61::prof_now() - t_dev));

    std::vector<mfm71::Frame> in(frames.size());
    for (size_t k = 0; k < frames.size(); ++k) {
        mfm61::RawFrame& f = frames[k];
        crop_frame(f, crop_zoom);
        mfm71::Frame& o = in[k];
        o.raw = f.px.data();
        o.width = f.w;
        o.height = f.h;
        for (int i = 0; i < 4; ++i) o.black[i] = f.black[i];
        o.white = f.white;
        o.bayer = bayer;
        o.exposure_s = f.exp_s;
        o.iso = f.iso;
        for (int i = 0; i < 3; ++i) o.as_shot_neutral[i] = f.neutral[i];
        o.noise_s = f.noise_s;
        o.noise_o = f.noise_o;
    }
    const float neutral[3] = {(float)f0.neutral[0], (float)f0.neutral[1], (float)f0.neutral[2]};
    const int orientation = f0.orientation;
    std::vector<mfm61::DngTag> tags = tags_in;
    if (tags.empty() && !files.empty()) tags = mfm61::dng_tags_from_source(files[0]);
    {   // every DNG its own identity: a photo library must not take the saved reference frame for a copy of the photo
        std::vector<uint8_t> id(16);
        std::random_device rd;
        for (uint8_t& v : id) v = (uint8_t)rd();
        tags.push_back(mfm61::dng_tag_bytes(50781, 1, id));   // RawDataUniqueID
        const std::time_t now = std::time(nullptr);
        char t[20];
        std::strftime(t, sizeof t, "%Y:%m:%d %H:%M:%S", std::localtime(&now));
        tags.push_back(mfm61::dng_tag_ascii(306, t));   // DateTime
    }
    mfm71::Options o;
    o.lib_path = cfg.rcam71_lib_path;
    o.scale = out_scale(cfg);
    o.rigid_flow = cfg.rcam71_rigid_flow;
    o.release_input = [&](int k) { std::vector<uint16_t>().swap(frames[(size_t)k].px); };
    o.progress = progress;
    mfm71::Result r;
    mfm61::DngWriter61 dng;
    int PW = 0, PH = 0;
    std::vector<float> plin;
    o.on_size = [&] {
        mfm61::dng_preview_size(r.W, r.H, mfm61::EngineOptions().preview_max_side, PW, PH);
        plin.assign((size_t)PW * PH * 3, 0.0f);
        return dng.open(dng_path, r.W, r.H, PW, PH, tags, r.black, r.white,
                        std::string("RCam 7.1 MFM, ") + (o.scale == 2 ? "2x" : "1x") + (o.rigid_flow && !reference_alone ? ", rigid flow" : "") + (reference_alone ? ", reference frame alone" : ""));
    };
    o.on_rows = [&](const uint16_t* rgb, int y0, int rows) {
        for (int py = 0; py < PH; ++py) {
            const int y = std::min(r.H - 1, (int)(((double)py + 0.5) * r.H / PH));
            if (y < y0 || y >= y0 + rows) continue;
            for (int px = 0; px < PW; ++px) {
                const uint16_t* v = &rgb[((size_t)(y - y0) * r.W + (size_t)std::min(r.W - 1, (int)(((double)px + 0.5) * r.W / PW))) * 3];
                for (int i = 0; i < 3; ++i)
                    plin[((size_t)py * PW + px) * 3 + i] = std::max(0.0f, ((float)v[i] - (float)r.black) / (float)(r.white - r.black));
            }
        }
        return dng.write_rows(rgb, rows);
    };
    if (!mfm71::merge(in, o, *dev, r, err)) {
        dng.abort();
        *why = err.empty() ? std::string("unknown error") : err;
        return Run71::kFailed;
    }
    std::vector<uint8_t> prev(plin.size());
    mfm61::dng_render_preview(tags, neutral, plin.data(), plin.size() / 3, prev.data());
    if (!dng.close(prev.data())) {
        *why = "cannot finish the DNG";
        return Run71::kFailed;
    }
    if (preview) {
        *preview = Image(PH, PW, 3);
        for (size_t i = 0; i < preview->data.size() && i < prev.size(); ++i) preview->data[i] = (f32)prev[i] / 255.0f;
    }
    if (!mask_path.empty() && r.frames > 1) {
        std::vector<uint8_t> m = r.accumulated;
        for (uint8_t& v : m)
            v = (uint8_t)std::lround(255.0f * std::min(1.0f, (float)v / 255.0f * r.weight_scale / (float)(r.frames - 1)));
        mfm61::write_mask_png(mask_path, m, r.GW, r.GH, orientation);
    }
    char s[420];
    std::snprintf(s, sizeof s, "RCam 7.1 MFM: %d frames -> %dx%d, SNR %.2f, %.1f s (setup %.2f, robustness %.2f of which waiting for the "
                  "alignment %.2f, merge + resolve %.2f, write %.2f)",
                  r.frames, r.W, r.H, (double)r.snr, r.t_total, r.t_setup, r.t_passes, r.t_wait_align, r.t_merge, r.t_rows);
    if (line) {   // the photo itself (not its saved reference frame)
        *line = s;
        g_frames = r.frames;
        std::lock_guard<std::mutex> lk(g_report_mu);
        g_counts.resize(r.accumulated.size());
        for (size_t i = 0; i < g_counts.size(); ++i) g_counts[i] = (float)r.accumulated[i] / 255.0f * r.weight_scale;
        g_counts_w = r.GW;
        g_counts_h = r.GH;
    }
    std::string roll;
    for (size_t k = 1; k < r.roll.size(); ++k) {
        char v[24];
        std::snprintf(v, sizeof v, " %.2f", (double)r.roll[k]);
        roll += v;
    }
    report_add(std::string(s) + "\n  alignment tile " + std::to_string(r.align_tile) + ", " + r.info + "\n" +
               (roll.empty() ? std::string() : "  Rigid Flow, each frame's roll (degrees):" + roll + "\n"));
    return Run71::kDone;
}

// 7.1's steps between the capture and the merge (night/sr71.h): the frames' sharpness, the base frame, the hot pixels of the
// base frame and of the whole burst, their removal, the blurry frames left out. frames and files come out in merge order.
// orig: where each stands in the burst as it was handed in.
bool astro_select(std::vector<mfm61::RawFrame>& frames, std::vector<std::string>& files, const Config& cfg, std::string* why) {
    const mfm61::RawFrame& f0 = frames[0];
    const int a = f0.cfa[0][0], b = f0.cfa[0][1], c = f0.cfa[1][0];
    const int bayer = b == 1 && c == 1 ? (a == 0 ? 1 : 2) : 0;
    if (!bayer) { *why = "sensor layout"; return false; }
    std::vector<sr71::Frame> in(frames.size());
    std::vector<float> exp_ms, gain;
    int min_iso = f0.iso;
    for (const mfm61::RawFrame& f : frames) min_iso = std::min(min_iso, f.iso);
    for (size_t k = 0; k < frames.size(); ++k) {
        const mfm61::RawFrame& f = frames[k];
        sr71::Frame& o = in[k];
        o.raw = f.px.data();
        o.width = f.w;
        o.height = f.h;
        for (int i = 0; i < 4; ++i) o.black[i] = f.black[i];
        o.white = f.white;
        o.bayer = bayer;
        o.exposure_s = f.exp_s;
        o.iso = f.iso;
        for (int i = 0; i < 3; ++i) o.as_shot_neutral[i] = f.neutral[i];
        o.noise_s = f.noise_s;
        o.noise_o = f.noise_o;
        exp_ms.push_back((float)(f.exp_s * 1000.0));
        gain.push_back((float)f.iso / (float)std::max(1, min_iso));
    }
    const double t = mfm61::prof_now();
    sr71::Options o;
    o.lib_path = cfg.rcam71_lib_path;
    o.requested_exposure_ms = exp_ms;
    o.requested_gain = gain;
    o.keep_suppressed_copies = false;   // removed in place below
    sr71::Result r;
    const bool ok = sr71::run(in, o, r, *why);
    sr71lib::release_all();
    if (!ok) return false;
    std::vector<mfm61::RawFrame> out;
    std::vector<std::string> names;
    std::string order;
    for (int i : r.merge_order) {
        mfm61::RawFrame& f = frames[(size_t)i];
        n71::hp_suppress(f.px.data(), f.w, f.h, f.w, r.hot);
        out.push_back(std::move(f));
        if (!files.empty()) names.push_back(files[(size_t)i]);
        order += " " + std::to_string(i + 1);
    }
    {
        std::lock_guard<std::mutex> lk(g_report_mu);
        g_base_index = r.base;
    }
    char s[240];
    std::snprintf(s, sizeof s, "Frame selection (7.1): base frame %d, %zu of %zu merged, %zu hot pixels (base %zu, burst %zu), %.1f ms; order",
                  r.base + 1, out.size(), frames.size(), r.hot.size(), r.hot_base.size(), r.hot_burst.size(), (mfm61::prof_now() - t) * 1000.0);
    report_add(s + order + "\n");
    frames.swap(out);
    files.swap(names);
    return true;
}

// The hot pixels of a burst of long exposures, taken out of every frame; the list, for the base frame read again later.
std::vector<uint32_t> clean_hot_pixels(std::vector<mfm61::RawFrame>& frames, const Config& cfg) {
    std::vector<uint32_t> list;
    if (!cfg.hot_pixels || frames.size() < 4) return list;
    const mfm61::RawFrame& f = frames[0];
    HotPixelInput in;
    for (mfm61::RawFrame& k : frames) {
        if (k.w != f.w || k.h != f.h || !(k.exp_s >= 0.1)) return list;
        in.frames.push_back(k.px.data());
    }
    const double t = mfm61::prof_now();
    in.w = f.w;
    in.h = f.h;
    in.white = f.white;
    for (int i = 0; i < 4; ++i) {
        in.black[i] = f.black[i];
        in.cfa[i] = f.cfa[i >> 1][i & 1];
    }
    for (int c = 0; c < 3; ++c) in.gain[c] = f.neutral[c] > 0.0 ? (float)(f.neutral[1] / f.neutral[c]) : 1.0f;
    in.noise_s = f.noise_s;
    in.noise_o = f.noise_o;
    list = find_hot_pixels(in);
    for (mfm61::RawFrame& k : frames) remove_hot_pixels(k.px.data(), k.w, k.h, list);
    char b[120];
    std::snprintf(b, sizeof b, "Hot pixels: %zu removed from each frame, %.1f ms\n", list.size(), (mfm61::prof_now() - t) * 1000.0);
    report_add(b);
    return list;
}

// frames: decoded raw frames in capture order (frame 0 = the base frame); files: their DNGs (empty for captured frames);
// tags: IFD0 tags of the output (empty with files: the base DNG's own); crop_zoom: the engine's digital-zoom crop
Image run(std::vector<mfm61::RawFrame>& frames, const std::vector<std::string>& files_in, const std::vector<mfm61::DngTag>& tags,
          double crop_zoom, const ReloadFn& reload_as_taken, const Config& cfg, const std::string& dng_path, const ProgressFn& progress,
          std::string* why) {
    auto fail = [&](const std::string& m) {
        if (why) *why = m;
        return Image();
    };
    const std::string ref_dng = with_suffix(dng_path, "_reference.dng");
    std::remove(ref_dng.c_str());   // never a file of an earlier run beside this output
    remove_old_masks(dng_path);
    std::vector<std::string> files = files_in;
    bool selected = false;
    if (cfg.astro71 && cfg.rcam71_merge && !cfg.rcam71_lib_path.empty() && frames.size() >= 2) {
        std::string w;
        selected = astro_select(frames, files, cfg, &w);
        if (!selected) {
            report_add("Frame selection (7.1) not used: " + w + "\n");
            if (progress) progress("7.1 frame selection not used (" + w + ")", 0.05f);
        }
    }
    // the saved reference frame is the one 7.1 chose, cleaned like the photo
    mfm61::RawFrame chosen;
    if (selected && cfg.rcam61_save_reference) chosen = frames[0];
    const std::vector<uint32_t> hot = selected ? std::vector<uint32_t>() : clean_hot_pixels(frames, cfg);
    const ReloadFn reload = selected ? ReloadFn([&](mfm61::RawFrame& f, std::string*) { f = chosen; return true; }) : !reload_as_taken || hot.empty() ? reload_as_taken : ReloadFn([&](mfm61::RawFrame& f, std::string* e) {
        if (!reload_as_taken(f, e)) return false;
        remove_hot_pixels(f.px.data(), f.w, f.h, hot);
        return true;
    });
    if (cfg.rcam71_merge) {
        std::string w, line;
        Image preview;
        const std::string mask = cfg.robustness_save_mask && cfg.rcam61_enabled
                                     ? with_suffix(dng_path, "_robustness_fraction_of_frames_merged.png") : std::string();
        const Run71 how = run71(frames, files, tags, crop_zoom, cfg, dng_path, mask, !cfg.rcam61_enabled,
                                [&](const std::string& s, float f) { if (progress) progress("RCam 7.1 MFM: " + s, 0.05f + 0.9f * f); },
                                &preview, &w, &line);
        if (how == Run71::kFailed) return fail("RCam 7.1 merge: " + w);
        if (how == Run71::kDone) {
            if (progress) progress(line, 0.97f);
            if (cfg.rcam61_save_reference) {
                std::vector<mfm61::RawFrame> one(1);
                std::string e2;
                const std::vector<std::string> files1(files.begin(), files.begin() + (files.empty() ? 0 : 1));
                const bool ok = reload && reload(one[0], &e2) &&
                                run71(one, files1, tags, crop_zoom, cfg, ref_dng, std::string(), true, nullptr, nullptr, &e2, nullptr) == Run71::kDone;
                if (!ok) std::remove(ref_dng.c_str());
                if (progress) progress(ok ? std::string("Wrote reference frame DNG") : "Reference frame DNG failed: " + e2, 0.99f);
            }
            if (progress) progress("Done", 1.f);
            return preview;
        }
        report_add("RCam 7.1 merge not used: " + w + "\n");
        if (progress) progress("RCam 7.1 merge not used (" + w + "): RCam 6.1 merged this photo", 0.05f);
    }
    mfm61::EngineOptions o;
    o.scale = out_scale(cfg);
    o.crop_zoom = crop_zoom;
    o.fast = use_fast(cfg);
    o.alu_path = cfg.rcam61_alu_path;
    o.mask_path = cfg.rcam61_mask_path;
    o.grid_offset = cfg.rcam61_grid_offset;
    o.grid_offset_fix3 = cfg.rcam61_grid_offset_fix3;
    o.centred_lookup = cfg.rcam61_centred_lookup;
    o.prealign = cfg.rcam61_prealign;
    o.rigid_flow = cfg.rcam61_rigid_flow;
    o.robustness_off = cfg.rcam61_robustness_off;
    o.learned_rob = cfg.rcam61_learned_rob;
    o.learned_rob_path = cfg.rcam61_learned_rob_path;
    o.green_impact = cfg.rcam61_green_impact;
    o.wronski_merge = use_wr(cfg);
    o.sr_merge = use_sr(cfg);
    o.few_frame = cfg.rcam61_few_frame;
    o.few_frame_all = cfg.rcam61_few_frame_all;
    o.few_frame_path = cfg.rcam61_few_frame_path;
    o.resolve = cfg.rcam61_resolve;   // (the saved reference too: it is one frame everywhere)
    o.wr_k_detail = cfg.rcam61_wr_k_detail;
    o.wr_k_denoise = cfg.rcam61_wr_k_denoise;
    o.wr_ref_kernel = cfg.rcam61_wr_ref_kernel;
    o.max_frames = cfg.rcam61_enabled ? kRcam61MaxFrames : 1;   // off: the base frame alone through the engine
    o.dng_path = dng_path;
    o.dng_tags = tags;
    o.software = software_text(cfg, !cfg.rcam61_enabled);
    if (cfg.robustness_save_mask && cfg.rcam61_enabled) o.mask_prefix = with_suffix(dng_path, "_robustness");
    o.progress = [&](const std::string& s, float f) { if (progress) progress("RCam 6.1 MFM: " + s, 0.05f + 0.9f * f); };
    std::string err;
    const double t_dev = mfm61::prof_now();
    std::unique_ptr<mfm61::MfmDevice61> dev = make_device(o.fast, o.wronski_merge, use_learned(cfg) && cfg.rcam61_enabled, &err);
    report_add(report_ms(o.fast ? "Device setup + shader compilation" : "Device setup", mfm61::prof_now() - t_dev));
    if (!dev) return fail("Metal: " + err);
    mfm61::EngineResult r;
    const bool wr_dng = use_wr(cfg);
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
    g_frames = r.frames;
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
                  r.t[ER::kTFrames], o.sr_merge ? "SR merge" : o.wronski_merge ? "Wronski merge" : "merge + denoise", r.t[ER::kTMerge],
                  r.t[ER::kTWrite], o.fast ? "" : ", exact");
    if (progress) progress(line, 0.97f);
    if (r.learned_tiles >= 0 && !r.learned_note.empty() && progress)
        progress("Learned Robustness did not run" + std::string(r.learned_tiles > 0 ? " everywhere" : "") + " (" + r.learned_note + "): RCam 6.1 robustness used", 0.97f);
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
                ro.learned_rob = false;
                ro.few_frame = false;   // the saved reference stays the plain one-frame merge
                ro.dng_path = ref_dng;
                ro.mask_prefix.clear();
                ro.software = software_text(cfg, true);
                ro.progress = [&](const std::string& s, float f) { if (progress) progress("Reference frame: " + s, f); };
                std::vector<std::string> files1;
                if (!files.empty()) files1.push_back(files[0]);
                std::unique_ptr<mfm61::MfmDevice61> d2 = make_device(ro.fast, ro.wronski_merge, false, &e2);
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

// The RCam 7.1 merge replaces the RCam 6.1 one, so it does not depend on its switch: with "RCam 6.1 Merge" off it would
// be handed the base frame alone, and the photo and the saved reference frame would be the same file.
Config with_71_merging(const Config& c) {
    Config o = c;
    if (o.rcam71_merge && !o.rcam71_lib_path.empty()) o.rcam61_enabled = true;
    return o;
}

}  // namespace

std::string rcam61_take_report() {
    std::lock_guard<std::mutex> lk(g_report_mu);
    std::string s;
    s.swap(g_report);
    return s;
}

int rcam61_last_frames() {
    return g_frames;
}

void rcam61_last_counts(std::vector<float>& others, int& gw, int& gh) {
    std::lock_guard<std::mutex> lk(g_report_mu);
    others = g_counts;
    gw = g_counts_w;
    gh = g_counts_h;
}

int rcam61_last_base_index() {
    std::lock_guard<std::mutex> lk(g_report_mu);
    return g_base_index;
}

Image process_burst_rcam61_paths(const std::vector<std::string>& paths, const Config& cfg_in, const std::string& dng_path,
                                 const ProgressFn& progress, std::string* why) {
    const Config cfg = with_71_merging(cfg_in);
    report_clear();
    if (paths.empty()) { if (why) *why = "no frames"; return Image(); }
    if (!resources_ok(cfg, why)) return Image();
    // the first frames in burst order (frame 0 = the base frame); Merge off: the base frame alone
    const size_t n = std::min<size_t>(paths.size(), cfg.rcam61_enabled ? (size_t)kRcam61MaxFrames : 1);
    std::vector<mfm61::RawFrame> frames(n);
    const double t_read = mfm61::prof_now();
    {   // LibRaw decodes a file on one core: up to 4 files at a time (each needs some memory of its own while it decodes)
        std::atomic<size_t> next{0}, bad{n};
        std::mutex mu;
        size_t done = 0;
        const auto work = [&](bool caller) {   // progress is reported from the calling thread only
            for (size_t k; bad.load() == n && (k = next.fetch_add(1)) < n;) {
                bool ok = false;
                try { ok = mfm61::read_raw_frame(paths[k], frames[k]); } catch (...) {}
                std::lock_guard<std::mutex> lk(mu);
                if (!ok) { bad.store(std::min(bad.load(), k)); return; }
                ++done;
                if (caller && progress) progress("RCam 6.1 MFM: read frame " + std::to_string(done) + " of " + std::to_string(n), 0.05f * (float)done / (float)n);
            }
        };
        std::vector<std::thread> th;
        for (size_t t = 1; t < std::min<size_t>(n, 4); ++t) th.emplace_back([&] { par61::raise_thread(); work(false); });
        work(true);
        for (std::thread& t : th) t.join();
        if (bad.load() < n) { if (why) *why = "cannot read " + paths[bad.load()]; return Image(); }
    }
    report_add(report_ms("Reading the frames", mfm61::prof_now() - t_read));
    std::vector<std::string> used(paths.begin(), paths.begin() + (long)n);
    {   // the base frame first; its file is also the one the tags and the reference DNG come from
        const int b = choose_base(frames, cfg);
        base_first(frames, b);
        base_first(used, b);
    }
    const ReloadFn reload = [&used](mfm61::RawFrame& f, std::string* e) {
        if (mfm61::read_raw_frame(used[0], f)) return true;
        if (e) *e = "cannot read " + used[0];
        return false;
    };
    return run(frames, used, std::vector<mfm61::DngTag>(), std::max(1.0, (double)cfg.input_crop_zoom), reload, cfg, dng_path,
               progress, why);
}

Image process_burst_rcam61_loader(int frame_count, const RawFrameLoaderFn& loader, const Config& cfg_given,
                                  const std::string& dng_path, const ProgressFn& progress, std::string* why) {
    const Config cfg_in = with_71_merging(cfg_given);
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
    // the base frame first. Its metadata replaces the first frame's (the loader fills `work` again from it).
    int base = 0;
    if (work.rcam61_sharp_base && work.has_black_levels && work.white_level > 0.f && work.noise_profile_pairs >= 1) {
        for (mfm61::RawFrame& f : frames) {   // what the choice reads; set for good below
            for (int i = 0; i < 4; ++i) {
                f.cfa[i >> 1][i & 1] = std::max(0, std::min(2, (int)work.cfa.p[i >> 1][i & 1]));
                f.black[i] = work.black_levels[f.cfa[i >> 1][i & 1]];
            }
            f.white = (int)std::lround(work.white_level);
            f.noise_s = work.noise_profile_raw[0];
            f.noise_o = work.noise_profile_raw[1];
        }
        base = choose_base(frames, work);
        if (base > 0) {
            Config bc = cfg_in;
            bc.burst_frame_count = frame_count;
            const Image im = loader(base, bc, true, H, W);
            if (im.h != H || im.w != W) return fail("the reference frame could not be read again");
            work = bc;
            base_first(frames, base);
        }
    }
    // the metadata the engine reads (the loader filled `work` with the base frame's): per-site black levels, white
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
    if (work.night_ev != 0.f) tags.push_back(mfm61::dng_tag_srational(50730, {(int32_t)std::lround(work.night_ev * 100.f), 100}));   // BaselineExposure
    tags.push_back(mfm61::dng_tag_short(50831, {1}));   // ColorimetricReference
    // the reference pass: the base frame's pixels again (the engine consumed them)
    const ReloadFn reload = [&](mfm61::RawFrame& f, std::string* e) {
        Config c = work;
        const std::string m = load_px(base, c, false, f);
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
