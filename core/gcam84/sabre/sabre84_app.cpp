// sabre84_app.cpp - see sabre84_app.h
#include "sabre84_app.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <memory>

#include "cpu/stress84.h"
#include "sabre84_engine.h"
#include "sabre84_finish_glue.h"
#if defined(__APPLE__)
#include "sabre84_metal.h"
#include "../wronski/wr84_metal.h"
#endif

namespace hhsr {

namespace {

std::string stem_of(const std::string &path) {
    const size_t dot = path.find_last_of('.'), slash = path.find_last_of("/\\");
    return (dot != std::string::npos && (slash == std::string::npos || dot > slash)) ? path.substr(0, dot) : path;
}
std::string dir_of(const std::string &path) {
    const size_t slash = path.find_last_of("/\\");
    return slash == std::string::npos ? std::string(".") : path.substr(0, slash);
}
std::string base_of(const std::string &path) {
    const size_t slash = path.find_last_of("/\\");
    return slash == std::string::npos ? path : path.substr(slash + 1);
}

// The build the app was compiled from: FUZEFRAME_GIT_SHA (project.yml: CI's $(GITHUB_SHA)), else the compile date.
#ifndef FUZEFRAME_GIT_SHA
#define FUZEFRAME_GIT_SHA ""
#endif
std::string build_id() {
    const std::string sha = FUZEFRAME_GIT_SHA;
    if (sha.size() >= 7) return sha.substr(0, 7);
    std::string d = __DATE__;   // "Mmm dd yyyy", day space-padded
    const size_t dd = d.find("  ");
    if (dd != std::string::npos) d.erase(dd, 1);
    return "built " + d;
}

// TIFF tag 274 (Orientation, SHORT) from the output DNG's IFD0 tags; 0 = not present.
int orientation_of(const std::vector<sabre84::DngTag> &tags) {
    for (const sabre84::DngTag &t : tags)
        if (t.code == 274 && t.type == 3 && t.data.size() >= 2) {
            const int v = (int)t.data[0] | ((int)t.data[1] << 8);
            return (v >= 1 && v <= 8) ? v : 0;
        }
    return 0;
}

void put16(std::vector<uint8_t> &b, uint32_t v) { b.push_back((uint8_t)(v & 0xff)); b.push_back((uint8_t)((v >> 8) & 0xff)); }
void put32(std::vector<uint8_t> &b, uint32_t v) { put16(b, v & 0xffff); put16(b, v >> 16); }

// Diagnostics of the last run (gcam84_last_run_diag)
std::string g_last_diag;
bool g_last_guard = false;
// Files of the last run, the stress test's robustness-OFF preview, GCam's kernel values of the last run
std::vector<Gcam84Output> g_last_outputs;
Image g_last_preview_off;
float g_last_k[4] = {0, 0, 0, 0};
bool g_last_k_ok = false;
int g_last_align_tile = 0;

std::string fmt_g(double v) {
    char b[32];
    std::snprintf(b, sizeof b, "%.4g", v);
    return b;
}
// mode label for the provenance / diagnostics
const char *mode_label(sabre84::Mode m) {
    switch (m) {
    case sabre84::Mode::Full2x: return "2x (48 MP grid)";
    case sabre84::Mode::Zoom2x: return "2x zoom (3 MP, GCam's crop)";
    case sabre84::Mode::Zoom2x2xGrid: return "2x zoom (12 MP, GCam's crop on the 2x grid)";
    default: return "1x";
    }
}
// ", OIS ..." for the provenance (empty for imported DNGs)
std::string ois_text(const Config &cfg) {
    switch (cfg.gcam84_ois) {
    case 0: return ", OIS off";
    case 1: return ", OIS on (lens stabilisation active on " + std::to_string(cfg.gcam84_ois_active_frames) + "/" +
                   std::to_string(cfg.gcam84_ois_frames) + " frames)";
    case 2: return ", OIS requested but not supported";
    default: return "";
    }
}
// ", merge kernel ..." when any value is overridden (GCam's own values stay unnamed: they are per shot)
std::string kernel_text(const Config &cfg) {
    const float v[4] = {cfg.gcam84_k_detail, cfg.gcam84_k_denoise, cfg.gcam84_k_stretch, cfg.gcam84_k_shrink};
    static const char *n[4] = {"k_detail", "k_denoise", "k_stretch", "k_shrink"};
    std::string s;
    for (int i = 0; i < 4; ++i)
        if (v[i] > 0.0f) s += std::string(s.empty() ? "" : " ") + n[i] + " " + fmt_g(v[i]);
    if (cfg.gcam84_align_tile == 16 || cfg.gcam84_align_tile == 32 || cfg.gcam84_align_tile == 64)
        s += std::string(s.empty() ? "" : " ") + "alignment tile " + std::to_string(cfg.gcam84_align_tile);
    return s.empty() ? s : ", tuning overridden: " + s;
}
// ", merge: Wronski (88759c3) ..." when the Wronski merge replaces SABRE's (Config::gcam84_wronski)
std::string merge_text(const Config &cfg) {
    if (!cfg.gcam84_wronski) return "";
    return ", merge: Wronski (88759c3) k_detail " + fmt_g(cfg.gcam84_wronski_k_detail) + " k_denoise " +
           fmt_g(cfg.gcam84_wronski_k_denoise) + " k_stretch " + fmt_g(cfg.gcam84_wronski_k_stretch) + " k_shrink " +
           fmt_g(cfg.gcam84_wronski_k_shrink) + (cfg.gcam84_wronski_resolve ? ", + GCam resolve" : ", no GCam resolve");
}
// ", JPEG look ..." when any look value differs from GCam's (1)
std::string look_text(const Config &cfg) {
    if (cfg.gcam84_look_saturation == 1.0f && cfg.gcam84_look_contrast == 1.0f && cfg.gcam84_nr_luma == 1.0f &&
        cfg.gcam84_nr_chroma == 1.0f)
        return "";
    return ", JPEG look modified: saturation x" + fmt_g(cfg.gcam84_look_saturation) + " contrast x" +
           fmt_g(cfg.gcam84_look_contrast) + " luma NR x" + fmt_g(cfg.gcam84_nr_luma) + " chroma NR x" +
           fmt_g(cfg.gcam84_nr_chroma);
}

// Provenance in the finished JPEG: an APP1 Exif segment (IFD0: Orientation if known, Software = the provenance string)
// and a COM segment with the provenance string + the run's diagnostics (capped at 60000 bytes), inserted after the
// encoder's SOI (+ JFIF APP0 if present). The entropy-coded data and every other byte of the finishing's JPEG stay.
void add_jpeg_provenance(std::vector<uint8_t> &jpeg, const std::string &software, int orientation,
                         const std::string &comment = std::string()) {
    if (jpeg.size() < 4 || jpeg[0] != 0xFF || jpeg[1] != 0xD8) return;
    size_t at = 2;
    if (jpeg.size() >= 6 && jpeg[2] == 0xFF && jpeg[3] == 0xE0) at = 4 + (((size_t)jpeg[4] << 8) | jpeg[5]);
    if (at > jpeg.size()) return;
    const std::string sw = software.substr(0, 4000);
    std::vector<uint8_t> tiff = {'I', 'I', 0x2A, 0x00};
    put32(tiff, 8);
    const uint32_t n = orientation > 0 ? 2u : 1u;
    put16(tiff, n);
    const uint32_t str_off = 8 + 2 + 12 * n + 4;
    if (orientation > 0) { put16(tiff, 274); put16(tiff, 3); put32(tiff, 1); put16(tiff, (uint32_t)orientation); put16(tiff, 0); }
    put16(tiff, 305); put16(tiff, 2); put32(tiff, (uint32_t)sw.size() + 1); put32(tiff, str_off);
    put32(tiff, 0);
    tiff.insert(tiff.end(), sw.begin(), sw.end());
    tiff.push_back(0);
    std::vector<uint8_t> seg = {0xFF, 0xE1};
    const size_t app1_len = 2 + 6 + tiff.size();
    seg.push_back((uint8_t)(app1_len >> 8)); seg.push_back((uint8_t)(app1_len & 0xff));
    const uint8_t exif_id[6] = {'E', 'x', 'i', 'f', 0, 0};
    seg.insert(seg.end(), exif_id, exif_id + 6);
    seg.insert(seg.end(), tiff.begin(), tiff.end());
    std::string com = comment.empty() ? sw : sw + "\n\n" + comment;
    if (com.size() > 60000) com = com.substr(0, 60000);
    seg.push_back(0xFF); seg.push_back(0xFE);
    const size_t com_len = 2 + com.size();
    seg.push_back((uint8_t)(com_len >> 8)); seg.push_back((uint8_t)(com_len & 0xff));
    seg.insert(seg.end(), com.begin(), com.end());
    jpeg.insert(jpeg.begin() + (long)at, seg.begin(), seg.end());
}

// The library and the GPU tables, checked before any frame is read.
bool missing_resource(const Config &cfg, std::string *why) {
    const char *m = cfg.gcam84_lib_path.empty() ? "the Google Camera 8.4 library is not imported (Settings > Import Google Camera 8.4 library)"
                    : cfg.gcam84_alu_path.empty() ? "sabre84_alu.bin is missing from the app bundle" : nullptr;
    if (m && why) *why = m;
    return m != nullptr;
}

// paths: the burst's DNG files (empty for captured frames: tags then hold the capture's IFD0 tags)
Image run(std::vector<sabre84::RawFrame> &frames, const std::vector<std::string> &paths, const std::vector<sabre84::DngTag> &capture_tags,
          const Config &cfg, const std::string &dng_path, const ProgressFn &progress, std::string *why, std::string *finish_error) {
    if (finish_error) finish_error->clear();
    g_last_diag.clear();
    g_last_guard = false;
    g_last_outputs.clear();
    g_last_preview_off = Image();
    auto fail = [&](const std::string &m) {
        if (why) *why = m;
        return Image();
    };
#if !defined(__APPLE__)
    (void)frames; (void)paths; (void)capture_tags; (void)cfg; (void)dng_path; (void)progress;
    return fail("the GCam 8.4 SABRE engine needs Metal (the PC mirror is tools/gcam84_sabre)");
#else
    std::string err;
    sabre84::EngineOptions o;
    o.lib_path = cfg.gcam84_lib_path;
    o.alu_path = cfg.gcam84_alu_path;
    const bool grid2x = cfg.scale > 1.5f;
    o.mode = cfg.gcam84_zoom2x ? (grid2x ? sabre84::Mode::Zoom2x2xGrid : sabre84::Mode::Zoom2x)
                               : (grid2x ? sabre84::Mode::Full2x : sabre84::Mode::X1);
    o.frame_selection = cfg.gcam84_frame_selection;
    o.prealign = cfg.gcam84_prealign;
    o.align88_grid = cfg.gcam84_align88_grid;
    o.align88 = cfg.gcam84_align88 || o.align88_grid;
    o.unblocker_off = cfg.gcam84_unblocker_off;
    o.alg6 = cfg.gcam84_alg6;
    o.kern.k_detail = cfg.gcam84_k_detail;
    o.kern.k_denoise = cfg.gcam84_k_denoise;
    o.kern.k_stretch = cfg.gcam84_k_stretch;
    o.kern.k_shrink = cfg.gcam84_k_shrink;
    o.align_tile = cfg.gcam84_align_tile;
    o.wronski = cfg.gcam84_wronski;
    o.wronski_resolve = cfg.gcam84_wronski_resolve;   // default false: the Wronski merge itself is the DNG (88759c3's style)
    o.wronski_prm.k_detail = cfg.gcam84_wronski_k_detail;
    o.wronski_prm.k_denoise = cfg.gcam84_wronski_k_denoise;
    o.wronski_prm.k_stretch = cfg.gcam84_wronski_k_stretch;
    o.wronski_prm.k_shrink = cfg.gcam84_wronski_k_shrink;
    o.wronski_device = [](std::string *why) { return wr84::make_metal_device(why); };   // CPU device if it fails (noted)
    const bool raisr = cfg.gcam84_raisr && sabre84::raisr_allowed(o.mode);
    // provenance: IFD0 Software of the DNG (and EXIF Software / COM of the JPEG, which add RAISR / the look)
    const std::string provenance = "FuzeFrame GCam 8.4 SABRE replica (" + build_id() + "), mode " + mode_label(o.mode) +
                                   (o.align88_grid ? ", alignment: 88759c3, rob84s grid (not Google)"
                                    : o.align88 ? ", alignment: 88759c3 (not Google)" : (o.prealign ? ", + global prealign (not Google)" : "")) +
                                   (o.unblocker_off ? ", unblocker off (not Google)" : "") +
                                   (o.alg6 ? ", robustness: Algorithm 6 (not Google)" : "") + kernel_text(cfg) + merge_text(cfg) + ois_text(cfg);
    const std::string jpeg_extra = std::string(cfg.gcam84_nightsight ? ", Night Sight finishing (GCam AWB)" : "") +
                                   std::string(raisr ? ", RAISR2020 x2" : "") + look_text(cfg);
    o.software = provenance;
    g_last_diag += "run: mode " + std::string(mode_label(o.mode)) + (raisr ? ", JPEG + RAISR2020 x2" : "") +
                   (o.align88_grid ? ", alignment from 88759c3, rob84s grid (not Google)"
                    : o.align88 ? ", alignment from 88759c3 (not Google)" : (o.prealign ? ", global pre-alignment ON (not Google)" : "")) +
                   (o.unblocker_off ? ", unblocker OFF (not Google)" : "") +
                   (o.alg6 ? ", robustness: Algorithm 6 (not Google)" : "") + kernel_text(cfg) + merge_text(cfg) + ois_text(cfg) +
                   look_text(cfg) + "\n";
    o.rob.enabled = cfg.gcam84_robustness;
    o.rob.mult_rgb = cfg.gcam84_rob_mult_rgb;
    o.rob.mult_green = cfg.gcam84_rob_mult_green;
    o.rob.boost = cfg.gcam84_rob_boost;
    o.rob.boost_var = cfg.gcam84_rob_boost_var;
    o.rob.motion_factor = cfg.gcam84_rob_motion_factor;
    o.rob.unb_factor = cfg.gcam84_rob_unb_factor;
    o.rob.unb_scale = cfg.gcam84_rob_unb_scale;
    o.rob.unb_offset = cfg.gcam84_rob_unb_offset;
    o.rob.fvs_green = cfg.gcam84_rob_fvs_green;
    o.rob.fvs_rgb = cfg.gcam84_rob_fvs_rgb;
    o.rob.green_ratio = cfg.gcam84_rob_green_ratio;
    o.rob.dilate_bias = cfg.gcam84_rob_dilate_bias;
    o.rob.dilate_div = cfg.gcam84_rob_dilate_div;
    o.rob.noise_mult = cfg.gcam84_rob_noise_mult;
    o.rob.wscale_mult = cfg.gcam84_rob_wscale_mult;
    o.dng_path = dng_path;
    o.dng_tags = capture_tags;   // empty for DNG input: the engine takes those of the SELECTED base DNG
    o.keep_rgb = cfg.gcam84_sabre_jpeg;
    o.keep_base_raw = cfg.gcam84_sabre_jpeg;   // the finishing's AE reads the selected base frame's raw
    o.save_masks = cfg.gcam84_sabre_save_mask;
    o.masks_accum_only = true;   // the app saves one mask: GCam's accumulated mask (fraction of frames merged)
    o.mask_dir = dir_of(dng_path);
    o.mask_tag = base_of(stem_of(dng_path));
    // "Robustness stress test" (Config::gcam84_stress): GCam 8.4's own alignment-corruption hook (cpu/stress84.h).
    // SABRE runs twice on the same burst with a FRESH hook each run (the RNG restarts, so both runs see bit-identical
    // corrupted flows): robustness ON (the tuning sliders) -> <stem>_stress_robustON.dng (the main output; the masks, if
    // saved, are this run's, named after it), robustness OFF -> <stem>_stress_robustOFF.dng; JPEG mode: <that stem>.gcam84.jpg
    // for each. Without the stress test: <dng_path> (+ <stem>.gcam84.jpg).
    const bool stress = cfg.gcam84_stress;
    char stress_txt[128] = {0};
    if (stress) {
        std::snprintf(stress_txt, sizeof stress_txt, ", stress test p %.4g sigma %.4g", (double)cfg.gcam84_stress_p,
                      (double)cfg.gcam84_stress_sigma);
        o.rob.enabled = true;
        o.keep_frames = true;   // the second run needs the frames again
        o.dng_path = stem_of(dng_path) + "_stress_robustON.dng";
        o.mask_tag = base_of(stem_of(o.dng_path));
        o.software = provenance + stress_txt + ", robustness ON";
    }
    // the merge -> GCam 8.4 finishing -> <stem of out_dng>.gcam84.jpg (no fallback: on failure the reason goes to
    // *finish_error and the caller keeps the SABRE DNG)
    auto finish_to_jpeg = [&](const sabre84::EngineResult &r, const std::string &out_dng, const std::string &software,
                              const std::string &label) {
        // the selected base frame's IFD0 tags (DNG input) or the capture's
        const std::vector<sabre84::DngTag> tags =
            !capture_tags.empty() || (size_t)r.base_index >= paths.size() ? capture_tags : sabre84::dng_tags_from_source(paths[(size_t)r.base_index]);
        f84::ShotMeta meta;
        std::vector<uint8_t> jpeg;
        std::string ferr;
        f84::FinishStats st;
        if (progress) progress("GCam 8.4 finishing", stress ? 0.45f : 0.94f);
        bool ok = sabre84::fill_finish_meta(r, o.mode, tags, meta, &ferr, raisr);
        meta.look_saturation = cfg.gcam84_look_saturation;
        meta.look_contrast = cfg.gcam84_look_contrast;
        meta.nr_luma = cfg.gcam84_nr_luma;
        meta.nr_chroma = cfg.gcam84_nr_chroma;
        ok = ok && sabre84::finish_jpeg(r, meta, cfg.gcam84_lib_path, jpeg, &ferr, &st, cfg.gcam84_nightsight);
        g_last_diag += "finishing of " + base_of(out_dng) + ": " + std::string(ok ? "ok" : "FAILED: " + ferr) +
                       (st.note.empty() ? "" : " (" + st.note + ")") + "\n";
        if (ok) {
            add_jpeg_provenance(jpeg, software, orientation_of(tags), g_last_diag);
            const std::string jp = stem_of(out_dng) + ".gcam84.jpg";
            FILE *f = std::fopen(jp.c_str(), "wb");
            ok = f && std::fwrite(jpeg.data(), 1, jpeg.size(), f) == jpeg.size();
            if (f) ok = (std::fclose(f) == 0) && ok;
            if (!ok) std::remove(jp.c_str());
            else g_last_outputs.push_back({jp, "jpeg", label});
        }
        if (!ok) {
            if (ferr.empty()) ferr = "could not write the JPEG";
            std::printf("GCam 8.4 finishing failed (%s): no JPEG for %s\n", ferr.c_str(), out_dng.c_str());
            if (finish_error && finish_error->empty()) *finish_error = ferr;
        }
    };
    // one engine run on a fresh Metal device (+ a fresh stress hook); false with *why set on failure
    auto engine_run = [&](sabre84::EngineOptions &eo, float p0, float p1, const char *label, sabre84::EngineResult &r) -> bool {
        std::unique_ptr<sabre84::SabreDevice84> dev = sabre84::make_metal_device(&err);
        if (!dev) { fail("Metal setup failed" + std::string(label) + ": " + err); return false; }
        if (stress) eo.flow_hook = gcam84::make_stress84_hook(cfg.gcam84_stress_p, cfg.gcam84_stress_sigma);
        eo.progress = [&, p0, p1, label](const std::string &s, float f) { if (progress) progress(s + label, p0 + (p1 - p0) * f); };
        if (!sabre84::run_sabre84(frames, paths, eo, *dev, r)) {
            g_last_diag += r.diag;
            if (r.empty_output) g_last_guard = true;
            fail("GCam 8.4 SABRE engine failed" + std::string(label) + ": " + (r.why.empty() ? std::string("unknown error") : r.why) +
                 (r.diag.empty() ? std::string() : "\n\ndiagnostics:\n" + r.diag));
            return false;
        }
        if (stress)
            g_last_diag += std::string("stress test (GCam's alignment-corruption hook): p ") + std::to_string(cfg.gcam84_stress_p) +
                           " sigma " + std::to_string(cfg.gcam84_stress_sigma) + ", robustness " +
                           (eo.rob.enabled ? "ON" : "OFF") + " -> " + base_of(eo.dng_path) + "\n";
        g_last_diag += r.diag;
        char line[256];
        std::snprintf(line, sizeof line, "GCam 8.4 SABRE%s: %d frames %dx%d -> %dx%d, base %d, snr %.2f, %.1f s; GPU self-check %lld/%lld differing",
                      label, r.frames, r.W, r.H, r.OW, r.OH, r.base_index, r.snr, r.seconds, r.verify_mismatch, r.verify_checked);
        std::printf("%s%s%s\n", line, r.verify_first.empty() ? "" : ": ", r.verify_first.c_str());
        if (progress) progress(line, p1);
        return true;   // the device (GPU buffers) is released here: the finishing has the memory
    };
    auto to_image = [](const sabre84::EngineResult &er) {
        Image im(er.PH, er.PW, 3);
        for (size_t i = 0; i < im.data.size() && i < er.preview.size(); ++i) im.data[i] = (float)er.preview[i] / 255.0f;
        return im;
    };
    const std::string label_on = stress ? "robustness ON" : "";
    sabre84::EngineResult r;
    if (!engine_run(o, 0.02f, stress ? 0.44f : 0.92f, stress ? " (robustness on)" : "", r)) return Image();
    for (int i = 0; i < 4; ++i) g_last_k[i] = r.k_gcam[i];
    g_last_align_tile = r.align_tile_gcam;
    g_last_k_ok = true;
    g_last_outputs.push_back({o.dng_path, "dng", label_on});
    for (const std::string &mf : r.mask_files) g_last_outputs.push_back({mf, "mask", "fraction of frames merged"});
    if (cfg.gcam84_sabre_jpeg) finish_to_jpeg(r, o.dng_path, o.software + jpeg_extra, label_on);
    std::vector<uint16_t>().swap(r.rgb);
    std::vector<uint16_t>().swap(r.base.px);
    if (stress) {
        sabre84::EngineOptions o2 = o;
        o2.rob.enabled = false;
        o2.keep_frames = false;
        o2.save_masks = false;
        o2.dng_path = stem_of(dng_path) + "_stress_robustOFF.dng";
        o2.software = provenance + stress_txt + ", robustness OFF";
        sabre84::EngineResult r2;
        if (!engine_run(o2, 0.48f, 0.92f, " (robustness off)", r2)) return Image();
        g_last_outputs.push_back({o2.dng_path, "dng", "robustness OFF"});
        // the OFF run's JPEG is finished too (both results are the point of the test)
        if (cfg.gcam84_sabre_jpeg) finish_to_jpeg(r2, o2.dng_path, o2.software + jpeg_extra, "robustness OFF");
        g_last_preview_off = to_image(r2);
        std::printf("GCam 8.4 SABRE stress test (p %.4g, sigma %.4g): robustness ON + OFF written\n", (double)cfg.gcam84_stress_p,
                    (double)cfg.gcam84_stress_sigma);
    }
    Image preview = to_image(r);   // the robustness-ON run's (the main output's)
    if (progress) progress("Done", 1.0f);
    return preview;
#endif
}

}  // namespace

std::vector<Gcam84Output> gcam84_last_outputs() {
    std::vector<Gcam84Output> v;
    v.swap(g_last_outputs);
    return v;
}

Image gcam84_last_preview_off() {
    Image im;
    std::swap(im, g_last_preview_off);
    return im;
}

bool gcam84_last_kernel_values(float gcam[4]) {
    if (!g_last_k_ok) return false;
    for (int i = 0; i < 4; ++i) gcam[i] = g_last_k[i];
    return true;
}

int gcam84_last_align_tile() { return g_last_k_ok ? g_last_align_tile : 0; }

std::string gcam84_last_run_diag(bool *guard_fired) {   // returns and clears (never reported twice)
    if (guard_fired) *guard_fired = g_last_guard;
    std::string d;
    d.swap(g_last_diag);
    g_last_guard = false;
    return d;
}

Image process_burst_gcam84_sabre_paths(const std::vector<std::string> &paths, const Config &cfg, const std::string &dng_path,
                                       const ProgressFn &progress, std::string *why, std::string *finish_error) {
    // the burst in the given order (= file order of the reference), first 8 frames, decoded like the reference
    g_last_diag.clear();
    g_last_guard = false;
    g_last_outputs.clear();
    g_last_preview_off = Image();
    const size_t n = std::min<size_t>(paths.size(), 8);
    if (n < 2) { if (why) *why = "needs at least 2 frames"; return Image(); }
    if (missing_resource(cfg, why)) return Image();
    std::vector<sabre84::RawFrame> frames(n);
    for (size_t k = 0; k < n; ++k) {
        if (progress) progress("GCam 8.4 SABRE: reading frame " + std::to_string(k + 1), 0.01f * (float)k / (float)n);
        if (!sabre84::read_raw_frame(paths[k], frames[k])) { if (why) *why = "cannot read " + paths[k]; return Image(); }
    }
    const std::vector<std::string> used(paths.begin(), paths.begin() + (long)n);
    return run(frames, used, std::vector<sabre84::DngTag>(), cfg, dng_path, progress, why, finish_error);
}

Image process_burst_gcam84_sabre_capture(const std::vector<Gcam84CaptureFrame> &in, const Gcam84CaptureMeta &meta,
                                         const Config &cfg, const std::string &dng_path, const ProgressFn &progress,
                                         std::string *why, std::string *finish_error) {
    g_last_diag.clear();
    g_last_guard = false;
    g_last_outputs.clear();
    g_last_preview_off = Image();
    const size_t n = std::min<size_t>(in.size(), 8);
    if (n < 2) { if (why) *why = "needs at least 2 frames"; return Image(); }
    if (missing_resource(cfg, why)) return Image();
    std::vector<sabre84::RawFrame> frames(n);
    for (size_t k = 0; k < n; ++k) {
        const Gcam84CaptureFrame &c = in[k];
        sabre84::RawFrame &f = frames[k];
        if (!c.data || c.w <= 0 || c.h <= 0 || c.bytes_per_row < 2 * c.w) { if (why) *why = "bad raw buffer"; return Image(); }
        f.w = c.w;
        f.h = c.h;
        f.px.resize((size_t)c.w * c.h);
        for (int y = 0; y < c.h; ++y) std::memcpy(&f.px[(size_t)y * c.w], c.data + (size_t)y * c.bytes_per_row, (size_t)c.w * 2);
        for (int s = 0; s < 4; ++s) f.black[s] = meta.black[s];
        f.white = meta.white;
        f.exp_s = c.exposure_s;
        f.iso = c.iso;
        for (int i = 0; i < 3; ++i) f.neutral[i] = meta.neutral[i];
        f.noise_s = meta.noise_s;
        f.noise_o = meta.noise_o;
        for (int i = 0; i < 2; ++i)
            for (int j = 0; j < 2; ++j) f.cfa[i][j] = meta.cfa[i][j];
    }
    // IFD0 tags from the capture metadata (no source DNG): camera, orientation, colour matrix, AsShotNeutral
    std::vector<sabre84::DngTag> tags;
    if (!cfg.camera_make.empty()) tags.push_back(sabre84::dng_tag_ascii(271, cfg.camera_make));
    if (!cfg.camera_model.empty()) {
        tags.push_back(sabre84::dng_tag_ascii(272, cfg.camera_model));
        tags.push_back(sabre84::dng_tag_ascii(50708, (cfg.camera_make.empty() ? std::string() : cfg.camera_make + " ") + cfg.camera_model));
    }
    tags.push_back(sabre84::dng_tag_short(274, {(uint16_t)std::max(1, std::min(8, cfg.orientation))}));
    if (cfg.has_color_matrix) {
        std::vector<int32_t> m;
        for (int i = 0; i < 9; ++i) { m.push_back((int32_t)std::lround(cfg.color_matrix[i] * 10000.0)); m.push_back(10000); }
        tags.push_back(sabre84::dng_tag_srational(50721, m));
        tags.push_back(sabre84::dng_tag_short(50778, {21}));   // D65 (the capture metadata does not name it)
    }
    {
        std::vector<uint32_t> nn;
        for (int i = 0; i < 3; ++i) { nn.push_back((uint32_t)std::llround(meta.neutral[i] * 1000000000.0)); nn.push_back(1000000000u); }
        tags.push_back(sabre84::dng_tag_rational(50728, nn));
    }
    // ColorimetricReference = 1, as 88759c3's DngStreamWriter wrote it (live capture; with DNG input the source DNG's
    // own colour / profile tags are copied whole instead, sabre84_io.cpp dng_tags_from_source)
    tags.push_back(sabre84::dng_tag_short(50831, {1}));
    return run(frames, std::vector<std::string>(), tags, cfg, dng_path, progress, why, finish_error);
}

}  // namespace hhsr
