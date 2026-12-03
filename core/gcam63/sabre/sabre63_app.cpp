// sabre63_app.cpp - see sabre63_app.h
#include "sabre63_app.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>

#include "sabre63_engine.h"
#include "sabre63_finish_glue.h"
#if defined(__APPLE__)
#include "sabre63_metal.h"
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
int orientation_of(const std::vector<sabre63::DngTag> &tags) {
    for (const sabre63::DngTag &t : tags)
        if (t.code == 274 && t.type == 3 && t.data.size() >= 2) {
            const int v = (int)t.data[0] | ((int)t.data[1] << 8);
            return (v >= 1 && v <= 8) ? v : 0;
        }
    return 0;
}

void put16(std::vector<uint8_t> &b, uint32_t v) { b.push_back((uint8_t)(v & 0xff)); b.push_back((uint8_t)((v >> 8) & 0xff)); }
void put32(std::vector<uint8_t> &b, uint32_t v) { put16(b, v & 0xffff); put16(b, v >> 16); }

// Diagnostics of the last run (gcam63_last_run_diag): SABRE's and the finishing's text, and whether a guard fired.
std::string g_last_diag;
bool g_last_guard = false;

// Provenance in the finished JPEG: an APP1 Exif segment (IFD0: Orientation if known, Software = the provenance
// string) and a COM segment with the provenance string + the run's diagnostics (comment; capped at 60000 bytes),
// inserted after the encoder's SOI + JFIF APP0. Pixel data and every other byte of GCam's JPEG stay as they are.
void add_jpeg_provenance(std::vector<uint8_t> &jpeg, const std::string &software, int orientation,
                         const std::string &comment = std::string()) {
    if (jpeg.size() < 4 || jpeg[0] != 0xFF || jpeg[1] != 0xD8) return;
    size_t at = 2;   // after SOI, and after a JFIF APP0 if present
    if (jpeg.size() >= 6 && jpeg[2] == 0xFF && jpeg[3] == 0xE0) at = 4 + (((size_t)jpeg[4] << 8) | jpeg[5]);
    if (at > jpeg.size()) return;
    const std::string sw = software.substr(0, 4000);
    // TIFF (little endian): header, IFD0 with 1-2 entries, next-IFD 0, then the Software string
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
    const char *m = cfg.gcam63_lib_path.empty() ? "the Google Camera 6.3 library is not imported (Settings > Import Google Camera 6.3 library)"
                    : cfg.gcam63_alu_path.empty() ? "sabre63_alu.bin is missing from the app bundle" : nullptr;
    if (m && why) *why = m;
    return m != nullptr;
}

Image run(std::vector<sabre63::RawFrame> &frames, const std::vector<sabre63::DngTag> &tags, const Config &cfg,
          const std::string &dng_path, const ProgressFn &progress, std::string *why, std::string *finish_error) {
    if (finish_error) finish_error->clear();
    g_last_diag.clear();
    g_last_guard = false;
    auto fail = [&](const std::string &m) {
        if (why) *why = m;
        return Image();
    };
#if !defined(__APPLE__)
    (void)frames; (void)tags; (void)cfg; (void)dng_path; (void)progress;
    return fail("the GCam 6.3 SABRE engine needs Metal (the PC mirror is tools/gcam63_sabre)");
#else
    std::string err;
    std::unique_ptr<sabre63::SabreDevice> dev = sabre63::make_metal_device(&err);
    if (!dev) return fail("Metal setup failed: " + err);
    sabre63::EngineOptions o;
    o.lib_path = cfg.gcam63_lib_path;
    o.alu_path = cfg.gcam63_alu_path;
    o.mode = cfg.scale > 1.5f ? sabre63::Mode::Full2x : sabre63::Mode::X1;
    // provenance: IFD0 Software of every DNG this run writes (and EXIF Software / COM of its JPEGs)
    const std::string provenance = "FuzeFrame GCam 6.3 SABRE replica (" + build_id() + "), mode " +
                                   (o.mode == sabre63::Mode::X1 ? "1x" : "2x");
    o.software = provenance;
    const int jpeg_orientation = orientation_of(tags);
    o.rob.enabled = cfg.gcam63_robustness;
    o.rob.mult_rgb = cfg.gcam63_rob_mult_rgb;
    o.rob.mult_green = cfg.gcam63_rob_mult_green;
    o.rob.green_ratio = cfg.gcam63_rob_green_ratio;
    o.rob.boost = cfg.gcam63_rob_boost;
    o.rob.boost_var = cfg.gcam63_rob_boost_var;
    o.rob.motion_factor = cfg.gcam63_rob_motion_factor;
    o.rob.unb_factor = cfg.gcam63_rob_unb_factor;
    o.rob.unb_scale = cfg.gcam63_rob_unb_scale;
    o.rob.unb_offset = cfg.gcam63_rob_unb_offset;
    o.rob.dilate_div = cfg.gcam63_rob_dilate_div;
    o.rob.noise_mult = cfg.gcam63_rob_noise_mult;
    o.rob.wscale_mult = cfg.gcam63_rob_wscale_mult;

    o.dng_path = dng_path;
    o.dng_tags = tags;
    o.keep_rgb = cfg.gcam63_sabre_jpeg;
    o.save_masks = cfg.gcam63_sabre_save_mask;
    o.mask_dir = dir_of(dng_path);
    o.mask_tag = base_of(stem_of(dng_path));
    // "Robustness stress test" (Config::gcam63_stress): GCam's own alignment-corruption hook; SABRE runs twice on the
    // same corrupted flow (the hook's RNG restarts per run): robustness ON -> <stem>_stress_robustON.dng (+ masks),
    // robustness OFF -> <stem>_stress_robustOFF.dng; JPEG mode: <that stem>.gcam63.jpg for each
    const bool stress = cfg.gcam63_stress;
    if (stress) {
        o.stress_p = cfg.gcam63_stress_p;
        o.stress_sigma = cfg.gcam63_stress_sigma;
        o.rob.enabled = true;
        o.keep_frames = true;   // the second run needs the frames again
        o.dng_path = stem_of(dng_path) + "_stress_robustON.dng";
        char st[96];
        std::snprintf(st, sizeof st, ", stress test p %.4g sigma %.4g", (double)o.stress_p, (double)o.stress_sigma);
        o.software = provenance + st + ", robustness ON";
    }
    // the merge -> GCam 6.3 finishing -> <stem of out_dng>.gcam63.jpg (no fallback renderer: on failure the reason goes
    // to *finish_error and the caller keeps the SABRE DNG). GCam's AE runs on frame 0's raw BEFORE the engine frees the frames (sabre63_finish_glue.h call order)
    Gcam63FinishMeta meta0;
    if (cfg.gcam63_sabre_jpeg) sabre63::prepare_finish_meta(frames[0], tags, cfg.gcam63_lib_path, meta0);
    auto finish_to_jpeg = [&](sabre63::EngineResult &rr, const std::string &out_dng, const std::string &software) {
        Gcam63FinishMeta meta = meta0;
        sabre63::fill_finish_meta(frames[0], tags, rr, meta);
        std::vector<uint8_t> jpeg;
        std::string ferr;
        Gcam63FinishStats st;
        if (progress) progress("GCam 6.3 finishing", 0.94f);
        bool ok;
        if (o.mode == sabre63::Mode::X1) {
            // 1x: GCam's finishing pads 4032 -> 4096 with the merge buffer's columns right of rect A, so it gets
            // GCam's rect-B buffer (zero tile padding, as GCam's resolve leaves it) with crop = rect A; RAISR 2x
            std::vector<uint16_t> rb;
            int bw = 0, bh = 0, crop[4] = {0, 0, 0, 0};
            ok = sabre63::rect_b_merge(rr, rb, bw, bh, crop);
            if (ok) {
                meta.crop_x0 = crop[0]; meta.crop_y0 = crop[1]; meta.crop_x1 = crop[2]; meta.crop_y1 = crop[3];
                ok = gcam63_finish_to_jpeg_ex(rb.data(), bw, bh, meta, cfg.gcam63_lib_path.c_str(), 2 * rr.OW, 2 * rr.OH, 0,
                                              jpeg, ferr, &st);
            } else {
                ferr = "no rect-B merge";
            }
        } else {
            ok = sabre63::finish_jpeg(rr, o.mode, meta, cfg.gcam63_lib_path, 0, jpeg, &ferr, &st);
        }
        // diagnostics: the finishing's text (stage statistics, device, guard) after SABRE's
        g_last_diag += "finishing of " + base_of(out_dng) + ": " + (ok ? "ok" : "FAILED: " + ferr) +
                       (st.cpu_fallback ? " (GPU result rejected, CPU re-run)" : "") + "\n" + st.diag;
        if (st.guard_fired || st.cpu_fallback) g_last_guard = true;
        if (ok) {
            add_jpeg_provenance(jpeg, software, jpeg_orientation, g_last_diag);
            const std::string jp = stem_of(out_dng) + ".gcam63.jpg";
            FILE *f = std::fopen(jp.c_str(), "wb");
            ok = f && std::fwrite(jpeg.data(), 1, jpeg.size(), f) == jpeg.size();
            if (f) ok = (std::fclose(f) == 0) && ok;
            if (!ok) std::remove(jp.c_str());
        }
        if (!ok) {
            if (ferr.empty()) ferr = "could not write the JPEG";
            std::printf("GCam 6.3 finishing failed (%s): no JPEG for %s\n", ferr.c_str(), out_dng.c_str());
            if (finish_error && finish_error->empty()) *finish_error = ferr;
        }
        std::vector<uint16_t>().swap(rr.rgb);
    };
    o.progress = [&](const std::string &s, float f) { if (progress) progress(s, 0.02f + (stress ? 0.45f : 0.9f) * f); };
    sabre63::EngineResult r;
    if (!sabre63::run_sabre63(frames, o, *dev, r)) {
        g_last_diag = r.diag;
        if (r.empty_output) g_last_guard = true;
        return fail("GCam 6.3 SABRE engine failed: " + (r.why.empty() ? std::string("unknown error") : r.why) +
                    (r.diag.empty() ? std::string() : "\n\ndiagnostics:\n" + r.diag));
    }
    g_last_diag = r.diag;
    char line[256];
    std::snprintf(line, sizeof line, "GCam 6.3 SABRE: %d frames %dx%d -> %dx%d, snr %.2f, %.1f s; GPU self-check %lld/%lld differing",
                  r.frames, r.W, r.H, r.OW, r.OH, r.snr, r.seconds, r.verify_mismatch, r.verify_checked);
    std::printf("%s%s%s\n", line, r.verify_first.empty() ? "" : ": ", r.verify_first.c_str());
    if (progress) progress(line, stress ? 0.47f : 0.93f);
    dev.reset();
    if (cfg.gcam63_sabre_jpeg) finish_to_jpeg(r, o.dng_path, o.software);
    if (stress) {
        dev = sabre63::make_metal_device(&err);   // a fresh device for the second run
        if (!dev) return fail("Metal setup failed (stress test, second run): " + err);
        sabre63::EngineOptions o2 = o;
        o2.rob.enabled = false;
        o2.keep_frames = false;
        o2.save_masks = false;
        o2.dng_path = stem_of(dng_path) + "_stress_robustOFF.dng";
        o2.software = provenance + ", stress test, robustness OFF";
        o2.progress = [&](const std::string &s, float f) { if (progress) progress(s + " (robustness off)", 0.48f + 0.45f * f); };
        sabre63::EngineResult r2;
        if (!sabre63::run_sabre63(frames, o2, *dev, r2)) {
            g_last_diag += r2.diag;
            if (r2.empty_output) g_last_guard = true;
            return fail("stress test, robustness-off run: " + r2.why + (r2.diag.empty() ? std::string() : "\n\ndiagnostics:\n" + r2.diag));
        }
        g_last_diag += r2.diag;
        dev.reset();
        std::printf("GCam 6.3 SABRE stress test (p %.4g, sigma %.4g): robustness ON + OFF written\n", (double)o.stress_p,
                    (double)o.stress_sigma);
        if (cfg.gcam63_sabre_jpeg) finish_to_jpeg(r2, o2.dng_path, o2.software);
    }
    Image preview(r.PH, r.PW, 3);
    for (size_t i = 0; i < preview.data.size() && i < r.preview.size(); ++i) preview.data[i] = (float)r.preview[i] / 255.0f;
    if (progress) progress("Done", 1.0f);
    return preview;
#endif
}

}  // namespace

std::string gcam63_last_run_diag(bool *guard_fired) {   // returns and clears (never reported twice)
    if (guard_fired) *guard_fired = g_last_guard;
    std::string d;
    d.swap(g_last_diag);
    g_last_guard = false;
    return d;
}

Image process_burst_gcam63_sabre_paths(const std::vector<std::string> &paths, const Config &cfg, const std::string &dng_path,
                                       const ProgressFn &progress, std::string *why, std::string *finish_error) {
    // the burst in the given order (frame 0 = base), first 8 frames, decoded like the reference (LibRaw + TIFF tags)
    g_last_diag.clear();   // no stale diagnostics if this burst stops before the engine
    g_last_guard = false;
    const size_t n = std::min<size_t>(paths.size(), 8);
    if (n < 2) { if (why) *why = "needs at least 2 frames"; return Image(); }
    if (missing_resource(cfg, why)) return Image();
    std::vector<sabre63::RawFrame> frames(n);
    for (size_t k = 0; k < n; ++k) {
        if (progress) progress("GCam 6.3 SABRE: reading frame " + std::to_string(k + 1), 0.01f * (float)k / (float)n);
        if (!sabre63::read_raw_frame(paths[k], frames[k])) { if (why) *why = "cannot read " + paths[k]; return Image(); }
    }
    const std::vector<sabre63::DngTag> tags = sabre63::dng_tags_from_source(paths[0]);
    return run(frames, tags, cfg, dng_path, progress, why, finish_error);
}

Image process_burst_gcam63_sabre_capture(const std::vector<Gcam63CaptureFrame> &in, const Gcam63CaptureMeta &meta,
                                         const Config &cfg, const std::string &dng_path, const ProgressFn &progress,
                                         std::string *why, std::string *finish_error) {
    g_last_diag.clear();   // no stale diagnostics if this burst stops before the engine
    g_last_guard = false;
    const size_t n = std::min<size_t>(in.size(), 8);
    if (n < 2) { if (why) *why = "needs at least 2 frames"; return Image(); }
    if (missing_resource(cfg, why)) return Image();
    std::vector<sabre63::RawFrame> frames(n);
    for (size_t k = 0; k < n; ++k) {
        const Gcam63CaptureFrame &c = in[k];
        sabre63::RawFrame &f = frames[k];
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
    std::vector<sabre63::DngTag> tags;
    if (!cfg.camera_make.empty()) tags.push_back(sabre63::dng_tag_ascii(271, cfg.camera_make));
    if (!cfg.camera_model.empty()) {
        tags.push_back(sabre63::dng_tag_ascii(272, cfg.camera_model));
        tags.push_back(sabre63::dng_tag_ascii(50708, (cfg.camera_make.empty() ? std::string() : cfg.camera_make + " ") + cfg.camera_model));
    }
    tags.push_back(sabre63::dng_tag_short(274, {(uint16_t)std::max(1, std::min(8, cfg.orientation))}));
    if (cfg.has_color_matrix) {
        std::vector<int32_t> m;
        for (int i = 0; i < 9; ++i) { m.push_back((int32_t)std::lround(cfg.color_matrix[i] * 10000.0)); m.push_back(10000); }
        tags.push_back(sabre63::dng_tag_srational(50721, m));
        tags.push_back(sabre63::dng_tag_short(50778, {21}));   // D65 (the capture metadata does not name it)
    }
    {
        std::vector<uint32_t> nn;
        for (int i = 0; i < 3; ++i) { nn.push_back((uint32_t)std::llround(meta.neutral[i] * 1000000000.0)); nn.push_back(1000000000u); }
        tags.push_back(sabre63::dng_tag_rational(50728, nn));
    }
    return run(frames, tags, cfg, dng_path, progress, why, finish_error);
}

}  // namespace hhsr
