// sabre63_app.cpp - see sabre63_app.h
#include "sabre63_app.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>

#include "../../dng_writer.h"
#include "../../raw_io.h"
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

// JPEG fallback (the finishing port failed): the merge in the app's own LinearRaw layout, so the app's current
// JPEG export (exportHDRJPEG) can render it. Linear camera RGB, 1 = white level, the capture's colour data.
bool write_legacy_dng(const std::string &path, const sabre63::EngineResult &r, const Config &c) {
    DngStreamWriter w;
    const std::string model = c.camera_model.empty() ? std::string("GCam63-SABRE") : c.camera_model;
    const std::string make = c.camera_make.empty() ? std::string("HandheldSR") : c.camera_make;
    const CaptureExif exif = DngStreamWriter::exif_from_config(c);
    if (!w.open(path, r.OW, r.OH, model, c.orientation, c.has_color_matrix ? c.color_matrix : nullptr, c.white_balance, false,
                make, c.has_cam_to_srgb ? c.cam_to_srgb : nullptr, false, c.dng_codec, &exif, c.num_threads))
        return false;
    std::vector<uint16_t> row((size_t)r.OW * 3 * 64);
    for (int y0 = 0; y0 < r.OH; y0 += 64) {
        const int rows = std::min(64, r.OH - y0);
        for (size_t i = 0; i < (size_t)rows * r.OW * 3; ++i) {
            const float v = ((float)r.rgb[(size_t)y0 * r.OW * 3 + i] - 1024.0f) / 15359.0f;
            row[i] = (uint16_t)std::lround(std::min(1.0f, std::max(0.0f, v)) * 65535.0f);
        }
        if (!w.write_rows(row.data(), rows)) return false;
    }
    return w.close();
}

Image run(std::vector<sabre63::RawFrame> &frames, const std::vector<sabre63::DngTag> &tags, const Config &cfg,
          const std::string &dng_path, const ProgressFn &progress, int maxPreviewDim, std::string *why,
          const std::string *base_dng_for_fallback) {
    auto fail = [&](const std::string &m) {
        if (why) *why = m;
        return Image();
    };
#if defined(__APPLE__)
    std::string err;
    std::unique_ptr<sabre63::SabreDevice> dev = sabre63::make_metal_device(&err);
    if (!dev) return fail("Metal: " + err);
#else
    return fail("the GCam 6.3 SABRE engine needs Metal (the PC mirror is tools/gcam63_sabre)");
#endif
#if defined(__APPLE__)
    sabre63::EngineOptions o;
    o.lib_path = cfg.gcam63_lib_path;
    o.alu_path = cfg.gcam63_alu_path;
    if (o.lib_path.empty()) return fail("Import the Google Camera 6.3 library in Settings to use GCam 6.3 SABRE");
    if (o.alu_path.empty()) return fail("sabre63_alu.bin missing from the app bundle");
    o.mode = cfg.scale > 1.5f ? sabre63::Mode::Full2x : sabre63::Mode::X1;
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
    }
    // the merge -> GCam 6.3 finishing -> <stem of out_dng>.gcam63.jpg (FALLBACK: <stem>.gcam63_legacy.dng)
    // GCam's AE runs on frame 0's raw BEFORE the engine frees the frames (sabre63_finish_glue.h call order)
    Gcam63FinishMeta meta0;
    if (cfg.gcam63_sabre_jpeg) sabre63::prepare_finish_meta(frames[0], tags, cfg.gcam63_lib_path, meta0);
    auto finish_to_jpeg = [&](sabre63::EngineResult &rr, const std::string &out_dng) {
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
        if (ok) {
            const std::string jp = stem_of(out_dng) + ".gcam63.jpg";
            FILE *f = std::fopen(jp.c_str(), "wb");
            ok = f && std::fwrite(jpeg.data(), 1, jpeg.size(), f) == jpeg.size();
            if (f) ok = (std::fclose(f) == 0) && ok;
            if (!ok) std::remove(jp.c_str());
        }
        if (!ok) {
            // FALLBACK (marked): the app's current JPEG path renders the merge from a DNG in the app's own layout
            std::printf("GCam 6.3 finishing failed (%s): app JPEG fallback\n", ferr.c_str());
            Config c = cfg;
            if (base_dng_for_fallback) {   // DNG input: the capture metadata the app's writer needs
                Config m = cfg;
                (void)load_raw_frame(*base_dng_for_fallback, m, true);
                c = m;
            }
            write_legacy_dng(stem_of(out_dng) + ".gcam63_legacy.dng", rr, c);
        }
        std::vector<uint16_t>().swap(rr.rgb);
    };
    o.progress = [&](const std::string &s, float f) { if (progress) progress(s, 0.02f + (stress ? 0.45f : 0.9f) * f); };
    sabre63::EngineResult r;
    if (!sabre63::run_sabre63(frames, o, *dev, r)) return fail(r.why);
    char line[256];
    std::snprintf(line, sizeof line, "GCam 6.3 SABRE: %d frames %dx%d -> %dx%d, snr %.2f, %.1f s; GPU self-check %lld/%lld differing",
                  r.frames, r.W, r.H, r.OW, r.OH, r.snr, r.seconds, r.verify_mismatch, r.verify_checked);
    std::printf("%s%s%s\n", line, r.verify_first.empty() ? "" : ": ", r.verify_first.c_str());
    if (progress) progress(line, stress ? 0.47f : 0.93f);
    dev.reset();
    if (cfg.gcam63_sabre_jpeg) finish_to_jpeg(r, o.dng_path);
    if (stress) {
        dev = sabre63::make_metal_device(&err);   // a fresh device for the second run
        if (!dev) return fail("Metal: " + err);
        sabre63::EngineOptions o2 = o;
        o2.rob.enabled = false;
        o2.keep_frames = false;
        o2.save_masks = false;
        o2.dng_path = stem_of(dng_path) + "_stress_robustOFF.dng";
        o2.progress = [&](const std::string &s, float f) { if (progress) progress(s + " (robustness off)", 0.48f + 0.45f * f); };
        sabre63::EngineResult r2;
        if (!sabre63::run_sabre63(frames, o2, *dev, r2)) return fail("stress test, robustness-off run: " + r2.why);
        dev.reset();
        std::printf("GCam 6.3 SABRE stress test (p %.4g, sigma %.4g): robustness ON + OFF written\n", (double)o.stress_p,
                    (double)o.stress_sigma);
        if (cfg.gcam63_sabre_jpeg) finish_to_jpeg(r2, o2.dng_path);
    }
    Image preview(r.PH, r.PW, 3);
    for (size_t i = 0; i < preview.data.size() && i < r.preview.size(); ++i) preview.data[i] = (float)r.preview[i] / 255.0f;
    (void)maxPreviewDim;
    if (progress) progress("Done", 1.0f);
    return preview;
#endif
}

}  // namespace

Image process_burst_gcam63_sabre_paths(const std::vector<std::string> &paths, const Config &cfg, const std::string &dng_path,
                                       const ProgressFn &progress, int maxPreviewDim, std::string *why) {
    // the burst in the given order (frame 0 = base), first 8 frames, decoded like the reference (LibRaw + TIFF tags)
    const size_t n = std::min<size_t>(paths.size(), 8);
    if (n < 2) { if (why) *why = "needs at least 2 frames"; return Image(); }
    std::vector<sabre63::RawFrame> frames(n);
    for (size_t k = 0; k < n; ++k) {
        if (progress) progress("GCam 6.3 SABRE: reading frame " + std::to_string(k + 1), 0.01f * (float)k / (float)n);
        if (!sabre63::read_raw_frame(paths[k], frames[k])) { if (why) *why = "cannot read " + paths[k]; return Image(); }
    }
    const std::vector<sabre63::DngTag> tags = sabre63::dng_tags_from_source(paths[0]);
    return run(frames, tags, cfg, dng_path, progress, maxPreviewDim, why, &paths[0]);
}

Image process_burst_gcam63_sabre_capture(const std::vector<Gcam63CaptureFrame> &in, const Gcam63CaptureMeta &meta,
                                         const Config &cfg, const std::string &dng_path, const ProgressFn &progress,
                                         int maxPreviewDim, std::string *why) {
    const size_t n = std::min<size_t>(in.size(), 8);
    if (n < 2) { if (why) *why = "needs at least 2 frames"; return Image(); }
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
    return run(frames, tags, cfg, dng_path, progress, maxPreviewDim, why, nullptr);
}

}  // namespace hhsr
