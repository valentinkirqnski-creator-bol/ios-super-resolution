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
    o.dng_path = dng_path;
    o.dng_tags = tags;
    o.keep_rgb = cfg.gcam63_sabre_jpeg;
    o.save_masks = cfg.gcam63_sabre_save_mask;
    o.mask_dir = dir_of(dng_path);
    o.mask_tag = base_of(stem_of(dng_path));
    o.progress = [&](const std::string &s, float f) { if (progress) progress(s, 0.02f + 0.9f * f); };
    sabre63::EngineResult r;
    if (!sabre63::run_sabre63(frames, o, *dev, r)) return fail(r.why);
    dev.reset();
    char line[256];
    std::snprintf(line, sizeof line, "GCam 6.3 SABRE: %d frames %dx%d -> %dx%d, snr %.2f, %.1f s; GPU self-check %lld/%lld differing",
                  r.frames, r.W, r.H, r.OW, r.OH, r.snr, r.seconds, r.verify_mismatch, r.verify_checked);
    std::printf("%s%s%s\n", line, r.verify_first.empty() ? "" : ": ", r.verify_first.c_str());
    if (progress) progress(line, 0.93f);
    if (cfg.gcam63_sabre_jpeg) {
        Gcam63FinishMeta meta;
        sabre63::fill_finish_meta(frames[0], tags, r, meta);
        std::vector<uint8_t> jpeg;
        std::string ferr;
        Gcam63FinishStats st;
        if (progress) progress("GCam 6.3 finishing", 0.94f);
        bool ok = sabre63::finish_jpeg(r, o.mode, meta, cfg.gcam63_lib_path, 0, jpeg, &ferr, &st);
        if (ok) {
            const std::string jp = stem_of(dng_path) + ".gcam63.jpg";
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
            write_legacy_dng(stem_of(dng_path) + ".gcam63_legacy.dng", r, c);
        }
        std::vector<uint16_t>().swap(r.rgb);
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
