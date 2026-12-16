// Handheld MFSR Merge: the app side (frames in, DNG out). See ssr_pipeline.h.
#include "ssr_pipeline.h"

#include "ssr_engine.h"
#include "../dng_writer.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <memory>
#include <mutex>
#include <vector>

namespace hhsr {

// pipeline_paths.cpp: the app's preview sampler (linear, pre-whitened sample -> preview pixel).
void rawlens_preview_store_sample(Image& preview, int py, int px, f32 cn0, f32 cn1, f32 cn2,
                                  const Config& work, int nch);

namespace {

std::mutex g_k_mu;
float g_last_k[2] = {0, 0};
bool g_last_k_ok = false;

double now_ms() {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

// The reference DNG's description as the reference program reads it (rawpy / exifread): per-site integer black levels,
// integer white level, camera white balance R, G, B, G, NoiseProfile expanded to R, G1, B, G2.
bool make_meta(const Config& c, int W, int H, ssr::Meta& m, std::string& err) {
    m.w = W;
    m.h = H;
    for (int i = 0; i < 2; ++i)
        for (int j = 0; j < 2; ++j) m.cfa[i][j] = std::min(2, std::max(0, (int)c.cfa.p[i][j]));
    if (ssr::cfa_flip(m.cfa) < 0) { err = "unsupported CFA (needs a 2 x 2 Bayer pattern)"; return false; }
    if (!c.has_black_levels || !(c.white_level > 0.f)) { err = "no black / white levels"; return false; }
    const int col[4] = {0, 1, 2, 1};   // R, G1, B, G2
    for (int i = 0; i < 4; ++i) {
        m.black[i] = (int)std::lround(c.black_levels[col[i]]);
        m.wb[i] = (double)c.white_balance[col[i]];
        if (!(m.wb[i] > 0.0) || !std::isfinite(m.wb[i])) { err = "invalid white balance"; return false; }
    }
    m.white = (int)std::lround(c.white_level);
    const int np = c.noise_profile_pairs;
    if (np != 1 && np != 3 && np != 4) {
        err = "needs the DNG NoiseProfile (1, 3 or 4 planes; found " + std::to_string(np) + ")";
        return false;
    }
    const int plane[3][4] = {{0, 0, 0, 0}, {0, 1, 2, 1}, {0, 1, 2, 3}};
    const int* pl = plane[np == 1 ? 0 : (np == 3 ? 1 : 2)];
    for (int i = 0; i < 4; ++i) {
        m.alpha[i] = c.noise_profile_raw[2 * pl[i]];
        m.beta[i] = c.noise_profile_raw[2 * pl[i] + 1];
        if (!std::isfinite(m.alpha[i]) || !std::isfinite(m.beta[i])) { err = "invalid NoiseProfile"; return false; }
    }
    return true;
}

}  // namespace

Image process_burst_ssr_to_dng(int frame_count, const RawFrameLoaderFn& loader, const Config& cfg,
                               const std::string& dng_path, const ProgressFn& progress, int maxPreviewDim,
                               std::string* why) {
    auto report = [&](const std::string& s, float f) { if (progress) progress(s, f); };
    auto fail = [&](const std::string& m) -> Image {
        if (why) *why = m;
        return Image();
    };
    if (frame_count < 1 || !loader) return fail("no frames");
    const double t0 = now_ms();
    Config work = cfg;
    work.burst_frame_count = frame_count;
    report("Handheld MFSR: loading the reference", 0.01f);
    Image ref = loader(0, work, true, 0, 0);
    if (ref.h <= 0 || ref.w <= 0) return fail("reference frame could not be decoded");
    if (!ref.dn || ref.dn->size() != (size_t)ref.h * ref.w) return fail("the reference's sensor values are missing");
    const int W = ref.w, H = ref.h;
    ssr::Input in;
    std::string err;
    if (!make_meta(work, W, H, in.meta, err)) return fail(err);
    const int scale = (int)std::lround(work.scale);
    if ((scale != 1 && scale != 2) || std::fabs(work.scale - (float)scale) > 1e-6f) return fail("scale must be 1x or 2x");
    in.frames = frame_count;
    in.scale = scale;
    in.grid_offset = work.ssr_grid_offset_enabled;
    in.k_detail = work.ssr_k_detail > 0.f ? (double)work.ssr_k_detail : -1.0;
    in.k_denoise = work.ssr_k_denoise > 0.f ? (double)work.ssr_k_denoise : -1.0;
    std::shared_ptr<const std::vector<uint16_t>> ref_dn = ref.dn;
    ref = Image();
    in.load = [&](int k, uint16_t* dst, std::string* e) -> bool {
        if (k == 0) {
            std::memcpy(dst, ref_dn->data(), ref_dn->size() * 2);
            ref_dn.reset();
            return true;
        }
        Config c = work;
        Image im = loader(k, c, false, H, W);
        if (im.h != H || im.w != W) { *e = "could not be decoded at the reference's size"; return false; }
        if (!im.dn || im.dn->size() != (size_t)W * H) { *e = "its sensor values are missing"; return false; }
        std::memcpy(dst, im.dn->data(), (size_t)W * H * 2);
        return true;
    };

    std::unique_ptr<ssr::Dev> dev;
#if defined(__APPLE__)
    dev = ssr::make_metal_dev(&err);
    if (!dev) return fail("Metal: " + err);
#else
    dev = ssr::make_cpu_dev();
#endif

    // output: the DNG streamed band by band, the preview from the same rows
    const int OW = W * scale, OH = H * scale;
    DngStreamWriter writer;
    const std::string& model = work.camera_model.empty() ? std::string("HandheldSR-x2") : work.camera_model;
    const std::string& make = work.camera_make.empty() ? std::string("HandheldSR") : work.camera_make;
    const CaptureExif exif = DngStreamWriter::exif_from_config(work);
    if (!writer.open(dng_path, OW, OH, model, work.orientation, work.has_color_matrix ? work.color_matrix : nullptr,
                     work.white_balance, work.bake_srgb, make, work.has_cam_to_srgb ? work.cam_to_srgb : nullptr,
                     work.raw_prewhitened && !dng_unwhiten_active(work, 3), work.dng_codec, &exif,
                     work.num_threads))
        return fail("cannot open output DNG");
    float sg[3];
    dng_unwhiten_gains(work, 3, sg);
    // engine RGB (white-balanced by the camera gains) -> the app's merge space (pre-whitened by wb[c] / wb[G] when the
    // loader pre-whitens, else camera RGB)
    float k[3];
    for (int c = 0; c < 3; ++c) {
        const float wg = work.white_balance[c] / work.white_balance[1];
        k[c] = (work.raw_prewhitened ? wg : 1.f) / work.white_balance[c];
    }
    const float pscale = std::min(1.f, (float)maxPreviewDim / (float)std::max(OH, OW));
    const int ph = std::max(1, (int)(OH * pscale)), pw = std::max(1, (int)(OW * pscale));
    Image preview(ph, pw, 3);
    std::vector<uint16_t> rows;
    ssr::Sink sink = [&](const float* rgb, int y0, int cnt, std::string* e) -> bool {
        rows.resize((size_t)cnt * OW * 3);
        for (int i = 0; i < cnt; ++i)
            for (int x = 0; x < OW; ++x)
                for (int c = 0; c < 3; ++c) {
                    const size_t o = ((size_t)i * OW + x) * 3 + c;
                    float v = rgb[o] * k[c] * sg[c];
                    v = std::isfinite(v) ? v : 0.f;
                    rows[o] = (uint16_t)std::lround(std::min(1.f, std::max(0.f, v)) * 65535.f);
                }
        if (!writer.write_rows(rows.data(), cnt)) { *e = "DNG write failed"; return false; }
        const int y1 = y0 + cnt;
        const int py0 = (int)std::ceil(y0 * pscale - 0.5f), py1 = (int)std::ceil(y1 * pscale - 0.5f);
        for (int py = std::max(0, py0); py < std::min(ph, py1); ++py) {
            const int y = std::min(OH - 1, (int)((py + 0.5f) / pscale));
            if (y < y0 || y >= y1) continue;
            for (int px = 0; px < pw; ++px) {
                const int x = std::min(OW - 1, (int)((px + 0.5f) / pscale));
                const float* p = &rgb[((size_t)(y - y0) * OW + x) * 3];
                rawlens_preview_store_sample(preview, py, px, std::max(0.f, p[0] * k[0]), std::max(0.f, p[1] * k[1]),
                                             std::max(0.f, p[2] * k[2]), work, 3);
            }
        }
        return true;
    };
    ssr::Output out;
    auto prog = [&](const char* s, float f) { report(s, 0.02f + 0.95f * f); };
    if (!ssr::run(in, *dev, sink, prog, out, &err)) {
        writer.close();
        std::remove(dng_path.c_str());
        return fail(err);
    }
    if (!writer.close()) return fail("DNG close failed");
    {
        std::lock_guard<std::mutex> lk(g_k_mu);
        g_last_k[0] = (float)out.auto_k_detail;
        g_last_k[1] = (float)out.auto_k_denoise;
        g_last_k_ok = true;
    }
    if (work.robustness_save_mask && frame_count > 1 && out.mw > 0 && out.mh > 0) {
        Image m(out.mh, out.mw, 1);
        std::copy(out.acc.begin(), out.acc.end(), m.data.begin());
        if (write_robustness_mask_pgm(m, frame_count - 1, dng_path, "", H, W)) report("Wrote robustness mask", 0.99f);
    }
    char line[160];
    std::snprintf(line, sizeof line, " | total %.1f s", (now_ms() - t0) / 1000.0);
    std::string log = out.log;
    while (!log.empty() && log.back() == '\n') log.pop_back();
    log += line;
    std::printf("%s\n", log.c_str());
    report(log, 0.995f);
    report("Done", 1.f);
    return preview;
}

bool ssr_last_kernel_values(float k[2]) {
    std::lock_guard<std::mutex> lk(g_k_mu);
    if (!g_last_k_ok) return false;
    k[0] = g_last_k[0];
    k[1] = g_last_k[1];
    return true;
}

}  // namespace hhsr
