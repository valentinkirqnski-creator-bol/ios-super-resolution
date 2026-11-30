// RawLens whole-pipeline engines: the app side (frames in, DNG out). See rawlens_pipeline.h.
#include "rawlens_pipeline.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <vector>

#include "dng_writer.h"
#include "rawlens/lkrl/lkrl_full.h"
#include "rawlens/lkrl/lkrl_tuning.h"
#if __has_include("rawlens/mfsr/rawlens_mfsr.h") && !defined(HHSR_NO_RAWLENS_MFSR)
#include "rawlens/mfsr/rawlens_mfsr.h"
#define HHSR_HAVE_RAWLENS_MFSR 1
#endif

namespace hhsr {

// pipeline_paths.cpp: the app's preview sampler (linear, pre-whitened sample -> preview pixel).
void srsr_preview_store_sample(Image& preview, int py, int px, f32 cn0, f32 cn1, f32 cn2,
                               const Config& work, int nch);

namespace {

double now_ms() {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

// The burst as raw sensor samples. The app's loaders deliver (raw - black) / (white - black) x wb[c] / wb[G]
// per site (Config::raw_prewhitened); RawLens wants the sensor samples with their black / white levels.
// Undoing the white-balance gain and storing the normalised value at 16 bits (black 0, white 65535)
// gives RawLens the same normalised signal it computes from a DNG, to 1/65535.
struct RawBurst {
    int w = 0, h = 0;
    int cfa[4] = {0, 1, 1, 2};          // LibRaw codes, row-major 2x2
    float site_gain[4] = {1, 1, 1, 1};  // wb[c] / wb[G] applied by the loader at each site
    std::array<float, 3> wb{1, 1, 1};   // R, G, B gains (G = 1)
    std::vector<std::vector<uint16_t>> frames;
    std::vector<float> exposure;        // shutter x ISO per frame, 0 = unknown
};

bool to_u16(const Image& im, const RawBurst& b, std::vector<uint16_t>& out) {
    if (im.h != b.h || im.w != b.w || im.c != 1 || im.data.size() != (size_t)b.h * b.w) return false;
    out.resize((size_t)b.h * b.w);
    for (int y = 0; y < b.h; ++y) {
        const f32* src = &im.data[(size_t)y * b.w];
        uint16_t* dst = &out[(size_t)y * b.w];
        for (int x = 0; x < b.w; ++x) {
            float v = src[x] / b.site_gain[(y & 1) * 2 + (x & 1)];
            v = std::isfinite(v) ? v : 0.f;
            dst[x] = (uint16_t)std::lround(std::min(1.f, std::max(0.f, v)) * 65535.f);
        }
    }
    return true;
}

bool load_burst(int frame_count, const RawFrameLoaderFn& loader, Config& work, RawBurst& b,
                const ProgressFn& report, std::string& err) {
    Image ref = loader(0, work, true, 0, 0);
    if (ref.h <= 0 || ref.w <= 0 || ref.c != 1 || ref.data.size() != (size_t)ref.h * ref.w) {
        err = "reference frame could not be decoded";
        return false;
    }
    if ((ref.w & 1) || (ref.h & 1)) {
        err = "odd raw size";
        return false;
    }
    b.w = ref.w;
    b.h = ref.h;
    const bool wb_ok = std::isfinite(work.white_balance[1]) && work.white_balance[1] > 0.f;
    for (int c = 0; c < 3; ++c) {
        const float g = wb_ok ? work.white_balance[c] / work.white_balance[1] : 1.f;
        b.wb[c] = (std::isfinite(g) && g > 0.f) ? g : 1.f;
    }
    for (int s = 0; s < 4; ++s) {
        const int c = std::min(2, std::max(0, (int)work.cfa.p[s / 2][s % 2]));
        b.cfa[s] = c;
        b.site_gain[s] = work.raw_prewhitened ? b.wb[c] : 1.f;
    }
    b.frames.resize(frame_count);
    b.exposure.assign(frame_count, 0.f);
    if (!to_u16(ref, b, b.frames[0])) {
        err = "reference frame conversion failed";
        return false;
    }
    b.exposure[0] = ref.exposure;
    ref = Image();
    for (int k = 1; k < frame_count; ++k) {
        report("RawLens: loading frames", 0.02f + 0.08f * (float)k / frame_count);
        Config c = work;
        Image im = loader(k, c, false, b.h, b.w);
        if (!to_u16(im, b, b.frames[k])) {
            err = "frame " + std::to_string(k) + " could not be decoded";
            return false;
        }
        b.exposure[k] = im.exposure;
    }
    return true;
}

// Linear camera RGB (not white balanced, 1 = sensor clip) -> the app's linear RGB DNG + preview,
// exactly as the SRSR path writes its rows: pre-whitened samples scaled by the writer's
// un-whiten gains (Config::dng_store_unwhitened), preview from the pre-whitened values.
bool write_output(const std::vector<float>& rgb, int W, int H, const RawBurst& b, const Config& work,
                  const std::string& dng_path, int maxPreviewDim, Image& preview, std::string& err) {
    DngStreamWriter writer;
    const std::string& model = work.camera_model.empty() ? std::string("HandheldSR-x2") : work.camera_model;
    const std::string& make = work.camera_make.empty() ? std::string("HandheldSR") : work.camera_make;
    const CaptureExif exif = DngStreamWriter::exif_from_config(work);
    if (!writer.open(dng_path, W, H, model, work.orientation, work.has_color_matrix ? work.color_matrix : nullptr,
                     work.white_balance, work.bake_srgb, make, work.has_cam_to_srgb ? work.cam_to_srgb : nullptr,
                     work.raw_prewhitened && !dng_unwhiten_active(work, 3), work.dng_codec, &exif,
                     work.num_threads)) {
        err = "cannot open output DNG";
        return false;
    }
    float sg[3];
    dng_unwhiten_gains(work, 3, sg);
    // Camera RGB -> the app's merge space (pre-whitened when the loader pre-whitened).
    float k[3];
    for (int c = 0; c < 3; ++c) k[c] = work.raw_prewhitened ? b.wb[c] : 1.f;
    const float pscale = std::min(1.f, (float)maxPreviewDim / (float)std::max(H, W));
    const int ph = std::max(1, (int)(H * pscale)), pw = std::max(1, (int)(W * pscale));
    preview = Image(ph, pw, 3);
    const int band = 256;
    std::vector<uint16_t> rows((size_t)band * W * 3);
    for (int y0 = 0; y0 < H; y0 += band) {
        const int y1 = std::min(H, y0 + band);
        for (int y = y0; y < y1; ++y) {
            const float* src = &rgb[(size_t)y * W * 3];
            uint16_t* dst = &rows[(size_t)(y - y0) * W * 3];
            for (int x = 0; x < W; ++x)
                for (int c = 0; c < 3; ++c) {
                    float v = src[x * 3 + c] * k[c] * sg[c];
                    v = std::isfinite(v) ? v : 0.f;
                    dst[x * 3 + c] = (uint16_t)std::lround(std::min(1.f, std::max(0.f, v)) * 65535.f);
                }
        }
        if (!writer.write_rows(rows.data(), y1 - y0)) {
            err = "DNG write failed";
            return false;
        }
        const int py0 = (int)std::ceil(y0 * pscale - 0.5f), py1 = (int)std::ceil(y1 * pscale - 0.5f);
        for (int py = std::max(0, py0); py < std::min(ph, py1); ++py) {
            const int y = std::min(H - 1, (int)((py + 0.5f) / pscale));
            if (y < y0 || y >= y1) continue;
            for (int px = 0; px < pw; ++px) {
                const int x = std::min(W - 1, (int)((px + 0.5f) / pscale));
                const float* p = &rgb[((size_t)y * W + x) * 3];
                srsr_preview_store_sample(preview, py, px, std::max(0.f, p[0] * k[0]), std::max(0.f, p[1] * k[1]),
                                          std::max(0.f, p[2] * k[2]), work, 3);
            }
        }
    }
    if (!writer.close()) {
        err = "DNG close failed";
        return false;
    }
    return true;
}

// ---------------------------------------------------------------- LK-R Lite
bool run_lkr(const RawBurst& b, const Config& work, const ProgressFn& report, std::vector<float>& rgb, int& W,
             int& H, std::string& log, std::string& err) {
    const int s = (int)std::lround(work.scale);
    if (s != 1 && s != 2) {
        err = "LK-R supports 1x and 2x only";
        return false;
    }
    if (!work.rawlens_cache_dir.empty()) lkrl::Gpu::SetPipelineCacheFile(work.rawlens_cache_dir + "/lkrl_pipelines.bin");
    lkrl::Gpu gpu;
    if (!gpu.ok()) {
        err = "no Vulkan device (MoltenVK)";
        return false;
    }
    // RawLens app settings (lkrl_jni.cpp Merge): app defaults, 2 workers at 2x, 768 MB solver budget.
    lkrl::FullParams prm = lkrl::AppDefaults();
    prm.s = s;
    if (s >= 2) {
        prm.workers = std::min(prm.workers, 2);
        prm.min_workers = 2;
    }
    prm.solver_budget_mb = 768;
    // Exposure bracket (shutter x ISO differs by > 2 %): LK-R's HDR merge, as the RawLens CLI.
    const int K = (int)b.frames.size();
    const bool all = std::all_of(b.exposure.begin(), b.exposure.end(), [](float v) { return v > 0.f; });
    if (all && std::any_of(b.exposure.begin(), b.exposure.end(),
                           [&](float v) { return std::fabs(v / b.exposure[0] - 1.f) > 0.02f; }))
        prm.exposure = b.exposure;
    std::vector<lkrl::RawFrame> fr(K);
    for (int k = 0; k < K; ++k) fr[k] = {b.frames[k].data(), b.w, 0};
    const float black[4] = {0, 0, 0, 0};
    lkrl::FullStats st;
    report("LK-R: merging", 0.15f);
    if (!lkrl::MergeFull(&gpu, fr, b.w, b.h, b.cfa, black, 65535.f, b.wb, prm, lkrl::PriorFactory(), &rgb, &W, &H,
                         &st, &err))
        return false;
    // HDR: the clip level becomes 1 (the CLI also writes BaselineExposure; the app's writer has no field for it).
    const float hw = st.hdr_white > 0.f ? st.hdr_white : 1.f;
    if (hw != 1.f)
        for (float& v : rgb) v = std::isfinite(v) ? std::min(v / hw, 1.f) : 0.f;
    char line[256];
    std::snprintf(line, sizeof line, "LK-R Lite: %d frames %dx%d -> %dx%d, %d tiles, %d workers, sigma %.5f, %.1f s%s",
                  K, b.w, b.h, W, H, st.tiles, st.workers, st.sigma, st.ms_total / 1000.0,
                  prm.exposure.empty() ? "" : ", HDR bracket");
    log = line;
    return true;
}

// ---------------------------------------------------------------- MFSR
bool run_mfsr(const RawBurst& b, const Config& work, const ProgressFn& report, std::vector<float>& rgb, int& W,
              int& H, std::vector<std::vector<float>>* masks, int* mw, int* mh, std::string& log, std::string& err) {
#ifdef HHSR_HAVE_RAWLENS_MFSR
    rawlens::mfsr::BurstMeta meta;
    meta.width = b.w;
    meta.height = b.h;
    for (int s = 0; s < 4; ++s) {
        meta.cfa[s] = b.cfa[s];
        meta.black[s] = 0.f;
    }
    meta.white = 65535.f;
    // AsShotNeutral = 1 / gain (G = 1).
    for (int c = 0; c < 3; ++c) meta.as_shot_neutral[c] = 1.0 / b.wb[c];
    meta.has_as_shot_neutral = true;
    const std::string dir = work.rawlens_spv_dir;
    auto spirv = [&](const std::string& name) {
        std::vector<uint32_t> words;
        std::ifstream f(dir + "/" + name + ".spv", std::ios::binary | std::ios::ate);
        if (!f) return words;
        const std::streamsize n = f.tellg();
        if (n <= 0 || n % 4) return words;
        words.resize((size_t)n / 4);
        f.seekg(0);
        f.read(reinterpret_cast<char*>(words.data()), n);
        if (!f) words.clear();
        return words;
    };
    auto frames = [&](int index, std::vector<uint16_t>& raw) {
        if (index < 0 || index >= (int)b.frames.size()) return false;
        raw = b.frames[(size_t)index];
        return true;
    };
    rawlens::mfsr::Params p;
    p.scale = work.scale;
    p.keep_masks = masks != nullptr;
    // Noise LUT Monte Carlo split as on the 12-thread desktop RawLens's parity runs used, so the
    // output does not depend on the phone's core count.
    p.lut_threads = 12;
    p.tile_size = work.rawlens_mfsr_tile_size;
    // RawLens's Android pool cap: freed GPU buffers kept for reuse (values do not depend on it).
#ifdef _WIN32
    if (!std::getenv("SRP_POOL_CAP_MB")) _putenv("SRP_POOL_CAP_MB=64");
#else
    setenv("SRP_POOL_CAP_MB", "64", 0);
#endif
    rawlens::mfsr::Result r;
    auto prog = [&](const std::string& s, float f) { report("MFSR: " + s, 0.12f + 0.75f * f); };
    if (!rawlens::mfsr::Merge((int)b.frames.size(), meta, frames, spirv, p, &r, &err, prog)) return false;
    W = r.width;
    H = r.height;
    rgb.swap(r.rgb);
    if (masks) {
        masks->swap(r.masks);
        *mw = r.mask_width;
        *mh = r.mask_height;
    }
    log = r.log;
    return true;
#else
    (void)b; (void)work; (void)report; (void)rgb; (void)W; (void)H; (void)masks; (void)mw; (void)mh; (void)log;
    err = "MFSR engine not built";
    return false;
#endif
}

#ifdef HHSR_HAVE_RAWLENS_MFSR
// ---------------------------------------------------------------- MFSR hybrid
// RawLens MFSR's alignment and robustness (rawlens::mfsr::Analyze: bitwise the flow and weight
// RawLens's merge would use), merged by the standard Wronski kernel merge (merge_external_to_dng).
//
// Conventions (rawlens_mfsr.h): RawLens coordinates are continuous, sample x covers [x, x+1);
// FuzeFrame's merge puts pixel centres on integers (lr = output / scale), so FuzeFrame lr x is
// RawLens x + 0.5. FuzeFrame's dense field cell g (grey px, sx = 2) is sampled at lr 2g + 0.5 =
// RawLens 2g + 1, the centre of 2x2 cell g -- exactly where RawLens's weight cell g sits. The flow
// F is RawLens's uniform cubic B-spline over its tile grid, evaluated there; a displacement is the
// same in both conventions (m = p + F(p)).
static void rawlens_flow_at(const rawlens::mfsr::Analysis& a, const rawlens::mfsr::FrameAnalysis& f, double px,
                            double py, float& dx, float& dy) {
    const double T = a.tile_size;
    const double gx = (px + a.grid_offset_x) / T - 0.5, gy = (py + a.grid_offset_y) / T - 0.5;
    const int bx = (int)std::floor(gx), by = (int)std::floor(gy);
    const double tx = gx - bx, ty = gy - by;
    auto bs = [](double t, double w[4]) {
        w[0] = (1 - t) * (1 - t) * (1 - t) / 6;
        w[1] = (4 - 6 * t * t + 3 * t * t * t) / 6;
        w[2] = (1 + 3 * t + 3 * t * t - 3 * t * t * t) / 6;
        w[3] = t * t * t / 6;
    };
    double wx[4], wy[4];
    bs(tx, wx);
    bs(ty, wy);
    double sx = 0, sy = 0;
    for (int j = 0; j < 4; ++j) {
        const int iy = std::min(f.tiles_y - 1, std::max(0, by - 1 + j));
        for (int i = 0; i < 4; ++i) {
            const int ix = std::min(f.tiles_x - 1, std::max(0, bx - 1 + i));
            const float* v = &f.flow[((size_t)iy * f.tiles_x + ix) * 2];
            sx += wx[i] * wy[j] * v[0];
            sy += wx[i] * wy[j] * v[1];
        }
    }
    dx = (float)sx;
    dy = (float)sy;
}

Image run_mfsr_fuze_merge(const RawBurst& b, const Config& work, const std::string& dng_path,
                          const ProgressFn& report, int maxPreviewDim, std::string& err) {
    rawlens::mfsr::BurstMeta meta;
    meta.width = b.w;
    meta.height = b.h;
    for (int s = 0; s < 4; ++s) {
        meta.cfa[s] = b.cfa[s];
        meta.black[s] = 0.f;
    }
    meta.white = 65535.f;
    for (int c = 0; c < 3; ++c) meta.as_shot_neutral[c] = 1.0 / b.wb[c];
    meta.has_as_shot_neutral = true;
    const std::string dir = work.rawlens_spv_dir;
    auto spirv = [&](const std::string& name) {
        std::vector<uint32_t> words;
        std::ifstream f(dir + "/" + name + ".spv", std::ios::binary | std::ios::ate);
        if (!f) return words;
        const std::streamsize n = f.tellg();
        if (n <= 0 || n % 4) return words;
        words.resize((size_t)n / 4);
        f.seekg(0);
        f.read(reinterpret_cast<char*>(words.data()), n);
        if (!f) words.clear();
        return words;
    };
    auto frames = [&](int index, std::vector<uint16_t>& raw) {
        if (index < 0 || index >= (int)b.frames.size()) return false;
        raw = b.frames[(size_t)index];
        return true;
    };
    rawlens::mfsr::Params p;
    p.scale = work.scale;
    p.lut_threads = 12;
    p.tile_size = work.rawlens_mfsr_tile_size;
#ifdef _WIN32
    if (!std::getenv("SRP_POOL_CAP_MB")) _putenv("SRP_POOL_CAP_MB=64");
#else
    setenv("SRP_POOL_CAP_MB", "64", 0);
#endif
    rawlens::mfsr::Analysis a;
    auto prog = [&](const std::string& s, float f) { report("MFSR: " + s, 0.12f + 0.6f * f); };
    if (!rawlens::mfsr::Analyze((int)b.frames.size(), meta, frames, spirv, p, &a, &err, prog)) return Image();
    if (a.width != b.w || a.height != b.h || a.r_width != b.w / 2 || a.r_height != b.h / 2 ||
        a.frames.size() + 1 != b.frames.size()) {
        err = "MFSR analysis geometry mismatch";
        return Image();
    }

    // Frames back to the loader's float form (16-bit round trip: < 1.6e-5 of full scale).
    auto to_float = [&](const std::vector<uint16_t>& raw) {
        Image im(b.h, b.w, 1);
        for (int y = 0; y < b.h; ++y)
            for (int x = 0; x < b.w; ++x)
                im.at(y, x) = raw[(size_t)y * b.w + x] * (1.f / 65535.f) * b.site_gain[(y & 1) * 2 + (x & 1)];
        return im;
    };
    const int gw = b.w / 2, gh = b.h / 2;
    std::vector<ExternalMergeFrame> comps(a.frames.size());
    Image mask_sum;
    if (work.robustness_save_mask) mask_sum = Image(gh, gw, 1);
    for (size_t k = 0; k < a.frames.size(); ++k) {
        const rawlens::mfsr::FrameAnalysis& fa = a.frames[k];
        ExternalMergeFrame& e = comps[k];
        e.raw = to_float(b.frames[k + 1]);
        e.flow.dense_w = gw;
        e.flow.dense_h = gh;
        e.flow.dense_sx = e.flow.dense_sy = 2.f;
        e.flow.dense.resize((size_t)gw * gh * 2);
        for (int gy = 0; gy < gh; ++gy)
            for (int gx = 0; gx < gw; ++gx) {
                float dx, dy;
                rawlens_flow_at(a, fa, 2.0 * gx + 1.0, 2.0 * gy + 1.0, dx, dy);
                float* d = &e.flow.dense[((size_t)gy * gw + gx) * 2];
                d[0] = 0.5f * dx;   // grey px
                d[1] = 0.5f * dy;
            }
        e.rob = Image(gh, gw, 1);
        std::copy(fa.weight.begin(), fa.weight.end(), e.rob.data.begin());
        if (mask_sum.h > 0)
            for (size_t i = 0; i < mask_sum.data.size(); ++i) mask_sum.data[i] += fa.weight[i];
    }
    Image ref = to_float(b.frames[0]);
    std::string why;
    report("MFSR: FuzeFrame Wronski merge", 0.78f);
    Image preview = merge_external_to_dng(ref, comps, work, dng_path, report, maxPreviewDim, &why);
    if (preview.h <= 0) {
        err = why;
        return Image();
    }
    if (mask_sum.h > 0) {
        for (float& v : mask_sum.data) v /= (float)a.frames.size();
        if (write_robustness_mask_pgm(mask_sum, 1, dng_path, "", b.h, b.w)) report("Wrote robustness mask", 0.99f);
    }
    return preview;
}
#endif

}  // namespace

Image process_burst_rawlens_to_dng(RawLensEngine engine, int frame_count, const RawFrameLoaderFn& loader,
                                   const Config& cfg, const std::string& dng_path, const ProgressFn& progress,
                                   int maxPreviewDim, std::string* why) {
    auto report = [&](const std::string& s, float f) { if (progress) progress(s, f); };
    auto fail = [&](const std::string& m) -> Image {
        if (why) *why = m;
        return Image();
    };
    if (frame_count < 2 || !loader) return fail("needs at least 2 frames");
    const double t0 = now_ms();
    Config work = cfg;
    work.burst_frame_count = frame_count;
    report("RawLens: loading frames", 0.01f);
    RawBurst b;
    std::string err;
    if (!load_burst(frame_count, loader, work, b, report, err)) return fail(err);
    const double t_load = now_ms() - t0;

#ifdef HHSR_HAVE_RAWLENS_MFSR
    if (engine == RawLensEngine::MFSR && work.rawlens_mfsr_fuze_merge) {
        Image p = run_mfsr_fuze_merge(b, work, dng_path, report, maxPreviewDim, err);
        if (p.h <= 0) return fail(err);
        char line[200];
        std::snprintf(line, sizeof line, "MFSR (RawLens alignment + robustness, FuzeFrame Wronski merge) | load %.1f s, total %.1f s",
                      t_load / 1000.0, (now_ms() - t0) / 1000.0);
        std::printf("%s\n", line);
        report(line, 0.995f);
        report("Done", 1.f);
        return p;
    }
#endif
    std::vector<float> rgb;
    int W = 0, H = 0;
    std::string log;
    std::vector<std::vector<float>> masks;
    int mw = 0, mh = 0;
    const bool ok = engine == RawLensEngine::LKR
                        ? run_lkr(b, work, report, rgb, W, H, log, err)
                        : run_mfsr(b, work, report, rgb, W, H, work.robustness_save_mask ? &masks : nullptr, &mw,
                                   &mh, log, err);
    if (!ok) return fail(err);
    if (W <= 0 || H <= 0 || rgb.size() != (size_t)W * H * 3) return fail("engine returned no image");
    b.frames.clear();
    b.frames.shrink_to_fit();
    const double t_merge = now_ms() - t0 - t_load;

    report("RawLens: writing DNG", 0.9f);
    Image preview;
    if (!write_output(rgb, W, H, b, work, dng_path, maxPreviewDim, preview, err)) return fail(err);
    // Save Robustness Mask: mean keep over the comparison frames (white = merged), at raw resolution.
    if (!masks.empty() && mw > 0 && mh > 0) {
        Image m(mh, mw, 1);
        for (const auto& f : masks)
            if (f.size() == m.data.size())
                for (size_t i = 0; i < f.size(); ++i) m.data[i] += f[i];
        for (float& v : m.data) v /= (float)masks.size();
        if (write_robustness_mask_pgm(m, 1, dng_path, "", b.h, b.w)) report("Wrote robustness mask", 0.99f);
    }
    char line[320];
    std::snprintf(line, sizeof line, "%s | load %.1f s, merge %.1f s, total %.1f s", log.c_str(), t_load / 1000.0,
                  t_merge / 1000.0, (now_ms() - t0) / 1000.0);
    std::printf("%s\n", line);
    report(line, 0.995f);
    report("Done", 1.f);
    return preview;
}

}  // namespace hhsr
