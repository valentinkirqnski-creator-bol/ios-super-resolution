// Wronski et al. + Unblocker engine: the app side (frames in, DNG out). See wronski_engine.h.
#include "wronski_engine.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <memory>
#include <vector>

#include "dng_writer.h"
#include "wronski/wr_pipeline.h"
#if defined(__APPLE__)
#include "wronski/wr_metal.h"
#endif

namespace hhsr {

// pipeline_paths.cpp: the app's preview sampler (linear, pre-whitened sample -> preview pixel).
void srsr_preview_store_sample(Image& preview, int py, int px, f32 cn0, f32 cn1, f32 cn2,
                               const Config& work, int nch);

Image process_burst_wronskietal_to_dng(int frame_count, const RawFrameLoaderFn& loader, const Config& cfg,
                                       const std::string& dng_path, const ProgressFn& progress, int maxPreviewDim,
                                       std::string* why) {
    auto report = [&](const std::string& s, float f) { if (progress) progress(s, f); };
    auto fail = [&](const std::string& m) -> Image {
        if (why) *why = m;
        return Image();
    };
    if (frame_count < 2 || !loader) return fail("needs at least 2 frames");
    const auto t0 = std::chrono::steady_clock::now();
    Config work = cfg;
    work.burst_frame_count = frame_count;

    // Reference first: it fills the capture metadata (CFA, white balance, noise profile, colour matrices).
    report("Wronski: loading reference", 0.01f);
    Image ref = loader(0, work, true, 0, 0);
    if (ref.h <= 0 || ref.w <= 0 || ref.c != 1 || ref.data.size() != (size_t)ref.h * ref.w)
        return fail("reference frame could not be decoded");
    if ((ref.w & 1) || (ref.h & 1)) return fail("odd raw size");
    const int W = ref.w, H = ref.h;

    // The app's loaders deliver (raw - black) / (white - black) x wb[c] / wb[G] per site (raw_prewhitened);
    // the package reads (raw - black) / (white - black) with no white balance (utils_dng.get_raw_arrays).
    float wb[3] = {1.f, 1.f, 1.f};
    const bool wb_ok = std::isfinite(work.white_balance[1]) && work.white_balance[1] > 0.f;
    for (int c = 0; c < 3; ++c) {
        const float g = wb_ok ? work.white_balance[c] / work.white_balance[1] : 1.f;
        wb[c] = (std::isfinite(g) && g > 0.f) ? g : 1.f;
    }
    float site_gain[4];
    wr::BurstInput in;
    in.frame_count = frame_count;
    in.width = W;
    in.height = H;
    for (int s = 0; s < 4; ++s) {
        const int c = std::min(2, std::max(0, (int)work.cfa.p[s / 2][s % 2]));
        in.cfa[s / 2][s % 2] = c;
        site_gain[s] = work.raw_prewhitened ? wb[c] : 1.f;
    }
    // noise_profile.expand_noise_profile_to_rgbg: R, G1, B, G2 from the R, G, B profile
    const int m[4] = {0, 1, 2, 1};
    for (int c = 0; c < 4; ++c) {
        in.alpha[c] = (double)work.alpha_dng[m[c]];
        in.beta[c] = (double)work.beta_dng[m[c]];
    }
    in.noise_draws_path = work.wronskietal_noise_draws;
    // raw levels (DN) for the GCam 6.3 aligner: black per CFA site from the per-colour blacks, white
    if (work.has_black_levels && work.white_level > 0.f) {
        for (int s = 0; s < 4; ++s) in.black[s] = work.black_levels[in.cfa[s / 2][s % 2]];
        in.white = work.white_level;
    }
    // exposures (shutter x ISO) of the loaded frames, for the exposure match
    std::vector<double> exposures((size_t)frame_count, 0.0);
    exposures[0] = ref.exposure;
    in.exposure = [&exposures](int k) { return exposures[(size_t)k]; };
    // The loader's buffer is handed over as is (no copy); the port divides out the pre-whitening per CFA
    // site right after load (BurstInput::site_div: v * (1 / gain), on the GPU in the Metal path).
    for (int s = 0; s < 4; ++s) in.site_div[s] = site_gain[s];
    // SABRE 6.3 robustness works on white-balanced data: per-colour gains R, G1, B, G2 (G-normalised)
    in.wb[0] = wb[0];
    in.wb[1] = wb[1];
    in.wb[2] = wb[2];
    in.wb[3] = wb[1];
    auto take = [&](Image& im, wr::Plane& out) {
        if (im.h != H || im.w != W || im.c != 1 || im.data.size() != (size_t)H * W) return false;
        out.w = W;
        out.h = H;
        out.d = std::move(im.data);
        im = Image();
        return true;
    };
    // Called for k = 0 on this thread, then (Metal path) for k = 1 .. N-1 in order on one background
    // decode thread; never concurrently.
    in.load = [&](int k, wr::Plane& out) {
        if (k == 0 && ref.h > 0) return take(ref, out);   // the reference decoded above, handed over once
        Config c = work;
        Image im = loader(k, c, k == 0, H, W);
        exposures[(size_t)k] = im.exposure;
        return take(im, out);
    };

    wr::Config wc;
    wc.scale = work.scale > 0.f ? work.scale : 2.f;
    wc.unblocker_enabled = work.wronskietal_unblocker;
    wc.edge_shift_enabled = work.wronskietal_edge_shift;
    wc.gcam63_align_enabled = work.wronskietal_gcam63_align;
    wc.exposure_match = work.exposure_match_enabled;
    // SABRE 6.3 tuning (Settings; defaults = GCam 6.3.017)
    wc.sabre_mult_rgb = work.wronskietal_sabre_mult_rgb;
    wc.sabre_mult_green = work.wronskietal_sabre_mult_green;
    wc.sabre_green_only_ratio = work.wronskietal_sabre_green_only_ratio;
    wc.sabre_boost = work.wronskietal_sabre_boost;
    wc.sabre_boost_var_ratio = work.wronskietal_sabre_boost_var_ratio;
    wc.sabre_motion_factor = work.wronskietal_sabre_motion_factor;
    wc.sabre_unblocker_factor = work.wronskietal_sabre_unblocker_factor;
    wc.sabre_unblocker_scale = work.wronskietal_sabre_unblocker_scale;
    wc.sabre_unblocker_offset = work.wronskietal_sabre_unblocker_offset;
    wc.sabre_dilate_divisor = work.wronskietal_sabre_dilate_divisor;
    const int ow = wr::output_size(W, wc.scale), oh = wr::output_size(H, wc.scale);

    // Output: linear camera RGB (no white balance, 1 = clip) -> the app's DNG rows, exactly as the RawLens
    // engines write theirs: pre-whitened samples scaled by the writer's un-whiten gains.
    DngStreamWriter writer;
    const std::string& model = work.camera_model.empty() ? std::string("HandheldSR-x2") : work.camera_model;
    const std::string& make = work.camera_make.empty() ? std::string("HandheldSR") : work.camera_make;
    const CaptureExif exif = DngStreamWriter::exif_from_config(work);
    if (!writer.open(dng_path, ow, oh, model, work.orientation, work.has_color_matrix ? work.color_matrix : nullptr,
                     work.white_balance, work.bake_srgb, make, work.has_cam_to_srgb ? work.cam_to_srgb : nullptr,
                     work.raw_prewhitened && !dng_unwhiten_active(work, 3), work.dng_codec, &exif, work.num_threads))
        return fail("cannot open output DNG");
    float sg[3];
    dng_unwhiten_gains(work, 3, sg);
    float k[3];
    for (int c = 0; c < 3; ++c) k[c] = work.raw_prewhitened ? wb[c] : 1.f;
    const float pscale = std::min(1.f, (float)maxPreviewDim / (float)std::max(ow, oh));
    const int ph = std::max(1, (int)(oh * pscale)), pw = std::max(1, (int)(ow * pscale));
    Image preview(ph, pw, 3);
    std::vector<uint16_t> row16;
    // rows -> u16 and preview samples, rows split across threads (each thread writes only its own rows /
    // preview pixels)
    auto write_rows = [&](int y0, int h, const float* rgb) -> bool {
        row16.resize((size_t)h * ow * 3);
        wr::parallel_for(h, [&](int r) {
            for (int x = 0; x < ow; ++x)
                for (int c = 0; c < 3; ++c) {
                    float v = rgb[((size_t)r * ow + x) * 3 + c] * k[c] * sg[c];
                    v = std::isfinite(v) ? v : 0.f;
                    row16[((size_t)r * ow + x) * 3 + c] = (uint16_t)std::lround(std::min(1.f, std::max(0.f, v)) * 65535.f);
                }
        });
        const int py0 = std::max(0, (int)std::ceil(y0 * pscale - 0.5f));
        const int py1 = std::min(ph, (int)std::ceil((y0 + h) * pscale - 0.5f));
        if (py1 > py0)
            wr::parallel_for(py1 - py0, [&](int i) {
                const int py = py0 + i;
                const int y = std::min(oh - 1, (int)((py + 0.5f) / pscale));
                if (y < y0 || y >= y0 + h) return;
                for (int px = 0; px < pw; ++px) {
                    const int x = std::min(ow - 1, (int)((px + 0.5f) / pscale));
                    const float* p = rgb + ((size_t)(y - y0) * ow + x) * 3;
                    srsr_preview_store_sample(preview, py, px, std::max(0.f, p[0] * k[0]), std::max(0.f, p[1] * k[1]),
                                              std::max(0.f, p[2] * k[2]), work, 3);
                }
            });
        return writer.write_rows(row16.data(), h);
    };

    std::vector<float> accumulated;
    std::string err;
    wr::Progress pr{[&](const std::string& s, float f) { report("Wronski: " + s, 0.03f + 0.95f * f); }};
    std::vector<float>* mask_out = work.robustness_save_mask ? &accumulated : nullptr;
    bool ok = false, on_gpu = false;
#if defined(__APPLE__)
    // The whole burst on the GPU; if Metal cannot be set up (checked before any frame is loaded) the CPU
    // path below runs instead.
    bool setup_failed = false;
    ok = wr::process_burst_metal(in, wc, write_rows, ow, oh, err, &pr, mask_out, &setup_failed);
    on_gpu = !setup_failed;
    if (!ok && setup_failed) {
        report("Wronski: Metal unavailable (" + err + "), running on the CPU", 0.02f);
        err.clear();
    }
#endif
    if (!on_gpu) {
        wr::CpuBackend cpu;
        ok = wr::process_burst(in, wc, cpu, write_rows, ow, oh, err, &pr, mask_out);
    }
    if (!writer.close() || !ok) return fail(err.empty() ? std::string("Wronski pipeline failed") : err);

    // Save Robustness Mask: the accumulated rejection / number of comparison frames (white = merged), guide
    // grid nearest-upsampled to raw resolution, as the package's run.py saves it.
    if (work.robustness_save_mask && accumulated.size() == (size_t)(W / 2) * (H / 2)) {
        Image mk(H / 2, W / 2, 1);
        const float inv = 1.f / (float)std::max(1, frame_count - 1);
        for (size_t i = 0; i < accumulated.size(); ++i) mk.data[i] = std::min(1.f, std::max(0.f, accumulated[i] * inv));
        if (write_robustness_mask_pgm(mk, 1, dng_path, "", H, W)) report("Wrote robustness mask", 0.99f);
    }
    char line[200];
    std::snprintf(line, sizeof line, "Wronski et al.%s: %d frames %dx%d -> %dx%d on the %s, %.1f s",
                  wc.unblocker_enabled ? " + unblocker" : "", frame_count, W, H, ow, oh, on_gpu ? "GPU" : "CPU",
                  std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
    std::printf("%s\n", line);
    report(line, 0.995f);
    report("Done", 1.f);
    return preview;
}

}  // namespace hhsr
