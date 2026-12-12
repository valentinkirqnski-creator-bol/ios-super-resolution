// ns71_chain.cpp - see ns71_chain.h.  Our own code: it only sequences the verified stage modules in RCam 7.1.015's
// shot order and passes data between them the way RCam's Shot does.
#include "ns71_chain.h"

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>

#include "../finish/ae71_ae.h"
#include "../mfm/mfm71_device.h"
#include "../finish/f71_lib.h"

namespace ns71chain {

namespace {

double now_ms() {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

int stride_of(const Frame& f) { return f.stride ? f.stride : f.width; }

// AWB scale of RCam's helper: the raw at 10 bits (white 1023), as the finishing harness and night71.py build it
bool awb_shift(int white, int& sh) {
    if (white == 4095) sh = 2;
    else if (white == 1023) sh = 0;
    else if (white == 16383) sh = 4;
    else return false;
    return true;
}

bool awb_of(const f71::Lib& lib, const Frame& f, float analog_gain, f71::AwbResult& r, std::string& err) {
    int sh;
    if (!awb_shift(f.white, sh)) { err = "white level must be 1023, 4095 or 16383"; return false; }
    std::vector<uint16_t> raw10((size_t)f.width * f.height);
    const int st = stride_of(f);
    for (int y = 0; y < f.height; ++y)
        for (int x = 0; x < f.width; ++x) raw10[(size_t)y * f.width + x] = (uint16_t)(f.raw[(size_t)y * st + x] >> sh);
    f71::AwbInput ai;
    ai.raw = raw10.data();
    ai.width = f.width;
    ai.height = f.height;
    ai.stride = f.width;
    ai.white_level = f.white >> sh;
    ai.bayer = f.bayer;
    ai.sensor_id = 0;
    ai.exposure_ms = (float)(f.exposure_s * 1000.0);
    ai.analog_gain = analog_gain;
    ai.digital_gain = 1.0f;
    for (int i = 0; i < 4; ++i) ai.black[i] = (float)((double)f.black[i] / (double)(1 << sh));
    if (!f71::run_awb(lib, ai, &r, &err)) { err = "AWB: " + err; return false; }
    return true;
}

std::string resolve_lib(const std::string& p) { return p.empty() ? mfm71::find_library() : p; }

}  // namespace

std::string md5_hex(const void* data, size_t n) { return f71::md5_hex((const uint8_t*)data, n); }

std::string hex_f32(float x) {
    uint32_t u;
    std::memcpy(&u, &x, 4);
    char s[16];
    std::snprintf(s, sizeof s, "%08x", u);
    return s;
}

bool base_frame_awb(const std::string& lib_path, const Frame& f, f71::AwbResult& r, std::string& err) {
    const f71::Lib* L = f71::lib_get(resolve_lib(lib_path), err);
    if (!L) return false;
    return awb_of(*L, f, 1.0f, r, err);
}

bool metering_ae(const std::string& lib_path, const Frame& f, float analog_gain, f71::AeResults& ae, f71::AwbResult* awb_out,
                 std::string& err) {
    const f71::Lib* L = f71::lib_get(resolve_lib(lib_path), err);
    if (!L) return false;
    f71::AwbResult awb;
    if (!awb_of(*L, f, analog_gain, awb, err)) return false;
    if (awb_out) *awb_out = awb;
    std::vector<float> gm4((size_t)17 * 13 * 4, 1.0f);    // unity SpatialGainMap 17 x 13 (the app's Java)
    const float exp_ms = (float)(f.exposure_s * 1000.0);
    f71::AeInput in;
    in.raw = f.raw;
    in.raw_w = f.width;
    in.raw_h = f.height;
    in.raw_row_stride = stride_of(f);
    in.white_level = f.white;
    in.bayer_pattern = f.bayer;
    in.exposure_time_ms = exp_ms;
    in.analog_gain = analog_gain;
    in.digital_gain = 1.0f;
    in.post_raw_digital_gain = 1.0f;
    in.tb_factor = 1;
    in.tb_exposure_time_ms = exp_ms;
    std::memcpy(in.awb, awb.awb_info, 0x3c);
    in.timestamp_ns = 1000000000;
    in.has_faces = false;
    in.sensor_id = 0;
    for (int i = 0; i < 4; ++i) in.black_levels[i] = f.black[i];
    in.gain_map = gm4.data();
    in.gm_w = 17;
    in.gm_h = 13;
    in.gm_vignette_applied = false;
    in.ux_mode = 4;
    if (!f71::compute_ae(*L, in, &ae, &err)) { err = "AE: " + err; return false; }
    return true;
}

bool plan(const std::string& lib_path, const Frame* metering, const Options& opt, PlanStage& out, std::string& err) {
    out = PlanStage();
    out.ran = true;
    const std::string lib = resolve_lib(lib_path);
    out.device = !opt.plan_device.empty() ? opt.plan_device : (opt.astro ? "flame" : "blueline");
    ns71plan::PlanInput in = opt.plan.input;
    if (opt.astro) {                       // the app: device_is_on_tripod = 1, tripod_max_total_capture_time = +inf
        in.tripod = true;
        in.tripod_max_total_ms = std::numeric_limits<float>::infinity();
    }
    if (opt.plan.sim_short_tet > 0 && opt.plan.sim_long_tet > 0) {
        in.short_tet = opt.plan.sim_short_tet;
        in.long_tet = opt.plan.sim_long_tet;
        out.note = "simulated metering TETs";
    } else {
        if (!metering || !metering->raw) { err = "plan: no metering frame"; return false; }
        if (!metering_ae(lib, *metering, opt.plan.metering_gain, out.ae, nullptr, err)) { err = "plan: " + err; return false; }
        in.short_tet = out.ae.short_tet;                  // AeResults+0x08 final_tet[0]
        in.long_tet = out.ae.long_tet;                    // AeResults+0x0c final_tet[1]
        if (in.num_faces == 0) in.num_faces = out.ae.num_faces;   // AeResults+0x60 (-1: no face detection)
        for (int k = 0; k < 4; ++k) {                     // metering FrameMetadata dng_noise_model_bayer (+0xa0)
            in.dng_noise[2 * k] = metering->nz4 ? metering->nz_s[k] : (float)metering->noise_s;
            in.dng_noise[2 * k + 1] = metering->nz4 ? metering->nz_o[k] : (float)metering->noise_o;
        }
    }
    ns71plan::PlanTuning t;
    if (!ns71plan::load_plan_tuning(lib, t, err, out.device)) { err = "plan tuning: " + err; return false; }
    out.input = in;
    out.result = ns71plan::plan(t, in);
    out.ok = out.result.ok;
    if (!out.ok && out.note.empty()) out.note = out.result.note;
    return true;
}

bool run(const std::vector<Frame>& frames_in, const Options& opt, Result& res, std::string& err) {
    res = Result();
    auto log = [&](const std::string& s) { if (opt.log) opt.log(s); };
    char b[512];
    const std::string lib = resolve_lib(opt.lib_path);
    const int n = (int)frames_in.size();
    if (n == 0) { err = "no frames"; return false; }
    for (int i = 0; i < n; ++i) res.capture_index.push_back(i);
    const f71::Lib* L = f71::lib_get(lib, err);
    if (!L) return false;

    // ---------------------------------------------------------------- capture plan (metering frame)
    double t = now_ms();
    if (opt.plan.enabled) {
        const int m = opt.plan.metering_frame;
        const Frame* mf = (m >= 0 && m < n && frames_in[(size_t)m].raw) ? &frames_in[(size_t)m] : nullptr;
        if (!plan(lib, mf, opt, res.plan, err)) return false;
        const auto& pr = res.plan.result;
        if (pr.ok && !pr.frames.empty()) {
            const auto& f0 = pr.frames[0];
            std::snprintf(b, sizeof b, "[plan] %s, metering TET short %.4f long %.4f ms -> %zu frames x %.4f ms, analog %.4f, "
                          "digital %.4f (max exposure %.3f ms%s)", res.plan.device.c_str(), res.plan.input.short_tet,
                          res.plan.input.long_tet, pr.frames.size(), f0.exposure_ms, f0.analog_gain, f0.digital_gain,
                          pr.max_exp_ms, pr.refit ? ", capture-time refit" : "");
        } else {
            std::snprintf(b, sizeof b, "[plan] %s: no burst (%s)", res.plan.device.c_str(), res.plan.note.c_str());
        }
        log(b);
    }
    res.ms_plan = now_ms() - t;

    // requested BurstSpec (TET-mismatch invalidation, long-exposure hot-pixel mode)
    std::vector<float> req_exp = opt.requested_exposure_ms, req_gain = opt.requested_gain;
    if (req_exp.empty() && opt.plan.enabled && opt.plan.use_plan_exposure && res.plan.ok && !res.plan.result.frames.empty()) {
        for (int i = 0; i < n; ++i) {
            const auto& pf = res.plan.result.frames[std::min((size_t)i, res.plan.result.frames.size() - 1)];
            req_exp.push_back(pf.exposure_ms);
            req_gain.push_back(pf.analog_gain * pf.digital_gain);
        }
    }
    if (!req_exp.empty() && req_exp.size() < (size_t)n) req_exp.resize((size_t)n, req_exp.back());
    res.requested_exposure_ms = req_exp;

    // ---------------------------------------------------------------- selection up to the base frame
    t = now_ms();
    sr71::Options so = opt.select;
    so.lib_path = lib;
    so.requested_exposure_ms = req_exp;
    so.requested_gain = req_gain;
    if (opt.hot_pixels == 1) so.suppress_hot_pixels = false;        // app: Hot Pixels off (NOT RCam)
    else if (opt.hot_pixels == 2) so.gentle_hot_pixels = true;      // app: Hot Pixels gentle (NOT RCam)
    int base = -1;
    std::vector<sel71::Sharpness> sharp0;      // app speed: the second pass reuses the first pass's sharpness
    float sharp0_tet = 0;
    {
        sr71::Options s0 = so;                 // base choice does not depend on the AWB: a light first pass
        s0.suppress_hot_pixels = false;
        s0.keep_suppressed_copies = false;
        sr71::Result r0;
        bool ok = sr71::run(frames_in, s0, r0, err);
        if (!ok && opt.requested_fallback && !req_exp.empty()) {
            int nv = 0;
            for (bool v : r0.valid_in) nv += v ? 1 : 0;
            if (nv == 0) {   // app: every frame failed the TET check against the requested values
                res.note = "every frame failed GCam's TET-mismatch check against the requested exposure x gain; "
                           "checked against the frames' own values instead";
                log("[select] WARNING " + res.note);
                req_exp.clear();
                req_gain.clear();
                res.requested_exposure_ms.clear();
                so.requested_exposure_ms.clear();
                so.requested_gain.clear();
                s0.requested_exposure_ms.clear();
                s0.requested_gain.clear();
                r0 = sr71::Result();
                ok = sr71::run(frames_in, s0, r0, err);
            }
        }
        if (!ok) { err = "selection: " + err; return false; }
        base = r0.base;
        sharp0.swap(r0.sharpness);
        sharp0_tet = r0.max_tet;
    }
    res.ms_select = now_ms() - t;

    // ---------------------------------------------------------------- RunAwbOnBaseFrame: RCam AWB of the base frame
    t = now_ms();
    if (!awb_of(*L, frames_in[(size_t)base], 1.0f, res.awb.r, err)) return false;
    res.awb.ok = true;
    std::vector<Frame> frames(frames_in);
    for (auto& f : frames) {                   // AwbInfo into every frame's FrameMetadata
        f.has_awb = true;
        std::memcpy(f.awb_gains, res.awb.r.gains, sizeof f.awb_gains);
        std::memcpy(f.awb_rgb2rgb, res.awb.r.rgb2rgb, sizeof f.awb_rgb2rgb);
    }
    res.ms_awb = now_ms() - t;
    std::snprintf(b, sizeof b, "[awb] base frame %d: AwbInfo gains R %.6g Gr %.6g Gb %.6g B %.6g, method %d, log scene "
                  "brightness %.6g", base, res.awb.r.gains[0], res.awb.r.gains[1], res.awb.r.gains[2], res.awb.r.gains[3],
                  res.awb.r.method, res.awb.r.log_scene_brightness);
    log(b);

    // ---------------------------------------------------------------- hot pixels + EndPayloadFrames (full selection)
    t = now_ms();
    so.keep_suppressed_copies = true;
    so.sharpness_in = &sharp0;
    so.sharpness_in_max_tet = sharp0_tet;
    if (!sr71::run(frames, so, res.select, err)) { err = "selection: " + err; return false; }
    if (res.select.base != base) { err = "internal: base frame differs between the selection passes"; return false; }
    res.ms_select += now_ms() - t;
    if (opt.release_original)                  // app: only the base frame's own raw is read from here on
        for (int i = 0; i < n; ++i)
            if (i != base) opt.release_original(i);
    const auto& S = res.select;
    res.rcam_merge_method = S.merge_method;
    res.suppressed_md5.assign((size_t)n, "");
    for (int i = 0; i < n; ++i)
        if (!S.suppressed[(size_t)i].empty())
            res.suppressed_md5[(size_t)i] = md5_hex(S.suppressed[(size_t)i].data(), S.suppressed[(size_t)i].size() * 2);
    {
        const Frame& B = frames[(size_t)base];
        const auto& sb = S.suppressed[(size_t)base];
        if (!sb.empty())
            for (int y = 0; y < B.height; ++y)
                for (int x = 0; x < B.width; ++x)
                    res.changed_base_px += sb[(size_t)y * B.width + x] != B.raw[(size_t)y * stride_of(B) + x];
    }
    {
        std::string ord;
        for (int i : S.merge_order) ord += " " + std::to_string(i);
        std::snprintf(b, sizeof b, "[select] base %d, %d valid at the gate -> GCam merge method %d; released blurry %zu; "
                      "merge order%s; hot pixels %zu (base %zu, burst %zu%s), %ld base pixels changed", base,
                      S.n_valid_at_gate, S.merge_method, S.released_blurry.size(), ord.c_str(), S.hot.size(),
                      S.hot_base.size(), S.hot_burst.size(), S.long_exposure ? ", long-exposure mode" : "",
                      res.changed_base_px);
        log(b);
    }
    const bool wiener = S.merge_method == 0 && !opt.force_mfm;
    if (S.merge_method != 2 && !wiener) {
        std::snprintf(b, sizeof b, "GCam 7.1 would merge with method %d (%s; %d valid frames < 6 for SABRE in Night Sight)",
                      S.merge_method, S.merge_method == 0 ? "Wiener tile merge, raw_merge.cc" : "average, not reproduced",
                      S.n_valid_at_gate);
        res.note = b;
        if (!opt.force_mfm) { log("[merge] " + res.note + "; stopping (force_sabre off)"); return true; }
        res.note += "; merged with SABRE instead (force_sabre)";
        res.merged_with_mfm_forced = true;
        log("[merge] WARNING " + res.note);
    }
    if (!opt.merge) return true;

    if (wiener) {
        // ------------------------------------------------------------ MergeRaw method 0 -> 4-channel MergeResult
        t = now_ms();
        {
            const std::vector<Frame> mf = sr71::merge_frames(frames, res.select);
            std::vector<wiener71::Frame> wf;
            for (const Frame& f : mf) {
                wiener71::Frame w;
                w.raw = f.raw;
                w.width = f.width;
                w.height = f.height;
                w.stride = f.stride;
                for (int c = 0; c < 4; ++c) w.black[c] = f.black[c];
                w.white = f.white;
                w.bayer = f.bayer;
                w.exposure_s = f.exposure_s;
                w.iso = f.iso;
                for (int c = 0; c < 3; ++c) w.as_shot_neutral[c] = f.as_shot_neutral[c];
                w.noise_s = f.noise_s;
                w.noise_o = f.noise_o;
                w.nz4 = f.nz4;
                for (int c = 0; c < 4; ++c) { w.nz_s[c] = f.nz_s[c]; w.nz_o[c] = f.nz_o[c]; }
                wf.push_back(w);
            }
            wiener71::Options wo;
            wo.lib_path = lib;
            wo.threads = opt.threads;
            if (!wiener71::merge(wf, wo, res.wiener, err)) { err = "merge (Wiener): " + err; return false; }
        }
        res.merged = true;
        res.merge_method = 0;
        res.merge_md5 = md5_hex(res.wiener.planes.data(), res.wiener.planes.size() * 2);
        if (!opt.keep_suppressed) { res.select.suppressed.clear(); res.select.suppressed.shrink_to_fit(); }
        res.ms_merge = now_ms() - t;
        std::snprintf(b, sizeof b, "[merge] Wiener (method 0): %d frames, 4 x %dx%d half-res Bayer, layout offset %d,%d, "
                      "SNR %.4f, msl %.6g (%.0f ms)", res.wiener.frames, res.wiener.LW, res.wiener.LH, res.wiener.ox,
                      res.wiener.oy, res.wiener.snr, res.wiener.msl, res.ms_merge);
        log(b);
        if (opt.merge_grid_scale > 1) log("[merge] 2x grid: not available with the Wiener merge (< 6 frames): 1x");
        if (!opt.finish) return true;
    } else {
        // ------------------------------------------------------------ MergeRaw -> MfmProcessor::Run
        t = now_ms();
        {
            std::vector<Frame> mf = sr71::merge_frames(frames, res.select);
            mfm71::Options mo;
            mo.lib_path = lib;
            mo.gpu_tables = opt.alu_path;
            mo.threads = opt.threads;
            mo.dump_dir = opt.mfm_dump_dir;
            mo.dump_lite = !opt.mfm_dump_dir.empty();
            mo.align_tile = opt.align_tile;          // app options (0 / 1 = RCam's)
            mo.snr_scale = opt.merge_snr_scale;
            mo.grid_scale = opt.merge_grid_scale;   // app (1 = RCam's)
            if (opt.merge_grid_scale > 1) {
                mo.grid_kernel_width_g = opt.merge_grid_kw_g;
                mo.grid_kernel_width_rb = opt.merge_grid_kw_rb;
            }
            mo.keep_masks = opt.keep_suppressed;     // tests keep everything; the app needs no per-frame masks
            mo.on_unresolved = opt.merge_on_unresolved;   // app (Save Raw Before Resolve); empty = none
            std::unique_ptr<mfm71::MfmDevice71> dev;
            if (opt.make_device) {
                std::string why;
                dev = opt.make_device(&why);
                if (!dev) log("[merge] GPU unavailable, CPU emulation: " + why);
            }
            mo.device = dev.get();
            if (!opt.keep_suppressed)                // app: a suppressed copy is not read after its view is made
                mo.release_input = [&](int k) {
                    auto& v = res.select.suppressed[(size_t)res.select.merge_order[(size_t)k]];
                    std::vector<uint16_t>().swap(v);
                };
            if (!mfm71::merge(mf, mo, res.merge, err)) { err = "merge: " + err; return false; }
            for (int c = 0; c < 4; ++c)
                if (res.merge.wb[c] != res.awb.r.gains[c]) { err = "internal: merge white balance != AwbInfo"; return false; }
        }
        res.merged = true;
        res.merge_method = 2;
        res.merge_md5 = md5_hex(res.merge.rgb.data(), res.merge.rgb.size() * 2);
        if (!opt.keep_suppressed) { res.select.suppressed.clear(); res.select.suppressed.shrink_to_fit(); }
        res.ms_merge = now_ms() - t;
        std::snprintf(b, sizeof b, "[merge] SABRE: %d frames, %dx%d%s, SNR %.4f%s, mean frames merged %.3f (%.0f ms)",
                      res.merge.frames, res.merge.W, res.merge.H, opt.merge_grid_scale > 1 ? " (2x grid)" : "",
                      res.merge.snr, res.merge.force_rgb ? " (force RGB)" : "", res.merge.mean_frames_merged, res.ms_merge);
        log(b);
        if (!res.merge.gpu_info.empty()) log("[merge] " + std::string(res.merge.gpu ? "GPU: " : "") + res.merge.gpu_info);
        if (!opt.finish) return true;
    }

    // ---------------------------------------------------------------- FinishShot / FinishImage (7.1 finishing)
    return finish_stage(*L, frames_in[(size_t)base], opt, res, err);
}

bool finish_stage(const f71::Lib& lib, const Frame& base_frame, const Options& opt, Result& res, std::string& err) {
    auto log = [&](const std::string& s) { if (opt.log) opt.log(s); };
    char b[512];
    const f71::Lib* L = &lib;
    const bool wiener = res.merge_method == 0;
    double t = now_ms();
    {
        const Frame& B = base_frame;   // the base frame's DNG raw (unsuppressed), as f71_cli / night71.py
        f71::NightShot71 s;
        s.base_raw = B.raw;
        s.raw_w = B.width;
        s.raw_h = B.height;
        s.raw_stride = stride_of(B);
        s.bayer = B.bayer;
        for (int i = 0; i < 4; ++i) s.black[i] = B.black[i];
        s.white = B.white;
        s.exposure_s = B.exposure_s;
        for (int i = 0; i < 3; ++i) s.as_shot_neutral[i] = B.as_shot_neutral[i];
        s.noise_S = B.noise_s;
        s.noise_O = B.noise_o;
        s.nz4 = B.nz4;
        for (int i = 0; i < 4; ++i) { s.nz_s[i] = B.nz_s[i]; s.nz_o[i] = B.nz_o[i]; }
        if (wiener) {
            // FinishShot, 4-channel MergeResult: no 3-channel switch; merged levels / noise model / msl; FinishRaw
            // crop = the view inside the merged image in full-resolution pixels; output = the frame size
            const auto& W = res.wiener;
            s.bayer4 = true;
            s.merge = W.planes.data();
            s.merge_w = W.LW;
            s.merge_h = W.LH;
            s.merge_white = W.white;
            for (int c = 0; c < 4; ++c) {
                s.bayer_black[c] = W.black[c];
                s.bayer_noise[2 * c] = W.noise_s[c];
                s.bayer_noise[2 * c + 1] = W.noise_o[c];
            }
            s.bayer_msl = W.msl;
            s.crop_x0 = -2 * W.ox;
            s.crop_x1 = -2 * W.ox + B.width;
            s.crop_y0 = -2 * W.oy;
            s.crop_y1 = -2 * W.oy + B.height;
            s.out_w = B.width;
            s.out_h = B.height;
        } else {
            s.merge = res.merge.rgb.data();
            s.merge_w = res.merge.W;
            s.merge_h = res.merge.H;
            s.merge_planar = false;
            s.merge_black = (float)res.merge.black;
            s.merge_white = res.merge.white;
        }
        s.sky = opt.sky;
        s.jpeg_quality = opt.jpeg_quality;
        s.device = opt.finish_device;
        s.nr_luma = opt.nr_luma;                 // app (1 = RCam's)
        s.nr_chroma = opt.nr_chroma;
        if (!f71::night71_to_jpeg(*L, s, &res.jpeg, &err, &res.finish, opt.keep_rgb8 ? &res.rgb8 : nullptr)) {
            err = "finishing: " + err;
            return false;
        }
        if (opt.keep_rgb8) {
            res.rgb8_w = wiener ? s.out_w : s.merge_w;
            res.rgb8_h = wiener ? s.out_h : s.merge_h;
        }
        if (std::memcmp(res.finish.awb_gains, res.awb.r.gains, sizeof res.awb.r.gains) != 0) {
            err = "internal: the finishing's AWB differs from the shot's AwbInfo"; return false;
        }
    }
    res.finished = true;
    res.jpeg_md5 = md5_hex(res.jpeg.data(), res.jpeg.size());
    res.ms_finish = now_ms() - t;
    std::snprintf(b, sizeof b, "[finish] 7.1 finishing (%s%s, sky %s%s): AE short %.4f long %.4f ms, HDR %.3f; JPEG %zu bytes "
                  "md5 %s (%.0f ms)", opt.finish_device.c_str(), wiener ? ", 4-channel Bayer" : "", opt.sky ? "on" : "off",
                  opt.sky ? (res.finish.sky_ok ? ", segmented" : ", segmentation failed") : "", res.finish.short_tet,
                  res.finish.long_tet, res.finish.hdr_ratio, res.jpeg.size(), res.jpeg_md5.c_str(), res.ms_finish);
    log(b);
    return true;
}

}  // namespace ns71chain
