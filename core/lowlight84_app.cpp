// See lowlight84_app.h. The stage code follows C:/Users/valen/rcam84_repro/night/ns/src/ns84.cpp (lowlight84.exe)
// line by line; the differences are only where the frames come from (DNG files or captured buffers) and the merge
// engine (the app's RCam 8.4 MFM engine, bit-identical to the reference mfm84 on the PC mirror).
#include "lowlight84_app.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdarg>
#include <cstdio>
#include <cstring>

#include "rcam71_jpeg.h"
#include "rcam84/finish/f84_ae.h"
#include "rcam84/finish/f84_lib.h"
#include "rcam84/finish/n84_finish.h"
#include "rcam84/finish/n84_opts.h"
#include "rcam84/night/n84_hotpix.h"
#include "rcam84/night/astro84_java.h"
#include "rcam84/night/n84_hotpix_lib.h"
#include "rcam84/night/ns84_lib.h"
#include "rcam84/mfm/cpu/rawio.h"
#include "rcam84/mfm/cpu/select84.h"
#include "rcam84/mfm/mfm84_engine.h"
#include "rcam84/mfm/mfm84_stream.h"

namespace hhsr {

namespace {

double now_ms() {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

bool fail(LowLightResult& res, const std::string& why) {
    res.ok = false;
    res.why = why;
    ns84lib::release_all();
    return false;
}

void logf(LowLightResult& res, const char* fmt, ...) __attribute__((format(printf, 2, 3)));
void logf(LowLightResult& res, const char* fmt, ...) {
    char b[1024];
    va_list ap;
    va_start(ap, fmt);
    std::vsnprintf(b, sizeof b, fmt, ap);
    va_end(ap);
    res.log += b;
    res.log += '\n';
}

// ns84.cpp bayer_enum: RawFrame.cfa (0 R, 1 G, 2 B) -> 1 RGGB, 2 BGGR, 3 GRBG, 4 GBRG
int bayer_of(const mfm84::RawFrame& f) {
    const int a = f.cfa[0][0], b = f.cfa[0][1];
    if (a == 0) return 1;
    if (a == 2) return 2;
    if (b == 0) return 3;
    return 4;
}

// ns84.cpp raster_gains: AwbInfo gains (R, Gr, Gb, B) in raster CFA order
void raster_gains(const float g[4], int bayer, float out[4]) {
    const float R = g[0], Gr = g[1], Gb = g[2], B = g[3];
    switch (bayer) {
        case 2: out[0] = B; out[1] = Gb; out[2] = Gr; out[3] = R; break;
        case 3: out[0] = Gr; out[1] = R; out[2] = B; out[3] = Gb; break;
        case 4: out[0] = Gb; out[1] = B; out[2] = R; out[3] = Gr; break;
        default: out[0] = R; out[1] = Gr; out[2] = Gb; out[3] = B; break;
    }
}

bool write_bytes(const std::string& path, const std::vector<uint8_t>& b) {
    FILE* f = std::fopen(path.c_str(), "wb");
    if (!f) return false;
    const bool ok = std::fwrite(b.data(), 1, b.size(), f) == b.size();
    return (std::fclose(f) == 0) && ok;
}

// ---- stage 1 (the first frames of a shot): frame selection with the Low Light gate, ChooseWbGains (RCam's AWB on
// the base frame BEFORE the hot-pixel suppression; base_of: DNG input re-reads the file as lowlight84 does), hot pixels
// (base frame + the burst detector for frames > 350 ms, suppressed in every frame), the AwbInfo in every frame's
// metadata. frames: input order -> on return the merge order in mf (frames is emptied).
struct Prefix {
    RcamBaseFrame base;
    f84::NightAwb awb;
    std::vector<n84::HotPixel> hot;
    std::vector<mfm84::RawFrame> mf;   // merge order (base first), suppressed, AwbInfo neutrals
    std::vector<std::string> mfiles;
    int bayer = 2;
};

void set_awb_neutral(mfm84::RawFrame& f, const f84::NightAwb& awb) {
    // AwbInfo gains -> AsShotNeutral such that the engine's f32(1 / neutral) is exactly the AwbInfo gain
    f.neutral[0] = 1.0 / (double)awb.gains[0];
    f.neutral[1] = 1.0 / (double)awb.gains[1];
    f.neutral[2] = 1.0 / (double)awb.gains[3];
}

bool prefix_stage(std::vector<mfm84::RawFrame>& frames, const std::vector<std::string>& files,
                  const std::function<bool(int, RcamBaseFrame&, std::string*)>& base_of, const LowLightOptions& opt,
                  LowLightResult& res, Prefix& P) {
    auto progress = [&](const std::string& s, float f) { if (opt.progress) opt.progress(s, f); };
    if (opt.lib_path.empty()) return fail(res, "the Google Camera 8.4 library is not imported");
    if (frames.size() < 2) return fail(res, "Night Sight needs at least 2 frames");
    if (!opt.make_device) return fail(res, "no GPU device for the SABRE merge");
    double t = now_ms();
    const int bayer = bayer_of(frames[0]);
    P.bayer = bayer;
    // ------------------------------------------------------------ frame selection, ux_mode 4 (select84)
    progress("Night Sight: frame selection", 0.02f);
    {
        rcam84::select::Tuning st;
        std::string e2;
        if (!rcam84::select::load_select84_tuning(opt.lib_path, &st, &e2)) return fail(res, "select84 tuning: " + e2);
        int min_iso = frames[0].iso;
        for (auto& f : frames) min_iso = std::min(min_iso, f.iso);
        std::vector<rcam84::select::Frame> sf(frames.size());
        for (size_t i = 0; i < frames.size(); ++i) {
            auto& f = sf[i];
            f.raw = frames[i].px.data(); f.width = frames[i].w; f.height = frames[i].h; f.stride = frames[i].w;
            for (int c = 0; c < 4; ++c) {
                f.black[c] = frames[i].black[c];
                f.noise_shot[c] = mfm84::site_noise_s(frames[i], c);   // per CFA site with Settings > Noise Model
                f.noise_read[c] = mfm84::site_noise_o(frames[i], c);
            }
            f.exposure_ms = (float)(frames[i].exp_s * 1000.0);
            f.analog_gain = (float)((double)frames[i].iso / (double)min_iso);
            f.digital_gain = 1.0f;
            f.timestamp_ns = (int64_t)i * 33000000LL + 1000000000LL;   // the reference's convention (select/SPEC.md 4)
        }
        rcam84::select::Shot ss;
        ss.white_level = frames[0].white;
        ss.bayer = bayer;
        ss.ux_mode = 4;              // Low Light: the MFM gate needs 6 valid frames
        ss.allow_mfm = true;       // blueline: camera.mfm_unzoomed_ns
        rcam84::select::Result sr = rcam84::select::select84(sf, ss, st);
        if (sr.base < 0 || sr.merge_frames.empty()) return fail(res, "frame selection found no base frame");
        res.base = sr.base;
        res.order = sr.merge_frames;
        res.valid_frames = sr.valid_frames;
        res.min_valid_frames = sr.min_valid_frames;
        res.merge_method = sr.merge_method;
        res.rcam_uses_mfm = sr.use_mfm;
        std::string ord;
        for (int i : res.order) ord += " " + std::to_string(i);
        logf(res, "[select] base %d, merge order%s; valid %d, SABRE gate (ux_mode 4) needs %d -> merge method %d%s", res.base,
             ord.c_str(), sr.valid_frames, sr.min_valid_frames, sr.merge_method, sr.use_mfm ? " (sabre)" : "");
        if (!sr.use_mfm)
            logf(res, "[select] GCam's SABRE gate fails in Night Sight (%d valid frames < %d): GCam would merge with method %d "
                      "(HDR+ spatial merge, not reproduced); merging with SABRE instead (as nightsight84.exe)",
                 sr.valid_frames, sr.min_valid_frames, sr.merge_method);
    }
    if (res.order.size() < 2) return fail(res, "frame selection left fewer than 2 frames");
    res.ms_select = now_ms() - t;
    t = now_ms();
    // ------------------------------------------------------------ ChooseWbGains: RCam AWB on the base frame
    progress("Night Sight: GCam white balance", 0.05f);
    {
        std::string why;
        if (!base_of(res.base, P.base, &why)) return fail(res, "base frame: " + why);
    }
    if (P.base.meta.sensor_w != frames[0].w || P.base.meta.sensor_h != frames[0].h)
        return fail(res, "base frame metadata does not match the frames");
    {
        std::string err;
        if (!f84::night84_awb(opt.lib_path, P.base.meta, P.awb, err)) return fail(res, "GCam AWB: " + err);
        if (!P.awb.ok) return fail(res, "GCam AWB failed on the base frame");
    }
    const f84::NightAwb& awb = P.awb;
    std::memcpy(res.awb_gains, awb.gains, 16);
    res.log_scene_brightness = awb.log_scene_brightness;
    logf(res, "[awb] AwbInfo gains %.6g %.6g %.6g %.6g, log scene brightness %.5g", awb.gains[0], awb.gains[1],
         awb.gains[2], awb.gains[3], awb.log_scene_brightness);
    res.ms_awb = now_ms() - t;
    t = now_ms();
    // ------------------------------------------------------------ hot pixels (ProcessCaptureBaseFrame / EndPayloadFrames)
    progress("Night Sight: hot pixels", 0.07f);
    {
        n84::HotPixelTuning ht;
        std::string err;
        if (!n84::load_hotpix_tuning(opt.lib_path, ht, err)) return fail(res, err);
        res.hot_mode = n84::hot_pixel_burst_mode(ht, frames.size(), [&](size_t i) { return (float)(frames[i].exp_s * 1000.0); });
        if (opt.hot_mode >= 0) res.hot_mode = opt.hot_mode;
        res.hot_kth = res.hot_mode == 2 ? ht.kth_base + 1 : ht.kth_base;
        mfm84::RawFrame& b = frames[(size_t)res.base];
        float rg[4];
        raster_gains(awb.gains, bayer, rg);
        n84::HotPixelQ q = n84::hp_params(b.black, rg, b.white, ht.t_lo, ht.t_hi, res.hot_kth);
        P.hot = n84::hp_detect(b.px.data(), b.w, b.h, b.w, q);
        if (opt.hot_pixels == 1) {
            P.hot.clear();
        } else if (opt.hot_pixels == 2) {   // gentle: flagged in every frame (each with its own black levels)
            // the base frame's list filtered in its own order (the suppression is order-dependent)
            std::vector<uint8_t> seen((size_t)b.w * b.h);
            for (size_t i = 0; i < frames.size() && !P.hot.empty(); ++i) {
                if ((int)i == res.base) continue;
                const mfm84::RawFrame& f = frames[i];
                const n84::HotPixelQ qi = n84::hp_params(f.black, rg, f.white, ht.t_lo, ht.t_hi, res.hot_kth);
                std::fill(seen.begin(), seen.end(), (uint8_t)0);
                for (const n84::HotPixel& h : n84::hp_detect(f.px.data(), f.w, f.h, f.w, qi)) seen[(size_t)h.y * b.w + h.x] = 1;
                std::vector<n84::HotPixel> keep;
                for (const n84::HotPixel& h : P.hot)
                    if (seen[(size_t)h.y * b.w + h.x]) keep.push_back(h);
                P.hot.swap(keep);
            }
        } else if (res.hot_mode == 1 || res.hot_mode == 2) {
            std::vector<const uint16_t*> raws;
            std::vector<std::array<float, 4>> blacks;
            for (auto& f : frames) {
                raws.push_back(f.px.data());
                blacks.push_back({f.black[0], f.black[1], f.black[2], f.black[3]});
            }
            std::vector<n84::HotPixel> burst = n84::hp_detect_burst(raws, b.w, b.h, b.w, blacks, rg, b.white, res.hot_mode,
                                                                    ht.burst_t_lo, ht.burst_t_hi_per_frame);
            res.hot_burst = burst.size();
            P.hot = n84::hp_merge(P.hot, burst);
        }
        for (auto& f : frames) n84::hp_suppress(f.px.data(), f.w, f.h, f.w, P.hot);
        res.hot_pixels = P.hot.size();
        if (opt.hot_pixels == 1 || opt.hot_pixels == 2)
            logf(res, "[hot] FuzeFrame hot-pixel option: %s", opt.hot_pixels == 1 ? "off" : "gentle (flagged in every frame)");
        logf(res, "[hot] hot-pixel mode %d (k = %d): %zu hot pixels (burst detector %zu over %zu frames), suppressed in %zu frames",
             res.hot_mode, res.hot_kth, res.hot_pixels, res.hot_burst, frames.size(), frames.size());
    }
    ns84lib::release_all();   // the planner / hot-pixel copy of the library (99 MB) is not needed any more
    res.ms_hot = now_ms() - t;
    // ------------------------------------------------------------ MergeRaw: AwbInfo in every FrameMetadata, merge order
    for (int i : res.order) {
        mfm84::RawFrame f = std::move(frames[(size_t)i]);
        set_awb_neutral(f, awb);
        P.mf.push_back(std::move(f));
        if ((size_t)i < files.size()) P.mfiles.push_back(files[(size_t)i]);
    }
    std::vector<mfm84::RawFrame>().swap(frames);
    if (!P.mfiles.empty() && P.mfiles.size() != P.mf.size()) P.mfiles.clear();
    return true;
}

// ---- stage 3: the Low Light finishing (+ RCam's sky stages when opt.sky) -> JPEG (+ Exif, file)
bool finish_stage(std::vector<uint16_t>& rgb, int OW, int OH, const Prefix& P, const LowLightOptions& opt,
                  LowLightResult& res) {
    if (opt.progress) opt.progress(opt.sky ? "Night Sight: finishing (sky)" : "Night Sight: finishing", 0.90f);
    const double t = now_ms();
    if (OW != P.base.meta.merge_w || OH != P.base.meta.merge_h) return fail(res, "merge size != the finishing's merge size");
    f84::ShotMeta fm = P.base.meta;
    fm.final_w = 0;
    fm.final_h = 0;
    fm.nr_luma = opt.nr_luma;       // 1 / 1 = RCam's denoise (the default path is untouched)
    fm.nr_chroma = opt.nr_chroma;
    f84::FinishStats st;
    f84::NightAwb used;
    std::string err;
    // RCam 7.1.015's finishing (opt.lib71_path; core/rcam71_jpeg.h): the same merge and base frame
    res.finished71 = false;
    res.finish71_fallback.clear();
    if (!opt.lib71_path.empty()) {
        Rcam71Result r71;
        std::string why71;
        if (rcam71_lowlight_jpeg(opt.lib71_path, fm, rgb.data(), res.jpeg, &why71, &r71)) {
            res.finished71 = true;
            res.out_w = OW;
            res.out_h = OH;
            logf(res, "[finish] %s", r71.note.c_str());
        } else {
            res.finish71_fallback = why71;
            logf(res, "[finish] GCam 7.1 finishing could not run (%s): GCam 8.4 finishing instead", why71.c_str());
        }
    }
    if (!res.finished71) {
        // RCam's sky processing (FinishRawParams+0xb11 = ux_mode 4 && optimize_sky): per call, restored afterwards
        f84::night_options().sky = opt.sky;
        const bool ok = f84::night84_to_jpeg(opt.lib_path, fm, rgb.data(), res.jpeg, err, &st, &used, &P.awb);
        f84::night_options().sky = false;
        if (!ok) return fail(res, "Night Sight finishing: " + (err.empty() ? std::string("failed") : err));
        res.out_w = st.out_w;
        res.out_h = st.out_h;
        if (!st.note.empty()) logf(res, "[finish] %s", st.note.c_str());
    }
    if (opt.keep_merge) res.merge.swap(rgb);
    std::vector<uint16_t>().swap(rgb);
    if (opt.exif) {
        RcamJpegExif e = opt.exif_fields;
        if (e.software.empty())
            e.software = res.finished71
                             ? (opt.sky ? "FuzeFrame Astrophotography: GCam 8.4.167 merge, GCam 7.1.015 Night Sight finishing"
                                        : "FuzeFrame Night Sight: GCam 8.4.167 merge, GCam 7.1.015 Night Sight finishing")
                             : (opt.sky ? "FuzeFrame Astrophotography: GCam 8.4.167 Night Sight replica, sky processing"
                                        : "FuzeFrame Night Sight: GCam 8.4.167 Night Sight replica");
        rcam_jpeg_add_exif(res.jpeg, e);
    }
    if (!opt.jpeg_path.empty() && !write_bytes(opt.jpeg_path, res.jpeg)) return fail(res, "cannot write the JPEG");
    res.ms_finish = now_ms() - t;
    char b[320];
    std::snprintf(b, sizeof b, "GCam 8.4 %s: %d frames, base %d, AWB R %.3f B %.3f, %zu hot pixels%s",
                  opt.sky ? "Astrophotography" : "Night Sight", res.frames_merged, res.base, (double)P.awb.gains[0],
                  (double)P.awb.gains[3], res.hot_pixels,
                  res.rcam_uses_mfm ? "" : ", < 6 frames: SABRE instead of GCam's HDR+ merge");
    res.note = b;
    if (res.finished71) res.note += "; GCam 7.1 finishing";
    else if (!res.finish71_fallback.empty()) res.note += "; GCam 7.1 finishing could not run (" + res.finish71_fallback + "): GCam 8.4 finishing";
    logf(res, "[time] select %.0f ms, awb %.0f ms, hot pixels %.0f ms, merge %.0f ms, finishing %.0f ms", res.ms_select,
         res.ms_awb, res.ms_hot, res.ms_merge, res.ms_finish);
    res.ok = true;
    return true;
}

void merge_log(LowLightResult& res, const mfm84::EngineResult& er, const char* kind) {
    res.snr = er.snr;
    res.W = er.OW;
    res.H = er.OH;
    res.frames_merged = er.frames;
    res.preview = er.preview;
    res.PW = er.PW;
    res.PH = er.PH;
    logf(res, "[merge] GCam 8.4 SABRE (%s): %d frames %dx%d, SNR %.3f (force RGB reference colour: %s), align tile %d "
              "(GCam's curve: %d), %.1f s; GPU self-check %lld/%lld differing",
         kind, er.frames, er.OW, er.OH, er.snr, er.snr <= 10.0f ? "yes" : "no", er.align_tile, er.align_tile_rcam, er.seconds,
         er.verify_mismatch,
         er.verify_checked);
}

// stage 2, batch: the whole burst through run_mfm84
bool run_chain(std::vector<mfm84::RawFrame>& frames, const std::vector<std::string>& files,
               const std::function<bool(int, RcamBaseFrame&, std::string*)>& base_of, const LowLightOptions& opt,
               LowLightResult& res) {
    Prefix P;
    if (!prefix_stage(frames, files, base_of, opt, res, P)) return false;
    const double t = now_ms();
    std::vector<uint16_t> rgb;
    int OW = 0, OH = 0;
    {
        mfm84::EngineOptions eo;
        eo.lib_path = opt.lib_path;
        eo.alu_path = opt.alu_path;
        eo.mode = mfm84::Mode::X1;
        eo.max_frames = (int)P.mf.size();
        eo.align_tile = opt.align_tile;
        eo.snr_scale = opt.merge_snr_scale;
        eo.frame_selection = false;      // done above (ux_mode 4); the frames are in merge order
        eo.keep_rgb = true;
        eo.dng_path = opt.dng_path;
        eo.dng_tags = opt.capture_tags;  // empty with DNG input: the engine copies the base DNG's tags
        if (!opt.software.empty()) eo.software = opt.software;
        eo.progress = [&](const std::string& s, float f) { if (opt.progress) opt.progress("Night Sight: " + s, 0.08f + 0.80f * f); };
        std::string why;
        std::unique_ptr<mfm84::MfmDevice84> dev = opt.make_device(&why);
        if (!dev) return fail(res, "GPU setup failed: " + why);
        mfm84::EngineResult er;
        if (!mfm84::run_mfm84(P.mf, P.mfiles, eo, *dev, er))
            return fail(res, "GCam 8.4 SABRE merge failed: " + (er.why.empty() ? std::string("unknown error") : er.why));
        for (int c = 0; c < 4; ++c)
            if (er.wb[c] != P.awb.gains[c]) return fail(res, "internal: merge white balance != GCam's AwbInfo");
        merge_log(res, er, "batch");
        OW = er.OW;
        OH = er.OH;
        rgb.swap(er.rgb);
    }
    std::vector<mfm84::RawFrame>().swap(P.mf);
    res.ms_merge = now_ms() - t;
    return finish_stage(rgb, OW, OH, P, opt, res);
}

mfm84::RawFrame raw_frame_of(const LowLightFrame& c) {
    mfm84::RawFrame f;
    f.w = c.w;
    f.h = c.h;
    f.px.resize((size_t)c.w * c.h);
    for (int y = 0; y < c.h; ++y) std::memcpy(&f.px[(size_t)y * c.w], c.raw + (size_t)y * c.stride, (size_t)c.w * 2);
    for (int s = 0; s < 4; ++s) f.black[s] = c.md.black_level[s];
    f.white = c.md.white_level;
    f.exp_s = c.md.exposure_time_s;
    f.iso = c.md.iso;
    for (int i = 0; i < 3; ++i) f.neutral[i] = c.md.as_shot_neutral[i];
    f.noise_s = c.md.noise_profile[0];
    f.noise_o = c.md.noise_profile[1];
    f.nz4 = c.md.device_noise;
    for (int k = 0; k < 4; ++k) { f.nz_s[k] = c.md.device_noise_s[k]; f.nz_o[k] = c.md.device_noise_o[k]; }
    for (int i = 0; i < 4; ++i) f.cfa[i / 2][i % 2] = c.md.cfa[i];
    return f;
}

} // namespace

bool lowlight84_run_dngs(const std::vector<std::string>& paths_in, const LowLightOptions& opt, LowLightResult& res) {
    res = LowLightResult();
    std::vector<std::string> paths = paths_in;
    if ((int)paths.size() > opt.max_frames) paths.resize((size_t)opt.max_frames);
    std::vector<mfm84::RawFrame> frames(paths.size());
    for (size_t k = 0; k < paths.size(); ++k) {
        if (opt.progress) opt.progress("Night Sight: reading frame " + std::to_string(k + 1), 0.01f * (float)k / (float)paths.size());
        if (!mfm84::read_raw_frame(paths[k], frames[k])) return fail(res, "cannot read " + paths[k]);
    }
    auto base_of = [&](int i, RcamBaseFrame& b, std::string* why) {
        return rcam_base_from_dng(paths[(size_t)i], 1.f, 1.f, b, why);
    };
    if (!opt.streaming) return run_chain(frames, paths, base_of, opt, res);
    // TEST: the Astrophotography path on DNG input: the first opt.prefix_frames frames start the stream, the rest arrive
    // one by one
    const int K = std::max(2, std::min((int)frames.size(), opt.prefix_frames));
    std::vector<mfm84::RawFrame> later;
    for (size_t k = (size_t)K; k < frames.size(); ++k) later.push_back(std::move(frames[k]));
    frames.resize((size_t)K);
    std::vector<std::string> pfiles(paths.begin(), paths.begin() + K);
    LowLightStream st;
    const int planned = K + (int)later.size();
    if (!st.begin_frames(frames, pfiles, base_of, planned, opt, res)) return false;
    std::string log = res.log;
    LowLightResult r2 = res;
    for (auto& f : later) {
        std::string why;
        if (!st.add_frame(f, &why)) return fail(res, "streaming: " + why);
    }
    if (!st.finish(r2)) { res = r2; return false; }
    res = r2;
    return true;
}

bool lowlight84_run_frames(const std::vector<LowLightFrame>& in_all, const LowLightOptions& opt,
                             LowLightResult& res) {
    res = LowLightResult();
    std::vector<LowLightFrame> in = in_all;
    if ((int)in.size() > opt.max_frames) in.resize((size_t)opt.max_frames);
    std::vector<mfm84::RawFrame> frames;
    for (size_t k = 0; k < in.size(); ++k) {
        const LowLightFrame& c = in[k];
        if (!c.raw || c.w <= 0 || c.h <= 0 || c.stride < (size_t)c.w) return fail(res, "bad raw buffer");
        if (c.w != in[0].w || c.h != in[0].h) return fail(res, "the frames differ in size");
        frames.push_back(raw_frame_of(c));
    }
    // the base frame for the AWB / finishing: the frame's own pixels before the hot-pixel suppression (frames[] are
    // copies, so in[] still holds them)
    auto base_of = [&](int i, RcamBaseFrame& b, std::string* why) {
        const LowLightFrame& c = in[(size_t)i];
        return rcam_base_from_raw(c.raw, c.w, c.h, c.stride, c.md, 1.f, 1.f, "captured frame " + std::to_string(i), b, why);
    };
    return run_chain(frames, std::vector<std::string>(), base_of, opt, res);
}

// ---------------------------------------------------------------------------------------------- streaming (astro)
struct LowLightStream::Impl {
    LowLightOptions opt;
    Prefix P;
    std::unique_ptr<mfm84::MfmDevice84> dev;
    std::unique_ptr<mfm84::StreamMerge84> sm;
    int W = 0, H = 0;
    double t_merge0 = 0;
    bool failed = false;
};

LowLightStream::LowLightStream() : d(new Impl) {}
LowLightStream::~LowLightStream() {}
int LowLightStream::frames_merged() const { return d->sm ? d->sm->frames() : 0; }

bool LowLightStream::begin_frames(std::vector<mfm84::RawFrame>& frames, const std::vector<std::string>& files,
                                    const std::function<bool(int, RcamBaseFrame&, std::string*)>& base_of,
                                    int planned_total, const LowLightOptions& opt, LowLightResult& res) {
    res = LowLightResult();
    Impl& I = *d;
    I.opt = opt;
    const int prefix_n = (int)frames.size();
    if (planned_total < prefix_n) planned_total = prefix_n;
    if (frames.empty()) return fail(res, "no frames");
    I.W = frames[0].w;
    I.H = frames[0].h;
    if (!prefix_stage(frames, files, base_of, opt, res, I.P)) { I.failed = true; return false; }
    I.t_merge0 = now_ms();
    std::string why;
    I.dev = opt.make_device(&why);
    if (!I.dev) { I.failed = true; return fail(res, "GPU setup failed: " + why); }
    I.sm.reset(new mfm84::StreamMerge84(*I.dev));
    mfm84::StreamOptions84 so;
    so.lib_path = opt.lib_path;
    so.alu_path = opt.alu_path;
    // RCam's N-dependent values: the frames RCam's selection kept + every frame still to come
    so.planned_frames = (int)I.P.mf.size() + (planned_total - prefix_n);
    so.align_tile = opt.align_tile;
    so.snr_scale = opt.merge_snr_scale;
    int min_iso = I.P.mf[0].iso;
    for (auto& f : I.P.mf) min_iso = std::min(min_iso, f.iso);
    so.min_iso = min_iso;
    so.dng_path = opt.dng_path;
    so.dng_tags = opt.capture_tags.empty() && !I.P.mfiles.empty() ? mfm84::dng_tags_from_source(I.P.mfiles[0]) : opt.capture_tags;
    if (!opt.software.empty()) so.software = opt.software;
    so.progress = [&opt](const std::string& s, float f) { if (opt.progress) opt.progress("Night Sight: " + s, f); };
    if (!I.sm->begin(I.P.mf[0], so, &why)) { I.failed = true; return fail(res, "GCam 8.4 SABRE (streaming): " + why); }
    for (size_t k = 1; k < I.P.mf.size(); ++k)
        if (!I.sm->add(I.P.mf[k], &why)) { I.failed = true; return fail(res, "GCam 8.4 SABRE (streaming), frame " + std::to_string(k) + ": " + why); }
    std::vector<mfm84::RawFrame>().swap(I.P.mf);
    logf(res, "[stream] %d frames merged from the first %d, %d planned in all; later frames: the first frames' hot-pixel list, "
              "merged in capture order", I.sm->frames(), prefix_n, so.planned_frames);
    res.ok = true;
    return true;
}

bool LowLightStream::begin(const std::vector<LowLightFrame>& prefix, int planned_total, const LowLightOptions& opt,
                             LowLightResult& res) {
    std::vector<mfm84::RawFrame> frames;
    for (const LowLightFrame& c : prefix) {
        if (!c.raw || c.w <= 0 || c.h <= 0 || c.stride < (size_t)c.w || c.w != prefix[0].w || c.h != prefix[0].h)
            return fail(res, "bad raw buffer");
        frames.push_back(raw_frame_of(c));
    }
    auto base_of = [&](int i, RcamBaseFrame& b, std::string* why) {
        const LowLightFrame& c = prefix[(size_t)i];
        return rcam_base_from_raw(c.raw, c.w, c.h, c.stride, c.md, 1.f, 1.f, "captured frame " + std::to_string(i), b, why);
    };
    return begin_frames(frames, std::vector<std::string>(), base_of, planned_total, opt, res);
}

bool LowLightStream::add_frame(mfm84::RawFrame& f, std::string* why) {
    Impl& I = *d;
    if (I.failed || !I.sm) { if (why) *why = "stream not started"; return false; }
    if (f.w != I.W || f.h != I.H || f.px.size() != (size_t)f.w * f.h) { if (why) *why = "frame differs in size"; return false; }
    n84::hp_suppress(f.px.data(), f.w, f.h, f.w, I.P.hot);   // the first frames' hot-pixel list (see header)
    set_awb_neutral(f, I.P.awb);
    if (!I.sm->add(f, why)) { I.failed = true; return false; }
    return true;
}

bool LowLightStream::add(const LowLightFrame& c, std::string* why) {
    if (!c.raw || c.w <= 0 || c.h <= 0 || c.stride < (size_t)c.w) { if (why) *why = "bad raw buffer"; return false; }
    mfm84::RawFrame f = raw_frame_of(c);
    return add_frame(f, why);
}

bool LowLightStream::finish(LowLightResult& res) {
    Impl& I = *d;
    if (I.failed || !I.sm) return fail(res, res.why.empty() ? std::string("the stream failed") : res.why);
    std::string why;
    mfm84::EngineResult er;
    if (!I.sm->finish(er, &why)) { I.failed = true; return fail(res, "GCam 8.4 SABRE (streaming): " + why); }
    for (int c = 0; c < 4; ++c)
        if (er.wb[c] != I.P.awb.gains[c]) return fail(res, "internal: merge white balance != GCam's AwbInfo");
    I.dev.reset();
    I.sm.reset();
    merge_log(res, er, "streaming");
    res.ms_merge = now_ms() - I.t_merge0;
    std::vector<uint16_t> rgb;
    rgb.swap(er.rgb);
    return finish_stage(rgb, er.OW, er.OH, I.P, I.opt, res);
}

// ---------------------------------------------------------------------------------------------- RCam's Java side
struct AstroJava::Impl {
    astro84::StabilityTracker st;
    astro84::TripodState ts;
};

bool AstroJava::init(const std::string& lib_path, std::string* why) {
    ok_ = false;
    astro84::Stability s;
    std::string err;
    const bool ok = astro84::load_stability(lib_path, s, err);
    ns84lib::release_all();
    if (!ok) { if (why) *why = err; return false; }
    const astro84::DeviceConfig dc = astro84::pixel4();
    tri_ = s.tripod_speed;
    br_ = s.braced_speed;
    mh_ = s.max_handheld_ms;
    thr_rear_ = dc.thr_rear;
    thr_front_ = dc.thr_front;
    d_ = std::make_shared<Impl>();
    ok_ = true;
    return true;
}

AstroJava::State AstroJava::frame(const Frame& f) {
    State o;
    if (!ok_) return o;
    const astro84::Facing facing = f.front ? astro84::Facing::FRONT : astro84::Facing::BACK;
    const float thr = f.front ? thr_front_ : thr_rear_;
    o.dark = astro84::dark_enough(f.exposure_ns, f.iso, f.boost, thr);
    astro84::TripodState::Env env;
    env.cuttle_extended = true;
    env.astro_pref = f.astro_allowed ? 1 : 0;
    env.hlv_a = false;
    env.o = f.zoom;
    env.now = f.t_ns;
    if (f.lowlight) {   // gzy lambda gzx -> eam.g (Low Light only)
        const astro84::StabilityTracker::Out s = d_->st.step(tri_, br_, f.gyro_rad_s, f.t_ns, f.t_ns);
        o.tripod_detector = s.tripod;
        o.braced_detector = s.braced;
        d_->ts.g(env, f.exposure_ns, f.iso, f.boost, thr, s.tripod, s.braced, facing, true);
    } else if (!d_->ts.frozen) {
        d_->ts.r(env, false, false, facing, false, false);   // outside Low Light eam.r clears the flag
    }
    o.tripod = d_->ts.h;
    o.braced = o.dark && o.braced_detector && !o.tripod;
    return o;
}

void AstroJava::freeze(bool frozen) { if (ok_) d_->ts.frozen = frozen; }
void AstroJava::reset() { if (ok_) d_->st.reset(); }
bool AstroJava::tripod() const { return ok_ && d_->ts.h; }
float AstroJava::tripod_speed() const { return tri_; }
float AstroJava::braced_speed() const { return br_; }
float AstroJava::max_handheld_ms() const { return mh_; }

// ---------------------------------------------------------------------------------------------- metering + planner
bool lowlight84_meter(const std::string& lib_path, const RcamBaseFrame& frame, LowLightMetering& m, std::string* why) {
    // lowlight84_cli.cpp ae_tets_from_dng: RCam AWB -> Low Light AeShotParams -> FinishRawParams' AE results
    if (!frame.valid()) { if (why) *why = "no metering frame"; return false; }
    std::string err;
    f84::NightAwb awb;
    if (!f84::night84_awb(lib_path, frame.meta, awb, err) || !awb.ok) {
        if (why) *why = "GCam AWB: " + (err.empty() ? std::string("failed") : err);
        return false;
    }
    const f84::Lib* L = f84::lib_get(lib_path, err);
    if (!L) { if (why) *why = err; return false; }
    f84::NightOptions& o = f84::night_options();
    o = f84::NightOptions();
    o.night = true;
    std::memcpy(o.wb, awb.gains, 16);
    std::memcpy(o.ccm, awb.ccm, 36);
    o.wb_method = awb.method;
    f84::FinishRawParamsOut frp;
    const bool ok = f84::build_finish_raw_params(*L, frame.meta, frp, err);
    f84::night_options() = f84::NightOptions();
    if (!ok) { if (why) *why = "Night Sight AE: " + err; return false; }
    m.short_tet = frp.ae[1];
    m.long_tet = frp.ae[8];
    m.exposure_ms = (float)(frame.meta.exposure_time_s * 1000.0);
    m.iso = frame.meta.iso;
    m.log_scene_brightness = awb.log_scene_brightness;
    m.hdr_ratio = frp.hdr_ratio;
    m.net_gain = frp.net_gain;
    return true;
}

bool lowlight84_plan(const std::string& lib_path, const ns84plan::PlanInput& in, ns84plan::PlanResult& out,
                       std::string* why, float max_exp_override_ms, const std::string& device) {
    ns84plan::PlanTuning t;
    std::string err;
    const bool ok = ns84plan::load_plan_tuning(lib_path, t, err, device);
    ns84lib::release_all();
    if (!ok) { if (why) *why = err; return false; }
    if (max_exp_override_ms > 0.0f) t.max_exp_ms = max_exp_override_ms;   // Astrophotography (see the header)
    out = ns84plan::plan(t, in);
    if (!out.ok && why) *why = out.note;
    return out.ok;
}

bool lowlight84_plan_from_metering(const std::string& lib_path, const LowLightMetering& meter,
                                     const LowLightPlanRequest& req, const LowLightDevice& dev, LowLightPlan& out) {
    out = LowLightPlan();
    out.meter = meter;
    if (!(dev.min_iso > 0) || !(dev.max_iso >= dev.min_iso) || !(dev.max_exposure_s > 0)) {
        out.why = "no device exposure limits";
        return false;
    }
    // TETs: the AE's are in ms at the metering frame's ISO; RCam's planner works at gain 1 = the sensor's base ISO
    // (StaticMetadata iso_range.min, here the device's min ISO).
    out.tet_scale = (float)out.meter.iso / dev.min_iso;
    ns84plan::PlanInput& in = out.in;
    in.short_tet = out.meter.short_tet * out.tet_scale;
    in.long_tet = out.meter.long_tet * out.tet_scale;
    in.md_exposure_ms = out.meter.exposure_ms;
    in.ux_mode = 4;
    in.allow_mfm = true;           // blueline Low Light: camera.mfm_unzoomed_ns -> MFM, keep 11
    in.night_factor = req.night_factor;
    in.min_iso = dev.min_iso;
    in.max_analog_iso = dev.max_iso;
    in.opt_max_frames = req.max_frames;
    // tripod: RCam's Java side sets device_is_on_tripod only through its tripod flag (AstroJava), which exists only with
    // astrophotography allowed and makes the shot an astro shot; a Low Light shot is never a tripod shot.
    out.tripod = req.astro || req.tripod_override;
    in.tripod = out.tripod;
    // motion: LiveHdr filtered_motion_speed_pix_per_ms is in pixels of the 64 x 48 motion metering image; from the gyro:
    // angular speed x focal length (px of the 4032-wide frame) / 1000 = px / ms at full size, x hypot(64, 48) /
    // hypot(4032, 3024) (scene_motion multiplies it back by exactly that ratio)
    if (req.gyro_rad_s >= 0.0f && dev.focal_px > 0.0f) {
        const double full = (double)req.gyro_rad_s * (double)dev.focal_px / 1000.0;
        out.motion_input = (float)(full * std::hypot(64.0, 48.0) / std::hypot(4032.0, 3024.0));
    }
    in.motion_speed = out.motion_input;
    if (!req.astro) {
        if (!lowlight84_plan(lib_path, in, out.plan, &out.why)) return false;
        for (const ns84plan::PlanFrame& f : out.plan.frames) {
            LowLightPlannedFrame p;
            p.plan_exposure_ms = f.exposure_ms;
            p.plan_gain = f.analog_gain * f.digital_gain;
            const double want_s = (double)f.exposure_ms / 1000.0;
            double e = std::min(std::max(want_s, dev.min_exposure_s), dev.max_exposure_s);
            // keep the planned TET where the device caps the exposure: the rest goes into the ISO (then capped too)
            double iso = (double)dev.min_iso * (double)p.plan_gain * (want_s / e);
            const double iso_c = std::min(std::max(iso, (double)dev.min_iso), (double)dev.max_iso);
            p.clamped = e != want_s || iso_c != iso;
            p.exposure_s = e;
            p.iso = (float)iso_c;
            out.frames.push_back(p);
        }
    } else {
        // RCam's Java side for a tripod Low Light shot on the Pixel 4 (ebi.G / ebi.j, astro84_java::build_shot)
        astro84::ShotInput si;
        si.mode = 2;
        si.tripod_h = true;
        si.lens_facing = 1;
        si.face_tracked_1s = false;        // no face tracking in this app (ebd): +inf, not the 15000 ms face cap
        si.zoom = 1.0f;
        si.max_handheld_ms = req.astro_max_handheld_ms;
        const astro84::ShotOut so = astro84::build_shot(astro84::pixel4(), si);
        in.motion_ef_enabled = so.motion_ef_enabled;
        in.tripod = so.device_on_tripod;
        in.tripod_max_total_ms = so.tripod_max_total_ms;
        in.allow_mfm = so.allow_mfm;               // Pixel 4 at 1x: 0 (RCam: spatial merge; we merge with MFM)
        in.allow_spatial_rgb = so.allow_spatial_rgb;
        if (so.set_override0) in.merge_method_override = 0;
        in.shasta_enabled = so.shasta_enabled;         // 0 on a tripod
        in.opt_max_frames = so.max_frame_count;        // 15
        if (so.set_max_exp) in.opt_max_exp_ms = so.max_exp_ms;
        out.tripod = true;
        // Google's exact plan, then the deviation's two plans (per-frame cap = device max / no cap)
        if (!lowlight84_plan(lib_path, in, out.plan_google, &out.why, 0.0f, req.astro_device)) return false;
        const float dev_max_ms = (float)(dev.max_exposure_s * 1000.0);
        if (!lowlight84_plan(lib_path, in, out.plan_lifted, &out.why, dev_max_ms, req.astro_device)) return false;
        if (!lowlight84_plan(lib_path, in, out.plan_uncapped, &out.why, req.astro_uncapped_ms, req.astro_device)) return false;
        out.plan = out.plan_lifted;
        double T = 0.0;
        for (const ns84plan::PlanFrame& f : out.plan_uncapped.frames) T += (double)f.exposure_ms / 1000.0;
        out.astro_total_planned_s = T;
        if (!out.plan_lifted.frames.empty()) {
            const ns84plan::PlanFrame& f0 = out.plan_lifted.frames[0];
            const double want_s = (double)f0.exposure_ms / 1000.0;
            const double e = std::min(std::max(want_s, dev.min_exposure_s), dev.max_exposure_s);
            long long n = std::max((long long)out.plan_lifted.frames.size(), (long long)std::ceil(T / e - 1e-9));
            const long long cap = (long long)std::floor((double)req.astro_budget_ms / 1000.0 / e + 1e-9);
            n = std::max(2LL, std::min(n, std::max(2LL, cap)));
            const float gain = f0.analog_gain * f0.digital_gain;
            const double iso = (double)dev.min_iso * (double)gain;
            const double iso_c = std::min(std::max(iso, (double)dev.min_iso), (double)dev.max_iso);
            for (long long k = 0; k < n; ++k) {
                LowLightPlannedFrame p;
                p.plan_exposure_ms = f0.exposure_ms;
                p.plan_gain = gain;
                p.exposure_s = e;
                p.iso = (float)iso_c;
                p.clamped = e != want_s || iso_c != iso;
                out.frames.push_back(p);
            }
        }
    }
    char b[320];
    if (!req.astro)
        std::snprintf(b, sizeof b, "Night Sight plan: %zu x %.1f ms at ISO %.0f%s (%s, TET %.1f / %.1f ms at ISO %d)",
                      out.frames.size(), out.frames.empty() ? 0.0 : out.frames[0].exposure_s * 1000.0,
                      out.frames.empty() ? 0.0 : (double)out.frames[0].iso,
                      (!out.frames.empty() && out.frames[0].clamped) ? " (device-capped)" : "",
                      out.tripod ? "tripod" : (out.plan.motion >= 0 ? "handheld, gyro motion" : "handheld, no motion input"),
                      (double)out.meter.short_tet, (double)out.meter.long_tet, out.meter.iso);
    else
        std::snprintf(b, sizeof b, "Astro plan: GCam (%s) %zu x %.0f ms gain %.3g; frames up to %.0f ms: %.0f ms gain %.3g, total wanted %.1f s -> %zu x %.3f s at ISO %.0f (%.1f s)",
                      req.astro_device.c_str(), out.plan_google.frames.size(),
                      out.plan_google.frames.empty() ? 0.0 : (double)out.plan_google.frames[0].exposure_ms,
                      out.plan_google.frames.empty() ? 0.0 : (double)(out.plan_google.frames[0].analog_gain * out.plan_google.frames[0].digital_gain),
                      dev.max_exposure_s * 1000.0, out.plan_lifted.frames.empty() ? 0.0 : (double)out.plan_lifted.frames[0].exposure_ms,
                      out.frames.empty() ? 0.0 : (double)out.frames[0].plan_gain, out.astro_total_planned_s, out.frames.size(),
                      out.frames.empty() ? 0.0 : out.frames[0].exposure_s, out.frames.empty() ? 0.0 : (double)out.frames[0].iso,
                      out.frames.empty() ? 0.0 : out.frames.size() * out.frames[0].exposure_s);
    out.note = b;
    out.ok = !out.frames.empty();
    if (!out.ok && out.why.empty()) out.why = "the planner produced no frames";
    return out.ok;
}

bool lowlight84_plan_shot(const std::string& lib_path, const RcamBaseFrame& metering_frame,
                            const LowLightPlanRequest& req, const LowLightDevice& dev, LowLightPlan& out) {
    out = LowLightPlan();
    LowLightMetering m;
    if (!lowlight84_meter(lib_path, metering_frame, m, &out.why)) return false;
    return lowlight84_plan_from_metering(lib_path, m, req, dev, out);
}

} // namespace hhsr
