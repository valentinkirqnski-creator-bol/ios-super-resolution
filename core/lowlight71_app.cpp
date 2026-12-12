// See lowlight71_app.h. The stages are core/rcam71/night/ns71_chain's (lowlight71.exe's chain, unchanged); this
// file only brings the app's frames to it (captured buffers in place, DNG files decoded), adds the app's outputs (DNG,
// Exif, preview), the streaming (Astrophotography) path and the iPhone stand-ins of the planner's inputs.
#include "lowlight71_app.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdarg>
#include <cstdio>
#include <cstring>
#include <limits>

#include "rcam71/finish/f71_lib.h"
#include "rcam71/mfm/mfm71.h"
#include "rcam71/mfm/mfm71_device.h"
#include "rcam71/night/n71_hotpix.h"
#include "rcam71/night/ns71_chain.h"
#include "rcam71/night/ns71_lib.h"
#include "rcam71/night/select71.h"
#include "rcam71/night/sr71_lib.h"
#include "rcam84/mfm/cpu/rawio.h"
#include "rcam84/mfm/mfm84_io.h"

namespace hhsr {

namespace {

double now_ms() {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

// the library images the 7.1 stages cache (the planner's / selection's copies, the merges' copy and GPU model tables);
// the finishing's own copy (f71::lib_get) stays cached as for the 7.1 finishing of the 8.4 path
void release_libs() {
    mfm71::release_library();
    ns71lib::release_all();
    sr71lib::release_all();
}

bool fail(LowLightResult& res, const std::string& why) {
    res.ok = false;
    res.why = why;
    release_libs();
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

bool write_bytes(const std::string& path, const std::vector<uint8_t>& b) {
    FILE* f = std::fopen(path.c_str(), "wb");
    if (!f) return false;
    const bool ok = std::fwrite(b.data(), 1, b.size(), f) == b.size();
    return (std::fclose(f) == 0) && ok;
}

// CFA colours (0 R, 1 G, 2 B) of the top-left quad, row-major -> RCam's enum 1 RGGB, 2 BGGR, 3 GRBG, 4 GBRG
int bayer_of(int c00, int c01) {
    if (c00 == 0) return 1;
    if (c00 == 2) return 2;
    return c01 == 0 ? 3 : 4;
}

ns71chain::Frame frame_of(const LowLightFrame& c) {
    ns71chain::Frame f;
    f.raw = c.raw;
    f.width = c.w;
    f.height = c.h;
    f.stride = (int)c.stride;
    for (int i = 0; i < 4; ++i) f.black[i] = c.md.black_level[i];
    f.white = c.md.white_level;
    f.bayer = bayer_of(c.md.cfa[0], c.md.cfa[1]);
    f.exposure_s = c.md.exposure_time_s;
    f.iso = c.md.iso;
    for (int i = 0; i < 3; ++i) f.as_shot_neutral[i] = c.md.as_shot_neutral[i];
    f.noise_s = c.md.noise_profile[0];
    f.noise_o = c.md.noise_profile[1];
    f.nz4 = c.md.device_noise;
    for (int k = 0; k < 4; ++k) { f.nz_s[k] = c.md.device_noise_s[k]; f.nz_o[k] = c.md.device_noise_o[k]; }
    return f;
}

// as lowlight71_cli's to_frame (the reference decodes its DNGs with the same reader)
ns71chain::Frame frame_of(const mfm84::RawFrame& r) {
    ns71chain::Frame f;
    f.raw = r.px.data();
    f.width = r.w;
    f.height = r.h;
    f.stride = r.w;
    for (int c = 0; c < 4; ++c) f.black[c] = r.black[c];
    f.white = r.white;
    f.bayer = bayer_of(r.cfa[0][0], r.cfa[0][1]);
    f.exposure_s = r.exp_s;
    f.iso = r.iso;
    for (int c = 0; c < 3; ++c) f.as_shot_neutral[c] = r.neutral[c];
    f.noise_s = r.noise_s;
    f.noise_o = r.noise_o;
    f.nz4 = r.nz4;
    for (int k = 0; k < 4; ++k) { f.nz_s[k] = r.nz_s[k]; f.nz_o[k] = r.nz_o[k]; }
    return f;
}

bool check_frames(const std::vector<ns71chain::Frame>& f, std::string& why) {
    for (const auto& x : f) {
        if (!x.raw || x.width <= 0 || x.height <= 0 || x.stride < x.width) { why = "bad raw buffer"; return false; }
        if (x.width != f[0].width || x.height != f[0].height) { why = "the frames differ in size"; return false; }
        if (x.white != 1023 && x.white != 4095 && x.white != 16383) {
            why = "white level " + std::to_string(x.white) + " (GCam 7.1's AWB needs a 10-, 12- or 14-bit raw)";
            return false;
        }
    }
    return true;
}

// The chain's options from the app's (plan: made before the capture; sky: on, as RCam 7.1 in both modes)
ns71chain::Options chain_options(const LowLight71Options& opt, LowLightResult& res) {
    ns71chain::Options co;
    co.lib_path = opt.lib_path;
    co.alu_path = opt.alu_path;
    co.plan.enabled = false;
    co.sky = true;
    co.finish_device = "blueline";
    co.jpeg_quality = 95;
    co.threads = opt.threads;
    co.keep_suppressed = false;
    co.hot_pixels = opt.hot_pixels;
    co.align_tile = opt.align_tile;
    co.merge_snr_scale = opt.merge_snr_scale;
    co.merge_grid_scale = opt.grid_scale;
    co.merge_grid_kw_g = opt.grid_kernel_width_g;
    co.merge_grid_kw_rb = opt.grid_kernel_width_rb;
    co.nr_luma = opt.nr_luma;
    co.nr_chroma = opt.nr_chroma;
    co.requested_fallback = true;
    co.keep_rgb8 = true;
    co.make_device = opt.make_device;
    co.log = [&res](const std::string& s) { res.log += s; res.log += '\n'; };
    return co;
}

// requested exposure (ms) / gain of capture indices [0, n): gain = requested ISO / the frames' min ISO (the frames'
// analog gains in the selection use the same reference). false = none (empty or too short: logged)
bool requested_of(const LowLight71Options& opt, const std::vector<ns71chain::Frame>& frames, int first,
                  std::vector<float>& exp_ms, std::vector<float>& gain, LowLightResult& res) {
    exp_ms.clear();
    gain.clear();
    if (opt.requested_exposure_s.empty()) return false;
    const size_t need = (size_t)first + frames.size();
    if (opt.requested_exposure_s.size() < need || opt.requested_iso.size() < need) {
        logf(res, "[select] requested exposures for %zu frames, %zu captured: GCam's TET check skipped",
             opt.requested_exposure_s.size(), need);
        return false;
    }
    int min_iso = frames[0].iso;
    for (const auto& f : frames) min_iso = std::min(min_iso, f.iso);
    if (min_iso <= 0) return false;
    for (size_t i = 0; i < frames.size(); ++i) {
        exp_ms.push_back((float)(opt.requested_exposure_s[(size_t)first + i] * 1000.0));
        gain.push_back((float)((double)opt.requested_iso[(size_t)first + i] / (double)min_iso));
    }
    return true;
}

// box-downsampled copy of an interleaved RGB8 image (longest side <= max_side)
void preview_of(const std::vector<uint8_t>& rgb, int W, int H, int max_side, LowLightResult& res) {
    res.preview.clear();
    res.PW = res.PH = 0;
    if (W <= 0 || H <= 0 || rgb.size() < (size_t)W * H * 3) return;
    int PW, PH;
    mfm84::dng_preview_size(W, H, max_side, PW, PH);
    std::vector<uint32_t> acc((size_t)PW * PH * 3, 0), cnt((size_t)PW * PH, 0);
    for (int y = 0; y < H; ++y) {
        const int py = (int)((long long)y * PH / H);
        for (int x = 0; x < W; ++x) {
            const int px = (int)((long long)x * PW / W);
            const uint8_t* p = &rgb[((size_t)y * W + x) * 3];
            uint32_t* a = &acc[((size_t)py * PW + px) * 3];
            a[0] += p[0]; a[1] += p[1]; a[2] += p[2];
            ++cnt[(size_t)py * PW + px];
        }
    }
    res.preview.resize(acc.size());
    for (size_t i = 0; i < cnt.size(); ++i)
        for (int c = 0; c < 3; ++c)
            res.preview[i * 3 + c] = (uint8_t)(cnt[i] ? (acc[i * 3 + c] + cnt[i] / 2) / cnt[i] : 0);
    res.PW = PW;
    res.PH = PH;
}

// The merge as a DNG (Adobe layout, mfm84::AdobeDngWriter, as the 8.4 path writes its merge):
//   MFM merge: the merged camera RGB (rect A) at RCam 7.1's resolve levels (black 1024, white 16383), not white
//   balanced; Wiener (method 0): RCam's 4-channel MergeResult has no RGB image -- the DNG holds its half-resolution
//   Bayer planes as linear RGB (R, mean of the greens, B; black subtracted per plane), a FuzeFrame convenience.
// The IFD0 preview is rendered from the DNG's own tags (mfm84::dng_render_preview), as the 8.4 engine does.
bool write_rgb_dng(const uint16_t* rgb, int W, int H, int black, int white, const float wb[3],
                   const std::vector<mfm84::DngTag>& tags, const std::string& path, const std::string& software,
                   std::string& why);

bool write_merge_dng(const ns71chain::Result& R, const ns71chain::Frame& base, const std::vector<mfm84::DngTag>& tags,
                     const std::string& path, const std::string& software, std::string& why) {
    std::vector<uint16_t> tmp;
    const uint16_t* rgb = nullptr;
    int W = 0, H = 0, black = 0, white = 0;
    float wb[3] = {1, 1, 1};
    if (R.merge_method == 2) {
        rgb = R.merge.rgb.data();
        W = R.merge.W;
        H = R.merge.H;
        black = R.merge.black;
        white = R.merge.white;
        wb[0] = R.merge.wb[0]; wb[1] = R.merge.wb[1]; wb[2] = R.merge.wb[3];
    } else {
        const auto& Wr = R.wiener;
        W = base.width / 2;
        H = base.height / 2;
        if (Wr.planes.size() < (size_t)4 * Wr.LW * Wr.LH || W <= 0 || H <= 0) { why = "no Wiener merge"; return false; }
        // plane c = CFA position (c & 1, c >> 1) of the reference frame's quad
        int cfa[4];   // colour of each position
        switch (base.bayer) {
            case 2: cfa[0] = 2; cfa[1] = 1; cfa[2] = 1; cfa[3] = 0; break;
            case 3: cfa[0] = 1; cfa[1] = 0; cfa[2] = 2; cfa[3] = 1; break;
            case 4: cfa[0] = 1; cfa[1] = 2; cfa[2] = 0; cfa[3] = 1; break;
            default: cfa[0] = 0; cfa[1] = 1; cfa[2] = 1; cfa[3] = 2; break;
        }
        float bmin = Wr.black[0];
        for (int c = 1; c < 4; ++c) bmin = std::min(bmin, Wr.black[c]);
        black = 0;
        white = std::max(1, Wr.white - (int)std::ceil(bmin));
        tmp.assign((size_t)W * H * 3, 0);
        for (int y = 0; y < H; ++y) {
            const int py = y - Wr.oy;
            for (int x = 0; x < W; ++x) {
                const int px = x - Wr.ox;
                float s[3] = {0, 0, 0}, n[3] = {0, 0, 0};
                if (px >= 0 && px < Wr.LW && py >= 0 && py < Wr.LH)
                    for (int c = 0; c < 4; ++c) {
                        const float v = (float)Wr.planes[((size_t)c * Wr.LH + py) * Wr.LW + px] - Wr.black[c];
                        s[cfa[c]] += v;
                        n[cfa[c]] += 1.0f;
                    }
                for (int k = 0; k < 3; ++k) {
                    const float v = n[k] > 0 ? s[k] / n[k] : 0.0f;
                    tmp[((size_t)y * W + x) * 3 + k] = (uint16_t)std::min((float)white, std::max(0.0f, std::nearbyint(v)));
                }
            }
        }
        rgb = tmp.data();
        float g[4];
        std::memcpy(g, R.awb.r.gains, sizeof g);
        wb[0] = g[0]; wb[1] = g[1]; wb[2] = g[3];
    }
    return write_rgb_dng(rgb, W, H, black, white, wb, tags, path, software, why);
}

bool write_rgb_dng(const uint16_t* rgb, int W, int H, int black, int white, const float wb[3],
                   const std::vector<mfm84::DngTag>& tags, const std::string& path, const std::string& software,
                   std::string& why) {
    int PW, PH;
    mfm84::dng_preview_size(W, H, 1024, PW, PH);
    std::vector<float> plin((size_t)PW * PH * 3, 0.0f);
    std::vector<uint32_t> cnt((size_t)PW * PH, 0);
    const float range = (float)std::max(1, white - black);
    for (int y = 0; y < H; ++y) {
        const int py = (int)((long long)y * PH / H);
        for (int x = 0; x < W; ++x) {
            const int px = (int)((long long)x * PW / W);
            const uint16_t* p = &rgb[((size_t)y * W + x) * 3];
            float* a = &plin[((size_t)py * PW + px) * 3];
            for (int c = 0; c < 3; ++c) a[c] += ((float)p[c] - (float)black) / range;
            ++cnt[(size_t)py * PW + px];
        }
    }
    for (size_t i = 0; i < cnt.size(); ++i)
        for (int c = 0; c < 3; ++c) plin[i * 3 + c] = cnt[i] ? plin[i * 3 + c] / (float)cnt[i] : 0.0f;
    std::vector<uint8_t> prev(plin.size());
    const float neutral[3] = {1.0f / wb[0], 1.0f / wb[1], 1.0f / wb[2]};
    mfm84::dng_render_preview(tags, neutral, plin.data(), plin.size() / 3, prev.data());
    mfm84::AdobeDngWriter dng;
    if (!dng.open(path, W, H, PW, PH, tags, black, white, software)) { why = "cannot open " + path; return false; }
    if (!dng.write_rows(rgb, H)) { dng.abort(); why = "cannot write " + path; return false; }
    if (!dng.close(prev.data())) { why = "cannot finish " + path; return false; }
    return true;
}

// Settings > Night Sight > "Save Raw Before Resolve": the merge's on_unresolved callback, writing
// opt.unresolved_dng_path with the same tags / layout as the merge DNG. tags_of: the IFD0 tags at that time (the base
// frame is known by then). *status: the log line ("" until the merge reaches its resolve).
std::function<void(const uint16_t*, int, int, int, int, const float*)> unresolved_writer(
    const LowLight71Options& opt, std::function<std::vector<mfm84::DngTag>()> tags_of, std::string* status) {
    if (opt.unresolved_dng_path.empty()) return nullptr;
    const std::string path = opt.unresolved_dng_path;
    const std::string sw = (!opt.software.empty() ? opt.software : std::string("FuzeFrame Night Sight")) +
                           " (raw before the resolve step)";
    return [path, sw, tags_of, status](const uint16_t* rgb, int W, int H, int black, int white, const float* wb4) {
        const double t = now_ms();
        const float wb[3] = {wb4[0], wb4[1], wb4[3]};
        std::string why;
        char b[256];
        if (write_rgb_dng(rgb, W, H, black, white, wb, tags_of(), path, sw, why))
            std::snprintf(b, sizeof b, "[save] raw before resolve: %dx%d DNG (%.0f ms)", W, H, now_ms() - t);
        else
            std::snprintf(b, sizeof b, "[save] raw before resolve: FAILED (%s)", why.c_str());
        *status = b;
    };
}

// Settings > Night Sight > "Save Robustness Mask": RCam's accumulated mask (sum of each comparison frame's dilated merge
// weight / weight_scale, unorm8) as the mean kept weight per pixel, 8-bit PGM (white = kept)
void write_mask_pgm(const ns71chain::Result& R, const std::string& path, LowLightResult& res) {
    if (R.merge_method != 2) {
        logf(res, "[save] robustness mask: none (Wiener merge, < 6 frames, has no robustness mask)");
        return;
    }
    const auto& M = R.merge;
    const int n = M.frames - 1;
    if (n < 1 || M.GW <= 0 || M.GH <= 0 || M.accumulated.size() < (size_t)M.GW * M.GH) {
        logf(res, "[save] robustness mask: none (no comparison frame)");
        return;
    }
    std::vector<uint8_t> px((size_t)M.GW * M.GH);
    double sum = 0;
    const float k = M.weight_scale / ((float)n * 255.0f);
    for (size_t i = 0; i < px.size(); ++i) {
        const float keep = std::min(1.0f, std::max(0.0f, (float)M.accumulated[i] * k));
        px[i] = (uint8_t)std::lround(keep * 255.0f);
        sum += keep;
    }
    char hdr[64];
    const int hl = std::snprintf(hdr, sizeof hdr, "P5\n%d %d\n255\n", M.GW, M.GH);
    std::vector<uint8_t> bytes(hdr, hdr + hl);
    bytes.insert(bytes.end(), px.begin(), px.end());
    if (write_bytes(path, bytes))
        logf(res, "[save] robustness mask: %dx%d, %d comparison frames, mean kept %.1f%%", M.GW, M.GH, n,
             100.0 * sum / (double)px.size());
    else
        logf(res, "[save] robustness mask: FAILED (cannot write %s)", path.c_str());
}

// The chain's result -> LowLightResult fields (selection, AWB, hot pixels, merge)
void result_fields(const ns71chain::Result& R, LowLightResult& res) {
    const auto& S = R.select;
    res.base = S.base;
    res.order = S.merge_order;
    res.valid_frames = S.n_valid_at_gate;
    res.min_valid_frames = 6;
    res.merge_method = R.rcam_merge_method;
    res.rcam_uses_mfm = R.rcam_merge_method == 2;
    std::memcpy(res.awb_gains, R.awb.r.gains, sizeof res.awb_gains);
    res.log_scene_brightness = R.awb.r.log_scene_brightness;
    res.hot_mode = S.long_exposure ? 1 : 0;
    res.hot_pixels = S.hot.size();
    res.hot_burst = S.hot_burst.size();
    if (R.merge_method == 2) {
        res.frames_merged = R.merge.frames;
        res.snr = R.merge.snr;
        res.W = R.merge.W;
        res.H = R.merge.H;
    } else {
        res.frames_merged = R.wiener.frames;
        res.snr = R.wiener.snr;
        res.W = R.wiener.LW;
        res.H = R.wiener.LH;
    }
}

// stage 3: outputs of a finished chain result (JPEG + Exif, DNG, preview, note)
bool outputs(ns71chain::Result& R, const ns71chain::Frame& base, const std::string& base_file,
             const LowLight71Options& opt, LowLightResult& res, const char* kind) {
    const double t = now_ms();
    result_fields(R, res);
    res.finished71 = true;
    res.jpeg.swap(R.jpeg);
    res.out_w = R.rgb8_w;
    res.out_h = R.rgb8_h;
    preview_of(R.rgb8, R.rgb8_w, R.rgb8_h, 1024, res);
    std::vector<uint8_t>().swap(R.rgb8);
    const std::string mode = opt.astro ? "Astrophotography" : "Night Sight";
    const std::string sw = !opt.software.empty() ? opt.software
                           : "FuzeFrame " + mode + " (GCam 7.1.015 Night Sight replica: frame selection, AWB, hot pixels, " +
                                 (R.merge_method == 2 ? "SABRE" : "Wiener") + " merge, finishing)";
    if (!opt.dng_path.empty()) {
        std::vector<mfm84::DngTag> tags = opt.capture_tags;
        if (tags.empty() && !base_file.empty()) tags = mfm84::dng_tags_from_source(base_file);
        std::string why;
        if (!write_merge_dng(R, base, tags, opt.dng_path, sw, why)) return fail(res, "DNG: " + why);
    }
    if (!opt.mask_path.empty()) write_mask_pgm(R, opt.mask_path, res);   // Settings: Save Robustness Mask
    if (!opt.unresolved_dng_path.empty() && R.merge_method != 2)
        logf(res, "[save] raw before resolve: none (Wiener merge, < 6 frames, has no resolve step)");
    if (opt.keep_merge && R.merge_method == 2) res.merge = R.merge.rgb;
    if (opt.exif) {
        RcamJpegExif e = opt.exif_fields;
        if (e.software.empty()) e.software = "FuzeFrame " + mode + ": GCam 7.1.015 Night Sight replica";
        rcam_jpeg_add_exif(res.jpeg, e);
    }
    if (!opt.jpeg_path.empty() && !write_bytes(opt.jpeg_path, res.jpeg)) return fail(res, "cannot write the JPEG");
    res.ms_select = R.ms_select;
    res.ms_awb = R.ms_awb;
    res.ms_merge = R.ms_merge;
    res.ms_finish = R.ms_finish + (now_ms() - t);
    char b[400];
    std::snprintf(b, sizeof b, "GCam 7.1 %s: %d frames, base %d, AWB R %.3f B %.3f, %zu hot pixels, %s merge%s", mode.c_str(),
                  res.frames_merged, res.base, (double)res.awb_gains[0], (double)res.awb_gains[3], res.hot_pixels,
                  R.merge_method == 2 ? "SABRE" : "Wiener (< 6 frames)", kind);
    res.note = b;
    if (R.merge_method == 2 && R.merge.W > base.width)
        res.note += "; 2x grid " + std::to_string(R.merge.W) + "x" + std::to_string(R.merge.H) + " (non-Android SABRE shader)";
    else if (opt.grid_scale > 1)
        res.note += "; 2x grid not available (Wiener merge, < 6 frames): 1x";
    if (R.merged_with_mfm_forced) res.note += "; GCam would average (method 1): SABRE instead";
    if (!R.note.empty() && R.note.find("TET") != std::string::npos) res.note += "; TET check dropped (frames differ from the request)";
    logf(res, "[time] select %.0f ms, awb %.0f ms, merge %.0f ms, finishing %.0f ms", R.ms_select, R.ms_awb, R.ms_merge,
         R.ms_finish);
    res.ok = true;
    release_libs();
    return true;
}

// stage 1 + 2 + 3, batch: the whole chain on the frames (capture order)
bool run_batch(const std::vector<ns71chain::Frame>& frames, const std::vector<std::string>& files,
               const std::function<void(int)>& release, const LowLight71Options& opt, LowLightResult& res) {
    if (opt.lib_path.empty()) return fail(res, "the Google Camera 7.1 library is not imported");
    if (opt.alu_path.empty()) return fail(res, "mfm84_alu.bin is missing");
    if (frames.size() < 2) return fail(res, "Night Sight needs at least 2 frames");
    std::string why;
    if (!check_frames(frames, why)) return fail(res, why);
    if (opt.progress) opt.progress("Night Sight (GCam 7.1): frame selection", 0.02f);
    ns71chain::Options co = chain_options(opt, res);
    requested_of(opt, frames, 0, co.requested_exposure_ms, co.requested_gain, res);
    // the base frame's unsuppressed raw is read by the finishing: every other input may be released after the selection
    co.release_original = release;
    ns71chain::Result R;
    std::string unres_status;   // Settings: Save Raw Before Resolve (written during the merge, base frame known)
    co.merge_on_unresolved = unresolved_writer(opt, [&]() {
        std::vector<mfm84::DngTag> tags = opt.capture_tags;
        const int b = R.select.base;
        if (tags.empty() && b >= 0 && (size_t)b < files.size()) tags = mfm84::dng_tags_from_source(files[(size_t)b]);
        return tags;
    }, &unres_status);
    std::string err;
    if (opt.progress) opt.progress("Night Sight (GCam 7.1): merge (CPU)", 0.10f);
    if (!ns71chain::run(frames, co, R, err)) return fail(res, "GCam 7.1: " + err);
    if (!R.merged && R.rcam_merge_method == 1) {
        // RCam would average (method 1, not reproduced): merged with MFM instead (logged), as lowlight71 --force-mfm
        logf(res, "[merge] %s: merging with SABRE instead", R.note.c_str());
        co.force_mfm = true;
        co.release_original = nullptr;
        R = ns71chain::Result();
        if (!ns71chain::run(frames, co, R, err)) return fail(res, "GCam 7.1: " + err);
    }
    if (!R.finished) return fail(res, "GCam 7.1: the chain stopped (" + R.note + ")");
    if (opt.progress) opt.progress("Night Sight (GCam 7.1): saving", 0.95f);
    if (!unres_status.empty()) logf(res, "%s", unres_status.c_str());
    const int b = R.select.base;
    return outputs(R, frames[(size_t)b], (size_t)b < files.size() ? files[(size_t)b] : std::string(), opt, res, "");
}

} // namespace

bool lowlight71_run_dngs(const std::vector<std::string>& paths_in, const LowLight71Options& opt, LowLightResult& res) {
    res = LowLightResult();
    std::vector<std::string> paths = paths_in;
    if ((int)paths.size() > opt.max_frames) paths.resize((size_t)opt.max_frames);
    std::vector<mfm84::RawFrame> frames(paths.size());
    for (size_t k = 0; k < paths.size(); ++k) {
        if (opt.progress) opt.progress("Night Sight: reading frame " + std::to_string(k + 1), 0.01f * (float)k / (float)paths.size());
        if (!mfm84::read_raw_frame(paths[k], frames[k])) return fail(res, "cannot read " + paths[k]);
    }
    if (!opt.streaming) {
        std::vector<ns71chain::Frame> cf;
        for (const auto& f : frames) cf.push_back(frame_of(f));
        auto release = [&frames](int i) { std::vector<uint16_t>().swap(frames[(size_t)i].px); };
        return run_batch(cf, paths, release, opt, res);
    }
    // TEST: the Astrophotography path on DNG input
    const int K = std::max(2, std::min((int)frames.size(), opt.prefix_frames));
    std::vector<mfm84::RawFrame> later;
    for (size_t k = (size_t)K; k < frames.size(); ++k) later.push_back(std::move(frames[k]));
    frames.resize((size_t)K);
    std::vector<std::string> pfiles(paths.begin(), paths.begin() + K);
    LowLight71Stream st;
    const int planned = opt.planned_total > 0 ? opt.planned_total : K + (int)later.size();
    if (!st.begin_frames(frames, pfiles, planned, opt, res)) return false;
    for (auto& f : later) {
        std::string why;
        if (!st.add_frame(f, &why)) return fail(res, "streaming: " + why);
    }
    return st.finish(res);
}

bool lowlight71_run_frames(const std::vector<LowLightFrame>& in_all, const LowLight71Options& opt, LowLightResult& res) {
    res = LowLightResult();
    std::vector<ns71chain::Frame> cf;
    for (size_t k = 0; k < in_all.size() && (int)k < opt.max_frames; ++k) cf.push_back(frame_of(in_all[k]));
    return run_batch(cf, std::vector<std::string>(), nullptr, opt, res);
}

// ---------------------------------------------------------------------------------------------- streaming (astro)
struct LowLight71Stream::Impl {
    LowLight71Options opt;
    bool failed = false;
    // planned_total < 6: RCam's Wiener shot, the frames kept for the batch chain
    bool buffered = false;
    std::vector<mfm84::RawFrame> buf;
    std::vector<std::string> buf_files;
    // streaming (dev before sm: the stream's device buffers are released before the device)
    std::unique_ptr<mfm71::MfmDevice71> dev;
    std::unique_ptr<mfm71::StreamMerge71> sm;
    ns71chain::Result R;                 // stage 1 (selection, AWB) + the merge / finishing at finish()
    std::vector<uint16_t> base_px;       // the base frame's raw before the hot-pixel suppression (the finishing)
    ns71chain::Frame base;
    std::string base_file;
    std::vector<n71::HotPixel> hot;
    bool suppress = true;
    int W = 0, H = 0, bayer = 0;
    int planned_total = 0, next = 0;     // capture index of the next frame
    int min_iso = 0;                     // the prefix frames' min ISO (gain 1 of the TET check)
    bool tet_check = false;
    sel71::Tuning T;
    int dropped = 0;
    double t_merge0 = 0;
    // RCam's merge order is the valid frames rotated to start at the base (sel71::merge_order): base, the frames
    // after it, then the frames before it. The prefix frames before the base are kept (their suppressed copies) and
    // merged at finish(), after every later frame, so the stream adds frames in the batch merge's order.
    std::vector<ns71chain::Frame> deferred;
    std::vector<std::vector<uint16_t>> deferred_px;
    std::string unres_status;            // Settings: Save Raw Before Resolve (written at finish(), in the merge)
};

LowLight71Stream::LowLight71Stream() : d(new Impl) {}
LowLight71Stream::~LowLight71Stream() {}
int LowLight71Stream::frames_merged() const {
    if (d->buffered) return (int)d->buf.size();
    return d->sm ? d->sm->frames() + (int)d->deferred.size() : 0;   // + the prefix frames merged at finish()
}

bool LowLight71Stream::begin_frames(std::vector<mfm84::RawFrame>& frames, const std::vector<std::string>& files,
                                    int planned_total, const LowLight71Options& opt, LowLightResult& res) {
    res = LowLightResult();
    Impl& I = *d;
    I = Impl();
    I.opt = opt;
    if (I.opt.grid_scale != 1) {   // the streaming merge is 1x (memory: hundreds of frames, float accumulators)
        I.opt.grid_scale = 1;
        logf(res, "[merge] 2x grid: Astrophotography merges at 1x");
    }
    const int prefix_n = (int)frames.size();
    if (planned_total < prefix_n) planned_total = prefix_n;
    I.planned_total = planned_total;
    I.next = prefix_n;
    if (frames.size() < 2) { I.failed = true; return fail(res, "fewer than 2 frames captured"); }
    if (opt.lib_path.empty()) { I.failed = true; return fail(res, "the Google Camera 7.1 library is not imported"); }
    if (opt.alu_path.empty()) { I.failed = true; return fail(res, "mfm84_alu.bin is missing"); }
    if (planned_total < 6) {
        // RCam merges fewer than 6 frames with its Wiener tile merge: keep them, run the batch chain at finish()
        I.buffered = true;
        I.buf = std::move(frames);
        I.buf_files = files;
        logf(res, "[stream] %d frames planned (< 6, GCam's Wiener merge): frames kept, batch chain at the end", planned_total);
        res.ok = true;
        return true;
    }
    std::vector<ns71chain::Frame> cf;
    for (const auto& f : frames) cf.push_back(frame_of(f));
    std::string why;
    if (!check_frames(cf, why)) { I.failed = true; return fail(res, why); }
    I.W = cf[0].width;
    I.H = cf[0].height;
    I.bayer = cf[0].bayer;
    // ------------------------------------------------------------ stage 1 on the prefix (the chain up to the merge)
    ns71chain::Options co = chain_options(opt, res);
    co.merge = false;
    co.keep_suppressed = true;
    if (prefix_n < 6) co.select.merge_method_override = 2;   // the whole shot has >= 6 frames: RCam's MFM gate
    I.tet_check = requested_of(opt, cf, 0, co.requested_exposure_ms, co.requested_gain, res);
    std::string err;
    if (!ns71chain::run(cf, co, I.R, err)) { I.failed = true; return fail(res, "GCam 7.1: " + err); }
    if (I.R.requested_exposure_ms.empty()) I.tet_check = false;   // dropped by the fallback (logged)
    const auto& S = I.R.select;
    if (S.merge_order.empty()) { I.failed = true; return fail(res, "GCam 7.1: no frame to merge"); }
    {
        const int b = S.base;
        const auto& B = frames[(size_t)b];
        I.base_px = B.px;
        I.base = cf[(size_t)b];
        I.base.raw = I.base_px.data();
        I.base.stride = I.base.width;
        I.base_file = (size_t)b < files.size() ? files[(size_t)b] : std::string();
    }
    I.hot = S.hot;
    I.suppress = opt.hot_pixels != 1;
    I.min_iso = cf[0].iso;
    for (const auto& f : cf) I.min_iso = std::min(I.min_iso, f.iso);
    if (I.tet_check) {
        std::string e2;
        I.tet_check = sel71::load_select71_tuning(opt.lib_path, I.T, e2);
    }
    // ------------------------------------------------------------ the streaming merge: base + kept prefix frames
    I.t_merge0 = now_ms();
    const int kept = (int)S.merge_order.size();
    const int N = kept + (planned_total - prefix_n);
    int merge_min_iso = cf[(size_t)S.merge_order[0]].iso;   // the batch merge: min ISO over the merged frames
    for (int i : S.merge_order) merge_min_iso = std::min(merge_min_iso, cf[(size_t)i].iso);
    mfm71::Options mo;
    mo.lib_path = opt.lib_path;
    mo.gpu_tables = opt.alu_path;
    mo.threads = opt.threads;
    mo.align_tile = opt.align_tile;
    mo.snr_scale = opt.merge_snr_scale;
    mo.keep_masks = false;
    {
        Impl* ip = &I;   // the stream's Impl outlives its StreamMerge71 (and this callback)
        mo.on_unresolved = unresolved_writer(opt, [ip]() {
            std::vector<mfm84::DngTag> tags = ip->opt.capture_tags;
            if (tags.empty() && !ip->base_file.empty()) tags = mfm84::dng_tags_from_source(ip->base_file);
            return tags;
        }, &I.unres_status);
    }
    if (opt.make_device) {
        std::string why;
        I.dev = opt.make_device(&why);
        if (!I.dev) logf(res, "[merge] GPU unavailable, CPU emulation: %s", why.c_str());
    }
    mo.device = I.dev.get();
    I.sm.reset(new mfm71::StreamMerge71());
    std::vector<ns71chain::Frame> mf = sr71::merge_frames(cf, I.R.select);
    for (auto& f : mf) {   // RunAwbOnBaseFrame: the shot's AwbInfo in every frame
        f.has_awb = true;
        std::memcpy(f.awb_gains, I.R.awb.r.gains, sizeof f.awb_gains);
        std::memcpy(f.awb_rgb2rgb, I.R.awb.r.rgb2rgb, sizeof f.awb_rgb2rgb);
    }
    if (!I.sm->begin(mf[0], N, merge_min_iso, mo, err)) { I.failed = true; return fail(res, "GCam 7.1 SABRE (streaming): " + err); }
    for (size_t k = 1; k < mf.size(); ++k) {
        const int i = S.merge_order[k];
        if (i < S.base) {   // before the base: RCam merges it after all the later frames (finish())
            auto& sp = I.R.select.suppressed[(size_t)i];
            if (sp.empty()) {   // not suppressed (hot pixels off): keep a copy of the frame
                const auto& F = frames[(size_t)i];
                sp = F.px;
            }
            ns71chain::Frame f = mf[k];
            f.raw = sp.data();
            f.stride = f.width;
            I.deferred_px.push_back(std::move(sp));   // the buffer moves with its data pointer
            I.deferred.push_back(f);
            continue;
        }
        if (!I.sm->add(mf[k], err)) { I.failed = true; return fail(res, "GCam 7.1 SABRE (streaming), frame " + std::to_string(k) + ": " + err); }
        std::vector<uint16_t>().swap(I.R.select.suppressed[(size_t)i]);
    }
    I.R.select.suppressed.clear();
    std::vector<mfm84::RawFrame>().swap(frames);
    logf(res, "[stream] %d frames merged from the first %d (base %d, %zu before it merged last, as GCam's order), %d "
              "planned in all; later frames: GCam's TET check%s, the first frames' hot-pixel list (%zu), merged in capture order",
         I.sm->frames(), prefix_n, S.base, I.deferred.size(), N, I.tet_check ? "" : " off", I.hot.size());
    res.ok = true;
    return true;
}

bool LowLight71Stream::begin(const std::vector<LowLightFrame>& prefix, int planned_total, const LowLight71Options& opt,
                             LowLightResult& res) {
    std::vector<mfm84::RawFrame> frames;
    for (const LowLightFrame& c : prefix) {
        if (!c.raw || c.w <= 0 || c.h <= 0 || c.stride < (size_t)c.w || c.w != prefix[0].w || c.h != prefix[0].h)
            return fail(res, "bad raw buffer");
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
        frames.push_back(std::move(f));
    }
    return begin_frames(frames, std::vector<std::string>(), planned_total, opt, res);
}

bool LowLight71Stream::add_frame(mfm84::RawFrame& f, std::string* why) {
    Impl& I = *d;
    if (I.failed) { if (why) *why = "stream not started"; return false; }
    if (I.buffered) { I.buf.push_back(std::move(f)); return true; }
    if (!I.sm) { if (why) *why = "stream not started"; return false; }
    if (f.w != I.W || f.h != I.H || f.px.size() != (size_t)f.w * f.h || bayer_of(f.cfa[0][0], f.cfa[0][1]) != I.bayer) {
        if (why) *why = "frame differs in size / CFA";
        return false;
    }
    const int ci = I.next++;
    if (ci >= I.planned_total) { if (why) *why = "more frames than planned"; return false; }
    if (I.tet_check && I.min_iso > 0 && (size_t)ci < I.opt.requested_exposure_s.size() && (size_t)ci < I.opt.requested_iso.size()) {
        // AddPayloadFrame's TET check (sr71): frame TET (exposure x ISO / the prefix's min ISO) vs requested
        const float exp_ms = (float)(f.exp_s * 1000.0), an = (float)f.iso / (float)I.min_iso;
        const float tf = (exp_ms * an) * 1.0f;
        const float tq = ((float)(I.opt.requested_exposure_s[(size_t)ci] * 1000.0) *
                          (float)((double)I.opt.requested_iso[(size_t)ci] / (double)I.min_iso)) * 1.0f;
        if (sel71::tet_mismatch(tf, tq, I.T)) { ++I.dropped; return true; }   // RCam invalidates the frame
    }
    if (I.suppress) n71::hp_suppress(f.px.data(), f.w, f.h, f.w, I.hot);   // the prefix's hot-pixel list (see header)
    ns71chain::Frame cf = frame_of(f);
    cf.has_awb = true;
    std::memcpy(cf.awb_gains, I.R.awb.r.gains, sizeof cf.awb_gains);
    std::memcpy(cf.awb_rgb2rgb, I.R.awb.r.rgb2rgb, sizeof cf.awb_rgb2rgb);
    std::string err;
    if (!I.sm->add(cf, err)) { I.failed = true; if (why) *why = err; return false; }
    std::vector<uint16_t>().swap(f.px);
    return true;
}

bool LowLight71Stream::add(const LowLightFrame& c, std::string* why) {
    if (!c.raw || c.w <= 0 || c.h <= 0 || c.stride < (size_t)c.w) { if (why) *why = "bad raw buffer"; return false; }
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
    return add_frame(f, why);
}

bool LowLight71Stream::finish(LowLightResult& res) {
    Impl& I = *d;
    if (I.failed) return fail(res, res.why.empty() ? std::string("the stream failed") : res.why);
    if (I.buffered) {
        const std::string log = res.log;
        std::vector<ns71chain::Frame> cf;
        for (const auto& f : I.buf) cf.push_back(frame_of(f));
        auto release = [&I](int i) { std::vector<uint16_t>().swap(I.buf[(size_t)i].px); };
        res = LowLightResult();
        res.log = log;
        const bool ok = run_batch(cf, I.buf_files, release, I.opt, res);
        I.buf.clear();
        return ok;
    }
    if (!I.sm) return fail(res, "the stream was not started");
    std::string err;
    for (size_t k = 0; k < I.deferred.size(); ++k) {   // the prefix frames before the base (RCam's merge order)
        if (!I.sm->add(I.deferred[k], err)) { I.failed = true; return fail(res, "GCam 7.1 SABRE (streaming), a frame before the base: " + err); }
        std::vector<uint16_t>().swap(I.deferred_px[k]);
    }
    I.deferred.clear();
    I.deferred_px.clear();
    if (I.opt.progress) I.opt.progress("Night Sight (GCam 7.1): normalise + resolve", 0.2f);
    if (!I.sm->finish(I.R.merge, err)) { I.failed = true; return fail(res, "GCam 7.1 SABRE (streaming): " + err); }
    I.sm.reset();
    I.dev.reset();
    for (int c = 0; c < 4; ++c)
        if (I.R.merge.wb[c] != I.R.awb.r.gains[c]) return fail(res, "internal: merge white balance != GCam's AwbInfo");
    I.R.merged = true;
    I.R.merge_method = 2;
    I.R.ms_merge = now_ms() - I.t_merge0;
    if (I.dropped) logf(res, "[stream] %d later frames failed GCam's TET check (not merged)", I.dropped);
    if (!I.unres_status.empty()) logf(res, "%s", I.unres_status.c_str());
    logf(res, "[merge] SABRE (streaming): %d frames, %dx%d, SNR %.4f%s, mean frames merged %.3f", I.R.merge.frames,
         I.R.merge.W, I.R.merge.H, I.R.merge.snr, I.R.merge.force_rgb ? " (force RGB)" : "", I.R.merge.mean_frames_merged);
    if (!I.R.merge.gpu_info.empty()) logf(res, "[merge] %s%s", I.R.merge.gpu ? "GPU: " : "", I.R.merge.gpu_info.c_str());
    const f71::Lib* L = f71::lib_get(I.opt.lib_path, err);
    if (!L) return fail(res, "GCam 7.1 library: " + err);
    if (I.opt.progress) I.opt.progress("Night Sight (GCam 7.1): finishing", 0.5f);
    ns71chain::Options co = chain_options(I.opt, res);
    if (!ns71chain::finish_stage(*L, I.base, co, I.R, err)) return fail(res, "GCam 7.1: " + err);
    char kind[64];
    std::snprintf(kind, sizeof kind, " (streaming, %d planned)", I.planned_total);
    ns71chain::Frame b = I.base;
    const bool ok = outputs(I.R, b, I.base_file, I.opt, res, kind);
    std::vector<uint16_t>().swap(I.base_px);
    return ok;
}

// ---------------------------------------------------------------------------------------------- metering + planner
bool lowlight71_meter(const std::string& lib_path, const LowLightFrame& frame, LowLightMetering& m, std::string* why) {
    if (!frame.raw || frame.w <= 0 || frame.h <= 0) { if (why) *why = "no metering frame"; return false; }
    const ns71chain::Frame f = frame_of(frame);
    f71::AeResults ae;
    f71::AwbResult awb;
    std::string err;
    if (!ns71chain::metering_ae(lib_path, f, 1.0f, ae, &awb, err)) { if (why) *why = err; return false; }
    m.short_tet = ae.short_tet;
    m.long_tet = ae.long_tet;
    m.exposure_ms = (float)(frame.md.exposure_time_s * 1000.0);
    m.iso = frame.md.iso;
    m.log_scene_brightness = awb.log_scene_brightness;
    m.hdr_ratio = ae.short_tet > 0 ? ae.long_tet / ae.short_tet : 0;
    m.net_gain = 0;
    return true;
}

bool lowlight71_plan(const std::string& lib_path, const ns71plan::PlanInput& in, ns71plan::PlanResult& out,
                     std::string* why, const std::string& device) {
    ns71plan::PlanTuning t;
    std::string err;
    const bool ok = ns71plan::load_plan_tuning(lib_path, t, err, device);
    ns71lib::release_all();
    if (!ok) { if (why) *why = err; return false; }
    out = ns71plan::plan(t, in);
    if (!out.ok && why) *why = out.note;
    return out.ok;
}

bool lowlight71_plan_from_metering(const std::string& lib_path, const LowLightMetering& meter,
                                   const LowLightPlanRequest& req, const LowLightDevice& dev, LowLight71Plan& out) {
    out = LowLight71Plan();
    out.meter = meter;
    if (!(dev.min_iso > 0) || !(dev.max_iso >= dev.min_iso) || !(dev.max_exposure_s > 0)) {
        out.why = "no device exposure limits";
        return false;
    }
    // TETs: the AE's are in ms at the metering frame's ISO; the planner works at gain 1 = the device's min ISO
    out.tet_scale = (float)out.meter.iso / dev.min_iso;
    ns71plan::PlanInput& in = out.in;
    in.short_tet = out.meter.short_tet * out.tet_scale;
    in.long_tet = out.meter.long_tet * out.tet_scale;
    in.num_faces = 0;                       // no face detection in this app
    in.md_analog = out.tet_scale;           // the metering frame's gain (its DNG noise model is at that gain)
    in.md_digital = 1.0f;
    in.motion_pix_per_ms = -1.0f;           // no viewfinder motion analysis (motion_ef: 0)
    in.gyro_rad_per_s = req.gyro_rad_s >= 0.0f ? req.gyro_rad_s : -1.0f;
    in.exposure_range_max_ms = (float)(dev.max_exposure_s * 1000.0);
    in.iso_min = std::max(1, (int)std::lround(dev.min_iso));
    in.max_analog_iso = std::max(in.iso_min, (int)std::lround(dev.max_iso));
    in.has_ois = true;
    out.tripod = req.astro || req.tripod_override;
    in.tripod = out.tripod;
    if (req.astro) in.tripod_max_total_ms = std::numeric_limits<float>::infinity();   // the app's astro (no face cap)
    const std::string device = req.astro ? std::string("flame") : std::string("blueline");
    if (!req.astro) {
        if (!lowlight71_plan(lib_path, in, out.plan, &out.why, device)) return false;
        for (const ns71plan::PlanFrame& f : out.plan.frames) {
            LowLightPlannedFrame p;
            p.plan_exposure_ms = f.exposure_ms;
            p.plan_gain = f.analog_gain * f.digital_gain;
            const double want_s = (double)f.exposure_ms / 1000.0;
            double e = std::min(std::max(want_s, dev.min_exposure_s), dev.max_exposure_s);
            double iso = (double)dev.min_iso * (double)p.plan_gain * (want_s / e);
            const double iso_c = std::min(std::max(iso, (double)dev.min_iso), (double)dev.max_iso);
            p.clamped = e != want_s || iso_c != iso;
            p.exposure_s = e;
            p.iso = (float)iso_c;
            out.frames.push_back(p);
        }
    } else {
        // Google's plan on this camera's limits (L), the same with no exposure cap (U); the deviation: n frames of L's
        // exposure, as many as U's total wants (see the header)
        if (!lowlight71_plan(lib_path, in, out.plan, &out.why, device)) return false;
        ns71plan::PlanInput iu = in;
        iu.exposure_range_max_ms = req.astro_uncapped_ms;
        if (!lowlight71_plan(lib_path, iu, out.plan_uncapped, &out.why, device)) return false;
        double T = 0.0;
        for (const ns71plan::PlanFrame& f : out.plan_uncapped.frames) T += (double)f.exposure_ms / 1000.0;
        out.astro_total_planned_s = T;
        if (!out.plan.frames.empty()) {
            const ns71plan::PlanFrame& f0 = out.plan.frames[0];
            const double want_s = (double)f0.exposure_ms / 1000.0;
            const double e = std::min(std::max(want_s, dev.min_exposure_s), dev.max_exposure_s);
            long long n = std::max((long long)out.plan.frames.size(), (long long)std::ceil(T / e - 1e-9));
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
    char b[360];
    if (!req.astro)
        std::snprintf(b, sizeof b, "Night Sight plan (GCam 7.1): %zu x %.1f ms at ISO %.0f%s (%s, TET %.1f / %.1f ms at ISO %d)",
                      out.frames.size(), out.frames.empty() ? 0.0 : out.frames[0].exposure_s * 1000.0,
                      out.frames.empty() ? 0.0 : (double)out.frames[0].iso,
                      (!out.frames.empty() && out.frames[0].clamped) ? " (device-capped)" : "",
                      out.tripod ? "tripod" : (in.gyro_rad_per_s >= 0 ? "handheld, gyro" : "handheld, no gyro"),
                      (double)out.meter.short_tet, (double)out.meter.long_tet, out.meter.iso);
    else
        std::snprintf(b, sizeof b, "Astro plan (GCam 7.1, flame): %zu x %.0f ms gain %.3g on this camera; uncapped total %.1f s "
                      "-> %zu x %.3f s at ISO %.0f (%.1f s)", out.plan.frames.size(),
                      out.plan.frames.empty() ? 0.0 : (double)out.plan.frames[0].exposure_ms,
                      out.plan.frames.empty() ? 0.0 : (double)(out.plan.frames[0].analog_gain * out.plan.frames[0].digital_gain),
                      out.astro_total_planned_s, out.frames.size(), out.frames.empty() ? 0.0 : out.frames[0].exposure_s,
                      out.frames.empty() ? 0.0 : (double)out.frames[0].iso,
                      out.frames.empty() ? 0.0 : out.frames.size() * out.frames[0].exposure_s);
    out.note = b;
    out.ok = !out.frames.empty();
    if (!out.ok && out.why.empty()) out.why = "the planner produced no frames";
    return out.ok;
}

bool lowlight71_plan_shot(const std::string& lib_path, const LowLightFrame& metering_frame, const LowLightPlanRequest& req,
                          const LowLightDevice& dev, LowLight71Plan& out) {
    out = LowLight71Plan();
    LowLightMetering m;
    if (!lowlight71_meter(lib_path, metering_frame, m, &out.why)) return false;
    return lowlight71_plan_from_metering(lib_path, m, req, dev, out);
}

} // namespace hhsr
