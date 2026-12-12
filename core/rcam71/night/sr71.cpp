// sr71.cpp - see sr71.h.  Our own code; the stage order is the one of RCam 7.1.015's non-ZSL shot:
//   AddPayloadFrame 0xc2ff8c (Validate, AdjustFrameMetadata, InvalidateInconsistentFrame_NonZsl 0xc31d04) ->
//   per-frame handler 0xc3347c (MeasureSharpnessRaw, ProcessCaptureFrame; on the `needed`-th frame: scores 0xce5624,
//   ChooseBaseFrame 0xc330f0, RunAwbOnBaseFrame, ProcessCaptureBaseFrame 0xc2d5d0 = hot pixels of the base) ->
//   EndPayloadFrames_BkgThread 0xc31e74 (rescore, merge method 0xc2e0dc, ReleaseBlurryFrames 0xc2c9ac,
//   ReleaseLeastSharp 0xc2ce7c, SuppressHotPixels of every other valid frame) -> MergeRaw caller (base-first order).
#include "sr71.h"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <limits>
#include <mutex>

#include "n71_hotpix_lib.h"
#include "../finish/f71_par.h"

namespace sr71 {

namespace {

std::string default_lib() {   // app: no built-in path (the chain always passes the imported library)
    if (const char* e = std::getenv("RCAM71_LIB")) if (*e) return e;
    return "";
}

struct Loaded {
    bool ok = false;
    std::string err;
    sel71::Tuning sel;
    n71::HotPixelTuning hp;
};

const Loaded& load(const std::string& path) {
    static std::mutex mu;
    static std::string last;
    static Loaded L;
    std::lock_guard<std::mutex> lk(mu);
    if (last != path || !L.ok) {
        L = Loaded();
        last = path;
        std::string e;
        if (!sel71::load_select71_tuning(path, L.sel, e)) { L.err = e; return L; }
        if (!n71::load_hotpix_tuning(path, L.hp, e)) { L.err = e; return L; }
        L.ok = true;
    }
    return L;
}

// AwbInfo gains (R, Gr, Gb, B) of a frame as mfm71 builds them
void awb_gains(const mfm71::Frame& f, float g[4]) {
    if (f.has_awb) { for (int c = 0; c < 4; ++c) g[c] = f.awb_gains[c]; return; }
    g[0] = (float)(1.0 / f.as_shot_neutral[0]);
    g[1] = g[2] = (float)(1.0 / f.as_shot_neutral[1]);
    g[3] = (float)(1.0 / f.as_shot_neutral[2]);
}

}  // namespace

bool run(const std::vector<mfm71::Frame>& frames, const Options& opt, Result& res, std::string& err) {
    const Loaded& L = load(opt.lib_path.empty() ? default_lib() : opt.lib_path);
    if (!L.ok) { err = L.err; return false; }
    const sel71::Tuning& T = L.sel;
    res = Result();
    const int n = (int)frames.size();
    res.n = n;
    if (n == 0) { err = "no frames"; return false; }
    const float qnan = std::numeric_limits<float>::quiet_NaN();

    // ---- FrameMetadata as the merge harness builds it (analog gain = ISO / lowest ISO, digital gain 1)
    int min_iso = 0;
    for (const auto& f : frames) if (f.raw && (min_iso == 0 || f.iso < min_iso)) min_iso = f.iso;
    if (min_iso <= 0) min_iso = 1;
    std::vector<sel71::FrameMd> md((size_t)n);
    for (int i = 0; i < n; ++i) {
        const auto& f = frames[(size_t)i];
        md[i].exposure_ms = (float)(f.exposure_s * 1000.0);
        md[i].analog_gain = (float)f.iso / (float)min_iso;
        md[i].digital_gain = 1.0f;
        for (int c = 0; c < 4; ++c) {
            md[i].noise[2 * c] = f.nz4 ? f.nz_s[c] : (float)f.noise_s;   // per CFA site with Settings > Noise Model
            md[i].noise[2 * c + 1] = f.nz4 ? f.nz_o[c] : (float)f.noise_o;
            md[i].black[c] = f.black[c];
        }
    }
    auto req_exp = [&](int i) { return (size_t)i < opt.requested_exposure_ms.size() ? opt.requested_exposure_ms[i] : md[i].exposure_ms; };
    auto req_gain = [&](int i) { return (size_t)i < opt.requested_gain.size() ? opt.requested_gain[i] : md[i].analog_gain; };

    // ---- AddPayloadFrame: dropped frames, TET-mismatch invalidation
    std::vector<sel71::FrameState> st((size_t)n);
    res.valid_in.assign((size_t)n, false);
    float max_tet = 0;
    for (int i = 0; i < n; ++i) {
        const float tr = req_exp(i) * req_gain(i);
        max_tet = tr <= max_tet ? max_tet : tr;
    }
    for (int i = 0; i < n; ++i) {
        bool v = frames[(size_t)i].raw != nullptr;
        if (v && !opt.requested_exposure_ms.empty()) {
            const float tf = (md[i].exposure_ms * md[i].analog_gain) * md[i].digital_gain;
            const float tq = (req_exp(i) * req_gain(i)) * 1.0f;
            if (sel71::tet_mismatch(tf, tq, T)) v = false;
        }
        st[i].valid = v;
        res.valid_in[i] = v;
    }
    res.long_exposure = n71::hot_pixel_burst_mode(L.hp, (size_t)n, [&](size_t i) { return req_exp((int)i); });

    // ---- per-frame sharpness (use_tet_clip = 0 as the handler calls it)
    res.sharpness.resize((size_t)n);
    res.max_tet = max_tet;
    const bool reuse = opt.sharpness_in && opt.sharpness_in->size() == (size_t)n && opt.sharpness_in_max_tet == max_tet;
    f71::par_rows(n, [&](int i0, int i1) {     // frames independent (app speed; same arithmetic per frame)
        for (int i = i0; i < i1; ++i) {
            if (!st[i].valid) continue;
            const auto& f = frames[(size_t)i];
            st[i].s = reuse ? (*opt.sharpness_in)[(size_t)i]
                            : sel71::measure_sharpness(f.raw, f.width, f.height, f.stride ? f.stride : f.width, f.white,
                                                       f.bayer, md[i], false, max_tet, T);
            st[i].measured = true;
            res.sharpness[i] = st[i].s;
        }
    }, 1);

    // ---- base frame, when the `needed`-th frame arrives (frames 0..needed-1 in the shot's vector)
    const int cand = sel71::base_candidates(opt.tuning_base_candidates, opt.extended_base_frame_selection, false);
    int needed = opt.base_frame_override_index < 0 ? std::min(cand, n) : opt.base_frame_override_index + 1;
    if (res.long_exposure) needed = n;
    else needed = std::max(needed, 0);
    res.needed = needed;
    if (needed < 1 || needed > n) { err = "the base frame is never chosen (needed frame count out of range)"; return false; }
    std::vector<sel71::FrameState> head(st.begin(), st.begin() + needed);
    sel71::compute_scores(head, T);
    res.score_at_base.assign((size_t)n, qnan);
    res.has_score_at_base.assign((size_t)n, false);
    for (int i = 0; i < needed; ++i) if (head[i].has_score) { res.score_at_base[i] = head[i].score; res.has_score_at_base[i] = true; }
    int base;
    if (opt.base_frame_override_index < 0) base = sel71::choose_base_frame(head, cand, T);
    else base = head[(size_t)opt.base_frame_override_index].valid ? opt.base_frame_override_index : -1;
    for (int i = 0; i < needed; ++i) st[i] = head[i];      // has_score / score / released PD as the shot keeps them
    res.base = base;
    if (base < 0) { err = "no valid base frame"; return false; }

    // ---- ProcessCaptureBaseFrame: hot pixels of the base (+ long-exposure burst detector), base suppressed
    const auto& B = frames[(size_t)base];
    const int W = B.width, H = B.height;
    auto stride_of = [](const mfm71::Frame& f) { return f.stride ? f.stride : f.width; };
    res.suppressed.assign((size_t)n, {});
    auto copy_raw = [&](int i) {
        const auto& f = frames[(size_t)i];
        std::vector<uint16_t> v((size_t)f.width * f.height);
        for (int y = 0; y < f.height; ++y)
            std::copy(f.raw + (size_t)y * stride_of(f), f.raw + (size_t)y * stride_of(f) + f.width, v.begin() + (size_t)y * f.width);
        return v;
    };
    float awb[4], gr[4];
    awb_gains(B, awb);                        // RunAwbOnBaseFrame writes the shot's AwbInfo into every frame
    n71::hp_raster_gains(awb, B.bayer, gr);
    if (opt.suppress_hot_pixels) {
        const n71::HotPixelQ q = n71::hp_params(md[base].black, gr, B.white, L.hp.t_lo, L.hp.t_hi,
                                                L.hp.kth_base + (res.long_exposure ? 1 : 0), false);
        res.hot_base = n71::hp_detect(B.raw, W, H, stride_of(B), q);
        res.hot = res.hot_base;
        if (opt.gentle_hot_pixels) {
            // FuzeFrame "gentle" (NOT RCam): the base frame's list kept in its own order (the suppression is
            // order-dependent), only pixels RCam's single-frame detector also flags in every other valid frame (each
            // with its own black levels); no burst detector
            std::vector<std::vector<n71::HotPixel>> det((size_t)n);   // per-frame lists in parallel (app speed)
            auto use = [&](int i) {
                return i != base && res.valid_in[(size_t)i] && frames[(size_t)i].width == W && frames[(size_t)i].height == H;
            };
            if (!res.hot.empty())
                f71::par_rows(n, [&](int i0, int i1) {
                    for (int i = i0; i < i1; ++i) {
                        if (!use(i)) continue;
                        const auto& f = frames[(size_t)i];
                        const n71::HotPixelQ qi = n71::hp_params(md[i].black, gr, f.white, L.hp.t_lo, L.hp.t_hi,
                                                                 L.hp.kth_base + (res.long_exposure ? 1 : 0), false);
                        det[(size_t)i] = n71::hp_detect(f.raw, W, H, stride_of(f), qi);
                    }
                }, 1);
            std::vector<uint8_t> seen((size_t)W * H);
            for (int i = 0; i < n && !res.hot.empty(); ++i) {
                if (!use(i)) continue;
                std::fill(seen.begin(), seen.end(), (uint8_t)0);
                for (const n71::HotPixel& h : det[(size_t)i]) seen[(size_t)h.y * W + h.x] = 1;
                std::vector<n71::HotPixel> keep;
                for (const n71::HotPixel& h : res.hot)
                    if (seen[(size_t)h.y * W + h.x]) keep.push_back(h);
                res.hot.swap(keep);
            }
            res.hot_base = res.hot;
        } else if (res.long_exposure) {
            std::vector<const uint16_t*> raws;
            std::vector<std::array<float, 4>> bl, gn;
            std::vector<std::vector<uint16_t>> packed;
            for (int i = 0; i < needed; ++i) {
                if (!st[i].valid) continue;
                const auto& f = frames[(size_t)i];
                if (stride_of(f) != W) { packed.push_back(copy_raw(i)); raws.push_back(packed.back().data()); }
                else raws.push_back(f.raw);
                bl.push_back({md[i].black[0], md[i].black[1], md[i].black[2], md[i].black[3]});
                gn.push_back({gr[0], gr[1], gr[2], gr[3]});
            }
            res.hot_burst = n71::hp_detect_burst(raws, W, H, W, bl, gn, B.white, L.hp.burst_t_lo,
                                                 L.hp.burst_t_hi_per_frame, L.hp.burst_kth);
            res.hot = n71::hp_merge(res.hot, res.hot_burst);
        }
    }
    if (opt.keep_suppressed_copies) {
        res.suppressed[(size_t)base] = copy_raw(base);
        if (opt.suppress_hot_pixels) n71::hp_suppress(res.suppressed[(size_t)base].data(), W, H, W, res.hot);
    }

    // ---- EndPayloadFrames: rescore, merge method, releases, suppression of the other frames
    sel71::compute_scores(st, T);
    res.score.assign((size_t)n, qnan);
    res.has_score.assign((size_t)n, false);
    for (int i = 0; i < n; ++i) if (st[i].has_score) { res.score[i] = st[i].score; res.has_score[i] = true; }
    int nv = 0;
    for (const auto& s : st) nv += s.valid ? 1 : 0;
    res.n_valid_at_gate = nv;
    res.merge_method = sel71::merge_method(opt.merge_method_override, opt.allow_mfm, nv, opt.ux_mode, opt.zoom,
                                           opt.unzoomed_telephoto, T);
    res.released_blurry = sel71::release_blurry(st, base, opt.ux_mode, res.merge_method, opt.blurry_extra, T);
    res.released_least_sharp = sel71::release_least_sharp(st, base, opt.ux_mode, res.merge_method, opt.base_snr, T);
    res.valid.assign((size_t)n, false);
    for (int i = 0; i < n; ++i) res.valid[i] = st[i].valid;
    if (opt.keep_suppressed_copies)
        f71::par_rows(n, [&](int i0, int i1) {     // frames independent (app speed)
            for (int i = i0; i < i1; ++i) {
                if (!st[i].valid || i == base) continue;
                res.suppressed[(size_t)i] = copy_raw(i);
                if (opt.suppress_hot_pixels && n >= 2)
                    n71::hp_suppress(res.suppressed[(size_t)i].data(), frames[(size_t)i].width, frames[(size_t)i].height,
                                     frames[(size_t)i].width, res.hot);
            }
        }, 1);
    res.merge_order = sel71::merge_order(st, base);
    return true;
}

std::vector<mfm71::Frame> merge_frames(const std::vector<mfm71::Frame>& frames, const Result& res) {
    std::vector<mfm71::Frame> out;
    for (int i : res.merge_order) {
        mfm71::Frame f = frames[(size_t)i];
        if ((size_t)i < res.suppressed.size() && !res.suppressed[(size_t)i].empty()) {
            f.raw = res.suppressed[(size_t)i].data();
            f.stride = f.width;
        }
        out.push_back(f);
    }
    return out;
}

}  // namespace sr71
