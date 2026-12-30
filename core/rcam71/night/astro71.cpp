// astro71.cpp - see astro71.h
#include "astro71.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>

#include "../../rcam71_jpeg.h"
#include "../finish/f71_par.h"
#include "ns71_lib.h"
#include "ns71_plan.h"

namespace hhsr {

// 7.1's darkness test for the tripod shot (its phone of 2019): exposure in ms x ISO above this
constexpr double kDarkMsIso = 2.6654208e5;

AstroPlan astro_plan(const std::string& lib_path, const RcamBaseFrame& metering, const AstroDevice& dev,
                     float target_offset_ev) {
    AstroPlan p;
    if (!metering.valid()) { p.why = "no metering frame"; return p; }
    if (!(dev.max_exposure_s > 0) || !(dev.min_iso > 0) || !(dev.max_iso >= dev.min_iso)) { p.why = "no exposure limits"; return p; }
    const float gain = (float)metering.meta.iso / kAstroBaseIso;
    if (!rcam71_meter(lib_path, metering.meta, gain, &p.short_tet, &p.long_tet, &p.why)) return p;
    const double off = std::min(4.0, std::max(-4.0, (double)target_offset_ev));
    p.dark = metering.meta.exposure_time_s * 1000.0 * metering.meta.iso * std::exp2(-off) > kDarkMsIso;

    ns71plan::PlanTuning t;
    if (!ns71plan::load_plan_tuning(lib_path, t, p.why, "flame")) { ns71lib::release_all(); return p; }
    ns71plan::PlanInput in;
    in.short_tet = p.short_tet;
    in.long_tet = p.long_tet;
    in.tripod = true;
    in.tripod_max_total_ms = std::numeric_limits<float>::infinity();
    in.gyro_rad_per_s = 0;
    in.motion_pix_per_ms = 0;
    in.md_analog = gain;
    for (int i = 0; i < 4; ++i) {
        in.dng_noise[2 * i] = (float)metering.meta.noise_profile[0];
        in.dng_noise[2 * i + 1] = (float)metering.meta.noise_profile[1];
    }
    const ns71plan::PlanResult r = ns71plan::plan(t, in);
    ns71lib::release_all();
    if (!r.ok || r.frames.empty()) { p.why = r.note.empty() ? "the planner made no frames" : r.note; return p; }
    p.frames = (int)r.frames.size();
    p.frame_s = r.frames[0].exposure_ms / 1000.0;
    p.frame_gain = r.frames[0].analog_gain * r.frames[0].digital_gain;
    // the long frame out of exposures the camera can take, at the gain that gives each the long frame's level
    p.parts = std::max(1, (int)std::ceil(p.frame_s / dev.max_exposure_s - 1e-3));
    p.part_s = std::min(dev.max_exposure_s, std::max(dev.min_exposure_s, p.frame_s / p.parts));
    const double iso = kAstroBaseIso * p.frame_gain * p.frame_s / p.part_s;
    p.iso = (float)std::min((double)dev.max_iso, std::max((double)dev.min_iso, iso));
    p.ok = true;
    char b[320];
    std::snprintf(b, sizeof b, "Astro plan (7.1): %d frames of %.2f s at gain %.2f, each out of %d x %.3f s at ISO %.0f%s; metering %.1f / %.1f ms at ISO 50, %s",
                  p.frames, p.frame_s, (double)p.frame_gain, p.parts, p.part_s, (double)p.iso,
                  std::fabs(p.iso - iso) > 1.0 ? " (device limit)" : "", (double)p.short_tet, (double)p.long_tet,
                  p.dark ? "dark enough" : "too bright for astro");
    p.note = b;
    return p;
}

FrameStack::FrameStack(int w, int h, int parts) : w_(w), h_(h), parts_(std::max(1, std::min(256, parts))) {
    even_.assign((size_t)w * h, 0);
    if (parts_ > 1) odd_.assign((size_t)w * h, 0);
}

bool FrameStack::add(const uint16_t* raw, size_t stride) {
    std::vector<uint32_t>& s = (n_ & 1) && parts_ > 1 ? odd_ : even_;
    f71::par_rows(h_, [&](int a, int b) {
        for (int y = a; y < b; ++y) {
            const uint16_t* p = raw + (size_t)y * stride;
            uint32_t* o = &s[(size_t)y * w_];
            for (int x = 0; x < w_; ++x) o[x] += p[x];
        }
    }, 128);
    return ++n_ >= parts_;
}

void FrameStack::mean(const std::vector<uint32_t>& s, const std::vector<uint32_t>* t, int n, uint16_t* out) const {
    f71::par_rows(h_, [&](int a, int b) {
        for (size_t i = (size_t)a * w_; i < (size_t)b * w_; ++i)
            out[i] = (uint16_t)std::min<uint32_t>(65535u, (s[i] + (t ? (*t)[i] : 0u) + (uint32_t)n / 2) / (uint32_t)n);
    }, 128);
}

void FrameStack::take(uint16_t* out) {
    if (n_ > 0) mean(even_, odd_.empty() ? nullptr : &odd_, n_, out);
    std::fill(even_.begin(), even_.end(), 0u);
    std::fill(odd_.begin(), odd_.end(), 0u);
    n_ = 0;
}

bool FrameStack::take_halves(uint16_t* a, uint16_t* b, int& each) {
    if (n_ < 2 || odd_.empty()) return false;
    each = n_ / 2;   // with an odd count the first half holds one exposure more: its mean has the same level
    mean(even_, nullptr, n_ - each, a);
    mean(odd_, nullptr, each, b);
    std::fill(even_.begin(), even_.end(), 0u);
    std::fill(odd_.begin(), odd_.end(), 0u);
    n_ = 0;
    return true;
}

}  // namespace hhsr
