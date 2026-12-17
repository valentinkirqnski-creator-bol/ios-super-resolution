// mopt98.cpp - see mopt98.h. The values are embedded (tuning98.h).
#include "mopt98.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>

#include "tuning98.h"
// Bit-exactness: IEEE float / double, no contraction of a*b+c (PC: -ffp-contract=off; Xcode: these pragmas).
#if defined(__clang__)
#pragma clang fp contract(off)
#pragma STDC FP_CONTRACT OFF
#endif

namespace mfm98 {

MergeOptions98 default_merge_options98() {
    // the 9.8 MergeOptions() defaults: one-point curves
    MergeOptions98 m;
    m.align_tile_curve = {{0.0f, 16}};
    m.merge_tile_curve = {{0.0f, rcam98::tune::kMergeTile}};
    m.c2 = {{0.0f, 4.0f}};
    m.c3 = {{0.0f, 0.0f}};
    m.rect_c_union = false; m.alignment_override = 0; m.alignment_debug = false;
    m.method = 1; m.motion_speed = -1.0f;
    m.source = "defaults";
    return m;
}

MergeOptions98 real_merge_options98(int sensor_w, int sensor_h, bool allow_mfm, bool allow_spatial_rgb, float zoom) {
    (void)sensor_w; (void)sensor_h;   // only used to scale a motion speed, which DNG frames do not carry
    MergeOptions98 m = default_merge_options98();
    // merge-method chooser (no override): spatial RGB below / at the zoom threshold, else MFM when allowed
    if (allow_spatial_rgb) m.method = zoom < rcam98::tune::kSelSpatialRgbZoom ? 2 : 3;
    else m.method = allow_mfm ? 1 : 2;
    m.source = "shot";
    return m;
}

int merge_tile_size98(const MergeOptions98 &m, float snr) {
    const auto &c = m.merge_tile_curve;
    if (c.empty()) return 0;
    size_t ub = 0;
    while (ub < c.size() && !(c[ub].first > snr)) ++ub;       // upper_bound
    int v;
    if (ub == c.size()) v = c.back().second;
    else if (ub == 0) v = c.front().second;
    else {
        const float t = (snr - c[ub - 1].first) / (c[ub].first - c[ub - 1].first);
        const float a = (1.0f - t) * (float)c[ub - 1].second, b = t * (float)c[ub].second;
        v = (int)std::lroundf(a + b);                         // fcvtas
    }
    return 1 << ((int)std::log2((double)v) & 31);
}

namespace {
template <class T> std::string curve_str(const std::vector<std::pair<float, T>> &c) {
    std::string s = "{";
    char b[64];
    for (size_t i = 0; i < c.size(); ++i) {
        std::snprintf(b, sizeof b, "%s%.9g: %.9g", i ? ", " : "", c[i].first, (double)c[i].second);
        s += b;
    }
    return s + "}";
}
template <class T> std::string curve_json(const std::vector<std::pair<float, T>> &c) {
    std::string s = "[";
    char b[64];
    for (size_t i = 0; i < c.size(); ++i) {
        std::snprintf(b, sizeof b, "%s[%.9g, %.9g]", i ? ", " : "", c[i].first, (double)c[i].second);
        s += b;
    }
    return s + "]";
}
}  // namespace

std::string describe98(const MergeOptions98 &m) {
    char b[512];
    std::snprintf(b, sizeof b, "MergeOptions (%s): align tile %s, merge tile %s, c2 %s, c3 %s, rect_c_union %d, "
                  "alignment_override %d, alignment_debug %d, method %d, motion_speed %.9g",
                  m.source.c_str(), curve_str(m.align_tile_curve).c_str(), curve_str(m.merge_tile_curve).c_str(),
                  curve_str(m.c2).c_str(), curve_str(m.c3).c_str(), (int)m.rect_c_union, m.alignment_override,
                  (int)m.alignment_debug, m.method, m.motion_speed);
    return b;
}

std::string to_json98(const MergeOptions98 &m) {
    char b[1024];
    std::snprintf(b, sizeof b, "{\"source\": \"%s\", \"align_tile_curve\": %s, \"merge_tile_curve\": %s, \"c2\": %s, "
                  "\"c3\": %s, \"rect_c_union\": %d, \"alignment_override\": %d, \"alignment_debug\": %d, \"method\": %d, "
                  "\"motion_speed\": %.9g}", m.source.c_str(), curve_json(m.align_tile_curve).c_str(),
                  curve_json(m.merge_tile_curve).c_str(), curve_json(m.c2).c_str(), curve_json(m.c3).c_str(),
                  (int)m.rect_c_union, m.alignment_override, (int)m.alignment_debug, m.method, m.motion_speed);
    return b;
}

}  // namespace mfm98
