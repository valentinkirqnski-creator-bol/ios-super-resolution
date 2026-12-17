// mopt98.h - the MergeOptions the merge runs with (the 9.8 defaults; embedded values, tuning98.h).
#pragma once
#include <string>
#include <utility>
#include <vector>

namespace mfm98 {

struct MergeOptions98 {
    // libc++ std::map<float, int> / <float, float> contents, ascending keys
    std::vector<std::pair<float, int>> align_tile_curve;   // +0x00: MergeRaw align tile size (methods != 1 only)
    std::vector<std::pair<float, int>> merge_tile_curve;   // +0x18: MergeRaw TileLayout tile size over base SNR
    std::vector<std::pair<float, float>> c2;               // +0x30: over base SNR, squared (Wiener / PD path only)
    std::vector<std::pair<float, float>> c3;               // +0x48: over merged SNR, squared (Wiener / PD path only)
    bool rect_c_union = false;     // +0x60: rect C = union(rect B, full raw frame)
    int alignment_override = 0;    // +0x64: 0 align, 1 zero flow, 2 other
    bool alignment_debug = false;  // +0x68: alignment debug output into the shot log (no pixel effect)
    int method = 1;                // +0xb0: 0 wiener, 1 mfm, 2 spatial_bayer, 3 spatial_rgb
    float motion_speed = -1.0f;    // +0xc0: base frame's live_hdr motion speed scaled to 12 MP (driver B only)
    std::string source;            // "default ctor" | "real shot"
};

// The 9.8 MergeOptions() defaults: tile curves {0: 16}, c2 {0: 4}, c3 {0: 0}, method 1, no motion speed.
MergeOptions98 default_merge_options98();

// What a shot uses: the defaults with the merge method from the chooser (allow_mfm, allow_spatial_rgb, zoom).
MergeOptions98 real_merge_options98(int sensor_w, int sensor_h, bool allow_mfm = true, bool allow_spatial_rgb = false,
                                    float zoom = 2.0f);

// merge tile size = 1 << int(log2(lround(curve(base SNR)))), curve = +0x18.
int merge_tile_size98(const MergeOptions98 &m, float base_snr);

// One line per field, for logs / JSON.
std::string describe98(const MergeOptions98 &m);
std::string to_json98(const MergeOptions98 &m);

}  // namespace mfm98
