// COPIED from C:/Users/valen/gcam84_repro/sabre/src/mopt84.h (the reference program sabre84, our own clean-room C++,
// snapshot 2026-12-03 20:20) for the app; see core/gcam84/sabre/README.md "Changes to the copied files".
// mopt84.h - the gcam::MergeOptions a real GCam 8.4.167 shot hands to MergeRaw -> SabreProcessor::Run.
//
// The shot-level MergeRaw caller (0x1ed87e0) fills MergeOptions from the shot's Tuning (the 4 curves), the shot's
// ShotParams (rect-C flag, alignment override), two absl flags, the merge-method chooser and the base frame's
// LiveHdrMetadata (see README.md "MergeOptions of a real shot"). Every Google value is read from the library at
// run time (lib84.h); nothing here is a copy of Google's data.
#pragma once
#include <string>
#include <utility>
#include <vector>

namespace sabre84 {

struct MergeOptions84 {
    // libc++ std::map<float, int> / <float, float> contents, ascending keys
    std::vector<std::pair<float, int>> align_tile_curve;   // +0x00: MergeRaw align tile size (methods != 1 only)
    std::vector<std::pair<float, int>> merge_tile_curve;   // +0x18: MergeRaw TileLayout tile size over base SNR
    std::vector<std::pair<float, float>> c2;               // +0x30: over base SNR, squared (Wiener / PD path only)
    std::vector<std::pair<float, float>> c3;               // +0x48: over merged SNR, squared (Wiener / PD path only)
    bool rect_c_union = false;     // +0x60: rect C = union(rect B, full raw frame)
    int alignment_override = 0;    // +0x64: 0 align, 1 zero flow (RunAlignment 0x280ca00), 2 other
    bool alignment_debug = false;  // +0x68: alignment debug output into the shot log (no pixel effect)
    int method = 1;                // +0xb0: 0 wiener, 1 sabre, 2 spatial_bayer, 3 spatial_rgb
    float motion_speed = -1.0f;    // +0xc0: base frame's live_hdr motion speed scaled to 12 MP (driver B only)
    std::string source;            // "default ctor" | "real shot"
};

// MergeOptions() (0x2971b7c) as the reference harness uses it: method 1, +0xc0 = -1.
MergeOptions84 default_merge_options84();

// What the MergeRaw caller builds for a real shot: Tuning() curves (GetTuning leaves them unchanged for blueline),
// GCam's ShotParams() defaults for the fields the app cannot set, absl flags at their defaults (false), the merge
// method from the app's ShotParams (allow_sabre, allow_spatial_rgb, merge_method_override = auto), and the default
// LiveHdrMetadata of a DNG frame. sensor_w/h: the shot's sensor size (only used when a motion speed is present).
MergeOptions84 real_merge_options84(int sensor_w, int sensor_h, bool allow_sabre = true, bool allow_spatial_rgb = false,
                                    float zoom = 2.0f);

// MergeRaw (0x2800758): merge tile size = 1 << int(log2(lround(curve(base SNR)))), curve = +0x18.
int merge_tile_size84(const MergeOptions84 &m, float base_snr);

// One line per field, for logs / JSON.
std::string describe84(const MergeOptions84 &m);
std::string to_json84(const MergeOptions84 &m);

}  // namespace sabre84
