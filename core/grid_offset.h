// grid_offset.h - per-frame flow-grid offset (Config::align_grid_offset_enabled), as Google Camera 8.4 does it: every
// comparison frame's alignment tile grid starts at a different place, so the small steps a tile's single motion vector
// leaves at tile borders (rotation, parallax) land in a different place in every frame and average out in the merge
// instead of stacking on the same rows into a visible break.
#pragma once
#include <cmath>

namespace hhsr {

// RCam 8.4.167's per-frame grid-offset tables (libgcastartup.so .rodata 0xaf950c / 0xaf9534, 10 floats each, in units
// of its 8 gray px flow-grid step). Put here as constants at the user's explicit request. Exact float bit patterns.
static const float kRcamGridOffsetX[10] = {-0x1.ccccccp-2f, -0x1.99999ap-5f, 0x1.666666p-2f, -0x1.333334p-3f, 0x1.0p-2f,
                                           -0x1.0p-2f,      0x1.333334p-3f,  -0x1.666666p-2f, 0x1.99999ap-5f, 0x1.ccccccp-2f};
static const float kRcamGridOffsetY[10] = {-0x1.ecb35cp-2f, -0x1.2777fep-7f, 0x1.da3bdcp-2f,  0x1.7de65ap-2f, -0x1.3d4418p-3f,
                                           -0x1.f5ef1cp-3f, 0x1.d1001ap-3f,  0x1.185516p-3f,  -0x1.905ddap-2f, 0x1.4c670ap-4f};

// Offset in RAW px of the comparison frame at position i >= 1 among the comparison frames (0 for i <= 0), for an
// alignment tile of ts raw px. The table entries are fractions of RCam's tile (its flow-grid step, 8 gray px = 16 raw
// px, all within +-0.48), so the offset is the same fraction of the actual tile: round_half_away(table * ts / 2) gray
// px, doubled (one gray px of the quad grid = 2 raw px, so the Bayer phase of the grid never changes). ts = 16 gives
// RCam's exact round_half_away(table * 8) * 2; 32 / 64 spread the tile borders over the larger tile the same way
// (at most half a tile: +-16 / +-30 raw px; 16 -> +-8).
inline void rcam_grid_offset_raw(int i, int &ox, int &oy, int ts = 16) {
    if (i <= 0 || ts < 2) { ox = oy = 0; return; }
    const int j = (i - 1) % 10;
    const float half = 0.5f * (float)ts;   // gray px per tile
    ox = 2 * (int)std::round(kRcamGridOffsetX[j] * half);
    oy = 2 * (int)std::round(kRcamGridOffsetY[j] * half);
}

// Tile of coordinate v (raw px) on a grid shifted by off: floor((v + off) / ts), clamped to [0, n - 1].
inline int offset_tile(float v, int off, int ts, int n) {
    int t = (int)std::floor((v + (float)off) / (float)ts);
    return t < 0 ? 0 : (t > n - 1 ? n - 1 : t);
}

}  // namespace hhsr
