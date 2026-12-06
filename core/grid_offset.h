// grid_offset.h - per-frame flow-grid offset (Config::align_grid_offset_enabled), as Google Camera 8.4 does it: every
// comparison frame's alignment tile grid starts at a different place, so the small steps a tile's single motion vector
// leaves at tile borders (rotation, parallax) land in a different place in every frame and average out in the merge
// instead of stacking on the same rows into a visible break.
#pragma once
#include <cmath>

namespace hhsr {

// GCam 8.4.167's per-frame grid-offset tables (libgcastartup.so .rodata 0xaf950c / 0xaf9534, 10 floats each, in units
// of its 8 gray px flow-grid step). Put here as constants at the user's explicit request. Exact float bit patterns.
static const float kGcamGridOffsetX[10] = {-0x1.ccccccp-2f, -0x1.99999ap-5f, 0x1.666666p-2f, -0x1.333334p-3f, 0x1.0p-2f,
                                           -0x1.0p-2f,      0x1.333334p-3f,  -0x1.666666p-2f, 0x1.99999ap-5f, 0x1.ccccccp-2f};
static const float kGcamGridOffsetY[10] = {-0x1.ecb35cp-2f, -0x1.2777fep-7f, 0x1.da3bdcp-2f,  0x1.7de65ap-2f, -0x1.3d4418p-3f,
                                           -0x1.f5ef1cp-3f, 0x1.d1001ap-3f,  0x1.185516p-3f,  -0x1.905ddap-2f, 0x1.4c670ap-4f};

// Offset in RAW px of the comparison frame at position i >= 1 among the comparison frames (0 for i <= 0): GCam's
// round_half_away(table[(i - 1) % 10] * 8) gray px, doubled (one gray px of GCam's quad grid = 2 raw px).
inline void gcam_grid_offset_raw(int i, int &ox, int &oy) {
    if (i <= 0) { ox = oy = 0; return; }
    const int j = (i - 1) % 10;
    ox = 2 * (int)std::round(kGcamGridOffsetX[j] * 8.0f);
    oy = 2 * (int)std::round(kGcamGridOffsetY[j] * 8.0f);
}

// Tile of coordinate v (raw px) on a grid shifted by off: floor((v + off) / ts), clamped to [0, n - 1].
inline int offset_tile(float v, int off, int ts, int n) {
    int t = (int)std::floor((v + (float)off) / (float)ts);
    return t < 0 ? 0 : (t > n - 1 ? n - 1 : t);
}

}  // namespace hhsr
