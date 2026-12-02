// COPIED from scratchpad/sabre63_repro/src/shot.h (the reference program, our own clean-room C++), wrapped in
// namespace sabre63 for the app; see core/gcam63/sabre/README.md for every change.
// shot.h - trace-free shot setup: everything GCam derives on the CPU before / around the SABRE GPU passes,
// for the three modes of the reference tool (1x, zoom2x = 2x digital zoom crop, full2x = 2x output grid).
#pragma once
#include <array>
#include <string>
#include <vector>

#include "uniforms.h"
#include "preproc.h"
#include "rawio.h"

namespace sabre63 {

struct Shot {
    // geometry
    int SW = 0, SH = 0;            // sensor (full raw) size
    int cx0 = 0, cy0 = 0;          // crop origin (zoom), raw px
    int W = 0, H = 0;              // raw view size (crop)
    int out_scale = 1;             // 2 for full2x
    int OW = 0, OH = 0;            // merge / output grid (rect A in output px)
    int rectA[4] = {0, 0, 0, 0};   // output px (x0, x1, y0, y1)
    int rectB[4] = {0, 0, 0, 0};
    TileLayout layout{};
    int align_x0 = 0, align_y0 = 0;
    // per shot
    float msl = 0, snr = 0;
    RenderParams rp{};
    bool force_rgb = false;
    int N = 0;
    std::vector<std::array<float, 4>> gains, blt;
    // the uniforms of every draw, in GCam's draw order (same names / values as a GL trace)
    std::vector<DrawUniforms> draws;
};

// frames: already loaded (file order; frame 0 = base) and cropped to the view; mode: "1x", "zoom2x", "full2x"
Shot setup_shot(std::vector<RawFrame> &frames, const std::string &mode, int bayer, int cx0, int cy0, int tile = 16);
// crop rectangle of a mode (reference tool / run_sabre semantics)
void mode_crop(int SW, int SH, const std::string &mode, int &cx0, int &cy0, int &cw, int &ch);

}  // namespace sabre63
