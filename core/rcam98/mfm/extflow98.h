// extflow98.h - APP (not RCam 9.8): an external per-pixel flow network in place of RCam 9.8's tile aligner
// (EngineOptions::dense_flow, mfm98_engine.h). Research option "External Flow Model": the user imports a compiled Core ML
// flow model in Settings (md5-checked, extflow98_import.h); nothing of it is part of the app or its sources.
//
// The model contract (checked when it loads; anything else is refused, there is no fallback):
//   inputs  "image_base", "image": [1, 1, 4, T, T] (float16 or float32) -- the four Bayer planes R, G1, G2, B (G1 = the
//           first green in row-major 2 x 2 CFA order) of one T x T tile of the half-resolution plane grid, each
//           (sensor value - that site's black level) / (white level - black level), clipped to 0..1
//   output  "offsets": [1, 1, 2, C, C] -- per plane pixel of the tile's centred C x C core (P = (T - C) / 2 px in from every
//           side): (dx, dy) in plane px with image(p) = image_base(p + d)
// TiledPlaneFlow98 covers the whole guide grid (the plane grid = RCam's guide grid, GW x GH) with tiles stepped by C; the
// first tile starts P px before the frame and the frame's edge pixels are repeated outside it. The comparison frame goes in
// as "image_base", the base frame as "image", so the offsets are the gather flow the merge applies: base guide pixel q
// shows the scene the frame shows at q + d.
#pragma once
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "mfm98_engine.h"

namespace mfm98 {

// one network evaluation: two 4 x T x T float planes in, 2 x C x C offsets out (plane px)
struct FlowTileRunner98 {
    virtual ~FlowTileRunner98() = default;
    virtual int in_size() const = 0;    // T
    virtual int out_size() const = 0;   // C (T - C even, >= 0)
    virtual bool run(const float *image_base, const float *image, float *offsets, std::string *why) = 0;
};

// the Bayer planes of a W x H view (the view starts at sensor (x0, y0)): 4 x (W / 2) x (H / 2), order R, G1, G2, B, values
// (v - black) / (white - black) clipped to 0..1; false if the CFA is not one red, two greens and one blue
bool bayer_planes98(const RawFrame &f, const uint16_t *px, int W, int H, int x0, int y0, std::vector<float> &planes,
                    std::string *why);

// the dense flow source over a tile runner (the app: the Core ML runner below)
std::shared_ptr<DenseFlowSource98> make_tiled_plane_flow98(std::shared_ptr<FlowTileRunner98> runner, const std::string &name);

// RCam's flow texture format from a per-guide-pixel flow (dx, dy interleaved, guide px): GW x GH RGBA16F bits, x = dx / GW,
// y = dy / GH, z = |(range of x, range of y)| over the 3 x 3 neighbourhood at -S, 0, +S guide px (edge clamped; RCam's
// tile texture takes it over the 3 x 3 neighbouring tiles, S guide px apart), w = 0; half by truncation as RCam's
// ConvertAlignment
std::vector<uint16_t> dense_flow_texture98(const float *dxdy, int GW, int GH, int S);

#if defined(__APPLE__)
// Core ML runner for a compiled model folder (.mlmodelc); nullptr + *why if it cannot be loaded or breaks the contract
std::shared_ptr<FlowTileRunner98> make_coreml_flow_runner98(const std::string &mlmodelc_path, std::string *why);
#endif

}  // namespace mfm98
