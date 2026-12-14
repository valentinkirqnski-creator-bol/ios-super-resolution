// learned_rob.h - Learned Robustness (Config::learned_rob_enabled): the per-frame merge weight from an imported learned
// network instead of the 6.3 robustness's rejection mask. The network is not part of this app: the user imports a
// compiled Core ML model (Settings > Learned Robustness) and the app registers a runner for it (set_runner); with
// none, the burst fails with the reason (no fallback to the 6.3 mask).
//
// The network's interface (one tile of kTileH x kTileW half-resolution pixels):
//   base  4 x kTileH x kTileW   the reference frame's four CFA sites (2 x 2, raster order), (dn - black) / (white - black)
//   image 4 x kTileH x kTileW   a comparison frame, the same way, NOT aligned (its own pixel grid), x its exposure gain
//   off   2 x kTileH x kTileW   (x, y) per comparison pixel, half-resolution px: the reference position of its content
//                               minus its own position
//   out   4 x kTileH x kTileW   a weight per comparison pixel and CFA site (its own grid)
//
// Per burst (init): the reference's planes, and the network run on the reference against itself (zero offsets) = the
// weight of a perfectly matching frame, per pixel. Per frame (frame_weight): the frame's planes, the offsets from this
// app's flow (inverted: the flow maps each reference pixel to the comparison frame), the network on overlapping tiles,
// and the weight brought back to the reference grid where the merge fetches that frame (reference pixel p reads the
// comparison frame's weight at p + flow(p)). Mask = that weight / the reference's own weight at p, clamped to [0, 1]
// (1 = merged like a perfect match), in the 6.3 mask's format (guide resolution, code / 255) so the merge reads it
// unchanged.
#pragma once
#include <functional>
#include <memory>
#include <string>

#include "types.h"

namespace learned_rob {

constexpr int kTileH = 756;
constexpr int kTileW = 1008;

// One tile through the network (planar float buffers of the sizes above). false + why on failure.
using Runner = std::function<bool(const float *base, const float *image, const float *off, float *out, std::string *why)>;
void set_runner(Runner r);
bool has_runner();
// The runner's status for the app's message when none is registered (e.g. "model not imported").
void set_unavailable_reason(const std::string &why);

struct Ref;

// Per burst: the reference frame (its sensor values as the 6.3 robustness reads them) and the Config the loader filled
// (CFA, black, white).
std::shared_ptr<Ref> init(const hhsr::Image &ref_raw, const hhsr::Config &cfg, std::string *why = nullptr);

// Per comparison frame: guide-resolution mask (raw / 2), values code / 255; empty + last_error() on failure.
hhsr::Image frame_weight(const hhsr::Image &comp_raw, const Ref &ref, const hhsr::FlowField &flow, int tile_size,
                         const hhsr::Config &cfg);

std::string last_error();

}  // namespace learned_rob
