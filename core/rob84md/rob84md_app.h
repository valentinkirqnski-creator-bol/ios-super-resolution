#pragma once
//
// Adapter between 88759c3's pipeline types (Image / FlowField / Config / RefStats) and the
// GCam 8.4 robustness from spec (rob84md.h). Active when Config::gcam84md_active().
//
#include "../types.h"
#include "../stages.h"
#include <memory>
#include <string>

namespace hhsr {
namespace rob84md {

// Builds the per-shot state from the reference frame (its RawDN must be attached).
// Returns nullptr when the frame has no DN values or the metadata is unusable.
std::shared_ptr<Robustness> init_from_reference(const Image& ref_raw, const Config& cfg);

// Runs §3/§7/§8/§9 for one comparison frame with 88759c3's per-tile flow (tile_size raw
// px, already 3x3-median filtered by the pipeline) and returns the §10 merge weight as a
// raw-resolution plane (the merge reads it 1:1 at 1x). Empty Image when the frame has no
// DN values (the pipeline then leaves the frame out of the merge).
Image frame_weight(const Image& comp_raw, Robustness& rob, const FlowField& flow,
                   int tile_size, const Config& cfg);

// "<stem>_rob84_fraction.png" beside the DNG: §9 accumulated fraction of frames merged.
bool save_fraction_png(const Robustness& rob, const std::string& dng_path);

// Fills Image::raw_dn from a uint16 Bayer buffer (crop origin y0/x0, extent h x w).
void attach_raw_dn(Image& img, const uint16_t* base, size_t stride_elems, int y0, int x0,
                   int h, int w, float exposure_s, float iso, const float black_site[4]);

} // namespace rob84md
} // namespace hhsr
