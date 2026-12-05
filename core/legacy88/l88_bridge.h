// l88_bridge.h - "Alignment from 88759c3": the old app's (commit 88759c3) burst alignment, run on the GCam 8.4 engine's
// frames, as an option that replaces GCam 8.4's aligner (NOT Google's: outputs are stamped).
//
// What runs is 88759c3's own alignment with that app's default settings (Sources/CameraModel.swift TuningParams):
// FFT low-pass grey at full resolution (alignment_grey_fft = true), 16 px tiles (alignment_tile_size 16, SNR auto-tune
// off), candidate flow upsampling, aperture regularisation 0.15, 1-D ambiguity 1.10; every optional extra off (global
// homography, ISA / global prealign, FB consistency, affine flow, dense / half-tile refine, frame gate). The frames are
// normalised exactly as 88759c3's loader does: (sensor + 1e-4 - black) / (white - black) * (wb[c] / wb[G]).
// On iOS it runs where 88759c3 ran it on device: the raw decode, the FFT grey (MPSGraph) and align_metal on the GPU
// (l88_metal_gpu.mm, l88_mps_fft.mm, l88_kernels.metal), with 88759c3's own CPU / per-level Metal fallbacks. Elsewhere
// (the PC mirror) the same code's CPU path runs. Not thread-safe: one call at a time (the 8.4 engine holds a mutex).
#pragma once
#include <cstdint>
#include <memory>
#include <string>

namespace hhsr88 {

struct L88Shot {
    int W = 0, H = 0;               // raw size (the frame buffer the 8.4 engine merges)
    int cfa[2][2] = {{0, 1}, {1, 2}};   // colour per Bayer site: 0 R, 1 G, 2 B
    float black_rgb[3] = {0, 0, 0}; // per colour black level
    float white = 0;                // white level
    float wb_rgb[3] = {1, 1, 1};    // camera WB gains (cam_mul: 1 / AsShotNeutral), R G B
    int num_threads = 0;
};

class L88Aligner {
public:
    L88Aligner();
    ~L88Aligner();
    // reference frame: builds 88759c3's reference grey and pyramid
    bool set_reference(const L88Shot &shot, const uint16_t *ref, int stride, std::string *why);
    // aligns one alternate frame against the reference; afterwards displacement() answers queries.
    // exposure_gain: 88759c3's loader exposure match (Config::exposure_match_enabled) -- the alternate frame is
    // multiplied by g = clamp(E_ref / E_k, 0.67, 1.5) when |g - 1| > 0.002, brightened sites capped at saturation.
    // 1 = no match (the "Alignment from 88759c3" option's original behaviour).
    bool align(const uint16_t *mov, int stride, std::string *why, float exposure_gain = 1.0f);
    // 88759c3's displacement (raw px; alternate sample = reference position + d) for the raw pixel (x, y), looked up as
    // 88759c3's merge does: the tile containing the pixel on the raw tile grid (nearest, no interpolation)
    void displacement(float raw_x, float raw_y, float &dx, float &dy) const;
    int tile_size() const;
    // 88759c3's raw tile field of the last align(): tiles_x() x tiles_y() tiles of tile_size() raw px, vector (raw px)
    int tiles_x() const;
    int tiles_y() const;
    void tile_vector(int tx, int ty, float &dx, float &dy) const;   // clamped to the field
    // frees the reference grey / pyramid / flow and (iOS) every GPU buffer the old alignment keeps between frames;
    // call once the burst is aligned (also done by the destructor). set_reference starts over.
    void release();

private:
    struct Impl;
    std::unique_ptr<Impl> p_;
};

}  // namespace hhsr88
