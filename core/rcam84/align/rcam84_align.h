// rcam84_align.h - RCam 8.4 Alignment (exact): the burst alignment of RCam 8.4.167 (our own clean-room
// reimplementation of its tile aligner: per-level L1 search + Lucas-Kanade, candidate upsampling between levels with
// the global-motion candidate, the final regrid on the per-frame offset grid, the 3x3 median, then ConvertAlignment's
// flow texture with its second median). It replaces RCam 6.3's aligner in core/rob63s (rob63s::align_frame): the
// robustness (6.3 or 8.4) and the merge read its flow texture through the frame's flow_scale_offset.
//
// VENDORED from the 8.4 replica port (a8a4232 core/ga84_align: flow texture 0 differing texels vs the replica's
// own aligner on burst9, tiles 16 / 32 / 64). Changes, same results: the inputs are the frames' own sensor values
// (uint16, as the replica takes them) instead of this app's normalised plane; the output is the flow texture itself.
// RCam runs this stage on the CPU (Halide); so does this (multithreaded, hhsr::parallel_rows; each output element is
// computed by the same operations in the same order on any thread count).
//
// Bit-exactness needs IEEE float, no contraction of a*b+c (-ffp-contract=off + the file's pragmas) and a true fused fmaf.
#pragma once
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "rcam84_align_shared.h"
#include "../../types.h"

namespace hhsr {
namespace rcam84a {

// a tile field: planes 0 = dx, 1 = dy (gray px of its level), 2 = cost; over the tile box (x0, y0, w, h)
struct Field {
    int x0 = 0, y0 = 0, w = 0, h = 0;
    std::vector<float> d;   // 3 planes of w * h
    void reset(int bx0, int by0, int bw, int bh) {
        x0 = bx0; y0 = by0; w = bw < 0 ? 0 : bw; h = bh < 0 ? 0 : bh;
        d.assign((size_t)3 * w * h, 0.0f);
    }
    float &at(int c, int tx, int ty) { return d[(size_t)c * w * h + (size_t)(ty - y0) * w + (tx - x0)]; }
    float at(int c, int tx, int ty) const { return d[(size_t)c * w * h + (size_t)(ty - y0) * w + (tx - x0)]; }
    float clamped(int c, int tx, int ty) const;
    a84_geom geom() const { return a84_geom{x0, y0, w, h}; }
};

// Where the per-level work runs. Planes are int16 images kept by the backend under a slot number; base and alt planes
// of one level share its geometry. Every call completes before it returns.
class Backend {
public:
    virtual ~Backend() {}
    virtual const char *name() const = 0;
    // gray plane from the frame's sensor values (a float plane holding them, read 1:1)
    virtual bool gray(int slot, const Image &raw, const a84_gray_p &p) = 0;
    virtual bool down(int dst, int src, const a84_down_p &p) = 0;
    // base products of the LK box of a level, kept under prod_slot
    virtual bool products(int base, int prod_slot, const a84_tile_p &p) = 0;
    virtual bool l1(int base, int alt, const a84_tile_p &p, const Field &init, Field &out) = 0;
    virtual bool lk(int base, int alt, int prod_slot, const a84_tile_p &p, int iters, Field &f) = 0;
    virtual bool up(int base, int alt, const a84_up_p &p, const Field &coarse, Field &out) = 0;
};

std::unique_ptr<Backend> make_cpu_backend(int num_threads);

// The per-frame flow-grid offset (gray px) of the frame at position i >= 1 (0 for i <= 0): RCam 8.4's own offset
// tables (step = the flow-grid step, 8 gray px).
void grid_offset(int i, int step, int &ox, int &oy);

// RCam 8.4's merge tile layout of a gray_w x gray_h view (make_tile_layout(gray, 16, 8)): the flow texture is tw x th
// texels, the aligner's origin is quad (-ox, -oy) (RCam hands AlignBurst raw x0 = -2 ox).
struct Layout {
    int ox = 0, oy = 0, tw = 0, th = 0;
};
Layout tile_layout(int gray_w, int gray_h);

// a frame's own sensor values (W x H Bayer, row stride W)
struct Sensor {
    const uint16_t *px = nullptr;
    int w = 0, h = 0;
};

class Aligner {
public:
    // Builds the base (reference) pyramid on RCam 8.4's layout of the frame. white: the sensor white level; black_site:
    // the black level of the four CFA sites (2 * row + col); tile_size: RCam's alignment tile (16 / 32 / 64 gray px).
    static std::unique_ptr<Aligner> create(const Sensor &ref, int white, const float black_site[4], int tile_size,
                                           int num_threads, std::string *why);
    ~Aligner();
    // Aligns one comparison frame. gain: RCam's exposure normalisation of the frame (X_base / X_frame); grid_x / grid_y:
    // its per-frame grid offset (gray px, grid_offset()). tex: the flow texture (layout().tw x th RGBA16F bits: xy in
    // texture units 1 / gray width / height, z = the 3x3 extent of the median field). Not thread-safe (one frame at a
    // time: the alt planes are reused).
    bool align(const Sensor &comp, float gain, int grid_x, int grid_y, std::vector<uint16_t> &tex, std::string *why);
    const Layout &layout() const;
    int tile_size() const;
    const char *backend_name() const;
    // RCam's flow (gray px) on its own 8 px grid of the last align(), after its final median (tests / diagnostics)
    const Field &last_field() const { return last_; }

private:
    struct Plan;
    Aligner();
    std::unique_ptr<Backend> be_;
    std::unique_ptr<Plan> plan_;
    Field last_;
};

}  // namespace rcam84a
}  // namespace hhsr
