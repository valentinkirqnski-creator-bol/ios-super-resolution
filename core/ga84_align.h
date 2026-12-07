// ga84_align.h - "SABRE replica alignment" (Config::ga84_align_enabled): the burst alignment of the FuzeFrame GCam
// 8.4 SABRE replica (our own clean-room reimplementation of Google Camera 8.4.167's tile aligner: per-level L1 search
// + Lucas-Kanade, candidate upsampling between levels, GCam's final 3x3 median) in place of this app's align().
//
// The replica's aligner with no per-frame grid jitter: its flow grid (8 gray px = 16 raw px) is this app's raw tile
// grid, so tile (tx, ty) of the returned FlowField is the replica's texel (tx, ty). Inputs are this app's normalised
// Bayer frames (the comparison frame already exposure-matched by the loader); the sensor values are rebuilt from them.
// Runs on the GPU on Apple (Metal backend in metal_gpu.mm, kernels ga84_* in HHSRKernels.metal, reading the frame's
// resident plane), else on the CPU; both run the per-tile functions of ga84_shared.h.
#pragma once
#include <memory>
#include <string>
#include <vector>

#include "ga84_shared.h"
#include "types.h"

namespace hhsr {
namespace ga84 {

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
    ga_geom geom() const { return ga_geom{x0, y0, w, h}; }
};

// Where the per-level work runs. Planes are int16 images kept by the backend under a slot number; base and alt planes
// of one level share its geometry. Every call completes before it returns (fields come back to the host).
class Backend {
public:
    virtual ~Backend() {}
    virtual const char *name() const = 0;
    // gray plane from a normalised Bayer frame (host pixels, or -- GPU -- the active frame's resident plane when the
    // host Image holds no pixels)
    virtual bool gray(int slot, const Image &raw, const ga_gray_p &p) = 0;
    virtual bool down(int dst, int src, const ga_down_p &p) = 0;
    // base products of the LK box of a level, kept under prod_slot
    virtual bool products(int base, int prod_slot, const ga_tile_p &p) = 0;
    virtual bool l1(int base, int alt, const ga_tile_p &p, const Field &init, Field &out) = 0;
    virtual bool lk(int base, int alt, int prod_slot, const ga_tile_p &p, int iters, Field &f) = 0;
    virtual bool up(int base, int alt, const ga_up_p &p, const Field &coarse, Field &out) = 0;
};

std::unique_ptr<Backend> make_cpu_backend(int num_threads);

// The per-frame flow-grid offset (gray px) of the comparison frame at position i >= 1 (0 for i <= 0): GCam 8.4's own
// offset tables, exactly as the replica uses them (step = the flow-grid step, 8 gray px).
void grid_offset(int i, int step, int &ox, int &oy);
#ifdef __APPLE__
std::unique_ptr<Backend> make_metal_backend();   // metal_gpu.mm; nullptr when Metal is unavailable
#endif

// The replica's AlignBurst setup ("SABRE Alignment and Flow"): the absolute gray coordinate of the frame's quad (0, 0)
// (the replica hands AlignBurst raw x0 = -2 x its MergeRaw tile layout's ox, so gx0 = -ox) and the flow-grid size (the
// layout's tw x th). replica_flow: align() returns the replica's flow texture (ConvertAlignment: second 3x3 median, xy in
// texture units, z = 3x3 extent, fp16 truncated) on that grid, decoded to raw px for this app's merge
// (FlowField::sabre_tex carries the texture itself for the robustness). Defaults: origin 0, ceil(gray / 8) grid.
struct Geometry {
    int gx0 = 0, gy0 = 0;
    int out_w = 0, out_h = 0;
    bool replica_flow = false;
};
// The replica's MergeRaw tile layout for a gray_w x gray_h view (cpu/shot84.cpp make_tile_layout, merge tile 16, stride 8).
Geometry replica_geometry(int gray_w, int gray_h);

class Aligner {
public:
    // Builds the base (reference) pyramid. ref: the reference frame, host pixels (its sensor values: Image::dn when the
    // loader kept them, else rebuilt from the normalised plane). tile_size: GCam's alignment tile (16 / 32 / 64; GCam
    // picks it from an SNR curve, 16 for daylight). prefer_gpu: Metal backend when available.
    static std::unique_ptr<Aligner> create(const Image &ref, const Config &cfg, int tile_size, bool prefer_gpu,
                                           std::string *why, const Geometry &geo = Geometry());
    ~Aligner();
    // Aligns one comparison frame (host pixels, or header-only on the GPU path with the frame resident) and returns
    // the flow on this app's raw tile grid (raw_tile px tiles, ceil(W / raw_tile) x ceil(H / raw_tile)), in raw px.
    // grid_x / grid_y: GCam's per-frame flow-grid offset (gray px; 0 = none). With an offset the returned FlowField
    // carries it (tile_off_x / y = 2 * offset) and needs raw_tile == 16.
    // gain: the replica's RawImage exposure normalisation of this frame (X_base / X_frame) for its gray; applied only
    // with the frame's own sensor values (Image::dn): the normalised plane is already exposure-matched by the loader.
    FlowField align(const Image &comp, int raw_tile, std::string *why, int grid_x = 0, int grid_y = 0, float gain = 1.0f);
    const char *backend_name() const;
    // GCam's flow (gray px) on its own 8 px grid of the last align(), after its final median (tests / diagnostics)
    const Field &last_gcam_field() const { return last_; }

private:
    struct Plan;
    Aligner();
    std::unique_ptr<Backend> be_;
    std::unique_ptr<Plan> plan_;
    Field last_;
};

}  // namespace ga84
}  // namespace hhsr
