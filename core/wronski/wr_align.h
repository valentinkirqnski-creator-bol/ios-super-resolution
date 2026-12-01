// Alignment: port of Downloads/wronskietal alignment/ (alignment.cpp, routines.cpp and the
// Halide generators downsample_generator.cpp, gradients.cpp, block_matching.cpp, ica.cpp,
// flow_transfer.cpp, flow_median.cpp). Same arithmetic, same reduction order (every RDom is
// summed serially, pixel x fastest), repeat-edge boundaries, Halide round = half to even.
#pragma once

#include "wr_common.h"

namespace wr {

enum class Norm { L1, L2 };

// Per-tile displacement in current-level pixels; dx/dy are (tiles_x, tiles_y) planes.
struct Flow {
    Plane dx, dy;
    int tile_size = 0, stride = 0;
    Flow() = default;
    Flow(int tx, int ty, int tile, int st) : dx(tx, ty), dy(tx, ty), tile_size(tile), stride(st) {}
    int tiles_x() const { return dx.w; }
    int tiles_y() const { return dx.h; }
};

struct PyramidLevel {
    Plane image;
    // Reference only: gx, gy (full level), sum_gxx, sum_gxy, sum_gyy (per complete tile).
    Plane gx, gy, sxx, sxy, syy;
};

struct AlignOptions {
    std::vector<int> scale_factors;   // finest to coarsest
    std::vector<int> tile_sizes;      // len(scale_factors) + 1
    std::vector<int> search_radii;
    std::vector<Norm> norm;
    int ica_iterations = 3;
};

struct Pyramid {
    bool is_reference = false;
    AlignOptions opt;
    std::vector<PyramidLevel> levels;
};

Plane downsample(const Plane& image, int scale_factor);
Pyramid build_reference_pyramid(const Plane& grey, const AlignOptions& opt);
Pyramid build_moving_pyramid(const Plane& grey, const AlignOptions& opt);
// Full-resolution flow on complete 16x16 tiles with stride 8, 3x3-median filtered.
Flow align(const Pyramid& reference, const Pyramid& moving);

// Individual routines (exposed for parity tests).
void precompute_reference(PyramidLevel& level, int tile_size);
Flow block_matching(const Plane& ref, const Plane& mov, const Flow& initial, int tile_size,
                    int search_radius, Norm norm);
Flow ica(const PyramidLevel& ref, const Plane& mov, const Flow& initial, int iterations);
Flow transfer_flow(const Flow& source, const Plane& ref, const Plane& mov, int target_tile_size,
                   int target_stride, float grid_scale_ratio, float flow_scale, float offset_x_px,
                   float offset_y_px);
Flow median_filter(const Flow& source);

// align()'s flow transfer from a (src_tile, src_stride) grid at level target + 1 to level `target`, and
// the final transfer to the 16 px / stride 8 grid at level 0 (shared with the GPU orchestration).
struct TransferGeom {
    int tile = 0, stride = 0;
    float ratio = 1.f, flow_scale = 1.f, offset = 0.f;
};
TransferGeom transfer_geometry(const AlignOptions& opt, size_t target, int src_tile, int src_stride);
TransferGeom final_transfer_geometry(int src_tile, int src_stride);

}  // namespace wr
