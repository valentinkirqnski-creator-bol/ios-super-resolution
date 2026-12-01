// Port of Downloads/wronskietal alignment/ -- see wr_align.h. The per-pixel / per-tile arithmetic is
// wr_align_shared.h, shared with the Metal kernels (WronskiKernels.metal).
#include "wr_align.h"

#include <stdexcept>

#include "wr_align_shared.h"

namespace wr {

// downsample_generator.cpp: repeated [1,2,1]/4 halving, clamped at every level.
Plane downsample(const Plane& image, int factor) {
    if (factor <= 0 || (factor & (factor - 1)) != 0) throw std::invalid_argument("scale_factor must be a power of 2");
    if (factor == 1) return image;
    Plane prev = image;
    for (int remaining = factor; remaining > 1; remaining >>= 1) {
        const int W = prev.w, H = prev.h;
        Plane st(W / 2 + W % 2, H / 2 + H % 2);
        parallel_for(st.h, [&](int y) {
            for (int x = 0; x < st.w; ++x) st.at(x, y) = wr_halve(prev.d.data(), W, H, x, y);
        });
        prev = std::move(st);
    }
    return prev;
}

// gradients.cpp
void precompute_reference(PyramidLevel& L, int ts) {
    const Plane& im = L.image;
    const int W = im.w, H = im.h;
    if (W < ts || H < ts) throw std::invalid_argument("image must contain at least one complete tile");
    L.gx = Plane(W, H);
    L.gy = Plane(W, H);
    parallel_for(H, [&](int y) {
        for (int x = 0; x < W; ++x) {
            const WrF2 g = wr_grad(im.d.data(), W, H, x, y);
            L.gx.at(x, y) = g.x;
            L.gy.at(x, y) = g.y;
        }
    });
    const int tx = W / ts, ty = H / ts;
    L.sxx = Plane(tx, ty);
    L.sxy = Plane(tx, ty);
    L.syy = Plane(tx, ty);
    parallel_for(ty, [&](int j) {
        for (int i = 0; i < tx; ++i) {
            const WrV4 t = wr_tile_tensor(L.gx.d.data(), L.gy.d.data(), W, ts, i, j);
            L.sxx.at(i, j) = t.x;
            L.sxy.at(i, j) = t.y;
            L.syy.at(i, j) = t.z;
        }
    });
}

static Pyramid build(const Plane& grey, const AlignOptions& opt, bool ref) {
    const size_t levels = opt.scale_factors.size() + 1;
    if (opt.tile_sizes.size() != levels || opt.search_radii.size() != levels || opt.norm.size() != levels)
        throw std::invalid_argument("tile_sizes, search_radii and norm need len(scale_factors) + 1 entries");
    Pyramid p;
    p.is_reference = ref;
    p.opt = opt;
    Plane cur = grey;
    for (size_t i = 0; i < levels; ++i) {
        if (i > 0) cur = downsample(cur, opt.scale_factors[i - 1]);
        PyramidLevel L;
        L.image = cur;
        if (ref) precompute_reference(L, opt.tile_sizes[i]);
        p.levels.push_back(std::move(L));
    }
    return p;
}

Pyramid build_reference_pyramid(const Plane& g, const AlignOptions& o) { return build(g, o, true); }
Pyramid build_moving_pyramid(const Plane& g, const AlignOptions& o) { return build(g, o, false); }

// block_matching.cpp
Flow block_matching(const Plane& ref, const Plane& mov, const Flow& init, int ts, int radius, Norm norm) {
    const int cols = ref.w / ts, rows = ref.h / ts;
    if (init.tiles_x() != cols || init.tiles_y() != rows) throw std::invalid_argument("initial flow grid mismatch");
    if (mov.w != ref.w || mov.h != ref.h) throw std::invalid_argument("level size mismatch");
    Flow out(cols, rows, ts, ts);
    parallel_for(rows, [&](int ty) {
        for (int tx = 0; tx < cols; ++tx) {
            const WrF2 f = wr_bm_tile(ref.d.data(), mov.d.data(), ref.w, ref.h, tx, ty, ts, radius,
                                      norm == Norm::L2 ? 1 : 0, init.dx.at(tx, ty), init.dy.at(tx, ty));
            out.dx.at(tx, ty) = f.x;
            out.dy.at(tx, ty) = f.y;
        }
    });
    return out;
}

// ica.cpp (one iteration per call of the generated routine; routines.cpp iterates)
Flow ica(const PyramidLevel& R, const Plane& mov, const Flow& init, int iterations) {
    const int ts = init.tile_size;
    const Plane& ref = R.image;
    const int cols = ref.w / ts, rows = ref.h / ts;
    Flow cur = init;
    for (int it = 0; it < iterations; ++it) {
        Flow nxt(cols, rows, ts, ts);
        parallel_for(rows, [&](int ty) {
            for (int tx = 0; tx < cols; ++tx) {
                const WrF2 f = wr_ica_tile(ref.d.data(), R.gx.d.data(), R.gy.d.data(), mov.d.data(), ref.w, ref.h, tx, ty,
                                           ts, R.sxx.at(tx, ty), R.sxy.at(tx, ty), R.syy.at(tx, ty), cur.dx.at(tx, ty),
                                           cur.dy.at(tx, ty));
                nxt.dx.at(tx, ty) = f.x;
                nxt.dy.at(tx, ty) = f.y;
            }
        });
        cur = std::move(nxt);
    }
    return cur;
}

// flow_transfer.cpp
Flow transfer_flow(const Flow& src, const Plane& ref, const Plane& mov, int ts, int stride, float ratio,
                   float flow_scale, float offx, float offy) {
    const int cols = (ref.w - ts) / stride + 1, rows = (ref.h - ts) / stride + 1;
    Flow out(cols, rows, ts, stride);
    const float spacing = ratio * (float)stride;
    parallel_for(rows, [&](int ty) {
        for (int tx = 0; tx < cols; ++tx) {
            const WrF2 f = wr_transfer_tile(src.dx.d.data(), src.dy.d.data(), src.tiles_x(), src.tiles_y(), ref.d.data(),
                                            mov.d.data(), ref.w, ref.h, tx, ty, ts, stride, spacing, flow_scale, offx, offy);
            out.dx.at(tx, ty) = f.x;
            out.dy.at(tx, ty) = f.y;
        }
    });
    return out;
}

Flow median_filter(const Flow& s) {
    Flow out(s.tiles_x(), s.tiles_y(), s.tile_size, s.stride);
    const int W = s.tiles_x(), H = s.tiles_y();
    for (int y = 0; y < H; ++y)
        for (int x = 0; x < W; ++x) {
            out.dx.at(x, y) = wr_median9(s.dx.d.data(), W, H, x, y, 1.0f);
            out.dy.at(x, y) = wr_median9(s.dy.d.data(), W, H, x, y, 1.0f);
        }
    return out;
}

// alignment.cpp align(): the level-to-level transfer geometry
TransferGeom transfer_geometry(const AlignOptions& opt, size_t target, int src_tile, int src_stride) {
    TransferGeom g;
    const int tts = opt.tile_sizes[target];
    g.tile = tts;
    g.stride = tts;
    const float pixel_scale = (float)opt.scale_factors[target];
    g.ratio = pixel_scale * src_stride / g.stride;
    const float source_center_px = src_tile * pixel_scale / 2.0f;
    const float target_center_px = tts / 2.0f;
    g.offset = source_center_px - target_center_px;
    g.flow_scale = pixel_scale;
    return g;
}

TransferGeom final_transfer_geometry(int src_tile, int src_stride) {
    TransferGeom g;
    g.tile = 16;
    g.stride = 8;
    g.ratio = (float)src_stride / g.stride;
    g.offset = src_tile / 2.0f - g.tile / 2.0f;
    g.flow_scale = 1.0f;
    return g;
}

// alignment.cpp align()
Flow align(const Pyramid& A, const Pyramid& B) {
    if (!A.is_reference || B.is_reference) throw std::invalid_argument("expected reference and moving pyramids");
    const size_t coarsest = A.levels.size() - 1;
    const Plane& cim = A.levels[coarsest].image;
    const int tile = A.opt.tile_sizes[coarsest];
    const int tx = cim.w / tile, ty = cim.h / tile;
    if (tx == 0 || ty == 0) throw std::invalid_argument("coarsest image must contain at least one complete tile");
    Flow flow(tx, ty, tile, tile);
    for (size_t level = coarsest;; --level) {
        const PyramidLevel& ref = A.levels[level];
        const PyramidLevel& mov = B.levels[level];
        const int cts = A.opt.tile_sizes[level];
        flow = block_matching(ref.image, mov.image, flow, cts, A.opt.search_radii[level], A.opt.norm[level]);
        if (A.opt.ica_iterations > 0) flow = ica(ref, mov.image, flow, A.opt.ica_iterations);
        if (level == 0) break;
        const size_t target = level - 1;
        const TransferGeom g = transfer_geometry(A.opt, target, flow.tile_size, flow.stride);
        flow = transfer_flow(flow, A.levels[target].image, B.levels[target].image, g.tile, g.stride, g.ratio,
                             g.flow_scale, g.offset, g.offset);
    }
    const TransferGeom g = final_transfer_geometry(flow.tile_size, flow.stride);
    flow = transfer_flow(flow, A.levels[0].image, B.levels[0].image, g.tile, g.stride, g.ratio, g.flow_scale, g.offset,
                         g.offset);
    return median_filter(flow);
}

}  // namespace wr
