// Texture storage of the MSL shim (tools/wronski/msl_shim/metal_stdlib): row-major floats, nc = 1
// (r32Float) or 4 (rgba32Float) channels per texel.
#pragma once
#include <cstddef>
#include <vector>

namespace mshim {

struct TexStore {
    int w = 0, h = 0, nc = 1;
    float* d = nullptr;
    std::vector<float> own;
    void alloc(int w_, int h_, int nc_, float v = 0.f) {
        w = w_; h = h_; nc = nc_;
        own.assign((size_t)w_ * h_ * nc_, v);
        d = own.data();
    }
};

}  // namespace mshim
