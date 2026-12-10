// FRONT stages: integer helpers and windowed images for the pyramid denoisers (our own code).
#pragma once
#include "f84_front_common.h"

namespace f84 {
namespace fr {

inline int16_t rhadd(int16_t a, int16_t b) { return (int16_t)(((int32_t)a + b + 1) >> 1); }
inline int16_t sqadd16(int16_t a, int16_t b) { return sat16((int32_t)a + b); }
inline int16_t sqsub16(int16_t a, int16_t b) { return sat16((int32_t)a - b); }
inline int32_t sqadd32(int32_t a, int32_t b) {
    const int64_t s = (int64_t)a + b;
    return (int32_t)std::max<int64_t>(INT32_MIN, std::min<int64_t>(INT32_MAX, s));
}

// An image on an explicit coordinate window [x0, x0+w) x [y0, y0+h): intermediate pyramid levels are evaluated
// wherever the next stage needs them (Halide's infinite domains); only pipeline inputs are edge-clamped.
struct Grid {
    int x0 = 0, y0 = 0, w = 0, h = 0;
    std::vector<int16_t> d;
    Grid() {}
    Grid(int x0_, int y0_, int w_, int h_) : x0(x0_), y0(y0_), w(w_), h(h_), d((size_t)w_ * h_) {}
    int16_t& ref(int x, int y) { return d[(size_t)(y - y0) * w + (x - x0)]; }
    int16_t at(int x, int y) const { return d[(size_t)(y - y0) * w + (x - x0)]; }
};

inline Grid clamp_window(const int16_t* in, int W, int H, int x0, int y0, int w, int h, int row_stride = -1) {
    if (row_stride < 0) row_stride = W;
    Grid g(x0, y0, w, h);
    for (int y = y0; y < y0 + h; ++y)
        for (int x = x0; x < x0 + w; ++x)
            g.ref(x, y) = in[(size_t)std::min(std::max(y, 0), H - 1) * row_stride + std::min(std::max(x, 0), W - 1)];
    return g;
}

// 2x down: rows first, rhadd(rhadd(r[2y-1], r[2y+1]), r[2y]), then columns the same way
inline Grid down2(const Grid& in, int x0, int y0, int w, int h) {
    Grid rows(in.x0, y0, in.w, h);
    for (int y = y0; y < y0 + h; ++y)
        for (int x = in.x0; x < in.x0 + in.w; ++x)
            rows.ref(x, y) = rhadd(rhadd(in.at(x, 2 * y - 1), in.at(x, 2 * y + 1)), in.at(x, 2 * y));
    Grid out(x0, y0, w, h);
    for (int y = y0; y < y0 + h; ++y)
        for (int x = x0; x < x0 + w; ++x)
            out.ref(x, y) = rhadd(rhadd(rows.at(2 * x - 1, y), rows.at(2 * x + 1, y)), rows.at(2 * x, y));
    return out;
}

inline int16_t hadd(int16_t a, int16_t b) { return (int16_t)(((int32_t)a + b) >> 1); }

// 2x down (8.4 chroma pyramid): rows rhadd(hadd(r[2y-1], r[2y+1]), r[2y]); columns hadd(rhadd(c[2x-1], c[2x+1]), c[2x])
inline Grid down2_84(const Grid& in, int x0, int y0, int w, int h) {
    Grid rows(in.x0, y0, in.w, h);
    for (int y = y0; y < y0 + h; ++y)
        for (int x = in.x0; x < in.x0 + in.w; ++x)
            rows.ref(x, y) = rhadd(hadd(in.at(x, 2 * y - 1), in.at(x, 2 * y + 1)), in.at(x, 2 * y));
    Grid out(x0, y0, w, h);
    for (int y = y0; y < y0 + h; ++y)
        for (int x = x0; x < x0 + w; ++x)
            out.ref(x, y) = hadd(rhadd(rows.at(2 * x - 1, y), rows.at(2 * x + 1, y)), rows.at(2 * x, y));
    return out;
}

// fine + tent-up(cf - co) (8.4): the coarse difference D is upsampled with weights 9/3/3/1 built from halving adds:
// A = D(i, j) (i = x >> 1), B / C = horizontal / vertical neighbour on the side of x / y (i-1 for even x, i+1 for
// odd), E = diagonal; v = hadd(A, rhadd(rhadd(B, C), rhadd(hadd(B, C), rhadd(A, E)))).
inline Grid add_up_tent(const Grid& fine, const Grid& cf, const Grid& co) {
    Grid out(fine.x0, fine.y0, fine.w, fine.h);
    auto D = [&](int i, int j) { return sqsub16(cf.at(i, j), co.at(i, j)); };
    for (int y = fine.y0; y < fine.y0 + fine.h; ++y)
        for (int x = fine.x0; x < fine.x0 + fine.w; ++x) {
            const int j = y >> 1, i = x >> 1;
            const int xn = (x & 1) ? i + 1 : i - 1, yn = (y & 1) ? j + 1 : j - 1;
            const int16_t A = D(i, j), B = D(xn, j), C = D(i, yn), E = D(xn, yn);
            const int16_t v = hadd(A, rhadd(rhadd(B, C), rhadd(hadd(B, C), rhadd(A, E))));
            out.ref(x, y) = sqadd16(fine.at(x, y), v);
        }
    return out;
}

// fine + up(cf - co) on fine's window (saturating)
inline Grid add_up(const Grid& fine, const Grid& cf, const Grid& co) {
    Grid out(fine.x0, fine.y0, fine.w, fine.h);
    auto D = [&](int i, int j) { return sqsub16(cf.at(i, j), co.at(i, j)); };
    for (int y = fine.y0; y < fine.y0 + fine.h; ++y)
        for (int x = fine.x0; x < fine.x0 + fine.w; ++x) {
            const int j = y >> 1, i = x >> 1;
            int16_t v;
            if (!(y & 1)) v = (x & 1) ? rhadd(D(i, j), D(i + 1, j)) : D(i, j);
            else if (!(x & 1)) v = rhadd(D(i, j), D(i, j + 1));
            else v = rhadd(rhadd(D(i, j), D(i + 1, j)), rhadd(D(i, j + 1), D(i + 1, j + 1)));
            out.ref(x, y) = sqadd16(fine.at(x, y), v);
        }
    return out;
}

}  // namespace fr
}  // namespace f84
