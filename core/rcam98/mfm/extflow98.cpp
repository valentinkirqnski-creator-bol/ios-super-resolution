// extflow98.cpp - see extflow98.h
#include "extflow98.h"

#include <algorithm>
#include <cmath>

#include "cpu/align98.h"

namespace mfm98 {

bool bayer_planes98(const RawFrame &f, const uint16_t *px, int W, int H, int x0, int y0, std::vector<float> &planes,
                    std::string *why) {
    const int PW = W / 2, PH = H / 2;
    if (PW <= 0 || PH <= 0 || !px) { if (why) *why = "empty frame"; return false; }
    // plane index of each view CFA site (row-major 2 x 2): R 0, first green 1, second green 2, B 3
    int plane[2][2], nr = 0, ng = 0, nb = 0;
    for (int dy = 0; dy < 2; ++dy)
        for (int dx = 0; dx < 2; ++dx) {
            const int c = f.cfa[(dy + y0) & 1][(dx + x0) & 1];
            plane[dy][dx] = c == 0 ? (nr++, 0) : c == 2 ? (nb++, 3) : (ng++ == 0 ? 1 : 2);
        }
    if (nr != 1 || ng != 2 || nb != 1) { if (why) *why = "the CFA is not one red, two greens and one blue"; return false; }
    planes.assign((size_t)4 * PW * PH, 0.0f);
    for (int dy = 0; dy < 2; ++dy)
        for (int dx = 0; dx < 2; ++dx) {
            const int site = ((dy + y0) & 1) * 2 + ((dx + x0) & 1);
            const float bl = f.black[site], den = (float)f.white - bl;
            if (!(den > 0.0f)) { if (why) *why = "white level not above the black level"; return false; }
            float *o = &planes[(size_t)plane[dy][dx] * PW * PH];
            for (int y = 0; y < PH; ++y) {
                const uint16_t *r = px + (size_t)(2 * y + dy) * W + dx;
                for (int x = 0; x < PW; ++x) o[(size_t)y * PW + x] = std::min(1.0f, std::max(0.0f, ((float)r[2 * x] - bl) / den));
            }
        }
    return true;
}

std::vector<uint16_t> dense_flow_texture98(const float *dxdy, int GW, int GH, int S) {
    const size_t n = (size_t)GW * GH;
    std::vector<float> fx(n), fy(n);
    const float sx = 1.0f / (float)GW, sy = 1.0f / (float)GH;
    for (size_t i = 0; i < n; ++i) { fx[i] = dxdy[2 * i] * sx; fy[i] = dxdy[2 * i + 1] * sy; }
    std::vector<uint16_t> tex(n * 4);
    for (int y = 0; y < GH; ++y)
        for (int x = 0; x < GW; ++x) {
            float lox = 1e30f, hix = -1e30f, loy = 1e30f, hiy = -1e30f;
            for (int a = -1; a <= 1; ++a)
                for (int b = -1; b <= 1; ++b) {
                    const int yy = std::min(GH - 1, std::max(0, y + a * S)), xx = std::min(GW - 1, std::max(0, x + b * S));
                    const size_t j = (size_t)yy * GW + xx;
                    lox = std::min(lox, fx[j]); hix = std::max(hix, fx[j]);
                    loy = std::min(loy, fy[j]); hiy = std::max(hiy, fy[j]);
                }
            const float ex = hix - lox, ey = hiy - loy;
            const size_t i = (size_t)y * GW + x;
            uint16_t *t = &tex[i * 4];
            t[0] = rcam98::float_to_half_trunc(fx[i]);
            t[1] = rcam98::float_to_half_trunc(fy[i]);
            t[2] = rcam98::float_to_half_trunc(std::sqrt(ex * ex + ey * ey));
            t[3] = 0;
        }
    return tex;
}

namespace {

class TiledPlaneFlow98 final : public DenseFlowSource98 {
public:
    TiledPlaneFlow98(std::shared_ptr<FlowTileRunner98> r, std::string n) : run_(std::move(r)), name_(std::move(n)) {}
    const char *name() const override { return name_.c_str(); }
    bool init(const RawFrame &base, const uint16_t *px, int W, int H, int x0, int y0, std::string *why) override {
        if (!run_) { if (why) *why = "no flow model"; return false; }
        T_ = run_->in_size(); C_ = run_->out_size();
        if (C_ <= 0 || T_ < C_ || (T_ - C_) % 2) { if (why) *why = "model tile sizes " + std::to_string(T_) + " / " + std::to_string(C_); return false; }
        x0_ = x0; y0_ = y0;
        PW_ = W / 2; PH_ = H / 2;
        return bayer_planes98(base, px, W, H, x0, y0, base_, why);
    }
    bool flow(int, const RawFrame &f, const uint16_t *px, int W, int H, float *dxdy, int GW, int GH, std::string *why) override {
        if (GW != PW_ || GH != PH_ || W / 2 != PW_ || H / 2 != PH_) { if (why) *why = "frame size differs from the base frame"; return false; }
        std::vector<float> fr;
        if (!bayer_planes98(f, px, W, H, x0_, y0_, fr, why)) return false;
        const int T = T_, C = C_, P = (T - C) / 2;
        std::vector<float> ib((size_t)4 * T * T), im((size_t)4 * T * T), off((size_t)2 * C * C);
        for (int ty = 0; ty < GH; ty += C)
            for (int tx = 0; tx < GW; tx += C) {
                // tile input: plane rows ty - P ... ty - P + T - 1 (edge pixels repeated outside the frame)
                for (int c = 0; c < 4; ++c)
                    for (int y = 0; y < T; ++y) {
                        const int sy = std::min(GH - 1, std::max(0, ty - P + y));
                        const float *rf = &fr[((size_t)c * GH + sy) * GW], *rb = &base_[((size_t)c * GH + sy) * GW];
                        float *of = &ib[((size_t)c * T + y) * T], *ob = &im[((size_t)c * T + y) * T];
                        for (int x = 0; x < T; ++x) {
                            const int sx = std::min(GW - 1, std::max(0, tx - P + x));
                            of[x] = rf[sx];
                            ob[x] = rb[sx];
                        }
                    }
                if (!run_->run(ib.data(), im.data(), off.data(), why)) return false;
                const int hh = std::min(C, GH - ty), ww = std::min(C, GW - tx);
                for (int y = 0; y < hh; ++y)
                    for (int x = 0; x < ww; ++x) {
                        const size_t o = (size_t)(ty + y) * GW + (tx + x);
                        dxdy[2 * o] = off[(size_t)y * C + x];
                        dxdy[2 * o + 1] = off[(size_t)C * C + (size_t)y * C + x];
                    }
            }
        return true;
    }

private:
    std::shared_ptr<FlowTileRunner98> run_;
    std::string name_;
    std::vector<float> base_;
    int T_ = 0, C_ = 0, PW_ = 0, PH_ = 0, x0_ = 0, y0_ = 0;
};

}  // namespace

std::shared_ptr<DenseFlowSource98> make_tiled_plane_flow98(std::shared_ptr<FlowTileRunner98> runner, const std::string &name) {
    return std::make_shared<TiledPlaneFlow98>(std::move(runner), name);
}

}  // namespace mfm98
