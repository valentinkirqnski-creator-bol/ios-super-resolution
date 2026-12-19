// extflow.cpp - see extflow.h
#include "extflow.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>

#include "../global_homography.h"
#include "../parallel.h"

namespace extflow {

namespace {
double now_ms() {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count();
}
}  // namespace

bool bayer_planes(const Mosaic &m, std::vector<float> &planes, std::string *why) {
    const int PW = m.W / 2, PH = m.H / 2;
    if (PW <= 0 || PH <= 0 || !m.px) { if (why) *why = "empty frame"; return false; }
    // plane index of each CFA site (row-major 2 x 2): R 0, first green 1, second green 2, B 3
    int plane[2][2], nr = 0, ng = 0, nb = 0;
    for (int dy = 0; dy < 2; ++dy)
        for (int dx = 0; dx < 2; ++dx) {
            const int c = m.cfa[dy][dx];
            plane[dy][dx] = c == 0 ? (nr++, 0) : c == 2 ? (nb++, 3) : (ng++ == 0 ? 1 : 2);
        }
    if (nr != 1 || ng != 2 || nb != 1) { if (why) *why = "the CFA is not one red, two greens and one blue"; return false; }
    planes.assign((size_t)4 * PW * PH, 0.0f);
    const float gain = m.gain;
    for (int dy = 0; dy < 2; ++dy)
        for (int dx = 0; dx < 2; ++dx) {
            const float bl = m.black[dy * 2 + dx], den = m.white - bl;
            if (!(den > 0.0f)) { if (why) *why = "white level not above the black level"; return false; }
            float *o = &planes[(size_t)plane[dy][dx] * PW * PH];
            hhsr::parallel_rows(PH, 0, [&](int y) {
                const uint16_t *r = m.px + (size_t)(2 * y + dy) * m.W + dx;
                float *orow = o + (size_t)y * PW;
                if (gain == 1.0f) {
                    for (int x = 0; x < PW; ++x) orow[x] = std::min(1.0f, std::max(0.0f, ((float)r[2 * x] - bl) / den));
                } else {
                    for (int x = 0; x < PW; ++x)
                        orow[x] = std::min(1.0f, std::max(0.0f, ((float)r[2 * x] - bl) / den * gain));
                }
            });
        }
    return true;
}

uint16_t float_to_half(float f) {
    uint32_t x;
    std::memcpy(&x, &f, 4);
    const uint32_t sign = (x >> 16) & 0x8000u;
    const uint32_t ax = x & 0x7fffffffu;
    if (ax >= 0x7f800000u) return (uint16_t)(sign | 0x7c00u | (ax > 0x7f800000u ? 0x200u : 0));   // inf / nan
    if (ax >= 0x477ff000u) return (uint16_t)(sign | 0x7c00u);                                     // overflow -> inf
    if (ax < 0x38800000u) {   // subnormal half (or zero)
        if (ax < 0x33000000u) return (uint16_t)sign;
        const uint32_t e = ax >> 23, mnt = (ax & 0x7fffffu) | 0x800000u;
        const uint32_t shift = 126 - e;
        uint32_t h = mnt >> shift;
        const uint32_t rem = mnt & ((1u << shift) - 1), half = 1u << (shift - 1);
        if (rem > half || (rem == half && (h & 1u))) ++h;
        return (uint16_t)(sign | h);
    }
    uint32_t h = ((ax - 0x38000000u) >> 13);
    const uint32_t rem = ax & 0x1fffu;
    if (rem > 0x1000u || (rem == 0x1000u && (h & 1u))) ++h;
    return (uint16_t)(sign | h);
}

float half_to_float(uint16_t h) {
    const uint32_t sign = (uint32_t)(h & 0x8000u) << 16;
    uint32_t e = (h >> 10) & 0x1fu, mnt = h & 0x3ffu, x;
    if (e == 0) {
        if (mnt == 0) x = sign;
        else {
            e = 113;
            while (!(mnt & 0x400u)) { mnt <<= 1; --e; }
            x = sign | (e << 23) | ((mnt & 0x3ffu) << 13);
        }
    } else if (e == 31) x = sign | 0x7f800000u | (mnt << 13);
    else x = sign | ((e + 112) << 23) | (mnt << 13);
    float f;
    std::memcpy(&f, &x, 4);
    return f;
}

namespace {

// Catmull-Rom weights of the four samples at offsets -1, 0, 1, 2 for a fraction t
inline void cubic_w(float t, float w[4]) {
    const float t2 = t * t, t3 = t2 * t;
    w[0] = 0.5f * (-t3 + 2.0f * t2 - t);
    w[1] = 0.5f * (3.0f * t3 - 5.0f * t2 + 2.0f);
    w[2] = 0.5f * (-3.0f * t3 + 4.0f * t2 + t);
    w[3] = 0.5f * (t3 - t2);
}

// out(q) = src(H q) per plane, cubic, edge pixels repeated outside the frame
void warp_planes(const std::vector<float> &src, int PW, int PH, const float H[9], std::vector<float> &out) {
    out.assign(src.size(), 0.0f);
    const size_t np = (size_t)PW * PH;
    hhsr::parallel_rows(PH, 0, [&](int y) {
        for (int x = 0; x < PW; ++x) {
            float sx, sy;
            hhsr::apply_homography(H, (float)x, (float)y, sx, sy);
            if (!std::isfinite(sx) || !std::isfinite(sy)) { sx = (float)x; sy = (float)y; }
            sx = std::min((float)PW + 2.0f, std::max(-3.0f, sx));
            sy = std::min((float)PH + 2.0f, std::max(-3.0f, sy));
            const int x0 = (int)std::floor(sx), y0 = (int)std::floor(sy);
            float wx[4], wy[4];
            cubic_w(sx - (float)x0, wx);
            cubic_w(sy - (float)y0, wy);
            int xi[4], yi[4];
            for (int i = 0; i < 4; ++i) {
                xi[i] = std::min(PW - 1, std::max(0, x0 - 1 + i));
                yi[i] = std::min(PH - 1, std::max(0, y0 - 1 + i));
            }
            for (int c = 0; c < 4; ++c) {
                const float *p = &src[(size_t)c * np];
                float acc = 0.0f;
                for (int j = 0; j < 4; ++j) {
                    const float *row = p + (size_t)yi[j] * PW;
                    acc += wy[j] * (wx[0] * row[xi[0]] + wx[1] * row[xi[1]] + wx[2] * row[xi[2]] + wx[3] * row[xi[3]]);
                }
                out[(size_t)c * np + (size_t)y * PW + x] = acc;
            }
        }
    });
}

hhsr::Image plane_grey(const std::vector<float> &planes, int PW, int PH) {
    hhsr::Image g(PH, PW, 1);
    const size_t np = (size_t)PW * PH;
    for (size_t i = 0; i < np; ++i) g.data[i] = planes[i] + planes[np + i] + planes[2 * np + i] + planes[3 * np + i];
    return g;
}

bool is_identity(const float H[9]) {
    static const float I[9] = {1, 0, 0, 0, 1, 0, 0, 0, 1};
    for (int i = 0; i < 9; ++i)
        if (H[i] != I[i]) return false;
    return true;
}

std::mutex g_factory_mu;
RunnerFactory g_factory;
// one network evaluation at a time in the process (a runner may be shared by the bursts that run it: make_runner)
std::mutex g_run_mu;
// the last runner made (the imported model is md5-pinned, so a folder's runner stays valid until release_runners)
std::mutex g_cache_mu;
std::string g_cache_dir;
std::shared_ptr<TileRunner> g_cache;

}  // namespace

DenseFlow::DenseFlow(std::shared_ptr<TileRunner> runner, bool prealign) : run_(std::move(runner)), prealign_(prealign) {}

bool DenseFlow::set_base(const Mosaic &base, std::string *why) {
    if (!run_) { if (why) *why = "no flow model"; return false; }
    const int T = run_->in_size(), C = run_->out_size();
    if (C <= 0 || T < C || (T - C) % 2) {
        if (why) *why = "model tile sizes " + std::to_string(T) + " / " + std::to_string(C);
        return false;
    }
    if (!bayer_planes(base, base_, why)) return false;
    PW_ = base.W / 2;
    PH_ = base.H / 2;
    grey_ = prealign_ ? plane_grey(base_, PW_, PH_).data : std::vector<float>();
    return true;
}

bool DenseFlow::prepare(const Mosaic &frame, std::vector<float> &src, FlowInfo &fi, std::string *why) {
    if (base_.empty()) { if (why) *why = "no base frame"; return false; }
    if (frame.W / 2 != PW_ || frame.H / 2 != PH_) { if (why) *why = "frame size differs from the base frame"; return false; }
    std::vector<float> fr;
    if (!bayer_planes(frame, fr, why)) return false;
    if (!prealign_) { src = std::move(fr); return true; }
    const double t0 = now_ms();
    hhsr::Image gb(PH_, PW_, 1);
    gb.data = grey_;
    const hhsr::Image gf = plane_grey(fr, PW_, PH_);
    float H[9];
    hhsr::Config hc;   // the estimator's defaults (all threads, 1024 px final polish)
    hhsr::estimate_global_homography(gb, gf, hc, H);
    for (int i = 0; i < 9; ++i) fi.H[i] = H[i];
    if (is_identity(H)) {
        src = std::move(fr);
    } else {
        warp_planes(fr, PW_, PH_, H, src);
        fi.prealigned = true;
    }
    fi.ms_prealign = now_ms() - t0;
    return true;
}

bool DenseFlow::network_input(const Mosaic &frame, std::vector<float> &planes, FlowInfo *info, std::string *why) {
    FlowInfo fi;
    if (!prepare(frame, planes, fi, why)) return false;
    if (info) *info = fi;
    return true;
}

bool DenseFlow::tiles(const std::vector<float> &fr, std::vector<float> &dxdy, int *ntiles, std::string *why) {
    const int GW = PW_, GH = PH_;
    const int T = run_->in_size(), C = run_->out_size(), P = (T - C) / 2;
    dxdy.assign((size_t)GW * GH * 2, 0.0f);
    std::vector<float> ib((size_t)4 * T * T), im((size_t)4 * T * T), off((size_t)2 * C * C);
    int n = 0;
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
            {
                std::lock_guard<std::mutex> lk(g_run_mu);
                if (!run_->run(ib.data(), im.data(), off.data(), why)) return false;
            }
            ++n;
            const int hh = std::min(C, GH - ty), ww = std::min(C, GW - tx);
            for (int y = 0; y < hh; ++y)
                for (int x = 0; x < ww; ++x) {
                    const size_t o = (size_t)(ty + y) * GW + (tx + x);
                    dxdy[2 * o] = off[(size_t)y * C + x];
                    dxdy[2 * o + 1] = off[(size_t)C * C + (size_t)y * C + x];
                }
        }
    if (ntiles) *ntiles = n;
    return true;
}

bool DenseFlow::flow(const Mosaic &frame, std::vector<float> &dxdy, std::string *why, FlowInfo *info) {
    FlowInfo fi;
    std::vector<float> src;
    if (!prepare(frame, src, fi, why)) return false;
    const double t0 = now_ms();
    if (!tiles(src, dxdy, &fi.tiles, why)) return false;
    fi.ms_model = now_ms() - t0;
    if (fi.prealigned) {   // the network's residual r on the warped planes: d(q) = H(q + r(q)) - q
        const int GW = PW_;
        hhsr::parallel_rows(PH_, 0, [&](int y) {
            for (int x = 0; x < GW; ++x) {
                float *d = &dxdy[((size_t)y * GW + x) * 2];
                float hx, hy;
                hhsr::apply_homography(fi.H, (float)x + d[0], (float)y + d[1], hx, hy);
                d[0] = hx - (float)x;
                d[1] = hy - (float)y;
            }
        });
    }
    for (size_t i = 0; i < dxdy.size(); ++i)
        if (!std::isfinite(dxdy[i])) { if (why) *why = "the model returned a non-finite offset"; return false; }
    if (info) *info = fi;
    return true;
}

void set_runner_factory(RunnerFactory f) {
    std::lock_guard<std::mutex> lk(g_factory_mu);
    g_factory = std::move(f);
}

std::shared_ptr<TileRunner> make_runner(const std::string &model_dir, std::string *why) {
    {
        std::lock_guard<std::mutex> lk(g_factory_mu);
        if (g_factory) return g_factory(model_dir, why);
    }
    std::lock_guard<std::mutex> lk(g_cache_mu);
    if (g_cache && g_cache_dir == model_dir) return g_cache;
    g_cache.reset();
    g_cache_dir.clear();
#if defined(__APPLE__)
    std::shared_ptr<TileRunner> r = make_coreml_runner(model_dir, why);
    if (r) {
        g_cache = r;
        g_cache_dir = model_dir;
    }
    return r;
#else
    if (why) *why = "needs Core ML (Apple devices only)";
    return nullptr;
#endif
}

void release_runners() {
    std::lock_guard<std::mutex> lk(g_cache_mu);
    g_cache.reset();
    g_cache_dir.clear();
}

}  // namespace extflow
