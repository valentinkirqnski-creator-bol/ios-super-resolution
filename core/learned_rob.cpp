// learned_rob.cpp - see learned_rob.h.
#include "learned_rob.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <mutex>
#include <vector>

#include "parallel.h"
#include "rob63s/rob63s.h"

using hhsr::Config;
using hhsr::FlowField;
using hhsr::Image;

namespace learned_rob {

namespace {

std::mutex g_mu;
Runner g_runner;
std::string g_unavailable = "no learned robustness model imported";
std::string g_err;

void set_error(const std::string &m) {
    std::lock_guard<std::mutex> lk(g_mu);
    g_err = m;
}

// Tile origins along one axis (n tiles of t covering g, overlapping when g > t) and, per pixel, the tile that holds it
// farthest from its edges (the network sees zeros past a tile's edge, so each pixel is taken from deep inside a tile).
struct Axis {
    std::vector<int> start;
    std::vector<int> owner;
};

Axis make_axis(int g, int t) {
    Axis a;
    if (g <= t) {
        a.start = {0};
    } else {
        const int n = (g + t - 1) / t + 1;
        for (int i = 0; i < n; ++i) a.start.push_back((int)std::lround((double)i * (g - t) / (n - 1)));
    }
    a.owner.assign((size_t)g, 0);
    for (int p = 0; p < g; ++p) {
        int best = -1, bd = -1;
        for (int i = 0; i < (int)a.start.size(); ++i) {
            const int s = a.start[(size_t)i];
            if (p < s || p >= s + t) continue;
            const int d = std::min(p - s, s + t - 1 - p);
            if (d > bd) { bd = d; best = i; }
        }
        a.owner[(size_t)p] = best < 0 ? 0 : best;
    }
    return a;
}

}  // namespace

struct Ref {
    int gw = 0, gh = 0;                 // guide grid (raw / 2)
    float black[4] = {0, 0, 0, 0};      // per CFA site, raster order
    float white = 65535.f;
    double exposure = 0.0;              // shutter s x ISO of the reference (0 = unknown)
    std::vector<float> planes;          // 4 x gh x gw
    std::vector<float> self_w;          // gh x gw: the network's weight of the reference against itself
    Axis ax, ay;
};

void set_runner(Runner r) {
    std::lock_guard<std::mutex> lk(g_mu);
    g_runner = std::move(r);
}

bool has_runner() {
    std::lock_guard<std::mutex> lk(g_mu);
    return (bool)g_runner;
}

void set_unavailable_reason(const std::string &why) {
    std::lock_guard<std::mutex> lk(g_mu);
    g_unavailable = why;
}

std::string last_error() {
    std::lock_guard<std::mutex> lk(g_mu);
    return g_err;
}

namespace {

Runner runner() {
    std::lock_guard<std::mutex> lk(g_mu);
    return g_runner;
}

// frame -> 4 normalised planes (gh x gw each), x gain. The sensor values as the RCam robustness reads them (the
// loader's copy, else recovered from the normalised pixels).
bool make_planes(const Image &raw, const Ref &r, float gain, const Config &cfg, std::vector<float> &out) {
    if (raw.w / 2 != r.gw || raw.h / 2 != r.gh) return false;
    std::vector<uint16_t> rec;
    const uint16_t *dn = nullptr;
    if (raw.dn && raw.dn->size() == (size_t)raw.h * (size_t)raw.w) dn = raw.dn->data();
    else if (rob63s::frame_sensor_values(raw, cfg, rec) && rec.size() == (size_t)raw.h * (size_t)raw.w) dn = rec.data();
    else return false;
    const int W = raw.w, gw = r.gw, gh = r.gh;
    out.assign((size_t)4 * gw * gh, 0.f);
    hhsr::parallel_rows(gh, 0, [&](int y) {
        for (int s = 0; s < 4; ++s) {
            const int i = s >> 1, j = s & 1;
            const uint16_t *row = dn + (size_t)(2 * y + i) * W + j;
            float *o = out.data() + ((size_t)s * gh + y) * gw;
            const float b = r.black[s], d = r.white - r.black[s] > 0.f ? r.white - r.black[s] : 1.f;
            for (int x = 0; x < gw; ++x) o[x] = std::max(0.f, ((float)row[2 * x] - b) / d) * gain;
        }
    });
    return true;
}

// tile (tx0, ty0) of a 4- or 2-channel plane set, replicating the last row / column when the frame is smaller than a tile
void cut(const std::vector<float> &src, int ch, int gw, int gh, int x0, int y0, std::vector<float> &dst) {
    dst.resize((size_t)ch * kTileH * kTileW);
    for (int c = 0; c < ch; ++c)
        for (int y = 0; y < kTileH; ++y) {
            const int sy = std::min(y0 + y, gh - 1);
            const float *s = src.data() + ((size_t)c * gh + sy) * gw;
            float *d = dst.data() + ((size_t)c * kTileH + y) * kTileW;
            const int n = std::min(kTileW, gw - x0);
            std::copy(s + x0, s + x0 + n, d);
            for (int x = n; x < kTileW; ++x) d[x] = s[gw - 1];
        }
}

// The network over every tile; per guide pixel, the mean of the four sites' weights of the pixel's owner tile.
bool run_tiles(const Runner &run, const Ref &r, const std::vector<float> &img, const std::vector<float> *off,
               std::vector<float> &w, std::string *why) {
    const int gw = r.gw, gh = r.gh;
    w.assign((size_t)gw * gh, 0.f);
    std::vector<float> tb, ti, to, tout((size_t)4 * kTileH * kTileW);
    std::vector<float> zero;
    for (int iy = 0; iy < (int)r.ay.start.size(); ++iy)
        for (int ix = 0; ix < (int)r.ax.start.size(); ++ix) {
            const int x0 = r.ax.start[(size_t)ix], y0 = r.ay.start[(size_t)iy];
            cut(r.planes, 4, gw, gh, x0, y0, tb);
            cut(img, 4, gw, gh, x0, y0, ti);
            if (off) {
                cut(*off, 2, gw, gh, x0, y0, to);
                // replicated padding must not carry an offset
                for (int c = 0; c < 2; ++c)
                    for (int y = 0; y < kTileH; ++y)
                        for (int x = 0; x < kTileW; ++x)
                            if (y0 + y >= gh || x0 + x >= gw) to[((size_t)c * kTileH + y) * kTileW + x] = 0.f;
            } else {
                to.assign((size_t)2 * kTileH * kTileW, 0.f);
            }
            if (!run(tb.data(), ti.data(), to.data(), tout.data(), why)) return false;
            const size_t pl = (size_t)kTileH * kTileW;
            for (int y = y0; y < std::min(gh, y0 + kTileH); ++y) {
                if (r.ay.owner[(size_t)y] != iy) continue;
                for (int x = x0; x < std::min(gw, x0 + kTileW); ++x) {
                    if (r.ax.owner[(size_t)x] != ix) continue;
                    const size_t t = (size_t)(y - y0) * kTileW + (x - x0);
                    w[(size_t)y * gw + x] = 0.25f * (tout[t] + tout[pl + t] + tout[2 * pl + t] + tout[3 * pl + t]);
                }
            }
        }
    return true;
}

}  // namespace

std::shared_ptr<Ref> init(const Image &ref_raw, const Config &cfg, std::string *why) {
    auto fail = [&](const std::string &m) {
        const std::string e = "Learned Robustness: " + m;
        if (why) *why = e;
        set_error(e);
        std::fprintf(stderr, "[learned_rob] %s\n", e.c_str());
        return std::shared_ptr<Ref>();
    };
    const Runner run = runner();
    if (!run) {
        std::string u;
        { std::lock_guard<std::mutex> lk(g_mu); u = g_unavailable; }
        return fail(u);
    }
    if (!cfg.bayer_mode) return fail("needs a Bayer raw frame");
    if ((ref_raw.w & 1) || (ref_raw.h & 1) || ref_raw.w < 4 || ref_raw.h < 4) return fail("odd or empty frame size");
    auto r = std::make_shared<Ref>();
    r->gw = ref_raw.w / 2;
    r->gh = ref_raw.h / 2;
    r->white = cfg.white_level > 0.f ? cfg.white_level : 65535.f;
    for (int s = 0; s < 4; ++s) {
        const int c = std::max(0, std::min(2, (int)cfg.cfa.p[s >> 1][s & 1]));
        r->black[s] = cfg.has_black_levels ? cfg.black_levels[c] : 0.f;
    }
    r->exposure = (ref_raw.shutter_s > 0.0 && ref_raw.iso > 0.0) ? ref_raw.shutter_s * ref_raw.iso : 0.0;
    r->ax = make_axis(r->gw, kTileW);
    r->ay = make_axis(r->gh, kTileH);
    if (!make_planes(ref_raw, *r, 1.f, cfg, r->planes)) return fail("the reference frame's sensor values are missing");
    std::string e;
    if (!run_tiles(run, *r, r->planes, nullptr, r->self_w, &e)) return fail(e.empty() ? "the model failed" : e);
    set_error("");
    return r;
}

Image frame_weight(const Image &comp_raw, const Ref &r, const FlowField &flow, int tile_size, const Config &cfg) {
    auto fail = [&](const std::string &m) {
        set_error("Learned Robustness: " + m);
        std::fprintf(stderr, "[learned_rob] %s\n", m.c_str());
        return Image();
    };
    const Runner run = runner();
    if (!run) return fail("no model");
    const int gw = r.gw, gh = r.gh;
    const double xc = (comp_raw.shutter_s > 0.0 && comp_raw.iso > 0.0) ? comp_raw.shutter_s * comp_raw.iso : 0.0;
    const float gain = (r.exposure > 0.0 && xc > 0.0) ? (float)(r.exposure / xc) : 1.f;
    std::vector<float> img;
    if (!make_planes(comp_raw, r, gain, cfg, img)) return fail("the frame's sensor values are missing");
    if (flow.ny <= 0 || flow.nx <= 0 || flow.flow.size() < (size_t)flow.ny * flow.nx * 2) return fail("no flow");

    // the flow vector (raw px) the merge uses at reference guide pixel (x, y): RCam 6.3's texel rule with a flow
    // texture, else this app's tile grid
    std::vector<int> tx((size_t)gw), ty((size_t)gh);
    if (flow.rcam_tex && flow.rcam_tw == flow.nx && flow.rcam_th == flow.ny) {
        for (int x = 0; x < gw; ++x) tx[(size_t)x] = rob63s::rcam_texel(x, gw, flow.rcam_fso[0], flow.rcam_fso[2], flow.rcam_tw);
        for (int y = 0; y < gh; ++y) ty[(size_t)y] = rob63s::rcam_texel(y, gh, flow.rcam_fso[1], flow.rcam_fso[3], flow.rcam_th);
    } else {
        const int ts = std::max(1, tile_size);
        for (int x = 0; x < gw; ++x) tx[(size_t)x] = std::max(0, std::min(flow.nx - 1, (2 * x + flow.tile_off_x) / ts));
        for (int y = 0; y < gh; ++y) ty[(size_t)y] = std::max(0, std::min(flow.ny - 1, (2 * y + flow.tile_off_y) / ts));
    }
    auto fvec = [&](int x, int y, float &fx, float &fy) {   // half-resolution px
        x = std::max(0, std::min(gw - 1, x));
        y = std::max(0, std::min(gh - 1, y));
        const float *f = &flow.flow[((size_t)ty[(size_t)y] * flow.nx + tx[(size_t)x]) * 2];
        fx = 0.5f * f[0];
        fy = 0.5f * f[1];
    };

    // offsets on the comparison grid: the reference position p with p + flow(p) = x, by two fixed-point steps
    std::vector<float> off((size_t)2 * gw * gh);
    hhsr::parallel_rows(gh, 0, [&](int y) {
        for (int x = 0; x < gw; ++x) {
            float px = (float)x, py = (float)y, fx, fy;
            for (int it = 0; it < 2; ++it) {
                fvec((int)std::lround(px), (int)std::lround(py), fx, fy);
                px = (float)x - fx;
                py = (float)y - fy;
            }
            off[(size_t)y * gw + x] = px - (float)x;
            off[(size_t)gw * gh + (size_t)y * gw + x] = py - (float)y;
        }
    });

    std::vector<float> wc;
    std::string e;
    if (!run_tiles(run, r, img, &off, wc, &e)) return fail(e.empty() ? "the model failed" : e);

    // back to the reference grid: reference pixel p reads the frame's weight at p + flow(p) (bilinear on pixel centres)
    Image M(gh, gw, 1);
    hhsr::parallel_rows(gh, 0, [&](int y) {
        for (int x = 0; x < gw; ++x) {
            float fx, fy;
            fvec(x, y, fx, fy);
            const float qx = (float)x + fx, qy = (float)y + fy;
            float v = 0.f;
            if (qx >= 0.f && qy >= 0.f && qx <= (float)(gw - 1) && qy <= (float)(gh - 1)) {
                const int x0 = std::min(gw - 2, (int)qx), y0 = std::min(gh - 2, (int)qy);
                const float ax = qx - (float)x0, ay = qy - (float)y0;
                const float *a = &wc[(size_t)y0 * gw + x0], *b = a + gw;
                v = (1.f - ay) * ((1.f - ax) * a[0] + ax * a[1]) + ay * ((1.f - ax) * b[0] + ax * b[1]);
            }
            const float s = std::max(r.self_w[(size_t)y * gw + x], 0.02f);
            const float m = std::max(0.f, std::min(1.f, v / s));
            M.at(y, x, 0) = std::round(m * 255.f) / 255.f;   // the 6.3 mask's code / 255
        }
    });
    set_error("");
    return M;
}

}  // namespace learned_rob
