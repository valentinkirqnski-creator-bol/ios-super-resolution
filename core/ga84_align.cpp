// ga84_align.cpp - see ga84_align.h. The level schedule, boxes and the coarse-to-fine driver follow the FuzeFrame GCam
// 8.4 replica's aligner (core/gcam84/sabre/cpu/gcam84_align.cpp, our own clean-room C++) step for step; the per-pixel
// and per-tile arithmetic is ga84_shared.h. CPU backend here, Metal backend in metal_gpu.mm.
#include "ga84_align.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <map>

#include "parallel.h"
// Bit-exactness with the replica: no contraction of a*b+c (PC: -ffp-contract=off; Xcode: these pragmas).
#if defined(__clang__)
#pragma clang fp contract(off)
#pragma STDC FP_CONTRACT OFF
#endif

namespace hhsr {
namespace ga84 {

float Field::clamped(int c, int tx, int ty) const {
    tx = tx < x0 ? x0 : (tx >= x0 + w ? x0 + w - 1 : tx);
    ty = ty < y0 ? y0 : (ty >= y0 + h ? y0 + h - 1 : ty);
    return at(c, tx, ty);
}

namespace {

// ---------------------------------------------------------------- schedule (the replica's make_schedule)
struct Entry {
    bool lk;
    int T, n;
    float reach;
    int factor;
};
int add_factor(float reach) { return 1 << (int)std::floor(std::log2(2.0f * reach)); }
float max_resolvable(const std::vector<Entry> &e) {
    float best = 0.f, cum = 1.f;
    for (const auto &x : e) {
        best = std::max(best, x.reach * cum);
        cum *= (float)x.factor;
    }
    return best;
}
struct Params {
    int tile_size = 16, flow_stride = 8, max_displacement = 256, lk_iters_finest = 2, lk_iters_coarser = 3;
    bool use_l1 = true;
    int white_level = 1023;
};
std::vector<Entry> make_schedule(const Params &p) {
    std::vector<Entry> e;
    auto add = [&](bool lk, int T, int n, float reach) { e.push_back({lk, T, n, reach, add_factor(reach)}); };
    int tile = p.tile_size;
    if (p.lk_iters_finest > 0) add(true, tile, p.lk_iters_finest, p.use_l1 ? 0.5f : 1.0f);
    if (p.use_l1) add(false, tile, 1, 1.0f);
    const float maxd = (float)p.max_displacement;
    if (max_resolvable(e) < maxd) {
        int cap = 64;
        do {
            const int t = std::max(std::min(cap, tile), 8);
            const int radius = (maxd <= 2.0f * max_resolvable(e)) ? 1 : 3;
            if (p.lk_iters_coarser > 0) add(true, t, p.lk_iters_coarser, p.use_l1 ? 0.5f : (float)radius);
            if (p.use_l1) add(false, t, radius, (float)radius);
            cap = cap / (radius + 1);
            tile = t;
        } while (max_resolvable(e) < maxd);
    }
    return e;
}
void entry_box(int T, float reach, int x0, int y0, int x1, int y1, int box[4]) {
    const int r = (int)std::ceil(reach);
    const double s = (double)T;
    const int span = 1;   // stride - size + 1 (stride == size)
    box[0] = (int)std::ceil((double)(x0 + r) / s);
    box[1] = (int)std::ceil((double)(y0 + r) / s);
    box[2] = (int)std::floor((double)(span + x1 - r) / s) - 1;
    box[3] = (int)std::floor((double)(span + y1 - r) / s) - 1;
}
bool box_empty(const int b[4]) { return b[2] < b[0] || b[3] < b[1]; }
long round_away(double v) { return std::lround(v); }

struct LevelPlan {
    int T = 16, radius = 3, lk_iters = 3;
    float lk_reach = 0.5f;
    int factor_lk = 1, factor = 2, factor_l1 = 2;
    ga_geom roi{0, 0, 0, 0};
    int l1_box[4] = {1, 1, 0, 0}, lk_box[4] = {1, 1, 0, 0};
    bool has_l1 = true, has_lk = true;
};

// GCam's EstimateGlobalAlignment: histogram mode of the rounded coarse vectors (or their mean when the mode is weak)
void global_estimate(const Field &coarse, float &gx, float &gy) {
    const int R = 64, N = 2 * R + 1;
    std::vector<float> hist((size_t)N * N, 0.f);
    for (int ty = coarse.y0; ty < coarse.y0 + coarse.h; ++ty)
        for (int tx = coarse.x0; tx < coarse.x0 + coarse.w; ++tx) {
            const int vx = ga_clampi((int)round_away(coarse.at(0, tx, ty)), -R, R);
            const int vy = ga_clampi((int)round_away(coarse.at(1, tx, ty)), -R, R);
            float &h = hist[(size_t)(vy + R) * N + (vx + R)];
            h = h + 1.f;
        }
    float peak = 0.f, mx = 0.f, my = 0.f, sumx = 0.f, sumy = 0.f;
    for (int y = -R; y <= R; ++y)
        for (int x = -R; x <= R; ++x) {
            const float h = hist[(size_t)(y + R) * N + (x + R)];
            if (h > peak) { peak = h; mx = (float)x; my = (float)y; }
            sumx = sumx + (float)x * h;
            sumy = sumy + h * (float)y;
        }
    if (peak >= 10.f) {
        gx = mx; gy = my;
    } else {
        const float n = (float)(coarse.w * coarse.h);
        gx = sumx / n; gy = sumy / n;
    }
}

// ---------------------------------------------------------------- CPU backend
class CpuBackend : public Backend {
public:
    explicit CpuBackend(int threads) : nt_(threads) {}
    const char *name() const override { return "CPU"; }
    bool gray(int slot, const Image &raw, const ga_gray_p &p) override {
        if (raw.c != 1 || raw.w != p.raw_w || raw.h != p.raw_h ||
            raw.data.size() < (size_t)raw.w * (size_t)raw.h)
            return false;
        Plane &o = planes_[slot];
        o.g = p.out;
        o.px.assign((size_t)p.out.w * p.out.h, 0);
        const float *r = raw.data.data();
        parallel_rows(p.out.h, nt_, [&](int y) {
            for (int x = 0; x < p.out.w; ++x) o.px[(size_t)y * p.out.w + x] = ga_gray_px(r, p, p.out.x0 + x, p.out.y0 + y);
        });
        return true;
    }
    bool down(int dst, int src, const ga_down_p &p) override {
        auto it = planes_.find(src);
        if (it == planes_.end() || !same(it->second.g, p.in)) return false;
        const Plane &in = it->second;
        Plane o;
        o.g = p.out;
        o.px.assign((size_t)p.out.w * p.out.h, 0);
        parallel_rows(p.out.h, nt_, [&](int y) {
            for (int x = 0; x < p.out.w; ++x)
                o.px[(size_t)y * p.out.w + x] = ga_down_px(in.px.data(), in.g, p.out.x0 + x, p.out.y0 + y);
        });
        planes_[dst] = std::move(o);
        return true;
    }
    bool products(int base, int prod_slot, const ga_tile_p &p) override {
        const Plane *b = get(base, p.g);
        if (!b) return false;
        const int nx = p.box[2] - p.box[0] + 1, ny = p.box[3] - p.box[1] + 1;
        std::vector<float> &out = prods_[prod_slot];
        out.assign((size_t)5 * nx * ny, 0.f);
        parallel_rows(ny, nt_, [&](int j) {
            for (int i = 0; i < nx; ++i) {
                float o5[5];
                ga_products_tile(b->px.data(), p.g, p.T, p.box[0] + i, p.box[1] + j, o5);
                for (int k = 0; k < 5; ++k) out[(size_t)k * nx * ny + (size_t)j * nx + i] = o5[k];
            }
        });
        return true;
    }
    bool l1(int base, int alt, const ga_tile_p &p, const Field &init, Field &out) override {
        const Plane *b = get(base, p.g), *a = get(alt, p.g);
        if (!b || !a || p.radius > 3) return false;
        out.reset(p.box[0], p.box[1], p.box[2] - p.box[0] + 1, p.box[3] - p.box[1] + 1);
        const ga_geom gi = init.geom();
        parallel_rows(out.h, nt_, [&](int j) {
            for (int i = 0; i < out.w; ++i) {
                float o3[3];
                ga_l1_tile(b->px.data(), a->px.data(), p.g, init.d.data(), gi, p.T, p.radius, out.x0 + i, out.y0 + j, o3);
                for (int c = 0; c < 3; ++c) out.at(c, out.x0 + i, out.y0 + j) = o3[c];
            }
        });
        return true;
    }
    bool lk(int base, int alt, int prod_slot, const ga_tile_p &p, int iters, Field &f) override {
        const Plane *b = get(base, p.g), *a = get(alt, p.g);
        auto it = prods_.find(prod_slot);
        if (!b || !a || it == prods_.end()) return false;
        const int nx = p.box[2] - p.box[0] + 1, ny = p.box[3] - p.box[1] + 1;
        if (f.x0 != p.box[0] || f.y0 != p.box[1] || f.w != nx || f.h != ny) return false;
        if (it->second.size() != (size_t)5 * nx * ny) return false;
        const float *prod = it->second.data();
        parallel_rows(ny, nt_, [&](int j) {
            for (int i = 0; i < nx; ++i) {
                const int tx = p.box[0] + i, ty = p.box[1] + j;
                float v[2] = {f.at(0, tx, ty), f.at(1, tx, ty)};
                for (int k = 0; k < iters; ++k) ga_lk_tile(b->px.data(), a->px.data(), p.g, prod, nx * ny, j * nx + i, p.T, tx, ty, v);
                f.at(0, tx, ty) = v[0];
                f.at(1, tx, ty) = v[1];
            }
        });
        return true;
    }
    bool up(int base, int alt, const ga_up_p &p, const Field &coarse, Field &out) override {
        const Plane *b = get(base, p.g), *a = get(alt, p.g);
        if (!b || !a || p.rate <= 0) return false;
        out.reset(p.box[0], p.box[1], p.box[2] - p.box[0] + 1, p.box[3] - p.box[1] + 1);
        parallel_rows(out.h, nt_, [&](int j) {
            for (int i = 0; i < out.w; ++i) {
                float o3[3];
                ga_up_tile(coarse.d.data(), b->px.data(), a->px.data(), p, out.x0 + i, out.y0 + j, o3);
                for (int c = 0; c < 3; ++c) out.at(c, out.x0 + i, out.y0 + j) = o3[c];
            }
        });
        return true;
    }

private:
    struct Plane {
        ga_geom g{0, 0, 0, 0};
        std::vector<int16_t> px;
    };
    static bool same(const ga_geom &a, const ga_geom &b) { return a.x0 == b.x0 && a.y0 == b.y0 && a.w == b.w && a.h == b.h; }
    const Plane *get(int slot, const ga_geom &g) const {
        auto it = planes_.find(slot);
        return (it != planes_.end() && same(it->second.g, g)) ? &it->second : nullptr;
    }
    int nt_;
    std::map<int, Plane> planes_;
    std::map<int, std::vector<float>> prods_;
};

constexpr int kAltSlot = 100, kBaseMid = 200, kAltMid = 300;

}  // namespace

std::unique_ptr<Backend> make_cpu_backend(int num_threads) { return std::unique_ptr<Backend>(new CpuBackend(num_threads)); }

// GCam 8.4.167's per-frame grid-offset tables (libgcastartup.so .rodata 0xaf950c / 0xaf9534, 10 floats each, in
// units of the flow-grid step), as the FuzeFrame GCam 8.4 replica reads them from the library at run time. Put here as
// constants at the user's explicit request (like rob84s's constants). Exact float bit patterns.
static const float kGridOffsetX[10] = {-0x1.ccccccp-2f, -0x1.99999ap-5f, 0x1.666666p-2f, -0x1.333334p-3f, 0x1.0p-2f,
                                       -0x1.0p-2f,      0x1.333334p-3f,  -0x1.666666p-2f, 0x1.99999ap-5f, 0x1.ccccccp-2f};
static const float kGridOffsetY[10] = {-0x1.ecb35cp-2f, -0x1.2777fep-7f, 0x1.da3bdcp-2f,  0x1.7de65ap-2f, -0x1.3d4418p-3f,
                                       -0x1.f5ef1cp-3f, 0x1.d1001ap-3f,  0x1.185516p-3f,  -0x1.905ddap-2f, 0x1.4c670ap-4f};

void grid_offset(int i, int step, int &ox, int &oy) {
    // GCam's default grid offset (0x2912194): frame 0 (the base) none, frame i >= 1 round_half_away(table[(i - 1) % 10]
    // * step) -- the replica's gcam84::default_grid_offset
    if (i <= 0) { ox = oy = 0; return; }
    const float s = (float)step;
    const int j = (i - 1) % 10;
    ox = (int)std::round(kGridOffsetX[j] * s);
    oy = (int)std::round(kGridOffsetY[j] * s);
}

struct Aligner::Plan {
    Params prm;
    std::vector<LevelPlan> levels;
    ga_gray_p gp{};
    int W = 0, H = 0;
    Geometry geo;
    float bsum = 0.f;
};

Geometry replica_geometry(int gw, int gh) {
    // cpu/shot84.cpp make_tile_layout(gw, gh, 16, 8) (+ centre / align offsets when th is odd)
    const int tile = 16, stride = 8, ovl = stride - tile;
    const int pad = tile - ((ovl == 0 || stride < tile) ? 1 : 0);
    auto hf = [](int v) { return (v < 0 ? v + 1 : v) >> 1; };
    auto d0 = [](int a, int b) { return b ? a / b : 0; };
    int tw = std::max(1, d0(gw + pad + 3, stride)), th = std::max(1, d0(gh + pad + 1, stride));
    int ox, oy;
    {
        const int dx = gw + ovl - tw * stride, dy = gh + ovl - th * stride;
        const int bx = dx > -2 ? 2 : -2, by = dy > -2 ? 1 : -1;
        int ux = bx + hf(dx), uy = by + hf(dy);
        ux = (ux < 0 ? ux + 3 : ux) & ~3;
        uy = (uy < 0 ? uy + 1 : uy) & ~1;
        ox = ux; oy = uy;
    }
    if (th & 1) {
        th += 1;
        ox = hf(gw + ovl - tw * stride);
        oy = hf(gh + ovl - th * stride);
        const int sx = ox < 0 ? -1 : 1, sy = oy < 0 ? -1 : 1;
        ox = d0(ox + hf(sx * 4), 4) * 4;
        oy = d0(oy + hf(sy * 2), 2) * 2;
    }
    Geometry g;
    g.gx0 = -ox;   // raw x0 = -2 ox -> quad origin x0 / 2
    g.gy0 = -oy;
    g.out_w = tw;
    g.out_h = th;
    g.replica_flow = true;
    return g;
}

namespace {
// the frame's own sensor values as a float plane + gray parameters that read them 1:1 (ga_dn = rint(v)); false when
// the loader kept none (Image::dn)
bool exact_input(const Image &im, Image &tmp, ga_gray_p &p) {
    const size_t n = (size_t)im.w * (size_t)im.h;
    if (!im.dn || im.dn->size() != n) return false;
    tmp = Image(im.h, im.w, 1);
    const uint16_t *d = im.dn->data();
    for (size_t i = 0; i < n; ++i) tmp.data[i] = (float)d[i];
    for (int s = 0; s < 4; ++s) { p.inv_wb[s] = 1.0f; p.span[s] = 1.0f; p.black[s] = 0.0f; }
    return true;
}
// gray scale / offset of a frame (the replica's raw_to_gray: scale = gain * 16384 / (white + 1))
void gray_scale(ga_gray_p &p, float gain, int white, float bsum) {
    const float scale = (gain * 16384.0f) / (float)(white + 1);
    p.c = scale * 0.015625f;
    p.k = std::fma(bsum * scale, -0.25f, 0.5f);
}
// ConvertAlignmentHalide's float -> half: truncation toward zero, |v| < 2^-14 -> +0, saturating (gcam84_align.cpp)
uint16_t f2h_trunc(float v) {
    uint32_t u;
    std::memcpy(&u, &v, 4);
    const uint32_t sign = (u >> 16) & 0x8000u;
    const int exp = (int)((u >> 23) & 0xff);
    const uint32_t man = u & 0x7fffffu;
    if (exp == 0xff) return (uint16_t)(sign | 0x7c00u | (man ? 0x200u : 0));
    const int e = exp - 127 + 15;
    if (e <= 0) return 0;
    if (e >= 31) return (uint16_t)(sign | 0x7bffu);
    return (uint16_t)(sign | ((uint32_t)e << 10) | (man >> 13));
}
float h2f(uint16_t h) {
    const uint32_t s = (uint32_t)(h & 0x8000u) << 16, e = (h >> 10) & 0x1fu, m = h & 0x3ffu;
    uint32_t b;
    if (e == 0) {
        if (m == 0) b = s;
        else { const float v = (float)m * (1.0f / 16777216.0f); return s ? -v : v; }
    } else if (e == 31) b = s | 0x7f800000u | (m << 13);
    else b = s | ((e + 112u) << 23) | (m << 13);
    float f;
    std::memcpy(&f, &b, 4);
    return f;
}
}  // namespace

Aligner::Aligner() : plan_(new Plan) {}
Aligner::~Aligner() {}
const char *Aligner::backend_name() const { return be_ ? be_->name() : "none"; }

// one pyramid step dst <- src (factor 2: one tent pass; factor 4: through the half-resolution samples 2o-1 .. 2o+1,
// evaluated against the input, as the replica's downsample)
static bool pyramid_step(Backend &be, int dst, int src, int mid, const ga_geom &in, const ga_geom &out, int factor) {
    if (factor == 2) return be.down(dst, src, ga_down_p{in, out});
    if (factor != 4) return false;
    const ga_geom m{2 * out.x0 - 1, 2 * out.y0 - 1, 2 * out.w + 1, 2 * out.h + 1};
    return be.down(mid, src, ga_down_p{in, m}) && be.down(dst, mid, ga_down_p{m, out});
}

std::unique_ptr<Aligner> Aligner::create(const Image &ref, const Config &cfg, int tile_size, bool prefer_gpu,
                                         std::string *why, const Geometry &geo) {
    auto fail = [&](const std::string &m) -> std::unique_ptr<Aligner> {
        if (why) *why = m;
        return nullptr;
    };
    if (!cfg.bayer_mode || ref.c != 1 || ref.w < 64 || ref.h < 64 || (ref.w & 1) || (ref.h & 1))
        return fail("SABRE replica alignment needs an even-sized Bayer frame");
    if (ref.data.size() < (size_t)ref.w * (size_t)ref.h) return fail("SABRE replica alignment: reference pixels missing");
    std::unique_ptr<Aligner> A(new Aligner());
    Plan &P = *A->plan_;
    P.W = ref.w;
    P.H = ref.h;
    P.geo = geo;
    P.prm.tile_size = (tile_size == 32 || tile_size == 64) ? tile_size : 16;
    const float white = cfg.white_level > 0.f ? cfg.white_level : 65535.f;
    P.prm.white_level = (int)std::lround(white);
#ifdef __APPLE__
    if (prefer_gpu) A->be_ = make_metal_backend();
#else
    (void)prefer_gpu;
#endif
    if (!A->be_) A->be_ = make_cpu_backend(cfg.num_threads);
    // ---- gray parameters: this app's normalisation undone per site, GCam's scale and black offset (gain 1: the
    // loader already exposure-matched the comparison frames)
    ga_gray_p &gp = P.gp;
    gp.raw_w = ref.w;
    gp.raw_h = ref.h;
    const float wbg = cfg.white_balance[1] > 0.f ? cfg.white_balance[1] : 1.f;
    float bsum = 0.f;
    for (int s = 0; s < 4; ++s) {
        const int c = std::max(0, std::min(2, (int)cfg.cfa.p[s >> 1][s & 1]));
        const float bl = cfg.has_black_levels ? cfg.black_levels[c] : 0.f;
        const float r = cfg.white_balance[c] / wbg;
        gp.inv_wb[s] = (std::isfinite(r) && r > 0.f) ? 1.f / r : 1.f;
        gp.black[s] = bl;
        gp.span[s] = std::max(1.f, white - bl);
        bsum = bsum + bl;
    }
    P.bsum = bsum;
    gray_scale(gp, 1.0f, P.prm.white_level, bsum);
    gp.qx0 = geo.gx0;
    gp.qy0 = geo.gy0;
    // ---- level plan (the replica's build_base)
    const std::vector<Entry> ent = make_schedule(P.prm);
    for (size_t i = 0; i < ent.size();) {
        LevelPlan L;
        L.has_lk = L.has_l1 = false;
        L.T = ent[i].T;
        L.lk_iters = 0;
        L.factor = 1;
        if (ent[i].lk) { L.has_lk = true; L.lk_iters = ent[i].n; L.factor = ent[i].factor; L.lk_reach = ent[i].reach; L.factor_lk = ent[i].factor; ++i; }
        if (i < ent.size() && !ent[i].lk) { L.has_l1 = true; L.radius = ent[i].n; L.factor = ent[i].factor; L.factor_l1 = ent[i].factor; ++i; }
        P.levels.push_back(L);
    }
    const int gw = ref.w / 2, gh = ref.h / 2;
    int x0 = geo.gx0, y0 = geo.gy0, x1 = geo.gx0 + gw - 1, y1 = geo.gy0 + gh - 1;
    for (size_t k = 0; k < P.levels.size(); ++k) {
        LevelPlan &L = P.levels[k];
        if (k > 0 && P.levels[k - 1].factor > 1) {
            const double f = P.levels[k - 1].factor;
            x0 = (int)round_away(x0 / f); y0 = (int)round_away(y0 / f);
            x1 = (int)round_away(x1 / f); y1 = (int)round_away(y1 / f);
        }
        L.roi = ga_geom{x0, y0, x1 - x0 + 1, y1 - y0 + 1};
        if (L.has_lk) entry_box(L.T, L.lk_reach, x0, y0, x1, y1, L.lk_box);
        if (L.has_l1) entry_box(L.T, (float)L.radius, x0, y0, x1, y1, L.l1_box);
    }
    // ---- base gray pyramid + the LK products of every level
    Backend &be = *A->be_;
    ga_gray_p g0 = gp;
    g0.out = P.levels[0].roi;
    Image ref_dn;
    const bool ref_exact = exact_input(ref, ref_dn, g0);
    if (!be.gray(0, ref_exact ? ref_dn : ref, g0))
        return fail(std::string("SABRE replica alignment (") + be.name() + "): reference gray failed");
    Image().data.swap(ref_dn.data);
    for (size_t k = 1; k < P.levels.size(); ++k)
        if (!pyramid_step(be, (int)k, (int)k - 1, kBaseMid + (int)k, P.levels[k - 1].roi, P.levels[k].roi, P.levels[k - 1].factor))
            return fail("SABRE replica alignment: reference pyramid failed");
    for (size_t k = 0; k < P.levels.size(); ++k) {
        const LevelPlan &L = P.levels[k];
        if (!L.has_lk || box_empty(L.lk_box)) continue;
        ga_tile_p tp{};
        tp.g = L.roi;
        for (int i = 0; i < 4; ++i) tp.box[i] = L.lk_box[i];
        tp.T = L.T;
        tp.np = (L.lk_box[2] - L.lk_box[0] + 1) * (L.lk_box[3] - L.lk_box[1] + 1);
        if (!be.products((int)k, (int)k, tp)) return fail("SABRE replica alignment: reference products failed");
    }
    return A;
}

FlowField Aligner::align(const Image &comp, int raw_tile, std::string *why, int grid_x, int grid_y, float gain) {
    auto fail = [&](const std::string &m) {
        if (why) *why = m;
        return FlowField();
    };
    Plan &P = *plan_;
    Backend &be = *be_;
    if (comp.w != P.W || comp.h != P.H) return fail("SABRE replica alignment: frame size differs from the reference");
    const auto &lv = P.levels;
    // ---- alt gray over the base ROI and its pyramid (levels in use)
    ga_gray_p ga = P.gp;
    ga.out = lv[0].roi;
    Image comp_dn;
    const bool exact = exact_input(comp, comp_dn, ga);
    if (exact) gray_scale(ga, gain, P.prm.white_level, P.bsum);   // the replica's per-frame exposure normalisation
    if (!be.gray(kAltSlot, exact ? comp_dn : comp, ga))
        return fail(std::string("SABRE replica alignment (") + be.name() + "): frame gray failed");
    Image().data.swap(comp_dn.data);
    auto level_used = [&](size_t k) {
        const LevelPlan &L = lv[k];
        if (L.has_lk) return !box_empty(L.lk_box);
        return L.has_l1 && !box_empty(L.l1_box);
    };
    size_t used = 0;
    while (used < lv.size() && level_used(used)) ++used;
    if (used == 0) return fail("SABRE replica alignment: image too small for the pyramid");
    for (size_t k = 1; k < used; ++k)
        if (!pyramid_step(be, kAltSlot + (int)k, kAltSlot + (int)k - 1, kAltMid + (int)k, lv[k - 1].roi, lv[k].roi, lv[k - 1].factor))
            return fail("SABRE replica alignment: frame pyramid failed");
    // ---- coarse-to-fine over the level entries (L1_k then LK_k, coarsest first)
    struct Ent { bool lk; int T, n, factor, level; const int *box; };
    std::vector<Ent> ents;
    for (size_t k = 0; k < lv.size(); ++k) {
        const LevelPlan &L = lv[k];
        if (L.has_lk) ents.push_back({true, L.T, L.lk_iters, L.factor_lk, (int)k, L.lk_box});
        if (L.has_l1) ents.push_back({false, L.T, L.radius, L.factor_l1, (int)k, L.l1_box});
    }
    Field cur;
    cur.reset(0, 0, 1, 1);
    int prevT = 0;
    bool first = true;
    for (int i = (int)ents.size() - 1; i >= 0; --i) {
        const Ent &E = ents[(size_t)i];
        if (box_empty(E.box) || E.level >= (int)used) continue;
        const ga_geom g = lv[(size_t)E.level].roi;
        const int bslot = E.level, aslot = kAltSlot + E.level;
        Field init;
        if (first) {
            init = cur;
        } else if (E.T != E.factor * prevT) {
            float gxe, gye;
            global_estimate(cur, gxe, gye);
            const float f = (float)E.factor;
            ga_up_p up{};
            up.g = g;
            up.coarse = cur.geom();
            for (int b = 0; b < 4; ++b) up.box[b] = E.box[b];
            up.rate = E.T ? (E.factor * prevT) / E.T : 0;
            up.bdx = up.bdy = 0;
            up.stride = E.T;
            up.T = E.T;
            up.ext_x = f * gxe;
            up.ext_y = f * gye;
            up.scale = f;
            up.bias = 1.0f;
            if (!be.up(bslot, aslot, up, cur, init)) return fail("SABRE replica alignment: upsampling failed");
        } else {
            init = cur;
            const float f = (float)E.factor;
            if (f != 1.0f) {
                const size_t n = (size_t)init.w * init.h;
                for (size_t j = 0; j < 2 * n; ++j) init.d[j] = f * init.d[j];
            }
        }
        ga_tile_p tp{};
        tp.g = g;
        tp.init = init.geom();
        for (int b = 0; b < 4; ++b) tp.box[b] = E.box[b];
        tp.T = E.T;
        tp.radius = E.n;
        tp.np = (E.box[2] - E.box[0] + 1) * (E.box[3] - E.box[1] + 1);
        if (!E.lk) {
            if (!be.l1(bslot, aslot, tp, init, cur)) return fail("SABRE replica alignment: L1 search failed");
        } else {
            // LK runs on its own box: zeros, overwritten by the incoming field
            cur.reset(E.box[0], E.box[1], E.box[2] - E.box[0] + 1, E.box[3] - E.box[1] + 1);
            for (int ty = init.y0; ty < init.y0 + init.h; ++ty)
                for (int tx = init.x0; tx < init.x0 + init.w; ++tx)
                    if (tx >= cur.x0 && tx < cur.x0 + cur.w && ty >= cur.y0 && ty < cur.y0 + cur.h)
                        for (int c = 0; c < 3; ++c) cur.at(c, tx, ty) = init.at(c, tx, ty);
            if (!be.lk(bslot, aslot, E.level, tp, E.n, cur)) return fail("SABRE replica alignment: Lucas-Kanade failed");
        }
        prevT = E.T;
        first = false;
    }
    // ---- final regrid onto the flow grid (no per-frame jitter), then GCam's 3x3 median
    const LevelPlan &L0 = lv[0];
    const int *b0 = L0.has_lk ? L0.lk_box : L0.l1_box;
    const int S = P.prm.flow_stride, cap = P.prm.tile_size, T0 = L0.T;
    const int tile = std::min(2 * S, cap);
    const int shift = (cap - tile) / 2;
    if ((grid_x || grid_y) && raw_tile != 2 * S) return fail("SABRE replica alignment: a grid offset needs 16 px tiles");
    const int tdx = grid_x - shift, tdy = grid_y - shift;
    const ga_geom &g0 = L0.roi;
    const int ow = P.geo.out_w > 0 ? P.geo.out_w : (g0.w + S - 1) / S;
    const int oh = P.geo.out_h > 0 ? P.geo.out_h : (g0.h + S - 1) / S;
    ga_up_p up{};
    up.g = g0;
    up.coarse = cur.geom();
    up.box[0] = std::max(0, (int)std::ceil((double)(T0 * b0[0]) / S));
    up.box[1] = std::max(0, (int)std::ceil((double)(T0 * b0[1]) / S));
    up.box[2] = std::min(ow - 1, (int)std::floor((double)(T0 * b0[2] + T0 + S - cap) / S) - 1);
    up.box[3] = std::min(oh - 1, (int)std::floor((double)(T0 * b0[3] + T0 + S - cap) / S) - 1);
    up.rate = T0 / S;
    up.bdx = tdx;
    up.bdy = tdy;
    up.stride = S;
    up.T = tile;
    up.ext_x = up.ext_y = 0.f;
    up.scale = 1.0f;
    up.bias = -1.0f;
    Field upf;
    if (up.box[2] < up.box[0] || up.box[3] < up.box[1] || !be.up(0, kAltSlot, up, cur, upf))
        return fail("SABRE replica alignment: final regrid failed");
    Field &out = last_;
    out.reset(0, 0, ow, oh);
    float v[9];
    for (int c = 0; c < 2; ++c)
        for (int y = 0; y < oh; ++y)
            for (int x = 0; x < ow; ++x) {
                int k = 0;
                for (int a = -1; a <= 1; ++a)
                    for (int b = -1; b <= 1; ++b) v[k++] = upf.clamped(c, x + b, y + a);
                std::nth_element(v, v + 4, v + 9);
                out.at(c, x, y) = v[4];
            }
    if (P.geo.replica_flow) {
        // ---- the replica's flow texture (gcam84_align.cpp to_flow_texture = ConvertAlignment): the second 3x3 median on
        // the grid expanded by one tile, xy in texture units (x 1 / guide width, height), z = the 3x3 extent of the
        // median field, all fp16 truncated. The rejection reads it as is; the merge reads its xy back in raw px.
        const int gwv = P.W / 2, ghv = P.H / 2;
        const float sx = 1.0f / (float)gwv, sy = 1.0f / (float)ghv;
        const int EW = ow + 2, EH = oh + 2;
        std::vector<float> Mx((size_t)EW * EH), My((size_t)EW * EH);
        auto src = [&](int c, int x, int y) {
            x = ga_clampi(x, 0, ow - 1);
            y = ga_clampi(y, 0, oh - 1);
            return out.at(c, x, y);
        };
        for (int y = -1; y <= oh; ++y)
            for (int x = -1; x <= ow; ++x)
                for (int c = 0; c < 2; ++c) {
                    int k = 0;
                    for (int a = -1; a <= 1; ++a)
                        for (int b = -1; b <= 1; ++b) v[k++] = src(c, x + b, y + a);
                    std::nth_element(v, v + 4, v + 9);
                    (c ? My : Mx)[(size_t)(y + 1) * EW + (x + 1)] = v[4] * (c ? sy : sx);
                }
        auto tex = std::make_shared<std::vector<uint16_t>>((size_t)ow * oh * 4);
        FlowField F(oh, ow);
        F.tile_off_x = 2 * grid_x;   // texel (tx, ty) is fetched by raw [16 tx - 2 grid_x, ...)
        F.tile_off_y = 2 * grid_y;
        for (int y = 0; y < oh; ++y)
            for (int x = 0; x < ow; ++x) {
                float lox = 1e30f, hix = -1e30f, loy = 1e30f, hiy = -1e30f;
                for (int a = 0; a < 3; ++a)
                    for (int b = 0; b < 3; ++b) {
                        const float mx = Mx[(size_t)(y + a) * EW + (x + b)], my = My[(size_t)(y + a) * EW + (x + b)];
                        lox = std::min(lox, mx); hix = std::max(hix, mx);
                        loy = std::min(loy, my); hiy = std::max(hiy, my);
                    }
                const float ex = hix - lox, ey = hiy - loy;
                uint16_t *t = &(*tex)[((size_t)y * ow + x) * 4];
                t[0] = f2h_trunc(Mx[(size_t)(y + 1) * EW + (x + 1)]);
                t[1] = f2h_trunc(My[(size_t)(y + 1) * EW + (x + 1)]);
                t[2] = f2h_trunc(std::sqrt(ex * ex + ey * ey));
                t[3] = 0;
                F.dx(y, x) = h2f(t[0]) * (float)P.W;   // texture units -> raw px
                F.dy(y, x) = h2f(t[1]) * (float)P.H;
            }
        F.sabre_tex = tex;
        F.sabre_tw = ow;
        F.sabre_th = oh;
        return F;
    }
    // ---- this app's raw tile grid: tile (tx, ty) reads the texel holding its centre (16 px tiles: texel (tx, ty))
    const int ts = std::max(1, raw_tile);
    const int nx = (P.W + ts - 1) / ts, ny = (P.H + ts - 1) / ts;
    FlowField F(ny, nx);
    F.tile_off_x = 2 * grid_x;   // texel (tx, ty) covers raw [16 tx - 2 grid_x, ...)
    F.tile_off_y = 2 * grid_y;
    for (int ty = 0; ty < ny; ++ty) {
        const int iy = ga_clampi((int)std::floor(((float)ty + 0.5f) * (float)ts * 0.5f / (float)S), 0, oh - 1);
        for (int tx = 0; tx < nx; ++tx) {
            const int ix = ga_clampi((int)std::floor(((float)tx + 0.5f) * (float)ts * 0.5f / (float)S), 0, ow - 1);
            F.dx(ty, tx) = 2.0f * out.at(0, ix, iy);   // gray px -> raw px
            F.dy(ty, tx) = 2.0f * out.at(1, ix, iy);
        }
    }
    return F;
}

}  // namespace ga84
}  // namespace hhsr
