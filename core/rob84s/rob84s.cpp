// rob84s.cpp - "GCam SABRE Robustness": the SABRE replica's robustness passes on this app's frames and flow (rob84s.h).
// Every per-pixel value comes from core/gcam84/sabre (the replica's own code, unchanged): sb84_guide_pixel,
// sb84_baseref_pixel, sb84_reject_pixel, sb84_dilate_pixel over the GPU model of sb84_gpu_model.h and the ALU tables of
// Resources/gcam84/sabre84_alu.bin; unblocker84 for the unblocker map. This file only builds the replica's inputs
// (sensor values, uniforms, noise LUT, flow texture) the way core/gcam84/sabre/sabre84_engine.cpp + cpu/shot84.cpp do.
// Strict FP: no contraction (the CPU twin must round like the GPU model).
#if defined(__clang__)
#pragma clang fp contract(off)
#pragma STDC FP_CONTRACT OFF
#endif
#include "rob84s.h"

#include <algorithm>
#include <cfloat>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>

#include "../gcam84/sabre/cpu/unblocker84.h"
#include "../gcam84/sabre/sabre84_alu.h"
#include "../gcam84/sabre/sabre84_device.h"
#ifdef __APPLE__
#include "../gcam84/sabre/sabre84_metal.h"
#endif
#include "../parallel.h"
#include "../rob84s_fetch_shared.h"

namespace rob84s {

using hhsr::Config;
using hhsr::FlowField;
using hhsr::Image;
using sabre84::SbBuf84;

namespace {

// ---------------------------------------------------------------- GCam 8.4.167 values (the replica's defaults)
// The replica reads these from libgcastartup.so 8.4.167 at run time; the numbers are the user-approved rob84s constants.
constexpr float kMultRgb = 0.07f;        // color_difference_multiplier.x  (merge params p14)
constexpr float kMultGreen = 0.35f;      // color_difference_multiplier.y  (p15)
constexpr float kBoost = 6.0f;           // extra_motion_robustness_boost (p16)
constexpr float kBoostVar = 25.0f;       // motion_robustness_boost_variance_threshold (p17)
constexpr float kMotionFactor = 1e-4f;   // motion threshold factor (p18); threshold = (2016 / guide width) x it
constexpr float kUnbFactor = 1e-4f;      // unblocker_reduction_threshold factor
constexpr float kUnbScale = 0.2f;        // unblocker scale
constexpr float kUnbOffset = 0.45f;      // unblocker offset
constexpr float kFvsGreen = 0.211665f;   // kFilterVarianceScale, green-only (non-REJECTION_ONLY rejection shader)
constexpr float kFvsRgb = 0.0898866f;    // kFilterVarianceScale, RGB
constexpr float kGreenRatio = 3.0f;      // guide green-only trigger
constexpr float kDilateBias = 0.2f;      // dilate: 1 - (sum - bias) / div
constexpr float kDilateDiv = 2.0f;

inline float pick(float v, float d) { return v >= 0.0f ? v : d; }

// ---------------------------------------------------------------- gpu::rtz_f / gpu::frag_tc (sabre84_engine.cpp)
float rtz_f(double v) {
    float r = (float)v;
    if (std::fabs((double)r) > std::fabs(v)) r = std::nextafter(r, 0.0f);
    return r;
}
float frag_tc(int x, int n) {
    const double a = (double)rtz_f(1.0 / (2.0 * (double)n));
    float i = rtz_f(((double)(x & ~1) + 0.5) * a);
    if (x & 1) i = rtz_f((double)i + a);
    return i * 2.0f;
}
std::vector<float> tc_table(int n) {
    std::vector<float> t((size_t)std::max(n, 0));
    for (int x = 0; x < n; ++x) t[(size_t)x] = frag_tc(x, n);
    return t;
}

// ---------------------------------------------------------------- MergeRaw tile layout (cpu/shot84.cpp make_tile_layout)
inline int half_floor(int v) { return (v < 0 ? v + 1 : v) >> 1; }
inline int div0(int a, int b) { return b ? a / b : 0; }
void layout_tw_th(int gw, int gh, int tile, int stride, int &tw, int &th) {
    const int ovl = stride - tile;
    const int pad = tile - ((ovl == 0 || stride < tile) ? 1 : 0);
    tw = std::max(1, div0(gw + pad + 3, stride));
    th = std::max(1, div0(gh + pad + 1, stride));
    if (th & 1) th += 1;   // the offsets the layout also moves do not enter the flow texture's size / scale
}

// ---------------------------------------------------------------- noise LUT (cpu/shot84.cpp noise_lut84, verbatim)
std::vector<float> normal_samples(int n) {
    std::vector<float> z((size_t)n, 0.0f);
    const float half_n = (float)(n >> 1);
    for (int i = 0; i < (n >> 1); ++i) {
        uint32_t q = 0, mask = 0x80000000u;
        for (uint32_t t = (uint32_t)i; t != 0; t >>= 1) {
            if (t & 1) q ^= mask;
            mask |= mask >> 1;
        }
        const float u1 = ((float)i + 0.5f) / half_n;
        const float l = (float)std::log((double)u1);
        const float r = std::sqrt(l * -2.0f);
        const float a2 = (float)q * 2.3283064365386963e-10f;
        const float ang = (float)((double)a2 * 6.283185307179586);
        const float sn = (float)std::sin((double)ang), cs = (float)std::cos((double)ang);
        z[2 * i] = r * sn;
        z[2 * i + 1] = r * cs;
    }
    return z;
}
void lut_row(const float shot[4], const float read[4], float *row) {
    const int cols = 10, samples = 64;
    static const std::vector<float> z = normal_samples(samples);
    for (int i = 0; i < cols; ++i) {
        const float x = (float)i / (float)(cols - 1), lin = x * x;
        float var[4];
        for (int c = 0; c < 4; ++c) {
            const float sd = std::sqrt(read[c] + std::fmax(lin, 0.0f) * shot[c]);
            float acc = 0.0f;
            for (int k = 0; k < samples; ++k) {
                const float v = std::sqrt(std::fmax(lin + sd * z[k], 0.0f));
                const float d = v - x;
                acc = acc + d * d;
            }
            var[c] = acc / (float)samples;
        }
        row[i * 4 + 0] = var[0];
        row[i * 4 + 1] = (var[1] + var[2]) * 0.25f;
        row[i * 4 + 2] = var[3];
        row[i * 4 + 3] = 0.f;
    }
}

// ---------------------------------------------------------------- CPU device: the same per-pixel functions, row-parallel
class CpuDevice84 : public sabre84::SabreDevice84 {
public:
    const char *name() const override { return "CPU"; }
    SbBuf84 alloc(size_t bytes) override {
        void *p = std::calloc(std::max<size_t>(bytes, 16), 1);
        SbBuf84 b;
        if (!p) return b;
        b.handle = p;
        b.cpu = p;
        b.bytes = bytes;
        return b;
    }
    void release(SbBuf84 &b) override {
        std::free(b.handle);
        b = SbBuf84();
    }
    void guide(const Sb84GuideP &p, SbBuf84 alu, SbBuf84 raw, SbBuf84 lut, SbBuf84 tcx, SbBuf84 tcy, SbBuf84 g,
               SbBuf84 cov) override {
        const sb84_u8 *A = (const sb84_u8 *)alu.cpu;
        const float *tx = (const float *)tcx.cpu, *ty = (const float *)tcy.cpu;
        hhsr::parallel_rows(p.GH, 0, [&](int y) {
            for (int x = 0; x < p.GW; ++x) {
                sb84_u32 g4[4], cc = 0;
                sb84_guide_pixel(A, p, (const sb84_u16 *)raw.cpu, (const float *)lut.cpu, tx[x], ty[y], g4, cc);
                const size_t i = (size_t)y * p.GW + x;
                for (int c = 0; c < 4; ++c) ((uint16_t *)g.cpu)[i * 4 + c] = (uint16_t)g4[c];
                ((uint32_t *)cov.cpu)[i] = cc;
            }
        });
    }
    void baseref(const Sb84BaseRefP &p, SbBuf84 alu, SbBuf84 guide0, SbBuf84 tcx, SbBuf84 tcy, SbBuf84 out) override {
        const sb84_u8 *A = (const sb84_u8 *)alu.cpu;
        const float *tx = (const float *)tcx.cpu, *ty = (const float *)tcy.cpu;
        hhsr::parallel_rows(p.GH, 0, [&](int y) {
            for (int x = 0; x < p.GW; ++x) {
                sb84_u32 o4[4];
                sb84_baseref_pixel(A, p, (const sb84_u16 *)guide0.cpu, tx[x], ty[y], o4);
                const size_t i = (size_t)y * p.GW + x;
                for (int c = 0; c < 4; ++c) ((uint16_t *)out.cpu)[i * 4 + c] = (uint16_t)o4[c];
            }
        });
    }
    void reject(const Sb84RejectP &p, SbBuf84 alu, SbBuf84 baseref, SbBuf84 alt, SbBuf84 flow, SbBuf84 unb, SbBuf84 lut,
                SbBuf84 tcx, SbBuf84 tcy, SbBuf84 rej) override {
        const sb84_u8 *A = (const sb84_u8 *)alu.cpu;
        const float *tx = (const float *)tcx.cpu, *ty = (const float *)tcy.cpu;
        hhsr::parallel_rows(p.GH, 0, [&](int y) {
            for (int x = 0; x < p.GW; ++x)
                ((uint8_t *)rej.cpu)[(size_t)y * p.GW + x] = (uint8_t)sb84_reject_pixel(
                    A, p, (const sb84_u16 *)baseref.cpu, (const sb84_u16 *)alt.cpu, (const sb84_u16 *)flow.cpu,
                    (const sb84_u8 *)unb.cpu, (const float *)lut.cpu, tx[x], ty[y]);
        });
    }
    void dilate(const Sb84DilateP &p, SbBuf84 alu, SbBuf84 rej, SbBuf84 tqx, SbBuf84 tqy, SbBuf84 dil) override {
        const sb84_u8 *A = (const sb84_u8 *)alu.cpu;
        const float *tx = (const float *)tqx.cpu, *ty = (const float *)tqy.cpu;
        hhsr::parallel_rows(p.QH, 0, [&](int y) {
            for (int x = 0; x < p.QW; ++x)
                ((uint8_t *)dil.cpu)[(size_t)y * p.QW + x] =
                    (uint8_t)sb84_dilate_pixel(A, p, (const sb84_u8 *)rej.cpu, tx[x], ty[y]);
        });
    }
    // not used by the robustness
    void accum(const Sb84AccumP &, SbBuf84, SbBuf84, SbBuf84, SbBuf84, SbBuf84) override {}
    void merge(const Sb84MergeP &, SbBuf84, SbBuf84, SbBuf84, SbBuf84, SbBuf84, SbBuf84, SbBuf84, SbBuf84) override {}
    void norm(const Sb84NormP &, SbBuf84, SbBuf84, SbBuf84, SbBuf84, SbBuf84, SbBuf84) override {}
    void commit() override {}
    bool wait(std::string *) override { return true; }
};

// ---------------------------------------------------------------- the merge's fetch table (rob84s_fetch_shared.h)
std::mutex g_tail_mu;
std::vector<float> g_unorm8;   // the replica's filtered-unorm8 table (ALU blob, SB84_H_UNORM8)
int g_qw = 0, g_qh = 0;
std::vector<float> g_tail;
int g_tail_ow = -1, g_tail_oh = -1, g_tail_qw = -1, g_tail_qh = -1;

// one device for the process: Metal on Apple (the replica's kernels, compiled once at run time with fast math off),
// else / if that fails the CPU
std::mutex g_dev_mu;
std::unique_ptr<sabre84::SabreDevice84> g_dev;
sabre84::SabreDevice84 *shared_device() {
    std::lock_guard<std::mutex> lk(g_dev_mu);
    if (g_dev) return g_dev.get();
#ifdef __APPLE__
    std::string mw;
    g_dev = sabre84::make_metal_device(&mw);
    if (!g_dev) std::fprintf(stderr, "[rob84s] Metal device unavailable (%s); CPU\n", mw.c_str());
#endif
    if (!g_dev) g_dev.reset(new CpuDevice84());
    return g_dev.get();
}

}  // namespace

// ---------------------------------------------------------------- per burst state
struct Shot {
    int W = 0, H = 0, GW = 0, GH = 0, QW = 0, QH = 0;
    int bayer = 1;              // 1 RGGB, 2 BGGR, 3 GRBG, 4 GBRG
    int site[4] = {0, 1, 2, 3}; // CFA site (y * 2 + x) of R, G (R row), G (B row), B
    int white = 0;
    float black_ch[4] = {0, 0, 0, 0};   // black level of channel R, G, G, B
    float wb[4] = {1, 1, 1, 1};         // AwbInfo gains of the base frame R, G, G, B (= 1 / AsShotNeutral)
    float noise_s = 0, noise_o = 0;     // DNG NoiseProfile (green pair)
    double ms_ref = 0, iso_ref = 0;     // base frame exposure (ms) and ISO
    float exposure_ref = 0;             // fallback when the frame has no shutter / ISO: shutter x ISO
    bool unblocker = true;
    // robustness values (GCam's or the Settings ones)
    float mult_rgb = 0, mult_green = 0, boost = 0, boost_var = 0, motion_factor = 0, motion_thresh = 0, unb_factor = 0,
          unb_thresh = 0, unb_scale = 0, unb_offset = 0, fvs_green = 0, fvs_rgb = 0, green_ratio = 0, dilate_bias = 0,
          dilate_div = 0, noise_mult = 1, inv_div = 0.5f;
    std::string device;
    bool dn_loader = false;   // the base frame's sensor values came from the loader (else recovered)
    // device + buffers (the frame passes reuse them; frame_weight runs one frame at a time)
    sabre84::SabreDevice84 *dev = nullptr;   // shared_device(): one per process (the Metal kernels compile once)
    mutable std::mutex mu;
    SbBuf84 alu, tgx, tgy, tqx, tqy, unb, baseref, alt, cov, rej, dil, rawk, lutk, flow;
    int uw = 0, uh = 0;
    mutable int flow_cap = 0;   // texels the flow buffer holds
    ~Shot() {
        if (!dev) return;
        std::string w;
        dev->wait(&w);
        for (SbBuf84 *b : {&alu, &tgx, &tgy, &tqx, &tqy, &unb, &baseref, &alt, &cov, &rej, &dil, &rawk, &lutk, &flow})
            if (*b) dev->release(*b);
    }
};

namespace {

int bayer_of(const Config &cfg) {
    const int a = cfg.cfa.p[0][0], b = cfg.cfa.p[0][1];
    if (a == 0) return 1;                  // RGGB
    if (a == 2) return 2;                  // BGGR
    return b == 0 ? 3 : 4;                 // GRBG / GBRG
}

// the frame's sensor values (DN, W x H): the loader's copy, else recovered from the normalised values
// (v = max(0, (dn [+ 1e-4] - black) / (white - black) * wb[c] / wb[G]) x exposure gain)
bool sensor_values(const Image &im, const Config &cfg, std::vector<uint16_t> &out) {
    const size_t n = (size_t)im.w * im.h;
    if (im.dn && im.dn->size() == n) {
        out.assign(im.dn->begin(), im.dn->end());
        return true;
    }
    if (im.data.size() < n) return false;
    const float wbg = cfg.white_balance[1] > 0.f ? cfg.white_balance[1] : 1.f;
    const float g = im.raw_gain > 0.f ? im.raw_gain : 1.f;
    float bl[2][2], span[2][2], wbs[2][2];
    for (int i = 0; i < 2; ++i)
        for (int j = 0; j < 2; ++j) {
            const int c = std::max(0, std::min(2, (int)cfg.cfa.p[i][j]));
            bl[i][j] = cfg.has_black_levels ? cfg.black_levels[c] : 0.f;
            span[i][j] = std::max(1.f, cfg.white_level - bl[i][j]);
            const float w = cfg.white_balance[c] / wbg;
            wbs[i][j] = (std::isfinite(w) && w > 0.f) ? w : 1.f;
        }
    out.resize(n);
    hhsr::parallel_rows(im.h, 0, [&](int y) {
        for (int x = 0; x < im.w; ++x) {
            const float v = im.data[(size_t)y * im.w + x] / g;
            const float d = v / wbs[y & 1][x & 1] * span[y & 1][x & 1] + bl[y & 1][x & 1];
            out[(size_t)y * im.w + x] = (uint16_t)std::max(0L, std::min(65535L, std::lround(d)));
        }
    });
    return true;
}

// exposure product X (replica: float(exp_s x 1000) x float(iso / min_iso)); r / X only enter as a pair, so a frame
// without metadata keeps X = 1 (no exposure equalisation)
void exposure_pair(const Shot &s, const Image &im, float &xr, float &xk) {
    if (s.ms_ref > 0.0 && s.iso_ref > 0.0 && im.shutter_s > 0.0 && im.iso > 0.0) {
        const double min_iso = std::min(s.iso_ref, im.iso);
        xr = ((float)(s.ms_ref) * (float)(s.iso_ref / min_iso)) * 1.0f;
        xk = ((float)(im.shutter_s * 1000.0) * (float)(im.iso / min_iso)) * 1.0f;
        return;
    }
    if (s.exposure_ref > 0.f && im.exposure > 0.f) { xr = s.exposure_ref; xk = im.exposure; return; }
    xr = xk = 1.0f;
}

// per-frame uniforms of the replica (cpu/shot84.cpp setup_shot84): gains, black-times-gains, clip point, noise LUT
void frame_uniforms(const Shot &s, float xr, float xk, float gains[4], float blt[4], float &clip, float lut[80]) {
    const float whitef = (float)s.white;
    for (int c = 0; c < 4; ++c) {
        const float bl = s.black_ch[c];
        gains[c] = ((xr * s.wb[c]) / xk) / (whitef - bl);
        blt[c] = (((s.wb[c] * -xr) / xk) * bl) / (whitef - bl);
    }
    const float g1 = (xr * s.wb[1]) / xk;
    if (1.0f <= g1) clip = 3.4028234663852886e+38f;
    else clip = ((g1 + (xr * s.wb[2]) / xk) * 0.5f) * ((float)(s.white - 3) / whitef);
    // noise models per CFA site: the reference frame's DNG model x the AWB gain of the site, then the exposure ratio
    float wb_site[4];
    for (int c = 0; c < 4; ++c) wb_site[s.site[c]] = s.wb[c];
    float rd_ref[4], sh_ref[4], rd_cur[4], sh_cur[4];
    for (int q = 0; q < 4; ++q) {
        const float g = wb_site[q];
        rd_ref[q] = (g * g) * s.noise_o;
        sh_ref[q] = g * s.noise_s;
    }
    const float r = xr / xk, rr = r * r;
    for (int q = 0; q < 4; ++q) { rd_cur[q] = rr * rd_ref[q]; sh_cur[q] = sh_ref[q] * r; }
    float sc[4], of[4];
    for (int c = 0; c < 4; ++c) { sc[c] = sh_ref[s.site[c]]; of[c] = rd_ref[s.site[c]]; }
    lut_row(sc, of, lut);
    for (int c = 0; c < 4; ++c) { sc[c] = sh_cur[s.site[c]]; of[c] = rd_cur[s.site[c]]; }
    lut_row(sc, of, lut + 40);
    if (s.noise_mult != 1.0f)
        for (int i = 0; i < 80; ++i) lut[i] = lut[i] * s.noise_mult;
}

Sb84GuideP guide_params(const Shot &s, const float gains[4], const float blt[4], float clip) {
    Sb84GuideP P;
    std::memset(&P, 0, sizeof P);
    const float gts[4] = {(float)s.GW, (float)s.GH, 1.0f / (float)s.GW, 1.0f / (float)s.GH};
    const float b25[4] = {2.5f / (float)s.W, 2.5f / (float)s.H, 1.0f - 2.5f / (float)s.W, 1.0f - 2.5f / (float)s.H};
    const float nsb[4] = {9.0f / 10.0f, 1.0f / 2.0f, 0.5f / 10.0f, 0.5f / 2.0f};
    for (int i = 0; i < 4; ++i) {
        P.ts[i] = gts[i]; P.gains[i] = gains[i]; P.blt[i] = blt[i]; P.border[i] = b25[i]; P.nsb[i] = nsb[i];
    }
    // the kernel covariance the guide pass also writes is not used here (this app's merge has its own kernels);
    // finite placeholders keep it well defined. The guide values do not depend on them.
    P.cov1[0] = 1.0f; P.cov1[1] = 1.0f; P.cov1[2] = 0.0f; P.cov1[3] = 1.0f;
    P.cov2[0] = 1.0f; P.cov2[1] = 1.0f;
    P.cov_rg_f[0] = 0.0f; P.cov_rg_f[1] = 1.0f; P.cov_rg_f[2] = 0.0f; P.cov_rg_f[3] = 1.0f;
    P.cov_b_f[0] = 0.0f; P.cov_b_f[1] = 1.0f;
    P.clip = clip;
    P.force_rgb = 0.0f;   // force_reference_color_rgb: false in GCam 8.4
    P.green_ratio = s.green_ratio;
    P.W = s.W; P.H = s.H; P.GW = s.GW; P.GH = s.GH;
    P.swz = s.bayer == 2 ? 1 : (s.bayer == 3 ? 2 : (s.bayer == 4 ? 3 : 0));
    P.g01swap = (s.bayer == 2 || s.bayer == 4) ? 1 : 0;
    return P;
}

}  // namespace

std::shared_ptr<Shot> init_shot(const Image &ref, const Config &cfg, std::string *why) {
    auto fail = [&](const std::string &w) -> std::shared_ptr<Shot> {
        if (why) *why = w;
        return nullptr;
    };
    if (ref.c != 1 || ref.h < 16 || ref.w < 16 || !cfg.bayer_mode) return fail("not a Bayer frame");
    auto sp = std::make_shared<Shot>();
    Shot &s = *sp;
    s.W = ref.w & ~1; s.H = ref.h & ~1;
    if (s.W != ref.w || s.H != ref.h) return fail("odd frame size");
    s.GW = s.W / 2; s.GH = s.H / 2;
    s.QW = s.GW / 2; s.QH = s.GH / 2;
    s.bayer = bayer_of(cfg);
    switch (s.bayer) {   // CFA site of R, G in the R row, G in the B row, B (cpu/shot84.cpp)
    case 2: s.site[0] = 3; s.site[1] = 2; s.site[2] = 1; s.site[3] = 0; break;
    case 3: s.site[0] = 1; s.site[1] = 0; s.site[2] = 3; s.site[3] = 2; break;
    case 4: s.site[0] = 2; s.site[1] = 3; s.site[2] = 0; s.site[3] = 1; break;
    default: s.site[0] = 0; s.site[1] = 1; s.site[2] = 2; s.site[3] = 3; break;
    }
    s.white = (int)std::lround(cfg.white_level > 0.f ? cfg.white_level : 65535.f);
    const int chan[4] = {0, 1, 1, 2};
    for (int c = 0; c < 4; ++c) {
        s.black_ch[c] = cfg.has_black_levels ? cfg.black_levels[chan[c]] : 0.f;
        const float w = cfg.white_balance[chan[c]];
        s.wb[c] = (std::isfinite(w) && w > 0.f) ? w : 1.f;
    }
    s.noise_s = cfg.alpha_dng[1];
    s.noise_o = cfg.beta_dng[1];
    s.ms_ref = ref.shutter_s > 0.0 ? ref.shutter_s * 1000.0 : 0.0;
    s.iso_ref = ref.iso;
    s.exposure_ref = ref.exposure;
    s.unblocker = cfg.gcam_rob_unblocker;
    // robustness values: GCam's, or the Settings ones (< 0 = GCam's)
    const float fr2016 = 2016.0f / (float)s.GW;
    s.mult_rgb = pick(cfg.gcam_rob_mult_rgb, kMultRgb);
    s.mult_green = pick(cfg.gcam_rob_mult_green, kMultGreen);
    s.boost = pick(cfg.gcam_rob_boost, kBoost);
    s.boost_var = pick(cfg.gcam_rob_boost_var, kBoostVar);
    s.motion_factor = pick(cfg.gcam_rob_motion_factor, kMotionFactor);
    s.motion_thresh = fr2016 * s.motion_factor;
    s.unb_factor = pick(cfg.gcam_rob_unb_factor, kUnbFactor);
    s.unb_thresh = fr2016 * s.unb_factor;
    s.unb_scale = pick(cfg.gcam_rob_unb_scale, kUnbScale);
    s.unb_offset = pick(cfg.gcam_rob_unb_offset, kUnbOffset);
    s.fvs_green = pick(cfg.gcam_rob_fvs_green, kFvsGreen);
    s.fvs_rgb = pick(cfg.gcam_rob_fvs_rgb, kFvsRgb);
    s.green_ratio = pick(cfg.gcam_rob_green_ratio, kGreenRatio);
    s.dilate_bias = pick(cfg.gcam_rob_dilate_bias, kDilateBias);
    s.dilate_div = cfg.gcam_rob_dilate_div > 0.0f ? cfg.gcam_rob_dilate_div : kDilateDiv;
    s.inv_div = cfg.gcam_rob_dilate_div > 0.0f ? 1.0f / cfg.gcam_rob_dilate_div : 0.5f;   // GCam: r / 2 == r * 0.5
    s.noise_mult = pick(cfg.gcam_rob_noise_mult, 1.0f);
    // ---- ALU tables
    std::string alu_path = cfg.gcam_rob_alu_path;
    if (alu_path.empty())
        if (const char *e = std::getenv("ROB84_ALU")) alu_path = e;
    if (alu_path.empty()) return fail("sabre84_alu.bin path not set");
    sabre84::AluBlob84 blob;
    std::string w;
    if (!blob.open(alu_path, &w)) return fail(w);
    // ---- device: Metal on Apple (the replica's kernels, fast math off), else the CPU
    s.dev = shared_device();
    s.device = s.dev->name();
    sabre84::SabreDevice84 &D = *s.dev;
    const size_t gpx = (size_t)s.GW * s.GH, qpx = (size_t)s.QW * s.QH, rpx = (size_t)s.W * s.H;
    s.alu = D.alloc(blob.raw_bytes());
    if (!s.alu) return fail("out of memory (ALU tables)");
    if (!blob.inflate_into(s.alu.cpu, s.alu.bytes, &w)) return fail(w);
    const sb84_u8 *alu_c = (const sb84_u8 *)s.alu.cpu;
    {   // the merge's filtered-unorm8 table
        std::lock_guard<std::mutex> lk(g_tail_mu);
        g_unorm8.resize(ROB84S_UNORM8_N);
        for (int q = 0; q < ROB84S_UNORM8_N; ++q) g_unorm8[(size_t)q] = sb84_alu_f32(alu_c, SB84_H_UNORM8, (sb84_u32)q);
        g_qw = s.QW;
        g_qh = s.QH;
        g_tail_ow = -1;
    }
    const std::vector<float> tgx = tc_table(s.GW), tgy = tc_table(s.GH), tqx = tc_table(s.QW), tqy = tc_table(s.QH);
    s.tgx = D.alloc(tgx.size() * 4); s.tgy = D.alloc(tgy.size() * 4);
    s.tqx = D.alloc(tqx.size() * 4); s.tqy = D.alloc(tqy.size() * 4);
    s.baseref = D.alloc(gpx * 8); s.alt = D.alloc(gpx * 8); s.cov = D.alloc(gpx * 4);
    s.rej = D.alloc(gpx); s.dil = D.alloc(qpx); s.rawk = D.alloc(rpx * 2); s.lutk = D.alloc(80 * 4);
    SbBuf84 guide0 = D.alloc(gpx * 8);
    if (!s.tgx || !s.tgy || !s.tqx || !s.tqy || !s.baseref || !s.alt || !s.cov || !s.rej || !s.dil || !s.rawk || !s.lutk ||
        !guide0)
        return fail("out of memory");
    std::memcpy(s.tgx.cpu, tgx.data(), tgx.size() * 4);
    std::memcpy(s.tgy.cpu, tgy.data(), tgy.size() * 4);
    std::memcpy(s.tqx.cpu, tqx.data(), tqx.size() * 4);
    std::memcpy(s.tqy.cpu, tqy.data(), tqy.size() * 4);
    // ---- the base frame's sensor values (into the frame buffer: the base guide reads them from there)
    std::vector<uint16_t> dn;
    if (!sensor_values(ref, cfg, dn)) return fail("no reference pixels");
    s.dn_loader = ref.dn && ref.dn->size() == rpx;
    std::memcpy(s.rawk.cpu, dn.data(), rpx * 2);
    // ---- unblocker map (cpu/unblocker84; Config::gcam_rob_unblocker off = all zero: never caps a weight)
    {
        float black_site[4], S4[4], O4[4];
        for (int c = 0; c < 4; ++c) black_site[s.site[c]] = s.black_ch[c];
        for (int c = 0; c < 4; ++c) { S4[c] = s.noise_s; O4[c] = s.noise_o; }
        const sabre84::Unblocker84Params up = sabre84::unblocker84_params_from_dng(
            (sabre84::Cfa84)s.bayer, black_site, s.white, S4, O4, 8, s.unb_scale, s.unb_offset);
        std::vector<uint8_t> unb;
        sabre84::unblocker84(dn.data(), s.W, s.H, s.W, up, unb, s.uw, s.uh);
        if (!s.unblocker) std::fill(unb.begin(), unb.end(), (uint8_t)0);
        s.unb = D.alloc((size_t)std::max(1, s.uw * s.uh));
        if (!s.unb) return fail("out of memory");
        if (s.uw * s.uh > 0) std::memcpy(s.unb.cpu, unb.data(), (size_t)s.uw * s.uh);
    }
    // ---- base guide + base reference filter
    float gains[4], blt[4], clip, lut[80];
    float xr = 1.0f, xk = 1.0f;
    exposure_pair(s, ref, xr, xk);
    frame_uniforms(s, xr, xk, gains, blt, clip, lut);
    std::memcpy(s.lutk.cpu, lut, sizeof lut);
    Sb84BaseRefP BP;
    std::memset(&BP, 0, sizeof BP);
    BP.ts[0] = (float)s.GW; BP.ts[1] = (float)s.GH; BP.ts[2] = 1.0f / (float)s.GW; BP.ts[3] = 1.0f / (float)s.GH;
    BP.GW = s.GW; BP.GH = s.GH;
    D.guide(guide_params(s, gains, blt, clip), s.alu, s.rawk, s.lutk, s.tgx, s.tgy, guide0, s.cov);
    D.baseref(BP, s.alu, guide0, s.tgx, s.tgy, s.baseref);
    D.commit();
    if (!D.wait(&w)) {
        D.release(guide0);
        return fail("GPU: " + w);
    }
    D.release(guide0);
    merge_tail((int)std::lround((double)s.W * (double)cfg.scale), (int)std::lround((double)s.H * (double)cfg.scale));
    std::fprintf(stderr, "[rob84s] %s\n", describe(s).c_str());
    return sp;
}

Image frame_weight(const Image &comp, const Shot &cs, const FlowField &flow, int tile_size, const Config &cfg) {
    (void)cfg;
    Shot &s = const_cast<Shot &>(cs);   // device buffers are reused frame by frame (under s.mu)
    if (comp.w != s.W || comp.h != s.H || tile_size < 4 || flow.nx <= 0 || flow.ny <= 0 ||
        flow.flow.size() < (size_t)flow.nx * flow.ny * 2)
        return Image();
    std::lock_guard<std::mutex> lk(s.mu);
    sabre84::SabreDevice84 &D = *s.dev;
    const size_t gpx = (size_t)s.GW * s.GH, rpx = (size_t)s.W * s.H;
    (void)gpx;
    // ---- sensor values + uniforms of this frame
    std::vector<uint16_t> dn;
    if (!sensor_values(comp, cfg, dn)) return Image();
    std::memcpy(s.rawk.cpu, dn.data(), rpx * 2);
    std::vector<uint16_t>().swap(dn);
    float gains[4], blt[4], clip, lut[80];
    float xr = 1.0f, xk = 1.0f;
    exposure_pair(s, comp, xr, xk);
    frame_uniforms(s, xr, xk, gains, blt, clip, lut);
    std::memcpy(s.lutk.cpu, lut, sizeof lut);
    // ---- flow texture (the replica's ConvertAlignment layout, as its "88759c3 grid" mode builds it): texel t = this
    // app's tile t (tiles of S = tile_size / 2 guide px, the frame's grid offset = flow_scale_offset.zw), xy = the
    // vector in texture units (raw px / W, / H), z = the 3x3 extent (max - min per axis, then the length); fp16 toward 0
    // "SABRE Alignment and Flow" (Config::ga84_align_enabled): the frame carries the replica's own flow texture
    // (FlowField::sabre_tex, its ConvertAlignment output on the replica's flow grid): used as is.
    const bool sabre_flow = flow.sabre_tex && flow.sabre_tw > 0 && flow.sabre_th > 0 &&
                            flow.sabre_tex->size() == (size_t)flow.sabre_tw * flow.sabre_th * 4;
    const int S = sabre_flow ? 8 : std::max(1, tile_size / 2);
    int tw = 0, th = 0;
    if (sabre_flow) { tw = flow.sabre_tw; th = flow.sabre_th; }
    else layout_tw_th(s.GW, s.GH, 2 * S, S, tw, th);
    if (tw * th > s.flow_cap) {
        if (s.flow) D.release(s.flow);
        s.flow = D.alloc((size_t)tw * th * 8);
        if (!s.flow) return Image();
        s.flow_cap = tw * th;
    }
    if (sabre_flow) std::memcpy(s.flow.cpu, flow.sabre_tex->data(), (size_t)tw * th * 8);
    else {
        const int nx = flow.nx, ny = flow.ny;
        std::vector<float> ux((size_t)nx * ny), uy((size_t)nx * ny);
        for (int ty = 0; ty < ny; ++ty)
            for (int tx = 0; tx < nx; ++tx) {
                float dx = flow.dx(ty, tx), dy = flow.dy(ty, tx);
                if (flow.has_global_h) {   // this app's global pre-warp, folded in at the tile centre
                    const float cx = ((float)tx + 0.5f) * (float)tile_size - (float)flow.tile_off_x;
                    const float cy = ((float)ty + 0.5f) * (float)tile_size - (float)flow.tile_off_y;
                    float hx, hy;
                    hhsr::apply_homography(flow.global_h, cx + dx, cy + dy, hx, hy);
                    dx = hx - cx;
                    dy = hy - cy;
                }
                ux[(size_t)ty * nx + tx] = dx / (float)s.W;
                uy[(size_t)ty * nx + tx] = dy / (float)s.H;
            }
        auto cl = [](int v, int n) { return v < 0 ? 0 : (v > n - 1 ? n - 1 : v); };
        uint16_t *t = (uint16_t *)s.flow.cpu;
        for (int ty = 0; ty < th; ++ty)
            for (int tx = 0; tx < tw; ++tx) {
                const int X = cl(tx, nx), Y = cl(ty, ny);
                float lox = 1e30f, hix = -1e30f, loy = 1e30f, hiy = -1e30f;
                for (int a = -1; a <= 1; ++a)
                    for (int b = -1; b <= 1; ++b) {
                        const size_t i = (size_t)cl(Y + a, ny) * nx + cl(X + b, nx);
                        lox = std::min(lox, ux[i]); hix = std::max(hix, ux[i]);
                        loy = std::min(loy, uy[i]); hiy = std::max(hiy, uy[i]);
                    }
                const float ex = hix - lox, ey = hiy - loy;
                uint16_t *o = &t[((size_t)ty * tw + tx) * 4];
                o[0] = (uint16_t)sb84_f2h(ux[(size_t)Y * nx + X], true);
                o[1] = (uint16_t)sb84_f2h(uy[(size_t)Y * nx + X], true);
                o[2] = (uint16_t)sb84_f2h(std::sqrt(ex * ex + ey * ey), true);
                o[3] = 0;
            }
    }
    // ---- uniforms (sabre84_engine.cpp reject_params / DP)
    Sb84RejectP R;
    std::memset(&R, 0, sizeof R);
    const float gts[4] = {(float)s.GW, (float)s.GH, 1.0f / (float)s.GW, 1.0f / (float)s.GH};
    const float b15[4] = {1.5f / (float)s.W, 1.5f / (float)s.H, 1.0f - 1.5f / (float)s.W, 1.0f - 1.5f / (float)s.H};
    const float nsb[4] = {9.0f / 10.0f, 1.0f / 2.0f, 0.5f / 10.0f, 0.5f / 2.0f};
    for (int i = 0; i < 4; ++i) { R.ts[i] = gts[i]; R.nsb[i] = nsb[i]; R.border[i] = b15[i]; }
    const float L_ = (float)S;
    R.fso[0] = (float)s.GW / (L_ * (float)tw);
    R.fso[1] = (float)s.GH / (L_ * (float)th);
    R.fso[2] = (float)(flow.tile_off_x / 2) * (1.0f / (float)s.GW);   // the frame's grid offset, guide px
    R.fso[3] = (float)(flow.tile_off_y / 2) * (1.0f / (float)s.GH);
    R.unb_scale[0] = R.unb_scale[1] = 1.0f;
    R.unb_thresh = s.unb_thresh;
    R.boost = s.boost; R.boost_var = s.boost_var; R.motion_thresh = s.motion_thresh;
    R.cdm[0] = s.mult_rgb; R.cdm[1] = s.mult_green;
    R.k_green = s.fvs_green; R.k_rgb = s.fvs_rgb;
    R.W = s.W; R.H = s.H; R.GW = s.GW; R.GH = s.GH; R.tw = tw; R.th = th; R.uw = s.uw; R.uh = s.uh;
    Sb84DilateP DP;
    std::memset(&DP, 0, sizeof DP);
    for (int i = 0; i < 4; ++i) DP.ts[i] = gts[i];
    DP.bias = s.dilate_bias; DP.inv_div = s.inv_div; DP.GW = s.GW; DP.GH = s.GH; DP.QW = s.QW; DP.QH = s.QH;
    // ---- guide of this frame, rejection, dilate
    D.guide(guide_params(s, gains, blt, clip), s.alu, s.rawk, s.lutk, s.tgx, s.tgy, s.alt, s.cov);
    D.reject(R, s.alu, s.baseref, s.alt, s.flow, s.unb, s.lutk, s.tgx, s.tgy, s.rej);
    D.dilate(DP, s.alu, s.rej, s.tqx, s.tqy, s.dil);
    D.commit();
    std::string w;
    if (!D.wait(&w)) {
        std::fprintf(stderr, "[rob84s] GPU: %s\n", w.c_str());
        return Image();
    }
    if (const char *dd = std::getenv("ROB84S_DUMP_DIR")) {   // PC verification: this frame's rejection / dilated codes
        static int fidx = 0;
        char fn[1024];
        std::snprintf(fn, sizeof fn, "%s/frame%02d.bin", dd, ++fidx);
        if (FILE *f = std::fopen(fn, "wb")) {
            const int hdr[8] = {flow.nx, flow.ny, tile_size, s.QW, s.QH, s.GW, flow.tile_off_x, flow.tile_off_y};
            const float ratio = xr / xk;   // (the injection reader's slot after the header)
            std::fwrite(hdr, 4, 8, f);
            std::fwrite(&ratio, 4, 1, f);
            std::fwrite(flow.flow.data(), 4, (size_t)flow.nx * flow.ny * 2, f);
            std::fwrite(s.rej.cpu, 1, (size_t)s.GW * s.GH, f);
            std::fwrite(s.dil.cpu, 1, (size_t)s.QW * s.QH, f);
            const int tdim[2] = {tw, th};   // the flow texture the rejection read
            std::fwrite(tdim, 4, 2, f);
            std::fwrite(s.flow.cpu, 2, (size_t)tw * th * 4, f);
            std::fclose(f);
        }
    }
    Image q(s.QH, s.QW, 1);
    const uint8_t *d8 = (const uint8_t *)s.dil.cpu;
    for (size_t i = 0; i < q.data.size(); ++i) q.data[i] = (float)d8[i] / 255.0f;
    return q;
}

const std::vector<float> &merge_tail(int OW, int OH) {
    std::lock_guard<std::mutex> lk(g_tail_mu);
    if (g_unorm8.empty() || OW <= 0 || OH <= 0) {
        g_tail.clear();
        return g_tail;
    }
    if (OW == g_tail_ow && OH == g_tail_oh && g_qw == g_tail_qw && g_qh == g_tail_qh) return g_tail;
    g_tail.assign((size_t)2 + ROB84S_UNORM8_N + OW + OH, 0.0f);
    g_tail[0] = (float)OW;
    g_tail[1] = (float)OH;
    std::memcpy(&g_tail[2], g_unorm8.data(), (size_t)ROB84S_UNORM8_N * 4);
    float *xq = &g_tail[(size_t)2 + ROB84S_UNORM8_N], *yq = xq + OW;
    for (int x = 0; x < OW; ++x) {
        const Sb84Fix f = sb84_fixcoord(frag_tc(x, OW), g_qw);
        xq[x] = (float)(f.i0 * 256 + f.k);
    }
    for (int y = 0; y < OH; ++y) {
        const Sb84Fix f = sb84_fixcoord(frag_tc(y, OH), g_qh);
        yq[y] = (float)(f.i0 * 256 + f.k);
    }
    g_tail_ow = OW; g_tail_oh = OH; g_tail_qw = g_qw; g_tail_qh = g_qh;
    return g_tail;
}

float exposure_gain(const Image &ref, const Image &comp) {
    Shot s;
    s.ms_ref = ref.shutter_s > 0.0 ? ref.shutter_s * 1000.0 : 0.0;
    s.iso_ref = ref.iso;
    s.exposure_ref = ref.exposure;
    float xr = 1.0f, xk = 1.0f;
    exposure_pair(s, comp, xr, xk);
    return xr / xk;
}

const std::vector<float> *tail_for_mask(int qw, int qh) {
    std::lock_guard<std::mutex> lk(g_tail_mu);
    if (g_tail.empty() || qw != g_tail_qw || qh != g_tail_qh) return nullptr;
    return &g_tail;
}

std::string describe(const Shot &s) {
    char b[1024];
    std::snprintf(b, sizeof b,
                  "GCam robustness (SABRE replica passes, %s, sensor values %s): %dx%d bayer %d white %d wb %.6g/%.6g/%.6g noise %.6g/%.6g "
                  "| mult %.4g/%.4g boost %.4g var %.4g motion %.3g unb %s factor %.3g scale %.4g offset %.4g "
                  "fvs %.6g/%.6g green ratio %.4g dilate %.4g/%.4g noise x%.4g",
                  s.device.c_str(), s.dn_loader ? "from the loader" : "recovered", s.W, s.H, s.bayer, s.white, s.wb[0], s.wb[1], s.wb[3], s.noise_s, s.noise_o,
                  s.mult_rgb, s.mult_green, s.boost, s.boost_var, s.motion_factor, s.unblocker ? "on" : "OFF",
                  s.unb_factor, s.unb_scale, s.unb_offset, s.fvs_green, s.fvs_rgb, s.green_ratio, s.dilate_bias,
                  s.dilate_div, s.noise_mult);
    return b;
}

}  // namespace rob84s
