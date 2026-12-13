// rob84s.cpp - "Newer Robustness (8.4)": RCam 8.4.167 MFM's robustness passes on this app's frames and the 6.3 path's
// flow texture (rob84s.h). Every per-pixel value comes from core/rcam84/mfm (the 8.4 replica's own code, unchanged):
// sb84_guide_pixel, sb84_baseref_pixel, sb84_reject_pixel, sb84_dilate_pixel over the GPU model of sb84_gpu_model.h and
// the ALU tables of Resources/rcam84/mfm84_alu.bin; unblocker84 for the unblocker map. This file only builds the
// replica's inputs (sensor values, uniforms, noise LUT) the way the replica's cpu/shot84.cpp setup_shot84 does.
// Two variants, as rob63s: the fast one (default; !Config::rcam63_rob_exact) runs the SB84_FAST kernels (native math,
// float filtering, no ALU tables -- Metal with fast math; the PC's CPU twin is rob84s_fastcpu.cpp with
// -DROB84S_FAST_CPU), the exact one the GPU model above (0 px vs the 8.4 replica on the same flow).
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

#include "../rcam84/mfm/cpu/unblocker84.h"
#include "../rcam84/mfm/mfm84_alu.h"
#include "../rcam84/mfm/mfm84_device.h"
#ifdef __APPLE__
#include "../rcam84/mfm/mfm84_metal.h"
#endif
#include "../parallel.h"
#if defined(ROB84S_FAST_CPU)
#include "rob84s_fastcpu.h"   // PC: the CPU twin of the fast Metal kernels
#endif

namespace rob84s {

using hhsr::Config;
using hhsr::Image;
using mfm84::SbBuf84;

namespace {

// ---------------------------------------------------------------- RCam 8.4.167 robustness constants (Pixel 3 values)
constexpr float kMultRgb = 0.07f;        // color_difference_multiplier (RGB)
constexpr float kMultGreen = 0.35f;      // color_difference_multiplier (green-only)
constexpr float kBoost = 6.0f;           // extra_motion_robustness_boost
constexpr float kBoostVar = 25.0f;       // motion_robustness_boost_variance_threshold
constexpr float kMotionFactor = 1e-4f;   // motion threshold = (2016 / guide width) x it (UV)
constexpr float kUnbFactor = 1e-4f;      // unblocker_reduction_threshold = (2016 / guide width) x it
constexpr float kUnbScale = 0.2f;        // unblocker scale / offset
constexpr float kUnbOffset = 0.45f;
constexpr float kFvsGreen = 0.211665f;   // kFilterVarianceScale, green-only
constexpr float kFvsRgb = 0.0898866f;    // kFilterVarianceScale, RGB
constexpr float kGreenRatio = 3.0f;      // guide green-only trigger
constexpr float kDilateBias = 0.2f;      // dilate: 1 - (sum - 0.2) / 2
constexpr float kForceRgbSnr = 10.0f;    // force_reference_color_rgb when the base frame's SNR <= 10

// ---------------------------------------------------------------- gpu::rtz_f / gpu::frag_tc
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

// ---------------------------------------------------------------- 8.4 mean signal level + SNR (shot84.cpp, verbatim)
float mean_signal_level(const uint16_t *raw, int W, const int rect[4], int bayer, const float black[4], int white) {
    const int x0 = rect[0], w = rect[1] - rect[0], y0 = rect[2], h = rect[3] - rect[2];
    auto div8 = [](int v) { return (v < 0 ? v + 7 : v) >> 3; };
    const int xs = (x0 + div8(w)) & ~3, xe = (x0 + div8(w * 7)) & ~3;
    const int ys = (y0 + div8(h)) & ~1, ye = (y0 + div8(h * 7)) & ~1;
    const int cols = xe - xs, rows = ye - ys;
    if (cols <= 0 || rows <= 0) return 0.0f;
    const int phase = (bayer == 1 || bayer == 2) ? 1 : 0;   // column of the sampled green on even rows
    const float blk = black[phase];
    int shift = 0;
    if (white > 0x3ff && (unsigned)(white - 1) > 0x7feu) {
        int t = (white - 0x400 >= 0 ? white - 0x400 : white - 1) >> 10;
        do { t >>= 1; ++shift; } while (t != 0);
    }
    std::vector<long long> hist(0x800, 0);
    const int tasks = rows >> 3;
    for (int i = 0; i < tasks; ++i) {
        const uint16_t *row = raw + (size_t)(ys + i * 8) * W + xs;
        for (int x = phase; x < cols; x += 2) {
            int v = row[x];
            if (v > 0x3ff) v = ((v - 0x400) >> shift) + 0x400;
            if (v < 0x800) hist[(size_t)v]++;
        }
    }
    const int n = tasks * (cols >> 1);
    if (n <= 0) return 0.0f;
    const int half = (1 << shift) >> 1;
    double acc = 0.0;
    for (int b = 0; b < 0x800; ++b) {
        const int val = b > 0x3ff ? half + 0x400 + ((b - 0x400) << shift) : b;
        float d = (float)val - blk;
        d = std::fmax(d, 0.0f);
        acc += (double)(std::sqrt(d) * (float)hist[(size_t)b]);
    }
    double m = acc / (double)n;
    m = m * m;
    return (float)(m / (double)((float)white - blk));
}
float estimate_snr(float msl, float scale_g, float offset_g) {
    const float var = offset_g + scale_g * msl;
    return msl / std::sqrt(var);
}

// ---------------------------------------------------------------- noise LUT row (shot84.cpp noise_lut84, verbatim)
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
        z[(size_t)(2 * i)] = r * sn;
        z[(size_t)(2 * i + 1)] = r * cs;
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
                const float v = std::sqrt(std::fmax(lin + sd * z[(size_t)k], 0.0f));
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
class CpuDevice84 : public mfm84::MfmDevice84 {
public:
    explicit CpuDevice84(bool fast = false) : fast_(fast) {}
    bool fast_ = false;   // the SB84_FAST passes (rob84s_fastcpu.cpp; PC builds with ROB84S_FAST_CPU), else the exact ones
    const char *name() const override { return fast_ ? "CPU (fast)" : "CPU (exact)"; }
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
#if defined(ROB84S_FAST_CPU)
        if (fast_) {
            rob84s_fast::guide(&p, A, (const uint16_t *)raw.cpu, (const float *)lut.cpu, tx, ty, (uint16_t *)g.cpu,
                               (uint32_t *)cov.cpu);
            return;
        }
#endif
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
#if defined(ROB84S_FAST_CPU)
        if (fast_) {
            rob84s_fast::baseref(&p, A, (const uint16_t *)guide0.cpu, tx, ty, (uint16_t *)out.cpu);
            return;
        }
#endif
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
#if defined(ROB84S_FAST_CPU)
        if (fast_) {
            rob84s_fast::reject(&p, A, (const uint16_t *)baseref.cpu, (const uint16_t *)alt.cpu, (const uint16_t *)flow.cpu,
                                (const uint8_t *)unb.cpu, (const float *)lut.cpu, tx, ty, (uint8_t *)rej.cpu);
            return;
        }
#endif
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
#if defined(ROB84S_FAST_CPU)
        if (fast_) {
            rob84s_fast::dilate(&p, A, (const uint8_t *)rej.cpu, tx, ty, (uint8_t *)dil.cpu);
            return;
        }
#endif
        hhsr::parallel_rows(p.QH, 0, [&](int y) {
            for (int x = 0; x < p.QW; ++x)
                ((uint8_t *)dil.cpu)[(size_t)y * p.QW + x] =
                    (uint8_t)sb84_dilate_pixel(A, p, (const sb84_u8 *)rej.cpu, tx[x], ty[y]);
        });
    }
    // not used by the robustness (the merge is this app's)
    void accum(const Sb84AccumP &, SbBuf84, SbBuf84, SbBuf84, SbBuf84, SbBuf84) override {}
    void merge(const Sb84MergeP &, SbBuf84, SbBuf84, SbBuf84, SbBuf84, SbBuf84, SbBuf84, SbBuf84, SbBuf84) override {}
    void norm(const Sb84NormP &, SbBuf84, SbBuf84, SbBuf84, SbBuf84, SbBuf84, SbBuf84) override {}
    void commit() override {}
    bool wait(std::string *) override { return true; }
};

// one device per variant for the process (as rob63s): Metal on Apple (the 8.4 kernels, compiled once at run time:
// exact = the GPU model with fast math off, fast = SB84_FAST with fast math), else / if that fails the CPU (the exact
// passes; the fast ones too on the PC with ROB84S_FAST_CPU). [0] exact, [1] fast, [2] CPU forced (Config::rcam63_rob_cpu)
std::mutex g_dev_mu;
std::unique_ptr<mfm84::MfmDevice84> g_dev[3];
mfm84::MfmDevice84 *shared_device(bool fast, bool force_cpu) {
#if !defined(ROB84S_FAST_CPU)
    const bool cpu_fast = false;
#else
    const bool cpu_fast = fast;
#endif
    std::lock_guard<std::mutex> lk(g_dev_mu);
    std::unique_ptr<mfm84::MfmDevice84> &d = g_dev[force_cpu ? 2 : (fast ? 1 : 0)];
    if (d) return d.get();
    if (force_cpu) {
        d.reset(new CpuDevice84(cpu_fast));
        return d.get();
    }
#ifdef __APPLE__
    std::string mw;
    d = mfm84::make_metal_device(&mw, fast);
    if (!d) std::fprintf(stderr, "[rob84s] Metal device unavailable (%s); CPU\n", mw.c_str());
#endif
    if (!d) d.reset(new CpuDevice84(cpu_fast));
    return d.get();
}

}  // namespace

// ---------------------------------------------------------------- per burst state
struct Shot {
    int W = 0, H = 0, GW = 0, GH = 0, QW = 0, QH = 0;
    int bayer = 2;                       // 1 RGGB, 2 BGGR, 3 GRBG, 4 GBRG
    int site[4] = {3, 2, 1, 0};          // CFA site (y * 2 + x) of R, G (R row), G (B row), B
    int white = 0;
    float black_site[4] = {0, 0, 0, 0};  // per CFA site (row-major 2x2)
    double neutral[3] = {1, 1, 1};       // base AsShotNeutral
    float wb[4] = {1, 1, 1, 1};          // AwbInfo gains R, G, G, B = f32(1 / neutral)
    double noise_s = 0, noise_o = 0;     // DNG NoiseProfile (first plane)
    double exp_ref = 0;                  // base frame ExposureTime (s)
    int iso_ref = 0;                     // base frame ISO
    int min_iso = 0;                     // the burst's minimum ISO (Config::rcam_rob_min_iso), 0 = per pair
    float x_fallback = 0;                // the base frame's Image::exposure, when it has no shutter / ISO
    float msl = 0, snr = 0;
    bool force_rgb = false;
    bool unblocker = true;
    float motion_thresh = 0, unb_thresh = 0;
    std::string device;
    bool dn_loader = false;
    bool fast = false;                   // !Config::rcam63_rob_exact: the SB84_FAST kernels (native math, no ALU tables)
    std::vector<float> unorm8;           // the merge's filtered-unorm8 table
    mfm84::MfmDevice84 *dev = nullptr;
    mutable std::mutex mu;
    mutable int dump_idx = 0;            // debug dumps written (r84_frameKK.bin, K = 1 ..)
    SbBuf84 alu, tgx, tgy, tqx, tqy, unb, baseref, alt, cov, rej, dil, rawk, lutk, flow;
    int uw = 0, uh = 0;
    mutable int flow_cap = 0;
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

// the frame's sensor values (DN, W x H): the loader's copy, else recovered from the normalised values (as rob63s)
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

// exposure product X = float(exposure ms) x float(ISO / min ISO of the burst) (setup_shot84; rob63s's rule)
void exposure_pair(const Shot &s, const Image &im, float &x0, float &xk) {
    const int iso_k = (int)std::lround(im.iso);
    if (s.exp_ref > 0.0 && s.iso_ref > 0 && im.shutter_s > 0.0 && iso_k > 0) {
        int min_iso = std::min(s.iso_ref, iso_k);
        if (s.min_iso > 0) min_iso = std::min(min_iso, s.min_iso);
        auto X = [&](double exp_s, int iso) {
            const float ms = (float)(exp_s * 1000.0), an = (float)((double)iso / (double)min_iso);
            return (ms * an) * 1.0f;
        };
        x0 = X(s.exp_ref, s.iso_ref);
        xk = X(im.shutter_s, iso_k);
        return;
    }
    if (s.x_fallback > 0.f && im.exposure > 0.f) { x0 = s.x_fallback; xk = im.exposure; return; }
    x0 = xk = 1.0f;
}

// per-frame uniforms (setup_shot84): gains, black-times-gains, clip point, the two noise LUT rows
void frame_uniforms(const Shot &s, float xr, float xk, float gains[4], float blt[4], float &clip, float lut[80]) {
    const float whitef = (float)s.white;
    for (int c = 0; c < 4; ++c) {
        const float bl = s.black_site[s.site[c]];
        gains[c] = ((xr * s.wb[c]) / xk) / (whitef - bl);
        blt[c] = (((s.wb[c] * -xr) / xk) * bl) / (whitef - bl);
    }
    const float g1 = (xr * s.wb[1]) / xk;
    if (1.0f <= g1) clip = 3.4028234663852886e+38f;
    else clip = ((g1 + (xr * s.wb[2]) / xk) * 0.5f) * ((float)(s.white - 3) / whitef);
    float wb_site[4];
    for (int c = 0; c < 4; ++c) wb_site[s.site[c]] = s.wb[c];
    float rd_ref[4], sh_ref[4], rd_cur[4], sh_cur[4];
    for (int q = 0; q < 4; ++q) {
        const float g = wb_site[q];
        rd_ref[q] = (g * g) * (float)s.noise_o;
        sh_ref[q] = g * (float)s.noise_s;
    }
    const float r = xr / xk, rr = r * r;
    for (int q = 0; q < 4; ++q) { rd_cur[q] = rr * rd_ref[q]; sh_cur[q] = sh_ref[q] * r; }
    float sc[4], of[4];
    for (int c = 0; c < 4; ++c) { sc[c] = sh_ref[s.site[c]]; of[c] = rd_ref[s.site[c]]; }
    lut_row(sc, of, lut);
    for (int c = 0; c < 4; ++c) { sc[c] = sh_cur[s.site[c]]; of[c] = rd_cur[s.site[c]]; }
    lut_row(sc, of, lut + 40);
}

Sb84GuideP guide_params(const Shot &s, const float gains[4], const float blt[4], float clip) {
    Sb84GuideP P;
    std::memset(&P, 0, sizeof P);
    const float gts[4] = {(float)s.GW, (float)s.GH, 1.0f / (float)s.GW, 1.0f / (float)s.GH};
    const float b25[4] = {2.5f / (float)s.W, 2.5f / (float)s.H, 1.0f - 2.5f / (float)s.W, 1.0f - 2.5f / (float)s.H};
    const float lw = 10.0f, lh = 2.0f;
    const float nsb[4] = {(lw + -1.0f) / lw, (lh + -1.0f) / lh, 0.5f / lw, 0.5f / lh};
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
    P.force_rgb = s.force_rgb ? 1.0f : 0.0f;
    P.green_ratio = kGreenRatio;
    P.W = s.W; P.H = s.H; P.GW = s.GW; P.GH = s.GH;
    P.swz = s.bayer == 2 ? 1 : (s.bayer == 3 ? 2 : (s.bayer == 4 ? 3 : 0));
    P.g01swap = (s.bayer == 2 || s.bayer == 4) ? 1 : 0;
    return P;
}

}  // namespace

std::shared_ptr<Shot> init_shot(const Image &ref, const Config &cfg, std::string *why) {
    auto fail = [&](const std::string &w) -> std::shared_ptr<Shot> {
        if (why) *why = "8.4 robustness: " + w;
        return nullptr;
    };
    if (ref.c != 1 || ref.h < 64 || ref.w < 64 || !cfg.bayer_mode) return fail("not a Bayer frame");
    if ((ref.w & 3) || (ref.h & 3)) return fail("frame size not a multiple of 4");
    auto sp = std::make_shared<Shot>();
    Shot &s = *sp;
    s.W = ref.w; s.H = ref.h;
    s.GW = s.W / 2; s.GH = s.H / 2;
    s.QW = s.GW / 2; s.QH = s.GH / 2;
    s.bayer = bayer_of(cfg);
    switch (s.bayer) {   // CFA site of R, G in the R row, G in the B row, B (setup_shot84)
    case 2: s.site[0] = 3; s.site[1] = 2; s.site[2] = 1; s.site[3] = 0; break;
    case 3: s.site[0] = 1; s.site[1] = 0; s.site[2] = 3; s.site[3] = 2; break;
    case 4: s.site[0] = 2; s.site[1] = 3; s.site[2] = 0; s.site[3] = 1; break;
    default: s.site[0] = 0; s.site[1] = 1; s.site[2] = 2; s.site[3] = 3; break;
    }
    s.white = (int)std::lround(cfg.white_level > 0.f ? cfg.white_level : 65535.f);
    for (int i = 0; i < 2; ++i)
        for (int j = 0; j < 2; ++j) {
            const int c = std::max(0, std::min(2, (int)cfg.cfa.p[i][j]));
            s.black_site[i * 2 + j] = cfg.has_black_levels ? cfg.black_levels[c] : 0.f;
        }
    for (int c = 0; c < 3; ++c) {   // AsShotNeutral: the DNG's rationals when read, else 1 / camera white balance
        double n = cfg.has_as_shot_neutral ? cfg.as_shot_neutral[c] : 0.0;
        if (!(n > 0.0) || !std::isfinite(n)) {
            const double w = (double)cfg.white_balance[c];
            n = (w > 0.0 && std::isfinite(w)) ? 1.0 / w : 1.0;
        }
        s.neutral[c] = n;
    }
    s.wb[0] = (float)(1.0 / s.neutral[0]);
    s.wb[1] = s.wb[2] = (float)(1.0 / s.neutral[1]);
    s.wb[3] = (float)(1.0 / s.neutral[2]);
    s.noise_s = (double)cfg.alpha_dng[0];
    s.noise_o = (double)cfg.beta_dng[0];
    s.exp_ref = ref.shutter_s;
    s.iso_ref = (int)std::lround(ref.iso);
    s.min_iso = cfg.rcam_rob_min_iso > 0.0 ? (int)std::lround(cfg.rcam_rob_min_iso) : 0;
    s.x_fallback = ref.exposure;
    s.unblocker = cfg.rcam63_unblocker;
    const float fr2016 = 2016.0f / (float)s.GW;
    s.motion_thresh = fr2016 * kMotionFactor;
    s.unb_thresh = fr2016 * kUnbFactor;
    // ---- the variant and the device first: a device without the fast kernels (the CPU on the phone -- Config::
    // rcam63_rob_cpu, or Metal unavailable) runs the EXACT passes, which read the ALU tables, so they must be loaded
    s.fast = !cfg.rcam63_rob_exact;
    if (const char *e = std::getenv("ROB63S_EXACT")) s.fast = std::atoi(e) == 0;   // PC: force a variant
    s.dev = shared_device(s.fast, cfg.rcam63_rob_cpu);
    if (s.fast && !std::strstr(s.dev->name(), "fast")) s.fast = false;
    s.device = s.dev->name();
    mfm84::MfmDevice84 &D = *s.dev;
    const size_t gpx = (size_t)s.GW * s.GH, qpx = (size_t)s.QW * s.QH, rpx = (size_t)s.W * s.H;
    std::string w;
    s.unorm8.resize(65281);
    if (s.fast) for (int q = 0; q < 65281; ++q) s.unorm8[(size_t)q] = (float)q / 65280.0f;   // the merge's unorm8 read
    if (s.fast && !std::getenv("ROB63S_FORCE_ALU")) {   // the fast kernels read no tables: a placeholder binding
        s.alu = D.alloc(256);
        if (!s.alu) return fail("out of memory");
    } else {        // ---- ALU tables (the exact GPU model; PC experiments: partial fast builds, ROB63S_FORCE_ALU)
        std::string alu_path = cfg.rcam_rob84_alu_path;
        if (alu_path.empty())
            if (const char *e = std::getenv("ROB84_ALU")) alu_path = e;
        if (alu_path.empty()) return fail("mfm84_alu.bin path not set");
        mfm84::AluBlob84 blob;
        if (!blob.open(alu_path, &w)) return fail(w);
        s.alu = D.alloc(blob.raw_bytes());
        if (!s.alu) return fail("out of memory (ALU tables)");
        if (!blob.inflate_into(s.alu.cpu, s.alu.bytes, &w)) return fail(w);
        const sb84_u8 *alu_c = (const sb84_u8 *)s.alu.cpu;
        if (!s.fast)
            for (int q = 0; q < 65281; ++q) s.unorm8[(size_t)q] = sb84_alu_f32(alu_c, SB84_H_UNORM8, (sb84_u32)q);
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
    // ---- the base frame's sensor values: MSL / SNR / force_rgb, unblocker, base guide
    std::vector<uint16_t> dn;
    if (!sensor_values(ref, cfg, dn)) return fail("no reference pixels");
    s.dn_loader = ref.dn && ref.dn->size() == rpx;
    {
        const int rect[4] = {0, s.W, 0, s.H};
        s.msl = mean_signal_level(dn.data(), s.W, rect, s.bayer, s.black_site, s.white);
        s.snr = estimate_snr(s.msl, (float)s.noise_s, (float)s.noise_o);
        s.force_rgb = s.snr <= kForceRgbSnr;
    }
    std::memcpy(s.rawk.cpu, dn.data(), rpx * 2);
    {   // unblocker map (cpu/unblocker84); the unblocker toggle off = all zero (never caps a weight)
        float S4[4], O4[4];
        for (int c = 0; c < 4; ++c) { S4[c] = (float)s.noise_s; O4[c] = (float)s.noise_o; }
        const mfm84::Unblocker84Params up = mfm84::unblocker84_params_from_dng(
            (mfm84::Cfa84)s.bayer, s.black_site, s.white, S4, O4, 8, kUnbScale, kUnbOffset);
        std::vector<uint8_t> unb;
        mfm84::unblocker84(dn.data(), s.W, s.H, s.W, up, unb, s.uw, s.uh);
        if (!s.unblocker) std::fill(unb.begin(), unb.end(), (uint8_t)0);
        s.unb = D.alloc((size_t)std::max(1, s.uw * s.uh));
        if (!s.unb) return fail("out of memory");
        if (s.uw * s.uh > 0) std::memcpy(s.unb.cpu, unb.data(), (size_t)s.uw * s.uh);
    }
    float gains[4], blt[4], clip, lut[80];
    float xr = 1.0f, xk = 1.0f;
    exposure_pair(s, ref, xr, xk);
    frame_uniforms(s, xr, xr, gains, blt, clip, lut);
    std::memcpy(s.lutk.cpu, lut, sizeof lut);
    Sb84BaseRefP BP;
    std::memset(&BP, 0, sizeof BP);
    BP.ts[0] = (float)s.GW; BP.ts[1] = (float)s.GH; BP.ts[2] = 1.0f / (float)s.GW; BP.ts[3] = 1.0f / (float)s.GH;
    BP.GW = s.GW; BP.GH = s.GH;
    D.guide(guide_params(s, gains, blt, clip), s.alu, s.rawk, s.lutk, s.tgx, s.tgy, guide0, s.cov);
    D.baseref(BP, s.alu, guide0, s.tgx, s.tgy, s.baseref);
    D.commit();
    const bool ok = D.wait(&w);
    D.release(guide0);
    if (!ok) return fail("GPU: " + w);
    std::fprintf(stderr, "[rob84s] %s\n", describe(s).c_str());
    return sp;
}

Image frame_weight(const Image &comp, const Shot &cs, const uint16_t *tex, int tw, int th, const float fso[4],
                   const Config &cfg, std::string *why, const std::function<void(uint8_t *, int, int)> *pre_dilate) {
    Shot &s = const_cast<Shot &>(cs);   // device buffers are reused frame by frame (under s.mu)
    auto fail = [&](const std::string &w) {
        if (why) *why = "8.4 robustness: " + w;
        return Image();
    };
    if (comp.w != s.W || comp.h != s.H) return fail("frame size differs from the reference");
    if (!tex || tw <= 0 || th <= 0) return fail("no flow texture");
    std::lock_guard<std::mutex> lk(s.mu);
    mfm84::MfmDevice84 &D = *s.dev;
    const size_t rpx = (size_t)s.W * s.H;
    {
        std::vector<uint16_t> dn;
        if (!sensor_values(comp, cfg, dn)) return fail("no sensor values for the frame");
        std::memcpy(s.rawk.cpu, dn.data(), rpx * 2);
    }
    float gains[4], blt[4], clip, lut[80];
    float xr = 1.0f, xk = 1.0f;
    exposure_pair(s, comp, xr, xk);
    frame_uniforms(s, xr, xk, gains, blt, clip, lut);
    std::memcpy(s.lutk.cpu, lut, sizeof lut);
    if (tw * th > s.flow_cap) {
        if (s.flow) D.release(s.flow);
        s.flow = D.alloc((size_t)tw * th * 8);
        if (!s.flow) return fail("out of memory (flow texture)");
        s.flow_cap = tw * th;
    }
    std::memcpy(s.flow.cpu, tex, (size_t)tw * th * 8);
    Sb84RejectP R;
    std::memset(&R, 0, sizeof R);
    const float gts[4] = {(float)s.GW, (float)s.GH, 1.0f / (float)s.GW, 1.0f / (float)s.GH};
    const float b15[4] = {1.5f / (float)s.W, 1.5f / (float)s.H, 1.0f - 1.5f / (float)s.W, 1.0f - 1.5f / (float)s.H};
    const float lw = 10.0f, lh = 2.0f;
    const float nsb[4] = {(lw + -1.0f) / lw, (lh + -1.0f) / lh, 0.5f / lw, 0.5f / lh};
    for (int i = 0; i < 4; ++i) { R.ts[i] = gts[i]; R.nsb[i] = nsb[i]; R.border[i] = b15[i]; R.fso[i] = fso[i]; }
    R.unb_scale[0] = R.unb_scale[1] = 1.0f;
    R.unb_thresh = s.unb_thresh;
    R.boost = kBoost; R.boost_var = kBoostVar; R.motion_thresh = s.motion_thresh;
    R.cdm[0] = kMultRgb; R.cdm[1] = kMultGreen;
    R.k_green = kFvsGreen; R.k_rgb = kFvsRgb;
    R.W = s.W; R.H = s.H; R.GW = s.GW; R.GH = s.GH; R.tw = tw; R.th = th; R.uw = s.uw; R.uh = s.uh;
    Sb84DilateP DP;
    std::memset(&DP, 0, sizeof DP);
    for (int i = 0; i < 4; ++i) DP.ts[i] = gts[i];
    DP.bias = kDilateBias; DP.inv_div = 0.5f; DP.GW = s.GW; DP.GH = s.GH; DP.QW = s.QW; DP.QH = s.QH;
    D.guide(guide_params(s, gains, blt, clip), s.alu, s.rawk, s.lutk, s.tgx, s.tgy, s.alt, s.cov);
    D.reject(R, s.alu, s.baseref, s.alt, s.flow, s.unb, s.lutk, s.tgx, s.tgy, s.rej);
    std::string w;
    if (pre_dilate && *pre_dilate) {   // the rejection is finished first, then the caller's test on it (HF rejection)
        D.commit();
        if (!D.wait(&w)) return fail("GPU: " + w);
        (*pre_dilate)((uint8_t *)s.rej.cpu, s.GW, s.GH);
    }
    D.dilate(DP, s.alu, s.rej, s.tqx, s.tqy, s.dil);
    D.commit();
    if (!D.wait(&w)) return fail("GPU: " + w);
    // Debug: rejection (GH x GW), dilated (QH x QW), flow texture -- the app's "Save Debug Data" folder
    // (Config::rob63s_dump_dir), PC: ROB84S_DUMP_DIR
    const char *dd = !cfg.rob63s_dump_dir.empty() ? cfg.rob63s_dump_dir.c_str() : std::getenv("ROB84S_DUMP_DIR");
    if (dd && *dd) {
        char fn[1024];
        std::snprintf(fn, sizeof fn, "%s/r84_frame%02d.bin", dd, ++s.dump_idx);
        if (FILE *f = std::fopen(fn, "wb")) {
            const int hdr[6] = {s.GW, s.GH, s.QW, s.QH, tw, th};
            std::fwrite(hdr, 4, 6, f);
            std::fwrite(fso, 4, 4, f);
            std::fwrite(s.rej.cpu, 1, (size_t)s.GW * s.GH, f);
            std::fwrite(s.dil.cpu, 1, (size_t)s.QW * s.QH, f);
            std::fwrite(tex, 2, (size_t)tw * th * 4, f);   // the flow texture the rejection read
            std::fclose(f);
        }
    }
    Image q(s.QH, s.QW, 1);
    const uint8_t *d8 = (const uint8_t *)s.dil.cpu;
    for (size_t i = 0; i < q.data.size(); ++i) q.data[i] = (float)d8[i] / 255.0f;
    return q;
}

int mask_w(const Shot &s) { return s.QW; }
int mask_h(const Shot &s) { return s.QH; }
const std::vector<float> &unorm8_table(const Shot &s) { return s.unorm8; }
void prewarm(bool fast) { (void)shared_device(fast, false); }
int fixq(float u, int n) {
    const Sb84Fix f = sb84_fixcoord(u, n);
    return f.i0 * 256 + f.k;
}

bool is_fast(const Shot &s) { return s.fast; }

std::string describe(const Shot &s) {
    char b[768];
    std::snprintf(b, sizeof b,
                  "RCam 8.4.167 MFM robustness (%s, fast %d, sensor values %s): %dx%d bayer %d white %d wb %.6g/%.6g/%.6g "
                  "noise %.6g/%.6g | mean signal %.6g snr %.6g force_rgb %d | unblocker %dx%d %s | mask %dx%d",
                  s.device.c_str(), (int)s.fast, s.dn_loader ? "from the loader" : "recovered", s.W, s.H, s.bayer, s.white, s.wb[0],
                  s.wb[1], s.wb[3], s.noise_s, s.noise_o, (double)s.msl, (double)s.snr, (int)s.force_rgb, s.uw, s.uh,
                  s.unblocker ? "on" : "OFF", s.QW, s.QH);
    return b;
}

}  // namespace rob84s
