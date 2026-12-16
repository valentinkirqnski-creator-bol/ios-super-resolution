// rob63s.cpp - "RCam MFM Robustness": RCam 6.3.017 MFM's robustness passes on this app's frames and flow
// (rob63s.h). Every per-pixel value comes from core/rcam63/mfm (the 6.3 engine's own code, vendored from git
// f2b29a7): sb_guide_pixel, sb_baseref_pixel, sb_reject_pixel, sb_dilate_pixel over the GPU model of
// sb_gpu_model.h and the ALU tables of Resources/rcam63/mfm63_alu.bin; cpu/noise_unb (noise LUT, unblocker) and
// cpu/preproc (mean signal level, EstimateSnr). This file only builds the engine's inputs the way
// mfm63_engine.cpp run_mfm63 + cpu/shot.cpp setup_shot do (sensor values, uniforms, flow texture).
// RCam's scalars: core/rcam63/mfm/mfm63_consts.h (read once from librcam_jni.so 6.3.017; no library at run time).
// Config::rcam63_align_enabled: the comparison frames' flow is RCam 6.3's own aligner's (core/rcam63/align), driven as
// mfm63_engine.cpp + cpu/noise_unb.cpp Aligner + cpu/shot.cpp setup_shot drive it (align_frame).
// Strict FP: no contraction (the CPU twin must round like the GPU model; PC: -ffp-contract=off -fno-fast-math).
#if defined(__clang__)
#pragma clang fp contract(off)
#pragma STDC FP_CONTRACT OFF
#endif
#include "rob63s.h"
#include "../stages.h"   // hf_artifact_map (Config::rcam_hf_reject_enabled)
#include "../prof.h"
#if defined(ROB63S_FAST_CPU)
#include "rob63s_fastcpu.h"   // PC: the CPU twin of the fast Metal kernels
#endif

#include <algorithm>
#include <cfloat>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <functional>
#include <future>
#include <mutex>

#include "../rcam63/align/rcam63_align.h"
#include "../rcam84/align/rcam84_align.h"
#include "../rcam63/mfm/cpu/noise_unb.h"
#include "../rcam63/mfm/cpu/preproc.h"
#include "../rcam63/mfm/mfm63_alu.h"
#include "../rcam63/mfm/mfm63_consts.h"
#include "../rcam63/mfm/mfm63_device.h"
#include "../grid_offset.h"
#ifdef __APPLE__
#include "../rcam63/mfm/mfm63_metal.h"
#endif
#include "../parallel.h"
#include "../rob63s_fetch_shared.h"
#include "../rob84s/rob84s.h"
#include "../rob_cnn/rob_cnn.h"

namespace rob63s {

using hhsr::Config;
using hhsr::FlowField;
using hhsr::Image;
using mfm63::SbBuf;
namespace K = mfm63::consts;
// Config::rcam63_rob (Robustness Values) defaults = RCam 6.3's constants, so the default masks stay RCam's to the bit
static_assert(hhsr::RobValues::defaults63().cdm_rgb == K::kColorDiffRgb &&
                  hhsr::RobValues::defaults63().cdm_green == K::kColorDiffGreen &&
                  hhsr::RobValues::defaults63().boost == K::kMotionBoost &&
                  hhsr::RobValues::defaults63().boost_var == K::kMotionBoostVar &&
                  hhsr::RobValues::defaults63().unb_scale == K::kUnblockerScale &&
                  hhsr::RobValues::defaults63().unb_offset == K::kUnblockerOffset &&
                  hhsr::RobValues::defaults63().motion_thresh == 1.0f && hhsr::RobValues::defaults63().unb_thresh == 1.0f &&
                  hhsr::RobValues::defaults63().noise_scale == 1.0f && hhsr::RobValues::defaults63().dilate_div == 3.0f,
              "RobValues::defaults63 must equal RCam 6.3's rejection constants");

namespace {
// stage timing (prof.h buckets "rob63s:...")
struct ProfStage { double t = hhsr::prof_now_ms(); void lap(const char *n) { const double u = hhsr::prof_now_ms(); hhsr::prof_add_cpu(n, u - t); t = u; } };

// ---------------------------------------------------------------- gpu::rtz_f / gpu::frag_tc (mfm63_engine.cpp, verbatim)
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
// Config::rcam_hf_reject_enabled, between the rejection and the dilate (the paper applies it before its 5x5 min): a
// guide pixel of the reference's high-frequency map (hf = 1) whose flow-texture texel -- the one the rejection pass
// read, same texture coordinate and flow_scale_offset -- has a local flow variation (z) above the motion-prior
// threshold is fully rejected (R8 code 255 = 1 - weight 0). Returns the number of pixels rejected here.
size_t apply_hf_reject(uint8_t *rej, int GW, int GH, const std::vector<uint8_t> &hf, const std::vector<float> &tcx,
                       const std::vector<float> &tcy, const uint16_t *tex, int tw, int th, const float fso[4],
                       float motion_thresh) {
    if (hf.size() != (size_t)GW * GH || tcx.size() != (size_t)GW || tcy.size() != (size_t)GH || !tex) return 0;
    std::vector<size_t> n((size_t)GH, 0);
    hhsr::parallel_rows(GH, 0, [&](int y) {
        const int fyi = sb_nearest_index(sb_mad(tcy[(size_t)y], fso[1], fso[3]), th);
        const uint8_t *h = &hf[(size_t)y * GW];
        uint8_t *r = &rej[(size_t)y * GW];
        size_t c = 0;
        for (int x = 0; x < GW; ++x) {
            if (!h[x] || r[x] == 255) continue;
            const int fxi = sb_nearest_index(sb_mad(tcx[(size_t)x], fso[0], fso[2]), tw);
            const float z = sb_h2f(tex[((size_t)fyi * tw + fxi) * 4 + 2]);
            if (z > motion_thresh) { r[x] = 255; ++c; }
        }
        n[(size_t)y] = c;
    });
    size_t t = 0;
    for (size_t c : n) t += c;
    return t;
}
// mfm63_engine.cpp lut_exact: the LUT lookup is exact in 64 bits (sb_f32_bilerp) when neighbouring texels are
// within 13 binades; true for every noise LUT
bool lut_exact(const std::vector<float> &lut) {
    for (int c = 0; c < 4; ++c)
        for (int x = 0; x + 1 < 10; ++x) {
            const float a = std::fabs(lut[(size_t)x * 4 + c]), b = std::fabs(lut[(size_t)(x + 1) * 4 + c]);
            if (a == 0.0f || b == 0.0f) continue;
            int ea, eb;
            std::frexp(a, &ea);
            std::frexp(b, &eb);
            if (std::abs(ea - eb) > 13) return false;
            if (!std::isfinite(a) || !std::isfinite(b)) return false;
        }
    return true;
}

// ---------------------------------------------------------------- RCam 6.3 ConvertAlignment helpers (core/rcam63_align.cpp)
// ARM FMIN / FMAX (signed zeros: min(-0, +0) = -0, max = +0)
inline float fmin_(float a, float b) {
    if (a == b) return std::signbit(a) ? a : b;
    return a < b ? a : b;
}
inline float fmax_(float a, float b) {
    if (a == b) return std::signbit(a) ? b : a;
    return a > b ? a : b;
}
// ConvertAlignmentHalide's float -> half: exponent rebias by integer subtraction, mantissa truncated,
// |v| < 2^-14 -> +0, no overflow handling (rcam63::float_to_half_wrap, verbatim)
uint16_t float_to_half_wrap(float v) {
    uint32_t u;
    std::memcpy(&u, &v, 4);
    const uint32_t sign = (u >> 16) & 0x8000u;
    const int e2 = (int)((u >> 23) & 0xff) - 127 + 15;
    if (e2 <= 0) return 0;
    return (uint16_t)(sign | ((((u & 0x7fffffffu) >> 13) - (112u << 10)) & 0x7fffu));
}

// ---------------------------------------------------------------- CPU device: the same per-pixel functions, row-parallel
class CpuDevice63 : public mfm63::MfmDevice {
public:
    explicit CpuDevice63(bool fast = false) : fast_(fast) {}
    bool fast_ = false;   // the SB_FAST passes (rob63s_fastcpu.cpp; PC builds with ROB63S_FAST_CPU), else the exact ones
    const char *name() const override { return fast_ ? "CPU (fast)" : "CPU (exact)"; }
    SbBuf alloc(size_t bytes) override {
        void *p = std::calloc(std::max<size_t>(bytes, 16), 1);
        SbBuf b;
        if (!p) return b;
        b.handle = p;
        b.cpu = p;
        b.bytes = bytes;
        return b;
    }
    SbBuf wrap(const void *, size_t) override { return SbBuf(); }   // not used (the ALU tables are inflated into alloc())
    void release(SbBuf &b) override {
        std::free(b.handle);
        b = SbBuf();
    }
    void guide(const SbGuideP &p, SbBuf alu, SbBuf raw, SbBuf lut, SbBuf tcx, SbBuf tcy, SbBuf g, SbBuf cov) override {
        const sb_u8 *A = (const sb_u8 *)alu.cpu;
        const float *tx = (const float *)tcx.cpu, *ty = (const float *)tcy.cpu;
#if defined(ROB63S_FAST_CPU)
        if (fast_) {
            rob63s_fast::guide(&p, A, (const uint16_t *)raw.cpu, (const float *)lut.cpu, tx, ty, (uint16_t *)g.cpu,
                               (uint32_t *)cov.cpu);
            return;
        }
#endif
        hhsr::parallel_rows(p.GH, 0, [&](int y) {
            for (int x = 0; x < p.GW; ++x) {
                sb_u32 g4[4], cc = 0;
                sb_guide_pixel(A, p, (const sb_u16 *)raw.cpu, (const float *)lut.cpu, tx[x], ty[y], g4, cc);
                const size_t i = (size_t)y * p.GW + x;
                for (int c = 0; c < 4; ++c) ((uint16_t *)g.cpu)[i * 4 + c] = (uint16_t)g4[c];
                ((uint32_t *)cov.cpu)[i] = cc;
            }
        });
    }
    void baseref(const SbBaseRefP &p, SbBuf alu, SbBuf guide0, SbBuf tcx, SbBuf tcy, SbBuf out) override {
        const sb_u8 *A = (const sb_u8 *)alu.cpu;
        const float *tx = (const float *)tcx.cpu, *ty = (const float *)tcy.cpu;
#if defined(ROB63S_FAST_CPU)
        if (fast_) {
            rob63s_fast::baseref(&p, A, (const uint16_t *)guide0.cpu, tx, ty, (uint16_t *)out.cpu);
            return;
        }
#endif
        hhsr::parallel_rows(p.GH, 0, [&](int y) {
            for (int x = 0; x < p.GW; ++x) {
                sb_u32 o4[4];
                sb_baseref_pixel(A, p, (const sb_u16 *)guide0.cpu, tx[x], ty[y], o4);
                const size_t i = (size_t)y * p.GW + x;
                for (int c = 0; c < 4; ++c) ((uint16_t *)out.cpu)[i * 4 + c] = (uint16_t)o4[c];
            }
        });
    }
    void reject(const SbRejectP &p, SbBuf alu, SbBuf baseref, SbBuf alt, SbBuf flow, SbBuf unb, SbBuf lut, SbBuf tcx,
                SbBuf tcy, SbBuf rej) override {
        const sb_u8 *A = (const sb_u8 *)alu.cpu;
        const float *tx = (const float *)tcx.cpu, *ty = (const float *)tcy.cpu;
#if defined(ROB63S_FAST_CPU)
        if (fast_) {
            rob63s_fast::reject(&p, A, (const uint16_t *)baseref.cpu, (const uint16_t *)alt.cpu, (const uint16_t *)flow.cpu,
                                (const uint8_t *)unb.cpu, (const float *)lut.cpu, tx, ty, (uint8_t *)rej.cpu);
            return;
        }
#endif
        hhsr::parallel_rows(p.GH, 0, [&](int y) {
            for (int x = 0; x < p.GW; ++x)
                ((uint8_t *)rej.cpu)[(size_t)y * p.GW + x] = (uint8_t)sb_reject_pixel(
                    A, p, (const sb_u16 *)baseref.cpu, (const sb_u16 *)alt.cpu, (const sb_u16 *)flow.cpu,
                    (const sb_u8 *)unb.cpu, (const float *)lut.cpu, tx[x], ty[y]);
        });
    }
    void dilate(const SbDilateP &p, SbBuf alu, SbBuf rej, SbBuf tcx, SbBuf tcy, SbBuf dil) override {
        const sb_u8 *A = (const sb_u8 *)alu.cpu;
        const float *tx = (const float *)tcx.cpu, *ty = (const float *)tcy.cpu;
#if defined(ROB63S_FAST_CPU)
        if (fast_) {
            rob63s_fast::dilate(&p, A, (const uint8_t *)rej.cpu, tx, ty, (uint8_t *)dil.cpu);
            return;
        }
#endif
        hhsr::parallel_rows(p.GH, 0, [&](int y) {
            for (int x = 0; x < p.GW; ++x)
                ((uint8_t *)dil.cpu)[(size_t)y * p.GW + x] = (uint8_t)sb_dilate_pixel(A, p, (const sb_u8 *)rej.cpu, tx[x], ty[y]);
        });
    }
    // not used by the robustness (the merge is this app's)
    void accum(const SbAccumP &, int, int, SbBuf, SbBuf, SbBuf) override {}
    void merge(const SbMergeP &, SbBuf, SbBuf, SbBuf, SbBuf, SbBuf, SbBuf, SbBuf, SbBuf) override {}
    void norm(const SbNormP &, SbBuf, SbBuf, SbBuf, SbBuf, SbBuf, SbBuf) override {}
    void commit() override {}
    bool wait(std::string *) override { return true; }
};

// ---------------------------------------------------------------- last failure (last_error)
std::mutex g_err_mu;
std::string g_err;
void set_error(const std::string &e) {
    std::lock_guard<std::mutex> lk(g_err_mu);
    g_err = e;
}

// ---------------------------------------------------------------- the merge's fetch table (rob63s_fetch_shared.h)
std::mutex g_tail_mu;
std::vector<float> g_unorm8;   // the filtered-unorm8 table (ALU blob, SB_ALU_UNORM8)
int g_gw = 0, g_gh = 0;
bool g_v84 = false;   // the mask is the 8.4 robustness's (Config::rob84s_enabled): quarter res, 8.4 fixcoord
std::vector<float> g_tail;
int g_tail_ow = -1, g_tail_oh = -1, g_tail_gw = -1, g_tail_gh = -1;

// one device per variant for the process: Metal on Apple (the 6.3 kernels, compiled once at run time: exact = the
// GPU model with fast math off, fast = SB_FAST with fast math), else / if that fails the CPU (the exact passes; the
// fast ones on the PC with ROB63S_FAST_CPU)
std::mutex g_dev_mu;
std::unique_ptr<mfm63::MfmDevice> g_dev[3];   // [0] exact, [1] fast, [2] CPU forced (Config::rcam63_rob_cpu)
mfm63::MfmDevice *shared_device(bool fast, bool force_cpu = false) {
    std::lock_guard<std::mutex> lk(g_dev_mu);
    std::unique_ptr<mfm63::MfmDevice> &d = g_dev[force_cpu ? 2 : (fast ? 1 : 0)];
    if (d) return d.get();
    if (force_cpu) {   // the exact passes on the CPU (the fast ones too on the PC with ROB63S_FAST_CPU)
#if defined(ROB63S_FAST_CPU)
        d.reset(new CpuDevice63(fast));
#else
        d.reset(new CpuDevice63(false));
#endif
        return d.get();
    }
#ifdef __APPLE__
    std::string mw;
    d = mfm63::make_metal_device(&mw, fast);
    if (!d) std::fprintf(stderr, "[rob63s] Metal device unavailable (%s); CPU\n", mw.c_str());
#endif
#if defined(ROB63S_FAST_CPU)
    if (!d) d.reset(new CpuDevice63(fast));
#else
    if (!d) d.reset(new CpuDevice63(false));
#endif
    return d.get();
}


}  // namespace

// ---------------------------------------------------------------- per burst state
struct Shot {
    int W = 0, H = 0, GW = 0, GH = 0;
    int bayer = 2;                       // RCam enum (1 RGGB, 2 BGGR = RCam's shader variant, 3 GRBG, 4 GBRG)
    int site[4] = {3, 2, 1, 0};          // CFA site (row-major 2x2) of R, Gr, Gb, B (BGGR; set from the shot's CFA)
    int white = 0;
    float black_site[4] = {0, 0, 0, 0};  // per CFA site (row-major 2x2), as the engine's RawFrame::black
    double neutral[3] = {1, 1, 1};       // base AsShotNeutral
    float wb[4] = {1, 1, 1, 1};          // AwbInfo gains R, Gr, Gb, B = f32(1 / neutral)
    double noise_s = 0, noise_o = 0;     // DNG NoiseProfile (first plane)
    double exp_ref = 0;                  // base frame ExposureTime (s)
    int iso_ref = 0;                     // base frame ISO
    int min_iso = 0;                     // the burst's minimum ISO (Config::rcam_rob_min_iso), 0 = per pair
    float x_fallback = 0;                // the base frame's Image::exposure, when it has no shutter / ISO
    float msl = 0, snr = 0;
    bool force_rgb = false;
    float flowref = 0;                   // kFlowScaleRef / guide width
    std::string device;
    bool dn_loader = false;              // the base frame's sensor values came from the loader (else recovered)
    // device + buffers (the frame passes reuse them; frame_weight runs one frame at a time)
    mfm63::MfmDevice *dev = nullptr; // shared_device(): one per process (the Metal kernels compile once)
    bool fast = false;                   // !Config::rcam63_rob_exact: the SB_FAST kernels (native math, no ALU tables)
    std::string dump_dir;                // Config::rob63s_dump_dir / ROB63S_DUMP_DIR: per-frame debug data ("" = none)
    mutable int dump_idx = 0;            // frames written so far (frameKK.bin, K = 1 ..)
    // Config::rcam63_align_enabled: RCam 6.3's aligner (cpu/shot.cpp setup_shot + mfm63_engine.cpp AlignLayout)
    bool a63 = false;
    mfm63::TileLayout L63{0, 0, 16, 8, 0, 0};   // make_tile_layout(GW, GH, 16, 8): flow texture tw x th
    int a63_tile = 0;                             // mfm_align_tile_size(snr): 16 / 32 / 64 gray px
    int a63_x0 = 0, a63_y0 = 0;                   // the frames' raw origin for the aligner: -2 x (layout offset)
    float fso63[4] = {0, 0, 0, 0};                // the shot's flow_scale_offset (rejection + merge draws)
    rcam63::AlignParams prm63;
    rcam63::BasePyramid bp63;                     // the base frame's pyramid (Aligner::init)
    // Config::rcam84_align_enabled: RCam 8.4's aligner in place of 6.3's (rcam84a; its own layout = the flow texture
    // tw x th, origin -layout offset; fso63 then holds the 8.4 base flow_scale_offset). One frame at a time (al84_mu).
    std::shared_ptr<hhsr::rcam84a::Aligner> al84;
    hhsr::rcam84a::Layout L84;
    // Config::align_fb_check_enabled (this app's own; RCam has no such check): the reference's sensor values, kept for
    // aligning the reference back to each frame; fb_tol = Config::align_fb_tolerance (raw px); fb_threads for the
    // backward 8.4 aligner
    bool fb = false;
    float fb_tol = 1.0f;
    int fb_threads = 0;
    std::vector<uint16_t> fb_ref_px;
    mutable std::mutex al84_mu;
    mutable std::mutex mu;
    SbBuf alu, tgx, tgy, unb, lut, lut_rej, baseref, alt, cov, rej, dil, rawk, flow;
    hhsr::RobValues rv = hhsr::RobValues::defaults63();   // Config::rcam63_rob
    int biquad = 0;                      // Config::rcam_biquadratic_enabled: biquadratic sampling in baseref / reject
    int uw = 0, uh = 0;
    mutable int flow_cap = 0;            // texels the flow buffer holds
    // Config::rob84s_enabled: the 8.4 robustness grades the frames (on the flow texture built here); this shot
    // keeps the 6.3 aligner and the merge's fetch / texel tables
    std::shared_ptr<rob84s::Shot> s84;
    // Config::rob_cnn_enabled: CNN Robustness (core/rob_cnn) -- the reference's guide on the network's device; its
    // weight replaces the 6.3 / 8.4 mask of every frame (frame_weight)
    std::shared_ptr<robcnn::Ctx> cnn;
    // Config::rcam_hf_reject_enabled: the reference's high-frequency artifact map (hhsr::hf_artifact_map, GW x GH, 0 / 1;
    // empty = off) and the guide pixels' texture coordinates the rejection pass uses (tc_table), for apply_hf_reject
    std::vector<uint8_t> hf;
    std::vector<float> hf_tcx, hf_tcy;
    float hf_motion = 0.0f;              // the motion-prior threshold on the flow texture's local flow variation (UV)
    ~Shot() {
        if (!dev) return;
        std::string w;
        dev->wait(&w);
        for (SbBuf *b : {&alu, &tgx, &tgy, &unb, &lut, &lut_rej, &baseref, &alt, &cov, &rej, &dil, &rawk, &flow})
            if (*b) dev->release(*b);
    }
};

namespace {

int bayer_of(const Config &cfg) {   // mfm63_engine.cpp bayer_enum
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

// cpu/shot.cpp setup_shot: X = (float(exposure ms) x float(ISO / min ISO)) x 1, min ISO over the burst. A frame
// without shutter / ISO: X = its Image::exposure (shutter x ISO, LibRaw), so the pair still equalises; neither: 1.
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

// the aligner's exposure normalisation of a frame (rawio.h compute_shot_params exp_gain): X_base / X_k, 1 when the two
// are 4x or more apart
float align_gain(float x0, float xk) {
    float g = x0 / xk;
    if (std::max(g, 1.0f / g) >= 4.0f) g = 1.0f;
    return g;
}

// the guide uniforms of a frame (cpu/shot.cpp guide(k) + mfm63_engine.cpp guide_params)
SbGuideP guide_params(const Shot &s, float x0, float xk) {
    SbGuideP P;
    std::memset(&P, 0, sizeof P);
    const float fW = (float)s.W, fH = (float)s.H;
    const float whitef = (float)s.white;
    for (int c = 0; c < 4; ++c) {   // ((X_base * wb_c) / X_k) / (white - black_c), -(g * black_c) / (white - black_c)
        const float bl = s.black_site[s.site[c]];
        const float g = (x0 * s.wb[c]) / xk;
        P.gains[c] = g / (whitef - bl);
        P.blt[c] = -(g * bl) / (whitef - bl);
    }
    P.ts[0] = fW; P.ts[1] = fH; P.ts[2] = 1.0f / fW; P.ts[3] = 1.0f / fH;
    P.border[0] = 2.5f / fW; P.border[1] = 2.5f / fH; P.border[2] = 1.0f - 2.5f / fW; P.border[3] = 1.0f - 2.5f / fH;
    const float lw = 10.0f, lh = 1.0f;   // noise LUT texture 10 x 1
    P.nsb[0] = (lw + -1.0f) / lw; P.nsb[1] = (lh + -1.0f) / lh; P.nsb[2] = 0.5f / lw; P.nsb[3] = 0.5f / lh;
    // The kernel covariance the guide pass also writes is not used here (this app's merge has its own kernels); the
    // guide values do not depend on these. Finite placeholders keep it well defined.
    P.cov1[0] = 1.0f; P.cov1[1] = 1.0f; P.cov1[2] = 0.0f; P.cov1[3] = 1.0f;
    P.cov2[0] = 1.0f; P.cov2[1] = 1.0f;
    P.cov_rg_f[0] = 0.0f; P.cov_rg_f[1] = 1.0f; P.cov_rg_f[2] = 0.0f; P.cov_rg_f[3] = 1.0f;
    P.cov_b_f[0] = 0.0f; P.cov_b_f[1] = 1.0f;
    P.force_rgb = s.force_rgb ? 1.0f : 0.0f;
    P.green_ratio = 3.0f;   // RCam shader constant (gvar > 3 * gvn)
    P.W = s.W; P.H = s.H; P.GW = s.GW; P.GH = s.GH;
    P.skip_cov = 1;   // the merge-kernel covariance is not read here (same guide / rejection / dilate values)
    // the guide's gather texel of each channel: a gather at a quad's centre returns sites (row-major 2x2) 2, 3, 1, 0 as
    // texels 0..3. RCam's BAYER_BGGR shader reads R, Gb, Gr, B = texels 1, 2, 0, 3; the same rule for any CFA (the
    // iPhone ultra wide / telephoto sensors are not BGGR)
    static const int kTexOfSite[4] = {3, 2, 0, 1};
    P.perm[0] = kTexOfSite[s.site[0]];
    P.perm[1] = kTexOfSite[s.site[2]];
    P.perm[2] = kTexOfSite[s.site[1]];
    P.perm[3] = kTexOfSite[s.site[3]];
    return P;
}

}  // namespace

std::shared_ptr<Shot> init_shot(const Image &ref, const Config &cfg, std::string *why) {
    auto fail = [&](const std::string &w) -> std::shared_ptr<Shot> {
        if (why) *why = w;
        set_error(w);
        return nullptr;
    };
    set_error("");
    if (ref.c != 1 || ref.h < 64 || ref.w < 64 || !cfg.bayer_mode) return fail("not a Bayer frame");
    // (the 6.3 engine took whole frames, multiples of 4; every pass here is defined for any even size, e.g. a zoom crop)
    if ((ref.w & 1) || (ref.h & 1)) return fail("odd frame size");
    auto sp = std::make_shared<Shot>();
    Shot &s = *sp;
    // any Bayer CFA: RCam 6.3 shipped the BGGR shader variant only (the iPhone main cameras); the guide reads each
    // channel from its own CFA site (guide_params perm), every other pass is CFA-independent or takes the enum
    {
        int r = -1, b = -1;
        for (int i = 0; i < 4; ++i) {
            const int c = (int)cfg.cfa.p[i >> 1][i & 1];
            if (c == 0) r = i;
            else if (c == 2) b = i;
        }
        if (r < 0 || b < 0 || (r >> 1) == (b >> 1) || (r & 1) == (b & 1)) return fail("not an RGB Bayer CFA");
        s.bayer = bayer_of(cfg);
        s.site[0] = r;
        s.site[1] = (r & 2) | ((r & 1) ^ 1);   // Gr: the other site of red's row
        s.site[2] = (b & 2) | ((b & 1) ^ 1);   // Gb: the other site of blue's row
        s.site[3] = b;
    }
    s.W = ref.w; s.H = ref.h;
    s.GW = s.W / 2; s.GH = s.H / 2;
    s.white = (int)std::lround(cfg.white_level > 0.f ? cfg.white_level : 65535.f);
    for (int i = 0; i < 2; ++i)
        for (int j = 0; j < 2; ++j) {
            const int c = std::max(0, std::min(2, (int)cfg.cfa.p[i][j]));
            s.black_site[i * 2 + j] = cfg.has_black_levels ? cfg.black_levels[c] : 0.f;
        }
    // AsShotNeutral: the DNG's exact rationals when the loader read them, else 1 / camera white balance
    for (int c = 0; c < 3; ++c) {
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
    // DNG NoiseProfile, first plane (the engine reads the doubles; every use converts them to float, so the loader's
    // float copy gives the same values)
    s.noise_s = (double)cfg.alpha_dng[0];
    s.noise_o = (double)cfg.beta_dng[0];
    s.exp_ref = ref.shutter_s;
    s.iso_ref = (int)std::lround(ref.iso);
    s.min_iso = cfg.rcam_rob_min_iso > 0.0 ? (int)std::lround(cfg.rcam_rob_min_iso) : 0;
    s.x_fallback = ref.exposure;
    s.flowref = K::kFlowScaleRef / (float)s.GW;
    s.rv = cfg.rcam63_rob;
    s.biquad = cfg.rcam_biquadratic_enabled ? 1 : 0;
    // Config::rob84s_enabled: the 8.4 robustness (rob84s) grades the frames, so the 6.3 robustness's own setup (ALU
    // tables, noise LUT, unblocker, base guide + reference filter, their buffers) is skipped; the 6.3 aligner's base
    // pyramid (and the SNR that picks its tile size) and the flow texture stay
    const bool v84 = cfg.rob84s_enabled;
    // ---- ALU tables
    ProfStage PS;
    s.fast = !cfg.rcam63_rob_exact;
    if (const char *e = std::getenv("ROB63S_EXACT")) s.fast = std::atoi(e) == 0;   // PC: force a variant
    // The device first: one without the fast kernels (the CPU on the phone, where only the exact passes are built --
    // Config::rcam63_rob_cpu, or Metal unavailable) runs the EXACT passes, which read the ALU tables, so they must be
    // loaded. (Deciding "fast" before the device left a 256-byte placeholder for the exact CPU passes: crash.)
    s.dev = shared_device(s.fast, cfg.rcam63_rob_cpu);
    if (s.fast && !std::strstr(s.dev->name(), "fast")) s.fast = false;
    mfm63::AluBlob63z blob;
    std::string w;
    const bool load_alu = !v84 && (!s.fast || std::getenv("ROB63S_FORCE_ALU") != nullptr);   // PC: partial fast builds
    if (load_alu) {   // the exact GPU model's tables (the fast kernels read none)
        std::string alu_path = cfg.rcam_rob63_alu_path;
        if (alu_path.empty())
            if (const char *e = std::getenv("ROB63_ALU")) alu_path = e;
        if (alu_path.empty()) return fail("mfm63_alu.bin path not set");
        if (!blob.open(alu_path, &w)) return fail(w);
    }
    PS.lap("rob63s:shot:alu-open");
    // ---- the base frame (sensor values, metadata) as the engine's RawFrame
    mfm63::RawFrame base;
    base.w = s.W; base.h = s.H;
    if (!sensor_values(ref, cfg, base.px)) return fail("no reference pixels");
    s.dn_loader = ref.dn && ref.dn->size() == base.px.size();
    for (int i = 0; i < 4; ++i) base.black[i] = s.black_site[i];
    base.white = s.white;
    base.exp_s = s.exp_ref;
    base.iso = s.iso_ref;
    for (int c = 0; c < 3; ++c) base.neutral[c] = s.neutral[c];
    base.noise_s = s.noise_s;
    base.noise_o = s.noise_o;
    for (int i = 0; i < 2; ++i)
        for (int j = 0; j < 2; ++j) base.cfa[i][j] = std::max(0, std::min(2, (int)cfg.cfa.p[i][j]));
    mfm63::ShotParams shp{};
    for (int c = 0; c < 4; ++c) shp.wb[c] = s.wb[c];
    PS.lap("rob63s:shot:sensor-values");
    // CNN Robustness (Config::rob_cnn_enabled; not with Robustness off, which keeps every pixel): the reference's guide
    if (cfg.rob_cnn_enabled && cfg.rcam_rejection_enabled) {
        std::string cw;
        s.cnn = robcnn::begin_shot(base.px.data(), s.W, s.H, s.site, s.black_site, (float)s.white, s.wb, s.noise_s,
                                   s.noise_o, &cw);
        if (!s.cnn) return fail("CNN Robustness: " + cw);
        PS.lap("rob63s:shot:cnn-reference");
    }
    // ---- mean signal level, SNR, force_reference_color_rgb (cpu/shot.cpp)
    {
        const int rect[4] = {0, s.W, 0, s.H};
        s.msl = mfm63::mean_signal_level(base.px.data(), s.W, s.H, rect, s.bayer, base.black, base.white);
        float ns[4], no[4];
        for (int c = 0; c < 4; ++c) { ns[c] = (float)base.noise_s; no[c] = (float)base.noise_o; }
        s.snr = mfm63::estimate_snr(s.msl, ns, no, s.bayer);
        s.force_rgb = s.snr <= K::kForceRgbSnr;
    }
    PS.lap("rob63s:shot:msl+snr");
    // ---- noise LUT (one per shot), unblocker of the base frame
    std::vector<float> lut;
    if (!v84) {
        lut = mfm63::noise_lut(base, shp);
        if (!lut_exact(lut)) return fail("noise LUT outside the exact texture-filter model");
    }
    PS.lap("rob63s:shot:noise-lut");
    std::vector<mfm63::RawFrame> one(1);
    one[0].w = base.w; one[0].h = base.h; one[0].white = base.white;
    std::memcpy(one[0].black, base.black, sizeof base.black);
    std::memcpy(one[0].cfa, base.cfa, sizeof base.cfa);
    one[0].noise_s = base.noise_s; one[0].noise_o = base.noise_o;
    one[0].px.swap(base.px);
    if (cfg.align_fb_check_enabled && cfg.rcam63_align_enabled) {   // forward-backward check: the reference, kept
        s.fb = true;
        s.fb_tol = cfg.align_fb_tolerance > 0.0f ? cfg.align_fb_tolerance : 1.0f;
        s.fb_threads = cfg.num_threads;
        s.fb_ref_px = one[0].px;
    }
    // Speed (same values): the base guide + base reference filter are submitted to the GPU first, and the GPU runs them
    // while the CPU computes the unblocker and, at the same time on another thread, the RCam 6.3 aligner's base pyramid.
    // The three read the base frame's sensor values only and write separate outputs; the unblocker map is uploaded
    // after the GPU work was submitted (only the per-frame rejection pass reads it).
    // ---- device (chosen above): Metal on Apple (the 6.3 kernels), else the CPU
    s.dump_dir = !cfg.rob63s_dump_dir.empty() ? cfg.rob63s_dump_dir
                                              : (std::getenv("ROB63S_DUMP_DIR") ? std::getenv("ROB63S_DUMP_DIR") : "");
    s.device = s.dev->name();
    mfm63::MfmDevice &D = *s.dev;
    const size_t gpx = (size_t)s.GW * s.GH, rpx = (size_t)s.W * s.H;
    s.alu = D.alloc(load_alu ? blob.raw_bytes() : (size_t)256);   // fast: a placeholder binding, never read
    if (!s.alu) return fail("out of memory (ALU tables)");
    if (load_alu && !blob.inflate_into(s.alu.cpu, s.alu.bytes, &w)) return fail(w);
    PS.lap("rob63s:shot:device+alu-inflate");
    const sb_u8 *alu_c = (const sb_u8 *)s.alu.cpu;
    if (!v84) {   // the merge's filtered-unorm8 table (8.4: rob84s's, below)
        std::lock_guard<std::mutex> lk(g_tail_mu);
        g_unorm8.resize(ROB63S_UNORM8_N);
        if (!load_alu)
            for (int q = 0; q < ROB63S_UNORM8_N; ++q) g_unorm8[(size_t)q] = (float)q * (1.0f / 65280.0f);
        else
            for (int q = 0; q < ROB63S_UNORM8_N; ++q) g_unorm8[(size_t)q] = sb_alu_f32(alu_c, SB_ALU_UNORM8, (sb_u32)q);
        g_gw = s.GW;
        g_gh = s.GH;
        g_v84 = false;
        g_tail_ow = -1;
    }
    PS.lap("rob63s:shot:unorm8-table");
    SbBuf guide0;
    if (!v84) {
        const std::vector<float> tgx = tc_table(s.GW), tgy = tc_table(s.GH);
        s.tgx = D.alloc(tgx.size() * 4); s.tgy = D.alloc(tgy.size() * 4);
        s.lut = D.alloc(40 * 4); s.lut_rej = D.alloc(40 * 4);
        s.baseref = D.alloc(gpx * 8); s.alt = D.alloc(gpx * 8); s.cov = D.alloc(gpx * 4);
        s.rej = D.alloc(gpx); s.dil = D.alloc(gpx); s.rawk = D.alloc(rpx * 2);
        guide0 = D.alloc(gpx * 8);
        if (!s.tgx || !s.tgy || !s.lut || !s.lut_rej || !s.baseref || !s.alt || !s.cov || !s.rej || !s.dil || !s.rawk || !guide0) {
            if (guide0) D.release(guide0);
            return fail("out of memory");
        }
        std::memcpy(s.tgx.cpu, tgx.data(), tgx.size() * 4);
        std::memcpy(s.tgy.cpu, tgy.data(), tgy.size() * 4);
        std::memcpy(s.lut.cpu, lut.data(), 160);
        {   // the rejection's noise LUT (x Robustness Values noise scale; the guide keeps the real one)
            const float k = s.rv.noise_scale > 0.0f ? s.rv.noise_scale : 1.0f;
            float *d = (float *)s.lut_rej.cpu;
            for (int i = 0; i < 40; ++i) d[i] = lut[(size_t)i] * k;
        }
        std::memcpy(s.rawk.cpu, one[0].px.data(), rpx * 2);
        PS.lap("rob63s:shot:alloc+upload");
        // ---- base guide + base reference filter (X_base / X_base: the engine's guide(0)): submitted, not waited for yet
        float x0 = 1.0f, xk = 1.0f;
        exposure_pair(s, ref, x0, xk);
        SbBaseRefP BP;
        std::memset(&BP, 0, sizeof BP);
        BP.ts[0] = (float)s.GW; BP.ts[1] = (float)s.GH; BP.ts[2] = 1.0f / (float)s.GW; BP.ts[3] = 1.0f / (float)s.GH;
        BP.GW = s.GW; BP.GH = s.GH;
        BP.biquad = s.biquad;
        D.guide(guide_params(s, x0, x0), s.alu, s.rawk, s.lut, s.tgx, s.tgy, guide0, s.cov);
        D.baseref(BP, s.alu, guide0, s.tgx, s.tgy, s.baseref);
        D.commit();
    }
    // every return below first waits for the submitted GPU work, then frees guide0 (8.4: nothing was submitted)
    auto gpu_done = [&](std::string *werr) {
        if (v84) return true;
        const bool ok = D.wait(werr);
        D.release(guide0);
        return ok;
    };
    // ---- Config::rcam63_align_enabled: RCam 6.3's aligner on the base frame (cpu/shot.cpp setup_shot: TileLayout of
    // the gray (raw / 2) grid with tile 16 / stride 8, align origin -2 x offset, flow_scale_offset; mfm63_engine.cpp:
    // AlignLayout out = tw x th, tile = mfm_align_tile_size(snr); cpu/noise_unb.cpp Aligner::init / wrap: RAW16, the
    // CFA-site black levels, white, base gain X_base / X_base). The pyramid is built on its own thread while this
    // thread computes the unblocker.
    std::future<rcam63::BasePyramid> base_fut;
    std::future<std::shared_ptr<hhsr::rcam84a::Aligner>> al84_fut;
    std::string al84_err;
    if (cfg.rcam63_align_enabled && cfg.rcam84_align_enabled) {
        // RCam 8.4 Alignment (exact) (mfsr84.cpp AlignBurst setup): the 8.4 MergeRaw tile layout of the gray view,
        // align origin -2 x its offset, the frames' sensor values, the CFA-site black levels, white, the same tile
        // choice as below; flow_scale_offset (GW / (8 tw), GH / (8 th), jitter / GW, GH) -- 8.4's, no layout term
        s.a63 = true;
        s.L84 = hhsr::rcam84a::tile_layout(s.GW, s.GH);
        s.a63_tile = mfm63::mfm_align_tile_size(s.snr);
        if (cfg.rcam63_align_tile == 16 || cfg.rcam63_align_tile == 32 || cfg.rcam63_align_tile == 64)
            s.a63_tile = cfg.rcam63_align_tile;   // forced (normal photos 16; Night mode / Astrophotography: 64)
        s.L63 = mfm63::TileLayout{s.L84.tw, s.L84.th, 16, 8, s.L84.ox, s.L84.oy};   // the texture grid (inject_flow, log)
        s.a63_x0 = -2 * s.L84.ox;
        s.a63_y0 = -2 * s.L84.oy;
        s.fso63[0] = (float)s.GW / (8.0f * (float)s.L84.tw);
        s.fso63[1] = (float)s.GH / (8.0f * (float)s.L84.th);
        s.fso63[2] = 0.0f;
        s.fso63[3] = 0.0f;
        hhsr::rcam84a::Sensor rs;
        rs.px = one[0].px.data(); rs.w = s.W; rs.h = s.H;
        const int white = s.white, tile = s.a63_tile, nt = cfg.num_threads;
        float blk[4];
        for (int c = 0; c < 4; ++c) blk[c] = s.black_site[c];
        al84_fut = std::async(std::launch::async, [rs, white, blk, tile, nt, &al84_err]() {
            return std::shared_ptr<hhsr::rcam84a::Aligner>(hhsr::rcam84a::Aligner::create(rs, white, blk, tile, nt, &al84_err));
        });
    } else if (cfg.rcam63_align_enabled) {
        s.a63 = true;
        s.L63 = mfm63::make_tile_layout(s.GW, s.GH, 16, 8);
        const mfm63::TileLayout &L = s.L63;
        s.a63_x0 = -2 * L.ox;
        s.a63_y0 = -2 * L.oy;
        s.a63_tile = mfm63::mfm_align_tile_size(s.snr);
        if (cfg.rcam63_align_tile == 16 || cfg.rcam63_align_tile == 32 || cfg.rcam63_align_tile == 64)
            s.a63_tile = cfg.rcam63_align_tile;   // forced (Night mode / Astrophotography: 64)
        const float fGW = (float)s.GW, fGH = (float)s.GH;
        s.fso63[0] = fGW / (float)(L.stride * (L.tw + 1));
        s.fso63[1] = fGH / (float)(L.stride * (L.th + 1));
        s.fso63[2] = (float)(-L.ox) * (1.0f / fGW);
        s.fso63[3] = (float)(-L.oy) * (1.0f / fGH);
        s.prm63 = rcam63::AlignParams();
        s.prm63.max_displacement = 256; s.prm63.flow_stride = 8; s.prm63.tile_size = s.a63_tile;
        s.prm63.lk_iters_finest = 2; s.prm63.lk_iters_coarser = 3; s.prm63.white_level = s.white;
        s.prm63.out_w = L.tw; s.prm63.out_h = L.th; s.prm63.out_x0 = 0; s.prm63.out_y0 = 0;
        rcam63::RawFrame rf;
        rf.format = rcam63::RawFormat::RAW16;
        rf.data = one[0].px.data(); rf.width = s.W; rf.height = s.H;
        rf.x0 = s.a63_x0; rf.y0 = s.a63_y0;
        for (int c = 0; c < 4; ++c) rf.black[c] = s.black_site[c];
        float bx0 = 1.0f, bxk = 1.0f;
        exposure_pair(s, ref, bx0, bxk);
        rf.gain = align_gain(bx0, bx0);
        const rcam63::AlignParams prm = s.prm63;
        base_fut = std::async(std::launch::async, [rf, prm]() { return rcam63::build_base(rf, prm); });
    }
    // ---- unblocker of the base frame (this thread, while the GPU and the base pyramid run)
    std::vector<uint8_t> unb;
    if (!v84) {
        unb = mfm63::unblocker(one, shp, s.uw, s.uh, std::max(0.0f, s.rv.unb_scale), std::max(0.0f, s.rv.unb_offset));
        // Config::rcam63_unblocker off: an all-zero map (same size), so the rejection pass's min(1 - unblocker, w) = w
        if (!cfg.rcam63_unblocker) std::fill(unb.begin(), unb.end(), (uint8_t)0);
    }
    PS.lap("rob63s:shot:unblocker");
    // ---- Config::rcam_hf_reject_enabled: the reference's high-frequency artifact map (guide resolution, once per burst)
    if (cfg.rcam_hf_reject_enabled && cfg.rcam_hf_loss_threshold < 1.0f) {
        int hw = 0, hh = 0;
        s.hf = hhsr::hf_artifact_map(ref, cfg, cfg.rcam_hf_loss_threshold, cfg.rcam_hf_texture_snr, &hw, &hh);
        if (hw != s.GW || hh != s.GH || s.hf.size() != (size_t)s.GW * s.GH) {
            std::fprintf(stderr, "[rob63s] high-frequency rejection off: map %dx%d, guide %dx%d\n", hw, hh, s.GW, s.GH);
            s.hf.clear();
        } else {
            s.hf_tcx = tc_table(s.GW);
            s.hf_tcy = tc_table(s.GH);
            s.hf_motion = s.flowref * K::kMotionThresh;
            size_t n = 0;
            for (uint8_t v : s.hf) n += v;
            std::fprintf(stderr, "[rob63s] high-frequency rejection: %zu of %zu guide px high-frequency (loss > %.3g, "
                                 "texture SNR > %.3g)\n", n, s.hf.size(), (double)cfg.rcam_hf_loss_threshold,
                         (double)cfg.rcam_hf_texture_snr);
        }
    }
    PS.lap("rob63s:shot:hf-map");
    if (base_fut.valid()) {
        std::string base_err;
        try {
            s.bp63 = base_fut.get();
        } catch (const std::exception &e) {
            base_err = e.what();
        }
        if (!base_err.empty()) {
            gpu_done(nullptr);
            return fail(std::string("RCam 6.3 alignment (base frame): ") + base_err);
        }
        if (s.bp63.ent.empty() || !s.bp63.ent[0].active) {
            gpu_done(nullptr);
            return fail("RCam 6.3 alignment: the frame is too small to align");
        }
    }
    if (al84_fut.valid()) {
        s.al84 = al84_fut.get();
        if (!s.al84) {
            gpu_done(nullptr);
            return fail("RCam 8.4 alignment (base frame): " + (al84_err.empty() ? std::string("unknown reason") : al84_err));
        }
    }
    PS.lap("rob63s:shot:align63-base(wait)");
    if (!v84) {
        s.unb = D.alloc((size_t)std::max(1, s.uw * s.uh));
        if (!s.unb) {
            gpu_done(nullptr);
            return fail("out of memory");
        }
        if (s.uw * s.uh > 0) std::memcpy(s.unb.cpu, unb.data(), (size_t)s.uw * s.uh);
    }
    if (!gpu_done(&w)) return fail("GPU: " + w);
    PS.lap("rob63s:shot:base-guide(gpu, wait)");
    // ---- Config::rob84s_enabled: RCam 8.4's robustness grades the frames (rob84s); the merge reads its quarter-res
    // weight through the same fetch rule with the 8.4 GPU model's unorm8 table and fixed-point coordinate
    if (v84) {
        std::string w84;
        s.s84 = rob84s::init_shot(ref, cfg, &w84);
        if (!s.s84) return fail(w84.empty() ? std::string("8.4 robustness unavailable") : w84);
        std::lock_guard<std::mutex> lk(g_tail_mu);
        g_unorm8 = rob84s::unorm8_table(*s.s84);
        g_gw = rob84s::mask_w(*s.s84);
        g_gh = rob84s::mask_h(*s.s84);
        g_v84 = true;
        g_tail_ow = -1;
    }
    merge_tail((int)std::lround((double)s.W * (double)cfg.scale), (int)std::lround((double)s.H * (double)cfg.scale));
    PS.lap("rob63s:shot:merge-tail");
    std::fprintf(stderr, "[rob63s] %s\n", describe(s).c_str());
    if (!s.dump_dir.empty()) {   // verification: the shot's inputs
        if (FILE *f = std::fopen((s.dump_dir + "/shot.txt").c_str(), "w")) {
            std::fprintf(f, "device %s fast %d | %s\n", s.device.c_str(), (int)s.fast, s.dev->info().c_str());
            std::fprintf(f, "W %d H %d white %d black %.9g %.9g %.9g %.9g\n", s.W, s.H, s.white, s.black_site[0],
                         s.black_site[1], s.black_site[2], s.black_site[3]);
            std::fprintf(f, "neutral %.17g %.17g %.17g noise %.17g %.17g\n", s.neutral[0], s.neutral[1], s.neutral[2],
                         s.noise_s, s.noise_o);
            std::fprintf(f, "exp_ref %.17g iso_ref %d min_iso %d msl %.9g snr %.9g force_rgb %d unb %dx%d sensor %s\n",
                         s.exp_ref, s.iso_ref, s.min_iso, (double)s.msl, (double)s.snr, (int)s.force_rgb, s.uw, s.uh,
                         s.dn_loader ? "loader" : "recovered");
            // the settings a PC run needs to reproduce this burst (exact = the variant that ran, not the setting)
            std::fprintf(f, "config scale %.9g rob84s %d align84 %d align_tile %d exact %d unblocker %d hf %d %.9g %.9g "
                            "min_iso %.9g merge84 %d\n",
                         (double)cfg.scale, (int)cfg.rob84s_enabled, (int)cfg.rcam84_align_enabled, cfg.rcam63_align_tile,
                         (int)!(s.s84 ? rob84s::is_fast(*s.s84) : s.fast), (int)cfg.rcam63_unblocker, (int)cfg.rcam_hf_reject_enabled,
                         (double)cfg.rcam_hf_loss_threshold, (double)cfg.rcam_hf_texture_snr, cfg.rcam_rob_min_iso,
                         (int)cfg.rcam84_merge_enabled);
            std::fprintf(f, "%s\n", describe(s).c_str());
            if (s.s84) std::fprintf(f, "%s\n", rob84s::describe(*s.s84).c_str());
            std::fclose(f);
        }
    }
    return sp;
}

// CNN Robustness: the displacement the merge applies at every raw pixel of the 1x grid (merge.cpp accumulate_comp:
// RCam's flow texture through the frame's flow_scale_offset, else this app's tile of the pixel / dense / affine flow),
// averaged over each CFA quad -> fx / fy at guide resolution (raw px). The network was trained on exactly this.
static void cnn_guide_flow(const FlowField &flow, const Config &cfg, int W, int H, int tile_size, std::vector<float> &fx,
                           std::vector<float> &fy) {
    const int GW = W / 2, GH = H / 2;
    fx.assign((size_t)GW * GH, 0.0f);
    fy.assign((size_t)GW * GH, 0.0f);
    const bool gtex = flow.rcam_tex && flow.rcam_tw == flow.nx && flow.rcam_th == flow.ny;
    std::vector<int> colx((size_t)W), rowy((size_t)H);
    for (int x = 0; x < W; ++x)
        colx[(size_t)x] = gtex ? rcam_texel(x, W, flow.rcam_fso[0], flow.rcam_fso[2], flow.nx)
                               : hhsr::offset_tile((float)x + 0.5f, flow.tile_off_x, tile_size, flow.nx);
    for (int y = 0; y < H; ++y)
        rowy[(size_t)y] = gtex ? rcam_texel(y, H, flow.rcam_fso[1], flow.rcam_fso[3], flow.ny)
                               : hhsr::offset_tile((float)y + 0.5f, flow.tile_off_y, tile_size, flow.ny);
    const bool dense = flow.has_dense(), affine = !dense && cfg.affine_flow_enabled && flow.has_affine();
    hhsr::parallel_rows(GH, 0, [&](int gy) {
        for (int gx = 0; gx < GW; ++gx) {
            float sx = 0.0f, sy = 0.0f;
            for (int a = 0; a < 2; ++a)
                for (int b = 0; b < 2; ++b) {
                    const int y = 2 * gy + a, x = 2 * gx + b;
                    float vx, vy;
                    if (dense) flow.sample_dense((float)y, (float)x, vx, vy);
                    else if (affine) flow.sample_affine((float)y, (float)x, tile_size, vx, vy);
                    else {
                        vx = flow.dx(rowy[(size_t)y], colx[(size_t)x]);
                        vy = flow.dy(rowy[(size_t)y], colx[(size_t)x]);
                    }
                    sx += vx;
                    sy += vy;
                }
            fx[(size_t)gy * GW + gx] = 0.25f * sx;
            fy[(size_t)gy * GW + gx] = 0.25f * sy;
        }
    });
}

Image frame_weight(const Image &comp, const Shot &cs, const FlowField &flow, int tile_size, const Config &cfg) {
    Shot &s = const_cast<Shot &>(cs);   // device buffers are reused frame by frame (under s.mu)
    auto fail = [&](const std::string &w) {
        set_error(w);
        std::fprintf(stderr, "[rob63s] frame weight failed: %s\n", w.c_str());
        return Image();
    };
    if (comp.w != s.W || comp.h != s.H) return fail("frame size differs from the reference");
    if (tile_size < 4 || (tile_size & 1)) return fail("unsupported tile size " + std::to_string(tile_size));
    if (flow.nx <= 0 || flow.ny <= 0 || flow.flow.size() < (size_t)flow.nx * flow.ny * 2) return fail("no alignment for the frame");
    std::lock_guard<std::mutex> lk(s.mu);
    mfm63::MfmDevice &D = *s.dev;
    const size_t rpx = (size_t)s.W * s.H;
    // ---- sensor values + guide uniforms of this frame
    ProfStage PS;
    if (!s.s84) {   // (8.4: rob84s reads the frame itself; the 6.3 buffers do not exist)
        std::vector<uint16_t> dn;
        if (!sensor_values(comp, cfg, dn)) return fail("no sensor values for the frame");
        std::memcpy(s.rawk.cpu, dn.data(), rpx * 2);
        std::vector<uint16_t>().swap(dn);
    }
    PS.lap("rob63s:frame:sensor-values+upload");
    float x0 = 1.0f, xk = 1.0f;
    exposure_pair(s, comp, x0, xk);
    // CNN Robustness (Config::rob_cnn_enabled): this frame's weight from the network, written over the 6.3 / 8.4 mask
    // below (where Robustness off writes 255)
    std::vector<float> cnn_mask;
    if (s.cnn) {
        std::vector<uint16_t> dnk;
        const uint16_t *pk = nullptr;
        if (!s.s84) pk = (const uint16_t *)s.rawk.cpu;   // (the 6.3 path uploaded this frame's sensor values above)
        else {
            if (!sensor_values(comp, cfg, dnk)) return fail("no sensor values for the frame");
            pk = dnk.data();
        }
        std::vector<float> fx, fy;
        cnn_guide_flow(flow, cfg, s.W, s.H, tile_size, fx, fy);
        std::string cw;
        if (!robcnn::frame_mask(*s.cnn, pk, xk > 0.0f ? x0 / xk : 1.0f, fx.data(), fy.data(), cnn_mask, &cw))
            return fail("CNN Robustness: " + cw);
        std::fprintf(stderr, "[rob_cnn] frame: inputs %.0f ms, network (%s) %.0f ms\n", s.cnn->ms_guides,
                     s.cnn->gpu->name(), s.cnn->ms_net);
        PS.lap("rob63s:frame:cnn");
    }
    // ---- flow texture: RCam 6.3's ConvertAlignment format (core/rcam63_align.cpp to_flow_texture) on THIS app's tile
    // flow, one texel per tile of the FlowField (tw x th = nx x ny), as the merge reads it (no further median):
    //   x / y = the tile's vector in texture units: gray px (raw / 2) x (1 / gray width), as RCam scales its gray-px
    //           vectors; z = the 3x3 extent (max - min per axis over the tile and its clamped neighbours, then
    //           sqrt(fma(ex, ex, ey * ey))); w = 0; each converted with ConvertAlignment's truncating float -> half
    //           (|v| < 2^-14 -> 0).
    // (PC verification, FlowField::rcam_tex: RCam 6.3's own flow texture + flow_scale_offset, used as is)
    const bool gtex = flow.rcam_tex && flow.rcam_tw > 0 && flow.rcam_th > 0 &&
                      flow.rcam_tex->size() == (size_t)flow.rcam_tw * flow.rcam_th * 4;
    const int nx = flow.nx, ny = flow.ny, tw = gtex ? flow.rcam_tw : nx, th = gtex ? flow.rcam_th : ny;
    const int S = tile_size / 2;   // tile size in guide px
    if (tw * th > s.flow_cap) {
        if (s.flow) D.release(s.flow);
        s.flow = D.alloc((size_t)tw * th * 8);
        if (!s.flow) return fail("out of memory (flow texture)");
        s.flow_cap = tw * th;
    }
    if (gtex) std::memcpy(s.flow.cpu, flow.rcam_tex->data(), (size_t)tw * th * 8);
    else {
        const float scx = 1.0f / (float)s.GW, scy = 1.0f / (float)s.GH;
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
                ux[(size_t)ty * nx + tx] = (dx * 0.5f) * scx;
                uy[(size_t)ty * nx + tx] = (dy * 0.5f) * scy;
            }
        auto cl = [](int v, int n) { return v < 0 ? 0 : (v > n - 1 ? n - 1 : v); };
        uint16_t *t = (uint16_t *)s.flow.cpu;
        for (int y = 0; y < th; ++y)
            for (int x = 0; x < tw; ++x) {
                float lox = 0, hix = 0, loy = 0, hiy = 0;
                for (int a = 0; a < 3; ++a)
                    for (int b = 0; b < 3; ++b) {
                        const size_t i = (size_t)cl(y + a - 1, ny) * nx + cl(x + b - 1, nx);
                        const float mx = ux[i], my = uy[i];
                        if (a == 0 && b == 0) { lox = hix = mx; loy = hiy = my; continue; }
                        lox = fmin_(lox, mx); hix = fmax_(hix, mx);
                        loy = fmin_(loy, my); hiy = fmax_(hiy, my);
                    }
                const float ex = hix - lox, ey = hiy - loy;
                const float z = std::sqrt(std::fma(ex, ex, ey * ey));   // fmadd: ex*ex + (ey*ey rounded)
                uint16_t *o = &t[((size_t)y * tw + x) * 4];
                o[0] = float_to_half_wrap(ux[(size_t)y * nx + x]);
                o[1] = float_to_half_wrap(uy[(size_t)y * nx + x]);
                o[2] = float_to_half_wrap(z);
                o[3] = 0;
            }
    }
    PS.lap("rob63s:frame:flow-texture");
    if (s.s84) {   // Config::rob84s_enabled: RCam 8.4's robustness on this flow texture + flow_scale_offset
        float fso84[4];
        const float fS84 = (float)S;
        fso84[0] = (float)s.GW / (fS84 * (float)tw);
        fso84[1] = (float)s.GH / (fS84 * (float)th);
        fso84[2] = (float)(flow.tile_off_x / 2) / (fS84 * (float)tw);
        fso84[3] = (float)(flow.tile_off_y / 2) / (fS84 * (float)th);
        if (gtex)
            for (int i = 0; i < 4; ++i) fso84[i] = flow.rcam_fso[i];
        std::string w84;
        std::function<void(uint8_t *, int, int)> hf84;   // Config::rcam_hf_reject_enabled: the same HF test, 8.4 rejection
        if (!s.hf.empty())
            hf84 = [&](uint8_t *rej, int gw, int gh) {
                if (gw == s.GW && gh == s.GH)
                    apply_hf_reject(rej, gw, gh, s.hf, s.hf_tcx, s.hf_tcy, (const uint16_t *)s.flow.cpu, tw, th, fso84,
                                    s.hf_motion);
            };
        // CNN Robustness: the network's weight replaces the 8.4 dilated mask (QW x QH = guide / 2: the 2 x 2 mean)
        std::function<void(uint8_t *, int, int)> cnn84;
        if (!cnn_mask.empty())
            cnn84 = [&](uint8_t *dil, int qw, int qh) { robcnn::write_u8(cnn_mask, s.GW, s.GH, dil, qw, qh); };
        Image q = rob84s::frame_weight(comp, *s.s84, (const uint16_t *)s.flow.cpu, tw, th, fso84, cfg, &w84,
                                       hf84 ? &hf84 : nullptr, cnn84 ? &cnn84 : nullptr);
        if (q.h <= 0) return fail(w84);
        set_error("");
        PS.lap("rob63s:frame:rob84s");
        return q;
    }
    // ---- uniforms (cpu/shot.cpp rejection draw + mfm63_engine.cpp)
    SbRejectP R;
    std::memset(&R, 0, sizeof R);
    const float fW = (float)s.W, fH = (float)s.H, fGW = (float)s.GW, fGH = (float)s.GH;
    R.ts[0] = fGW; R.ts[1] = fGH; R.ts[2] = 1.0f / fGW; R.ts[3] = 1.0f / fGH;
    // flow_scale_offset: the texel of guide pixel g is floor((g + 0.5 + off / 2) / S), off = the frame's grid offset
    // (FlowField::tile_off_x / y, raw px) -- the tile of this app's grid holding raw pixels 2g and 2g + 1
    const float fS = (float)S;
    R.fso[0] = fGW / (fS * (float)tw);
    R.fso[1] = fGH / (fS * (float)th);
    R.fso[2] = (float)(flow.tile_off_x / 2) / (fS * (float)tw);
    R.fso[3] = (float)(flow.tile_off_y / 2) / (fS * (float)th);
    if (gtex)
        for (int i = 0; i < 4; ++i) R.fso[i] = flow.rcam_fso[i];
    R.unb_scale[0] = R.unb_scale[1] = 1.0f;
    R.unb_thresh = s.flowref * (K::kUnblockerReduction * s.rv.unb_thresh);
    const float lw = 10.0f, lh = 1.0f;
    R.nsb[0] = (lw + -1.0f) / lw; R.nsb[1] = (lh + -1.0f) / lh; R.nsb[2] = 0.5f / lw; R.nsb[3] = 0.5f / lh;
    R.border[0] = 1.5f / fW; R.border[1] = 1.5f / fH; R.border[2] = 1.0f - 1.5f / fW; R.border[3] = 1.0f - 1.5f / fH;
    R.boost = s.rv.boost;                                       // RCam: K::kMotionBoost (6)
    R.boost_var_thresh = s.rv.boost_var;                        // RCam: K::kMotionBoostVar (25)
    R.motion_thresh = s.flowref * (K::kMotionThresh * s.rv.motion_thresh);
    R.cdm[0] = s.rv.cdm_rgb;                                    // RCam: K::kColorDiffRgb (0.15)
    R.cdm[1] = s.rv.cdm_green;                                  // RCam: K::kColorDiffGreen (1.5)
    R.GW = s.GW; R.GH = s.GH; R.tw = tw; R.th = th; R.uw = s.uw; R.uh = s.uh;
    R.biquad = s.biquad;
    SbDilateP DP;
    std::memset(&DP, 0, sizeof DP);
    std::memcpy(DP.ts, R.ts, sizeof DP.ts);
    DP.GW = s.GW; DP.GH = s.GH;
    DP.inv_div = 1.0f / (s.rv.dilate_div > 0.0f ? s.rv.dilate_div : 3.0f);   // RCam: 25 taps / 3
    // ---- guide of this frame, rejection, dilate
    D.guide(guide_params(s, x0, xk), s.alu, s.rawk, s.lut, s.tgx, s.tgy, s.alt, s.cov);
    D.reject(R, s.alu, s.baseref, s.alt, s.flow, s.unb, s.lut_rej, s.tgx, s.tgy, s.rej);
    std::string w;
    if (!s.hf.empty()) {   // Config::rcam_hf_reject_enabled: the rejection is finished first, then the HF test on it
        D.commit();
        if (!D.wait(&w)) return fail("GPU: " + w);
        apply_hf_reject((uint8_t *)s.rej.cpu, s.GW, s.GH, s.hf, s.hf_tcx, s.hf_tcy, (const uint16_t *)s.flow.cpu, tw, th,
                        R.fso, s.hf_motion);
    }
    D.dilate(DP, s.alu, s.rej, s.tgx, s.tgy, s.dil);
    D.commit();
    if (!D.wait(&w)) return fail("GPU: " + w);
    PS.lap("rob63s:frame:guide+reject+dilate(gpu)");
    if (!cnn_mask.empty() && !robcnn::write_u8(cnn_mask, s.GW, s.GH, (uint8_t *)s.dil.cpu, s.GW, s.GH))
        return fail("CNN Robustness: mask size");   // CNN Robustness (Config::rob_cnn_enabled): its weight, 1:1
    if (!cfg.rcam_rejection_enabled)   // Robustness off (Config::rcam_rejection_enabled): every pixel at full weight
        std::memset(s.dil.cpu, 255, (size_t)s.GW * s.GH);
    if (!s.dump_dir.empty()) {   // verification: this frame's flow texture, masks
        char fn[1024];
        std::snprintf(fn, sizeof fn, "%s/frame%02d.bin", s.dump_dir.c_str(), ++s.dump_idx);
        if (FILE *f = std::fopen(fn, "wb")) {
            const int hdr[12] = {nx, ny, tile_size, s.GW, s.GH, tw, th, flow.tile_off_x, flow.tile_off_y, s.uw, s.uh,
                                 (int)std::lround(comp.iso)};
            std::fwrite(hdr, 4, 12, f);
            const double ex = comp.shutter_s;
            std::fwrite(&ex, 8, 1, f);
            const float xs[2] = {x0, xk};
            std::fwrite(xs, 4, 2, f);
            std::fwrite(R.fso, 4, 4, f);
            std::fwrite(s.flow.cpu, 2, (size_t)tw * th * 4, f);
            std::fwrite(s.rej.cpu, 1, (size_t)s.GW * s.GH, f);
            std::fwrite(s.dil.cpu, 1, (size_t)s.GW * s.GH, f);
            // the FlowField as the merge reads it (raw px, dx dy per tile) + its global-homography flag
            const int gh = flow.has_global_h ? 1 : 0;
            std::fwrite(&gh, 4, 1, f);
            std::fwrite(flow.flow.data(), 4, (size_t)nx * ny * 2, f);
            std::fclose(f);
        }
    }
    set_error("");
    Image q(s.GH, s.GW, 1);
    const uint8_t *d8 = (const uint8_t *)s.dil.cpu;
    for (size_t i = 0; i < q.data.size(); ++i) q.data[i] = (float)d8[i] / 255.0f;
    PS.lap("rob63s:frame:readback");
    return q;
}

const std::vector<float> &merge_tail(int OW, int OH) {
    std::lock_guard<std::mutex> lk(g_tail_mu);
    if (g_unorm8.empty() || OW <= 0 || OH <= 0) {
        g_tail.clear();
        return g_tail;
    }
    if (OW == g_tail_ow && OH == g_tail_oh && g_gw == g_tail_gw && g_gh == g_tail_gh) return g_tail;
    g_tail.assign((size_t)2 + ROB63S_UNORM8_N + OW + OH, 0.0f);
    g_tail[0] = (float)OW;
    g_tail[1] = (float)OH;
    std::memcpy(&g_tail[2], g_unorm8.data(), (size_t)ROB63S_UNORM8_N * 4);
    float *xq = &g_tail[(size_t)2 + ROB63S_UNORM8_N], *yq = xq + OW;
    for (int x = 0; x < OW; ++x) {
        if (g_v84) { xq[x] = (float)rob84s::fixq(frag_tc(x, OW), g_gw); continue; }
        const SbFix f = sb_fixcoord(frag_tc(x, OW), g_gw);
        xq[x] = (float)(f.i0 * 256 + f.k);
    }
    for (int y = 0; y < OH; ++y) {
        if (g_v84) { yq[y] = (float)rob84s::fixq(frag_tc(y, OH), g_gh); continue; }
        const SbFix f = sb_fixcoord(frag_tc(y, OH), g_gh);
        yq[y] = (float)(f.i0 * 256 + f.k);
    }
    g_tail_ow = OW; g_tail_oh = OH; g_tail_gw = g_gw; g_tail_gh = g_gh;
    return g_tail;
}

const std::vector<float> *tail_for_mask(int gw, int gh) {
    std::lock_guard<std::mutex> lk(g_tail_mu);
    if (g_tail.empty() || gw != g_tail_gw || gh != g_tail_gh) return nullptr;
    return &g_tail;
}

int fetch_row(int y, int OH) {
    std::lock_guard<std::mutex> lk(g_tail_mu);
    if (g_tail.empty() || OH != g_tail_oh || y < 0 || y >= OH) return -1000;
    const int qy = (int)g_tail[(size_t)2 + ROB63S_UNORM8_N + (size_t)g_tail_ow + (size_t)y];
    return qy >> 8;
}

void flow_from_texture(std::shared_ptr<const std::vector<uint16_t>> tex, int tw, int th, const float fso[4], int W, int H,
                       FlowField &out) {
    FlowField F(th, tw);
    for (int y = 0; y < th; ++y)
        for (int x = 0; x < tw; ++x) {
            const uint16_t *t = &(*tex)[((size_t)y * tw + x) * 4];
            F.flow[((size_t)y * tw + x) * 2 + 0] = sb_h2f(t[0]) * (float)W;   // texture units -> raw px
            F.flow[((size_t)y * tw + x) * 2 + 1] = sb_h2f(t[1]) * (float)H;
        }
    F.rcam_tex = std::move(tex);
    F.rcam_tw = tw;
    F.rcam_th = th;
    for (int i = 0; i < 4; ++i) F.rcam_fso[i] = fso[i];
    out = std::move(F);
}

void grid_jitter(int i, int stride, int &jx, int &jy) {
    if (i <= 0) { jx = jy = 0; return; }   // the base frame: none
    const float st = (float)stride;
    const int j = (i - 1) % 10;
    jx = (int)std::round(hhsr::kRcamGridOffsetX[j] * st);   // frinta + fcvtzs
    jy = (int)std::round(hhsr::kRcamGridOffsetY[j] * st);
}

// Forward-backward check (Config::align_fb_check_enabled; this app's own, RCam 6.3 / 8.4 have none). fwd: the frame's
// flow texture (the frame aligned to the reference) with its flow_scale_offset fso_f; bwd: the reference aligned to the
// frame (same aligner, same layout, no grid offset) with fso_b. Both are read where the merge applies them: texel t of a
// texture covers the guide (gray) pixels g with floor(((g + 0.5) / GW * fso.x + fso.z) * tw) = t. For each forward
// texel: start at the centre of its pixels, move by its shift, read the backward shift there (bilinear between the
// backward texels' centres) and move by that. If that does not come back to the start within tol_raw raw px, the
// forward shift is an outlier and the texel gets no shift at all (xy = 0; z, the 3x3 extent, is kept).
// Returns the texels zeroed; *med = the median round-trip error (raw px).
static size_t fb_check_texture(std::vector<uint16_t> &fwd, const float fso_f[4], const std::vector<uint16_t> &bwd,
                               const float fso_b[4], int tw, int th, int GW, int GH, float tol_raw, float *med) {
    const float fGW = (float)GW, fGH = (float)GH, ftw = (float)tw, fth = (float)th;
    auto bwd_at = [&](int x, int y, int c) {
        x = std::min(std::max(x, 0), tw - 1);
        y = std::min(std::max(y, 0), th - 1);
        return sb_h2f(bwd[((size_t)y * tw + x) * 4 + c]);
    };
    const float tol2 = tol_raw * tol_raw;
    std::vector<float> err((size_t)tw * th, 0.0f);
    size_t n = 0;
    for (int y = 0; y < th; ++y)
        for (int x = 0; x < tw; ++x) {
            uint16_t *t = &fwd[((size_t)y * tw + x) * 4];
            const float fx = sb_h2f(t[0]) * fGW, fy = sb_h2f(t[1]) * fGH;   // gray px
            const float gx = (((float)x + 0.5f) / ftw - fso_f[2]) / fso_f[0] * fGW - 0.5f;   // start (gray px)
            const float gy = (((float)y + 0.5f) / fth - fso_f[3]) / fso_f[1] * fGH - 0.5f;
            const float qx = gx + fx, qy = gy + fy;   // where the shift lands in the frame
            // backward texel coordinate, clamped (fmax / fmin also map NaN into range; NaN still fails via the shift)
            const float kx = std::fmin(std::fmax(((qx + 0.5f) / fGW * fso_b[0] + fso_b[2]) * ftw - 0.5f, -1.0f), ftw);
            const float ky = std::fmin(std::fmax(((qy + 0.5f) / fGH * fso_b[1] + fso_b[3]) * fth - 0.5f, -1.0f), fth);
            const float x0f = std::floor(kx), y0f = std::floor(ky);
            const float ax = kx - x0f, ay = ky - y0f;
            const int ix = (int)x0f, iy = (int)y0f;
            float b[2];
            for (int c = 0; c < 2; ++c)
                b[c] = (1.0f - ay) * ((1.0f - ax) * bwd_at(ix, iy, c) + ax * bwd_at(ix + 1, iy, c)) +
                       ay * ((1.0f - ax) * bwd_at(ix, iy + 1, c) + ax * bwd_at(ix + 1, iy + 1, c));
            const float ex = 2.0f * (fx + b[0] * fGW), ey = 2.0f * (fy + b[1] * fGH);   // round trip, raw px
            const float e2 = ex * ex + ey * ey;
            err[(size_t)y * tw + x] = std::sqrt(e2);
            if (!(e2 <= tol2)) {   // also NaN
                t[0] = 0;
                t[1] = 0;
                ++n;
            }
        }
    if (med) {
        std::nth_element(err.begin(), err.begin() + err.size() / 2, err.end());
        *med = err.empty() ? 0.0f : err[err.size() / 2];
    }
    return n;
}

bool align_frame(const Image &comp, const Shot &s, const Config &cfg, FlowField &out, std::string *why, double *ms,
                 int jitter_index) {
    auto fail = [&](const std::string &w) {
        const std::string m = (s.al84 ? "RCam 8.4 alignment: " : "RCam 6.3 alignment: ") + w;
        if (why) *why = m;
        set_error(m);
        std::fprintf(stderr, "[rob63s] %s\n", m.c_str());
        return false;
    };
    const auto t0 = std::chrono::steady_clock::now();
    if (!s.a63) return fail("not set up for this burst");
    if (comp.w != s.W || comp.h != s.H) return fail("frame size differs from the reference");
    // the frame's sensor values: the loader's copy as is (no copy), else recovered
    const size_t n = (size_t)s.W * s.H;
    std::vector<uint16_t> rec;
    const uint16_t *px = nullptr;
    if (comp.dn && comp.dn->size() == n) px = comp.dn->data();
    else {
        if (!sensor_values(comp, cfg, rec) || rec.size() != n) return fail("no sensor values for the frame");
        px = rec.data();
    }
    float x0 = 1.0f, xk = 1.0f;
    exposure_pair(s, comp, x0, xk);
    if (s.al84) {
        // RCam 8.4 Alignment (exact) (mfsr84.cpp AlignBurst): gain X_base / X_k (8.4: no 4x rule), the frame's grid
        // offset from 8.4's tables on its 8 gray px flow grid, then ConvertAlignment; flow_scale_offset.zw = offset / GW, GH
        int jx = 0, jy = 0;
        hhsr::rcam84a::grid_offset(jitter_index, 8, jx, jy);
        float fso[4] = {s.fso63[0], s.fso63[1], (float)jx * (1.0f / (float)s.GW), (float)jy * (1.0f / (float)s.GH)};
        float fso_b[4] = {s.fso63[0], s.fso63[1], s.fso63[2], s.fso63[3]};   // the backward texture (no grid offset)
        if (cfg.rcam84_lookup_fix) {
            // Config::rcam84_lookup_fix: texel = floor((g + 0.5 + j + shift) / 8), shift = -layout origin - window inset -
            // (window - stride) / 2, so each grey pixel reads the tile whose final 8.4 window is centred on it
            const int S = 8, tl = std::min(2 * S, s.a63_tile), sh = (s.a63_tile - tl) / 2;
            const float shx = (float)(-s.L84.ox - sh) - 0.5f * (float)(tl - S);
            const float shy = (float)(-s.L84.oy - sh) - 0.5f * (float)(tl - S);
            fso[2] = ((float)jx + shx) / ((float)S * (float)s.L84.tw);
            fso[3] = ((float)jy + shy) / ((float)S * (float)s.L84.th);
            fso_b[2] = shx / ((float)S * (float)s.L84.tw);
            fso_b[3] = shy / ((float)S * (float)s.L84.th);
        }
        hhsr::rcam84a::Sensor cs;
        cs.px = px; cs.w = s.W; cs.h = s.H;
        std::vector<uint16_t> tex;
        std::string aw;
        bool ok;
        {
            std::lock_guard<std::mutex> lk(s.al84_mu);   // the aligner reuses its frame planes
            ok = s.al84->align(cs, x0 / xk, jx, jy, tex, &aw);
        }
        if (!ok) return fail(aw);
        const int tw = s.L84.tw, th = s.L84.th;
        if (tex.size() != (size_t)tw * th * 4) return fail("flow texture size");
        if (s.fb && s.fb_ref_px.size() == n) {   // forward-backward check: the reference aligned back to this frame
            hhsr::rcam84a::Sensor fs;
            fs.px = px; fs.w = s.W; fs.h = s.H;
            hhsr::rcam84a::Sensor rs;
            rs.px = s.fb_ref_px.data(); rs.w = s.W; rs.h = s.H;
            std::string bw;
            auto back = hhsr::rcam84a::Aligner::create(fs, s.white, s.black_site, s.a63_tile, s.fb_threads, &bw);
            std::vector<uint16_t> btex;
            if (!back || !back->align(rs, xk / x0, 0, 0, btex, &bw) || btex.size() != tex.size())
                return fail("forward-backward check: " + (bw.empty() ? std::string("backward alignment") : bw));
            float med = 0.0f;
            const size_t z = fb_check_texture(tex, fso, btex, fso_b, tw, th, s.GW, s.GH, s.fb_tol, &med);
            std::fprintf(stderr, "[rob63s] forward-backward check (8.4 aligner): %zu of %d tiles no shift (tolerance %.3g raw px, "
                         "median round trip %.3f raw px)\n", z, tw * th, (double)s.fb_tol, (double)med);
        }
        flow_from_texture(std::make_shared<const std::vector<uint16_t>>(std::move(tex)), tw, th, fso, s.W, s.H, out);
        if (ms) *ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        return true;
    }
    rcam63::RawFrame rf;   // cpu/noise_unb.cpp Aligner::wrap
    rf.format = rcam63::RawFormat::RAW16;
    rf.data = px; rf.width = s.W; rf.height = s.H;
    rf.x0 = s.a63_x0; rf.y0 = s.a63_y0;
    for (int c = 0; c < 4; ++c) rf.black[c] = s.black_site[c];
    rf.gain = align_gain(x0, xk);
    // RCam 8.4's per-frame grid jitter (gray px of the 6.3 grid's own flow stride): the final flow grid's windows move by
    // it (rcam63_align.h RawFrame::grid_offset_x / y) and the frame's flow_scale_offset.zw carries it (8.4: + jitter / GW,
    // GH; added here to 6.3's layout term -offset / GW, GH)
    int jx = 0, jy = 0;
    grid_jitter(jitter_index, s.prm63.flow_stride, jx, jy);
    rf.grid_offset_x = jx;
    rf.grid_offset_y = jy;
    float fso[4] = {s.fso63[0], s.fso63[1], s.fso63[2], s.fso63[3]};
    if (jx != 0 || jy != 0) {
        fso[2] = (float)(jx - s.L63.ox) * (1.0f / (float)s.GW);
        fso[3] = (float)(jy - s.L63.oy) * (1.0f / (float)s.GH);
    }
    std::vector<uint16_t> tex;
    try {   // Aligner::align: align_frame, then ConvertAlignment (scale 1 / gray size, with its median)
        const rcam63::Flow f = rcam63::align_frame(s.bp63, rf, s.prm63, nullptr);
        tex = rcam63::to_flow_texture(f, 1.0f / (float)f.gray_w, 1.0f / (float)f.gray_h, true);
    } catch (const std::exception &e) {
        return fail(e.what());
    }
    const int tw = s.L63.tw, th = s.L63.th;
    if (tex.size() != (size_t)tw * th * 4) return fail("flow texture size");
    if (s.fb && s.fb_ref_px.size() == n) {   // forward-backward check: the reference aligned back to this frame
        std::vector<uint16_t> btex;
        try {
            rcam63::RawFrame fb = rf;   // this frame as the base
            fb.gain = align_gain(xk, xk);
            fb.grid_offset_x = 0;
            fb.grid_offset_y = 0;
            const rcam63::BasePyramid bp = rcam63::build_base(fb, s.prm63);
            rcam63::RawFrame ra = fb;   // the reference as the frame aligned to it
            ra.data = s.fb_ref_px.data();
            ra.gain = align_gain(xk, x0);
            const rcam63::Flow bf = rcam63::align_frame(bp, ra, s.prm63, nullptr);
            btex = rcam63::to_flow_texture(bf, 1.0f / (float)bf.gray_w, 1.0f / (float)bf.gray_h, true);
        } catch (const std::exception &e) {
            return fail(std::string("forward-backward check: ") + e.what());
        }
        if (btex.size() != tex.size()) return fail("forward-backward check: backward flow texture size");
        float med = 0.0f;
        const size_t z = fb_check_texture(tex, fso, btex, s.fso63, tw, th, s.GW, s.GH, s.fb_tol, &med);
        std::fprintf(stderr, "[rob63s] forward-backward check (6.3 aligner): %zu of %d tiles no shift (tolerance %.3g raw px, "
                     "median round trip %.3f raw px)\n", z, tw * th, (double)s.fb_tol, (double)med);
    }
    flow_from_texture(std::make_shared<const std::vector<uint16_t>>(std::move(tex)), tw, th, fso, s.W, s.H, out);
    if (ms) *ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    return true;
}

bool inject_flow(const std::string &dir, int k, const Shot &shot, FlowField &out, std::string *why) {
    auto fail = [&](const std::string &w) {
        if (why) *why = w;
        return false;
    };
    int d2[2] = {0, 0};
    float fso[4];
    {
        FILE *f = std::fopen((dir + "/fso_f" + std::to_string(k) + ".bin").c_str(), "rb");
        if (!f) return fail("no fso_f" + std::to_string(k) + ".bin");
        const bool ok = std::fread(d2, 4, 2, f) == 2 && std::fread(fso, 4, 4, f) == 4;
        std::fclose(f);
        if (!ok || d2[0] <= 0 || d2[1] <= 0) return fail("bad fso file");
    }
    const int tw = d2[0], th = d2[1];
    if (!shot.a63 || tw != shot.L63.tw || th != shot.L63.th || std::memcmp(fso, shot.fso63, sizeof fso) != 0)
        return fail("frame " + std::to_string(k) + ": the texture's grid / flow_scale_offset is not this shot's 6.3 layout");
    auto tex = std::make_shared<std::vector<uint16_t>>((size_t)tw * th * 4);
    {
        FILE *f = std::fopen((dir + "/flow_f" + std::to_string(k) + ".u16").c_str(), "rb");
        if (!f) return fail("no flow_f" + std::to_string(k) + ".u16");
        const bool ok = std::fread(tex->data(), 2, tex->size(), f) == tex->size();
        std::fclose(f);
        if (!ok) return fail("short flow texture");
    }
    flow_from_texture(std::move(tex), tw, th, fso, shot.W, shot.H, out);
    return true;
}

bool texel_tail(const FlowField &flow, int gw, int gh, std::vector<float> &out) {
    out.clear();
    if (!flow.rcam_tex || flow.rcam_tw <= 0 || flow.rcam_th <= 0) return false;
    int OW = 0, OH = 0;
    {
        std::lock_guard<std::mutex> lk(g_tail_mu);
        if (g_tail.empty() || gw != g_tail_gw || gh != g_tail_gh) return false;
        OW = g_tail_ow;
        OH = g_tail_oh;
        out.reserve(g_tail.size() + (size_t)OW + (size_t)OH);
        out.assign(g_tail.begin(), g_tail.end());
    }
    // the flow-texture texel RCam 6.3's merge shader reads at each output column / row (sb_merge_pixel), through THIS
    // frame's flow_scale_offset (its grid jitter)
    out.resize(out.size() + (size_t)OW + (size_t)OH);
    float *tx = out.data() + (out.size() - (size_t)OW - (size_t)OH), *ty = tx + OW;
    for (int x = 0; x < OW; ++x) tx[x] = (float)rcam_texel(x, OW, flow.rcam_fso[0], flow.rcam_fso[2], flow.rcam_tw);
    for (int y = 0; y < OH; ++y) ty[y] = (float)rcam_texel(y, OH, flow.rcam_fso[1], flow.rcam_fso[3], flow.rcam_th);
    return true;
}

int rcam_texel(int x, int n, float s, float o, int nt) { return sb_nearest_index(sb_mad(frag_tc(x, n), s, o), nt); }

void prewarm(bool fast) { (void)shared_device(fast); }

bool merge84_active(const Shot &s) { return s.s84 && rob84s::merge_active(*s.s84); }
std::string merge84_why_not(const Shot &s) { return s.s84 ? rob84s::merge_why_not(*s.s84) : std::string(); }
std::shared_ptr<rob84s::Shot> merge84_shot(const Shot &s) { return s.s84; }

std::string last_error() {
    std::lock_guard<std::mutex> lk(g_err_mu);
    return g_err;
}

std::string describe(const Shot &s) {
    char b[768];
    std::snprintf(b, sizeof b,
                  "RCam 6.3.017 MFM robustness (%s, sensor values %s): %dx%d white %d black %.6g wb %.6g/%.6g/%.6g "
                  "noise %.6g/%.6g | mean signal %.6g snr %.6g force_rgb %d | unblocker %dx%d | base exposure %.6g s ISO %d "
                  "(burst min ISO %d)",
                  s.device.c_str(), s.dn_loader ? "from the loader" : "recovered", s.W, s.H, s.white, s.black_site[0], s.wb[0],
                  s.wb[1], s.wb[3], s.noise_s, s.noise_o, (double)s.msl, (double)s.snr, (int)s.force_rgb, s.uw, s.uh, s.exp_ref,
                  s.iso_ref, s.min_iso);
    std::string d = b;
    if (s.al84) {
        std::snprintf(b, sizeof b,
                      " | RCam 8.4 alignment (%s): tile %d gray px, flow texture %dx%d, layout offset (%d, %d), "
                      "flow_scale_offset %.9g %.9g + per-frame grid offset",
                      s.al84->backend_name(), s.a63_tile, s.L84.tw, s.L84.th, s.L84.ox, s.L84.oy, (double)s.fso63[0],
                      (double)s.fso63[1]);
        d += b;
    } else if (s.a63) {
        std::snprintf(b, sizeof b,
                      " | RCam 6.3 alignment: tile %d gray px, flow texture %dx%d, layout offset (%d, %d), "
                      "flow_scale_offset %.9g %.9g %.9g %.9g, %zu pyramid entries",
                      s.a63_tile, s.L63.tw, s.L63.th, s.L63.ox, s.L63.oy, (double)s.fso63[0], (double)s.fso63[1],
                      (double)s.fso63[2], (double)s.fso63[3], s.bp63.ent.size());
        d += b;
    }
    return d;
}

}  // namespace rob63s
