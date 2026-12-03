// ref_88759c3.cpp - the ORIGINAL merge / kernel / SNR code of the app's commit 88759c3, compiled unmodified (the sources come
// from `git show 88759c3:...`, fetch_88759c3.py, include path -I<that dir>) behind a small API for test_wr84.cpp. The .cpp
// files are #included so their anonymous-namespace functions (accumulate_comp, accumulate_ref) are callable from the
// wrappers below; the few functions they reference that live elsewhere in 88759c3 and are NOT on the tested path get
// stubs that abort (or return "not available").
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <thread>

#include "core/merge.cpp"
#include "core/kernels.cpp"
#include "core/snr_tuning.cpp"

namespace hhsr {
// ---- robustness.cpp: noise_std_at_brightness and everything it executes (verbatim slices mc_88759c3_a/b.inc); the
// curve cache and the Python-dump loader are stubbed to "absent" (the values are bit-identical either way, see the source)
namespace {
struct NoiseCurves;
static std::mutex g_curve_mu;
static const NoiseCurves *curve_lookup_locked(f32, f32, bool) { return nullptr; }
static bool try_load_python_noise_curves(f32, f32, NoiseCurves &) { return false; }
#include "core/mc_88759c3_a.inc"
}  // namespace
#include "core/mc_88759c3_b.inc"
}  // namespace hhsr

namespace hhsr {
// not on the tested path (ref_demosaic_fallback off, kernel_tensor16 on, gcam_sabre_kernel off, no D3D11)
const Image *merge_ref_demosaic() { return nullptr; }
CovField compute_gcam_kernel_cov(const Image &, const Config &) { std::abort(); }
Image compute_grey_decimate(const Image &, bool) { std::abort(); }
Image compute_gradients(const Image &) { std::abort(); }
bool d3d11_merge_available() { return false; }
bool merge_comp_band_d3d11(const Image &, const FlowField &, const CovField &, const Image &, int, Image &, Image &, int, const Config &,
                           int) {
    return false;
}
}  // namespace hhsr

#include "ref_88759c3.h"

namespace ref88 {

static hhsr::Config make_cfg(const Shot &s) {
    hhsr::Config c;
    c.scale = (float)s.scale;
    c.bayer_mode = true;
    c.kernel = hhsr::KernelShape::Steerable;
    c.selection = s.selection == 0 ? hhsr::SelectionLaw::HardThreshold : hhsr::SelectionLaw::Linear;
    c.kernel_tensor16 = true;
    for (int i = 0; i < 2; ++i)
        for (int j = 0; j < 2; ++j) c.cfa.p[i][j] = (uint8_t)s.cfa[i * 2 + j];
    for (int k = 0; k < 3; ++k) { c.alpha_dng[k] = s.alpha_dng[k]; c.beta_dng[k] = s.beta_dng[k]; }
    c.has_noise_profile = true;
    c.snr_auto_tune = false;
    c.k_detail = s.k_detail; c.k_denoise = s.k_denoise; c.D_th = s.D_th; c.D_tr = s.D_tr;
    c.k_stretch = s.k_stretch; c.k_shrink = s.k_shrink;
    c.num_threads = 0;
    return c;
}
static hhsr::Image image_of(const float *img, int W, int H) {
    hhsr::Image im(H, W, 1);
    std::memcpy(im.data.data(), img, (size_t)W * H * 4);
    return im;
}

void tune_snr(const Shot &s, const float *ref_img, float &k_detail, float &k_denoise, float &D_th, float &D_tr, float &brightness) {
    hhsr::Config c = make_cfg(s);
    c.snr_auto_tune = true;
    const hhsr::Image im = image_of(ref_img, s.W, s.H);
    hhsr::tune_config_snr(im, c, &brightness);
    k_detail = c.k_detail; k_denoise = c.k_denoise; D_th = c.D_th; D_tr = c.D_tr;
}

void estimate_kernels(const Shot &s, const float *img, std::vector<float> &cov4, int &GW, int &GH) {
    const hhsr::Config c = make_cfg(s);
    const hhsr::Image im = image_of(img, s.W, s.H);
    hhsr::CovField f = hhsr::estimate_kernels(im, c);
    cov4.swap(f.cov);
    GW = f.w;
    GH = f.h;
}

namespace {
struct Ctx {
    hhsr::Config cfg;
    hhsr::Image img;
    hhsr::CovField cov;
};
}  // namespace

void comp_band(const Shot &s, const float *img, const float *cov4, int GW, int GH, const Flow &flow, const float *rob_raw,
               const uint8_t *rob8, int OW, int OH, int y0, int rows, float *num, float *den) {
    const hhsr::Config c = make_cfg(s);
    const hhsr::Image im = image_of(img, s.W, s.H);
    hhsr::CovField cv(GH, GW);
    std::memcpy(cv.cov.data(), cov4, cv.cov.size() * 4);
    hhsr::FlowField ff(flow.ny, flow.nx);
    if (flow.tile) std::memcpy(ff.flow.data(), flow.tile, ff.flow.size() * 4);
    if (flow.dense) {
        ff.dense.assign(flow.dense, flow.dense + (size_t)flow.dense_w * flow.dense_h * 2);
        ff.dense_w = flow.dense_w;
        ff.dense_h = flow.dense_h;
        ff.dense_sx = ff.dense_sy = 1.f;
    }
    hhsr::Image rob;
    hhsr::Mask8 m8;
    if (rob_raw) rob = image_of(rob_raw, s.W, s.H);
    if (rob8) {
        m8.h = OH;
        m8.w = OW;
        m8.data.assign(rob8, rob8 + (size_t)OW * OH);
    }
    hhsr::Image nb(rows, OW, 3), db(rows, OW, 3);
    std::memcpy(nb.data.data(), num, nb.data.size() * 4);
    std::memcpy(db.data.data(), den, db.data.size() * 4);
    hhsr::accumulate_comp(im, ff, cv, rob, flow.tile_size, nb, db, y0, c, rob8 ? &m8 : nullptr);
    std::memcpy(num, nb.data.data(), nb.data.size() * 4);
    std::memcpy(den, db.data.data(), db.data.size() * 4);
}

void ref_band(const Shot &s, const float *img, const float *cov4, int GW, int GH, int OW, int y0, int rows, float *num, float *den) {
    const hhsr::Config c = make_cfg(s);
    const hhsr::Image im = image_of(img, s.W, s.H);
    hhsr::CovField cv(GH, GW);
    std::memcpy(cv.cov.data(), cov4, cv.cov.size() * 4);
    hhsr::Image nb(rows, OW, 3), db(rows, OW, 3);
    std::memcpy(nb.data.data(), num, nb.data.size() * 4);
    std::memcpy(db.data.data(), den, db.data.size() * 4);
    hhsr::accumulate_ref(im, cv, nullptr, nb, db, y0, c);
    std::memcpy(num, nb.data.data(), nb.data.size() * 4);
    std::memcpy(den, db.data.data(), db.data.size() * 4);
}

// pipeline_paths.cpp encode_band_rows_ptr load_linear
void normalise(const float *num, const float *den, size_t n, float *rgb) {
    for (size_t p = 0; p < n; ++p)
        for (int c = 0; c < 3; ++c) {
            const float d = den[p * 3 + c];
            rgb[p * 3 + c] = (d > 0.f) ? num[p * 3 + c] / d : 0.f;
        }
}

}  // namespace ref88
