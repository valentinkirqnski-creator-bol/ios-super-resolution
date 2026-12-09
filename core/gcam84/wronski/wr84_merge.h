// wr84_merge.h - Wronski et al. kernel-regression merge (the app's commit 88759c3) as a drop-in replacement of ONLY the
// merge + normalise passes of the GCam 8.4.167 SABRE engine (core/gcam84/sabre). GCam 8.4's frame selection, alignment
// and robustness run unchanged; this merge consumes their flow textures and dilated weights (see wr84_shared.h for the
// exact flow / mask mapping) and writes the SABRE normalised texture (RGBA16F rows), so GCam's resolve, merge-count map,
// DNG writer and the 8.4 finishing are untouched.
//
// What is 88759c3 (bit-identical on the same inputs, tools/gcam84_wronski/test_wr84.cpp):
//   * kernel covariance: estimate_kernels with kernel_tensor16 (16-gradient green structure tensor on GAT greens),
//     SelectionLaw::Linear, every frame its own (the reference's for the reference, a comparison frame's own read at
//     its warped position);
//   * comparison frames: accumulate_comp (steerable kernel, 3 x 3 taps around round(lr + flow), out-of-frame skip,
//     R x kernel weight), then the reference: accumulate_ref (radius 1, no denoise power, no demosaic fallback),
//     summed in that order into float num / den;
//   * normalisation: num / den where den > 0, else 0;
//   * D_th / D_tr: 88759c3's SNR lerp (tune_config_snr: brightness = mean of the reference's normalised samples, sigma
//     = the Monte Carlo noise std at that brightness (robustness.cpp noise_std_single, seeded NumPy MT19937), SNR
//     clamped to [6, 30], D_th 0.81 -> 0.71, D_tr 1.24 -> 1.0); k_detail / k_denoise / k_stretch / k_shrink FIXED
//     (Params; the user's values, NOT 88759c3's SNR lerp of k_detail / k_denoise).
// What is GCam's: the samples' normalisation (the SABRE gains / black-times-gains of each frame, i.e. (DN - black) /
// (white - black) x AWB gain x exposure ratio), the flow, the robustness weight, the output texture format + alpha.
#pragma once
#include <array>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "../sabre/sabre84_device.h"
#include "wr84_shared.h"

namespace wr84 {

using sabre84::SbBuf84;

// merge parameters. Defaults = the user's choice for this toggle (2026-12-03): k_detail 0.17, k_denoise 1.0,
// k_stretch 3, k_shrink 1, fixed (88759c3 itself: k_stretch 4, k_shrink 2, k_detail / k_denoise SNR-lerped).
struct Params {
    float k_detail = 0.17f;
    float k_denoise = 1.0f;
    float k_stretch = 3.0f;
    float k_shrink = 1.0f;
    bool d_snr_lerp = true;   // 88759c3: D_th / D_tr from the SNR lerp; false: the two values below (88759c3's defaults)
    float D_th = 0.76f;
    float D_tr = 1.12f;
    int selection = 1;        // 1 linear (88759c3 default), 0 hard threshold (460-main)
};

// what the shot gives the merge (all in merge order, frame 0 = the base / reference)
struct ShotIn {
    int W = 0, H = 0;              // raw view (rect A, input pixels)
    int OW = 0, OH = 0;            // merge framebuffer (= scale x view)
    int scale = 1;                 // 1 (1x, zoom2x native) or 2 (full2x, zoom2x_2xgrid)
    int bayer = 2;                 // GCam enum: 1 RGGB, 2 BGGR, 3 GRBG, 4 GBRG
    int tw = 0, th = 0;            // flow texture size (TileLayout)
    int QW = 0, QH = 0;            // dilated weight / accumulated mask size
    float noise_s = 0, noise_o = 0;// base frame's DNG NoiseProfile (scale, offset) -> 88759c3 alpha_dng / beta_dng (all channels)
    std::vector<std::array<float, 4>> gains, blt;   // SABRE uniforms per frame, uniform order R, G (R row), G (B row), B
    std::vector<std::array<float, 4>> fso;          // SABRE flow_scale_offset per frame (frame 0 unused)
    std::vector<std::array<float, 6>> pre;          // global pre-alignment model per frame (Sb84MergeP::pre); empty = off
    std::vector<int> pre_on;                        //   per frame (Sb84MergeP::pre_on)
    int site[4] = {3, 2, 1, 0};    // Shot84::site: CFA site (row-major 2x2) of R, G (R row), G (B row), B
    float a_scale = 0, a_bias = 0; // SABRE normalise: alpha = accumulated x a_scale + a_bias
};

// the run's derived values (diagnostics)
struct Derived {
    float alpha = 0, beta = 0;     // GAT noise model
    float brightness = 0, sigma = 0, snr = 0;   // 88759c3 tune_config_snr inputs / result (snr clamped to [6, 30])
    float D_th = 0, D_tr = 0;
};

// 88759c3's CFA description from GCam's bayer enum: channel per site, R / B positions, t16 flags
void cfa_info(int bayer, int ch[4], int &ry, int &rx, int &by, int &bx, int &blue_top, int &diag);
// 88759c3 Config::noise_alpha() / noise_beta() (noise_model_match_460 = true: mean of the three channel values)
float noise_alpha_460(const float a[3]);
float noise_beta_460(const float b[3]);
// 88759c3 robustness.cpp noise_std_at_brightness: the Monte Carlo noise std of one brightness bin (bit-identical)
float noise_std_at_brightness(float brightness, float alpha, float beta);
// 88759c3 snr_tuning.cpp: brightness (sequential float mean of the reference's samples) -> SNR -> D_th / D_tr
void snr_tune(const uint16_t *raw0, int W, int H, const float gs[4], const float bs[4], float alpha, float beta, Derived &d);

// all uniforms of a run
struct Setup {
    Derived d;
    Wr84CovP cov_base{};                 // per-frame copies differ only in gs / bs
    std::vector<Wr84CovP> cov;           // per frame
    std::vector<Wr84MergeP> merge;       // per frame (y0 / rows set per band)
    Wr84NormP norm{};                    // (y0 / rows set per band)
};
// raw0 = the base frame's mosaic (for the SNR); false + why on bad input
bool make_setup(const ShotIn &in, const Params &prm, const uint16_t *raw0, Setup &s, std::string *why);

// ------------------------------------------------------------------ CPU passes (ground truth; the CPU device)
void cov_cpu(const Wr84CovP &p, const uint16_t *raw, float *cov, int threads = 0);
void comp_band_cpu(const Wr84MergeP &p, const uint8_t *alu, const uint16_t *raw, const float *cov, const uint16_t *flow,
                   const uint8_t *dil, const float *tox, const float *toy, float *nd, int threads = 0);
void ref_band_cpu(const Wr84MergeP &p, const uint16_t *raw, const float *cov, float *nd, int threads = 0);
void norm_band_cpu(const Wr84NormP &p, const uint8_t *alu, const uint8_t *accum, const float *tox, const float *toy, const float *nd,
                   uint16_t *norm, int threads = 0);

// ------------------------------------------------------------------ device (Metal on the phone, msl_shim / CPU on the PC)
// Buffers are the SABRE device's host-visible SbBuf84s (allocated by SabreDevice84::alloc). Work is enqueued in order;
// commit submits, wait blocks until everything submitted is done (the CPU / shim devices run synchronously).
class Device84 {
public:
    virtual ~Device84() {}
    virtual const char *name() const = 0;
    virtual void cov(const Wr84CovP &p, SbBuf84 raw, SbBuf84 cov) = 0;
    virtual void comp(const Wr84MergeP &p, SbBuf84 alu, SbBuf84 raw, SbBuf84 cov, SbBuf84 flow, SbBuf84 dil, SbBuf84 tox, SbBuf84 toy,
                      SbBuf84 nd) = 0;
    virtual void ref(const Wr84MergeP &p, SbBuf84 raw, SbBuf84 cov, SbBuf84 nd) = 0;
    virtual void norm(const Wr84NormP &p, SbBuf84 alu, SbBuf84 accum, SbBuf84 tox, SbBuf84 toy, SbBuf84 nd, SbBuf84 out) = 0;
    virtual void commit() {}
    virtual bool wait(std::string *) { return true; }
};
std::unique_ptr<Device84> make_cpu_device(int threads = 0);

// One output band [y0, y0 + rows) of the merge into `norm` (RGBA16F, OW x rows x 4): zeroes nd (OW x rows x 6 floats),
// enqueues every comparison frame, then the reference, then the normalise; commit + wait. raw / cov / flow / dil per
// frame (merge order; flow[0] / dil[0] unused). The engine's SABRE device must be idle (its buffers are read).
bool merge_band(Device84 &dev, const Setup &s, int y0, int rows, SbBuf84 alu, const std::vector<SbBuf84> &raw,
                const std::vector<SbBuf84> &cov, const std::vector<SbBuf84> &flow, const std::vector<SbBuf84> &dil, SbBuf84 accum,
                SbBuf84 tox, SbBuf84 toy, SbBuf84 nd, SbBuf84 norm, std::string *why);

// bytes the merge needs on top of the SABRE engine's buffers: covariance per frame + one band of num / den
inline size_t cov_bytes(int W, int H) { return (size_t)(W / 2) * (size_t)(H / 2) * 3u * sizeof(float); }
inline size_t nd_bytes(int OW, int band_rows) { return (size_t)OW * (size_t)band_rows * 6u * sizeof(float); }

}  // namespace wr84
