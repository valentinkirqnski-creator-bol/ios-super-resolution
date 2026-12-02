// The whole burst pipeline of Downloads/wronskietalplusunblocker (super_resolution.process / main),
// ported: SNR estimate and SNR-based parameters, per-burst noise LUT, the unblocker score grid of the
// reference (unblocker.py), reference pyramid + local stats, then per comparison frame: grey, pyramid,
// align, flow texture, local stats, rejection (with the unblocker), 5x5 min added to the accumulated
// rejection, precision, fusion; then the reference merged LAST (zero flow, unit rejection, precision /
// reference_fallback_boost where the accumulated rejection < frame_t); output num / den, NaN -> 0,
// clipped to [0, 1] (cli.py's DNG path), flipped back to the burst's CFA orientation. No
// post-processing (DNG output).
//
// Memory: one frame is resident at a time (the reference is loaded twice: at the start for its
// statistics / unblocker / pyramid, and again at the end for its merge); the accumulators are
// 2 x out_w x out_h x 3 floats (1.16 GB at 48 MP); plus one guide-size float plane for the
// accumulated rejection and a (raw / 8) unblocker grid. The output is handed out in row bands.
//
// Robustness: Config::robustness_model selects GCam SABRE 6.3-style robustness (default; wr_sabre_shared.h:
// guide, filtered base, rejection, 5x5 dilation, SABRE unblocker and noise LUT) or the package's own
// (local stats, rejection, 5x5 min, package unblocker). accumulated = sum of the frames' final weights.
//
// process_burst + CpuBackend are the PC parity reference. On Apple GPUs the whole burst runs through
// wr::process_burst_metal (wr_metal.h: alignment, robustness and merge on the GPU, decode overlapped,
// the reference kept resident); its kernels share their per-pixel code with this path
// (wr_shaders_shared.h, wr_align_shared.h), and its orchestration is wr_gpu_burst.h.
#pragma once

#include <functional>
#include <memory>
#include <string>

#include "wr_shaders_cpu.h"

namespace wr {

// Robustness (rejection) model of the merge.
enum class RobustnessModel {
    SABRE63,   // GCam SABRE 6.3.017-style guide / rejection / dilation / unblocker (wr_sabre_shared.h)
    WRONSKI,   // the package's: local stats, Alg. 6 rejection, 5x5 min, its unblocker (upstream parity)
};

// config.py defaults
struct Config {
    float scale = 2.f;
    // alignment
    std::vector<int> factors{2, 4, 4, 4};
    std::vector<int> search_radii{1, 3, 3, 3, 3};
    std::vector<Norm> metrics{Norm::L1, Norm::L2, Norm::L2, Norm::L2, Norm::L2};
    int ica_iterations = 3;
    int tile_size = 0;                 // 0 = SNR based
    // robustness
    bool robustness_enabled = true;
    bool robustness_noise_correction = true;
    float k_green_diff_impact = 2.f, R_mult = 1.f, R_threshold = 0.f, M_th = 1e-4f, k_std = 5.f, R_boost = 6.f;
    int local_stats_warp_filter = 2;   // biquadratic
    // merging
    bool covariance_isotropic = false;
    bool enable_green_diff = true;
    bool covariance_noise_correction = true;
    float sigma_detail = -1, k_denoise = -1, k_stretch = -1, k_shrink = -1, D_th = -1, D_tr = -1;   // -1 = SNR based
    // MergingConfig: reference fallback (the reference's kernels widen where few comparison frames merged)
    float frame_t = 4.f, reference_fallback_boost = 2.f;
    // robustness model; robustness_enabled = false still means unit weights for every frame
    RobustnessModel robustness_model = RobustnessModel::SABRE63;
    // SABRE63 constants (GCam 6.3.017 values)
    float sabre_mult_rgb = 0.15f, sabre_mult_green = 1.5f;   // colour-difference multipliers
    float sabre_boost = 6.f, sabre_boost_var_ratio = 25.f;   // motion boost, variance gate (x noise)
    float sabre_motion_factor = 1e-4f;                       // motion threshold = (2016 / flow width) x this
    float sabre_unblocker_factor = 1e-4f;                    // unblocker threshold = (2016 / flow width) x this
    float sabre_unblocker_scale = 0.2f, sabre_unblocker_offset = 0.45f;
    float sabre_exposure_k = 1.f;                            // K: exposure ratio base / alt (app matches exposure)
    // SABRE63 edge-shift rejection (gradient-correlation test on the alignment grey): a 5x5 difference that
    // correlates with the reference edge profile (|rho| from rho_lo to rho_hi) and implies a shift of tau
    // to 2 tau guide px is rejected; min()'d with the SABRE weight before the 8-bit store
    bool edge_shift_enabled = true;
    float sabre_green_only_ratio = 3.f;   // green-only guide: green variance > ratio x 2 x LUT green variance
    float sabre_dilate_divisor = 3.f;     // merge weight = 1 - (5x5 sum of 1 - w) / divisor
    // Alignment: the GCam 6.3.017 aligner (core/gcam63_align, bit-exact vs GCam's AlignBurst) instead of the
    // package's. Needs BurstInput::black / white. CPU path only so far: process_burst_metal reports a setup
    // failure when it is on, so callers fall back to process_burst.
    bool gcam63_align_enabled = true;
    // Exposure match of the comparison frames (the app's rule, Config::exposure_match_enabled): g =
    // exposure(0) / exposure(k) clamped to [0.67, 1.5], none when |g - 1| <= 0.002 or an exposure is unknown;
    // the frame is scaled by g (brightened samples capped at saturation, 1.0 normalised) after the GCam
    // aligner took its unscaled DN (which gets g as its own gain), before the Wronski aligner and robustness.
    bool exposure_match = true;
    float edge_shift_tau = 0.05f, edge_shift_rho_lo = 0.5f, edge_shift_rho_hi = 0.8f;
    // UnblockerConfig (unblocker_enabled switches the active model's unblocker)
    bool unblocker_enabled = true;
    float unblocker_t = 0.05f, unblocker_s = 5.33f, unblocker_motion_threshold = 1e-4f, unblocker_fallback_value = 0.2f;
    float force_snr = -1;
};

struct BurstInput {
    int frame_count = 0;
    int width = 0, height = 0;          // raw size (even)
    int cfa[2][2] = {{0, 1}, {1, 2}};   // colour index per site (0 R, 1 G, 2 B)
    double alpha[4] = {0, 0, 0, 0};     // DNG NoiseProfile, R G1 B G2
    double beta[4] = {0, 0, 0, 0};
    std::string noise_draws_path;       // Resources/wronski/wr_noise_draws.bin
    // Optional per-site divisor applied right after load, site (y & 1) * 2 + (x & 1) in the burst's own
    // CFA orientation: v * (1.0f / site_div[site]) in both paths (e.g. a loader's pre-whitening gains,
    // so the engine can hand over its buffers without a copy). Default 1 = unchanged.
    float site_div[4] = {1.f, 1.f, 1.f, 1.f};
    // White-balance gains R, G1, B, G2 (G-normalised, e.g. 1 / AsShotNeutral), by colour in the RGGB-
    // oriented frame (G1 = green on the red rows). Used by the SABRE63 guide and noise LUT only.
    float wb[4] = {1.f, 1.f, 1.f, 1.f};
    // Frame k (0 = reference) as black-subtracted, white-normalized raw in the burst's own CFA
    // orientation, no white balance, no clipping (utils_dng.get_raw_arrays before the RGGB flip).
    // process_burst calls it once per comparison frame and TWICE for the reference (k = 0 first, and
    // again after the last comparison frame for the reference merge); both calls must return the same
    // data. process_burst_metal calls it once per frame, k = 0 on the calling thread, then k = 1 .. N-1
    // in order on one background thread (never concurrently with itself).
    std::function<bool(int k, Plane& raw)> load;
    // Exposure of frame k (shutter x ISO), queried after load(k); unset / <= 0 = unknown (no exposure match).
    std::function<double(int k)> exposure;
    // Raw levels for the GCam aligner: black per CFA site (y & 1) * 2 + (x & 1) in the burst's own
    // orientation, and white, in DN; white <= 0 = unknown (the GCam aligner is then not used).
    float black[4] = {0.f, 0.f, 0.f, 0.f};
    float white = 0.f;
};

// Per-burst robustness inputs: the active model's unblocker grid; SABRE63: its noise LUT and gains.
struct RobustnessSetup {
    UnblockerGrid unblocker;
    Tex4 sabre_lut;                         // 10 x 1 (wr_noise.h sabre_noise_lut)
    float gains[4] = {1.f, 1.f, 1.f, 1.f};  // per RGGB site (0,0), (1,0), (0,1), (1,1): wb x K
    float noise_alpha_mean = 0.f, noise_beta_mean = 0.f;   // mean of BurstInput alpha / beta (edge shift)
};
// SABRE63 kernel parameters for a guide grid / raw size / flow texture geometry.
WrSabreParams sabre_params(const Config& cfg, const RobustnessSetup& rs, const FlowTex& flow_geometry, int raw_w,
                           int raw_h);

// GPU work of one burst (Metal on the phone, wr_shaders_cpu on the PC). Call order: init, reference,
// frame x (N - 1), merge_reference, read_rows / read_accumulated, release.
class Backend {
public:
    virtual ~Backend() {}
    virtual bool init(int raw_w, int raw_h, int out_w, int out_h, const NoiseLut& lut, const Config& cfg,
                      const WrPrecisionParams& prec) = 0;
    // Reference statistics (kept for every comparison frame) and the robustness setup.
    virtual bool reference(const Plane& rggb, const RobustnessSetup& rs) = 0;
    // One comparison frame: local stats, rejection, 5x5 min (+= accumulated rejection), precision, fusion.
    virtual bool frame(const Plane& rggb, const FlowTex& flow) = 0;
    // The reference, merged after every comparison frame: zero flow, unit rejection, reference fallback.
    virtual bool merge_reference(const Plane& rggb, const FlowTex& zero_flow) = 0;
    // num / den of output rows [y0, y0 + h) in RGGB orientation, 3 floats per pixel each.
    virtual bool read_rows(int y0, int h, float* num, float* den) = 0;
    // Accumulated rejection, guide size (raw_w / 2 x raw_h / 2), RGGB orientation, row-major.
    virtual bool read_accumulated(float* out) = 0;
    virtual void release() = 0;
};

class CpuBackend : public Backend {
public:
    bool init(int raw_w, int raw_h, int out_w, int out_h, const NoiseLut& lut, const Config& cfg,
              const WrPrecisionParams& prec) override;
    bool reference(const Plane& rggb, const RobustnessSetup& rs) override;
    bool frame(const Plane& rggb, const FlowTex& flow) override;
    bool merge_reference(const Plane& rggb, const FlowTex& zero_flow) override;
    bool read_rows(int y0, int h, float* num, float* den) override;
    bool read_accumulated(float* out) override;
    void release() override;
    // Debug: called with intermediate maps (guide grid, RGGB orientation): "guide_ref_unfiltered",
    // "guide_ref" (4 channels), and per comparison frame k = 1.. "rej" (stored 1 - weight before the
    // dilation), "dil" (the frame's merge weight) and "es" (edge-shift weight, when enabled); k = 0 for the
    // reference maps.
    std::function<void(const char* name, int k, const float* data, int w, int h, int channels)> debug_dump;
private:
    int ow_ = 0, oh_ = 0;
    NoiseLut lut_;
    Config cfg_;
    WrPrecisionParams prec_{};
    Tex4 ref_stats_;   // WRONSKI: blurred local stats; SABRE63: filtered base guide
    RobustnessSetup rs_;
    Plane es_ref_, es_gn_;   // SABRE63 edge shift: reference grey and its normal gradient
    int frame_ = 0;
    Plane accumulated_;
    std::vector<float> num_, den_;
};

struct Progress {
    std::function<void(const std::string&, float)> report;
};

// Runs the burst; write_rows receives output rows [y0, y0 + h) in the burst's CFA orientation,
// 3 floats per pixel (linear camera RGB, clipped to [0, 1]).
// accumulated_out (optional): the accumulated rejection that upstream's main() returns -- the sum over
// the N - 1 comparison frames of their dilated (5x5 min) rejection weights, 0 (rejected everywhere) ..
// N - 1 (merged everywhere), on the guide grid: (height / 2) rows x (width / 2) floats, row-major,
// flipped to the burst's own CFA orientation like the output rows (rggb_to_cfa; no EXIF orientation).
// Divide by N - 1 for upstream's .rob.png mask. Zeros when robustness is disabled.
bool process_burst(const BurstInput& in, const Config& cfg, Backend& gpu,
                   const std::function<bool(int y0, int h, const float* rgb)>& write_rows, int out_w, int out_h,
                   std::string& err, const Progress* progress = nullptr,
                   std::vector<float>* accumulated_out = nullptr);

// The CPU part shared by both paths (super_resolution.process up to the first frame): config checks,
// reference load (+ site_div, RGGB flip), SNR and SNR-based parameters, noise LUT, precision
// parameters, alignment options, unblocker grid.
struct BurstPrep {
    Plane ref;                  // normalized reference, RGGB
    double exposure_ref = 0;    // in.exposure(0)
    double snr = 0;
    SnrParams sp;
    NoiseLut lut;
    WrPrecisionParams prec{};
    AlignOptions ao;
    RobustnessSetup rob;
};
bool prepare_burst(const BurstInput& in, const Config& cfg, BurstPrep& out, std::string& err,
                   const Progress* progress = nullptr);
void site_multipliers(const BurstInput& in, float m[4]);   // 1.0f / site_div
void apply_site_div(Plane& p, const BurstInput& in);       // in the burst's CFA orientation
void cfa_flips(const int cfa[2][2], bool& fx, bool& fy);   // rggb_to_cfa as x / y flips
// Debug (PC tests): process_burst passes every comparison frame's flow texture here when set.
extern std::function<void(int k, const FlowTex& flow)> g_debug_flow;
// Exposure-match gain of a comparison frame (Config::exposure_match), 1 = none.
float exposure_gain(const Config& cfg, double exposure_ref, double exposure_k);
// Scales a normalised frame by g (wr_expo_gain, saturation 1.0); no-op for g == 1.
void apply_exposure_gain(Plane& p, float g);

// The GCam 6.3 aligner (core/gcam63_align) fed and read as GCam's SabreProcessor does: base = frame 0,
// RAW16 DN in the original orientation (from the normalised frames: rint(v (white - black) + black)),
// raw buffer origin (-2 off_x, -2 off_y) of MergeRaw's TileLayout (16 px tiles, stride 8, gcam_tile_layout),
// AlignOptions tile = the SNR tile size (32 / 64 / 16 at SNR < 0.5 / < 2.7 / above, GCam's curve), white,
// per-frame gain; output its ConvertAlignmentHalide texture as a mode-1 FlowTex.
class GcamAligner {
public:
    // ref_rggb: the reference as prepare_burst leaves it (RGGB, site_div applied)
    bool begin(const Plane& ref_rggb, const BurstInput& in, int align_tile);
    // frame: CFA orientation, site_div applied, before the exposure gain; gain: GCam's per-frame gain
    FlowTex align(const Plane& cfa_frame, float gain) const;
    FlowTex geometry() const;
    const GcamTileLayout& layout() const;
private:
    struct Impl;
    std::shared_ptr<Impl> impl_;
};

// Output size for a raw size and scale (round(scale * size)).
inline int output_size(int raw, float scale) { return (int)std::nearbyint((double)scale * raw); }   // Python round()

}  // namespace wr
