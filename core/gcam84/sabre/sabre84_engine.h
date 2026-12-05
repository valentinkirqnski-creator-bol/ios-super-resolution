// sabre84_engine.h - GCam 8.4.167 SABRE (exact reproduction of C:/Users/valen/gcam84_repro/sabre, sabre84.exe) for
// the app: DNG burst / captured raw frames in, the reference's merged u16 camera RGB out (Adobe-layout DNG, GCam-style
// masks, optional in-memory image + base raw for the finishing). See README.md.
//
//   CPU (the reference's C++, cpu/): DNG / metadata, frame selection (select84, ON), MergeOptions of a real shot
//   (mopt84), shot setup (msl, SNR, params, gains, noise models, LUTs, uniforms: shot84), GCam 8.4 alignment
//   (gcam84_align), unblocker (unblocker84), resolve + merge-count map (resolve84, in bands).
//   GPU (SabreDevice84: Metal on the phone, the msl_shim on the PC): guide + kernel covariance, base reference filter,
//   rejection, dilate, accumulate, merge, normalise -- gpu/Sabre84Kernels.metal.
#pragma once
#include <cstdint>
#include <functional>
#include <string>
#include <vector>

#include "cpu/alg6_84.h"
#include "cpu/gcam84_align.h"
#include "cpu/rawio.h"
#include "sabre84_device.h"
#include "sabre84_io.h"
#include "../wronski/wr84_merge.h"

namespace sabre84 {

// X1 = sabre84 --mode 1x (the full frame merged on its raw grid, 12 MP on a 12 MP sensor).
// Full2x = sabre84 --mode full2x: the full frame merged onto the 2x output grid (2 W x 2 H, 48 MP); out-scale S = 2
// everywhere the output grid enters (merge / normalise fragment coordinates, resolve, merge-count map) = Google's Run
// with gcam84_sabre.exe's 7 size patches.
// Zoom2x = sabre84 --mode zoom2x: GCam 8.4's own 2x digital zoom, the centre crop (sensor / 2: 2016 x 1512 of 4032 x 3024,
// mode_crop84) merged on its raw grid (3 MP) -- Google's code unpatched; the crop also drives frame selection.
// Zoom2x2xGrid = sabre84 --mode zoom2x_2xgrid: the same crop merged onto the 2x output grid (12 MP) = Google's Run with
// the 7 size patches (gcam84_sabre.exe --mode zoom2x_2xgrid --grid-patches all).
enum class Mode { X1, Full2x, Zoom2x, Zoom2x2xGrid };
inline bool mode_is_zoom(Mode m) { return m == Mode::Zoom2x || m == Mode::Zoom2x2xGrid; }
inline int mode_out_scale(Mode m) { return (m == Mode::Full2x || m == Mode::Zoom2x2xGrid) ? 2 : 1; }
inline const char *mode_name84(Mode m) {
    return m == Mode::Full2x ? "2x" : m == Mode::Zoom2x ? "zoom2x" : m == Mode::Zoom2x2xGrid ? "zoom2x_2xgrid" : "1x";
}
struct DebugView84;

// Merge-kernel parameters (SABRE params block p0 k_detail, p1 k_denoise, p4 k_stretch, p5 k_shrink; per shot from the
// library's tuning: p0 / p1 are SNR curves over sqrt(N / 12) x SNR, p4 / p5 constants). They enter only the guide pass
// (covariance_parameters1 / 2). Every value < 0 = GCam's own per-shot value (bit-exact default path).
struct KernelTuning84 {
    float k_detail = -1, k_denoise = -1, k_stretch = -1, k_shrink = -1;
    bool is_default() const { return k_detail < 0 && k_denoise < 0 && k_stretch < 0 && k_shrink < 0; }
};

// "Global pre-alignment" (NOT Google's algorithm; EngineOptions::prealign): per alternate frame a robust global model
// (6-DOF affine by default, or a similarity: rotation, scale, translation) is fitted to GCam's own tile flow (trimmed
// least squares, inlier threshold <= 2 guide px); the alternate frame's GRAY image (the aligner's half-res luma, never
// the Bayer CFA) is resampled through it and GCam's aligner runs again on that, so its tiles find only the residual
// (equivalent to seeding every tile with the model's flow, with the search centred there at every pyramid level); the
// rejection and merge fetches then sample at model(x, y) + residual tile flow per output pixel (the guide pass has no
// flow fetch). GCam's motion prior / unblocker gate (flow plane 2) is taken from the total flow by default, so the
// robustness decisions stay GCam's. Off = GCam's exact path (the kernels' pre_on branch is not taken).
struct PrealignModel84 {
    bool on = false;
    double m[6] = {1, 0, 0, 0, 1, 0};   // alt = (m0 x + m1 y + m2, m3 x + m4 y + m5), guide-pixel coordinates of the view
    double rot_deg = 0, scale = 1, tx = 0, ty = 0;
    int inliers = 0, tiles = 0;
    double rms = 0;                     // inlier residual RMS (guide px)
};

// Robustness controls (Settings). Every value < 0 = GCam's own value for this shot (bit-exact default path).
// README.md "Robustness controls" lists GCam's value and where it comes from.
struct RobustnessTuning84 {
    bool enabled = true;          // false: no rejection (rejection texture 0 -> dilated weight 255; the rest exact)
    float mult_rgb = -1;          // color_difference_multiplier.x  (merge params p14, libgcastartup 0x36bb08)
    float mult_green = -1;        // color_difference_multiplier.y  (p15, 0x36bb0c)
    float boost = -1;             // extra_motion_robustness_boost  (p16, 0x365800)
    float boost_var = -1;         // motion_robustness_boost_variance_threshold (p17, 0x365804)
    float motion_factor = -1;     // motion threshold = (2016 / guide width) x this (p18, immediate 0x280e010/18)
    float unb_factor = -1;        // unblocker_reduction_threshold = (2016 / guide width) x this (driver constant 1e-4)
    float unb_scale = -1;         // unblocker scale  (immediate 0x28144f4/0x2814500)
    float unb_offset = -1;        // unblocker offset (immediate 0x28144f8/0x2814504)
    float fvs_green = -1;         // kFilterVarianceScale, green-only branch (rejection shader text in the library)
    float fvs_rgb = -1;           // kFilterVarianceScale, RGB branch
    float green_ratio = -1;       // guide green-only trigger: gvar > ratio x noise (shader constant 3)
    float dilate_bias = -1;       // dilate: 1 - (sum - bias) / div  (shader constants 0.2 ...
    float dilate_div = -1;        //                                  ... and 2)
    float noise_mult = -1;        // x every noise-estimates LUT entry (guide + rejection noise), GCam x1
    float wscale_mult = -1;       // x the accumulated weight scale (frame-count table), GCam x1
    bool is_default() const {
        return enabled && mult_rgb < 0 && mult_green < 0 && boost < 0 && boost_var < 0 && motion_factor < 0 && unb_factor < 0 &&
               unb_scale < 0 && unb_offset < 0 && fvs_green < 0 && fvs_rgb < 0 && green_ratio < 0 && dilate_bias < 0 &&
               dilate_div < 0 && noise_mult < 0 && wscale_mult < 0;
    }
};
// the values a run used (GCam's or the tuned ones), for the diagnostics / Settings defaults
struct RobustnessValues84 {
    float mult_rgb = 0, mult_green = 0, boost = 0, boost_var = 0, motion_factor = 0, motion_thresh = 0, unb_factor = 0,
          unb_thresh = 0, unb_scale = 0, unb_offset = 0, fvs_green = 0, fvs_rgb = 0, green_ratio = 0, dilate_bias = 0,
          dilate_div = 0, noise_mult = 1, weight_scale = 0;
};

struct EngineOptions {
    RobustnessTuning84 rob;
    KernelTuning84 kern;           // merge-kernel overrides (default: GCam's per-shot values)
    bool prealign = false;         // global pre-alignment (NOT Google's; off = the exact path)
    // "Alignment from 88759c3" (NOT Google's): GCam's aligner output is replaced by the old app's (commit 88759c3) CPU
    // alignment (core/legacy88, that app's default settings). Each flow texel gets 88759c3's displacement at the centre of
    // the guide pixels the merge / rejection fetch it for, so the vector is applied where it was measured. GCam's
    // ConvertAlignment (3x3 median, fp16 texture) still runs on it. Overrides prealign. Off = the exact path.
    bool align88 = false;
    // "Alignment from 88759c3, rob84s grid" (NOT Google's; implies align88): GCam's aligner does not run at all. The flow
    // texture is 88759c3's own raw tile field 1:1 (16 raw px tiles = the texture's 8 guide px texels; no per-frame grid
    // jitter in flow_scale_offset, no 3x3 median, plane 2 = the 3x3 range of the raw field), and every alternate frame is
    // exposure-matched before alignment as 88759c3's loader does. The geometry rob84s (88759c3's GCam robustness) uses.
    bool align88_grid = false;
    // NOT Google's: the unblocker map is all zero (GCam's unblocker never caps a frame's weight). Off = the exact path.
    bool unblocker_off = false;
    // "Robustness: Algorithm 6" (NOT Google's; cpu/alg6_84.h): the whole SABRE robustness (rejection, unblocker, dilate)
    // is replaced by the IPOL / Wronski et al. Algorithm 6 ComputeRobustness on the CPU, fed with this engine's frames,
    // flow and per-frame normalisation (GCam's white balance + exposure equalisation). Its raw-resolution weight r
    // replaces the dilated frame weight the merge (SABRE's or the Wronski merge) multiplies a frame by; the accumulated
    // mask (merge-count map / resolve) is GCam's accumulate pass on r. Off = the exact path.
    bool alg6 = false;
    alg6_84::Params alg6_prm;      // t 0.12, s1 2, s2 12, Mt 0.8 (88759c3's defaults)
    // "Wronski merge" (NOT Google's): ONLY the merge + normalise passes are replaced by the Wronski et al. kernel
    // regression of the app's commit 88759c3 (core/gcam84/wronski, bit-identical to 88759c3's merge.cpp / kernels.cpp on
    // the same inputs); GCam's frame selection, alignment (+ prealign), robustness, merge-count map, DNG and finishing
    // are unchanged. It reads GCam's flow textures and dilated weights (wr84_shared.h). Off = the exact path.
    bool wronski = false;
    // with wronski: false (default) = GCam's resolve is NOT run on the Wronski texture; the rows only get the resolve's
    // final gain (undo AWB), black / white level, rounding and CFA-phase offset (cpu/resolve84.h
    // resolve84_rows_passthrough), as 88759c3's DNG is the merge itself. true = GCam's full resolve (re-demosaic of the
    // merge's own CFA mosaic blended in where GCam merged few frames + green-imbalance averaging; softer, "denoised").
    bool wronski_resolve = false;
    wr84::Params wronski_prm;      // k_detail 0.17, k_denoise 1, k_stretch 3, k_shrink 1 fixed; D_th / D_tr 88759c3's SNR lerp
    // its device: Metal (sabre84_app.cpp: wr84::make_metal_device) / the msl_shim (PC); empty or nullptr = the CPU device
    std::function<std::unique_ptr<wr84::Device84>(std::string *why)> wronski_device;
    int align_tile = 0;            // alignment tile size: 0 = GCam's SNR curve (exact path), else forced 16 / 32 / 64
    bool prealign_affine = true;   // pre-alignment model: true = 6-DOF affine (default: fits hand-rotation keystone better),
                                   //   false = similarity (rotation, scale, translation)
    double prealign_thr_cap = 2.0; // cap of the fit's inlier threshold (guide px): the model follows the dominant motion
    bool prealign_keep_prior = true; // pre-alignment: GCam's motion prior / unblocker gate from the total flow (as GCam sees it)
    std::string lib_path;          // libgcastartup.so 8.4.167 arm64 (md5-checked): Google's tuning data, read at run time
    std::string alu_path;          // sabre84_alu.bin (the measured GPU model tables)
    Mode mode = Mode::X1;
    int max_frames = 8;            // the reference merges the first 8 frames (file order) ...
    bool frame_selection = true;   // ... after GCam's shot-level frame selection (base frame, order, drops; select84)
    bool keep_frames = false;      // true: the frames' pixels are copied to the device, not moved (a second run)
    // Alignment-corruption hook ("Robustness stress test"): called for every alternate frame k (merge order, k >= 1)
    // after GCam's alignment (gcam84::align_frame) and before ConvertAlignment's median / uv scaling / fp16
    // (gcam84::to_flow_texture), on the float tile field (dx, dy in gray px; plane 2 = -MAD), from an alignment worker
    // thread (any order). This is where GCam 8.4 has its own debug hook (inlined at the start of ConvertAlignment
    // 0x282c328, flags p / sigma, minstd_rand state constant-initialised to 1): cpu/stress84.h make_stress84_hook
    // reproduces it exactly (sabre84_app.cpp: Config::gcam84_stress / _p / _sigma; empty = off).
    std::function<void(int k, gcam84::Flow &flow)> flow_hook;
    // outputs
    std::string dng_path;          // Adobe-layout linear DNG; empty: none
    std::vector<DngTag> dng_tags;  // IFD0 camera / colour tags; empty + files given: those of the SELECTED base DNG
    std::string software = "GCam 8.4.167 SABRE (exact reproduction)";
    bool keep_rgb = false;         // keep the whole u16 RGB image in EngineResult::rgb (JPEG finishing)
    bool keep_base_raw = false;    // keep the selected base frame's raw (rect A) in EngineResult::base_raw (finishing AE)
    bool save_masks = false;       // <mask_dir>/<mask_tag>_gcam84emu_frame<k>_rejection_weight.png, ..._dilated_weight.png,
    std::string mask_dir, mask_tag;//   _fraction_of_frames_merged.png, _merge_count_map.png (post84.py encodings)
    bool masks_accum_only = false; // with save_masks: only _fraction_of_frames_merged.png (GCam's accumulated mask; the app)
    // called once after frame selection / crop (frames[0] = the selected base frame, pixels still on the host)
    std::function<void(const RawFrame &base, int base_file_index)> on_selected;
    // taps for the PC tests: masks ("rej" GW x GH / "dil" QW x QH (alg6: W x H) per frame k, "accum" final QW x QH, "count" the
    // merge-count map u16 as bytes), normalised RGBA16F rows, output u16 rows (output order), per-frame flow textures
    std::function<void(const char *kind, int k, const uint8_t *px, int w, int h)> on_mask;
    std::function<void(int y0, int rows, const uint16_t *rgba16f)> on_norm;
    std::function<void(int y0, int rows, const uint16_t *rgb)> on_rgb;
    std::function<void(int k, const uint16_t *flow_h4, size_t n)> on_flow;
    std::function<void(const DebugView84 &)> on_debug;   // every merge input, before the merge
    int band_rows = 256;           // merge band height (output rows, multiple of 4); any value gives the same result
    // GPU self-check: every verify_stride-th texel of every pass is recomputed on the CPU with the C++ build of the
    // same per-pixel code (gpu/sb84_passes.h) from the GPU's own inputs and compared bit for bit (0 = off)
    int verify_stride = 4099;
    int align_threads = 0;         // alignment worker threads (0 = min(hardware threads, 4)); any value: same result
    int preview_max_side = 1024;   // DNG IFD0 preview
    std::function<void(const std::string &, float)> progress;
};

// test hook: every input of the merge after the robustness passes (PC diagnosis; device buffers are host-visible)
struct DebugView84 {
    int NF = 0, W = 0, H = 0, GW = 0, GH = 0, QW = 0, QH = 0, OW = 0, OH = 0;
    const uint8_t *alu = nullptr;
    std::vector<const uint16_t *> raw, flow;
    std::vector<const uint32_t *> cov;
    std::vector<const uint8_t *> dil;
    const uint8_t *accum = nullptr;
    const float *tox = nullptr, *toy = nullptr;
    std::vector<Sb84MergeP> mp;
    Sb84NormP np{};
};

struct EngineResult {
    bool ok = false;
    std::string why;
    // geometry: raw view W x H (= rect A), guide GW x GH, quarter QW x QH, output OW x OH (= S x the view)
    int W = 0, H = 0, GW = 0, GH = 0, QW = 0, QH = 0, OW = 0, OH = 0, frames = 0;
    int sensor_w = 0, sensor_h = 0, crop_x0 = 0, crop_y0 = 0;
    int rectA[4] = {0, 0, 0, 0}, rectB[4] = {0, 0, 0, 0};   // GCam's rects (x0, x1, y0, y1) in output px (sensor px x S), as sabre84
    int bayer = 2;                 // 1 RGGB, 2 BGGR, 3 GRBG, 4 GBRG
    float msl = 0, snr = 0;
    float wb[4] = {1, 1, 1, 1};    // AwbInfo gains of the base frame (R, Gr, Gb, B) = float(1 / AsShotNeutral)
    int align_tile = 0, merge_tile = 0;
    int align_tile_gcam = 0;       // GCam's own alignment tile size for this shot (= align_tile unless forced)
    float weight_scale = 0;
    int black = 0, white = 0;      // output levels (gray_scale x DNG black / white; 12-bit: 2112 / 16380)
    std::vector<int> frame_order;  // file indices in merge order (base first)
    int base_index = 0;            // file index of the base frame
    bool gcam_would_use_sabre = true;
    std::string merge_options;     // MergeOptions description (mopt84 describe84)
    RobustnessValues84 rob;        // the robustness values used
    float k_gcam[4] = {0, 0, 0, 0};   // GCam's per-shot k_detail, k_denoise, k_stretch, k_shrink (p0, p1, p4, p5)
    float k_used[4] = {0, 0, 0, 0};   // the values the guide pass used (= k_gcam unless overridden)
    std::vector<PrealignModel84> prealign;   // per merge-order frame (index 0 = base: identity) when EngineOptions::prealign
    double accum_mean_fraction = 0;  // mean of the accumulated mask as fraction of frames merged (post84.py encoding)
    RawFrame base;                 // the selected base frame's metadata (+ its rect-A raw when keep_base_raw)
    std::vector<uint16_t> rgb;     // OW x OH x 3 when keep_rgb
    std::vector<uint8_t> preview;  // PW x PH x 3 sRGB-ish thumbnail (the DNG preview)
    int PW = 0, PH = 0;
    std::vector<std::string> mask_files;
    long long verify_checked = 0, verify_mismatch = 0;   // GPU self-check (texel values compared / differing)
    // Wronski merge (EngineOptions::wronski): derived values, its device, its own self-check (the GPU's precise exp may
    // differ from the CPU's libm exp by an ulp, so a few differing fp16 codes are expected on the phone; 0 on the PC)
    bool wronski = false;
    wr84::Derived wronski_d;
    bool alg6 = false;             // EngineOptions::alg6 ran
    double alg6_seconds = 0;       // its CPU time (noise curves + every frame)
    std::vector<alg6_84::FrameStats> alg6_frames;   // per merge-order frame (index 0 unused)
    std::string wronski_device;
    long long wronski_checked = 0, wronski_mismatch = 0, wronski_den0 = 0;
    std::string verify_first;
    double seconds = 0;
    size_t device_peak = 0, alu_bytes = 0, alu_file_bytes = 0;
    // Empty-output guard: every output pixel must get a non-zero weight sum in all three channels (the base frame's
    // taps alone guarantee it), no band of the normalised texture may be all zero, and the output must have values
    // above black. If not, the GPU returned zeros: run_sabre84 fails (no DNG) and sets empty_output.
    bool empty_output = false;
    std::string diag;              // plain-text diagnostics (device, buffers, statistics, self-check, guard verdict)
};

// frames: decoded raw frames in FILE order (all the same size); files: their paths (for the DNG tags of the selected
// base; may be empty). Frames' pixels are moved into device buffers (emptied), unless EngineOptions::keep_frames.
bool run_sabre84(std::vector<RawFrame> &frames, const std::vector<std::string> &files, const EngineOptions &opt,
                 SabreDevice84 &dev, EngineResult &res);

// GCam's rect-B merge buffer from res.rgb (rect A, zero padding as GCam's resolve leaves it) for a finishing that reads
// it: out = bw x bh x 3 (output scale), crop = rect A inside it (x0, y0, x1, y1, exclusive). False without res.rgb.
bool rect_b_merge(const EngineResult &res, std::vector<uint16_t> &out, int &bw, int &bh, int crop[4]);

// reads a DNG burst folder like the reference (sorted *.dng, first max_frames), LibRaw + the TIFF metadata reader
bool read_burst_dir(const std::string &dir, int max_frames, std::vector<RawFrame> &frames, std::vector<std::string> &files,
                    std::string *why);

}  // namespace sabre84
