// mfm98_engine.h - RCam 9.8 MFM (exact reproduction, own code; every constant in cpu/tuning98.h) for
// the app: DNG burst / captured raw frames in, the reference's merged u16 camera RGB out (Adobe-layout DNG, RCam-style
// masks, optional in-memory image + base raw for the finishing)..
//
//   CPU (the reference's C++, cpu/): DNG / metadata, frame selection (select98, ON), MergeOptions of a real shot
//   (mopt98), shot setup (msl, SNR, params, gains, noise models, LUTs, uniforms: shot98), RCam 8.4 alignment
//   (rcam98_align), unblocker (unblocker98), resolve + merge-count map (resolve98, in bands).
//   GPU (MfmDevice98: Metal on the phone, the msl_shim on the PC): guide + kernel covariance, base reference filter,
//   rejection, dilate, accumulate, merge, normalise -- gpu/Mfm98Kernels.metal.
#pragma once
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>

#include "cpu/align98.h"
#include "cpu/rawio.h"
#include "mfm98_device.h"
#include "mfm98_io.h"

namespace mfm98 {

// X1 = mfm98 --mode 1x (the full frame merged on its raw grid, 12 MP on a 12 MP sensor).
// Full2x = mfm98 --mode full2x: the full frame merged onto the 2x output grid (2 W x 2 H, 48 MP); out-scale S = 2
// everywhere the output grid enters (merge / normalise fragment coordinates, resolve, merge-count map) = RCam's Run
// with rcam98_mfm.exe's 7 size patches.
// Zoom2x = mfm98 --mode zoom2x: RCam 8.4's own 2x digital zoom, the centre crop (sensor / 2: 2016 x 1512 of 4032 x 3024,
// mode_crop98) merged on its raw grid (3 MP) -- RCam's code unpatched; the crop also drives frame selection.
// Zoom2x2xGrid = mfm98 --mode zoom2x_2xgrid: the same crop merged onto the 2x output grid (12 MP) = RCam's Run with
// the 7 size patches (rcam98_mfm.exe --mode zoom2x_2xgrid --grid-patches all).
enum class Mode { X1, Full2x, Zoom2x, Zoom2x2xGrid };
inline bool mode_is_zoom(Mode m) { return m == Mode::Zoom2x || m == Mode::Zoom2x2xGrid; }
inline int mode_out_scale(Mode m) { return (m == Mode::Full2x || m == Mode::Zoom2x2xGrid) ? 2 : 1; }
inline const char *mode_name98(Mode m) {
    return m == Mode::Full2x ? "2x" : m == Mode::Zoom2x ? "zoom2x" : m == Mode::Zoom2x2xGrid ? "zoom2x_2xgrid" : "1x";
}
struct DebugView98;

// Merge-kernel parameters (MFM params block p0 k_detail, p1 k_denoise, p4 k_stretch, p5 k_shrink; per shot from the
// embedded tuning (cpu/tuning98.h): p0 / p1 are SNR curves over sqrt(N / 12) x SNR, p4 / p5 constants). They enter only the guide pass
// (covariance_parameters1 / 2). Every value < 0 = RCam's own per-shot value (bit-exact default path).
struct KernelTuning98 {
    float k_detail = -1, k_denoise = -1, k_stretch = -1, k_shrink = -1;
    bool is_default() const { return k_detail < 0 && k_denoise < 0 && k_stretch < 0 && k_shrink < 0; }
};

// "Global pre-alignment" (NOT RCam's algorithm; EngineOptions::prealign): per alternate frame a robust global model
// (6-DOF affine by default, or a similarity: rotation, scale, translation) is fitted to RCam's own tile flow (trimmed
// least squares, inlier threshold <= 2 guide px); the alternate frame's GRAY image (the aligner's half-res luma, never
// the Bayer CFA) is resampled through it and RCam's aligner runs again on that, so its tiles find only the residual
// (equivalent to seeding every tile with the model's flow, with the search centred there at every pyramid level); the
// rejection and merge fetches then sample at model(x, y) + residual tile flow per output pixel (the guide pass has no
// flow fetch). RCam's motion prior / unblocker gate (flow plane 2) is taken from the total flow by default, so the
// robustness decisions stay RCam's. Off = RCam's exact path (the kernels' pre_on branch is not taken).
struct PrealignModel98 {
    bool on = false;
    double m[6] = {1, 0, 0, 0, 1, 0};   // alt = (m0 x + m1 y + m2, m3 x + m4 y + m5), guide-pixel coordinates of the view
    double rot_deg = 0, scale = 1, tx = 0, ty = 0;
    int inliers = 0, tiles = 0;
    double rms = 0;                     // inlier residual RMS (guide px)
};

// Robustness controls (Settings). Every value < 0 = RCam's own value for this shot (bit-exact default path).
// Defaults: cpu/tuning98.h.
struct RobustnessTuning98 {
    bool enabled = true;          // false: no rejection (rejection texture 0 -> dilated weight 255; the rest exact)
    float mult_rgb = -1;          // color_difference_multiplier.x  (merge params p14)
    float mult_green = -1;        // color_difference_multiplier.y  (p15)
    float boost = -1;             // extra_motion_robustness_boost  (p16)
    float boost_var = -1;         // motion_robustness_boost_variance_threshold (p17)
    float motion_factor = -1;     // motion threshold = (2016 / guide width) x this (p18)
    float unb_factor = -1;        // unblocker_reduction_threshold = (2016 / guide width) x this (driver constant 1e-4)
    float unb_scale = -1;         // unblocker scale  (tuning98.h)
    float unb_offset = -1;        // unblocker offset (tuning98.h)
    float fvs_green = -1;         // kFilterVarianceScale, green-only branch (tuning98.h)
    float fvs_rgb = -1;           // kFilterVarianceScale, RGB branch
    float green_ratio = -1;       // guide green-only trigger: gvar > ratio x noise (shader constant 3)
    float dilate_bias = -1;       // dilate: 1 - (sum - bias) / div  (shader constants 0.2 ...
    float dilate_div = -1;        //                                  ... and 2)
    float noise_mult = -1;        // x every noise-estimates LUT entry (guide + rejection noise), RCam x1
    float wscale_mult = -1;       // x the accumulated weight scale (frame-count table), RCam x1
    bool is_default() const {
        return enabled && mult_rgb < 0 && mult_green < 0 && boost < 0 && boost_var < 0 && motion_factor < 0 && unb_factor < 0 &&
               unb_scale < 0 && unb_offset < 0 && fvs_green < 0 && fvs_rgb < 0 && green_ratio < 0 && dilate_bias < 0 &&
               dilate_div < 0 && noise_mult < 0 && wscale_mult < 0;
    }
};
// APP (not RCam 9.8): another robustness in place of RCam 9.8's rejection + dilate (EngineOptions::outer_rob; the app:
// RCam 6.3's, mfsr98_pipeline.cpp). Everything else stays the 9.8 engine's: frame selection, alignment, guide + kernel
// covariance, accumulated mask, merge, normalise, resolve. The merge and the accumulate pass read the outer mask as they
// read RCam 9.8's own dilated weight (bilinear, the 9.8 GPU model), only at the outer mask's size.
struct OuterRobustness98 {
    virtual ~OuterRobustness98() = default;
    virtual const char *name() const = 0;
    // once per run, before the first comparison frame: the base frame (merge order 0) as the engine merges it -- its
    // metadata (base; its pixels may already be gone) and its sensor values px (W x H, the cropped view) -- and the lowest
    // ISO of the merged frames
    virtual bool init(const RawFrame &base, const uint16_t *px, int W, int H, int min_iso, std::string *why) = 0;
    // comparison frame k (merge order >= 1): its sensor values and the flow texture the merge reads (tw x th RGBA16F
    // bits, RCam's format: x, y in guide texture units, z = the 3x3 flow extent) through flow_scale_offset fso. Writes the
    // frame's dilated weight (R8 codes, 255 = merged at full weight) to mask, mw x mh = the guide size (W / 2 x H / 2).
    virtual bool frame(int k, const RawFrame &f, const uint16_t *px, int W, int H, const uint16_t *flow_tex, int tw,
                       int th, const float fso[4], uint8_t *mask, int mw, int mh, std::string *why) = 0;
};

// APP (not RCam 9.8): a per-pixel flow in place of RCam 9.8's tile aligner (EngineOptions::dense_flow; the app: an
// external Core ML flow model, extflow98.h). The engine then skips its aligner and hands the rejection, the outer
// robustness and the merge one flow vector per guide pixel: the flow texture is GW x GH (RGBA16F, RCam's format: x, y in
// guide texture units, z = the extent of the flow over the 3 x 3 neighbourhood at +-flow_stride guide px, the same
// spatial scale as RCam's tile texture) read through flow_scale_offset (1, 1, 0, 0), so guide pixel q reads its own
// vector. Everything else stays the 9.8 engine's.
struct DenseFlowSource98 {
    virtual ~DenseFlowSource98() = default;
    virtual const char *name() const = 0;
    // once per run, before the first comparison frame: the base frame (merge order 0) -- its metadata (CFA, black and
    // white levels) and its sensor values px (W x H, the merged view; the view starts at sensor (x0, y0) for the CFA phase)
    virtual bool init(const RawFrame &base, const uint16_t *px, int W, int H, int x0, int y0, std::string *why) = 0;
    // comparison frame k (merge order >= 1): writes dxdy (GW x GH x 2 floats, interleaved dx, dy, guide px): base guide
    // pixel q shows the scene the frame shows at q + d (the gather flow the merge applies). GW = W / 2, GH = H / 2.
    virtual bool flow(int k, const RawFrame &f, const uint16_t *px, int W, int H, float *dxdy, int GW, int GH,
                      std::string *why) = 0;
};

// the values a run used (RCam's or the tuned ones), for the diagnostics / Settings defaults
struct RobustnessValues98 {
    float mult_rgb = 0, mult_green = 0, boost = 0, boost_var = 0, motion_factor = 0, motion_thresh = 0, unb_factor = 0,
          unb_thresh = 0, unb_scale = 0, unb_offset = 0, fvs_green = 0, fvs_rgb = 0, green_ratio = 0, dilate_bias = 0,
          dilate_div = 0, noise_mult = 1, weight_scale = 0;
};

struct EngineOptions {
    RobustnessTuning98 rob;
    // APP: set = this robustness grades the frames instead of RCam 9.8's rejection + dilate (only with rob.enabled; the
    // 9.8 robustness values then only set the accumulated weight scale). Not with prealign. nullptr = RCam 9.8's.
    std::shared_ptr<OuterRobustness98> outer_rob;
    // APP: set = this per-pixel flow replaces RCam 9.8's alignment (the aligner does not run; flow_lookup_centred,
    // align_tile and flow_hook have no effect). Not with prealign. nullptr = RCam 9.8's aligner.
    std::shared_ptr<DenseFlowSource98> dense_flow;
    KernelTuning98 kern;           // merge-kernel overrides (default: RCam's per-shot values)
    bool prealign = false;         // global pre-alignment (NOT RCam's; off = the exact path)
    int align_tile = 0;            // alignment tile size: 0 = RCam's SNR curve (exact path), else forced 16 / 32 / 64
    float snr_scale = 1.0f;        // merge parameter SNR x this (setup_shot98); 1 = exact
    bool prealign_affine = true;   // pre-alignment model: true = 6-DOF affine (default: fits hand-rotation keystone better),
                                   //   false = similarity (rotation, scale, translation)
    double prealign_thr_cap = 2.0; // cap of the fit's inlier threshold (guide px): the model follows the dominant motion
    bool prealign_keep_prior = true; // pre-alignment: RCam's motion prior / unblocker gate from the total flow (as RCam sees it)
    std::string alu_path;          // mfm98_alu.bin (the measured GPU model tables)
    // the device runs the fast kernels (SB98_FAST: native math and filtering, make_metal_device(.., true)): the ALU tables
    // are not loaded and the GPU self-check is off (it compares against the exact model). Values differ from the exact
    // path only in the last bits (burst2 full2x: 96% of values identical, p99 1 DN, mean 0.06 DN of 14268)
    bool fast = false;
    Mode mode = Mode::X1;
    int max_frames = 8;            // the reference merges the first 8 frames (file order) ...
    bool frame_selection = true;   // ... after RCam's shot-level frame selection (base frame, order, drops; select98)
    // true = RCam's resolve (the exact path): every output pixel blends the merged colour with a demosaic of the merged
    // mosaic, by a weight from the merged frame count (few frames -> the demosaic). false (APP, not RCam) = the merge
    // without the resolve (resolve98_rows_passthrough): the merged colour everywhere, with only RCam's final gain, black
    // and white level, rounding and CFA-phase offset (no demosaic blend, no green-imbalance step).
    bool resolve = true;
    // APP (not RCam): the rejection / merge flow lookup on the aligner's centred tile layout. RCam's flow_scale_offset
    // carries only the frame's grid jitter (jx / GW), so pixel x reads tile floor((x + 0.5) / S + jx / S) while the
    // aligner measured tile t over the window centred at S t + layout.ox + sh + (tl - 1) / 2 - jx: every pixel takes the
    // vector of a tile (-layout.ox - sh - (tl - S) / 2) grey px up-left (8 / 12 for 12 MP). true = the tile whose window
    // is centred on the pixel. (Engine default false = RCam exactly; the app sets it from Config::rcam98_lookup_fix.)
    bool flow_lookup_centred = false;
    bool keep_frames = false;      // true: the frames' pixels are copied to the device, not moved (a second run)
    // Alignment-corruption hook ("Robustness stress test"): called for every alternate frame k (merge order, k >= 1)
    // after RCam's alignment (rcam98::align_frame) and before ConvertAlignment's median / uv scaling / fp16
    // (rcam98::to_flow_texture), on the float tile field (dx, dy in gray px; plane 2 = -MAD), from an alignment worker
    // thread (any order). This is where RCam 8.4 has its own debug hook (inlined at the start of ConvertAlignment
    //, flags p / sigma, minstd_rand state constant-initialised to 1): cpu/stress98.h make_stress98_hook
    // reproduces it exactly (mfm98_app.cpp: Config::rcam98_stress / _p / _sigma; empty = off).
    std::function<void(int k, rcam98::Flow &flow)> flow_hook;
    // outputs
    std::string dng_path;          // Adobe-layout linear DNG; empty: none
    std::vector<DngTag> dng_tags;  // IFD0 camera / colour tags; empty + files given: those of the SELECTED base DNG
    std::string software = "RCam 9.8 MFSR";
    bool keep_rgb = false;         // keep the whole u16 RGB image in EngineResult::rgb (JPEG finishing)
    bool keep_base_raw = false;    // keep the selected base frame's raw (rect A) in EngineResult::base_raw (finishing AE)
    bool save_masks = false;       // <mask_dir>/<mask_tag>_mfsr98_frame<k>_rejection_weight.png, ..._dilated_weight.png,
    std::string mask_dir, mask_tag;//   _fraction_of_frames_merged.png, _merge_count_map.png (post98.py encodings)
    bool masks_accum_only = false; // with save_masks: only _fraction_of_frames_merged.png (RCam's accumulated mask; the app)
    // called once after frame selection / crop (frames[0] = the selected base frame, pixels still on the host)
    std::function<void(const RawFrame &base, int base_file_index)> on_selected;
    // taps for the PC tests: masks ("rej" GW x GH / "dil" QW x QH per frame k (outer_rob: no "rej", "dil" at the outer
    // mask's size), "accum" final QW x QH, "count" the
    // merge-count map u16 as bytes), normalised RGBA16F rows, output u16 rows (output order), per-frame flow textures
    std::function<void(const char *kind, int k, const uint8_t *px, int w, int h)> on_mask;
    std::function<void(int y0, int rows, const uint16_t *rgba16f)> on_norm;
    std::function<void(int y0, int rows, const uint16_t *rgb)> on_rgb;
    std::function<void(int k, const uint16_t *flow_h4, size_t n)> on_flow;
    // PC test hooks (teacher forcing): replace frame k's flow texture (RGBA16F tile grid) / the unblocker texture
    std::function<void(int k, uint16_t *flow_h4, size_t n)> flow_override;
    std::function<void(std::vector<uint8_t> &unb, int &w, int &h)> unb_override;
    std::function<void(const std::vector<uint8_t> &unb, int w, int h)> on_unb;
    std::function<void(int k, const std::vector<float> &lut)> on_lut;
    std::function<void(const DebugView98 &)> on_debug;   // every merge input, before the merge
    int band_rows = 256;           // merge band height (output rows, multiple of 4); any value gives the same result
    // resolve on the device (gpu/sb98_resolve.h, bit-identical to the CPU resolve) when the device has it, with the fast
    // kernels and the resolve on: each band is merged with 8 extra rows above and below and resolved in the same command
    // buffer. Off = the CPU resolve (cpu/resolve98.cpp). The exact GPU model always resolves on the CPU.
    bool gpu_resolve = true;
    // GPU self-check: every verify_stride-th texel of every pass is recomputed on the CPU with the C++ build of the
    // same per-pixel code (gpu/sb98_passes.h) from the GPU's own inputs and compared bit for bit (0 = off)
    int verify_stride = 4099;
    int align_threads = 0;         // alignment worker threads (0 = min(hardware threads, 4)); any value: same result
    int preview_max_side = 1024;   // DNG IFD0 preview
    std::function<void(const std::string &, float)> progress;
};

// test hook: every input of the merge after the robustness passes (PC diagnosis; device buffers are host-visible)
struct DebugView98 {
    int NF = 0, W = 0, H = 0, GW = 0, GH = 0, QW = 0, QH = 0, OW = 0, OH = 0;
    int MW = 0, MH = 0;            // the comparison frames' dilated masks (QW x QH; outer robustness: its size)
    const uint8_t *alu = nullptr;
    std::vector<const uint16_t *> raw, flow;
    std::vector<const uint32_t *> cov;
    std::vector<const uint8_t *> dil;
    const uint8_t *accum = nullptr;
    const float *tox = nullptr, *toy = nullptr;
    std::vector<Sb98MergeP> mp;
    Sb98NormP np{};
};

struct EngineResult {
    bool ok = false;
    std::string why;
    // geometry: raw view W x H (= rect A), guide GW x GH, quarter QW x QH, output OW x OH (= S x the view)
    int W = 0, H = 0, GW = 0, GH = 0, QW = 0, QH = 0, OW = 0, OH = 0, frames = 0;
    int sensor_w = 0, sensor_h = 0, crop_x0 = 0, crop_y0 = 0;
    int rectA[4] = {0, 0, 0, 0}, rectB[4] = {0, 0, 0, 0};   // RCam's rects (x0, x1, y0, y1) in output px (sensor px x S), as mfm98
    int bayer = 2;                 // 1 RGGB, 2 BGGR, 3 GRBG, 4 GBRG
    float msl = 0, snr = 0;
    float wb[4] = {1, 1, 1, 1};    // AwbInfo gains of the base frame (R, Gr, Gb, B) = float(1 / AsShotNeutral)
    int align_tile = 0, merge_tile = 0;
    int align_tile_rcam = 0;       // RCam's own alignment tile size for this shot (= align_tile unless forced)
    float weight_scale = 0;
    int black = 0, white = 0;      // output levels (gray_scale x DNG black / white; 12-bit: 2112 / 16380)
    std::vector<int> frame_order;  // file indices in merge order (base first)
    int base_index = 0;            // file index of the base frame
    bool rcam_would_use_mfm = true;
    std::string merge_options;     // MergeOptions description (mopt98 describe98)
    RobustnessValues98 rob;        // the robustness values used
    float k_rcam[4] = {0, 0, 0, 0};   // RCam's per-shot k_detail, k_denoise, k_stretch, k_shrink (p0, p1, p4, p5)
    float k_used[4] = {0, 0, 0, 0};   // the values the guide pass used (= k_rcam unless overridden)
    std::vector<PrealignModel98> prealign;   // per merge-order frame (index 0 = base: identity) when EngineOptions::prealign
    double accum_mean_fraction = 0;  // mean of the accumulated mask as fraction of frames merged (post98.py encoding)
    RawFrame base;                 // the selected base frame's metadata (+ its rect-A raw when keep_base_raw)
    std::vector<uint16_t> rgb;     // OW x OH x 3 when keep_rgb
    std::vector<uint8_t> preview;  // PW x PH x 3 sRGB-ish thumbnail (the DNG preview)
    int PW = 0, PH = 0;
    std::vector<std::string> mask_files;
    long long verify_checked = 0, verify_mismatch = 0;   // GPU self-check (texel values compared / differing)
    std::string verify_first;
    double seconds = 0;
    // wall time per stage (s): frame selection, setup (shot, LUTs, unblocker, buffers), guide 0, waiting for the aligner,
    // per-frame GPU passes, self-check, merge GPU, resolve, DNG write, diagnostics; align_cpu = the aligner's summed CPU time
    enum { kTSelect, kTSetup, kTGuide0, kTAlignWait, kTFrames, kTVerify, kTMerge, kTResolve, kTWrite, kTDiag, kTCount };
    double t[kTCount] = {};
    double align_cpu = 0;
    size_t device_peak = 0, alu_bytes = 0, alu_file_bytes = 0;
    // Empty-output guard: every output pixel must get a non-zero weight sum in all three channels (the base frame's
    // taps alone guarantee it), no band of the normalised texture may be all zero, and the output must have values
    // above black. If not, the GPU returned zeros: run_mfm98 fails (no DNG) and sets empty_output.
    bool empty_output = false;
    std::string diag;              // plain-text diagnostics (device, buffers, statistics, self-check, guard verdict)
};

// frames: decoded raw frames in FILE order (all the same size); files: their paths (for the DNG tags of the selected
// base; may be empty). Frames' pixels are moved into device buffers (emptied), unless EngineOptions::keep_frames.
bool run_mfm98(std::vector<RawFrame> &frames, const std::vector<std::string> &files, const EngineOptions &opt,
                 MfmDevice98 &dev, EngineResult &res);

// RCam's rect-B merge buffer from res.rgb (rect A, zero padding as RCam's resolve leaves it) for a finishing that reads
// it: out = bw x bh x 3 (output scale), crop = rect A inside it (x0, y0, x1, y1, exclusive). False without res.rgb.
bool rect_b_merge(const EngineResult &res, std::vector<uint16_t> &out, int &bw, int &bh, int crop[4]);

// reads a DNG burst folder like the reference (sorted *.dng, first max_frames), LibRaw + the TIFF metadata reader
bool read_burst_dir(const std::string &dir, int max_frames, std::vector<RawFrame> &frames, std::vector<std::string> &files,
                    std::string *why);

}  // namespace mfm98
