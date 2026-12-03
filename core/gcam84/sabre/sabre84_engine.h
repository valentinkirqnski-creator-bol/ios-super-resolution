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

#include "cpu/gcam84_align.h"
#include "cpu/rawio.h"
#include "sabre84_device.h"
#include "sabre84_io.h"

namespace sabre84 {

// X1 = sabre84 --mode 1x (the full frame merged on its raw grid, 12 MP on a 12 MP sensor).
// Full2x = the full frame merged onto the 2x output grid (2 W x 2 H, 48 MP); out-scale S = 2 everywhere the output
// grid enters (merge / normalise fragment coordinates, resolve, merge-count map). PROVISIONAL until the reference's
// full-frame 2x-grid mode exists (README.md).
enum class Mode { X1, Full2x };
struct DebugView84;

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
    // called once after frame selection / crop (frames[0] = the selected base frame, pixels still on the host)
    std::function<void(const RawFrame &base, int base_file_index)> on_selected;
    // taps for the PC tests: masks ("rej" GW x GH / "dil" QW x QH per frame k, "accum" final QW x QH, "count" the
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
    float weight_scale = 0;
    int black = 0, white = 0;      // output levels (gray_scale x DNG black / white; 12-bit: 2112 / 16380)
    std::vector<int> frame_order;  // file indices in merge order (base first)
    int base_index = 0;            // file index of the base frame
    bool gcam_would_use_sabre = true;
    std::string merge_options;     // MergeOptions description (mopt84 describe84)
    RobustnessValues84 rob;        // the robustness values used
    RawFrame base;                 // the selected base frame's metadata (+ its rect-A raw when keep_base_raw)
    std::vector<uint16_t> rgb;     // OW x OH x 3 when keep_rgb
    std::vector<uint8_t> preview;  // PW x PH x 3 sRGB-ish thumbnail (the DNG preview)
    int PW = 0, PH = 0;
    std::vector<std::string> mask_files;
    long long verify_checked = 0, verify_mismatch = 0;   // GPU self-check (texel values compared / differing)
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
