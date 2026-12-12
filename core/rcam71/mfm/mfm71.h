// mfm71.h - public C++ API of our reproduction of Google Camera 7.1.015's MFM merge (rcam::MfmProcessor::Run as
// rcam::MergeRaw calls it for a Pixel 3 Low Light shot, merge method kMfm, 1x): decoded raw frames in merge order
// (reference first) -> merged camera-RGB uint16 image of rect A at RCam's output levels + robustness masks.
// Google's tuning data is read at run time from libgcastartup.so 7.1.015 (lib71.h); see ../SPEC.md.
#pragma once
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>

namespace mfm71 {

class MfmDevice71;   // mfm71_device.h

// One decoded raw frame (what RCam's FrameMetadata + RawReadView carry for the merge).
struct Frame {
    const uint16_t *raw = nullptr;   // mosaic samples (DNG values), row-major
    int width = 0, height = 0;       // full sensor frame
    int stride = 0;                  // samples per row (0 = width)
    float black[4] = {0, 0, 0, 0};   // per CFA site, row-major 2x2 (DNG BlackLevel)
    int white = 1023;                // DNG WhiteLevel
    int bayer = 2;                   // CFA of the top-left quad: 1 RGGB, 2 BGGR (7.1's MFM shaders support only these)
    double exposure_s = 0;           // ExposureTime
    int iso = 100;                   // ISO (analog gain = iso / min iso of the burst; digital gain 1)
    double as_shot_neutral[3] = {1, 1, 1};
    double noise_s = 0, noise_o = 0; // DNG NoiseProfile (S, O) of the first plane
    // Settings > Noise Model (core/devnoise.h): the device's model per CFA site (row-major 2x2); false: noise_s/o
    bool nz4 = false;
    float nz_s[4] = {0, 0, 0, 0}, nz_o[4] = {0, 0, 0, 0};
    // optional AwbInfo of the frame's FrameMetadata (7.1: RunAwbOnBaseFrame 0xc33aac writes the shot's AwbInfo, RCam's
    // AWB of the base frame, into every frame before the merge; see ../SPEC.md).
    // Off: gains = float(1 / AsShotNeutral) (R, G, G, B), as the reference harness.  Only the reference frame's gains
    // enter the merge; rgb2rgb is accepted for completeness and not used by the merge.
    bool has_awb = false;
    float awb_gains[4] = {1, 1, 1, 1};   // R, Gr, Gb, B
    float awb_rgb2rgb[9] = {1, 0, 0, 0, 1, 0, 0, 0, 1};
};

struct Options {
    std::string lib_path;        // libgcastartup.so 7.1.015 ("" = find_library())
    // app: the GPU model's measured tables = Resources/rcam84/mfm84_alu.bin (the reference's gpu_tables, shared with
    // the 8.4 merge; cpu/gpu71.h, cpu/lib71.cpp). Required.
    std::string gpu_tables;
    double zoom = 1.0;           // 1 = full frame (Low Light); 2 = centred 2x crop (development checks)
    int merge_tile = 0;          // MergeRaw's TileLayout tile (stride = tile / 2); 0 = from the library (7.1: 16)
    int threads = 0;             // 0 = hardware concurrency
    std::string dump_dir;        // non-empty: write every intermediate as .npy (stage comparisons with the oracle)
    bool dump_lite = false;      // with dump_dir: only flows, LUT, unblocker, masks, rgb, merge count (no full-res textures)
    // resolve safe_gain: 1 when RCam's AeResults are invalid (the reference harness passes zeroed AeResults); with valid
    // AeResults RCam uses minNum(ae[+8] / (exp_ms * analog_gain * digital_gain), 1) (rcam71::resolve71_safe_gain)
    float safe_gain = 1.0f;
    bool verbose = false;
    // ---- app options (defaults = RCam 7.1 exactly)
    // Alignment tile size (NOT RCam; Settings > Low Light > Alignment Tile): 0 = RCam's SNR curve, else 16 / 32 / 64
    int align_tile = 0;
    // Merge parameter SNR scale (NOT RCam; Settings > Low Light > "Merge Sharpness"): the base SNR x this before the
    // shot setup reads it (merge kernels, alignment tile curve, force-RGB gate, resolve), as the 8.4 engine. 1 = exact
    float snr_scale = 1.0f;
    // called with merge-order index k once frame k's input (Frame::raw) is no longer read (memory; optional)
    std::function<void(int)> release_input;
    bool keep_masks = true;      // Result::rejection / dilated (per-frame masks); false = not kept (memory)
    // GPU device (mfm71_device.h; not owned): the per-frame passes and the normalise run on it (Metal on the phone,
    // the msl_shim mirror on the PC), bit-identical to the CPU emulation. nullptr = the CPU emulation. If the device's
    // buffers cannot be allocated the merge falls back to the CPU (Result::gpu_info says why); a GPU error during the
    // passes fails the merge.
    MfmDevice71 *device = nullptr;
    // RCam 7.1's NON-ANDROID merge shader (NOT what a phone runs: the phone build always prepends kDefAndroid). The merge
    // pass maps its texture coordinate through mvp_matrix_tex, zoomed = M (tc - 0.5) + 0.5 with M = diag(1 / view_zoom,
    // 1 / view_zoom, 1, 1) ("View transformation matrix to introduce scaling for SABRE more than 1X"): view_zoom 2 merges
    // the centre half of the view onto the full W x H grid, 2x denser than the raw pixels. Every other pass (guide,
    // rejection, masks, the normalise's alpha) keeps the unzoomed coordinate, as in RCam's shaders. Exact vs RCam's own
    // Run with that matrix (gcam71_repro oracle run71.py --non-android --view-zoom Z). non_android with view_zoom 1 =
    // the identity matrix RCam's 7.1 driver uploads (only the (tc - 0.5) + 0.5 rounding differs from the phone).
    bool non_android = false;
    float view_zoom = 1.0f;      // needs non_android
    // App (Night Sight at 48 MP; NOT a mode RCam's driver sets up): the WHOLE view on a grid_scale x denser output grid
    // (S W x S H), built from the same non-Android merge shader. Output tile (qx, qy) of the S x S tiles (each W x H)
    // is exactly the merge pass RCam's shader computes with mvp_matrix_tex = diag(1/S, 1/S, 1, 1) and the translation
    // ((qx + 0.5) / S - 0.5, (qy + 0.5) / S - 0.5), i.e. zoomed = (1/S) (tc_tile - 0.5) + t + 0.5 = (x + 0.5) / (S W):
    // the merge accumulators equal RCam's own Run with those matrices, tile by tile (gcam71_repro oracle run71.py
    // --non-android --view-zoom 2 --view-offset tx,ty). Guide, kernel covariance, rejection, dilate and accumulated mask
    // stay at the raw view's (half) resolution, as in RCam's shaders. Two deliberate differences from stitching RCam's
    // tile runs: the normalise reads the accumulated mask (the alpha / merge-count channel) at the output pixel's own
    // position on the S W x S H grid (RCam's tile run would read it at the tile-local coordinate, i.e. the wrong place),
    // and the resolve + merge-count map run once over the whole S W x S H image. 1 = off (RCam's phone merge, exact).
    // Batch merge only (StreamMerge71 refuses it); not with view_zoom != 1 or zoom != 1.
    int grid_scale = 1;
    // App, grid_scale 2 only (NOT RCam; Settings > Night Sight > "48MP: Smooth Edges"): RCam's merge kernels are sized
    // for the raw grid; on the 2x grid each output pixel then mostly copies the nearest raw sample of its colour, so
    // edges stair-step and pick up colour fringes (R / B are sampled every 2 raw pixels), which the finishing's
    // sharpening turns into streaks. These widen the kernel of the taps of each output channel by this factor (the
    // kernel's inverse covariance x 1 / width^2): green (fine detail) and red / blue (sparser: wider). 1 = RCam's.
    float grid_kernel_width_g = 1.0f;
    float grid_kernel_width_rb = 1.0f;
    // App (NOT RCam; Settings > Night Sight > "Save Raw Before Resolve"): called once, just before the resolve, with the
    // merge as Result::rgb would be with the resolve blend off (rcam71::unresolved71: same size, pixel offset, levels
    // and final gains, so the two images differ only where the resolve changed the merge). The buffer is freed when
    // the call returns, before the resolve's output is allocated (no extra peak memory). Batch and streaming merge.
    std::function<void(const uint16_t *rgb, int W, int H, int black, int white, const float wb[4])> on_unresolved;
};

struct Result {
    // merged image of rect A (the raw view): W x H interleaved camera RGB uint16 (Options::grid_scale S: S x the raw
    // view in each dimension) at RCam 7.1's resolve output levels
    // (black = 1024, white = 16383 for every channel: immediates of the MfmResolve wrapper, read from the library),
    // no white balance (final gains = 1 / AWB gains undo the merge's white balance). In RCam's Run result this is the
    // rect-A corner (at offset (rect A - rect B origin)) of a rect-B-sized buffer that is 0 elsewhere.
    // Same layout as f71_cli's merge.npy (H, W, 3) <u2; f71_cli must be given merge_black 1024 / merge_white 16383.
    int W = 0, H = 0;
    std::vector<uint16_t> rgb;
    int black = 0, white = 0;
    float msl = 0, snr = 0;          // base frame's mean signal level and EstimateSnr (Run's s0)
    int frames = 0;                  // frames handed to Run (merged, reference included)
    double mean_frames_merged = 0;   // mean of the merge-count map / 256 (effective frames after rejection)
    bool force_rgb = false;
    int align_tile = 16;
    int align_tile_rcam = 16;    // app: RCam's own alignment tile (= align_tile unless Options::align_tile forced it)
    int merge_tile = 16;         // TileLayout tile used
    int rectA[4] = {0, 0, 0, 0}, rectB[4] = {0, 0, 0, 0};   // x0 x1 y0 y1, sensor pixels
    float wb[4] = {1, 1, 1, 1};      // AwbInfo gains used (R, Gr, Gb, B)
    // masks (per merge-order frame k >= 1; index 0 empty), all at the half-res guide grid GW x GH
    int GW = 0, GH = 0;
    std::vector<std::vector<uint8_t>> rejection;   // R8 = 1 - weight
    std::vector<std::vector<uint8_t>> dilated;     // R8 = merge weight
    std::vector<uint8_t> accumulated;              // R8 sum of dilated / weight_scale
    float weight_scale = 3;
    std::vector<uint16_t> merge_count;             // 256 per merged frame, MCW x MCH = W / 4 x H / 4
    int MCW = 0, MCH = 0;
    double t_setup = 0, t_align = 0, t_gpu = 0, t_resolve = 0, t_total = 0;   // ms
    bool gpu = false;                // the passes ran on Options::device
    std::string gpu_info;            // device line (or why the CPU emulation ran instead of the device)
};

// frames: merge order, frames[0] = reference.  Returns false with err set on failure.
bool merge(const std::vector<Frame> &frames, const Options &opt, Result &res, std::string &err);

// app: $RCAM71_LIB or "" (no built-in locations; the app passes the imported library's path)
std::string find_library();
// app: frees the library bytes and the GPU model tables the merges keep between calls (end of a shot)
void release_library();

// App (Astrophotography: more frames than can be held in memory): the merge above restructured to take its frames ONE
// AT A TIME. begin(base) = shot setup, the aligner's base pyramid, unblocker, noise LUT and the base frame's passes;
// add(frame) = per-frame values (shot71_frame), alignment, guide / rejection / dilate / accumulated mask / merge;
// finish() = normalise + resolve. Every per-pixel operation and the fp16 accumulation order are the batch merge's
// (the same Core code), so for the same frames in the same order with planned_frames == the frames merged and
// min_iso == the batch's (min ISO over the frames) the result is bit-identical to merge() (PC check: scratchpad
// i71 harness). Deviations (NOT RCam) only where RCam has no equivalent:
//   * N-dependent values (merge-kernel SNR curves over sqrt(N / 12) x SNR, accumulated_weight_scale(N)) use
//     planned_frames; normalise and resolve use the frames actually merged (a capture stopped early);
//   * min_iso (gain 1 of the exposure products) is given at begin (the stream: min ISO of the prefix frames);
//   * planned_frames > 15 (RCam 7.1 merges at most 15): every 15 frames the fp16 accumulators are added to a float
//     accumulator and restarted (as the 8.4 stream); the normalise then reads the float sums.
// Options::device as merge().
class StreamMerge71 {
public:
    StreamMerge71();
    ~StreamMerge71();
    // base: the reference frame (merge order 0); its pixels are copied (the caller may free them on return)
    bool begin(const Frame &base, int planned_frames, int min_iso, const Options &opt, std::string &err);
    // the next frame in merge order (k = frames()); its pixels are copied
    bool add(const Frame &frame, std::string &err);
    int frames() const;          // frames merged so far, base included
    float snr() const;           // base SNR (RCam's EstimateSnr, x snr_scale)
    bool finish(Result &res, std::string &err);   // normalise + resolve (>= 2 frames)

private:
    struct Impl;
    std::unique_ptr<Impl> d;
};

}  // namespace mfm71
