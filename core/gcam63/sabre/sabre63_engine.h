// sabre63_engine.h - GCam 6.3.017 SABRE (exact reproduction of scratchpad/sabre63_repro) for the app: DNG burst /
// captured raw frames in, the reference's merged u16 linear RGB out (Adobe-layout DNG, optional GCam-style masks,
// optional in-memory image for the JPEG finishing). See README.md.
//
//   CPU (our exact C++, shared with the PC mirror): DNG / metadata, mean signal level, SNR, tuning, shot uniforms,
//   noise LUT, unblocker, GCam 6.3 alignment, resolve (demosaic + blend + u16).
//   GPU (SabreDevice: Metal on the phone, the msl_shim on the PC): guide, base reference filter, rejection, dilate,
//   accumulate, merge, normalise -- gpu/Sabre63Kernels.metal.
#pragma once
#include <cstdint>
#include <functional>
#include <string>
#include <vector>

#include "cpu/rawio.h"
#include "sabre63_device.h"
#include "sabre63_io.h"

namespace sabre63 {

enum class Mode { X1, Full2x };   // reference --mode 1x / full2x
struct DebugView;

// Robustness controls (Settings "GCam 6.3 SABRE: robustness tuning"). A value < 0 = GCam's own value (exact).
struct RobustnessTuning {
    bool enabled = true;          // false: no rejection (every frame merges with weight 1; dilate / accumulate unchanged)
    float mult_rgb = -1;          // colour_difference_multiplier.x (GCam constant, libgcam 0x16eda8)
    float mult_green = -1;        // colour_difference_multiplier.y (0x16edac)
    float green_ratio = -1;       // green-only trigger ratio (shader constant 3)
    float boost = -1;             // extra_motion_robustness_boost (0x16f1f0)
    float boost_var = -1;         // motion_robustness_boost_variance_threshold (0x16f1f4)
    float motion_factor = -1;     // motion threshold = (2016 / guide width) x this (0x16f1f8)
    float unb_factor = -1;        // unblocker reduction threshold = (2016 / guide width) x this (0x1705e0)
    float unb_scale = -1;         // unblocker scale (0x170b60)
    float unb_offset = -1;        // unblocker offset (0x170800)
    float dilate_div = -1;        // dilate divisor (shader constant 3)
    float noise_mult = -1;        // x the noise-estimates LUT (guide + rejection noise), GCam x1
    float wscale_mult = -1;       // x the accumulated weight scale (frame-count table), GCam x1
    bool is_default() const {
        return enabled && mult_rgb < 0 && mult_green < 0 && green_ratio < 0 && boost < 0 && boost_var < 0 && motion_factor < 0 &&
               unb_factor < 0 && unb_scale < 0 && unb_offset < 0 && dilate_div < 0 && noise_mult < 0 && wscale_mult < 0;
    }
};

struct EngineOptions {
    RobustnessTuning rob;
    std::string lib_path;          // libgcam_jni.so (6.3.017 arm64, md5-checked): Google's tuning data, read at run time
    std::string alu_path;          // sabre63_alu.bin (the measured GPU model tables)
    Mode mode = Mode::X1;
    int max_frames = 8;            // the reference merges the first 8 frames (file order, frame 0 = base)
    // "Robustness stress test": GCam 6.3's own alignment-corruption hook (cpu/stress.h), exact. p = fraction of
    // tiles thrown 64 * N(0,1) gray px off, sigma = N(0,1) noise (gray px) on every tile vector; on when p > 0 or
    // sigma > 0 (GCam's flags, default 0 = off). Fresh RNG per run: two runs with the same values corrupt identically.
    float stress_p = 0.0f, stress_sigma = 0.0f;
    bool keep_frames = false;      // true: the frames' pixels are copied to the device, not moved (a second run)
    // outputs
    std::string dng_path;          // Adobe-layout linear DNG; empty: none
    std::vector<DngTag> dng_tags;  // IFD0 camera / colour tags (dng_tags_from_source of the base DNG, or the capture's)
    std::string software = "GCam 6.3.017 SABRE (exact reproduction)";
    bool keep_rgb = false;         // keep the whole u16 RGB image in EngineResult::rgb (JPEG finishing)
    bool save_masks = false;       // <mask_dir>/<mask_tag>_gcam63emu_frame<k>_{rejection,dilated}_weight.png + fraction PNG
    std::string mask_dir, mask_tag;
    // taps for the PC tests (stage-by-stage comparison with the reference): masks (kind "rej" / "dil" per frame k,
    // "copy" = final accumulated mask), normalised RGBA16F rows and output u16 rows, in output order
    std::function<void(const char *kind, int k, const uint8_t *px, size_t n)> on_mask;
    std::function<void(int y0, int rows, const uint16_t *rgba16f)> on_norm;
    std::function<void(int y0, int rows, const uint16_t *rgb)> on_rgb;
    std::function<void(int k, const uint32_t *cov_codes, size_t n)> on_cov;          // per frame, packed RGB10
    std::function<void(int k, const uint16_t *flow_h4, size_t n)> on_flow;          // per alt frame, the flow texture
    std::function<void(int y0, int rows, const uint16_t *acc6)> on_acc;             // final fp16 accumulators
    std::function<void(const DebugView &)> on_debug;                               // before the merge
    int band_rows = 256;           // merge band height (output rows); any value gives the same result
    // GPU self-check: every verify_stride-th texel of every pass is recomputed on the CPU with the C++ build of the
    // same per-pixel code (gpu/sb_passes.h) from the GPU's own inputs and compared bit for bit (0 = off)
    int verify_stride = 4099;
    int preview_max_side = 1024;   // DNG IFD0 preview
    std::function<void(const std::string &, float)> progress;
};

// test hook: every input of the merge after the robustness passes (PC diagnosis; device buffers are host-visible)
struct DebugView {
    int NF = 0, W = 0, H = 0, GW = 0, GH = 0, OW = 0, OH = 0;
    const uint8_t *alu = nullptr;
    std::vector<const uint16_t *> raw, flow;
    std::vector<const uint32_t *> cov;
    std::vector<const uint8_t *> dil;
    const uint8_t *accum = nullptr;
    const float *tox = nullptr, *toy = nullptr;
    std::vector<SbMergeP> mp;
    SbNormP np{};
};

struct EngineResult {
    bool ok = false;
    std::string why;
    int W = 0, H = 0, OW = 0, OH = 0, frames = 0;
    float msl = 0, snr = 0;
    bool force_rgb = false;
    int align_tile = 0;
    float weight_scale = 0;
    std::vector<uint16_t> rgb;     // OW x OH x 3 when keep_rgb (black 1024, white 16383)
    int rectA[4] = {0, 0, 0, 0};   // GCam's rect A (= rgb) and rect B (its merge buffer: rect A + tile padding),
    int rectB[4] = {0, 0, 0, 0};   // output px (x0, x1, y0, y1); 1x burst12: A (0, 4032, 0, 3024), B (-24, 4056, -32, 3056)
    std::vector<uint8_t> preview;  // PW x PH x 3 sRGB-ish thumbnail (the DNG preview)
    int PW = 0, PH = 0;
    std::vector<std::string> mask_files;
    long long verify_checked = 0, verify_mismatch = 0;   // GPU self-check (texel values compared / differing)
    std::string verify_first;                           // the first mismatch, for the log
    double seconds = 0;
    // Empty-output guard: the merge must give every output pixel a non-zero weight sum in all three channels (the
    // base frame's taps alone guarantee it), no band of the normalised texture may be all zero, and the output must
    // have values above black. If not, the GPU returned zeros: run_sabre63 fails (no DNG) with a clear message and
    // sets empty_output.
    bool empty_output = false;
    // diagnostics (plain text, ~1-2 KB): device info / limits, buffer sizes, statistics of the merge accumulators, the
    // normalised texture and the u16 output, the GPU self-check, the guard's verdict. Filled on success and failure.
    std::string diag;
};

// frames: decoded raw frames (file order, frame 0 = base), all the same size, BGGR (the reference's shader variant).
// Frames' pixels are moved into device buffers (the vectors are emptied, unless EngineOptions::keep_frames).
bool run_sabre63(std::vector<RawFrame> &frames, const EngineOptions &opt, SabreDevice &dev, EngineResult &res);

// GCam's rect-B merge buffer from res.rgb (rect A): GCam's resolve leaves the tile padding 0 (all three channels,
// checked on Google's burst12 1x run), and its finishing reads it (the 4032 -> 4096 pad takes the columns right of
// rect A). out = bw x bh x 3, crop = rect A inside it (x0, y0, x1, y1, exclusive ends). False without res.rgb.
bool rect_b_merge(const EngineResult &res, std::vector<uint16_t> &out, int &bw, int &bh, int crop[4]);

// reads a DNG burst folder like the reference (sorted *.dng, first max_frames), LibRaw + the TIFF metadata reader
bool read_burst_dir(const std::string &dir, int max_frames, std::vector<RawFrame> &frames, std::vector<std::string> &files,
                    std::string *why);

}  // namespace sabre63
