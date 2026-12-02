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

struct EngineOptions {
    std::string lib_path;          // libgcam_jni.so (6.3.017 arm64, md5-checked): Google's tuning data, read at run time
    std::string alu_path;          // sabre63_alu.bin (the measured GPU model tables)
    Mode mode = Mode::X1;
    int max_frames = 8;            // the reference merges the first 8 frames (file order, frame 0 = base)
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
    std::function<void(int y0, int rows, const uint16_t *acc6)> on_acc;             // final fp16 accumulators
    int band_rows = 256;           // merge band height (output rows); any value gives the same result
    // GPU self-check: every verify_stride-th texel of every pass is recomputed on the CPU with the C++ build of the
    // same per-pixel code (gpu/sb_passes.h) from the GPU's own inputs and compared bit for bit (0 = off)
    int verify_stride = 4099;
    int preview_max_side = 1024;   // DNG IFD0 preview
    std::function<void(const std::string &, float)> progress;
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
    std::vector<uint8_t> preview;  // PW x PH x 3 sRGB-ish thumbnail (the DNG preview)
    int PW = 0, PH = 0;
    std::vector<std::string> mask_files;
    long long verify_checked = 0, verify_mismatch = 0;   // GPU self-check (texel values compared / differing)
    std::string verify_first;                           // the first mismatch, for the log
    double seconds = 0;
};

// frames: decoded raw frames (file order, frame 0 = base), all the same size, BGGR (the reference's shader variant).
// Frames' pixels are moved into device buffers (the vectors are emptied).
bool run_sabre63(std::vector<RawFrame> &frames, const EngineOptions &opt, SabreDevice &dev, EngineResult &res);

// reads a DNG burst folder like the reference (sorted *.dng, first max_frames), LibRaw + the TIFF metadata reader
bool read_burst_dir(const std::string &dir, int max_frames, std::vector<RawFrame> &frames, std::vector<std::string> &files,
                    std::string *why);

}  // namespace sabre63
