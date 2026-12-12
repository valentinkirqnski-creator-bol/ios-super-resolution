// wiener71.h - public C++ API of our reproduction of Google Camera 7.1.015's fallback merge: rcam::MergeRaw
// (libgcastartup.so ELF 0x106de80) with merge method 0 (kWienerFilter, the HDR+ "Merge filter" of raw_merge.cc):
// HDR+ tile alignment of every alternate frame (AlignRawFrames -> AlignBurst, L1 only) and the pairwise temporal +
// spatial Wiener merge of 16x16 tiles of the four half-resolution Bayer planes (WienerFilterRaw16x16Halide).
// Decoded raw frames in merge order (reference first) -> MergeRaw's method-0 MergeResult: a planar 4-channel uint16
// half-resolution Bayer image at gain-scaled levels plus the merged FrameMetadata values finishing reads.
// Google's tuning data and pipeline constants are read at run time from libgcastartup.so 7.1.015; see ../SPEC.md.
#pragma once
#include <cstdint>
#include <string>
#include <vector>

namespace wiener71 {

// One decoded raw frame (what RCam's FrameMetadata + RawReadView carry for the merge).  Same fields as mfm71::Frame.
struct Frame {
    const uint16_t *raw = nullptr;   // mosaic samples (DNG values), row-major
    int width = 0, height = 0;       // full sensor frame
    int stride = 0;                  // samples per row (0 = width)
    float black[4] = {0, 0, 0, 0};   // per CFA site, row-major 2x2 (DNG BlackLevel)
    int white = 1023;                // DNG WhiteLevel
    int bayer = 2;                   // CFA of the top-left quad: 1 RGGB, 2 BGGR, 3 GRBG, 4 GBRG
    double exposure_s = 0;           // ExposureTime
    int iso = 100;                   // ISO (analog gain = iso / min iso of the burst; digital gain 1)
    double as_shot_neutral[3] = {1, 1, 1};
    double noise_s = 0, noise_o = 0; // DNG NoiseProfile (S, O) of the first plane (used for all four channels)
    // Settings > Noise Model (core/devnoise.h): the device's model per CFA site (row-major 2x2); false: noise_s/o
    bool nz4 = false;
    float nz_s[4] = {0, 0, 0, 0}, nz_o[4] = {0, 0, 0, 0};
};

struct Options {
    std::string lib_path;        // libgcastartup.so 7.1.015 ("" = find_library())
    // raw view (MergeRaw's crop rect) in sensor pixels; w = 0 -> the full frame.  x0/y0/w/h must be even.
    int crop_x0 = 0, crop_y0 = 0, crop_w = 0, crop_h = 0;
    int threads = 0;             // 0 = hardware concurrency
    std::string dump_dir;        // non-empty: write alignment + pipeline inputs as .npy (oracle comparisons)
    bool verbose = false;
};

struct Result {
    // MergeResult+0x00: TImage<uint16_t> of LW x LH x 4, planar (plane c = CFA site (c >> 1, c & 1) of the raw view,
    // i.e. half-res Bayer planes, NOT colour channels; map with the reference frame's CFA).  LW = 8 * tiles_x + 8,
    // LH = 8 * tiles_y + 8 (TileLayout tile 16, stride 8).  Pixel (x, y) of plane c is raw-view sample
    // (2 * (x + ox) + (c & 1), 2 * (y + oy) + (c >> 1)) (ox, oy = layout offset, <= 0; the border outside the view is
    // the mirrored, window-weighted overlap-add of the edge tiles).
    int LW = 0, LH = 0;
    std::vector<uint16_t> planes;    // [4][LH][LW]
    int ox = 0, oy = 0;              // TileLayout offset (half-res px)
    int tiles_x = 0, tiles_y = 0;
    // levels of the merged image: black = black[c] * gain (per plane, float as MergeResult stores them),
    // white = white * gain (MergeResult+0x260 int), gain = max(0x4000 / (white + 1), 1)
    float black[4] = {0, 0, 0, 0};
    int white = 0;
    int gain = 1;
    // merged FrameMetadata (MergeResult+0x2a8): copy of the reference frame's, with the noise model replaced by
    // the merged one (per plane c, normalised units like the input DNG NoiseProfile)
    float noise_s[4] = {0, 0, 0, 0}, noise_o[4] = {0, 0, 0, 0};
    float msl = 0, snr = 0;          // reference MeasureMeanSignalLevelNormalized / EstimateSnr (MergeRaw's s0)
    int frames = 0;
    int align_tile = 16, merge_tile = 16;
    float temporal_strength = 0, spatial_strength = 0, min_temporal_strength = 0;
    float merge_factor = 1, merge_factor_min_temporal = 1;
    std::vector<float> burst_gains;  // per frame TET(ref) / TET(frame)
    // alignment per frame [f][3][tiles_y][tiles_x] (dx, dy, L1 distance; frame 0 zeros), half-res px
    std::vector<float> alignment;
    int crop[4] = {0, 0, 0, 0};      // raw view x0, y0, w, h
    double t_align = 0, t_merge = 0, t_total = 0;   // ms
};

// frames: merge order, frames[0] = reference.  Returns false with err set on failure.
bool merge(const std::vector<Frame> &frames, const Options &opt, Result &res, std::string &err);

// app: $RCAM71_LIB or "" (no built-in locations; the app passes the imported library's path)
std::string find_library();

}  // namespace wiener71
