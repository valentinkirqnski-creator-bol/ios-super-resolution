#pragma once
//
// Core data types of the app's C++ core: the raw frame Image, the Bayer CFA and the burst Config.
//
// The app has one merge engine, RCam 6.1 MFM (core/rcam61/rcam61_pipeline.h). Config carries what it reads: the
// output scale and digital-zoom crop, its own switches (rcam61_*), Save Robustness Mask, and the burst's metadata the
// frame loaders fill in (black / white levels, CFA, white balance / AsShotNeutral, NoiseProfile, camera tags). The DNG
// helpers (dng_writer.h) and the raw loader (raw_io.h) use the same fields.
//
#include <cstdint>
#include <cstddef>
#include <vector>
#include <memory>
#include <string>
#include <cmath>
#include <algorithm>

namespace hhsr {

using f32 = float;

// Row-major image / tensor with an arbitrary number of interleaved channels.
struct Image {
    int h = 0;
    int w = 0;
    int c = 1;
    std::vector<f32> data;
    // Raw frames only: exposure from the frame's own metadata, shutter seconds x ISO (0 = unknown).
    f32 exposure = 0.f;
    // Raw frames: the frame's own sensor values (DN, h x w, before any normalisation) and its exposure time (s, the
    // DNG's EXIF rational) / ISO -- what the merge engine reads. A loader may return an Image with h / w and these set
    // and no float data. raw_gain = an exposure gain a loader applied to `data` (1 = none).
    std::shared_ptr<const std::vector<uint16_t>> dn;
    double shutter_s = 0.0;
    double iso = 0.0;
    f32 raw_gain = 1.f;

    Image() = default;
    Image(int h_, int w_, int c_ = 1) : h(h_), w(w_), c(c_), data((size_t)h_ * w_ * c_, 0.f) {}

    inline f32&       at(int y, int x, int ch = 0)       { return data[((size_t)y * w + x) * c + ch]; }
    inline const f32& at(int y, int x, int ch = 0) const { return data[((size_t)y * w + x) * c + ch]; }

    inline bool inside(int y, int x) const { return y >= 0 && y < h && x >= 0 && x < w; }
    inline size_t size() const { return data.size(); }
};

// 2x2 Bayer CFA pattern (indices into {R=0,G=1,B=2}).
struct CFA {
    uint8_t p[2][2] = {{0, 1}, {1, 2}}; // default RGGB
    // How many of the four sites carry this colour (two greens under any Bayer pattern, one R and one B).
    int count(uint8_t color) const {
        int n = 0;
        for (int i = 0; i < 2; ++i)
            for (int j = 0; j < 2; ++j)
                if (p[i][j] == color) ++n;
        return n;
    }
};

// Burst configuration: the merge engine's settings and the burst's metadata.
struct Config {
    // Output scale: >= 1.5 = 2x (the merge grid is twice the raw grid), else 1x.
    float scale = 1.0f;
    // Centre-crop the Bayer input by this factor before the merge, which is how digital zoom is realised: at 2.0 a
    // 12 MP sensor frame becomes a 3 MP crop that the 2x merge takes back to 12 MP. 1.0 disables it.
    float input_crop_zoom = 1.f;

    // ---- RCam 6.1 MFM (core/rcam61/rcam61_pipeline.h): the app's only merge engine ----
    // "RCam 6.1 Merge" (tuning "rcam61", default on): off = the output is the base frame alone through the same engine
    // (no other frame merged).
    bool  rcam61_enabled             = true;
    // "Rigid Flow" of the RCam 7.1 merge (tuning "rcam71_rigid_flow", default off = its own translation tiles)
    bool  rcam71_rigid_flow          = false;
    // hot pixels taken out of every frame before the merge (core/rcam61/hot_pixels61.h; tuning "hot_pixels", Night mode and
    // Astrophotography): bursts of 4 or more frames of at least 0.1 s only
    bool  hot_pixels                 = false;
    // astro shots of long frames (core/rcam71/night/astro71.h; tuning "astro71"): 7.1's own frame selection and long-exposure
    // hot pixel removal before its merge, instead of rcam61_sharp_base and hot_pixels. Needs the 7.1 library.
    bool  astro71                    = false;
    // Not a setting (PC tests; the app always leaves it off): the bit-exact CPU path (needs rcam61_alu_path); off = the GPU: the
    // robustness mask by the same exact rules (rcam61_mask_path), the merges fast.
    bool  rcam61_exact               = false;
    // "Save Reference Frame" (tuning "rcam61_save_reference", default off): also <stem>_reference.dng, the base frame
    // alone through the same engine and settings.
    bool  rcam61_save_reference      = false;
    // "Tile Grid Offset" (tuning "rcam61_grid_offset", default off = the reference behaviour): each comparison frame's
    // alignment tile grid is shifted by its own entry of the engine's 10-entry offset table, and its flow lookup with it.
    bool  rcam61_grid_offset         = false;
    // "Separate Frame 1 and 3 Grids" (tuning "rcam61_grid_offset_fix3", default off = the table): with Tile Grid
    // Offset, frame 3's vertical grid offset is -0.375 alignment stride (-3 px at stride 8) instead of +0.46 (+4), which
    // falls on frame 1's grid rows (-4); frames 1 .. 8 then all have different grid rows and columns.
    bool  rcam61_grid_offset_fix3    = false;
    // "Centred Flow Lookup" (tuning "rcam61_centred_lookup", default off = the reference lookup): every flow lookup
    // (rejection, the 6.1 merge, the Wronski merge) takes the alignment tile whose centre is nearest the pixel; the
    // reference lookup drifts up to 4 alignment pixels toward the frame edges.
    bool  rcam61_centred_lookup      = false;
    // "Rigid Flow" (tuning "rcam61_rigid_flow", default off = the reference's translation per tile): the last alignment
    // stage also finds each tile's rotation; rejection and both merges use the tile's motion at every pixel.
    bool  rcam61_rigid_flow          = false;
    // "Global Pre-Alignment" (tuning "rcam61_prealign", default off): one shift + roll per frame before the tile aligner.
    bool  rcam61_prealign            = false;
    // "Sharpest Reference Frame" (tuning "rcam61_sharp_base", default off = the burst's first frame): the sharpest of
    // the first 4 frames (RCam 6.3's sharpness score and base frame rule) becomes the reference.
    bool  rcam61_sharp_base          = false;
    // how many of the burst's first frames compete for it (tuning "rcam61_sharp_base_frames"; Night mode: all of them)
    int   rcam61_sharp_base_frames   = 4;
    // "Robustness Off" (tuning "rcam61_robustness_off", default off): no rejection; every comparison frame is merged
    // with weight 1 wherever it covers the output (both merges), as if its rejection mask were empty.
    bool  rcam61_robustness_off      = false;
    // "Learned Robustness" (tuning "rcam61_learned_rob", default off): a small network decides what is merged instead of the
    // RCam 6.1 rejection. Wronski or SR Merge only; Robustness Off wins over it.
    bool  rcam61_learned_rob         = false;
    // Resources/learned_rob/learned_rob_fast.bin (its network, a Core ML model; set by the bridge, not a setting)
    std::string rcam61_learned_rob_path;
    // "Green Difference Impact" (tuning "rcam61_green_impact", 0 .. 20, default 10 = the reference): how fast the
    // robustness guide moves from full colour to green-only luma where the two greens of a Bayer quad differ.
    float rcam61_green_impact        = 10.0f;
    // "Wronski Merge" (tuning "rcam61_hhsr_merge", default off): the merge alone is switched to the Wronski kernel merge
    // (k_detail 0.17, k_denoise 1.0 by default, fixed k_stretch 3, k_shrink 1); alignment and robustness stay RCam 6.1's, its base
    // merge and denoise passes are skipped. Off = the RCam 6.1 merge.
    bool  rcam61_hhsr_merge          = false;
    // "SR Merge" (tuning "rcam61_sr_merge", default off): the merge alone becomes a weighted least-squares merge on the 2x
    // grid, started from the demosaiced base frame; it takes the Wronski merge's place when both are on. 2x output only (at
    // 1x the other merge switches decide).
    bool  rcam61_sr_merge            = false;
    // "RCam 7.1 Merge" (tuning "rcam71_merge", default off): RCam 7.1.015's alignment, robustness, merge and resolve in place
    // of everything RCam 6.1 (core/rcam71/mfm), 1x or 2x grid; the rcam61_ options of the 6.1 engine then have no effect.
    // Its tuning is read from the 7.1.015 library the user imported (rcam71_lib_path). RGGB / BGGR sensors; when it cannot
    // run on a burst, the 6.1 merge does and the progress line says why.
    bool  rcam71_merge               = false;
    std::string rcam71_lib_path;
    // "RCam 9.8 Resolve" (tuning "rcam61_resolve", default off): RCam 9.8's resolve after the merge, the RCam 6.1 or the
    // Wronski one: where 3 frames or fewer were merged the merged image is demosaiced again, blended out up to 4 frames.
    bool  rcam61_resolve             = false;
    // "Few-Frame Clean-Up" (tuning "rcam61_few_frame", default off): a small network over the final merged image that
    // cleans the areas where only the reference or few frames were merged. Wronski Merge at 2x output only.
    bool  rcam61_few_frame           = false;
    // "Clean Up Whole Photo" (tuning "rcam61_few_frame_all", default off): it works on every pixel, however many frames
    // were merged there
    bool  rcam61_few_frame_all       = false;
    // Resources/few_frame/few_frame_clean.bin (its network, a Core ML model; set by the bridge, not a setting)
    std::string rcam61_few_frame_path;
    // "k_detail" / "k_denoise" (tuning "rcam61_wr_k_detail" 0.05 .. 0.40, default 0.17; "rcam61_wr_k_denoise" 0 .. 4,
    // default 1.0): the Wronski merge's kernel size, k = k_detail * ((1 - D) * k_edge + D * k_denoise). Wronski Merge only.
    float rcam61_wr_k_detail         = 0.17f;
    float rcam61_wr_k_denoise        = 1.0f;
    // "Wider Reference Kernel" (tuning "rcam61_wr_ref_kernel", default off; Wronski Merge only): where fewer than 4 frames
    // were merged, the reference frame's merge kernel is about 1.8 times wider, the rule of RCam 6.1's own merge.
    bool  rcam61_wr_ref_kernel       = false;
    // Resources/rcam61/mfm61_mask.bin (the rounding tables of the GPU's exact robustness mask; set by the bridge, not a
    // setting; without it the mask is the fast kernels')
    std::string rcam61_mask_path;
    // Resources/rcam61/mfm61_alu.bin (the CPU path's GPU-model tables; PC tests, not in the app)
    std::string rcam61_alu_path;
    // "Save Robustness Mask" (tuning "robustness_save_mask", default off): the engine also writes its robustness PNGs
    // beside the DNG (<stem>_robustness_*.png).
    bool  robustness_save_mask = false;

    // How many stops darker than the camera's metering the frames were taken (Night mode protects the highlights;
    // tuning "night_ev", 0 = not at all): written to the DNG as BaselineExposure, so it opens at normal brightness.
    float night_ev = 0.f;

    // Total frames in the burst (set by the engine's loader path; 0 = unknown).
    int   burst_frame_count = 0;

    // ---- The burst's metadata (filled by the frame loaders from the reference frame) ----
    // Noise model sigma^2 = alpha * I + beta per CFA colour (0=R, 1=G, 2=B), from the DNG NoiseProfile (0xC761).
    float alpha_dng[3] = {1.80710882e-4f, 1.80710882e-4f, 1.80710882e-4f};
    float beta_dng[3]  = {3.1937599182128e-6f, 3.1937599182128e-6f, 3.1937599182128e-6f};
    bool  has_noise_profile = false;
    // The DNG NoiseProfile exactly as stored: (S, O) doubles per plane, noise_profile_pairs planes (0 = none read).
    int    noise_profile_pairs = 0;
    double noise_profile_raw[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    // The reference's AsShotNeutral as its exact values (white-balance gains = 1 / neutral). Without it the engine
    // uses 1 / white_balance.
    bool   has_as_shot_neutral       = false;
    double as_shot_neutral[3]        = {1.0, 1.0, 1.0};

    CFA cfa;
    // Raw AsShot-style gains (cam_mul).
    float white_balance[3] = {1.f, 1.f, 1.f};
    // True after a loader applied per-channel black + white balance to Image::data.
    bool  raw_prewhitened = false;
    // Reference-frame blacks (per colour R, G, B) + white; reused for all burst frames.
    bool  has_black_levels = false;
    float black_levels[3] = {0.f, 0.f, 0.f};
    float white_level = 0.f;

    int   orientation = 1;
    bool  has_color_matrix = false;
    float color_matrix[9] = {1,0,0, 0,1,0, 0,0,1};
    bool  has_cam_to_srgb = false;
    float cam_to_srgb[9] = {1,0,0, 0,1,0, 0,0,1};
    bool  bake_srgb = false;
    // Codec of a DNG written through DngStreamWriter (dng_writer.h). All three are lossless.
    enum DngCodec : int {
        DNG_CODEC_NONE    = 0,   // Compression = 1
        DNG_CODEC_LJPEG   = 1,   // Compression = 7  (lossless JPEG, SOF3)
        DNG_CODEC_DEFLATE = 2,   // Compression = 8  (Deflate / ZIP)
    };
    int   dng_codec = DNG_CODEC_LJPEG;
    // DngStreamWriter: store the RGB un-white-balanced (real AsShotNeutral) instead of baking the gains in.
    bool  dng_store_unwhitened = true;

    std::string camera_make;
    std::string camera_model;
    // Capture-time EXIF, read from AVCapturePhoto's own metadata on capture. 0 / empty = not available.
    float capture_iso = 0.f;               // ISOSpeedRatings
    float capture_exposure_seconds = 0.f;  // ExposureTime
    float capture_f_number = 0.f;          // FNumber
    float capture_focal_length_mm = 0.f;   // FocalLength
    std::string capture_lens_model;
    std::string capture_datetime;          // "YYYY:MM:DD HH:MM:SS", EXIF format

    int num_threads = 0;      // 0 => hardware_concurrency
    std::string debug_string_capture;  // captured metadata (e.g. NoiseProfile), for logs
};

inline f32 clampf(f32 v, f32 lo, f32 hi) { return v < lo ? lo : (v > hi ? hi : v); }

inline f32 smoothstepf(f32 edge0, f32 edge1, f32 x) {
    if (edge1 <= edge0) return x >= edge1 ? 1.f : 0.f;
    f32 t = clampf((x - edge0) / (edge1 - edge0), 0.f, 1.f);
    return t * t * (3.f - 2.f * t);
}

} // namespace hhsr
