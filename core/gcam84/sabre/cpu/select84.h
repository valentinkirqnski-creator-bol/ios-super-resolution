// COPIED from C:/Users/valen/gcam84_repro/sabre/select/select84.h (the reference program sabre84, our own clean-room C++,
// snapshot 2026-12-03 20:20) for the app; see core/gcam84/sabre/README.md "Changes to the copied files".
// select84.h - clean-room reproduction of the shot-level frame selection layer that GCam 8.4.167 runs before
// SabreProcessor::Run: per-frame raw sharpness, sharpness scores, base-frame selection, whole-frame drops and the
// SABRE valid-frame gate. Deterministic, CPU only, single-threaded. See SPEC.md for the algorithm, the library
// functions it reproduces and the assumptions made for metadata that DNG bursts do not carry.
//
// Google's tuning constants are NOT in this source: load_select84_tuning() reads them from libgcastartup.so
// (8.4.167, by ELF vaddr) at run time.
#pragma once
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace gcam84 {
namespace select {

// Pixel rectangle, half-open: columns [x0, x1), rows [y0, y1) (GCam PixelRect field order).
struct Rect {
    int x0 = 0, x1 = 0, y0 = 0, y1 = 0;
};

// One decoded raw frame of the burst, in capture (file) order.
struct Frame {
    const uint16_t* raw = nullptr;   // Bayer mosaic, raw[y * stride + x]; nullptr = no data (frame invalid)
    int width = 0, height = 0;
    ptrdiff_t stride = 0;            // elements per row
    // Black level per CFA position in readout order: (0,0), (1,0), (0,1), (1,1) as (x, y).
    float black[4] = {0, 0, 0, 0};
    // DNG NoiseProfile per CFA position (same order): variance = shot * x + read, x = normalised signal.
    float noise_shot[4] = {0, 0, 0, 0};
    float noise_read[4] = {0, 0, 0, 0};
    float exposure_ms = 0;           // actual exposure time
    float analog_gain = 1;           // actual analog gain (multiplier)
    float digital_gain = 1;          // applied digital gain
    int64_t timestamp_ns = 0;        // start-of-exposure timestamp
    int flash = 0;                   // flash state (0 = off)
    // Planned exposure of this frame (the shot's BurstSpec request). Negative = use the actual values above.
    float requested_exposure_ms = -1, requested_analog_gain = -1, requested_digital_gain = -1;
    int request_type = 0;            // BurstSpec frame-request type (3 = long-exposure "Shasta" frame)
    int burst_frame_type = 0;        // FrameMetadata burst_frame_type (3 = Shasta)
};

// Shot-level inputs. Defaults are GCam's own ShotParams defaults, except allow_sabre (a zoom shot sets it).
struct Shot {
    int white_level = 4095;          // StaticMetadata white level
    int bayer = 2;                   // StaticMetadata bayer pattern: 1 RGGB, 2 BGGR, 3 GRBG, 4 GBRG
    Rect crop{-1, -1, -1, -1};       // digital-zoom crop in sensor pixels; x0 < 0 = whole frame
    bool zsl = false;                // ShotParams zsl (GCam default false = payload burst after the press)
    int zsl_base_frame_index_hint = -1;
    int64_t shutter_press_down_ns = -1, shutter_press_up_ns = -1;
    float frame_readout_time_ms = 0; // StaticMetadata frame_readout_time_ms (ZSL objective only)
    int ux_mode = 0;                 // ShotParams.ae.ux_mode (4 = night)
    bool allow_sabre = true;
    bool allow_spatial_rgb = false;
    bool shasta_enabled = false, shasta_force = false;
    int merge_method_override = 4;   // 4 = choose automatically
    float zoom_factor = 1;           // only used when allow_spatial_rgb
    int base_frame_override_index = -1;
};

// Values read from libgcastartup.so 8.4.167 (see SPEC.md for every vaddr).
struct Tuning {
    bool ok = false;
    float center_rect[4] = {0, 0, 0, 0};       // default sharpness window (normalised x0, x1, y0, y1)
    float interval_lo = 0, interval_hi = 0;    // noise-interval factors of the score
    float score_half = 0, blur_floor = 0, blur_exponent = 0;
    float temporal_slope = 0, temporal_scale = 0, temporal_one = 0, temporal_floor = 0;
    float ns_to_ms = 0, time_norm_ms = 0, time_div = 0, time_one = 0;
    double zsl_ns_per_ms = 0, zsl_half = 0, zsl_ms_per_ns = 0;
    int64_t zsl_reference_window_ns = 0;
    float blur_exposure_ms = 0;                // exposure above which gyro motion blur is measured
    int keep_count[4] = {0, 0, 0, 0};          // excess-frame keep count per merge method
    float tet_factor[4] = {0, 0, 0, 0};        // DiscardFramesWithTetMismatch factor per merge method
    int sabre_min_valid = 0, sabre_min_valid_night = 0, night_ux_mode = 0;
    float spatial_rgb_zoom = 0;
    float close_table_key[3] = {0, 0, 0};      // ZSL FrameIsCloseToRoughIndex: exposure (ms) -> allowed |dt| (ms)
    float close_table_val[3] = {0, 0, 0};
    float close_ms_to_ns = 0;
};
bool load_select84_tuning(const std::string& lib_path, Tuning* t, std::string* err = nullptr);
// APP: the same from the library's bytes (the engine's md5-checked mapping; no second read of the file)
bool load_select84_tuning_mem(const uint8_t* lib, size_t n, Tuning* t, std::string* err = nullptr);

// MeasureSharpnessRaw result (GCam layout: status, then four floats).
struct Sharpness {
    int status = 0;                  // 0 not measured, 1 ok, 2 all green samples clipped, 3 no unclipped signal
    float sqr_gradient = 0;          // mean squared green gradient / TET^2
    float noise_term = 0;            // expected noise contribution to sqr_gradient
    float saturated_fraction = 0;    // fraction of green samples at the white level
    float motion_blur_px = 0;        // gyro motion blur (0: no gyro data in DNG bursts)
};

enum class DropReason { kNone = 0, kTetMismatch, kFlashMismatch, kExcess };

struct Dropped {
    int index;
    DropReason reason;
};

struct Result {
    int base = -1;                         // chosen base frame (file index), -1 = none
    std::vector<int> merge_frames;         // frames that go into Run: valid frames in file order rotated so that
                                           // the base is first (base, base+1, ..., last, 0, ..., base-1)
    std::vector<Dropped> dropped;          // whole-frame drops, in the order GCam makes them
    std::vector<Sharpness> sharpness;      // per frame (status 0 = not measured)
    std::vector<float> score;              // per frame sharpness score (TransientMetadata), NaN = none
    std::vector<float> selection_score;    // the scores at base-selection time (ZSL: candidates only)
    std::vector<float> objective;          // per frame base-selection objective, NaN = not a candidate
    std::vector<bool> candidate;           // base-frame candidates after the filters
    int merge_method = 0;                  // 1 SABRE, 2 spatial Bayer (HDR+ merge), 3 spatial RGB, 0 other
    bool use_sabre = false;
    int valid_frames = 0;                  // valid frames at the SABRE gate
    int min_valid_frames = 0;              // the gate's threshold
    float max_tet = 0;                     // TET normalisation used for the clip threshold
};

// Sharpness of one frame. `rect` = measurement rectangle request (the digital-zoom crop); max_tet = the burst's
// largest total exposure time (exposure * analog * digital gain) used to scale the clip threshold.
Sharpness measure_sharpness(const Frame& f, const Shot& shot, const Rect& rect, float max_tet, const Tuning& t);

// Scores of all measured frames (frames with status 0 get NaN). Equivalent of the scoring GCam stores in each
// frame's TransientMetadata.
std::vector<float> sharpness_scores(const std::vector<Sharpness>& m, const Tuning& t);

// Base-frame selection alone (ChooseBaseFrameNonZsl, or the ZSL objective when shot.zsl), given per-frame
// measurements m (status 0 = not measured) and scores. Frames with raw == nullptr are invalid. Returns the base
// index or -1; optionally the per-frame objective (NaN = not a candidate) and the candidate set.
int choose_base_frame(const std::vector<Frame>& frames, const Shot& shot, const std::vector<Sharpness>& m,
                      const std::vector<float>& score, const Tuning& t, std::vector<float>* objective = nullptr,
                      std::vector<bool>* candidate = nullptr);

// ZSL reference time (ns): shutter press when a frame lies within the window around it, else the hinted frame,
// else the latest valid frame (non-ZSL: the first frame).
int64_t zsl_reference_ns(const std::vector<Frame>& frames, const Shot& shot, const Tuning& t);
// ZSL base-frame candidates (ChooseBaseFrameZsl filters that depend on data a DNG burst has; see SPEC.md).
std::vector<bool> zsl_candidates(const std::vector<Frame>& frames, const Shot& shot, const Tuning& t, int64_t ref);

// ZSL whole-frame drops after base selection, in GCam's order: DiscardFramesWithTetMismatch,
// DiscardFramesWithFlashMismatch, then the excess frames with the lowest temporally weighted score until at most
// `keep` valid frames remain. alive (frames with data) is updated in place.
std::vector<Dropped> zsl_frame_drops(const std::vector<Frame>& frames, int base, int method, int keep,
                                     const std::vector<float>& score, const Tuning& t, std::vector<bool>* alive);

// Merge method GCam picks before the SABRE gate (1 SABRE, 2 spatial Bayer = HDR+ merge, 3 spatial RGB).
int choose_merge_method(const Shot& shot, const Tuning& t);

// Whole layer. frames in file order.
Result select84(const std::vector<Frame>& frames, const Shot& shot, const Tuning& t);

const char* drop_reason_name(DropReason r);

}  // namespace select
}  // namespace gcam84
