// ns71_chain.h - RCam 7.1.015 Low Light / astro, the WHOLE shot as one C++ call (our own code): decoded payload
// frames in capture order + options -> capture plan (metering frame), frame selection, RCam's AWB on the base frame
// written into every frame, hot-pixel prep, MFM or Wiener (method 0) merge, 7.1 finishing -> JPEG bytes.
//
// The stages are the existing, separately verified reproductions (read-only use; see ../../README.md):
//   plan        ns71plan::plan            night/ns/src/ns71_plan.h        (SPEC_plan.md)
//   metering AE f71::run_awb + compute_ae src/awb71.h, src/ae71_ae.h      (the FinishImage AE, ux 4)
//   selection   sr71::run                 night/ns/src/sr71.h             (SPEC_select_rawprep.md)
//   AWB         f71::run_awb              src/awb71.h  (RunAwbOnBaseFrame 0xc33aac: AwbInfo -> every frame)
//   hot pixels  sr71::run (n71_hotpix)    night/ns/src/n71_hotpix.h
//   merge       mfm71::merge            night/mfm71/src/mfm71.h     (mfm71/SPEC.md)        method 2
//               wiener71::merge           night/wiener71/src/wiener71.h   (wiener71/SPEC.md)       method 0
//   finishing   f71::night71_to_jpeg      src/f71_finish.h  (method 0: 4-channel Bayer input, finish_bayer/SPEC.md)
// in RCam 7.1's shot order: AddPayloadFrame (validate, TET check) -> per-frame sharpness -> ChooseBaseFrameNonZsl ->
// RunAwbOnBaseFrame -> ProcessCaptureBaseFrame (hot pixels of the base) -> EndPayloadFrames (rescore, merge method,
// releases, suppression of the other frames) -> MergeRaw (base first) -> FinishShot / FinishImage.
//
// Portable: no Windows code, no file or image I/O here (Google's library is read by path by the stage modules),
// threads only through std::thread (inside mfm71).  Google's data is read from libgcastartup.so 7.1.015 at run time.
#pragma once
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>

#include "ns71_plan.h"
#include "sr71.h"
#include "../mfm/mfm71.h"
#include "../wiener/wiener71.h"
#include "../finish/ae71_ae.h"
#include "../finish/awb71.h"
#include "../finish/f71_finish.h"

namespace ns71chain {

// One payload frame (u16 mosaic + the DNG-equivalent metadata): raw, width / height / stride, black[4] per CFA site
// (row-major 2x2), white, bayer (1 RGGB, 2 BGGR, 3 GRBG, 4 GBRG), exposure_s, iso, as_shot_neutral, noise_s / noise_o
// (NoiseProfile of the first plane).  raw == nullptr = a dropped frame.  has_awb / awb_* are set by the chain.
using Frame = mfm71::Frame;

// Capture planner (Shot::BuildPayloadBurstSpec) on a metering frame.
struct PlanOptions {
    bool enabled = true;
    int metering_frame = 0;           // capture index of the frame used as the metering frame
    float metering_gain = 1.0f;       // its analog gain for the AE (1 = as the finishing harness / lowlight71_plan)
    float sim_short_tet = -1, sim_long_tet = -1;   // > 0: simulated metering AE results instead of our 7.1 AE
    // planner inputs (motion / gyro / tripod / ShotParams / StaticMetadata).  short_tet / long_tet / num_faces are
    // filled from the AE; tripod_max_total_ms becomes +inf with Options::astro (the app's cuttle "extended" path).
    ns71plan::PlanInput input;
    bool use_plan_exposure = false;   // the plan's frames are the requested BurstSpec (TET check, long-exposure mode)
};

struct Options {
    std::string lib_path;             // libgcastartup.so 7.1.015 ("" = mfm71::find_library())
    bool astro = false;               // tripod / astro shot: planner tripod schedule (device "flame" unless given)
    std::string plan_device;          // planner Tuning module: "" = "blueline" (Low Light) / "flame" (astro)
    PlanOptions plan;
    // simulated BurstSpec exposure per frame (ms); non-empty overrides the plan.  Any value > 1000 ms switches on
    // RCam's long-exposure hot-pixel mode (burst detector, k = 3).  Empty: the frames' own exposure times.
    std::vector<float> requested_exposure_ms, requested_gain;
    // selection / raw prep (sr71::Options; lib_path, requested exposure and AWB are set by the chain)
    sr71::Options select;
    bool force_mfm = false;         // RCam takes merge method 0 (Wiener, < 6 valid frames): default = merge with
                                      // wiener71 and finish the 4-channel Bayer MergeResult as RCam does; true =
                                      // merge with MFM anyway (the previous behaviour).  Method 1 (average) is not
                                      // reproduced: merged with MFM if force_mfm, else stop (merged = false)
    bool merge = true, finish = true; // run the merge / the finishing (false: stop earlier)
    bool sky = true;                  // FinishShot sky gate (ux 4 && optimize_sky && enable_sky_optimization: on in
                                      // both Low Light and astro on 7.1)
    std::string finish_device = "blueline";   // finishing GetTuning module (the app: blueline for both modes)
    int jpeg_quality = 95;
    int threads = 0;                  // mfm71 worker threads (0 = hardware concurrency)
    std::string mfm_dump_dir;       // debugging only: mfm71's own .npy dumps (file output inside mfm71)
    bool keep_suppressed = false;     // keep Result::select.suppressed (hot-pixel-suppressed raws) after the merge
    std::function<void(const std::string&)> log;   // progress lines (optional)
    // ---- app (FuzeFrame) options; the defaults are RCam 7.1 exactly
    std::string alu_path;             // GPU model tables of the MFM merge: Resources/rcam84/mfm84_alu.bin (required)
    int hot_pixels = 0;               // Settings "Hot Pixels": 0 RCam's, 1 off, 2 gentle (sr71::Options::gentle_hot_pixels)
    int align_tile = 0;               // Settings "Alignment Tile" (MFM merge only; mfm71::Options::align_tile)
    float merge_snr_scale = 1.0f;     // Settings "Merge Sharpness" (MFM merge only; mfm71::Options::snr_scale)
    int merge_grid_scale = 1;         // app Night Sight 48 MP: 2 = the MFM merge on a 2x output grid (mfm71::Options::
                                      // grid_scale; NOT RCam's phone merge); the Wiener merge (< 6 frames) stays 1x
    float merge_grid_kw_g = 1.0f;     // 2x grid kernel widths (mfm71::Options::grid_kernel_width_g / _rb; 1 = RCam's)
    float merge_grid_kw_rb = 1.0f;
    // app: the MFM merge before its resolve step (mfm71::Options::on_unresolved; Settings "Save Raw Before Resolve")
    std::function<void(const uint16_t*, int, int, int, int, const float*)> merge_on_unresolved;
    float nr_luma = 1.0f, nr_chroma = 1.0f;   // Settings "Noise Reduction" (f71::NightShot71::nr_luma / nr_chroma)
    // the app's frames: if EVERY frame fails RCam's TET-mismatch check against requested_exposure_ms / requested_gain
    // (the iPhone did not deliver what was requested), the requested values are dropped (the frames' own are used)
    // and Result::note says so, instead of failing the shot
    bool requested_fallback = false;
    // called once per capture index whose raw (Frame::raw) the chain no longer reads after the selection (every frame
    // but the base: the merge reads the hot-pixel-suppressed copies); the caller may free it (memory; optional)
    std::function<void(int)> release_original;
    bool keep_rgb8 = false;           // Result::rgb8: the finished 8-bit RGB the JPEG encodes (the app's preview)
    // GPU device of the MFM merge (the app: Metal, mfm71::make_metal_device71); empty or nullptr = the CPU emulation
    // (bit-identical). why: the reason a device could not be made (logged)
    std::function<std::unique_ptr<mfm71::MfmDevice71>(std::string*)> make_device;
};

struct PlanStage {
    bool ran = false, ok = false;
    std::string device, note;
    f71::AeResults ae;                // AE of the metering frame (zero when simulated)
    ns71plan::PlanInput input;        // what the planner got
    ns71plan::PlanResult result;
};

struct AwbStage {
    bool ok = false;
    f71::AwbResult r;                 // AwbInfo (gains R Gr Gb B, rgb2rgb, colour temp, method), log scene brightness
};

struct Result {
    std::vector<int> capture_index;   // frames as given (0..n-1)
    PlanStage plan;
    std::vector<float> requested_exposure_ms;   // what the selection got (empty = the frames' own)
    sr71::Result select;              // validity, sharpness, scores, base, method, releases, order, hot pixels
    AwbStage awb;
    int rcam_merge_method = -1;       // RCam's choice: 0 Wiener, 1 average (not reproduced), 2 MFM
    bool merged = false, merged_with_mfm_forced = false;
    int merge_method = -1;            // the merge that ran: 2 MFM (Result::merge), 0 Wiener (Result::wiener)
    std::string note;                 // e.g. "RCam would use merge method 1 ..."
    std::vector<std::string> suppressed_md5;   // per capture index: md5 of the raw handed to the merge ("" = none)
    long changed_base_px = 0;         // base pixels changed by the hot-pixel suppression
    mfm71::Result merge;            // method 2: merged camera RGB (H x W x 3 u16, black 1024, white 16383), masks, SNR
    wiener71::Result wiener;          // method 0: MergeResult (4 x LH x LW u16 half-res Bayer planes), merged metadata
    std::string merge_md5;            // md5 of merge.rgb bytes (method 2) / wiener.planes bytes (method 0)
    bool finished = false;
    f71::NightInfo71 finish;          // finishing diagnostics (its own AWB must equal awb.r: checked)
    std::vector<uint8_t> jpeg;
    std::string jpeg_md5;
    std::vector<uint8_t> rgb8;        // Options::keep_rgb8: interleaved RGB, rgb8_w x rgb8_h
    int rgb8_w = 0, rgb8_h = 0;
    double ms_plan = 0, ms_select = 0, ms_awb = 0, ms_merge = 0, ms_finish = 0;
};

// The whole chain.  frames: capture order.  Returns false (err) on failure; a RCam method-1 shot with
// force_mfm == false returns true with merged == false.
bool run(const std::vector<Frame>& frames, const Options& opt, Result& res, std::string& err);

// App: the chain's last stage alone (FinishShot / FinishImage, 7.1 finishing -> JPEG) on res.merge (merge_method 2)
// or res.wiener (0), with res.awb set: base = the base frame's unsuppressed raw. The streaming path calls it.
bool finish_stage(const f71::Lib& lib, const Frame& base, const Options& opt, Result& res, std::string& err);

// Pieces (the app's capture path calls plan() before capturing the burst).
// AE of one frame as the 7.1 FinishImage AE (ux 4) computes it, with RCam's AWB of that frame.
bool metering_ae(const std::string& lib_path, const Frame& f, float analog_gain, f71::AeResults& ae,
                 f71::AwbResult* awb, std::string& err);
// Planner: metering frame (or simulated TETs in opt.plan) -> PlanStage.
bool plan(const std::string& lib_path, const Frame* metering, const Options& opt, PlanStage& out, std::string& err);
// RCam's AWB on a frame (RunAwbOnBaseFrame inputs as the finishing builds them: 10-bit AWB scale, analog gain 1).
bool base_frame_awb(const std::string& lib_path, const Frame& f, f71::AwbResult& r, std::string& err);

std::string md5_hex(const void* data, size_t n);
std::string hex_f32(float x);         // "%08x" of the float's bits

}  // namespace ns71chain
