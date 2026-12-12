#pragma once
//
// Low Light / Astrophotography with Google Camera 7.1.015's WHOLE pipeline (Settings > Low Light > Low Light
// Pipeline "RCam 7.1"): our clean-room reproduction of every stage, the chain and order of the PC reference program
// lowlight71.exe (C:/Users/valen/rcam71_repro/night/chain, core/rcam71/night/ns71_chain.h):
//
//   shot planner (core/rcam71/night/ns71_plan: Shot::BuildPayloadBurstSpec, ux_mode 4) on the metering RAW frame's
//     7.1 AE (RCam AWB + the FinishImage AE, ns71chain::metering_ae)                       -> lowlight71_plan_shot
//   capture (the app: bracketed RAW, one entry per planned frame)
//   AddPayloadFrame validity (TET mismatch against what was requested), sharpness, ChooseBaseFrame, RunAwbOnBaseFrame
//     (RCam's AWB of the base frame -> every frame), hot pixels (base frame + the burst detector for > 1 s frames),
//     EndPayloadFrames (rescore, merge method, releases, suppression)                     (core/rcam71/night/sr71)
//   MergeRaw: >= 6 valid frames -> MFM (core/rcam71/mfm/mfm71), else method 0 = the Wiener tile merge
//     (core/rcam71/wiener/wiener71) and the 4-channel Bayer finishing
//   7.1 finishing (core/rcam71/finish f71: AE, tone, sky stages on, denoise, sharpen) -> JPEG q95
//
// Every Google constant / table is read at run time from the user-imported libgcastartup.so 7.1.015 (the same import as
// the 7.1 finishing); the GPU model tables of the MFM merge are Resources/rcam84/mfm84_alu.bin (our data, shared with
// the 8.4 merge). On the PC the chain gives lowlight71.exe's JPEG byte for byte (scratchpad i71 harness).
//
// The MFM merge's passes run on Metal (LowLight71Options::make_device; core/rcam71/mfm/gpu/Mfm71Kernels.metal), bit-
// identical to the exact CPU emulation of RCam's GL passes, which runs when no device can be made (logged).
//
// iPhone stand-ins (the Pixel's inputs this app does not have; documented deviations, NOT RCam):
//   * metering: the 7.1 AE on the metering RAW frame (analog gain 1), its TETs at the metering frame's ISO scaled to
//     the device's min ISO (tet_scale, as the 8.4 path) - RCam meters on its viewfinder;
//   * gyro: CoreMotion's mean angular speed (rad/s) straight into the planner's gyro table; scene motion unknown (-1:
//     with motion_ef the planner uses 0);
//   * tripod: the app's Astrophotography decision (Settings: forced astro), as the 8.4 path; astro plans with the
//     Pixel 4 "flame" tuning and tripod_max_total_capture_time = +inf, Low Light with "blueline";
//   * StaticMetadata: exposure_time_range max = the device's longest exposure, iso_min / max_analog_iso = the device's
//     min / max ISO, OIS on;
//   * frame validity: the "requested" exposure x gain of each frame (RCam: its BurstSpec) is what the app actually
//     requested of the device AFTER the device clamps and the astro options (LowLight71Options::requested_*), gain =
//     requested ISO / the frames' min ISO (the frames' gains use the same reference). If EVERY frame fails the check
//     (the device did not deliver what was asked), the check is dropped and the log says so;
//   * the device clamps of the plan and the Astrophotography deviation (frames as long as this camera allows, as many
//     as Google's uncapped tripod TET model wants, within the budget) follow lowlight84_plan_from_metering.
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>

#include "lowlight84_app.h"
#include "rcam71/night/ns71_plan.h"

namespace mfm71 { class MfmDevice71; }   // rcam71/mfm/mfm71_device.h

namespace hhsr {

struct LowLight71Options {
    std::string lib_path;           // libgcastartup.so 7.1.015 (Settings > Low Light > Import Google Camera 7.1 library)
    std::string alu_path;           // Resources/rcam84/mfm84_alu.bin (GPU model tables of the MFM merge)
    int max_frames = 15;            // RCam 7.1's Low Light payload: up to 15 frames
    bool astro = false;             // an Astrophotography shot (labels / provenance; the plan is made before capture)
    // what the app requested of the device for each frame, capture order (after the device clamps and the astro
    // options): exposure (s) and ISO. Empty = the frames' own values (DNG input). See the header comment.
    std::vector<double> requested_exposure_s;
    std::vector<float> requested_iso;
    // outputs
    std::string dng_path;           // the merge as an Adobe-layout linear DNG ("" = none); see lowlight71_app.cpp
    std::string jpeg_path;          // the JPEG ("" = none: LowLightResult::jpeg only)
    // FuzeFrame debug outputs (NOT RCam; SABRE merge only -- the Wiener merge (< 6 frames) has neither, logged):
    //   mask_path (Settings > Night Sight > "Save Robustness Mask"): 8-bit PGM at the merge's mask grid (half the raw
    //     view), each pixel = the mean over the comparison frames of their dilated merge weight (white = kept, black =
    //     rejected), from RCam's accumulated mask (mfm71::Result::accumulated x weight_scale / (frames - 1));
    //   unresolved_dng_path (Settings > Night Sight > "Save Raw Before Resolve"): the merge before its resolve step
    //     (mfm71::Options::on_unresolved) as a DNG like dng_path (same size, levels, tags), written during the merge.
    std::string mask_path;
    std::string unresolved_dng_path;
    std::vector<mfm84::DngTag> capture_tags;   // IFD0 tags for captured frames (DNG input: the base DNG's own)
    std::string software;
    bool exif = true;
    RcamJpegExif exif_fields;
    std::function<void(const std::string&, float)> progress;
    bool keep_merge = false;        // LowLightResult::merge (MFM merge: rect A u16 x 3) (tests)
    // FuzeFrame options (NOT RCam; defaults = RCam 7.1 exactly)
    float nr_luma = 1.0f, nr_chroma = 1.0f;   // Settings "Noise Reduction": 7.1's denoiser noise x this
    int align_tile = 0;             // Settings "Alignment Tile": 0 = RCam's curve, else 16 / 32 / 64 (MFM merge only)
    float merge_snr_scale = 1.0f;   // Settings "Merge Sharpness": base SNR x this (MFM merge only)
    int hot_pixels = 0;             // Settings "Hot Pixels": 0 RCam's, 1 off, 2 gentle
    // Night Sight at 48 MP (the camera's 12MP | 48MP pill): 2 = the MFM merge on a 2x output grid over the whole frame
    // (mfm71::Options::grid_scale: RCam 7.1's non-Android merge shader, tile by tile; NOT what a Pixel does), then the
    // 7.1 finishing and the DNG at that size. 1 = RCam (12 MP). The Wiener merge (< 6 frames) and Astrophotography
    // (LowLight71Stream) stay 1x (logged).
    int grid_scale = 1;
    // grid_scale 2: merge kernel widths of green / red + blue taps (mfm71::Options::grid_kernel_width_*; Settings > Night
    // Sight > "48MP: Smooth Edges"; 1 = RCam's kernels, NOT RCam otherwise)
    float grid_kernel_width_g = 1.0f, grid_kernel_width_rb = 1.0f;
    int threads = 0;                // merge worker threads (0 = hardware concurrency)
    // GPU device of the MFM merge (the app: mfm71::make_metal_device71); empty / nullptr = the CPU emulation
    // (bit-identical, slower). Called once per shot; why = the reason no device was made (logged)
    std::function<std::unique_ptr<mfm71::MfmDevice71>(std::string*)> make_device;
    // TEST (lowlight71_run_dngs): the Astrophotography path (LowLight71Stream) on the DNGs: the first prefix_frames
    // start the stream, the others arrive one by one; planned_total 0 = the DNG count
    bool streaming = false;
    int prefix_frames = 8;
    int planned_total = 0;
};

// The burst from DNG files (capture order), up to opt.max_frames. res: LowLightResult (finished71 = true).
bool lowlight71_run_dngs(const std::vector<std::string>& paths, const LowLight71Options& opt, LowLightResult& res);
// The burst from captured frames (capture order). The pixels are read in place (not copied), only while this runs.
bool lowlight71_run_frames(const std::vector<LowLightFrame>& frames, const LowLight71Options& opt, LowLightResult& res);

// ---------------------------------------------------------------------------------------------- Astrophotography
// The 7.1 shot with its frames merged as they arrive (memory flat). The first frames (prefix) go through RCam 7.1's
// stage 1 exactly as a Low Light shot of those frames (validity, sharpness, base frame, RCam's AWB of the base, hot
// pixels with the long-exposure burst detector over the PREFIX frames, EndPayloadFrames with merge method 2 when
// planned_total >= 6), then the streaming MFM merge (mfm71::StreamMerge71) starts with the kept prefix frames in RCam's
// merge order and every later frame is merged in capture order after RCam's TET-mismatch check against its requested
// exposure (if given), the prefix's hot-pixel list and the shot's AwbInfo. finish(): normalise + resolve with the
// frames merged, then the 7.1 finishing. Deviations from RCam (it holds every frame of a shot; more than 15 frames are
// FuzeFrame's): selection / AWB / hot pixels see only the prefix; N-dependent merge values use the planned count;
// past 15 frames the merge accumulates in float every 15 frames (mfm71.h). With prefix == every frame and
// planned_total == their count the merge (and the JPEG) equals the batch path bit for bit. planned_total < 6 (RCam's
// Wiener merge): the frames are kept and the batch chain runs at finish().
class LowLight71Stream {
public:
    LowLight71Stream();
    ~LowLight71Stream();
    bool begin(const std::vector<LowLightFrame>& prefix, int planned_total, const LowLight71Options& opt,
               LowLightResult& res);
    bool add(const LowLightFrame& frame, std::string* why);   // the frame's pixels are copied
    bool finish(LowLightResult& res);
    int frames_merged() const;
    // the same with decoded frames (DNG tests); files: their paths (DNG tags of the output)
    bool begin_frames(std::vector<mfm84::RawFrame>& frames, const std::vector<std::string>& files, int planned_total,
                      const LowLight71Options& opt, LowLightResult& res);
    bool add_frame(mfm84::RawFrame& frame, std::string* why);

private:
    struct Impl;
    std::unique_ptr<Impl> d;
};

// ---------------------------------------------------------------------------------------------- metering + planner
// The 7.1 AE (ux 4) on a RAW frame (RCam's AWB of it, analog gain 1): final short / long TET in ms at that frame's ISO.
bool lowlight71_meter(const std::string& lib_path, const LowLightFrame& frame, LowLightMetering& m, std::string* why);
// ns71plan::plan with the library's tuning of `device` ("blueline" Low Light, "flame" astro).
bool lowlight71_plan(const std::string& lib_path, const ns71plan::PlanInput& in, ns71plan::PlanResult& out,
                     std::string* why, const std::string& device = "blueline");

struct LowLight71Plan {
    bool ok = false;
    std::string why, note;
    LowLightMetering meter;
    bool tripod = false;
    float tet_scale = 1;            // metering ISO / device min ISO
    ns71plan::PlanInput in;
    ns71plan::PlanResult plan;      // the plan the frames come from (astro: Google's plan on this device's limits)
    std::vector<LowLightPlannedFrame> frames;
    double astro_total_planned_s = 0;   // astro: the total exposure Google's tripod TET model wants with no per-frame cap
    ns71plan::PlanResult plan_uncapped; // astro: the same plan with no per-frame exposure cap
};
// Low Light: frames of the plan, each clamped to the device (exposure into [min, max]; where the exposure is
// capped the rest of the TET goes into the ISO, then capped too). Astrophotography deviation (as the 8.4 path): plan L
// = Google's plan with this camera's longest exposure as StaticMetadata's exposure range (per-frame exposure e, gain
// g), plan U = the same with no exposure cap (total exposure T); capture n = max(frames of L, ceil(T / e)) frames of
// (e, g), at most floor(astro budget / e).
bool lowlight71_plan_from_metering(const std::string& lib_path, const LowLightMetering& meter,
                                   const LowLightPlanRequest& req, const LowLightDevice& dev, LowLight71Plan& out);
bool lowlight71_plan_shot(const std::string& lib_path, const LowLightFrame& metering_frame, const LowLightPlanRequest& req,
                          const LowLightDevice& dev, LowLight71Plan& out);

} // namespace hhsr
