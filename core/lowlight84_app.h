#pragma once
//
// Low Light mode (Settings > Low Light): Google Camera 8.4.167's whole Low Light shot on this app's frames, our
// clean-room reproduction of every stage, the same chain and order as the reference program lowlight84.exe
// (C:/Users/valen/rcam84_repro/night/ns, ns84.cpp):
//
//   shot planner (core/rcam84/night/ns84_plan: Shot::BuildPayloadBurstSpec, ux_mode 4) on the metering frame's
//     Low Light AE (night84 AWB + FinishImage AE, as lowlight84 --plan-from-dng)        -> lowlight84_plan_shot
//   capture (the app: bracketed RAW with lens stabilisation, one entry per planned frame)
//   frame selection with the Low Light MFM gate (select84, ux_mode 4)
//   ChooseWbGains: RCam's FFCC AWB on the base frame (night84_awb)
//   hot pixels: detection on the base frame (+ the burst detector for frames > 350 ms), suppression in every frame
//     (core/rcam84/night/n84_hotpix)
//   MergeRaw: the shot's AwbInfo in every frame's metadata, RCam 8.4 MFM (core/rcam84/mfm engine: Metal on the
//     phone, the msl_shim on the PC); fewer than 6 valid frames: RCam would use merge method 2 (HDR+ spatial merge, not
//     reproduced) -> MFM anyway, logged (as lowlight84.exe)
//   Low Light finishing (core/rcam84/finish n84_*: night AE, HDR ratio limit, FFCC colour look, tone map, sharpen,
//     JPEG)                                                                                  -> lowlight84_run_*
//
// Every Google constant / table is read at run time from the user-imported libgcastartup.so (8.4.167, md5 f5e5c600...);
// the GPU model tables are Resources/rcam84/mfm84_alu.bin (our data). Only used in Low Light mode: the normal
// pipeline never calls any of this.
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>

#include "rcam84_jpeg.h"
#include "rcam84/night/ns84_plan.h"
#include "rcam84/mfm/cpu/rawio.h"
#include "rcam84/mfm/mfm84_device.h"
#include "rcam84/mfm/mfm84_io.h"

namespace hhsr {

// One captured RAW frame (AVCapturePhoto Bayer buffer) + the DNG fields the reference reads from a DNG.
struct LowLightFrame {
    const uint16_t* raw = nullptr;
    int w = 0, h = 0;
    size_t stride = 0;              // row stride in ELEMENTS
    RcamRawMeta md;                 // exposure, ISO, AsShotNeutral, NoiseProfile, matrices, black / white, CFA
};

struct LowLightOptions {
    std::string lib_path;           // libgcastartup.so 8.4.167 (imported by the user)
    std::string alu_path;           // Resources/rcam84/mfm84_alu.bin
    int max_frames = 15;            // RCam's Low Light payload: up to 15 frames (lowlight84 --frames)
    int hot_mode = -1;              // -1 = RCam's rule from the exposure times; 0/1/2 = forced (tests)
    // outputs
    std::string dng_path;           // the merge (Adobe-layout linear DNG, levels 2112 / 16380 for 12-bit); "" = none
    std::string jpeg_path;          // the Low Light JPEG; "" = none (jpeg kept in LowLightResult::jpeg)
    std::vector<mfm84::DngTag> capture_tags;   // IFD0 tags for captured frames (DNG input: the base DNG's own)
    std::string software;           // DNG IFD0 Software (provenance)
    bool exif = true;               // add the Exif APP1 (rcam_jpeg_add_exif) to the JPEG; false = the finishing's bytes
    RcamJpegExif exif_fields;
    // the MFM device (Metal on the phone: mfm84::make_metal_device; the PC: the msl_shim device)
    std::function<std::unique_ptr<mfm84::MfmDevice84>(std::string* why)> make_device;
    std::function<void(const std::string&, float)> progress;
    bool keep_merge = false;        // keep the merged RGB (rect A, u16 x 3) in LowLightResult::merge (tests)
    // RCam's sky processing in the finishing (FinishRawParams+0xb11: SegmentSky network, DarkenSky, Sky SNR, sky
    // denoise, composite; core/rcam84/finish/n84_sky*). Astrophotography mode; Low Light keeps it off (blueline).
    bool sky = false;
    // FuzeFrame noise-reduction strength of the finishing (NOT RCam; Settings "Low Light Noise Reduction"): RCam's
    // LumaDenoise / ChromaDenoise noise variances x this (f84::ShotMeta::nr_luma / nr_chroma). 1 = RCam's own denoise
    // (exact), 0 = the denoisers off. Everything else in the chain stays exact.
    float nr_luma = 1.0f;
    float nr_chroma = 1.0f;
    // RCam 7.1.015's finishing instead of 8.4's (Settings > Low Light > Finishing "RCam 7.1", the default once the
    // 7.1 library is imported; core/rcam71_jpeg.h): the imported 7.1 libgcastartup.so, "" = the RCam 8.4 Low Light
    // finishing above. The merge and everything before it stay RCam 8.4's. 7.1 runs its sky stages in both modes
    // (`sky` is the 8.4 switch); nr_luma / nr_chroma scale its denoisers the same way (1 = 7.1's own). When 7.1 cannot run on a shot the
    // 8.4 finishing runs instead and LowLightResult::finish71_fallback says why.
    std::string lib71_path;
    // Alignment tile size of the merge (NOT RCam; Settings > Night Sight > Alignment Tile): 0 = RCam's SNR curve
    // (16 above SNR 2.7, 64 from 0.5 to 2.7, 32 below), else forced 16 / 32 / 64 (batch and streaming merge).
    int align_tile = 0;
    // Merge parameter SNR scale (NOT RCam; Settings > Night Sight > "Merge Sharpness"): RCam picks the merge kernels from
    // the base frame's SNR; x this (e.g. 4 = as for frames 16x longer). 1 = RCam's own (exact).
    float merge_snr_scale = 1.0f;
    // Hot-pixel removal (NOT RCam; Settings > Night Sight > "Hot Pixels"): 0 = RCam's (exact), 1 = off,
    // 2 = gentle: only pixels RCam's single-frame detector flags in EVERY one of the first frames (sensor defects are
    // hot in all of them, noise is not); no burst detector.
    int hot_pixels = 0;
    // TEST (lowlight84_run_dngs): the Astrophotography path (LowLightStream) on the DNGs: the first prefix_frames
    // start the stream, the others arrive one by one
    bool streaming = false;
    int prefix_frames = 8;
};

struct LowLightResult {
    bool ok = false;
    std::string why;                // failure reason
    std::string note;               // one-line summary (status / save message)
    std::string log;                // multi-line stage log (diagnostics)
    // selection (ux_mode 4)
    int base = -1;                  // input index of the base frame
    std::vector<int> order;         // input indices in merge order
    int valid_frames = 0, min_valid_frames = 0, merge_method = 0;
    bool rcam_uses_mfm = false;   // false: RCam would merge with method 2 (HDR+ spatial merge); merged with MFM
    // ChooseWbGains
    float awb_gains[4] = {1, 1, 1, 1};
    float log_scene_brightness = 0;
    // raw prep
    int hot_mode = 0, hot_kth = 2;
    size_t hot_pixels = 0, hot_burst = 0;
    // merge
    int frames_merged = 0;
    float snr = 0;
    int W = 0, H = 0;
    std::vector<uint16_t> merge;    // keep_merge: W x H x 3
    std::vector<uint8_t> preview;   // the engine's DNG preview (PW x PH x 3 sRGB)
    int PW = 0, PH = 0;
    // finishing
    bool finished71 = false;            // RCam 7.1.015's finishing made the JPEG (opt.lib71_path)
    std::string finish71_fallback;      // 7.1 requested but could not run: why (RCam 8.4's finishing ran)
    std::vector<uint8_t> jpeg;
    int out_w = 0, out_h = 0;
    double ms_select = 0, ms_awb = 0, ms_hot = 0, ms_merge = 0, ms_finish = 0;
};

// The burst from DNG files (capture order; the reference sorts its folder by name), up to opt.max_frames.
bool lowlight84_run_dngs(const std::vector<std::string>& paths, const LowLightOptions& opt, LowLightResult& res);
// The burst from captured frames (capture order). The pixels are copied; the caller may free them afterwards.
bool lowlight84_run_frames(const std::vector<LowLightFrame>& frames, const LowLightOptions& opt,
                             LowLightResult& res);

// ---------------------------------------------------------------------------------------------- Astrophotography
// The merge as the frames arrive (hundreds of frames cannot be held): the first frames of the capture (prefix, e.g. 8)
// go through RCam's stage 1 exactly as a Low Light shot (frame selection with the ux_mode 4 gate, RCam's AWB on the
// base frame, hot pixels: base frame + the burst detector over the PREFIX frames' sum -- RCam's detector sums every frame
// of the shot, which a stream cannot; the prefix list is then suppressed in every later frame), start the streaming
// MFM merge (rcam84/mfm/mfm84_stream.h) with the base frame and the kept prefix frames in RCam's merge order,
// then every later frame is merged in capture order (no per-frame selection: MFM's robustness rejects what moved).
// finish() normalises with the frames merged so far (Cancel keeps them), then the Low Light finishing (opt.sky).
// With prefix == all frames and planned_total == their count the merge equals the batch path bit for bit.
class LowLightStream {
public:
    LowLightStream();
    ~LowLightStream();
    // prefix: the first captured frames; planned_total: every frame the capture will deliver (prefix included)
    bool begin(const std::vector<LowLightFrame>& prefix, int planned_total, const LowLightOptions& opt,
               LowLightResult& res);
    bool add(const LowLightFrame& frame, std::string* why);   // the frame's pixels are copied
    bool finish(LowLightResult& res);
    int frames_merged() const;
    // the same with decoded frames (DNG tests); base_of(i, base, why): frame i's metadata + raw before suppression
    bool begin_frames(std::vector<mfm84::RawFrame>& frames, const std::vector<std::string>& files,
                      const std::function<bool(int, RcamBaseFrame&, std::string*)>& base_of, int planned_total,
                      const LowLightOptions& opt, LowLightResult& res);
    bool add_frame(mfm84::RawFrame& frame, std::string* why);

private:
    struct Impl;
    std::unique_ptr<Impl> d;
};

// ---------------------------------------------------------------------------------------------- RCam's Java side
// The tripod flag of RCam 8.4.167 (rcam84/night/astro84_java, exact vs the JVM oracle): per viewfinder frame the
// stability hysteresis (tripod [0, 0.0025] rad/s, braced; 5 frames, >= 2 s, last <= 0.5 s ago; thresholds from the
// library's PhysicalStabilityParams), the darkness gate eam.g (exposure_ms x ISO x boost > Pixel 4 rear threshold x
// 0.9) and eam.r (rear camera, Astrophotography allowed, Low Light, zoom observable >= 1 with a 3 s hold-off; frozen
// during a capture). Inputs the app supplies: the gyro speed of the frame (RCam computes it natively; here CoreMotion),
// the viewfinder exposure / ISO (boost 100 = none on iOS), the zoom factor as the observable o.
class AstroJava {
public:
    bool init(const std::string& lib_path, std::string* why);   // stability constants (library), Pixel 4 config
    bool ready() const { return ok_; }
    struct Frame {
        int64_t t_ns = 0;          // frame time (monotonic)
        float gyro_rad_s = 0;      // gyro speed of the frame
        int64_t exposure_ns = 0;
        int iso = 0;
        int boost = 100;           // POST_RAW_SENSITIVITY_BOOST (100 = x1)
        bool front = false;
        float zoom = 1.0f;         // eam.o (taken as the zoom ratio)
        bool lowlight = true;   // ecb LONG_EXPOSURE (the lambda only runs in Low Light)
        bool astro_allowed = true; // pref_camera_astro
    };
    struct State { bool tripod = false, braced = false, dark = false, tripod_detector = false, braced_detector = false; };
    State frame(const Frame& f);          // gzx lambda + eam.g (no-op while frozen)
    void freeze(bool frozen);             // eam.k (a capture)
    void reset();                         // gzy.d (detectors) - camera / mode change
    bool tripod() const;                  // eam.m(): the flag the shutter reads
    float tripod_speed() const, braced_speed() const, max_handheld_ms() const;
private:
    bool ok_ = false;
    float tri_ = 0, br_ = 0, mh_ = 0, thr_rear_ = 0, thr_front_ = 0;
    struct Impl;
    std::shared_ptr<Impl> d_;
};

// ---------------------------------------------------------------------------------------------- metering + planner
// RCam's viewfinder AE results are not available here; like lowlight84 --plan-from-dng, the metering input is our exact
// Low Light AE (night84 AWB + FinishImage's ComputeAeResults, ux_mode 4) on one RAW frame: final short / long TET in
// ms AT THAT FRAME'S ISO (the finishing treats the frame's ISO as the base sensitivity).
struct LowLightMetering {
    float short_tet = 0, long_tet = 0;   // ms at the metering frame's ISO
    float exposure_ms = 0;               // the metering frame's own exposure
    int iso = 0;                         // and ISO
    float log_scene_brightness = 0, hdr_ratio = 0, net_gain = 0;
};
bool lowlight84_meter(const std::string& lib_path, const RcamBaseFrame& frame, LowLightMetering& m, std::string* why);

// The planner itself (ns84plan::plan with the library's tuning): the unit-tested entry point (== lowlight84 --plan).
// device: the GetTuning module of the planner values ("blueline" = Low Light, "flame" = Astrophotography);
// max_exp_override_ms > 0: Tuning+0x150 (the per-frame exposure limit) replaced (the Astrophotography deviation).
bool lowlight84_plan(const std::string& lib_path, const ns84plan::PlanInput& in, ns84plan::PlanResult& out,
                       std::string* why, float max_exp_override_ms = 0.0f, const std::string& device = "blueline");

// The device side of a plan.
struct LowLightDevice {
    double min_exposure_s = 0, max_exposure_s = 0;   // AVCaptureDevice.activeFormat min / maxExposureDuration
    float min_iso = 0, max_iso = 0;                  // activeFormat minISO / maxISO
    float focal_px = 0;                              // focal length in pixels of the 4032-wide raw (motion conversion)
};
struct LowLightPlanRequest {
    float gyro_rad_s = -1;          // mean angular speed over the last ~0.5 s (CoreMotion); < 0 = unknown (no motion input)
    bool tripod_override = false;   // force the tripod schedule (tests)
    float night_factor = -1;        // LiveHdr night_factor: no viewfinder HDR+ here -> -1 (RCam's base capture time)
    int max_frames = -1;            // BuildPayloadBurstSpecOptions max frame count (-1 = RCam's keep count)
    // Astrophotography: the shot RCam 8.4.167 takes when its Java side has set the tripod flag (astro84_java, exact):
    // ShotParams / options of ebi.G / ebi.j for the Pixel 4 (device_is_on_tripod 1, shasta off, max_frame_count 15,
    // tripod_max_total_capture_time +inf - no face tracking in this app -, motion_ef 1, recompute_ae 1, optimize_sky 1),
    // the planner with the Pixel 4 ("flame") tuning. Then the ONE deviation (the user's choice): RCam caps every frame
    // at Tuning+0x150 = 333 ms; here frames are as long as this camera allows and the total exposure is what Google's
    // tripod TET model wants without the cap, taken as more frames (astro_budget_ms at most). Rule: see
    // lowlight84_plan_from_metering.
    bool astro = false;
    std::string astro_device = "flame";       // planner tuning (GetTuning module) for astro shots
    float astro_budget_ms = 240000.0f;        // the deviation's capture budget (4 minutes)
    float astro_uncapped_ms = 99999.0f;       // "no cap": the tripod TET model's last waypoint exposure
    float astro_max_handheld_ms = 6000.0f;    // PhysicalStabilityParams max handheld (AstroJava::max_handheld_ms)
};
struct LowLightPlannedFrame {
    double exposure_s = 0;          // what the app requests (clamped to the device)
    float iso = 0;
    float plan_exposure_ms = 0, plan_gain = 0;   // RCam's BurstSpec entry (gain relative to the device's min ISO)
    bool clamped = false;
};
struct LowLightPlan {
    bool ok = false;
    std::string why, note;
    LowLightMetering meter;
    bool tripod = false;
    float motion_input = -1;        // LiveHdr filtered_motion_speed (pix/ms at the 64 x 48 metering resolution)
    float tet_scale = 1;            // metering ISO / device min ISO (TET at the metering ISO -> TET at gain 1)
    ns84plan::PlanInput in;
    ns84plan::PlanResult plan;
    std::vector<LowLightPlannedFrame> frames;
    double astro_total_planned_s = 0;   // astro: the total exposure Google's TET model wants without the cap
    ns84plan::PlanResult plan_google;   // astro: Google's exact plan (15 x <= 333 ms on the flame tuning)
    ns84plan::PlanResult plan_lifted;   // astro: the same with Tuning+0x150 = this camera's longest exposure
    ns84plan::PlanResult plan_uncapped; // astro: the same with no per-frame cap (the total it wants)
};
bool lowlight84_plan_shot(const std::string& lib_path, const RcamBaseFrame& metering_frame,
                            const LowLightPlanRequest& req, const LowLightDevice& dev, LowLightPlan& out);
// the same from given metering values (tests). Astrophotography device rule (the deviation): plan L = Google's plan
// with Tuning+0x150 = the device's longest exposure (per-frame exposure e and gain g), plan U = with no per-frame cap
// (T = its total exposure, 15 frames); capture n = max(frames of L, ceil(T / e)) frames of (e, g), at most
// floor(astro budget / e).
bool lowlight84_plan_from_metering(const std::string& lib_path, const LowLightMetering& meter,
                                     const LowLightPlanRequest& req, const LowLightDevice& dev, LowLightPlan& out);

} // namespace hhsr
