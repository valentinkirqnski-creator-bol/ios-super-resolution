// COPIED unchanged from C:/Users/valen/gcam84_repro/night/astro/src/astro84_java.h (2026-12-09 21:1x; bit-exact vs Google / the JVM oracle) for
// the app's Night Sight / Astrophotography mode (core/nightsight84_app.h).
// astro84_java.h - GCam 8.4.167 JAVA-side Night Sight / astrophotography decisions (classes.dex of the 8.4.167 APK),
// clean-room reproduction.  What the app computes before it calls the native planner (Gcam_BuildPayloadBurstSpec):
//
//   per viewfinder frame (gzy "StabilityProcessing" lambda gzx, Night Sight only):
//     gyro speed (ViewfinderResults.gyro_speed_rad_per_sec, computed natively by Gcam from the gyro samples)
//       -> two hysteresis detectors hnl:  m = [0, tripod_speed], l = [tripod_speed, braced_speed * 1.6]
//          (in range for 5 consecutive frames AND >= 2 s since the streak began AND last in-range <= 0.5 s ago)
//       -> eam.g: darkness gate  exposure_ms * ISO * post_raw_boost > total_exposure_threshold * 0.9
//       -> eam.r: tripod flag h (rear camera only, astro pref not OFF, cuttle.extended, Night Sight mode,
//                 float observable o >= 1.0 else h = false and a 3 s hold-off)
//   at the shutter (ebi.G "nightSight" block, ebi.j BuildPayloadBurstSpecOptions):
//     ShotParams: motion_ef_enabled = 1, tripod_max_total_capture_time_ms = max_handheld (6000 ms), and when
//       cuttle.extended && h && LENS_FACING == BACK: device_is_on_tripod = 1, shasta_enabled = 0,
//       tripod_max_total_capture_time_ms = +inf (or 15000 + tripod_max_exposure_time_ms 1000 when a face has been
//       tracked >= 1 s), psaf_frame_count = ddm.c (Pixel 4: 2), optimize_sky = camera.cuttle.sky
//     Options: max_frame_count = camera.cuttle.max_burst_size (15), max_exposure_time_ms = camera.cuttle.max_exp_ms
//       (unset on Pixel 4), recompute_ae = tripod ? true : gcam.metering.recompute_ae, include_ultra_short = 0
//   -> ns84plan::plan (Google's BuildPayloadBurstSpec, reproduced in night/ns) -> the frame requests, which the app
//      hands to camera2 unchanged (pkr.u).  8.4.167 has no Java path that requests longer frames: astro frames are
//      capped by Tuning+0x150 inside the library (333 ms Pixel 4, 200 ms Pixel 3).
//
// Where GCam runs it: Java, CPU, per viewfinder frame (a few compares) and once per shot.  All state machines here
// are plain structs; every clock read of the Java code (SystemClock.elapsedRealtimeNanos) is an explicit input.
//
// Constants: the stability thresholds / max handheld time are read from libgcastartup.so (Tuning ctor data via
// the JNI accessors' offsets); the Java literals (5 frames, 2 s, 0.5 s, x1.6, x0.9, 1e-6, 3 s, 1 s, 15000, 1000) are
// bytecode constants of classes.dex (listed in kJava with their method); device phenotype values are inputs
// (DeviceConfig, pixel4() preset = et.H "2H19" over dep defaults).
#pragma once
#include <cstdint>
#include <string>
#include <vector>

namespace astro84 {

// Java bytecode literals (classes.dex, 8.4.167)
struct JavaConsts {
    static constexpr int hnl_max_count = 5;                    // hnl.a: min(f + 1, 5); hnl.c: f >= 5
    static constexpr int64_t hnl_min_ns = 2000000000LL;        // gzy.b = Duration.ofSeconds(2)
    static constexpr int64_t hnl_recent_ns = 500000000LL;      // gzy.c = Duration.ofMillis(500)
    static constexpr float braced_scale = 1.6f;                // gzy lambda gzx (0x3fcccccd)
    static constexpr float exp_scale = 1.0e-6f;                // eam.g (0x358637bd)
    static constexpr float thr_scale = 0.9f;                   // eam.g (0x3f666666)
    static constexpr float o_min = 1.0f;                       // eam.r (0x3f800000)
    static constexpr int64_t holdoff_s = 3;                    // eam.r (TimeUnit.NANOSECONDS.toSeconds(..) >= 3)
    static constexpr int64_t face_ns = 1000000000LL;           // ebd.a = TimeUnit.SECONDS.toNanos(1)
    static constexpr float face_total_ms = 15000.0f;           // ebi.G (0x466a6000)
    static constexpr float face_max_exp_ms = 1000.0f;          // ebi.G (0x447a0000)
    static constexpr float shasta_zsl_min_total_ms = 66.666664f; // ebi.j
    static constexpr int64_t yuv_drop_ns = 100000000LL;        // gzy.a: frames > 100 ms skip the YUV path (log only)
    static constexpr int64_t extended_ms = 6000;               // gzp: TimeUnit.SECONDS.toMillis(6)
};

// java.lang.Float.compare (NaN largest, -0.0 < 0.0) and android.util.Range<Float>.contains
int java_float_compare(float a, float b);
bool java_range_contains(float lo, float hi, float v);

// hnl: hysteresis detector (Range, Duration b = 2 s, Duration c = 0.5 s)
struct Hysteresis {
    float lo = 0, hi = 0;
    int64_t d = -1, e = -1;    // streak start time, last in-range time
    int f = 0;                 // in-range count (saturates at 5)
    void add(float v, int64_t t);          // hnl.a
    void reset();                          // hnl.b
    bool active(int64_t t) const;          // hnl.c
};

// lens facing (lwd: FRONT = lwd.a, BACK, EXTERNAL)
enum class Facing { FRONT = 0, BACK = 1, EXTERNAL = 2 };

// Thresholds from Tuning+0x174 (PhysicalStabilityParams)
struct Stability {
    float tripod_speed = 0;            // thresholds +4 (Tuning+0x178), 0.0025 rad/s
    float braced_speed = 0;            // thresholds +8 (Tuning+0x17c), 0.005 rad/s
    float max_handheld_ms = 0;         // params +0x10 (Tuning+0x184), 6000 ms
};
bool load_stability(const std::string& lib_path, Stability& s, std::string& err);

// device phenotype / settings the Java logic reads
struct DeviceConfig {
    bool cuttle_extended = true;               // camera.cuttle.extended (ddm.A; ead.g)
    float thr_rear = 0, thr_front = 0;         // total_exposure_threshold_rear / _front (ddq.c / ddq.b)
    int max_burst_size = 15;                   // camera.cuttle.max_burst_size (ddm.i)
    bool has_max_exp = false; float max_exp_ms = 0;   // camera.cuttle.max_exp_ms (ddm.C)
    bool recompute_ae = true;                  // gcam.metering.recompute_ae (ddm.as)
    bool has_psaf = true; int psaf_frame_count = 2;  // ddm.c
    bool shasta_psl = false;                   // camera.shasta_psl (ddm.K): ShotParams.shasta_enabled in Night Sight
    bool shasta_regular = false, shasta_portrait = false;   // ddm.L / ddx.C (other modes)
    bool sabre_allowed = false, spatial_rgb = false, sabre_unzoomed_tele = false, sabre_unzoomed_ns = false; // O P R S
    bool wiener_force = false;                 // camera.wiener_force (ddm.Q): merge_method_override = 0
    bool cuttle_sky = true;                    // camera.cuttle.sky (ddm.B): ShotParams.optimize_sky (every shot)
};
DeviceConfig pixel4();     // et.H ("2H19", flame / coral) over dep defaults

// gzy stability lambda (gzx): detector creation on first frame, then per-frame update
struct StabilityTracker {
    bool has_l = false, has_m = false;
    Hysteresis l, m;           // l: braced detector, m: tripod detector
    void reset();              // gzy.d(): l.b(), m.b()  (detectors kept)
    struct Out { bool tripod = false, braced = false; };
    Out step(float tripod_speed, float braced_speed, float gyro, int64_t t_add, int64_t t_eval);
};

// eam: tripod state
struct TripodState {
    bool h = false, i = false;     // tripod (m()), tripod-at-shutter (n())
    int64_t j = -1;                // hold-off start
    bool frozen = false;           // eam.r field (eam.k): viewfinder updates ignored
    // listener events of the last call (one registered eak listener)
    struct Ev { bool b_arg = false; bool a_h = false, a_z2 = false, a_z5 = false, a_nz4 = false; bool fired = false; };
    Ev ev;
    struct Env {                   // the other inputs eam.r reads
        bool cuttle_extended = true;   // ead.g
        int astro_pref = 1;            // pref_camera_astro (0 = off)
        bool hlv_a = false;            // hlv.a
        float o = 1.0f;                // eam.o.fA()
        int64_t now = 0;               // SystemClock.elapsedRealtimeNanos() inside r
    };
    void r(const Env& env, bool z, bool z2, Facing facing, bool z3, bool z4);
    // eam.g (viewfinder frame metadata); returns false when frozen (no call)
    bool g(const Env& env, int64_t exposure_ns, int iso, int boost, float threshold, bool tripod, bool braced,
           Facing facing, bool long_exposure);
    // eam.f (gzp after BuildPayloadBurstSpec): total capture time estimate > 6 s
    void f(const Env& env, bool z, Facing facing, bool long_exposure, bool z4) { r(env, z, false, facing, long_exposure, z4); }
};
bool dark_enough(int64_t exposure_ns, int iso, int boost, float threshold);   // eam.g gate

// ebd: per-face tracked time (gnq: faces + frame delta)
struct FaceTracker {
    std::vector<std::pair<int, int64_t>> t;    // face id -> accumulated ns
    void frame(const std::vector<int>& ids, int64_t dt_ns);
    bool any_tracked_1s() const;
};

// ebi.G (the fields the planner reads) + ebi.j
struct ShotInput {
    int mode = 2;                  // ecb ordinal: 0 REGULAR, 1 PORTRAIT, 2 LONG_EXPOSURE (Night Sight)
    bool tripod_h = false;         // eam.m() at startShotCapture
    int lens_facing = 1;           // CameraCharacteristics.LENS_FACING (0 front, 1 back, 2 external)
    bool downsample_z4 = false;    // G's z4 (false on the HdrPlus capture path)
    bool face_tracked_1s = false;  // ebd: any face tracked >= 1 s
    float zoom = 1.0f;             // ebi.I (allow_sabre: >= 1.2)
    int sensor_type = 0;           // StaticMetadata.b() (== 4: sabre_unzoomed_tele)
    float max_handheld_ms = 6000;  // PhysicalStabilityParams.max_handheld_shot_capture_time_ms
};
struct ShotOut {
    bool motion_ef_enabled = false;
    bool set_total = false; float tripod_max_total_ms = 0;
    bool device_on_tripod = false;
    bool set_tripod_max_exp = false; float tripod_max_exposure_ms = 0;   // read nowhere in the library
    bool downsample_by_2 = false;
    bool shasta_enabled = false;
    bool allow_sabre = false, allow_spatial_rgb = false;
    bool set_override0 = false;
    bool set_psaf = false; int psaf_frame_count = 0;
    bool optimize_sky = false;     // "finalize": camera.cuttle.sky
    // options (ebi.j, payload call: shasta_zsl = false, recompute flag = tripod ? true : null)
    bool recompute_ae = false;
    int max_frame_count = -1;
    bool set_max_exp = false; float max_exp_ms = 0;
};
ShotOut build_shot(const DeviceConfig& dc, const ShotInput& in);

}  // namespace astro84
