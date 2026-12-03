// GCam 6.3.017 FINISHING (SABRE merged image -> finished JPEG), our bit-exact reproduction
// (scratchpad/gcam63_finish_repro, gfinish.exe) ported to the app: Metal compute on iOS, the same kernel source
// run on the CPU elsewhere / as fallback. Entry point for the GCam 6.3 SABRE engine when JPEG output is selected.
// Every per-shot parameter (AE, tone / weight curves, haze, constant tables, gains, noise) is generated from the
// base frame + its DNG metadata + the library (gen/, port of the reference's generators). See README.md.
#pragma once
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

// The base frame's Bayer raw for the AE (GCam FrameMetadata raw view; the reference: DNG frame 0 = the first file
// by name, raw_image_visible, cropped to the SABRE rect A -- the app's 1x / full2x modes: the whole frame).
// Not owned. Only read during gcam63_finish_compute_ae / gcam63_finish_to_jpeg.
struct Gcam63FinishBaseRaw {
    const uint16_t* data = nullptr;
    int w = 0, h = 0;
    ptrdiff_t row_stride = 0;           // in elements (>= w)
};

// FinishImage's AE results (FinishRawParams +0x628, +0x678 net gain, +0x67c HDR ratio), from
// gcam63_finish_compute_ae. Computed BEFORE the SABRE engine frees the raw frames, carried in the meta.
struct Gcam63FinishAe {
    bool valid = false;
    float x628 = 0.f, net_gain = 0.f, hdr_ratio = 0.f, short_tet = 0.f, long_tet = 0.f;
    std::string note;                   // why it is invalid (AE rejected the input, no raw, ...)
};

// The base frame's DNG metadata (and SABRE's merge conventions) -- everything the parameter generation needs.
struct Gcam63FinishMeta {
    // crop of the merged buffer handed to finishing (GCam's FinishRaw input); x1 = y1 = 0: the whole buffer.
    // GCam's finishing never reads outside this crop (README "Crop"), so passing the rect-A image with the whole
    // buffer as the crop is exact.
    int crop_x0 = 0, crop_y0 = 0, crop_x1 = 0, crop_y1 = 0;
    // merged buffer range (SABRE output): black / white level of the merged values
    float merged_black = 1024.f, merged_white = 16383.f;
    // white balance: AsShotNeutral (camera RGB, num/den in double); finishing WB gains = (float)(1 / neutral)
    double as_shot_neutral[3] = {0.0, 0.0, 0.0};
    float wb_gains[3] = {0.f, 0.f, 0.f};       // optional override of the finishing WB gains (0 = from the neutral)
    // DNG colour: ColorMatrix1/2 (XYZ -> camera, row-major, num/den in double), ForwardMatrix1/2, illuminants.
    // The generator uses ColorMatrix2 (ColorMatrix1 when ColorMatrix2 is all zero), as GCam's harness does.
    double color_matrix1[9] = {0}, color_matrix2[9] = {0};
    double forward_matrix1[9] = {0}, forward_matrix2[9] = {0};
    int calibration_illuminant1 = 0, calibration_illuminant2 = 0;
    // DNG NoiseProfile (S, O) pairs per CFA channel or one pair; count = number of doubles (2 or 2 * channels)
    double noise_profile[8] = {0};
    int noise_profile_count = 0;
    float iso = 0.f;                    // ISO of the base frame (not used by GCam's FinishImage AE: analog gain 1)
    double exposure_time_s = 0.0;       // EXIF ExposureTime of the base frame (num/den in double)
    float black_level[4] = {0};         // base DNG black level per CFA position (row-major 2x2), raw domain
    float white_level = 0.f;            // base DNG white level, raw domain
    int bayer = 0;                      // CFA of the base raw: 1 RGGB, 2 BGGR, 3 GRBG, 4 GBRG (0: unknown)
    float baseline_exposure = 0.f;
    float mean_signal_level = 0.f;      // GCam MeasureMeanSignalLevelNormalized of the base frame, if known
    // the base frame raw (optional): used by gcam63_finish_to_jpeg to run the AE when `ae` is not valid
    Gcam63FinishBaseRaw base_raw;
    // the AE, precomputed by gcam63_finish_compute_ae (preferred: the SABRE engine frees the raw frames)
    Gcam63FinishAe ae;
    // DEVELOPMENT: forces the AE net gain (> 0) and skips the AE (the HDR ratio then falls back too). 0 = GCam's AE.
    float net_gain = 0.f;
    int jpeg_quality = 95;
    // DEVELOPMENT override: a parameter directory in gcam63_finish_repro's export_params.py format (scalars.txt +
    // .npy tables, as GCam computed them). When set, it replaces the parameter generator (bit-exact tests).
    std::string params_dir;
};

struct Gcam63FinishStats {
    bool used_gpu = false;
    std::string backend_note;           // why the CPU path was taken, if it was
    std::string params_note;            // parameter provenance ("generated" / "STUB fallback: why" / "dir:...")
    size_t peak_bytes = 0;              // peak of the port's own buffers (device + host tables), excl. merged input
    size_t max_buffer = 0;              // the largest single device buffer
    double ms_total = 0.0;
    double ms_params = 0.0;             // parameter generation (incl. the library read)
    // Empty-output guard: after the GPU run the final RGB is checked (all zero, or a 64-row stripe of exact zeros
    // where the merged input has signal). If it fires, the whole finishing is re-run on the CPU device (the same
    // kernel source, bit-identical by construction) and cpu_fallback is set; if the CPU result is empty too, the
    // call fails.
    bool guard_fired = false;
    bool cpu_fallback = false;
    // Diagnostics (plain text, a few KB): device info / limits, per-stage statistics (min / max / mean / zeros) of
    // each stage's main output, buffer sizes, the guard's verdict, and the same for the CPU re-run if there was one.
    std::string diag;
};

// FinishImage's AE on the base frame (meta.base_raw + meta's DNG fields), bit-exact port of GCam's
// ComputeAeResults. Call it while the base raw is still available (before the SABRE engine frees the frames) and
// store the result in meta.ae. Returns false (ae.valid = false, ae.note) if GCam's AE would reject the input; the
// finishing then uses its marked STUB fallback for the AE values. lib_path: libgcam_jni.so 6.3.017 (md5-checked).
bool gcam63_finish_compute_ae(const Gcam63FinishMeta& meta, const char* lib_path, Gcam63FinishAe& ae, std::string& err);

// merged_rgb: SABRE's merged image, interleaved RGB uint16 (row-major, w x h, stride 3 * w), values in
// [merged_black, merged_white]. lib_path: the bundled libgcam_jni.so (6.3.017, md5-checked).
// final_w / final_h: 0 or the crop size = no zoom (app 2x: 48 MP finishing); 2 x crop = RAISR 2x (app 1x: 12 MP
// merge -> 8064 x 6048 JPEG). Returns false with err on failure (no JPEG). Thread-compatible (one call at a time
// per process is the expected use; the library constants are cached).
bool gcam63_finish_to_jpeg(const uint16_t* merged_rgb, int w, int h, const Gcam63FinishMeta& meta, const char* lib_path,
                           int final_w, int final_h, std::vector<uint8_t>& jpeg_out, std::string& err,
                           Gcam63FinishStats* stats = nullptr);

// Same, choosing the backend explicitly (tests): backend 0 = auto (Metal, CPU fallback: when Metal is unavailable,
// or when its output fails the empty-output guard), 1 = CPU only.
bool gcam63_finish_to_jpeg_ex(const uint16_t* merged_rgb, int w, int h, const Gcam63FinishMeta& meta,
                              const char* lib_path, int final_w, int final_h, int backend,
                              std::vector<uint8_t>& jpeg_out, std::string& err, Gcam63FinishStats* stats);
