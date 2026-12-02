// GCam 6.3.017 FINISHING (SABRE merged image -> finished JPEG), our bit-exact reproduction
// (scratchpad/gcam63_finish_repro, gfinish.exe) ported to the app: Metal compute on iOS, the same kernel source
// run on the CPU elsewhere / as fallback. Entry point for the GCam 6.3 SABRE engine when JPEG output is selected.
// See core/gcam63/finish/README.md.
#pragma once
#include <cstdint>
#include <string>
#include <vector>

// The base frame's DNG metadata (and SABRE's merge conventions) -- everything the parameter generation needs.
struct Gcam63FinishMeta {
    // crop of the merged buffer handed to finishing (GCam's FinishRaw input); x1 = y1 = 0: the whole buffer
    int crop_x0 = 0, crop_y0 = 0, crop_x1 = 0, crop_y1 = 0;
    // merged buffer range (SABRE output): black / white level of the merged values
    float merged_black = 1024.f, merged_white = 16383.f;
    // white balance: AsShotNeutral (camera RGB); WB gains = 1 / neutral normalised to G = 1 unless wb_gains[] set
    float as_shot_neutral[3] = {0.f, 0.f, 0.f};
    float wb_gains[3] = {0.f, 0.f, 0.f};       // optional override (GCam FinishRawParams WB gains)
    // DNG colour: ColorMatrix1/2 (XYZ -> camera, row-major), ForwardMatrix1/2, calibration illuminants
    float color_matrix1[9] = {0}, color_matrix2[9] = {0};
    float forward_matrix1[9] = {0}, forward_matrix2[9] = {0};
    int calibration_illuminant1 = 0, calibration_illuminant2 = 0;
    // DNG NoiseProfile (S, O) pairs per CFA channel or one pair; count = number of doubles (2 or 2 * channels)
    double noise_profile[8] = {0};
    int noise_profile_count = 0;
    float iso = 0.f;                    // ISO of the base frame
    float exposure_time_s = 0.f;        // exposure time of the base frame
    float black_level[4] = {0};         // base DNG black / white (raw domain, before SABRE's normalisation)
    float white_level = 0.f;
    float baseline_exposure = 0.f;
    float mean_signal_level = 0.f;      // GCam MeasureMeanSignalLevelNormalized of the base frame, if known
    // AE net gain (GCam FinishRawParams+0x678). <= 0: not known -> the parameter generator decides (TODO stub).
    float net_gain = 0.f;
    int jpeg_quality = 95;
    // DEVELOPMENT override: a parameter directory in gcam63_finish_repro's export_params.py format (scalars.txt +
    // .npy tables, as GCam computed them). When set, it replaces the parameter generator (bit-exact tests).
    std::string params_dir;
};

struct Gcam63FinishStats {
    bool used_gpu = false;
    std::string backend_note;           // why the CPU path was taken, if it was
    size_t peak_bytes = 0;              // peak of the port's own buffers (device + host tables), excl. merged input
    double ms_total = 0.0;
};

// merged_rgb: SABRE's merged image, interleaved RGB uint16 (row-major, w x h, stride 3 * w), values in
// [merged_black, merged_white]. lib_path: the bundled libgcam_jni.so (6.3.017, md5-checked).
// final_w / final_h: 0 or the crop size = no zoom (app 2x: 48 MP finishing); 2 x crop = RAISR 2x (app 1x: 12 MP
// merge -> 8064 x 6048 JPEG). Returns false with err on failure (no JPEG). Thread-compatible (one call at a time
// per process is the expected use; the library constants are cached).
bool gcam63_finish_to_jpeg(const uint16_t* merged_rgb, int w, int h, const Gcam63FinishMeta& meta, const char* lib_path,
                           int final_w, int final_h, std::vector<uint8_t>& jpeg_out, std::string& err,
                           Gcam63FinishStats* stats = nullptr);

// Same, choosing the backend explicitly (tests): backend 0 = auto (Metal, CPU fallback), 1 = CPU only.
bool gcam63_finish_to_jpeg_ex(const uint16_t* merged_rgb, int w, int h, const Gcam63FinishMeta& meta,
                              const char* lib_path, int final_w, int final_h, int backend,
                              std::vector<uint8_t>& jpeg_out, std::string& err, Gcam63FinishStats* stats);
