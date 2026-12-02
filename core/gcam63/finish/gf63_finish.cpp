// Entry point of the GCam 6.3.017 finishing port -- see gf63_finish.h and README.md.
#include "gf63_finish.h"

#include <chrono>
#include <memory>

#include "gf63_dev.h"
#include "gf63_lib.h"
#include "gf63_params.h"
#include "gf63_pipeline.h"

bool gcam63_finish_to_jpeg_ex(const uint16_t* merged_rgb, int w, int h, const Gcam63FinishMeta& meta,
                              const char* lib_path, int final_w, int final_h, int backend,
                              std::vector<uint8_t>& jpeg_out, std::string& err, Gcam63FinishStats* stats) {
    const auto t0 = std::chrono::steady_clock::now();
    jpeg_out.clear();
    if (!merged_rgb || w <= 0 || h <= 0 || !lib_path) { err = "bad arguments"; return false; }
    const Gf63LibConsts* K = gf63_lib_consts(lib_path, err);
    if (!K) return false;
    Gf63Params P;
    const auto tp = std::chrono::steady_clock::now();
    if (!meta.params_dir.empty()) {
        if (!gf63_params_load_dir(meta.params_dir, *K, P, err)) return false;
        if (final_w > 0 && final_h > 0) { P.final_w = final_w; P.final_h = final_h; }
        if (meta.crop_x1 > 0 && meta.crop_y1 > 0) {   // the caller's crop replaces the directory's (same size)
            if (meta.crop_x1 - meta.crop_x0 != P.crop_x1 - P.crop_x0 || meta.crop_y1 - meta.crop_y0 != P.crop_y1 - P.crop_y0) {
                err = "meta crop size differs from the parameter directory's";
                return false;
            }
            P.crop_x0 = meta.crop_x0; P.crop_y0 = meta.crop_y0; P.crop_x1 = meta.crop_x1; P.crop_y1 = meta.crop_y1;
        }
    } else if (!gf63_params_generate(meta, *K, lib_path, w, h, final_w, final_h, P, err, merged_rgb)) {
        return false;
    }
    const double ms_params = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tp).count();
    std::unique_ptr<Gf63Dev> dev;
    std::string note;
#if defined(__APPLE__)
    if (backend == 0) {
        dev.reset(gf63_metal_dev_create(note));
        if (!dev) note = "Metal unavailable (" + note + "), CPU path";
    }
#else
    (void)backend;
    note = "no Metal on this platform, CPU path";
#endif
    const bool gpu = (bool)dev;
    if (!dev) dev.reset(gf63_cpu_dev_create());
    int ow = 0, oh = 0;
    bool ok = gf63_pipeline_run(*dev, merged_rgb, w, h, P, *K, jpeg_out, &ow, &oh, err);
    if (stats) {
        stats->used_gpu = gpu;
        stats->backend_note = note;
        stats->peak_bytes = dev->peak_bytes;
        stats->params_note = P.source;
        stats->ms_params = ms_params;
        stats->ms_total = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    }
    return ok;
}

bool gcam63_finish_to_jpeg(const uint16_t* merged_rgb, int w, int h, const Gcam63FinishMeta& meta, const char* lib_path,
                           int final_w, int final_h, std::vector<uint8_t>& jpeg_out, std::string& err,
                           Gcam63FinishStats* stats) {
    return gcam63_finish_to_jpeg_ex(merged_rgb, w, h, meta, lib_path, final_w, final_h, 0, jpeg_out, err, stats);
}
