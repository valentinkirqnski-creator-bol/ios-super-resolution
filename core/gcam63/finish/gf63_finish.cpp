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
    if (!meta.params_dir.empty()) {
        if (!gf63_params_load_dir(meta.params_dir, *K, P, err)) return false;
        if (final_w > 0 && final_h > 0) { P.final_w = final_w; P.final_h = final_h; }
    } else if (!gf63_params_generate(meta, *K, w, h, final_w, final_h, P, err, merged_rgb)) {
        return false;
    }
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
        stats->ms_total = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    }
    return ok;
}

bool gcam63_finish_to_jpeg(const uint16_t* merged_rgb, int w, int h, const Gcam63FinishMeta& meta, const char* lib_path,
                           int final_w, int final_h, std::vector<uint8_t>& jpeg_out, std::string& err,
                           Gcam63FinishStats* stats) {
    return gcam63_finish_to_jpeg_ex(merged_rgb, w, h, meta, lib_path, final_w, final_h, 0, jpeg_out, err, stats);
}
