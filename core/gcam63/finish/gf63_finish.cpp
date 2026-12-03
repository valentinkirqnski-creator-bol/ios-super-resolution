// Entry point of the GCam 6.3.017 finishing port -- see gf63_finish.h and README.md.
#include "gf63_finish.h"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <memory>

#include "gf63_dev.h"
#include "gf63_lib.h"
#include "gf63_params.h"
#include "gf63_pipeline.h"

Gf63Dev* (*gf63_test_primary_dev)(std::string& why) = nullptr;

namespace {

// The merged input's signal (crop region), per crop row: mean of (v - black) / (white - black) over every 4th pixel
// (all three channels). Used by the empty-output guard: an all-zero output stripe is only accepted where the input
// is dark too.
struct InputProfile {
    std::vector<float> row;   // per crop row
    double mean = 0.0;
};
InputProfile profile_input(const uint16_t* m, int mw, const Gf63Params& P, float black, float white) {
    InputProfile r;
    const int W = P.crop_x1 - P.crop_x0, H = P.crop_y1 - P.crop_y0;
    if (W <= 0 || H <= 0) return r;
    r.row.assign((size_t)H, 0.f);
    const double inv = white > black ? 1.0 / ((double)white - (double)black) : 1.0;
    double tot = 0.0;
    for (int y = 0; y < H; ++y) {
        const uint16_t* p = m + ((size_t)(P.crop_y0 + y) * mw + P.crop_x0) * 3;
        double s = 0.0;
        int n = 0;
        for (int x = 0; x < W; x += 4, n += 3) s += ((double)p[3 * x] + p[3 * x + 1] + p[3 * x + 2]) - 3.0 * black;
        const double v = n ? s * inv / n : 0.0;
        r.row[(size_t)y] = (float)v;
        tot += v;
    }
    r.mean = tot / H;
    return r;
}

// min / max / mean / exact zeros of one stage output (int16 or u8 samples) + how many of its 16 equal segments are
// entirely zero (a region a kernel never wrote reads 0 on Metal: new buffers are zero-filled)
std::string stage_stats(const char* name, const void* data, size_t bytes, bool u8) {
    const size_t n = u8 ? bytes : bytes / 2;
    if (!data || n == 0) return std::string(name) + ": no data";
    long long mn = 1LL << 40, mx = -(1LL << 40), zeros = 0;
    double sum = 0.0;
    int zero_segs = 0;
    const size_t seg = (n + 15) / 16;
    for (size_t s0 = 0; s0 < n; s0 += seg) {
        const size_t s1 = std::min(n, s0 + seg);
        long long segnz = 0, segsum = 0;
        for (size_t i = s0; i < s1; ++i) {
            const int v = u8 ? (int)((const uint8_t*)data)[i] : (int)((const int16_t*)data)[i];
            if (v < mn) mn = v;
            if (v > mx) mx = v;
            if (v == 0) ++zeros; else ++segnz;
            segsum += v;
        }
        sum += (double)segsum;
        if (segnz == 0) ++zero_segs;
    }
    char b[256];
    std::snprintf(b, sizeof b, "%s %s n=%zu min=%lld max=%lld mean=%.3f zeros=%.4f%% zero-segments=%d/16", name,
                  u8 ? "u8" : "i16", n, mn, mx, sum / (double)n, 100.0 * (double)zeros / (double)n, zero_segs);
    return b;
}

// Empty-output guard: a 64-row stripe of exact zeros (all `row_elems` samples of each row) whose input rows have a mean
// signal above kStripe, or the whole buffer 0 while the input's mean signal is above kAll. Used on the final RGB (u8,
// rows = output rows, `factor` = output / input rows: 1, or 2 after RAISR) -- GCam's finishing never maps a lit region
// to exact (0, 0, 0): the AE / tone curve lift it (crushed blacks are far below kStripe) -- and on the full-resolution
// Y planes (yuv_y, luma_dn: signed, unclamped, noisy: exact zeros over whole rows only where nothing was written).
template <class T>
bool stripes_empty(const char* what, const T* d, size_t row_elems, int rows, int factor, const InputProfile& in,
                   std::string& verdict) {
    const double kStripe = 1e-2;   // ~154 DN above black of the 14-bit merge range (15359 DN)
    const double kAll = 2e-3;      // ~31 DN
    const int H = (int)in.row.size();
    if (!d || row_elems == 0 || rows <= 0 || H <= 0 || factor <= 0) { verdict = std::string(what) + ": no data"; return false; }
    const int SR = 64;
    int empty = 0, first = -1, stripes = 0;
    bool any = false;
    for (int y0 = 0; y0 < rows; y0 += SR, ++stripes) {
        const int y1 = std::min(rows, y0 + SR);
        const T* p = d + (size_t)y0 * row_elems;
        const size_t n = (size_t)(y1 - y0) * row_elems;
        bool nz = false;
        for (size_t i = 0; i < n; ++i)
            if (p[i]) { nz = true; break; }
        if (nz) { any = true; continue; }
        // input rows of this stripe (padded rows beyond the crop repeat its last row)
        const int i0 = std::min(H - 1, y0 / factor), i1 = std::min(H, std::max(i0 + 1, (y1 + factor - 1) / factor));
        double sg = 0.0;
        for (int i = i0; i < i1; ++i) sg += in.row[(size_t)i];
        if (sg / (i1 - i0) > kStripe) {
            if (first < 0) first = y0;
            ++empty;
        }
    }
    char b[256];
    const bool all = !any && in.mean > kAll;
    if (all)
        std::snprintf(b, sizeof b, "%s: EMPTY (every value is 0 while the input mean signal is %.5f)", what, in.mean);
    else if (empty > 0)
        std::snprintf(b, sizeof b, "%s: EMPTY (%d of %d 64-row stripes are all 0 although their input has signal; first at row %d)",
                      what, empty, stripes, first);
    else
        std::snprintf(b, sizeof b, "%s: ok (%d stripes)", what, stripes);
    verdict = b;
    return all || empty > 0;
}

// one complete finishing run on `dev`; diag gets the stage statistics and the guard's verdict
bool run_once(Gf63Dev& dev, const char* label, const uint16_t* merged, int mw, int mh, const Gf63Params& P,
              const Gf63LibConsts& K, const InputProfile& in, std::vector<uint8_t>& jpeg, std::string& err,
              std::string& diag, bool& empty) {
    empty = false;
    const int W = P.crop_x1 - P.crop_x0, H = P.crop_y1 - P.crop_y0;
    const int FW = P.final_w > 0 ? P.final_w : W, FH = P.final_h > 0 ? P.final_h : H;
    bool checked = false;
    std::string verdict;
    diag += std::string(label) + ":\n";
    Gf63DumpFn fn = [&](const char* name, const void* data, size_t bytes) {
        const bool u8 = !std::strcmp(name, "guided") || !std::strcmp(name, "final_rgb");
        diag += "  " + stage_stats(name, data, bytes, u8) + "\n";
        std::string v;
        bool e = false;
        if (!std::strcmp(name, "yuv_y") || !std::strcmp(name, "luma_dn")) {   // full-res Y plane, yuv_ow x yuv_oh
            if (bytes == (size_t)P.yuv_ow * P.yuv_oh * 2)
                e = stripes_empty(name, (const int16_t*)data, (size_t)P.yuv_ow, P.yuv_oh, 1, in, v);
            if (e) verdict += (verdict.empty() ? "guard: " : "; ") + v;
        } else if (!std::strcmp(name, "final_rgb")) {
            checked = true;
            if (bytes == (size_t)FW * FH * 3) e = stripes_empty("final_rgb", (const uint8_t*)data, (size_t)FW * 3, FH, FH / H, in, v);
            else v = "final size mismatch";
            verdict += (verdict.empty() ? "guard: " : "; ") + v;
        }
        if (e) empty = true;
    };
    int ow = 0, oh = 0;
    const auto t0 = std::chrono::steady_clock::now();
    const bool ok = gf63_pipeline_run(dev, merged, mw, mh, P, K, jpeg, &ow, &oh, err, &fn);
    const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    char b[256];
    std::snprintf(b, sizeof b, "  %s, %.0f ms, %dx%d, peak %.1f MB, largest buffer %.1f MB\n", ok ? "completed" : "FAILED", ms,
                  ow, oh, dev.peak_bytes / 1048576.0, dev.max_alloc / 1048576.0);
    diag += b;
    if (!ok) diag += "  error: " + err + "\n";
    if (!verdict.empty()) diag += "  " + verdict + (checked ? "" : " (no final image)") + "\n";
    const std::string inf = dev.info();
    if (!inf.empty()) diag += "  device: " + inf + "\n";
    return ok;
}

}  // namespace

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
    if (P.crop_x0 < 0 || P.crop_y0 < 0 || P.crop_x1 > w || P.crop_y1 > h || P.crop_x1 <= P.crop_x0 || P.crop_y1 <= P.crop_y0) {
        err = "finishing crop outside the merged buffer";
        return false;
    }
    const InputProfile in = profile_input(merged_rgb, w, P, meta.merged_black, meta.merged_white);
    std::string diag;
    {
        char b[320];
        std::snprintf(b, sizeof b, "finishing: merged %dx%d, crop (%d,%d)-(%d,%d) -> final %dx%d, input mean signal %.5f\n"
                      "params: %s (%.0f ms)\n", w, h, P.crop_x0, P.crop_y0, P.crop_x1, P.crop_y1,
                      P.final_w > 0 ? P.final_w : P.crop_x1 - P.crop_x0, P.final_h > 0 ? P.final_h : P.crop_y1 - P.crop_y0,
                      in.mean, P.source.substr(0, 160).c_str(), ms_params);
        diag += b;
    }
    std::unique_ptr<Gf63Dev> dev;
    std::string note;
    if (backend == 0 && gf63_test_primary_dev) {
        dev.reset(gf63_test_primary_dev(note));
        if (!dev) note = "test primary device unavailable (" + note + "), CPU path";
    }
#if defined(__APPLE__)
    else if (backend == 0) {
        dev.reset(gf63_metal_dev_create(note));
        if (!dev) note = "Metal unavailable (" + note + "), CPU path";
    }
#else
    else if (backend == 0) {
        note = "no Metal on this platform, CPU path";
    }
#endif
    if (backend != 0) note = "CPU backend requested";
    bool gpu = (bool)dev;
    if (!dev) dev.reset(gf63_cpu_dev_create());
    if (!note.empty()) diag += "backend: " + note + "\n";
    bool empty = false, guard = false, fallback = false;
    std::string rerr;
    bool ok = run_once(*dev, gpu ? "GPU run" : "CPU run", merged_rgb, w, h, P, *K, in, jpeg_out, rerr, diag, empty);
    size_t peak = dev->peak_bytes, maxbuf = dev->max_alloc;
    if (gpu && (!ok || empty)) {
        // the GPU failed or returned an empty image: the whole finishing again on the CPU device (same kernels)
        guard = empty;
        diag += ok ? "GPU output EMPTY -> CPU re-run\n" : "GPU run failed -> CPU re-run\n";
        note += std::string(note.empty() ? "" : "; ") + (ok ? "Metal output empty (guard), CPU re-run" : "Metal failed (" + rerr + "), CPU re-run");
        dev.reset();   // frees the GPU buffers first
        jpeg_out.clear();
        dev.reset(gf63_cpu_dev_create());
        gpu = false;
        fallback = true;
        rerr.clear();
        ok = run_once(*dev, "CPU re-run", merged_rgb, w, h, P, *K, in, jpeg_out, rerr, diag, empty);
        peak = std::max(peak, dev->peak_bytes);
        maxbuf = std::max(maxbuf, dev->max_alloc);
    }
    if (ok && empty) {
        guard = true;
        ok = false;
        jpeg_out.clear();
        rerr = "the finishing produced an empty (black) image although the merged input has signal (input mean " +
               std::to_string(in.mean) + "); see the diagnostics";
    }
    if (!ok) err = rerr;
    if (stats) {
        stats->used_gpu = gpu && ok;
        stats->backend_note = note;
        stats->peak_bytes = peak;
        stats->max_buffer = maxbuf;
        stats->params_note = P.source;
        stats->ms_params = ms_params;
        stats->guard_fired = guard;
        stats->cpu_fallback = fallback;
        stats->diag = diag;
        stats->ms_total = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    }
    return ok;
}

bool gcam63_finish_to_jpeg(const uint16_t* merged_rgb, int w, int h, const Gcam63FinishMeta& meta, const char* lib_path,
                           int final_w, int final_h, std::vector<uint8_t>& jpeg_out, std::string& err,
                           Gcam63FinishStats* stats) {
    return gcam63_finish_to_jpeg_ex(merged_rgb, w, h, meta, lib_path, final_w, final_h, 0, jpeg_out, err, stats);
}
