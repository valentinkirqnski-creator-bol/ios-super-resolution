// sabre63_jpeg_pc - end-to-end PC mirror of the app's JPEG path: DNG burst -> SABRE 6.3 engine (Metal kernels through
// msl_shim) -> GCam 6.3 finishing port (core/gcam63/finish, CPU backend = its Metal kernels through its shim) -> JPEG.
// Also writes the engine's Adobe-layout DNG (--dng) like the app does.
// usage: sabre63_jpeg_pc --burst DIR --mode 1x|full2x --alu sabre63_alu.bin --jpg OUT.jpg [--dng OUT.dng] [--lib ...]
//                        [--rgb OUT.u16]   (the merged u16 RGB the finishing received)
//                        [--diag]          print the engine's and the finishing's diagnostics (as the app's JPEG COM)
// Guard tests (emulate a GPU that silently returns zeros):
//   --broken-finish KERNEL   the finishing's primary ("GPU") device is the CPU device with every dispatch of KERNEL
//                            dropped (e.g. gu_out, blf, yuv_y); the empty-output guard must re-run on the CPU and give
//                            the same JPEG bytes
//   --broken-merge Y0        the engine's merge dispatches of the band starting at output row Y0 are dropped; the
//                            engine's guard must fail the run (no DNG)
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <memory>
#include <string>
#include <vector>

#include "../../core/gcam63/finish/gf63_dev.h"
#include "../../core/gcam63/sabre/sabre63_finish_glue.h"
#include "shim_device.h"

namespace {

std::string g_broken_kernel;

// CPU finishing device that drops every dispatch of one kernel (a GPU that silently writes nothing)
class BrokenDev : public Gf63Dev {
public:
    BrokenDev() : d_(gf63_cpu_dev_create()) {}
    int alloc(size_t bytes) override {
        const int id = d_->alloc(bytes);
        if (id) {
            std::memset(d_->ptr(id), 0, bytes);   // Metal: new buffers read 0
            count_alloc(bytes);
            sizes_[id] = bytes;
        }
        return id;
    }
    void release(int id) override { pending_.push_back(id); d_->release(id); }
    void* ptr(int id) override { return d_->ptr(id); }
    void dispatch(Gf63Kernel k, const void* p, size_t ps, int gw, int gh, const Gf63Bind* b, int nb) override {
        if (g_broken_kernel == kGf63KernelNames[k] + 5) return;
        d_->dispatch(k, p, ps, gw, gh, b, nb);
    }
    bool sync(std::string& err) override {
        for (int id : pending_) { count_free(sizes_[id]); sizes_.erase(id); }
        pending_.clear();
        return d_->sync(err);
    }
    std::string info() override { return "BROKEN test device (drops " + g_broken_kernel + ") over " + d_->info(); }
private:
    std::unique_ptr<Gf63Dev> d_;
    std::map<int, size_t> sizes_;
    std::vector<int> pending_;
};

Gf63Dev* make_broken(std::string&) { return new BrokenDev(); }

// engine device whose merge does nothing in one band
class BrokenMergeDevice : public sabre63::ShimDevice {
public:
    int y0 = -1;
    void merge(const SbMergeP &p, sabre63::SbBuf alu, sabre63::SbBuf raw, sabre63::SbBuf cov, sabre63::SbBuf dil, sabre63::SbBuf flow,
               sabre63::SbBuf tcx, sabre63::SbBuf tcy, sabre63::SbBuf acc) override {
        if (p.y0 == y0) return;
        sabre63::ShimDevice::merge(p, alu, raw, cov, dil, flow, tcx, tcy, acc);
    }
};

}  // namespace

int main(int argc, char **argv) {
    std::string burst, mode = "1x", alu, jpg, dng, rgbp;
    std::string lib = "C:/Users/valen/ghidra_re/lib63/libgcam_jni.so";
    bool diag = false;
    int broken_merge = -1;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto next = [&]() { return std::string(i + 1 < argc ? argv[++i] : ""); };
        if (a == "--burst") burst = next();
        else if (a == "--mode") mode = next();
        else if (a == "--alu") alu = next();
        else if (a == "--jpg") jpg = next();
        else if (a == "--dng") dng = next();
        else if (a == "--lib") lib = next();
        else if (a == "--rgb") rgbp = next();
        else if (a == "--diag") diag = true;
        else if (a == "--broken-finish") g_broken_kernel = next();
        else if (a == "--broken-merge") broken_merge = std::atoi(next().c_str());
    }
    if (burst.empty() || alu.empty() || jpg.empty()) { std::fprintf(stderr, "usage: see source\n"); return 2; }
    const auto t0 = std::chrono::steady_clock::now();
    std::vector<sabre63::RawFrame> fr;
    std::vector<std::string> files;
    std::string why;
    if (!sabre63::read_burst_dir(burst, 8, fr, files, &why)) { std::fprintf(stderr, "%s\n", why.c_str()); return 1; }
    sabre63::EngineOptions o;
    o.lib_path = lib;
    o.alu_path = alu;
    o.mode = mode == "full2x" ? sabre63::Mode::Full2x : sabre63::Mode::X1;
    o.dng_path = dng;
    o.dng_tags = sabre63::dng_tags_from_source(files[0]);
    o.keep_rgb = true;
    Gcam63FinishMeta meta;   // GCam's AE on frame 0's raw BEFORE the engine frees the frames
    sabre63::prepare_finish_meta(fr[0], o.dng_tags, lib, meta);
    BrokenMergeDevice dev;
    dev.y0 = broken_merge;
    sabre63::EngineResult r;
    if (!sabre63::run_sabre63(fr, o, dev, r)) {
        std::fprintf(stderr, "SABRE failed: %s\n%s", r.why.c_str(), r.diag.c_str());
        return 1;
    }
    const double t1 = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    std::printf("SABRE: %dx%d, self-check %lld/%lld differing, %.1f s\n", r.OW, r.OH, r.verify_mismatch, r.verify_checked, t1);
    if (diag) std::printf("%s", r.diag.c_str());
    if (!rgbp.empty())
        if (FILE *f = std::fopen(rgbp.c_str(), "wb")) { std::fwrite(r.rgb.data(), 2, r.rgb.size(), f); std::fclose(f); }
    sabre63::fill_finish_meta(fr[0], o.dng_tags, r, meta);
    std::vector<uint8_t> jpeg;
    Gcam63FinishStats st;
    bool fok;
    // backend 1 = the CPU device; with --broken-finish, backend 0 = the broken "GPU" first, then the guard's CPU re-run
    int backend = 1;
    if (!g_broken_kernel.empty()) {
        gf63_test_primary_dev = make_broken;
        backend = 0;
    }
    if (o.mode == sabre63::Mode::X1) {   // as the app (sabre63_app.cpp): GCam's rect-B merge buffer, crop = rect A
        std::vector<uint16_t> rb;
        int bw = 0, bh = 0, crop[4] = {0, 0, 0, 0};
        fok = sabre63::rect_b_merge(r, rb, bw, bh, crop);
        if (fok) {
            meta.crop_x0 = crop[0]; meta.crop_y0 = crop[1]; meta.crop_x1 = crop[2]; meta.crop_y1 = crop[3];
            fok = gcam63_finish_to_jpeg_ex(rb.data(), bw, bh, meta, lib.c_str(), 2 * r.OW, 2 * r.OH, backend, jpeg, why, &st);
        } else {
            why = "no rect-B merge";
        }
    } else {
        fok = sabre63::finish_jpeg(r, o.mode, meta, lib, backend, jpeg, &why, &st);
    }
    if (diag) std::printf("%s", st.diag.c_str());
    if (!fok) { std::fprintf(stderr, "finishing failed: %s\n", why.c_str()); return 1; }
    FILE *f = std::fopen(jpg.c_str(), "wb");
    if (!f || std::fwrite(jpeg.data(), 1, jpeg.size(), f) != jpeg.size()) { std::fprintf(stderr, "cannot write %s\n", jpg.c_str()); return 1; }
    std::fclose(f);
    const double t2 = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    std::printf("finishing: %zu-byte JPEG (%s)%s%s, port peak %.1f MB, largest buffer %.1f MB, %.1f s total\n", jpeg.size(),
                st.backend_note.c_str(), st.guard_fired ? ", GUARD FIRED" : "", st.cpu_fallback ? ", CPU re-run" : "",
                st.peak_bytes / 1048576.0, st.max_buffer / 1048576.0, t2);
    return 0;
}
