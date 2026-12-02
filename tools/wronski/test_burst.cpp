// End-to-end parity of the Wronski port on a DNG burst (read through wr_io, as the app's PC harness)
// against the upstream package's output (tools/wronski/ref_unblocker_run.py) or another run.
//   test_burst <burst_dir> <wr_noise_draws.bin> [--scale s] [--backend cpu|gpu]
//              [--ref-out final.npy] [--ref-acc acc_cfa.npy] [--save prefix]
//              [--no-unblocker] [--frame-t t] [--maxbuf MB] [--prewhiten g0,g1,g2,g3]
// backend cpu = wr::process_burst + wr::CpuBackend (the PC parity reference)
// backend gpu = wr::run_burst_gpu (core/wronski/wr_gpu_burst.h, the orchestration of process_burst_metal)
//               on ShimGpu: WronskiKernels.metal run on the CPU through msl_shim, in the Metal command order.
// --ref-out: (H*s, W*s, 3) float32 in the burst's CFA orientation (process() output); compared after
//            nan -> 0 and clip [0, 1] (cli.py / run.py), and as 16-bit DNG samples rint(v * 65535).
// --ref-acc: (H/2, W/2) float32 accumulated rejection in the CFA orientation (rggb_to_cfa of main()'s).
// --save:    writes <prefix>_out.npy and <prefix>_acc.npy.
// --no-unblocker / --frame-t: Config::unblocker_enabled = false / Config::frame_t (match the reference's
//            unblocker.enabled=0 / merging.frame_t=... overrides).
// --maxbuf:  (gpu) the device's maximum buffer size in MB, to force several num / den bands.
// --slots:   (gpu) number of upload buffers (default as on the device: 2 up to 16 MP, else 1).
// --up2:     synthetic 4x-pixel burst (each 2x2 Bayer quad repeated 2 x 2), e.g. 48 MP from 12 MP DNGs.
// --model sabre|wronski: Config::robustness_model (default sabre). BurstInput::wb = the DNG as-shot WB.
// --dump dir: (cpu, sabre) per comparison frame k dir/dil_<k>.npy, dir/rej_<k>.npy (guide grid, RGGB,
//            float32), dir/unb.npy, dir/guide_ref.npy + guide_ref_unfiltered.npy (float32 RGBA), and
//            dir/final.npy (the output, CFA orientation, linear, clipped [0, 1], before u16); prints the
//            per-frame mean weight and rejected fraction (weight < 0.5).
// --lut:     print the SABRE noise LUT of the burst with the analytic sigma^2 / (4 s^2) check.
// --no-edge-shift: Config::edge_shift_enabled = false (SABRE63).
// --prewhiten: the loader multiplies site s (CFA orientation) by g_s and BurstInput::site_div = g (the
//            engine's hand-over of pre-whitened frames).
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <string>
#include <vector>

#include "../../core/wronski/wr_gpu_burst.h"
#include "../../core/wronski/wr_io.h"
#include "../../core/wronski/wr_noise.h"
#include "../../core/gcam63_align.h"
#include "../../core/wronski/wr_pipeline.h"
#include "npy.h"
#include "shim_gpu.h"

// ---------------------------------------------------------------- comparison
static void compare(const char* name, const std::vector<float>& ref_in, const std::vector<float>& out, bool clip01,
                    double peak) {
    if (ref_in.size() != out.size()) { std::printf("%s: SIZE MISMATCH %zu vs %zu\n", name, ref_in.size(), out.size()); return; }
    size_t ex = 0, big = 0;
    double sad = 0, ss = 0, se = 0, md = 0;
    size_t q_ex = 0;
    int q_md = 0;
    for (size_t i = 0; i < out.size(); ++i) {
        float r = ref_in[i];
        if (clip01) {
            if (std::isnan(r)) r = 0.f;
            r = std::min(std::max(r, 0.f), 1.f);
        }
        const double d = std::fabs((double)r - out[i]);
        ex += r == out[i];
        big += d > 1e-3 * peak;
        sad += d;
        ss += std::fabs(r);
        se += d * d;
        md = std::max(md, d);
        if (clip01) {
            const int a = (int)std::nearbyint(r * 65535.0f), b = (int)std::nearbyint(out[i] * 65535.0f);
            q_ex += a == b;
            q_md = std::max(q_md, std::abs(a - b));
        }
    }
    const double n = (double)out.size();
    std::printf("%s: exact %.4f%%, mean|d| %.3g (mean |ref| %.3g), max|d| %.3g, |d|>1e-3*peak %.4f%%, PSNR(peak %g) %s\n",
                name, 100.0 * ex / n, sad / n, ss / n, md, 100.0 * big / n, peak,
                se > 0 ? (std::to_string(10 * std::log10(peak * peak / (se / n))) + " dB").c_str() : "inf");
    if (clip01) std::printf("%s as 16-bit DNG samples: exact %.4f%%, max |d| %d DN\n", name, 100.0 * q_ex / n, q_md);
}

int main(int argc, char** argv) {
    if (argc < 3) {
        std::printf("usage: test_burst <burst_dir> <draws.bin> [--scale s] [--backend cpu|gpu] [--ref-out f] [--ref-acc f] [--save prefix]\n");
        return 1;
    }
    const std::string dir = argv[1], draws = argv[2];
    float scale = 2.f;
    std::string backend = "cpu", ref_out, ref_acc, save;
    size_t maxbuf_mb = 0;
    int slots = 0;
    bool up2 = false, print_lut = false, edge_shift = true, gcam_align = true, expo = true, tune = false;
    float green_ratio = 3.f, dilate_div = 3.f;
    std::string check_flow_dir;
    std::string model = "sabre", dump_dir;
    float prewhiten[4] = {1.f, 1.f, 1.f, 1.f};
    bool no_unblocker = false;
    float frame_t = -1.f;
    for (int i = 3; i < argc; ++i) {
        const std::string a = argv[i];
        auto next = [&]() { return i + 1 < argc ? std::string(argv[++i]) : std::string(); };
        if (a == "--scale") scale = (float)std::atof(next().c_str());
        else if (a == "--backend") backend = next();
        else if (a == "--ref-out") ref_out = next();
        else if (a == "--ref-acc") ref_acc = next();
        else if (a == "--save") save = next();
        else if (a == "--no-unblocker") no_unblocker = true;
        else if (a == "--maxbuf") maxbuf_mb = (size_t)std::atol(next().c_str());
        else if (a == "--slots") slots = std::atoi(next().c_str());
        else if (a == "--up2") up2 = true;
        else if (a == "--model") model = next();
        else if (a == "--dump") dump_dir = next();
        else if (a == "--lut") print_lut = true;
        else if (a == "--no-edge-shift") edge_shift = false;
        else if (a == "--no-gcam-align") gcam_align = false;
        else if (a == "--no-expo") expo = false;
        else if (a == "--green-ratio") green_ratio = (float)std::atof(next().c_str());
        else if (a == "--dilate-div") dilate_div = (float)std::atof(next().c_str());
        else if (a == "--tune") tune = true;
        else if (a == "--check-flow") check_flow_dir = next();
        else if (a == "--prewhiten") {
            const std::string s = next();
            std::sscanf(s.c_str(), "%f,%f,%f,%f", &prewhiten[0], &prewhiten[1], &prewhiten[2], &prewhiten[3]);
        }
        else if (a == "--frame-t") frame_t = (float)std::atof(next().c_str());
    }
    std::vector<std::string> paths;
    for (auto& e : std::filesystem::directory_iterator(dir))
        if (e.path().extension() == ".dng") paths.push_back(e.path().string());
    std::sort(paths.begin(), paths.end());   // glob + sorted
    if (paths.empty()) { std::printf("no DNG in %s\n", dir.c_str()); return 1; }

    std::vector<uint16_t> raw;
    wr::RawInfo info;
    if (!wr::read_dng(paths[0], raw, info) || !info.has_noise) { std::printf("cannot read %s (or no NoiseProfile)\n", paths[0].c_str()); return 1; }
    wr::BurstInput in;
    in.frame_count = (int)paths.size();
    in.width = info.width;
    in.height = info.height;
    info.cfa(in.cfa);
    for (int c = 0; c < 4; ++c) { in.alpha[c] = info.alpha[c]; in.beta[c] = info.beta[c]; }
    in.noise_draws_path = draws;
    int loads = 0;
    std::vector<double> exposures(paths.size(), 0.0);
    in.exposure = [&](int k) { return exposures[(size_t)k]; };
    for (int s = 0; s < 4; ++s) in.black[s] = (float)info.black[info.pattern[s / 2][s % 2]];
    in.white = (float)info.white;
    in.load = [&](int k, wr::Plane& p) {
        ++loads;
        std::vector<uint16_t> r;
        wr::RawInfo inf;
        if (!wr::read_dng(paths[k], r, inf)) return false;
        exposures[(size_t)k] = inf.exposure;
        // get_raw_arrays normalizes every frame with the reference's black / white levels
        wr::normalize_raw(r.data(), inf.width, inf.height, inf.width, info, p);
        if (up2) {   // synthetic 4x-pixel frame: every Bayer quad repeated 2 x 2 (CFA phase kept)
            wr::Plane b(p.w * 2, p.h * 2);
            for (int y = 0; y < b.h; ++y)
                for (int x = 0; x < b.w; ++x) b.at(x, y) = p.at((x >> 2) * 2 + (x & 1), (y >> 2) * 2 + (y & 1));
            p = std::move(b);
        }
        if (prewhiten[0] != 1.f || prewhiten[1] != 1.f || prewhiten[2] != 1.f || prewhiten[3] != 1.f)
            for (int y = 0; y < p.h; ++y)
                for (int x = 0; x < p.w; ++x) p.at(x, y) *= prewhiten[(y & 1) * 2 + (x & 1)];
        return true;
    };
    for (int s = 0; s < 4; ++s) in.site_div[s] = prewhiten[s];
    for (int c = 0; c < 4; ++c) in.wb[c] = info.wb[c];
    if (up2) {
        in.width *= 2;
        in.height *= 2;
    }
    wr::Config cfg;
    cfg.scale = scale;
    if (no_unblocker) cfg.unblocker_enabled = false;
    if (frame_t >= 0.f) cfg.frame_t = frame_t;
    cfg.robustness_model = model == "wronski" ? wr::RobustnessModel::WRONSKI : wr::RobustnessModel::SABRE63;
    cfg.edge_shift_enabled = edge_shift;
    cfg.gcam63_align_enabled = gcam_align;
    cfg.exposure_match = expo;
    cfg.sabre_green_only_ratio = green_ratio;
    cfg.sabre_dilate_divisor = dilate_div;
    if (tune) {   // one non-default value of every SABRE setting
        cfg.sabre_mult_rgb = 0.2f; cfg.sabre_mult_green = 1.2f; cfg.sabre_boost = 4.f; cfg.sabre_boost_var_ratio = 20.f;
        cfg.sabre_motion_factor = 2e-4f; cfg.sabre_unblocker_factor = 2e-4f; cfg.sabre_unblocker_scale = 0.25f;
        cfg.sabre_unblocker_offset = 0.4f;
    }
    std::printf("gcam63 aligner %s, exposure match %s, green-only ratio %g, dilate divisor %g%s\n", gcam_align ? "on" : "off",
                expo ? "on" : "off", green_ratio, dilate_div, tune ? ", tuned SABRE values" : "");
    if (!check_flow_dir.empty()) {
        // (a) the engine's per-guide-pixel flow (after the flip) vs GCam's uploaded flow texture sampled with GCam's
        // mapping (flowtex_upload<k>_f<k>.f32.npy: float32 (th, tw, 4) from the RGBA16F bits) in the ORIGINAL
        // orientation; plus the texel equality of the two textures
        wr::g_debug_flow = [&](int k, const wr::FlowTex& ft) {
            char nm[256];
            std::snprintf(nm, sizeof nm, "%s/flowtex_upload%d_f%d.f32.npy", check_flow_dir.c_str(), k, k);
            npy::Array g = npy::load(nm);
            const int th = (int)g.shape[0], tw = (int)g.shape[1];
            size_t tex_same = 0;
            for (size_t i = 0; i < g.data.size(); ++i) tex_same += std::memcmp(&g.data[i], &ft.rgba[i], 4) == 0;
            const int gw = ft.guide_w, gh = ft.guide_h;
            const WrFlowMap m = wr::flow_map(ft);
            wr::Tex4 tx(ft.w, ft.h);
            tx.d = ft.rgba;
            struct L4 { const wr::Tex4* t; WrV4 load(int x, int y) const { return t->at(x, y); }
                        WrV4 sample(float, float) const { WrV4 z = {0, 0, 0, 0}; return z; } } L{&tx};
            size_t same = 0, n = 0;
            for (int y = 0; y < gh; ++y)
                for (int x = 0; x < gw; ++x) {
                    const WrV4 e = wr_flow_lookup(L, ((float)x + 0.5f) / (float)gw, ((float)y + 0.5f) / (float)gh, m);
                    // GCam: its guide pixel (original orientation), tc * flow_scale_offset.xy + .zw, nearest, clamp
                    const int xo = ft.flip_x ? gw - 1 - x : x, yo = ft.flip_y ? gh - 1 - y : y;
                    const float tu = ((float)xo + 0.5f) / (float)gw, tv = ((float)yo + 0.5f) / (float)gh;
                    int ix = (int)std::floor((tu * ft.scale_u + ft.offset_u) * (float)tw);
                    int iy = (int)std::floor((tv * ft.scale_v + ft.offset_v) * (float)th);
                    ix = std::min(std::max(ix, 0), tw - 1);
                    iy = std::min(std::max(iy, 0), th - 1);
                    const float* q = &g.data[((size_t)iy * tw + ix) * 4];
                    const float ex = ft.flip_x ? -q[0] : q[0], ey = ft.flip_y ? -q[1] : q[1];
                    same += (std::memcmp(&ex, &e.x, 4) == 0 && std::memcmp(&ey, &e.y, 4) == 0 && std::memcmp(&q[2], &e.z, 4) == 0);
                    ++n;
                }
            std::printf("frame %d flow: texture %dx%d texels identical %.4f%%, guide pixels identical %.4f%% (%zu)\n", k, tw,
                        th, 100.0 * tex_same / g.data.size(), 100.0 * same / n, n);
        };
    }
    {   // the edge-shift tile index (integer formula) vs the point-sampled flow texture lookup of the shaders
        wr::FlowTex ft;
        wr::tex_geometry(ft, in.width / 2, in.height / 2);
        size_t bad = 0;
        const int gw = in.width / 2, gh = in.height / 2;
        for (int x = 0; x < gw; ++x) {
            const float u = ((float)x + 0.5f) / (float)gw;
            int t = (int)std::floor(((u - ft.offset_u) * ft.scale_u) * (float)ft.w);
            t = t < 0 ? 0 : (t >= ft.w ? ft.w - 1 : t);
            bad += t != wr_es_tile(x, ft.w);
        }
        for (int y = 0; y < gh; ++y) {
            const float v = ((float)y + 0.5f) / (float)gh;
            int t = (int)std::floor(((v - ft.offset_v) * ft.scale_v) * (float)ft.h);
            t = t < 0 ? 0 : (t >= ft.h ? ft.h - 1 : t);
            bad += t != wr_es_tile(y, ft.h);
        }
        std::printf("edge shift %s; tile index vs flow texture point sampling: %zu mismatches over %d columns + %d rows\n",
                    edge_shift ? "on" : "off", bad, gw, gh);
    }
    std::printf("robustness model %s, wb %.5f %.5f %.5f %.5f, noise alpha %.6g %.6g %.6g %.6g beta %.6g %.6g %.6g %.6g\n",
                model.c_str(), in.wb[0], in.wb[1], in.wb[2], in.wb[3], in.alpha[0], in.alpha[1], in.alpha[2], in.alpha[3],
                in.beta[0], in.beta[1], in.beta[2], in.beta[3]);
    if (print_lut) {
        const std::vector<float> lut = wr::sabre_noise_lut(in.alpha, in.beta, in.wb);
        std::printf("SABRE noise LUT (sqrt space): col  s      var_R        var_Gavg     var_B        | analytic s>0: sd^2/(4 s^2) R, Gavg, B\n");
        for (int i = 0; i < 10; ++i) {
            const double s = i / 9.0, x = s * s;
            const int ch[3] = {0, 1, 2};
            double an[3] = {0, 0, 0};
            for (int k = 0; k < 3; ++k) {
                const int c = ch[k];
                if (c == 1) {   // averaged green: (var_G1 + var_G2) / 4
                    const double v1 = (in.beta[1] * in.wb[1] * in.wb[1] + x * in.alpha[1] * in.wb[1]) / (4 * x);
                    const double v2 = (in.beta[3] * in.wb[3] * in.wb[3] + x * in.alpha[3] * in.wb[3]) / (4 * x);
                    an[k] = (v1 + v2) * 0.25;
                } else {
                    const int ci = c == 0 ? 0 : 2;
                    an[k] = (in.beta[ci] * in.wb[ci] * in.wb[ci] + x * in.alpha[ci] * in.wb[ci]) / (4 * x);
                }
            }
            if (i == 0)
                std::printf("  %d  %.3f  %.6e %.6e %.6e |\n", i, s, lut[0], lut[1], lut[2]);
            else
                std::printf("  %d  %.3f  %.6e %.6e %.6e | %.6e %.6e %.6e\n", i, s, lut[i * 4], lut[i * 4 + 1],
                            lut[i * 4 + 2], an[0], an[1], an[2]);
        }
    }
    const int W = in.width, H = in.height;
    const int ow = wr::output_size(W, cfg.scale), oh = wr::output_size(H, cfg.scale);
    std::printf("%zu frames %dx%d CFA %d%d/%d%d -> %dx%d, backend %s\n", paths.size(), W, H, in.cfa[0][0], in.cfa[0][1],
                in.cfa[1][0], in.cfa[1][1], ow, oh, backend.c_str());
    std::vector<float> out((size_t)ow * oh * 3), acc;
    std::string err;
    wr::Progress pr{[](const std::string& s, float f) { std::printf("[%3.0f%%] %s\n", f * 100, s.c_str()); std::fflush(stdout); }};
    int next_row = 0;
    auto write_rows = [&](int y0, int h, const float* rgb) {
        if (y0 != next_row) { std::printf("rows out of order: %d, expected %d\n", y0, next_row); return false; }
        next_row = y0 + h;
        std::copy(rgb, rgb + (size_t)h * ow * 3, out.begin() + (size_t)y0 * ow * 3);
        return true;
    };
    const auto t0 = std::chrono::steady_clock::now();
    bool ok = false;
    ShimGpu shim;
    if (maxbuf_mb) shim.max_bytes = maxbuf_mb << 20;
    shim.slots = slots;
    if (backend == "gpu") {
        bool setup_failed = false;
        ok = wr::run_burst_gpu(shim, in, cfg, write_rows, ow, oh, err, &pr, &acc, &setup_failed);
        if (!ok && setup_failed) std::printf("setup failed\n");
    } else {
        wr::CpuBackend cpu;
        if (!dump_dir.empty())
            cpu.debug_dump = [&](const char* name, int k, const float* d, int w, int h, int ch) {
                const std::string base = dump_dir + "/" + name + (std::string(name).rfind("guide", 0) == 0 ? std::string() : "_" + std::to_string(k));
                if (ch == 1) npy::save(base + ".npy", d, {(size_t)h, (size_t)w});
                else npy::save(base + ".npy", d, {(size_t)h, (size_t)w, (size_t)ch});
                if (std::string(name) == "dil") {
                    double sum = 0;
                    size_t rejected = 0;
                    for (size_t i = 0; i < (size_t)w * h; ++i) {
                        sum += d[i];
                        rejected += d[i] < 0.5f;
                    }
                    std::printf("frame %d: mean weight %.4f, rejected (w < 0.5) %.2f%%\n", k, sum / ((double)w * h),
                                100.0 * rejected / ((double)w * h));
                }
            };
        ok = wr::process_burst(in, cfg, cpu, write_rows, ow, oh, err, &pr, &acc);
    }
    const double secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    if (!ok) { std::printf("FAILED: %s\n", err.c_str()); return 1; }
    std::printf("processed in %.1f s (%d frame loads), rows written %d / %d\n", secs, loads, next_row, oh);
    if (backend == "gpu") std::printf("GPU resources (buffers + textures): %.0f MB\n", shim.peak / 1048576.0);
    double am = 0;
    for (float v : acc) am += v;
    std::printf("accumulated rejection: %zu values, mean %.4f (of %d comparison frames)\n", acc.size(), am / acc.size(),
                in.frame_count - 1);
    if (!dump_dir.empty()) {
        npy::save(dump_dir + "/final.npy", out.data(), {(size_t)oh, (size_t)ow, 3});
        // the unblocker grid as used (rebuilt from the reference exactly as prepare_burst does)
        wr::BurstPrep P;
        std::string e2;
        if (wr::prepare_burst(in, cfg, P, e2, nullptr))
            npy::save(dump_dir + "/unb.npy", P.rob.unblocker.score.d.data(),
                      {(size_t)P.rob.unblocker.score.h, (size_t)P.rob.unblocker.score.w});
    }
    if (!save.empty()) {
        npy::save(save + "_out.npy", out.data(), {(size_t)oh, (size_t)ow, 3});
        npy::save(save + "_acc.npy", acc.data(), {(size_t)(H / 2), (size_t)(W / 2)});
    }
    if (!ref_acc.empty()) {
        npy::Array a = npy::load(ref_acc);
        compare("accumulated", a.data, acc, false, (double)(in.frame_count - 1));
    }
    if (!ref_out.empty()) {
        npy::Array r = npy::load(ref_out);
        compare("output", r.data, out, true, 1.0);
    }
    return 0;
}
