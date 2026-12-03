// sabre63_engine.cpp - see sabre63_engine.h. The orchestration follows the reference's main()
// (scratchpad/sabre63_repro/src/sabre63.cpp) step by step; the per-pixel GPU passes run on the SabreDevice.
#include "sabre63_engine.h"

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <dirent.h>
#include <thread>

#include "cpu/libdata.h"
#include "cpu/noise_unb.h"
#include "cpu/preproc.h"
#include "cpu/resolve_demosaic.h"
#include "cpu/shot.h"
#include "sabre63_alu.h"
// Bit-exactness: IEEE float / double, no contraction of a*b+c (PC: -ffp-contract=off; Xcode: these pragmas).
#if defined(__clang__)
#pragma clang fp contract(off)
#pragma STDC FP_CONTRACT OFF
#endif

namespace sabre63 {

LibData LIB;   // Google's tuning data (libdata.h), loaded per run and released at the end

namespace {

double now_s() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

// gpu::rtz_f / gpu::frag_tc (coord_mode 6, this PC's AMD attribute interpolation), verbatim
float rtz_f(double v) {
    float r = (float)v;
    if (std::fabs((double)r) > std::fabs(v)) r = std::nextafter(r, 0.0f);
    return r;
}
float frag_tc(int x, int n) {
    const double a = (double)rtz_f(1.0 / (2.0 * (double)n));
    float i = rtz_f(((double)(x & ~1) + 0.5) * a);
    if (x & 1) i = rtz_f((double)i + a);
    return i * 2.0f;
}
std::vector<float> tc_table(int n) {
    std::vector<float> t((size_t)n);
    for (int x = 0; x < n; ++x) t[(size_t)x] = frag_tc(x, n);
    return t;
}
// sabre63.cpp bayer_enum
int bayer_enum(const RawFrame &f) {
    const int a = f.cfa[0][0], b = f.cfa[0][1];
    if (a == 0) return 1;
    if (a == 2) return 2;
    return b == 0 ? 3 : 4;
}
void fill4(float *d, const std::vector<double> &v, int n = 4) {
    for (int i = 0; i < n; ++i) d[i] = i < (int)v.size() ? (float)v[(size_t)i] : 0.0f;
}
void parallel_rows(int n, const std::function<void(int)> &body) {
    const int nt = std::max(1, std::min(n, (int)std::thread::hardware_concurrency()));
    std::vector<std::thread> th;
    for (int t = 0; t < nt; ++t)
        th.emplace_back([&, t] { for (int i = t; i < n; i += nt) body(i); });
    for (auto &x : th) x.join();
}
// a LUT lookup is exact in 64 bits when the non-zero products of two neighbouring texels are within 21 binades
// (sb_f32_bilerp); true for every noise LUT (smooth), checked so the GPU never needs the flagged fallback
bool lut_exact(const std::vector<float> &lut) {
    for (int c = 0; c < 4; ++c)
        for (int x = 0; x + 1 < 10; ++x) {
            const float a = std::fabs(lut[(size_t)x * 4 + c]), b = std::fabs(lut[(size_t)(x + 1) * 4 + c]);
            if (a == 0.0f || b == 0.0f) continue;
            int ea, eb;
            std::frexp(a, &ea);
            std::frexp(b, &eb);
            if (std::abs(ea - eb) > 13) return false;   // + 8 bits of weight -> < 21
            if (!std::isfinite(a) || !std::isfinite(b)) return false;
        }
    return true;
}

// fp16 bits -> float (diagnostics only)
float half_bits_to_float(uint16_t h) {
    const int e = (h >> 10) & 31, m = h & 1023;
    const float v = e == 0 ? std::ldexp((float)m, -24) : (e == 31 ? HUGE_VALF : std::ldexp((float)(m | 1024), e - 25));
    return (h & 0x8000) ? -v : v;
}

}  // namespace

bool read_burst_dir(const std::string &dir, int max_frames, std::vector<RawFrame> &frames, std::vector<std::string> &files,
                    std::string *why) {
    files.clear();
    DIR *d = opendir(dir.c_str());
    if (!d) { if (why) *why = "cannot open " + dir; return false; }
    while (dirent *e = readdir(d)) {
        std::string n = e->d_name, l = n;
        std::transform(l.begin(), l.end(), l.begin(), ::tolower);
        if (l.size() > 4 && l.substr(l.size() - 4) == ".dng") files.push_back(dir + "/" + n);
    }
    closedir(d);
    std::sort(files.begin(), files.end());
    if ((int)files.size() > max_frames) files.resize((size_t)max_frames);
    frames.assign(files.size(), RawFrame());
    for (size_t k = 0; k < files.size(); ++k)
        if (!read_raw_frame(files[k], frames[k])) { if (why) *why = "cannot read " + files[k]; return false; }
    return !frames.empty();
}

bool run_sabre63(std::vector<RawFrame> &frames, const EngineOptions &opt, SabreDevice &dev, EngineResult &res) {
    const double t0 = now_s();
    res = EngineResult();
    auto progress = [&](const std::string &s, float f) { if (opt.progress) opt.progress(s, f); };
    std::vector<SbBuf> owned;   // released at the end
    // ---- diagnostics (EngineResult::diag) and the empty-output guard's counters
    size_t dg_total = 0, dg_max = 0, dg_alu = 0;
    long long dg_zero_w = 0, dg_norm_zero = 0, dg_norm_nonfinite = 0, dg_norm_n = 0;
    long long dg_out_n = 0, dg_out_zero = 0, dg_out_black = 0;
    int dg_bands = 0, dg_empty_bands = 0, dg_first_empty = -1, dg_first_zero_w = -1;
    unsigned dg_out_min = 65535, dg_out_max = 0;
    double dg_out_sum = 0.0;
    float dg_norm_max = 0.0f;
    auto make_diag = [&](const std::string &verdict) {
        std::string d;
        char b[512];
        std::snprintf(b, sizeof b, "SABRE %s: %d frames %dx%d -> %dx%d, snr %.2f, align tile %d\n",
                      opt.mode == Mode::Full2x ? "full2x" : "1x", res.frames, res.W, res.H, res.OW, res.OH, (double)res.snr,
                      res.align_tile);
        d += b;
        const std::string inf = dev.info();
        d += "  device: " + (inf.empty() ? std::string(dev.name()) : inf) + "\n";
        std::snprintf(b, sizeof b, "  device buffers: %.1f MB (all live until the end), largest %.1f MB, ALU blob %.1f MB\n",
                      dg_total / 1048576.0, dg_max / 1048576.0, dg_alu / 1048576.0);
        d += b;
        std::snprintf(b, sizeof b, "  merge: %d bands, pixels with a zero weight sum %lld (first row %d)\n", dg_bands, dg_zero_w,
                      dg_first_zero_w);
        d += b;
        std::snprintf(b, sizeof b,
                      "  normalised: %lld colour values, zeros %.4f%%, non-finite %lld, max %.4g, all-zero bands %d (first row %d)\n",
                      dg_norm_n, dg_norm_n ? 100.0 * (double)dg_norm_zero / (double)dg_norm_n : 0.0, dg_norm_nonfinite,
                      (double)dg_norm_max, dg_empty_bands, dg_first_empty);
        d += b;
        std::snprintf(b, sizeof b, "  output u16: %lld values, min %u max %u mean %.2f, zeros %lld, <= black %lld\n", dg_out_n,
                      dg_out_n ? dg_out_min : 0u, dg_out_max, dg_out_n ? dg_out_sum / (double)dg_out_n : 0.0, dg_out_zero,
                      dg_out_black);
        d += b;
        std::snprintf(b, sizeof b, "  GPU self-check: %lld of %lld texels differ%s%s\n", res.verify_mismatch, res.verify_checked,
                      res.verify_first.empty() ? "" : "; first: ", res.verify_first.substr(0, 200).c_str());
        d += b;
        d += "  " + verdict + "\n";
        return d;
    };
    auto fail = [&](const std::string &m) {
        res.diag = make_diag("failed: " + m.substr(0, 400));
        for (auto &b : owned) dev.release(b);
        LIB.release();
        res.ok = false;
        res.why = m;
        return false;
    };
    auto alloc = [&](size_t bytes) -> SbBuf {
        SbBuf b = dev.alloc(bytes);
        if (b) {
            owned.push_back(b);
            dg_total += bytes;
            dg_max = std::max(dg_max, bytes);
        }
        return b;
    };
    // ------------------------------------------------------------ inputs
    if ((int)frames.size() > opt.max_frames) frames.resize((size_t)opt.max_frames);
    const int NF = (int)frames.size();
    if (NF < 2) return fail("needs at least 2 frames");
    for (auto &f : frames)
        if (f.w != frames[0].w || f.h != frames[0].h || f.px.size() != (size_t)f.w * f.h || f.w < 64 || f.h < 64 || (f.w & 3) || (f.h & 3))
            return fail("frames differ in size or are not decoded");
    const int bayer = bayer_enum(frames[0]);
    if (bayer != 2) return fail("only BGGR sensors (GCam's BAYER_BGGR shader variant, as the reference)");
    {
        std::string why;
        if (!LIB.load(opt.lib_path, &why)) return fail(why);
    }
    AluBlob alu_blob;
    {
        std::string why;
        if (!alu_blob.load(opt.alu_path, &why)) return fail(why);
    }
    const std::string mode = opt.mode == Mode::Full2x ? "full2x" : "1x";
    int cx0, cy0, cw, ch;
    mode_crop(frames[0].w, frames[0].h, mode, cx0, cy0, cw, ch);
    for (auto &f : frames) {   // 1x / full2x: the whole frame (kept for zoom2x completeness)
        if (cw == f.w && ch == f.h) continue;
        std::vector<uint16_t> c((size_t)cw * ch);
        for (int y = 0; y < ch; ++y) std::memcpy(&c[(size_t)y * cw], &f.px[(size_t)(y + cy0) * f.w + cx0], (size_t)cw * 2);
        f.px.swap(c);
        f.w = cw;
        f.h = ch;
    }
    progress("SABRE 6.3: shot setup", 0.02f);
    Shot shot = setup_shot(frames, mode, bayer, cx0, cy0);
    const int W = shot.W, H = shot.H, GW = W / 2, GH = H / 2, OW = shot.OW, OH = shot.OH;
    const std::vector<DrawUniforms> &draws = shot.draws;
    res.W = W; res.H = H; res.OW = OW; res.OH = OH; res.frames = NF;
    res.msl = shot.msl; res.snr = shot.snr; res.force_rgb = shot.force_rgb;
    for (int i = 0; i < 4; ++i) { res.rectA[i] = shot.rectA[i]; res.rectB[i] = shot.rectB[i]; }
    auto d_guide = [](int k) { return k == 0 ? 0 : 3 + 5 * (k - 1); };
    auto d_rej = [](int k) { return 4 + 5 * (k - 1); };
    auto d_copy = [](int k) { return 6 + 5 * (k - 1); };
    auto d_merge = [](int k) { return k == 0 ? 2 : 7 + 5 * (k - 1); };
    const ShotParams shp = compute_shot_params(frames);
    // ------------------------------------------------------------ CPU stages: noise LUT, unblocker, alignment setup
    const RobustnessTuning &T = opt.rob;
    std::vector<float> lut = noise_lut(frames[0], shp);
    if (T.noise_mult >= 0.0f)
        for (float &v : lut) v = v * T.noise_mult;
    if (!lut_exact(lut)) return fail("noise LUT outside the exact texture-filter model");
    int uw = 0, uh = 0;
    const std::vector<uint8_t> unb = unblocker(frames, shp, uw, uh, T.unb_scale, T.unb_offset);
    // tuned thresholds: (2016 / guide width) x factor, as shot.cpp builds GCam's
    const float flowref = LIB.f32(libaddr::kFlowScaleRef) / (float)GW;
    AlignLayout AL;
    AL.out_w = shot.layout.tw; AL.out_h = shot.layout.th;
    AL.x0 = shot.align_x0; AL.y0 = shot.align_y0;
    AL.tile = sabre_align_tile_size(shot.snr);
    res.align_tile = AL.tile;
    const int tw = shot.layout.tw, th = shot.layout.th;
    const float wscale = draws[(size_t)d_copy(1)].f("accumulated_weight_scale") * (T.wscale_mult >= 0.0f ? T.wscale_mult : 1.0f);
    const float a_scale = T.wscale_mult >= 0.0f ? wscale / (float)NF : draws.back().f("alpha_scale");
    const float a_bias = draws.back().f("alpha_bias");
    const float inv_div = 1.0f / (T.dilate_div > 0.0f ? T.dilate_div : 3.0f);   // GCam: 1.0f / 3.0f
    res.weight_scale = a_scale * (float)NF;
    if (LIB.bad) return fail("libgcam_jni.so read out of range");
    LIB.release();
    // ------------------------------------------------------------ device buffers
    SbBuf b_alu = dev.wrap(alu_blob.data(), alu_blob.mapped_bytes());
    if (!b_alu) return fail("cannot map the ALU tables");
    dg_alu = alu_blob.mapped_bytes();
    owned.push_back(b_alu);
    SbBuf b_lut = alloc(40 * 4), b_unb = alloc((size_t)std::max(1, uw * uh));
    const std::vector<float> tgx = tc_table(GW), tgy = tc_table(GH), tox = tc_table(OW), toy = tc_table(OH);
    SbBuf b_tgx = alloc(tgx.size() * 4), b_tgy = alloc(tgy.size() * 4), b_tox = alloc(tox.size() * 4), b_toy = alloc(toy.size() * 4);
    const size_t gpx = (size_t)GW * GH;
    SbBuf b_guide0 = alloc(gpx * 8), b_baseref = alloc(gpx * 8), b_alt = alloc(gpx * 8), b_rej = alloc(gpx), b_accum = alloc(gpx);
    std::vector<SbBuf> b_raw((size_t)NF), b_cov((size_t)NF), b_dil((size_t)NF), b_flow((size_t)NF);
    if (!b_lut || !b_unb || !b_tgx || !b_tgy || !b_tox || !b_toy || !b_guide0 || !b_baseref || !b_alt || !b_rej || !b_accum)
        return fail("out of GPU memory");
    std::memcpy(b_lut.cpu, lut.data(), 160);
    if (uw * uh > 0) std::memcpy(b_unb.cpu, unb.data(), (size_t)uw * uh);
    std::memcpy(b_tgx.cpu, tgx.data(), tgx.size() * 4);
    std::memcpy(b_tgy.cpu, tgy.data(), tgy.size() * 4);
    std::memcpy(b_tox.cpu, tox.data(), tox.size() * 4);
    std::memcpy(b_toy.cpu, toy.data(), toy.size() * 4);
    for (int k = 0; k < NF; ++k) {
        b_raw[(size_t)k] = alloc((size_t)W * H * 2);
        b_cov[(size_t)k] = alloc(gpx * 4);
        if (k > 0) {
            b_dil[(size_t)k] = alloc(gpx);
            b_flow[(size_t)k] = alloc((size_t)tw * th * 8);
        }
        if (!b_raw[(size_t)k] || !b_cov[(size_t)k] || (k > 0 && (!b_dil[(size_t)k] || !b_flow[(size_t)k]))) return fail("out of GPU memory");
    }
    // the base frame stays on the host for the aligner's base pyramid; the others move to the device buffers
    std::memcpy(b_raw[0].cpu, frames[0].px.data(), (size_t)W * H * 2);
    Aligner aligner;
    aligner.init(frames[0], shp, AL);
    aligner.set_stress(opt.stress_p, opt.stress_sigma);   // stress test (GCam's own hook); off when both <= 0
    if (!opt.keep_frames) std::vector<uint16_t>().swap(frames[0].px);
    // ------------------------------------------------------------ guide 0 + base reference filter
    auto guide_params = [&](int k) {
        const auto &u = draws[(size_t)d_guide(k)];
        SbGuideP P;
        std::memset(&P, 0, sizeof P);
        fill4(P.ts, u.get("tex_size"));
        fill4(P.gains, u.get("gains"));
        fill4(P.blt, u.get("black_levels_times_gains"));
        fill4(P.border, u.get("frame_border_padded"));
        fill4(P.nsb, u.get("noise_texture_scale_bias"));
        fill4(P.cov1, u.get("covariance_parameters1"));
        fill4(P.cov2, u.get("covariance_parameters2"));
        P.force_rgb = u.f("force_reference_color_rgb");
        fill4(P.cov_rg_f, u.get("cov_range_rg_factors"));
        fill4(P.cov_b_f, u.get("cov_range_b_factor"), 2);
        P.W = W; P.H = H; P.GW = GW; P.GH = GH;
        P.green_ratio = T.green_ratio >= 0.0f ? T.green_ratio : 3.0f;
        return P;
    };
    progress("SABRE 6.3: guides", 0.05f);
    dev.guide(guide_params(0), b_alu, b_raw[0], b_lut, b_tgx, b_tgy, b_guide0, b_cov[0]);
    {
        SbBaseRefP P;
        std::memset(&P, 0, sizeof P);
        fill4(P.ts, draws[1].get("tex_size"));
        P.GW = GW; P.GH = GH;
        dev.baseref(P, b_alu, b_guide0, b_tgx, b_tgy, b_baseref);
    }
    dev.commit();
    // ------------------------------------------------------------ per-frame robustness
    // ---- GPU self-check (C++ build of the same per-pixel code on sample texels, from the GPU's inputs)
    const sb_u8 *alu_c = alu_blob.data();
    const int VS = opt.verify_stride;
    auto vcheck = [&](const char *what, int k, long long idx, uint32_t gpu, uint32_t cpu) {
        ++res.verify_checked;
        if (gpu == cpu) return;
        if (res.verify_mismatch++ == 0)
            res.verify_first = std::string(what) + " frame " + std::to_string(k) + " texel " + std::to_string(idx) + ": GPU " +
                               std::to_string(gpu) + " CPU " + std::to_string(cpu);
    };
    std::vector<SbRejectP> RP((size_t)NF);
    auto verify_frame = [&](int k) {   // guide k (+ base reference filter for k = 0), rejection, dilate of frame k
        if (VS <= 0) return;
        const SbGuideP G = guide_params(k);
        const sb_u16 *gk = (const sb_u16 *)(k == 0 ? b_guide0.cpu : b_alt.cpu);
        for (long long i = (k * 131) % VS; i < (long long)gpx; i += VS) {
            const int x = (int)(i % GW), y = (int)(i / GW);
            sb_u32 g4[4], cc = 0;
            sb_guide_pixel(alu_c, G, (const sb_u16 *)b_raw[(size_t)k].cpu, (const float *)b_lut.cpu, tgx[(size_t)x], tgy[(size_t)y], g4, cc);
            for (int c = 0; c < 4; ++c) vcheck("guide", k, i, gk[i * 4 + c], g4[c]);
            vcheck("covariance", k, i, ((const uint32_t *)b_cov[(size_t)k].cpu)[i], cc);
            if (k == 0) {
                SbBaseRefP B;
                std::memset(&B, 0, sizeof B);
                fill4(B.ts, draws[1].get("tex_size"));
                B.GW = GW; B.GH = GH;
                sb_u32 o4[4];
                sb_baseref_pixel(alu_c, B, gk, tgx[(size_t)x], tgy[(size_t)y], o4);
                for (int c = 0; c < 4; ++c) vcheck("base reference", 0, i, ((const sb_u16 *)b_baseref.cpu)[i * 4 + c], o4[c]);
            } else {
                const SbRejectP &R = RP[(size_t)k];
                if (T.enabled) vcheck("rejection", k, i, ((const uint8_t *)b_rej.cpu)[i],
                       sb_reject_pixel(alu_c, R, (const sb_u16 *)b_baseref.cpu, gk, (const sb_u16 *)b_flow[(size_t)k].cpu,
                                       (const sb_u8 *)b_unb.cpu, (const float *)b_lut.cpu, tgx[(size_t)x], tgy[(size_t)y]));
                SbDilateP D;
                std::memset(&D, 0, sizeof D);
                std::memcpy(D.ts, R.ts, sizeof D.ts);
                D.GW = GW; D.GH = GH;
                D.inv_div = inv_div;
                vcheck("dilate", k, i, ((const uint8_t *)b_dil[(size_t)k].cpu)[i],
                       sb_dilate_pixel(alu_c, D, (const sb_u8 *)b_rej.cpu, tgx[(size_t)x], tgy[(size_t)y]));
            }
        }
    };
    const bool want_masks = opt.save_masks || (bool)opt.on_mask;
    auto mask_name = [&](const std::string &suffix) { return opt.mask_dir + "/" + opt.mask_tag + "_gcam63emu_" + suffix; };
    for (int k = 1; k < NF; ++k) {
        progress("SABRE 6.3: frame " + std::to_string(k) + " alignment", 0.05f + 0.55f * (float)(k - 1) / (float)(NF - 1));
        // CPU: the frame to its device buffer, its flow (overlaps the GPU work of the previous frame)
        std::memcpy(b_raw[(size_t)k].cpu, frames[(size_t)k].px.data(), (size_t)W * H * 2);
        const std::vector<uint16_t> fl = aligner.align(frames[(size_t)k], k);
        if (!opt.keep_frames) std::vector<uint16_t>().swap(frames[(size_t)k].px);
        if (opt.on_flow) opt.on_flow(k, fl.data(), fl.size());
        {
            std::string why;
            if (!dev.wait(&why)) return fail("GPU: " + why);
        }
        verify_frame(k - 1);   // guide 0 + base reference filter, or the previous frame's passes
        if (fl.size() != (size_t)tw * th * 4) return fail("alignment output size");
        std::memcpy(b_flow[(size_t)k].cpu, fl.data(), fl.size() * 2);
        dev.guide(guide_params(k), b_alu, b_raw[(size_t)k], b_lut, b_tgx, b_tgy, b_alt, b_cov[(size_t)k]);
        const auto &u = draws[(size_t)d_rej(k)];
        SbRejectP R;
        std::memset(&R, 0, sizeof R);
        fill4(R.ts, u.get("tex_size"));
        fill4(R.fso, u.get("flow_scale_offset"));
        fill4(R.unb_scale, u.get("unblocker_scale"), 2);
        R.unb_thresh = u.f("unblocker_reduction_threshold");
        fill4(R.nsb, u.get("noise_texture_scale_bias"));
        fill4(R.border, u.get("frame_border_padded"));
        R.boost = u.f("extra_motion_robustness_boost");
        R.boost_var_thresh = u.f("motion_robustness_boost_variance_threshold");
        R.motion_thresh = u.f("extra_motion_robustness_motion_threshold");
        fill4(R.cdm, u.get("color_difference_multiplier"), 2);
        R.GW = GW; R.GH = GH; R.tw = tw; R.th = th; R.uw = uw; R.uh = uh;
        if (T.mult_rgb >= 0.0f) R.cdm[0] = T.mult_rgb;
        if (T.mult_green >= 0.0f) R.cdm[1] = T.mult_green;
        if (T.boost >= 0.0f) R.boost = T.boost;
        if (T.boost_var >= 0.0f) R.boost_var_thresh = T.boost_var;
        if (T.motion_factor >= 0.0f) R.motion_thresh = flowref * T.motion_factor;
        if (T.unb_factor >= 0.0f) R.unb_thresh = flowref * T.unb_factor;
        RP[(size_t)k] = R;
        if (T.enabled) dev.reject(R, b_alu, b_baseref, b_alt, b_flow[(size_t)k], b_unb, b_lut, b_tgx, b_tgy, b_rej);
        else std::memset(b_rej.cpu, 0, gpx);   // robustness off: rejection 0 everywhere (the GPU is idle here)
        SbDilateP D;
        std::memset(&D, 0, sizeof D);
        std::memcpy(D.ts, R.ts, sizeof D.ts);
        D.GW = GW; D.GH = GH;
        D.inv_div = inv_div;
        dev.dilate(D, b_alu, b_rej, b_tgx, b_tgy, b_dil[(size_t)k]);
        SbAccumP A;
        A.scale = draws[(size_t)d_copy(k)].f("accumulated_weight_scale") * (T.wscale_mult >= 0.0f ? T.wscale_mult : 1.0f);
        A.n = (int)gpx;
        dev.accum(A, GW, GH, b_alu, b_dil[(size_t)k], b_accum);
        dev.commit();
        if (want_masks) {
            std::string why;
            if (!dev.wait(&why)) return fail("GPU: " + why);
            const uint8_t *rj = (const uint8_t *)b_rej.cpu, *dl = (const uint8_t *)b_dil[(size_t)k].cpu;
            if (opt.on_mask) {
                opt.on_mask("rej", k, rj, gpx);
                opt.on_mask("dil", k, dl, gpx);
            }
            if (opt.save_masks) {
                std::vector<uint8_t> w(gpx);
                for (size_t i = 0; i < gpx; ++i) w[i] = (uint8_t)(255 - rj[i]);   // post.py: u8(255 - r)
                const std::string a = mask_name("frame" + std::to_string(k) + "_rejection_weight.png");
                const std::string b = mask_name("frame" + std::to_string(k) + "_dilated_weight.png");
                if (write_png_gray8(a, w.data(), GW, GH)) res.mask_files.push_back(a);
                if (write_png_gray8(b, dl, GW, GH)) res.mask_files.push_back(b);
            }
        }
    }
    aligner.release();
    {
        std::string why;
        if (!dev.wait(&why)) return fail("GPU: " + why);
    }
    verify_frame(NF - 1);
    if (VS > 0)   // the accumulated mask: replayed from every frame's dilated weight
        for (long long i = 17 % VS; i < (long long)gpx; i += VS) {
            sb_u32 a = 0;
            for (int k = 1; k < NF; ++k)
                a = sb_accum_pixel(alu_c, draws[(size_t)d_copy(k)].f("accumulated_weight_scale") * (T.wscale_mult >= 0.0f ? T.wscale_mult : 1.0f), ((const uint8_t *)b_dil[(size_t)k].cpu)[i], a);
            vcheck("accumulated mask", NF - 1, i, ((const uint8_t *)b_accum.cpu)[i], a);
        }
    if (opt.on_cov)
        for (int k = 0; k < NF; ++k) opt.on_cov(k, (const uint32_t *)b_cov[(size_t)k].cpu, gpx);
    if (opt.on_mask) opt.on_mask("copy", NF - 1, (const uint8_t *)b_accum.cpu, gpx);
    if (opt.save_masks) {   // post.py: frac = a / 255 * scale / (N - 1) in float32, u8(rint(frac * 255))
        const float scale = res.weight_scale;
        const uint8_t *a = (const uint8_t *)b_accum.cpu;
        std::vector<uint8_t> m(gpx);
        for (size_t i = 0; i < gpx; ++i) {
            float x = (float)a[i] / 255.0f;
            x = x * scale;
            x = x / (float)(NF - 1);
            x = x * 255.0f;
            x = std::nearbyint(x);
            m[i] = (uint8_t)std::min(255.0f, std::max(0.0f, x));
        }
        const std::string f = mask_name("fraction_of_frames_merged.png");
        if (write_png_gray8(f, m.data(), GW, GH)) res.mask_files.push_back(f);
    }
    // ------------------------------------------------------------ merge + normalise (bands) + resolve + outputs
    std::vector<SbMergeP> MP((size_t)NF);
    for (int k = 0; k < NF; ++k) {
        const auto &u = draws[(size_t)d_merge(k)];
        SbMergeP &P = MP[(size_t)k];
        std::memset(&P, 0, sizeof P);
        fill4(P.ts, u.get("tex_size"));
        fill4(P.fso, u.get("flow_scale_offset"));
        fill4(P.gains, u.get("gains"));
        fill4(P.blt, u.get("black_levels_times_gains"));
        fill4(P.border, u.get("frame_border_padded"));
        fill4(P.cov_rg, u.get("cov_range_rg"));
        fill4(P.cov_b, u.get("cov_range_b"), 2);
        P.frame_w = u.f("frame_info", 3);
        P.W = W; P.H = H; P.GW = GW; P.GH = GH; P.tw = tw; P.th = th; P.OW = OW;
        P.is_base = k == 0 ? 1 : 0;
    }
    if (opt.on_debug) {
        DebugView v;
        v.NF = NF; v.W = W; v.H = H; v.GW = GW; v.GH = GH; v.OW = OW; v.OH = OH;
        v.alu = alu_blob.data();
        for (int k = 0; k < NF; ++k) {
            v.raw.push_back((const uint16_t *)b_raw[(size_t)k].cpu);
            v.flow.push_back(k ? (const uint16_t *)b_flow[(size_t)k].cpu : nullptr);
            v.cov.push_back((const uint32_t *)b_cov[(size_t)k].cpu);
            v.dil.push_back(k ? (const uint8_t *)b_dil[(size_t)k].cpu : (const uint8_t *)b_accum.cpu);
        }
        v.accum = (const uint8_t *)b_accum.cpu;
        v.tox = tox.data(); v.toy = toy.data();
        v.mp = MP;
        v.np.a_scale = a_scale; v.np.a_bias = a_bias; v.np.OW = OW; v.np.GW = GW; v.np.GH = GH;
        opt.on_debug(v);
    }
    const int BR = std::max(16, std::min(opt.band_rows, OH));
    SbBuf b_acc = alloc((size_t)OW * BR * 12), b_norm = alloc((size_t)OW * BR * 8);
    if (!b_acc || !b_norm) return fail("out of GPU memory");
    // resolve parameters (reference resolve.cpp)
    ResolveOutputParams q;
    {
        ResolveDemosaicParams &p = q.dem;
        const RawFrame &base = frames[0];
        p.bayer = bayer;
        p.demosaic_white = 4095;
        p.safe_gain = 1.0f;
        p.green_imbalance = 0.0f;
        const float wb[4] = {(float)(1.0 / base.neutral[0]), (float)(1.0 / base.neutral[1]), (float)(1.0 / base.neutral[1]),
                             (float)(1.0 / base.neutral[2])};
        for (int s = 0; s < 4; ++s) {
            const int c = base.cfa[s >> 1][s & 1];
            const int chn = c == 0 ? 0 : (c == 2 ? 3 : ((s >> 1) == 0 ? 1 : 2));
            const float dw = (float)p.demosaic_white;
            float sc, off;
            gcam_noise_model((float)base.noise_s, (float)base.noise_o, wb[chn], sc, off);
            p.shot_noise_factor[s] = sc * dw;
            p.read_noise_var[s] = off * (dw * dw);
        }
        q.blend_scale = -(float)shot.N;
        q.blend_bias = 4.0f;
        for (int c = 0; c < 3; ++c) q.final_gain[c] = 1.0f / (float)(1.0 / base.neutral[c]);
        q.black = 1024;
        q.white = 16383;
    }
    int PW = 0, PH = 0;
    dng_preview_size(OW, OH, opt.preview_max_side, PW, PH);
    AdobeDngWriter dng;
    if (!opt.dng_path.empty() && !dng.open(opt.dng_path, OW, OH, PW, PH, opt.dng_tags, 1024, 16383, opt.software))
        return fail("cannot open " + opt.dng_path);
    if (opt.keep_rgb) res.rgb.assign((size_t)OW * OH * 3, 0);
    std::vector<float> plin((size_t)PW * PH * 3, 0.0f);
    const float inv_neutral[3] = {(float)(1.0 / frames[0].neutral[0]), (float)(1.0 / frames[0].neutral[1]), (float)(1.0 / frames[0].neutral[2])};
    // rolling host copy of the normalised rows [nr_y0, nr_y1); rows [done, ...) still to resolve
    std::vector<uint16_t> nrows;
    int nr_y0 = 0, nr_y1 = 0, done = 0;
    std::vector<int16_t> dem;
    std::vector<uint16_t> out16;
    auto resolve_until = [&](int y_end) -> bool {
        while (done < y_end) {
            const int y1 = y_end;
            const int rows = y1 - done;
            dem.assign((size_t)rows * OW * 3, 0);
            out16.assign((size_t)rows * OW * 3, 0);
            // demosaic: 64-row strips across threads; output: 8-row chunks across threads (rows are independent)
            resolve_demosaic_rows(nrows.data(), nr_y0, OW, OH, 4, (ptrdiff_t)OW * 4, q.dem, done, y1, dem.data(), 3,
                                  (ptrdiff_t)OW * 3, 0);
            const int d0 = done, nchunk = (rows + 7) / 8;
            parallel_rows(nchunk, [&](int c) {
                const int a = d0 + 8 * c, b = std::min(y1, a + 8);
                resolve_sabre_output_rows(nrows.data(), nr_y0, OW, OH, 4, (ptrdiff_t)OW * 4, &dem[(size_t)(a - d0) * OW * 3], 3,
                                          (ptrdiff_t)OW * 3, q, a, b, &out16[(size_t)(a - d0) * OW * 3], 3, (ptrdiff_t)OW * 3);
            });
            for (const uint16_t v : out16) {   // diagnostics + guard (no value above black = empty)
                dg_out_min = std::min<unsigned>(dg_out_min, v);
                dg_out_max = std::max<unsigned>(dg_out_max, v);
                dg_out_sum += v;
                dg_out_zero += v == 0;
                dg_out_black += v <= 1024;
            }
            dg_out_n += (long long)out16.size();
            if (!opt.dng_path.empty() && !dng.write_rows(out16.data(), rows)) return false;
            if (opt.keep_rgb) std::memcpy(&res.rgb[(size_t)done * OW * 3], out16.data(), out16.size() * 2);
            if (opt.on_rgb) opt.on_rgb(done, rows, out16.data());
            // preview samples (nearest)
            for (int py = 0; py < PH; ++py) {
                const int y = std::min(OH - 1, (int)(((double)py + 0.5) * OH / PH));
                if (y < done || y >= y1) continue;
                for (int px = 0; px < PW; ++px) {
                    const int x = std::min(OW - 1, (int)(((double)px + 0.5) * OW / PW));
                    const uint16_t *v = &out16[((size_t)(y - done) * OW + x) * 3];
                    for (int c = 0; c < 3; ++c)
                        plin[((size_t)py * PW + px) * 3 + c] = std::max(0.0f, ((float)v[c] - 1024.0f) / 15359.0f) * inv_neutral[c];
                }
            }
            done = y1;
        }
        return true;
    };
    for (int y0 = 0; y0 < OH; y0 += BR) {
        const int rows = std::min(BR, OH - y0);
        progress("SABRE 6.3: merge", 0.62f + 0.33f * (float)y0 / (float)OH);
        std::memset(b_acc.cpu, 0, (size_t)OW * rows * 12);
        for (int k = 0; k < NF; ++k) {
            SbMergeP P = MP[(size_t)k];
            P.y0 = y0;
            P.rows = rows;
            dev.merge(P, b_alu, b_raw[(size_t)k], b_cov[(size_t)k], k ? b_dil[(size_t)k] : b_accum, k ? b_flow[(size_t)k] : b_lut,
                      b_tox, b_toy, b_acc);
        }
        SbNormP N;
        N.a_scale = a_scale; N.a_bias = a_bias;
        N.OW = OW; N.y0 = y0; N.rows = rows; N.GW = GW; N.GH = GH;
        dev.norm(N, b_alu, b_accum, b_tox, b_toy, b_acc, b_norm);
        dev.commit();
        std::string why;
        if (!dev.wait(&why)) { dng.abort(); return fail("GPU: " + why); }
        // append the band's normalised rows, resolve what has its 9-row lookahead
        const uint16_t *nb = (const uint16_t *)b_norm.cpu;
        if (opt.on_acc) opt.on_acc(y0, rows, (const uint16_t *)b_acc.cpu);
        {   // empty-output guard + diagnostics: every pixel gets weight from the base frame's taps in all three
            // channels, so a zero weight sum means the merge did not run there; an all-zero colour band = empty
            const uint16_t *ac = (const uint16_t *)b_acc.cpu;
            const size_t np = (size_t)OW * rows;
            long long zn = 0;
            for (size_t i = 0; i < np; ++i) {
                const uint16_t *a = ac + i * 6, *v = nb + i * 4;
                if (!(a[3] & 0x7fff) || !(a[4] & 0x7fff) || !(a[5] & 0x7fff)) {
                    if (dg_first_zero_w < 0) dg_first_zero_w = y0 + (int)(i / (size_t)OW);
                    ++dg_zero_w;
                }
                for (int c = 0; c < 3; ++c) {
                    const uint16_t h = (uint16_t)(v[c] & 0x7fff);
                    if (h == 0) ++zn;
                    else if (h >= 0x7c00) ++dg_norm_nonfinite;
                    else dg_norm_max = std::max(dg_norm_max, half_bits_to_float(h));
                }
            }
            dg_norm_zero += zn;
            dg_norm_n += (long long)np * 3;
            ++dg_bands;
            if (zn == (long long)np * 3) {
                if (dg_first_empty < 0) dg_first_empty = y0;
                ++dg_empty_bands;
            }
        }
        if (VS > 0) {   // merge of every frame + normalise, on sample texels of the band
            const long long n = (long long)OW * rows;
            for (long long i = (y0 * 7) % VS; i < n; i += VS) {
                const int x = (int)(i % OW), yy = y0 + (int)(i / OW);
                sb_u32 a6[6] = {0, 0, 0, 0, 0, 0}, o4[4];
                for (int k = 0; k < NF; ++k) {
                    SbMergeP P = MP[(size_t)k];
                    P.y0 = y0;
                    P.rows = rows;
                    sb_merge_pixel(alu_c, P, (const sb_u16 *)b_raw[(size_t)k].cpu, (const sb_u32 *)b_cov[(size_t)k].cpu,
                                   (const sb_u8 *)(k ? b_dil[(size_t)k].cpu : b_accum.cpu),
                                   (const sb_u16 *)(k ? b_flow[(size_t)k].cpu : b_lut.cpu), tox[(size_t)x], toy[(size_t)yy], a6);
                }
                SbNormP N;
                N.a_scale = a_scale; N.a_bias = a_bias;
                N.OW = OW; N.y0 = y0; N.rows = rows; N.GW = GW; N.GH = GH;
                sb_norm_pixel(alu_c, N, (const sb_u8 *)b_accum.cpu, tox[(size_t)x], toy[(size_t)yy], a6, o4);
                for (int c = 0; c < 4; ++c) vcheck("merge+normalise", NF - 1, (long long)yy * OW + x, nb[i * 4 + c], o4[c]);
            }
        }
        if (opt.on_norm) opt.on_norm(y0, rows, nb);
        nrows.insert(nrows.end(), nb, nb + (size_t)OW * rows * 4);
        nr_y1 = y0 + rows;
        const int ready = nr_y1 >= OH ? OH : std::max(done, nr_y1 - 9);
        if (!resolve_until(ready)) { dng.abort(); return fail("cannot write the DNG"); }
        const int keep_from = std::max(0, done - 8);   // the demosaic of row done reads rows >= done - 8
        if (keep_from > nr_y0) {
            nrows.erase(nrows.begin(), nrows.begin() + (ptrdiff_t)((size_t)(keep_from - nr_y0) * OW * 4));
            nr_y0 = keep_from;
        }
    }
    if (dg_zero_w > 0 || dg_empty_bands > 0 || dg_out_max <= 1024) {   // the GPU returned zeros: never a black DNG
        dng.abort();
        res.empty_output = true;
        char b[320];
        std::snprintf(b, sizeof b, "the GPU (%s) returned an empty merge (%lld pixels without merge weight, %d of %d bands all zero, "
                      "output max %u): nothing was saved", dev.name(), dg_zero_w, dg_empty_bands, dg_bands, dg_out_max);
        return fail(b);
    }
    // preview: as-shot white balance, 99th-percentile exposure, sRGB curve (post.py render_preview, simplified)
    {
        std::vector<float> lum((size_t)PW * PH);
        for (size_t i = 0; i < lum.size(); ++i) lum[i] = (plin[3 * i] + plin[3 * i + 1] + plin[3 * i + 2]) / 3.0f;
        std::vector<float> srt = lum;
        const size_t k99 = srt.empty() ? 0 : (size_t)(0.99 * (double)(srt.size() - 1));
        if (!srt.empty()) std::nth_element(srt.begin(), srt.begin() + (ptrdiff_t)k99, srt.end());
        const float s = srt.empty() ? 1.0f : std::max(srt[k99], 1e-6f);
        res.preview.resize(plin.size());
        for (size_t i = 0; i < plin.size(); ++i) {
            float l = std::min(1.0f, std::max(0.0f, plin[i] / s * 0.92f));
            l = l <= 0.0031308f ? 12.92f * l : 1.055f * std::pow(l, 1.0f / 2.4f) - 0.055f;
            res.preview[i] = (uint8_t)std::min(255.0f, l * 255.0f + 0.5f);
        }
        res.PW = PW;
        res.PH = PH;
    }
    if (!opt.dng_path.empty() && !dng.close(res.preview.data())) return fail("cannot finish the DNG");
    res.seconds = now_s() - t0;
    res.diag = make_diag("guard: ok");
    for (auto &b : owned) dev.release(b);
    owned.clear();
    res.ok = true;
    progress("SABRE 6.3: done", 1.0f);
    return true;
}

bool rect_b_merge(const EngineResult &res, std::vector<uint16_t> &out, int &bw, int &bh, int crop[4]) {
    if (res.rgb.size() != (size_t)res.OW * res.OH * 3) return false;
    const int ax = res.rectA[0] - res.rectB[0], ay = res.rectA[2] - res.rectB[2];
    bw = res.rectB[1] - res.rectB[0];
    bh = res.rectB[3] - res.rectB[2];
    if (ax < 0 || ay < 0 || ax + res.OW > bw || ay + res.OH > bh) return false;
    out.assign((size_t)bw * bh * 3, 0);
    for (int y = 0; y < res.OH; ++y)
        std::memcpy(&out[((size_t)(ay + y) * bw + ax) * 3], &res.rgb[(size_t)y * res.OW * 3], (size_t)res.OW * 3 * 2);
    crop[0] = ax; crop[1] = ay; crop[2] = ax + res.OW; crop[3] = ay + res.OH;
    return true;
}

}  // namespace sabre63
