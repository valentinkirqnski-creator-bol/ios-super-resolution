// The whole burst on a GPU: the orchestration of wr::process_burst_metal (wr_metal.mm), written once as a
// template over the device so the PC mirror (tools/wronski, WronskiKernels.metal run through msl_shim)
// dispatches exactly the same kernels in exactly the same order.
//
// Per burst: device setup and the big allocations (before any frame is loaded: a failure there sets
// *setup_failed and the caller can run the CPU path); the CPU prologue (prepare_burst: reference load,
// SNR, noise LUT, unblocker grid); one command buffer for the reference (upload, RGGB, local stats, grey,
// pyramid, gradients, tile tensors), kept resident for the final merge (the loader is called once per
// frame). Per comparison frame ONE command buffer, committed without waiting: upload -> CFA flip + site
// multiplier -> grey -> pyramid -> block matching / ICA / flow transfer per level -> median -> flow
// texture -> local stats -> rejection (+ unblocker) -> 5x5 min (+= accumulated) -> precision -> fusion.
// Decoding runs on a background thread (frame k + 1 while the GPU runs frame k); uploads are double
// buffered (single above 16 MP) and the CPU only waits for the command buffer that last used an upload
// buffer. Then the reference merge (zero flow, unit rejection, reference fallback), the accumulated map
// (flipped to the CFA orientation on the GPU) and the output resolved on the GPU in 256-row chunks
// (num / den, NaN -> 0, clip, rggb_to_cfa) into two shared buffers, handed to write_rows in order while
// the next chunk resolves.
//
// Device interface G (MetalGpu in wr_metal.mm, ShimGpu in tools/wronski/shim_gpu.h):
//   types Buf, Tex, Cmd (default-constructed = none);
//   bool init(std::string& why); size_t max_buffer_bytes(); int upload_slots(size_t raw_bytes);
//   Buf buffer(size_t bytes, bool shared); float* map(Buf);             // shared buffers only
//   Tex texture(int w, int h, int channels, const float* init);         // init: CPU-filled, read-only;
//                                                                       // nullptr: GPU-only, read / write
//   void begin(); Cmd commit(); bool wait(Cmd); bool failed();          // command buffers, in order
//   template <class F> bool call(F f);                                  // f() in an autorelease pool
//   void zero(Buf);                                                     // GPU fill with 0
//   kernels (WronskiKernels.metal): unpack, quad, conv_v, conv_h, halve, grad, tensor, bm, ica, transfer,
//   median, flowtex, fill, guide, blur, reject, min5acc, prec, fusion, resolve, acc_out,
//   sabre_guide, sabre_base, sabre_reject, sabre_dilate, es_ref, es_warp.
// Robustness per Config::robustness_model: SABRE63 (guide of the reference -> filtered base in
// ref_stats; per frame guide -> rejection -> dilation += accumulated) or WRONSKI (local stats, Alg. 6
// rejection, 5x5 min += accumulated).
#pragma once

#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstring>
#include <mutex>
#include <thread>

#include "wr_align_shared.h"
#include "wr_pipeline.h"
#include "wr_sabre_shared.h"

namespace wr {

template <class G>
bool run_burst_gpu(G& g, const BurstInput& in, const Config& cfg,
                   const std::function<bool(int y0, int h, const float* rgb)>& write_rows, int out_w, int out_h,
                   std::string& err, const Progress* progress, std::vector<float>* accumulated_out,
                   bool* setup_failed) {
    using Buf = typename G::Buf;
    using Tex = typename G::Tex;
    using Cmd = typename G::Cmd;
    auto report = [&](const std::string& s, float f) {
        if (progress && progress->report) progress->report(s, f);
    };
#ifdef WR_PROFILE
    auto t_prof = std::chrono::steady_clock::now();
    auto lap = [&](const char* what) {
        const auto n = std::chrono::steady_clock::now();
        std::fprintf(stderr, "  [wr gpu prof] %-22s %8.1f ms\n", what, std::chrono::duration<double, std::milli>(n - t_prof).count());
        t_prof = n;
    };
#else
    auto lap = [](const char*) {};
#endif
    if (setup_failed) *setup_failed = false;
    auto setup_fail = [&](const std::string& m) {
        err = m;
        if (setup_failed) *setup_failed = true;
        return false;
    };
    if (in.frame_count < 1 || !in.load) { err = "no frames"; return false; }
    // The GCam 6.3 aligner runs on the CPU path only so far: report a setup failure (before any load) so the
    // caller runs process_burst + CpuBackend.
    if (cfg.gcam63_align_enabled && in.white > 0.f) return setup_fail("GCam 6.3 aligner: CPU path only");
    const int W = in.width, H = in.height;
    if (W <= 0 || H <= 0 || (W & 1) || (H & 1) || out_w <= 0 || out_h <= 0) { err = "bad raw / output size"; return false; }
    const int gw = W / 2, gh = H / 2;

    // ------------------------------------------------ setup + big allocations (no frame loaded yet)
    std::string why;
    if (!g.init(why)) return setup_fail(why);
    const size_t row_bytes = (size_t)out_w * 3u * sizeof(float);
    const size_t cap = std::min<size_t>(g.max_buffer_bytes(), (size_t)256 << 20);
    if (row_bytes > cap) return setup_fail("output row exceeds the maximum buffer size");
    const int band_rows = (int)std::min<size_t>((size_t)out_h, cap / row_bytes);
    std::vector<Buf> num, den;
    for (int y0 = 0; y0 < out_h; y0 += band_rows) {
        const size_t bytes = (size_t)std::min(band_rows, out_h - y0) * row_bytes;
        num.push_back(g.buffer(bytes, false));
        den.push_back(g.buffer(bytes, false));
        if (!num.back() || !den.back()) return setup_fail("cannot allocate the accumulators");
    }
    const size_t raw_px = (size_t)W * H, raw_bytes = raw_px * sizeof(float), guide_px = (size_t)gw * gh;
    const int nslots = std::max(1, std::min(2, g.upload_slots(raw_bytes)));
    Buf upload[2] = {};
    for (int s = 0; s < nslots; ++s) upload[s] = g.buffer(raw_bytes, true);
    Tex raw = g.texture(W, H, 1, nullptr), raw_ref = g.texture(W, H, 1, nullptr);
    Tex ref_stats = g.texture(gw, gh, 4, nullptr), mov_stats = g.texture(gw, gh, 4, nullptr);
    // the precision matrices reuse the moving local stats' texture: within a frame the stats are read by
    // the rejection before the precision pass overwrites them (serial dispatches), like the CPU path
    Tex precision = mov_stats;
    Tex rej = g.texture(gw, gh, 1, nullptr), rob = g.texture(gw, gh, 1, nullptr), acc = g.texture(gw, gh, 1, nullptr);
    Buf q = g.buffer(guide_px * sizeof(float), false), v = g.buffer(guide_px * sizeof(float), false);
    const int chunk_rows = std::min(256, out_h);
    Buf outc[2] = {g.buffer((size_t)chunk_rows * row_bytes, true), g.buffer((size_t)chunk_rows * row_bytes, true)};
    Buf accb = accumulated_out ? g.buffer(guide_px * sizeof(float), true) : Buf();
    if (!upload[0] || (nslots == 2 && !upload[1]) || !raw || !raw_ref || !ref_stats || !mov_stats || !precision || !rej ||
        !rob || !acc || !q || !v || !outc[0] || !outc[1] || (accumulated_out && !accb))
        return setup_fail("GPU allocation failed");
    g.begin();
    for (size_t b = 0; b < num.size(); ++b) {
        g.zero(num[b]);
        g.zero(den[b]);
    }
    g.fill(acc, WrFillParams{gw, gh, 0.f});
    g.commit();
    lap("setup");

    // ------------------------------------------------ CPU prologue (reference, SNR, LUT, unblocker)
    BurstPrep P;
    if (!prepare_burst(in, cfg, P, err, progress)) return false;
    const AlignOptions& ao = P.ao;
    lap("prologue");

    // pyramid geometry (build / align of wr_align.cpp)
    struct Level {
        int w = 0, h = 0, ts = 0, cols = 0, rows = 0;
        Buf ref, mov, gx, gy, sxx, sxy, syy, adx, ady, bdx, bdy;
    };
    const size_t nl = ao.scale_factors.size() + 1;
    if (ao.tile_sizes.size() != nl || ao.search_radii.size() != nl || ao.norm.size() != nl) {
        err = "tile_sizes, search_radii and norm need len(scale_factors) + 1 entries";
        return false;
    }
    std::vector<Level> L(nl);
    for (size_t i = 0; i < nl; ++i) {
        Level& l = L[i];
        if (i == 0) {
            l.w = gw;
            l.h = gh;
        } else {
            const int f = ao.scale_factors[i - 1];
            if (f <= 0 || (f & (f - 1)) != 0) { err = "scale_factor must be a power of 2"; return false; }
            l.w = L[i - 1].w;
            l.h = L[i - 1].h;
            for (int r = f; r > 1; r >>= 1) {
                l.w = l.w / 2 + l.w % 2;
                l.h = l.h / 2 + l.h % 2;
            }
        }
        l.ts = ao.tile_sizes[i];
        if (l.ts <= 0 || l.w < l.ts || l.h < l.ts) { err = "image must contain at least one complete tile"; return false; }
        l.cols = l.w / l.ts;
        l.rows = l.h / l.ts;
        const size_t px = (size_t)l.w * l.h * sizeof(float), tiles = (size_t)l.cols * l.rows * sizeof(float);
        l.ref = g.buffer(px, false);
        l.mov = g.buffer(px, false);
        l.gx = g.buffer(px, false);
        l.gy = g.buffer(px, false);
        l.sxx = g.buffer(tiles, false);
        l.sxy = g.buffer(tiles, false);
        l.syy = g.buffer(tiles, false);
        l.adx = g.buffer(tiles, false);
        l.ady = g.buffer(tiles, false);
        l.bdx = g.buffer(tiles, false);
        l.bdy = g.buffer(tiles, false);
        if (!l.ref || !l.mov || !l.gx || !l.gy || !l.sxx || !l.sxy || !l.syy || !l.adx || !l.ady || !l.bdx || !l.bdy) {
            err = "GPU allocation failed (pyramid)";
            return false;
        }
    }
    FlowTex fg;   // flow texture geometry (create_flow_texture)
    tex_geometry(fg, gw, gh);
    if (fg.w != (L[0].w - 16) / 8 + 1 || fg.h != (L[0].h - 16) / 8 + 1 || fg.w <= 0 || fg.h <= 0) {
        err = "flow texture size mismatch";
        return false;
    }
    const size_t fpx = (size_t)fg.w * fg.h * sizeof(float);
    const size_t c_tiles = (size_t)L[nl - 1].cols * L[nl - 1].rows * sizeof(float);
    Buf z0dx = g.buffer(c_tiles, false), z0dy = g.buffer(c_tiles, false);
    Buf tdx = g.buffer(fpx, false), tdy = g.buffer(fpx, false), mdx = g.buffer(fpx, false), mdy = g.buffer(fpx, false);
    Buf udx = g.buffer(fpx, false), udy = g.buffer(fpx, false);
    Tex flow_tex = g.texture(fg.w, fg.h, 4, nullptr), zero_flow = g.texture(fg.w, fg.h, 4, nullptr);
    Tex lut_tex = g.texture(P.lut.tex.w, P.lut.tex.h, 4, P.lut.tex.d.data());
    Tex unb_tex = g.texture(P.rob.unblocker.score.w, P.rob.unblocker.score.h, 1, P.rob.unblocker.score.d.data());
    Tex sabre_lut = g.texture(P.rob.sabre_lut.w, P.rob.sabre_lut.h, 4, P.rob.sabre_lut.d.data());
    // SABRE63 edge shift: the reference's normal gradient (one guide plane, kept for the burst), the tile
    // flow in grey px; the warped comparison grey reuses the grey scratch q (free once the pyramid is built)
    const bool edge_shift = cfg.robustness_enabled && cfg.robustness_model == RobustnessModel::SABRE63 &&
                            cfg.edge_shift_enabled;
    Buf es_gn = g.buffer(edge_shift ? guide_px * sizeof(float) : 16, false);
    Buf pdx = g.buffer(edge_shift ? fpx : 16, false), pdy = g.buffer(edge_shift ? fpx : 16, false);
    if (!z0dx || !z0dy || !tdx || !tdy || !mdx || !mdy || !udx || !udy || !flow_tex || !zero_flow || !lut_tex || !unb_tex ||
        !sabre_lut || !es_gn || !pdx || !pdy) {
        err = "GPU allocation failed (flow)";
        return false;
    }

    // ------------------------------------------------ encoders
    auto grey_pyramid = [&](const Tex& rawt, bool is_ref) {
        g.quad(rawt, q, WrPlaneParams{gw, gh, 0, 0, 0});
        g.conv_v(q, v, WrPlaneParams{gw, gh, 0, 0, 0});
        g.conv_h(v, is_ref ? L[0].ref : L[0].mov, WrPlaneParams{gw, gh, 0, 0, 1});
        for (size_t i = 1; i < nl; ++i) {
            Buf cur = is_ref ? L[i - 1].ref : L[i - 1].mov;
            int cw = L[i - 1].w, ch = L[i - 1].h;
            for (int r = ao.scale_factors[i - 1]; r > 1; r >>= 1) {
                const int nw = cw / 2 + cw % 2, nh = ch / 2 + ch % 2;
                Buf dst = r == 2 ? (is_ref ? L[i].ref : L[i].mov) : (cur == q ? v : q);
                g.halve(cur, dst, WrPlaneParams{cw, ch, nw, nh, 0});
                cur = dst;
                cw = nw;
                ch = nh;
            }
        }
        if (is_ref)
            for (size_t i = 0; i < nl; ++i) {
                Level& l = L[i];
                g.grad(l.ref, l.gx, l.gy, WrPlaneParams{l.w, l.h, 0, 0, 0});
                g.tensor(l.gx, l.gy, l.sxx, l.sxy, l.syy, WrTileParams{l.w, l.h, l.ts, 0, 0, l.cols, l.rows});
            }
    };
    auto align = [&]() {
        Buf fdx = z0dx, fdy = z0dy;
        int ftile = 0, fstride = 0;
        for (size_t level = nl - 1;; --level) {
            Level& l = L[level];
            const WrTileParams tp = {l.w, l.h, l.ts, ao.search_radii[level], ao.norm[level] == Norm::L2 ? 1 : 0, l.cols,
                                     l.rows};
            Buf odx = fdx == l.adx ? l.bdx : l.adx, ody = fdx == l.adx ? l.bdy : l.ady;
            g.bm(l.ref, l.mov, fdx, fdy, odx, ody, tp);
            fdx = odx;
            fdy = ody;
            for (int it = 0; it < ao.ica_iterations; ++it) {
                Buf ndx = fdx == l.adx ? l.bdx : l.adx, ndy = fdx == l.adx ? l.bdy : l.ady;
                g.ica(l.ref, l.gx, l.gy, l.sxx, l.sxy, l.syy, l.mov, fdx, fdy, ndx, ndy, tp);
                fdx = ndx;
                fdy = ndy;
            }
            ftile = l.ts;
            fstride = l.ts;
            if (level == 0) break;
            Level& t = L[level - 1];
            const TransferGeom tg = transfer_geometry(ao, level - 1, ftile, fstride);
            const int cols = (t.w - tg.tile) / tg.stride + 1, rows = (t.h - tg.tile) / tg.stride + 1;
            g.transfer(fdx, fdy, t.ref, t.mov, t.adx, t.ady,
                       WrTransferParams{t.w, t.h, tg.tile, tg.stride, cols, rows, l.cols, l.rows, tg.ratio * (float)tg.stride,
                                        tg.flow_scale, tg.offset, tg.offset});
            fdx = t.adx;
            fdy = t.ady;
        }
        const TransferGeom tg = final_transfer_geometry(ftile, fstride);
        g.transfer(fdx, fdy, L[0].ref, L[0].mov, tdx, tdy,
                   WrTransferParams{L[0].w, L[0].h, tg.tile, tg.stride, fg.w, fg.h, L[0].cols, L[0].rows,
                                    tg.ratio * (float)tg.stride, tg.flow_scale, tg.offset, tg.offset});
        g.median(tdx, tdy, mdx, mdy, WrMedianParams{fg.w, fg.h, 1.0f, 1.0f});                 // align()
        g.median(mdx, mdy, udx, udy, WrMedianParams{fg.w, fg.h, (float)gw, (float)gh});       // prepare_flow
        g.flowtex(udx, udy, flow_tex, WrPlaneParams{fg.w, fg.h, 0, 0, 0});
        if (edge_shift) g.median(mdx, mdy, pdx, pdy, WrMedianParams{fg.w, fg.h, 1.0f, 1.0f});   // flow in grey px
    };
    const WrGuideParams gp = {gw, gh, cfg.k_green_diff_impact, cfg.local_stats_warp_filter};
    const bool sabre = cfg.robustness_model == RobustnessModel::SABRE63;
    const WrSabreParams sp = sabre_params(cfg, P.rob, fg, W, H);
    auto precision_and_fusion = [&](const Tex& rawt, const Tex& flowt, bool is_reference) {
        WrPrecisionParams pp = P.prec;
        pp.w = gw;
        pp.h = gh;
        pp.noise_offset_u = P.lut.offset_u;
        pp.noise_offset_v = P.lut.offset_v;
        pp.noise_scale_u = P.lut.scale_u;
        pp.noise_scale_v = P.lut.scale_v;
        g.prec(rawt, lut_tex, precision, pp);
        for (size_t b = 0; b < num.size(); ++b) {
            const int y0 = (int)b * band_rows, h = std::min(band_rows, out_h - y0);
            const WrFusionParams fp = {out_w, out_h, W, H, y0, h, flow_map(fg),
                                       is_reference ? 1 : 0, cfg.frame_t, cfg.reference_fallback_boost};
            g.fusion(rawt, flowt, precision, rob, acc, num[b], den[b], fp);
        }
    };

    // ------------------------------------------------ reference (resident for the final merge)
    Cmd slot_cmd[2] = {};
    bool slot_used[2] = {false, false};
    report("Reference", 0.05f);
    std::memcpy(g.map(upload[0]), P.ref.d.data(), raw_bytes);
    P.ref = Plane();
    g.call([&] {
        g.begin();
        g.unpack(upload[0], raw_ref, WrUnpackParams{W, H, 0, 0, 1.f, 1.f, 1.f, 1.f, 1.f, 1.f});   // already RGGB, site_div applied
        if (cfg.robustness_enabled && sabre) {
            g.sabre_guide(raw_ref, sabre_lut, mov_stats, sp);   // mov_stats as the unfiltered scratch
            g.sabre_base(mov_stats, ref_stats, sp);
        } else if (cfg.robustness_enabled) {
            if (cfg.local_stats_warp_filter == 0) {
                g.guide(raw_ref, ref_stats, gp);
            } else {
                g.guide(raw_ref, mov_stats, gp);   // mov_stats as the unblurred scratch
                g.blur(mov_stats, ref_stats, gp);
            }
        }
        grey_pyramid(raw_ref, true);
        if (edge_shift) g.es_ref(L[0].ref, es_gn, sp);
        g.zero(z0dx);
        g.zero(z0dy);
        g.fill(zero_flow, WrFillParams{fg.w, fg.h, 0.f});
        slot_cmd[0] = g.commit();
        slot_used[0] = true;
        return true;
    });
    lap("reference encode");

    // ------------------------------------------------ comparison frames, decode overlapped
    struct Handoff {
        std::mutex m;
        std::condition_variable cv;
        bool ready = false, held = false, stop = false, fail = false;
        Plane p;
        float gain = 1.f;
    } hq;
    // two upload slots: frame k + 1 decodes while frame k waits for its slot (<= 2 decoded frames on the
    // host); one slot (> 16 MP): the next decode starts once the previous frame is in the upload buffer
    // (<= 1 decoded frame), still overlapping the GPU work of the previous frame.
    std::thread decoder([&] {
        for (int k = 1; k < in.frame_count; ++k) {
            if (nslots == 1) {
                std::unique_lock<std::mutex> lk(hq.m);
                hq.cv.wait(lk, [&] { return hq.stop || (!hq.ready && !hq.held); });
                if (hq.stop) return;
            }
            Plane p;
            bool ok = g.call([&] { return in.load(k, p); });
            ok = ok && p.w == W && p.h == H && p.d.size() == raw_px;
            const float gain = exposure_gain(cfg, P.exposure_ref, in.exposure ? in.exposure(k) : 0.0);
            std::unique_lock<std::mutex> lk(hq.m);
            hq.cv.wait(lk, [&] { return hq.stop || (!hq.ready && !hq.held); });
            if (hq.stop) return;
            hq.p = std::move(p);
            hq.gain = gain;
            hq.fail = !ok;
            hq.ready = true;
            hq.cv.notify_all();
            if (!ok) return;
        }
    });
    auto stop_decoder = [&] {
        {
            std::lock_guard<std::mutex> lk(hq.m);
            hq.stop = true;
        }
        hq.cv.notify_all();
        if (decoder.joinable()) decoder.join();
    };
    bool fx = false, fy = false;
    cfa_flips(in.cfa, fx, fy);
    float m[4];
    site_multipliers(in, m);
    const WrUnpackParams up0 = {W, H, fx ? 1 : 0, fy ? 1 : 0, m[0], m[1], m[2], m[3], 1.f, 1.0f};
    const WrRejectParams rp = {gw, gh, cfg.robustness_noise_correction ? 1 : 0, cfg.local_stats_warp_filter,
                               P.lut.offset_u, P.lut.offset_v, P.lut.scale_u, P.lut.scale_v,
                               flow_map(fg),
                               cfg.R_mult, cfg.R_threshold, cfg.M_th, cfg.k_std, cfg.R_boost,
                               cfg.unblocker_motion_threshold, P.rob.unblocker.uv_scale_u, P.rob.unblocker.uv_scale_v};
    for (int k = 1; k < in.frame_count; ++k) {
        report("Frame " + std::to_string(k + 1), 0.05f + 0.8f * (float)k / std::max(1, in.frame_count - 1));
        Plane p;
        bool load_failed = false;
        float frame_gain = 1.f;
        {
            std::unique_lock<std::mutex> lk(hq.m);
            hq.cv.wait(lk, [&] { return hq.ready; });
            p = std::move(hq.p);
            frame_gain = hq.gain;
            load_failed = hq.fail;
            hq.ready = false;
            hq.held = true;
        }
        lap("wait decode");
        if (load_failed) {
            stop_decoder();
            err = "cannot load frame " + std::to_string(k);
            return false;
        }
        const int slot = nslots == 2 ? (k & 1) : 0;
        if (slot_used[slot] && !g.wait(slot_cmd[slot])) {
            stop_decoder();
            err = "GPU frame failed";
            return false;
        }
        lap("wait gpu slot");
        std::memcpy(g.map(upload[slot]), p.d.data(), raw_bytes);
        p = Plane();
        {
            std::lock_guard<std::mutex> lk(hq.m);
            hq.held = false;
        }
        hq.cv.notify_all();
        g.call([&] {
            g.begin();
            WrUnpackParams up = up0;
            up.gain = frame_gain;   // exposure match (wr_expo_gain), after the site multiplier
            g.unpack(upload[slot], raw, up);
            grey_pyramid(raw, false);
            align();
            if (cfg.robustness_enabled && sabre) {
                g.sabre_guide(raw, sabre_lut, mov_stats, sp);
                if (edge_shift) g.es_warp(L[0].mov, pdx, pdy, flow_tex, q, sp);
                g.sabre_reject(ref_stats, mov_stats, flow_tex, unb_tex, sabre_lut, rej, L[0].ref, es_gn, q, sp);
                g.sabre_dilate(rej, rob, acc, sp);
            } else if (cfg.robustness_enabled) {
                g.guide(raw, mov_stats, gp);
                g.reject(ref_stats, mov_stats, flow_tex, lut_tex, rej, unb_tex, rp);
                g.min5acc(rej, rob, acc, WrPlaneParams{gw, gh, 0, 0, 0});
            } else {
                g.fill(rob, WrFillParams{gw, gh, 1.f});
            }
            precision_and_fusion(raw, flow_tex, false);
            slot_cmd[slot] = g.commit();
            slot_used[slot] = true;
            return true;
        });
        lap("encode frame");
        if (g.failed()) {
            stop_decoder();
            err = "GPU frame failed";
            return false;
        }
    }
    if (decoder.joinable()) decoder.join();

    // ------------------------------------------------ reference merge, accumulated map
    report("Reference merge", 0.86f);
    g.call([&] {
        g.begin();
        g.fill(rob, WrFillParams{gw, gh, 1.f});
        precision_and_fusion(raw_ref, zero_flow, true);
        g.commit();
        return true;
    });
    if (accumulated_out) {
        Cmd c{};
        g.call([&] {
            g.begin();
            g.acc_out(acc, accb, WrFlipParams{gw, gh, fx ? 1 : 0, fy ? 1 : 0});
            c = g.commit();
            return true;
        });
        if (!g.wait(c) || g.failed()) { err = "GPU merge failed"; return false; }
        const float* a = g.map(accb);
        accumulated_out->assign(a, a + guide_px);
    }
    lap("reference merge");

    // ------------------------------------------------ output: GPU resolve in chunks, written in order
    report("Output", 0.9f);
    struct Chunk {
        int y0 = 0, h = 0;
        Cmd cmd{};
    };
    Chunk pending[2];
    int n_chunks = 0;
    auto flush = [&](Chunk& c, int slot) {
        if (!g.wait(c.cmd) || g.failed()) { err = "GPU output failed"; return false; }
        if (!write_rows(c.y0, c.h, g.map(outc[slot]))) { err = "output write failed"; return false; }
        return true;
    };
    for (int y0 = 0; y0 < out_h;) {
        int h, src_row0, band;
        if (!fy) {
            band = y0 / band_rows;
            h = std::min(std::min(chunk_rows, out_h - y0), (band + 1) * band_rows - y0);
            src_row0 = y0;
        } else {
            const int s_end = out_h - y0;
            band = (s_end - 1) / band_rows;
            h = std::min(std::min(chunk_rows, out_h - y0), s_end - band * band_rows);
            src_row0 = s_end - h;
        }
        const int slot = n_chunks & 1;
        if (n_chunks >= 2 && !flush(pending[slot], slot)) return false;   // the chunk that used this buffer
        Chunk c;
        c.y0 = y0;
        c.h = h;
        g.call([&] {
            g.begin();
            g.resolve(num[band], den[band], outc[slot],
                      WrResolveParams{out_w, out_h, band * band_rows, src_row0, h, fx ? 1 : 0, fy ? 1 : 0});
            c.cmd = g.commit();
            return true;
        });
        pending[slot] = c;
        ++n_chunks;
        y0 += h;
    }
    // the last one or two chunks, in order
    for (int i = std::max(0, n_chunks - 2); i < n_chunks; ++i)
        if (!flush(pending[i & 1], i & 1)) return false;
    lap("output");
    if (g.failed()) { err = "GPU failure"; return false; }
    return true;
}

}  // namespace wr
