// mfm61_engine.cpp - the RCam 6.1 MFM engine (see mfm61_engine.h).
#include "mfm61_engine.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstring>
#include <exception>
#include <mutex>
#include <thread>

#include "cpu/align61.h"
#include "cpu/hhsr61.h"
#include "cpu/shot61.h"
#include "mfm61_alu.h"

namespace mfm61 {

namespace {

double now_s() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

// the 2x2 layout of a view starting at sensor (x0, y0): 1 RGGB, 2 BGGR, 3 GRBG, 4 GBRG, 0 not a Bayer layout
int view_bayer(const int cfa[2][2], int x0, int y0) {
    const int c00 = cfa[y0 & 1][x0 & 1], c01 = cfa[y0 & 1][(x0 + 1) & 1], c10 = cfa[(y0 + 1) & 1][x0 & 1],
              c11 = cfa[(y0 + 1) & 1][(x0 + 1) & 1];
    if (c00 == 0 && c01 == 1 && c10 == 1 && c11 == 2) return 1;
    if (c00 == 2 && c01 == 1 && c10 == 1 && c11 == 0) return 2;
    if (c00 == 1 && c01 == 0 && c10 == 2 && c11 == 1) return 3;
    if (c00 == 1 && c01 == 2 && c10 == 0 && c11 == 1) return 4;
    return 0;
}

// the sensor values -> the reference's 10-bit view: white 2^b - 1 (b >= 10): v10 = min((v + half) >> (b - 10), 1023) and
// black (float)(int)((black + half) / 2^(b - 10)) (the reference's requantisation); any other white: scaled to 1023
struct Raw10Map {
    bool shift_mode = true;
    int shift = 0;
    uint32_t half = 0;
    float f = 1.0f;
    void init(int white) {
        int bits = 0;
        while (bits < 30 && (1 << bits) <= white) ++bits;
        shift_mode = bits >= 10 && white == (1 << bits) - 1;
        if (shift_mode) {
            shift = bits - 10;
            half = shift > 0 ? 1u << (shift - 1) : 0u;
        } else {
            f = 1023.0f / (float)std::max(1, white);
        }
    }
    uint16_t v(uint16_t x) const {
        if (shift_mode) return (uint16_t)std::min<uint32_t>(((uint32_t)x + half) >> shift, 1023u);
        return (uint16_t)std::min(1023, (int)((float)x * f + 0.5f));
    }
    float black10(float b) const {
        if (shift_mode) return (float)(int)((b + (float)half) / (float)(1 << shift));
        return (float)(int)(b * f + 0.5f);
    }
    float black_q(float b) const { return shift_mode ? b / (float)(1 << shift) : b * f; }
};

uint8_t u8r(float v) { return (uint8_t)std::min(255.0f, std::max(0.0f, std::nearbyint(v))); }

}  // namespace

bool run_mfm61(std::vector<RawFrame> &frames, const std::vector<std::string> &files, const EngineOptions &opt,
               MfmDevice61 &dev, EngineResult &res) {
    res = EngineResult();
    res.device = dev.name();
    const double t0 = now_s();
    double tl = t0;
    auto lap = [&](int stage) {
        const double t = now_s();
        res.t[stage] += t - tl;
        tl = t;
    };
    std::vector<SbBuf61> owned;
    auto release_all = [&]() {
        for (SbBuf61 &b : owned) dev.release(b);
        owned.clear();
    };
    auto fail = [&](const std::string &m) {
        std::string w;
        dev.wait(&w);
        release_all();
        res.ok = false;
        res.why = m;
        return false;
    };
    auto progress = [&](const std::string &s, float f) { if (opt.progress) opt.progress(s, f); };
    auto alloc = [&](size_t bytes) -> SbBuf61 {
        SbBuf61 b = dev.alloc(bytes);
        if (b) owned.push_back(b);
        return b;
    };
    auto free_buf = [&](SbBuf61 &b) {
        for (size_t i = 0; i < owned.size(); ++i)
            if (owned[i].handle == b.handle) {
                dev.release(owned[i]);
                owned.erase(owned.begin() + (long)i);
                break;
            }
        b = SbBuf61();
    };

    // ------------------------------------------------------------ frames, view
    if (frames.empty()) return fail("no frames");
    res.frames_in = (int)frames.size();
    int N = std::min<int>((int)frames.size(), std::max(1, opt.max_frames));
    const RawFrame &f0 = frames[0];
    const int SW = f0.w, SH = f0.h;
    for (int k = 0; k < N; ++k) {
        const RawFrame &f = frames[(size_t)k];
        if (f.w != SW || f.h != SH || f.px.size() != (size_t)SW * SH)
            return fail("frame " + std::to_string(k + 1) + " differs in size from the first (or has no pixels)");
        if (f.white != f0.white) return fail("frame " + std::to_string(k + 1) + " has another white level");
        if (!(f.exp_s > 0.0) || f.iso <= 0) return fail("frame " + std::to_string(k + 1) + " has no exposure time / ISO");
        for (int i = 0; i < 2; ++i)
            for (int j = 0; j < 2; ++j)
                if (f.cfa[i][j] != f0.cfa[i][j]) return fail("frame " + std::to_string(k + 1) + " has another CFA layout");
    }
    if (f0.white <= 0) return fail("no white level");
    for (int c = 0; c < 3; ++c)
        if (!(f0.neutral[c] > 0.0) || !std::isfinite(f0.neutral[c])) return fail("no white balance (AsShotNeutral)");
    if (!(f0.noise_s > 0.0) || !(f0.noise_o >= 0.0)) return fail("no noise model (NoiseProfile)");
    const double zoom = std::max(1.0, opt.crop_zoom);
    int cw = (int)std::nearbyint(SW / zoom / 4.0) * 4, ch = (int)std::nearbyint(SH / zoom / 4.0) * 4;
    while (cw > SW) cw -= 4;
    while (ch > SH) ch -= 4;
    int cx0 = (SW - cw) / 4 * 2, cy0 = (SH - ch) / 4 * 2;
    int vb = view_bayer(f0.cfa, cx0, cy0);
    if (vb == 3 || vb == 4) {   // GRBG / GBRG: the view starts one column in (RGGB / BGGR)
        cx0 += 1;
        if (cx0 + cw > SW) cw -= 4;
        vb = view_bayer(f0.cfa, cx0, cy0);
    }
    if (vb != 1 && vb != 2) return fail("the sensor's CFA is not a 2x2 Bayer layout");
    const int W = cw, H = ch;
    if (W < 256 || H < 256) return fail("the image is too small to merge (" + std::to_string(W) + "x" + std::to_string(H) + ")");
    const int S = opt.scale >= 2 ? 2 : 1;
    const int GW = W / 2, GH = H / 2, WB = W / 4 * 5;
    res.sensor_w = SW; res.sensor_h = SH; res.crop_x0 = cx0; res.crop_y0 = cy0;
    res.W = W; res.H = H; res.GW = GW; res.GH = GH; res.S = S; res.OW = W * S; res.OH = H * S; res.bayer = vb;

    // memory guard: the per-frame device storage (packed RAW10, kernel covariance, dilated weight, flow, mask copy;
    // Handheld MFSR merge: no kernel covariance, the u16 view and the DN table instead)
    const bool hh = opt.hhsr_merge;
    {
        const size_t per = (size_t)WB * H + (size_t)GW * GH * (hh ? 1 : 7) + ((size_t)GW / 8 + 4) * ((size_t)GH / 8 + 4) * 8 +
                           (opt.mask_prefix.empty() && !opt.on_mask ? 0 : (size_t)GW * GH) +
                           (hh ? (size_t)W * H * 2 + (size_t)4 * 65536 * 4 : 0);
        const int fit = (int)std::max<size_t>(1, opt.frame_budget_bytes / std::max<size_t>(1, per));
        if (fit < N) N = std::max(1, fit);
    }
    res.frames = N;

    // ------------------------------------------------------------ RAW10 view, per-frame metadata, packing
    progress("preparing frames", 0.0f);
    Raw10Map m10;
    m10.init(f0.white);
    std::vector<Frame61> fm((size_t)N);
    for (int k = 0; k < N; ++k) {
        const RawFrame &f = frames[(size_t)k];
        Frame61 &d = fm[(size_t)k];
        for (int i = 0; i < 2; ++i)
            for (int j = 0; j < 2; ++j) {
                const float b = f.black[((i + cy0) & 1) * 2 + ((j + cx0) & 1)];
                d.black10[i * 2 + j] = m10.black10(b);
                d.black_q[i * 2 + j] = m10.black_q(b);
            }
        d.exp_s = f.exp_s;
        d.iso = f.iso;
        for (int c = 0; c < 3; ++c) d.neutral[c] = f.neutral[c];
        d.noise_s = f.noise_s;
        d.noise_o = f.noise_o;
    }
    const size_t frame_bytes = (size_t)WB * H;
    std::vector<SbBuf61> b_pk((size_t)N);
    std::vector<SbBuf61> b_dn(hh ? (size_t)N : 0);   // Handheld MFSR merge: the frames' u16 views (sensor values)
    std::vector<uint16_t> v10((size_t)W * H);   // the base frame's 10-bit view (shot setup, unblocker)
    for (int k = 0; k < N; ++k) {
        b_pk[(size_t)k] = alloc(frame_bytes);
        if (!b_pk[(size_t)k]) return fail("out of GPU memory (frame " + std::to_string(k + 1) + ")");
        RawFrame &f = frames[(size_t)k];
        if (hh) {
            b_dn[(size_t)k] = alloc((size_t)W * H * 2);
            if (!b_dn[(size_t)k]) return fail("out of GPU memory (Handheld MFSR merge: frame " + std::to_string(k + 1) + ")");
            uint16_t *d = (uint16_t *)b_dn[(size_t)k].cpu;
            for (int y = 0; y < H; ++y) std::memcpy(d + (size_t)y * W, &f.px[(size_t)(y + cy0) * SW + cx0], (size_t)W * 2);
        }
        uint8_t *pk = (uint8_t *)b_pk[(size_t)k].cpu;
        for (int y = 0; y < H; ++y) {
            const uint16_t *src = &f.px[(size_t)(y + cy0) * SW + cx0];
            uint8_t *row = pk + (size_t)y * WB;
            std::memset(row, 0, (size_t)WB);
            for (int x = 0; x < W; ++x) {
                const uint32_t v = m10.v(src[x]);
                if (k == 0) v10[(size_t)y * W + x] = (uint16_t)v;
                row[x / 4 * 5 + (x & 3)] = (uint8_t)(v >> 2);
                row[x / 4 * 5 + 4] |= (uint8_t)((v & 3u) << (2 * (x & 3)));
            }
        }
        std::vector<uint16_t>().swap(f.px);   // the engine works on the packed view only
    }

    // ------------------------------------------------------------ shot setup, noise LUT, unblocker
    Shot61 s = setup_shot61(fm, v10.data(), W, H, vb, S);
    const Layout61 &L = s.lay;
    res.msl = s.msl;
    res.snr = s.snr;
    {
        const int lv[6] = {L.tw, L.th, L.tile, L.stride, L.ox, L.oy};
        std::memcpy(res.layout, lv, sizeof lv);
    }
    const int TWs = s.TW * S, THs = s.TH * S, VX = s.ox * S, VY = s.oy * S, VW = W * S, VH = H * S;
    if (VX < 0 || VY < 0 || VX + VW > TWs || VY + VH > THs) return fail("tile layout does not cover the frame");
    std::vector<float> lut(80, 0.0f);
    {
        std::vector<std::thread> th;
        for (int i = 0; i < 10; ++i) th.emplace_back([&, i] { noise_lut_column61(fm, vb, i, lut.data()); });
        for (auto &t : th) t.join();
    }
    int uw = 0, uh = 0;
    std::vector<uint8_t> unb = unblocker_shot61(fm[0], v10.data(), W, H, vb, uw, uh);
    std::vector<uint16_t>().swap(v10);
    if (unb.size() != (size_t)uw * uh || uw <= 0 || uh <= 0) return fail("unblocker failed");

    // ------------------------------------------------------------ device buffers
    AluBlob61 alu_blob;
    if (!opt.fast) {
        std::string why;
        if (!alu_blob.open(opt.alu_path, &why)) return fail(why);
    }
    SbBuf61 b_alu = alloc(opt.fast ? 16 : alu_blob.raw_bytes());   // fast: bound but never read
    if (!b_alu) return fail("out of GPU memory (ALU tables)");
    if (!opt.fast) {
        std::string why;
        if (!alu_blob.inflate_into(b_alu.cpu, b_alu.bytes, &why)) return fail(why);
    }
    auto host_buf = [&](const void *src, size_t bytes) -> SbBuf61 {
        SbBuf61 b = alloc(bytes);
        if (b && src) std::memcpy(b.cpu, src, bytes);
        return b;
    };
    std::vector<float> tcx((size_t)GW), tcy((size_t)GH), tox((size_t)VW), toy((size_t)VH);
    for (int x = 0; x < GW; ++x) tcx[(size_t)x] = frag_tc61(x, GW);
    for (int y = 0; y < GH; ++y) tcy[(size_t)y] = frag_tc61(y, GH);
    for (int x = 0; x < VW; ++x) tox[(size_t)x] = frag_tc61(x, VW);
    for (int y = 0; y < VH; ++y) toy[(size_t)y] = frag_tc61(y, VH);
    SbBuf61 b_lut = host_buf(lut.data(), lut.size() * 4), b_unb = host_buf(unb.data(), unb.size()),
            b_tcx = host_buf(tcx.data(), tcx.size() * 4), b_tcy = host_buf(tcy.data(), tcy.size() * 4),
            b_tox = host_buf(tox.data(), tox.size() * 4), b_toy = host_buf(toy.data(), toy.size() * 4);
    const size_t gpx = (size_t)GW * GH;
    SbBuf61 b_g0 = alloc(gpx * 8), b_accw = alloc(gpx);
    SbBuf61 b_ga[2] = {alloc(gpx * 8), alloc(gpx * 8)};
    if (!b_lut || !b_unb || !b_tcx || !b_tcy || !b_tox || !b_toy || !b_g0 || !b_accw || !b_ga[0] || !b_ga[1])
        return fail("out of GPU memory");
    const bool keep_rej = !opt.mask_prefix.empty() || (bool)opt.on_mask;
    std::vector<SbBuf61> b_cov((size_t)N), b_dil((size_t)N), b_flow((size_t)N), b_rej(keep_rej ? (size_t)N : 2);
    const size_t flow_bytes = (size_t)L.tw * L.th * 8;
    for (int k = 0; k < N; ++k) {
        if (!hh) {   // the kernel covariance is read by the 6.1 merges only
            b_cov[(size_t)k] = alloc(gpx * 6);
            if (!b_cov[(size_t)k]) return fail("out of GPU memory (covariance)");
        }
        if (k == 0) continue;
        b_dil[(size_t)k] = alloc(gpx);
        b_flow[(size_t)k] = alloc(flow_bytes);
        if (!b_dil[(size_t)k] || !b_flow[(size_t)k]) return fail("out of GPU memory (masks / flow)");
    }
    for (SbBuf61 &b : b_rej) {
        b = alloc(gpx);
        if (!b) return fail("out of GPU memory (rejection)");
    }
    // ------------------------------------------------------------ Handheld MFSR merge: its own per-shot setup
    // merge domain = RGGB (flip: the BGGR view rotated by 180 degrees); per merge-domain site s = (y & 1) * 2 + (x & 1):
    // the frame's black level, the base frame's white balance, the 6.1 noise model; per frame its DN table (x the
    // 6.1 exposure gain X_base / X_k when not 1)
    Sb61HhP HP;
    std::memset(&HP, 0, sizeof HP);
    std::vector<SbBuf61> b_dnl(hh ? (size_t)N : 0);
    SbBuf61 b_hlut;
    if (hh) {
        const int flip = vb == 2 ? 1 : 0;
        int min_iso_h = fm[0].iso;
        for (const Frame61 &f : fm) min_iso_h = std::min(min_iso_h, f.iso);
        const double wbs[4] = {(double)s.wb[0], (double)s.wb[1], (double)s.wb[1], (double)s.wb[2]};
        auto site_black = [&](int k, double *bl) {
            for (int q = 0; q < 4; ++q) {
                const int my = q >> 1, mx = q & 1;
                const int vy = flip ? 1 - my : my, vx = flip ? 1 - mx : mx;   // view site (W, H even)
                bl[q] = (double)frames[(size_t)k].black[((vy + cy0) & 1) * 2 + ((vx + cx0) & 1)];
            }
        };
        const double white_h = (double)f0.white;
        for (int k = 0; k < N; ++k) {
            double bl[4];
            site_black(k, bl);
            for (int q = 0; q < 4; ++q)
                if (!(white_h > bl[q])) return fail("Handheld MFSR merge: the white level must exceed the black levels");
            b_dnl[(size_t)k] = alloc((size_t)4 * 65536 * 4);
            if (!b_dnl[(size_t)k]) return fail("out of GPU memory (Handheld MFSR merge: DN tables)");
            const float gain = x_exposure61(fm[0], min_iso_h) / x_exposure61(fm[(size_t)k], min_iso_h);
            if (!(gain > 0.0f) || !std::isfinite(gain)) return fail("Handheld MFSR merge: frame " + std::to_string(k + 1) + " has no usable exposure");
            hh61::dn_table(bl, white_h, wbs, gain, (float *)b_dnl[(size_t)k].cpu);
        }
        double bl0[4], al[4], be[4];
        site_black(0, bl0);
        for (int q = 0; q < 4; ++q) {
            al[q] = fm[0].noise_s;
            be[q] = fm[0].noise_o;
        }
        const double snr_h = hh61::estimate_snr((const uint16_t *)b_dn[0].cpu, W, H, flip, bl0, white_h, al, be);
        if (!std::isfinite(snr_h)) return fail("Handheld MFSR merge: no SNR estimate for the base frame");
        const hh61::Params rp = hh61::resolve(snr_h, N);
        // noise LUT: the model x the white balance, order R, G1, B, G2
        const double wl[4] = {(double)s.wb[0], (double)s.wb[1], (double)s.wb[2], (double)s.wb[1]};
        double aw[4], bw[4];
        for (int i = 0; i < 4; ++i) {
            aw[i] = fm[0].noise_s * wl[i];
            bw[i] = fm[0].noise_o * (wl[i] * wl[i]);
        }
        b_hlut = alloc((size_t)hh61::kLutRows * hh61::kLutPoints * 4 * 4);
        if (!b_hlut) return fail("out of GPU memory (Handheld MFSR merge: noise LUT)");
        hh61::noise_lut(aw, bw, (float *)b_hlut.cpu);
        HP.W = W; HP.H = H; HP.gw = GW; HP.gh = GH; HP.ow = VW; HP.oh = VH; HP.flip = flip;
        HP.GW = GW; HP.GH = GH; HP.tw = L.tw; HP.th = L.th; HP.lut_w = hh61::kLutPoints;
        HP.noise_off_x = (float)(-0.5 / (hh61::kLutPoints - 1));
        HP.noise_off_y = (float)(-0.5 - 2);
        HP.noise_scale_x = (float)((double)(hh61::kLutPoints - 1) / hh61::kLutPoints);
        HP.noise_scale_y = (float)(1.0 / hh61::kLutRows);
        HP.pp1_x = (float)(rp.k_shrink / rp.sigma_detail);
        HP.pp1_y = (float)(1.0 / (rp.k_stretch * rp.sigma_detail));
        HP.pp1_z = (float)rp.D_th;
        HP.pp1_w = (float)(1.0 / rp.sigma_detail);
        HP.pp2_x = (float)(1.0 / (rp.sigma_detail * rp.k_denoise));
        HP.pp2_y = (float)(1.0 / rp.D_tr);
        HP.frame_t = 4.0f;     // the merge's reference boost: below 4 frames of accumulated robustness ...
        HP.ref_boost = 2.0f;   // ... the base frame's precision is halved (its kernel twice as wide)
        HP.aws = 25.0f;        // the 6.1 accumulated weights' scale (R8 x 25 = frames)
        const Sb61DenoiseP fin = denoise_params61(s, 2);
        HP.black = fin.black;
        HP.white = fin.white;
        res.hh_snr = snr_h;
        res.hh_k_detail = rp.sigma_detail;
        res.hh_k_denoise = rp.k_denoise;
        res.hh_D_th = rp.D_th;
        res.hh_D_tr = rp.D_tr;
        res.hh_flip = flip;
    }
    lap(EngineResult::kTSetup);

    // ------------------------------------------------------------ alignment (worker threads)
    int min_iso = fm[0].iso;
    for (const Frame61 &f : fm) min_iso = std::min(min_iso, f.iso);
    std::vector<int> gox((size_t)N, 0), goy((size_t)N, 0);
    if (opt.grid_offset)
        for (int k = 1; k < N; ++k) ra61::default_grid_offset(k, L.stride, gox[(size_t)k], goy[(size_t)k]);
    auto mk = [&](int k) {
        ra63::RawFrame r;
        r.format = ra63::RawFormat::RAW10;
        r.data10 = (const uint8_t *)b_pk[(size_t)k].cpu;
        r.width = W;
        r.height = H;
        r.stride = WB;
        r.x0 = -2 * L.ox;
        r.y0 = -2 * L.oy;
        for (int c = 0; c < 4; ++c) r.black[c] = fm[(size_t)k].black10[c];
        r.gain = x_exposure61(fm[0], min_iso) / x_exposure61(fm[(size_t)k], min_iso);
        return r;
    };
    a61::Params AP;
    AP.out_w = L.tw;
    AP.out_h = L.th;
    std::mutex mu;
    std::condition_variable cv;
    std::vector<int> fstate((size_t)N, 0);   // 0 pending, 1 done, -1 failed
    std::string align_err;
    std::atomic<int> next{1};
    std::atomic<bool> stop{false};
    double align_cpu = 0, align_end = t0;
    std::vector<std::thread> workers;
    a61::Base base_pyr;
    if (N > 1) {
        progress("aligning", 0.05f);
        try {
            base_pyr = a61::build_base(mk(0), AP);
        } catch (const std::exception &e) {
            return fail(std::string("alignment: ") + e.what());
        }
        const int hw = (int)std::max(1u, std::thread::hardware_concurrency());
        const int nw = std::max(1, std::min(N - 1, opt.align_threads > 0 ? opt.align_threads : std::min(hw, 6)));
        for (int w = 0; w < nw; ++w)
            workers.emplace_back([&] {
                for (;;) {
                    const int k = next.fetch_add(1);
                    if (k >= N || stop.load()) return;
                    const double ta = now_s();
                    std::string err;
                    std::vector<uint16_t> tex;
                    try {
                        const ra63::Flow fl = a61::align_frame(base_pyr, mk(k), AP, nullptr, gox[(size_t)k], goy[(size_t)k]);
                        ra61::TileField t;
                        t.x0 = fl.field.x0;
                        t.y0 = fl.field.y0;
                        t.w = fl.field.w;
                        t.h = fl.field.h;
                        for (int c = 0; c < 3; ++c) t.p[c] = fl.field.p[c];
                        tex = ra61::flow_texture61(t, (float)GW, (float)GH, 0);
                        if (tex.size() * 2 != flow_bytes) err = "flow texture size";
                    } catch (const std::exception &e) {
                        err = e.what();
                    }
                    if (err.empty()) std::memcpy(b_flow[(size_t)k].cpu, tex.data(), flow_bytes);
                    std::lock_guard<std::mutex> lk(mu);
                    align_cpu += now_s() - ta;
                    align_end = std::max(align_end, now_s());
                    if (!err.empty() && align_err.empty()) align_err = "frame " + std::to_string(k + 1) + ": " + err;
                    fstate[(size_t)k] = err.empty() ? 1 : -1;
                    cv.notify_all();
                }
            });
    }
    auto join_workers = [&]() {
        stop.store(true);
        for (auto &t : workers) t.join();
        workers.clear();
    };

    // ------------------------------------------------------------ per-frame passes
    const double tf0 = now_s();
    dev.guide(guide_params61(s, 0, 0), b_alu, b_pk[0], b_lut, b_tcx, b_tcy, b_g0, hh ? b_lut : b_cov[0]);
    dev.commit();
    for (int k = 1; k < N; ++k) {
        {
            std::unique_lock<std::mutex> lk(mu);
            cv.wait(lk, [&] { return fstate[(size_t)k] != 0; });
            if (fstate[(size_t)k] < 0) {
                const std::string e = align_err;
                lk.unlock();
                join_workers();
                return fail("alignment: " + e);
            }
        }
        progress("frame " + std::to_string(k + 1) + " of " + std::to_string(N), 0.1f + 0.4f * (float)k / (float)N);
        const int gx = gox[(size_t)k], gy = goy[(size_t)k];
        if (opt.on_flow) {
            float fso[4];
            fso61(s, gx, gy, fso);
            opt.on_flow(k, (const uint16_t *)b_flow[(size_t)k].cpu, L.tw, L.th, fso);
        }
        SbBuf61 &ga = b_ga[k & 1], &rej = b_rej[keep_rej ? (size_t)k : (size_t)(k & 1)];
        if (hh)   // the guide only (the kernel covariance is read by the 6.1 merges alone; mode 0 = the same guide)
            dev.guide(guide_params61(s, k, 0), b_alu, b_pk[(size_t)k], b_lut, b_tcx, b_tcy, ga, b_lut);
        else
            dev.guide(guide_params61(s, k, 1), b_alu, b_pk[(size_t)k], b_lut, b_tcx, b_tcy, ga, b_cov[(size_t)k]);
        dev.reject(reject_params61(s, gx, gy, uw, uh), b_alu, b_g0, ga, b_flow[(size_t)k], b_unb, b_lut, b_tcx, b_tcy, rej);
        dev.dilate(dilate_params61(s), b_alu, rej, b_tcx, b_tcy, b_dil[(size_t)k]);
        dev.accum(accum_params61(s), b_alu, b_dil[(size_t)k], b_tcx, b_tcy, b_accw);
        dev.commit();
    }
    join_workers();
    res.align_cpu = align_cpu;
    if (!hh) dev.guide(guide_params61(s, 0, 2), b_alu, b_pk[0], b_lut, b_tcx, b_tcy, b_g0, b_cov[0]);
    {
        std::string why;
        if (!dev.wait(&why)) return fail("GPU: " + why);
    }
    {
        const double t = now_s();
        res.t[EngineResult::kTAlign] = N > 1 ? align_end - tf0 : 0.0;
        res.t[EngineResult::kTFrames] = t - tf0;   // wall: alignment overlapped with the passes
        tl = t;
    }
    free_buf(b_g0);
    free_buf(b_ga[0]);
    free_buf(b_ga[1]);

    // ------------------------------------------------------------ masks
    if (keep_rej) {
        auto emit = [&](const char *kind, int k, const uint8_t *px) {
            if (opt.on_mask) opt.on_mask(kind, k, px, GW, GH);
        };
        std::vector<uint8_t> m(gpx);
        for (int k = 1; k < N; ++k) {
            const uint8_t *r = (const uint8_t *)b_rej[(size_t)k].cpu, *d = (const uint8_t *)b_dil[(size_t)k].cpu;
            emit("rej", k, r);
            emit("dil", k, d);
        }
        const uint8_t *a = (const uint8_t *)b_accw.cpu;
        emit("accw", 0, a);
        if (!opt.mask_prefix.empty() && N > 1) {
            for (size_t i = 0; i < gpx; ++i) {
                const float frac = (((float)a[i] / 255.0f) * 25.0f) / (float)(N - 1);
                m[i] = u8r(std::min(1.0f, std::max(0.0f, frac)) * 255.0f);
            }
            const std::string f = opt.mask_prefix + "_fraction_of_frames_merged.png";
            if (write_png_gray8(f, m.data(), GW, GH)) res.mask_files.push_back(f);
        }
        for (int k = 1; k < N && k < (int)b_rej.size(); ++k) free_buf(b_rej[(size_t)k]);
        lap(EngineResult::kTWrite);
    }

    // ------------------------------------------------------------ bands: merge, base merge, denoise, final
    const int HB = 8 * S;                                    // halo rows (the three denoise passes read +- 7 S rows)
    const int BR = std::max(16, std::min(VH, opt.band_rows));
    const int BX = BR + 2 * HB;                              // band buffer rows
    SbBuf61 b_acc[2], b_pa[2], b_pb[2], b_out[2];
    for (int i = 0; i < 2; ++i) {
        if (hh) {   // the Handheld MFSR merge's band buffers are below
            b_out[i] = alloc((size_t)VW * BR * 6);
            if (!b_out[i]) return fail("out of GPU memory (merge bands)");
            continue;
        }
        b_acc[i] = alloc((size_t)TWs * BX * 12);
        b_pa[i] = alloc((size_t)TWs * BX * 6);
        b_pb[i] = alloc((size_t)TWs * BX * 6);
        b_out[i] = alloc((size_t)VW * BR * 6);
        if (!b_acc[i] || !b_pa[i] || !b_pb[i] || !b_out[i]) return fail("out of GPU memory (merge bands)");
    }
    std::vector<Sb61MergeP> MP((size_t)N);
    for (int k = 1; k < N; ++k) MP[(size_t)k] = merge_params61(s, k, false, gox[(size_t)k], goy[(size_t)k]);
    const Sb61MergeP BP = merge_params61(s, 0, true, 0, 0);
    const Sb61DenoiseP D0 = denoise_params61(s, 0), D1 = denoise_params61(s, 1), D2 = denoise_params61(s, 2);
    const int nbands = (VH + BR - 1) / BR;
    auto band_rows_of = [&](int bi, int &y0, int &rows, int &e0, int &e1) {
        y0 = bi * BR;
        rows = std::min(BR, VH - y0);
        e0 = std::max(0, y0 - HB);
        e1 = std::min(VH, y0 + rows + HB);
    };
    auto enqueue_band = [&](int bi) {
        int y0, rows, e0, e1;
        band_rows_of(bi, y0, rows, e0, e1);
        const int n = e1 - e0;
        const int set = bi & 1;
        std::memset(b_acc[set].cpu, 0, (size_t)TWs * n * 12);   // set bi & 1 was last used by band bi - 2: finished
        for (int k = 1; k < N; ++k) {
            Sb61MergeP P = MP[(size_t)k];
            P.y0 = e0;
            P.rows = n;
            P.r0 = VY + e0;
            P.rows_buf = n;
            dev.merge(P, b_alu, b_pk[(size_t)k], b_cov[(size_t)k], b_dil[(size_t)k], b_flow[(size_t)k], b_tox, b_toy, b_acc[set]);
        }
        Sb61MergeP B = BP;
        B.y0 = e0;
        B.rows = n;
        B.r0 = VY + e0;
        B.rows_buf = n;
        dev.basemerge(B, b_alu, b_pk[0], b_cov[0], b_accw, b_tox, b_toy, b_acc[set], b_pa[set]);
        Sb61DenoiseP d = D0;
        d.y0 = e0;
        d.rows = n;
        d.ri0 = d.ro0 = VY + e0;
        d.ri_n = d.ro_n = n;
        dev.denoise(d, b_alu, b_pa[set], b_accw, b_tox, b_toy, b_pb[set]);
        d = D1;
        d.y0 = e0;
        d.rows = n;
        d.ri0 = d.ro0 = VY + e0;
        d.ri_n = d.ro_n = n;
        dev.denoise(d, b_alu, b_pb[set], b_accw, b_tox, b_toy, b_pa[set]);
        d = D2;
        d.y0 = y0;
        d.rows = rows;
        d.ri0 = VY + e0;
        d.ri_n = n;
        d.ro0 = 0;
        d.ro_n = rows;
        dev.denoise(d, b_alu, b_pa[set], b_accw, b_tox, b_toy, b_out[set]);
        dev.commit();
    };
    // ---- Handheld MFSR merge bands: per frame (comparison frames 1 .. N - 1, then the base frame) the precision
    // matrices of the merge-domain guide rows the band's fusion reads (window from the frame's 6.1 vertical flow), then
    // its fusion into num / den; last num / den -> the final encoding
    SbBuf61 b_num[2], b_den[2], b_prec[2];
    std::vector<std::vector<float>> vlo((size_t)N), vhi((size_t)N);   // per flow-texture row: min / max vertical flow
    auto hh_window = [&](int k, int y0, int y1, int &wa, int &wb) {
        double lo = 0.0, hi = 0.0;
        if (k > 0) {
            const float f1 = MP[(size_t)k].fso[1], f3 = MP[(size_t)k].fso[3];
            const int r0 = std::max(0, sb61_nearest_index(sb61_mad(sb61_zoom_tc(toy[(size_t)y0]), f1, f3), L.th) - 1);
            const int r1 = std::min(L.th - 1, sb61_nearest_index(sb61_mad(sb61_zoom_tc(toy[(size_t)y1 - 1]), f1, f3), L.th) + 1);
            lo = vlo[(size_t)k][(size_t)r0];
            hi = vhi[(size_t)k][(size_t)r0];
            for (int r = r0; r <= r1; ++r) {
                lo = std::min(lo, (double)vlo[(size_t)k][(size_t)r]);
                hi = std::max(hi, (double)vhi[(size_t)k][(size_t)r]);
            }
        }
        const double v0 = (double)toy[(size_t)y0] + lo, v1 = (double)toy[(size_t)y1 - 1] + hi;   // viewport orientation
        const double m0 = HP.flip ? 1.0 - v1 : v0, m1 = HP.flip ? 1.0 - v0 : v1;                 // merge domain
        wa = (int)std::min<double>(GH - 1, std::max<double>(0, std::floor(m0 * GH - 0.5) - 3));
        wb = (int)std::min<double>(GH - 1, std::max<double>(0, std::floor(m1 * GH - 0.5) + 4));
    };
    if (hh) {
        for (int k = 1; k < N; ++k) {
            const uint16_t *fl = (const uint16_t *)b_flow[(size_t)k].cpu;
            vlo[(size_t)k].assign((size_t)L.th, 0.0f);
            vhi[(size_t)k].assign((size_t)L.th, 0.0f);
            for (int r = 0; r < L.th; ++r) {
                float lo = 0.0f, hi = 0.0f;
                for (int c = 0; c < L.tw; ++c) {
                    const float v = sb61_h2f((sb61_u32)fl[((size_t)r * L.tw + c) * 4 + 1]);
                    if (!std::isfinite(v)) return fail("Handheld MFSR merge: frame " + std::to_string(k + 1) + " has a non-finite flow");
                    lo = c == 0 ? v : std::min(lo, v);
                    hi = c == 0 ? v : std::max(hi, v);
                }
                vlo[(size_t)k][(size_t)r] = lo;
                vhi[(size_t)k][(size_t)r] = hi;
            }
        }
        int max_rows = 1;
        for (int bi = 0; bi < nbands; ++bi) {
            int y0, rows, e0, e1;
            band_rows_of(bi, y0, rows, e0, e1);
            for (int k = 0; k < N; ++k) {
                int wa, wb;
                hh_window(k, y0, y0 + rows, wa, wb);
                max_rows = std::max(max_rows, wb - wa + 1);
            }
        }
        res.hh_window_rows = max_rows;
        for (int i = 0; i < 2; ++i) {
            b_num[i] = alloc((size_t)VW * BR * 12);
            b_den[i] = alloc((size_t)VW * BR * 12);
            b_prec[i] = alloc((size_t)GW * max_rows * 16);
            if (!b_num[i] || !b_den[i] || !b_prec[i]) return fail("out of GPU memory (Handheld MFSR merge bands)");
        }
    }
    auto enqueue_hh_band = [&](int bi) {
        int y0, rows, e0, e1;
        band_rows_of(bi, y0, rows, e0, e1);
        const int set = bi & 1;
        std::memset(b_num[set].cpu, 0, (size_t)VW * rows * 12);   // set bi & 1 was last used by band bi - 2: finished
        std::memset(b_den[set].cpu, 0, (size_t)VW * rows * 12);
        Sb61HhP P = HP;
        P.y0 = y0;
        P.rows = rows;
        for (int j = 1; j <= N; ++j) {
            const int k = j < N ? j : 0;
            int wa, wb;
            hh_window(k, y0, y0 + rows, wa, wb);
            P.is_ref = k == 0 ? 1 : 0;
            for (int i = 0; i < 4; ++i) P.fso[i] = k > 0 ? MP[(size_t)k].fso[i] : 0.0f;
            P.py0 = wa;
            P.prows = wb - wa + 1;
            dev.hh_precision(P, b_dn[(size_t)k], b_dnl[(size_t)k], b_hlut, b_prec[set]);
            dev.hh_fusion(P, b_alu, b_dn[(size_t)k], b_dnl[(size_t)k], k > 0 ? b_flow[(size_t)k] : b_lut,
                          k > 0 ? b_dil[(size_t)k] : b_accw, b_prec[set], b_tox, b_toy, b_num[set], b_den[set]);
        }
        dev.hh_resolve(P, b_num[set], b_den[set], b_out[set]);
        dev.commit();
    };
    // DNG (camera RGB = black + (v - black) x AsShotNeutral: the merged values are white-balanced) + preview samples
    const int OW = VW, OH = VH, black = 1024, white = 16383;
    std::vector<DngTag> tags = opt.dng_tags;
    if (tags.empty() && !files.empty()) tags = dng_tags_from_source(files[0]);
    int PW = 0, PH = 0;
    dng_preview_size(OW, OH, opt.preview_max_side, PW, PH);
    DngWriter61 dng;
    if (!opt.dng_path.empty() && !dng.open(opt.dng_path, OW, OH, PW, PH, tags, black, white, opt.software))
        return fail("cannot open " + opt.dng_path);
    const float neu[3] = {(float)fm[0].neutral[0], (float)fm[0].neutral[1], (float)fm[0].neutral[2]};
    std::vector<float> plin((size_t)PW * PH * 3, 0.0f);
    std::vector<uint16_t> cam;
    unsigned out_max = 0;
    long long out_zero = 0;
    auto emit_rows = [&](const uint16_t *o, int y_from, int rows) -> bool {
        const size_t nv = (size_t)rows * OW * 3;
        if (opt.on_rgb) opt.on_rgb(y_from, rows, o);
        cam.resize(nv);
        for (size_t i = 0; i < nv; i += 3)
            for (int c = 0; c < 3; ++c) {
                const uint16_t v = o[i + (size_t)c];
                out_max = std::max<unsigned>(out_max, v);
                out_zero += v == 0;
                const float q = std::nearbyint(1024.0f + ((float)v - 1024.0f) * neu[c]);
                cam[i + (size_t)c] = (uint16_t)std::min(16383.0f, std::max(0.0f, q));
            }
        const double tw0 = now_s();
        const bool ok = opt.dng_path.empty() || dng.write_rows(cam.data(), rows);
        res.t[EngineResult::kTWrite] += now_s() - tw0;
        for (int py = 0; py < PH; ++py) {   // preview samples (nearest)
            const int y = std::min(OH - 1, (int)(((double)py + 0.5) * OH / PH));
            if (y < y_from || y >= y_from + rows) continue;
            for (int px = 0; px < PW; ++px) {
                const int x = std::min(OW - 1, (int)(((double)px + 0.5) * OW / PW));
                const uint16_t *v = &cam[((size_t)(y - y_from) * OW + x) * 3];
                for (int c = 0; c < 3; ++c)
                    plin[((size_t)py * PW + px) * 3 + c] = std::max(0.0f, ((float)v[c] - (float)black) / (float)(white - black));
            }
        }
        return ok;
    };
    // stage time: the band loop's wall time minus the DNG writes (the conversion + preview samples count as merge)
    const double tb0 = now_s(), tw_before = res.t[EngineResult::kTWrite];
    if (hh) enqueue_hh_band(0);
    else enqueue_band(0);
    for (int bi = 0; bi < nbands; ++bi) {
        int y0, rows, e0, e1;
        band_rows_of(bi, y0, rows, e0, e1);
        progress("merging", 0.5f + 0.45f * (float)y0 / (float)OH);
        if (bi + 1 < nbands) {
            if (hh) enqueue_hh_band(bi + 1);
            else enqueue_band(bi + 1);
        }
        std::string why;
        if (!dev.wait_oldest(&why)) {
            dng.abort();
            return fail("GPU: " + why);
        }
        if (hh && opt.on_hhsr) opt.on_hhsr(y0, rows, (const float *)b_num[bi & 1].cpu, (const float *)b_den[bi & 1].cpu);
        if (!emit_rows((const uint16_t *)b_out[bi & 1].cpu, y0, rows)) {
            dng.abort();
            return fail("cannot write the DNG");
        }
    }
    res.t[EngineResult::kTMerge] = now_s() - tb0 - (res.t[EngineResult::kTWrite] - tw_before);
    if (out_max == 0) {   // nothing came back from the device: never a black DNG
        dng.abort();
        return fail(std::string("the device (") + dev.name() + ") returned an empty image: nothing was saved");
    }
    {
        const double tw0 = now_s();
        res.preview.resize(plin.size());
        dng_render_preview(tags, neu, plin.data(), plin.size() / 3, res.preview.data());
        res.PW = PW;
        res.PH = PH;
        if (!opt.dng_path.empty() && !dng.close(res.preview.data())) return fail("cannot finish the DNG");
        res.t[EngineResult::kTWrite] += now_s() - tw0;
    }
    res.device_peak = dev.peak_bytes();
    {
        char b[512];
        std::snprintf(b, sizeof b,
                      "RCam 6.1 MFM: %d of %d frames, view %dx%d at (%d,%d) of %dx%d, bayer %d, scale %d -> %dx%d, msl %.6g snr %.6g, "
                      "layout [%d,%d,%d,%d,%d,%d], device %s, peak %.0f MB, output max %u zeros %lld\n",
                      N, res.frames_in, W, H, cx0, cy0, SW, SH, vb, S, OW, OH, (double)s.msl, (double)s.snr, L.tw, L.th, L.tile,
                      L.stride, L.ox, L.oy, dev.name(), dev.peak_bytes() / 1048576.0, out_max, out_zero);
        res.diag = b;
        if (hh) {
            std::snprintf(b, sizeof b,
                          "  Handheld MFSR merge: snr %.6g, k_detail %.3g k_denoise %.3g (fixed), D_th %.6g D_tr %.6g, merge domain %s, "
                          "precision window <= %d guide rows\n",
                          res.hh_snr, res.hh_k_detail, res.hh_k_denoise, res.hh_D_th, res.hh_D_tr,
                          res.hh_flip ? "rotated 180 (BGGR view)" : "as is (RGGB view)", res.hh_window_rows);
            res.diag += b;
        }
        const std::string inf = dev.info();
        if (!inf.empty()) res.diag += "  " + inf + "\n";
    }
    release_all();
    res.seconds = now_s() - t0;
    res.ok = true;
    progress("done", 1.0f);
    return true;
}

}  // namespace mfm61
