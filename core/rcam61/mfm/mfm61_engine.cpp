// mfm61_engine.cpp - the RCam 6.1 MFM engine (see mfm61_engine.h).
#include "mfm61_engine.h"

#include "cpu/par61.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstring>
#include <exception>
#include <future>
#include <memory>
#include <mutex>
#include <thread>

#include "cpu/align61.h"
#include "cpu/shot61.h"
#include "fewframe61.h"
#include "learnedrob61.h"
#include "learnedrob61_stage.h"
#include "resolve61.h"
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
    void row(const uint16_t *s, uint16_t *d, int n) const {   // v() of n values
        if (!shift_mode) {
            for (int i = 0; i < n; ++i) d[i] = v(s[i]);
            return;
        }
        const uint32_t h = half;
        const int k = shift;
        for (int i = 0; i < n; ++i) d[i] = (uint16_t)std::min<uint32_t>(((uint32_t)s[i] + h) >> k, 1023u);
    }
    float black10(float b) const {
        if (shift_mode) return (float)(int)((b + (float)half) / (float)(1 << shift));
        return (float)(int)(b * f + 0.5f);
    }
    float black_q(float b) const { return shift_mode ? b / (float)(1 << shift) : b * f; }
};

// RAW10: 4 pixels (10 bit) -> 5 bytes, the high 8 bits of each and one byte with the low 2 of all; n: a multiple of 4
void pack10(const uint16_t *v, int n, uint8_t *o) {
    for (int x = 0; x < n; x += 4, o += 5) {
        uint64_t q;
        std::memcpy(&q, v + x, 8);          // little-endian: pixel i in bits 16 i ..
        uint64_t h = (q >> 2) & 0x00ff00ff00ff00ffull;
        h = (h | (h >> 8)) & 0x0000ffff0000ffffull;
        const uint32_t hi = (uint32_t)(h | (h >> 16));
        const uint64_t l = q & 0x0003000300030003ull;
        std::memcpy(o, &hi, 4);
        o[4] = (uint8_t)(l | (l >> 14) | (l >> 28) | (l >> 42));
    }
}

// a row of samples -> 64 bits (four chains over 8 byte words; the row number is mixed in, so rows can be added up)
uint64_t row_hash(const uint16_t *p, size_t n, uint64_t row) {
    const uint64_t K = 0x9e3779b97f4a7c15ull;
    uint64_t h[4] = {row * K + 1, row * K + 2, row * K + 3, row * K + 4};
    size_t i = 0;
    for (; i + 16 <= n; i += 16)
        for (int k = 0; k < 4; ++k) {
            uint64_t w;
            std::memcpy(&w, p + i + 4 * k, 8);
            h[k] = (h[k] ^ w) * K;
            h[k] ^= h[k] >> 32;
        }
    for (; i < n; ++i) h[0] = ((h[0] ^ p[i]) * K) ^ (h[0] >> 29);
    uint64_t r = 0;
    for (int k = 0; k < 4; ++k) r = ((r ^ h[k]) * K) ^ (r >> 31);
    return r;
}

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
    par61::max_threads() = opt.align_threads;
    Steps61 T(&res.steps);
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
        res.device_peak = dev.peak_bytes();
        res.seconds = now_s() - t0;
        return false;
    };
    auto progress = [&](const std::string &s, float f) { if (opt.progress) opt.progress(s, f); };
    auto alloc = [&](size_t bytes) -> SbBuf61 {
        SbBuf61 b = dev.alloc(bytes);
        if (b) owned.push_back(b);
        return b;
    };
    auto alloc_uncleared = [&](size_t bytes) -> SbBuf61 {   // for buffers written completely before they are read
        SbBuf61 b = dev.alloc_uncleared(bytes);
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
    const int orient0 = f0.orientation;   // the output DNG's Orientation; the saved mask is turned to match it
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
    // Wronski merge: no 6.1 kernel covariance, the u16 view and the DN table instead)
    const bool wr = opt.wronski_merge;
    const bool sr = opt.sr_merge && wr && S == 2;
    // Learned Robustness: its network loads while the frames are prepared
    const bool learned_want = opt.learned_rob && !opt.robustness_off && N > 1;
    std::string learned_why = "its network file is missing";
    std::future<std::unique_ptr<LearnedNet61>> learned_load;
    if (learned_want) {
        res.learned_tiles = 0;
        if (!wr) {
            learned_why = "it needs the Wronski or SR merge";
        } else if (!opt.learned_rob_path.empty()) {
            learned_why.clear();
            learned_load = std::async(std::launch::async, [&learned_why, path = opt.learned_rob_path] { return make_learned_net(path, &learned_why); });
        }
    }
    // Few-Frame Clean-Up: its network loads while the frames are aligned
    const bool clean_want = opt.few_frame && wr && S == 2 && !sr;
    std::string clean_why = "its network file is missing";
    std::future<std::unique_ptr<FewFrameNet61>> clean_load;
    if (clean_want && !opt.few_frame_path.empty()) {
        clean_why.clear();
        clean_load = std::async(std::launch::async, [&clean_why, path = opt.few_frame_path] { return make_few_frame_net(path, &clean_why); });
    }
    {
        const size_t per = (size_t)WB * H + (size_t)GW * GH * (wr ? 1 : 7) + ((size_t)GW / 8 + 4) * ((size_t)GH / 8 + 4) * 8 +
                           (opt.mask_prefix.empty() && !opt.on_mask ? 0 : (size_t)GW * GH) +
                           (wr ? (size_t)W * H * 2 + (size_t)4 * 65536 * 4 : 0);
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
    // Wronski merge: the frames' u16 views (sensor values), one after another in one buffer
    auto align256 = [](size_t n) { return (n + 255) / 256 * 256; };
    const size_t dn_step = align256((size_t)W * H * 2);
    SbBuf61 b_dn_all;
    std::vector<SbBuf61> b_dn(wr ? (size_t)N : 0);
    if (wr) {
        b_dn_all = alloc_uncleared(dn_step * (size_t)N);
        if (!b_dn_all) return fail("out of GPU memory (Wronski merge: frames)");
        for (int k = 0; k < N; ++k) b_dn[(size_t)k] = b_dn_all.view(dn_step * (size_t)k, (size_t)W * H * 2);
    }
    std::vector<uint16_t> v10((size_t)W * H);   // the base frame's 10-bit view (shot setup, unblocker)
    for (int k = 0; k < N; ++k) {
        b_pk[(size_t)k] = alloc_uncleared(frame_bytes);
        if (!b_pk[(size_t)k]) return fail("out of GPU memory (frame " + std::to_string(k + 1) + ")");
        RawFrame &f = frames[(size_t)k];
        uint16_t *dn = nullptr;
        if (wr) dn = (uint16_t *)b_dn[(size_t)k].cpu;
        uint8_t *pk = (uint8_t *)b_pk[(size_t)k].cpu;
        par61::rows(H, 32, [&](int ya, int yb) {
            std::vector<uint16_t> line((size_t)W);
            for (int y = ya; y < yb; ++y) {
                const uint16_t *src = &f.px[(size_t)(y + cy0) * SW + cx0];
                uint16_t *v = k == 0 ? &v10[(size_t)y * W] : line.data();
                if (dn) std::memcpy(dn + (size_t)y * W, src, (size_t)W * 2);
                m10.row(src, v, W);
                pack10(v, W, pk + (size_t)y * WB);
            }
        });
        std::vector<uint16_t>().swap(f.px);   // the engine works on the packed view only
    }

    T.step("frames: view, 10-bit packing, buffers");
    // ------------------------------------------------------------ shot setup, noise LUT, unblocker
    Shot61 s = setup_shot61(fm, v10.data(), W, H, vb, S);
    s.centred = opt.centred_lookup;   // Centred Flow Lookup: every flow_scale_offset (fso61)
    s.rigid = opt.rigid_flow;         // Rigid Flow: every flow evaluation (rg61)
    // Green Difference Impact: the guide blends toward green-only luma by min(impact * green differences, 1)
    s.p[10] = std::min(20.0f, std::max(0.0f, opt.green_impact));
    const Layout61 &L = s.lay;
    res.msl = s.msl;
    res.snr = s.snr;
    {
        const int lv[6] = {L.tw, L.th, L.tile, L.stride, L.ox, L.oy};
        std::memcpy(res.layout, lv, sizeof lv);
    }
    const int TWs = s.TW * S, THs = s.TH * S, VX = s.ox * S, VY = s.oy * S, VW = W * S, VH = H * S;
    if (VX < 0 || VY < 0 || VX + VW > TWs || VY + VH > THs) return fail("tile layout does not cover the frame");
    T.step("shot setup (signal level, SNR, gains)");
    std::vector<float> lut(80, 0.0f);
    {
        std::vector<std::thread> th;
        for (int i = 0; i < 10; ++i) th.emplace_back([&, i] { noise_lut_column61(fm, vb, i, lut.data()); });
        for (auto &t : th) t.join();
    }
    T.step("noise table");
    int uw = 0, uh = 0;
    std::vector<uint8_t> unb = unblocker_shot61(fm[0], v10.data(), W, H, vb, uw, uh);
    std::vector<uint16_t>().swap(v10);
    if (unb.size() != (size_t)uw * uh || uw <= 0 || uh <= 0) return fail("unblocker failed");

    T.step("unblocker map");
    // ------------------------------------------------------------ device buffers
    std::vector<float> tcx((size_t)GW), tcy((size_t)GH), tox((size_t)VW), toy((size_t)VH);
    for (int x = 0; x < GW; ++x) tcx[(size_t)x] = frag_tc61(x, GW);
    for (int y = 0; y < GH; ++y) tcy[(size_t)y] = frag_tc61(y, GH);
    for (int x = 0; x < VW; ++x) tox[(size_t)x] = frag_tc61(x, VW);
    for (int y = 0; y < VH; ++y) toy[(size_t)y] = frag_tc61(y, VH);
    // the exact path's ALU tables, or the fast path's small mask tables (released after the masks)
    SbBuf61 b_alu;
    std::vector<uint8_t> root_tab;   // the mask tables' square roots: for the per-frame table below only
    auto load_tables = [&](std::string *why) {
        AluBlob61 blob;
        if (!blob.open(opt.fast ? opt.mask_path : opt.alu_path, why)) return false;
        if (opt.fast) {
            if (blob.raw_bytes() != SB61_MT_FILE) { *why = "mfm61_mask.bin: wrong size"; return false; }
            root_tab.resize(SB61_MT_FILE);
            if (!blob.inflate_into(root_tab.data(), root_tab.size(), why)) return false;
            b_alu = alloc(SB61_MT_TOTAL);
            if (b_alu) std::memcpy(b_alu.cpu, root_tab.data(), SB61_MT_TOTAL);
        } else {
            b_alu = alloc(blob.raw_bytes());
            if (b_alu && !blob.inflate_into(b_alu.cpu, b_alu.bytes, why)) return false;
        }
        if (!b_alu) *why = "out of GPU memory (rounding tables)";
        return (bool)b_alu;
    };
    if (!opt.fast || dev.exact_masks()) {
        std::string why;
        if (!load_tables(&why)) {
            if (!opt.fast) return fail(why);
            free_buf(b_alu);
            dev.drop_exact_masks(why);
        }
    }
    const bool exact_masks = !opt.fast || dev.exact_masks();
    const int mask_tables = opt.fast && exact_masks ? 1 : 0;
    if (!b_alu) b_alu = alloc(16);   // fast kernels: bound but never read
    if (!b_alu) return fail("out of GPU memory");
    if (exact_masks) {               // what the mask passes would compute again and again (gpu/mfm61_passes.h)
        const sb61_alu_t A = (sb61_alu_t)b_alu.cpu;
        // the guide's square roots, per frame; the noise LUT's row 0 at every position
        lut.resize((size_t)(80 + N * SB61_QT_FLOATS + SB61_LT_N * 4));
        for (int k = 0; k < N; ++k)
            for (int c = 0; c < 4; ++c)
                for (int r = 0; r < 1024; ++r) {
                    float *t = &lut[(size_t)(80 + k * SB61_QT_FLOATS + (c * 1024 + r) * 2)];
                    if (mask_tables) {
                        t[0] = sb61_max(0.0f, sb61_mad((float)r, s.gains[k][c], s.blt[k][c]));
                        t[1] = sb61_mt_sqrt(root_tab.data() + SB61_MT_TOTAL, t[0]);
                    } else {
                        sb61_raw_sqrt(A, (float)r, s.gains[k][c], s.blt[k][c], t[0], t[1]);
                    }
                }
        std::vector<uint8_t>().swap(root_tab);
        float nsb[4];
        nsb61(nsb);
        for (int q = 0; q < SB61_LT_N; ++q) {
            Sb61Fix fx;
            fx.i0 = (q - 256) >> 8;
            fx.k = (q - 256) & 255;
            sb61_sample_lut_at(lut.data(), fx, sb61_mad(0.0f, nsb[1], nsb[3]), &lut[(size_t)(80 + N * SB61_QT_FLOATS + 4 * q)]);
        }
        // the rejection's reference sample: its weights and positions per column and row, behind the coordinates
        const Sb61DilateP d = dilate_params61(s);
        tcx.resize((size_t)GW * 5);
        tcy.resize((size_t)GH * 5);
        for (int x = 0; x < GW; ++x) sb61_bicubic_axis(A, mask_tables != 0, tcx[(size_t)x], d.ts[0], d.ts[2], &tcx[(size_t)(GW + 4 * x)]);
        for (int y = 0; y < GH; ++y) sb61_bicubic_axis(A, mask_tables != 0, tcy[(size_t)y], d.ts[1], d.ts[3], &tcy[(size_t)(GH + 4 * y)]);
    }
    auto reject_params = [&](int gx, int gy) {
        Sb61RejectP r = reject_params61(s, gx, gy, uw, uh);
        r.ax = exact_masks ? 1 : 0;
        r.lt = exact_masks ? 80 + N * SB61_QT_FLOATS : 0;
        r.mt = mask_tables;
        return r;
    };
    auto accum_params = [&]() {
        Sb61AccumP a = accum_params61(s);
        a.mt = mask_tables;
        return a;
    };
    auto guide_params = [&](int k, int mode) {
        Sb61GuideP g = guide_params61(s, k, mode);
        g.qt = exact_masks ? 80 + k * SB61_QT_FLOATS : 0;
        g.mt = mask_tables;
        return g;
    };
    auto host_buf = [&](const void *src, size_t bytes) -> SbBuf61 {
        SbBuf61 b = alloc(bytes);
        if (b && src) std::memcpy(b.cpu, src, bytes);
        return b;
    };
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
    const size_t dil_step = align256(gpx), flow_step = align256(flow_bytes);
    // one buffer each, frame k at k steps (the base frame's part, 0, is never read)
    const SbBuf61 b_dil_all = alloc(dil_step * (size_t)N), b_flow_all = alloc(flow_step * (size_t)N);
    if (!b_dil_all || !b_flow_all) return fail("out of GPU memory (masks / flow)");
    for (int k = 0; k < N; ++k) {
        if (!wr) {   // the 6.1 kernel covariance is read by the 6.1 merges only
            b_cov[(size_t)k] = alloc(gpx * 6);
            if (!b_cov[(size_t)k]) return fail("out of GPU memory (covariance)");
        }
        if (k == 0) continue;
        b_dil[(size_t)k] = b_dil_all.view(dil_step * (size_t)k, gpx);
        b_flow[(size_t)k] = b_flow_all.view(flow_step * (size_t)k, flow_bytes);
    }
    for (SbBuf61 &b : b_rej) {
        b = alloc(gpx);
        if (!b) return fail("out of GPU memory (rejection)");
    }
    T.step("device buffers + tables");
    // ------------------------------------------------------------ Wronski merge: its own per-shot setup
    // domain = the view (RGGB / BGGR); per view site s = (y & 1) * 2 + (x & 1) of frame k its DN table: the earlier
    // pipeline's loader, max(0, f32((v + 1e-4 - black) / (white - black)) x f32(wb[c] / wb[G])) with wb = the base frame's
    // cam_mul (x the 6.1 exposure gain X_base / X_k when not 1); the rows stored un-white-balanced (x wb[G] / wb[c])
    Sb61WrP WP;
    std::memset(&WP, 0, sizeof WP);
    SbBuf61 b_dnl_all;
    std::vector<SbBuf61> b_dnl(wr ? (size_t)N : 0);
    std::vector<int> dnl_at(wr ? (size_t)N : 0, 0);   // frames with equal tables (black levels, gain) share one
    if (wr) {
        // GAT noise model: per channel R, G, B the NoiseProfile plane (the last one when fewer), f32, summed in f32 / 3
        if (f0.noise_pairs < 1) return fail("Wronski merge: no noise model (NoiseProfile)");
        float sa = 0.0f, sb = 0.0f;
        for (int c = 0; c < 3; ++c) {
            const int pl = std::min(c, std::min(3, f0.noise_pairs) - 1);
            sa += (float)f0.noise_prof[2 * pl];
            sb += (float)f0.noise_prof[2 * pl + 1];
        }
        const float wr_alpha = sa / 3.0f, wr_beta = sb / 3.0f;
        if (!(wr_alpha > 0.0f) || !std::isfinite(wr_alpha) || !std::isfinite(wr_beta))
            return fail("Wronski merge: no usable noise model (NoiseProfile)");
        int min_iso_w = fm[0].iso;
        for (const Frame61 &f : fm) min_iso_w = std::min(min_iso_w, f.iso);
        int vc[4];   // channel of view site
        for (int q = 0; q < 4; ++q) vc[q] = f0.cfa[((q >> 1) + cy0) & 1][((q & 1) + cx0) & 1];
        // white balance: the base frame's LibRaw cam_mul (RawFrame::cam_mul, what that pipeline's loader merges and
        // stores with); without it f32(1 / AsShotNeutral)
        float wbx[3] = {s.wb[0], s.wb[1], s.wb[2]};
        if (f0.cam_mul[0] > 0.0f && f0.cam_mul[1] > 0.0f && f0.cam_mul[2] > 0.0f && std::isfinite(f0.cam_mul[0]) &&
            std::isfinite(f0.cam_mul[1]) && std::isfinite(f0.cam_mul[2]))
            for (int c = 0; c < 3; ++c) wbx[c] = f0.cam_mul[c];
        const float wbg = wbx[1];
        float site_wb[4];
        for (int q = 0; q < 4; ++q) site_wb[q] = wbx[vc[q]] / wbg;
        const float whitef = (float)f0.white;
        struct Key { float bl[4], gain; };
        std::vector<Key> made;
        const size_t dnl_bytes = (size_t)4 * 65536 * 4;
        for (int k = 0; k < N; ++k) {
            float bl[4];
            for (int q = 0; q < 4; ++q) bl[q] = frames[(size_t)k].black[(((q >> 1) + cy0) & 1) * 2 + (((q & 1) + cx0) & 1)];
            for (int q = 0; q < 4; ++q)
                if (!(whitef - bl[q] > 0.0f)) return fail("Wronski merge: the white level must exceed the black levels");
            const float gain = x_exposure61(fm[0], min_iso_w) / x_exposure61(fm[(size_t)k], min_iso_w);
            if (!(gain > 0.0f) || !std::isfinite(gain)) return fail("Wronski merge: frame " + std::to_string(k + 1) + " has no usable exposure");
            Key key;
            std::memcpy(key.bl, bl, sizeof bl);
            key.gain = gain;
            size_t at = 0;
            while (at < made.size() && std::memcmp(&made[at], &key, sizeof key) != 0) ++at;
            dnl_at[(size_t)k] = (int)at;
            if (at < made.size()) continue;
            made.push_back(key);
        }
        b_dnl_all = alloc_uncleared(dnl_bytes * made.size());
        if (!b_dnl_all) return fail("out of GPU memory (Wronski merge: DN tables)");
        for (int k = 0; k < N; ++k) b_dnl[(size_t)k] = b_dnl_all.view(dnl_bytes * (size_t)dnl_at[(size_t)k], dnl_bytes);
        for (size_t n = 0; n < made.size(); ++n) {
            const float *bl = made[n].bl, gain = made[n].gain;
            float *t = (float *)b_dnl_all.cpu + n * 4 * 65536;
            par61::rows(4, 1, [&](int qa, int qb) {
            for (int q = qa; q < qb; ++q) {
                const float denom = whitef - bl[q];
                for (int d = 0; d < 65536; ++d) {
                    float v = ((float)d + 1e-4f - bl[q]) / denom;   // the loader's +1e-4 on the sensor value
                    v *= site_wb[q];
                    if (!std::isfinite(v)) v = 0.0f;
                    v = std::max(v, 0.0f);
                    if (gain != 1.0f) v = v * gain;
                    t[(size_t)q * 65536 + (size_t)d] = v;
                }
            }
            });
        }
        WP.W = W; WP.H = H; WP.gw = GW; WP.gh = GH; WP.ow = VW; WP.oh = VH;
        WP.GW = GW; WP.GH = GH; WP.tw = L.tw; WP.th = L.th;
        for (int q = 0; q < 4; ++q) {
            WP.cfa[q] = vc[q];
            if (vc[q] == 0) { WP.ry = q >> 1; WP.rx = q & 1; }
            if (vc[q] == 2) { WP.by = q >> 1; WP.bx = q & 1; }
        }
        WP.blue_top = WP.by == 0 ? 1 : 0;
        WP.diag = vc[0] == 1 ? 1 : 0;
        WP.alpha = wr_alpha;
        WP.beta = wr_beta;
        WP.k_detail = std::min(0.40f, std::max(0.05f, opt.wr_k_detail));
        WP.k_denoise = std::min(4.0f, std::max(0.0f, opt.wr_k_denoise));
        res.wr_k_detail = WP.k_detail;
        res.wr_k_denoise = WP.k_denoise;
        WP.D_th = 0.76f;
        WP.D_tr = 1.12f;
        WP.k_stretch = 3.0f;
        WP.k_shrink = 1.0f;
        WP.scale = (float)S;
        // the stored rows un-white-balanced (dng_unwhiten_gains: wb[G] / wb[R], 1, wb[G] / wb[B])
        WP.sg[0] = wbg / wbx[0];
        WP.sg[1] = 1.0f;
        WP.sg[2] = wbg / wbx[2];
        res.wr_alpha = WP.alpha;
        res.wr_beta = WP.beta;
        for (int c = 0; c < 3; ++c) res.wr_sg[c] = WP.sg[c];
    }
    if (wr) T.step("Wronski merge tables");
    // ---- Learned Robustness: what its inputs need of the shot; per frame the black levels and scales
    std::unique_ptr<LearnedNet61> learned_net;
    std::unique_ptr<LearnedStage61> learned;
    Sb61LrP LP;
    std::memset(&LP, 0, sizeof LP);
    std::vector<std::array<float, 8>> learned_level((size_t)N);   // black levels x 4, scales x 4
    if (learned_want) {
        if (learned_load.valid()) learned_net = learned_load.get();
        if (learned_net) {
            LP.W = W; LP.GW = GW; LP.GH = GH; LP.tw = L.tw; LP.th = L.th;
            LP.na = (float)f0.noise_s;
            LP.nb = (float)f0.noise_o;
            int min_iso_l = fm[0].iso;
            for (const Frame61 &f : fm) min_iso_l = std::min(min_iso_l, f.iso);
            for (int q = 0; q < 4; ++q) {   // place in the quad -> plane: R, G in R's row, G in B's row, B
                const int row = q >> 1, c = WP.cfa[q], plane = c == 0 ? 0 : (c == 2 ? 3 : (WP.cfa[q ^ 1] == 0 ? 1 : 2));
                const int site = ((row + cy0) & 1) * 2 + (((q & 1) + cx0) & 1);
                LP.site[plane] = q;
                LP.wb[plane] = 1.0f / WP.sg[c];
                for (int k = 0; k < N; ++k) {
                    const float bl = frames[(size_t)k].black[site];
                    const float gain = k == 0 ? 1.0f : x_exposure61(fm[0], min_iso_l) / x_exposure61(fm[(size_t)k], min_iso_l);
                    learned_level[(size_t)k][(size_t)plane] = bl;
                    learned_level[(size_t)k][(size_t)(4 + plane)] = LP.wb[plane] * gain / ((float)f0.white - bl);
                }
            }
            for (int c = 0; c < 4; ++c) {
                LP.br[c] = learned_level[0][(size_t)c];
                LP.sr[c] = learned_level[0][(size_t)(4 + c)];
            }
            learned.reset(new LearnedStage61(dev, *learned_net, GW, GH));
            if (!learned->init((size_t)L.tw * L.th)) {
                learned.reset();
                learned_why = "not enough memory";
            }
        }
        if (!learned) res.learned_note = learned_why.empty() ? "it cannot be loaded" : learned_why;
        T.step("learned robustness: loading");
    }
    lap(EngineResult::kTSetup);

    // ------------------------------------------------------------ alignment (worker threads)
    int min_iso = fm[0].iso;
    for (const Frame61 &f : fm) min_iso = std::min(min_iso, f.iso);
    std::vector<int> gox((size_t)N, 0), goy((size_t)N, 0);
    if (opt.grid_offset)
        for (int k = 1; k < N; ++k) {
            ra61::default_grid_offset(k, L.stride, gox[(size_t)k], goy[(size_t)k]);
            // Separate Frame 1 and 3 Grids: the table puts frame 3 (and 13, 23 ..) at +0.46 stride vertically, the same
            // grid rows as frame 1's -0.48 stride (-4 / +4 at stride 8); -0.375 stride (-3) gives frames 1 .. 8 distinct
            // grid rows and columns. Every user of gox / goy (aligner, flow lookups, band windows) sees the same offset.
            if (opt.grid_offset_fix3 && (k - 1) % 10 == 2) goy[(size_t)k] = (int)std::round(-0.375f * (float)L.stride);
        }
    std::string go_diag;   // the diagnostics line: each comparison frame's grid offset (x, y) in alignment pixels
    if (opt.grid_offset) {
        go_diag = "  tile grid offsets (stride " + std::to_string(L.stride) + (opt.grid_offset_fix3 ? ", frame 3 separated):" : "):");
        for (int k = 1; k < N; ++k)
            go_diag += " " + std::to_string(k) + " (" + std::to_string(gox[(size_t)k]) + "," + std::to_string(goy[(size_t)k]) + ")";
        go_diag += "\n";
    }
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
    AP.prealign = opt.prealign;
    std::vector<a61::GlobalRigid> gmo((size_t)N);   // Global Pre-Alignment: each frame's motion (diagnostics)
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
        T.step("base frame pyramid");
        // one frame after another on a thread of its own (the passes of the frames already aligned run meanwhile); every
        // step of a frame is spread over all cores (par61::rows). The tiles of a step do not depend on each other, so the
        // flow is the same for any number of cores, and only one frame's pyramid is in memory
        res.align_threads = opt.align_threads > 0 ? opt.align_threads : (int)std::max(1u, std::thread::hardware_concurrency());
        workers.emplace_back([&] {
                par61::raise_thread();
                for (;;) {
                    const int k = next.fetch_add(1);
                    if (k >= N || stop.load()) return;
                    const double ta = now_s();
                    std::string err;
                    std::vector<uint16_t> tex;
                    Prof61 ap;
                    try {
                        std::vector<float> theta;   // Rigid Flow: each tile's rotation
                        const ra63::Flow fl = a61::align_frame(base_pyr, mk(k), AP, nullptr, gox[(size_t)k], goy[(size_t)k],
                                                                 opt.rigid_flow ? &theta : nullptr, &gmo[(size_t)k], &ap);
                        Steps61 at(&ap);
                        ra61::TileField t;
                        t.x0 = fl.field.x0;
                        t.y0 = fl.field.y0;
                        t.w = fl.field.w;
                        t.h = fl.field.h;
                        for (int c = 0; c < 3; ++c) t.p[c] = fl.field.p[c];
                        tex = ra61::flow_texture61(t, (float)GW, (float)GH, 0, opt.rigid_flow ? &theta : nullptr, L.stride);
                        at.step("flow texture");
                        if (tex.size() * 2 != flow_bytes) err = "flow texture size";
                    } catch (const std::exception &e) {
                        err = e.what();
                    }
                    if (err.empty()) std::memcpy(b_flow[(size_t)k].cpu, tex.data(), flow_bytes);
                    std::lock_guard<std::mutex> lk(mu);
                    align_cpu += now_s() - ta;
                    res.align_steps.add(ap);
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
    std::string mask_diag;
    const double tf0 = now_s();
    dev.guide(guide_params(0, 0), b_alu, b_pk[0], b_lut, b_tcx, b_tcy, b_g0, wr ? b_lut : b_cov[0]);
    dev.commit();
    for (int k = 1; k < N; ++k) {
        {
            T.step("per-frame passes: submitting");
            std::unique_lock<std::mutex> lk(mu);
            cv.wait(lk, [&] { return fstate[(size_t)k] != 0; });
            T.step("per-frame passes: waiting for the alignment");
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
        if (wr)   // the guide only (the kernel covariance is read by the 6.1 merges alone; mode 0 = the same guide)
            dev.guide(guide_params(k, 0), b_alu, b_pk[(size_t)k], b_lut, b_tcx, b_tcy, ga, b_lut);
        else
            dev.guide(guide_params(k, 1), b_alu, b_pk[(size_t)k], b_lut, b_tcx, b_tcy, ga, b_cov[(size_t)k]);
        if (opt.robustness_off) {
            // Robustness off: nothing rejected. The frame weight is what the dilation writes for an all-zero rejection
            // (1 - 0 / 3 = 1, stored 255), so accumulation and both merges see every frame fully kept. Host-visible
            // buffers, written before this frame's passes are committed.
            std::memset(rej.cpu, 0, gpx);
            std::memset(b_dil[(size_t)k].cpu, 255, gpx);
        } else {
            dev.reject(reject_params(gx, gy), b_alu, b_g0, ga, b_flow[(size_t)k], b_unb, b_lut, b_tcx, b_tcy,
                       rej);
            dev.dilate(dilate_params61(s), b_alu, rej, b_tcx, b_tcy, b_dil[(size_t)k]);
        }
        if (!learned) dev.accum(accum_params(), b_alu, b_dil[(size_t)k], b_tcx, b_tcy, b_accw);
        dev.commit();
        if (learned) {
            T.step("per-frame passes: submitting");
            Sb61LrP p = LP;
            fso61(s, gx, gy, p.fso);
            rg61(s, gx, gy, p.rg);
            for (int c = 0; c < 4; ++c) {
                p.bc[c] = learned_level[(size_t)k][(size_t)c];
                p.sc[c] = learned_level[(size_t)k][(size_t)(4 + c)];
            }
            std::string why;
            if (!learned->frame(p, b_dn[0], b_dn[(size_t)k], b_flow[(size_t)k], b_tcx, b_tcy, b_dil[(size_t)k], &why)) {
                join_workers();
                return fail("GPU: " + why);
            }
            T.step("learned robustness");
        }
    }
    join_workers();
    if (learned) {   // all weights are final: accumulate them
        learned->finish();
        res.learned_tiles = learned->tiles();
        res.learned_net_s = learned->seconds();
        if (learned->failed()) res.learned_note = learned->why();
        learned.reset();
        learned_net.reset();
        for (int k = 1; k < N; ++k) dev.accum(accum_params(), b_alu, b_dil[(size_t)k], b_tcx, b_tcy, b_accw);
        dev.commit();
        T.step("learned robustness");
    }
    res.align_cpu = align_cpu;
    if (!wr) dev.guide(guide_params(0, 2), b_alu, b_pk[0], b_lut, b_tcx, b_tcy, b_g0, b_cov[0]);
    T.step("per-frame passes: submitting");
    {
        std::string why;
        if (!dev.wait(&why)) return fail("GPU: " + why);
    }
    T.step("per-frame passes: waiting for the device");
    {
        const double t = now_s();
        res.t[EngineResult::kTAlign] = N > 1 ? align_end - tf0 : 0.0;
        res.t[EngineResult::kTFrames] = t - tf0;   // wall: alignment overlapped with the passes
        tl = t;
    }
#ifndef SB61_FAST
    // the GPU's mask against the same rules on the CPU, on a few rows of the last frame's passes and of the sum of all
    // frames: each pass is checked on the GPU's own inputs, so one wrong value is counted where it arises
    if (opt.fast && exact_masks && N > 1 && dev.gpu_seconds >= 0.0) {
        const int k = N - 1, rows = 6;
        const sb61_alu_t A = (sb61_alu_t)b_alu.cpu;
        const Sb61GuideP gp = guide_params(k, 0);
        const Sb61RejectP rp = reject_params(gox[(size_t)k], goy[(size_t)k]);
        const Sb61DilateP dp = dilate_params61(s);
        const Sb61AccumP ap = accum_params();
        const uint16_t *g0 = (const uint16_t *)b_g0.cpu, *gk = (const uint16_t *)b_ga[k & 1].cpu;
        const uint8_t *rj = (const uint8_t *)b_rej[keep_rej ? (size_t)k : (size_t)(k & 1)].cpu;
        const uint8_t *dl = (const uint8_t *)b_dil[(size_t)k].cpu, *aw = (const uint8_t *)b_accw.cpu;
        const float *lt = (const float *)b_lut.cpu;
        std::atomic<int> bad[4];
        for (auto &b : bad) b = 0;
        const bool own = !opt.robustness_off && res.learned_tiles < 0;   // the 6.1 rejection made the weights
        par61::rows(rows * 16, 1, [&](int a, int b) {
            for (int j = a; j < b; ++j) {
                const int y = (GH - 1) * (2 * (j / 16) + 1) / (2 * rows);
                for (int x = GW * (j % 16) / 16; x < GW * (j % 16 + 1) / 16; ++x) {
                    const size_t i = (size_t)y * GW + x;
                    float o0[4], o1[3];
                    sb61_guide_pixel(A, gp, (const uint8_t *)b_pk[(size_t)k].cpu, lt, x, y, tcx[(size_t)x], tcy[(size_t)y], o0, o1);
                    for (int c = 0; c < 4; ++c)
                        if (gk[i * 4 + c] != (uint16_t)sb61_h(o0[c])) { ++bad[0]; break; }
                    if (own) {
                        const sb61_u32 r = sb61_reject_pixel(A, rp, g0, gk, (const uint16_t *)b_flow[(size_t)k].cpu,
                                                          (const uint8_t *)b_unb.cpu, lt, tcx[(size_t)x], tcy[(size_t)y],
                                                          &tcx[(size_t)(GW + 4 * x)], &tcy[(size_t)(GH + 4 * y)]);
                        if (rj[i] != (uint8_t)r) ++bad[1];
                        if (dl[i] != (uint8_t)sb61_to_unorm8(sb61_dilate_pixel(A, dp, rj, tcx[(size_t)x], tcy[(size_t)y]))) ++bad[2];
                    }
                    sb61_u32 sum = 0;
                    for (int f = 1; f < N; ++f)
                        sum = sb61_accum_pixel(A, ap, (const uint8_t *)b_dil[(size_t)f].cpu, tcx[(size_t)x], tcy[(size_t)y], sum);
                    if (aw[i] != (uint8_t)sum) ++bad[3];
                }
            }
        });
        char b[256];
        std::snprintf(b, sizeof b,
                      "  robustness mask, GPU against the exact rules (%d of %d rows): %d comparison image, %d rejection, %d dilated, "
                      "%d summed values differ of %d each\n", rows, GH, bad[0].load(), bad[1].load(), bad[2].load(), bad[3].load(), rows * GW);
        mask_diag = b;
        T.step("robustness mask self-check");
    }
#endif
    if (opt.fast) {   // the merges use the fast kernels: the tables' memory goes before theirs is needed
        free_buf(b_alu);
        b_alu = alloc(16);
        if (!b_alu) return fail("out of GPU memory");
    }
    free_buf(b_g0);
    free_buf(b_ga[0]);
    free_buf(b_ga[1]);
    if (wr)   // the Wronski merge reads the u16 views; the packed frames have served the alignment and the guides
        for (SbBuf61 &b : b_pk) free_buf(b);

    // ------------------------------------------------------------ masks
    struct Side {   // the PNG's thread; joined on every way out
        std::thread t;
        bool ok = false;
        ~Side() { join(); }
        void join() { if (t.joinable()) t.join(); }
    } png;
    std::string png_file;
    if (keep_rej) {
        auto emit = [&](const char *kind, int k, const uint8_t *px) {
            if (opt.on_mask) opt.on_mask(kind, k, px, GW, GH);
        };
        for (int k = 1; k < N; ++k) {
            const uint8_t *r = (const uint8_t *)b_rej[(size_t)k].cpu, *d = (const uint8_t *)b_dil[(size_t)k].cpu;
            emit("rej", k, r);
            emit("dil", k, d);
        }
        const uint8_t *a = (const uint8_t *)b_accw.cpu;
        emit("accw", 0, a);
        if (!opt.mask_prefix.empty() && N > 1) {
            png_file = opt.mask_prefix + "_fraction_of_frames_merged.png";
            png.t = std::thread([&png, m = std::vector<uint8_t>(a, a + gpx), gpx, N, orient0, GW, GH, f = png_file]() mutable {
            par61::raise_thread();
            try {
            for (size_t i = 0; i < gpx; ++i) {   // (masks are saved on request only)
                const float frac = (((float)m[i] / 255.0f) * 25.0f) / (float)(N - 1);
                m[i] = u8r(std::min(1.0f, std::max(0.0f, frac)) * 255.0f);
            }
            // the PNG carries no orientation tag: store it upright, as the photo is shown (TIFF Orientation 1 .. 8;
            // display pixel (x, y) of the W' x H' image reads stored pixel (sx, sy) of the GW x GH mask)
            const int o = (orient0 >= 1 && orient0 <= 8) ? orient0 : 1;
            const bool swap = o >= 5;
            const int DW = swap ? GH : GW, DH = swap ? GW : GH;
            std::vector<uint8_t> up(o == 1 ? 0 : gpx);
            if (o != 1)
                for (int y = 0; y < DH; ++y)
                    for (int x = 0; x < DW; ++x) {
                        int sx = x, sy = y;
                        switch (o) {
                        case 2: sx = GW - 1 - x; break;
                        case 3: sx = GW - 1 - x; sy = GH - 1 - y; break;
                        case 4: sy = GH - 1 - y; break;
                        case 5: sx = y; sy = x; break;
                        case 6: sx = y; sy = GH - 1 - x; break;
                        case 7: sx = GW - 1 - y; sy = GH - 1 - x; break;
                        case 8: sx = GW - 1 - y; sy = x; break;
                        default: break;
                        }
                        up[(size_t)y * DW + x] = m[(size_t)sy * GW + sx];
                    }
            png.ok = write_png_gray8(f, o == 1 ? m.data() : up.data(), DW, DH);
            } catch (...) {}
            });
        }
        for (int k = 1; k < N && k < (int)b_rej.size(); ++k) free_buf(b_rej[(size_t)k]);
        lap(EngineResult::kTWrite);
    }

    // ------------------------------------------------------------ bands: merge, base merge, denoise, final
    const int HB = 8 * S;                                    // halo rows (the three denoise passes read +- 7 S rows)
    const int BR = std::max(16, std::min(VH, sr ? std::min(256, opt.band_rows) : opt.band_rows));
    const int BX = BR + 2 * HB;                              // band buffer rows
    SbBuf61 b_acc[2], b_pa[2], b_pb[2], b_out[2];
    for (int i = 0; i < 2; ++i) {
        if (wr) {   // the Wronski merge's band buffers are below
            b_out[i] = alloc_uncleared((size_t)VW * BR * 6);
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
        par61::zero(b_acc[set].cpu, (size_t)TWs * n * 12);   // set bi & 1 was last used by band bi - 2: finished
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
    // ---- Wronski merge bands: per frame (comparison frames 1 .. N - 1, then the base frame) the kernel covariance of the
    // quad rows the band's merge reads (window from the frame's 6.1 vertical flow); then all frames merged in one pass
    SbBuf61 b_kcov[2];
    std::vector<std::vector<float>> vlo((size_t)N), vhi((size_t)N);   // per flow-texture row: min / max vertical flow
    auto wr_window = [&](int k, int y0, int y1, int &wa, int &wb) {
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
        // quad row read at viewport row y with vertical flow f (texture units): ~ (y + 0.5) / VH + f) x GH - 0.5 and the
        // row below; 3 / 4 rows of margin
        const double m0 = (double)toy[(size_t)y0] + lo, m1 = (double)toy[(size_t)y1 - 1] + hi;
        wa = (int)std::min<double>(GH - 1, std::max<double>(0, std::floor(m0 * GH - 0.5) - 3));
        wb = (int)std::min<double>(GH - 1, std::max<double>(0, std::floor(m1 * GH - 0.5) + 4));
    };
    if (wr && !sr) {
        for (int k = 1; k < N; ++k) {
            // Rigid Flow: how far a pixel can lie from the centre of the tile it looks up (guide px), over the frame
            float rmx = 0.0f, rmy = 0.0f;
            if (opt.rigid_flow) {
                const Sb61MergeP &P = MP[(size_t)k];
                for (float t : tox) {
                    const float z = sb61_zoom_tc(t);
                    const int i = sb61_nearest_index(sb61_mad(z, P.fso[0], P.fso[2]), L.tw);
                    rmx = std::max(rmx, std::fabs(z * (float)GW - (P.rg[0] * (float)i + P.rg[1])));
                }
                for (float t : toy) {
                    const float z = sb61_zoom_tc(t);
                    const int i = sb61_nearest_index(sb61_mad(z, P.fso[1], P.fso[3]), L.th);
                    rmy = std::max(rmy, std::fabs(z * (float)GH - (P.rg[0] * (float)i + P.rg[2])));
                }
            }
            const uint16_t *fl = (const uint16_t *)b_flow[(size_t)k].cpu;
            vlo[(size_t)k].assign((size_t)L.th, 0.0f);
            vhi[(size_t)k].assign((size_t)L.th, 0.0f);
            for (int r = 0; r < L.th; ++r) {
                float lo = 0.0f, hi = 0.0f;
                for (int c = 0; c < L.tw; ++c) {
                    const float v = sb61_h2f((sb61_u32)fl[((size_t)r * L.tw + c) * 4 + 1]);
                    if (!std::isfinite(v)) return fail("Wronski merge: frame " + std::to_string(k + 1) + " has a non-finite flow");
                    float ext = 0.0f;   // the rotation's largest vertical share inside the tile (sb61_flow_at)
                    if (opt.rigid_flow) {
                        const float sn = std::fabs(sb61_h2f((sb61_u32)fl[((size_t)r * L.tw + c) * 4 + 3]));
                        if (!std::isfinite(sn)) return fail("Wronski merge: frame " + std::to_string(k + 1) + " has a non-finite flow");
                        ext = (sn * rmx + sn * sn * (0.5f + 0.125f * sn * sn) * rmy) / (float)GH;
                    }
                    lo = c == 0 ? v - ext : std::min(lo, v - ext);
                    hi = c == 0 ? v + ext : std::max(hi, v + ext);
                }
                vlo[(size_t)k][(size_t)r] = lo;
                vhi[(size_t)k][(size_t)r] = hi;
            }
        }
        int max_rows = 1;
        size_t max_cov = 0;   // bytes of a band's windows together
        for (int bi = 0; bi < nbands; ++bi) {
            int y0, rows, e0, e1;
            band_rows_of(bi, y0, rows, e0, e1);
            size_t sum = 0;
            for (int k = 0; k < N; ++k) {
                int wa, wb;
                wr_window(k, y0, y0 + rows, wa, wb);
                max_rows = std::max(max_rows, wb - wa + 1);
                sum += align256((size_t)GW * (wb - wa + 1) * 12);
            }
            max_cov = std::max(max_cov, sum);
        }
        res.wr_window_rows = max_rows;
        for (int i = 0; i < 2; ++i) {
            b_kcov[i] = alloc_uncleared(max_cov);
            if (!b_kcov[i]) return fail("out of GPU memory (Wronski merge bands)");
        }
    }
    auto enqueue_wr_band = [&](int bi) {
        int y0, rows, e0, e1;
        band_rows_of(bi, y0, rows, e0, e1);
        const int set = bi & 1;
        Sb61WrP P = WP;       // set bi & 1 was last used by band bi - 2: finished
        P.y0 = y0;
        P.rows = rows;
        std::vector<Sb61WrF> fr((size_t)N);
        size_t cov_at = 0;
        for (int j = 1; j <= N; ++j) {   // the comparison frames in order, then the base frame (no flow, no weight: its
            const int k = j < N ? j : 0;   // kernel is its own covariance alone, no accumulated weights, no boost)
            int wa, wb;
            wr_window(k, y0, y0 + rows, wa, wb);
            Sb61WrF &f = fr[(size_t)j - 1];
            std::memset(&f, 0, sizeof f);
            for (int i = 0; i < 4; ++i) {
                f.fso[i] = k > 0 ? MP[(size_t)k].fso[i] : 0.0f;
                f.rg[i] = k > 0 ? MP[(size_t)k].rg[i] : 0.0f;
            }
            P.py0 = f.py0 = wa;
            P.prows = f.prows = wb - wa + 1;
            f.dn_o = (int)(dn_step / 2 * (size_t)k);
            f.dnl_o = dnl_at[(size_t)k] * 4 * 65536;
            f.flow_o = (int)(flow_step / 2 * (size_t)k);
            f.mask_o = (int)(dil_step * (size_t)k);
            f.cov_o = (int)(cov_at / 4);
            const size_t cov_bytes = (size_t)GW * f.prows * 12;
            dev.wr_cov(P, b_dn[(size_t)k], b_dnl[(size_t)k], b_kcov[set].view(cov_at, cov_bytes));
            cov_at += align256(cov_bytes);
        }
        dev.wr_merge(P, fr.data(), N, b_alu, b_dn_all, b_dnl_all, b_flow_all, b_dil_all, b_kcov[set], b_tox, b_toy, b_out[set]);
        dev.commit();
    };
    // ---- SR merge bands: windows of output rows with HB rows of margin; y, the gradient and its smoothed form in float
    // (one set: the queue runs the bands one after another)
    SbBuf61 b_sy, b_sg, b_st, b_green, b_colour, b_ssum;
    std::vector<Sb61WrF> sr_f(sr ? (size_t)N : 0);
    for (int j = 1; sr && j <= N; ++j) {   // the comparison frames in order, then the base frame
        const int k = j < N ? j : 0;
        Sb61WrF &f = sr_f[(size_t)j - 1];
        std::memset(&f, 0, sizeof f);
        for (int i = 0; i < 4; ++i) {
            f.fso[i] = k > 0 ? MP[(size_t)k].fso[i] : 0.0f;
            f.rg[i] = k > 0 ? MP[(size_t)k].rg[i] : 0.0f;
        }
        f.dn_o = (int)(dn_step / 2 * (size_t)k);
        f.dnl_o = dnl_at[(size_t)k] * 4 * 65536;
        f.flow_o = (int)(flow_step / 2 * (size_t)k);
        f.mask_o = (int)(dil_step * (size_t)k);
    }
    auto sr_window = [&](int y0, int rows) {   // rows [y0, y0 + rows) with their margins
        const int e0 = std::max(0, y0 - HB), e1 = std::min(VH, y0 + rows + HB);
        Sb61SrP P;
        std::memset(&P, 0, sizeof P);
        P.w = WP;
        P.w.y0 = e0;
        P.w.rows = e1 - e0;
        P.ra = std::max(0, e0 / 2 - 5);
        P.nr = std::min(H, e1 / 2 + 6) - P.ra;
        P.out0 = y0 - e0;
        P.outn = rows;
        return P;
    };
    // the gradient (raw) or A^T W A in, into g
    auto sr_grad = [&](Sb61SrP P, bool raw, const SbBuf61 &in, const SbBuf61 &g) {
        P.raw = raw ? 1 : 0;
        dev.sr_gradient(P, sr_f.data(), N, b_alu, b_dn_all, b_dnl_all, b_flow_all, b_dil_all, b_tox, b_toy, in, g);
    };
    if (sr) {
        const size_t row = (size_t)VW * 12;
        const int raw_rows = BX / 2 + 12;
        b_sy = alloc_uncleared(row * BX);
        b_sg = alloc_uncleared(row * BX);
        b_st = alloc_uncleared(row * BX);
        b_green = alloc_uncleared((size_t)W * raw_rows * 4);
        b_colour = alloc_uncleared((size_t)W * raw_rows * 12);
        // the step lengths of the whole image from strips of rows: 64 of every 512. A step's gradient g, its smoothed form
        // s and A^T W A s: a = <g, s> / <s, A^T W A s>
        const int SR = std::min(64, VH), every = 512, strips = std::max(1, (VH - SR) / every + 1), SX = SR + 2 * HB;
        b_ssum = alloc_uncleared((size_t)strips * align256((size_t)SR * 8));
        SbBuf61 b_s2 = alloc_uncleared(row * SX), b_s3 = alloc_uncleared(row * SX);
        if (!b_sy || !b_sg || !b_st || !b_green || !b_colour || !b_ssum || !b_s2 || !b_s3) return fail("out of GPU memory (SR merge bands)");
        for (int step = 0; step < 2; ++step) {
            for (int i = 0; i < strips; ++i) {
                Sb61SrP P = sr_window(i * every, SR);
                dev.sr_start(P, b_dn[0], b_dnl[0], b_green, b_colour, b_sy);
                for (int q = 0; q <= step; ++q) {
                    sr_grad(P, true, b_sy, b_sg);
                    dev.sr_tent(P, b_sg, b_st, b_s2);
                    if (q == step) break;
                    P.a = res.sr_a[q];
                    dev.sr_step(P, b_s2, b_sy);
                }
                sr_grad(P, false, b_s2, b_s3);
                dev.sr_sums(P, b_sg, b_s2, b_s3, b_ssum.view((size_t)i * align256((size_t)SR * 8), (size_t)SR * 8));
                dev.commit();
            }
            std::string why;
            if (!dev.wait(&why)) return fail("GPU: " + why);
            double num = 0.0, den = 0.0;
            for (int i = 0; i < strips; ++i) {
                const float *v = (const float *)((const char *)b_ssum.cpu + (size_t)i * align256((size_t)SR * 8));
                for (int r = 0; r < SR; ++r) { num += v[r * 2]; den += v[r * 2 + 1]; }
            }
            const double a = den > 0.0 ? num / den : 0.0;
            if (!std::isfinite(a) || !(a >= 0.0)) return fail("SR merge: no usable step length");
            res.sr_a[step] = (float)std::min(a, 8.0);
        }
        free_buf(b_s2);
        free_buf(b_s3);
        T.step("SR merge: step lengths");
    }
    auto enqueue_sr_band = [&](int bi) {
        int y0, rows, e0, e1;
        band_rows_of(bi, y0, rows, e0, e1);
        Sb61SrP P = sr_window(y0, rows);
        dev.sr_start(P, b_dn[0], b_dnl[0], b_green, b_colour, b_sy);
        for (int step = 0; step < 2; ++step) {
            sr_grad(P, true, b_sy, b_sg);
            dev.sr_tent(P, b_sg, b_st, b_sg);
            P.a = res.sr_a[step];
            dev.sr_step(P, b_sg, b_sy);
        }
        dev.sr_encode(P, b_sy, b_out[bi & 1]);   // set bi & 1 was last used by band bi - 2: finished
        dev.commit();
    };
    auto enqueue = [&](int bi) { sr ? enqueue_sr_band(bi) : wr ? enqueue_wr_band(bi) : enqueue_band(bi); };
    // DNG (camera RGB = black + (v - black) x AsShotNeutral: the merged values are white-balanced) + preview samples.
    // Wronski merge: its rows already are camera RGB in [0, 65535] (black 0): stored as they are
    const int OW = VW, OH = VH, black = wr ? 0 : 1024, white = wr ? 65535 : 16383;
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
    uint64_t out_hash = 0;   // of all merged samples (diagnostics): equal fingerprints = the same image, bit for bit
    auto emit_rows = [&](const uint16_t *o, int y_from, int rows) -> bool {
        const size_t nv = (size_t)rows * OW * 3;
        T.step("merge bands: submitting");
        if (opt.on_rgb) {
            opt.on_rgb(y_from, rows, o);
            T.step("output rows: DNG encode + write");
        }
        if (!wr) cam.resize(nv);
        const uint16_t *cr = wr ? o : cam.data();   // Wronski merge: the rows are stored as they are
        std::mutex om;
        par61::rows(rows, 32, [&](int ya, int yb) {
            const size_t a = (size_t)ya * OW * 3, b = (size_t)yb * OW * 3;
            uint16_t mx = 0;
            long long zero = 0;
            uint64_t hash = 0;
            for (int y = ya; y < yb; ++y) {
                const uint16_t *v = o + (size_t)y * OW * 3;
                uint32_t z = 0;
                for (int i = 0; i < OW * 3; ++i) { mx = std::max(mx, v[i]); z += v[i] == 0; }
                zero += z;
                hash += row_hash(v, (size_t)OW * 3, (uint64_t)(y_from + y));
            }
            if (!wr)
                for (size_t i = a; i < b; i += 3)
                    for (int c = 0; c < 3; ++c) {
                        const float q = std::nearbyint(1024.0f + ((float)o[i + (size_t)c] - 1024.0f) * neu[c]);
                        cam[i + (size_t)c] = (uint16_t)std::min(16383.0f, std::max(0.0f, q));
                    }
            std::lock_guard<std::mutex> lk(om);
            out_max = std::max<unsigned>(out_max, mx);
            out_zero += zero;
            out_hash += hash;
        });
        T.step("output rows: conversion");
        const double tw0 = now_s();
        const bool ok = opt.dng_path.empty() || dng.write_rows(cr, rows);
        res.t[EngineResult::kTWrite] += now_s() - tw0;
        if (!opt.dng_path.empty()) T.step("output rows: DNG encode + write");
        for (int py = 0; py < PH; ++py) {   // preview samples (nearest)
            const int y = std::min(OH - 1, (int)(((double)py + 0.5) * OH / PH));
            if (y < y_from || y >= y_from + rows) continue;
            for (int px = 0; px < PW; ++px) {
                const int x = std::min(OW - 1, (int)(((double)px + 0.5) * OW / PW));
                const uint16_t *v = &cr[((size_t)(y - y_from) * OW + x) * 3];
                for (int c = 0; c < 3; ++c)
                    plin[((size_t)py * PW + px) * 3 + c] = std::max(0.0f, ((float)v[c] - (float)black) / (float)(white - black));
            }
        }
        return ok;
    };
    // Few-Frame Clean-Up: the rows pass through the network on their way out (it holds rows back until a row of its tiles is complete)
    std::unique_ptr<FewFrameNet61> clean_net;
    std::unique_ptr<FewFrame61> clean;
    if (clean_load.valid()) {
        clean_net = clean_load.get();
        T.step("few-frame clean-up: waiting for the network to load");
    }
    if (clean_net) {
        FewFrame61::Setup c;
        c.net = clean_net.get();
        c.everywhere = opt.few_frame_all;
        c.W = OW;
        c.H = OH;
        c.acc = (const uint8_t *)b_accw.cpu;
        c.alpha = WP.alpha;
        c.beta = WP.beta;
        for (int i = 0; i < 3; ++i) c.sg[i] = WP.sg[i];
        c.bayer = vb;
        clean.reset(new FewFrame61(c, [&](const uint16_t *o, int y, int rows) {
            T.step("few-frame clean-up");
            return emit_rows(o, y, rows);
        }));
    }
    // the resolve: the merged rows pass through it first (it holds back the last 4 rows of a band)
    std::unique_ptr<Resolve61> resolve;
    if (opt.resolve) {
        Resolve61::Setup c;
        c.W = OW;
        c.H = OH;
        c.acc = (const uint8_t *)b_accw.cpu;
        c.GW = GW;
        c.GH = GH;
        c.tox = tox.data();
        c.toy = toy.data();
        c.black = wr ? 0.0f : 1024.0f;
        c.white = wr ? 65535.0f : 16383.0f;
        if (wr)
            for (int i = 0; i < 3; ++i) c.sg[i] = WP.sg[i];
        if (S == 1) Resolve61::red_site(vb, c.oy, c.ox);
        c.snr = s.snr;
        resolve.reset(new Resolve61(c, [&](const uint16_t *o, int y, int rows) {
            T.step("resolve");
            return clean ? clean->push(o, rows) : emit_rows(o, y, rows);
        }));
    }
    T.step("merge bands: buffers + setup");
    // stage time: the band loop's wall time minus the DNG writes (the conversion + preview samples count as merge)
    const double tb0 = now_s(), tw_before = res.t[EngineResult::kTWrite];
    enqueue(0);
    for (int bi = 0; bi < nbands; ++bi) {
        int y0, rows, e0, e1;
        band_rows_of(bi, y0, rows, e0, e1);
        progress("merging", 0.5f + 0.45f * (float)y0 / (float)OH);
        if (bi + 1 < nbands) enqueue(bi + 1);
        std::string why;
        T.step("merge bands: submitting");
        const bool band_ok = dev.wait_oldest(&why);
        T.step("merge bands: waiting for the device");
        if (!band_ok) {
            dng.abort();
            return fail("GPU: " + why);
        }
        const uint16_t *merged = (const uint16_t *)b_out[bi & 1].cpu;
        if (!(resolve ? resolve->push(merged, rows) : clean ? clean->push(merged, rows) : emit_rows(merged, y0, rows))) {
            dng.abort();
            return fail("cannot write the DNG");
        }
    }
    res.t[EngineResult::kTMerge] = now_s() - tb0 - (res.t[EngineResult::kTWrite] - tw_before);
    T.step("output rows: conversion");
    if (png.t.joinable()) {
        png.join();
        if (png.ok) res.mask_files.push_back(png_file);
        T.step("robustness mask image");
    }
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
    T.step("preview + closing the DNG");
    res.device_peak = dev.peak_bytes();
    {
        char b[512];
        std::snprintf(b, sizeof b,
                      "RCam 6.1 MFM: %d of %d frames, view %dx%d at (%d,%d) of %dx%d, bayer %d, scale %d -> %dx%d, msl %.6g snr %.6g, "
                      "layout [%d,%d,%d,%d,%d,%d], device %s, peak %.0f MB, output max %u zeros %lld\n",
                      N, res.frames_in, W, H, cx0, cy0, SW, SH, vb, S, OW, OH, (double)s.msl, (double)s.snr, L.tw, L.th, L.tile,
                      L.stride, L.ox, L.oy, dev.name(), dev.peak_bytes() / 1048576.0, out_max, out_zero);
        res.diag = b;
        std::snprintf(b, sizeof b, "  fingerprint of the merged pixels: %016llx\n", (unsigned long long)out_hash);
        res.diag += b;
        res.diag += mask_diag;
        if (sr) {
            std::snprintf(b, sizeof b, "  SR merge: 2 steps, lengths %.4f %.4f, DNG rows x (%.9g, 1, %.9g) in [0, 65535]%s\n",
                          (double)res.sr_a[0], (double)res.sr_a[1], (double)res.wr_sg[0], (double)res.wr_sg[2],
                          opt.few_frame ? "; few-frame clean-up: not used with the SR merge" : "");
            res.diag += b;
        } else if (wr) {
            std::snprintf(b, sizeof b,
                          "  Wronski merge: k_detail %.3g k_denoise %.3g, k_stretch 3 k_shrink 1 D_th 0.76 D_tr 1.12 (fixed), GAT noise "
                          "alpha %.9g beta %.9g, DNG rows x (%.9g, 1, %.9g) in [0, 65535], covariance window <= %d quad rows\n",
                          (double)res.wr_k_detail, (double)res.wr_k_denoise, (double)res.wr_alpha, (double)res.wr_beta, (double)res.wr_sg[0], (double)res.wr_sg[2],
                          res.wr_window_rows);
            res.diag += b;
        }
        if (res.learned_tiles >= 0) {
            std::snprintf(b, sizeof b, "  learned robustness: %d tiles, %.0f ms in the network%s", res.learned_tiles, res.learned_net_s * 1000.0,
                          res.learned_note.empty() ? "\n" : "; ");
            res.diag += b;
            if (!res.learned_note.empty()) res.diag += "NOT RUN EVERYWHERE, 6.1 robustness instead (" + res.learned_note + ")\n";
        }
        if (resolve) {
            res.resolve_share = resolve->changed_fraction();
            std::snprintf(b, sizeof b, "  resolve: worked on %.1f %% of the image\n", 100.0 * res.resolve_share);
            res.diag += b;
        }
        if (clean) {
            res.few_frame_share = clean->changed_fraction();
            std::snprintf(b, sizeof b, "  few-frame clean-up%s: worked on %.1f %% of the image%s\n", opt.few_frame_all ? " (everywhere)" : "", 100.0 * res.few_frame_share,
                          clean->failed() ? "; THE NETWORK FAILED, the rest is not cleaned" : "");
            res.diag += b;
        } else if (clean_want) {
            res.diag += "  few-frame clean-up: NOT RUN (" + clean_why + ")\n";
        }
        res.diag += go_diag;
        if (opt.prealign) {
            res.diag += "  global pre-alignment (deg, x, y raw px):";
            for (int k = 1; k < N; ++k) {
                const a61::GlobalRigid &g = gmo[(size_t)k];
                std::snprintf(b, sizeof b, g.used ? " %d (%.2f, %.1f, %.1f)" : " %d (none)", k, (double)g.phi * 57.29578,
                              2.0 * (double)g.tx, 2.0 * (double)g.ty);
                res.diag += b;
            }
            res.diag += "\n";
        }
        const std::string inf = dev.info();
        if (!inf.empty()) res.diag += "  " + inf + "\n";
    }
    release_all();
    T.step("releasing buffers");
    res.seconds = now_s() - t0;
    res.ok = true;
    progress("done", 1.0f);
    return true;
}

std::string engine_report(const EngineResult &res, const MfmDevice61 &dev) {
    std::string s;
    char b[256];
    auto table = [&](const Prof61 &p, double whole) {
        for (const Prof61::Row &r : p.rows) {
            std::snprintf(b, sizeof b, "  %-46s %9.1f ms %5.1f %%  x%ld\n", r.name.c_str(), r.s * 1000.0,
                          whole > 0.0 ? 100.0 * r.s / whole : 0.0, r.n);
            s += b;
        }
    };
    std::snprintf(b, sizeof b, "Device: %s\nResult: %s\n", res.device.c_str(), res.ok ? "ok" : ("FAILED: " + res.why).substr(0, 200).c_str());
    s += b;
    std::snprintf(b, sizeof b, "Frames merged: %d of %d, input %dx%d, output %dx%d (%dx)\n", res.frames, res.frames_in, res.W, res.H,
                  res.OW, res.OH, res.S);
    s += b;
    std::snprintf(b, sizeof b, "Engine time: %.1f ms\nPeak device buffers: %.0f MB\n", res.seconds * 1000.0, (double)res.device_peak / 1048576.0);
    s += b;
    s += "\nSteps of the engine, in order (wall time; they add up to the engine time)\n";
    table(res.steps, res.seconds);
    if (!res.align_steps.rows.empty()) {
        std::snprintf(b, sizeof b, "\nAlignment (CPU, one frame after another, each step over %d cores; wall time)\n", res.align_threads);
        s += b;
        table(res.align_steps, res.align_steps.total());
    }
    if (dev.gpu_seconds >= 0.0) {
        std::snprintf(b, sizeof b, "\nGPU time per shader (total GPU time %.1f ms)\n", dev.gpu_seconds * 1000.0);
        s += b;
        if (dev.kernels.rows.empty()) s += "  not available: this GPU does not support timestamp sampling\n";
        table(dev.kernels, dev.gpu_seconds);
    } else if (!dev.kernels.rows.empty()) {
        s += "\nTime per kernel (CPU, all threads; inside the \"submitting\" steps above)\n";
        table(dev.kernels, dev.kernels.total());
    }
    return s;
}

}  // namespace mfm61
