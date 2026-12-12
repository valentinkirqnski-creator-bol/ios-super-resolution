// wiener71.cpp - rcam::MergeRaw (RCam 7.1.015, ELF 0x106de80) with merge method 0, around our reproductions of
// AlignBurst (rcam71_align, copied from night/mfm71) and WienerFilterRaw16x16Halide (wpipe71).  Every value is
// re-derived from the burst; Google's tuning data / constants are read from libgcastartup.so at run time (lib71.h).
// See ../SPEC.md for the addresses and the exactness evidence.
#include "wiener71.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <thread>

#include "../mfm/cpu/rcam71_align.h"
#include "../mfm/cpu/lib71.h"
#include "../mfm/cpu/npy71.h"
#include "wpipe71.h"

// app: the merge internals (../mfm/cpu, namespace rcam71m); LIB is the one of ../mfm/cpu/lib71.cpp (the reference
// defined a second LibData here; both merges load the same file)
using namespace rcam71m;

namespace wiener71 {
namespace {

// ------------------------------------------------------------------ library addresses (ELF VA, see ../SPEC.md)
// GetTuning("blueline") builder 0x1260240.., MergeOptions part of Tuning (+0x110 ..):
constexpr uint32_t kAlignTilePts = 0x17a460;                     // 2 x (float snr, int32 tile) (ldr q1 at 0x1260258)
constexpr uint32_t kAlignTile3[3] = {0x126025c, 0x1260260, 0x1260264};   // mov/movk/movk x8 = 3rd (snr, tile) point
constexpr uint32_t kMergeTilePt = 0x178918;                      // 1 x (float, int32) merge tile point (0x12602cc)
constexpr uint32_t kTemporalPt = 0x179800;                       // 1 x (float, float) temporal strength point (0x1260324)
constexpr uint32_t kSpatialStoreXzr = 0x12603ec;                 // str xzr: spatial strength point = (0, 0)
constexpr uint32_t kThrFmovVec = 0x125d154;                      // MergeOptions ctor: fmov v0.2s, #1.0 -> +0x68/+0x6c
constexpr uint32_t kNvsStoreWzr = 0x125d0b4;                     // MergeOptions ctor: str wzr, [x19, #0x60]
// MergeRaw
constexpr uint32_t kGainMov = 0x106e724;                         // mov w9, #0x4000 (gain = max(0x4000 / (white + 1), 1))
constexpr uint32_t kMfIters = 0x106f2ec;                         // mov w20, #10000 (EstimateMergeFactor samples)
constexpr uint32_t kNormalParams = 0x1798a0;                     // (mean, stddev) of the normal distribution
constexpr uint32_t kU32ToUnit = 0x25377c;                        // 2^-32
constexpr uint32_t kMfC1 = 0x2535e8, kMfC2 = 0x253584, kMfC3 = 0x2531e0;   // c = s * C1 + C2; f = sum / C3 + 1
constexpr uint32_t kSpatialNoise = 0x253704;                     // merged noise *= 1 / (spatial * K + 1)
// WienerFilterRaw16x16Halide: the 16-tap window (4 rodata quads)
constexpr uint32_t kWindow[4] = {0x17a410, 0x17a890, 0x17ca20, 0x17ab30};

double now_ms() {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count();
}
float bits_f32(uint32_t b) { float f; std::memcpy(&f, &b, 4); return f; }

void check_ins(uint32_t va, uint32_t mask, uint32_t val, const char *what) {
    if (((uint32_t)LIB.i32(va) & mask) != val) { std::fprintf(stderr, "wiener71: unexpected instruction at %#x (%s)\n", va, what); std::exit(3); }
}
// movz/movk sequence building a 64-bit register
uint64_t mov_seq_u64(const uint32_t *va, int n) {
    uint64_t v = 0;
    for (int k = 0; k < n; ++k) {
        const uint32_t ins = (uint32_t)LIB.i32(va[k]);
        const uint32_t opc = ins & 0xff800000u;
        const uint64_t imm = (ins >> 5) & 0xffff;
        const int sh = 16 * ((ins >> 21) & 3);
        if (opc == 0xd2800000u) v = imm << sh;                                   // movz x
        else if (opc == 0xf2800000u) v = (v & ~(0xffffull << sh)) | (imm << sh); // movk x
        else { std::fprintf(stderr, "wiener71: no movz/movk at %#x\n", va[k]); std::exit(3); }
    }
    return v;
}
// AdvSIMD "fmov vN.2s, #imm" -> the float
float fmov_vec_f32(uint32_t va) {
    const uint32_t ins = (uint32_t)LIB.i32(va);
    if ((ins & 0xbff8fc00u) != 0x0f00f400u) { std::fprintf(stderr, "wiener71: no fmov vector at %#x\n", va); std::exit(3); }
    const uint32_t imm8 = (((ins >> 16) & 7) << 5) | ((ins >> 5) & 31);
    const uint32_t sgn = imm8 >> 7, b6 = (imm8 >> 6) & 1, cd = (imm8 >> 4) & 3, efgh = imm8 & 15;
    const uint32_t exp = ((b6 ^ 1) << 7) | (b6 ? 0x7c : 0) | cd;
    return bits_f32((sgn << 31) | (exp << 23) | (efgh << 19));
}

// ------------------------------------------------------------------ copied from night/mfm71/src/shot71.cpp
// MeasureMeanSignalLevelNormalized (7.1: 0x18aea5c) over rect of the view; raw has row stride `stride`.
float mean_signal_level(const uint16_t *raw, int stride, const int rect[4], int bayer, const float black[4], int white) {
    const int x0 = rect[0], w = rect[1] - rect[0], y0 = rect[2], h = rect[3] - rect[2];
    auto div8 = [](int v) { return (v < 0 ? v + 7 : v) >> 3; };
    const int xs = (x0 + div8(w)) & ~3, xe = (x0 + div8(w * 7)) & ~3;
    const int ys = (y0 + div8(h)) & ~1, ye = (y0 + div8(h * 7)) & ~1;
    const int cols = xe - xs, rows = ye - ys;
    if (cols <= 0 || rows <= 0) return 0.0f;
    const int phase = (bayer == 1 || bayer == 2) ? 1 : 0;
    const float blk = black[phase];
    int shift = 0;
    if (white > 0x3ff && (unsigned)(white - 1) > 0x7feu) {
        int t = (white - 0x400 >= 0 ? white - 0x400 : white - 1) >> 10;
        do { t >>= 1; ++shift; } while (t != 0);
    }
    std::vector<long long> hist(0x800, 0);
    const int tasks = rows >> 3;
    for (int i = 0; i < tasks; ++i) {
        const uint16_t *row = raw + (size_t)(ys + i * 8) * stride + xs;
        for (int x = phase; x < cols; x += 2) {
            int v = row[x];
            if (v > 0x3ff) v = ((v - 0x400) >> shift) + 0x400;
            if (v < 0x800) hist[v]++;
        }
    }
    const int n = tasks * (cols >> 1);
    const int half = (1 << shift) >> 1;
    double acc = 0.0;
    for (int b = 0; b < 0x800; ++b) {
        const int val = b > 0x3ff ? half + 0x400 + ((b - 0x400) << shift) : b;
        float d = (float)val - blk;
        d = std::fmax(d, 0.0f);
        acc += (double)(std::sqrt(d) * (float)hist[b]);
    }
    double m = acc / (double)n;
    m = m * m;
    return (float)(m / (double)((float)white - blk));
}
float estimate_snr(float msl, float scale_g, float offset_g) { return msl / std::sqrt(offset_g + scale_g * msl); }

struct TileLayout { int tw, th, tile, stride, ox, oy; };
inline int half_floor(int v) { return (v < 0 ? v + 1 : v) >> 1; }
inline int div0(int a, int b) { return b ? a / b : 0; }
// TileLayout(gray_w, gray_h, tile, stride) (0x11267f4 + odd-height fix-up 0x112674c / 0x1126788 as MergeRaw calls them)
TileLayout make_tile_layout(int gw, int gh, int tile, int stride) {
    TileLayout t{0, 0, tile, stride, 0, 0};
    const int ovl = stride - tile;
    const int pad = tile - ((ovl == 0 || stride < tile) ? 1 : 0);
    t.tw = std::max(1, div0(gw + pad + 3, stride));
    t.th = std::max(1, div0(gh + pad + 1, stride));
    {
        const int dx = gw + ovl - t.tw * stride, dy = gh + ovl - t.th * stride;
        const int bx = dx > -2 ? 2 : -2, by = dy > -2 ? 1 : -1;
        int ux = bx + half_floor(dx), uy = by + half_floor(dy);
        ux = (ux < 0 ? ux + 3 : ux) & ~3;
        uy = (uy < 0 ? uy + 1 : uy) & ~1;
        t.ox = ux; t.oy = uy;
    }
    if (t.th & 1) {
        t.th += 1;
        t.ox = half_floor(gw + ovl - t.tw * t.stride);
        t.oy = half_floor(gh + ovl - t.th * t.stride);
        const int sx = t.ox < 0 ? -1 : 1, sy = t.oy < 0 ? -1 : 1;
        t.ox = div0(t.ox + half_floor(sx * 4), 4) * 4;
        t.oy = div0(t.oy + half_floor(sy * 2), 2) * 2;
    }
    return t;
}

// ------------------------------------------------------------------ MergeRaw pieces
struct Pt { float x; float yf; int32_t yi; };

// tile-size curve (float x, int32 y) as MergeRaw evaluates it: ends clamp, else upper_bound + lerp of the ints,
// lroundf; then 1 << int(log2(double(v)))
int tile_from_curve(const std::vector<Pt> &c, float x) {
    int32_t v;
    if (c.empty()) v = 0;
    else if (c.front().x >= x) v = c.front().yi;
    else if (c.back().x <= x) v = c.back().yi;
    else {
        size_t ub = 0;
        while (ub < c.size() && !(c[ub].x > x)) ++ub;
        const float t = (x - c[ub - 1].x) / (c[ub].x - c[ub - 1].x);
        v = (int32_t)std::lroundf((1.0f - t) * (float)c[ub - 1].yi + t * (float)c[ub].yi);
    }
    return 1 << ((int)std::log2((double)v) & 31);
}
// float curve: y1 * t + y0 * (1 - t)
float float_curve(const std::vector<Pt> &c, float x) {
    if (c.empty()) return 0.0f;
    if (c.front().x >= x) return c.front().yf;
    if (c.back().x <= x) return c.back().yf;
    size_t ub = 0;
    while (ub < c.size() && !(c[ub].x > x)) ++ub;
    const float t = (x - c[ub - 1].x) / (c[ub].x - c[ub - 1].x);
    return c[ub].yf * t + c[ub - 1].yf * (1.0f - t);
}

struct Tuning {
    std::vector<Pt> align_tile, merge_tile, temporal, spatial;
    float nvs = 0, mts = 0, thr_lo = 1, thr_hi = 1;
};
Tuning read_tuning() {
    Tuning t;
    for (int i = 0; i < 2; ++i)
        t.align_tile.push_back({LIB.f32(kAlignTilePts + 8 * i), 0, LIB.i32(kAlignTilePts + 8 * i + 4)});
    const uint64_t p3 = mov_seq_u64(kAlignTile3, 3);
    t.align_tile.push_back({bits_f32((uint32_t)p3), 0, (int32_t)(uint32_t)(p3 >> 32)});
    t.merge_tile.push_back({LIB.f32(kMergeTilePt), 0, LIB.i32(kMergeTilePt + 4)});
    t.temporal.push_back({LIB.f32(kTemporalPt), LIB.f32(kTemporalPt + 4), 0});
    check_ins(kSpatialStoreXzr, 0xffc0001fu, 0xf900001fu, "str xzr (spatial point)");
    t.spatial.push_back({0.0f, 0.0f, 0});
    check_ins(kNvsStoreWzr, 0xffc0001fu, 0xb900001fu, "str wzr (noise_var_scale)");
    t.nvs = 0.0f;
    // +0x64 min_temporal_strength: the blueline builder stores the temporal curve evaluated at 0 (0x1260388..)
    t.mts = float_curve(t.temporal, 0.0f);
    t.thr_lo = t.thr_hi = fmov_vec_f32(kThrFmovVec);
    return t;
}

// rcam noise-model scaling (0x19856e8): (S, O) of a gain g -> (S * (g*g / g), O * g*g), in double from floats
void scale_noise(float &S, float &O, float g) {
    const double d1 = (double)g + 0.0, d0 = (double)(g * g) + 0.0;
    const double r = d0 / d1;
    S = (float)((double)S * r);
    O = (float)((double)O * d0);
}

// EstimateMergeFactor (inlined in MergeRaw 0x106f288..): mt19937(0), Marsaglia polar normal samples (0x1074f5c),
// mean of x^2 / (c + x^2) over the samples, factor = sum / C3 + 1
float estimate_merge_factor(float strength) {
    std::mt19937 rng(0u);
    const float mean = LIB.f32(kNormalParams), sd = LIB.f32(kNormalParams + 4);
    const float k = LIB.f32(kU32ToUnit);
    const float c = strength * LIB.f32(kMfC1) + LIB.f32(kMfC2);
    const int iters = (int)LIB.movz_u32(kMfIters);
    bool have = false;
    float cached = 0.0f, sum = 0.0f;
    for (int i = 0; i < iters; ++i) {
        float z;
        if (have) { z = cached; have = false; }
        else {
            float u, v, s;
            do {
                float a = (float)(uint32_t)rng() * k; a = a + a; u = a + -1.0f;
                float b = (float)(uint32_t)rng() * k; b = b + b; v = b + -1.0f;
                s = u * u + v * v;
            } while (s > 1.0f || s == 0.0f);
            // libm logf (Bionic on the phone; the emulator oracle uses the host's double log): float(log(double))
            const float lg = (float)std::log((double)s);
            const float fp = std::sqrt((lg * -2.0f) / s);
            cached = v * fp; have = true;
            z = u * fp;
        }
        const float x = z * sd + mean;
        const float x2 = x * x;
        sum = sum + x2 / (c + x2);
    }
    return sum / LIB.f32(kMfC3) + 1.0f;
}

void dump_npy_f32(const std::string &d, const std::string &n, const std::vector<size_t> &shape, const float *p) {
    size_t cnt = 1;
    for (size_t s : shape) cnt *= s;
    npy_save(d + "/" + n + ".npy", "<f4", shape, p, cnt * 4);
}

}  // namespace

std::string find_library() {   // app: no built-in locations (the app passes the imported library's path)
    if (const char *e = std::getenv("RCAM71_LIB")) if (*e) return e;
    return "";
}

bool merge(const std::vector<Frame> &in, const Options &opt, Result &res, std::string &err) {
    const double t0 = now_ms();
    if (in.empty()) { err = "no frames"; return false; }
    if (LIB.bytes.empty()) {
        const std::string lp = opt.lib_path.empty() ? find_library() : opt.lib_path;
        if (lp.empty() || !LIB.load(lp)) { err = "cannot read libgcastartup.so 7.1.015 (" + lp + ")"; return false; }
    }
    const int N = (int)in.size();
    const int SW = in[0].width, SH = in[0].height, bayer = in[0].bayer;
    for (auto &f : in)
        if (f.width != SW || f.height != SH || f.bayer != bayer || !f.raw) { err = "frames differ in size / CFA"; return false; }
    int cx0 = opt.crop_x0, cy0 = opt.crop_y0, W = opt.crop_w, H = opt.crop_h;
    if (W <= 0 || H <= 0) { cx0 = 0; cy0 = 0; W = SW; H = SH; }
    if ((cx0 | cy0 | W | H) & 1 || cx0 < 0 || cy0 < 0 || cx0 + W > SW || cy0 + H > SH) { err = "bad crop"; return false; }
    const int white = in[0].white;   // StaticMetadata white level
    std::vector<const uint16_t *> view(N);
    std::vector<int> strides(N);
    for (int f = 0; f < N; ++f) {
        strides[f] = in[f].stride ? in[f].stride : in[f].width;
        view[f] = in[f].raw + (size_t)cy0 * strides[f] + cx0;
    }
    for (int f = 1; f < N; ++f) if (strides[f] != strides[0]) { err = "frames differ in stride"; return false; }
    const int stride = strides[0];
    const Tuning tun = read_tuning();

    // ---- base SNR, tile sizes, strengths (MergeRaw 0x106e22c..0x106e660)
    const Frame &b = in[0];
    const int rect[4] = {0, W, 0, H};
    const float msl = mean_signal_level(view[0], stride, rect, bayer, b.black, white);
    float gS = (float)b.noise_s, gO = (float)b.noise_o;
    if (b.nz4) {   // Settings > Noise Model: mean of the two green sites
        const int ga = (bayer == 3 || bayer == 4) ? 0 : 1, gb = (bayer == 3 || bayer == 4) ? 3 : 2;
        gS = (b.nz_s[ga] + b.nz_s[gb]) * 0.5f;
        gO = (b.nz_o[ga] + b.nz_o[gb]) * 0.5f;
    }
    const float snr = estimate_snr(msl, gS, gO);
    const int align_tile = tile_from_curve(tun.align_tile, snr);
    const int merge_tile = tile_from_curve(tun.merge_tile, snr);
    if (merge_tile != 16) { err = "merge tile " + std::to_string(merge_tile) + " (only 16 reproduced)"; return false; }
    const float snr_n = snr * std::sqrt((float)N);
    float temporal = float_curve(tun.temporal, snr);
    float spatial = float_curve(tun.spatial, snr_n);
    temporal = temporal * temporal;   // absl flags (0x24cce20 / 0x24cce28) unset: square the curve values
    spatial = spatial * spatial;
    const float mts2 = tun.mts * tun.mts;
    const float min_temporal = mts2 <= temporal ? mts2 : temporal;
    int gain = 0;
    {
        const uint32_t g = LIB.mov_imm_u32(kGainMov);
        gain = (white + 1) != 0 ? (int)g / (white + 1) : 0;
        if (gain < 2) gain = 1;
    }
    const TileLayout L = make_tile_layout(W / 2, H / 2, merge_tile, merge_tile / 2);
    // ---- per frame: exposure ratio, noise (0x1070648.., 0x199260c)
    int min_iso = in[0].iso;
    for (auto &f : in) min_iso = std::min(min_iso, f.iso);
    std::vector<float> tet(N), bg(N);
    for (int f = 0; f < N; ++f) {
        const float ms = (float)(in[f].exposure_s * 1000.0), an = (float)((double)in[f].iso / (double)min_iso);
        tet[f] = (ms * an) * 1.0f;
    }
    for (int f = 0; f < N; ++f) bg[f] = tet[0] / tet[f];
    std::vector<float> shot((size_t)4 * N), read((size_t)4 * N);
    for (int f = 0; f < N; ++f)
        for (int c = 0; c < 4; ++c) {
            float S = in[f].nz4 ? in[f].nz_s[c] : (float)in[f].noise_s, O = in[f].nz4 ? in[f].nz_o[c] : (float)in[f].noise_o;
            scale_noise(S, O, (float)white - in[f].black[c]);
            shot[(size_t)c * N + f] = S;
            read[(size_t)c * N + f] = O;
        }
    // ---- EstimateMergeFactor x2 (temporal; min(temporal, mts^2))
    const float mf_t = estimate_merge_factor(temporal);
    const float mf_m = estimate_merge_factor(min_temporal);
    if (opt.verbose)
        std::printf("view %dx%d at (%d,%d), %d frames, msl %.9g snr %.9g; align tile %d merge tile %d gain %d; layout %d x %d off %d %d; "
                    "temporal %.9g spatial %.9g min_temporal %.9g; merge factors %.9g %.9g\n",
                    W, H, cx0, cy0, N, msl, snr, align_tile, merge_tile, gain, L.tw, L.th, L.ox, L.oy, temporal, spatial,
                    min_temporal, mf_t, mf_m);
    // ---- alignment (AlignRawFrames 0x1075c10 -> AlignBurst; L1 levels only, output on the merge TileLayout grid)
    const double ta = now_ms();
    const size_t TT = (size_t)L.tw * L.th;
    std::vector<float> align((size_t)N * 3 * TT, 0.0f);
    {
        rcam71::AlignParams prm;
        prm.max_displacement = 256; prm.flow_stride = 8; prm.tile_size = align_tile;
        prm.lk_iters_finest = 0; prm.lk_iters_coarser = 0; prm.white_level = white;
        prm.out_x0 = 0; prm.out_y0 = 0; prm.out_w = L.tw; prm.out_h = L.th;
        std::vector<rcam71::RawFrame> rf(N);
        for (int f = 0; f < N; ++f) {
            auto &r = rf[f];
            r.format = rcam71::RawFormat::RAW16; r.data = view[f]; r.width = W; r.height = H; r.stride = stride;
            r.x0 = -2 * L.ox; r.y0 = -2 * L.oy;
            for (int c = 0; c < 4; ++c) r.black[c] = in[f].black[c];
            float g = bg[f];
            if (std::max(g, 1.0f / g) >= 4.0f) g = 1.0f;
            r.gain = g;
        }
        const rcam71::BasePyramid bp = rcam71::build_base(rf[0], prm);
        std::vector<rcam71::Flow> fl(N);
        std::vector<std::thread> th;
        for (int f = 1; f < N; ++f) th.emplace_back([&, f] { fl[f] = rcam71::align_frame(bp, rf[f], prm); });
        for (auto &t : th) t.join();
        for (int f = 1; f < N; ++f)
            for (int c = 0; c < 3; ++c)
                for (int ty = 0; ty < L.th; ++ty)
                    for (int tx = 0; tx < L.tw; ++tx)
                        align[((size_t)f * 3 + c) * TT + (size_t)ty * L.tw + tx] = fl[f].field.at(c, tx, ty);
    }
    res.t_align = now_ms() - ta;
    // ---- Wiener merge (dispatcher 0x1074414 -> WienerFilterRaw16x16Halide 0x109e560)
    const double tm = now_ms();
    PipeArgs a;
    a.temporal_strength = temporal; a.spatial_strength = spatial; a.noise_var_scale = tun.nvs;
    a.min_temporal_strength = min_temporal; a.mismatch_lo = tun.thr_lo; a.mismatch_hi = tun.thr_hi;
    a.merge_factor = mf_t; a.merge_factor_min_temporal = mf_m;
    a.frames = view; a.width = W; a.height = H; a.stride = stride;
    a.plane_ox = L.ox; a.plane_oy = L.oy;
    a.alignment = align; a.shot_noise = shot; a.read_noise = read; a.burst_gains = bg;
    for (int c = 0; c < 4; ++c) a.black[c] = in[0].black[c];
    a.white_level = white; a.gain = (float)gain; a.tiles_x = L.tw; a.tiles_y = L.th;
    for (int i = 0; i < 16; ++i) a.window[i] = LIB.f32(kWindow[i / 4] + 4 * (i % 4));
    a.threads = opt.threads;
    if (!run_wiener_pipeline(a, res.planes)) { err = "Wiener pipeline: bad arguments"; return false; }
    res.t_merge = now_ms() - tm;
    // ---- MergeResult metadata (0x1073804..0x1073b30)
    res.LW = L.tw * 8 + 8; res.LH = L.th * 8 + 8;
    res.ox = L.ox; res.oy = L.oy; res.tiles_x = L.tw; res.tiles_y = L.th;
    res.gain = gain; res.white = white * gain;
    for (int c = 0; c < 4; ++c) res.black[c] = in[0].black[c] * (float)gain;
    {
        const float m = mf_t / (float)N;
        const float w0 = 1.0f - m * (float)(N - 1);
        const float k = 1.0f / (spatial * LIB.f32(kSpatialNoise) + 1.0f);
        for (int c = 0; c < 4; ++c) {
            double sS = 0.0, sO = 0.0, sw = 0.0;
            for (int f = 0; f < N; ++f) {
                float S = in[f].nz4 ? in[f].nz_s[c] : (float)in[f].noise_s;
                float O = in[f].nz4 ? in[f].nz_o[c] : (float)in[f].noise_o;
                scale_noise(S, O, bg[f]);
                const float w = f == 0 ? w0 : m;
                const double ww = (double)(w * w);
                sS += ((ww * (double)S) * 1.0);   // * per-frame scale (all 1.0f)
                sO += ww * (double)O;
            }
            for (int f = 0; f < N; ++f) sw += (double)((f == 0 ? w0 : m) * 1.0f);
            res.noise_s[c] = (float)(sS / sw) * k;
            res.noise_o[c] = (float)sO * k;
        }
    }
    res.msl = msl; res.snr = snr; res.frames = N; res.align_tile = align_tile; res.merge_tile = merge_tile;
    res.temporal_strength = temporal; res.spatial_strength = spatial; res.min_temporal_strength = min_temporal;
    res.merge_factor = mf_t; res.merge_factor_min_temporal = mf_m;
    res.burst_gains = bg; res.alignment = std::move(align);
    res.crop[0] = cx0; res.crop[1] = cy0; res.crop[2] = W; res.crop[3] = H;
    if (!opt.dump_dir.empty()) {
        for (int f = 0; f < N; ++f)
            dump_npy_f32(opt.dump_dir, "ours_align_" + std::to_string(f), {3, (size_t)L.th, (size_t)L.tw}, &res.alignment[(size_t)f * 3 * TT]);
        dump_npy_f32(opt.dump_dir, "ours_shot", {4, (size_t)N}, shot.data());
        dump_npy_f32(opt.dump_dir, "ours_read", {4, (size_t)N}, read.data());
        dump_npy_f32(opt.dump_dir, "ours_gains", {(size_t)N}, bg.data());
    }
    res.t_total = now_ms() - t0;
    return true;
}

}  // namespace wiener71
