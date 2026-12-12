// mfm84_stream.cpp - see mfm84_stream.h. Every step is run_mfm84's (mfm84_engine.cpp) default path, in the same
// arithmetic; only the schedule differs (frame by frame, whole-image accumulator instead of bands).
#include "mfm84_stream.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <exception>

#include "cpu/rcam84_align.h"
#include "cpu/lib84.h"
#include "cpu/mopt84.h"
#include "cpu/resolve84.h"
#include "cpu/shot84.h"
#include "cpu/unblocker84.h"
#include "mfm84_alu.h"
// Bit-exactness: IEEE float / double, no contraction of a*b+c (PC: -ffp-contract=off; Xcode: these pragmas).
#if defined(__clang__)
#pragma clang fp contract(off)
#pragma STDC FP_CONTRACT OFF
#endif

namespace mfm84 {

extern LibData LIB;   // mfm84_engine.cpp

namespace {

double now_s() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

// mfm84_engine.cpp's helpers, verbatim (gpu::rtz_f / gpu::frag_tc, lut_exact)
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
bool lut_exact(const std::vector<float> &lut) {
    auto close = [](float a, float b) {
        a = std::fabs(a); b = std::fabs(b);
        if (!std::isfinite(a) || !std::isfinite(b)) return false;
        if (a == 0.0f || b == 0.0f) return true;
        int ea, eb;
        std::frexp(a, &ea);
        std::frexp(b, &eb);
        return std::abs(ea - eb) <= 13;
    };
    for (int c = 0; c < 4; ++c)
        for (int r = 0; r < 2; ++r)
            for (int x = 0; x < 10; ++x) {
                const float v = lut[(size_t)(r * 10 + x) * 4 + c];
                if (x + 1 < 10 && !close(v, lut[(size_t)(r * 10 + x + 1) * 4 + c])) return false;
                if (r == 0 && !close(v, lut[(size_t)(10 + x) * 4 + c])) return false;
                if (r == 0 && x + 1 < 10 && !close(v, lut[(size_t)(10 + x + 1) * 4 + c])) return false;
            }
    return true;
}

}  // namespace

struct StreamMerge84::Impl {
    MfmDevice84 &dev;
    StreamOptions84 opt;
    std::vector<SbBuf84> owned;
    bool started = false, finished = false;
    double t0 = 0;
    // shot
    Shot84 s;
    RawFrame base_meta;                 // the base frame's metadata (no pixels)
    int SW = 0, SH = 0, W = 0, H = 0, GW = 0, GH = 0, QW = 0, QH = 0, OW = 0, OH = 0, tw = 0, th = 0, bayer = 2;
    int min_iso = 0, NF = 0;            // frames merged so far
    int align_tile_rcam = 0;            // RCam's own alignment tile for this shot (before StreamOptions84::align_tile)
    RobustnessValues84 RV;
    float inv_div = 0.5f;
    rcam84::ResolveTuning rtun;
    int uw = 0, uh = 0;
    // device
    SbBuf84 b_alu, b_tgx, b_tgy, b_tqx, b_tqy, b_tox, b_toy, b_unb, b_guide0, b_baseref, b_alt, b_rej, b_accum, b_acc;
    SbBuf84 b_raw0, b_cov0, b_lut0;     // base frame
    SbBuf84 b_raw, b_cov, b_lut, b_dil, b_flow;   // the current frame (reused)
    std::vector<float> tgx, tgy, tqx, tqy, tox, toy;
    const sb84_u8 *alu_c = nullptr;
    float gts[4] = {0, 0, 0, 0}, b15[4] = {0, 0, 0, 0}, nsb[4] = {0, 0, 0, 0};
    int swz = 0;
    bool g01swap = false;
    Sb84BaseRefP BP{};
    Sb84DilateP DP{};
    Sb84AccumP AP{};
    // alignment
    rcam84::AlignParams prm;
    rcam84::BasePyramid bp;
    // self-check
    long long v_checked = 0, v_mismatch = 0;
    std::string v_first;
    std::vector<uint8_t> accum_ref;
    std::vector<long long> msamp;       // merge self-check: sampled output texels
    std::vector<sb84_u32> macc;         // their CPU accumulators (6 each)
    // more frames than RCam ever merges (planned > kGroup): RCam's six fp16 accumulators (round toward zero) cannot
    // hold sums of hundreds of frames (ulp 0.125 above 128), so every kGroup frames the fp16 accumulator is added to a
    // float accumulator on the host and restarted (NOT Google's; N <= kGroup: RCam's arithmetic unchanged)
    static const int kGroup = 15;
    bool fold = false;
    std::vector<float> host_acc;        // OW x OH x 6 when folding
    std::vector<float> macc_f;          // the self-check samples' float sums

    void fold_acc() {
        uint16_t *acc = (uint16_t *)b_acc.cpu;
        const size_t n = (size_t)OW * OH * 6;
        for (size_t i = 0; i < n; ++i) host_acc[i] += sb84_h2f(acc[i]);
        std::memset(acc, 0, n * 2);
        for (size_t j = 0; j < macc.size(); ++j) { macc_f[j] += sb84_h2f(macc[j]); macc[j] = 0; }
    }

    explicit Impl(MfmDevice84 &d) : dev(d) {}
    ~Impl() { release_all(); }
    void release_all() {
        for (auto &b : owned) dev.release(b);
        owned.clear();
    }
    SbBuf84 alloc(size_t bytes) {
        SbBuf84 b = dev.alloc(bytes);
        if (b) owned.push_back(b);
        return b;
    }
    void free_buf(SbBuf84 &b) {
        if (!b) return;
        for (auto it = owned.begin(); it != owned.end(); ++it)
            if (it->handle == b.handle && it->cpu == b.cpu) { owned.erase(it); break; }
        dev.release(b);
        b = SbBuf84();
    }
    bool fail(std::string *why, const std::string &m) {
        if (why) *why = m;
        LIB.release();
        return false;
    }
    void progress(const std::string &m, float f) { if (opt.progress) opt.progress(m, f); }
    void vcheck(const char *what, int k, long long idx, uint32_t gpu, uint32_t cpu) {
        ++v_checked;
        if (gpu == cpu) return;
        if (v_mismatch++ == 0)
            v_first = std::string(what) + " frame " + std::to_string(k) + " texel " + std::to_string(idx) + ": GPU " +
                      std::to_string(gpu) + " CPU " + std::to_string(cpu);
    }
    // ---- uniforms (run_mfm84's lambdas; the default path: no pre-alignment)
    Sb84GuideP guide_params(int k) const {
        Sb84GuideP P;
        std::memset(&P, 0, sizeof P);
        const float b25[4] = {2.5f / (float)W, 2.5f / (float)H, 1.0f - 2.5f / (float)W, 1.0f - 2.5f / (float)H};
        const float *p = s.p;
        const float c1[4] = {1.0f / (p[0] / p[5]), 1.0f / (p[0] * p[4]), p[2], 1.0f / p[0]};
        const float c2[4] = {1.0f / (p[0] * p[1]), 1.0f / p[3], 0, 0};
        const float a = 1.0f / (p[9] - p[8]), bb = 1.0f / (p[13] - p[12]);
        const float rgf[4] = {a * -p[8], a, (1.0f / (p[11] - p[10])) * -p[10], 1.0f / (p[11] - p[10])};
        for (int i = 0; i < 4; ++i) {
            P.ts[i] = gts[i]; P.gains[i] = s.gains[(size_t)k][(size_t)i]; P.blt[i] = s.blt[(size_t)k][(size_t)i];
            P.border[i] = b25[i]; P.nsb[i] = nsb[i]; P.cov1[i] = c1[i]; P.cov2[i] = c2[i]; P.cov_rg_f[i] = rgf[i];
        }
        P.cov_b_f[0] = bb * -p[12];
        P.cov_b_f[1] = bb;
        P.clip = s.clip[(size_t)k];
        P.force_rgb = s.force_rgb ? 1.0f : 0.0f;
        P.green_ratio = RV.green_ratio;
        P.W = W; P.H = H; P.GW = GW; P.GH = GH;
        P.swz = swz;
        P.g01swap = g01swap ? 1 : 0;
        return P;
    }
    void fso_of(int k, float *fso) const {
        const float L_ = (float)s.flow_stride;
        fso[0] = (float)GW / (L_ * (float)tw);
        fso[1] = (float)GH / (L_ * (float)th);
        fso[2] = (float)s.jx[(size_t)k] * (1.0f / (float)GW);
        fso[3] = (float)s.jy[(size_t)k] * (1.0f / (float)GH);
    }
    Sb84RejectP reject_params(int k) const {
        Sb84RejectP R;
        std::memset(&R, 0, sizeof R);
        R.pre_on = 0;
        for (int i = 0; i < 4; ++i) { R.ts[i] = gts[i]; R.nsb[i] = nsb[i]; R.border[i] = b15[i]; }
        fso_of(k, R.fso);
        R.unb_scale[0] = R.unb_scale[1] = 1.0f;
        R.unb_thresh = RV.unb_thresh;
        R.boost = RV.boost; R.boost_var = RV.boost_var; R.motion_thresh = RV.motion_thresh;
        R.cdm[0] = RV.mult_rgb; R.cdm[1] = RV.mult_green;
        R.k_green = RV.fvs_green; R.k_rgb = RV.fvs_rgb;
        R.W = W; R.H = H; R.GW = GW; R.GH = GH; R.tw = tw; R.th = th; R.uw = uw; R.uh = uh;
        return R;
    }
    Sb84MergeP merge_params(int k) const {
        Sb84MergeP P;
        std::memset(&P, 0, sizeof P);
        for (int i = 0; i < 4; ++i) { P.ts[i] = gts[i]; P.gains[i] = s.gains[(size_t)k][(size_t)i]; P.blt[i] = s.blt[(size_t)k][(size_t)i]; P.border[i] = b15[i]; }
        fso_of(k, P.fso);
        P.cov_rg[0] = s.p[8]; P.cov_rg[1] = s.p[9] - s.p[8]; P.cov_rg[2] = s.p[10]; P.cov_rg[3] = s.p[11] - s.p[10];
        P.cov_b[0] = s.p[12]; P.cov_b[1] = s.p[13] - s.p[12];
        P.frame_w = k ? 1.0f : 0.0f;
        P.pre_on = 0;
        P.W = W; P.H = H; P.GW = GW; P.GH = GH; P.QW = QW; P.QH = QH; P.tw = tw; P.th = th;
        P.type_off_x = (bayer == 1 || bayer == 4) ? 1 : 0;
        P.type_off_y = (bayer == 1 || bayer == 3) ? 1 : 0;
        P.OW = OW;
        P.is_base = k == 0 ? 1 : 0;
        // the whole image in one pass (the batch engine's bands give the same values for any band height)
        P.y0 = 0;
        P.rows = OH;
        return P;
    }
    // self-check of one frame's guide / rejection / dilate / accumulate (run_mfm84 verify_frame) and its merge
    void verify_frame(int k, SbBuf84 raw, SbBuf84 lut, SbBuf84 cov, SbBuf84 dil, SbBuf84 flow) {
        const int VS = opt.verify_stride;
        if (VS <= 0) return;
        const size_t gpx = (size_t)GW * GH, qpx = (size_t)QW * QH;
        const Sb84GuideP G = guide_params(k);
        const sb84_u16 *gk = (const sb84_u16 *)(k == 0 ? b_guide0.cpu : b_alt.cpu);
        for (long long i = ((long long)k * 131) % VS; i < (long long)gpx; i += VS) {
            const int x = (int)(i % GW), y = (int)(i / GW);
            sb84_u32 g4[4], cc = 0;
            sb84_guide_pixel(alu_c, G, (const sb84_u16 *)raw.cpu, (const float *)lut.cpu, tgx[(size_t)x], tgy[(size_t)y], g4, cc);
            for (int c = 0; c < 4; ++c) vcheck("guide", k, i, gk[i * 4 + c], g4[c]);
            vcheck("covariance", k, i, ((const uint32_t *)cov.cpu)[i], cc);
            if (k == 0) {
                sb84_u32 o4[4];
                sb84_baseref_pixel(alu_c, BP, gk, tgx[(size_t)x], tgy[(size_t)y], o4);
                for (int c = 0; c < 4; ++c) vcheck("base reference", 0, i, ((const sb84_u16 *)b_baseref.cpu)[i * 4 + c], o4[c]);
            } else {
                const Sb84RejectP R = reject_params(k);
                vcheck("rejection", k, i, ((const uint8_t *)b_rej.cpu)[i],
                       sb84_reject_pixel(alu_c, R, (const sb84_u16 *)b_baseref.cpu, gk, (const sb84_u16 *)flow.cpu,
                                         (const sb84_u8 *)b_unb.cpu, (const float *)lut.cpu, tgx[(size_t)x], tgy[(size_t)y]));
            }
        }
        if (k > 0) {
            for (long long i = ((long long)k * 37) % VS; i < (long long)qpx; i += VS) {
                const int x = (int)(i % QW), y = (int)(i / QW);
                vcheck("dilate", k, i, ((const uint8_t *)dil.cpu)[i],
                       sb84_dilate_pixel(alu_c, DP, (const sb84_u8 *)b_rej.cpu, tqx[(size_t)x], tqy[(size_t)y]));
            }
            for (long long i = 17 % VS; i < (long long)qpx; i += VS) {
                const int x = (int)(i % QW), y = (int)(i / QW);
                accum_ref[(size_t)i] = (uint8_t)sb84_accum_pixel(alu_c, AP, (const sb84_u8 *)dil.cpu, tqx[(size_t)x],
                                                                 tqy[(size_t)y], accum_ref[(size_t)i]);
                vcheck("accumulated mask", k, i, ((const uint8_t *)b_accum.cpu)[i], accum_ref[(size_t)i]);
            }
        }
        // the merge: this frame's contribution added to the sampled texels' CPU accumulators, vs the GPU's accumulator
        const Sb84MergeP MP = merge_params(k);
        const uint16_t *acc = (const uint16_t *)b_acc.cpu;
        for (size_t j = 0; j < msamp.size(); ++j) {
            const long long i = msamp[j];
            const int x = (int)(i % OW), yy = (int)(i / OW);
            sb84_merge_pixel(alu_c, MP, (const sb84_u16 *)raw.cpu, (const sb84_u32 *)cov.cpu,
                             (const sb84_u8 *)(k ? dil.cpu : b_accum.cpu), (const sb84_u16 *)(k ? flow.cpu : b_lut0.cpu),
                             tox[(size_t)x], toy[(size_t)yy], &macc[j * 6]);
            for (int c = 0; c < 6; ++c) vcheck("merge accumulator", k, i, acc[(size_t)i * 6 + c], macc[j * 6 + c]);
        }
    }
};

StreamMerge84::StreamMerge84(MfmDevice84 &dev) : d(new Impl(dev)) {}
StreamMerge84::~StreamMerge84() {}
int StreamMerge84::frames() const { return d->NF; }
float StreamMerge84::snr() const { return d->s.snr; }
size_t StreamMerge84::device_bytes() const { return d->dev.allocated_bytes(); }

bool StreamMerge84::begin(RawFrame &base, const StreamOptions84 &opt, std::string *why) {
    Impl &I = *d;
    if (I.started) return I.fail(why, "stream already started");
    I.started = true;
    I.t0 = now_s();
    I.opt = opt;
    const int N = opt.planned_frames;
    if (N < 2) return I.fail(why, "the stream needs at least 2 planned frames");
    if (base.px.size() != (size_t)base.w * base.h || base.w < 64 || base.h < 64)
        return I.fail(why, "base frame not decoded");
    I.SW = base.w; I.SH = base.h;
    int cx0, cy0, cw, ch;
    mode_crop84(I.SW, I.SH, 1.0, cx0, cy0, cw, ch);
    if (cw != I.SW || ch != I.SH) return I.fail(why, "sensor size is not a multiple of 4 (1x crop)");
    {
        std::string e;
        if (!LIB.load(opt.lib_path, &e)) return I.fail(why, e);
    }
    AluBlob84 alu_blob;
    {
        std::string e;
        if (!alu_blob.open(opt.alu_path, &e)) return I.fail(why, e);
    }
    I.bayer = bayer_enum(base);
    I.progress("SABRE 8.4 (streaming): shot setup", 0.0f);
    const MergeOptions84 mo = real_merge_options84(I.SW, I.SH, true, false, 1.0f);
    if (LIB.bad) return I.fail(why, "libgcastartup.so: " + LIB.bad_what);
    if (mo.method != 1) return I.fail(why, "MergeOptions merge method " + std::to_string(mo.method) + " is not reproduced");
    if (mo.rect_c_union) return I.fail(why, "MergeOptions rect-C union (+0x60) is not reproduced");
    if (mo.alignment_override != 0) return I.fail(why, "MergeOptions alignment override (+0x64) is not reproduced");
    // shot setup for N frames: the base frame + N - 1 metadata stand-ins (setup_shot84 reads only the base's pixels);
    // every later frame gets its own values in add() (shot84_frame), exactly as setup_shot84 computes them
    I.min_iso = opt.min_iso > 0 ? opt.min_iso : base.iso;
    {
        std::vector<RawFrame> meta((size_t)N);
        meta[0] = std::move(base);
        for (int k = 1; k < N; ++k) {
            RawFrame &m = meta[(size_t)k];
            m.w = meta[0].w; m.h = meta[0].h; m.white = meta[0].white; m.exp_s = meta[0].exp_s; m.iso = meta[0].iso;
            m.noise_s = meta[0].noise_s; m.noise_o = meta[0].noise_o;
            copy_device_noise(meta[0], m);
            for (int c = 0; c < 4; ++c) m.black[c] = meta[0].black[c];
            for (int c = 0; c < 3; ++c) m.neutral[c] = meta[0].neutral[c];
            for (int i = 0; i < 2; ++i) for (int j = 0; j < 2; ++j) m.cfa[i][j] = meta[0].cfa[i][j];
        }
        I.s = setup_shot84(meta, I.SW, I.SH, cx0, cy0, I.bayer, &mo, 1, opt.snr_scale);
        base = std::move(meta[0]);
    }
    if (LIB.bad) return I.fail(why, "libgcastartup.so: " + LIB.bad_what);
    Shot84 &s = I.s;
    // alignment tile size: RCam's SNR curve, or forced 16 / 32 / 64 (as EngineOptions::align_tile in the batch engine)
    I.align_tile_rcam = s.align_tile;
    if (opt.align_tile == 16 || opt.align_tile == 32 || opt.align_tile == 64) s.align_tile = opt.align_tile;
    // the base frame's exposure product with the stream's min ISO (setup_shot84 used the min over its N stand-ins)
    s.X[0] = shot84_exposure_product(base, I.min_iso);
    shot84_frame(s, base, base, 0);
    I.base_meta = base;
    I.base_meta.px.clear();
    I.base_meta.px.shrink_to_fit();
    I.W = s.W; I.H = s.H; I.GW = s.GW; I.GH = s.GH; I.QW = I.GW / 2; I.QH = I.GH / 2; I.OW = s.OW; I.OH = s.OH;
    I.tw = s.layout.tw; I.th = s.layout.th;
    const int W = I.W, H = I.H, GW = I.GW, GH = I.GH, QW = I.QW, QH = I.QH, OW = I.OW, OH = I.OH;
    // kFilterVarianceScale from the rejection shader text (second occurrence), as run_mfm84
    float k_green = 0, k_rgb = 0;
    {
        const char *key = "kFilterVarianceScale = green_only ? ";
        const long long p = LIB.find_text(key, 1);
        char txt[64] = {0};
        if (p >= 0) {
            const size_t at = (size_t)p + std::strlen(key);
            std::memcpy(txt, LIB.data() + at, std::min<size_t>(63, LIB.size() - at));
        }
        if (p < 0 || std::sscanf(txt, "%f : %f", &k_green, &k_rgb) != 2) return I.fail(why, "kFilterVarianceScale not found in the library");
    }
    if (!rcam84::load_resolve_tuning_mem(LIB.data(), LIB.size(), &I.rtun)) return I.fail(why, "cannot read the resolve tuning from the library");
    // robustness values: RCam's (RobustnessTuning84 defaults)
    RobustnessValues84 &RV = I.RV;
    const float fr2016 = 2016.0f / (float)GW;
    RV.mult_rgb = s.p[14]; RV.mult_green = s.p[15]; RV.boost = s.p[16]; RV.boost_var = s.p[17];
    RV.motion_factor = s.p[18]; RV.motion_thresh = fr2016 * RV.motion_factor;
    RV.unb_factor = 0.0001f; RV.unb_thresh = fr2016 * RV.unb_factor;
    RV.unb_scale = s.unb_scale; RV.unb_offset = s.unb_offset;
    RV.fvs_green = k_green; RV.fvs_rgb = k_rgb;
    RV.green_ratio = 3.0f; RV.dilate_bias = 0.2f; RV.dilate_div = 2.0f; RV.noise_mult = 1.0f;
    RV.weight_scale = s.weight_scale;
    I.inv_div = 0.5f;
    // unblocker (base frame)
    std::vector<uint8_t> unb;
    {
        float S4[4], O4[4];
        for (int c = 0; c < 4; ++c) { S4[c] = site_noise_s(base, c); O4[c] = site_noise_o(base, c); }
        const Unblocker84Params up = unblocker84_params_from_dng((Cfa84)I.bayer, base.black, base.white, S4, O4, 8,
                                                                 RV.unb_scale, RV.unb_offset);
        unblocker84(base.px.data(), W, H, W, up, unb, I.uw, I.uh);
    }
    if (LIB.bad) return I.fail(why, "libgcastartup.so: " + LIB.bad_what);
    LIB.release();
    // ---- device buffers
    I.b_alu = I.alloc(alu_blob.raw_bytes());
    if (!I.b_alu) return I.fail(why, "out of GPU memory (ALU tables)");
    {
        std::string e;
        if (!alu_blob.inflate_into(I.b_alu.cpu, I.b_alu.bytes, &e)) return I.fail(why, e);
    }
    I.alu_c = (const sb84_u8 *)I.b_alu.cpu;
    I.tgx = tc_table(GW); I.tgy = tc_table(GH); I.tqx = tc_table(QW); I.tqy = tc_table(QH); I.tox = tc_table(OW); I.toy = tc_table(OH);
    I.b_tgx = I.alloc(I.tgx.size() * 4); I.b_tgy = I.alloc(I.tgy.size() * 4); I.b_tqx = I.alloc(I.tqx.size() * 4);
    I.b_tqy = I.alloc(I.tqy.size() * 4); I.b_tox = I.alloc(I.tox.size() * 4); I.b_toy = I.alloc(I.toy.size() * 4);
    I.b_unb = I.alloc((size_t)std::max(1, I.uw * I.uh));
    const size_t gpx = (size_t)GW * GH, qpx = (size_t)QW * QH;
    I.b_guide0 = I.alloc(gpx * 8); I.b_baseref = I.alloc(gpx * 8); I.b_alt = I.alloc(gpx * 8); I.b_rej = I.alloc(gpx);
    I.b_accum = I.alloc(qpx);
    I.b_acc = I.alloc((size_t)OW * OH * 12);   // six fp16 accumulators per output pixel, the whole image
    I.b_raw0 = I.alloc((size_t)W * H * 2); I.b_cov0 = I.alloc(gpx * 4); I.b_lut0 = I.alloc(80 * 4);
    I.b_raw = I.alloc((size_t)W * H * 2); I.b_cov = I.alloc(gpx * 4); I.b_lut = I.alloc(80 * 4); I.b_dil = I.alloc(qpx);
    I.b_flow = I.alloc((size_t)I.tw * I.th * 8);
    if (!I.b_tgx || !I.b_tgy || !I.b_tqx || !I.b_tqy || !I.b_tox || !I.b_toy || !I.b_unb || !I.b_guide0 || !I.b_baseref ||
        !I.b_alt || !I.b_rej || !I.b_accum || !I.b_acc || !I.b_raw0 || !I.b_cov0 || !I.b_lut0 || !I.b_raw || !I.b_cov ||
        !I.b_lut || !I.b_dil || !I.b_flow)
        return I.fail(why, "out of GPU memory");
    std::memcpy(I.b_tgx.cpu, I.tgx.data(), I.tgx.size() * 4);
    std::memcpy(I.b_tgy.cpu, I.tgy.data(), I.tgy.size() * 4);
    std::memcpy(I.b_tqx.cpu, I.tqx.data(), I.tqx.size() * 4);
    std::memcpy(I.b_tqy.cpu, I.tqy.data(), I.tqy.size() * 4);
    std::memcpy(I.b_tox.cpu, I.tox.data(), I.tox.size() * 4);
    std::memcpy(I.b_toy.cpu, I.toy.data(), I.toy.size() * 4);
    if (I.uw * I.uh > 0) std::memcpy(I.b_unb.cpu, unb.data(), (size_t)I.uw * I.uh);
    std::vector<uint8_t>().swap(unb);
    {
        const std::vector<float> lut = noise_lut84(s, 0);
        if (!lut_exact(lut)) return I.fail(why, "noise LUT outside the exact texture-filter model");
        std::memcpy(I.b_lut0.cpu, lut.data(), 80 * 4);
    }
    std::memcpy(I.b_raw0.cpu, base.px.data(), (size_t)W * H * 2);
    std::vector<uint16_t>().swap(base.px);
    std::memset(I.b_acc.cpu, 0, (size_t)OW * OH * 12);
    // ---- uniforms
    I.gts[0] = (float)GW; I.gts[1] = (float)GH; I.gts[2] = 1.0f / (float)GW; I.gts[3] = 1.0f / (float)GH;
    I.swz = I.bayer == 2 ? 1 : (I.bayer == 3 ? 2 : (I.bayer == 4 ? 3 : 0));
    I.g01swap = I.bayer == 2 || I.bayer == 4;
    I.b15[0] = 1.5f / (float)W; I.b15[1] = 1.5f / (float)H; I.b15[2] = 1.0f - 1.5f / (float)W; I.b15[3] = 1.0f - 1.5f / (float)H;
    I.nsb[0] = 9.0f / 10.0f; I.nsb[1] = 1.0f / 2.0f; I.nsb[2] = 0.5f / 10.0f; I.nsb[3] = 0.5f / 2.0f;
    std::memset(&I.BP, 0, sizeof I.BP);
    for (int i = 0; i < 4; ++i) I.BP.ts[i] = I.gts[i];
    I.BP.GW = GW; I.BP.GH = GH;
    std::memset(&I.DP, 0, sizeof I.DP);
    for (int i = 0; i < 4; ++i) I.DP.ts[i] = I.gts[i];
    I.DP.bias = RV.dilate_bias; I.DP.inv_div = I.inv_div; I.DP.GW = GW; I.DP.GH = GH; I.DP.QW = QW; I.DP.QH = QH;
    I.AP.scale = RV.weight_scale; I.AP.QW = QW; I.AP.QH = QH;
    // self-check samples of the merge (stride as the batch engine's merge check)
    if (opt.verify_stride > 0) {
        I.accum_ref.assign(qpx, 0);
        for (long long i = 7 % opt.verify_stride; i < (long long)OW * OH; i += opt.verify_stride) I.msamp.push_back(i);
        I.macc.assign(I.msamp.size() * 6, 0);
    }
    I.fold = N > Impl::kGroup;
    if (I.fold) {
        I.host_acc.assign((size_t)OW * OH * 6, 0.0f);
        I.macc_f.assign(I.macc.size(), 0.0f);
    }
    // ---- guide 0 + base reference filter, the base frame's merge (GPU)
    I.progress("SABRE 8.4 (streaming): base frame", 0.0f);
    I.dev.guide(I.guide_params(0), I.b_alu, I.b_raw0, I.b_lut0, I.b_tgx, I.b_tgy, I.b_guide0, I.b_cov0);
    I.dev.baseref(I.BP, I.b_alu, I.b_guide0, I.b_tgx, I.b_tgy, I.b_baseref);
    I.dev.merge(I.merge_params(0), I.b_alu, I.b_raw0, I.b_cov0, I.b_accum, I.b_lut0, I.b_tox, I.b_toy, I.b_acc);
    I.dev.commit();
    {
        std::string e;
        if (!I.dev.wait(&e)) return I.fail(why, "GPU: " + e);
    }
    I.verify_frame(0, I.b_raw0, I.b_lut0, I.b_cov0, SbBuf84(), SbBuf84());
    I.free_buf(I.b_cov0);   // only the base frame's merge reads it
    // ---- the aligner's base pyramid
    I.prm.tile_size = s.align_tile; I.prm.flow_stride = s.flow_stride; I.prm.white_level = s.white;
    I.prm.out_w = I.tw; I.prm.out_h = I.th; I.prm.out_x0 = 0; I.prm.out_y0 = 0;
    rcam84::RawFrame r0;
    r0.data = (const uint16_t *)I.b_raw0.cpu; r0.width = W; r0.height = H; r0.stride = W;
    r0.x0 = -2 * s.layout.ox; r0.y0 = -2 * s.layout.oy;
    for (int c = 0; c < 4; ++c) r0.black[c] = I.base_meta.black[c];
    r0.gain = s.X[0] / s.X[0];
    r0.grid_offset_x = s.jx[0]; r0.grid_offset_y = s.jy[0];
    try {
        I.bp = rcam84::build_base(r0, I.prm);
    } catch (const std::exception &e) {
        return I.fail(why, std::string("alignment (base pyramid): ") + e.what());
    } catch (...) {
        return I.fail(why, "alignment (base pyramid) failed");
    }
    I.NF = 1;
    return true;
}

bool StreamMerge84::add(RawFrame &f, std::string *why) {
    Impl &I = *d;
    if (!I.started || I.NF < 1 || I.finished) { if (why) *why = "stream not started"; return false; }
    const int k = I.NF;
    if (k >= I.opt.planned_frames) { if (why) *why = "more frames than planned"; return false; }
    if (f.w != I.W || f.h != I.H || f.px.size() != (size_t)I.W * I.H || bayer_enum(f) != I.bayer) {
        if (why) *why = "frame differs in size or CFA";
        return false;
    }
    Shot84 &s = I.s;
    const int W = I.W, H = I.H, GW = I.GW, GH = I.GH;
    // per-frame values, exactly as setup_shot84
    s.X[(size_t)k] = shot84_exposure_product(f, I.min_iso);
    shot84_frame(s, I.base_meta, f, k);
    {
        const std::vector<float> lut = noise_lut84(s, k);
        if (!lut_exact(lut)) { if (why) *why = "noise LUT outside the exact texture-filter model"; return false; }
        std::memcpy(I.b_lut.cpu, lut.data(), 80 * 4);
    }
    std::memcpy(I.b_raw.cpu, f.px.data(), (size_t)W * H * 2);
    std::vector<uint16_t>().swap(f.px);
    // RCam 8.4 alignment against the base pyramid (CPU), ConvertAlignment -> fp16 flow texture
    {
        rcam84::RawFrame r;
        r.data = (const uint16_t *)I.b_raw.cpu; r.width = W; r.height = H; r.stride = W;
        r.x0 = -2 * s.layout.ox; r.y0 = -2 * s.layout.oy;
        for (int c = 0; c < 4; ++c) r.black[c] = f.black[c];
        r.gain = s.X[0] / s.X[(size_t)k];
        r.grid_offset_x = s.jx[(size_t)k]; r.grid_offset_y = s.jy[(size_t)k];
        std::vector<uint16_t> tex;
        try {
            rcam84::Flow fl = rcam84::align_frame(I.bp, r, I.prm);
            tex = rcam84::to_flow_texture(fl, 1.0f / (float)GW, 1.0f / (float)GH, true);
        } catch (const std::exception &e) {
            if (why) *why = std::string("alignment: ") + e.what();
            return false;
        } catch (...) {
            if (why) *why = "alignment failed";
            return false;
        }
        if (tex.size() != (size_t)I.tw * I.th * 4) { if (why) *why = "alignment output size"; return false; }
        std::memcpy(I.b_flow.cpu, tex.data(), tex.size() * 2);
    }
    // robustness + accumulate + merge of this frame (GPU)
    I.dev.guide(I.guide_params(k), I.b_alu, I.b_raw, I.b_lut, I.b_tgx, I.b_tgy, I.b_alt, I.b_cov);
    I.dev.reject(I.reject_params(k), I.b_alu, I.b_baseref, I.b_alt, I.b_flow, I.b_unb, I.b_lut, I.b_tgx, I.b_tgy, I.b_rej);
    I.dev.dilate(I.DP, I.b_alu, I.b_rej, I.b_tqx, I.b_tqy, I.b_dil);
    I.dev.accum(I.AP, I.b_alu, I.b_dil, I.b_tqx, I.b_tqy, I.b_accum);
    I.dev.merge(I.merge_params(k), I.b_alu, I.b_raw, I.b_cov, I.b_dil, I.b_flow, I.b_tox, I.b_toy, I.b_acc);
    I.dev.commit();
    {
        std::string e;
        if (!I.dev.wait(&e)) { if (why) *why = "GPU: " + e; return false; }
    }
    I.verify_frame(k, I.b_raw, I.b_lut, I.b_cov, I.b_dil, I.b_flow);
    ++I.NF;
    if (I.fold && I.NF % Impl::kGroup == 0) I.fold_acc();
    return true;
}

bool StreamMerge84::finish(EngineResult &res, std::string *why) {
    Impl &I = *d;
    res = EngineResult();
    if (!I.started || I.finished) { if (why) *why = "stream not started"; return false; }
    I.finished = true;
    const int NF = I.NF;
    if (NF < 2) { if (why) *why = "fewer than 2 frames merged"; return false; }
    Shot84 &s = I.s;
    const int OW = I.OW, OH = I.OH, QW = I.QW, QH = I.QH;
    // the aligner's base pyramid, the guides and the per-frame buffers are not needed any more
    I.bp = rcam84::BasePyramid();
    for (SbBuf84 *b : {&I.b_guide0, &I.b_baseref, &I.b_alt, &I.b_rej, &I.b_unb, &I.b_raw, &I.b_cov, &I.b_lut, &I.b_dil,
                       &I.b_flow, &I.b_raw0, &I.b_lut0})
        I.free_buf(*b);
    // resolve parameters with the frames merged
    rcam84::ResolveParams rp;
    {
        rcam84::ResolveShot rs;
        rs.bayer = I.bayer; rs.white_level = s.white; rs.gray_scale = std::max(0x4000 / (s.white + 1), 1); rs.num_frames = NF;
        for (int c = 0; c < 4; ++c) { rs.wb_gains_rggb[c] = s.wb[c]; rs.black_levels_bayer[c] = I.base_meta.black[c]; }
        rs.snr = s.snr;
        rs.safe_gain = 1.0f;
        if (!rcam84::resolve_params_from_shot(rs, I.rtun, &rp)) { if (why) *why = "resolve parameters"; return false; }
        res.black = (int)std::lround(rp.final_black[1]);
        res.white = rp.white;
    }
    // normalise (whole image): alpha = accumulated x weight_scale / NF + 1 / NF
    Sb84NormP NP;
    std::memset(&NP, 0, sizeof NP);
    NP.a_scale = I.RV.weight_scale / (float)NF;
    NP.a_bias = 1.0f / (float)NF;
    NP.OW = OW; NP.QW = QW; NP.QH = QH;
    NP.y0 = 0;
    NP.rows = OH;
    I.progress("SABRE 8.4 (streaming): normalise", 0.9f);
    SbBuf84 b_norm;
    std::vector<uint16_t> host_norm;
    const uint16_t *nb = nullptr;
    long long zero_w = 0;
    if (!I.fold) {   // RCam's normalise pass (GPU) on RCam's fp16 accumulators
        b_norm = I.alloc((size_t)OW * OH * 8);
        if (!b_norm) { if (why) *why = "out of GPU memory (normalise)"; return false; }
        I.dev.norm(NP, I.b_alu, I.b_accum, I.b_tox, I.b_toy, I.b_acc, b_norm);
        I.dev.commit();
        std::string e;
        if (!I.dev.wait(&e)) { if (why) *why = "GPU: " + e; return false; }
        const uint16_t *ac = (const uint16_t *)I.b_acc.cpu;
        nb = (const uint16_t *)b_norm.cpu;
        for (size_t i = 0; i < (size_t)OW * OH; ++i) {   // empty-output guard: a pixel without merge weight
            const uint16_t *a = ac + i * 6;
            if (!(a[3] & 0x7fff) || !(a[4] & 0x7fff) || !(a[5] & 0x7fff)) ++zero_w;
        }
    } else {         // folded accumulators: the normalise pass's formula on the float sums (CPU)
        if (I.NF % Impl::kGroup != 0) I.fold_acc();
        host_norm.assign((size_t)OW * OH * 4, 0);
        const sb84_u8 *am = (const sb84_u8 *)I.b_accum.cpu;
        for (int y = 0; y < OH; ++y)
            for (int x = 0; x < OW; ++x) {
                const size_t i = (size_t)y * OW + x;
                const float *a = &I.host_acc[i * 6];
                if (!(a[3] > 0.0f) || !(a[4] > 0.0f) || !(a[5] > 0.0f)) ++zero_w;
                const float al = sb84_sample_u8(I.alu_c, am, QW, QH, I.tox[(size_t)x], I.toy[(size_t)y]);
                const float alpha = sb84_mad(al, NP.a_scale, NP.a_bias);
                for (int c = 0; c < 3; ++c) {
                    const float inv = sb84_q16(sb84_g_rcp(I.alu_c, sb84_max(a[3 + c], SB84_K_1EM7)));
                    host_norm[i * 4 + c] = (uint16_t)sb84_f2h(a[c] * inv, true);
                }
                host_norm[i * 4 + 3] = (uint16_t)sb84_f2h(alpha, true);
            }
        std::vector<float>().swap(I.host_acc);
        nb = host_norm.data();
    }
    for (size_t j = 0; j < I.msamp.size() && !I.fold; ++j) {
        const long long i = I.msamp[j];
        const int x = (int)(i % OW), yy = (int)(i / OW);
        sb84_u32 o4[4];
        sb84_norm_pixel(I.alu_c, NP, (const sb84_u8 *)I.b_accum.cpu, I.tox[(size_t)x], I.toy[(size_t)yy], &I.macc[j * 6], o4);
        for (int c = 0; c < 4; ++c) I.vcheck("merge+normalise", NF - 1, i, nb[i * 4 + c], o4[c]);
    }
    if (zero_w > 0) {
        char b[200];
        std::snprintf(b, sizeof b, "the GPU (%s) returned an empty merge (%lld pixels without merge weight): nothing was saved",
                      I.dev.name(), zero_w);
        if (why) *why = b;
        return false;
    }
    {   // fraction of frames merged (post84.py), for the diagnostics
        const uint8_t *a = (const uint8_t *)I.b_accum.cpu;
        double fsum = 0.0;
        const size_t qpx = (size_t)QW * QH;
        for (size_t i = 0; i < qpx; ++i) {
            const float f = (((float)a[i] / 255.0f) * I.RV.weight_scale) / (float)(NF - 1);
            fsum += std::min(1.0f, std::max(0.0f, f));
        }
        res.accum_mean_fraction = qpx ? fsum / (double)qpx : 0.0;
    }
    I.free_buf(I.b_acc);
    // resolve (rows in chunks), DNG, preview
    int PW = 0, PH = 0;
    dng_preview_size(OW, OH, I.opt.preview_max_side, PW, PH);
    AdobeDngWriter dng;
    if (!I.opt.dng_path.empty() && !dng.open(I.opt.dng_path, OW, OH, PW, PH, I.opt.dng_tags, res.black, res.white, I.opt.software)) {
        if (why) *why = "cannot open " + I.opt.dng_path;
        return false;
    }
    if (I.opt.keep_rgb) res.rgb.assign((size_t)OW * OH * 3, 0);
    std::vector<float> plin((size_t)PW * PH * 3, 0.0f);
    const float pv_range = (float)(res.white - res.black), pv_g[3] = {s.wb[0], s.wb[1], s.wb[3]};
    std::vector<uint16_t> out16;
    unsigned out_max = 0;
    for (int y0 = 0; y0 < OH; y0 += 256) {
        const int y1 = std::min(OH, y0 + 256), rows = y1 - y0;
        out16.assign((size_t)rows * OW * 3, 0);
        rcam84::resolve84_rows(nb, 0, OW, OH, 4, (ptrdiff_t)OW * 4, rp, y0, y1, out16.data(), 3, (ptrdiff_t)OW * 3, 0);
        for (const uint16_t v : out16) out_max = std::max<unsigned>(out_max, v);
        if (!I.opt.dng_path.empty() && !dng.write_rows(out16.data(), rows)) {
            dng.abort();
            if (why) *why = "cannot write the DNG";
            return false;
        }
        if (I.opt.keep_rgb) std::memcpy(&res.rgb[(size_t)y0 * OW * 3], out16.data(), out16.size() * 2);
        for (int py = 0; py < PH; ++py) {
            const int y = std::min(OH - 1, (int)(((double)py + 0.5) * OH / PH));
            if (y < y0 || y >= y1) continue;
            for (int px = 0; px < PW; ++px) {
                const int x = std::min(OW - 1, (int)(((double)px + 0.5) * OW / PW));
                const uint16_t *v = &out16[((size_t)(y - y0) * OW + x) * 3];
                for (int c = 0; c < 3; ++c)
                    plin[((size_t)py * PW + px) * 3 + c] = std::max(0.0f, ((float)v[c] - (float)res.black) / pv_range);
            }
        }
    }
    I.free_buf(b_norm);
    std::vector<uint16_t>().swap(host_norm);
    if ((int)out_max <= res.black) {
        dng.abort();
        if (why) *why = "the merge is empty (no value above black): nothing was saved";
        return false;
    }
    {
        const float neutral[3] = {1.0f / pv_g[0], 1.0f / pv_g[1], 1.0f / pv_g[2]};
        res.preview.resize(plin.size());
        dng_render_preview(I.opt.dng_tags, neutral, plin.data(), plin.size() / 3, res.preview.data());
        res.PW = PW;
        res.PH = PH;
    }
    if (!I.opt.dng_path.empty() && !dng.close(res.preview.data())) {
        if (why) *why = "cannot finish the DNG";
        return false;
    }
    res.ok = true;
    res.W = I.W; res.H = I.H; res.GW = I.GW; res.GH = I.GH; res.QW = QW; res.QH = QH; res.OW = OW; res.OH = OH; res.frames = NF;
    res.sensor_w = I.SW; res.sensor_h = I.SH; res.bayer = I.bayer;
    res.msl = s.msl; res.snr = s.snr;
    for (int i = 0; i < 4; ++i) { res.wb[i] = s.wb[i]; res.rectA[i] = s.rectA[i]; res.rectB[i] = s.rectB[i]; }
    res.align_tile = s.align_tile; res.align_tile_rcam = I.align_tile_rcam; res.merge_tile = s.merge_tile;
    res.weight_scale = I.RV.weight_scale;
    res.rob = I.RV;
    res.base_index = 0;
    for (int k = 0; k < NF; ++k) res.frame_order.push_back(k);
    res.base = I.base_meta;
    res.verify_checked = I.v_checked;
    res.verify_mismatch = I.v_mismatch;
    res.verify_first = I.v_first;
    res.device_peak = I.dev.peak_bytes();
    res.seconds = now_s() - I.t0;
    char b[400];
    std::snprintf(b, sizeof b, "SABRE 8.4 streaming: %d frames (planned %d) %dx%d, snr %.4g, weight scale %.6g, mean fraction of "
                  "frames merged %.4f, GPU self-check %lld of %lld differ%s%s\n", NF, I.opt.planned_frames, OW, OH,
                  (double)s.snr, (double)I.RV.weight_scale, res.accum_mean_fraction, I.v_mismatch, I.v_checked,
                  I.v_first.empty() ? "" : "; first: ", I.v_first.substr(0, 160).c_str());
    res.diag = b;
    I.release_all();
    return true;
}

}  // namespace mfm84
