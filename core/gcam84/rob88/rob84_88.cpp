// rob84_88.cpp - see rob84_88.h. The pass order, uniforms and buffers follow the 8.4 replica's engine
// (core/gcam84/sabre/sabre84_engine.cpp of the 8.4 app branch, = the reference's run_frames()) for the robustness half;
// only the inputs (88759c3's frames, flow) and the output (the dilated weight as 88759c3's R) are adapted.
#include "rob84_88.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>

#include "../../parallel.h"
#include "../sabre/cpu/gcam84_align.h"
#include "../sabre/cpu/lib84.h"
#include "../sabre/cpu/mopt84.h"
#include "../sabre/cpu/png84.h"
#include "../sabre/cpu/rawio.h"
#include "../sabre/cpu/shot84.h"
#include "../sabre/cpu/unblocker84.h"
#include "../sabre/sabre84_alu.h"
#include "../sabre/sabre84_device.h"
#if defined(__APPLE__)
#include "../sabre/sabre84_metal.h"
#endif
// Bit-exactness: IEEE float / double, no contraction of a*b+c (PC: -ffp-contract=off; Xcode: these pragmas + the
// target's -ffp-contract=off).
#if defined(__clang__)
#pragma clang fp contract(off)
#pragma STDC FP_CONTRACT OFF
#endif

namespace sabre84 {
// Google's tuning data (cpu/lib84.h), loaded per burst and released as soon as every value is read. (The 8.4 app
// defines this in sabre84_engine.cpp, which is not part of this build.)
LibData LIB;
}  // namespace sabre84

namespace rob88 {

using namespace sabre84;

namespace {

std::mutex g_mu;
std::string g_notice, g_diag;

// gpu::rtz_f / gpu::frag_tc (coord_mode 6, the reference GPU's attribute interpolation), verbatim from the engine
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
// a LUT lookup is exact in 64 bits when the non-zero products of two neighbouring texels are within 21 binades
// (sb84_f32_bilerp); verbatim from the engine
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
uint8_t u8r(float v) {   // np.clip(np.rint(v), 0, 255) (post84.py)
    const float r = std::nearbyint(v);
    return (uint8_t)(r < 0.0f ? 0.0f : (r > 255.0f ? 255.0f : r));
}

// The CPU device: the same per-pixel functions (gpu/sb84_passes.h) compiled as C++, rows in parallel. Every texel is
// independent, so the result does not depend on the scheduling. The PC build and the Apple fallback.
class CpuDevice84 : public SabreDevice84 {
public:
    const char *name() const override { return "CPU (sb84 passes as C++)"; }
    SbBuf84 alloc(size_t bytes) override {
        SbBuf84 b;
        void *p = std::calloc(bytes ? bytes : 1, 1);
        if (!p) return b;
        b.handle = p; b.cpu = p; b.bytes = bytes;
        cur_ += bytes; peak_ = std::max(peak_, cur_);
        return b;
    }
    void release(SbBuf84 &b) override {
        if (b.cpu) { std::free(b.cpu); cur_ -= b.bytes; }
        b = SbBuf84();
    }
    void guide(const Sb84GuideP &p, SbBuf84 alu, SbBuf84 raw, SbBuf84 lut, SbBuf84 tcx, SbBuf84 tcy, SbBuf84 guide,
               SbBuf84 cov) override {
        const sb84_u8 *a = (const sb84_u8 *)alu.cpu;
        const float *tx = (const float *)tcx.cpu, *ty = (const float *)tcy.cpu;
        hhsr::parallel_rows(p.GH, 0, [&](int y) {
            for (int x = 0; x < p.GW; ++x) {
                sb84_u32 g4[4], cc = 0;
                sb84_guide_pixel(a, p, (const sb84_u16 *)raw.cpu, (const float *)lut.cpu, tx[x], ty[y], g4, cc);
                const size_t i = (size_t)y * p.GW + x;
                for (int c = 0; c < 4; ++c) ((uint16_t *)guide.cpu)[i * 4 + c] = (uint16_t)g4[c];
                ((uint32_t *)cov.cpu)[i] = cc;
            }
        });
    }
    void baseref(const Sb84BaseRefP &p, SbBuf84 alu, SbBuf84 guide0, SbBuf84 tcx, SbBuf84 tcy, SbBuf84 out) override {
        const sb84_u8 *a = (const sb84_u8 *)alu.cpu;
        const float *tx = (const float *)tcx.cpu, *ty = (const float *)tcy.cpu;
        hhsr::parallel_rows(p.GH, 0, [&](int y) {
            for (int x = 0; x < p.GW; ++x) {
                sb84_u32 o4[4];
                sb84_baseref_pixel(a, p, (const sb84_u16 *)guide0.cpu, tx[x], ty[y], o4);
                const size_t i = (size_t)y * p.GW + x;
                for (int c = 0; c < 4; ++c) ((uint16_t *)out.cpu)[i * 4 + c] = (uint16_t)o4[c];
            }
        });
    }
    void reject(const Sb84RejectP &p, SbBuf84 alu, SbBuf84 baseref, SbBuf84 alt, SbBuf84 flow, SbBuf84 unb, SbBuf84 lut,
                SbBuf84 tcx, SbBuf84 tcy, SbBuf84 rej) override {
        const sb84_u8 *a = (const sb84_u8 *)alu.cpu;
        const float *tx = (const float *)tcx.cpu, *ty = (const float *)tcy.cpu;
        hhsr::parallel_rows(p.GH, 0, [&](int y) {
            for (int x = 0; x < p.GW; ++x)
                ((uint8_t *)rej.cpu)[(size_t)y * p.GW + x] = (uint8_t)sb84_reject_pixel(
                    a, p, (const sb84_u16 *)baseref.cpu, (const sb84_u16 *)alt.cpu, (const sb84_u16 *)flow.cpu,
                    (const sb84_u8 *)unb.cpu, (const float *)lut.cpu, tx[x], ty[y]);
        });
    }
    void dilate(const Sb84DilateP &p, SbBuf84 alu, SbBuf84 rej, SbBuf84 tqx, SbBuf84 tqy, SbBuf84 dil) override {
        const sb84_u8 *a = (const sb84_u8 *)alu.cpu;
        const float *tx = (const float *)tqx.cpu, *ty = (const float *)tqy.cpu;
        hhsr::parallel_rows(p.QH, 0, [&](int y) {
            for (int x = 0; x < p.QW; ++x)
                ((uint8_t *)dil.cpu)[(size_t)y * p.QW + x] = (uint8_t)sb84_dilate_pixel(a, p, (const sb84_u8 *)rej.cpu, tx[x], ty[y]);
        });
    }
    void accum(const Sb84AccumP &p, SbBuf84 alu, SbBuf84 dil, SbBuf84 tqx, SbBuf84 tqy, SbBuf84 accum) override {
        const sb84_u8 *a = (const sb84_u8 *)alu.cpu;
        const float *tx = (const float *)tqx.cpu, *ty = (const float *)tqy.cpu;
        hhsr::parallel_rows(p.QH, 0, [&](int y) {
            for (int x = 0; x < p.QW; ++x) {
                uint8_t &o = ((uint8_t *)accum.cpu)[(size_t)y * p.QW + x];
                o = (uint8_t)sb84_accum_pixel(a, p, (const sb84_u8 *)dil.cpu, tx[x], ty[y], (sb84_u32)o);
            }
        });
    }
    // the merge and normalise passes belong to SABRE's merge, which this build does not run (88759c3's merge does)
    void merge(const Sb84MergeP &, SbBuf84, SbBuf84, SbBuf84, SbBuf84, SbBuf84, SbBuf84, SbBuf84, SbBuf84) override {}
    void norm(const Sb84NormP &, SbBuf84, SbBuf84, SbBuf84, SbBuf84, SbBuf84, SbBuf84) override {}
    void commit() override {}
    bool wait(std::string *) override { return true; }
    size_t allocated_bytes() const override { return cur_; }
    size_t peak_bytes() const override { return peak_; }

private:
    size_t cur_ = 0, peak_ = 0;
};

}  // namespace

// ------------------------------------------------------------------------------------------------ per-burst state
struct Burst84::Impl {
    std::unique_ptr<SabreDevice84> dev;
    bool cpu_device = true;
    std::vector<SbBuf84> owned;
    Shot84 s;
    int bayer = 2, min_iso = 0, swz = 0;
    bool g01swap = false;
    std::vector<float> tgx, tgy, tqx, tqy, tox, toy;   // fragment coordinates of the guide / quarter / raw grids
    SbBuf84 b_alu, b_tgx, b_tgy, b_tqx, b_tqy, b_unb, b_baseref, b_alt, b_rej, b_accum, b_raw, b_cov, b_lut, b_dil, b_flow;
    int uw = 0, uh = 0;
    float inv_div = 0.5f;
    std::vector<float> lut;   // the current frame's noise LUT (host copy, for the self-check)
    std::vector<uint8_t> accum_ref;
    std::string notes;

    SbBuf84 alloc(size_t bytes) {
        SbBuf84 b = dev->alloc(bytes);
        if (b) owned.push_back(b);
        return b;
    }
    void release(SbBuf84 &b) {
        for (auto it = owned.begin(); it != owned.end(); ++it)
            if (it->handle == b.handle && it->cpu == b.cpu) { owned.erase(it); break; }
        dev->release(b);
    }
    ~Impl() {
        if (dev) for (auto &b : owned) dev->release(b);
        owned.clear();
    }
};

Burst84::~Burst84() {}

const uint8_t *Burst84::rej() const { return (const uint8_t *)d->b_rej.cpu; }
const uint8_t *Burst84::dil() const { return (const uint8_t *)d->b_dil.cpu; }
const uint8_t *Burst84::accum() const { return (const uint8_t *)d->b_accum.cpu; }

void Burst84::gcam_jitter(int k, int &jx, int &jy) const {
    jx = jy = 0;
    if (k <= 0) return;
    if (k < (int)d->s.jx.size()) { jx = d->s.jx[(size_t)k]; jy = d->s.jy[(size_t)k]; }
}

// ------------------------------------------------------------------------------------------------ helpers
static void frame_from_dn(const hhsr::RawDN84 &dn, int W, int H, bool with_px, RawFrame &f) {
    f.w = W; f.h = H;
    if (with_px) {
        f.px.resize((size_t)W * H);
        for (int y = 0; y < H; ++y) std::memcpy(&f.px[(size_t)y * W], &dn.px[(size_t)y * dn.w], (size_t)W * 2);
    }
    for (int i = 0; i < 4; ++i) f.black[i] = dn.black[i];
    f.white = dn.white;
    f.exp_s = dn.exp_s;
    f.iso = dn.iso;
    for (int i = 0; i < 3; ++i) f.neutral[i] = dn.neutral[i];
    f.noise_s = dn.noise_s;
    f.noise_o = dn.noise_o;
    for (int i = 0; i < 2; ++i)
        for (int j = 0; j < 2; ++j) f.cfa[i][j] = dn.cfa[i][j];
}

bool resources_present(const hhsr::Config &cfg, std::string *why) {
    if (cfg.gcam84_lib_path.empty()) {
        if (why) *why = "the Google Camera 8.4 library is not imported (Settings > Import Google Camera 8.4 library)";
        return false;
    }
    FILE *f = std::fopen(cfg.gcam84_lib_path.c_str(), "rb");
    if (!f) {
        if (why) *why = "the Google Camera 8.4 library is not imported (cannot open " + cfg.gcam84_lib_path + ")";
        return false;
    }
    std::fclose(f);
    if (cfg.gcam84_alu_path.empty()) {
        if (why) *why = "sabre84_alu.bin is missing from the app bundle";
        return false;
    }
    return true;
}

std::shared_ptr<Burst84> begin_burst(const hhsr::RawDN84 &ref, int n_frames, const hhsr::Config &cfg, std::string *why) {
    auto fail = [&](const std::string &m) -> std::shared_ptr<Burst84> {
        LIB.release();
        if (why) *why = m;
        return nullptr;
    };
    if (!resources_present(cfg, why)) return nullptr;
    if (n_frames < 2) return fail("needs at least 2 frames");
    const int W = ref.w & ~3, H = ref.h & ~3;
    if (W < 64 || H < 64 || ref.px.size() < (size_t)ref.w * ref.h) return fail("the reference frame has no raw samples");
    if (!ref.has_neutral || !ref.has_noise) return fail("the reference frame lacks AsShotNeutral / NoiseProfile (GCam 8.4 needs both)");
    if (ref.white <= 0) return fail("the reference frame has no white level");

    std::shared_ptr<Burst84> B(new Burst84());
    B->d.reset(new Burst84::Impl());
    Burst84::Impl &I = *B->d;
    // device: Metal on the phone (fast math off, run-time compiled), the CPU device elsewhere / as a fallback
#if defined(__APPLE__)
    {
        std::string mwhy;
        I.dev = make_metal_device(&mwhy);
        if (I.dev) I.cpu_device = false;
        else I.notes += "Metal unavailable (" + mwhy.substr(0, 300) + "), 8.4 passes on the CPU; ";
    }
#endif
    if (!I.dev) { I.dev.reset(new CpuDevice84()); I.cpu_device = true; }
    B->device_name = I.dev->name();

    // ---- the shot: frame 0 = the reference with its samples, the other N - 1 slots carry its metadata until each
    // comparison frame arrives (frame() re-derives its own per-frame values)
    std::vector<RawFrame> fr((size_t)n_frames);
    frame_from_dn(ref, W, H, true, fr[0]);
    if (!(fr[0].exp_s > 0.0) || fr[0].iso <= 0) {   // unknown exposure: equal exposure products (ratio 1)
        fr[0].exp_s = 0.01; fr[0].iso = 100;
        I.notes += "reference exposure unknown: exposure ratios 1; ";
    }
    for (int k = 1; k < n_frames; ++k) {
        frame_from_dn(ref, W, H, false, fr[(size_t)k]);
        fr[(size_t)k].exp_s = fr[0].exp_s;
        fr[(size_t)k].iso = fr[0].iso;
    }
    {
        std::string w2;
        if (!LIB.load(cfg.gcam84_lib_path, &w2)) return fail("libgcastartup.so: " + w2);
    }
    AluBlob84 alu_blob;
    {
        std::string w2;
        if (!alu_blob.open(cfg.gcam84_alu_path, &w2)) return fail(w2);
    }
    I.bayer = bayer_enum(fr[0]);
    I.min_iso = fr[0].iso;
    const MergeOptions84 mo = real_merge_options84(W, H, true, false, 1.0f);
    if (LIB.bad) return fail("libgcastartup.so: " + LIB.bad_what);
    I.s = setup_shot84(fr, W, H, 0, 0, I.bayer, &mo, 1);
    if (LIB.bad) return fail("libgcastartup.so: " + LIB.bad_what);
    Shot84 &s = I.s;
    B->W = s.W; B->H = s.H; B->GW = s.GW; B->GH = s.GH; B->QW = s.GW / 2; B->QH = s.GH / 2;
    B->tw = s.layout.tw; B->th = s.layout.th; B->flow_stride = s.flow_stride; B->NF = n_frames;
    // kFilterVarianceScale (green-only, RGB) of the non-REJECTION_ONLY rejection shader, from the library's shader text
    float k_green = 0, k_rgb = 0;
    {
        const char *key = "kFilterVarianceScale = green_only ? ";
        const long long p = LIB.find_text(key, 1);
        char txt[64] = {0};
        if (p >= 0) {
            const size_t at = (size_t)p + std::strlen(key);
            std::memcpy(txt, LIB.data() + at, std::min<size_t>(63, LIB.size() - at));
        }
        if (p < 0 || std::sscanf(txt, "%f : %f", &k_green, &k_rgb) != 2) return fail("kFilterVarianceScale not found in the library");
    }
    // ---- robustness values (GCam's, or the tuned ones: Config::gcam84_rob_*, < 0 = GCam auto), as the engine
    Values84 &RV = B->values;
    const float fr2016 = 2016.0f / (float)s.GW;
    RV.mult_rgb = cfg.gcam84_rob_mult_rgb >= 0.0f ? cfg.gcam84_rob_mult_rgb : s.p[14];
    RV.mult_green = cfg.gcam84_rob_mult_green >= 0.0f ? cfg.gcam84_rob_mult_green : s.p[15];
    RV.boost = cfg.gcam84_rob_boost >= 0.0f ? cfg.gcam84_rob_boost : s.p[16];
    RV.boost_var = cfg.gcam84_rob_boost_var >= 0.0f ? cfg.gcam84_rob_boost_var : s.p[17];
    const float motion_factor = cfg.gcam84_rob_motion_factor >= 0.0f ? cfg.gcam84_rob_motion_factor : s.p[18];
    RV.motion_thresh = fr2016 * motion_factor;
    const float unb_factor = cfg.gcam84_rob_unb_factor >= 0.0f ? cfg.gcam84_rob_unb_factor : 0.0001f;
    RV.unb_thresh = fr2016 * unb_factor;
    RV.unb_scale = cfg.gcam84_rob_unb_scale >= 0.0f ? cfg.gcam84_rob_unb_scale : s.unb_scale;
    RV.unb_offset = cfg.gcam84_rob_unb_offset >= 0.0f ? cfg.gcam84_rob_unb_offset : s.unb_offset;
    RV.fvs_green = cfg.gcam84_rob_fvs_green >= 0.0f ? cfg.gcam84_rob_fvs_green : k_green;
    RV.fvs_rgb = cfg.gcam84_rob_fvs_rgb >= 0.0f ? cfg.gcam84_rob_fvs_rgb : k_rgb;
    RV.green_ratio = cfg.gcam84_rob_green_ratio >= 0.0f ? cfg.gcam84_rob_green_ratio : 3.0f;
    RV.dilate_bias = cfg.gcam84_rob_dilate_bias >= 0.0f ? cfg.gcam84_rob_dilate_bias : 0.2f;
    RV.dilate_div = cfg.gcam84_rob_dilate_div > 0.0f ? cfg.gcam84_rob_dilate_div : 2.0f;
    RV.noise_mult = cfg.gcam84_rob_noise_mult >= 0.0f ? cfg.gcam84_rob_noise_mult : 1.0f;
    RV.weight_scale = cfg.gcam84_rob_wscale_mult >= 0.0f ? s.weight_scale * cfg.gcam84_rob_wscale_mult : s.weight_scale;
    RV.msl = s.msl;
    RV.snr = s.snr;
    I.inv_div = cfg.gcam84_rob_dilate_div > 0.0f ? 1.0f / cfg.gcam84_rob_dilate_div : 0.5f;   // GCam: r / 2.0f == r * 0.5f
    // ---- noise LUT of the reference, unblocker (reference raw)
    I.lut = noise_lut84(s, 0);
    if (cfg.gcam84_rob_noise_mult >= 0.0f)
        for (float &v : I.lut) v = v * cfg.gcam84_rob_noise_mult;
    if (!lut_exact(I.lut)) return fail("noise LUT outside the exact texture-filter model");
    std::vector<uint8_t> unb;
    {
        float S4[4], O4[4];
        for (int c = 0; c < 4; ++c) { S4[c] = (float)fr[0].noise_s; O4[c] = (float)fr[0].noise_o; }
        const Unblocker84Params up = unblocker84_params_from_dng((Cfa84)I.bayer, fr[0].black, fr[0].white, S4, O4, 8,
                                                                 RV.unb_scale, RV.unb_offset);
        unblocker84(fr[0].px.data(), W, H, W, up, unb, I.uw, I.uh);
    }
    if (LIB.bad) return fail("libgcastartup.so: " + LIB.bad_what);
    LIB.release();   // every value is read
    // ---- device buffers
    const int GW = s.GW, GH = s.GH, QW = B->QW, QH = B->QH;
    I.b_alu = I.alloc(alu_blob.raw_bytes());
    if (!I.b_alu) return fail("out of GPU memory (ALU tables)");
    {
        std::string w2;
        if (!alu_blob.inflate_into(I.b_alu.cpu, I.b_alu.bytes, &w2)) return fail(w2);
    }
    I.tgx = tc_table(GW); I.tgy = tc_table(GH); I.tqx = tc_table(QW); I.tqy = tc_table(QH); I.tox = tc_table(W); I.toy = tc_table(H);
    I.b_tgx = I.alloc(I.tgx.size() * 4); I.b_tgy = I.alloc(I.tgy.size() * 4);
    I.b_tqx = I.alloc(I.tqx.size() * 4); I.b_tqy = I.alloc(I.tqy.size() * 4);
    I.b_unb = I.alloc((size_t)std::max(1, I.uw * I.uh));
    const size_t gpx = (size_t)GW * GH, qpx = (size_t)QW * QH;
    SbBuf84 b_guide0 = I.alloc(gpx * 8);
    I.b_baseref = I.alloc(gpx * 8); I.b_alt = I.alloc(gpx * 8); I.b_rej = I.alloc(gpx); I.b_accum = I.alloc(qpx);
    I.b_raw = I.alloc((size_t)W * H * 2); I.b_cov = I.alloc(gpx * 4); I.b_lut = I.alloc(80 * 4); I.b_dil = I.alloc(qpx);
    I.b_flow = I.alloc((size_t)B->tw * B->th * 8);
    if (!I.b_tgx || !I.b_tgy || !I.b_tqx || !I.b_tqy || !I.b_unb || !b_guide0 || !I.b_baseref || !I.b_alt || !I.b_rej ||
        !I.b_accum || !I.b_raw || !I.b_cov || !I.b_lut || !I.b_dil || !I.b_flow)
        return fail("out of GPU memory");
    std::memcpy(I.b_tgx.cpu, I.tgx.data(), I.tgx.size() * 4);
    std::memcpy(I.b_tgy.cpu, I.tgy.data(), I.tgy.size() * 4);
    std::memcpy(I.b_tqx.cpu, I.tqx.data(), I.tqx.size() * 4);
    std::memcpy(I.b_tqy.cpu, I.tqy.data(), I.tqy.size() * 4);
    if (I.uw * I.uh > 0) std::memcpy(I.b_unb.cpu, unb.data(), (size_t)I.uw * I.uh);
    std::memcpy(I.b_lut.cpu, I.lut.data(), 80 * 4);
    std::memcpy(I.b_raw.cpu, fr[0].px.data(), (size_t)W * H * 2);
    std::memset(I.b_accum.cpu, 0, qpx);
    I.swz = I.bayer == 2 ? 1 : (I.bayer == 3 ? 2 : (I.bayer == 4 ? 3 : 0));
    I.g01swap = I.bayer == 2 || I.bayer == 4;
    I.accum_ref.assign(I.cpu_device ? 0 : qpx, 0);
    // ---- guide 0 + base reference filter
    Sb84GuideP G;
    {
        std::memset(&G, 0, sizeof G);
        const float gts[4] = {(float)GW, (float)GH, 1.0f / (float)GW, 1.0f / (float)GH};
        const float b25[4] = {2.5f / (float)W, 2.5f / (float)H, 1.0f - 2.5f / (float)W, 1.0f - 2.5f / (float)H};
        const float nsb[4] = {9.0f / 10.0f, 1.0f / 2.0f, 0.5f / 10.0f, 0.5f / 2.0f};
        const float *p = s.p;
        const float c1[4] = {1.0f / (p[0] / p[5]), 1.0f / (p[0] * p[4]), p[2], 1.0f / p[0]};
        const float c2[4] = {1.0f / (p[0] * p[1]), 1.0f / p[3], 0, 0};
        const float a = 1.0f / (p[9] - p[8]), bb = 1.0f / (p[13] - p[12]);
        const float rgf[4] = {a * -p[8], a, (1.0f / (p[11] - p[10])) * -p[10], 1.0f / (p[11] - p[10])};
        for (int i = 0; i < 4; ++i) {
            G.ts[i] = gts[i]; G.gains[i] = s.gains[0][(size_t)i]; G.blt[i] = s.blt[0][(size_t)i];
            G.border[i] = b25[i]; G.nsb[i] = nsb[i]; G.cov1[i] = c1[i]; G.cov2[i] = c2[i]; G.cov_rg_f[i] = rgf[i];
        }
        G.cov_b_f[0] = bb * -p[12];
        G.cov_b_f[1] = bb;
        G.clip = s.clip[0];
        G.force_rgb = s.force_rgb ? 1.0f : 0.0f;
        G.green_ratio = RV.green_ratio;
        G.W = W; G.H = H; G.GW = GW; G.GH = GH;
        G.swz = I.swz;
        G.g01swap = I.g01swap ? 1 : 0;
    }
    Sb84BaseRefP BP;
    std::memset(&BP, 0, sizeof BP);
    for (int i = 0; i < 4; ++i) BP.ts[i] = G.ts[i];
    BP.GW = GW; BP.GH = GH;
    I.dev->guide(G, I.b_alu, I.b_raw, I.b_lut, I.b_tgx, I.b_tgy, b_guide0, I.b_cov);
    I.dev->baseref(BP, I.b_alu, b_guide0, I.b_tgx, I.b_tgy, I.b_baseref);
    I.dev->commit();
    {
        std::string w2;
        if (!I.dev->wait(&w2)) return fail("GPU: " + w2);
    }
    if (!I.cpu_device) {   // sparse self-check of the device's guide 0 / base reference (CPU build of the same headers)
        const sb84_u8 *alu = (const sb84_u8 *)I.b_alu.cpu;
        for (long long i = 0; i < (long long)gpx; i += 4099) {
            const int x = (int)(i % GW), y = (int)(i / GW);
            sb84_u32 g4[4], cc = 0, o4[4];
            sb84_guide_pixel(alu, G, (const sb84_u16 *)I.b_raw.cpu, I.lut.data(), I.tgx[(size_t)x], I.tgy[(size_t)y], g4, cc);
            sb84_baseref_pixel(alu, BP, (const sb84_u16 *)b_guide0.cpu, I.tgx[(size_t)x], I.tgy[(size_t)y], o4);
            for (int c = 0; c < 4; ++c) {
                ++B->verify_checked;
                if (((const uint16_t *)b_guide0.cpu)[i * 4 + c] != g4[c] && B->verify_mismatch++ == 0)
                    B->verify_first = "guide 0 texel " + std::to_string(i);
                ++B->verify_checked;
                if (((const uint16_t *)I.b_baseref.cpu)[i * 4 + c] != o4[c] && B->verify_mismatch++ == 0)
                    B->verify_first = "base reference texel " + std::to_string(i);
            }
        }
    }
    I.release(b_guide0);   // only the base reference is read from here on
    return B;
}

// ------------------------------------------------------------------------------------------------ flow adapter
std::vector<uint16_t> Burst84::flow_texture_from(const hhsr::FlowField &flow, int tile_size, const hhsr::Config &cfg) const {
    gcam84::Flow F;
    F.field.reset(0, 0, tw, th);
    F.stride = flow_stride;
    F.gray_w = GW;
    F.gray_h = GH;
    const int L = flow_stride, ts = std::max(1, tile_size);
    const bool ok = flow.ny > 0 && flow.nx > 0 && flow.flow.size() >= (size_t)flow.ny * flow.nx * 2;
    for (int j = 0; j < th; ++j)
        for (int i = 0; i < tw; ++i) {
            // centre of the raw region whose guide pixels fetch texel (i, j): raw [2L i, 2L i + 2L), centre 2L i + L - 0.5
            float lr_x = (float)(2 * L * i + L) - 0.5f, lr_y = (float)(2 * L * j + L) - 0.5f;
            lr_x = std::min(std::max(lr_x, 0.0f), (float)(W - 1));
            lr_y = std::min(std::max(lr_y, 0.0f), (float)(H - 1));
            float fx = 0.0f, fy = 0.0f;
            if (ok) {
                // 88759c3's merge fetch (merge.cpp accumulate_comp, raw-resolution mask path)
                if (flow.has_dense()) {
                    flow.sample_dense(lr_y, lr_x, fx, fy);
                } else if (cfg.affine_flow_enabled && flow.has_affine()) {
                    flow.sample_affine(lr_y, lr_x, ts, fx, fy);
                } else if (cfg.gcam_flow_bilinear_active()) {
                    flow.sample_bilinear(lr_y, lr_x, ts, fx, fy);
                } else {
                    // tile of the nearest raw pixel (seam_tile: raw = round(lr), tile = floor(raw / ts))
                    const int rx = (int)std::floor(lr_x + 0.5f), ry = (int)std::floor(lr_y + 0.5f);
                    const int px = std::min(flow.nx - 1, std::max(0, (int)std::floor((float)rx / (float)ts)));
                    const int py = std::min(flow.ny - 1, std::max(0, (int)std::floor((float)ry / (float)ts)));
                    fx = flow.dx(py, px);
                    fy = flow.dy(py, px);
                }
                if (flow.has_global_h) {   // warp-then-refine: the comparison position is H (lr + residual)
                    float hx, hy;
                    hhsr::apply_homography(flow.global_h, lr_x + fx, lr_y + fy, hx, hy);
                    fx = hx - lr_x;
                    fy = hy - lr_y;
                }
                if (!std::isfinite(fx) || !std::isfinite(fy)) fx = fy = 0.0f;
            }
            F.field.at(0, i, j) = 0.5f * fx;   // raw px -> gray (guide) px
            F.field.at(1, i, j) = 0.5f * fy;
        }
    // ConvertAlignment: xy / gray size into UV, z = the 3x3 extent; no second median (the field is the median field)
    return gcam84::to_flow_texture(F, 1.0f / (float)GW, 1.0f / (float)GH, false);
}

// ------------------------------------------------------------------------------------------------ one frame
bool Burst84::frame(const hhsr::RawDN84 &comp, const std::vector<uint16_t> &flow_tex, int jx, int jy, std::string *why) {
    Impl &I = *d;
    Shot84 &s = I.s;
    if (comp.px.size() < (size_t)comp.w * comp.h || comp.w < W || comp.h < H) {
        if (why) *why = "the comparison frame has no raw samples";
        return false;
    }
    if (flow_tex.size() != (size_t)tw * th * 4) {
        if (why) *why = "flow texture size";
        return false;
    }
    const int k = ++k_;
    if (k >= s.N) {   // more comparison frames than the burst size given to begin_burst (not expected)
        const size_t n = (size_t)k + 1;
        s.X.resize(n, s.X[0]); s.gains.resize(n, s.gains[0]); s.blt.resize(n, s.blt[0]); s.clip.resize(n, s.clip[0]);
        s.jx.resize(n, 0); s.jy.resize(n, 0); s.nm_ref.resize(n, s.nm_ref[0]); s.nm_cur.resize(n, s.nm_cur[0]);
    }
    // per-frame values, setup_shot84's own expressions with this frame's black levels and exposure
    {
        double exp_s = comp.exp_s;
        int iso = comp.iso;
        if (!(exp_s > 0.0) || iso <= 0) {   // unknown: the reference's exposure (ratio 1)
            const float x0 = s.X[0];
            s.X[(size_t)k] = x0;
            if (I.notes.find("comparison exposure unknown") == std::string::npos) I.notes += "comparison exposure unknown: ratio 1; ";
        } else {
            const float ms = (float)(exp_s * 1000.0), an = (float)((double)iso / (double)I.min_iso);
            s.X[(size_t)k] = (ms * an) * 1.0f;
        }
        const float whitef = (float)s.white;
        const float xr = s.X[0], xk = s.X[(size_t)k];
        for (int c = 0; c < 4; ++c) {
            const float bl = comp.black[s.site[c]];
            s.gains[(size_t)k][(size_t)c] = ((xr * s.wb[c]) / xk) / (whitef - bl);
            s.blt[(size_t)k][(size_t)c] = (((s.wb[c] * -xr) / xk) * bl) / (whitef - bl);
        }
        const float g1 = (xr * s.wb[1]) / xk;
        if (1.0f <= g1) s.clip[(size_t)k] = 3.4028234663852886e+38f;
        else s.clip[(size_t)k] = ((g1 + (xr * s.wb[2]) / xk) * 0.5f) * ((float)(s.white - 3) / whitef);
        NoiseModel84 m = s.nm_ref[0];
        s.nm_ref[(size_t)k] = m;
        const float r = xr / xk, rr = r * r;
        for (int q = 0; q < 4; ++q) { m.read[q] = rr * m.read[q]; m.shot[q] = m.shot[q] * r; }
        s.nm_cur[(size_t)k] = m;
    }
    I.lut = noise_lut84(s, k);
    if (values.noise_mult != 1.0f)
        for (float &v : I.lut) v = v * values.noise_mult;
    if (!lut_exact(I.lut)) {
        if (why) *why = "noise LUT outside the exact texture-filter model";
        return false;
    }
    std::memcpy(I.b_lut.cpu, I.lut.data(), 80 * 4);
    for (int y = 0; y < H; ++y)
        std::memcpy((uint16_t *)I.b_raw.cpu + (size_t)y * W, &comp.px[(size_t)y * comp.w], (size_t)W * 2);
    std::memcpy(I.b_flow.cpu, flow_tex.data(), flow_tex.size() * 2);
    // uniforms (sabre84_engine.cpp guide_params / reject_params / DP / AP)
    const float gts[4] = {(float)GW, (float)GH, 1.0f / (float)GW, 1.0f / (float)GH};
    const float nsb[4] = {9.0f / 10.0f, 1.0f / 2.0f, 0.5f / 10.0f, 0.5f / 2.0f};
    Sb84GuideP G;
    std::memset(&G, 0, sizeof G);
    {
        const float b25[4] = {2.5f / (float)W, 2.5f / (float)H, 1.0f - 2.5f / (float)W, 1.0f - 2.5f / (float)H};
        const float *p = s.p;
        const float c1[4] = {1.0f / (p[0] / p[5]), 1.0f / (p[0] * p[4]), p[2], 1.0f / p[0]};
        const float c2[4] = {1.0f / (p[0] * p[1]), 1.0f / p[3], 0, 0};
        const float a = 1.0f / (p[9] - p[8]), bb = 1.0f / (p[13] - p[12]);
        const float rgf[4] = {a * -p[8], a, (1.0f / (p[11] - p[10])) * -p[10], 1.0f / (p[11] - p[10])};
        for (int i = 0; i < 4; ++i) {
            G.ts[i] = gts[i]; G.gains[i] = s.gains[(size_t)k][(size_t)i]; G.blt[i] = s.blt[(size_t)k][(size_t)i];
            G.border[i] = b25[i]; G.nsb[i] = nsb[i]; G.cov1[i] = c1[i]; G.cov2[i] = c2[i]; G.cov_rg_f[i] = rgf[i];
        }
        G.cov_b_f[0] = bb * -p[12];
        G.cov_b_f[1] = bb;
        G.clip = s.clip[(size_t)k];
        G.force_rgb = s.force_rgb ? 1.0f : 0.0f;
        G.green_ratio = values.green_ratio;
        G.W = W; G.H = H; G.GW = GW; G.GH = GH;
        G.swz = I.swz;
        G.g01swap = I.g01swap ? 1 : 0;
    }
    Sb84RejectP R;
    std::memset(&R, 0, sizeof R);
    {
        const float b15[4] = {1.5f / (float)W, 1.5f / (float)H, 1.0f - 1.5f / (float)W, 1.0f - 1.5f / (float)H};
        const float L_ = (float)s.flow_stride;
        R.pre_on = 0;
        for (int i = 0; i < 4; ++i) { R.ts[i] = gts[i]; R.nsb[i] = nsb[i]; R.border[i] = b15[i]; }
        R.fso[0] = (float)GW / (L_ * (float)tw);
        R.fso[1] = (float)GH / (L_ * (float)th);
        R.fso[2] = (float)jx * (1.0f / (float)GW);
        R.fso[3] = (float)jy * (1.0f / (float)GH);
        R.unb_scale[0] = R.unb_scale[1] = 1.0f;
        R.unb_thresh = values.unb_thresh;
        R.boost = values.boost; R.boost_var = values.boost_var; R.motion_thresh = values.motion_thresh;
        R.cdm[0] = values.mult_rgb; R.cdm[1] = values.mult_green;
        R.k_green = values.fvs_green; R.k_rgb = values.fvs_rgb;
        R.W = W; R.H = H; R.GW = GW; R.GH = GH; R.tw = tw; R.th = th; R.uw = I.uw; R.uh = I.uh;
    }
    Sb84DilateP DP;
    std::memset(&DP, 0, sizeof DP);
    for (int i = 0; i < 4; ++i) DP.ts[i] = gts[i];
    DP.bias = values.dilate_bias; DP.inv_div = I.inv_div; DP.GW = GW; DP.GH = GH; DP.QW = QW; DP.QH = QH;
    Sb84AccumP AP;
    AP.scale = values.weight_scale; AP.QW = QW; AP.QH = QH;
    I.dev->guide(G, I.b_alu, I.b_raw, I.b_lut, I.b_tgx, I.b_tgy, I.b_alt, I.b_cov);
    I.dev->reject(R, I.b_alu, I.b_baseref, I.b_alt, I.b_flow, I.b_unb, I.b_lut, I.b_tgx, I.b_tgy, I.b_rej);
    I.dev->dilate(DP, I.b_alu, I.b_rej, I.b_tqx, I.b_tqy, I.b_dil);
    I.dev->accum(AP, I.b_alu, I.b_dil, I.b_tqx, I.b_tqy, I.b_accum);
    I.dev->commit();
    {
        std::string w2;
        if (!I.dev->wait(&w2)) {
            if (why) *why = "GPU: " + w2;
            return false;
        }
    }
    if (!I.cpu_device) {   // sparse self-check (the 8.4 engine's verify_frame)
        const sb84_u8 *alu = (const sb84_u8 *)I.b_alu.cpu;
        const size_t gpx = (size_t)GW * GH, qpx = (size_t)QW * QH;
        auto vc = [&](const char *what, long long i, uint32_t gpu, uint32_t cpu) {
            ++verify_checked;
            if (gpu != cpu && verify_mismatch++ == 0)
                verify_first = std::string(what) + " frame " + std::to_string(k) + " texel " + std::to_string(i) + ": GPU " +
                               std::to_string(gpu) + " CPU " + std::to_string(cpu);
        };
        for (long long i = (k * 131) % 4099; i < (long long)gpx; i += 4099) {
            const int x = (int)(i % GW), y = (int)(i / GW);
            sb84_u32 g4[4], cc = 0;
            sb84_guide_pixel(alu, G, (const sb84_u16 *)I.b_raw.cpu, I.lut.data(), I.tgx[(size_t)x], I.tgy[(size_t)y], g4, cc);
            for (int c = 0; c < 4; ++c) vc("guide", i, ((const uint16_t *)I.b_alt.cpu)[i * 4 + c], g4[c]);
            vc("rejection", i, ((const uint8_t *)I.b_rej.cpu)[i],
               sb84_reject_pixel(alu, R, (const sb84_u16 *)I.b_baseref.cpu, (const sb84_u16 *)I.b_alt.cpu,
                                 (const sb84_u16 *)I.b_flow.cpu, (const sb84_u8 *)I.b_unb.cpu, I.lut.data(),
                                 I.tgx[(size_t)x], I.tgy[(size_t)y]));
        }
        for (long long i = (k * 37) % 4099; i < (long long)qpx; i += 4099) {
            const int x = (int)(i % QW), y = (int)(i / QW);
            vc("dilate", i, ((const uint8_t *)I.b_dil.cpu)[i],
               sb84_dilate_pixel(alu, DP, (const sb84_u8 *)I.b_rej.cpu, I.tqx[(size_t)x], I.tqy[(size_t)y]));
        }
        for (long long i = 17; i < (long long)qpx; i += 4099) {
            const int x = (int)(i % QW), y = (int)(i / QW);
            I.accum_ref[(size_t)i] = (uint8_t)sb84_accum_pixel(alu, AP, (const sb84_u8 *)I.b_dil.cpu, I.tqx[(size_t)x],
                                                               I.tqy[(size_t)y], I.accum_ref[(size_t)i]);
            vc("accumulated mask", i, ((const uint8_t *)I.b_accum.cpu)[i], I.accum_ref[(size_t)i]);
        }
    }
    return true;
}

// ------------------------------------------------------------------------------------------------ outputs
hhsr::Image Burst84::weight_raw(int rh, int rw, int num_threads) const {
    const Impl &I = *d;
    hhsr::Image R(rh, rw, 1);
    if (rh <= 0 || rw <= 0) return R;
    const sb84_u8 *alu = (const sb84_u8 *)I.b_alu.cpu;
    const sb84_u8 *dl = (const sb84_u8 *)I.b_dil.cpu;
    // fragment coordinate of each raw pixel on the 8.4 view (the merge framebuffer at 1x); outside the view (a frame
    // that is not a multiple of 4) the coordinate continues and the fetch clamps to the edge texel
    std::vector<float> tx((size_t)rw), ty((size_t)rh);
    for (int x = 0; x < rw; ++x) tx[(size_t)x] = x < W ? I.tox[(size_t)x] : (float)(((double)x + 0.5) / (double)W);
    for (int y = 0; y < rh; ++y) ty[(size_t)y] = y < H ? I.toy[(size_t)y] : (float)(((double)y + 0.5) / (double)H);
    const int qw = QW, qh = QH;
    hhsr::parallel_rows(rh, num_threads, [&](int y) {
        float *row = &R.data[(size_t)y * rw];
        for (int x = 0; x < rw; ++x) row[x] = sb84_sample_u8(alu, dl, qw, qh, tx[(size_t)x], ty[(size_t)y]);
    });
    return R;
}

std::vector<uint8_t> Burst84::fraction_u8(double *mean) const {
    const size_t qpx = (size_t)QW * QH;
    std::vector<uint8_t> m(qpx);
    const uint8_t *a = accum();
    double fsum = 0.0;
    for (size_t i = 0; i < qpx; ++i) {   // post84.py: frac = a / 255 * weight_scale / (N - 1) in float32
        const float f = (((float)a[i] / 255.0f) * values.weight_scale) / (float)(NF - 1);
        const float fc = std::min(1.0f, std::max(0.0f, f));
        fsum += fc;
        m[i] = u8r(fc * 255.0f);
    }
    if (mean) *mean = qpx ? fsum / (double)qpx : 0.0;
    return m;
}

bool Burst84::write_fraction_png(const std::string &path, double *mean) const {
    const std::vector<uint8_t> m = fraction_u8(mean);
    return write_png(path, m.data(), QW, QH, 1);
}

std::string Burst84::diag() const {
    char b[900];
    double mean = 0.0;
    (void)fraction_u8(&mean);
    std::snprintf(b, sizeof b,
                  "GCam 8.4 robustness (replica) on %s: view %dx%d, guide %dx%d, flow texture %dx%d, %d of %d comparison frames, "
                  "msl %.6g snr %.4g; mult %.6g/%.6g boost %.6g/%.6g motion thr %.6g unblocker thr %.6g scale %.6g offset %.6g "
                  "fvs %.6g/%.6g green ratio %.6g dilate %.6g/%.6g noise x%.6g weight scale %.6g; mean fraction of frames merged "
                  "%.4f; device self-check %lld of %lld differ%s%s%s%s",
                  device_name.c_str(), W, H, GW, GH, tw, th, k_, NF - 1, (double)values.msl, (double)values.snr,
                  (double)values.mult_rgb, (double)values.mult_green, (double)values.boost, (double)values.boost_var,
                  (double)values.motion_thresh, (double)values.unb_thresh, (double)values.unb_scale, (double)values.unb_offset,
                  (double)values.fvs_green, (double)values.fvs_rgb, (double)values.green_ratio, (double)values.dilate_bias,
                  (double)values.dilate_div, (double)values.noise_mult, (double)values.weight_scale, mean, verify_mismatch,
                  verify_checked, verify_first.empty() ? "" : " (first: ", verify_first.substr(0, 160).c_str(),
                  verify_first.empty() ? "" : ")", d->notes.empty() ? "" : ("; " + d->notes).c_str());
    return std::string(b);
}

std::string last_notice() { std::lock_guard<std::mutex> l(g_mu); return g_notice; }
void set_notice(const std::string &s) { std::lock_guard<std::mutex> l(g_mu); g_notice = s; }
std::string last_diag() { std::lock_guard<std::mutex> l(g_mu); return g_diag; }
void set_diag(const std::string &s) { std::lock_guard<std::mutex> l(g_mu); g_diag = s; }

// ------------------------------------------------------------------------------------------------ DNG tags (PC)
// the reference's tiny TIFF reader (sabre84 cpu/rawio.cpp read_raw_frame, tag part)
bool read_dng_tags84(const std::string &path, hhsr::RawDN84 &dn) {
    FILE *fp = std::fopen(path.c_str(), "rb");
    if (!fp) return false;
    std::vector<uint8_t> b(1 << 20);
    b.resize(std::fread(b.data(), 1, b.size(), fp));
    std::fclose(fp);
    if (b.size() < 8 || (b[0] != 'I' && b[0] != 'M')) return false;
    const bool le = b[0] == 'I';
    auto u16 = [&](size_t o) -> uint32_t { return o + 2 > b.size() ? 0 : (le ? (b[o] | b[o + 1] << 8) : (b[o] << 8 | b[o + 1])); };
    auto u32 = [&](size_t o) -> uint32_t {
        if (o + 4 > b.size()) return 0;
        return le ? (uint32_t)b[o] | (uint32_t)b[o + 1] << 8 | (uint32_t)b[o + 2] << 16 | (uint32_t)b[o + 3] << 24
                  : (uint32_t)b[o] << 24 | (uint32_t)b[o + 1] << 16 | (uint32_t)b[o + 2] << 8 | (uint32_t)b[o + 3];
    };
    auto f64 = [&](size_t o) -> double {
        if (o + 8 > b.size()) return 0.0;
        uint64_t v = 0;
        for (int i = 0; i < 8; ++i) v |= (uint64_t)b[o + (le ? i : 7 - i)] << (8 * i);
        double dd;
        std::memcpy(&dd, &v, 8);
        return dd;
    };
    auto find = [&](uint32_t ifd, uint32_t tag) -> size_t {
        const uint32_t n = u16(ifd);
        for (uint32_t i = 0; i < n; ++i) {
            const size_t e = ifd + 2 + (size_t)i * 12;
            if (u16(e) == tag) return e;
        }
        return 0;
    };
    const uint32_t ifd0 = u32(4);
    if (size_t e = find(ifd0, 0xC628)) {
        const size_t o = u32(e + 8);
        for (int i = 0; i < 3; ++i) dn.neutral[i] = (double)u32(o + 8 * i) / (double)u32(o + 8 * i + 4);
        dn.has_neutral = true;
    }
    if (size_t e = find(ifd0, 0xC761)) {
        const size_t o = u32(e + 8);
        dn.noise_s = f64(o);
        dn.noise_o = f64(o + 8);
        dn.has_noise = true;
    }
    if (size_t e = find(ifd0, 0x8769)) {
        const uint32_t ex = u32(e + 8);
        if (size_t q = find(ex, 0x829A)) { const size_t o = u32(q + 8); dn.exp_s = (double)u32(o) / (double)u32(o + 4); }
        if (size_t q = find(ex, 0x8827)) dn.iso = (int)u16(q + 8);
    }
    return true;
}

}  // namespace rob88
