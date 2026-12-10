// RCam 8.4.167 AWB (AwbHdrPlusHelper::Run 0x1efb974 with the blueline model), our clean-room reproduction.
// Stages (address = the Google code each part reproduces; SPEC.md section 4):
//   model     awb_blueline.json + 4 tables from the library's file TOC (blueline TOC: adrp/add at 0x1f54aa0)
//   stats     AwbStats::Run 0x1f00f0c -> AwbStatsRawHalide 0x1f16134            (n84_awb_stats)
//   lsb       log scene brightness 0x1f15eac (triangle-weighted mean of the sorted G stats)
//   forward   ColorTransform forward 0x1f06bf4 -> Halide 0x1f4f148               (n84_awb_ct)
//   weights   extent brightness-bin weights 0x1efd02c -> 0x1f54904
//   featurize FeaturizeImageHalideSoftF / F 0x1f47edc / 0x1f41480                (n84_awb_feat)
//   fuse      FuseModelHalide 0x1f52768: (sum_k fma(ext_k, w_k)) + base
//   evaluate  EvaluateModelHalide 0x1f38ac0                                     (n84_awb_eval)
//   ellipse   0x1f0c6fc; exp; RunCore 0x1efca44: log, backward transform 0x1f064e8 (n84_awb_ct), exp
//   gains + rgb2rgb  Run 0x1efb858.. -> CcmInterp 0x1f0425c                     (n84_awb_ccm)
// Everything Google-specific (model JSON, tables, constants, calibration literals) is read from the library.
#include "n84_awb.h"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <map>
#include <string>
#include <vector>

#include "f84_lib.h"
#include "n84_awb_ccm.h"
#include "n84_awb_ct.h"
#include "n84_awb_eval.h"
#include "n84_awb_feat.h"
#include "n84_awb_stats.h"
#include "n84_finish.h"

namespace f84 {
namespace awb {

namespace {
inline float bfl(uint32_t u) { float f; std::memcpy(&f, &u, 4); return f; }
// emulator / msun convention for libm float functions: f((double)x) rounded once
inline float m_expf(float x) { return (float)std::exp((double)x); }
inline float m_logf(float x) { return (float)std::log((double)x); }
// correctly rounded single-precision x * y + z (FMLA / FMADD lane), double-rounding safe
inline float fma1(float x, float y, float z) {
    const double p = (double)x * (double)y;   // exact
    const double s = p + (double)z;
    if (!std::isfinite(s) || !std::isfinite(p)) return (float)s;
    const double bb = s - p;
    const double e = (p - (s - bb)) + ((double)z - bb);   // s + e == p + z exactly
    const float r = (float)s;
    const double dr = (double)r;
    if (e == 0.0 || dr == s || !std::isfinite(r)) return r;
    const float o = std::nextafter(r, s > dr ? INFINITY : -INFINITY);
    if (!std::isfinite(o) || s - dr != (double)o - s) return r;   // not a tie at float precision
    return (e > 0) ? (r > o ? r : o) : (r < o ? r : o);
}
// AArch64 FMAX (NaN operands propagate)
inline float arm_fmax(float a, float b) {
    if (std::isnan(a)) return a;
    if (std::isnan(b)) return b;
    if (a == 0.f && b == 0.f) return std::signbit(a) ? b : a;
    return a > b ? a : b;
}
float movf(const Lib& lib, std::initializer_list<uint64_t> a) { return bfl((uint32_t)lib.mov_seq(std::vector<uint64_t>(a))); }

// ---------------- minimal JSON reader (objects, arrays, numbers, booleans, strings; // comments) ----------------
struct JVal {
    enum T { kNull, kNum, kBool, kStr, kArr, kObj } t = kNull;
    double num = 0;
    bool b = false;
    std::string s;
    std::vector<JVal> arr;
    std::vector<std::pair<std::string, JVal>> obj;
    const JVal* get(const std::string& k) const {
        for (auto& p : obj) if (p.first == k) return &p.second;
        return nullptr;
    }
};
struct JParser {
    const char* p;
    const char* e;
    bool ok = true;
    void ws() {
        for (;;) {
            while (p < e && (unsigned char)*p <= ' ') ++p;
            if (p + 1 < e && p[0] == '/' && p[1] == '/') { while (p < e && *p != '\n') ++p; continue; }
            break;
        }
    }
    JVal value() {
        ws();
        JVal v;
        if (p >= e) { ok = false; return v; }
        if (*p == '{') {
            ++p; v.t = JVal::kObj;
            ws();
            if (p < e && *p == '}') { ++p; return v; }
            for (;;) {
                JVal k = value();
                if (!ok || k.t != JVal::kStr) { ok = false; return v; }
                ws();
                if (p >= e || *p != ':') { ok = false; return v; }
                ++p;
                JVal x = value();
                v.obj.emplace_back(k.s, x);
                ws();
                if (p < e && *p == ',') { ++p; continue; }
                if (p < e && *p == '}') { ++p; return v; }
                ok = false; return v;
            }
        }
        if (*p == '[') {
            ++p; v.t = JVal::kArr;
            ws();
            if (p < e && *p == ']') { ++p; return v; }
            for (;;) {
                v.arr.push_back(value());
                ws();
                if (p < e && *p == ',') { ++p; continue; }
                if (p < e && *p == ']') { ++p; return v; }
                ok = false; return v;
            }
        }
        if (*p == '"') {
            ++p; v.t = JVal::kStr;
            while (p < e && *p != '"') v.s.push_back(*p++);
            if (p < e) ++p;
            return v;
        }
        if (e - p >= 4 && !std::strncmp(p, "true", 4)) { p += 4; v.t = JVal::kBool; v.b = true; return v; }
        if (e - p >= 5 && !std::strncmp(p, "false", 5)) { p += 5; v.t = JVal::kBool; v.b = false; return v; }
        std::string tmp(p, std::min<size_t>(64, (size_t)(e - p)));
        char* end = nullptr;
        v.num = std::strtod(tmp.c_str(), &end);
        if (end == tmp.c_str()) { ok = false; return v; }
        p += end - tmp.c_str();
        v.t = JVal::kNum;
        return v;
    }
};
}  // namespace

// =============================================================================================================
struct Model::Impl {
    StatsConsts sk;
    ColorTransform ct;
    FeatConsts fk;
    EvalConsts ek;
    CcmTable ccm;
    StatsConfig scfg;
    bool spatial_denoise = false;
    float first = 0, bin = 0, pad = 0;
    bool constrain = false, soft = false;
    float ew[4] = {0, 0, 0, 0}, eb[2] = {0, 0}, ealpha = 0;
    bool extent = false, face = false, post_adjust = false;
    std::vector<float> lbins;
    std::vector<float> kbase, kext, bbase, bext;   // 8x33x64, 4 x 8x33x64, 64x64, 4 x 64x64
    float lsb_milli = 0, lsb_eps = 0, tuning0 = 0, gain_min = 0;
};

Model::Model() : d(new Impl) {}
Model::~Model() = default;

bool Model::load(const Lib& lib, std::string& err) {
    Impl& m = *d;
    if (!stats_load(lib, m.sk, err) || !ct_init(lib, m.ct, err) || !feat_load(lib, m.fk, err) ||
        !eval_load(lib, m.ek, err))
        return false;
    if (!ccm_init_points(lib, m.ct.X, m.ccm, err, 0)) return false;
    // ---- model files: the blueline model TOC (GetFileTocFromAwbModelType, default branch of model type 1)
    const uint64_t toc = lib.adrp_target(0x1f54aa0, 0x1f54aa4);
    std::vector<std::pair<std::string, std::pair<uint64_t, uint64_t>>> files;
    for (uint64_t ent = toc; files.size() < 16; ent += 0x28) {
        const uint64_t nm = lib.reloc_ptr(ent), dat = lib.reloc_ptr(ent + 8);
        if (!nm || !dat) break;
        std::string name;
        for (uint64_t q = nm; name.size() < 200; ++q) { const char c = lib.at<char>(q); if (!c) break; name.push_back(c); }
        files.push_back({name, {dat, lib.at<uint64_t>(ent + 0x10)}});
    }
    auto find = [&](const char* key, std::pair<uint64_t, uint64_t>& out) {
        for (auto& f : files) if (f.first.find(key) != std::string::npos) { out = f.second; return true; }
        return false;
    };
    std::pair<uint64_t, uint64_t> fj, fkb, fke, fbb, fbe;
    if (!find(".json", fj) || !find("kernels_dft_base", fkb) || !find("kernels_dft_ext", fke) ||
        !find("black_body_bias_base", fbb) || !find("black_body_bias_ext", fbe)) {
        err = "AWB model files not found in the library TOC";
        return false;
    }
    std::string js(fj.second, '\0');
    lib.read(fj.first, &js[0], js.size());
    JParser jp{js.data(), js.data() + js.size()};
    JVal root = jp.value();
    if (!jp.ok || root.t != JVal::kObj) { err = "AWB model JSON parse error"; return false; }
    auto node = [&](const char* a, const char* b) -> const JVal* {
        const JVal* x = root.get(a);
        return x ? x->get(b) : nullptr;
    };
    bool okj = true;
    auto num = [&](const char* a, const char* b) {
        const JVal* x = node(a, b);
        if (!x || x->t != JVal::kNum) { okj = false; return 0.0; }
        return x->num;
    };
    auto boolean = [&](const char* a, const char* b) {
        const JVal* x = node(a, b);
        if (!x || x->t != JVal::kBool) { okj = false; return false; }
        return x->b;
    };
    auto farr = [&](const char* a, const char* b) {
        std::vector<float> v;
        const JVal* x = node(a, b);
        if (!x || x->t != JVal::kArr) { okj = false; return v; }
        for (auto& y : x->arr) v.push_back((float)y.num);
        return v;
    };
    m.scfg.white_level = (int)num("sensor", "white_level");
    m.scfg.bright = (int)num("stats", "bright_pixel_threshold");
    m.scfg.dark = (int)num("stats", "dark_pixel_threshold");
    m.scfg.grid_w = (int)num("stats", "width");
    m.scfg.grid_h = (int)num("stats", "height");
    m.spatial_denoise = boolean("stats", "spatial_denoise");
    m.first = (float)num("histogram", "first_bin_boundary");
    m.bin = (float)num("histogram", "bin_size");
    m.pad = (float)num("histogram", "von_mises_diagonal_pad");
    m.constrain = boolean("histogram", "constrain_output_to_ellipse");
    const std::vector<float> w = farr("histogram", "ellipse_w_mat"), b = farr("histogram", "ellipse_b_vec");
    m.ealpha = (float)num("histogram", "ellipse_alpha");
    m.soft = boolean("histogram", "enable_soft_splat");
    m.extent = boolean("extent", "enable");
    m.lbins = farr("extent", "log_brightness_bins");
    m.face = boolean("face", "enable");
    m.post_adjust = boolean("post_adjustment", "enable");
    if (!okj || w.size() != 4 || b.size() != 2) { err = "AWB model JSON: missing field"; return false; }
    for (int i = 0; i < 4; ++i) m.ew[i] = w[i];
    m.eb[0] = b[0]; m.eb[1] = b[1];
    if (m.spatial_denoise) { err = "AWB model with spatial_denoise (BilateralGrid) is not reproduced"; return false; }
    if (m.post_adjust) { err = "AWB model with post_adjustment is not reproduced"; return false; }
    if (m.lbins.size() != 4) { err = "AWB model: 4 brightness bins expected"; return false; }
    const int nk = 8 * 33 * 64, nb = 64 * 64;
    if (fkb.second != (uint64_t)nk * 4 || fke.second != (uint64_t)nk * 16 || fbb.second != (uint64_t)nb * 4 ||
        fbe.second != (uint64_t)nb * 16) {
        err = "AWB model table sizes unexpected";
        return false;
    }
    m.kbase = lib.vec<float>(fkb.first, nk);
    m.kext = lib.vec<float>(fke.first, (size_t)nk * 4);
    m.bbase = lib.vec<float>(fbb.first, nb);
    m.bext = lib.vec<float>(fbe.first, (size_t)nb * 4);
    m.lsb_milli = movf(lib, {0x1f160dc, 0x1f160e0});   // 0.001 (ms -> s), log scene brightness 0x1f15eac
    m.lsb_eps = bfl((uint32_t)lib.mov_seq({0x1f16110}));  // 2^-23
    m.tuning0 = movf(lib, {0x297720c, 0x2977210});      // Tuning+0 (17.6108) = helper+0x8e0
    m.gain_min = movf(lib, {0x1efce34, 0x1efce38});     // 1e-5: RunCore gain sanity check
    if (!(m.lsb_milli > 0 && m.lsb_eps > 0 && m.tuning0 > 0 && m.gain_min > 0)) { err = "AWB constants"; return false; }
    return true;
}

namespace {
// log scene brightness 0x1f15eac: G stats > 0, sorted, triangle weights max(1 - |i - n/2| / (n/2), 0)
float scene_brightness(const Model::Impl& m, const float* g, int n, float tet_ms, float p0) {
    std::vector<float> v;
    for (int i = 0; i < n; ++i) if (g[i] > 0.f) v.push_back(g[i]);
    float mean = 0.f;
    if (!v.empty()) {
        std::sort(v.begin(), v.end());
        const int cnt = (int)v.size(), h = cnt >> 1;
        const float hf = (float)h;
        float sw = 0.f, sv = 0.f;
        for (int i = 0; i < cnt; ++i) {
            const int a = i < h ? h - i : i - h;
            const float wt = arm_fmax(1.0f - (float)a / hf, 0.f);
            sw = sw + wt;
            sv = sv + v[i] * wt;
        }
        mean = sv / sw;
    }
    const float x = (mean / p0) / ((tet_ms * m.lsb_milli) * m.tuning0);
    return m_logf(x + m.lsb_eps);
}

// brightness-bin weights 0x1f54904 (linear between the two bins around the clamped brightness)
void bin_weights(const std::vector<float>& b, float lsb, float w[4]) {
    const int n = (int)b.size();
    for (int i = 0; i < 4; ++i) w[i] = 0.f;
    if (n == 0) return;
    if (n == 1) { w[0] = 1.f; return; }
    float x = lsb;
    if (b[n - 1] < lsb) x = b[n - 1];
    if (b[0] > lsb) x = b[0];
    int k = 0;
    for (int i = 1; i < n; ++i) if (!(x < b[i])) k = i;
    if (k > n - 2) k = n - 2;
    const float t = (x - b[k]) / (b[k + 1] - b[k]);
    w[k] = 1.0f - t;
    w[k + 1] = t;
}

// ellipse constraint 0x1f0c6fc: z = W mu + b; |z|^2 > 1 -> mu pulled toward the ellipse centre -W^-1 b
void ellipse(const Model::Impl& m, float mu[2]) {
    const float* E = m.ew;
    float z0 = E[0] * mu[0], z1 = E[1] * mu[0];
    z0 = fma1(E[2], mu[1], z0);
    z1 = fma1(E[3], mu[1], z1);
    z0 = z0 + m.eb[0];
    z1 = z1 + m.eb[1];
    const float r2 = z0 * z0 + z1 * z1;
    if (!(r2 > 1.0f)) return;
    const float tt = m_expf((1.0f - r2) / m.ealpha);
    float dd = 1.0f - m.ealpha * (tt + -1.0f);
    if (tt == 1.0f) dd = r2;
    const float inv = 1.0f / (E[0] * E[3] - E[1] * E[2]);
    const float a = E[3] * inv, bq = -E[1] * inv, c = -E[2] * inv, dq = E[0] * inv;
    const float k = 1.0f / std::sqrt(dd);
    float c0 = -a * m.eb[0], c1 = -bq * m.eb[0];
    c0 = fma1(-c, m.eb[1], c0);
    c1 = fma1(-dq, m.eb[1], c1);
    const float omk = 1.0f - k;
    mu[0] = mu[0] * k + c0 * omk;
    mu[1] = mu[1] * k + c1 * omk;
}
}  // namespace

bool Model::run(const uint16_t* raw, int w, int h, int stride, int bayer, const float black[4], int white,
                float exposure_ms, const float* gain_map, int gw, int gh, NightAwb& out, AwbTrace* tr,
                std::string& err) const {
    const Impl& m = *d;
    out = NightAwb();
    out.ok = false;
    StatsArgs sa;
    if (!stats_caller_args(m.scfg, w, h, white, bayer, black, sa, err)) return false;
    const int ow = sa.ow, oh = sa.oh, n = ow * oh;
    std::vector<float> st((size_t)3 * n);
    std::vector<float> unity;
    if (!gain_map) { unity.assign(17 * 13 * 4, 1.0f); gain_map = unity.data(); gw = 17; gh = 13; }
    if (!stats_raw(m.sk, raw, w, h, stride, gain_map, gw, gh, black, sa, st.data())) {
        err = "AwbStatsRawHalide failed";
        return false;
    }
    // AwbEstimator+4: 1.0 for sensors with white level > 255, else the white level (0x1efc8b8..)
    const float p0 = m.scfg.white_level > 255 ? 1.0f : (float)m.scfg.white_level;
    const float lsb = scene_brightness(m, st.data() + n, n, exposure_ms, p0);
    out.log_scene_brightness = lsb;
    std::vector<float> img((size_t)3 * n);
    ct_forward(m.ct, st.data(), img.data(), n, p0);
    float wts[4] = {0, 0, 0, 0};
    if (m.extent) bin_weights(m.lbins, lsb, wts);
    const bool all_zero = wts[0] == 0.f && wts[1] == 0.f && wts[2] == 0.f && wts[3] == 0.f;
    if (!all_zero && (((0.f + wts[0]) + wts[1]) + wts[2]) + wts[3] != 1.0f) {
        err = "AWB extent weights do not sum to 1";
        return false;
    }
    std::vector<float> hist((size_t)4 * 64 * 64, 0.f);
    std::vector<uint8_t> ones(n, 1), zeros(n, 0);
    if (m.soft) feat_soft(m.fk, img.data(), ones.data(), ow, oh, m.first, m.bin, hist.data());
    else feat_hard(m.fk, img.data(), ones.data(), ow, oh, m.first, m.bin, hist.data());
    if (m.face) feat_hard(m.fk, img.data(), zeros.data(), ow, oh, m.first, m.bin, hist.data() + 2 * 64 * 64);
    const int nk = 8 * 33 * 64, nb = 64 * 64;
    std::vector<float> kf(nk), bfz(nb);
    for (int i = 0; i < nk; ++i) {
        float acc = 0.f;
        for (int k = 0; k < 4; ++k) acc = fma1(m.kext[(size_t)k * nk + i], wts[k], acc);
        kf[i] = acc + m.kbase[i];
    }
    for (int i = 0; i < nb; ++i) {
        float acc = 0.f;
        for (int k = 0; k < 4; ++k) acc = fma1(m.bext[(size_t)k * nb + i], wts[k], acc);
        bfz[i] = acc + m.bbase[i];
    }
    float o5[5];
    std::vector<float> map(nb);
    eval_model(m.ek, hist.data(), kf.data(), bfz.data(), m.first, m.bin, m.pad, o5, map.data());
    float mu[2] = {o5[0], o5[1]};
    if (m.constrain) ellipse(m, mu);
    const float e0 = m_expf(mu[0]), e1 = m_expf(mu[1]);          // FFCC inference output
    const float y[2] = {m_logf(e0), m_logf(e1)};                 // RunCore 0x1efcdf0
    float z[2];
    ct_backward(m.ct, y, z);
    const float r = m_expf(z[0]), b = m_expf(z[1]);
    if (tr) {
        tr->stats = st; tr->img = img; tr->hist = hist; tr->map = map;
        std::memcpy(tr->weights, wts, sizeof wts); std::memcpy(tr->out5, o5, sizeof o5);
        tr->mu[0] = mu[0]; tr->mu[1] = mu[1]; tr->rb[0] = r; tr->rb[1] = b; tr->lsb = lsb;
    }
    if (!(r > m.gain_min) || !(b > m.gain_min)) { err = "AWB gains below the minimum"; return false; }
    float x[2], cm[9];
    ccm_gains(r, b, out.gains, x);
    ccm_interp(m.ccm, x, cm);
    ccm_rgb2rgb(cm, out.ccm);
    out.method = 1;
    out.ok = true;
    return true;
}

}  // namespace awb

// -------------------------------------------------------------------------------------------------------------
bool night84_awb(const std::string& lib_path, const ShotMeta& meta, NightAwb& awb, std::string& err) {
    const Lib* lib = lib_get(lib_path, err);
    if (!lib) return false;
    static std::unique_ptr<awb::Model> model;
    static std::string model_lib;
    if (!model || model_lib != lib_path) {
        model.reset(new awb::Model);
        if (!model->load(*lib, err)) { model.reset(); return false; }
        model_lib = lib_path;
    }
    // harness convention: the AWB sees the base frame as the 10-bit sensor delivers it (raw >> shift, black / 2^shift)
    const RawView& rv = meta.base_raw;
    int shift = 0;
    while ((meta.white_level >> shift) > 1023) ++shift;
    if ((meta.white_level >> shift) != 1023) { err = "base frame white level is not a 10-bit scale"; return false; }
    std::vector<uint16_t> r10((size_t)rv.w * rv.h);
    for (int yy = 0; yy < rv.h; ++yy)
        for (int xx = 0; xx < rv.w; ++xx)
            r10[(size_t)yy * rv.w + xx] = (uint16_t)(rv.data[(size_t)yy * rv.stride + xx] >> shift);
    float blk[4];
    for (int c = 0; c < 4; ++c) blk[c] = meta.black_level[c] / (float)(1 << shift);
    const float exp_ms = (float)(meta.exposure_time_s * 1000.0);
    return model->run(r10.data(), rv.w, rv.h, rv.w, meta.bayer, blk, meta.white_level >> shift, exp_ms, nullptr, 0, 0,
                      awb, nullptr, err);
}

}  // namespace f84
