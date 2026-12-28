// RCam 7.1.015 AWB (AwbHdrPlusHelper::Run 0xc5c95c -> 0xc5c744, blueline model), clean-room reproduction.
// See awb71.h for the chain and the scope. Built with -ffp-contract=off; every float operation of the reference's code
// is spelled with the AArch64 helpers of awb71_arm.h.
#include "awb71.h"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

#include "awb71_arm.h"
#include "awb71_ccm.h"
#include "awb71_ct.h"
#include "awb71_eval.h"
#include "awb71_feat.h"
#include "awb71_stats.h"

namespace f71 {
namespace awb {

namespace {
using namespace arm;

// ---------------- minimal JSON reader (objects, arrays, numbers, booleans, strings; // comments) ----------------
struct JVal {
    enum T { kNull, kNum, kBool, kStr, kArr, kObj } t = kNull;
    double num = 0;
    bool b = false;
    std::string s;
    std::vector<JVal> arr;
    std::vector<std::pair<std::string, JVal>> obj;
    const JVal* get(const std::string& k) const {
        for (auto& p : obj)
            if (p.first == k) return &p.second;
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
            if (p + 1 < e && p[0] == '/' && p[1] == '/') {
                while (p < e && *p != '\n') ++p;
                continue;
            }
            break;
        }
    }
    JVal value() {
        ws();
        JVal v;
        if (p >= e) { ok = false; return v; }
        if (*p == '{') {
            ++p;
            v.t = JVal::kObj;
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
                ok = false;
                return v;
            }
        }
        if (*p == '[') {
            ++p;
            v.t = JVal::kArr;
            ws();
            if (p < e && *p == ']') { ++p; return v; }
            for (;;) {
                v.arr.push_back(value());
                ws();
                if (p < e && *p == ',') { ++p; continue; }
                if (p < e && *p == ']') { ++p; return v; }
                ok = false;
                return v;
            }
        }
        if (*p == '"') {
            ++p;
            v.t = JVal::kStr;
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

struct Model {
    StatsConsts sk;
    ColorTransform ct;
    FeatConsts fk;
    EvalConsts ek;
    CcmTable ccm;
    int ccm_sensor = -1;
    StatsConfig scfg;
    float first = 0, bin = 0, pad = 0;   // FFCC +0x230, +0x234, +0x23c
    bool constrain = false;              // FFCC +0x240
    float ell[7] = {0};                  // FFCC +0x250: W (2x2 column-major) = ellipse_sigma, b = ellipse_offset, alpha
    std::vector<float> lbins;            // helper +0x6f4 (extent bins)
    std::vector<float> kbase, kext, bbase, bext;   // 8x33x64, 4 x 8x33x64, 64x64, 4 x 64x64 (FFCC +8 .. +0x1a0)
    float lsb_milli = 0, lsb_eps = 0, tuning0 = 0, gain_min = 0, p0 = 0;
};

bool load_model(const Lib& lib, Model& m, std::string& err) {
    if (!stats_load(lib, m.sk, err) || !ct_init(lib, m.ct, err) || !feat_load(lib, m.fk, err) ||
        !eval_load(lib, m.ek, err))
        return false;
    // ---- model files: the blueline TOC (getter 0xcba974: adrp/add -> {name, data, size, md5[2]} x 5, 0x28 each)
    const uint64_t toc = lib.adrp_target(0xCBA974, 0xCBA978);
    std::vector<std::pair<std::string, std::pair<uint64_t, uint64_t>>> files;
    for (uint64_t ent = toc; files.size() < 16; ent += 0x28) {
        const uint64_t nm = lib.reloc_ptr(ent), dat = lib.reloc_ptr(ent + 8);
        if (!nm || !dat) break;
        std::string name;
        for (uint64_t q = nm; name.size() < 200; ++q) {
            const char c = lib.at<char>(q);
            if (!c) break;
            name.push_back(c);
        }
        files.push_back({name, {dat, lib.at<uint64_t>(ent + 0x10)}});
    }
    auto find = [&](const char* key, std::pair<uint64_t, uint64_t>& out) {
        for (auto& f : files)
            if (f.first.find(key) != std::string::npos) { out = f.second; return true; }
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
    const bool spatial_denoise = boolean("stats", "spatial_denoise");
    m.first = (float)num("histogram", "first_bin_boundary");
    m.bin = (float)num("histogram", "bin_size");
    m.pad = (float)num("histogram", "von_mises_diagonal_pad");
    m.constrain = boolean("histogram", "constrain_output_to_ellipse");
    const std::vector<float> w = farr("histogram", "ellipse_sigma"), b = farr("histogram", "ellipse_offset");
    const float alpha = (float)num("histogram", "ellipse_alpha");
    const bool soft = boolean("histogram", "enable_soft_splat");
    const bool extent = boolean("extent", "enable");
    m.lbins = farr("extent", "log_brightness_bins");
    const bool face = boolean("face", "enable");
    const bool post_adjust = boolean("post_adjustment", "enable");
    if (!okj || w.size() != 4 || b.size() != 2) { err = "AWB model JSON: missing field"; return false; }
    for (int i = 0; i < 4; ++i) m.ell[i] = w[i];
    m.ell[4] = b[0];
    m.ell[5] = b[1];
    m.ell[6] = alpha;
    if (spatial_denoise) { err = "AWB model with spatial_denoise (BilateralGrid) is not reproduced"; return false; }
    if (post_adjust) { err = "AWB model with post_adjustment is not reproduced"; return false; }
    if (soft) { err = "AWB model with soft splatting is not reproduced"; return false; }
    if (!extent || !face) { err = "AWB model without extent / face features is not reproduced"; return false; }
    if (m.lbins.size() != 4) { err = "AWB model: 4 brightness bins expected"; return false; }
    if (m.scfg.grid_w % 8 != 0) {
        err = "AWB stats grid width not a multiple of 8 (forward transform scalar tail not reproduced)";
        return false;
    }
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
    // log scene brightness 0xc7c628: 0.001 (ms -> s) and 2^-23 literals (adrp/ldr pairs)
    m.lsb_milli = lib.at<float>(lib.adrp_target(0xC7C628, 0xC7C630));
    m.lsb_eps = lib.at<float>(lib.adrp_target(0xC7C638, 0xC7C63C));
    m.tuning0 = bf((uint32_t)lib.mov_seq({0x125F7F8, 0x125F7FC}));   // blueline Tuning+0 (17.6108) = helper+0x888
    m.gain_min = bf((uint32_t)lib.mov_seq({0xC5E2A0, 0xC5E2A4}));    // 1e-5: RunCore gain check 0xc5e494
    // helper+4 (AwbEstimator): 1.0 for sensors with a white level > 255, else the white level
    m.p0 = m.scfg.white_level > 255 ? 1.0f : (float)m.scfg.white_level;
    if (!(m.lsb_milli > 0.0009f && m.lsb_milli < 0.0011f && m.lsb_eps == 0x1p-23f && m.tuning0 > 17.f &&
          m.tuning0 < 18.f && m.gain_min > 0.f && m.gain_min < 1e-4f)) {
        err = "AWB constants not found at the expected library addresses";
        return false;
    }
    return true;
}

// log scene brightness 0xc7c4f4 / 0xc7c628: G stats > 0, std::sort, triangle weights max(1 - |i - h| / h, 0),
// h = n / 2; (mean / p0) / ((TET * 0.001) * tuning0) -> logf(x + 2^-23). n == 0 -> 0 / 0 (NaN) as the reference.
float scene_brightness(const Model& m, const float* g, int n, float tet) {
    std::vector<float> v;
    for (int i = 0; i < n; ++i)
        if (g[i] > 0.f) v.push_back(g[i]);
    std::sort(v.begin(), v.end());
    const int cnt = (int)v.size(), h = cnt >> 1;
    const float hf = (float)h;
    float sw = 0.f, sv = 0.f;
    for (int i = 0; i < cnt; ++i) {
        const int a = i < h ? h - i : i - h;
        const float wt = Max(Sub(1.0f, Div((float)a, hf)), 0.f);
        sw = Add(sw, wt);
        sv = Add(sv, Mul(wt, v[i]));
    }
    const float mean = Div(sv, sw);
    const float x = Div(Div(mean, m.p0), Mul(Mul(tet, m.lsb_milli), m.tuning0));
    return libm_logf(Add(x, m.lsb_eps));
}

// brightness-bin weights 0xcba874 (linear between the two bins around the clamped brightness)
void bin_weights(const std::vector<float>& b, float lsb, float w[4]) {
    const int n = (int)b.size();   // 4 (checked at load)
    for (int i = 0; i < 4; ++i) w[i] = 0.f;
    float x = lsb;
    if (b[0] > lsb) x = b[0];
    else if (b[n - 1] < lsb) x = b[n - 1];
    int k = 0;
    for (int i = 0; i < n; ++i)
        if (x >= b[i]) k = i;          // csel lt: unordered keeps k
    if (!(k < n - 2)) k = n - 2;
    const float t = Div(Sub(x, b[k]), Sub(b[k + 1], b[k]));
    w[k] = Sub(1.0f, t);
    w[k + 1] = t;
}

// ellipse constraint 0xc708ec: z = W mu + b; |z|^2 > 1 -> mu pulled toward the ellipse centre -W^-1 b
void ellipse(const float* E, const float mu[2], float out[2]) {
    const float z0 = Add(Add(Mul(E[0], mu[0]), Mul(E[2], mu[1])), E[4]);
    const float z1 = Add(Add(Mul(E[1], mu[0]), Mul(E[3], mu[1])), E[5]);
    const float r2 = Add(Mul(z0, z0), Mul(z1, z1));
    if (!(r2 > 1.0f)) { out[0] = mu[0]; out[1] = mu[1]; return; }   // b.le: unordered too
    const float al = E[6];
    const float tt = libm_expf(Div(Sub(1.0f, r2), al));
    float dd = Sub(1.0f, Mul(al, Add(tt, -1.0f)));
    if (tt == 1.0f) dd = r2;
    const float k = Div(1.0f, Sqrt(dd));
    // 0xc5f938: inverse (column-major) inv * (E3, -E1, -E2, E0); centre = -inverse * b
    const float inv = Div(1.0f, Sub(Mul(E[0], E[3]), Mul(E[1], E[2])));
    const float i0 = Mul(E[3], inv), i1 = Neg(Mul(E[1], inv)), i2 = Neg(Mul(E[2], inv)), i3 = Mul(E[0], inv);
    const float c0 = Add(Mul(Neg(i0), E[4]), Mul(Neg(i2), E[5]));
    const float c1 = Add(Mul(Neg(i1), E[4]), Mul(Neg(i3), E[5]));
    const float omk = Sub(1.0f, k);
    out[0] = Add(Mul(k, mu[0]), Mul(omk, c0));
    out[1] = Add(Mul(k, mu[1]), Mul(omk, c1));
}

// FuseModelHalide 0xcb8628: ((((ext1 w1) + ext0 w0) + ext2 w2) + ext3 w3) (fused) + base
void fuse(const float* ext, const float* base, int n, const float w[4], float* out) {
    for (int i = 0; i < n; ++i) {
        float acc = Mul(ext[(size_t)n + i], w[1]);
        acc = Fma(acc, ext[i], w[0]);
        acc = Fma(acc, ext[(size_t)2 * n + i], w[2]);
        acc = Fma(acc, ext[(size_t)3 * n + i], w[3]);
        out[i] = Add(acc, base[i]);
    }
}

std::mutex g_mu;
std::map<const Lib*, std::unique_ptr<Model>> g_models;

}  // namespace

// ---- module test hooks (awb71.h)
void awb_fuse(const float* ext, const float* base, int n, const float w[4], float* out) { fuse(ext, base, n, w, out); }
void awb_ellipse(const float E[7], const float mu[2], float out[2]) { ellipse(E, mu, out); }
void awb_bin_weights(const std::vector<float>& bins, float lsb, float w[4]) { bin_weights(bins, lsb, w); }
bool awb_model_params(const Lib& lib, AwbModelParams* p, std::string& err) {
    Model m;
    if (!load_model(lib, m, err)) return false;
    p->first = m.first;
    p->bin = m.bin;
    p->pad = m.pad;
    p->constrain = m.constrain;
    std::copy(m.ell, m.ell + 7, p->ell);
    p->lbins = m.lbins;
    p->p0 = m.p0;
    p->tuning0 = m.tuning0;
    p->lsb_milli = m.lsb_milli;
    p->lsb_eps = m.lsb_eps;
    p->gain_min = m.gain_min;
    p->grid_w = m.scfg.grid_w;
    p->grid_h = m.scfg.grid_h;
    return true;
}
float awb_scene_brightness(const AwbModelParams& p, const float* g, int n, float tet) {
    Model m;
    m.p0 = p.p0;
    m.tuning0 = p.tuning0;
    m.lsb_milli = p.lsb_milli;
    m.lsb_eps = p.lsb_eps;
    return scene_brightness(m, g, n, tet);
}

}  // namespace awb

bool run_awb(const Lib& lib, const AwbInput& in, AwbResult* out, std::string* errp) {
    using namespace awb;
    using namespace awb::arm;
    std::string dummy;
    std::string& err = errp ? *errp : dummy;
    if (!out) { err = "run_awb: no output"; return false; }
    *out = AwbResult();
    Model* mp;
    {
        std::lock_guard<std::mutex> lk(g_mu);
        auto& slot = g_models[&lib];
        if (!slot) {
            std::unique_ptr<Model> m(new Model);
            if (!load_model(lib, *m, err)) return false;
            slot = std::move(m);
        }
        mp = slot.get();
        if (mp->ccm_sensor != in.sensor_id) {
            if (!ccm_init_points(lib, mp->ct.X, mp->ccm, err, in.sensor_id)) return false;
            mp->ccm_sensor = in.sensor_id;
        }
    }
    const Model& m = *mp;
    if (!in.raw || in.width <= 0 || in.height <= 0 || in.stride < in.width) { err = "run_awb: bad raw view"; return false; }
    // ---- AwbStats::Run 0xc61c90 -> AwbStatsRawHalide
    StatsArgs sa;
    if (!stats_caller_args(m.scfg, in.width, in.height, in.white_level, in.bayer, in.black, sa, err)) return false;
    const int ow = sa.ow, oh = sa.oh, n = ow * oh;
    std::vector<float> st((size_t)3 * n);
    std::vector<float> unity;
    const float* gm = in.gain_map;
    int gw = in.gm_w, gh = in.gm_h;
    if (!gm) {
        unity.assign(17 * 13 * 4, 1.0f);
        gm = unity.data();
        gw = 17;
        gh = 13;
    }
    if (!stats_raw(m.sk, in.raw, in.width, in.height, in.stride, gm, gw, gh, in.black, sa, st.data())) {
        err = "AwbStatsRawHalide failed";
        return false;
    }
    // ---- log scene brightness (extent enabled): TET 0xce7dc0 = (exposure * analog) * digital
    const float tet = Mul(Mul(in.exposure_ms, in.analog_gain), in.digital_gain);
    const float lsb = scene_brightness(m, st.data() + n, n, tet);
    // ---- forward transform 0xc6518c (argument helper+4)
    std::vector<float> img((size_t)3 * n);
    ct_forward(m.ct, st.data(), img.data(), n, m.p0);
    // ---- weights 0xc5e408; FFCC 0xc5edc0 normalisation check
    float wts[4];
    bin_weights(m.lbins, lsb, wts);
    bool all_zero = true;
    float sum = 0.f;
    for (int k = 0; k < 4; ++k) {
        sum = Add(sum, wts[k]);
        all_zero = all_zero && wts[k] == 0.f;
    }
    if (!all_zero && sum != 1.0f) { err = "AWB extent weights not normalised"; return false; }
    // ---- histograms: channels 0, 1 with an all-ones mask; 2, 3 with the face mask (no faces: all zero)
    std::vector<float> hist((size_t)4 * 64 * 64, 0.f);
    std::vector<uint8_t> ones(n, 1), zeros(n, 0);
    feat_hard(m.fk, img.data(), ones.data(), ow, oh, m.first, m.bin, hist.data());
    feat_hard(m.fk, img.data(), zeros.data(), ow, oh, m.first, m.bin, hist.data() + 2 * 64 * 64);
    // ---- fuse + evaluate
    const int nk = 8 * 33 * 64, nb = 64 * 64;
    std::vector<float> kf(nk), bfz(nb);
    fuse(m.kext.data(), m.kbase.data(), nk, wts, kf.data());
    fuse(m.bext.data(), m.bbase.data(), nb, wts, bfz.data());
    float o5[5];
    std::vector<float> map(nb);
    eval_model(m.ek, hist.data(), kf.data(), bfz.data(), m.first, m.bin, m.pad, o5, map.data());
    float mu[2] = {o5[0], o5[1]};
    if (m.constrain) {
        float t[2];
        ellipse(m.ell, mu, t);
        mu[0] = t[0];
        mu[1] = t[1];
    }
    const float e0 = libm_expf(mu[0]), e1 = libm_expf(mu[1]);
    // ---- RunCore 0xc5e14c
    const float y[2] = {libm_logf(e0), libm_logf(e1)};
    float z[2];
    ct_backward(m.ct, y, z);
    const float r = libm_expf(z[0]), b = libm_expf(z[1]);
    std::copy(wts, wts + 4, out->weights);
    out->ffcc_mu[0] = o5[0];
    out->ffcc_mu[1] = o5[1];
    out->ffcc_rb[0] = e0;
    out->ffcc_rb[1] = e1;
    out->rb[0] = r;
    out->rb[1] = b;
    out->log_scene_brightness = lsb;
    // 0xc5e494: fails only when every |gain| <= 1e-5
    if (std::fabs(r) <= m.gain_min && std::fabs(b) <= m.gain_min) { err = "AWB gains below the minimum"; return false; }
    // ---- AwbInfo 0xc5c880
    float x[2], cm[9];
    ccm_gains(r, b, out->gains, x);
    ccm_interp(m.ccm, x, cm);
    ccm_rgb2rgb(cm, out->rgb2rgb);
    out->color_temp = 0.f;
    out->method = 1;
    std::memcpy(out->awb_info, &out->color_temp, 4);
    std::memcpy(out->awb_info + 4, out->gains, 16);
    std::memcpy(out->awb_info + 0x14, out->rgb2rgb, 36);
    std::memcpy(out->awb_info + 0x38, &out->method, 4);
    // neutral point as the harness / RunAwbOnBaseFrame store it (double arithmetic rounded once)
    out->neutral[0] = (float)(1.0 / (double)out->gains[0]);
    out->neutral[1] = (float)(2.0 / ((double)out->gains[1] + (double)out->gains[2]));
    out->neutral[2] = (float)(1.0 / (double)out->gains[3]);
    return true;
}

}  // namespace f71
