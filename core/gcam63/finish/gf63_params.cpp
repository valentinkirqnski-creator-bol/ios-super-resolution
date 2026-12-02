// See gf63_params.h. Build with -ffp-contract=off (float operation order is part of the bit-exactness).
#ifdef __clang__
#pragma clang fp contract(off)
#endif
#include "gf63_params.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <map>
#include <memory>
#include <sstream>
#include <string>

// The parameter generators (port of gcam63_finish_repro/src/pg_* + gf_shot), namespace gf63g, compiled in THIS
// translation unit (unity) so that no target source list changes. See gen/gf63g_unity.inc.
#include "gen/gf63g_unity.inc"

// ------------------------------------------------------------------------------------------- derived (exact)
// gcam63_finish_repro/src/st_params.cpp: pr_inputs + derive_yuv_params, same operation order.
void gf63_derive_gains_noise(const float wb[3], float net_gain, double S, double O, const Gf63LibConsts& K,
                             float yuv_gain[4], float* luma_shot, float* luma_read, float chroma_shot[9],
                             float chroma_read[3]) {
    float pr_gain[3], pr_noise[6];
    for (int c = 0; c < 3; c++) {
        pr_gain[c] = wb[c] * net_gain;
        pr_noise[2 * c] = (float)(S * 15359.0);
        pr_noise[2 * c + 1] = (float)(3.0 * O * 15359.0 * 15359.0);
    }
    const float k = (4095.0f / 16383.0f) * (16383.0f / 15359.0f);
    float nz[6];
    for (int c = 0; c < 3; c++) {
        yuv_gain[c] = pr_gain[c] * k;
        const float g = yuv_gain[c];
        const double g2 = (double)(g * g), gd = (double)g;
        const double a = (g2 + 0.0) / (gd + 0.0);
        nz[2 * c] = (float)(a * (double)pr_noise[2 * c]);
        nz[2 * c + 1] = (float)((g2 + 0.0) * (double)pr_noise[2 * c + 1]);
    }
    yuv_gain[3] = 1.0f;
    const float p = 8.0f;
    const float* A = K.np_A;
    const float* B = K.np_B;
    auto sq = [&](float c) { float t = c * p; return t * t; };
    const float v7 = sq(A[0]), v8 = sq(A[1]), v9 = sq(A[2]), v10 = sq(A[3]);
    const float v14 = sq(B[0]), v16 = sq(B[1]), v17 = sq(B[2]), v18 = sq(B[3]);
    const float D = K.np_D;
    const float v6 = ((p * D) * p) * D;
    const float v12 = K.np_one / p, v13 = K.np_zero / p, v19 = K.np_c64c / p;
    const float v11 = K.np_cbf8 / p, v21 = K.np_c844 / p, v20 = K.np_ca48 / p;
    const float s0 = nz[0], r0 = nz[1], s1 = nz[2], r1 = nz[3], s2 = nz[4], r2 = nz[5];
    auto add3 = [](float a, float b, float c) { return ((a + 0.0f) + b) + c; };
    float o[12];
    o[0] = add3(v7 * r0, v8 * r1, v9 * r2);
    o[1] = add3(v10 * r0, v14 * r1, v16 * r2);
    o[2] = add3(v17 * r0, v18 * r1, v6 * r2);
    const float a26 = s0 * v7, a25 = s1 * v8, a22 = s2 * v9;
    o[3] = add3(v12 * a26, v12 * a25, v12 * a22);
    o[4] = add3(v13 * a26, v11 * a25, v20 * a22);
    o[5] = add3(a26 * v19, a25 * v21, a22 * v13);
    const float a15 = v10 * s0;
    o[6] = add3(a15 * v12, (s1 * v14) * v12, (s2 * v16) * v12);
    o[7] = add3(v13 * a15, v11 * (s1 * v14), v20 * (s2 * v16));
    o[8] = add3(v19 * a15, v21 * (s1 * v14), v13 * (s2 * v16));
    const float b7 = v17 * s0, b8 = v18 * s1, b9 = v6 * s2;
    o[9] = add3(v12 * b7, v12 * b8, v12 * b9);
    o[10] = add3(v13 * b7, v11 * b8, v20 * b9);
    o[11] = add3(b7 * v19, b8 * v21, b9 * v13);
    *luma_read = o[0];
    *luma_shot = o[3];
    for (int i = 0; i < 3; i++) chroma_read[i] = o[i] / 16.0f;
    for (int i = 0; i < 9; i++) chroma_shot[i] = o[3 + i] / 16.0f;
}

// ------------------------------------------------------------------------------------------- params directory
namespace {

struct Npy {
    std::string descr;
    std::vector<size_t> shape;
    std::vector<uint8_t> data;
    size_t count() const { size_t n = 1; for (size_t s : shape) n *= s; return n; }
};

bool read_npy(const std::string& path, Npy& n, std::string& err) {
    std::ifstream f(path, std::ios::binary);
    if (!f) { err = "cannot open " + path; return false; }
    char magic[8];
    f.read(magic, 8);
    if (!f || std::string(magic, 6) != "\x93NUMPY") { err = "not npy: " + path; return false; }
    uint32_t hl = 0;
    if (magic[6] == 1) { uint16_t h; f.read((char*)&h, 2); hl = h; } else { f.read((char*)&hl, 4); }
    std::string hdr(hl, ' ');
    f.read(&hdr[0], hl);
    const size_t p = hdr.find("'descr'");
    const size_t q1 = hdr.find('\'', hdr.find(':', p) + 1), q2 = hdr.find('\'', q1 + 1);
    if (p == std::string::npos || q1 == std::string::npos) { err = "bad npy header " + path; return false; }
    n.descr = hdr.substr(q1 + 1, q2 - q1 - 1);
    if (hdr.find("'fortran_order': True") != std::string::npos) { err = "fortran npy " + path; return false; }
    const size_t s0 = hdr.find('(', hdr.find("'shape'")), s1 = hdr.find(')', s0);
    std::stringstream ss(hdr.substr(s0 + 1, s1 - s0 - 1));
    std::string tok;
    while (std::getline(ss, tok, ','))
        if (tok.find_first_of("0123456789") != std::string::npos) n.shape.push_back(std::stoull(tok));
    const size_t isz = std::stoul(n.descr.substr(2));
    n.data.resize(n.count() * isz);
    f.read((char*)n.data.data(), (std::streamsize)n.data.size());
    if (!f) { err = "short npy " + path; return false; }
    return true;
}

template <typename T>
bool npy_vec(const std::string& dir, const std::string& key, const char* descr, std::vector<T>& out, Npy* keep,
             std::string& err) {
    Npy n;
    if (!read_npy(dir + "/" + key + ".npy", n, err)) return false;
    if (n.descr != descr) { err = key + ".npy: dtype " + n.descr + ", expected " + descr; return false; }
    out.resize(n.count());
    std::memcpy(out.data(), n.data.data(), n.count() * sizeof(T));
    if (keep) *keep = n;
    return true;
}

template <typename T, typename U>
bool npy_arr(const std::string& dir, const std::string& key, const char* descr, U* dst, size_t count, std::string& err) {
    std::vector<T> v;
    if (!npy_vec<T>(dir, key, descr, v, nullptr, err)) return false;
    if (v.size() != count) { err = key + ".npy: wrong size"; return false; }
    for (size_t i = 0; i < count; i++) dst[i] = (U)v[i];
    return true;
}

int ceil_to(int v, int m) { return (v + m - 1) / m * m; }

}  // namespace

bool gf63_params_load_dir(const std::string& dir, const Gf63LibConsts& K, Gf63Params& P, std::string& err) {
    std::map<std::string, double> s;
    {
        std::ifstream f(dir + "/scalars.txt");
        if (!f) { err = "no scalars.txt in " + dir; return false; }
        std::string k;
        double v;
        while (f >> k >> v) s[k] = v;
    }
    auto get = [&](const char* k, double& v) {
        auto it = s.find(k);
        if (it == s.end()) { err = std::string("missing scalar ") + k; return false; }
        v = it->second;
        return true;
    };
    double d;
#define GF_S(name, dst) do { if (!get(name, d)) return false; dst = d; } while (0)
    GF_S("crop_x0", P.crop_x0); GF_S("crop_y0", P.crop_y0); GF_S("crop_x1", P.crop_x1); GF_S("crop_y1", P.crop_y1);
    GF_S("yuv_ow", P.yuv_ow); GF_S("yuv_oh", P.yuv_oh);
    GF_S("luma_shot", P.luma_shot); GF_S("luma_read", P.luma_read);
    GF_S("box_log2", P.box_log2);
    GF_S("gm_white", P.gm_white); GF_S("gm_rate_x", P.gm_rate_x); GF_S("gm_rate_y", P.gm_rate_y);
    GF_S("gm_pgain", P.gm_pgain);
    GF_S("dehaze_strength", P.dehaze_strength); GF_S("dehaze_haze", P.dehaze_haze);
    GF_S("gu_factor", P.gu_factor); GF_S("gu_luma_sigma", P.gu_luma_sigma); GF_S("gu_bil_sigma", P.gu_bil_sigma);
    GF_S("final_w", P.final_w); GF_S("final_h", P.final_h); GF_S("jpeg_quality", P.jpeg_quality);
#undef GF_S
    if (!npy_arr<float>(dir, "yuv_black", "<f4", P.yuv_black, 4, err)) return false;
    if (!npy_arr<float>(dir, "yuv_gains", "<f4", P.yuv_gains, 4, err)) return false;
    if (!npy_arr<float>(dir, "luma_strength", "<f4", P.luma_strength, 3, err)) return false;
    if (!npy_arr<float>(dir, "luma_revert", "<f4", P.luma_revert, 3, err)) return false;
    if (!npy_arr<float>(dir, "chroma_shot", "<f4", P.chroma_shot, 9, err)) return false;
    if (!npy_arr<float>(dir, "chroma_read", "<f4", P.chroma_read, 3, err)) return false;
    if (!npy_arr<float>(dir, "chroma_strength", "<f4", P.chroma_strength, 3, err)) return false;
    if (!npy_arr<float>(dir, "cm1", "<f4", P.cm1, 9, err)) return false;
    if (!npy_arr<float>(dir, "cm2", "<f4", P.cm2, 9, err)) return false;
    if (!npy_arr<int16_t>(dir, "cm1_lo", "<i2", P.cm1_lo, 3, err)) return false;
    if (!npy_arr<int16_t>(dir, "cm1_hi", "<i2", P.cm1_hi, 3, err)) return false;
    if (!npy_arr<int16_t>(dir, "cm2_lo", "<i2", P.cm2_lo, 3, err)) return false;
    if (!npy_arr<int16_t>(dir, "cm2_hi", "<i2", P.cm2_hi, 3, err)) return false;
    if (!npy_arr<float>(dir, "ccm", "<f4", P.ccm, 9, err)) return false;
    if (!npy_arr<float>(dir, "gu_curves", "<f4", P.gu_curves, 24, err)) return false;
    Npy keep;
    if (!npy_vec<float>(dir, "gainmap", "<f4", P.gainmap, &keep, err)) return false;
    if (keep.shape.size() != 3 || keep.shape[0] != 3) { err = "gainmap shape"; return false; }
    P.gm_h = (int)keep.shape[1];
    P.gm_w = (int)keep.shape[2];
    if (!npy_vec<int16_t>(dir, "tc", "<i2", P.tc, &keep, err)) return false;
    P.nexp = (int)keep.shape[0];
    if (!npy_vec<int16_t>(dir, "wc", "<i2", P.wc, nullptr, err)) return false;
    if (!npy_vec<uint16_t>(dir, "g2l", "<u2", P.g2l, nullptr, err)) return false;
    if (!npy_vec<uint8_t>(dir, "lcf", "|u1", P.lcf, &keep, err)) return false;
    P.lcf_h = (int)keep.shape[0];
    P.lcf_w = (int)keep.shape[1];
    if (!npy_vec<uint16_t>(dir, "gcurve", "<u2", P.gcurve, nullptr, err)) return false;
    if (!npy_vec<int16_t>(dir, "lut3d", "<i2", P.lut3d, nullptr, err)) return false;
    if (s.count("net_gain")) {   // gfinish.exe: derive gains + noise from WB, AE net gain and the NoiseProfile
        const float wb[3] = {(float)s["wb_r"], (float)s["wb_g"], (float)s["wb_b"]};
        gf63_derive_gains_noise(wb, (float)s["net_gain"], s["noise_S"], s["noise_O"], K, P.yuv_gains, &P.luma_shot,
                                &P.luma_read, P.chroma_shot, P.chroma_read);
    }
    P.source = "dir:" + dir;
    return true;
}

// ------------------------------------------------------------------------------------------- generator
namespace {

// 3x3 inverse (double)
bool inv3(const double m[9], double o[9]) {
    const double det = m[0] * (m[4] * m[8] - m[5] * m[7]) - m[1] * (m[3] * m[8] - m[5] * m[6]) +
                       m[2] * (m[3] * m[7] - m[4] * m[6]);
    if (std::fabs(det) < 1e-12) return false;
    o[0] = (m[4] * m[8] - m[5] * m[7]) / det; o[1] = (m[2] * m[7] - m[1] * m[8]) / det; o[2] = (m[1] * m[5] - m[2] * m[4]) / det;
    o[3] = (m[5] * m[6] - m[3] * m[8]) / det; o[4] = (m[0] * m[8] - m[2] * m[6]) / det; o[5] = (m[2] * m[3] - m[0] * m[5]) / det;
    o[6] = (m[3] * m[7] - m[4] * m[6]) / det; o[7] = (m[1] * m[6] - m[0] * m[7]) / det; o[8] = (m[0] * m[4] - m[1] * m[3]) / det;
    return true;
}
void mul3(const double a[9], const double b[9], double o[9]) {
    for (int r = 0; r < 3; r++)
        for (int c = 0; c < 3; c++) o[r * 3 + c] = a[r * 3] * b[c] + a[r * 3 + 1] * b[3 + c] + a[r * 3 + 2] * b[6 + c];
}
// conventional matrix (out row r = sum_k M[r][k] in_k) -> the stages' layout m[k*3 + c]
void to_stage(const double M[9], float m[9]) {
    for (int k = 0; k < 3; k++)
        for (int c = 0; c < 3; c++) m[k * 3 + c] = (float)M[c * 3 + k];
}
bool any_nonzero(const double* v, int n) {
    for (int i = 0; i < n; i++)
        if (v[i] != 0.0) return true;
    return false;
}

// Gcam63FinishMeta -> the generators' DNG input (exactly the values make_shot.py writes into shot.txt).
// Returns false with `why` when a field the AE needs is missing (the tables only need the colour matrix).
bool shot_dng_from_meta(const Gcam63FinishMeta& m, gf63g::ShotDng& d, std::string& why) {
    why.clear();
    const double* cm = any_nonzero(m.color_matrix2, 9) ? m.color_matrix2
                       : (any_nonzero(m.color_matrix1, 9) ? m.color_matrix1 : nullptr);
    if (cm) for (int i = 0; i < 9; i++) d.color_matrix2[i] = cm[i];
    else why = "no DNG ColorMatrix";
    d.exposure_s = m.exposure_time_s;
    for (int c = 0; c < 3; c++) d.as_shot_neutral[c] = m.as_shot_neutral[c] > 0.0 ? m.as_shot_neutral[c] : 1.0;
    d.noise_S = m.noise_profile_count >= 2 ? m.noise_profile[0] : 0.0;
    d.noise_O = m.noise_profile_count >= 2 ? m.noise_profile[1] : 0.0;
    for (int i = 0; i < 4; i++) d.black[i] = m.black_level[i];
    d.white = (int)m.white_level;
    d.bayer = m.bayer;
    if (why.empty() && !(m.as_shot_neutral[0] > 0.0 && m.as_shot_neutral[1] > 0.0 && m.as_shot_neutral[2] > 0.0))
        why = "no AsShotNeutral";
    if (why.empty() && !(m.exposure_time_s > 0.0)) why = "no exposure time";
    if (why.empty() && !(m.white_level > 0.f)) why = "no white level";
    if (why.empty() && (m.bayer < 1 || m.bayer > 4)) why = "unknown CFA pattern";
    return why.empty();
}

// The generators' outputs -> the stage parameters (gcam63_finish_repro gfinish.cpp shot_params()).
void fill_from_shot(const gf63g::ShotParams& sp, Gf63Params& P) {
    const gf63g::FinishTables& T = sp.tables;
    P.yuv_ow = T.yuv_ow; P.yuv_oh = T.yuv_oh;
    P.box_log2 = T.box_log2;
    for (int i = 0; i < 4; i++) P.yuv_black[i] = T.yuv_black[i];
    for (int c = 0; c < 3; c++) {
        P.luma_strength[c] = T.luma_strength[c];
        P.luma_revert[c] = T.luma_revert[c];
        P.chroma_strength[c] = T.chroma_strength[c];
        P.cm1_lo[c] = T.cm1_lo[c]; P.cm1_hi[c] = T.cm1_hi[c];
        P.cm2_lo[c] = T.cm2_lo[c]; P.cm2_hi[c] = T.cm2_hi[c];
    }
    for (int i = 0; i < 9; i++) { P.cm1[i] = T.cm1[i]; P.cm2[i] = T.cm2[i]; P.ccm[i] = T.ccm[i]; }
    P.gainmap = T.gainmap;
    P.gm_w = T.gm_w; P.gm_h = T.gm_h;
    P.gm_white = T.gm_white; P.gm_rate_x = T.gm_rate_x; P.gm_rate_y = T.gm_rate_y; P.gm_pgain = T.gm_pgain;
    P.nexp = sp.curves.n;
    P.tc = sp.curves.tc;
    P.wc = sp.curves.wc;
    P.g2l.assign(T.g2l, T.g2l + 4096);
    P.lcf = T.lcf;
    P.lcf_w = T.lcf_w; P.lcf_h = T.lcf_h;
    P.dehaze_strength = T.dehaze_strength;
    P.dehaze_haze = sp.haze;
    P.gcurve.assign(T.gcurve, T.gcurve + 4096);
    P.lut3d.assign(T.lut3d, T.lut3d + 3 * 17 * 17 * 17);
    for (int i = 0; i < 24; i++) P.gu_curves[i] = T.gu_curves[i];
    P.gu_factor = T.gu_factor;
    P.gu_luma_sigma = T.gu_luma_sigma;
    P.gu_bil_sigma = T.gu_bil_sigma;
}

// STUB FALLBACK (only when the library tables cannot be generated): neutral placeholders computed with textbook
// formulas, NOT GCam's tuning. Everything except crop / sizes / gains / noise.
bool stub_tables(const Gcam63FinishMeta& meta, int SW, int SH, Gf63Params& P, std::string& err) {
    for (int i = 0; i < 3; i++) { P.luma_strength[i] = 1.f; P.luma_revert[i] = 0.f; P.chroma_strength[i] = 1.f; }
    // YUV (x8, BT.709 weights of the RgbRawToYuv stage) <-> RGB, consistent with GuidedUpsample's output transform
    {
        const double fy[9] = {3483.0 / 2048, 11718.0 / 2048, 1183.0 / 2048, -1637.0 / 2048, -5507.0 / 2048,
                              7143.0 / 2048, 10076.0 / 2048, -9152.0 / 2048, -924.0 / 2048};
        double iy[9];
        if (!inv3(fy, iy)) { err = "stub cm1"; return false; }
        to_stage(iy, P.cm1);
        const double kv = 10488.0 / 65536, ku = 17432.0 / 65536;
        const double ly[3] = {0.2126, 0.7152, 0.0722};
        const double m2[9] = {8 * ly[0], 8 * ly[1], 8 * ly[2],
                              -ly[0] / ku, -ly[1] / ku, (1 - ly[2]) / ku,
                              (1 - ly[0]) / kv, -ly[1] / kv, -ly[2] / kv};
        to_stage(m2, P.cm2);
        for (int c = 0; c < 3; c++) {
            P.cm1_lo[c] = 0; P.cm1_hi[c] = 32767; P.cm2_lo[c] = -32767; P.cm2_hi[c] = 32767;
        }
    }
    // CCM camera -> sRGB from the DNG colour matrix (D65 one preferred), rows normalised
    {
        const double* cm = meta.calibration_illuminant2 == 21 ? meta.color_matrix2
                           : (meta.calibration_illuminant1 == 21 ? meta.color_matrix1 : meta.color_matrix2);
        double M[9] = {1, 0, 0, 0, 1, 0, 0, 0, 1};
        if (any_nonzero(cm, 9)) {
            const double srgb2xyz[9] = {0.4124564, 0.3575761, 0.1804375, 0.2126729, 0.7151522,
                                        0.0721750, 0.0193339, 0.1191920, 0.9503041};
            double xyz2cam[9], s2c[9], c2s[9];
            for (int i = 0; i < 9; i++) xyz2cam[i] = cm[i];
            mul3(xyz2cam, srgb2xyz, s2c);
            for (int r = 0; r < 3; r++) {
                const double sum = s2c[r * 3] + s2c[r * 3 + 1] + s2c[r * 3 + 2];
                if (std::fabs(sum) > 1e-9) for (int c = 0; c < 3; c++) s2c[r * 3 + c] /= sum;
            }
            if (inv3(s2c, c2s)) {
                for (int r = 0; r < 3; r++) {
                    const double sum = c2s[r * 3] + c2s[r * 3 + 1] + c2s[r * 3 + 2];
                    for (int c = 0; c < 3; c++) M[r * 3 + c] = std::fabs(sum) > 1e-9 ? c2s[r * 3 + c] / sum : c2s[r * 3 + c];
                }
            }
        }
        to_stage(M, P.ccm);
    }
    P.gm_w = 5; P.gm_h = 3;
    P.gainmap.assign((size_t)3 * P.gm_w * P.gm_h, 1.0f);
    P.gm_white = 32767.f;
    P.gm_pgain = 0.125f;
    P.gm_rate_x = (float)(P.gm_w - 1) / (float)(SW - 1);
    P.gm_rate_y = (float)(P.gm_h - 1) / (float)(SH - 1);
    // exposure fusion with one synthetic exposure and identity curves (no local tone mapping)
    P.nexp = 1;
    P.tc.resize(4096);
    P.g2l.resize(4096);
    for (int i = 0; i < 4096; i++) { P.tc[i] = (int16_t)i; P.g2l[i] = (uint16_t)i; }
    P.wc.assign(4096, 0);
    P.lcf_w = 64; P.lcf_h = 48;
    P.lcf.assign((size_t)P.lcf_w * P.lcf_h, 255);
    P.dehaze_strength = 0.f;
    P.dehaze_haze = 0.f;
    // global curve: exposure lift (extended Reinhard, gain 4, white point at 1) then the sRGB transfer function
    P.gcurve.resize(4096);
    for (int i = 0; i < 4096; i++) {
        const double g = 4.0, L = g * (i / 4095.0);
        const double x = L * (1.0 + L / (g * g)) / (1.0 + L);
        const double y = x <= 0.0031308 ? 12.92 * x : 1.055 * std::pow(x, 1 / 2.4) - 0.055;
        P.gcurve[i] = (uint16_t)std::lround(y * 4095.0);
    }
    P.lut3d.resize((size_t)3 * 17 * 17 * 17);
    for (int c = 0; c < 3; c++)
        for (int i2 = 0; i2 < 17; i2++)
            for (int i1 = 0; i1 < 17; i1++)
                for (int i0 = 0; i0 < 17; i0++)
                    P.lut3d[(((size_t)c * 17 + i2) * 17 + i1) * 17 + i0] = (int16_t)(256 * (c == 0 ? i0 : (c == 1 ? i1 : i2)));
    for (int c = 0; c < 3; c++)
        for (int k = 0; k < 4; k++) { P.gu_curves[c * 4 + k] = (float)k; P.gu_curves[12 + c * 4 + k] = (float)k; }
    P.gu_luma_sigma = 6.f;
    P.gu_bil_sigma = 100.f;
    return true;
}

// STUB FALLBACK AE net gain (only when GCam's AE could not run): brings the mean green of the crop to 18%.
float stub_net_gain(const Gcam63FinishMeta& meta, const Gf63Params& P, const uint16_t* merged, int mw, float wb_g) {
    if (!merged) return 1.0f;
    double sum = 0.0;
    long cnt = 0;
    const double range = (double)meta.merged_white - (double)meta.merged_black;
    for (int y = P.crop_y0; y < P.crop_y1; y += 8)
        for (int x = P.crop_x0; x < P.crop_x1; x += 8) {
            sum += ((double)merged[((size_t)y * mw + x) * 3 + 1] - meta.merged_black) / range;
            cnt++;
        }
    const double mean = cnt ? std::max(sum / cnt, 1e-4) : 0.12;
    return (float)std::min(8.0, std::max(0.5, 0.18 / (mean * wb_g)));
}

bool run_ae(const gf63g::Lib& lib, const Gcam63FinishMeta& meta, gf63g::ShotAe& ae, std::string& why) {
    gf63g::ShotInput in;
    if (!shot_dng_from_meta(meta, in.dng, why)) return false;
    const Gcam63FinishBaseRaw& r = meta.base_raw;
    if (!r.data || r.w < 32 || r.h < 32) { why = "no base frame raw"; return false; }
    in.base_raw = r.data;
    in.raw_w = r.w;
    in.raw_h = r.h;
    in.raw_stride = r.row_stride > 0 ? r.row_stride : r.w;
    const char* e = nullptr;
    if (!gf63g::shot_compute_ae(lib, in, &ae, &e)) { why = e ? e : "AE failed"; return false; }
    return true;
}

}  // namespace

bool gcam63_finish_compute_ae(const Gcam63FinishMeta& meta, const char* lib_path, Gcam63FinishAe& out, std::string& err) {
    out = Gcam63FinishAe();
    gf63g::Lib lib;
    if (!lib_path || !gf63_lib_load_image(lib_path, lib.bytes, err)) {
        if (!lib_path) err = "no library path";
        out.note = err;
        return false;
    }
    gf63g::ShotAe ae;
    std::string why;
    if (!run_ae(lib, meta, ae, why)) {
        err = why;
        out.note = why;
        return false;
    }
    out.valid = true;
    out.x628 = ae.x628;
    out.net_gain = ae.net_gain;
    out.hdr_ratio = ae.hdr_ratio;
    out.short_tet = ae.short_tet;
    out.long_tet = ae.long_tet;
    return true;
}

bool gf63_params_generate(const Gcam63FinishMeta& meta, const Gf63LibConsts& K, const std::string& lib_path, int mw,
                          int mh, int final_w, int final_h, Gf63Params& P, std::string& err, const uint16_t* merged) {
    // ---- crop / sizes (exact: as GCam hands the merge to FinishRaw, from the caller's crop)
    P.crop_x0 = meta.crop_x0; P.crop_y0 = meta.crop_y0;
    P.crop_x1 = meta.crop_x1 > 0 ? meta.crop_x1 : mw;
    P.crop_y1 = meta.crop_y1 > 0 ? meta.crop_y1 : mh;
    const int W = P.crop_x1 - P.crop_x0, H = P.crop_y1 - P.crop_y0;
    if (W < 64 || H < 64 || P.crop_x0 < 0 || P.crop_y0 < 0 || P.crop_x1 > mw || P.crop_y1 > mh) {
        err = "bad crop";
        return false;
    }
    P.yuv_ow = ceil_to(W, 128);
    P.yuv_oh = ceil_to(H, 16);
    P.box_log2 = 2;
    P.gu_factor = 4;
    P.final_w = final_w;
    P.final_h = final_h;
    P.jpeg_quality = meta.jpeg_quality > 0 ? meta.jpeg_quality : 95;
    for (int c = 0; c < 3; c++) P.yuv_black[c] = meta.merged_black;
    P.yuv_black[3] = 0.f;
    std::string notes;

    // ---- the DNG fields, the library image (read for this generation only, freed on return)
    gf63g::ShotInput in;
    std::string dng_why;
    const bool dng_ok = shot_dng_from_meta(meta, in.dng, dng_why);
    in.in_w = W;
    in.in_h = H;
    gf63g::Lib lib;
    std::string lib_err;
    const bool have_lib = gf63_lib_load_image(lib_path, lib.bytes, lib_err);
    if (!have_lib) notes += "library: " + lib_err + "; ";

    // ---- AE (FinishImage ComputeAeResults): precomputed (meta.ae), else on meta.base_raw, else STUB FALLBACK
    gf63g::ShotAe ae;
    bool ae_ok = false;
    if (meta.net_gain > 0.f) {
        notes += "AE skipped (meta.net_gain forced); ";
    } else if (meta.ae.valid) {
        ae.x628 = meta.ae.x628;
        ae.net_gain = meta.ae.net_gain;
        ae.hdr_ratio = meta.ae.hdr_ratio;
        ae.short_tet = meta.ae.short_tet;
        ae.long_tet = meta.ae.long_tet;
        ae_ok = true;
    } else if (have_lib) {
        std::string why;
        ae_ok = run_ae(lib, meta, ae, why);
        if (!ae_ok) notes += "AE: " + (meta.ae.note.empty() ? why : meta.ae.note) + "; ";
    } else if (!meta.ae.note.empty()) {
        notes += "AE: " + meta.ae.note + "; ";
    }
    float wb[3];
    gf63g::shot_wb(in.dng, wb);
    if (meta.wb_gains[0] > 0.f && meta.wb_gains[1] > 0.f && meta.wb_gains[2] > 0.f)
        for (int c = 0; c < 3; c++) wb[c] = meta.wb_gains[c];
    if (!ae_ok) {
        // ================= STUB FALLBACK (marked): GCam's AE did not run -- placeholder AE values, NOT GCam's.
        ae = gf63g::ShotAe();
        ae.net_gain = meta.net_gain > 0.f ? meta.net_gain : stub_net_gain(meta, P, merged, mw, wb[1]);
        ae.hdr_ratio = 2.0f;   // typical GCam HDR ratio of daylight shots (1.7 .. 3.5 in the reference matrix)
        if (have_lib && in.dng.exposure_s > 0.0) {   // x628 = TET(frame) * Tuning[0] needs only the tuning
            gf63g::aerun::AeTuning t;
            if (gf63g::aerun::ae_tuning_load(lib, &t)) {
                gf63g::aerun::AeFrameMeta f{};
                f.exposure_time_ms = (float)(in.dng.exposure_s * 1000.0);
                f.analog_gain = 1.0f;
                f.applied_digital_gain = 1.0f;
                ae.x628 = gf63g::aerun::frame_tet(f) * t.tuning0;
            }
        }
    }

    // ---- curves, haze, constant tables (library) -- else the STUB FALLBACK tables
    bool tables_ok = false;
    if (have_lib && (dng_ok || any_nonzero(in.dng.color_matrix2, 9))) {
        // heap: ShotParams holds the tables (~50 KB); the processing queue's thread stack is 512 KB
        std::unique_ptr<gf63g::ShotParams> sp(new gf63g::ShotParams());
        const char* e = nullptr;
        if (gf63g::shot_finish_params(lib, in, ae, sp.get(), &e)) {
            fill_from_shot(*sp, P);
            tables_ok = true;
        } else {
            notes += std::string("tables: ") + (e ? e : "failed") + "; ";
        }
    } else if (have_lib) {
        notes += "tables: " + dng_why + "; ";
    }
    std::vector<uint8_t>().swap(lib.bytes);
    if (!tables_ok && !stub_tables(meta, W >> P.box_log2, H >> P.box_log2, P, err)) return false;

    // ---- gains + noise: exact derivation (st_params.cpp) from WB, AE net gain and the NoiseProfile
    const double S = meta.noise_profile_count >= 2 ? meta.noise_profile[0] : 1e-4;
    const double O = meta.noise_profile_count >= 2 ? meta.noise_profile[1] : 1e-6;
    if (meta.noise_profile_count < 2) notes += "no NoiseProfile (placeholder noise); ";
    gf63_derive_gains_noise(wb, ae.net_gain, S, O, K, P.yuv_gains, &P.luma_shot, &P.luma_read, P.chroma_shot,
                            P.chroma_read);
    char buf[160];
    std::snprintf(buf, sizeof buf, "net gain %.6g, HDR ratio %.6g, haze %.6g, %d exposures", ae.net_gain, ae.hdr_ratio,
                  P.dehaze_haze, P.nexp);
    if (ae_ok && tables_ok) {
        P.source = std::string("generated (GCam AE / curves / tables): ") + buf;
    } else {
        P.source = std::string("STUB FALLBACK (") + (ae_ok ? "" : "AE placeholder; ") +
                   (tables_ok ? "" : "tables placeholder; ") + notes + "): " + buf;
    }
    return true;
}
