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
#include <sstream>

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

}  // namespace

bool gf63_params_generate(const Gcam63FinishMeta& meta, const Gf63LibConsts& K, int mw, int mh, int final_w,
                          int final_h, Gf63Params& P, std::string& err, const uint16_t* merged) {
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
    const int SW = W >> P.box_log2, SH = H >> P.box_log2;

    // ---- gains + noise: exact derivation (st_params.cpp) from WB, AE net gain and the NoiseProfile
    float wb[3];
    if (meta.wb_gains[0] > 0.f && meta.wb_gains[1] > 0.f && meta.wb_gains[2] > 0.f) {
        for (int c = 0; c < 3; c++) wb[c] = meta.wb_gains[c];
    } else if (meta.as_shot_neutral[0] > 0.f && meta.as_shot_neutral[1] > 0.f && meta.as_shot_neutral[2] > 0.f) {
        for (int c = 0; c < 3; c++) wb[c] = meta.as_shot_neutral[1] / meta.as_shot_neutral[c];
    } else {
        wb[0] = wb[1] = wb[2] = 1.f;
    }
    // TODO(params agent): AE (ComputeAeResults) -> net gain. STUB: the caller's value, else a placeholder AE that
    // brings the mean green of the crop to 18% (clamped to [0.5, 8]).
    float net_gain = meta.net_gain > 0.f ? meta.net_gain : 1.0f;
    if (!(meta.net_gain > 0.f) && merged) {
        double sum = 0.0;
        long cnt = 0;
        const double range = (double)meta.merged_white - (double)meta.merged_black;
        for (int y = P.crop_y0; y < P.crop_y1; y += 8)
            for (int x = P.crop_x0; x < P.crop_x1; x += 8) {
                sum += ((double)merged[((size_t)y * mw + x) * 3 + 1] - meta.merged_black) / range;
                cnt++;
            }
        const double mean = cnt ? std::max(sum / cnt, 1e-4) : 0.12;
        net_gain = (float)std::min(8.0, std::max(0.5, 0.18 / (mean * wb[1])));
    }
    const double S = meta.noise_profile_count >= 2 ? meta.noise_profile[0] : 1e-4;
    const double O = meta.noise_profile_count >= 2 ? meta.noise_profile[1] : 1e-6;
    for (int c = 0; c < 3; c++) P.yuv_black[c] = meta.merged_black;
    P.yuv_black[3] = 0.f;
    gf63_derive_gains_noise(wb, net_gain, S, O, K, P.yuv_gains, &P.luma_shot, &P.luma_read, P.chroma_shot,
                            P.chroma_read);

    // ================= STUB (TODO params agent): everything below is a neutral placeholder, NOT GCam's tuning.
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
        const float* cm = meta.calibration_illuminant2 == 21 ? meta.color_matrix2
                          : (meta.calibration_illuminant1 == 21 ? meta.color_matrix1 : meta.color_matrix2);
        bool have = false;
        for (int i = 0; i < 9; i++) have = have || cm[i] != 0.f;
        double M[9] = {1, 0, 0, 0, 1, 0, 0, 0, 1};
        if (have) {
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
    // ================= end of STUB
    P.source = "generated (gains/noise derived; AE, curves, haze, tables = STUB placeholders)";
    return true;
}
