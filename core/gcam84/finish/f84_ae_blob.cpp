// NIGHT SIGHT VARIANT (gcam84_repro/night): copy of gcam84_repro/finish/src/f84_ae_blob.cpp; the WB / rgb2rgb /
// AWB method come from night_options() (GCam AWB) when night_options().night.
// GCam 8.4: the FinishRawParams blob (0xb10 bytes) as FinishRaw receives it in the oracle harness, rebuilt from the
// DNG metadata, the base raw and the library.  Our own re-implementation of what FinishImage (0x13b02c8) does before
// FinishRaw: MeasureMeanSignalLevelNormalized, RunAe (f84_ae_run.cpp), the FinishRawParams builder 0x1fbcce4 (its
// constructor 0x1fbcda4, the Tuning sub-struct copy 0x1210cb8, the FrameMetadata copy 0x11e9508, the AE fields),
// Deinterleave / FrameMetadataToRgb (0x2c97b70) and the harness's 3-channel switch (finish84.py on_finish_raw).
//
// Inputs that are not in the DNG are the oracle harness's (finish84.py) and are documented where used: the make /
// model / device strings, StaticMetadata exposure/ISO ranges, the unity 17x13x4 SpatialGainMap, the SABRE output
// levels (ShotMeta::merge_black / merge_white) and the "Bayer 5" (RGB) pattern of the merge.
#include "f84_ae.h"
#include "f84_ae_internal.h"
#include "f84_ae_run.h"
#include "n84_opts.h"

#include <chrono>
#include <cmath>
#include <cstring>

namespace f84 {

namespace {
float bits_f(uint32_t u) { float f; std::memcpy(&f, &u, 4); return f; }
uint32_t f_bits(float f) { uint32_t u; std::memcpy(&u, &f, 4); return u; }

// AArch64 DecodeBitMasks (logical immediate), 64-bit form: value of "orr xd, xzr, #imm" (alias mov xd, #imm)
bool decode_orr_imm64(uint32_t w, uint64_t* out) {
    if ((w & 0xff800000u) != 0xb2000000u) return false;               // ORR (immediate), sf = 1
    const uint32_t N = (w >> 22) & 1, immr = (w >> 16) & 0x3f, imms = (w >> 10) & 0x3f;
    const uint32_t comb = (N << 6) | (~imms & 0x3f);
    int len = -1;
    for (int i = 6; i >= 0; --i)
        if (comb & (1u << i)) { len = i; break; }
    if (len < 1) return false;
    const uint32_t esize = 1u << len, levels = esize - 1;
    const uint32_t S = imms & levels, R = immr & levels;
    const uint64_t welem = (S + 1 >= 64) ? ~0ull : ((1ull << (S + 1)) - 1);
    const uint64_t emask = esize == 64 ? ~0ull : ((1ull << esize) - 1);
    uint64_t e = R ? (((welem >> R) | (welem << (esize - R))) & emask) : welem;
    uint64_t v = 0;
    for (uint32_t i = 0; i < 64; i += esize) v |= e << i;
    *out = v;
    return true;
}
// FMOV (vector, immediate, single precision) value
bool fmov_vec_imm(uint32_t w, float* out) {
    if ((w & 0x9ff8fc00u) != 0x0f00f400u) return false;
    const uint32_t imm8 = (((w >> 16) & 7) << 5) | ((w >> 5) & 0x1f);
    const uint32_t a = (imm8 >> 7) & 1, b = (imm8 >> 6) & 1, cd = (imm8 >> 4) & 3, efgh = imm8 & 0xf;
    const uint32_t exp = ((b ^ 1) << 7) | (b ? 0x7cu : 0u) | cd;
    *out = bits_f((a << 31) | (exp << 23) | (efgh << 19));
    return true;
}

// 3x3 inverse in double (Gauss-Jordan with partial pivoting)
bool inv3(const double A_[9], double X[9]) {
    double A[3][6];
    for (int r = 0; r < 3; ++r)
        for (int c = 0; c < 6; ++c) A[r][c] = c < 3 ? A_[3 * r + c] : (c - 3 == r ? 1.0 : 0.0);
    for (int c = 0; c < 3; ++c) {
        int p = c;
        for (int r = c + 1; r < 3; ++r)
            if (std::fabs(A[r][c]) > std::fabs(A[p][c])) p = r;
        if (A[p][c] == 0.0) return false;
        if (p != c)
            for (int k = 0; k < 6; ++k) std::swap(A[p][k], A[c][k]);
        const double d = A[c][c];
        for (int k = 0; k < 6; ++k) A[c][k] /= d;
        for (int r = 0; r < 3; ++r)
            if (r != c) {
                const double f = A[r][c];
                for (int k = 0; k < 6; ++k) A[r][k] -= f * A[c][k];
            }
    }
    for (int r = 0; r < 3; ++r)
        for (int c = 0; c < 3; ++c) X[3 * r + c] = A[r][3 + c];
    return true;
}

template <class T> void put(uint8_t* b, uint8_t* m, size_t off, T v) {
    std::memcpy(b + off, &v, sizeof v);
    std::memset(m + off, 1, sizeof v);
}
void put_str(uint8_t* b, uint8_t* m, size_t off, const char* s) {   // libc++ short string (SSO), 24 bytes
    const size_t n = std::strlen(s);
    std::memset(b + off, 0, 24);
    b[off] = (uint8_t)(2 * n);
    std::memcpy(b + off + 1, s, n);
    std::memset(m + off, 1, 24);
}
}  // namespace

// =============================================================================================================
bool frame_rgb2rgb(const ShotMeta& meta, float ccm[9]) {
    double C[9];
    if (meta.use_forward_matrix) {
        static const double XYZ2SRGB[9] = {3.1338561, -1.6168667, -0.4906146, -0.9787684, 1.9161415, 0.0334540,
                                           0.0719453, -0.2289914, 1.4052427};
        for (int r = 0; r < 3; ++r)
            for (int c = 0; c < 3; ++c)
                C[3 * r + c] = XYZ2SRGB[3 * r] * meta.forward_matrix2[c] + XYZ2SRGB[3 * r + 1] * meta.forward_matrix2[3 + c] +
                               XYZ2SRGB[3 * r + 2] * meta.forward_matrix2[6 + c];
    } else {
        static const double SRGB2XYZ[9] = {0.4124564, 0.3575761, 0.1804375, 0.2126729, 0.7151522, 0.0721750,
                                           0.0193339, 0.1191920, 0.9503041};
        double cs[9];
        for (int r = 0; r < 3; ++r)
            for (int c = 0; c < 3; ++c)
                cs[3 * r + c] = meta.color_matrix2[3 * r] * SRGB2XYZ[c] + meta.color_matrix2[3 * r + 1] * SRGB2XYZ[3 + c] +
                                meta.color_matrix2[3 * r + 2] * SRGB2XYZ[6 + c];
        for (int r = 0; r < 3; ++r) {
            const double s = (cs[3 * r] + cs[3 * r + 1]) + cs[3 * r + 2];
            for (int c = 0; c < 3; ++c) cs[3 * r + c] /= s;
        }
        if (!inv3(cs, C)) return false;
    }
    for (int r = 0; r < 3; ++r) {
        const double s = (C[3 * r] + C[3 * r + 1]) + C[3 * r + 2];
        for (int c = 0; c < 3; ++c) ccm[3 * r + c] = (float)(C[3 * r + c] / s);
    }
    return true;
}

// =============================================================================================================
bool build_finish_raw_params(const Lib& lib, const ShotMeta& meta, FinishRawParamsOut& out, std::string& err) {
    const auto t0 = std::chrono::steady_clock::now();
    out = FinishRawParamsOut();
    uint8_t* B = out.blob;
    uint8_t* M = out.mask;
    if (!meta.base_raw.data || meta.base_raw.w <= 0 || meta.base_raw.h <= 0) { err = "no base raw"; return false; }
    ae::AeParams P;
    if (!ae::ae_params_load(lib, &P)) { err = "AE parameters: library constants not found"; return false; }

    // ---- per-shot inputs exactly as the harness forms them (double arithmetic, then float)
    const float exp_ms = (float)(meta.exposure_time_s * 1000.0);
    float wb[4] = {(float)(1.0 / meta.as_shot_neutral[0]), (float)(1.0 / meta.as_shot_neutral[1]),
                   (float)(1.0 / meta.as_shot_neutral[1]), (float)(1.0 / meta.as_shot_neutral[2])};
    float ccm[9];
    if (!frame_rgb2rgb(meta, ccm)) { err = "singular colour matrix"; return false; }
    // NIGHT SIGHT VARIANT: ChooseWbGains (GCam AWB on the base frame) replaces the driver AWB in the base
    // FrameMetadata (+0x24 gains, +0x34 rgb2rgb, +0x58 AwbInfo method) before AE and FinishRawParams.
    const NightOptions& nopt = night_options();
    if (nopt.night) {
        std::memcpy(wb, nopt.wb, 16);
        std::memcpy(ccm, nopt.ccm, 36);
    }
    const RawView& rv = meta.base_raw;
    const float msl = measure_mean_signal_level(rv.data, rv.w, rv.h, rv.stride, meta.bayer, meta.black_level,
                                                meta.white_level);
    out.msl = msl;

    // ---- AE
    std::vector<float> gm(17 * 13 * 4, 1.0f);           // harness SpatialGainMap: unity 17 x 13 x 4
    ae::MeterInput in;
    in.raw = rv.data; in.raw_w = rv.w; in.raw_h = rv.h; in.raw_stride = rv.stride;
    in.white_level = meta.white_level; in.bayer = meta.bayer;
    std::memcpy(in.black, meta.black_level, 16);
    in.tet = (exp_ms * 1.0f) * 1.0f;                     // TET = exposure * analog gain * applied digital gain
    std::memcpy(in.wb, wb, 16);
    std::memcpy(in.ccm, ccm, 36);
    in.gain_map = gm.data(); in.gm_w = 17; in.gm_h = 13;
    ae::AeFrame f;
    f.exposure_ms = exp_ms; f.gain = 1.0f; f.tb_exposure_ms = exp_ms; f.tb_factor = 1;
    std::memcpy(f.wb, wb, 16);
    f.bayer = meta.bayer; f.white_level = meta.white_level;
    f.raw = rv.data; f.raw_w = rv.w; f.raw_h = rv.h; f.raw_stride = rv.stride;
    f.gain_map = gm.data(); f.gm_w = 17; f.gm_h = 13;
    if (!ae::compute_ae(lib, P, in, f, out.ae, nullptr)) { err = "AE failed"; return false; }

    // ---- FinishRawParams constructor (0x1fbcda4) values that survive to FinishRaw
    put<uint32_t>(B, M, 0x008, (uint32_t)lib.mov_seq({0x1fbcdb8}));          // 1.0f
    {
        uint64_t v = 0;                                                       // +0x9e8 int64 (low word later = AE)
        decode_orr_imm64(lib.insn(0x1fbcf88), &v);
        v = (v & ~(0xffffull << 16)) | ((uint64_t)((lib.insn(0x1fbcf94) >> 5) & 0xffff) << 16);   // movk
        put<uint64_t>(B, M, 0x9e8, v);
    }
    put<uint64_t>(B, M, 0xa80, lib.at<uint64_t>(0x363b80));                  // 0x10801
    put<float>(B, M, 0xb08, lib.at<float>(0x364058));                         // zoom 1.0
    put<float>(B, M, 0xb0c, lib.at<float>(0x36405c));                         // SNR override -1.0

    // ---- Tuning+0x1f8 sub-struct copy (0x1210cb8) -> +0x10: std::map sizes (contents on the heap) and the
    //      Tuning+0x2a8.. block (GetTuning blueline writers)
    const struct { size_t off; int64_t n; } maps[] = {{0x20, 3}, {0x40, 3}, {0x58, 3}, {0x70, 3}, {0x88, 5},
                                                      {0xa0, 3}, {0xb8, 3}, {0x128, 2}};
    for (auto& mp : maps) put<int64_t>(B, M, mp.off, mp.n);                  // entries GetTuning inserts
    B[0x28] = (uint8_t)lib.mov_seq({0x297433c}); M[0x28] = 1;                 // Tuning+0x210 = 1 (w29)
    put<int32_t>(B, M, 0x0c0, (int32_t)lib.mov_seq({0x297690c}));            // Tuning+0x2a8 = 2
    put<uint64_t>(B, M, 0x0c4, lib.at<uint64_t>(0x3654b0));                  // +0x2ac/+0x2b0 = 1.15, 1.0
    B[0x0cc] = (uint8_t)lib.mov_seq({0x297433c}); M[0x0cc] = 1;               // +0x2b4 = 1
    put<float>(B, M, 0x0d0, P.saturation[0]);                                 // +0x2b8 = 1.0  (0x366060)
    put<float>(B, M, 0x0d4, P.saturation[1]);                                 // +0x2bc = 1.67
    B[0x0d8] = 0; M[0x0d8] = 1;                                               // +0x2c0 = 0 (0x2977268)
    for (int k = 0; k < 16; ++k) {                                            // +0x2c8.. 6 doubles
        B[0x0e0 + k] = lib.at<uint8_t>(0x3680c0 + k);
        B[0x0f0 + k] = lib.at<uint8_t>(0x3689e0 + k);
        B[0x100 + k] = lib.at<uint8_t>(0x36c3a0 + k);
    }
    std::memset(M + 0x0e0, 1, 0x30);
    put<int32_t>(B, M, 0x110, (int32_t)lib.mov_seq({0x297433c}));            // +0x2f8 = 1

    // ---- StaticMetadata copy (+0x160), harness values
    put_str(B, M, 0x160, "Google");
    put_str(B, M, 0x178, "Pixel 3");
    put_str(B, M, 0x190, "blueline");
    put<int32_t>(B, M, 0x1c0, 0);                                             // sensor id
    put<float>(B, M, 0x204, 0.01f);                                           // exposure time range (ms)
    put<float>(B, M, 0x208, 1000.0f);
    put<int32_t>(B, M, 0x20c, meta.iso);                                      // ISO range
    put<int32_t>(B, M, 0x210, meta.iso * 64);
    put<float>(B, M, 0x214, (float)(meta.iso * 16));                          // max analog ISO
    put<int32_t>(B, M, 0x218, meta.sensor_w);
    put<int32_t>(B, M, 0x21c, meta.sensor_h);
    put<int32_t>(B, M, 0x220, 0);                                             // active area
    put<int32_t>(B, M, 0x224, meta.sensor_w);
    put<int32_t>(B, M, 0x228, 0);
    put<int32_t>(B, M, 0x22c, meta.sensor_h);
    put<int32_t>(B, M, 0x248, meta.sensor_w);                                 // frame raw max size
    put<int32_t>(B, M, 0x24c, meta.sensor_h);
    put<int32_t>(B, M, 0x250, 12);                                            // raw bits per pixel
    put<int32_t>(B, M, 0x298, meta.merge_white);                              // white level (merge, patched)
    put<int32_t>(B, M, 0x29c, 5);                                             // bayer pattern: RGB (patched)

    // ---- FrameMetadata copy (+0x2e0) after FrameMetadataToRgb (0x2c97b70) and the harness black patch
    put<float>(B, M, 0x2e0, exp_ms);                                          // exposure time (ms)
    put<float>(B, M, 0x2e4, 1.0f);                                            // analog gain
    put<float>(B, M, 0x2e8, 1.0f);                                            // applied digital gain
    put<float>(B, M, 0x2ec, 1.0f);                                            // post-raw digital gain
    put<int32_t>(B, M, 0x2f0, 1);                                             // tb factor
    put<float>(B, M, 0x2f4, exp_ms);                                          // tb AE exposure time
    put<float>(B, M, 0x2f8, 0.0f);
    put<float>(B, M, 0x2fc, msl);                                             // mean signal level
    put<int32_t>(B, M, 0x300, 0);
    for (int c = 0; c < 4; ++c) put<float>(B, M, 0x304 + 4 * c, wb[c]);      // AWB gains R, Gr, Gb, B
    for (int i = 0; i < 9; ++i) put<float>(B, M, 0x314 + 4 * i, ccm[i]);      // AWB rgb2rgb
    put<int32_t>(B, M, 0x338, nopt.night ? nopt.wb_method : 0);                 // AwbInfo method (frame +0x58)
    put<int64_t>(B, M, 0x340, 1000000000);                                    // timestamp (ns)
    {
        float one = 0.0f;
        fmov_vec_imm(lib.insn(0x2cf6e5c), &one);                              // SpectralNoise1D ctor: 128 x 1.0
        for (int i = 0; i < 128; ++i) put<float>(B, M, 0x3b0 + 4 * i, one);
    }
    for (int c = 0; c < 3; ++c) put<float>(B, M, 0x618 + 4 * c, (float)meta.merge_black);
    put<uint32_t>(B, M, 0x624, (uint32_t)lib.mov_seq({0x2c97f80}));          // black[3] = -1 (FrameMetadataToRgb)
    put<float>(B, M, 0x8f0, 1.0f);                                            // exposure time boost

    // ---- AE / builder fields (0x1fbcce4)
    const float tet = (exp_ms * 1.0f) * 1.0f;
    const float* ae = out.ae;
    put<float>(B, M, 0x9e8, ae[5]);                                           // short log brightness
    put<float>(B, M, 0x9f0, tet * P.tuning0);                                 // TET * Tuning[0]
    // SpatialGainMap view (+0x9f8: data pointer; dims of the harness's 17 x 13 x 4 interleaved map)
    put<int64_t>(B, M, 0xa00, 0);
    put<int64_t>(B, M, 0xa08, 17); put<int64_t>(B, M, 0xa10, 4); put<int64_t>(B, M, 0xa18, 0);
    put<int64_t>(B, M, 0xa20, 13); put<int64_t>(B, M, 0xa28, 17 * 4); put<int64_t>(B, M, 0xa30, 0);
    put<int64_t>(B, M, 0xa38, 4);
    put<int32_t>(B, M, 0xa48, (int32_t)lib.mov_seq({0x297433c}));            // Tuning+0x2f8
    const float hd = ae[24] * P.safe_ue_headroom;
    put<float>(B, M, 0xa4c, hd);                                              // safe underexposure * 1.1
    put<float>(B, M, 0xa50, ae[1] / tet);                                     // net gain = final short / TET
    put<float>(B, M, 0xa54, ae[8] / ae[1]);                                   // HDR ratio = long / short
    put<float>(B, M, 0xa58, ae[15] / ae[1]);                                  // portrait / short
    put<float>(B, M, 0xae8, ae[22]);                                          // dark score
    put<float>(B, M, 0xaec, ae[10]);                                          // long target T
    put<int32_t>(B, M, 0xb00, meta.merge_w);
    put<int32_t>(B, M, 0xb04, meta.merge_h);

    // named copies
    out.exposure_ms = exp_ms;
    std::memcpy(out.wb, wb, 16);
    std::memcpy(out.ccm, ccm, 36);
    for (int c = 0; c < 3; ++c) out.black[c] = (float)meta.merge_black;
    out.white = meta.merge_white;
    out.log_brightness_short = ae[5];
    out.tet_x_tuning0 = tet * P.tuning0;
    out.safe_ue_x_headroom = hd;
    out.net_gain = ae[1] / tet;
    out.hdr_ratio = ae[8] / ae[1];
    out.portrait_ratio = ae[15] / ae[1];
    out.dark_score = ae[22];
    out.long_target = ae[10];
    out.zoom = lib.at<float>(0x364058);
    out.snr_override = lib.at<float>(0x36405c);
    out.seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    (void)f_bits;
    return true;
}

}  // namespace f84
