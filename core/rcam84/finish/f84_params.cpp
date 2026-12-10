// See f84_params.h. Our own reimplementation; addresses are ELF vaddrs of libgcastartup.so 8.4.167.
#include "f84_params.h"

#include <cmath>
#include <cstring>

namespace f84 {

namespace {

// ---- library addresses (all data / code constants are READ from the library at these addresses)
// embedded-file TOC accessors: "adrp x0, page; add x0, x0, #off; ret"
constexpr uint64_t A_TOC_DENOISE = 0x29a0a5c;     // -> luma/sky denoise TOC
constexpr uint64_t A_TOC_SHARPEN = 0x29a0a68;     // -> sharpen TOC
// luma denoise map keys (Tuning ctor 0x29742b0): MOVZ w8, #imm, lsl 16 (low, med, high SNR)
constexpr uint64_t A_LUMA_KEYS[3] = {0x29749fc, 0x2974a10, 0x2974a28};
// chroma denoise per-level strength (Tuning ctor): FMOV s0, #imm
constexpr uint64_t A_CHROMA_STRENGTH = 0x2974714;
// chroma denoise map keys (5.4, 14.4, 32.4): MOVZ w8 at these addresses, MOVK at +4
constexpr uint64_t A_CHROMA_KEYS[3] = {0x2974740, 0x2974758, 0x2974774};
// sharpen map keys (0x2975300): very low .. very high SNR
constexpr uint64_t A_SHARP_KEYS[5] = {0x29757b4, 0x2975810, 0x297584c, 0x297589c, 0x29758f8};
// sharpen scale map {key, value} pairs: ADRP at A_SCALE_ADRP, ADD at +4 (Tuning ctor), 3 pairs
constexpr uint64_t A_SCALE_ADRP = 0x2975020;
constexpr int N_SCALE_PAIRS = 3;
// SNR fallback signal level 0.18 (0x2c97700): MOVZ/MOVK
constexpr uint64_t A_SNR_FALLBACK[2] = {0x2c977ac, 0x2c977b0};
// RCam's linear white level used for the CSVGM / YUV gains (kLinearWhiteLevel; MOVZ in ProcessRaw is not
// isolated yet -> constant of the format)
constexpr float kLinearWhite = 16383.0f;

const char* const kLumaFiles[3] = {"luma_denoise_low_snr.binarypb", "luma_denoise_med_snr.binarypb",
                                   "luma_denoise_high_snr.binarypb"};
const char* const kSharpFiles[5] = {"sharpen_very_low_snr_default.binarypb", "sharpen_low_snr_default.binarypb",
                                    "sharpen_med_snr_default.binarypb", "sharpen_high_snr_default.binarypb",
                                    "sharpen_very_high_snr_default.binarypb"};

float bits_f(uint32_t u) { float f; std::memcpy(&f, &u, 4); return f; }
float rdf(const uint8_t* b, size_t o) { float f; std::memcpy(&f, b + o, 4); return f; }
int32_t rdi(const uint8_t* b, size_t o) { int32_t v; std::memcpy(&v, b + o, 4); return v; }

uint64_t accessor_target(const Lib& lib, uint64_t fn) { return lib.adrp_target(fn, fn + 4); }

// protobuf wire reader over library bytes
struct Wire {
    const Lib& lib;
    uint64_t p, end;
    bool ok = true;
    uint8_t byte() { uint8_t b = lib.at<uint8_t>(p++); return b; }
    uint64_t varint() {
        uint64_t v = 0;
        for (int s = 0; s < 64 && p < end; s += 7) {
            const uint8_t b = byte();
            v |= (uint64_t)(b & 0x7f) << s;
            if (!(b & 0x80)) return v;
        }
        ok = false;
        return v;
    }
};

// piecewise-linear interpolation in a sorted {key -> value-vector} table, RCam's map semantics:
// it = upper_bound(x); it == end -> last; it == begin -> first; else lerp(prev, it, (x - kp)/(ki - kp)) with
// out = (1 - t) * a + b * t (float, separate multiplies).
template <class V, class Lerp>
V map_interp(const std::vector<float>& keys, const std::vector<V>& vals, float x, Lerp lerp) {
    size_t it = 0;
    while (it < keys.size() && !(keys[it] > x)) ++it;
    if (it == keys.size()) return vals.back();
    if (it == 0) return vals.front();
    const float t = (x - keys[it - 1]) / (keys[it] - keys[it - 1]);
    return lerp(vals[it - 1], vals[it], t);
}

float lerp1(float a, float b, float t) {
    const float u = 1.0f - t;
    const float p = u * a;
    const float q = b * t;
    return p + q;
}

}  // namespace

bool params_toc_find(const Lib& lib, uint64_t toc, const char* name, uint64_t& data, uint64_t& size) {
    for (int i = 0; i < 256; i++) {
        const uint64_t e = toc + 0x28ull * (uint64_t)i;
        const uint64_t np = lib.reloc_ptr(e);
        if (!np) return false;
        char buf[128] = {0};
        lib.read(np, buf, sizeof buf - 1);
        if (std::strcmp(buf, name) == 0) {
            data = lib.reloc_ptr(e + 8);
            size = lib.at<uint64_t>(e + 16);
            return true;
        }
    }
    return false;
}

bool params_parse_levels(const Lib& lib, uint64_t data, uint64_t size, std::vector<DenoiseLevel>& out) {
    out.clear();
    Wire w{lib, data, data + size};
    while (w.ok && w.p < w.end) {
        const uint64_t tag = w.varint();
        if ((tag & 7) != 2) return false;
        const uint64_t len = w.varint();
        const uint64_t e = w.p + len;
        DenoiseLevel lv;
        if ((tag >> 3) == 1) {
            while (w.ok && w.p < e) {
                const uint64_t t2 = w.varint();
                if ((t2 & 7) != 5) return false;
                const float f = lib.at<float>(w.p);
                w.p += 4;
                switch (t2 >> 3) {
                    case 1: lv.strength = f; break;
                    case 2: lv.f2 = f; break;
                    case 3: lv.f3 = f; break;
                    default: break;
                }
            }
            out.push_back(lv);
        }
        w.p = e;
    }
    return w.ok;
}

bool derive_stage_params(const Lib& lib, const uint8_t* b, const ShotMeta& meta, StageParams& o, std::string& err) {
    o = StageParams();
    // ---------------- FinishRaw.impl per-shot scalars
    const float msl = rdf(b, 0x2fc);
    const float net = rdf(b, 0xa50);
    const float S = (float)meta.noise_profile[0], O = (float)meta.noise_profile[1];
    {
        const float pre = rdf(b, 0xb0c);
        if (pre > 0.0f) {
            o.snr = pre;
        } else {
            float x = msl;
            if (x < 0.0f) {
                const float c = bits_f((uint32_t)lib.mov_seq({A_SNR_FALLBACK[0], A_SNR_FALLBACK[1]}));
                x = net > 0.0f ? c / net : c;
            }
            const float v = S * x + O;
            o.snr = v > 0.0f ? x / std::sqrt(v) : 0.0f;
        }
    }
    o.wb3[0] = rdf(b, 0x304);
    o.wb3[1] = (rdf(b, 0x308) + rdf(b, 0x30c)) * 0.5f;
    o.wb3[2] = rdf(b, 0x310);
    for (int c = 0; c < 3; c++) {
        o.pr_gain[c] = net * o.wb3[c];
        o.black[c] = rdf(b, 0x618 + 4 * c);
    }
    o.white = (float)rdi(b, 0x298);
    o.merge_w = rdi(b, 0xb00);
    o.merge_h = rdi(b, 0xb04);
    // ---------------- gains
    // ProcessRaw 0x1fe4434..0x1fe4588: scale = (16383 / white) * (white / (white - black)), gain = scale * pr_gain
    const float lin_white = bits_f((uint32_t)lib.mov_seq({0x1fe4434, 0x1fe443c}));   // 16383
    const float s8 = lin_white / o.white;
    const float K = s8 * (o.white / (o.white - o.black[0]));
    for (int c = 0; c < 3; c++) {
        o.black4[c] = o.black[c];
        o.csvgm_gain4[c] = K * o.pr_gain[c];
        o.yuv_gain4[c] = o.csvgm_gain4[c] * 2.0f;
    }
    o.black4[3] = 0.0f;
    o.csvgm_gain4[3] = 1.0f;
    o.yuv_gain4[3] = 2.0f;
    o.gm_rate_x = 16.0f / (float)(o.merge_w - 1);
    o.gm_rate_y = 12.0f / (float)(o.merge_h - 1);
    o.sm_rate_x = 16.0f / (float)(o.merge_w / 4 - 1);
    o.sm_rate_y = 12.0f / (float)(o.merge_h / 4 - 1);
    // ---------------- luma denoise levels
    {
        const uint64_t toc = accessor_target(lib, A_TOC_DENOISE);
        std::vector<float> keys;
        std::vector<std::vector<DenoiseLevel>> vals;
        for (int i = 0; i < 3; i++) {
            uint64_t d, n;
            if (!params_toc_find(lib, toc, kLumaFiles[i], d, n)) { err = std::string("missing ") + kLumaFiles[i]; return false; }
            std::vector<DenoiseLevel> lv;
            if (!params_parse_levels(lib, d, n, lv) || lv.size() != 5) { err = "bad luma tuning file"; return false; }
            keys.push_back(bits_f((uint32_t)lib.mov_seq({A_LUMA_KEYS[i]})));
            vals.push_back(lv);
        }
        auto L = [](const std::vector<DenoiseLevel>& a, const std::vector<DenoiseLevel>& bb, float t) {
            std::vector<DenoiseLevel> r(a.size());
            for (size_t k = 0; k < a.size(); k++) {
                r[k].strength = lerp1(a[k].strength, bb[k].strength, t);
                r[k].f2 = lerp1(a[k].f2, bb[k].f2, t);
                r[k].f3 = lerp1(a[k].f3, bb[k].f3, t);
            }
            return r;
        };
        const std::vector<DenoiseLevel> lv = map_interp(keys, vals, o.snr, L);
        for (int k = 0; k < 5; k++) {
            o.luma_level[k] = lv[k];
            o.luma_x5[k] = lv[k].f3;
            o.luma_x6[k] = lv[k].f2;
        }
    }
    // ---------------- chroma denoise levels: map FRP+0x48 {5.4, 14.4, 32.4} -> one message of 5 levels
    // (strength 6, 0, 0) built in code; interpolated at the SNR like the luma map (the lerp of equal values still
    // rounds: e.g. 5.9999995)
    {
        float s6 = 0;
        if (!Lib::fmov_imm(lib.insn(A_CHROMA_STRENGTH), s6)) { err = "chroma strength immediate"; return false; }
        std::vector<float> keys;
        for (int i = 0; i < 3; i++) keys.push_back(bits_f((uint32_t)lib.mov_seq({A_CHROMA_KEYS[i], A_CHROMA_KEYS[i] + 4})));
        std::vector<float> vals(3, s6);
        const float s = map_interp(keys, vals, o.snr, [](float a, float bb, float t) { return lerp1(a, bb, t); });
        // f2 / f3 are 0 in every entry: lerp of zeros stays 0
        for (int k = 0; k < 5; k++) {
            o.chroma_level[k].strength = s;
            o.chroma_x5[k] = s;
        }
    }
    // ---------------- ApplyGainMapAndCcm
    for (int i = 0; i < 9; i++) o.ccm[i] = rdf(b, 0x314 + 4 * i);
    o.gmccm_white = kLinearWhite;
    o.gmccm_min_gain = net;
    o.gmccm_precision = 0.25f;
    // ---------------- sharpen curves
    {
        const uint64_t toc = accessor_target(lib, A_TOC_SHARPEN);
        std::vector<float> keys;
        std::vector<std::vector<float>> vals;   // 3 curves x 4 pairs x (base, strong) = 24 floats
        for (int i = 0; i < 5; i++) {
            uint64_t d, n;
            if (!params_toc_find(lib, toc, kSharpFiles[i], d, n)) { err = std::string("missing ") + kSharpFiles[i]; return false; }
            std::vector<DenoiseLevel> cp;    // reuse the {f1, f2, f3} reader: f1 = gain s, f3 = threshold t
            if (!params_parse_levels(lib, d, n, cp) || cp.size() != 3) { err = "bad sharpen tuning file"; return false; }
            std::vector<float> v(24, 0.0f);
            for (int c = 0; c < 3; c++) {
                const float s = cp[c].strength, t = cp[c].f3;
                float* q = &v[8 * c];
                q[4] = t;
                q[5] = s * t;
                q[6] = 1.0f + t;
                q[7] = 1.0f + s * t;
            }
            keys.push_back(bits_f((uint32_t)lib.mov_seq({A_SHARP_KEYS[i]})));
            vals.push_back(v);
        }
        auto L = [](const std::vector<float>& a, const std::vector<float>& bb, float t) {
            std::vector<float> r(a.size());
            for (size_t k = 0; k < a.size(); k++) r[k] = lerp1(a[k], bb[k], t);
            return r;
        };
        std::vector<float> v = map_interp(keys, vals, o.snr, L);
        // strength scale: map {zoom -> scale} at FRP+0xb08, pairs from the library initialiser array
        const uint64_t pa = lib.adrp_target(A_SCALE_ADRP, A_SCALE_ADRP + 4);
        std::vector<float> sk, sv;
        for (int i = 0; i < N_SCALE_PAIRS; i++) {
            sk.push_back(lib.at<float>(pa + 8 * i));
            sv.push_back(lib.at<float>(pa + 8 * i + 4));
        }
        o.sharpen_scale = map_interp(sk, sv, rdf(b, 0xb08), [](float a, float bb, float t) { return lerp1(a, bb, t); });
        const double flag_scale[3] = {1.0, 1.0, 1.0};   // absl flag defaults (run-time initialised, code constants)
        for (int c = 0; c < 3; c++) {
            const float sc = (float)(flag_scale[c] * (double)o.sharpen_scale);
            float* q = &v[8 * c];
            for (int p = 0; p < 4; p++) {
                const float lo = q[2 * p], hi = q[2 * p + 1];
                q[2 * p + 1] = lo + (hi - lo) * sc;
                o.sharpen[0][c][p] = q[2 * p];
                o.sharpen[1][c][p] = q[2 * p + 1];
            }
        }
    }
    // ---------------- noise model + luma / chroma noise arguments
    {
        params_noise_model(lib, S, O, o.white - o.black[0], o.yuv_gain4, g_params_noise_mode, o.nm_read, o.nm_shot);
        params_luma_noise(lib, o.nm_read, o.nm_shot, o.luma_level, o.luma_shot, o.luma_read);
        for (int c = 0; c < 3; c++) o.chroma_read[c] = o.nm_read[c] / 16.0f;
        o.chroma_shot = o.nm_shot[0] / 16.0f;
    }
    // ---------------- ApplyColorMatrix (YUV -> RGB): 3x3 float stored column-major at 0x5792a8
    for (int i = 0; i < 3; i++)
        for (int j = 0; j < 3; j++) o.yuv2rgb[3 * i + j] = lib.at<float>(0x5792a8 + 4 * (uint64_t)(3 * j + i));
    // ---------------- local tone-mapping inputs (copied / derived in FinishRaw.impl)
    o.prp_484 = rdf(b, 0x9e8);
    o.prp_48c = rdf(b, 0xa58);
    o.prp_51c = rdf(b, 0xa54);
    o.prp_520 = rdf(b, 0xae8);
    o.prp_524 = rdf(b, 0xaec);
    o.norm_exposure = (rdf(b, 0x9f0) * net) * rdf(b, 0xa54);
    return true;
}

void params_dimming_lut(const float lut[4096], uint16_t out[4096]) {
    for (int i = 0; i < 4096; i++) {
        const double v = std::round((double)(lut[i] * 256.0f));   // fcvtas: round half away from zero
        out[i] = (uint16_t)(v < 0 ? 0 : v > 65535 ? 65535 : v);
    }
}

int g_params_noise_mode = 0;

}  // namespace f84
