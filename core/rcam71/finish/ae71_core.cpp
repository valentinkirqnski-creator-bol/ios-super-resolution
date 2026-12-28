// RCam 7.1.015 AE core (ComputeUnconstrainedAe 0x1266098 and everything under it), bit-exact re-implementation.
// Ported from our RCam 6.3 replica; the 7.1 differences (36-bin AE features in 0x5c-byte exemplars, the new
// CompareAeHistograms bin weights / clip-dependent bin ranges, kNN within a log-brightness window, the long-exposure
// histogram residual and its use in TetToAvgLdrValue, constants) are noted where they apply.  See ae71_internal.h.
// Float semantics follow the shipped AArch64 code (checked per function in the disassembly): no fused multiply-adds,
// fminnm / fmaxnm where RCam uses them, libm logf / expf = double function rounded to float (as the oracle).
#include "ae71_internal.h"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <memory>
#include <mutex>

namespace f71 {
namespace ae71 {

namespace {
int32_t round_away(float v) { return v > 0.0f ? fcvtzs(v + 0.5f) : -fcvtzs(0.5f - v); }
float logf_(float x) {
    const float r = m_logf(x);
    return std::isnan(r) ? bits2f(0x7fc00000u) : r;
}
inline uint32_t luma8(uint32_t r, uint32_t g, uint32_t b) { return ((r * 77u + g * 150u + b * 29u) >> 8) & 0xffffu; }
inline uint32_t max3(uint32_t r, uint32_t g, uint32_t b) {
    uint32_t m = g < b ? b : g;
    return r < m ? m : r;
}

// Mini interpreter for 0x128ec2c (CompareAeHistograms' static init: two 36-entry u16 weight tables written with
// MOVZ/MOVK immediates and stores into .bss 0x23e8ef4 / 0x23e8f3c).  Returns false on any unexpected instruction.
bool decode_bin_weights(const Lib& lib, uint16_t w0[36], uint16_t w1[36]) {
    uint64_t X[32] = {0};
    uint64_t V[32] = {0};                    // low 64 bits of vector / FP registers
    const uint64_t base = 0x23e8ef4;
    uint8_t mem[0x90];
    bool seen[0x90];
    std::memset(mem, 0, sizeof mem);
    std::memset(seen, 0, sizeof seen);
    auto store = [&](uint64_t a, uint64_t v, int n) -> bool {
        if (a < base || a + n > base + 0x90) return false;
        for (int i = 0; i < n; ++i) {
            mem[a - base + i] = (uint8_t)(v >> (8 * i));
            seen[a - base + i] = true;
        }
        return true;
    };
    for (uint64_t pc = 0x128ec2c; pc < 0x128ed5c; pc += 4) {
        const uint32_t w = lib.insn(pc);
        const int rd = w & 31, rn = (w >> 5) & 31, rt2 = (w >> 10) & 31;
        const bool sf = (w >> 31) != 0;
        const uint64_t mask = sf ? ~0ull : 0xffffffffull;
        if ((w & 0x7f800000u) == 0x52800000u) {                       // MOVZ
            const int hw = (w >> 21) & 3;
            X[rd] = ((uint64_t)((w >> 5) & 0xffff) << (16 * hw)) & mask;
        } else if ((w & 0x7f800000u) == 0x72800000u) {                // MOVK
            const int hw = (w >> 21) & 3;
            X[rd] = ((X[rd] & ~(0xffffull << (16 * hw))) | ((uint64_t)((w >> 5) & 0xffff) << (16 * hw))) & mask;
        } else if ((w & 0x9f000000u) == 0x90000000u) {                // ADRP
            int64_t imm = (int64_t)((((w >> 5) & 0x7ffff) << 2) | ((w >> 29) & 3));
            if (imm & (1 << 20)) imm -= (1 << 21);
            X[rd] = (pc & ~0xfffull) + (uint64_t)(imm << 12);
        } else if ((w & 0xffc00000u) == 0x91000000u) {                // ADD Xd, Xn, #imm
            X[rd] = X[rn] + ((w >> 10) & 0xfff);
        } else if ((w & 0xffc00000u) == 0xa9000000u) {                // STP Xt, Xt2, [Xn, #imm]
            int64_t imm = (int64_t)((w >> 15) & 0x7f);
            if (imm & 0x40) imm -= 0x80;
            if (!store(X[rn] + imm * 8, X[rd], 8) || !store(X[rn] + imm * 8 + 8, X[rt2], 8)) return false;
        } else if ((w & 0xffc00000u) == 0xf9000000u) {                // STR Xt, [Xn, #imm]
            if (!store(X[rn] + (((w >> 10) & 0xfff) << 3), X[rd], 8)) return false;
        } else if ((w & 0xffc00000u) == 0xb9000000u) {                // STR Wt, [Xn, #imm]
            if (!store(X[rn] + (((w >> 10) & 0xfff) << 2), X[rd], 4)) return false;
        } else if ((w & 0xffc00000u) == 0x79000000u) {                // STRH Wt, [Xn, #imm]
            if (!store(X[rn] + (((w >> 10) & 0xfff) << 1), X[rd], 2)) return false;
        } else if ((w & 0xffc00000u) == 0xfd000000u) {                // STR Dt, [Xn, #imm]
            if (!store(X[rn] + (((w >> 10) & 0xfff) << 3), V[rd], 8)) return false;
        } else if ((w & 0xffe00c00u) == 0xf8000000u || (w & 0xffe00c00u) == 0xb8000000u) {   // STUR X / W
            int64_t imm = (int64_t)((w >> 12) & 0x1ff);
            if (imm & 0x100) imm -= 0x200;
            if (!store(X[rn] + imm, X[rd], (w >> 30) == 3 ? 8 : 4)) return false;
        } else if ((w & 0xfffffc00u) == 0x0e020c00u) {                // DUP Vd.4H, Wn
            const uint64_t h = X[rn] & 0xffff;
            V[rd] = h | (h << 16) | (h << 32) | (h << 48);
        } else if ((w & 0xffffffe0u) == 0x9e6703e0u) {   // FMOV Dd, XZR
            V[rd] = 0;
        } else if ((w & 0xffe0ffe0u) == 0xaa0003e0u) {                // MOV Xd, Xm (ORR)
            X[rd] = (((w >> 16) & 31) == 31) ? 0 : X[(w >> 16) & 31];
        } else {
            return false;
        }
    }
    for (int i = 0; i < 0x90; ++i)
        if (!seen[i]) return false;
    for (int i = 0; i < 36; ++i) {
        w0[i] = (uint16_t)(mem[2 * i] | (mem[2 * i + 1] << 8));
        w1[i] = (uint16_t)(mem[0x48 + 2 * i] | (mem[0x48 + 2 * i + 1] << 8));
    }
    return true;
}

// ORR Wd, WZR, #bitmask-immediate (the "mov w, #imm" alias for logical immediates): decoded value
bool orr_imm32(uint32_t w, uint32_t* v) {
    if ((w & 0xff8003e0u) != 0x320003e0u) return false;   // 32-bit ORR (immediate), Rn = WZR, N = 0
    const uint32_t immr = (w >> 16) & 0x3f, imms = (w >> 10) & 0x3f;
    int len = -1;
    for (int i = 5; i >= 0; --i)
        if (!((imms >> i) & 1)) { len = i; break; }
    if (len < 1) return false;
    const uint32_t esize = 1u << len, levels = esize - 1;
    const uint32_t S = imms & levels, R = immr & levels;
    if (S == levels) return false;
    uint64_t welem = (S + 1 >= 64) ? ~0ull : ((1ull << (S + 1)) - 1);
    const uint64_t emask = (esize >= 64) ? ~0ull : ((1ull << esize) - 1);
    welem &= emask;
    const uint64_t rot = R ? (((welem >> R) | (welem << (esize - R))) & emask) : welem;
    uint64_t out = 0;
    for (uint32_t i = 0; i < 32; i += esize) out |= rot << i;
    *v = (uint32_t)out;
    return true;
}

bool load_consts(const Lib& lib, Consts& k) {
    // fast log polynomial (0x126c00c / 0x12697b4): ((((c1 - m c0) m + c2) m + c3) m + c4 + e) * ln2
    k.lg_c0 = rd_f32(lib, 0x253358);
    k.lg_c1 = rd_f32(lib, 0x253534);
    k.lg_c2 = rd_f32(lib, 0x25313c);
    k.lg_c3 = rd_f32(lib, 0x2534c0);
    k.lg_c4 = rd_f32(lib, 0x253308);
    k.ln2 = rd_f32(lib, 0x253708);
    k.log_min0 = rd_f32(lib, 0x253174);   // log(32767 + 10): initial running minimum of the log samples
    k.log_max0 = rd_f32(lib, 0x25364c);   // log(10): initial running maximum
    k.eps = rd_f32(lib, 0x2537f4);        // 0.001
    k.k14_6 = rd_f32(lib, 0x253798);
    k.k1e4 = rd_f32(lib, 0x25312c);
    k.k0_1 = rd_f32(lib, 0x25337c);
    k.k32767 = rd_f32(lib, 0x253744);
    for (int i = 0; i < 4; ++i) {
        k.hist_n[i] = rd_i32(lib, 0x17d560 + 4 * i);
        k.hist_off[i] = rd_i32(lib, 0x17cd20 + 4 * i);
        if (k.hist_n[i] < 1 || k.hist_off[i] < 0 || k.hist_off[i] + k.hist_n[i] > 36) return false;
    }
    k.q_tail = rd_f32(lib, 0x25370c);
    k.q_scale = rd_f32(lib, 0x253294);
    for (int i = 0; i < 2; ++i) {
        k.lb_window[i] = rd_f32(lib, 0x179e58 + 4 * i);    // RunAe window == CompareAeHistograms |dlogb| limit
        k.cmp_off_k[i] = rd_f32(lib, 0x179360 + 4 * i);
        k.cmp_flag_k[i] = rd_f32(lib, 0x179448 + 4 * i);
        k.run_rel_thr[i] = rd_f32(lib, 0x179e50 + 4 * i);
        k.run_a[i] = rd_f32(lib, 0x178700 + 4 * i);        // indexed by (which == 0)
        k.run_b[i] = rd_f32(lib, 0x179bc0 + 4 * i);
        k.t2a_ch1[i] = rd_f32(lib, 0x17a000 + 4 * i);
        k.t2a_logb_k[i] = rd_i32(lib, 0x1787c8 + 4 * i);
        k.wm_r0[i] = rd_f32(lib, 0x178f58 + 4 * i);
        k.wm_r1[i] = rd_f32(lib, 0x179da8 + 4 * i);
        k.wm_in[i] = rd_f32(lib, 0x179f28 + 4 * i);
        k.wm_out[i] = rd_f32(lib, 0x178868 + 4 * i);
    }
    for (int i = 0; i < 4; ++i) {
        k.run_init[i] = rd_f32(lib, 0x17b110 + 4 * i);     // RunAe output prologue {tet, T, max_sim, logb}
        k.feat_init[i] = rd_f32(lib, 0x17e000 + 4 * i);    // 0x128dbdc: exemplar {T, logb, mean_log, clipped}
    }
    k.cmp_dist_k = rd_f32(lib, 0x253430);
    k.cmp_13 = fmov_f32(lib, 0x128e460);                   // fmov s2, #13.0: (1 - clip) * 13 bins
    k.cmp_40 = rd_f32(lib, 0x25375c);
    k.run_default_T = rd_f32(lib, 0x253590);
    k.a2t_maxT = rd_f32(lib, 0x2534bc);
    k.a2t_off = rd_f32(lib, 0x25351c);
    k.a2t_scale = rd_f32(lib, 0x253388);
    k.t2a_m1 = rd_f32(lib, 0x253538);
    k.t2a_hue = rd_f32(lib, 0x253628);
    k.t2a_255 = rd_f32(lib, 0x253510);
    k.t2a_m0 = rd_f32(lib, 0x253158);
    k.t2a_res_k = rd_f32(lib, 0x25335c);
    k.t2a_res_amp = fmov_f32(lib, 0x126be14);              // fmov s3, #6.5
    k.wm_flat = rd_f32(lib, 0x2536f8);
    k.wm_maxcap = rd_f32(lib, 0x2537bc);
    k.cua_area = rd_f32(lib, 0x253388);
    k.res_c0 = rd_f32(lib, 0x2537d8);   // residual 0x128dbec
    k.res_c1 = rd_f32(lib, 0x25379c);
    k.res_c2 = rd_f32(lib, 0x253404);
    k.res_c3 = rd_f32(lib, 0x253820);
    k.res_half = fmov_f32(lib, 0x128dc60);   // fmov s17, #0.5
    k.res_c4 = rd_f32(lib, 0x253608);
    k.res_c5 = rd_f32(lib, 0x253178);
    k.res_c6 = rd_f32(lib, 0x2537a0);
    k.res_c7 = rd_f32(lib, 0x2538a8);
    k.res_s0 = rd_f32(lib, 0x253500);
    k.res_s1 = rd_f32(lib, 0x253824);
    if (std::isnan(k.t2a_res_amp) || std::isnan(k.res_half) || std::isnan(k.cmp_13)) return false;
    if (!decode_bin_weights(lib, k.bin_w[0], k.bin_w[1])) return false;
    for (int m = 0; m < 2; ++m) {   // 0x128ed5c: double sums of the weights, float reciprocal
        double s = 0.0;
        for (int i = 0; i < 36; ++i) s = s + (double)k.bin_w[m][i];
        k.inv_wsum[m] = (float)(1.0 / s);
    }
    // similarity offset flag (absl flag, default made by 0x128db10: new float(MOVZ #0x3f800000)); static
    // 0x24cd278 = 40 / flag, 0x24cd268 = 1 / that
    uint32_t flag_bits;
    if (!orr_imm32(lib.insn(0x128db1c), &flag_bits)) return false;   // orr w8, wzr, #0x3f800000
    const float flag = bits2f(flag_bits);
    const float d = k.cmp_40 / flag;
    k.cmp_k = 1.0f / d;
    return true;
}
}  // namespace

const Consts* consts(const Lib& lib) {
    static std::mutex mu;
    static const Lib* owner = nullptr;
    static std::unique_ptr<Consts> k;
    std::lock_guard<std::mutex> g(mu);
    if (owner != &lib || !k) {
        auto n = std::make_unique<Consts>();
        if (!load_consts(lib, *n)) return nullptr;
        k = std::move(n);
        owner = &lib;
    }
    return k.get();
}

// RCam's fast natural log of an integer sample value f = (float)v + 10 (scalar and NEON versions are identical)
float fast_log(const Consts& k, float f) {
    const uint32_t b = f2bits(f);
    const float m = bits2f((b & 0x807fffffu) | 0x3f800000u);
    const int32_t e = (int32_t)((b >> 23) & 0xffu) - 0x80;
    float t = m * k.lg_c0;
    t = k.lg_c1 - t;
    t = t * m;
    t = t + k.lg_c2;
    t = t * m;
    t = t + k.lg_c3;
    t = t * m;
    t = t + k.lg_c4;
    t = t + (float)e;
    return t * k.ln2;
}

// ---------------------------------------------------------------------------------------------------------------
// AeTraining ctor 0x128ddc8: FileToc entry 0x238b498 (returned by 0x1290630): +0x08 data (R_AARCH64_RELATIVE),
// +0x10 size.  Blob: 'RCAM', version, mode count 2, per mode {u32 n <= 0x8000, u32 has_tags, n x 0x5c exemplars,
// [n x 0x8c tags]}, 'DONE'.
bool training_load(const Lib& lib, Training* out) {
    *out = Training();
    const uint64_t entry = 0x238b498;
    const uint64_t data = lib.reloc_ptr(entry + 8);
    const uint64_t size = lib.at<uint64_t>(entry + 0x10);
    if (data == 0 || (data & 3) != 0 || data + size > lib.size() || size < 12) return false;
    const uint64_t end = data + size;
    if (lib.at<uint32_t>(data) != 0x4d414347u) return false;   // 'RCAM'
    out->version = lib.at<uint32_t>(data + 4);
    if (lib.at<uint32_t>(data + 8) != 2) return false;
    uint64_t p = data + 12;
    for (int m = 0; m < 2; ++m) {
        if (p + 8 > end) return false;
        const uint32_t n = lib.at<uint32_t>(p), has_tags = lib.at<uint32_t>(p + 4);
        p += 8;
        if (n > 0x8000 || p + (uint64_t)n * 0x5c > end) return false;
        out->mode[m].count = (int)n;
        out->mode[m].inst = lib.image() + p;
        p += (uint64_t)n * 0x5c;
        if (has_tags) {
            if (p + (uint64_t)n * 0x8c > end) return false;
            out->mode[m].tags = lib.image() + p;
            p += (uint64_t)n * 0x8c;
        }
    }
    if (p + 4 > end || lib.at<uint32_t>(p) != 0x454e4f44u) return false;   // 'DONE'
    return true;
}

Feature training_feature(const TrainingMode& m, int i) {
    Feature f;
    std::memcpy(&f, m.inst + (size_t)i * 0x5c, sizeof f);
    return f;
}

// ---------------------------------------------------------------------------------------------------------------
// Weight map (0x12685ec): vignette 0x128fa24, crop re-normalisation 0x128f42c / 0x128f2b8, touch 0x1290184,
// normalisation 0x12905a0.  Map: 2 channels interleaved (x stride 2, y stride 2w).
void wm_vignette(const Consts& K, int w, int h, const float prm[6], float* map) {
    std::fill(map, map + (size_t)2 * w * h, 0.0f);
    if (!(K.wm_flat <= std::fabs(prm[2] - prm[3]))) {
        for (int y = 0; y < h; ++y)
            for (int x = 0; x < w; ++x) map[2 * ((size_t)y * w + x)] = 1.0f;
        return;
    }
    if (h <= 0 || w <= 0) return;
    const float cx = (float)w * 0.5f + -0.5f, cy = (float)h * 0.5f + -0.5f;
    const float fy = (1.0f / ((float)h * 0.5f)) * prm[5];
    const float fx = (1.0f / ((float)w * 0.5f)) * prm[4];
    const float dy0 = (0.0f - cy) * fy, dx0 = (0.0f - cx) * fx;
    const float R = std::sqrt(dy0 * dy0 + dx0 * dx0);
    for (int y = 0; y < h; ++y) {
        const float dy = fy * ((float)y - cy);
        for (int x = 0; x < w; ++x) {
            const float dx = fx * ((float)x - cx);
            const float r2 = dy * dy + dx * dx;
            const float t = (1.0f / (R * R)) * r2;
            float v;
            if (prm[0] * prm[0] <= t) {
                if (t <= prm[1] * prm[1]) {
                    const float u = (1.0f / (prm[1] - prm[0])) * ((1.0f / R) * std::sqrt(r2) - prm[0]);
                    v = prm[2] + u * (prm[3] - prm[2]);
                } else {
                    v = prm[3];
                }
            } else {
                v = prm[2];
            }
            map[2 * ((size_t)y * w + x)] = v;
        }
    }
}

void wm_touch(float scale, int w, int h, const TouchRegion* rg, size_t n, float* map) {
    if (n == 0) return;
    const float s = a_fmax(scale, 0.0f);
    if (s == 0.0f) return;
    std::vector<float> acc((size_t)w * h, 0.0f);
    const float fw = (float)w, fh = (float)h;
    for (size_t i = 0; i < n; ++i) {
        float x0 = rg[i].x0, x1 = rg[i].x1, y0 = rg[i].y0, y1 = rg[i].y1;
        if (s != 1.0f) {
            const float hx = ((x1 - x0) * s) * 0.5f, hy = ((y1 - y0) * s) * 0.5f;
            const float cxm = (x0 + x1) * 0.5f, cym = (y0 + y1) * 0.5f;
            x0 = fmaxnm(fminnm(cxm - hx, 1.0f), 0.0f);
            x1 = fmaxnm(fminnm(cxm + hx, 1.0f), 0.0f);
            y0 = fmaxnm(fminnm(cym - hy, 1.0f), 0.0f);
            y1 = fmaxnm(fminnm(cym + hy, 1.0f), 0.0f);
        }
        const float wt = rg[i].weight;
        if (!(wt > 0.0f)) continue;
        int ix0 = std::min(round_away(x0 * fw), w - 1);
        int iy0 = std::max(std::min(round_away(y0 * fh), h - 1), 0);
        int ix1 = std::min(round_away(x1 * fw), w - 1);
        int iy1 = std::max(std::min(round_away(y1 * fh), h - 1), 0);
        if (iy0 > iy1) continue;
        ix0 = std::max(ix0, 0);
        ix1 = std::max(ix1, 0);
        if (ix0 > ix1) continue;
        for (int y = iy0; y <= iy1; ++y)
            for (int x = ix0; x <= ix1; ++x) acc[(size_t)y * w + x] = wt + acc[(size_t)y * w + x];
    }
    for (int y = 0; y < h; ++y)
        for (int x = 0; x < w; ++x) {
            float& m = map[2 * ((size_t)y * w + x)];
            m = acc[(size_t)y * w + x] * m;
        }
}

bool weight_map(const Lib& lib, int which, int w, int h, const CuaParams& p, std::vector<float>* out) {
    const Consts* K = consts(lib);
    if (!K || which < 0 || which > 1 || w < 0 || h < 0) return false;
    if (p.num_faces != 0) return false;   // face weights (0x128fcd4 / 0x128f2b8) are not ported
    out->assign((size_t)2 * w * h, 0.0f);
    float* map = out->data();
    const float prm[6] = {K->wm_r0[which], K->wm_r1[which], K->wm_in[which], K->wm_out[which], 1.0f, 1.0f};
    wm_vignette(*K, w, h, prm, map);
    std::vector<TouchRegion> touch = p.touch;
    if (p.crop_enabled) {   // 0x128f42c: re-normalise the touch rectangles to the crop
        const float c0 = p.crop[0], c1 = p.crop[1], c2 = p.crop[2], c3 = p.crop[3];
        const float sx = 1.0f / (c1 - c0), sy = 1.0f / (c3 - c2);
        for (auto& r : touch) {
            r.x0 = sx * (r.x0 - c0);
            r.x1 = sx * (r.x1 - c0);
            r.y0 = sy * (r.y0 - c2);
            r.y1 = sy * (r.y1 - c2);
        }
    }
    if (!touch.empty()) wm_touch(1.0f, w, h, touch.data(), touch.size(), map);
    float mx = 0.0f;
    for (int y = 0; y < h; ++y)
        for (int x = 0; x < w; ++x) {
            const float v = map[2 * ((size_t)y * w + x)];
            if (!(v <= mx)) mx = v;
        }
    if (K->wm_maxcap < mx) mx = K->wm_maxcap;
    if (0.0f < mx) {
        const float s = 1.0f / mx;
        for (int y = 0; y < h; ++y)
            for (int x = 0; x < w; ++x) {
                float& v = map[2 * ((size_t)y * w + x)];
                const float t = v * s;
                v = (1.0f <= t) ? 1.0f : t;
            }
    }
    return true;
}

// ---------------------------------------------------------------------------------------------------------------
// 0x126a750 (third argument 1): views 2 / 3 blended by the mask
void blend_views(const SplitHdr& s, std::vector<uint16_t>* rgb) {
    const int w = s.w, h = s.h;
    rgb->assign((size_t)3 * w * h, 0);
    for (int y = 0; y < h; ++y)
        for (int x = 0; x < w; ++x) {
            const size_t o = (size_t)y * w + x;
            const uint32_t m = s.mask[o];
            for (int c = 0; c < 3; ++c)
                (*rgb)[o * 3 + c] =
                    (uint16_t)(((256u - m) * s.view[3][o * 3 + c] + m * s.view[2][o * 3 + c] + 0x80u) >> 8);
        }
}

// 0x18acd4c (radius 1): horizontal then vertical running box sum, window clipped at the borders, (sum + d/2) / d
void box_blur(uint16_t* img, int w, int h, int c, int r) {
    const int d = 2 * r + 1;
    std::vector<uint16_t> tmp((size_t)w * h * c, 0);
    auto rnd = [](int32_t s, int32_t n) -> uint16_t { return n != 0 ? (uint16_t)((s + n / 2) / n) : 0; };
    if (d <= w && h > 0) {
        for (int y = 0; y < h; ++y)
            for (int ch = 0; ch < c; ++ch) {
                const uint16_t* src = img + (size_t)y * w * c + ch;
                uint16_t* dst = tmp.data() + (size_t)y * w * c + ch;
                int32_t sum = 0;
                for (int k = 0; k < r; ++k) sum += src[(size_t)k * c];
                for (int x = 0; x <= r; ++x) {
                    sum += src[(size_t)(x + r) * c];
                    dst[(size_t)x * c] = rnd(sum, r + 1 + x);
                }
                for (int x = r + 1; x < w - r; ++x) {
                    sum += (int32_t)src[(size_t)(x + r) * c] - (int32_t)src[(size_t)(x - r - 1) * c];
                    dst[(size_t)x * c] = rnd(sum, d);
                }
                for (int x = std::max(w - r, r + 1); x < w; ++x) {
                    sum -= src[(size_t)(x - r - 1) * c];
                    dst[(size_t)x * c] = rnd(sum, w - (x - r));
                }
            }
    }
    if (d <= h && w > 0) {
        const size_t row = (size_t)w * c;
        for (int x = 0; x < w; ++x)
            for (int ch = 0; ch < c; ++ch) {
                const uint16_t* src = tmp.data() + (size_t)x * c + ch;
                uint16_t* dst = img + (size_t)x * c + ch;
                int32_t sum = 0;
                for (int k = 0; k < r; ++k) sum += src[(size_t)k * row];
                for (int y = 0; y <= r; ++y) {
                    sum += src[(size_t)(y + r) * row];
                    dst[(size_t)y * row] = rnd(sum, r + 1 + y);
                }
                for (int y = r + 1; y < h - r; ++y) {
                    sum += (int32_t)src[(size_t)(y + r) * row] - (int32_t)src[(size_t)(y - r - 1) * row];
                    dst[(size_t)y * row] = rnd(sum, d);
                }
                for (int y = std::max(h - r, r + 1); y < h; ++y) {
                    sum -= src[(size_t)(y - r - 1) * row];
                    dst[(size_t)y * row] = rnd(sum, h - (y - r));
                }
            }
    }
}

// 0x126be60
void bin_hist(float lo, float hi, const float* v, const float* wt, size_t count, int nbins, Hist* out) {
    out->assign((size_t)std::max(nbins, 0), std::make_pair(0.0f, 0.0f));
    float scale = 0.0f;
    if (hi != lo) scale = (float)nbins / (hi - lo);
    for (size_t i = 0; i < count; ++i) {
        int b = fcvtzs(scale * (v[i] - lo));
        b = std::max(std::min(b, nbins - 1), 0);
        auto& e = (*out)[(size_t)b];
        e.first = v[i] * wt[i] + e.first;
        e.second = wt[i] + e.second;
    }
    size_t k = 0;
    for (int i = 0; i < nbins; ++i) {
        const auto e = (*out)[(size_t)i];
        if (0.0f < e.second) (*out)[k++] = std::make_pair(e.first / e.second, e.second);
    }
    out->resize(k);
}

// 0x126c00c: two samples per pixel (view +0xa0 weight w*m, view +0xf0 weight w*(255-m)), log(max channel + 10)
// and log(luma + 10), 256-bin histograms over their own ranges.
void log_hist_samples(const Consts& K, const SplitHdr& s, const float* wmap, Hist* hmax, Hist* hlum) {
    const int w = s.w, h = s.h;
    const size_t n = (size_t)2 * std::max(w * h, 0);
    std::vector<float> lmax(n, 0.0f), llum(n, 0.0f), wt(n, 0.0f);
    float mn_m = K.log_min0, mx_m = K.log_max0, mn_l = K.log_min0, mx_l = K.log_max0;
    for (int y = 0; y < h; ++y)
        for (int x = 0; x < w; ++x) {
            const size_t o = (size_t)y * w + x;
            const size_t i = 2 * o;
            const float wv = wmap[2 * o];
            const uint32_t m = s.mask[o];
            for (int v = 0; v < 2; ++v) {
                const uint16_t* px = &s.view[2 + v][o * 3];
                const uint32_t r = px[0], g = px[1], b = px[2];
                const float a = fast_log(K, (float)max3(r, g, b) + 10.0f);
                const float l = fast_log(K, (float)luma8(r, g, b) + 10.0f);
                lmax[i + v] = a;
                llum[i + v] = l;
                wt[i + v] = wv * (float)(v == 0 ? m : (m ^ 0xffu));
                if (a < mn_m) mn_m = a;
                if (mx_m < a) mx_m = a;
                if (l < mn_l) mn_l = l;
                if (mx_l < l) mx_l = l;
            }
        }
    bin_hist(mn_m, mx_m, lmax.data(), wt.data(), n, 256, hmax);
    bin_hist(mn_l, mx_l, llum.data(), wt.data(), n, 256, hlum);
}

// 0x12697b4 HdrImageToWeightedAeSamples
bool weighted_samples(const Lib& lib, float tet_scale, const SplitHdr& s, const float* wmap, Hist H[4],
                      float* mean_log, float* log_brightness) {
    const Consts* K = consts(lib);
    if (!K) return false;
    const int w = s.w, h = s.h;
    log_hist_samples(*K, s, wmap, &H[0], &H[1]);
    std::vector<uint16_t> img;
    blend_views(s, &img);
    if (w >= 3 && h >= 3) box_blur(img.data(), w, h, 3, 1);   // else RCam logs "Skipping blur"
    const size_t n = (size_t)std::max(w * h, 0);
    std::vector<float> lmax(n, 0.0f), llum(n, 0.0f), wt(n, 0.0f);
    float mn_m = K->log_min0, mn_l = K->log_min0, mx_m = K->log_max0, mx_l = K->log_max0;
    for (int y = 0; y < h; ++y)
        for (int x = 0; x < w; ++x) {
            const size_t i = (size_t)y * w + x;
            const uint16_t* px = &img[i * 3];
            const float a = fast_log(*K, (float)max3(px[0], px[1], px[2]) + 10.0f);
            const float l = fast_log(*K, (float)luma8(px[0], px[1], px[2]) + 10.0f);
            if (a < mn_m) mn_m = a;
            if (mx_m < a) mx_m = a;
            if (l < mn_l) mn_l = l;
            if (mx_l < l) mx_l = l;
            lmax[i] = a;
            llum[i] = l;
            wt[i] = wmap[2 * i];
        }
    bin_hist(mn_m, mx_m, lmax.data(), wt.data(), n, 256, &H[2]);
    bin_hist(mn_l, mx_l, llum.data(), wt.data(), n, 256, &H[3]);
    float mean = 0.0f;
    if (!H[0].empty()) {
        float sw = 0.0f, sv = 0.0f;
        for (auto& e : H[0]) {
            sw = sw + e.second;
            sv = sv + e.first * e.second;
        }
        if (sw <= K->k0_1) sw = K->k0_1;
        mean = sv / sw;
    }
    for (int k = 0; k < 4; ++k)
        for (auto& e : H[k]) e.first = e.first - mean;
    *mean_log = mean;
    float den = s.tet * K->eps;
    den = den * K->k32767;
    den = (tet_scale / K->k14_6) * den;
    const float e = m_expf(mean) + -10.0f;
    *log_brightness = logf_(e / den + K->k1e4);
    return true;
}

// 0x1269fdc: quantile features of the four histograms -> hist[36]
void hist_features(const Lib& lib, const Hist H[4], int16_t hist[36]) {
    const Consts* K = consts(lib);
    if (!K) return;
    for (int hh = 0; hh < 4; ++hh) {
        const int n = K->hist_n[hh];
        int16_t* out = hist + K->hist_off[hh];
        const auto& v = H[hh];
        float total = 0.0f;
        for (auto& e : v) total = total + e.second;
        const int nlow = (n * 12) / 16;
        std::vector<float> frac((size_t)n + 1, 0.0f);
        const float base = 1.0f / ((float)(n - nlow) * K->q_tail + (float)nlow);
        for (int i = 0; i < nlow; ++i) frac[(size_t)i] = base;
        for (int i = nlow; i < n; ++i) frac[(size_t)i] = base * K->q_tail;
        frac[(size_t)n] = 0.0f;
        float cap = total * frac[0];
        float inv = 1.0f / cap;
        float acc = 0.0f;
        int i = 0;
        bool done = false;
        for (size_t e = 0; e < v.size() && !done; ++e) {
            const float val = v[e].first;
            float wt = v[e].second;
            while (i < n && cap < wt) {
                acc = acc + val * cap;
                out[i] = (int16_t)fcvtzs(acc * (inv * K->q_scale));
                if (i == n - 1) { i = n; break; }
                wt = wt - cap;
                cap = total * frac[(size_t)i + 1];
                inv = 1.0f / cap;
                acc = 0.0f;
                ++i;
                if (!(cap < wt)) break;
            }
            if (i == n) { done = true; break; }
            cap = cap - wt;
            acc = val * wt + acc;
        }
        if (!done && i != n) out[i] = (int16_t)fcvtzs((inv * K->q_scale) * acc);
    }
}

// ---------------------------------------------------------------------------------------------------------------
// 0x128e368 CompareAeHistograms
float compare_histograms(const Lib& lib, const Feature& a, const Feature& b, int which) {
    const Consts* K = consts(lib);
    if (!K) return 0.0f;
    const int wi = which & 1;
    if (K->lb_window[wi] < std::fabs(a.log_brightness - b.log_brightness)) return 0.0f;
    float clip;
    const float ca = a.fraction_clipped, cb = b.fraction_clipped;
    if (ca < 0.0f || 1.0f < ca) clip = 0.0f;      // "Missing 'fraction_pixels_clipped'"
    else {
        clip = (cb <= ca) ? ca : cb;
        if (cb < 0.0f || 1.0f < cb) clip = 0.0f;
    }
    const float t = (1.0f - clip) * K->cmp_13;
    int n = round_away(t);
    if (n < 2) n = 1;
    int32_t off = 0;
    if (which == 0) {
        const float f = K->cmp_off_k[wi] * (float)(n + 1);
        int m = round_away(f);
        if (12 < m) m = 13;
        off = -(int32_t)(int16_t)(uint16_t)((uint16_t)a.hist[m] - (uint16_t)b.hist[m]);
    }
    const uint16_t* W = K->bin_w[which != 0 ? 1 : 0];
    auto term = [&](int k) -> uint32_t {
        const int32_t d = (int32_t)a.hist[k] - (int32_t)b.hist[k] + off;
        const uint32_t ad = d < 0 ? (uint32_t)(-(int64_t)d) : (uint32_t)d;
        return ad & 0xffffu;
    };
    float dist;
    if (12 < n) {
        uint32_t s = 0;
        for (int k = 0; k < 36; ++k) s += term(k) * (uint32_t)W[k];
        dist = K->inv_wsum[which != 0 ? 1 : 0] * (float)s;
    } else {
        uint32_t s = 0, cnt = 0;
        auto range = [&](int lo, int hi_incl) {
            for (int k = lo; k <= hi_incl; ++k) {
                s += term(k) * (uint32_t)W[k];
                cnt += W[k];
            }
        };
        range(0, n);
        range(14, 14 + (int)(((uint32_t)n * 11u) / 14u));
        range(25, 25 + (n >> 1));
        if (-4 < n) range(32, 32 + (int)((((uint32_t)n & 0x3fffffffu) << 1) / 7u));
        dist = (cnt == 0) ? 0.0f : (1.0f / (float)cnt) * (float)s;
    }
    float sim = 1.0f / (dist * K->cmp_dist_k + K->cmp_k);
    if (a.flag != b.flag) sim = sim * K->cmp_flag_k[wi];
    return sim;
}

// 0x128dbec: long-exposure histogram residual (blurred-image max-channel quantiles vs interpolated raw ones)
float long_residual(const Lib& lib, const Feature& f) {
    const Consts* K = consts(lib);
    if (!K) return 0.0f;
    auto H = [&](int k) { return (float)(int32_t)f.hist[k]; };
    auto Q = [&](float v) { return (float)fcvtzs(v); };
    const float t0 = std::fabs(H(25) - H(0));
    const float t1 = std::fabs(H(26) - Q(H(2) * K->res_c0 + H(3) * K->res_c1));
    const float t2 = std::fabs(H(27) - Q(H(4) * K->res_c2 + H(5) * K->res_c3));
    const float t3 = std::fabs(H(28) - Q(H(6) * K->res_half + H(7) * K->res_half));
    const float t4 = std::fabs(H(29) - Q(H(8) * K->res_c4 + H(9) * K->res_c5));
    const float t5 = std::fabs(H(30) - Q(H(10) * K->res_c6 + H(11) * K->res_c7));
    const float t6 = std::fabs(H(31) - H(13));
    float s = t0 + t1;
    s = s + t2;
    s = s + t3;
    s = s + t4;
    s = s + t5;
    s = s + t6;
    return (s * K->res_s0) * K->res_s1;
}

// ---------------------------------------------------------------------------------------------------------------
// 0x126b804 TetToAvgLdrValue(s0 tet, s1 log_brightness, s2 residual, x0 split, w1 purpose, w2 which, x3 scratch,
// x4 weight map, x5 saturation)
float tet_to_avg_ldr(const Lib& lib, const SplitHdr& s, int purpose, int which, const float* wmap,
                     const float saturation[2], float tet, float log_brightness, float resid) {
    const Consts* K = consts(lib);
    if (!K) return 0.0f;
    const int w = s.w, h = s.h;
    const bool flip = which == 1;
    std::vector<uint8_t> out((size_t)3 * std::max(w * h, 0), 0);
    float sw = 0.0f, sv = 0.0f;
    const float ch1k = K->t2a_ch1[which & 1];
    const ExposeHqCurves* curves = exposehq_cached_curves(lib);
    for (int it = 0; it < 2; ++it) {
        expose_hq(lib, tet / s.tet, s.view[it].data(), w, h, (ptrdiff_t)3 * w, 0x7fff, s.awb_gains, s.awb_ccm,
                  saturation, out.data(), (ptrdiff_t)3 * w, curves);
        if (purpose != 0 && purpose != 1) continue;   // "Unknown TValuePurpose."
        for (int y = 0; y < h; ++y)
            for (int x = 0; x < w; ++x) {
                const size_t o = (size_t)y * w + x;
                const uint8_t* px = &out[o * 3];
                const uint32_t R = px[0], G = px[1], B = px[2];
                const float m = (float)s.mask[o];
                const float wv = wmap[2 * o];
                const float wgt = (it == 1) ? wv * (m * K->t2a_m1 + 1.0f) : wv * (m * K->t2a_m0);
                const uint32_t mx = max3(R, G, B);
                if (purpose == 0) {
                    const uint32_t mxRB = R < B ? B : R;
                    const uint32_t mx2RG = (2 * R) < G ? G : 2 * R;
                    int32_t gpos = (int32_t)(G - mxRB);
                    int32_t bpos = (int32_t)(B - mx2RG);
                    gpos = gpos < 0 ? 0 : gpos;
                    bpos = bpos < 0 ? 0 : bpos;
                    const int32_t q = bpos * -100 + gpos * 120;
                    float v = (float)q * K->t2a_hue + (float)mx;
                    v = v - wmap[2 * o + 1] * ch1k;
                    v = fmaxnm(fminnm(v, K->t2a_255), 0.0f);
                    if (flip) v = K->t2a_255 - v;
                    const float sq = v * v;
                    sw = sw + wgt;
                    sv = sv + wgt * sq;
                } else {
                    const float wq = (mx == 255) ? wgt * K->eps : wgt;
                    sw = sw + wq;
                    sv = sv + wq * (float)mx;
                }
            }
    }
    float r = sv / fmaxnm(sw, 1.0f);
    if (purpose != 0) return r;
    r = std::sqrt(r);
    const float res = flip ? K->t2a_255 - r : r;   // ("T value out of range" logged outside [lo, hi])
    float lb = a_fmin(log_brightness, 0.0f);
    lb = lb * (float)(-K->t2a_logb_k[which & 1]);
    if (which == 1) {
        float c = fminnm(resid * K->t2a_res_k, 1.0f);
        c = fmaxnm(c, 0.0f);
        lb = ((c + c) + -1.0f) * K->t2a_res_amp + lb;
    }
    return fmaxnm(fminnm(res + lb, K->t2a_255), 0.0f);
}

// 0x1268974 AvgLdrValueToTet: bisection in log TET between the device TET limits
float avg_ldr_to_tet(const Lib& lib, float T, float log_brightness, float resid, int which, const SplitHdr& s,
                     const float* wmap, const float sat[2], const float tet_range[2], bool fine) {
    const Consts* K = consts(lib);
    if (!K) return 0.0f;
    const float target = fminnm(T, K->a2t_maxT);
    float lo_tet = tet_range[0], hi_tet = tet_range[1];
    float lo_ldr = tet_to_avg_ldr(lib, s, 0, which, wmap, sat, lo_tet, log_brightness, resid);
    float hi_ldr = tet_to_avg_ldr(lib, s, 0, which, wmap, sat, hi_tet, log_brightness, resid);
    if (!(lo_ldr <= target)) return lo_tet;
    if (!(target <= hi_ldr)) return hi_tet;
    const float tol = fine ? K->a2t_off : 0.5f;
    const int iters = fine ? 36 : 32;
    float log_lo = logf_(lo_tet), log_hi = logf_(hi_tet);
    float frac = (target - lo_ldr) / (hi_ldr - lo_ldr);
    int it = 0;
    do {
        float f = frac * K->a2t_scale;
        f = f + K->a2t_off;
        const float lt = log_hi * f + log_lo * (1.0f - f);
        const float tet = m_expf(lt);
        const float ldr = tet_to_avg_ldr(lib, s, 0, which, wmap, sat, tet, log_brightness, resid);
        if (std::fabs(ldr - target) < tol) return tet;
        if (ldr <= target) {
            lo_ldr = ldr;
            log_lo = lt;
            lo_tet = tet;
        } else {
            hi_ldr = ldr;
            log_hi = lt;
            hi_tet = tet;
        }
        ++it;
        frac = (target - lo_ldr) / (hi_ldr - lo_ldr);
    } while (it < iters);
    // "AvgLdrValueToTet failed to converge"
    return m_expf(log_hi * frac + log_lo * (1.0f - frac));
}

// ---------------------------------------------------------------------------------------------------------------
// 0x1268f48 RunAe (one exposure; which 0 = short, 1 = long)
bool run_ae(const Lib& lib, int which, const SplitHdr& s, const float* wmap, const CuaParams& p,
            const TrainingMode& M, RunResult* res, Feature* feat_out) {
    const Consts* K = consts(lib);
    if (!K) return false;
    const int wi = which & 1;
    res->tet = K->run_init[0];
    res->T = K->run_init[1];
    res->max_sim = K->run_init[2];
    res->log_brightness = K->run_init[3];
    res->resid = -1.0f;
    Feature f;
    std::memset(&f, 0, sizeof f);
    f.T = K->feat_init[0];
    f.log_brightness = K->feat_init[1];
    f.mean_log = K->feat_init[2];
    f.fraction_clipped = K->feat_init[3];
    Hist H[4];
    if (!weighted_samples(lib, p.tet_scale, s, wmap, H, &f.mean_log, &f.log_brightness)) return false;
    hist_features(lib, H, f.hist);
    f.flag = s.has_faces ? 1 : 0;
    f.fraction_clipped = s.fraction_pixels_clipped;
    if (feat_out) *feat_out = f;
    res->log_brightness = f.log_brightness;
    float T;
    if (M.count == 0) {
        T = K->run_default_T;   // "No AE training examples; using default T value"
    } else {
        const float a = K->run_a[which == 0 ? 1 : 0], b = K->run_b[which == 0 ? 1 : 0];
        const float win = K->lb_window[wi];
        const float lo_key = f.log_brightness - win, hi_key = win + f.log_brightness;
        auto lb_of = [&](int i) { float v; std::memcpy(&v, M.inst + (size_t)i * 0x5c + 4, 4); return v; };
        int lo = 0, n = M.count;
        while (n != 0) {   // lower bound: first i with !(inst[i].lb < lo_key)
            const int half = n >> 1;
            if (lo_key <= lb_of(lo + half)) {
                n = half;
            } else {
                lo = lo + half + 1;
                n = n - half - 1;
            }
        }
        int hi = 0;
        n = M.count;
        while (n != 0) {   // upper bound: first i with hi_key < inst[i].lb
            const int half = n >> 1;
            if (lb_of(hi + half) <= hi_key) {
                hi = hi + half + 1;
                n = n - half - 1;
            } else {
                n = half;
            }
        }
        const float rel = K->run_rel_thr[wi];
        float best = 0.0f;
        std::vector<std::pair<int, float>> kept;
        for (int i = lo; i < hi; ++i) {
            if (M.tags) {
                int32_t tag;
                std::memcpy(&tag, M.tags + (size_t)i * 0x8c + 0x80, 4);
                if (tag == 0) continue;
            }
            const Feature e = training_feature(M, i);
            const float sim = compare_histograms(lib, f, e, which);
            if (best < sim) best = sim;
            if (!p.keep_all_matches && sim < best * rel) continue;
            kept.emplace_back(i, sim);
        }
        res->max_sim = best;
        if (best == 0.0f) {
            T = K->run_default_T;   // "No similar examples"
        } else {
            float sw = 0.0f, st = 0.0f;
            const float ainv = a * (1.0f / (best + K->eps));
            const float thr = best * rel;
            for (auto& e : kept) {
                if (e.second < thr) continue;
                float wv = fmaxnm(b + ainv * e.second, 0.0f);
                wv = wv * wv;
                sw = sw + wv;
                const Feature x = training_feature(M, e.first);
                st = st + wv * x.T;
            }
            T = st * (1.0f / fmaxnm(sw, K->eps));
        }
        // (with keep_all_matches RCam then zeroes the 8 best similarities in its local list: no effect on outputs)
    }
    const float resid = (which == 1) ? long_residual(lib, f) : -1.0f;
    const float rng[2] = {p.device_min_tet, p.device_max_tet};
    res->tet = avg_ldr_to_tet(lib, T, f.log_brightness, resid, which, s, wmap, p.saturation, rng, p.fine_convergence);
    res->T = T;
    res->resid = resid;
    return true;
}

// ---------------------------------------------------------------------------------------------------------------
// 0x1266098 ComputeUnconstrainedAe (+ RunDualAe 0x1268d68: the two RunAe are independent)
bool compute_unconstrained(const Lib& lib, const CuaParams& p, const SplitHdr& s, const Training& tr,
                           Unconstrained* out) {
    const Consts* K = consts(lib);
    if (!K) return false;
    *out = Unconstrained();
    if (p.num_metering_frames <= 0) return false;              // "At least one metering frame is required"
    if (!(p.device_min_tet <= p.device_max_tet)) return false;  // "TET range for device [..] is inverted."
    out->num_faces = p.num_faces;
    CuaParams q = p;
    const float sc = p.touch_weight_scale;
    if (0.0f <= sc && sc != 1.0f)
        for (auto& r : q.touch)
            if ((r.x1 - r.x0) * (r.y1 - r.y0) < K->cua_area) r.weight = r.weight * sc;
    const int w = s.w, h = s.h;
    out->wmap_w = w;
    out->wmap_h = h;
    for (int which = 0; which < 2; ++which)
        if (!weight_map(lib, which, w, h, q, &out->wmap[which])) return false;
    for (int which = 0; which < 2; ++which)
        if (!run_ae(lib, which, s, out->wmap[which].data(), q, tr.mode[which], &out->run[which], &out->feat[which]))
            return false;
    return true;
}

}  // namespace ae71
}  // namespace f71
