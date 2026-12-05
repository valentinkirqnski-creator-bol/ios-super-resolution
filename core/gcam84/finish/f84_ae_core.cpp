// GCam 8.4 AE core, our re-implementation (see f84_ae_internal.h): weight maps (0x2a660b4), weighted histograms
// (weighted_histogram.cc), HdrImageToWeightedAeSamples (0x2984584), histogram features (0x2984e28), the exemplar
// similarity (ae_exemplar.cc 0x2a63c7c) and its bin weights (static table built by 0x2a6458c), the AE training
// database (ae_training_database.cc 0x2a64d9c), the long-exposure residual 0x2a63acc, Blur3x3Halide (0x298c054).
#include "f84_ae_internal.h"
#include "f84_ae_core.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <map>
#include <memory>
#include <mutex>

namespace f84 {
namespace ae {

namespace {

float bits_f(uint32_t u) { float f; std::memcpy(&f, &u, 4); return f; }
uint32_t f_bits(float f) { uint32_t u; std::memcpy(&u, &f, 4); return u; }
int64_t fcvtas64(float v) {
    if (std::isnan(v)) return 0;
    const double d = (double)v;
    const double r = d >= 0 ? std::floor(d + 0.5) : -std::floor(-d + 0.5);
    if (r >= 9.2e18) return INT64_MAX;
    if (r <= -9.2e18) return INT64_MIN;
    return (int64_t)r;
}
int32_t fcvtzs32(float v) {
    if (std::isnan(v)) return 0;
    if (v >= 2147483648.0f) return INT32_MAX;
    if (v <= -2147483648.0f) return INT32_MIN;
    return (int32_t)v;
}
float movf(const Lib& lib, uint64_t movz, uint64_t movk) { return bits_f((uint32_t)lib.mov_seq({movz, movk})); }

// Mini interpreter for the straight-line constant setup of 0x2a6458c (MOVZ/MOVK/MOVN/ORR-imm into W, FMOV S<-W,
// FCVTAS X<-S, STRH W to the bss table, STR/STP/LDR/LDP of X spills).  Returns the two 28-entry u16 tables
// (0x6051aa8 short, 0x6051ae8 long).
bool decode_bin_weights(const Lib& lib, uint16_t w_short[28], uint16_t w_long[28]) {
    uint64_t X[32] = {0};
    uint32_t Sr[32] = {0};
    std::map<int64_t, uint64_t> stack;      // sp-relative 8-byte slots
    uint16_t mem[0x40] = {0};                // halfwords at 0x6051aa8 .. +0x80
    bool seen[0x40] = {false};
    const uint64_t base = 0x5f51aa8;   // bss tables (Ghidra 0x6051aa8)
    for (uint64_t pc = 0x2a6458c; pc < 0x2a64aac; pc += 4) {
        const uint32_t w = lib.insn(pc);
        if ((w & 0x7f800000u) == 0x52800000u) {                    // MOVZ W
            const int hw = (w >> 21) & 3;
            X[w & 31] = (uint64_t)(((w >> 5) & 0xffff) << (16 * hw)) & 0xffffffffu;
        } else if ((w & 0x7f800000u) == 0x12800000u) {             // MOVN W
            const int hw = (w >> 21) & 3;
            X[w & 31] = (~((uint64_t)((w >> 5) & 0xffff) << (16 * hw))) & 0xffffffffu;
        } else if ((w & 0x7f800000u) == 0x72800000u) {             // MOVK W
            const int hw = (w >> 21) & 3;
            uint64_t v = X[w & 31];
            v = (v & ~(0xffffull << (16 * hw))) | ((uint64_t)((w >> 5) & 0xffff) << (16 * hw));
            X[w & 31] = v & 0xffffffffu;
        } else if ((w & 0xfffffc00u) == 0x1e270000u) {             // FMOV Sd, Wn
            Sr[w & 31] = (uint32_t)X[(w >> 5) & 31];
        } else if ((w & 0xfffffc00u) == 0x9e240000u) {             // FCVTAS Xd, Sn
            X[w & 31] = (uint64_t)fcvtas64(bits_f(Sr[(w >> 5) & 31]));
        } else if ((w & 0xffc00000u) == 0x79000000u) {             // STRH Wt, [Xn, #imm]
            const int rn = (w >> 5) & 31;
            const uint64_t a = X[rn] + (((w >> 10) & 0xfff) << 1);
            if (a < base || a + 2 > base + 0x80) return false;
            mem[(a - base) / 2] = (uint16_t)X[w & 31];
            seen[(a - base) / 2] = true;
        } else if ((w & 0x9f000000u) == 0x90000000u) {             // ADRP
            int64_t imm = (int64_t)((((w >> 5) & 0x7ffff) << 2) | ((w >> 29) & 3));
            if (imm & (1 << 20)) imm -= (1 << 21);
            X[w & 31] = (pc & ~0xfffull) + (uint64_t)(imm << 12);
        } else if ((w & 0xffc00000u) == 0x91000000u) {             // ADD Xd, Xn, #imm
            const int rn = (w >> 5) & 31;
            if (rn != 31) X[w & 31] = X[rn] + ((w >> 10) & 0xfff);
        } else if ((w & 0xffc00000u) == 0xf9000000u) {             // STR Xt, [Xn, #imm]
            if (((w >> 5) & 31) == 31) stack[(int64_t)(((w >> 10) & 0xfff) << 3)] = X[w & 31];
        } else if ((w & 0xffc00000u) == 0xf9400000u) {             // LDR Xt, [Xn, #imm]
            if (((w >> 5) & 31) == 31) X[w & 31] = stack[(int64_t)(((w >> 10) & 0xfff) << 3)];
            else break;                                              // table reads start the summation loop
        } else if ((w & 0xffc00000u) == 0xa9000000u) {             // STP Xt1, Xt2, [Xn, #imm]
            if (((w >> 5) & 31) == 31) {
                int64_t imm = (int64_t)((w >> 15) & 0x7f);
                if (imm & 0x40) imm -= 0x80;
                stack[imm * 8] = X[w & 31];
                stack[imm * 8 + 8] = X[(w >> 10) & 31];
            }
        } else if ((w & 0xffc00000u) == 0xa9400000u) {             // LDP Xt1, Xt2, [Xn, #imm]
            if (((w >> 5) & 31) == 31) {
                int64_t imm = (int64_t)((w >> 15) & 0x7f);
                if (imm & 0x40) imm -= 0x80;
                X[w & 31] = stack[imm * 8];
                X[(w >> 10) & 31] = stack[imm * 8 + 8];
            }
        } else if ((w & 0x7f2003e0u) == 0x2a0003e0u) {             // MOV (ORR Rd, ZR, Rm)
            X[w & 31] = X[(w >> 16) & 31] & ((w >> 31) ? ~0ull : 0xffffffffull);
        } else if ((w & 0xff000000u) == 0x6d000000u || (w & 0xff800000u) == 0xfd000000u ||
                   (w & 0xffc00000u) == 0xd1000000u || (w & 0xff800000u) == 0x6d800000u) {
            // stp/str of d regs, sub sp: prologue
        }
    }
    for (int i = 0; i < 28; ++i) {
        if (!seen[i] || !seen[32 + i]) return false;
        w_short[i] = mem[i];
        w_long[i] = mem[32 + i];
    }
    return true;
}

}  // namespace

// ---------------------------------------------------------------------------------------------------------------
bool Consts::load(const Lib& lib) {
    // fast log polynomial (0x29848f0..0x2984924): ((((c1 - m c0) m + c2) m + c3) m + c4 + e) * ln2
    lg_c0 = -movf(lib, 0x29848f0, 0x2984910);          // -0.0832950324 stored negated
    lg_c1 = movf(lib, 0x29848f4, 0x2984914);
    lg_c2 = movf(lib, 0x29848f8, 0x2984918);
    lg_c3 = movf(lib, 0x29848fc, 0x298491c);
    lg_c4 = movf(lib, 0x2984900, 0x2984920);
    lg_ln2 = movf(lib, 0x2984904, 0x2984924);
    hist_lo = movf(lib, 0x29848bc, 0x29848c4);          // log range of the sample histograms
    hist_hi = movf(lib, 0x29848c0, 0x29848c8);
    min_wsum = movf(lib, 0x2984cc8, 0x2984ccc);          // 0.1
    k32767 = movf(lib, 0x2984d8c, 0x2984d90);
    k_neg_black = movf(lib, 0x2984d9c, 0x2984da0);       // -10/32767
    lb_milli = movf(lib, 0x2a65510, 0x2a65514);          // 0.001
    lb_scale_div = movf(lib, 0x2a65518, 0x2a6551c);      // 14.6
    lb_eps = movf(lib, 0x2a65530, 0x2a65538);            // 1e-4
    q_tail = movf(lib, 0x2984e50, 0x2984e68);            // 0.14 (top quarter weight of the quantile bins)
    // histogram feature layout (tables 0xaff560 counts / 0xaff554 offsets, via GOT 0x2ea18d8 / 0x2ea18e0)
    for (int i = 0; i < 3; ++i) {
        hist_n[i] = lib.at<int32_t>(lib.reloc_ptr(0x2ea18d8) + 4 * i);
        hist_off[i] = lib.at<int32_t>(lib.reloc_ptr(0x2ea18e0) + 4 * i);
        if (hist_n[i] < 1 || hist_off[i] < 0 || hist_off[i] + hist_n[i] > 28) return false;
    }
    // RunAe: relative-similarity threshold and log-brightness search window per exposure (0xaff56c / 0xaff574)
    for (int i = 0; i < 2; ++i) {
        run_rel_thr[i] = lib.at<float>(lib.reloc_ptr(0x2ea18c8) + 4 * i);
        run_lb_win[i] = lib.at<float>(lib.reloc_ptr(0x2ea18d0) + 4 * i);
    }
    // weight maps: {r0, r1, inner, outer} per exposure (0xb56748 / 0xb56750 / 0xb56758 / 0xb56760 via GOT)
    const uint64_t wm_got[4] = {0x2ea20a8, 0x2ea20b0, 0x2ea20b8, 0x2ea20c0};
    for (int k = 0; k < 4; ++k)
        for (int i = 0; i < 2; ++i) wm_prm[i][k] = lib.at<float>(lib.reloc_ptr(wm_got[k]) + 4 * i);
    wm_flat = movf(lib, 0x2a6698c, 0x2a66990);            // 0.01
    // exemplar bin weights (built by 0x2a6458c) and the reciprocal weight sums (double sum, float reciprocal)
    if (!decode_bin_weights(lib, bin_w[0], bin_w[1])) return false;
    for (int k = 0; k < 2; ++k) {
        double s = 0;
        for (int i = 0; i < 28; ++i) s += (double)bin_w[k][i];
        inv_wsum[k] = (float)(1.0 / s);
    }
    // long-exposure histogram residual 0x2a63acc
    res_c[0] = movf(lib, 0x2a63ad0, 0x2a63ad4);
    res_c[1] = movf(lib, 0x2a63aec, 0x2a63af0);
    res_c[2] = movf(lib, 0x2a63b08, 0x2a63b0c);
    res_c[3] = movf(lib, 0x2a63b28, 0x2a63b2c);
    res_c[4] = movf(lib, 0x2a63b34, 0x2a63b40);
    res_c[5] = movf(lib, 0x2a63b60, 0x2a63b64);
    res_c[6] = movf(lib, 0x2a63b90, 0x2a63b94);
    res_l[0] = lib.at<float>(0x3644a8);
    res_l[1] = lib.at<float>(0x3644ac);
    res_sixth = movf(lib, 0x2a63c48, 0x2a63c50);
    res_norm = movf(lib, 0x2a63c60, 0x2a63c68);
    return true;
}

const Consts* consts(const Lib& lib) {
    static std::mutex mu;
    static std::map<const Lib*, std::unique_ptr<Consts>> cache;
    std::lock_guard<std::mutex> g(mu);
    auto it = cache.find(&lib);
    if (it != cache.end()) return it->second.get();
    auto c = std::make_unique<Consts>();
    if (!c->load(lib)) return nullptr;
    const Consts* p = c.get();
    cache[&lib] = std::move(c);
    return p;
}

// ---------------------------------------------------------------------------------------------------------------
void WHist::init(float lo_, float hi_, int nbins) {
    lo = lo_;
    n = nbins;
    scale = lo_ < hi_ ? (float)nbins / (hi_ - lo_) : 0.0f;
    std::memset(bin, 0, sizeof(bin));
}
void WHist::add(float v, float w) {
    int b = fcvtzs32(scale * (v - lo));
    if (n <= b) b = n - 1;
    if (b < 0) b = 0;
    bin[b][0] = bin[b][0] + w * v;
    bin[b][1] = bin[b][1] + w;
}
void WHist::finalize() {
    int k = 0;
    for (int i = 0; i < n; ++i) {
        const float wv = bin[i][1];
        if (0.0f < wv) {
            bin[k][0] = bin[i][0] / wv;
            bin[k][1] = wv;
            ++k;
        }
    }
    n = k;
}

float fast_log_c(const Consts& K, float x) {
    const uint32_t b = f_bits(x);
    const float m = bits_f((b & 0x807fffffu) | 0x3f800000u);
    const int32_t e = (int32_t)((b >> 23) & 0xffu) - 0x80;
    float t = K.lg_c1 - m * K.lg_c0;
    t = t * m + K.lg_c2;
    t = t * m + K.lg_c3;
    t = t * m + K.lg_c4;
    t = t + (float)e;
    return t * K.lg_ln2;
}

// ---------------------------------------------------------------------------------------------------------------
bool weight_map(const Lib& lib, int which, int w, int h, std::vector<float>* out) {
    const Consts* K = consts(lib);
    if (!K || which < 0 || which > 1) return false;
    out->assign((size_t)2 * std::max(w, 0) * std::max(h, 0), 0.0f);
    float* map = out->data();
    const float p0 = K->wm_prm[which][0], p1 = K->wm_prm[which][1], p2 = K->wm_prm[which][2],
                p3 = K->wm_prm[which][3], p4 = 1.0f, p5 = 1.0f;
    if (K->wm_flat <= std::fabs(p2 - p3)) {
        const float cx = (float)w * 0.5f + -0.5f, cy = (float)h * 0.5f + -0.5f;
        const float fy = (1.0f / ((float)h * 0.5f)) * p5;
        const float fx = (1.0f / ((float)w * 0.5f)) * p4;
        const float dy0 = (0.0f - cy) * fy, dx0 = (0.0f - cx) * fx;
        const float R = std::sqrt(dy0 * dy0 + dx0 * dx0);
        for (int y = 0; y < h; ++y) {
            const float dy = fy * ((float)y - cy);
            for (int x = 0; x < w; ++x) {
                const float dx = fx * ((float)x - cx);
                const float r2 = dy * dy + dx * dx;
                const float t = (1.0f / (R * R)) * r2;
                float v;
                if (t < p0 * p0) v = p2;
                else if (t <= p1 * p1) v = p2 + (1.0f / (p1 - p0)) * ((1.0f / R) * std::sqrt(r2) - p0) * (p3 - p2);
                else v = p3;
                map[2 * ((size_t)y * w + x)] = v;
            }
        }
    } else {
        for (int y = 0; y < h; ++y)
            for (int x = 0; x < w; ++x) map[2 * ((size_t)y * w + x)] = 1.0f;
    }
    // (faces / touch regions: none in the oracle harness)
    float mx = 0.0f;
    for (int y = 0; y < h; ++y)
        for (int x = 0; x < w; ++x) {
            const float v = map[2 * ((size_t)y * w + x)];
            if (!(v <= mx)) mx = v;
        }
    if (250.0f < mx) mx = 250.0f;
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

void blur3x3_121(uint16_t* img, int w, int h) {
    std::vector<uint32_t> hs((size_t)w * h * 3);
    auto at = [&](int x, int y, int c) -> uint32_t {
        x = std::min(std::max(x, 0), w - 1);
        y = std::min(std::max(y, 0), h - 1);
        return img[((size_t)y * w + x) * 3 + c];
    };
    for (int y = 0; y < h; ++y)
        for (int x = 0; x < w; ++x)
            for (int c = 0; c < 3; ++c)
                hs[((size_t)y * w + x) * 3 + c] = at(x - 1, y, c) + 2 * at(x, y, c) + at(x + 1, y, c);
    std::vector<uint16_t> out((size_t)w * h * 3);
    for (int y = 0; y < h; ++y)
        for (int x = 0; x < w; ++x)
            for (int c = 0; c < 3; ++c) {
                auto H = [&](int yy) { yy = std::min(std::max(yy, 0), h - 1); return hs[((size_t)yy * w + x) * 3 + c]; };
                out[((size_t)y * w + x) * 3 + c] = (uint16_t)((H(y - 1) + 2 * H(y) + H(y + 1) + 8) >> 4);
            }
    std::memcpy(img, out.data(), out.size() * 2);
}

bool weighted_samples(const Lib& lib, float tet_scale, const SplitHdr& s, const float* wmap, WHist H[3],
                      float* mean_log, float* log_brightness) {
    const Consts* K = consts(lib);
    if (!K) return false;
    const int w = s.w, h = s.h;
    // 0x2988420: log(max + 10) / log(luma + 10) of views 2 (weight m) and 3 (weight 255 - m)
    H[0].init(K->hist_lo, K->hist_hi, 256);
    H[1].init(K->hist_lo, K->hist_hi, 256);
    for (int y = 0; y < h; ++y)
        for (int x = 0; x < w; ++x) {
            const float wv = wmap[2 * ((size_t)y * w + x)];
            const uint8_t m = s.mask[(size_t)y * w + x];
            for (int v = 0; v < 2; ++v) {
                const uint16_t* p = &s.view[2 + v][((size_t)y * w + x) * 3];
                const uint32_t r = p[0], g = p[1], b = p[2];
                uint32_t mx = g <= r ? r : g;
                mx = b <= mx ? mx : b;
                const uint32_t lum = ((r * 0x4d + g * 0x96 + b * 0x1d) >> 8) & 0xffffu;
                const float la = fast_log_c(*K, (float)mx + 10.0f);
                const float ll = fast_log_c(*K, (float)lum + 10.0f);
                const float wt = wv * (float)(v == 0 ? m : (uint8_t)~m);
                H[0].add(la, wt);
                H[1].add(ll, wt);
            }
        }
    H[0].finalize();
    H[1].finalize();
    // 0x2987264 (blend views 2/3 by the mask) + Blur3x3Halide, then log(max + 10) weighted by the map
    std::vector<uint16_t> img((size_t)w * h * 3);
    for (int y = 0; y < h; ++y)
        for (int x = 0; x < w; ++x) {
            const uint32_t m = s.mask[(size_t)y * w + x];
            for (int c = 0; c < 3; ++c) {
                const size_t o = ((size_t)y * w + x) * 3 + c;
                img[o] = (uint16_t)(((0x100u - m) * s.view[3][o] + m * s.view[2][o] + 0x80u) >> 8);
            }
        }
    blur3x3_121(img.data(), w, h);
    H[2].init(K->hist_lo, K->hist_hi, 256);
    for (int y = 0; y < h; ++y)
        for (int x = 0; x < w; ++x) {
            const uint16_t* p = &img[((size_t)y * w + x) * 3];
            uint16_t mx = p[2] <= p[1] ? p[1] : p[2];
            mx = mx <= p[0] ? p[0] : mx;
            H[2].add(fast_log_c(*K, (float)mx + 10.0f), wmap[2 * ((size_t)y * w + x)]);
        }
    H[2].finalize();
    // weighted mean of histogram 0, subtracted from all three
    float sw = 0.0f, sv = 0.0f;
    for (int i = 0; i < H[0].n; ++i) {
        sw = sw + H[0].bin[i][1];
        sv = sv + H[0].bin[i][0] * H[0].bin[i][1];
    }
    if (sw <= K->min_wsum) sw = K->min_wsum;
    const float mean = sv / sw;
    for (int k = 0; k < 3; ++k)
        for (int i = 0; i < H[k].n; ++i) H[k].bin[i][0] = H[k].bin[i][0] - mean;
    *mean_log = mean;
    const float e = (float)std::exp((double)mean);
    const float x = e / K->k32767 + K->k_neg_black;
    const float den = (tet_scale / K->lb_scale_div) * (s.tet * K->lb_milli);
    *log_brightness = (float)std::log((double)(x / den + K->lb_eps));
    return true;
}

void hist_features(const Lib& lib, const WHist H[3], int16_t hist[28]) {
    const Consts* K = consts(lib);
    if (!K) return;
    for (int hh = 0; hh < 3; ++hh) {
        const int n = K->hist_n[hh];
        int16_t* out = hist + K->hist_off[hh];
        const WHist& v = H[hh];
        float total = 0.0f;
        for (int i = 0; i < v.n; ++i) total = total + v.bin[i][1];
        const int nlow = (n * 12) / 16;
        std::vector<float> frac((size_t)n + 1, 0.0f);
        const float base = 1.0f / ((float)(n - nlow) * K->q_tail + (float)nlow);
        for (int i = 0; i < nlow; ++i) frac[(size_t)i] = base;
        const float tail = base * K->q_tail;
        for (int i = nlow; i < n; ++i) frac[(size_t)i] = tail;
        frac[(size_t)n] = 0.0f;
        float cap = total * frac[0];
        float inv = 1.0f / cap;
        float acc = 0.0f;
        int i = 0;
        bool done = false;
        for (int e = 0; e < v.n && !done; ++e) {
            const float val = v.bin[e][0];
            float wt = v.bin[e][1];
            while (i < n && cap < wt) {
                out[i] = (int16_t)fcvtzs32(((acc + val * cap) * inv) * 1024.0f);
                if (i == n - 1) { done = true; break; }
                ++i;
                wt = wt - cap;
                cap = total * frac[(size_t)i];
                inv = 1.0f / cap;
                acc = 0.0f;
            }
            if (done) break;
            if (i == n) { done = true; break; }
            acc = val * wt + acc;
            cap = cap - wt;
        }
        if (!done && i != n) out[i] = (int16_t)fcvtzs32((inv * 1024.0f) * acc);
    }
}

// ---------------------------------------------------------------------------------------------------------------
namespace {
inline uint32_t abs16(int32_t d) {   // 16-bit lane: wrap to int16, |.| in 16 bits
    const int16_t x = (int16_t)d;
    return (uint16_t)(x < 0 ? (uint16_t)(-(int32_t)x) : (uint16_t)x);
}
inline uint32_t abs32lo(int32_t d) { return (uint32_t)(d < 0 ? -(int64_t)d : d) & 0xffffu; }
}  // namespace

float compare_exemplars(const Lib& lib, const Feature& a, const Feature& b, int which) {
    const Consts* K = consts(lib);
    if (!K) return 0.0f;
    const bool lng = which == 1;
    const float dlb = std::fabs(a.log_brightness - b.log_brightness);
    if ((lng ? 2.0f : 2.5f) < dlb) return 0.0f;
    float clip = (a.fraction_clipped < b.fraction_clipped) ? b.fraction_clipped : a.fraction_clipped;
    if (1.0f < clip) clip = 1.0f;
    if (clip < 0.0f) clip = 0.0f;
    int k = (int)fcvtas64((1.0f - clip) * 13.0f);
    if (!(k > 1)) k = 1;
    int32_t off = 0;
    if (!lng) {
        int m = (int)fcvtas64((float)(k + 1) * 0.95f);
        if (!(m < 13)) m = 13;
        off = (int16_t)(uint16_t)((uint16_t)a.hist[m] - (uint16_t)b.hist[m]);
    }
    const uint16_t* W = K->bin_w[lng ? 1 : 0];
    float dist;
    if (k < 13) {
        uint32_t s = 0, cnt = 0;
        for (int hh = 0; hh < 3; ++hh) {
            const int o = K->hist_off[hh];
            const int nk = K->hist_n[hh] * k;
            const int c = nk / 14;
            const int last = o + c;   // inclusive
            int i = o;
            if (nk >= 42) {            // 4-wide 16-bit loop while i + 3 <= last
                for (; i + 3 <= last; i += 4)
                    for (int j = 0; j < 4; ++j) {
                        s += abs16((int32_t)(int16_t)(a.hist[i + j] - b.hist[i + j]) - off) * W[i + j];
                        cnt += W[i + j];
                    }
            }
            for (; i <= last; ++i) {   // 32-bit tail (8-wide vector or scalar: same arithmetic)
                s += abs32lo((int32_t)a.hist[i] - (int32_t)b.hist[i] - off) * W[i];
                cnt += W[i];
            }
        }
        dist = cnt == 0 ? 0.0f : (1.0f / (float)cnt) * (float)s;
    } else {
        uint32_t s = 0;
        for (int i = 0; i < 28; ++i) s += abs16((int32_t)(int16_t)(a.hist[i] - b.hist[i]) - off) * W[i];
        dist = K->inv_wsum[lng ? 1 : 0] * (float)s;
    }
    float sim = 1.0f / (dist * 0.0009765625f + 0.025f);
    float t;
    if (!lng) {
        if (a.flag != b.flag) sim = sim * 0.7f;
        const float r = 2.5f - dlb;
        t = r + r;
    } else {
        if (a.flag != b.flag) sim = sim * 0.85f;
        t = (2.0f - dlb) * 2.5f;
    }
    const float* p = (t <= 1.0f) ? &t : nullptr;
    float c = p ? t : 1.0f;
    if (!(0.0f <= t)) c = 0.0f;
    return sim * c;
}

float long_residual(const Lib& lib, const Feature& f) {
    const Consts* K = consts(lib);
    if (!K) return 0.0f;
    auto h = [&](int i) { return (float)f.hist[i]; };
    const float s0 = h(3) * K->res_c[0];
    const float s2 = h(6) * K->res_c[1];
    const float s4 = h(8) * K->res_c[2];
    const float s3 = h(5) * K->res_c[3];
    const float s6 = h(11) * K->res_c[4];
    const float s5 = h(7) * K->res_c[5];
    const float a0 = s3 + s2;
    const float s7 = h(10) * K->res_c[6];
    const float a1 = s5 + s4;
    const float a2 = s7 + s6;
    const float a3 = h(13) * 0.0f + h(13);
    const float t24 = std::fabs(h(24) - a0);
    const float t25 = std::fabs(h(25) - a1);
    const float t26 = std::fabs(h(26) - a2);
    const float t27 = std::fabs(h(27) - a3);
    const float l0 = h(1) * K->res_l[0] + h(0);
    const float l1 = h(2) * K->res_l[1] + s0;
    const float t22 = std::fabs(h(22) - l0);
    const float t23 = std::fabs(h(23) - l1);
    float r = t22 + t23;
    r = r + t24;
    r = r + t25;
    r = r + t26;
    r = r + t27;
    return (r * K->res_sixth) * K->res_norm;
}

// ---------------------------------------------------------------------------------------------------------------
bool training_load(const Lib& lib, Training* t) {
    *t = Training();
    // ToC entry (0x2e820c0): +8 data pointer (relocated), +0x10 size
    const uint64_t data = lib.reloc_ptr(0x2e820c0 + 8);
    const uint64_t size = lib.at<uint64_t>(0x2e820c0 + 0x10);
    if ((data & 3) != 0 || data + size > lib.size() || size < 16) return false;
    const uint8_t* p = lib.image() + data;
    const uint8_t* end = p + size;
    auto u32 = [](const uint8_t* q) { uint32_t v; std::memcpy(&v, q, 4); return v; };
    if (u32(p) != 0x4d414347u || u32(p + 8) != 2) return false;   // 'GCAM', 2 modes
    p += 12;
    for (int m = 0; m < 2; ++m) {
        if (p + 8 > end) return false;
        const uint32_t n = u32(p), has_tags = u32(p + 4);
        p += 8;
        if (n > 0x8000 || p + (size_t)n * 0x50 > end) return false;
        t->mode[m].count = (int)n;
        t->mode[m].inst = reinterpret_cast<const Feature*>(p);
        p += (size_t)n * 0x50;
        if (has_tags) {
            if (p + (size_t)n * 0x8c > end) return false;
            t->mode[m].tags = p;
            p += (size_t)n * 0x8c;
        }
    }
    return p + 4 <= end && u32(p) == 0x454e4f44u;   // 'DONE'
}

}  // namespace ae
}  // namespace f84
