// See f84_raisr.h. Our own implementation; the algorithm description is in the header and in the README's RAISR
// section. Build with -ffp-contract=off (the only fused operation, in the structure tensor, is explicit).
#include "f84_raisr.h"
#include "f84_par.h"

#include <algorithm>
#include <cmath>
#include <cstring>

namespace f84 {

namespace {

// ------------------------------------------------------------------ library addresses (8.4.167 vaddrs)
// RgbxToLuma task: MOVI v.8b #R/#G/#B
const uint64_t kLumaR = 0x2a188ec, kLumaG = 0x2a188e0, kLumaB = 0x2a188e4;
// structure tensor pipeline (serial path): FMOV / MOV(Z,N,K) immediates
const uint64_t kTsHalf = 0x2a2870c, kTsOne = 0x2a28814, kTs255 = 0x2a28830, kTsAtanC1 = 0x2a28834,
               kTsEpsLo = 0x2a288c0, kTsEpsHi = 0x2a288d0, kTsAtanC0 = 0x2a288c8, kTs127 = 0x2a288d4;
// raisr2020 2x configuration: {num_angles, n_strength} ints, hash thresholds (4 floats), filter bank
const uint64_t kCfgAngles = 0x3656a8, kCfgThr = 0x36c140, kFilterBank = 0xb055b8;
// RaisrCompositer parameters {0.7, 1.0, 3.0, -0.25} (driver literal pool)
const uint64_t kCompParams = 0x36b3a0;
// randomness LUT (u8[256], .data)
const uint64_t kRandomLut = 0x5e8abf0;

inline int clampi(int v, int lo, int hi) { return v < lo ? lo : (v > hi ? hi : v); }
inline int16_t s16(int v) { return (int16_t)(uint16_t)(v & 0xffff); }
inline uint8_t sat8(int v) { return (uint8_t)clampi(v, 0, 255); }
float as_f(uint32_t u) { float f; std::memcpy(&f, &u, 4); return f; }

// AdvSIMD MOVI (8-bit element, op=0 cmode=1110): imm8 = abc:defgh
int movi8(const Lib& lib, uint64_t a, bool& bad) {
    const uint32_t w = lib.insn(a);
    if ((w & 0x9FF8FC00u) != 0x0F00E400u) bad = true;
    return (int)((((w >> 16) & 7) << 5) | ((w >> 5) & 31));
}

// ------------------------------------------------------------------ small 2-D int plane helper
struct Plane {
    int w = 0, h = 0;
    std::vector<int32_t> v;
    Plane() = default;
    Plane(int w_, int h_) : w(w_), h(h_), v((size_t)w_ * h_) {}
    int32_t& at(int x, int y) { return v[(size_t)y * w + x]; }
    int32_t at(int x, int y) const { return v[(size_t)y * w + x]; }
};

// f(X) = (a(2X) + 2 a(2X+1) + a(2X+2) + 2) >> 2, horizontal then vertical
Plane down2(const Plane& a) {
    const int nw = (a.w - 1) / 2, nh = (a.h - 1) / 2;
    Plane hz(nw, a.h), o(nw, nh);
    for (int y = 0; y < a.h; y++)
        for (int x = 0; x < nw; x++)
            hz.at(x, y) = (a.at(2 * x, y) + 2 * a.at(2 * x + 1, y) + a.at(2 * x + 2, y) + 2) >> 2;
    for (int y = 0; y < nh; y++)
        for (int x = 0; x < nw; x++)
            o.at(x, y) = (hz.at(x, 2 * y) + 2 * hz.at(x, 2 * y + 1) + hz.at(x, 2 * y + 2) + 2) >> 2;
    return o;
}

// even U: a(U/2); odd U: rounding average of the two neighbours; horizontal then vertical (2n-1 samples per axis)
Plane up2(const Plane& a) {
    const int nw = 2 * a.w - 1, nh = 2 * a.h - 1;
    Plane hz(nw, a.h), o(nw, nh);
    for (int y = 0; y < a.h; y++)
        for (int x = 0; x < nw; x++)
            hz.at(x, y) = (x & 1) ? (a.at(x >> 1, y) + a.at((x >> 1) + 1, y) + 1) >> 1 : a.at(x >> 1, y);
    for (int y = 0; y < nh; y++)
        for (int x = 0; x < nw; x++)
            o.at(x, y) = (y & 1) ? (hz.at(x, y >> 1) + hz.at(x, (y >> 1) + 1) + 1) >> 1 : hz.at(x, y >> 1);
    return o;
}

// 3x3 census on the clamped image over the domain [-P, w+P) x [-P, h+P): bit b set when neighbour > centre + thr.
// Bit order (dy, dx): (1,1) (1,0) (1,-1) (0,1) (0,-1) (-1,1) (-1,0) (-1,-1).
Plane census(const uint8_t* img, int w, int h, int P, int thr) {
    Plane c(w + 2 * P, h + 2 * P);
    static const int nb[8][2] = {{1, 1}, {1, 0}, {1, -1}, {0, 1}, {0, -1}, {-1, 1}, {-1, 0}, {-1, -1}};
    auto I = [&](int x, int y) { return (int)img[(size_t)clampi(y, 0, h - 1) * w + clampi(x, 0, w - 1)]; };
    for (int y = -P; y < h + P; y++)
        for (int x = -P; x < w + P; x++) {
            const int ctr = I(x, y) + thr;
            int code = 0;
            for (int b = 0; b < 8; b++)
                if (I(x + nb[b][1], y + nb[b][0]) > ctr) code |= 1 << b;
            c.at(x + P, y + P) = code;
        }
    return c;
}

// [1 2 1] blur with ceiling rounding ((a + 2b + c + 3) >> 2), horizontal then vertical; output = input minus 1 px.
Plane blur121c(const Plane& a) {
    Plane hz(a.w - 2, a.h), o(a.w - 2, a.h - 2);
    for (int y = 0; y < a.h; y++)
        for (int x = 0; x < a.w - 2; x++)
            hz.at(x, y) = (a.at(x, y) + 2 * a.at(x + 1, y) + a.at(x + 2, y) + 3) >> 2;
    for (int y = 0; y < a.h - 2; y++)
        for (int x = 0; x < a.w - 2; x++)
            o.at(x, y) = (hz.at(x, y) + 2 * hz.at(x, y + 1) + hz.at(x, y + 2) + 3) >> 2;
    return o;
}

inline int dog_sharp(int p, int q, int s) {
    const int c = clampi(((8 + s) * p - s * q + 4) >> 3, 0, 255);
    return (3 * c + p + 2) >> 2;
}

// ------------------------------------------------------------------ Lanczos-3 (rcam resample.cc generic path)
struct Tap {
    int start = 0;
    std::vector<int> q;     // int8 weights, sum 64
};

float lanczos3(float x) {
    if (x == 0.f) return 1.f;
    if (!(std::fabs(x) < 3.f)) return 0.f;
    const double px = 3.14159265358979323846 * (double)x;
    return (float)(3.0 * std::sin(px) * std::sin(px / 3.0) / (px * px));
}

std::vector<Tap> build_taps(int n_in, int n_out) {
    const float scale = (float)n_out / (float)n_in;
    const float sm = std::min(scale, 1.0f);
    const int R = (int)(4.0 / (double)sm);
    std::vector<Tap> taps(n_out);
    std::vector<float> wv;
    std::vector<int> q;
    for (int o = 0; o < n_out; o++) {
        const float c = ((float)o + 0.5f) / scale + -0.5f;
        const long ci = (long)c;
        const long lo = std::max<long>(ci - R, 0), hi = std::min<long>(ci + R, (long)n_in - 1);
        wv.clear();
        float sum = 0.f;
        for (long j = lo; j <= hi; j++) {
            const float v = lanczos3(((float)j - c) * sm);
            wv.push_back(v);
            sum = sum + v;
        }
        const float k = 64.0f / sum;
        q.assign(wv.size(), 0);
        long first = hi, last = lo;
        for (size_t i = 0; i < wv.size(); i++) {
            const long r = std::lround(k * wv[i]);
            q[i] = (int)std::max<long>(-128, std::min<long>(127, r));
            const long j = lo + (long)i;
            if (q[i] != 0) { first = std::min(first, j); last = std::max(last, j); }
        }
        Tap& t = taps[o];
        if (last < first) { t.start = (int)ci; t.q = {64}; continue; }
        t.start = (int)first;
        t.q.assign(q.begin() + (first - lo), q.begin() + (last - lo) + 1);
        size_t best = 0;
        int s = 0;
        for (size_t i = 0; i < t.q.size(); i++) {
            if (std::abs(t.q[i]) > std::abs(t.q[best])) best = i;
            s += t.q[i];
        }
        t.q[best] += 64 - s;
    }
    return taps;
}

}  // namespace

// ================================================================== constants
bool raisr_load_consts(const Lib& lib, RaisrConsts& k, std::string& err) {
    bool bad = false;
    k.gray_w[0] = movi8(lib, kLumaR, bad);
    k.gray_w[1] = movi8(lib, kLumaG, bad);
    k.gray_w[2] = movi8(lib, kLumaB, bad);
    if (!Lib::fmov_imm(lib.insn(kTsHalf), k.half) || !Lib::fmov_imm(lib.insn(kTsOne), k.one)) bad = true;
    k.f255 = as_f((uint32_t)lib.mov_seq({kTs255}));
    k.f127 = as_f((uint32_t)lib.mov_seq({kTs127}));
    k.eps = as_f((uint32_t)lib.mov_seq({kTsEpsLo, kTsEpsHi}));
    k.atan_c0 = (int)(int32_t)(uint32_t)lib.mov_seq({kTsAtanC0});
    k.atan_c1 = (int)(int32_t)(uint32_t)lib.mov_seq({kTsAtanC1});
    k.num_angles = lib.at<int32_t>(kCfgAngles);
    k.n_str = lib.at<int32_t>(kCfgAngles + 4);
    k.n_coh = k.n_str;
    k.taps = 5;
    k.n_shifts = 4;
    k.n_filters = k.num_angles * k.n_str * k.n_coh;
    for (int j = 0; j < 4; j++) k.hash_thr[j] = lib.at<float>(kCfgThr + 4 * j);
    for (int j = 0; j < 4; j++) k.comp_f[j] = lib.at<float>(kCompParams + 4 * j);
    lib.read(kRandomLut, k.randomness_lut, 256);
    if (k.num_angles != 24 || k.n_str != 3) bad = true;
    const size_t nf = (size_t)k.n_shifts * k.n_filters * k.taps * k.taps;
    k.filters = lib.vec<int16_t>(kFilterBank, nf);
    // sanity: every filter of the bank sums to ~4096 (Q12 interpolation filters)
    for (size_t f = 0; f + 25 <= nf; f += 25) {
        int s = 0;
        for (int t = 0; t < 25; t++) s += k.filters[f + t];
        if (s < 3500 || s > 4700) { bad = true; break; }
    }
    if (k.gray_w[0] + k.gray_w[1] + k.gray_w[2] != 256 || k.f255 != 255.f || k.f127 != 127.f) bad = true;
    if (bad) { err = "raisr: unexpected library contents (constants / filter bank)"; k.ok = false; return false; }
    k.ok = true;
    return true;
}

// ================================================================== stages
void raisr_luma(const RaisrConsts& k, const uint8_t* rgb, int w, int h, uint8_t* y) {
    const int wr = k.gray_w[0], wg = k.gray_w[1], wb = k.gray_w[2];
    for (size_t i = 0, n = (size_t)w * h; i < n; i++)
        y[i] = (uint8_t)((uint16_t)(rgb[3 * i] * wr + rgb[3 * i + 1] * wg + rgb[3 * i + 2] * wb) >> 8);
}

void raisr_lanczos3(const uint8_t* src, int w, int h, int nc, uint8_t* dst, int ow, int oh) {
    const std::vector<Tap> tx = build_taps(w, ow), ty = build_taps(h, oh);
    // vertical pass first (u8 intermediate, rounded and saturated), then horizontal
    std::vector<uint8_t> mid((size_t)oh * w * nc);
    const size_t rs = (size_t)w * nc;
    parallel_chunks(oh, 16, [&](int o0, int o1) {
    std::vector<int> acc(rs);
    for (int o = o0; o < o1; o++) {
        const Tap& t = ty[o];
        std::fill(acc.begin(), acc.end(), 0);
        for (size_t i = 0; i < t.q.size(); i++) {
            const uint8_t* r = src + (size_t)(t.start + (int)i) * rs;
            const int q = t.q[i];
            for (size_t x = 0; x < rs; x++) acc[x] += q * r[x];
        }
        uint8_t* m = mid.data() + (size_t)o * rs;
        for (size_t x = 0; x < rs; x++) m[x] = sat8((acc[x] + 32) >> 6);
    }
    });
    parallel_rows(oh, [&](int y) {
        const uint8_t* m = mid.data() + (size_t)y * rs;
        uint8_t* d = dst + (size_t)y * ow * nc;
        for (int o = 0; o < ow; o++) {
            const Tap& t = tx[o];
            for (int c = 0; c < nc; c++) {
                int a = 0;
                for (size_t i = 0; i < t.q.size(); i++) a += t.q[i] * m[(size_t)(t.start + (int)i) * nc + c];
                d[(size_t)o * nc + c] = sat8((a + 32) >> 6);
            }
        }
    });
}

void raisr_features(const RaisrConsts& k, const uint8_t* g, int w, int h, uint8_t* feat) {
    // smoothed tensor planes: Roberts-cross gradients on the 2x2 cell with top-left (x, y) (input clamped),
    // products (a>>1) a, (b>>1) b, (a>>1) b (int16), then [1 2 1]/4 horizontally then vertically, each tap shifted
    // separately, on the unbounded product domain.
    const int pw = w + 2, ph = h + 2;
    std::vector<int16_t> P((size_t)3 * pw * ph), Hh((size_t)3 * w * ph), T((size_t)3 * w * h);
    auto I = [&](int y, int x) { return (int)g[(size_t)clampi(y, 0, h - 1) * w + clampi(x, 0, w - 1)]; };
    for (int y = -1; y <= h; y++)
        for (int x = -1; x <= w; x++) {
            const int a = I(y + 1, x + 1) - I(y, x), b = I(y + 1, x) - I(y, x + 1);
            const size_t o = (size_t)(y + 1) * pw + (x + 1);
            P[o] = s16((a >> 1) * a);
            P[(size_t)pw * ph + o] = s16((b >> 1) * b);
            P[(size_t)2 * pw * ph + o] = s16((a >> 1) * b);
        }
    for (int c = 0; c < 3; c++) {
        const int16_t* p = &P[(size_t)c * pw * ph];
        int16_t* hh = &Hh[(size_t)c * w * ph];
        for (int y = 0; y < ph; y++)
            for (int x = 0; x < w; x++) {
                const int16_t* r = p + (size_t)y * pw + x + 1;
                hh[(size_t)y * w + x] = s16((r[0] >> 1) + (r[-1] >> 2) + (r[1] >> 2));
            }
        int16_t* t = &T[(size_t)c * w * h];
        for (int y = 0; y < h; y++)
            for (int x = 0; x < w; x++) {
                const int16_t* cc = hh + (size_t)(y + 1) * w + x;
                t[(size_t)y * w + x] = s16((cc[0] >> 1) + (cc[-w] >> 2) + (cc[w] >> 2));
            }
    }
    const size_t n = (size_t)w * h;
    const float four = 4.0f, base = 128.0f;   // code constants of the pipeline (x4 of the tensor, angle origin)
    const int angle_off = (int)(base / (float)(int16_t)k.num_angles + base);
    const uint16_t na16 = (uint16_t)k.num_angles;
    parallel_rows(h, [&](int y) {
        for (int x = 0; x < w; x++) {
            const size_t i = (size_t)y * w + x;
            const int y1 = std::min(y + 1, h - 1), x1 = std::min(x + 1, w - 1);
            const int a = (int)g[(size_t)y1 * w + x1] - g[i], b = (int)g[(size_t)y1 * w + x] - g[(size_t)y * w + x1];
            const int m = s16((a >> 1) * (a >> 1) + (b >> 1) * (b >> 1));
            float sm = 0.f;
            if (m > 0) sm = std::sqrt((float)m + (float)m);
            sm = std::fmax(std::fmin(sm, k.f255), 0.f);
            feat[i] = (uint8_t)(int)sm;
            const float p = (float)T[i], q = (float)T[n + i], c = (float)T[2 * n + i];
            const float pq = p - q;
            const float D = std::sqrt(std::fma(pq, pq, c * (c * four)));
            const float s = p + q;
            const float sp = s + D;
            const float l1 = (sp > 0.f) ? std::sqrt(sp * k.half) : 0.f;
            const float l2 = (D < s) ? std::sqrt((s - D) * k.half) : 0.f;
            const float c2 = c + c;
            const bool lt = q < p;
            const float vx = lt ? (pq + D) : c2;
            const float vy = lt ? c2 : ((q - p) + D);
            float coh = ((l1 - l2) * k.f255) / (l1 + (l2 + k.one));
            coh = std::fmax(std::fmin(coh, k.f255), 0.f);
            feat[n + i] = (uint8_t)(int)coh;
            const float dif = vx - vy, sum = vx + vy;
            const float mx = std::fmax(std::fabs(vx - vy), std::fabs(sum));
            const float sc = k.f127 / (mx + k.eps);
            const int W = (int)(sc * dif), U = (int)(sc * sum);
            const int au = std::abs(U), aw = std::abs(W);
            const bool lo = (uint16_t)au < (uint16_t)aw;
            const int mn = lo ? au : aw;
            const int t1 = ((mn * k.atan_c1 + k.atan_c0) >> 7) & 0x1ff;
            int at = ((t1 * mn) >> 7) & 0x1ff;
            if (!((W > 0) ^ (U > 0) ^ lo)) at = -at;
            const int a8 = (angle_off + (lo ? 128 : 0) + at) & 0xff;
            feat[2 * n + i] = (uint8_t)((a8 * na16) >> 8);
        }
    });
}

void raisr_hash(const RaisrConsts& k, const uint8_t* feat, int w, int h, uint8_t* sel) {
    const float slo = k.hash_thr[0], shi = k.hash_thr[1], clo = k.hash_thr[2], chi = k.hash_thr[3];
    const float r3 = (shi - slo) / 3.0f;
    const int s_lo = (int)(slo + r3), s_hi = (int)(slo + (r3 + r3));
    const int c0 = (int)(clo * 255.0f), cs = (int)(((chi - clo) * 255.0f) / 3.0f);
    const int c_lo = c0 + cs, c_hi = c0 + 2 * cs;
    const size_t n = (size_t)w * h;
    const int W2 = 2 * w, H2 = 2 * h;
    // 2x upsampling at position X/2 - 3/4: even X -> (3 f[k-1] + f[k]) >> 2, odd -> (f[k-1] + 3 f[k]) >> 2, k = X>>1
    std::vector<int> i0(W2), i1(W2), j0(H2), j1(H2);
    for (int X = 0; X < W2; X++) { i0[X] = clampi((X >> 1) - 1, 0, w - 1); i1[X] = clampi(X >> 1, 0, w - 1); }
    for (int Y = 0; Y < H2; Y++) { j0[Y] = clampi((Y >> 1) - 1, 0, h - 1); j1[Y] = clampi(Y >> 1, 0, h - 1); }
    auto up = [](int a, int b, bool odd) { return odd ? (a + 3 * b) >> 2 : (3 * a + b) >> 2; };
    std::vector<uint8_t> hs((size_t)h * W2), hc((size_t)h * W2);
    for (int y = 0; y < h; y++) {
        const uint8_t* S = feat + (size_t)y * w;
        const uint8_t* C = feat + n + (size_t)y * w;
        for (int X = 0; X < W2; X++) {
            hs[(size_t)y * W2 + X] = (uint8_t)up(S[i0[X]], S[i1[X]], X & 1);
            hc[(size_t)y * W2 + X] = (uint8_t)up(C[i0[X]], C[i1[X]], X & 1);
        }
    }
    parallel_rows(H2, [&](int Y) {
        const uint8_t* A = feat + 2 * n + (size_t)clampi(((Y + 1) >> 1) - 1, 0, h - 1) * w;
        for (int X = 0; X < W2; X++) {
            const int S = up(hs[(size_t)j0[Y] * W2 + X], hs[(size_t)j1[Y] * W2 + X], Y & 1);
            const int C = up(hc[(size_t)j0[Y] * W2 + X], hc[(size_t)j1[Y] * W2 + X], Y & 1);
            const int sb = S < s_lo ? 0 : (S > s_hi ? 2 : 1);
            const int cb = C < c_lo ? 0 : (C > c_hi ? 6 : 3);
            sel[(size_t)Y * W2 + X] =
                (uint8_t)((sb + cb) * k.num_angles + A[clampi(((X + 1) >> 1) - 1, 0, w - 1)]);
        }
    });
}

void raisr_apply(const RaisrConsts& k, const uint8_t* g, int w, int h, const uint8_t* sel, uint8_t* out) {
    const int W2 = 2 * w, H2 = 2 * h, T = k.taps, T2 = T * T, nf = k.n_filters;
    const int16_t* filt = k.filters.data();
    parallel_rows(H2, [&](int Y) {
        for (int X = 0; X < W2; X++) {
            int s = sel[(size_t)Y * W2 + X];
            if (s > nf - 1) s = nf - 1;
            const int ph = 2 * (Y & 1) + (X & 1);
            const int16_t* f = filt + ((size_t)ph * nf + s) * T2;
            const int by = (Y >> 1) - 2, bx = (X >> 1) - 2;
            int acc = 0;
            for (int r = 0; r < T; r++) {
                const uint8_t* row = g + (size_t)clampi(by + r, 0, h - 1) * w;
                for (int c = 0; c < T; c++) acc += f[r * T + c] * (int)row[clampi(bx + c, 0, w - 1)];
            }
            out[(size_t)Y * W2 + X] = sat8(acc >> 12);
        }
    });
}

void raisr_sharpen_dog(const uint8_t* in, int w, int h, const uint8_t lut[256], int baseline, int strength_high,
                       int strength_mid, uint8_t* out) {
    const int P = 24;    // census domain margin (multiple of 4; the pyramid alignment below assumes it)
    // ---- blend-weight map: LUT[census] -> down2 -> down2 -> rhadd(centre, box5x5 / 25) -> up2 -> up2
    Plane L = census(in, w, h, P, baseline);
    for (auto& v : L.v) v = lut[v];
    Plane f2 = down2(L), f4 = down2(f2);
    Plane top(f4.w - 4, f4.h - 4);
    for (int y = 0; y < top.h; y++)
        for (int x = 0; x < top.w; x++) {
            int s = 0;
            for (int a = 0; a < 5; a++)
                for (int b = 0; b < 5; b++) s += f4.at(x + b, y + a);
            top.at(x, y) = (f4.at(x + 2, y + 2) + s / 25 + 1) >> 1;
        }
    Plane f5 = up2(up2(top));
    const int off = P - 11;     // f5 index of image coordinate 0
    // ---- blur levels of the clamped input: B1 = blur(x), B2 = blur(B1), B3 = blur(B2) ([1 2 1], ceiling)
    Plane X0(w + 6, h + 6);
    for (int y = 0; y < h + 6; y++)
        for (int x = 0; x < w + 6; x++) X0.at(x, y) = in[(size_t)clampi(y - 3, 0, h - 1) * w + clampi(x - 3, 0, w - 1)];
    Plane B1 = blur121c(X0), B2 = blur121c(B1), B3 = blur121c(B2);   // origins -2, -1, 0
    parallel_rows(h, [&](int y) {
        for (int x = 0; x < w; x++) {
            const int xv = in[(size_t)y * w + x];
            const int b1 = B1.at(x + 2, y + 2), b2 = B2.at(x + 1, y + 1), b3 = B3.at(x, y);
            const int wv = std::min(f5.at(x + off, y + off), 16);
            // nested 16-step blend (w = 16: the input; w = 0: the high-band sharpened input)
            const int s4 = dog_sharp(xv, b1, strength_high);
            const int s2 = dog_sharp(b2, b3, strength_mid);
            const int s3 = dog_sharp(b1, b2, strength_mid);
            const int r1 = (wv * xv + (16 - wv) * s2 + 8) >> 4;
            const int r2 = (r1 * wv + (16 - wv) * s3 + 8) >> 4;
            out[(size_t)y * w + x] = sat8((r2 * wv + (16 - wv) * s4 + 8) >> 4);
        }
    });
}

void raisr_composite(const uint8_t* fallback, const uint8_t* raisr, int w, int h, const uint8_t lut[256], int p_a,
                     int p_b, int p_c, int p_d, uint8_t* out) {
    const int P = 24;
    const int thr = 5;          // census threshold of the compositer (code constant)
    Plane CF = census(fallback, w, h, P, thr), CR = census(raisr, w, h, P, thr);
    Plane mm(CF.w, CF.h), rnd(CF.w, CF.h);
    for (size_t i = 0; i < CF.v.size(); i++) {
        int pc = 0;
        for (int b = 0, v = CF.v[i] ^ CR.v[i]; b < 8; b++) pc += (v >> b) & 1;
        mm.v[i] = (pc * 36) & 255;                 // census mismatch (u8 arithmetic)
        rnd.v[i] = (lut[CF.v[i]] * 17) & 255;      // randomness of the fallback
    }
    Plane G = up2(up2(down2(down2(mm))));         // index q <-> x = q + 3 - P
    Plane G2 = up2(down2(rnd));                    // index q <-> x = q + 1 - P
    const int og = P - 3, og2 = P - 1;
    parallel_rows(h, [&](int y) {
        for (int x = 0; x < w; x++) {
            const int gm = G.at(x + og, y + og), m = G2.at(x + og2, y + og2);
            const int t1 = clampi(clampi(p_d + ((gm * p_c) >> 4), -32768, 32767), 0, 255);
            const int a = (p_b * t1) >> 8;
            const int b = std::min((p_a * m) >> 8, 256);
            const int pv = raisr[(size_t)y * w + x], qv = fallback[(size_t)y * w + x];
            const int r1 = ((256 - a) * pv + a * qv + 128) >> 8;
            out[(size_t)y * w + x] = sat8(((256 - b) * r1 + b * qv + 128) >> 8);
        }
    });
}

void raisr_replace_luma(const RaisrConsts& k, const uint8_t* rgb, const uint8_t* new_y, int w, int h, uint8_t* out) {
    std::vector<uint8_t> old((size_t)w * h);
    raisr_luma(k, rgb, w, h, old.data());
    for (size_t i = 0, n = (size_t)w * h; i < n; i++) {
        const int d = (int)new_y[i] - old[i];
        for (int c = 0; c < 3; c++) out[3 * i + c] = sat8(rgb[3 * i + c] + d);
    }
}

// ================================================================== driver
bool resample_raisr2020(const RaisrConsts& k, const uint8_t* rgb, int w, int h, int& out_w, int& out_h,
                        std::vector<uint8_t>& out, std::string& err) {
    if (!k.ok) { err = "raisr: constants not loaded"; return false; }
    if (w <= 0 || h <= 0) { err = "raisr: empty input"; return false; }
    const float sx = (float)out_w / (float)w, sy = (float)out_h / (float)h;
    const float scale = sy <= sx ? sx : sy;
    const int fw = (int)(long)(scale * (float)w), fh = (int)(long)(scale * (float)h);
    // Verified (byte-identical to RCam) only for the zoom-2x case: output exactly 2w x 2h. RCam's other branches
    // (s < 2: plain resample with the caller's kernel; 2 < s < 3: RAISR 2x + Lanczos post upscale, whose 3-channel
    // resample behaves differently under emulation; s >= 3: 3x/4x banks) are not reproduced.
    const int W2 = 2 * w, H2 = 2 * h;
    if (fw != W2 || fh != H2) {
        err = "raisr: only the exact 2x case is reproduced (requested " + std::to_string(fw) + "x" + std::to_string(fh) +
              " from " + std::to_string(w) + "x" + std::to_string(h) + ")";
        return false;
    }
    std::vector<uint8_t> Y((size_t)w * h), cheapY((size_t)W2 * H2), feat((size_t)3 * w * h), sel((size_t)W2 * H2),
        Yr((size_t)W2 * H2), Ys((size_t)W2 * H2), Yc((size_t)W2 * H2);
    raisr_luma(k, rgb, w, h, Y.data());
    raisr_lanczos3(Y.data(), w, h, 1, cheapY.data(), W2, H2);
    raisr_features(k, Y.data(), w, h, feat.data());
    raisr_hash(k, feat.data(), w, h, sel.data());
    raisr_apply(k, Y.data(), w, h, sel.data(), Yr.data());
    std::vector<uint8_t>().swap(feat);
    std::vector<uint8_t>().swap(sel);
    // sharpener strengths: mid = (s - 2) * 55 / 6 + 15, high = 0 (driver constants); baseline offset 3
    const float mid_f = ((scale + -2.0f) * 55.0f) / 6.0f + 15.0f;
    raisr_sharpen_dog(Yr.data(), W2, H2, k.randomness_lut, 3, 0, (int)mid_f, Ys.data());
    const int pa = (int)(k.comp_f[0] * 256.0f), pb = (int)(k.comp_f[1] * 256.0f), pc = (int)(k.comp_f[2] * 16.0f),
              pd = (int16_t)(int)(k.comp_f[3] * 256.0f);
    raisr_composite(cheapY.data(), Ys.data(), W2, H2, k.randomness_lut, pa, pb, pc, pd, Yc.data());
    std::vector<uint8_t>().swap(Yr);
    std::vector<uint8_t>().swap(Ys);
    std::vector<uint8_t>().swap(cheapY);
    // RCam's post upscale of the RAISR luma to the final size is an identity at exactly 2x (verified), so the
    // composite output is the new luma; the RGB is upscaled with the same Lanczos-3 resampler.
    std::vector<uint8_t> up((size_t)fw * fh * 3);
    raisr_lanczos3(rgb, w, h, 3, up.data(), fw, fh);
    out.assign((size_t)fw * fh * 3, 0);
    raisr_replace_luma(k, up.data(), Yc.data(), fw, fh, out.data());
    out_w = fw;
    out_h = fh;
    return true;
}

bool resample_raisr2020(const Lib& lib, const uint8_t* rgb, int w, int h, int& out_w, int& out_h,
                        std::vector<uint8_t>& out, std::string& err) {
    RaisrConsts k;
    if (!raisr_load_consts(lib, k, err)) return false;
    return resample_raisr2020(k, rgb, w, h, out_w, out_h, out, err);
}

bool enlarge_rgb8(const Lib* lib, bool raisr, const uint8_t* rgb, int w, int h, int out_w, int out_h,
                  std::vector<uint8_t>& out, std::string& err, bool* raisr_used) {
    if (raisr_used) *raisr_used = false;
    if (!rgb || w <= 0 || h <= 0 || out_w < w || out_h < h) { err = "enlarge: bad sizes"; return false; }
    std::vector<uint8_t> twice;
    if (raisr && lib && out_w >= 2 * w && out_h >= 2 * h) {
        int tw = 2 * w, th = 2 * h;
        if (!resample_raisr2020(*lib, rgb, w, h, tw, th, twice, err)) return false;
        if (raisr_used) *raisr_used = true;
        if (tw == out_w && th == out_h) { out.swap(twice); return true; }
        rgb = twice.data();
        w = tw;
        h = th;
    }
    out.assign((size_t)out_w * out_h * 3, 0);
    raisr_lanczos3(rgb, w, h, 3, out.data(), out_w, out_h);
    return true;
}

}  // namespace f84
