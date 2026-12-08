// Local tone-mapping curves of GCam 8.4.167 (hdr_raw.cc BuildFinishCurves, vaddr 0x20ec520): exposure plan,
// tone curves, weight curves, curve flattening, the composition with the inverse log-linear code mapping, and the
// per-code log-gain LUT. Our own reimplementation (float32 arithmetic in GCam's operation order, no FMA; libm
// log2f/logf/expf/powf/log/pow evaluated as the double function rounded, which is what the oracle emulator does).
// Every constant is read from libgcastartup.so at run time (addresses below).
#include "f84_params.h"

#include <cmath>
#include <cstring>

namespace f84 {

namespace {

// ---- constants: MOVZ (+MOVK) pairs (address of the MOVZ, the MOVK follows the listed address)
struct Imm { uint64_t movz, movk; };
constexpr Imm C_MIN_RATIO{0x20ecb50, 0x20ecb54};      // 0.999
constexpr Imm C_FLAG_OFF{0x20ec780, 0x20ec784};       // -1.2986584
constexpr Imm C_FLAG_MUL{0x20ec788, 0x20ec78c};       // 0.5877714
constexpr Imm C_FLAG_HI{0x20ec7d0, 0x20ec7d8};        // 0.2
constexpr uint64_t C_L_OFF = 0x20ec890;               // MOVZ only: -130
constexpr Imm C_L_MUL{0x20ec894, 0x20ec898};          // 0.025
constexpr uint64_t C_L_POW = 0x20ec8dc;               // FMOV 1.75
constexpr Imm C_L_HI{0x20ec8e8, 0x20ec8ec};           // 0.2
constexpr Imm C_MED_SCALE{0x20ec908, 0x20ec910};      // 0.7
constexpr uint64_t C_MAP_OFF = 0x20ec980;             // FMOV -0.5
constexpr uint64_t C_ROW_MUL = 0x20eca74;             // FMOV 5
constexpr Imm C_R1{0x20ecb6c, 0x20ecb74};             // 1.08
constexpr Imm C_R2{0x20ecb94, 0x20ecb98};             // 2.155024
constexpr Imm C_LOG_STEP{0x20ecba8, 0x20ecbb0};       // 0.553852
constexpr Imm C_W1_OFF{0x20ecbdc, 0x20ecbe0};         // -1.001
constexpr Imm C_W1_DIV{0x20ecbe4, 0x20ecbe8};         // 0.079
constexpr Imm C_W2_OFF{0x20ecc5c, 0x20ecc60};         // -0.11103137
constexpr Imm C_W2_DIV{0x20ecc64, 0x20ecc68};         // 0.9966726
constexpr Imm C_LUT_MAX{0x20eda60, 0x20eda6c};        // 4095
constexpr uint64_t C_INV4096 = 0x20ee184;             // MOVZ only: 1/4096
constexpr Imm C_FLAT_MUL{0x20ee3e4, 0x20ee3ec};       // 0.75647086
// tables
constexpr uint64_t T_MAP5 = 0xaaf35c;    // 5 {key, value} float pairs (std::map initialiser)
constexpr uint64_t T_GAIN5x5 = 0xaaf384; // 5x5 float, row = shadow coordinate, col = log2 hdr ratio
// base tone curve (0x299d3d4 -> 0x299cd38): knots (7 doubles), log offset / add / mul (doubles)
constexpr uint64_t T_KNOTS7 = 0xb004f8;
constexpr uint64_t D_LOG_OFF = 0x364cb8, D_LOG_ADD = 0x3659c0, D_LOG_MUL = 0x363b10;
// weight table (BuildLongWeightTable 0x20f2100): ldr literals
// weight table constants: BuildLongWeightTable 0x20f2100 (MOVZ/MOVK immediates, see weight_table call)

float bits_f(uint32_t u) { float f; std::memcpy(&f, &u, 4); return f; }
float imm(const Lib& lib, Imm c) { return bits_f((uint32_t)lib.mov_seq({c.movz, c.movk})); }
float imm1(const Lib& lib, uint64_t a) { return bits_f((uint32_t)lib.mov_seq({a})); }
float fimm(const Lib& lib, uint64_t a) { float f = 0; Lib::fmov_imm(lib.insn(a), f); return f; }

float m_log2f(float x) { return (float)std::log2((double)x); }
float m_logf(float x) { return (float)std::log((double)x); }
float m_expf(float x) { return (float)std::exp((double)x); }
float m_powf(float x, float y) { return (float)std::pow((double)x, (double)y); }
float clamp01(float v) { return v <= 1.0f ? (0.0f <= v ? v : 0.0f) : (0.0f <= v ? 1.0f : 0.0f); }
int32_t fcvtas(float f) {
    if (std::isnan(f)) return 0;
    const double r = std::round((double)f);
    if (r >= 2147483647.0) return INT32_MAX;
    if (r <= -2147483648.0) return INT32_MIN;
    return (int32_t)r;
}
int32_t fcvtzs(float f) {
    if (std::isnan(f)) return 0;
    if (f >= 2147483647.0f) return INT32_MAX;
    if (f <= -2147483648.0f) return INT32_MIN;
    return (int32_t)f;
}
int32_t fcvtms(float f) { return fcvtzs(std::floor(f)); }

// cubic through equally spaced knots (end segments one-sided), double precision (0x299d854)
double knot_spline(const std::vector<double>& p, double x) {
    const size_t np = p.size();
    if (np == 0) return 0.0;
    if (np == 1) return p[0];
    if (np == 2) return (1.0 - x) * p[0] + p[1] * x;
    const uint64_t last = np - 2;
    double t = (double)(uint64_t)(np - 1) * x;
    uint64_t k = t <= 0.0 ? 0 : (uint64_t)t;
    const uint64_t s = k < last ? k : last;
    t = t - (double)s;
    double a1, a2, a3;
    const double a0 = p[s];
    if (s == 0) {
        const double m = (p[2] - p[0]) * 0.5;
        a3 = ((p[0] + m) - p[1]) * 0.5;
        a1 = m + a3 * -3.0;
        a2 = 0.0;
    } else {
        const double* q = &p[s];
        const double m = (q[1] - q[-1]) * 0.5;
        a1 = m;
        if (k < last) {
            const double c = q[1] + q[1], dd = q[1] - m, e = q[0] + q[0];
            a3 = e + (m + ((q[2] - q[0]) * 0.5 - c));
            a2 = (dd - q[0]) - a3;
        } else {
            a3 = ((q[0] + m) - q[1]) * 0.5;
            a2 = a3 * -3.0;
        }
    }
    return a0 + t * (a1 + t * (a2 + t * a3));
}


// BuildLongWeightTable (0x20f2100): ramp (float), two box blurs (double running sums, double division),
// Q12 quantisation (truncation)
void weight_table(float frac, float knee_frac, float off, float rdiv, int16_t out[4096]) {
    const int n = 4096;
    const float fn = (float)n;
    std::vector<float> a(n), b(n, 0.0f);
    const float k1 = fn * knee_frac;
    const float k2 = (frac + off) * fn;
    const float inv = 1.0f / (k1 - k2);
    for (int i = 0; i < n; i++) a[i] = clamp01(inv * (k1 - (float)i));
    const int r = (int)(fn / rdiv);
    auto blur = [&](const std::vector<float>& src, std::vector<float>& dst) {
        double sum = 0.0;
        int cnt = 0;
        for (int k = -r; k < n; ++k) {
            const int out_i = k - r - 1, in_i = k + r;
            if (out_i >= 0 && out_i < n) { cnt -= 1; sum = sum - (double)src[out_i]; }
            if (in_i >= 0 && in_i < n) { cnt += 1; sum = sum + (double)src[in_i]; }
            if (k >= 0) dst[k] = (float)(sum / (double)cnt);
        }
    };
    if (-r < n) {
        blur(a, b);
        blur(b, a);
    }
    for (int i = 0; i < n; i++) out[i] = (int16_t)(int32_t)(clamp01(a[i]) * 4096.0f);
}

// inverse log-linear code mapping (0x29c5350, second arg 0)
float inv_log_linear(int i) {
    const int ai = i < 0 ? -i : i;
    const float v = (float)ai * 0.00390625f;
    float y = std::ldexp((v - std::floor(v)) + 1.0f, fcvtms(v));
    if (i <= 256) {
        if (i < -256) y = -y;
        else y = (float)i / 128.0f;
    }
    return y;
}

// FUN 0x20ef044: re-index every row of a 4096-wide i16 table by the inverse log-linear mapping
void compose_rows(std::vector<int16_t>& t, int rows) {
    const std::vector<int16_t> c = t;
    for (int i = 0; i < 4096; i++) {
        const float y = inv_log_linear(i);
        const int i0 = fcvtms(y);
        const int lo = std::min(std::max(i0, 0), 4095), hi = std::min(std::max(i0 + 1, 0), 4095);
        const float fr = y - (float)i0;
        for (int r = 0; r < rows; r++) {
            const float v = (1.0f - fr) * (float)c[(size_t)r * 4096 + lo] + fr * (float)c[(size_t)r * 4096 + hi];
            t[(size_t)r * 4096 + i] = (int16_t)fcvtas(v);
        }
    }
}

}  // namespace

bool params_finish_curves(const Lib& lib, bool flag, float r, float p, float L, FinishCurves& o, std::string& err) {
    o = FinishCurves();
    if (r < imm(lib, C_MIN_RATIO)) { err = "hdr_ratio < 0.999"; return false; }
    const float lr = m_log2f(r);
    // ---- weight tables
    float fl = 0.0f;
    if (flag) {
        fl = clamp01((lr + imm(lib, C_FLAG_OFF)) * imm(lib, C_FLAG_MUL));
        const float hi = imm(lib, C_FLAG_HI);
        fl = fl * hi + (1.0f - fl) * 0.0f;
    }
    float a = clamp01((L + imm1(lib, C_L_OFF)) * imm(lib, C_L_MUL));
    a = m_powf(a, fimm(lib, C_L_POW));
    a = a * imm(lib, C_L_HI) + (1.0f - a) * 0.0f;
    if (a <= fl) a = fl;
    const float knee = imm(lib, Imm{0x20f2158, 0x20f215c});   // 0.9607843 (BuildLongWeightTable)
    const float woff = imm(lib, Imm{0x20f2160, 0x20f2164});   // 0.509
    const float rdiv = imm1(lib, 0x20f2474);                   // 40 (radius divisor)
    std::vector<int16_t> tabA(4096), tabB(4096);
    weight_table(a * imm(lib, C_MED_SCALE), knee, woff, rdiv, tabA.data());   // local_1f0
    weight_table(a, knee, woff, rdiv, tabB.data());                           // local_280
    // ---- base tone curve
    std::vector<int16_t> base(4096);
    {
        std::vector<double> kn(7);
        for (int i = 0; i < 7; i++) kn[i] = lib.at<double>(T_KNOTS7 + 8 * (uint64_t)i);
        const double off = lib.at<double>(D_LOG_OFF), add = lib.at<double>(D_LOG_ADD), mul = lib.at<double>(D_LOG_MUL);
        for (int i = 0; i < 4096; i++) {
            const double x = (double)i / 4095.0;
            const double y = knot_spline(kn, (std::log(x + off) + add) * mul);
            double v = y * 4095.0 + 0.5;
            v = v <= 4095.0 ? v : 4095.0;
            v = 0.0 <= v ? v : 0.0;
            base[i] = (int16_t)(int32_t)v;
        }
    }
    // ---- gain base: 5-point map at log2 r + p - 0.5, and the 5x5 table
    float mv;
    {
        const float x = (lr + p) + fimm(lib, C_MAP_OFF);
        float k[5], v[5];
        for (int i = 0; i < 5; i++) { k[i] = lib.at<float>(T_MAP5 + 8 * i); v[i] = lib.at<float>(T_MAP5 + 8 * i + 4); }
        int it = 0;
        while (it < 5 && !(k[it] > x)) ++it;
        if (it == 5) mv = v[4];
        else if (it == 0) mv = v[0];
        else {
            const float t = (x - k[it - 1]) / (k[it] - k[it - 1]);
            mv = v[it] * t + v[it - 1] * (1.0f - t);
        }
    }
    const int c0 = fcvtms(lr);
    const float rowc = p * fimm(lib, C_ROW_MUL) + -0.5f;
    const int r0 = fcvtms(rowc);
    auto cl = [](int v) { return v < 0 ? 0 : (v < 5 ? v : 4); };
    const int R0 = cl(r0), R1 = cl(r0 + 1), C0 = cl(c0), C1 = cl(c0 + 1);
    auto T = [&](int row, int col) { return lib.at<float>(T_GAIN5x5 + 4 * (uint64_t)(row * 5 + col)); };
    const float rf = rowc - (float)r0, cf = lr - (float)c0;
    const float bil = (1.0f - cf) * ((1.0f - rf) * T(R0, C0) + rf * T(R1, C0)) + cf * ((1.0f - rf) * T(R0, C1) + rf * T(R1, C1));
    const float li = m_logf(mv);
    const float lg = m_logf(bil * r);
    // ---- PlanExposures
    std::vector<float> t, w;
    float neff;
    if (r <= imm(lib, C_R1)) {
        const float w0 = clamp01((r + imm(lib, C_W1_OFF)) / imm(lib, C_W1_DIV));
        neff = w0 + 1.0f;
        if (0.0f < w0) { t.push_back(0.0f); w.push_back(w0); }
        t.push_back(1.0f); w.push_back(1.0f);
    } else if (r <= imm(lib, C_R2)) {
        const float f = clamp01((lr + imm(lib, C_W2_OFF)) / imm(lib, C_W2_DIV));
        neff = f + 2.0f;
        t.push_back(0.0f); w.push_back(1.0f);
        t.push_back(0.5f); w.push_back(f);
        t.push_back(1.0f); w.push_back(1.0f);
    } else {
        const float nf = lr / imm(lib, C_LOG_STEP) + 1.0f;
        neff = nf;
        const int N = (int)std::ceil(nf);
        const float f = (nf - (float)N) + 1.0f;
        w.push_back(1.0f); t.push_back(0.0f);
        w.push_back(f); t.push_back(f / (nf + -1.0f));
        for (int k = 0; k < N - 3; k++) {
            w.push_back(1.0f);
            t.push_back(((f + (float)k) + 1.0f) / (nf + -1.0f));
        }
        w.push_back(1.0f); t.push_back(1.0f);
    }
    const int n = (int)t.size();
    std::vector<float> gain(n);
    for (int i = 0; i < n; i++) gain[i] = m_expf(lg * t[i] + li * (1.0f - t[i]));
    // ---- tone curves
    const float lut_max = imm(lib, C_LUT_MAX);
    o.n = n;
    o.neff = neff;
    o.tc.assign((size_t)n * 4096, 0);
    o.wc.assign((size_t)n * 4096, 0);
    for (int x = 0; x < 4096; x++)
        for (int i = 0; i < n; i++) {
            float v = gain[i] * (float)x;
            v = v <= lut_max ? v : lut_max;
            v = 0.0f <= v ? v : 0.0f;
            const int u = fcvtzs(v);
            const int lo = u < 0x1000 ? (u > -1 ? u : 0) : 0xfff;   // v in [0, 4095]
            const int hi = u > -2 ? (u + 1 < 0xfff ? u + 1 : 0xfff) : 0;
            const float fr = v - (float)lo;
            o.tc[(size_t)i * 4096 + x] = (int16_t)fcvtas((1.0f - fr) * (float)base[lo] + fr * (float)base[hi]);
        }
    // ---- weight curves + per-code log gain accumulator
    const std::vector<int16_t>& tabLong = (g_params_curve_mode & 1) ? tabA : tabB;
    const std::vector<int16_t>& tabMed = (g_params_curve_mode & 1) ? tabB : tabA;
    std::vector<float> acc(4096);
    const float inv4096 = imm1(lib, C_INV4096);
    for (int x = 0; x < 4096; x++) {
        int budget = 0x1000;
        float s = 0.0f;
        for (int j = n - 1; j >= 0; j--) {
            int tw;
            if (j == n - 1) tw = tabLong[o.tc[(size_t)j * 4096 + x]];
            else if (j >= 1) tw = tabMed[o.tc[(size_t)j * 4096 + x]];
            else tw = 0x1000;
            int v = fcvtas(w[j] * (float)tw);
            v = v <= budget ? v : budget;
            o.wc[(size_t)j * 4096 + x] = (int16_t)v;
            budget -= v;
            s = s + (neff * t[j]) * (float)v;
        }
        acc[x] = s * inv4096;
        if (budget > 0) o.wc[(size_t)(n - 1) * 4096 + x] = (int16_t)(o.wc[(size_t)(n - 1) * 4096 + x] + budget);
    }
    // ---- OptimizeTonecurves: pull each row (but the last) below its first positive weight towards that value
    if (n > 1) {
        float s = clamp01((lr + -1.0f) * imm(lib, C_FLAT_MUL));
        s = (1.0f - s) * 0.0f + s;
        for (int row = 0; row < n - 1; row++) {
            for (int x = 0; x < 0xfff; x++) {
                if (o.wc[(size_t)row * 4096 + x] <= 0) continue;
                if (x != 0) {
                    const float v0 = (float)o.tc[(size_t)row * 4096 + x];
                    for (int xx = 0; xx < x; xx++) {
                        int16_t& c = o.tc[(size_t)row * 4096 + xx];
                        c = (int16_t)fcvtas(s * v0 + (1.0f - s) * (float)c);
                    }
                }
                break;
            }
        }
    }
    // ---- composition with the inverse log-linear mapping (tone + weight curves) and the gain LUT
    compose_rows(o.tc, n);
    compose_rows(o.wc, n);
    o.gain_lut.assign(4096, 0.0f);
    for (int i = 0; i < 4096; i++) {
        const float y = inv_log_linear(i);
        const int i0 = fcvtms(y);
        const int lo = std::min(std::max(i0, 0), 4095), hi = std::min(std::max(i0 + 1, 0), 4095);
        const float fr = y - (float)i0;
        o.gain_lut[i] = (1.0f - fr) * acc[lo] + fr * acc[hi];
    }
    return true;
}

int g_params_curve_mode = 0;

}  // namespace f84

namespace f84 {

// Per-level scalars of RunLocalTonemapping (0x20f03d4) for a pyramid level of size w x h (BeginExposureFusion:
// the full low-res image; ContinueExposureFusion: the level's input). r = the hdr ratio handed to the curves.
FusionLevelParams params_fusion_level(const Lib& lib, int w, int h, float r) {
    auto imm2 = [&](uint64_t z) { uint32_t u = (uint32_t)lib.mov_seq({z, z + 4}); float f; std::memcpy(&f, &u, 4); return f; };
    auto imm2k = [&](uint64_t z, uint64_t k) { uint32_t u = (uint32_t)lib.mov_seq({z, k}); float f; std::memcpy(&f, &u, 4); return f; };
    FusionLevelParams o;
    const int m = w > h ? w : h;
    const float inv = 1.0f / (float)m;
    const float lcf_lo = imm2k(0x20f0740, 0x20f0748), lcf_hi = imm2k(0x20f074c, 0x20f0754);
    const float dhs_lo = imm2k(0x20f0794, 0x20f0798), dhs_hi = imm2k(0x20f079c, 0x20f07a0);
    float three = 0, neg = 0;
    Lib::fmov_imm(lib.insn(0x20f07cc), three);
    neg = imm2k(0x20f07c8, 0x20f07d0);
    o.lcf_on = lcf_lo <= inv && inv <= lcf_hi;
    o.dhs_on = dhs_lo <= inv && inv <= dhs_hi;
    const float a = clamp01((m_log2f(inv) + three) * neg);
    const float b = clamp01(m_log2f(r) + -1.0f);
    o.s0 = (a * 0.5f) * b;
    o.s1 = b;
    o.lcf_value = o.lcf_on ? 255 : 0;   // lcf map (64x48 input all 255 without faces) resized, or zeros
    (void)imm2;
    return o;
}

}  // namespace f84

namespace f84 {

float params_stray_light_hdr_factor(const Lib& lib, float sum_orig, float sum_sub) {
    if (!(sum_sub > 0.0f)) return 1.0f;
    const uint32_t u = (uint32_t)lib.mov_seq({0x1ff9990, 0x1ff9998});   // 1.1
    float e;
    std::memcpy(&e, &u, 4);
    return m_powf(sum_orig / sum_sub, e);
}

bool derive_fusion_params(const Lib& lib, const uint8_t* b, float factor, FusionParams& o, std::string& err) {
    o = FusionParams();
    float base, p, L;
    std::memcpy(&base, b + 0xa54, 4);
    std::memcpy(&p, b + 0xae8, 4);
    std::memcpy(&L, b + 0xaec, 4);
    o.hdr_ratio = factor * base;
    o.p = p;
    o.L = L;
    o.flag = false;
    if (!params_finish_curves(lib, o.flag, o.hdr_ratio, p, L, o.curves, err)) return false;
    o.dimming.resize(4096);
    params_dimming_lut(o.curves.gain_lut.data(), o.dimming.data());
    return true;
}

}  // namespace f84

namespace f84 {

namespace {

double fmov_d(const Lib& lib, uint64_t a) {   // FMOV Dd, #imm8
    const uint32_t w = lib.insn(a);
    const uint32_t i8 = (w >> 13) & 0xFF;
    const uint64_t sign = i8 >> 7, b6 = (i8 >> 6) & 1, rest = i8 & 0x3F;
    const uint64_t exp = ((b6 ^ 1) << 10) | (b6 ? 0x3FCull : 0) | (rest >> 4);
    const uint64_t bits = (sign << 63) | (exp << 52) | ((rest & 0xF) << 48);
    double d;
    std::memcpy(&d, &bits, 8);
    return d;
}

std::vector<double> knots_at(const Lib& lib, uint64_t a, int n) {
    std::vector<double> k(n);
    for (int i = 0; i < n; i++) k[i] = lib.at<double>(a + 8 * (uint64_t)i);
    return k;
}

// inverse of a monotone function on [0,1] sampled at n knots by 16-step bisection (0x299d150)
template <class Fn> std::vector<double> inverse_knots(Fn f, int n) {
    std::vector<double> k(n, 0.0);
    k[n - 1] = 1.0;
    const double step = 1.0 / (double)(n - 1);
    for (int i = 1; i < n - 1; i++) {
        const double y = step * (double)i;
        double lo = 0.0, hi = 1.0;
        for (int it = 0; it < 16; it++) {
            const double mid = (lo + hi) * 0.5;
            if (f(mid) > y) hi = mid; else lo = mid;
        }
        k[i] = (lo + hi) * 0.5;
    }
    return k;
}

int16_t lut_entry(double y) {
    double v = y * 4095.0 + 0.5;
    v = v <= 4095.0 ? v : 4095.0;
    v = 0.0 <= v ? v : 0.0;
    return (int16_t)(int32_t)v;
}

}  // namespace

// Static 4096-entry LUTs of BuildFinishCurves (function-local statics in GCam):
//   lut_s6  = 0x299d4cc: F2(i/4095), the CollapseLaplacianPyramid / EndExposureFusion i16 LUT (x4 / s6)
//   lut_aux = 0x299d6bc: G2(i/4095) (sret buffer 3; not passed to any traced pipeline)
void params_static_luts(const Lib& lib, std::vector<int16_t>& lut_s6, std::vector<int16_t>& lut_aux) {
    const std::vector<double> k7 = knots_at(lib, T_KNOTS7, 7);
    const std::vector<double> k17 = knots_at(lib, 0xb00530, 17);
    const std::vector<double> k33 = knots_at(lib, 0xb005b8, 33);
    const double off = lib.at<double>(D_LOG_OFF), add = lib.at<double>(D_LOG_ADD), mul = lib.at<double>(D_LOG_MUL);
    const double gamma = lib.at<double>(0x3659c8);
    const double c1 = lib.at<double>(0x3642b8), c2 = lib.at<double>(0x3654e8);
    const double w1 = fmov_d(lib, 0x299ce40), w2 = fmov_d(lib, 0x299ce44);   // 0.25, 0.75
    auto F = [&](double x) { return knot_spline(k7, (std::log(x + off) + add) * mul); };          // 0x299cd38
    auto G1 = [&](double x) { const double v = std::pow(x, gamma); return v * w1 + knot_spline(k17, v) * w2; };   // 0x299ce04
    auto G2 = [&](double x) { return knot_spline(k33, std::pow(x, gamma)); };                     // 0x299ced8
    const std::vector<double> invF = inverse_knots(F, 128);
    const std::vector<double> invG2 = inverse_knots(G2, 128);
    lut_s6.assign(4096, 0);
    lut_aux.assign(4096, 0);
    for (int i = 0; i < 4096; i++) {
        const double x = (double)i / 4095.0;
        double d = knot_spline(invF, x);
        if (1.9 <= d) d = 1.0;   // never reached (d in [0, 1]); threshold is an ORR/MOVK immediate at 0x299d028
        else d = (d + (d * (d * c1) + d * (d * (d * c2)))) + 0.0;
        lut_s6[i] = lut_entry(knot_spline(invG2, G1(d)));
        lut_aux[i] = lut_entry(G2(x));
    }
}

}  // namespace f84

// ======================================================================================================
// 3D colour LUT (Apply3DLutHalide x2, 25^3 x 3 int16): built by 0x1fde870 -> 0x1ff44d0 from a std::function
// colour map (closure 0x1ff618c): rgb' = look(rgb) (0x297b7d8 + 0x2b821cc, parameters FRP+0xc4..+0xd8),
// clamp to [0,1], RGB -> YUV (rows from code immediates; U, V clamped to [-1,1]), x 4095, fcvtas.
// Grid: value = k * (1/24) per axis (MOVZ/MOVK at 0x1ff4630), dim0 = R, dim1 = G, dim2 = B.
namespace f84 {

namespace {
struct LookConsts {
    float third, s666, n408, p816, n02, p027, n7808, p1837, p5971, p022, p8066, p8053, n2933, n5195, n5133, n2857,
        p01, p015, p7915, n2223, n5693, n1667, third2, sqrt3, p064;
};

LookConsts look_consts(const Lib& lib) {
    auto c = [&](uint64_t z, uint64_t k) { uint32_t u = (uint32_t)lib.mov_seq({z, k}); float f; std::memcpy(&f, &u, 4); return f; };
    LookConsts L;
    L.third = c(0x297b7d8, 0x297b7e0);
    L.s666 = c(0x297b84c, 0x297b850);
    L.n408 = c(0x297b85c, 0x297b868);
    L.p816 = c(0x297b864, 0x297b86c);
    L.n02 = c(0x297b874, 0x297b880);
    L.p027 = c(0x297b87c, 0x297b884);
    L.n7808 = c(0x297b88c, 0x297b898);
    L.p1837 = c(0x297b894, 0x297b89c);
    L.p5971 = c(0x297b8ac, 0x297b8bc);
    L.p022 = c(0x297b8e0, 0x297b8e8);
    L.p8066 = c(0x297b9b4, 0x297b9b8);
    L.p8053 = c(0x297b9bc, 0x297b9c4);
    L.n2933 = c(0x297b9c0, 0x297b9d0);
    L.n5195 = c(0x297b9cc, 0x297b9dc);
    L.n5133 = c(0x297b9d4, 0x297b9e0);
    L.n2857 = c(0x297b9f4, 0x297b9fc);
    L.p01 = c(0x297ba24, 0x297ba30);
    L.p015 = c(0x297ba40, 0x297ba4c);
    L.p7915 = c(0x297ba9c, 0x297baa0);
    L.n2223 = c(0x297baa8, 0x297baac);
    L.n5693 = c(0x297bab8, 0x297babc);
    L.n1667 = c(0x297bb00, 0x297bb04);
    L.third2 = c(0x297bb0c, 0x297bb14);
    L.sqrt3 = c(0x297bb20, 0x297bb2c);
    return L;
}

float fminnm1(float a) { return std::isnan(a) ? 1.0f : (a < 1.0f ? a : 1.0f); }

// colour look 0x297b7d8 (p = FRP+0xc4 floats: p[0] saturation, p[1], flag byte at p+2; mode = FRP+0xd8) followed
// by the contrast curve 0x2b821cc (q = FRP+0xd0, FRP+0xd4)
void colour_look(const LookConsts& K, float r, float g, float b, const float p[2], bool keep_g, int mode,
                 const float q[2], float out[3]) {
    const float sum = (b + r) + g;
    float m = sum * K.third;
    const float dr = r - m, dg = g - m, db = b - m;
    const float nrm = (db * db + dr * dr) + dg * dg;
    float ur = 0, ug = 0, ub = 0;
    if (nrm != 0.0f) {
        const float inv = 1.0f / std::sqrt(nrm);
        ur = dr * inv; ug = dg * inv; ub = db * inv;
    }
    float tb = (b + -0.5f) * K.s666;
    float a1 = (ub * K.p816 + ur * K.n408) + ug * K.n408;
    float a2 = (ub * K.p5971 + ug * K.p1837) + ur * K.n7808;
    const float wb = tb <= 1.0f ? (0.0f <= tb ? tb : 0.0f) : (0.0f <= tb ? 1.0f : 0.0f);
    float a3 = (ur * K.n408 + ug * K.p816) + ub * K.n408;
    if (a2 <= 0.0f) a2 = 0.0f;
    if (a1 <= 0.0f) a1 = 0.0f;
    a2 = (a2 * a2) * a2;
    if (a3 <= 0.0f) a3 = 0.0f;
    float hue = ((a3 * 0.0f + (a2 * K.p022) * wb) + ((a1 * a1) * K.n02) * wb) + 0.0f;
    float sat = ((wb * (((a1 * a1) * K.p027 + 1.0f) + -1.0f) + 1.0f) * (wb * ((a2 * 0.0f + 1.0f) + -1.0f) + 1.0f)) *
                ((((a3 * (p[0] + -1.0f)) + 1.0f) + -1.0f) + 1.0f);
    float s2;
    if (mode == 1) {
        float c1 = (ur * K.p8066 + ug * K.n2933) + ub * K.n5133;
        float c2 = (ur * K.p8053 + ug * K.n5195) + ub * K.n2857;
        if (c1 <= 0.0f) c1 = 0.0f;
        if (c2 <= 0.0f) c2 = 0.0f;
        float e1 = ((c1 * c1) * c1) * c1, e2 = ((c2 * c2) * c2) * c2;
        e1 = e1 * e1;
        e2 = e2 * e2;
        hue = (e2 * K.p015 + e1 * 0.0f) + hue;
        sat = (((e1 * K.p01 + 1.0f) + -1.0f) + 1.0f) * sat;
        s2 = ((e2 * K.p01 + 1.0f) + -1.0f) + 1.0f;
    } else {
        float c = (ur * K.p7915 + ug * K.n2223) + ub * K.n5693;
        if (c <= 0.0f) c = 0.0f;
        hue = (c * c) * 0.0f + hue;
        s2 = (((c * c) * (p[1] + -1.0f) + 1.0f) + -1.0f) + 1.0f;
    }
    sat = sat * s2;
    const float cs = (hue * hue) * -0.5f + 1.0f;
    const float sn = (hue + ((hue * hue) * hue) * K.n1667) / K.sqrt3;
    const float mm = (sum * (1.0f - cs)) * K.third2;
    const float hr = ((b - g) * sn + r * cs) + mm;
    const float hg = ((r - b) * sn + g * cs) + mm;
    const float hb = ((g - r) * sn + b * cs) + mm;
    const float mean = ((1.0f - sat) * K.third2) * ((hb + hr) + hg);
    float R = sat * hr + mean, G = sat * hg + mean, B = sat * hb + mean;
    float Gk = G;
    if (keep_g) { Gk = g; R = g - (G - R); B = g - (G - B); }
    const float cr = R <= 0.0f ? 0.0f : R, cg = Gk <= 0.0f ? 0.0f : Gk, cb = B <= 0.0f ? 0.0f : B;
    const float lum = fminnm1(((cb + cg) + cr) * K.third2);
    const float one_l = 1.0f - lum;
    float k = 1.0f;
    if (0.0f <= R) { if (1.0f < R) k = fminnm1(one_l / (R - lum)); }
    else k = fminnm1(lum / (lum - R));
    float k2;
    if (0.0f <= Gk) { k2 = k; if (1.0f < Gk) { k2 = one_l / (Gk - lum); if (k <= k2) k2 = k; } }
    else { k2 = lum / (lum - Gk); if (k <= k2) k2 = k; }
    float k3;
    if (0.0f <= B) { k3 = k2; if (!(B <= 1.0f)) { k3 = one_l / (B - lum); if (k2 <= k3) k3 = k2; } }
    else { k3 = lum / (lum - B); if (k2 <= k3) k3 = k2; }
    float v[3] = {lum + (R - lum) * k3, lum + (Gk - lum) * k3, lum + (B - lum) * k3};
    // contrast curve 0x2b821cc (q[0], q[1])
    const float r0 = v[0], g0 = v[1], b0 = v[2];
    float mn = g0 < r0 ? g0 : r0;
    mn = b0 < mn ? b0 : mn;
    float mx = r0 < g0 ? g0 : r0;
    mx = mx < b0 ? b0 : mx;
    const float mid = mn * 0.5f + mx * 0.5f;
    const float w = ((mx * mx) * (1.0f - mn * mn)) * K.p064;
    const float om = 1.0f - mid;
    const float kc = q[0] + (q[1] - q[0]) * (om * om);
    const float wl = 1.0f - w;
    out[0] = r0 * w + (mid + (r0 - mid) * kc) * wl;
    out[1] = g0 * w + (mid + (g0 - mid) * kc) * wl;
    out[2] = b0 * w + wl * (mid + (b0 - mid) * kc);
}
}  // namespace

bool params_lut3d(const Lib& lib, const uint8_t* frp, std::vector<int16_t>& lut, std::string& err, float look_saturation,
                  float look_contrast) {
    LookConsts K = look_consts(lib);
    K.p064 = [&] { uint32_t u = (uint32_t)lib.mov_seq({0x2b82210, 0x2b82220}); float f; std::memcpy(&f, &u, 4); return f; }();
    float p[2], q[2];
    std::memcpy(p, frp + 0xc4, 8);
    const bool keep_g = frp[0xcc] != 0;
    std::memcpy(q, frp + 0xd0, 8);
    int32_t mode;
    // The look's mode is the WhiteBalanceMethod FinishRaw passes to RawFinishTuning::GetRgbMapping (FRP+0x338, the
    // FrameMetadata AwbInfo method), not Tuning+0xc8 (FRP+0xd8). Both are 0 with the driver AWB (the normal finishing is
    // unchanged); GCam's own AWB (Night Sight, method 1) selects the mode-1 hue / saturation terms.
    std::memcpy(&mode, frp + 0x338, 4);
    auto c = [&](uint64_t z, uint64_t k) { uint32_t u = (uint32_t)lib.mov_seq({z, k}); float f; std::memcpy(&f, &u, 4); return f; };
    const float step = c(0x1ff4630, 0x1ff4634);
    const float M[3][3] = {{c(0x1ff61c0, 0x1ff61c8), c(0x1ff61c4, 0x1ff61cc), c(0x1ff62a0, 0x1ff62a4)},
                           {c(0x1ff61d4, 0x1ff61e4), c(0x1ff61dc, 0x1ff61e8), c(0x1ff62ac, 0x1ff62b0)},
                           {c(0x1ff61fc, 0x1ff6208), c(0x1ff625c, 0x1ff6270), c(0x1ff62b8, 0x1ff62c8)}};
    const float scale = 4095.0f;   // 0xfff stored by 0x1fde870 (MOVZ w8, #0xfff), converted with scvtf
    lut.assign(3 * 25 * 25 * 25, 0);
    for (int k2 = 0; k2 < 25; k2++)
        for (int k1 = 0; k1 < 25; k1++)
            for (int k0 = 0; k0 < 25; k0++) {
                float rgb[3];
                colour_look(K, (float)k0 * step, (float)k1 * step, (float)k2 * step, p, keep_g, mode, q, rgb);
                for (int i = 0; i < 3; i++) rgb[i] = rgb[i] <= 1.0f ? (0.0f <= rgb[i] ? rgb[i] : 0.0f) : 1.0f;
                float yuv[3];
                for (int i = 0; i < 3; i++) {
                    float v = ((rgb[0] * M[i][0] + 0.0f) + rgb[1] * M[i][1]) + rgb[2] * M[i][2];
                    const float lo = i == 0 ? 0.0f : -1.0f;
                    v = v <= 1.0f ? (lo <= v ? v : lo) : 1.0f;
                    yuv[i] = v;
                }
                // FuzeFrame JPEG look (NOT GCam; 1.0 = GCam's LUT, untouched): contrast = an S-curve on Y through
                // mid-grey (0.46, sRGB 18 %) with slope `contrast` there and fixed ends 0 / 1 (no clipping, no
                // brightness shift at mid-grey); saturation = U and V scaled about neutral.
                if (look_contrast != 1.0f) {
                    const double p = 0.46, y = yuv[0], c = look_contrast;
                    const double o = y < p ? p * std::pow(y / p, c) : 1.0 - (1.0 - p) * std::pow((1.0 - y) / (1.0 - p), c);
                    yuv[0] = (float)std::min(1.0, std::max(0.0, o));
                }
                if (look_saturation != 1.0f)
                    for (int i = 1; i < 3; i++) yuv[i] = std::min(1.0f, std::max(-1.0f, yuv[i] * look_saturation));
                for (int i = 0; i < 3; i++)
                    lut[(((size_t)i * 25 + k2) * 25 + k1) * 25 + k0] = (int16_t)fcvtas(yuv[i] * scale);
            }
    (void)err;
    return true;
}

}  // namespace f84

namespace f84 {

// Dehaze strength (PRP+0x5c8, first field of the Dehaze parameter block at PRP+0x5c8): map FRP+0x118
// {2350 -> 0, 7850 -> 0.0109875} (2 pairs loaded by ADRP 0x2975124 / LDR q 0x297512c in the Tuning ctor),
// interpolated at the normalized exposure PRP+0x518 (= (FRP+0x9f0 * net) * FRP+0xa54).
float params_dehaze_strength(const Lib& lib, float norm_exposure) {
    const uint32_t ad = lib.insn(0x2975124), ld = lib.insn(0x297512c);
    int64_t im = (int64_t)((((ad >> 5) & 0x7FFFF) << 2) | ((ad >> 29) & 3));
    if (im & (1 << 20)) im -= (1 << 21);
    const uint64_t a = (0x2975124ull & ~0xFFFull) + (uint64_t)(im << 12) + ((ld >> 10) & 0xFFF) * 16;
    const float k0 = lib.at<float>(a), v0 = lib.at<float>(a + 4), k1 = lib.at<float>(a + 8), v1 = lib.at<float>(a + 12);
    if (!(k0 > norm_exposure)) {
        if (!(k1 > norm_exposure)) return v1;
        const float t = (norm_exposure - k0) / (k1 - k0);
        return (1.0f - t) * v0 + v1 * t;
    }
    return v0;
}

}  // namespace f84
