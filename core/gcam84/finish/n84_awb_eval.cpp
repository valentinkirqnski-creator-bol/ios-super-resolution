// GCam 8.4.167 Night Sight AWB (FFCC): EvaluateModelHalide 0x1f38ac0, clean-room C++ reproduction.
// Built with -ffp-contract=off: every fused multiply-add of Google's code is an explicit FMA helper; every float
// operation goes through AArch64-semantics helpers (NaN propagation order, default NaN 0x7fc00000).
//
// Pipeline (Halide; addresses of the stages inside 0x1f38ac0):
//  A  0x1f39adc  per histogram channel c, per group g of 8 columns: complex 64-point DFT along u of the zipped
//                columns x[u] = h[u][8g+i] + j h[u][8g+4+i] (i = 0..3): 8 x 8 Cooley-Tukey (DFT8 over k of
//                x[j+8k], twiddle W64^(j*kk) from a run-time table (FMA), DFT8 over j); unzip of the two real
//                transforms for u-frequency 0..32 (values x2): U[ku][v].
//  B  0x1f39f5c  complex 64-point DFT along v of each row U[ku][.], ku = 1..31: radix 4 (stride 16), radix 2
//                (stride 8, W8 twiddles), radix 8 with the gain 0.5 folded into the twiddles; rows 0 and 32 (real
//                after A) zipped into one complex row and unzipped (x 0.5), DC imaginary = 0, v-frequencies
//                33..63 of these two rows by conjugate symmetry  -> F_c [33][64].
//  C  0x1f3c288  P = 0 + sum_c (Fr Kr - Fi Ki,  Fi Kr + Fr Ki) (second product fused).
//  D  0x1f3c4c0  inverse: DFT64 along v of P rows 1..31 (no gain), rows 0 and 32 zipped (P0 + j P32) -> real
//                outputs re/im; zip of column pairs (8g+i, 8g+4+i) with conjugate symmetry for u-freq 33..63;
//                DFT64 along u with gain 1/4096; unzip -> map [64][64].
//  E  0x1f3eda8  max logit (per-column running max, then min of the negated maxima), softmax normaliser S
//                (vector Halide exp, 16 lane accumulators), marginals P1[u] / P2[v] (scalar Halide exp / S,
//                sequential sums), first trigonometric moments (libm sinf / cosf, FMA), atan2f -> circular mean
//                in bins, rounded (ties-to-even) mean -> wrapped bin offsets w in [1, 64], E[w], E[w^2] per axis,
//                E[w_u w_v] over the joint softmax (vector exp again) -> 5 outputs.
// Constants are read from the library (eval_load); nothing of Google's is stored here.
// Operation order was established with a dynamic symbolic dataflow trace of Google's code in the emulator
// (tests/symtrace.py: per output element the exact expression DAG) and the structure checked node by node; the
// Ord8 / Ord64 flags record LLVM's operand order of commutative adds per stage (affects only which NaN propagates).
// Verified bit-exact (both outputs, incl. NaN payloads) vs the emulator: tests/eval_gen.py + tests/t_awb_eval.cpp.
#include "n84_awb_eval.h"

#include <cmath>
#include <cstring>
#include <vector>

namespace f84 {
namespace awb {

namespace {

inline float bf(uint32_t u) { float f; std::memcpy(&f, &u, 4); return f; }
inline uint32_t fb(float f) { uint32_t u; std::memcpy(&u, &f, 4); return u; }

// ---- AArch64 scalar float semantics (round to nearest, no flush-to-zero, default NaN 0x7fc00000, NaN operands
// propagated quieted in the architectural priority order)
inline bool isnan_b(uint32_t b) { return (b & 0x7F800000u) == 0x7F800000u && (b & 0x7FFFFFu); }
inline bool issnan_b(uint32_t b) { return isnan_b(b) && !(b & 0x400000u); }
const uint32_t kDefaultNaN = 0x7FC00000u;
inline bool nan2(float a, float b, float& r) {
    const uint32_t x = fb(a), y = fb(b);
    if (issnan_b(x)) r = bf(x | 0x400000u);
    else if (issnan_b(y)) r = bf(y | 0x400000u);
    else if (isnan_b(x)) r = a;
    else if (isnan_b(y)) r = b;
    else return false;
    return true;
}
inline float dnan(float r) { return std::isnan(r) ? bf(kDefaultNaN) : r; }
inline float qnan1(float a) { return bf(fb(a) | 0x400000u); }
inline float Add(float a, float b) { float r; return nan2(a, b, r) ? r : dnan(a + b); }
inline float Sub(float a, float b) { float r; return nan2(a, b, r) ? r : dnan(a - b); }
inline float Mul(float a, float b) { float r; return nan2(a, b, r) ? r : dnan(a * b); }
inline float Div(float a, float b) { float r; return nan2(a, b, r) ? r : dnan(a / b); }
inline float Neg(float a) { return bf(fb(a) ^ 0x80000000u); }
// FMIN (NaN operands propagated, -0 < +0)
inline float Min(float a, float b) {
    float r;
    if (nan2(a, b, r)) return r;
    if (a == 0.f && b == 0.f) return std::signbit(a) ? a : b;
    return a < b ? a : b;
}
// correctly rounded single-precision x * y + z
inline float fma_exact(float x, float y, float z) {
    const double p = (double)x * (double)y;
    const double s = p + (double)z;
    if (!std::isfinite(s) || !std::isfinite(p)) return (float)s;
    const double bb = s - p;
    const double e = (p - (s - bb)) + ((double)z - bb);
    const float r = (float)s;
    const double dr = (double)r;
    if (e == 0.0 || dr == s || !std::isfinite(r)) return r;
    const float o = std::nextafter(r, s > dr ? INFINITY : -INFINITY);
    if (!std::isfinite(o) || s - dr != (double)o - s) return r;
    const bool up = e > 0;
    return up ? (r > o ? r : o) : (r < o ? r : o);
}
// FPMulAdd(addend, op1, op2) = addend + op1 * op2 (FMLA / FMADD lane)
inline float Fma(float addend, float op1, float op2) {
    const uint32_t a = fb(addend), x = fb(op1), y = fb(op2);
    const bool inf_zero = (std::isinf(op1) && op2 == 0.f) || (op1 == 0.f && std::isinf(op2));
    if (isnan_b(a) && !issnan_b(a) && inf_zero) return bf(kDefaultNaN);
    if (issnan_b(a)) return bf(a | 0x400000u);
    if (issnan_b(x)) return bf(x | 0x400000u);
    if (issnan_b(y)) return bf(y | 0x400000u);
    if (isnan_b(a)) return addend;
    if (isnan_b(x)) return op1;
    if (isnan_b(y)) return op2;
    if (inf_zero) return bf(kDefaultNaN);
    // (inf * y) + (-inf) etc. -> invalid
    const float r = fma_exact(op1, op2, addend);
    return dnan(r);
}
// FMLS / FMSUB lane: addend - op1 * op2 (op1 negated first)
inline float Fms(float addend, float op1, float op2) { return Fma(addend, Neg(op1), op2); }
inline float Floor(float a) { return std::isnan(a) ? qnan1(a) : std::floor(a); }        // FRINTM
inline float RoundEven(float a) { return std::isnan(a) ? qnan1(a) : std::nearbyint(a); }   // FRINTI (RN mode)
inline int32_t Cvtzs(float x) {      // FCVTZS: toward zero, saturating, NaN -> 0
    if (std::isnan(x)) return 0;
    if (x >= 2147483648.f) return 2147483647;
    if (x < -2147483648.f) return (-2147483647 - 1);
    return (int32_t)x;
}
inline int32_t Cvtms(float x) {      // FCVTMS: toward -inf, saturating, NaN -> 0
    if (std::isnan(x)) return 0;
    return Cvtzs(std::floor(x));
}
// libm calls as the emulator oracle evaluates them (double precision, rounded to float)
inline float libm_sinf(float x) { return std::isfinite(x) ? (float)std::sin((double)x) : bf(kDefaultNaN); }
inline float libm_cosf(float x) { return std::isfinite(x) ? (float)std::cos((double)x) : bf(kDefaultNaN); }
inline float libm_atan2f(float y, float x) {   // NaN: x's NaN first, then y's (msun: return x + y)
    if (std::isnan(x)) return qnan1(x);
    if (std::isnan(y)) return qnan1(y);
    return (float)std::atan2((double)y, (double)x);
}

// ---- instruction decoders for constants the compiler materialised in code
uint32_t movi32(uint32_t w) {        // MOVI / MVNI (vector, 32-bit shifted immediate)
    const uint32_t imm8 = (((w >> 16) & 7) << 5) | ((w >> 5) & 31);
    const unsigned cmode = (w >> 12) & 15;
    const uint32_t v = imm8 << (8 * ((cmode >> 1) & 3));
    return ((w >> 29) & 1) ? ~v : v;  // op = 1: MVNI
}
bool is_movi32(uint32_t w) { return (w & 0x9FF80C00u) == 0x0F000400u && ((w >> 12) & 9) == 0; }
bool fmov_vec(uint32_t w, float& out) {   // FMOV (vector, immediate, single precision)
    if ((w & 0xBFF8FC00u) != 0x0F00F400u) return false;
    const uint32_t imm8 = (((w >> 16) & 7) << 5) | ((w >> 5) & 31);
    const uint32_t a = imm8 >> 7, b = (imm8 >> 6) & 1, cd = (imm8 >> 4) & 3, efgh = imm8 & 15;
    out = bf((a << 31) | ((b ^ 1) << 30) | (b ? (0x1Fu << 25) : 0u) | (cd << 23) | (efgh << 19));
    return true;
}

struct Cx {
    float r, i;
};

enum Dir { kFwd, kInv };

// Operand order of the commutative adds (only observable through which NaN propagates when several are present;
// LLVM chose it per pipeline stage). Defaults = the order written below.
struct Ord8 {
    bool u1u3_swap = false;   // forward: u1.r = t1.i + t1.r, u3 = (t2i + nt2r, nt2i + nt2r)        (stage A pass 1)
    bool t1i_swap = false;    // t1.i = m37.i + d15.i
    bool re_swap = false;     // inverse: E0.r, E1.r, O0.r, t1.r operands swapped, u1.i = t1.i + t1.r,
                              //          u3 = (nt2i + nt2r, nt2i + t2r)                             (stage D3)
};
struct Ord64 {
    int bi_jmin = 8;          // k1 = 1: Bi = M13.i + D02.i for j >= bi_jmin
    bool t13_swap = false;    // k1 = 1 / 3 twiddled terms: forward T.r = Bi + Br, T = (Bi + nBr, nBi + nBr);
                              //   inverse T.i = Bi + Br, T = (nBi + nBr, nBi + Br)
    bool re_swap = false;     // inverse: A.r (k1 = 0, 1), T.r (k1 = 0), Br operands swapped (stage D3)
    int t1i_smin = 8;         // radix-8 stage: Ord8.t1i_swap for s >= t1i_smin
    bool d8_re_swap = false;  // radix-8 stage: Ord8.re_swap
};
inline float AddO(bool swap, float a, float b) { return swap ? Add(b, a) : Add(a, b); }

// ---- DFT8 (both directions) as Halide's FFT compiled it: radix-2 split into even / odd DFT4s, W8 multiplies
// in the "(re +- im) * sqrt(1/2)" form.
void dft8(const EvalConsts& k, const Cx* a, Cx* X, Dir dir, const Ord8& o = Ord8()) {
    const float c = k.sqrt_half;
    const Cx s04{Add(a[0].r, a[4].r), Add(a[0].i, a[4].i)}, s26{Add(a[2].r, a[6].r), Add(a[2].i, a[6].i)};
    const Cx d04{Sub(a[0].r, a[4].r), Sub(a[0].i, a[4].i)};
    const Cx s15{Add(a[1].r, a[5].r), Add(a[1].i, a[5].i)}, s37{Add(a[3].r, a[7].r), Add(a[3].i, a[7].i)};
    const Cx d15{Sub(a[1].r, a[5].r), Sub(a[1].i, a[5].i)};
    Cx m26, m37, mO2, u1, u3;
    if (dir == kFwd) {   // -j * (x - y)
        m26 = {Sub(a[2].i, a[6].i), Sub(a[6].r, a[2].r)};
        m37 = {Sub(a[3].i, a[7].i), Sub(a[7].r, a[3].r)};
    } else {             // +j * (x - y)
        m26 = {Sub(a[6].i, a[2].i), Sub(a[2].r, a[6].r)};
        m37 = {Sub(a[7].i, a[3].i), Sub(a[3].r, a[7].r)};
    }
    const bool rs = o.re_swap;
    const Cx E0{AddO(rs, s04.r, s26.r), Add(s04.i, s26.i)}, E2{Sub(s04.r, s26.r), Sub(s04.i, s26.i)};
    const Cx E1{AddO(rs, d04.r, m26.r), Add(d04.i, m26.i)}, E3{Sub(d04.r, m26.r), Sub(d04.i, m26.i)};
    const Cx O0{AddO(rs, s15.r, s37.r), Add(s15.i, s37.i)};
    const Cx t1{AddO(rs, d15.r, m37.r), AddO(o.t1i_swap, d15.i, m37.i)};
    const float nt2r = Sub(m37.r, d15.r), nt2i = Sub(m37.i, d15.i);
    if (dir == kFwd) {
        mO2 = {Sub(s15.i, s37.i), Sub(s37.r, s15.r)};
        u1 = {Mul(AddO(o.u1u3_swap, t1.r, t1.i), c), Mul(Sub(t1.i, t1.r), c)};
        const float t2i = Sub(d15.i, m37.i);
        u3 = {Mul(AddO(o.u1u3_swap, nt2r, t2i), c), Mul(AddO(o.u1u3_swap, nt2r, nt2i), c)};
    } else {
        mO2 = {Sub(s37.i, s15.i), Sub(s15.r, s37.r)};
        u1 = {Mul(Sub(t1.r, t1.i), c), Mul(AddO(rs, t1.r, t1.i), c)};
        const float t2r = Sub(d15.r, m37.r);
        u3 = {Mul(AddO(rs, nt2r, nt2i), c), Mul(AddO(rs, t2r, nt2i), c)};
    }
    X[0] = {Add(E0.r, O0.r), Add(E0.i, O0.i)};
    X[4] = {Sub(E0.r, O0.r), Sub(E0.i, O0.i)};
    X[2] = {Add(E2.r, mO2.r), Add(E2.i, mO2.i)};
    X[6] = {Sub(E2.r, mO2.r), Sub(E2.i, mO2.i)};
    X[1] = {Add(E1.r, u1.r), Add(E1.i, u1.i)};
    X[5] = {Sub(E1.r, u1.r), Sub(E1.i, u1.i)};
    X[3] = {Add(E3.r, u3.r), Add(E3.i, u3.i)};
    X[7] = {Sub(E3.r, u3.r), Sub(E3.i, u3.i)};
}

// ---- 64-point complex DFT, radix 4 (stride 16) -> radix 2 (stride 8, W8) -> radix 8 (twiddles W64^(j s), gain)
// imf: how the imaginary part of the radix-8 twiddle product is fused (Halide/LLVM chose per pipeline stage):
//   'A': yr*wi + fused(wr*yi)    'B': wr*yi + fused(yr*wi);   real part always wr*yr - fused(yi*wi).
void dft64(const EvalConsts& k, const Cx* x, Cx* Z, Dir dir, bool has_gain, float gain, char imf, const Ord64& o) {
    const float c = k.sqrt_half;
    struct V4 {
        Cx s02, d02, s13, m13;
    } V[16];
    for (int j = 0; j < 16; ++j) {
        const Cx a0 = x[j], a1 = x[j + 16], a2 = x[j + 32], a3 = x[j + 48];
        V[j].s02 = {Add(a0.r, a2.r), Add(a0.i, a2.i)};
        V[j].d02 = {Sub(a0.r, a2.r), Sub(a0.i, a2.i)};
        V[j].s13 = {Add(a1.r, a3.r), Add(a1.i, a3.i)};
        V[j].m13 = dir == kFwd ? Cx{Sub(a1.i, a3.i), Sub(a3.r, a1.r)} : Cx{Sub(a3.i, a1.i), Sub(a1.r, a3.r)};
    }
    Cx Y[8][8];
    for (int j = 0; j < 8; ++j) {
        const V4& p = V[j];
        const V4& q = V[j + 8];
        for (int k1 = 0; k1 < 4; ++k1) {
            Cx A, T;
            switch (k1) {
                case 0: A = {AddO(o.re_swap, p.s02.r, p.s13.r), Add(p.s02.i, p.s13.i)}; break;
                case 1: A = {AddO(o.re_swap, p.d02.r, p.m13.r), Add(p.d02.i, p.m13.i)}; break;
                case 2: A = {Sub(p.s02.r, p.s13.r), Sub(p.s02.i, p.s13.i)}; break;
                default: A = {Sub(p.d02.r, p.m13.r), Sub(p.d02.i, p.m13.i)}; break;
            }
            if (k1 == 0) {
                T = {AddO(o.re_swap, q.s02.r, q.s13.r), Add(q.s02.i, q.s13.i)};
            } else if (k1 == 1) {
                const float Br = AddO(o.re_swap, q.d02.r, q.m13.r), Bi = AddO(j >= o.bi_jmin, q.d02.i, q.m13.i);
                T = dir == kFwd ? Cx{Mul(AddO(o.t13_swap, Br, Bi), c), Mul(Sub(Bi, Br), c)}
                                : Cx{Mul(Sub(Br, Bi), c), Mul(AddO(o.t13_swap, Br, Bi), c)};
            } else if (k1 == 2) {
                T = dir == kFwd ? Cx{Sub(q.s02.i, q.s13.i), Sub(q.s13.r, q.s02.r)}
                                : Cx{Sub(q.s13.i, q.s02.i), Sub(q.s02.r, q.s13.r)};
            } else {
                const float nBr = Sub(q.m13.r, q.d02.r), nBi = Sub(q.m13.i, q.d02.i);
                if (dir == kFwd) {
                    const float Bi = Sub(q.d02.i, q.m13.i);
                    T = {Mul(AddO(o.t13_swap, nBr, Bi), c), Mul(AddO(o.t13_swap, nBr, nBi), c)};
                } else {
                    const float Br = Sub(q.d02.r, q.m13.r);
                    T = {Mul(AddO(o.t13_swap, nBr, nBi), c), Mul(AddO(o.t13_swap, Br, nBi), c)};
                }
            }
            Y[j][k1] = {Add(A.r, T.r), Add(A.i, T.i)};
            Y[j][k1 + 4] = {Sub(A.r, T.r), Sub(A.i, T.i)};
        }
    }
    for (int s = 0; s < 8; ++s) {
        Cx y[8], X[8];
        y[0] = has_gain ? Cx{Mul(Y[0][s].r, gain), Mul(Y[0][s].i, gain)} : Y[0][s];
        for (int j = 1; j < 8; ++j) {
            const int n = j * s;
            float wr = k.twr[n], wi = dir == kFwd ? k.twi[n] : (n ? Neg(k.twi[n]) : 0.f);
            if (has_gain) {
                wr = Mul(wr, gain);
                wi = Mul(wi, gain);
            }
            const float yr = Y[j][s].r, yi = Y[j][s].i;
            y[j].r = Fms(Mul(wr, yr), yi, wi);
            y[j].i = imf == 'A' ? Fma(Mul(yr, wi), wr, yi) : Fma(Mul(wr, yi), yr, wi);
        }
        Ord8 o8;
        o8.t1i_swap = s >= o.t1i_smin;
        o8.re_swap = o.d8_re_swap;
        dft8(k, y, X, dir, o8);
        for (int r = 0; r < 8; ++r) Z[s + 8 * r] = X[r];
    }
}

// ---- stage A: forward DFT along u of one histogram channel (h [64][64]) -> U [33][64] (x2, unzipped)
void stage_a(const EvalConsts& k, const float* h, Cx* U) {
    for (int g = 0; g < 8; ++g) {
        for (int i = 0; i < 4; ++i) {
            const int c0 = 8 * g + i, c1 = c0 + 4;
            Cx T[8][8], Z[64];
            for (int j = 0; j < 8; ++j) {
                Cx a[8];
                for (int kk = 0; kk < 8; ++kk) a[kk] = {h[(j + 8 * kk) * 64 + c0], h[(j + 8 * kk) * 64 + c1]};
                Ord8 o1;
                o1.u1u3_swap = true;
                dft8(k, a, T[j], kFwd, o1);
            }
            for (int kk = 0; kk < 8; ++kk) {
                Cx y[8], X[8];
                y[0] = T[0][kk];
                for (int m = 1; m < 8; ++m) {
                    const int n = m * kk;
                    const float wr = k.twr[n], wi = k.twi[n], yr = T[m][kk].r, yi = T[m][kk].i;
                    y[m].r = Fms(Mul(yr, wr), yi, wi);
                    y[m].i = Fma(Mul(yr, wi), yi, wr);
                }
                dft8(k, y, X, kFwd);
                for (int jj = 0; jj < 8; ++jj) Z[kk + 8 * jj] = X[jj];
            }
            for (int ku = 0; ku <= 32; ++ku) {
                const Cx z = Z[ku], w = Z[(64 - ku) & 63];
                U[ku * 64 + c0] = {Add(z.r, w.r), Sub(z.i, w.i)};
                U[ku * 64 + c1] = {Add(z.i, w.i), Sub(w.r, z.r)};
            }
        }
    }
}

// ---- stage B: forward DFT along v with gain 0.5 -> F [33][64]
void stage_b(const EvalConsts& k, const Cx* U, Cx* F) {
    Cx x[64], Z[64];
    Ord64 orow, ozip;
    orow.bi_jmin = 4;
    orow.t1i_smin = 0;
    ozip.t13_swap = true;
    ozip.t1i_smin = 0;
    for (int ku = 1; ku < 32; ++ku) dft64(k, U + ku * 64, F + ku * 64, kFwd, true, k.g_r2c, 'A', orow);
    for (int v = 0; v < 64; ++v) x[v] = {U[v].r, U[32 * 64 + v].r};
    dft64(k, x, Z, kFwd, true, k.g_r2c, 'A', ozip);
    Cx* F0 = F;
    Cx* F32 = F + 32 * 64;
    F0[0] = {Z[0].r, 0.f};
    F32[0] = {Z[0].i, 0.f};
    for (int kv = 1; kv <= 32; ++kv) {
        const Cx z = Z[kv], w = Z[64 - kv];
        F0[kv] = {Mul(Add(z.r, w.r), k.g_r2c), Mul(Sub(z.i, w.i), k.g_r2c)};
        F32[kv] = {Mul(Add(z.i, w.i), k.g_r2c), Mul(Sub(w.r, z.r), k.g_r2c)};
    }
    for (int kv = 32; kv < 64; ++kv) {
        F0[kv] = {F0[64 - kv].r, Neg(F0[64 - kv].i)};
        F32[kv] = {F32[64 - kv].r, Neg(F32[64 - kv].i)};
    }
}

// ---- Halide exp, vector form (softmax normaliser, joint moment)
inline float exp_vec(const EvalConsts& k, float x) {
    const float t = Mul(x, k.log2e);
    const float kf = Floor(t);
    const int32_t ki = Cvtzs(kf);
    const float r = Fms(x, kf, k.ln2);
    const float r2 = Mul(r, r);
    const float p1 = Fma(k.ec[2], r2, k.ec[0]);
    const float p2 = Fma(k.ec[4], r2, p1);
    const float q1 = Fma(k.ec[3], r2, k.ec[1]);
    const float q2 = Fma(k.ec[5], r2, q1);
    const float odd = Fma(r, r, Mul(r2, p2));
    const float even = Fma(k.one, r2, q2);
    float res = Mul(Add(even, odd), bf((uint32_t)ki * (1u << 23) + k.one_bits));
    if (!(ki < k.k_hi)) res = k.inf;
    if (!(ki > k.k_lo)) res = 0.f;
    return res;
}
// ---- Halide exp, scalar form (marginals): paired polynomial, final r * (1 + r2 p) fused onto the even part
inline float exp_scl(const EvalConsts& k, float x) {
    const float t = Mul(x, k.log2e);
    const float kf = Floor(t);
    const float r = Fma(x, kf, k.neg_ln2);
    const float r2 = Mul(r, r);
    const float a0 = Fma(k.ec[3], k.ec[1], r2), a1 = Fma(k.ec[2], k.ec[0], r2);
    const float b0 = Fma(k.ec[5], a0, r2), b1 = Fma(k.ec[4], a1, r2);
    const float c0 = Fma(k.one, b0, r2), c1 = Fma(k.one, b1, r2);
    const float e = Fma(c0, r, c1);
    const int32_t ki = Cvtms(t);
    float res = Mul(e, bf((uint32_t)ki * (1u << 23) + k.one_bits));
    if (!(ki < k.k_hi)) res = k.inf;
    if (!(ki > k.k_lo)) res = 0.f;
    return res;
}

}  // namespace

// ------------------------------------------------------------------------------------------------ loader
bool eval_load(const Lib& lib, EvalConsts& k, std::string& err) {
    // Twiddle table: the pipeline copies its constant pool to the stack (0x1f39594..0x1f3995c: ADRP + LDR q/d
    // from .rodata, STR q/d to [sp, #off], LDR q/d back from the stack); the forward W64 table lives at
    // sp+0x7f0 (re) / sp+0x8c0 (im). Replay those loads / stores.
    {
        uint64_t xr[32] = {};
        uint8_t vreg[32][16] = {};
        std::vector<uint8_t> stk(0x1000, 0);
        for (uint64_t a = 0x1F39594; a < 0x1F3995C; a += 4) {
            const uint32_t w = lib.insn(a);
            if ((w & 0x9F000000u) == 0x90000000u) {                       // ADRP
                xr[w & 31] = lib.adrp_target(a, a) & ~0xFFFull;
                continue;
            }
            const bool ldst = (w & 0x3F000000u) == 0x3D000000u;           // LDR/STR (SIMD&FP, unsigned offset)
            if (!ldst) continue;
            const unsigned size = w >> 30, opc = (w >> 22) & 3;
            unsigned nb;
            if (size == 0 && (opc & 2)) nb = 16;                          // q
            else if (size == 3 && !(opc & 2)) nb = 8;                     // d
            else if (size == 2 && !(opc & 2)) nb = 4;                     // s
            else continue;
            const bool load = opc & 1;
            const unsigned rt = w & 31, rn = (w >> 5) & 31;
            const uint64_t off = (uint64_t)((w >> 10) & 0xFFF) * nb;
            if (rn == 31) {   // sp
                if (off + nb > stk.size()) { err = "eval_load: stack slot out of range"; return false; }
                if (load) {
                    std::memset(vreg[rt], 0, 16);
                    std::memcpy(vreg[rt], &stk[off], nb);
                } else {
                    std::memcpy(&stk[off], vreg[rt], nb);
                }
            } else if (load) {
                std::memset(vreg[rt], 0, 16);
                lib.read(xr[rn] + off, vreg[rt], nb);
            }
        }
        for (int n = 0; n < 64; ++n) {
            k.twr[n] = 0.f;
            k.twi[n] = 0.f;
        }
        std::memcpy(k.twr, &stk[0x7F0], 50 * 4);
        std::memcpy(k.twi, &stk[0x8C0], 50 * 4);
        if (k.twr[0] != 1.f || fb(k.twi[0]) != 0u || k.twi[16] != -1.f || k.twr[32] != -1.f) {
            err = "eval_load: twiddle table not found";
            return false;
        }
    }
    k.sqrt_half = bf((uint32_t)lib.mov_seq({0x1F399F8, 0x1F39A0C}));
    const uint32_t movi_half = lib.insn(0x1F3A474);
    const uint32_t movi_32 = lib.insn(0x1F4030C), movi_128 = lib.insn(0x1F3F638), mvni_127 = lib.insn(0x1F3F6B0);
    if (!is_movi32(movi_half) || !is_movi32(movi_32) || !is_movi32(movi_128) || !is_movi32(mvni_127)) {
        err = "eval_load: MOVI immediates not found";
        return false;
    }
    k.g_r2c = bf(movi32(movi_half));
    k.g_c2r = bf((uint32_t)lib.mov_seq({0x1F3E75C}));
    k.log2e = bf((uint32_t)lib.mov_seq({0x1F3F3A4, 0x1F3F3B4}));
    k.ln2 = bf((uint32_t)lib.mov_seq({0x1F3F3A8, 0x1F3F3B8}));
    k.neg_ln2 = bf((uint32_t)lib.mov_seq({0x1F3F7C0, 0x1F3F7D0}));
    k.ec[0] = bf((uint32_t)lib.mov_seq({0x1F3F3BC, 0x1F3F3C8}));
    k.ec[1] = bf((uint32_t)lib.mov_seq({0x1F3F3E4, 0x1F3F3F0}));
    k.ec[2] = bf((uint32_t)lib.mov_seq({0x1F3F400, 0x1F3F414}));
    k.ec[4] = bf((uint32_t)lib.mov_seq({0x1F3F404, 0x1F3F418}));
    k.ec[3] = bf((uint32_t)lib.mov_seq({0x1F3F434, 0x1F3F44C}));
    k.ec[5] = bf((uint32_t)lib.mov_seq({0x1F3F43C, 0x1F3F450}));
    // the scalar exp reads the same coefficients as pairs from .rodata (0x1f3f78c..0x1f3f7ac): check
    {
        const uint64_t p0 = lib.adrp_target(0x1F3F78C, 0x1F3F7A0), p2 = lib.adrp_target(0x1F3F790, 0x1F3F7A4),
                       p3 = lib.adrp_target(0x1F3F794, 0x1F3F7AC);
        const float d0[2] = {lib.at<float>(p0), lib.at<float>(p0 + 4)}, d2[2] = {lib.at<float>(p2), lib.at<float>(p2 + 4)},
                    d3[2] = {lib.at<float>(p3), lib.at<float>(p3 + 4)};
        if (fb(d0[0]) != fb(k.ec[1]) || fb(d0[1]) != fb(k.ec[0]) || fb(d2[0]) != fb(k.ec[3]) ||
            fb(d2[1]) != fb(k.ec[2]) || fb(d3[0]) != fb(k.ec[5]) || fb(d3[1]) != fb(k.ec[4]) ||
            fb(k.neg_ln2) != (fb(k.ln2) ^ 0x80000000u)) {
            err = "eval_load: exp coefficient tables disagree";
            return false;
        }
    }
    float one;
    if (!fmov_vec(lib.insn(0x1F3F484), one)) { err = "eval_load: FMOV 1.0 not found"; return false; }
    k.one = one;
    k.one_bits = fb(one);
    k.inf = bf((uint32_t)lib.mov_seq({0x1F3F440}));
    k.k_hi = (int32_t)movi32(movi_128);
    k.k_lo = (int32_t)movi32(mvni_127);
    k.step = bf((uint32_t)lib.mov_seq({0x1F3FAB8, 0x1F3FAC8}));
    k.two_pi = bf((uint32_t)lib.mov_seq({0x1F3FC8C, 0x1F3FC90}));
    k.bins_per_rad = bf((uint32_t)lib.mov_seq({0x1F3FCA0, 0x1F3FCA8}));
    k.w_scale = bf((uint32_t)lib.mov_seq({0x1F400A0}));
    float off;
    if (!fmov_vec(lib.insn(0x1F400A4), off)) { err = "eval_load: FMOV wrap offset not found"; return false; }
    k.w_off = off;
    k.w_n = bf((uint32_t)lib.mov_seq({0x1F400B0}));
    k.w_half = bf(movi32(movi_32));
    if (k.g_r2c != 0.5f || k.k_hi != 128 || k.k_lo != -127 || k.w_n != 64.f || !(k.step > 0.098f && k.step < 0.0982f)) {
        err = "eval_load: unexpected constants";
        return false;
    }
    return true;
}

// ------------------------------------------------------------------------------------------------ evaluation
void eval_model(const EvalConsts& k, const float* hist, const float* kdft, const float* bias, float first,
                float bin, float pad, float out5[5], float* map, EvalDebug* dbg) {
    const int NS = 33 * 64;
    std::vector<Cx> F(4 * NS), U(NS), P(NS);
    // ---- A, B: per channel real-to-complex 2-D DFT
    for (int c = 0; c < 4; ++c) {
        stage_a(k, hist + c * 4096, U.data());
        stage_b(k, U.data(), F.data() + c * NS);
    }
    // ---- C: spectral product, summed over the channels
    for (int e = 0; e < NS; ++e) {
        float pr = 0.f, pi = 0.f;
        for (int c = 0; c < 4; ++c) {
            const Cx f = F[c * NS + e];
            const float kr = kdft[(2 * c) * NS + e], ki = kdft[(2 * c + 1) * NS + e];
            pr = Add(pr, Fms(Mul(f.r, kr), f.i, ki));
            pi = Add(pi, Fma(Mul(f.i, kr), f.r, ki));
        }
        P[e] = {pr, pi};
    }
    // ---- D: inverse 2-D DFT -> map
    {
        std::vector<Cx> A(32 * 64), Q(64 * 32);
        Ord64 o1, oz, o3;
        o1.bi_jmin = 4;
        o1.t1i_smin = 4;
        o3.re_swap = true;
        o3.t13_swap = true;
        o3.d8_re_swap = true;
        for (int ku = 1; ku < 32; ++ku) dft64(k, &P[ku * 64], &A[ku * 64], kInv, false, 1.f, 'A', o1);
        Cx x[64];
        for (int v = 0; v < 64; ++v)
            x[v] = {Sub(P[v].r, P[32 * 64 + v].i), Add(P[v].i, P[32 * 64 + v].r)};
        dft64(k, x, &A[0], kInv, false, 1.f, 'B', oz);
        for (int n1 = 0; n1 < 64; ++n1) {
            for (int c = 0; c < 32; ++c) {
                const int bX = 8 * (c / 4) + (c % 4), bY = bX + 4;
                Cx q;
                if (n1 == 0) q = {A[bX].r, A[bY].r};
                else if (n1 == 32) q = {A[bX].i, A[bY].i};
                else if (n1 < 32) {
                    const Cx X = A[n1 * 64 + bX], Y = A[n1 * 64 + bY];
                    q = {Sub(X.r, Y.i), Add(X.i, Y.r)};
                } else {
                    const Cx X = A[(64 - n1) * 64 + bX], Y = A[(64 - n1) * 64 + bY];
                    q = {Add(X.r, Y.i), Sub(Y.r, X.i)};
                }
                Q[n1 * 32 + c] = q;
            }
        }
        for (int c = 0; c < 32; ++c) {
            Cx col[64], R[64];
            for (int n1 = 0; n1 < 64; ++n1) col[n1] = Q[n1 * 32 + c];
            dft64(k, col, R, kInv, true, k.g_c2r, 'B', o3);
            const int bX = 8 * (c / 4) + (c % 4);
            for (int u = 0; u < 64; ++u) {
                map[u * 64 + bX] = R[u].r;
                map[u * 64 + bX + 4] = R[u].i;
            }
        }
    }
    // ---- E: softmax + von Mises fit
    std::vector<float> L(4096);
    for (int e = 0; e < 4096; ++e) L[e] = Add(map[e], bias[e]);
    // max: per column running maximum (kept as negated value), then a min chain over the columns
    float best[64];
    for (int v = 0; v < 64; ++v) {
        float b = Neg(L[v]);
        for (int u = 1; u < 64; ++u) {
            const float l = L[u * 64 + v];
            if (Add(b, l) > 0.f) b = Neg(l);
        }
        best[v] = b;
    }
    float mn = Min(best[1], best[0]);
    for (int v = 2; v < 64; ++v) mn = Min(best[v], mn);
    const float mx = Neg(mn);
    // normaliser: 16 accumulators (row mod 4, column mod 4), summed in order
    float acc[4][4] = {};
    for (int ub = 0; ub < 16; ++ub)
        for (int vb = 0; vb < 16; ++vb)
            for (int r = 0; r < 4; ++r)
                for (int l = 0; l < 4; ++l) {
                    const int e = (4 * ub + r) * 64 + 4 * vb + l;
                    acc[r][l] = Add(acc[r][l], exp_vec(k, Sub(L[e], mx)));
                }
    float S = 0.f;
    for (int r = 0; r < 4; ++r)
        for (int l = 0; l < 4; ++l) S = Add(S, acc[r][l]);
    // marginals (scalar exp / S, sequential sums)
    float P1[64], P2[64];
    for (int u = 0; u < 64; ++u) {
        float s = 0.f;
        for (int v = 0; v < 64; ++v) s = Add(s, Div(exp_scl(k, Sub(L[u * 64 + v], mx)), S));
        P1[u] = s;
    }
    for (int v = 0; v < 64; ++v) {
        float s = 0.f;
        for (int u = 0; u < 64; ++u) s = Add(s, Div(exp_scl(k, Sub(L[u * 64 + v], mx)), S));
        P2[v] = s;
    }
    // circular means
    float sn[64], cs[64];
    for (int i = 0; i < 64; ++i) {
        const float th = Mul((float)i, k.step);
        sn[i] = libm_sinf(th);
        cs[i] = libm_cosf(th);
    }
    auto vec_moment = [&](const float* p, const float* t) {
        float a[4] = {0.f, 0.f, 0.f, 0.f};
        for (int g = 0; g < 16; ++g)
            for (int l = 0; l < 4; ++l) a[l] = Fma(a[l], p[4 * g + l], t[4 * g + l]);
        return Add(Add(a[0], a[1]), Add(a[2], a[3]));
    };
    auto to_bins = [&](float ang) {
        const bool lt = !(ang >= 0.f);            // FCMP #0 + LT: true for negative or unordered
        return Mul(Add(ang, lt ? k.two_pi : 0.f), k.bins_per_rad);
    };
    const float yu = vec_moment(P1, sn), xu = vec_moment(P1, cs);
    const float mu_u = to_bins(libm_atan2f(yu, xu));
    float yv = 0.f;
    for (int i = 0; i < 64; ++i) yv = Fma(yv, P2[i], sn[i]);
    const float xv = vec_moment(P2, cs);
    const float mu_v = to_bins(libm_atan2f(yv, xv));
    // wrapped offsets around the rounded means, + 32
    const float r1 = RoundEven(mu_u), r2 = RoundEven(mu_v);
    float w1[64], w2[64], w1s[64], w2v[64];
    for (int i = 0; i < 64; ++i) {
        const float fi = (float)i;
        float d = Sub(fi, r1);
        float kf = Floor(Fma(k.w_off, d, k.w_scale));
        w1[i] = Add(Fms(d, kf, k.w_n), k.w_half);                 // vector form (E1, S11)
        w1s[i] = Add(Fma(d, kf, Neg(k.w_n)), k.w_half);           // scalar form (joint moment)
        d = Sub(fi, r2);
        kf = Floor(Fma(k.w_off, d, k.w_scale));
        w2[i] = Add(Fms(d, kf, k.w_n), k.w_half);
        w2v[i] = Add(Fma(d, kf, Neg(k.w_n)), k.w_half);
    }
    // first / second moments per axis: lanes, group order 1, 0, 2, 3, ..., 15
    auto moments = [&](const float* p, const float* w, float& E, float& S2) {
        float a[4], b[4];
        for (int l = 0; l < 4; ++l) {
            a[l] = Mul(p[4 + l], w[4 + l]);
            b[l] = Mul(p[4 + l], Mul(w[4 + l], w[4 + l]));
        }
        for (int g = 0; g < 16; ++g) {
            if (g == 1) continue;
            for (int l = 0; l < 4; ++l) {
                const int i = 4 * g + l;
                a[l] = Fma(a[l], p[i], w[i]);
                b[l] = Fma(b[l], p[i], Mul(w[i], w[i]));
            }
        }
        E = Add(Add(a[0], a[1]), Add(a[2], a[3]));
        S2 = Add(Add(b[0], b[1]), Add(b[2], b[3]));
    };
    float E1, S11, E2, S22;
    moments(P1, w1, E1, S11);
    moments(P2, w2, E2, S22);
    // joint moment E[w_u w_v]: per row 4 lane accumulators seeded with the running total
    float S12 = 0.f;
    for (int u = 0; u < 64; ++u) {
        float a[4] = {S12, 0.f, 0.f, 0.f};
        for (int g = 0; g < 16; ++g)
            for (int l = 0; l < 4; ++l) {
                const int v = 4 * g + l;
                const float e = exp_vec(k, Sub(L[u * 64 + v], mx));
                a[l] = Add(a[l], Div(Mul(w1s[u], Mul(w2v[v], e)), S));
            }
        S12 = Add(Add(a[0], a[1]), Add(a[2], a[3]));
    }
    const float var_u = Add(Fms(S11, E1, E1), pad);
    const float var_v = Add(Fms(S22, E2, E2), pad);
    const float e12 = Mul(E1, E2);
    const float bin2 = Mul(bin, bin);
    out5[0] = Fma(first, mu_u, bin);
    out5[1] = Fma(first, mu_v, bin);
    out5[2] = Mul(bin2, var_u);
    out5[3] = Mul(bin2, var_v);
    out5[4] = Mul(bin2, Sub(S12, e12));
    if (dbg) {
        dbg->S = S;
        dbg->maxL = mx;
        std::memcpy(dbg->P1, P1, sizeof P1);
        std::memcpy(dbg->P2, P2, sizeof P2);
        dbg->mu_u = mu_u;
        dbg->mu_v = mu_v;
        dbg->E1 = E1;
        dbg->E2 = E2;
        dbg->S11 = S11;
        dbg->S22 = S22;
        dbg->S12 = S12;
    }
}

}  // namespace awb
}  // namespace f84
