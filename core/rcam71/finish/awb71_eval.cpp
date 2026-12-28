// RCam 7.1.015 Low Light AWB (FFCC): EvaluateModelHalide 0xc9d294, clean-room C++ reproduction.
// Built with -ffp-contract=off: every fused multiply-add of the reference's code is an explicit FMA helper; every float
// operation goes through AArch64-semantics helpers (NaN propagation order, default NaN 0x7fc00000).
//
// Stages (scratch buffers of the reference's pipeline in brackets; code ranges inside 0xc9d294):
//  A  0xc9e3c0..  per histogram channel c and column pair (c0, c0 + 4) (c0 = 8g + i, i < 4): complex 64-point
//                 DFT along u of x[u] = h[u][c0] + j h[u][c0 + 4] (radix 4 / 2 / 8, last pass twiddles W64^(j s)
//                 for j >= 1), unzip of the two real transforms for ku = 0..32 (values x2) [2 x 33 x 64 per c].
//  B  0xc9e9d0..  forward DFT along v, gain 0.5 folded into the last-pass twiddles (y0 multiplied): rows ku 1..31;
//                 rows 0 and 32 (real) zipped into one transform and unzipped (x 0.5), DC imaginary +0, v-frequencies
//                 32..63 by conjugate symmetry (incl. 32 itself)  [F: 2 x 4 x 33 x 64].
//  C  0xca142c    P = 0 + sum_c (Fr Kr - Fi Ki, Fi Kr + Fr Ki)  [2 x 33 x 64].
//  D1 0xca1824..  inverse DFT along v of rows 1..31; rows 0 and 32 zipped (P0 + j P32), the zip folded into the
//                 first pass by Halide's simplifier (x0 - x32 -> x0 + (P32.i - P0.r), x0.i + x32.i ->
//                 P0.i + (P32.r + x32.i))  [2 x 32 x 64].
//  D2 0xca3b54    column-pair zip with conjugate symmetry for u-frequencies 33..63  [2 x 64 x 60 (32 used)].
//  D3 0xca3d50..  inverse DFT along u, gain 1/4096 folded; unzip into map columns (bX, bX + 4)  [2 x 64 x 32].
//  E  0xca44c8..  L = map + bias; max (per-column running max of negated values, min chain); exp variant A (fmls
//                 range reduction) -> softmax normaliser S (16 accumulators, fixed combination order); exp variant
//                 B (fmla with -ln2) / S -> marginal P1[u] (4 lane sums); exp variant S (scalar, integer 2^k) / S ->
//                 marginal P2[v] (sequential); first trig moments (constant tables, group order 1, 0, 2..15),
//                 atan2f -> circular means; wrapped offsets around the rounded means; E[w], E[w^2] per axis (4 lane
//                 FMA chains); E[w_u w_v] over exp variant B / S (row-seeded 4 lane sums); 5 outputs.
// Operation order (incl. commutative operand order, which only decides NaN propagation) was recovered with a
// dynamic symbolic dataflow trace of the reference's code in the emulator and checked node by node against a symbolic
// model of this implementation (scratch/awb71/ev*.py); verified bit-exact by fuzzing (tests/t_awb71_eval.py).
#include "awb71_eval.h"

#include <cmath>
#include <cstring>
#include <vector>

namespace f71 {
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


uint32_t movi32(uint32_t w) {        // MOVI / MVNI (vector, 32-bit shifted immediate)
    const uint32_t imm8 = (((w >> 16) & 7) << 5) | ((w >> 5) & 31);
    const unsigned cmode = (w >> 12) & 15;
    const uint32_t v = imm8 << (8 * ((cmode >> 1) & 3));
    return (w & (1u << 29)) ? ~v : v;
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

// Per-pass operand orders / FMA forms of the 64-point transforms (Halide/LLVM's choices, recovered per pass).
struct Ord {
    bool inv = false;
    bool t13 = false;          // forward: T.r (k1 = 1) = Bi + Br, T.r (k1 = 3) = Bi + nBr, T.i (k1 = 3) = nBi + nBr
    int bi_jmin = 8;           // k1 = 1: Bi = m13.i + d02.i for j >= bi_jmin
    int t1i_smin = 8;          // radix-8 pass: t1.i = m37.i + d15.i for s >= t1i_smin
    bool d3 = false;           // inverse u pass: A.i (k1 0, 1), T.i (k1 0), Bi, and E0, E1, O0, t1 of the radix-8 pass
                               // with swapped operands
    int twre = 1;              // 1: re = Fms(yr * wr, yi, wi)   2: Fms(wr * yr, yi, wi)
    char twim = 'A';           // 'A': im = Fma(yr * wi, yi, wr)  'B': Fma(yi * wr, yr, wi)  'b': Fma(wr * yi, yr, wi)
    int twim_B_jmin = 8;       // j >= this uses 'B'
    bool has_gain = false;
    float gain = 1.f;
    // zipped inverse (D1 row 0): Halide-simplified first pass, needs the zip operands
    const Cx* zp0 = nullptr;   // P row 0
    const Cx* zp32 = nullptr;  // P row 32
};

inline float AddS(bool sw, float a, float b) { return sw ? Add(b, a) : Add(a, b); }

// DFT8 of the last pass (radix-2 split into even / odd DFT4s, W8 in the "(re +- im) * sqrt(1/2)" form)
void dft8(const EvalConsts& k, const Cx* a, Cx* X, const Ord& o, int s) {
    const float c = k.sqrt_half;
    const bool d3 = o.d3;
    const Cx s04{Add(a[0].r, a[4].r), Add(a[0].i, a[4].i)}, s26{Add(a[2].r, a[6].r), Add(a[2].i, a[6].i)};
    const Cx d04{Sub(a[0].r, a[4].r), Sub(a[0].i, a[4].i)};
    const Cx s15{Add(a[1].r, a[5].r), Add(a[1].i, a[5].i)}, s37{Add(a[3].r, a[7].r), Add(a[3].i, a[7].i)};
    const Cx d15{Sub(a[1].r, a[5].r), Sub(a[1].i, a[5].i)};
    Cx m26, m37;
    if (!o.inv) {   // -j (x - y)
        m26 = {Sub(a[2].i, a[6].i), Sub(a[6].r, a[2].r)};
        m37 = {Sub(a[3].i, a[7].i), Sub(a[7].r, a[3].r)};
    } else {        // +j (x - y)
        m26 = {Sub(a[6].i, a[2].i), Sub(a[2].r, a[6].r)};
        m37 = {Sub(a[7].i, a[3].i), Sub(a[3].r, a[7].r)};
    }
    const Cx E0{AddS(d3, s04.r, s26.r), AddS(d3, s04.i, s26.i)}, E2{Sub(s04.r, s26.r), Sub(s04.i, s26.i)};
    const Cx E1{AddS(d3, d04.r, m26.r), AddS(d3, d04.i, m26.i)}, E3{Sub(d04.r, m26.r), Sub(d04.i, m26.i)};
    const Cx O0{AddS(d3, s15.r, s37.r), AddS(d3, s15.i, s37.i)};
    const Cx t1{AddS(d3, d15.r, m37.r), AddS(d3 || s >= o.t1i_smin, d15.i, m37.i)};
    const float nt2r = Sub(m37.r, d15.r), nt2i = Sub(m37.i, d15.i);
    Cx mO2, u1, u3;
    if (!o.inv) {
        mO2 = {Sub(s15.i, s37.i), Sub(s37.r, s15.r)};
        u1 = {Mul(Add(t1.r, t1.i), c), Mul(Sub(t1.i, t1.r), c)};
        const float t2i = Sub(d15.i, m37.i);
        u3 = {Mul(Add(nt2r, t2i), c), Mul(Add(nt2r, nt2i), c)};
    } else {
        mO2 = {Sub(s37.i, s15.i), Sub(s15.r, s37.r)};
        u1 = {Mul(Sub(t1.r, t1.i), c), Mul(Add(t1.r, t1.i), c)};
        const float t2r = Sub(d15.r, m37.r);
        u3 = {Mul(Add(nt2r, nt2i), c), Mul(Add(t2r, nt2i), c)};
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

// 64-point complex DFT: radix 4 (stride 16), radix 2 (stride 8, W8), radix 8 (twiddles W64^(j s) for j >= 1)
void dft64(const EvalConsts& k, const Cx* x, Cx* Z, const Ord& o) {
    const float c = k.sqrt_half;
    struct V4 {
        Cx s02, d02, s13, m13;
    } V[16];
    for (int j = 0; j < 16; ++j) {
        const Cx a0 = x[j], a1 = x[j + 16], a2 = x[j + 32], a3 = x[j + 48];
        V4& p = V[j];
        p.s02.r = Add(a0.r, a2.r);
        p.s13.r = Add(a1.r, a3.r);
        p.d02.i = Sub(a0.i, a2.i);
        if (o.zp0) {   // zipped inverse: a.r = P0.r - P32.i, a.i = P0.i + P32.r
            const Cx* P0 = o.zp0;
            const Cx* P32 = o.zp32;
            p.d02.r = Add(a0.r, Sub(P32[j + 32].i, P0[j + 32].r));
            p.s02.i = Add(P0[j].i, Add(P32[j].r, a2.i));
            p.s13.i = Add(P0[j + 16].i, Add(P32[j + 16].r, a3.i));
            p.m13 = {Sub(a3.i, a1.i), Add(a1.r, Sub(P32[j + 48].i, P0[j + 48].r))};
        } else {
            p.d02.r = Sub(a0.r, a2.r);
            p.s02.i = Add(a0.i, a2.i);
            p.s13.i = Add(a1.i, a3.i);
            p.m13 = !o.inv ? Cx{Sub(a1.i, a3.i), Sub(a3.r, a1.r)} : Cx{Sub(a3.i, a1.i), Sub(a1.r, a3.r)};
        }
    }
    Cx Y[8][8];
    for (int j = 0; j < 8; ++j) {
        const V4& p = V[j];
        const V4& q = V[j + 8];
        for (int k1 = 0; k1 < 4; ++k1) {
            Cx A, T;
            switch (k1) {
                case 0: A = {Add(p.s02.r, p.s13.r), AddS(o.d3, p.s02.i, p.s13.i)}; break;
                case 1: A = {Add(p.d02.r, p.m13.r), AddS(o.d3, p.d02.i, p.m13.i)}; break;
                case 2: A = {Sub(p.s02.r, p.s13.r), Sub(p.s02.i, p.s13.i)}; break;
                default: A = {Sub(p.d02.r, p.m13.r), Sub(p.d02.i, p.m13.i)}; break;
            }
            if (k1 == 0) {
                T = {Add(q.s02.r, q.s13.r), AddS(o.d3, q.s02.i, q.s13.i)};
            } else if (k1 == 1) {
                const float Br = Add(q.d02.r, q.m13.r), Bi = AddS(o.d3 || j >= o.bi_jmin, q.d02.i, q.m13.i);
                T = !o.inv ? Cx{Mul(AddS(o.t13, Br, Bi), c), Mul(Sub(Bi, Br), c)}
                           : Cx{Mul(Sub(Br, Bi), c), Mul(Add(Br, Bi), c)};
            } else if (k1 == 2) {
                T = !o.inv ? Cx{Sub(q.s02.i, q.s13.i), Sub(q.s13.r, q.s02.r)}
                           : Cx{Sub(q.s13.i, q.s02.i), Sub(q.s02.r, q.s13.r)};
            } else {
                const float nBr = Sub(q.m13.r, q.d02.r), nBi = Sub(q.m13.i, q.d02.i);
                if (!o.inv) {
                    const float Bi = Sub(q.d02.i, q.m13.i);
                    T = {Mul(AddS(o.t13, nBr, Bi), c), Mul(AddS(o.t13, nBr, nBi), c)};
                } else {
                    const float Br = Sub(q.d02.r, q.m13.r);
                    T = {Mul(Add(nBr, nBi), c), Mul(Add(Br, nBi), c)};
                }
            }
            Y[j][k1] = {Add(A.r, T.r), Add(A.i, T.i)};
            Y[j][k1 + 4] = {Sub(A.r, T.r), Sub(A.i, T.i)};
        }
    }
    for (int s = 0; s < 8; ++s) {
        Cx y[8], X[8];
        y[0] = o.has_gain ? Cx{Mul(Y[0][s].r, o.gain), Mul(Y[0][s].i, o.gain)} : Y[0][s];
        for (int j = 1; j < 8; ++j) {
            const int n = j * s;
            float wr = k.twc[n], wi = o.inv ? k.tws[n] : Neg(k.tws[n]);
            if (o.has_gain) {
                wr = Mul(wr, o.gain);
                wi = Mul(wi, o.gain);
            }
            const float yr = Y[j][s].r, yi = Y[j][s].i;
            y[j].r = o.twre == 1 ? Fms(Mul(yr, wr), yi, wi) : Fms(Mul(wr, yr), yi, wi);
            const char f = j >= o.twim_B_jmin ? 'B' : o.twim;
            y[j].i = f == 'A' ? Fma(Mul(yr, wi), yi, wr) : f == 'B' ? Fma(Mul(yi, wr), yr, wi) : Fma(Mul(wr, yi), yr, wi);
        }
        dft8(k, y, X, o, s);
        for (int r = 0; r < 8; ++r) Z[s + 8 * r] = X[r];
    }
}

// ---- Halide exp (older Halide: two-constant Cody-Waite reduction, even / odd polynomial, 2^k by exponent bits)
struct ExpR {
    float kf, r2, x2, t;
};
inline float exp_poly_vec(const EvalConsts& k, float r2, float x2) {
    const float odd = Fma(k.one, x2, Fma(k.c5, x2, Fma(k.c3, x2, k.c1)));
    const float even = Fma(r2, r2, Mul(x2, Fma(k.c4, x2, Fma(k.c2, x2, k.c0))));
    return Add(odd, even);
}
inline float exp_scale_vec(const EvalConsts& k, float p, float kf) {
    const int32_t b = (int32_t)((uint32_t)Cvtzs(kf) + (uint32_t)k.bias);
    float res = Mul(p, bf((uint32_t)b << 23));
    if (!(k.emax > b)) res = k.inf;
    if (!(b > 0)) res = 0.f;
    return res;
}
// variant A (softmax normaliser): range reduction with FMLS
inline float exp_a(const EvalConsts& k, float x) {
    const float kf = Floor(Mul(x, k.log2e));
    const float r = Fms(x, kf, k.ln2hi), r2 = Fms(r, kf, k.ln2lo);
    return exp_scale_vec(k, exp_poly_vec(k, r2, Mul(r2, r2)), kf);
}
// variant B (vector marginal, joint moment): range reduction with FMLA by -ln2
inline float exp_b(const EvalConsts& k, float x) {
    const float kf = Floor(Mul(x, k.log2e));
    const float r = Fma(x, kf, k.nln2hi), r2 = Fma(r, kf, k.nln2lo);
    return exp_scale_vec(k, exp_poly_vec(k, r2, Mul(r2, r2)), kf);
}
// variant S (scalar marginal): paired polynomial, 2^k from FCVTMS of the scaled argument
inline float exp_s(const EvalConsts& k, float x) {
    const float t = Mul(x, k.log2e);
    const float kf = Floor(t);
    const float r = Fma(x, kf, k.nln2hi), r2 = Fma(r, kf, k.nln2lo);
    const float x2 = Mul(r2, r2);
    const float even = Fma(k.one, Fma(k.c4, Fma(k.c2, k.c0, x2), x2), x2);
    const float odd = Fma(k.one, Fma(k.c5, Fma(k.c3, k.c1, x2), x2), x2);
    const int32_t b = (int32_t)((uint32_t)Cvtms(t) + (uint32_t)k.bias);
    float res = Mul(Fma(odd, r2, even), bf((uint32_t)b << 23));
    if (!(b < k.emax)) res = k.inf;
    if (!(b > 0)) res = 0.f;
    return res;
}

}  // namespace

// ------------------------------------------------------------------------------------------------ loader
bool eval_load(const Lib& lib, EvalConsts& k, std::string& err) {
    auto movf = [&](std::initializer_list<uint64_t> a) { return bf((uint32_t)lib.mov_seq(std::vector<uint64_t>(a))); };
    k.sqrt_half = movf({0xC9E214, 0xC9E22C});
    const uint32_t mh = lib.insn(0xC9EE48), mb = lib.insn(0xCA4C18), m32 = lib.insn(0xCA5900);
    if (!is_movi32(mh) || !is_movi32(mb) || !is_movi32(m32)) { err = "eval_load: MOVI immediates not found"; return false; }
    k.g_half = bf(movi32(mh));
    k.g_inv = 1.f / 4096.f;    // 1 / (64 * 64) of the inverse 2-D transform (folded into the twiddles by Halide)
    k.log2e = movf({0xCA4988, 0xCA498C});
    k.ln2hi = movf({0xCA4990, 0xCA4994});
    k.ln2lo = movf({0xCA4998, 0xCA49A0});
    k.nln2hi = movf({0xCA4D5C, 0xCA4D74});
    k.nln2lo = movf({0xCA4D60, 0xCA4D78});
    k.c0 = movf({0xCA49AC, 0xCA49B8});
    k.c1 = movf({0xCA49CC, 0xCA49D4});
    k.c2 = movf({0xCA49E4, 0xCA49FC});
    k.c3 = movf({0xCA4A24, 0xCA4A34});
    k.c4 = movf({0xCA49D0, 0xCA49DC});
    k.c5 = movf({0xCA49EC, 0xCA4A00});
    float one, woff;
    if (!fmov_vec(lib.insn(0xCA49C0), one) || !fmov_vec(lib.insn(0xCA5630), woff)) {
        err = "eval_load: FMOV immediates not found";
        return false;
    }
    k.one = one;
    k.w_off = woff;
    k.bias = (int32_t)movi32(mb);
    k.emax = 255;              // movi v.2d #0x0000ff000000ff (0xca4c5c), checked below
    if (lib.insn(0xCA4C5C) != 0x6F00E63Cu) { err = "eval_load: exponent limit not found"; return false; }
    k.inf = movf({0xCA5D44});
    k.two_pi = movf({0xCA52F8, 0xCA52FC});
    k.bins_per_rad = movf({0xCA5348, 0xCA534C});
    k.w_scale = movf({0xCA562C});
    k.w_n = movf({0xCA5674});
    k.w_nneg = movf({0xCA5D0C});
    k.w_half = bf(movi32(m32));
    if (k.g_half != 0.5f || k.bias != 127 || k.sqrt_half != bf(0x3F3504F3u) || k.one != 1.f || k.w_n != 64.f ||
        k.w_nneg != -64.f || k.w_half != 32.f || k.w_scale != 0.015625f || !(k.w_off == 0.484375f) ||
        fb(k.inf) != 0x7F800000u || fb(k.nln2hi) != (fb(k.ln2hi) ^ 0x80000000u) ||
        fb(k.nln2lo) != (fb(k.ln2lo) ^ 0x80000000u) || !(k.c5 > 0.4999f && k.c5 < 0.5f)) {
        err = "eval_load: unexpected constants";
        return false;
    }
    // Halide constant-folded twiddles / trig tables: angle = (f32)(2 pi / 64) * n in f32, cos / sin in double
    const float step = (float)(2.0 * 3.14159265358979323846 / 64.0);
    for (int n = 0; n < 64; ++n) {
        const float th = step * (float)n;
        k.twc[n] = k.cs[n] = (float)std::cos((double)th);
        k.tws[n] = k.sn[n] = (float)std::sin((double)th);
    }
    return true;
}

// ------------------------------------------------------------------------------------------------ evaluation
void eval_model(const EvalConsts& k, const float* hist, const float* kdft, const float* bias, float first,
                float bin, float pad, float out5[5], float* map) {
    const int NS = 33 * 64;
    std::vector<Cx> F(4 * NS), U(NS);
    Cx Z[64], x[64];
    // ---- A: forward u transform per channel, two real columns per complex transform
    Ord oA;
    oA.t13 = true;
    oA.twre = 1;
    oA.twim = 'A';
    // ---- B: forward v transform, gain 0.5
    Ord oBr;
    oBr.bi_jmin = 4;
    oBr.t1i_smin = 4;
    oBr.twre = 2;
    oBr.twim = 'b';
    oBr.has_gain = true;
    oBr.gain = k.g_half;
    Ord oBz;
    oBz.t13 = true;
    oBz.t1i_smin = 4;
    oBz.twre = 1;
    oBz.twim = 'A';
    oBz.twim_B_jmin = 7;
    oBz.has_gain = true;
    oBz.gain = k.g_half;
    for (int ch = 0; ch < 4; ++ch) {
        const float* h = hist + ch * 4096;
        for (int g = 0; g < 8; ++g) {
            for (int i = 0; i < 4; ++i) {
                const int c0 = 8 * g + i, c1 = c0 + 4;
                for (int u = 0; u < 64; ++u) x[u] = {h[u * 64 + c0], h[u * 64 + c1]};
                dft64(k, x, Z, oA);
                for (int ku = 0; ku <= 32; ++ku) {
                    const Cx z = Z[ku], w = Z[(64 - ku) & 63];
                    U[ku * 64 + c0] = {Add(z.r, w.r), Sub(z.i, w.i)};
                    U[ku * 64 + c1] = {Add(z.i, w.i), Sub(w.r, z.r)};
                }
            }
        }
        Cx* Fc = F.data() + ch * NS;
        for (int ku = 1; ku < 32; ++ku) dft64(k, U.data() + ku * 64, Fc + ku * 64, oBr);
        for (int v = 0; v < 64; ++v) x[v] = {U[v].r, U[32 * 64 + v].r};
        dft64(k, x, Z, oBz);
        Cx* F0 = Fc;
        Cx* F32 = Fc + 32 * 64;
        F0[0] = {Z[0].r, 0.f};
        F32[0] = {Z[0].i, 0.f};
        for (int kv = 1; kv <= 32; ++kv) {
            const Cx z = Z[kv], w = Z[64 - kv];
            F0[kv] = {Mul(Add(z.r, w.r), k.g_half), Mul(Sub(z.i, w.i), k.g_half)};
            F32[kv] = {Mul(Add(z.i, w.i), k.g_half), Mul(Sub(w.r, z.r), k.g_half)};
        }
        for (int kv = 32; kv < 64; ++kv) {
            F0[kv] = {F0[64 - kv].r, Neg(F0[64 - kv].i)};
            F32[kv] = {F32[64 - kv].r, Neg(F32[64 - kv].i)};
        }
    }
    // ---- C: spectral product summed over the channels
    std::vector<Cx> P(NS);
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
    // ---- D1: inverse v transform
    std::vector<Cx> A(32 * 64);
    Ord oD1;
    oD1.inv = true;
    oD1.bi_jmin = 4;
    oD1.t1i_smin = 4;
    oD1.twre = 1;
    oD1.twim = 'b';
    for (int ku = 1; ku < 32; ++ku) dft64(k, &P[ku * 64], &A[ku * 64], oD1);
    for (int v = 0; v < 64; ++v) x[v] = {Sub(P[v].r, P[32 * 64 + v].i), Add(P[v].i, P[32 * 64 + v].r)};
    Ord oD1z = oD1;
    oD1z.zp0 = &P[0];
    oD1z.zp32 = &P[32 * 64];
    dft64(k, x, &A[0], oD1z);
    // ---- D2: column-pair zip (u-frequency 0..63), D3: inverse u transform with gain 1/4096
    Ord oD3;
    oD3.inv = true;
    oD3.d3 = true;
    oD3.twre = 1;
    oD3.twim = 'B';
    oD3.has_gain = true;
    oD3.gain = k.g_inv;
    for (int c = 0; c < 32; ++c) {
        const int bX = 8 * (c / 4) + (c % 4), bY = bX + 4;
        Cx col[64], R[64];
        for (int n1 = 0; n1 < 64; ++n1) {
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
            col[n1] = q;
        }
        dft64(k, col, R, oD3);
        for (int u = 0; u < 64; ++u) {
            map[u * 64 + bX] = R[u].r;
            map[u * 64 + bY] = R[u].i;
        }
    }
    // ---- E: softmax + von Mises fit
    std::vector<float> L(4096), D(4096), DS(4096), EB(4096);
    for (int e = 0; e < 4096; ++e) L[e] = Add(map[e], bias[e]);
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
    // normaliser: 16 accumulators (row mod 4, column mod 4)
    float acc[4][4];
    for (int r = 0; r < 4; ++r)
        for (int l = 0; l < 4; ++l) {
            float a = 0.f;
            for (int ub = 0; ub < 16; ++ub)
                for (int vb = 0; vb < 16; ++vb) a = Add(a, exp_a(k, Sub(L[(4 * ub + r) * 64 + 4 * vb + l], mx)));
            acc[r][l] = a;
        }
    float t = Add(acc[0][2], acc[0][3]);
    for (int r = 1; r < 4; ++r)
        for (int l = 0; l < 4; ++l) t = Add(t, acc[r][l]);
    const float S = Add(Add(acc[0][0], acc[0][1]), t);
    for (int e = 0; e < 4096; ++e) {
        const float xe = Sub(L[e], mx);
        EB[e] = exp_b(k, xe);
        D[e] = Div(EB[e], S);
        DS[e] = Div(exp_s(k, xe), S);
    }
    float P1[64], P2[64];
    for (int u = 0; u < 64; ++u) {
        float c[4];
        for (int l = 0; l < 4; ++l) {
            float a = 0.f;
            for (int g = 0; g < 16; ++g) a = Add(a, D[u * 64 + 4 * g + l]);
            c[l] = a;
        }
        P1[u] = Add(Add(c[0], c[2]), Add(c[1], c[3]));
    }
    for (int v = 0; v < 64; ++v) {
        float a = 0.f;
        for (int u = 0; u < 64; ++u) a = Add(a, DS[u * 64 + v]);
        P2[v] = a;
    }
    auto red = [](const float* a) { return Add(Add(a[0], a[2]), Add(a[1], a[3])); };
    static const int kOrder[16] = {1, 0, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15};
    auto trig = [&](const float* p, const float* tb) {
        float a[4];
        for (int l = 0; l < 4; ++l) a[l] = Mul(p[4 + l], tb[4 + l]);
        for (int gi = 1; gi < 16; ++gi)
            for (int l = 0; l < 4; ++l) {
                const int i = 4 * kOrder[gi] + l;
                a[l] = Fma(a[l], p[i], tb[i]);
            }
        return red(a);
    };
    auto to_bins = [&](float y, float xx) {
        const float ang = libm_atan2f(y, xx);
        const float sel = !(ang >= 0.f) ? Add(ang, k.two_pi) : ang;   // FCMP #0 + FCSEL lt (also unordered)
        return Mul(sel, k.bins_per_rad);
    };
    const float mu_u = to_bins(trig(P1, k.sn), trig(P1, k.cs));
    const float mu_v = to_bins(trig(P2, k.sn), trig(P2, k.cs));
    const float r1 = RoundEven(mu_u), r2 = RoundEven(mu_v);
    float w1[64], w2[64], w1s[64], w2s[64];
    for (int i = 0; i < 64; ++i) {
        const float fi = (float)i;
        float d = Sub(fi, r1);
        float kf = Floor(Fma(k.w_off, d, k.w_scale));
        w1[i] = Add(Fms(d, kf, k.w_n), k.w_half);
        w1s[i] = Add(Fma(d, kf, k.w_nneg), k.w_half);
        d = Sub(fi, r2);
        kf = Floor(Fma(k.w_off, d, k.w_scale));
        w2[i] = Add(Fms(d, kf, k.w_n), k.w_half);
        w2s[i] = Add(Fma(d, kf, k.w_nneg), k.w_half);
    }
    auto moments = [&](const float* p, const float* w, float& E, float& S2) {
        float a[4], b[4];
        for (int l = 0; l < 4; ++l) {
            const int i = 4 + l;
            a[l] = Mul(p[i], w[i]);
            b[l] = Mul(w[i], Mul(w[i], p[i]));
        }
        for (int gi = 1; gi < 16; ++gi)
            for (int l = 0; l < 4; ++l) {
                const int i = 4 * kOrder[gi] + l;
                a[l] = Fma(a[l], p[i], w[i]);
                b[l] = Fma(b[l], w[i], Mul(w[i], p[i]));
            }
        E = red(a);
        S2 = red(b);
    };
    float E1, S11, E2, S22;
    moments(P1, w1, E1, S11);
    moments(P2, w2, E2, S22);
    // joint moment: per row u four lane sums, lane 0 seeded with the running total
    float S12 = 0.f;
    for (int u = 0; u < 64; ++u) {
        float a[4] = {S12, 0.f, 0.f, 0.f};
        for (int vb = 0; vb < 16; ++vb)
            for (int l = 0; l < 4; ++l) {
                const int v = 4 * vb + l;
                a[l] = Add(a[l], Div(Mul(w1s[u], Mul(w2s[v], EB[u * 64 + v])), S));
            }
        S12 = red(a);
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
}

}  // namespace awb
}  // namespace f71
