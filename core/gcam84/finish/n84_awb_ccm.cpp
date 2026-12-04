// GCam 8.4.167 Night Sight AWB illuminant CCM, clean-room reproduction. See n84_awb_ccm.h.
// Built with -ffp-contract=off: Google's code here has no fused multiply-adds (checked against the emulator).
#include "n84_awb_ccm.h"

#include <algorithm>
#include <cfloat>
#include <cmath>
#include <cstring>
#include <map>

#include "n84_awb_ct.h"

namespace f84 {
namespace awb {

namespace {

inline float libm_logf(float x) { return (float)std::log((double)x); }

// ================================================================================================================
// Per-illuminant matrices: a tiny AArch64 interpreter over the ctor's straight-line literal code.
// The compiler materialised the 63 floats with MOVZ/MOVN/MOVK, combined float pairs with ORR, picked the
// variant with CSEL on the sensor id (cmp w29, #0) and spilled them to the stack; a later block reloads them
// and stores them into the lights vector. We execute exactly those two ranges with a register file and a
// byte-granular memory and read the matrices back from the lights' memory.
// ================================================================================================================
class MiniA64 {
public:
    uint64_t x[32] = {0};
    bool def[32] = {false};
    bool nf = false, zf = false, cf = false, vf = false, flags = false;
    std::map<uint64_t, uint8_t> mem;
    std::string err;

    bool get(unsigned r, bool sp_ctx, uint64_t& v) {
        if (r == 31) {
            if (!sp_ctx) { v = 0; return true; }
            r = 31;
        }
        if (!def[r]) { err = "undefined register x" + std::to_string(r); return false; }
        v = x[r];
        return true;
    }
    void set(unsigned r, uint64_t v, bool sf, bool sp_ctx = false) {
        if (r == 31 && !sp_ctx) return;
        x[r] = sf ? v : (v & 0xFFFFFFFFull);
        def[r] = true;
    }
    void undef(unsigned r) { if (r != 31) def[r] = false; }
    bool load(uint64_t a, int n, uint64_t& v) {
        v = 0;
        for (int i = 0; i < n; ++i) {
            auto it = mem.find(a + i);
            if (it == mem.end()) { err = "undefined memory"; return false; }
            v |= (uint64_t)it->second << (8 * i);
        }
        return true;
    }
    void store(uint64_t a, int n, uint64_t v) {
        for (int i = 0; i < n; ++i) mem[a + i] = (uint8_t)(v >> (8 * i));
    }
    void unstore(uint64_t a, int n) {
        for (int i = 0; i < n; ++i) mem.erase(a + i);
    }
    bool cond(unsigned c) {
        bool r;
        switch (c >> 1) {
            case 0: r = zf; break;
            case 1: r = cf; break;
            case 2: r = nf; break;
            case 3: r = vf; break;
            case 4: r = cf && !zf; break;
            case 5: r = nf == vf; break;
            case 6: r = (nf == vf) && !zf; break;
            default: r = true; break;
        }
        if ((c & 1) && c != 15) r = !r;
        return r;
    }

    static uint64_t decode_bitmask(unsigned N, unsigned immr, unsigned imms, bool sf) {
        const unsigned v = (N << 6) | (~imms & 63);
        int len = 6;
        while (len >= 0 && !((v >> len) & 1)) --len;
        if (len < 1) return 0;
        const unsigned esize = 1u << len, levels = esize - 1;
        const unsigned S = imms & levels, R = immr & levels;
        uint64_t welem = (S + 1 >= 64) ? ~0ull : ((1ull << (S + 1)) - 1);
        const uint64_t emask = esize == 64 ? ~0ull : ((1ull << esize) - 1);
        if (R) welem = ((welem >> R) | (welem << (esize - R))) & emask;
        uint64_t out = 0;
        for (unsigned i = 0; i < 64; i += esize) out |= welem << i;
        return sf ? out : (out & 0xFFFFFFFFull);
    }

    // executes [lo, hi); returns false on an unsupported dependency
    bool run(const Lib& lib, uint64_t lo, uint64_t hi) {
        for (uint64_t pc = lo; pc < hi; pc += 4) {
            const uint32_t w = lib.insn(pc);
            const bool sf = (w >> 31) & 1;
            const unsigned rd = w & 31, rn = (w >> 5) & 31;
            uint64_t a, b;
            if (((w >> 23) & 0x3F) == 0x25) {                                   // MOVN / MOVZ / MOVK
                const unsigned opc = (w >> 29) & 3, hw = (w >> 21) & 3;
                const uint64_t imm = (uint64_t)((w >> 5) & 0xFFFF) << (16 * hw);
                if (opc == 0) set(rd, ~imm, sf);
                else if (opc == 2) set(rd, imm, sf);
                else if (opc == 3) {
                    if (!get(rd, false, a)) return fail(pc);
                    set(rd, (a & ~(0xFFFFull << (16 * hw))) | imm, sf);
                } else undef(rd);
            } else if ((w & 0x7F200000u) == 0x2A000000u) {                       // ORR (shifted register)
                const unsigned rm = (w >> 16) & 31, sh = (w >> 22) & 3, amt = (w >> 10) & 63;
                if (!get(rn, false, a) || !get(rm, false, b)) return fail(pc);
                const unsigned bits = sf ? 64 : 32;
                if (!sf) b &= 0xFFFFFFFFull;
                if (amt) {
                    if (sh == 0) b <<= amt;
                    else if (sh == 1) b >>= amt;
                    else { err = "orr shift"; return fail(pc); }
                }
                (void)bits;
                set(rd, a | b, sf);
            } else if ((w & 0x7F800000u) == 0x32000000u) {                       // ORR (immediate)
                if (!get(rn, false, a)) return fail(pc);
                set(rd, a | decode_bitmask((w >> 22) & 1, (w >> 16) & 63, (w >> 10) & 63, sf), sf, true);
            } else if ((w & 0x1F000000u) == 0x11000000u && !((w >> 23) & 1)) {   // ADD/SUB(S) (immediate)
                const bool sub = (w >> 30) & 1, setf = (w >> 29) & 1;
                uint64_t imm = (w >> 10) & 0xFFF;
                if ((w >> 22) & 1) imm <<= 12;
                if (!get(rn, true, a)) return fail(pc);
                uint64_t r;
                if (sf) {
                    r = sub ? a - imm : a + imm;
                    if (setf) {
                        nf = (r >> 63) & 1; zf = r == 0;
                        cf = sub ? a >= imm : r < a;
                        const uint64_t bb = sub ? ~imm : imm;
                        vf = (~(a ^ bb) & (a ^ r)) >> 63;
                    }
                } else {
                    const uint32_t a32 = (uint32_t)a, i32 = (uint32_t)imm;
                    const uint32_t r32 = sub ? a32 - i32 : a32 + i32;
                    r = r32;
                    if (setf) {
                        nf = (r32 >> 31) & 1; zf = r32 == 0;
                        cf = sub ? a32 >= i32 : r32 < a32;
                        const uint32_t bb = sub ? ~i32 : i32;
                        vf = (~(a32 ^ bb) & (a32 ^ r32)) >> 31;
                    }
                }
                if (setf) { flags = true; set(rd, r, sf); }
                else set(rd, r, sf, true);
            } else if ((w & 0x7FE00C00u) == 0x1A800000u) {                       // CSEL
                const unsigned rm = (w >> 16) & 31, c = (w >> 12) & 15;
                if (!flags) { err = "csel without flags"; return fail(pc); }
                const bool t = cond(c);
                if (!get(t ? rn : rm, false, a)) return fail(pc);
                set(rd, a, sf);
            } else if ((w & 0x3B000000u) == 0x39000000u || (w & 0x3B200C00u) == 0x38000000u) {
                // LDR/STR (unsigned immediate) / LDUR/STUR (unscaled), GP or SIMD&FP
                const bool simd = (w >> 26) & 1, uimm = (w & 0x3B000000u) == 0x39000000u;
                unsigned size = (w >> 30) & 3;
                const unsigned opc = (w >> 22) & 3;
                int nbytes = 1 << size;
                if (simd && (opc & 2)) nbytes = 16;
                int64_t off;
                if (uimm) off = (int64_t)((w >> 10) & 0xFFF) * nbytes;
                else { off = (w >> 12) & 0x1FF; if (off & 0x100) off -= 0x200; }
                if (!get(rn, true, a)) return fail(pc);
                const uint64_t addr = a + off;
                const bool is_load = simd ? (opc & 1) : (opc != 0);
                if (simd) {
                    if (!is_load) unstore(addr, nbytes);                         // vector data: not tracked
                } else if (!is_load) {
                    if (rd == 31) store(addr, nbytes, 0);
                    else if (!def[rd]) unstore(addr, nbytes);
                    else store(addr, nbytes, x[rd]);
                } else {
                    if (opc != 1) { undef(rd); continue; }                       // sign-extending loads
                    uint64_t v;
                    if (load(addr, nbytes, v)) set(rd, v, nbytes == 8);
                    else { err.clear(); undef(rd); }
                }
            } else if ((w & 0x3E000000u) == 0x28000000u && !((w >> 26) & 1) && ((w >> 23) & 3) == 2) {
                // LDP/STP (signed offset), GP
                const bool l = (w >> 22) & 1, x64 = (w >> 31) & 1;
                const int n = x64 ? 8 : 4;
                int64_t imm = (w >> 15) & 0x7F;
                if (imm & 0x40) imm -= 0x80;
                const unsigned rt2 = (w >> 10) & 31;
                if (!get(rn, true, a)) return fail(pc);
                const uint64_t addr = a + imm * n;
                if (!l) {
                    const unsigned rr[2] = {rd, rt2};
                    for (int k = 0; k < 2; ++k) {
                        if (rr[k] == 31) store(addr + k * n, n, 0);
                        else if (!def[rr[k]]) unstore(addr + k * n, n);
                        else store(addr + k * n, n, x[rr[k]]);
                    }
                } else {
                    const unsigned rr[2] = {rd, rt2};
                    for (int k = 0; k < 2; ++k) {
                        uint64_t v;
                        if (load(addr + k * n, n, v)) set(rr[k], v, x64);
                        else { err.clear(); undef(rr[k]); }
                    }
                }
            } else if ((w & 0x7C000000u) == 0x14000000u || (w & 0x7E000000u) == 0x34000000u ||
                       (w & 0x7E000000u) == 0x36000000u || (w & 0xFF000010u) == 0x54000000u) {
                // B/BL, CBZ/CBNZ, TBZ/TBNZ, B.cond: straight-line ranges only
                if ((w & 0xFC000000u) == 0x94000000u) { err = "call in range"; return fail(pc); }
            } else if ((w & 0x9F800000u) == 0x0F000000u || (w & 0x9FE08400u) == 0x0E000400u ||
                       ((w >> 26) & 7) == 7) {
                // SIMD / FP data processing: no GP result
            } else {
                undef(rd);
            }
        }
        return true;
    }

private:
    bool fail(uint64_t pc) {
        char b[64];
        std::snprintf(b, sizeof b, " at %#llx", (unsigned long long)pc);
        err += b;
        return false;
    }
};

// ================================================================================================================
// ceres::Solve replica for the line fit (TrustRegionMinimizer + LevenbergMarquardtStrategy + jacobi scaling +
// SparseNormalCholeskySolver with CHOLMOD simplicial LDL', natural order, 2 parameter blocks of size 1).
// ================================================================================================================
struct CeresOpts {
    double radius0 = 1e4, max_radius = 1e16, min_radius = 1e-32, min_rel_decrease = 1e-3;
    double min_diag = 1e-6, max_diag = 1e32, ftol = 1e-6, gtol = 1e-10, ptol = 1e-8;
    int max_iter = 50, max_invalid = 5;
};

// Eigen redux sum of n doubles (16-byte aligned, packets of 2, two accumulators)
double eigen_sum(const std::vector<double>& v) {
    const int n = (int)v.size();
    if (n == 0) return 0.0;
    const int asz = n / 2 * 2, asz2 = n / 4 * 4;
    if (asz == 0) return v[0];
    double p0[2] = {v[0], v[1]}, p1[2];
    if (asz > 2) {
        p1[0] = v[2]; p1[1] = v[3];
        for (int i = 4; i < asz2; i += 4) {
            p0[0] = p0[0] + v[i]; p0[1] = p0[1] + v[i + 1];
            p1[0] = p1[0] + v[i + 2]; p1[1] = p1[1] + v[i + 3];
        }
        p0[0] = p0[0] + p1[0]; p0[1] = p0[1] + p1[1];
        if (asz > asz2) { p0[0] = p0[0] + v[asz2]; p0[1] = p0[1] + v[asz2 + 1]; }
    }
    double r = p0[0] + p0[1];
    for (int i = asz; i < n; ++i) r = r + v[i];
    return r;
}

struct LineProblem {
    std::vector<double> X, Y;
    int evals = 0;
    CcmFitInfo* info = nullptr;

    // ResidualBlock / ProgramEvaluator: r = y - (b + a x); cost = sum 0.5 r^2; J = (-x, -1); g += J^T r
    void eval(const double p[2], std::vector<double>& r, double& cost, std::vector<double>* J, double* g) {
        const int n = (int)X.size();
        r.resize(n);
        cost = 0.0;
        if (g) g[0] = g[1] = 0.0;
        if (J) J->resize(2 * n);
        for (int i = 0; i < n; ++i) {
            r[i] = Y[i] - (p[1] + p[0] * X[i]);
            cost += 0.5 * (r[i] * r[i]);
            if (J) {
                const double j0 = 0.0 - (X[i] + 0.0), j1 = 0.0 - 1.0;
                (*J)[2 * i] = j0;
                (*J)[2 * i + 1] = j1;
                if (g) { g[0] += j0 * r[i]; g[1] += j1 * r[i]; }
            }
        }
        ++evals;
    }
};

double norm2(double a, double b) { return std::sqrt(a * a + b * b); }

bool ceres_line_fit(LineProblem& P, double sol[2], CcmFitInfo* info, std::string& err) {
    const CeresOpts O;
    const int n = (int)P.X.size();
    double x[2] = {0.0, 0.0};
    std::vector<double> r, J, rc;
    double cost, g[2];
    P.eval(x, r, cost, &J, g);
    // jacobi scaling from the iteration-0 jacobian
    double scale[2] = {0.0, 0.0};
    for (int i = 0; i < n; ++i)
        for (int k = 0; k < 2; ++k) scale[k] += J[2 * i + k] * J[2 * i + k];
    for (int k = 0; k < 2; ++k) scale[k] = 1.0 / (1.0 + std::sqrt(scale[k]));
    auto scale_cols = [&](std::vector<double>& M) {
        for (int i = 0; i < n; ++i)
            for (int k = 0; k < 2; ++k) M[2 * i + k] = M[2 * i + k] * scale[k];
    };
    scale_cols(J);
    auto grad_max = [&](const double* gg) {
        double m = 0.0;
        for (int k = 0; k < 2; ++k) {
            const double v = std::fabs(x[k] - (x[k] + (-gg[k])));
            m = std::max(m, v);
        }
        return m;
    };
    double gmax = grad_max(g);
    double x_norm = norm2(x[0], x[1]);
    double radius = O.radius0, decrease = 2.0;
    bool reuse_diag = false, step_ok = true;
    double diag[2] = {0.0, 0.0};
    int invalid = 0;
    std::string term;
    for (int it = 0;; ++it) {
        // FinalizeIterationAndCheckIfMinimizerCanContinue
        if (it >= O.max_iter) { term = "max iterations"; break; }
        if (step_ok && gmax <= O.gtol) { term = "gradient tolerance"; break; }
        if (radius < O.min_radius) { term = "min radius"; break; }
        // LevenbergMarquardtStrategy::ComputeStep
        if (!reuse_diag) {
            diag[0] = diag[1] = 0.0;
            for (int i = 0; i < n; ++i)
                for (int k = 0; k < 2; ++k) diag[k] += J[2 * i + k] * J[2 * i + k];
            for (int k = 0; k < 2; ++k) diag[k] = std::min(std::max(diag[k], O.min_diag), O.max_diag);
        }
        const double D[2] = {std::sqrt(diag[0] / radius), std::sqrt(diag[1] / radius)};
        double rhs[2] = {0.0, 0.0};
        for (int i = 0; i < n; ++i)
            for (int k = 0; k < 2; ++k) rhs[k] += J[2 * i + k] * r[i];
        double a11 = 0.0, a12 = 0.0, a22 = 0.0;
        for (int i = 0; i < n; ++i) {
            a11 += J[2 * i] * J[2 * i];
            a12 += J[2 * i] * J[2 * i + 1];
            a22 += J[2 * i + 1] * J[2 * i + 1];
        }
        a11 += D[0] * D[0];
        a22 += D[1] * D[1];
        // CHOLMOD simplicial LDL' (rowfac) + solve (L, then D L')
        const double d0 = a11, l = a12 / d0, d1 = a22 - l * a12;
        bool valid = d0 > 0.0 && d1 > 0.0;
        double st[2] = {0.0, 0.0};
        if (valid) {
            const double y0 = rhs[0], y1 = rhs[1] - l * y0;
            const double s1 = y1 / d1;
            const double s0 = y0 / d0 - l * s1;
            st[0] = -s0; st[1] = -s1;
            valid = std::isfinite(st[0]) && std::isfinite(st[1]);
        }
        reuse_diag = true;
        double mcc = 0.0;
        if (valid) {
            // model cost change = -(J step) . (r + (J step) / 2)
            std::vector<double> pr(n);
            for (int i = 0; i < n; ++i) {
                double m = 0.0;
                m += J[2 * i] * st[0];
                m += J[2 * i + 1] * st[1];
                pr[i] = m * (r[i] + m / 2.0);
            }
            mcc = -eigen_sum(pr);
            valid = mcc > 0.0;
        }
        if (!valid) {
            if (++invalid > O.max_invalid) { term = "too many invalid steps"; err = "ccm line fit: " + term; return false; }
            radius = radius / decrease;
            decrease *= 2.0;
            step_ok = false;
            continue;
        }
        invalid = 0;
        const double delta[2] = {st[0] * scale[0], st[1] * scale[1]};
        const double cand[2] = {x[0] + delta[0], x[1] + delta[1]};
        double ccost;
        P.eval(cand, rc, ccost, nullptr, nullptr);
        if (!std::isfinite(ccost)) ccost = DBL_MAX;
        if (info) { info->candidates.push_back(cand[0]); info->candidates.push_back(cand[1]); }
        // ParameterToleranceReached
        const double step_norm = norm2(x[0] - cand[0], x[1] - cand[1]);
        if (step_norm <= O.ptol * (x_norm + O.ptol)) { term = "parameter tolerance"; break; }
        // FunctionToleranceReached
        if (std::fabs(cost - ccost) <= O.ftol * cost) { term = "function tolerance"; break; }
        // IsStepSuccessful
        const double q = ccost >= DBL_MAX ? -DBL_MAX : (cost - ccost) / mcc;
        if (q > O.min_rel_decrease) {
            x[0] = cand[0]; x[1] = cand[1];
            x_norm = norm2(x[0], x[1]);
            P.eval(x, r, cost, &J, g);
            scale_cols(J);
            gmax = grad_max(g);
            step_ok = true;
            radius = radius / std::max(1.0 / 3.0, 1.0 - std::pow(2.0 * q - 1.0, 3));
            radius = std::min(O.max_radius, radius);
            decrease = 2.0;
            reuse_diag = false;
        } else {
            radius = radius / decrease;
            decrease *= 2.0;
            step_ok = false;
        }
        if (info) info->iterations = it + 1;
    }
    sol[0] = x[0];
    sol[1] = x[1];
    if (info) { info->a = x[0]; info->b = x[1]; info->termination = term; info->evaluations = P.evals; }
    return true;
}

// ================================================================================================================
// libc++ std::sort (0x1f02970) for the 48-byte entries, comparator: CCT key ascending
// ================================================================================================================
struct ByCct {
    const uint32_t* cct;
    uint32_t key(const CcmLight& e) const { return (uint32_t)e.id <= 7u ? cct[e.id] : 0u; }
    bool operator()(const CcmLight& a, const CcmLight& b) const { return key(a) < key(b); }
};

// libc++ (pre-LLVM 16) __sort3/4/5, __insertion_sort_3, __insertion_sort_incomplete, __introsort; the entry is
// not trivially copyable (Eigen::Matrix3f member) -> insertion-sort limit 6, ninther from 1000 elements.
using It = CcmLight*;
unsigned sort3(It x, It y, It z, const ByCct& c) {
    unsigned r = 0;
    if (!c(*y, *x)) {
        if (!c(*z, *y)) return r;
        std::swap(*y, *z);
        r = 1;
        if (c(*y, *x)) { std::swap(*x, *y); r = 2; }
        return r;
    }
    if (c(*z, *y)) { std::swap(*x, *z); return 1; }
    std::swap(*x, *y);
    r = 1;
    if (c(*z, *y)) { std::swap(*y, *z); r = 2; }
    return r;
}
unsigned sort4(It a, It b, It cc, It d, const ByCct& c) {
    unsigned r = sort3(a, b, cc, c);
    if (c(*d, *cc)) {
        std::swap(*cc, *d); ++r;
        if (c(*cc, *b)) {
            std::swap(*b, *cc); ++r;
            if (c(*b, *a)) { std::swap(*a, *b); ++r; }
        }
    }
    return r;
}
unsigned sort5(It a, It b, It cc, It d, It e, const ByCct& c) {
    unsigned r = sort4(a, b, cc, d, c);
    if (c(*e, *d)) {
        std::swap(*d, *e); ++r;
        if (c(*d, *cc)) {
            std::swap(*cc, *d); ++r;
            if (c(*cc, *b)) {
                std::swap(*b, *cc); ++r;
                if (c(*b, *a)) { std::swap(*a, *b); ++r; }
            }
        }
    }
    return r;
}
void insertion_sort3(It f, It l, const ByCct& c) {
    It j = f + 2;
    sort3(f, f + 1, j, c);
    for (It i = j + 1; i != l; ++i) {
        if (c(*i, *j)) {
            CcmLight t = *i;
            It k = j;
            j = i;
            do { *j = *k; j = k; } while (j != f && c(t, *--k));
            *j = t;
        }
        j = i;
    }
}
bool insertion_sort_incomplete(It f, It l, const ByCct& c) {
    switch (l - f) {
        case 0: case 1: return true;
        case 2: if (c(*(l - 1), *f)) std::swap(*f, *(l - 1)); return true;
        case 3: sort3(f, f + 1, l - 1, c); return true;
        case 4: sort4(f, f + 1, f + 2, l - 1, c); return true;
        case 5: sort5(f, f + 1, f + 2, f + 3, l - 1, c); return true;
        default: break;
    }
    It j = f + 2;
    sort3(f, f + 1, j, c);
    unsigned count = 0;
    for (It i = j + 1; i != l; ++i) {
        if (c(*i, *j)) {
            CcmLight t = *i;
            It k = j;
            j = i;
            do { *j = *k; j = k; } while (j != f && c(t, *--k));
            *j = t;
            if (++count == 8) return ++i == l;
        }
        j = i;
    }
    return true;
}
void introsort(It first, It last, const ByCct& c) {
    const ptrdiff_t limit = 6;
    while (true) {
    restart:
        const ptrdiff_t len = last - first;
        switch (len) {
            case 0: case 1: return;
            case 2: if (c(*(last - 1), *first)) std::swap(*first, *(last - 1)); return;
            case 3: sort3(first, first + 1, last - 1, c); return;
            case 4: sort4(first, first + 1, first + 2, last - 1, c); return;
            case 5: sort5(first, first + 1, first + 2, first + 3, last - 1, c); return;
            default: break;
        }
        if (len <= limit) { insertion_sort3(first, last, c); return; }
        It m = first, lm1 = last - 1;
        unsigned n_swaps;
        if (len >= 1000) {
            ptrdiff_t delta = len / 2;
            m += delta;
            delta /= 2;
            n_swaps = sort5(first, first + delta, m, m + delta, lm1, c);
        } else {
            m += len / 2;
            n_swaps = sort3(first, m, lm1, c);
        }
        It i = first, j = lm1;
        if (!c(*i, *m)) {
            while (true) {
                if (i == --j) {
                    ++i;
                    j = last;
                    if (!c(*first, *--j)) {
                        while (true) {
                            if (i == j) return;
                            if (c(*first, *i)) { std::swap(*i, *j); ++n_swaps; ++i; break; }
                            ++i;
                        }
                    }
                    if (i == j) return;
                    while (true) {
                        while (!c(*first, *i)) ++i;
                        while (c(*first, *--j)) {}
                        if (i >= j) break;
                        std::swap(*i, *j);
                        ++n_swaps;
                        ++i;
                    }
                    first = i;
                    goto restart;
                }
                if (c(*j, *m)) { std::swap(*i, *j); ++n_swaps; break; }
            }
        }
        ++i;
        if (i < j) {
            while (true) {
                while (c(*i, *m)) ++i;
                while (!c(*--j, *m)) {}
                if (i > j) break;
                std::swap(*i, *j);
                ++n_swaps;
                if (m == i) m = j;
                ++i;
            }
        }
        if (i != m && c(*m, *i)) { std::swap(*i, *m); ++n_swaps; }
        if (n_swaps == 0) {
            const bool fs = insertion_sort_incomplete(first, i, c);
            if (insertion_sort_incomplete(i + 1, last, c)) {
                if (fs) return;
                last = i;
                continue;
            } else if (fs) {
                first = ++i;
                continue;
            }
        }
        if (i - first < last - i) {
            introsort(first, i, c);
            first = ++i;
        } else {
            introsort(i + 1, last, c);
            last = i;
        }
    }
}

void libcxx_sort(std::vector<CcmLight>& v, const uint32_t cct[8]) {
    if (v.size() > 1) introsort(v.data(), v.data() + v.size(), ByCct{cct});
}

inline void project(const CcmLine& L, const float x[2], float p[2]) {
    const float u0 = L.d[0] * (x[0] - L.o[0]), u1 = L.d[1] * (x[1] - L.o[1]);
    const float t = u0 + u1;
    p[0] = L.o[0] + L.d[0] * t;
    p[1] = L.o[1] + L.d[1] * t;
}

inline float dot_from(const float d[2], const float a[2], const float o[2]) {
    const float u0 = d[0] * (a[0] - o[0]), u1 = d[1] * (a[1] - o[1]);
    return u0 + u1;
}

// 0x1f0249c: matrix along the line at p
void line_matrix(const CcmLine& L, const float p[2], float out[9]) {
    const auto& E = L.entries;
    const int n = (int)E.size();
    if (n == 0) { std::fill(out, out + 9, 0.f); return; }      // (Google: reads past an empty vector)
    const float* o = E[0].pt;
    const float t = dot_from(L.d, p, o);
    int cnt = 0;
    if (!(t < dot_from(L.d, o, o))) {
        cnt = 1;
        for (int k = 1; k < n; ++k) {
            if (t < dot_from(L.d, E[k].pt, o)) break;
            ++cnt;
        }
    }
    if (cnt == 0) { std::memcpy(out, E[0].m, 36); return; }
    if (cnt == n) { std::memcpy(out, E[n - 1].m, 36); return; }
    const CcmLight& lo = E[cnt - 1];
    const CcmLight& hi = E[cnt];
    const float tl = dot_from(L.d, lo.pt, o), th = dot_from(L.d, hi.pt, o);
    const float al = (t - tl) / (th - tl);
    const float be = 1.f - al;
    const float r0 = be * lo.m[0] + al * hi.m[0], r1 = be * lo.m[1] + al * hi.m[1];
    const float r2 = be * lo.m[2] + al * hi.m[2];
    const float r6 = be * lo.m[6] + al * hi.m[6], r7 = be * lo.m[7] + al * hi.m[7];
    const float r8 = be * lo.m[8] + al * hi.m[8];
    out[0] = r0; out[1] = r1; out[2] = r2;
    out[3] = (1.f - r0) - r6;
    out[4] = (1.f - r1) - r7;
    out[5] = (1.f - r2) - r8;
    out[6] = r6; out[7] = r7; out[8] = r8;
}

bool load_cct(const Lib& lib, uint32_t cct[8], std::string& err) {
    // the sort comparator's key table: adrp x25 / add x25 at 0x1f02990 / 0x1f029a8 (0x1f02970 = std::sort)
    const uint64_t a = lib.adrp_target(0x1F02990, 0x1F029A8);
    for (int i = 0; i < 8; ++i) cct[i] = lib.at<uint32_t>(a + 4 * i);
    if (cct[0] != 6500u || cct[2] != 2800u) { err = "ccm: unexpected CCT table in the library"; return false; }
    return true;
}

}  // namespace

// ---------------------------------------------------------------------------------------------------------------

bool ccm_load_matrices(const Lib& lib, int sensor_id, std::vector<CcmLight>& m7, std::string& err) {
    MiniA64 cpu;
    const uint64_t SP = 0x7000000000ull, ENT = 0x5000000000ull;
    cpu.set(31, SP, true, true);
    cpu.set(29, (uint32_t)sensor_id, false);           // w29 = StaticMetadata+0x60 (ldr w29 at 0x1ef7ee0)
    cpu.store(SP + 0x230, 8, ENT);                     // lights vector data pointer (begin)
    // blueline branch: device checks at 0x1ef7ef8 (false) -> 0x1ef8464 (false) -> 0x1ef88a4 (true)
    if (!cpu.run(lib, 0x1EF88B8, 0x1EF8D10) || !cpu.run(lib, 0x1EF8ED4, 0x1EF90B4)) {
        err = "ccm_load_matrices: " + cpu.err;
        return false;
    }
    // number of lights: the copy loop bound (cmp x21, #7 at 0x1ef8ec0)
    const uint32_t wc = lib.insn(0x1EF8EC0);
    const int n = (int)((wc >> 10) & 0xFFF);
    if ((wc & 0xFF80001Fu) != 0xF100001Fu || n < 3 || n > 16) { err = "ccm_load_matrices: light count"; return false; }
    m7.assign(n, CcmLight());
    for (int i = 0; i < n; ++i) {
        m7[i].id = i;
        for (int k = 0; k < 9; ++k) {
            uint64_t v;
            if (!cpu.load(ENT + 0x30 * i + 0xC + 4 * k, 4, v)) {
                err = "ccm_load_matrices: matrix element not materialised";
                return false;
            }
            const uint32_t u = (uint32_t)v;
            std::memcpy(&m7[i].m[k], &u, 4);
        }
    }
    return true;
}

bool ccm_fit_line(const std::vector<CcmLight>& lights, const uint32_t cct[8], CcmLine& line, CcmFitInfo* info,
                  std::string& err) {
    line = CcmLine();
    if (lights.size() < 3) { err = "ccm: lights.size() > 2 failed"; return false; }
    LineProblem P;
    for (const auto& l : lights) {
        if (l.id == 4 || l.id == 8) continue;
        P.X.push_back((double)l.pt[0]);
        P.Y.push_back((double)l.pt[1]);
    }
    if (P.X.size() < 2) { err = "ccm: fewer than 2 residual blocks"; return false; }
    double s[2];
    if (!ceres_line_fit(P, s, info, err)) return false;
    const double a = s[0], b = s[1];
    if (std::isnan(a)) { err = "ccm: slope is NaN"; return false; }
    if (!(std::fabs(0.0 - a) > 0x1p-23)) { err = "ccm: slope ~ 0"; return false; }
    if (!(std::fabs(a) < (double)FLT_MAX)) { err = "ccm: slope too large"; return false; }
    const float fb = (float)b;
    const float fx = (float)((-b) / a);
    float d0 = fx - 0.f, d1 = 0.f - fb;
    const float n2 = d0 * d0 + d1 * d1;
    if (n2 > 0.f) {
        const float sn = std::sqrt(n2);
        d0 = d0 / sn;
        d1 = d1 / sn;
    }
    line.o[0] = 0.f;
    line.o[1] = fb;
    line.d[0] = d0;
    line.d[1] = d1;
    for (const auto& l : lights) {
        if (l.id == 4 || l.id == 8) continue;
        CcmLight e = l;
        project(line, l.pt, e.pt);
        line.entries.push_back(e);
    }
    libcxx_sort(line.entries, cct);
    return true;
}

bool ccm_init_lights(const Lib& lib, const std::vector<CcmLight>& lights, CcmTable& t, std::string& err) {
    t = CcmTable();
    if (!load_cct(lib, t.cct, err)) return false;
    t.lights = lights;
    for (const auto& l : lights)
        if (l.id == 8 || l.id == 4) t.table.push_back(l);
    if (!ccm_fit_line(lights, t.cct, t.line, &t.fit, err)) return false;
    t.init = true;
    return true;
}

bool ccm_init_points(const Lib& lib, const std::vector<float>& X, CcmTable& t, std::string& err, int sensor_id) {
    std::vector<CcmLight> L;
    if (!ccm_load_matrices(lib, sensor_id, L, err)) return false;
    const int n = (int)X.size() / 2;
    if (n < (int)L.size()) { err = "ccm: fewer calibration points than lights"; return false; }
    for (size_t i = 0; i < L.size(); ++i) {
        L[i].pt[0] = X[i];
        L[i].pt[1] = X[n + i];
    }
    return ccm_init_lights(lib, L, t, err);
}

bool ccm_init(const Lib& lib, CcmTable& t, std::string& err, int sensor_id) {
    ColorTransform ct;
    if (!ct_init(lib, ct, err)) return false;
    return ccm_init_points(lib, ct.X, t, err, sensor_id);
}

void ccm_interp(const CcmTable& t, const float x[2], float out[9], float* signed_dist) {
    float p[2];
    project(t.line, x, p);
    const float e0 = p[0] - x[0], e1 = p[1] - x[1];
    float best = e0 * e0 + e1 * e1;
    if (signed_dist) {
        const float s = std::sqrt(best);
        *signed_dist = x[1] > p[1] ? s : -s;
    }
    int idx = -1;
    for (size_t k = 0; k < t.table.size(); ++k) {
        const float f0 = t.table[k].pt[0] - x[0], f1 = t.table[k].pt[1] - x[1];
        const float dk = f0 * f0 + f1 * f1;
        if (dk < best) { best = dk; idx = (int)k; }
    }
    if (idx >= 0) std::memcpy(out, t.table[idx].m, 36);
    else line_matrix(t.line, p, out);
}

void ccm_gains(float r, float b, float gains[4], float x[2]) {
    const float mn = b < r ? b : r;
    const float m = std::fmin(mn, 1.f);
    gains[0] = r / m;
    gains[1] = 1.f / m;
    gains[2] = gains[1];
    gains[3] = b / m;
    x[0] = libm_logf(r);
    x[1] = libm_logf(b);
}

void ccm_rgb2rgb(const float out[9], float rgb2rgb[9]) {
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j) rgb2rgb[3 * i + j] = out[3 * j + i];
}

}  // namespace awb
}  // namespace f84
