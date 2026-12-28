// RCam 7.1.015 Low Light AWB illuminant CCM, clean-room reproduction. See awb71_ccm.h.
// Built with -ffp-contract=off: the reference's code here has no fused multiply-adds (checked against the emulator).
#include "awb71_ccm.h"

#include <algorithm>
#include <cfloat>
#include <cmath>
#include <cstring>
#include <map>

#include "awb71_arm.h"
#include "awb71_ct.h"

namespace f71 {
namespace awb {

namespace {

using namespace arm;

// ================================================================================================================
// Per-illuminant matrices: a tiny AArch64 interpreter over the ctor's literal code. The compiler materialised the
// 63 floats with ADRP + LDR q/d (constant pool), MOVZ/MOVK pairs and two outlined leaf helpers, and stored them to
// the stack block sp+0x1a0. We execute that code (following B / BL / RET and the sensor-id CBZ) with a GP + SIMD
// register file and a byte-granular stack, then read the block back.
// ================================================================================================================
class MiniA64 {
public:
    uint64_t x[32] = {0};
    bool def[32] = {false};
    uint8_t v[32][16] = {{0}};
    bool vdef[32][16] = {{false}};
    std::map<uint64_t, uint8_t> mem;      // tracked (stack) memory
    std::string err;
    uint64_t sp_lo = 0, sp_hi = 0;        // stack window: loads outside it read the library image

    bool get(unsigned r, bool sp_ctx, uint64_t& val) {
        if (r == 31 && !sp_ctx) { val = 0; return true; }
        if (!def[r]) { err = "undefined register x" + std::to_string(r); return false; }
        val = x[r];
        return true;
    }
    void set(unsigned r, uint64_t val, bool sf, bool sp_ctx = false) {
        if (r == 31 && !sp_ctx) return;
        x[r] = sf ? val : (val & 0xFFFFFFFFull);
        def[r] = true;
    }
    bool load(const Lib& lib, uint64_t a, int n, uint8_t* out, bool* d) {
        if (a >= sp_lo && a + n <= sp_hi) {
            for (int i = 0; i < n; ++i) {
                auto it = mem.find(a + i);
                d[i] = it != mem.end();
                out[i] = d[i] ? it->second : 0;
            }
            return true;
        }
        if (a + n > lib.size()) { err = "load outside the library image"; return false; }
        if (!lib.read(a, out, n)) { err = "library read"; return false; }
        for (int i = 0; i < n; ++i) d[i] = true;
        return true;
    }
    bool store(uint64_t a, int n, const uint8_t* in, const bool* d) {
        if (!(a >= sp_lo && a + n <= sp_hi)) { err = "store outside the stack"; return false; }
        for (int i = 0; i < n; ++i) {
            if (d[i]) mem[a + i] = in[i];
            else mem.erase(a + i);
        }
        return true;
    }
    static uint64_t decode_bitmask(unsigned N, unsigned immr, unsigned imms, bool sf) {
        const unsigned vv = (N << 6) | (~imms & 63);
        int len = 6;
        while (len >= 0 && !((vv >> len) & 1)) --len;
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
    // one register transfer (GP or SIMD&FP) of nbytes between register t and memory at addr
    bool xfer(const Lib& lib, bool simd, bool is_load, unsigned t, uint64_t addr, int nbytes, bool x64) {
        uint8_t buf[16];
        bool d[16];
        if (is_load) {
            if (!load(lib, addr, nbytes, buf, d)) return false;
            if (simd) {
                for (int i = 0; i < 16; ++i) {
                    v[t][i] = i < nbytes ? buf[i] : 0;
                    vdef[t][i] = i < nbytes ? d[i] : true;
                }
            } else {
                uint64_t val = 0;
                bool all = true;
                for (int i = 0; i < nbytes; ++i) { val |= (uint64_t)buf[i] << (8 * i); all = all && d[i]; }
                if (all) set(t, val, x64);
                else if (t != 31) def[t] = false;
            }
            return true;
        }
        if (simd) {
            std::memcpy(buf, v[t], 16);
            for (int i = 0; i < 16; ++i) d[i] = vdef[t][i];
        } else {
            uint64_t val = 0;
            bool dd = true;
            if (t != 31) { val = x[t]; dd = def[t]; }
            for (int i = 0; i < nbytes; ++i) { buf[i] = (uint8_t)(val >> (8 * i)); d[i] = dd; }
        }
        return store(addr, nbytes, buf, d);
    }

    // executes from pc until pc == stop (following B, BL / RET, CBZ / CBNZ on defined registers)
    bool run(const Lib& lib, uint64_t pc, uint64_t stop, int max_steps = 4096) {
        std::vector<uint64_t> calls;
        for (int step = 0; step < max_steps; ++step) {
            if (pc == stop && calls.empty()) return true;
            const uint32_t w = lib.insn(pc);
            const bool sf = (w >> 31) & 1;
            const unsigned rd = w & 31, rn = (w >> 5) & 31;
            uint64_t a, b;
            uint64_t next = pc + 4;
            if ((w & 0x9F000000u) == 0x90000000u) {                                   // ADRP
                int64_t imm = (int64_t)((((w >> 5) & 0x7FFFF) << 2) | ((w >> 29) & 3));
                if (imm & (1ll << 20)) imm -= 1ll << 21;
                set(rd, (pc & ~0xFFFull) + (uint64_t)(imm << 12), true);
            } else if (((w >> 23) & 0x3F) == 0x25) {                                  // MOVN / MOVZ / MOVK
                const unsigned opc = (w >> 29) & 3, hw = (w >> 21) & 3;
                const uint64_t imm = (uint64_t)((w >> 5) & 0xFFFF) << (16 * hw);
                if (opc == 0) set(rd, ~imm, sf);
                else if (opc == 2) set(rd, imm, sf);
                else if (opc == 3) {
                    if (!get(rd, false, a)) return fail(pc);
                    set(rd, (a & ~(0xFFFFull << (16 * hw))) | imm, sf);
                } else { err = "mov opc"; return fail(pc); }
            } else if ((w & 0x7F200000u) == 0x2A000000u) {                            // ORR (shifted register)
                const unsigned rm = (w >> 16) & 31, sh = (w >> 22) & 3, amt = (w >> 10) & 63;
                if (!get(rn, false, a) || !get(rm, false, b)) return fail(pc);
                if (!sf) b &= 0xFFFFFFFFull;
                if (amt) {
                    if (sh == 0) b <<= amt;
                    else if (sh == 1) b >>= amt;
                    else { err = "orr shift"; return fail(pc); }
                }
                set(rd, a | b, sf);
            } else if ((w & 0x7F800000u) == 0x32000000u) {                            // ORR (immediate)
                if (!get(rn, false, a)) return fail(pc);
                set(rd, a | decode_bitmask((w >> 22) & 1, (w >> 16) & 63, (w >> 10) & 63, sf), sf, true);
            } else if ((w & 0x7F000000u) == 0x11000000u && !((w >> 23) & 1)) {        // ADD (immediate), no flags
                uint64_t imm = (w >> 10) & 0xFFF;
                if ((w >> 22) & 1) imm <<= 12;
                if (!get(rn, true, a)) return fail(pc);
                set(rd, a + imm, sf, true);
            } else if ((w & 0x3B000000u) == 0x39000000u || (w & 0x3B200C00u) == 0x38000000u) {
                // LDR/STR (unsigned immediate) / LDUR/STUR (unscaled), GP or SIMD&FP
                const bool simd = (w >> 26) & 1, uimm = (w & 0x3B000000u) == 0x39000000u;
                const unsigned size = (w >> 30) & 3, opc = (w >> 22) & 3;
                int nbytes = 1 << size;
                if (simd && (opc & 2)) nbytes = 16;
                if (!simd && opc >= 2) { err = "sign-extending load"; return fail(pc); }
                int64_t off;
                if (uimm) off = (int64_t)((w >> 10) & 0xFFF) * nbytes;
                else { off = (w >> 12) & 0x1FF; if (off & 0x100) off -= 0x200; }
                if (!get(rn, true, a)) return fail(pc);
                const bool is_load = opc & 1;
                if (!xfer(lib, simd, is_load, rd, a + off, nbytes, size == 3)) return fail(pc);
            } else if ((w & 0x3A000000u) == 0x28000000u && ((w >> 23) & 3) == 2) {
                // LDP/STP (signed offset), GP or SIMD&FP
                const bool simd = (w >> 26) & 1, l = (w >> 22) & 1;
                const unsigned opc = (w >> 30) & 3;
                const int n = simd ? (4 << opc) : (opc == 2 ? 8 : 4);
                if (!simd && opc == 1) { err = "ldpsw"; return fail(pc); }
                int64_t imm = (w >> 15) & 0x7F;
                if (imm & 0x40) imm -= 0x80;
                const unsigned rt2 = (w >> 10) & 31;
                if (!get(rn, true, a)) return fail(pc);
                const uint64_t addr = a + imm * n;
                if (!xfer(lib, simd, l, rd, addr, n, n == 8) || !xfer(lib, simd, l, rt2, addr + n, n, n == 8))
                    return fail(pc);
            } else if ((w & 0x9FF8FC00u) == 0x0F00E400u && ((w >> 29) & 3) == 3) {   // MOVI Vd.2D, #imm
                const unsigned abc = (w >> 16) & 7, defgh = (w >> 5) & 31;
                const unsigned imm8 = (abc << 5) | defgh;
                uint64_t imm = 0;
                for (int i = 0; i < 8; ++i)
                    if ((imm8 >> i) & 1) imm |= 0xFFull << (8 * i);
                const int lanes = (w >> 30) & 1 ? 2 : 1;
                for (int i = 0; i < 16; ++i) {
                    v[rd][i] = i < 8 * lanes ? (uint8_t)(imm >> (8 * (i & 7))) : 0;
                    vdef[rd][i] = true;
                }
            } else if ((w & 0xBFE0FC00u) == 0x0EA01C00u && ((w >> 16) & 31) == rn) {  // MOV Vd, Vn (ORR alias)
                const int nb = (w >> 30) & 1 ? 16 : 8;
                for (int i = 0; i < 16; ++i) {
                    v[rd][i] = i < nb ? v[rn][i] : 0;
                    vdef[rd][i] = i < nb ? vdef[rn][i] : true;
                }
            } else if ((w & 0xFC000000u) == 0x14000000u || (w & 0xFC000000u) == 0x94000000u) {   // B / BL
                int64_t imm = w & 0x3FFFFFF;
                if (imm & (1ll << 25)) imm -= 1ll << 26;
                if ((w >> 31) & 1) {
                    if (calls.size() > 8) { err = "call depth"; return fail(pc); }
                    calls.push_back(pc + 4);
                }
                next = pc + imm * 4;
            } else if (w == 0xD65F03C0u) {                                             // RET
                if (calls.empty()) { err = "ret at top level"; return fail(pc); }
                next = calls.back();
                calls.pop_back();
            } else if ((w & 0x7E000000u) == 0x34000000u) {                             // CBZ / CBNZ
                if (!get(rd, false, a)) return fail(pc);
                if (!sf) a &= 0xFFFFFFFFull;
                int64_t imm = (w >> 5) & 0x7FFFF;
                if (imm & (1ll << 18)) imm -= 1ll << 19;
                const bool nz = (w >> 24) & 1;
                if ((a != 0) == nz) next = pc + imm * 4;
            } else {
                err = "unsupported instruction";
                return fail(pc);
            }
            pc = next;
        }
        err = "step limit";
        return false;
    }

private:
    bool fail(uint64_t pc) {
        char bb[64];
        std::snprintf(bb, sizeof bb, " at %#llx", (unsigned long long)pc);
        err += bb;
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
// libc++ std::sort (0xc62f94) for the 48-byte entries, comparator: projected pt.x ascending (float <)
// ================================================================================================================
struct ByX {
    bool operator()(const CcmLight& a, const CcmLight& b) const { return a.pt[0] < b.pt[0]; }
};

// libc++ (pre-LLVM 16) __sort3/4/5, __insertion_sort_3, __insertion_sort_incomplete, __introsort; the entry is
// not trivially copyable (Eigen::Matrix3f member) -> insertion-sort limit 6, ninther from 1000 elements.
using It = CcmLight*;
unsigned sort3(It x, It y, It z, const ByX& c) {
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
unsigned sort4(It a, It b, It cc, It d, const ByX& c) {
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
unsigned sort5(It a, It b, It cc, It d, It e, const ByX& c) {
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
void insertion_sort3(It f, It l, const ByX& c) {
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
bool insertion_sort_incomplete(It f, It l, const ByX& c) {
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
void introsort(It first, It last, const ByX& c) {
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

void libcxx_sort(std::vector<CcmLight>& v) {
    if (v.size() > 1) introsort(v.data(), v.data() + v.size(), ByX{});
}

// 0xc6417c dot (d . (a - o)): lane products, then FADDP
inline float dot_from(const float d[2], const float a[2], const float o[2]) {
    return Add(Mul(d[0], Sub(a[0], o[0])), Mul(d[1], Sub(a[1], o[1])));
}

// 0xc62f44: p = o + d * t, t = d . (x - o)
inline void project(const CcmLine& L, const float x[2], float p[2]) {
    const float t = dot_from(L.d, x, L.o);
    p[0] = Add(L.o[0], Mul(t, L.d[0]));
    p[1] = Add(L.o[1], Mul(t, L.d[1]));
}

// 0xc5d5bc: |a - b|^2 (lane squares, FADDP)
inline float sqdist(const float a[2], const float b[2]) {
    const float e0 = Sub(a[0], b[0]), e1 = Sub(a[1], b[1]);
    return Add(Mul(e0, e0), Mul(e1, e1));
}

// 0xc62a80: matrix along the line at p (entry index i from 0xc62944)
void line_matrix(const CcmTable& t, const float p[2], int i, float out[9]) {
    const auto& E = t.entries;
    const int n = (int)E.size();
    if (n == 0) { std::fill(out, out + 9, 0.f); return; }      // (the reference: reads outside an empty vector)
    if (i == 0) { std::memcpy(out, E[0].m, 36); return; }
    if (i == n) { std::memcpy(out, E[n - 1].m, 36); return; }
    const CcmLight& lo = E[i - 1];
    const CcmLight& hi = E[i];
    const float al = Div(Sub(p[0], lo.pt[0]), Sub(hi.pt[0], lo.pt[0]));
    const float be = Sub(1.f, al);
    for (int k = 0; k < 3; ++k) {
        const float r0 = Add(Mul(be, lo.m[k]), Mul(al, hi.m[k]));
        const float r2 = Add(Mul(be, lo.m[6 + k]), Mul(al, hi.m[6 + k]));
        out[k] = r0;
        out[6 + k] = r2;
        out[3 + k] = Sub(Sub(1.f, r0), r2);
    }
}

}  // namespace

// ---------------------------------------------------------------------------------------------------------------

bool ccm_load_matrices(const Lib& lib, int sensor_id, std::vector<CcmLight>& m7, std::string& err) {
    // blueline: 0xc5b98c cbz w22 (sensor id, ldr w22 at 0xc5b644) -> literal code -> join 0xc5bfac; the block is
    // handed to 0xc5cf9c at 0xc5bfbc (add x1, sp, #0x1a0 at 0xc5bfb4)
    const uint64_t kStart = 0xC5B98C, kStop = 0xC5BFBC;
    const uint32_t wcbz = lib.insn(kStart), wadd = lib.insn(0xC5BFB4), wbl = lib.insn(kStop);
    const uint32_t wldr = lib.insn(0xC5B644), wloop = lib.insn(0xC5BFF0), wx26 = lib.insn(0xC5B63C);
    if ((wcbz & 0xFF00001Fu) != 0x34000016u || (wadd & 0xFFC003FFu) != 0x910003E1u || (wbl >> 26) != 0x25 ||
        (wldr & 0xFFC003FFu) != 0xB9400296u || (wloop & 0xFF80001Fu) != 0xF100001Fu ||
        (wx26 & 0xFFC003FFu) != 0x910003FAu) {
        err = "ccm_load_matrices: unexpected code at the light-matrix block";
        return false;
    }
    const uint64_t blk = (wadd >> 10) & 0xFFF;
    const int n = (int)(((wloop >> 10) & 0xFFF) / 0x30);           // cmp x20, #0x150: lights x 48 bytes
    if (n < 3 || n > 16) { err = "ccm_load_matrices: light count"; return false; }
    MiniA64 cpu;
    const uint64_t SP = 0x7000000000ull;
    cpu.sp_lo = SP - 0x1000;
    cpu.sp_hi = SP + 0x1000;
    cpu.set(31, SP, true, true);
    cpu.set(22, (uint32_t)sensor_id, false);
    cpu.set(26, SP + ((wx26 >> 10) & 0xFFF), true);                 // add x26, sp, #0x1a0 at 0xc5b63c
    if (!cpu.run(lib, kStart, kStop)) { err = "ccm_load_matrices: " + cpu.err; return false; }
    m7.assign(n, CcmLight());
    for (int i = 0; i < n; ++i) {
        m7[i].id = i;
        uint8_t buf[36];
        bool d[36];
        cpu.load(lib, SP + blk + 0x24 * i, 36, buf, d);
        for (int k = 0; k < 36; ++k)
            if (!d[k]) { err = "ccm_load_matrices: matrix element not materialised"; return false; }
        std::memcpy(m7[i].m, buf, 36);
    }
    return true;
}

bool ccm_fit_line(const std::vector<CcmLight>& lights, CcmLine& line, CcmFitInfo* info, std::string& err) {
    line = CcmLine();
    LineProblem P;
    for (const auto& l : lights) {
        if (l.id == 4 || l.id == 8) continue;
        P.X.push_back((double)l.pt[0]);
        P.Y.push_back((double)l.pt[1]);
    }
    if (P.X.size() < 2) { err = "ccm: problem.NumResiduals() >= 2 failed"; return false; }
    double s[2];
    if (!ceres_line_fit(P, s, info, err)) return false;
    const double a = s[0], b = s[1];
    if (std::isnan(a)) { err = "ccm: slope is NaN"; return false; }
    if (!(std::fabs(0.0 - a) > (double)FLT_EPSILON)) { err = "ccm: slope ~ 0"; return false; }
    if (!(std::fabs(a) < (double)FLT_MAX)) { err = "ccm: slope too large"; return false; }
    const float o[2] = {0.f, (float)b};
    const float tg[2] = {(float)(-b / a), 0.f};
    const float e0 = Sub(tg[0], o[0]), e1 = Sub(tg[1], o[1]);
    const float n2 = Add(Mul(e0, e0), Mul(e1, e1));
    line.o[0] = o[0];
    line.o[1] = o[1];
    if (!(n2 > 0.f)) {                                              // b.le: unordered too
        line.d[0] = e0;
        line.d[1] = e1;
    } else {
        const float sn = Sqrt(n2);
        line.d[0] = Div(e0, sn);
        line.d[1] = Div(e1, sn);
    }
    return true;
}

bool ccm_init_lights(const std::vector<CcmLight>& lights, CcmTable& t, std::string& err) {
    t = CcmTable();
    t.lights = lights;
    if (!ccm_fit_line(lights, t.line, &t.fit, err)) return false;
    for (const auto& l : lights) {
        if (l.id == 4 || l.id == 8) {
            t.table.push_back(l);
        } else {
            CcmLight e = l;
            project(t.line, l.pt, e.pt);
            t.entries.push_back(e);
        }
    }
    libcxx_sort(t.entries);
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
    return ccm_init_lights(L, t, err);
}

bool ccm_init(const Lib& lib, CcmTable& t, std::string& err, int sensor_id) {
    ColorTransform ct;
    if (!ct_init(lib, ct, err)) return false;
    return ccm_init_points(lib, ct.X, t, err, sensor_id);
}

void ccm_interp(const CcmTable& t, const float x[2], float out[9], float* signed_dist) {
    float p[2];
    project(t.line, x, p);
    // 0xc62944: first entry with p.x < entry.x
    int idx = 0;
    while (idx < (int)t.entries.size() && !(p[0] < t.entries[idx].pt[0])) ++idx;
    float best = sqdist(p, x);
    if (signed_dist) *signed_dist = Mul(Sqrt(best), x[1] > p[1] ? 1.f : -1.f);
    int tk = -1;
    for (size_t k = 0; k < t.table.size(); ++k) {
        const float dk = sqdist(t.table[k].pt, x);
        if (dk < best) { best = dk; tk = (int)k; }
    }
    if (tk >= 0) std::memcpy(out, t.table[tk].m, 36);
    else line_matrix(t, p, idx, out);
}

void ccm_gains(float r, float b, float gains[4], float x[2]) {
    const float mn = b < r ? b : r;
    const float m = Fmin(mn, 1.f);
    gains[0] = Div(r, m);
    gains[1] = Div(1.f, m);
    gains[2] = gains[1];
    gains[3] = Div(b, m);
    x[0] = libm_logf(r);
    x[1] = libm_logf(b);
}

void ccm_rgb2rgb(const float out[9], float rgb2rgb[9]) {
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j) rgb2rgb[3 * i + j] = out[3 * j + i];
}

}  // namespace awb
}  // namespace f71
