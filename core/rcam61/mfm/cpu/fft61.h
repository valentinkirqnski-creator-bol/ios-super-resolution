// wfft16.h - 16x16 real<->complex FFTs with the exact float operation order of the Halide "apps/fft" algorithm
// (fft2d_r2c / fft2d_c2r, radix {4,4}, zip width 8) as compiled into RCam 7.1's WienerFilterRaw16x16 pipeline,
// including LLVM's fp-contraction of the twiddle products.  Our own implementation of the published Halide FFT
// recipe; twiddles are cos/sin of the float angle evaluated in double and rounded to float (Halide's constant
// folding).  Build with -ffp-contract=off: every fused multiply-add is explicit (std::fmaf).
#pragma once
#include <cmath>
#include <cstdint>
#include <vector>

namespace fft61 {

struct Cx {
    float re, im;
};
inline thread_local std::vector<Cx> *g_c2r_dbg = nullptr;   // debug: c2r intermediates

// expj(sign * 2 pi n / 16) for n = 0..9, angle computed in float as Halide does.
struct Twiddle16 {
    float re[10], im[10];
    // plain table, optionally times a float gain (c * gain)
    void make(int sign, float gain, bool apply_gain) {
        const float kPi = (float)3.14159265358979323846;
        for (int n = 0; n < 10; n++) {
            float x = (((float)(sign * 2) * kPi) * (float)n) / 16.0f;
            float c = (float)std::cos((double)x), s = (float)std::sin((double)x);
            re[n] = apply_gain ? c * gain : c;
            im[n] = apply_gain ? s * gain : s;
        }
    }
};

// Twiddle product x * W with one of LLVM's contraction shapes:
//   0: re = fma(-xi, wi, xr*wr), im = fma(xi, wr, xr*wi)
//   2: re = fma(-xi, wi, xr*wr), im = fma(xr, wi, xi*wr)
static inline Cx twmul(Cx x, float wr, float wi, int var) {
    Cx o;
    if (var == 2) {
        o.re = std::fmaf(-x.im, wi, x.re * wr);
        o.im = std::fmaf(x.re, wi, x.im * wr);
    } else if (var == 1) {
        o.re = std::fmaf(x.re, wr, -(x.im * wi));
        o.im = std::fmaf(x.im, wr, x.re * wi);
    } else if (var == 3) {
        o.re = std::fmaf(x.re, wr, -(x.im * wi));
        o.im = std::fmaf(x.re, wi, x.im * wr);
    } else if (var == 4) {
        o.re = x.re * wr - x.im * wi;
        o.im = x.re * wi + x.im * wr;
    } else {
        o.re = std::fmaf(-x.im, wi, x.re * wr);
        o.im = std::fmaf(x.im, wr, x.re * wi);
    }
    return o;
}

// Halide's radix-4 butterfly (sign -1 forward, +1 inverse)
static inline void dft4(const Cx x[4], Cx X[4], int sign) {
    Cx T0 = {x[0].re + x[2].re, x[0].im + x[2].im};
    Cx T2 = {x[1].re + x[3].re, x[1].im + x[3].im};
    X[0] = {T0.re + T2.re, T0.im + T2.im};
    X[2] = {T0.re - T2.re, T0.im - T2.im};
    Cx T1 = {x[0].re - x[2].re, x[0].im - x[2].im};
    Cx d = {x[1].re - x[3].re, x[1].im - x[3].im};
    Cx T3 = sign < 0 ? Cx{d.im, -d.re} : Cx{-d.im, d.re};   // d * j * sign
    X[1] = {T1.re + T3.re, T1.im + T3.im};
    X[3] = {T1.re - T3.re, T1.im - T3.im};
}

// fft_dim1 for N = 16, R = {4, 4}, in place on a strided complex vector.  Stage 2 multiplies r > 0 by the table W
// (gain folded in) and r == 0 by gain_r0 (exactly 1 = no multiply).
static inline void fft16(Cx *v, int stride, int sign, const Twiddle16 &W, float gain_r0, int var) {
    Cx y[16];
    for (int s = 0; s < 4; s++) {
        Cx a[4], A[4];
        for (int r = 0; r < 4; r++) a[r] = v[(s + 4 * r) * stride];
        dft4(a, A, sign);
        for (int r = 0; r < 4; r++) y[4 * s + r] = A[r];
    }
    for (int s = 0; s < 4; s++) {
        Cx a[4], A[4];
        for (int r = 0; r < 4; r++) {
            Cx x = y[s + 4 * r];
            if (r == 0)
                a[r] = gain_r0 == 1.0f ? x : Cx{x.re * gain_r0, x.im * gain_r0};
            else
                a[r] = twmul(x, W.re[r * s], W.im[r * s], var);
        }
        dft4(a, A, sign);
        for (int r = 0; r < 4; r++) v[(s + 4 * r) * stride] = A[r];
    }
}

// Halide fft2d_r2c with gain 1/2 (Fft2dDesc default for r2c in this pipeline): in[y][x] -> out[ky][kx], ky = 0..8.
static inline void r2c16(const float in[16][16], Cx out[9][16], int var1 = 0, int var2 = 0, float gain = 0.5f, int zw = 8, int var2r = -1) {
    static const Twiddle16 W1 = [] { Twiddle16 w; w.make(-1, 1.0f, false); return w; }();
    static thread_local Twiddle16 Wh;
    static thread_local float wh_gain = -1.0f;
    if (wh_gain != gain) { Wh.make(-1, gain, gain != 1.0f); wh_gain = gain; }
    // zip columns x and x + 8, DFT over y
    Cx z[16][8];
    for (int n1 = 0; n1 < 16; n1++)
        for (int n0 = 0; n0 < 8; n0++) {
            const int xc = (n0 / zw) * 2 * zw + n0 % zw;
            z[n1][n0] = {in[n1][xc], in[n1][xc + zw]};
        }
    for (int n0 = 0; n0 < 8; n0++) fft16(&z[0][n0], 8, -1, W1, 1.0f, var1);
    // unzip the two real transforms, ky = 0..8
    Cx u[9][16];
    for (int n1 = 0; n1 <= 8; n1++)
        for (int n0 = 0; n0 < 16; n0++) {
            int c = (n0 / (2 * zw)) * zw + n0 % zw;
            Cx Z = z[n1][c], S = z[(16 - n1) % 16][c];
            if ((n0 % (2 * zw)) < zw)
                u[n1][n0] = {Z.re + S.re, Z.im - S.im};
            else
                u[n1][n0] = {Z.im + S.im, -(Z.re - S.re)};
        }
    // rows ky = 0 and 8 are real: zip them into one, DFT over x (gain 1/2)
    Cx t[8][16];
    for (int n0 = 0; n0 < 16; n0++) t[0][n0] = {u[0][n0].re, u[8][n0].re};
    for (int n1 = 1; n1 < 8; n1++)
        for (int n0 = 0; n0 < 16; n0++) t[n1][n0] = u[n1][n0];
    for (int n1 = 0; n1 < 8; n1++) fft16(&t[n1][0], 1, -1, Wh, gain, (n1 == 0 || var2r < 0) ? var2 : var2r);
    for (int n1 = 0; n1 < 8; n1++)
        for (int n0 = 0; n0 < 16; n0++) out[n1][n0] = t[n1][n0];
    // separate ky = 0 and ky = 8 again (Halide update order)
    out[8][0] = {out[0][0].im, 0.0f};
    for (int n = 1; n <= 8; n++) {
        Cx a = out[0][n], b = out[0][16 - n];
        float di = a.im + b.im;
        out[8][n] = {di * 0.5f, (b.re - a.re) * 0.5f};
    }
    for (int n = 8; n < 16; n++) out[8][n] = {out[8][16 - n].re, -out[8][16 - n].im};
    out[0][0] = {out[0][0].re, 0.0f};
    Cx row0[16];
    for (int n = 0; n < 16; n++) row0[n] = out[0][n];
    for (int n = 1; n <= 8; n++) {
        Cx a = row0[n], b = row0[16 - n];
        out[0][n] = {(a.re + b.re) * 0.5f, (a.im - b.im) * 0.5f};
    }
    for (int n = 8; n < 16; n++) out[0][n] = {out[0][16 - n].re, -out[0][16 - n].im};
}

// Halide fft2d_c2r: in[ky][kx] (ky = 0..8) -> out[y][x].  Wg = gain-scaled twiddles of the second (ky) pass,
// g0 = its r == 0 multiplier; var1 / var2 = contraction shapes of the two passes.
static inline void c2r16(const Cx in[9][16], float out[16][16], const Twiddle16 &Wg, float g0, int var1 = 2,
                         int var2 = 0, int var2b = -1, bool only9 = false, int var1r0 = -1) {
    static Twiddle16 W1;
    static bool init = false;
    if (!init) {
        W1.make(+1, 1.0f, false);
        init = true;
    }
    // zip the real DC (ky = 0) and Nyquist (ky = 8) rows: X + jY
    Cx c[8][16];
    for (int kx = 0; kx < 16; kx++) {
        Cx X = in[0][kx], Y = in[8][kx];
        c[0][kx] = {X.re - Y.im, X.im + Y.re};
    }
    for (int ky = 1; ky < 8; ky++)
        for (int kx = 0; kx < 16; kx++) c[ky][kx] = in[ky][kx];
    // inverse DFT over kx for each ky
    for (int ky = 0; ky < 8; ky++) fft16(&c[ky][0], 1, +1, W1, 1.0f, (ky == 0 && var1r0 >= 0) ? var1r0 : var1);
    if (g_c2r_dbg) for (int ky = 0; ky < 8; ky++) for (int x = 0; x < 16; x++) g_c2r_dbg->push_back(c[ky][x]);
    // unzip DC / Nyquist: U[x][ky], ky = 0..8
    Cx U[16][9];
    for (int x = 0; x < 16; x++) {
        U[x][0] = {c[0][x].re, 0.0f};
        U[x][8] = {c[0][x].im, 0.0f};
        for (int ky = 1; ky < 8; ky++) U[x][ky] = c[ky][x];
    }
    // zip columns (zip width 4: X = column (n0 / 4) * 8 + n0 % 4, Y = X + 4) over the full ky range (conjugate
    // symmetry), inverse DFT over ky
    Cx z[16][8];
    for (int n0 = 0; n0 < 8; n0++) {
        // only9: just outputs x <= 8 are needed (6.1 AlignL2Min); the binary then zips column 8 with itself
        const int xc = (n0 / 4) * 8 + n0 % 4, yc = (only9 && n0 >= 4) ? xc : xc + 4;
        for (int ky = 0; ky < 16; ky++) {
            Cx X, Y;
            if (ky < 8) {
                X = U[xc][ky];
                Y = U[yc][ky];
            } else {
                X = {U[xc][16 - ky].re, -U[xc][16 - ky].im};
                Y = {U[yc][16 - ky].re, -U[yc][16 - ky].im};
            }
            z[ky][n0] = {X.re - Y.im, X.im + Y.re};
        }
    }
    if (g_c2r_dbg) for (int ky = 0; ky < 16; ky++) for (int x = 0; x < 8; x++) g_c2r_dbg->push_back(z[ky][x]);
    for (int n0 = 0; n0 < 8; n0++) fft16(&z[0][n0], 8, +1, Wg, g0, (n0 >= 4 && var2b >= 0) ? var2b : var2);
    for (int y = 0; y < 16; y++)
        for (int x = 0; x < 16; x++) {
            const int n0 = (x / 8) * 4 + x % 4;
            out[y][x] = (x % 8) < 4 ? z[y][n0].re : z[y][n0].im;
        }
}

}  // namespace fft61
