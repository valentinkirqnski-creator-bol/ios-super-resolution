// ApplyGainMapAndCcm of RCam 7.1.015 (the 7.1 library: pipeline 0x1189424, parallel worker 0x118b2a8).
// Our own C++ re-statement of the arithmetic recovered from the disassembly (scalar tail 0x118ca1c..0x118cf18; the
// vectorised body 0x118beb8..0x118c7f0 performs the identical operation sequence 4 lanes at a time).
//
// the reference's signature (Halide argument order; x0 = user_context):
//   x1 input      int16 (W, H, 3)    linear RGB, in place in the 7.1 call (input == output buffer)
//   x2 gain_map   float (gw, gh, 3)  lens-shading gain map
//   x3 ccm        float (3, 3)       ccm(i, j) = weight of input channel j in output channel i
//   x4 bool       highlight_compress (1 in the Low Light call)
//   x5 output     int16 (W, H, 3)
//   s0 white      (16383)            input scale: u = in / white  (multiplied by 1/white, computed once)
//   s1 rate_x, s2 rate_y             gain-map coordinates: gx = rate_x * x, gy = rate_y * y (corner aligned)
//   s3 clip       (0.5468 in burst12) clip level of the normalised input used for highlight reconstruction
//   s4 out_scale  (0.25)             output = round(out_scale * (white * v))
// Static buffers b0, b1 (identical 3x3 RGB -> L,a,b opponent transform) and b2 (its inverse) live in the library
// (halide_buffer_t at 0x1f8f6f0 / 0x1f8f730 / 0x1f8f770, data in rodata) and are read at run time.
//
// Per pixel (all float32, every a*b+c below is one fused multiply-add exactly as in the code):
//   u_c  = (1/white) * in_c                                   unclipped, normalised
//   k_c  = max(min(min(clip, u_c), 1), 0)                     clipped
//   row(M, r, v) = fma(v2, M[3r+2], fma(v0, M[3r+0], v1 * M[3r+1]))
//   Lu, Pu, Qu = row(b0, 0..2, u) ;  P, Q = row(b1, 1..2, k)
//   C2 = fma(P, P, Q*Q) ; t = clamp(-Q / (sqrt(C2) + eps), 0, 1)
//   Qn = fma(Q, t, Qu * (1-t)) ; Pn = fma(P, t, Pu * (1-t))     (chroma direction pulled to the clipped one)
//   Cu2 = fma(Pu, Pu, Qu*Qu) ; ratio = Cu2 == 0 ? 1 : sqrt(C2 / Cu2)
//   d = sqrt(fma(Pn, Pn, Qn*Qn)) + eps
//   Pf = ((sqrt(Cu2) + eps) * (Pn * ratio)) / d ; Qf = ((sqrt(Cu2) + eps) * (Qn * ratio)) / d
//   o_c = G_c(x, y) * fma(Qf, b2[3c+2], fma(Lu, b2[3c+0], Pf * b2[3c+1]))      G_c: bilinear gain map, channel c
//   y_i = fma(o_2, ccm(i,2), fma(o_0, ccm(i,0), ccm(i,1) * o_1)) ;  yp_i = max(y_i, 0)
//   highlight_compress: for y_i > knee (0.45):
//       a = ka*yp ; f = ke - fma(fma(kb, yp, kc), a + kd, a)    (ka = 1/0.55, kb = 0.3/0.55, kc = -0.135/0.55, kd = -ke)
//       z_i = 1 - fast_exp(f) * knee_c                           (C1 continuation of the identity at the knee)
//     else z_i = yp_i ;  then a saturation-preserving rescale around the mid-point of z:
//       s_y = max(y) > 0 ? sat_bias - max(min(y),0)/max(max(y),0) : eps ;  s_z = max(z) > 0 ? sat_bias - min(z)/max(z) : eps
//       m = (max(z) + min(z)) * 0.5 ; r = min(s_y / s_z, sat_max) ; v_i = fma(z_i - m, r, m)
//   otherwise v_i = yp_i
//   out_i = int16(fcvtzs(clamp(rint(out_scale * (white * v_i)), -32768, 32767)))
// Gain map: gx(c, r, x) = fma(gm[c][r'][i0'], 1 - fx, fx * gm[c][r'][i1']) with t = rate_x * x, i0 = floor(t),
//   fx = t - i0, i0' = clamp(i0, 0, gw-1), i1' = clamp(i0+1, 0, gw-1), r' = clamp(r, 0, gh-1);
//   G_c(x, y) = fma(1 - fy, gx(c, i, x), fy * gx(c, i+1, x)) with ty = rate_y * y, i = floor(ty), fy = ty - i.
// Caller (ProcessRaw): white = white level 16383, rate_x/rate_y = (gain map size - 1)/(image size - 1) style rates,
//   clip = per-shot normalised clip level, out_scale = 0.25 (the 7.1 linear pipeline carries 2 fewer bits).
#include "st71_back.h"
#include "f71_back_common.h"
#include "f71_lib.h"
#include <vector>

namespace f71 {

namespace {
// instruction addresses (scalar tail of worker 0x118b2a8) materialising the constants with MOVZ+MOVK
struct MovPair { uint64_t a, b; };
const MovPair kEps{0x118c824, 0x118c834}, kKb{0x118c828, 0x118c838}, kE3{0x118c82c, 0x118c83c},
    kE1{0x118c830, 0x118c840}, kKneeC{0x118ca14, 0x118ca18}, kKc{0x118cad8, 0x118cadc}, kKa{0x118caec, 0x118caf0},
    kKd{0x118cb34, 0x118cb44}, kKe{0x118cbf4, 0x118cc00}, kLog2e{0x118cc08, 0x118cc14}, kLn2{0x118cc1c, 0x118cc28},
    kE0{0x118cc30, 0x118cc40}, kKnee{0x118cc54, 0x118cc58}, kE2{0x118cd14, 0x118cd20}, kSatBias{0x118ce18, 0x118ce20},
    kSatMax{0x118ce58, 0x118ce60}, kOutMax{0x118cea4, 0x118ceac};
const uint64_t kBufB0 = 0x1f8f6f0, kBufB1 = 0x1f8f730, kBufB2 = 0x1f8f770;   // static halide_buffer_t (3x3 f32)

bool read_mov(const Lib& lib, MovPair p, float& out, std::string& err) {
    const uint32_t w0 = lib.insn(p.a), w1 = lib.insn(p.b);
    // MOVZ Wd, #imm (32-bit) then MOVK Wd, #imm, lsl #16 on the same register
    if ((w0 & 0xffe00000u) != 0x52800000u || (w1 & 0xffe00000u) != 0x72a00000u || (w0 & 31) != (w1 & 31)) {
        err = "unexpected instruction at constant site";
        return false;
    }
    out = bits2f((uint32_t)lib.mov_seq({p.a, p.b}));
    return true;
}
bool read_mat(const Lib& lib, uint64_t buf, float* m, std::string& err) {
    const uint64_t host = lib.reloc_ptr(buf + 0x10);
    const uint8_t code = lib.at<uint8_t>(buf + 0x20), bits = lib.at<uint8_t>(buf + 0x21);
    const int32_t nd = lib.at<int32_t>(buf + 0x24);
    if (code != 2 || bits != 32 || nd != 2 || !host) { err = "unexpected static matrix buffer"; return false; }
    return lib.read(host, m, 9 * sizeof(float)) || (err = "matrix read failed", false);
}

// Halide fast exp as inlined here (floor range reduction, 2^k by exponent bits clamped to [-127, 128])
inline float fast_exp(float f, const GainMapCcmConsts& k) {
    const float s = f * k.log2e;
    const float fl = frintm(s);
    float r = fma_(-fl, k.ln2, f);                       // fmsub
    const float r2 = r * r;
    float a = fma_(r2, k.e0, k.e1);
    a = r2 * a;
    float p = fma_(a, r, r);
    const float b = fma_(r2, k.e2, k.e3);
    p = fma_(r2, b, p);
    int32_t e = fcvtms(s);
    e = e < 128 ? e : 128;
    e = e > -127 ? e : -127;
    const float sc = bits2f((uint32_t)(0x3f800000 + (e << 23)));
    return fma_(p, sc, sc);
}
}  // namespace

bool GainMapCcmConsts::load(const Lib& lib, std::string& err) {
    return read_mat(lib, kBufB0, fwd, err) && read_mat(lib, kBufB1, fwd_c, err) && read_mat(lib, kBufB2, inv, err) &&
           read_mov(lib, kEps, eps, err) && read_mov(lib, kKnee, knee, err) && read_mov(lib, kKneeC, knee_c, err) &&
           read_mov(lib, kKa, ka, err) && read_mov(lib, kKb, kb, err) && read_mov(lib, kKc, kc, err) &&
           read_mov(lib, kKd, kd, err) && read_mov(lib, kKe, ke, err) && read_mov(lib, kLog2e, log2e, err) &&
           read_mov(lib, kLn2, ln2, err) && read_mov(lib, kE0, e0, err) && read_mov(lib, kE1, e1, err) &&
           read_mov(lib, kE2, e2, err) && read_mov(lib, kE3, e3, err) && read_mov(lib, kSatBias, sat_bias, err) &&
           read_mov(lib, kSatMax, sat_max, err) && read_mov(lib, kOutMax, out_max, err);
}

void apply_gain_map_ccm(const int16_t* in, int W, int H, const float* gm, int gw, int gh, const float* ccm,
                        bool highlight_compress, float white, float rate_x, float rate_y, float clip,
                        float out_scale, int16_t* out, const GainMapCcmConsts& k) {
    const size_t n = (size_t)W * H;
    const float inv_white = 1.0f / white;
    // gain map upsampled along x, for every gain-map row: gx[c][r][x]
    std::vector<float> gx((size_t)3 * gh * W);
    for (int x = 0; x < W; ++x) {
        const float t = rate_x * (float)x;
        const int i0 = fcvtzs(frintm(t));
        const float fx = t - (float)i0, wx = 1.0f - fx;
        const int a = std::min(std::max(i0, 0), gw - 1);
        const int b = std::min(std::max(i0 + 1, 0), gw - 1);
        for (int c = 0; c < 3; ++c)
            for (int r = 0; r < gh; ++r) {
                const float* row = gm + ((size_t)c * gh + r) * gw;
                gx[((size_t)c * gh + r) * W + x] = fma_(row[a], wx, fx * row[b]);
            }
    }
    auto row3 = [](const float* M, int r, float v0, float v1, float v2) {
        return fma_(v2, M[3 * r + 2], fma_(v0, M[3 * r + 0], v1 * M[3 * r + 1]));
    };
    for (int y = 0; y < H; ++y) {
        const float ty = rate_y * (float)y;
        const int iy = fcvtms(ty);
        const float fy = ty - (float)iy, wy = 1.0f - fy;
        const int ra = std::min(std::max(iy, 0), gh - 1), rb = std::min(std::max(iy + 1, 0), gh - 1);
        for (int x = 0; x < W; ++x) {
            const size_t i = (size_t)y * W + x;
            float u[3], kc[3];
            for (int c = 0; c < 3; ++c) {
                u[c] = inv_white * (float)in[c * n + i];
                kc[c] = a_fmax(a_fmin(a_fmin(clip, u[c]), 1.0f), 0.0f);
            }
            const float Qu = row3(k.fwd, 2, u[0], u[1], u[2]);
            const float Pu = row3(k.fwd, 1, u[0], u[1], u[2]);
            const float Lu = row3(k.fwd, 0, u[0], u[1], u[2]);
            const float P = row3(k.fwd_c, 1, kc[0], kc[1], kc[2]);
            const float Q = row3(k.fwd_c, 2, kc[0], kc[1], kc[2]);
            const float C2 = fma_(P, P, Q * Q);
            const float t = a_fmax(a_fmin(-Q / (std::sqrt(C2) + k.eps), 1.0f), 0.0f);
            const float omt = 1.0f - t;
            const float Qn = fma_(Q, t, Qu * omt);
            const float Pn = fma_(P, t, Pu * omt);
            const float Cu2 = fma_(Pu, Pu, Qu * Qu);
            const float ratio = Cu2 == 0.0f ? 1.0f : std::sqrt(C2 / Cu2);
            const float cu = std::sqrt(Cu2) + k.eps;
            const float d = std::sqrt(fma_(Pn, Pn, Qn * Qn)) + k.eps;
            const float Pf = (cu * (Pn * ratio)) / d;
            const float Qf = (cu * (Qn * ratio)) / d;
            float o[3];
            for (int c = 0; c < 3; ++c) {
                const float g = fma_(wy, gx[((size_t)c * gh + ra) * W + x], fy * gx[((size_t)c * gh + rb) * W + x]);
                o[c] = g * fma_(Qf, k.inv[3 * c + 2], fma_(Lu, k.inv[3 * c + 0], Pf * k.inv[3 * c + 1]));
            }
            float yr[3], yp[3], v[3];
            for (int c = 0; c < 3; ++c) {
                yr[c] = fma_(o[2], ccm[c + 6], fma_(o[0], ccm[c], ccm[c + 3] * o[1]));
                yp[c] = a_fmax(yr[c], 0.0f);
            }
            if (highlight_compress) {
                float z[3];
                for (int c = 0; c < 3; ++c) {
                    const float a = k.ka * yp[c];
                    const float b = fma_(k.kb, yp[c], k.kc);
                    const float f = k.ke - fma_(b, a + k.kd, a);
                    const float e = fast_exp(f, k);
                    const float zc = fma_(-e, k.knee_c, 1.0f);        // fmsub: 1 - e * knee_c
                    z[c] = yr[c] > k.knee ? zc : yp[c];
                }
                const float ymx = a_fmax(a_fmax(yr[0], yr[1]), yr[2]);
                const float ymn = a_fmax(a_fmin(a_fmin(yr[0], yr[1]), yr[2]), 0.0f);
                const float sy0 = ymn / a_fmax(ymx, 0.0f);
                const float zmx = a_fmax(a_fmax(z[0], z[1]), z[2]);
                const float zmn = a_fmin(a_fmin(z[0], z[1]), z[2]);
                const float zsum = zmx + zmn;
                const float sz0 = zmn / zmx;
                const float sy = ymx > 0.0f ? k.sat_bias - sy0 : k.eps;
                const float sz = zmx > 0.0f ? k.sat_bias - sz0 : k.eps;
                const float r = a_fmin(sy / sz, k.sat_max);
                const float m = zsum * 0.5f;
                for (int c = 0; c < 3; ++c) v[c] = fma_(z[c] - m, r, m);
            } else {
                for (int c = 0; c < 3; ++c) v[c] = yp[c];
            }
            for (int c = 0; c < 3; ++c) {
                const float s = frinti(out_scale * (white * v[c]));
                out[c * n + i] = (int16_t)fcvtzs(a_fmax(a_fmin(s, k.out_max), -32768.0f));
            }
        }
    }
}

}  // namespace f71
