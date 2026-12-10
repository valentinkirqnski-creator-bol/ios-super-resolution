// 3D LUT of RCam 7.1.015's finishing (Apply3DLut, (3, 17, 17, 17)), our own C++17.
//
// ProcessLowFrequency builds the LUT through 0x1178248 -> 0x1183a74: for every lattice point (R, G, B) * 1/16
// (0x253154) it calls the ProcessRawParams colour functor (lambda vtable 0x2389ca0, operator() 0x116d284):
//   res = inner std::function (RawFinishParams+0xb0; default vtable 0x238a520, operator() 0x126209c
//         -> 0x12615cc(r, g, b, 1.15 (0x25386c), 1.0, FrameMetadata+0x5c))
//   res = saturation 0x18ad5a8(res, RawFinishParams+0xe0 pair)
//   out = f * res + (1 - f) * in,  f = lambda+0x500 (1.0)
// and stores lroundf(fmaxnm(fminnm(v, 1), 0) * 4095) at [c][B][G][R].
//
// 0x12615cc is 6.3.017's 0x15750d4 (hue-selective saturation + hue rotation keeping G) with 7.1 constants
// (record set below, c2 = 1.0 instead of 0.95) followed by a new gamut clamp towards the mean L.
#include "tab71_args.h"
#include "f71_lib.h"
#include <cmath>
#include <cstring>
#include <vector>

namespace f71 {
namespace tab {

namespace {

float lf(const Lib& lib, uint64_t a) { return lib.at<float>(a); }
int32_t li(const Lib& lib, uint64_t a) { return lib.at<int32_t>(a); }

float fminnm(float a, float b) {
    if (std::isnan(a)) return b;
    if (std::isnan(b)) return a;
    if (a == 0.0f && b == 0.0f) return std::signbit(a) ? a : b;
    return a < b ? a : b;
}
float fmaxnm(float a, float b) {
    if (std::isnan(a)) return b;
    if (std::isnan(b)) return a;
    if (a == 0.0f && b == 0.0f) return std::signbit(a) ? b : a;
    return a > b ? a : b;
}

struct XRec { float d0, d1, d2; int pw; float ang, sat, wt; };

XRec rec_from_lib(const Lib& lib, uint64_t a) {
    XRec r;
    r.d0 = lf(lib, a); r.d1 = lf(lib, a + 4); r.d2 = lf(lib, a + 8); r.pw = li(lib, a + 12);
    r.ang = lf(lib, a + 16); r.sat = lf(lib, a + 20); r.wt = lf(lib, a + 24);
    return r;
}

constexpr uint64_t A_THIRD = 0x25328c, A_TSCALE = 0x253170, A_C1 = 0x253860, A_SQRT3 = 0x2535b8;
constexpr uint64_t A_R0_ANG = 0x179f20;   // (-0.2, 1.27)  angle, saturation
constexpr uint64_t A_R1_D = 0x179ad0;     // (0, 0.7)
constexpr uint64_t A_R1_ANG = 0x178960;   // (0.22, 1.0)
constexpr uint64_t A_R2_D = 0x1798a0;     // (0, 1.0)
constexpr uint64_t A_R3_D = 0x179138;     // (1.0, 0.6275)   aux != 1
constexpr uint64_t A_AUX_RECS = 0x78d000; // 2 records of 28 bytes, aux == 1
constexpr uint64_t A_FUNCTOR_C1 = 0x25386c;   // 1.15
constexpr uint64_t A_LUT_STEP = 0x253154;     // 1/16

}  // namespace

// 0x18ad5a8: luminance-preserving saturation, factor = p0 + (p1 - p0) * (1 - mid)^2
void sat_post(const float rgb[3], const float p[2], float out[3]) {
    const float r = rgb[0], g = rgb[1], b = rgb[2];
    float mn = (g < r) ? g : r;
    mn = (b < mn) ? b : mn;
    float mx = (r < g) ? g : r;
    mx = (mx < b) ? b : mx;
    float l = (mn + mx) * 0.5f;
    l = 1.0f - l;
    l = l * l;
    const float mid = mn * 0.5f + mx * 0.5f;
    const float f = p[0] + (p[1] - p[0]) * l;
    out[0] = mid + (r - mid) * f;
    out[1] = mid + (g - mid) * f;
    out[2] = mid + (b - mid) * f;
}

void color_xform(const Lib& lib, const float rgb[3], float c1, float c2, int aux, float out[3]) {
    const float r = rgb[0], g = rgb[1], b = rgb[2];
    const float k = lf(lib, A_THIRD);
    const float sum3 = b + (r + g);
    const float mean = sum3 * k;
    const float dr = r - mean, dg = g - mean, db = b - mean;
    const float q = db * db + (dr * dr + dg * dg);
    float ur = 0.f, ug = 0.f, ub = 0.f;
    if (q != 0.0f) {
        const float inv = 1.0f / std::sqrt(q);
        ur = dr * inv; ug = dg * inv; ub = db * inv;
    }
    float t = (b + -0.5f) * lf(lib, A_TSCALE);
    t = (t < 1.0f) ? t : 1.0f;
    t = (t > 0.0f) ? t : 0.0f;
    std::vector<XRec> recs;
    recs.push_back({0.0f, 0.0f, 1.0f, 2, lf(lib, A_R0_ANG), lf(lib, A_R0_ANG + 4), t});
    recs.push_back({lf(lib, A_R1_D), lf(lib, A_R1_D + 4), 1.0f, 3, lf(lib, A_R1_ANG), lf(lib, A_R1_ANG + 4), t});
    recs.push_back({lf(lib, A_R2_D), lf(lib, A_R2_D + 4), 0.0f, 1, 0.0f, c1, 1.0f});
    if (aux == 1) {
        recs.push_back(rec_from_lib(lib, A_AUX_RECS));
        recs.push_back(rec_from_lib(lib, A_AUX_RECS + 28));
    } else {
        recs.push_back({lf(lib, A_R3_D), lf(lib, A_R3_D + 4), 0.5f, 2, 0.0f, c2, 1.0f});
    }
    float ang = 0.0f, S = 1.0f;
    for (const XRec& rc : recs) {
        const float m = (rc.d2 + (rc.d0 + rc.d1)) * k;
        const float e0 = rc.d0 - m, e1 = rc.d1 - m, e2 = rc.d2 - m;
        const float qq = e2 * e2 + (e0 * e0 + e1 * e1);
        float w0 = 0.f, w1 = 0.f, w2 = 0.f;
        if (qq != 0.0f) {
            const float inv = 1.0f / std::sqrt(qq);
            w0 = e0 * inv; w1 = e1 * inv; w2 = e2 * inv;
        }
        float dot = ub * w2 + (ur * w0 + ug * w1);
        if (dot < 0.0f) dot = 0.0f;
        float p;
        if (rc.pw == 3) p = (dot * dot) * dot;
        else if (rc.pw == 2) p = dot * dot;
        else if (rc.pw == 1) p = dot;
        else p = (float)std::pow((double)dot, (double)rc.pw);
        float a1 = rc.ang * p;
        float s0 = (rc.sat + -1.0f) * p;
        s0 = s0 + 1.0f;
        s0 = s0 + -1.0f;
        s0 = rc.wt * s0;
        a1 = rc.wt * a1;
        s0 = s0 + 1.0f;
        ang = ang + a1;
        S = S * s0;
    }
    const float C1 = lf(lib, A_C1);
    const float C2 = lf(lib, A_SQRT3);
    const float a2 = ang * ang;
    const float cs = a2 * -0.5f + 1.0f;
    float sn = ang + (ang * a2) * C1;
    const float omc = (1.0f - cs) * k;
    const float oms = (1.0f - S) * k;
    const float off = sum3 * omc;
    sn = sn / C2;
    const float R1 = (b - g) * sn + (r * cs + off);
    const float G1 = (r - b) * sn + (g * cs + off);
    const float B1 = (g - r) * sn + (b * cs + off);
    const float tot = B1 + (R1 + G1);
    const float M = oms * tot;
    const float R2 = S * R1 + M;
    const float G2 = S * G1 + M;
    const float B2 = S * B1 + M;
    const float o0 = g - (G2 - R2);
    const float o2 = g - (G2 - B2);
    // 7.1: pull out-of-gamut results towards L = min(mean of the positive parts, 1)
    float L = fmaxnm(o2, 0.0f) + (fmaxnm(g, 0.0f) + fmaxnm(o0, 0.0f));
    L = fminnm(L * k, 1.0f);
    const float omL = 1.0f - L;
    float s3;
    if (o0 < 0.0f) s3 = fminnm(L / (L - o0), 1.0f);
    else if (o0 > 1.0f) s3 = fminnm(omL / (o0 - L), 1.0f);
    else s3 = 1.0f;
    for (float x : {g, o2}) {
        float c;
        if (x < 0.0f) c = L / (L - x);
        else if (x > 1.0f) c = omL / (x - L);
        else continue;
        if (c < s3) s3 = c;
    }
    out[0] = L + (o0 - L) * s3;
    out[1] = L + (g - L) * s3;
    out[2] = L + (o2 - L) * s3;
}

bool build_lut3d(const Lib& lib, int aux, float sat_lo, float sat_hi, int16_t* lut) {
    const float step = lf(lib, A_LUT_STEP);
    const float full = (float)0xfff;   // scale argument of 0x1183a74 (ProcessLowFrequency: mov w?, #0xfff)
    const float c1 = lf(lib, A_FUNCTOR_C1), c2 = 1.0f;   // 0x126209c: ldr 0x25386c, fmov #1.0
    const float post[2] = {sat_lo, sat_hi};
    const float f = 1.0f;   // lambda+0x500
    for (int B = 0; B < 17; B++)
        for (int G = 0; G < 17; G++)
            for (int R = 0; R < 17; R++) {
                const float in[3] = {(float)R * step, (float)G * step, (float)B * step};
                float o1[3], o2[3];
                color_xform(lib, in, c1, c2, aux, o1);
                sat_post(o1, post, o2);
                const float u = 1.0f - f;
                for (int c = 0; c < 3; c++) {
                    float v = f * o2[c] + in[c] * u;
                    v = fmaxnm(fminnm(v, 1.0f), 0.0f);
                    lut[((c * 17 + B) * 17 + G) * 17 + R] = (int16_t)std::lround(v * full);
                }
            }
    return true;
}

}  // namespace tab
}  // namespace f71
