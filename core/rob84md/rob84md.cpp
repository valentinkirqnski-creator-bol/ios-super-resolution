// GCam 8.4.167 SABRE robustness from ROBUSTNESS_8.4_COMPLETE.md -- clean-room implementation.
// See rob84md.h. Written from the document's text only; "§n" = section n of the document.
//
// ASSUMPTIONS (where the document leaves a choice open; the most literal reading is taken):
//  A1 §3.1 "3x3 neighbourhood of quads (NEAREST, uint read)": the guide reads the camera DN
//     values (the raw uint16 texture), not the fp16 EXTRACT texture of §2. EXTRACT (fp16, round
//     toward zero) is implemented (extract_texel) but, per §0's diagram, only feeds the merge,
//     which here stays 88759c3's own.
//  A2 §1.6 "frame border (guide pass) 2.5 / input size (W, H)": W, H = the raw input size (the
//     table contrasts it with "1.5 / guide size" for the rejection pass). Mirroring of a
//     coordinate c with border b: c < b -> 2b - c; c > 1 - b -> 2(1 - b) - c. The centre quad
//     is floor(u' * GW) evaluated in float UV arithmetic, its 3x3 neighbours are clamped to the
//     grid. (The mirrored centre of an edge pixel lands exactly on a quad edge, so float rounding
//     decides the side; see the report for the one edge column where the replica differs.)
//  A3 §3.1 lin = max(0, raw * gains + blt) is evaluated as a separate multiply and add (no
//     fused multiply-add), in float, with gains / blt evaluated left to right as written in §1.2.
//  A4 §3.2 "second moments from the linear values": rgbvar_c = mean(lin_c) - mean(c)^2 over
//     the 9 quads, where the linear value of R and B is lin_R / lin_B and that of the green
//     colour c_G = (q_G1 + q_G2) / 2 is c_G^2 (the colour taken back to linear). gvar = mean
//     over the 18 greens of lin - (mean over the 18 greens of q)^2. Unweighted means for both;
//     the colour mean `avg` uses the 1-2-1 x 1-2-1 / 16 weights. (First implemented with
//     (lin_G1 + lin_G2) / 2 as the green's linear value; the black-box check against
//     sabre84.exe showed the replica uses c_G^2 -- see the report.)
//  A5 §3.4 "not forced RGB": the document defines no forcing condition, so RGB is never forced
//     (SNR of §1.1 is computed and reported only).
//  A6 §3.5 "centre green >= clip": compared in the guide's (sqrt) colour domain, i.e. the centre
//     quad's (q_G1 + q_G2) / 2.
//  A7 §3 outputs RGBA16F: stored with the same fp16 round-toward-zero conversion §2 states for
//     EXTRACT (the document states RTZ for every other fp16 write it describes: extract, flow,
//     accumulate source). Subnormals are kept (flushing is stated only for the flow).
//  A8 §4 "4 bilinear taps, absolute values": the absolute value is taken of each bilinear tap
//     (the B-spline is evaluated with the standard 4-tap decomposition, exact float weights,
//     clamp-to-edge addressing), then the taps are weighted and summed. The baseref .w keeps the
//     sign of the plain bilinear sample at the pixel centre (= the texel itself). baseref is
//     stored as fp16 (RTZ, A7).
//  A9 LINEAR samplers: §8 says the merge reads the dilated texture with "bilinear (8-bit)
//     filtering"; read as the GPU's 8-bit sub-texel weight precision, the fractional sample
//     position is rounded to 1/256 for every hardware-filtered read on the GPU passes: the
//     rejection pass's B-spline taps on the comparison guide, the noise LUT, the unblocker
//     and the merge's read of the dilated texture. The base reference filter keeps exact
//     float weights. Addressing is clamp-to-edge everywhere. (First implemented with exact
//     weights everywhere; the black-box check showed the replica quantises those samplers but
//     not the base reference filter -- see the report.)
//  A10 §1.5 the 64 normal samples are generated in double and rounded to float; the LUT itself
//     is computed in float, summing k = 0..63 in order.
//  A11 unorm8 stores round to nearest after clamping to [0, 1]; reads are value / 255. The
//     rejection store rounds ties to even. The dilate store is evaluated exactly from the
//     integer sum of its 25 inputs, where half of all sums land exactly on a tie; those ties
//     round down (toward rejection), which is what the replica does (black-box, 99.97 %).
//  A12 §8 the 5x5 block: the four gather positions at the quarter-res pixel centre +-0.5 and
//     +-1.5 guide texels touch guide texels 2q-1 .. 2q+3 on each axis (centre at guide
//     coordinate 2q+1); those 25 texels are summed once each (exactly), clamp-to-edge.
//     QW = GW / 2, QH = GH / 2 (integer division, as §"Units" writes it).
//  A13 §9 the accumulated texture starts at 0 for each shot; the base frame contributes only
//     through alpha_bias = 1/N. N = the burst size handed to init().
//  A14 §1.2 X_k uses the minimum ISO given in Camera::min_iso; when it is 0 the minimum of
//     the base and the current frame's ISO is used (X only enters as the ratio X_0 / X_k, in
//     which the minimum ISO cancels).
//  A15 §1.1 MSL histogram: bin(v) = v for v < 1024, else 1024 + ((v - 1024) >> shift) with the
//     smallest shift that maps the white level into bin 2047 or below; a compressed bin's value
//     is 1024 + ((bin - 1024) << shift). Window rows y0, y0 + 8, ... < y1; one green per quad
//     (the green of the even row of the quad). black = the green black level.
//  A16 §7 the threshold tests use the flow texel's B exactly as stored (fp16): unb = 0 when
//     B < unblocker_threshold; prior = B > motion_threshold.
//
#include "rob84md.h"
#include "../parallel.h"

#include <algorithm>
#include <cfloat>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <cstdlib>

#if defined(__clang__)
#pragma clang fp contract(off)
#endif

namespace hhsr {
namespace rob84md {

// ---------------------------------------------------------------------------------------
// Named constants (values as listed in §1.6 / §6 / §8; 88759c3 ships the same scalars as
// its Swift defaults).
static constexpr float kColorDiffMultRgb = 0.07f;        // §1.6 color_difference_multiplier RGB
static constexpr float kColorDiffMultGreen = 0.35f;      // §1.6 color_difference_multiplier green-only
static constexpr float kMotionBoost = 6.0f;              // §1.6 extra_motion_robustness_boost
static constexpr float kBoostVarianceThreshold = 25.0f;  // §1.6 motion_robustness_boost_variance_threshold
static constexpr float kMotionThresholdFactor = 1e-4f;   // §1.6 motion threshold factor
static constexpr float kFilterVarScaleGreen = 0.211665f; // §1.6 kFilterVarianceScale green-only
static constexpr float kFilterVarScaleRgb = 0.0898866f;  // §1.6 kFilterVarianceScale RGB
static constexpr float kGreenOnlyFactor = 3.0f;          // §1.6 green-only trigger
static constexpr float kDilateDeadZone = 0.2f;           // §1.6 / §8 dead-zone
static constexpr float kDilateDivisor = 2.0f;            // §1.6 / §8 divisor
static constexpr int   kUnblockerTile = 8;               // §1.6 / §6 tile (quads)
static constexpr float kUnblockerScale = 0.2f;           // §1.6 / §6 scale
static constexpr float kUnblockerOffset = 0.45f;         // §1.6 / §6 offset
static constexpr float kGuideBorderRaw = 2.5f;           // §1.6 frame border, guide pass (/ input size)
static constexpr float kRejectBorderGuide = 1.5f;        // §1.6 frame border, rejection (/ guide size)
static constexpr float kExtractEpsilon = 1e-4f;          // §2
static constexpr float kClipColour = 10000.f;            // §3.5
static constexpr float kNoiseLutScaleBias[4] = {0.9f, 0.5f, 0.05f, 0.25f};  // §1.5
static constexpr int   kLutCols = 10;                    // §1.5

// §1.6 accumulated_weight_scale.
static int weight_scale_for(int n) {
    if (n < 2) return 1;
    if (n < 4) return 3;
    if (n < 6) return 5;
    if (n < 16) return 15;
    if (n < 18) return 17;
    if (n < 52) return 51;
    if (n < 86) return 85;
    return 255;
}

// ---------------------------------------------------------------------------------------
// fp16 helpers.
static inline float f16_rtz(float v, bool flush_subnormal) {
    if (v != v) return v;
    uint32_t b;
    std::memcpy(&b, &v, 4);
    const uint32_t sign = b & 0x80000000u;
    uint32_t a = b & 0x7fffffffu;
    float av;
    std::memcpy(&av, &a, 4);
    float r;
    if (av == INFINITY) {
        r = INFINITY;
    } else if (av > 65504.f) {
        r = 65504.f;                         // round toward zero never reaches infinity
    } else if (av >= 6.103515625e-05f) {     // fp16 normal range: keep 10 mantissa bits
        a &= ~((1u << 13) - 1u);
        std::memcpy(&r, &a, 4);
    } else if (flush_subnormal) {
        r = 0.f;
    } else {
        r = std::trunc(av * 16777216.f) / 16777216.f;   // subnormal quantum 2^-24
    }
    uint32_t rb;
    std::memcpy(&rb, &r, 4);
    rb |= sign;
    std::memcpy(&r, &rb, 4);
    return r;
}

// Round to nearest even fp16 of an exact (double) value.
static inline float f16_rne(double v) {
    const double av = std::fabs(v);
    double r;
    if (av >= 65520.0) {
        r = INFINITY;
    } else if (av < 6.103515625e-05) {
        r = std::nearbyint(av * 16777216.0) / 16777216.0;
    } else {
        int e;
        std::frexp(av, &e);                  // av = m * 2^e, m in [0.5, 1)
        const double q = std::ldexp(1.0, e - 11);
        r = std::nearbyint(av / q) * q;
    }
    return (float)(v < 0 ? -r : r);
}

// float (already exactly representable as fp16) -> fp16 bits.
static inline uint16_t f2h_bits(float v) {
    uint32_t b;
    std::memcpy(&b, &v, 4);
    const uint16_t sign = (uint16_t)((b >> 16) & 0x8000u);
    const uint32_t a = b & 0x7fffffffu;
    if (a == 0) return sign;
    if (a >= 0x7f800000u) return (uint16_t)(sign | 0x7c00u | (a > 0x7f800000u ? 0x200u : 0u));
    const int e = (int)(a >> 23) - 127;
    if (e >= -14) {
        return (uint16_t)(sign | (uint16_t)((e + 15) << 10) | (uint16_t)((a >> 13) & 0x3ffu));
    }
    float av;
    std::memcpy(&av, &a, 4);
    return (uint16_t)(sign | (uint16_t)std::lrint(av * 16777216.f));
}

static float g_half_table[65536];
static bool g_half_table_ready = [] {
    for (uint32_t h = 0; h < 65536u; ++h) {
        const uint32_t s = (h & 0x8000u) << 16;
        const uint32_t e = (h >> 10) & 0x1fu;
        const uint32_t m = h & 0x3ffu;
        float f;
        if (e == 0) {
            f = (float)m / 16777216.f;
            if (s) f = -f;
        } else if (e == 31) {
            f = m ? NAN : INFINITY;
            if (s) f = -f;
        } else {
            const uint32_t bits = s | ((e - 15 + 127) << 23) | (m << 13);
            std::memcpy(&f, &bits, 4);
        }
        g_half_table[h] = f;
    }
    return true;
}();
static inline float h2f(uint16_t h) { return g_half_table[h]; }

static inline uint8_t unorm8(float v) {
    if (!(v > 0.f)) return 0;          // also NaN -> 0
    if (v >= 1.f) return 255;
    return (uint8_t)std::lrint(v * 255.f);
}

static inline int clampi(int v, int lo, int hi) { return v < lo ? lo : (v > hi ? hi : v); }
// GPU LINEAR filtering with 8-bit sub-texel weights (A9): the fractional position is rounded
// to a multiple of 1/256. Sampler ids: 0 base reference filter (exact, A9), 1 the rejection
// pass's B-spline taps on the comparison guide, 2 noise LUT, 3 unblocker, 4 merge read of
// the dilated texture.
static constexpr int kBilinearFracBits = 8;
static inline float qfrac(float a, int sampler) {
    if (sampler == 0) return a;
    const float s = (float)(1 << kBilinearFracBits);
    return std::floor(a * s + 0.5f) / s;
}

static inline float mirror_coord(float c, float b) {
    if (c < b) c = 2.f * b - c;
    if (c > 1.f - b) c = 2.f * (1.f - b) - c;
    return c;
}

// ---------------------------------------------------------------------------------------
// 4-channel fp16 texture.
struct Tex4 {
    int w = 0, h = 0;
    std::vector<uint16_t> px;   // w*h*4
    inline const uint16_t* at(int x, int y) const { return &px[((size_t)y * w + x) * 4]; }
};

// Bilinear sample (clamp to edge) at continuous texel coordinates (texel centres at i + 0.5).
static inline void bilinear4(const Tex4& t, float x, float y, float out[4], int sampler = 0) {
    const float fx = x - 0.5f, fy = y - 0.5f;
    const float x0f = std::floor(fx), y0f = std::floor(fy);
    const float ax = qfrac(fx - x0f, sampler), ay = qfrac(fy - y0f, sampler);
    const int x0 = (int)x0f, y0 = (int)y0f;
    const int xa = clampi(x0, 0, t.w - 1), xb = clampi(x0 + 1, 0, t.w - 1);
    const int ya = clampi(y0, 0, t.h - 1), yb = clampi(y0 + 1, 0, t.h - 1);
    const uint16_t* p00 = t.at(xa, ya);
    const uint16_t* p10 = t.at(xb, ya);
    const uint16_t* p01 = t.at(xa, yb);
    const uint16_t* p11 = t.at(xb, yb);
    for (int c = 0; c < 4; ++c) {
        const float top = h2f(p00[c]) * (1.f - ax) + h2f(p10[c]) * ax;
        const float bot = h2f(p01[c]) * (1.f - ax) + h2f(p11[c]) * ax;
        out[c] = top * (1.f - ay) + bot * ay;
    }
}

// Cubic B-spline sample from 4 bilinear taps, absolute value of each tap (A8), at UV (u, v).
static inline void bspline_abs4(const Tex4& t, float u, float v, float out[4], int sampler = 0) {
    const float x = u * (float)t.w - 0.5f;
    const float y = v * (float)t.h - 0.5f;
    const float ixf = std::floor(x), iyf = std::floor(y);
    const float fx = x - ixf, fy = y - iyf;
    auto weights = [](float f, float w[4]) {
        const float f2 = f * f, f3 = f2 * f;
        const float omf = 1.f - f;
        w[0] = (omf * omf * omf) / 6.f;
        w[1] = (4.f - 6.f * f2 + 3.f * f3) / 6.f;
        w[2] = (1.f + 3.f * f + 3.f * f2 - 3.f * f3) / 6.f;
        w[3] = f3 / 6.f;
    };
    float wx[4], wy[4];
    weights(fx, wx);
    weights(fy, wy);
    const float g0x = wx[0] + wx[1], g1x = wx[2] + wx[3];
    const float g0y = wy[0] + wy[1], g1y = wy[2] + wy[3];
    // Tap positions in continuous texel coordinates (texel i centre = i + 0.5).
    const float p0x = ixf - 1.f + wx[1] / g0x + 0.5f;
    const float p1x = ixf + 1.f + wx[3] / g1x + 0.5f;
    const float p0y = iyf - 1.f + wy[1] / g0y + 0.5f;
    const float p1y = iyf + 1.f + wy[3] / g1y + 0.5f;
    float a[4], b[4], c[4], d[4];
    bilinear4(t, p0x, p0y, a, sampler);
    bilinear4(t, p1x, p0y, b, sampler);
    bilinear4(t, p0x, p1y, c, sampler);
    bilinear4(t, p1x, p1y, d, sampler);
    for (int k = 0; k < 4; ++k)
        out[k] = g0y * (g0x * std::fabs(a[k]) + g1x * std::fabs(b[k])) +
                 g1y * (g0x * std::fabs(c[k]) + g1x * std::fabs(d[k]));
}

// ---------------------------------------------------------------------------------------
// CFA helpers. A quad texel is (TL, TR, BL, BR); §2's swizzle maps it to (R, G1, G2, B).
// site index s = 2*row + col: TL 0, TR 1, BL 2, BR 3.
static void cfa_sites(Cfa cfa, int site_of[4]) {   // site_of[channel R,G1,G2,B]
    switch (cfa) {
        case Cfa::RGGB: site_of[0] = 0; site_of[1] = 1; site_of[2] = 2; site_of[3] = 3; break;  // .xyzw
        case Cfa::BGGR: site_of[0] = 3; site_of[1] = 2; site_of[2] = 1; site_of[3] = 0; break;  // .wzyx
        case Cfa::GRBG: site_of[0] = 1; site_of[1] = 0; site_of[2] = 3; site_of[3] = 2; break;  // .yxwz
        case Cfa::GBRG: site_of[0] = 2; site_of[1] = 3; site_of[2] = 0; site_of[3] = 1; break;  // .zwxy
    }
}
static const int kChannelColour[4] = {0, 1, 1, 2};   // R, G1, G2, B -> colour index

// §2 EXTRACT texel (fp16, round toward zero). Kept for completeness (A1).
[[maybe_unused]] static inline float extract_texel(uint16_t dn) {
    return f16_rtz((float)dn + kExtractEpsilon, false);
}

// ---------------------------------------------------------------------------------------
// §1.5 the 64 deterministic normal samples.
static const float* normal_samples() {
    static float z[64];
    static bool ready = [] {
        for (uint32_t i = 0; i < 32; ++i) {
            uint32_t q = i;   // binary radical inverse = bit reversal of the 32-bit index
            q = ((q >> 1) & 0x55555555u) | ((q & 0x55555555u) << 1);
            q = ((q >> 2) & 0x33333333u) | ((q & 0x33333333u) << 2);
            q = ((q >> 4) & 0x0f0f0f0fu) | ((q & 0x0f0f0f0fu) << 4);
            q = ((q >> 8) & 0x00ff00ffu) | ((q & 0x00ff00ffu) << 8);
            q = (q >> 16) | (q << 16);
            const double u1 = ((double)i + 0.5) / 32.0;
            const double r = std::sqrt(-2.0 * std::log(u1));
            const double a = 2.0 * M_PI * (double)q * (1.0 / 4294967296.0);
            z[2 * i] = (float)(r * std::sin(a));
            z[2 * i + 1] = (float)(r * std::cos(a));
        }
        return true;
    }();
    (void)ready;
    return z;
}

// §1.5 one LUT row: 10 texels x RGBA from a noise model read[4], shot[4] (R, G1, G2, B).
static void lut_row(const float read[4], const float shot[4], float* row /*10*4*/) {
    const float* z = normal_samples();
    for (int i = 0; i < kLutCols; ++i) {
        const float x = (float)i / 9.f;
        const float lin = x * x;
        float var[4];
        for (int c = 0; c < 4; ++c) {
            const float sd = std::sqrt(read[c] + std::max(lin, 0.f) * shot[c]);
            float acc = 0.f;
            for (int k = 0; k < 64; ++k) {
                const float d = std::sqrt(std::max(lin + sd * z[k], 0.f)) - x;
                acc += d * d;
            }
            var[c] = acc / 64.f;
        }
        row[i * 4 + 0] = var[0];
        row[i * 4 + 1] = (var[1] + var[2]) * 0.25f;
        row[i * 4 + 2] = var[3];
        row[i * 4 + 3] = 0.f;
    }
}

// LINEAR lookup of the 10 x 2 LUT (A9): u = luma * 0.9 + 0.05, v = row * 0.5 + 0.25.
static inline void lut_sample(const float* lut, float luma, int row, float out[4]) {
    const float u = luma * kNoiseLutScaleBias[0] + kNoiseLutScaleBias[2];
    const float v = (float)row * kNoiseLutScaleBias[1] + kNoiseLutScaleBias[3];
    const float x = u * (float)kLutCols - 0.5f;
    const float y = v * 2.f - 0.5f;
    const float x0f = std::floor(x), y0f = std::floor(y);
    const float ax = qfrac(x - x0f, 2), ay = qfrac(y - y0f, 2);
    const int xa = clampi((int)x0f, 0, kLutCols - 1), xb = clampi((int)x0f + 1, 0, kLutCols - 1);
    const int ya = clampi((int)y0f, 0, 1), yb = clampi((int)y0f + 1, 0, 1);
    for (int c = 0; c < 4; ++c) {
        const float top = lut[(ya * kLutCols + xa) * 4 + c] * (1.f - ax) + lut[(ya * kLutCols + xb) * 4 + c] * ax;
        const float bot = lut[(yb * kLutCols + xa) * 4 + c] * (1.f - ax) + lut[(yb * kLutCols + xb) * 4 + c] * ax;
        out[c] = top * (1.f - ay) + bot * ay;
    }
}

// ---------------------------------------------------------------------------------------
// §6 unblocker (UnblockerRaw16Halide), per unblocker/SPEC.md.
struct UnblockerParams {
    int tile = kUnblockerTile;
    bool green_on_even = false;
    float scale = kUnblockerScale, offset = kUnblockerOffset;
    float shot = 0.f, read = 0.f, black_green = 0.f;
};

static inline int reflect_index(int i, int n) {
    if (n <= 1) return 0;
    while (i < 0 || i >= n) {
        if (i < 0) i = -i - 1;
        if (i >= n) i = 2 * n - 1 - i;
    }
    return i;
}

static std::vector<uint8_t> run_unblocker(const RawFrame& f, const UnblockerParams& p,
                                          int& OW, int& OH, int threads) {
    const int PW = f.w / 2, PH = f.h / 2;
    OW = (PW + p.tile - 1) / p.tile;
    OH = (PH + p.tile - 1) / p.tile;
    std::vector<uint8_t> out((size_t)OW * OH, 0);
    if (PW <= 0 || PH <= 0) return out;
    // Green sites (x, y) within a quad.
    const int g1x = p.green_on_even ? 0 : 1, g1y = 0;
    const int g2x = p.green_on_even ? 1 : 0, g2y = 1;
    std::vector<int32_t> G1((size_t)PW * PH), G2((size_t)PW * PH), L((size_t)PW * PH);
    parallel_rows(PH, threads, [&](int y) {
        const uint16_t* r0 = f.dn + (size_t)(2 * y) * f.stride;
        const uint16_t* r1 = r0 + f.stride;
        for (int x = 0; x < PW; ++x) {
            const int a = (int)(g1y ? r1 : r0)[2 * x + g1x];
            const int b = (int)(g2y ? r1 : r0)[2 * x + g2x];
            G1[(size_t)y * PW + x] = a;
            G2[(size_t)y * PW + x] = b;
            L[(size_t)y * PW + x] = (a + b + 1) >> 1;
        }
    });
    // Low-pass [1 2 1]/4: vertical then horizontal, integer halving adds, reflected reads.
    std::vector<int32_t> V((size_t)PW * PH), B((size_t)PW * PH);
    parallel_rows(PH, threads, [&](int y) {
        const int ym = reflect_index(y - 1, PH), yp = reflect_index(y + 1, PH);
        for (int x = 0; x < PW; ++x) {
            const int32_t up = L[(size_t)ym * PW + x], dn = L[(size_t)yp * PW + x];
            V[(size_t)y * PW + x] = (((up + dn) >> 1) + L[(size_t)y * PW + x] + 1) >> 1;
        }
    });
    parallel_rows(PH, threads, [&](int y) {
        for (int x = 0; x < PW; ++x) {
            const int xm = reflect_index(x - 1, PW), xp = reflect_index(x + 1, PW);
            const int32_t l = V[(size_t)y * PW + xm], r = V[(size_t)y * PW + xp];
            B[(size_t)y * PW + x] = (((l + r + 1) >> 1) + V[(size_t)y * PW + x]) >> 1;
        }
    });
    // Scores on the (OW + 2) x (OH + 2) grid (ring of reflected tiles).
    const int SW = OW + 2, SH = OH + 2;
    std::vector<int32_t> S((size_t)SW * SH, 0);
    const int64_t NA = 2LL * p.tile * p.tile, NB = (int64_t)p.tile * p.tile;
    parallel_rows(SH, threads, [&](int sy) {
        const int ty = sy - 1;
        for (int sx = 0; sx < SW; ++sx) {
            const int tx = sx - 1;
            int64_t sa = 0, sa2 = 0, sb = 0, sb2 = 0;
            for (int j = 0; j < p.tile; ++j) {
                const int qy = reflect_index(ty * p.tile + j, PH);
                for (int i = 0; i < p.tile; ++i) {
                    const int qx = reflect_index(tx * p.tile + i, PW);
                    const size_t o = (size_t)qy * PW + qx;
                    const int64_t a = G1[o], b = G2[o], c = B[o];
                    sa += a + b;
                    sa2 += a * a + b * b;
                    sb += c;
                    sb2 += c * c;
                }
            }
            auto var_of = [](int64_t n, int64_t s, int64_t s2) -> int64_t {
                const int64_t num = n * s2 - s * s + (n * n) / 2;
                const int64_t den = n * n;
                int64_t q = num / den;
                if ((num % den != 0) && ((num < 0) != (den < 0))) --q;   // floor
                return q;
            };
            const int64_t varA = var_of(NA, sa, sa2);
            const int64_t varB = var_of(NB, sb, sb2);
            int64_t meanA = (sa + NA / 2) / NA;   // sums are non-negative
            const float noise = std::fma(p.shot, std::max((float)meanA - p.black_green, 0.f), p.read);
            const float num = std::fma(noise, -4.f, (float)varA);
            float u;
            if (varB == 0) {
                u = num > 0.f ? p.scale : 0.f;
            } else {
                const float k = 128.f / 9.f;
                u = p.scale * (std::sqrt(std::max(num, 0.f) / ((float)varB * k)) - p.offset);
            }
            u = std::min(std::max(u, 0.f), 1.f);
            S[(size_t)sy * SW + sx] = (int32_t)(255.f * u);
        }
    });
    // Output blur [1 2 1]/4: vertical (outer pair floor, centre round), then horizontal
    // (outer pair round, centre floor). Vertical for columns -1..OW (ring), rows 0..OH-1.
    std::vector<int32_t> VS((size_t)SW * OH);
    for (int y = 0; y < OH; ++y)
        for (int sx = 0; sx < SW; ++sx) {
            const int32_t up = S[(size_t)y * SW + sx];          // ring row y-1 -> sy = y
            const int32_t md = S[(size_t)(y + 1) * SW + sx];
            const int32_t dn = S[(size_t)(y + 2) * SW + sx];
            VS[(size_t)y * SW + sx] = (((up + dn) >> 1) + md + 1) >> 1;
        }
    for (int y = 0; y < OH; ++y)
        for (int x = 0; x < OW; ++x) {
            const int32_t l = VS[(size_t)y * SW + x], m = VS[(size_t)y * SW + x + 1],
                          r = VS[(size_t)y * SW + x + 2];
            out[(size_t)y * OW + x] = (uint8_t)((((l + r + 1) >> 1) + m) >> 1);
        }
    return out;
}

// ---------------------------------------------------------------------------------------
// §1.1 mean signal level and SNR.
static void mean_signal_level(const RawFrame& f, Cfa cfa, float black_g, float white,
                              float s_g, float o_g, double& msl, double& snr) {
    msl = snr = 0.0;
    const int w = f.w, h = f.h;
    const int x0 = (w / 8) & ~3, x1 = (7 * w / 8) & ~3;
    const int y0 = (h / 8) & ~1, y1 = (7 * h / 8) & ~1;
    // Green on the even row of a quad.
    const int gx = (cfa == Cfa::GRBG || cfa == Cfa::GBRG) ? 0 : 1;
    const int iw = (int)white;
    int shift = 0;
    while (iw >= 1024 && 1024 + ((iw - 1024) >> shift) > 2047) ++shift;
    std::vector<uint64_t> hist(2048, 0);
    uint64_t n = 0;
    for (int y = y0; y < y1; y += 8) {
        const uint16_t* row = f.dn + (size_t)y * f.stride;
        for (int x = x0; x < x1; x += 2) {
            const int v = row[x + gx];
            int b = v < 1024 ? v : 1024 + ((v - 1024) >> shift);
            b = std::min(b, 2047);
            ++hist[(size_t)b];
            ++n;
        }
    }
    if (n == 0) return;
    double m = 0.0;
    for (int b = 0; b < 2048; ++b) {
        if (!hist[(size_t)b]) continue;
        const double val = b < 1024 ? (double)b : 1024.0 + (double)((b - 1024) << shift);
        m += std::sqrt(std::max(val - (double)black_g, 0.0)) * (double)hist[(size_t)b];
    }
    m /= (double)n;
    msl = m * m / ((double)white - (double)black_g);
    snr = msl / std::sqrt((double)o_g + (double)s_g * msl);
}

// ---------------------------------------------------------------------------------------
struct FrameUniforms {
    float gains[4], blt[4];   // R, G1, G2, B
    float clip;
    float lut[2 * kLutCols * 4];
};

struct Robustness::Impl {
    Camera cam;
    int threads = 0;
    int W = 0, H = 0, GW = 0, GH = 0, QW = 0, QH = 0, OW = 0, OH = 0;
    int site_of[4] = {0, 1, 2, 3};
    float X0 = 0.f, base_iso = 0.f;
    ShotInfo info;
    float read_ref[4] = {}, shot_ref[4] = {};
    Tex4 base_guide, base_ref, cur_guide;
    std::vector<uint8_t> unb;
    std::vector<uint8_t> dil;          // last frame's dilated texture
    std::vector<float> accum;          // fp16 values
    std::vector<float> last_lut;
    bool keep = false;
    bool ready = false;

    float exposure_product(const RawFrame& f) const {
        float mi = cam.min_iso;
        if (!(mi > 0.f)) mi = std::min(base_iso, f.iso);
        if (!(mi > 0.f) || !(f.iso > 0.f) || !(f.exposure_ms > 0.f)) return 0.f;
        return f.exposure_ms * (f.iso / mi);
    }

    void uniforms_for(const RawFrame& f, float Xk, FrameUniforms& u) const {
        const float X0v = X0;
        const float white = cam.white_level;
        for (int c = 0; c < 4; ++c) {
            const float wb = cam.wb[kChannelColour[c]];
            const float black = f.black[site_of[c]];
            u.gains[c] = (X0v * wb / Xk) / (white - black);
            u.blt[c] = (-wb * X0v / Xk) * black / (white - black);
        }
        // §1.3
        const float g1 = X0v * cam.wb[1] / Xk;
        u.clip = (g1 >= 1.f) ? FLT_MAX
                             : ((g1 + X0v * cam.wb[1] / Xk) / 2.f) * ((white - 3.f) / white);
        // §1.4 noise models: row 0 reference, row 1 current.
        const float r = X0v / Xk;
        float read_cur[4], shot_cur[4];
        for (int c = 0; c < 4; ++c) {
            read_cur[c] = r * r * read_ref[c];
            shot_cur[c] = r * shot_ref[c];
        }
        lut_row(read_ref, shot_ref, &u.lut[0]);
        lut_row(read_cur, shot_cur, &u.lut[kLutCols * 4]);
    }

    // §3 GUIDE pass.
    void guide_pass(const RawFrame& f, const FrameUniforms& u, Tex4& out) const {
        out.w = GW;
        out.h = GH;
        out.px.assign((size_t)GW * GH * 4, 0);
        const float bx = kGuideBorderRaw / (float)W, by = kGuideBorderRaw / (float)H;
        parallel_rows(GH, threads, [&](int gy) {
            const float v = mirror_coord(((float)gy + 0.5f) / (float)GH, by);
            const int qyc = (int)std::floor(v * (float)GH);
            // Per-quad values of the three source rows, all columns.
            struct Q { float rgb[3], lrgb[3], gq, gl; };
            std::vector<Q> rows((size_t)3 * GW);
            for (int dy = -1; dy <= 1; ++dy) {
                const int qy = clampi(qyc + dy, 0, GH - 1);
                const uint16_t* r0 = f.dn + (size_t)(2 * qy) * f.stride;
                const uint16_t* r1 = r0 + f.stride;
                Q* dst = &rows[(size_t)(dy + 1) * GW];
                for (int qx = 0; qx < GW; ++qx) {
                    const float site[4] = {(float)r0[2 * qx], (float)r0[2 * qx + 1],
                                           (float)r1[2 * qx], (float)r1[2 * qx + 1]};
                    float lin[4], q[4];
                    for (int c = 0; c < 4; ++c) {
                        const float prod = site[site_of[c]] * u.gains[c];
                        lin[c] = std::max(0.f, prod + u.blt[c]);
                        q[c] = std::sqrt(lin[c]);
                    }
                    Q& o = dst[qx];
                    o.rgb[0] = q[0];
                    o.rgb[1] = (q[1] + q[2]) / 2.f;
                    o.rgb[2] = q[3];
                    // Second moments (A4): R and B from their linear values; the green
                    // colour's linear value is its square (the colour is (qG1 + qG2) / 2).
                    o.lrgb[0] = lin[0];
                    o.lrgb[1] = o.rgb[1] * o.rgb[1];
                    o.lrgb[2] = lin[3];
                    o.gq = q[1] + q[2];
                    o.gl = lin[1] + lin[2];
                }
            }
            static const float wk[3] = {1.f, 2.f, 1.f};
            for (int gx = 0; gx < GW; ++gx) {
                const float uu = mirror_coord(((float)gx + 0.5f) / (float)GW, bx);
                const int qxc = (int)std::floor(uu * (float)GW);
                float wsum[3] = {0, 0, 0}, s1[3] = {0, 0, 0}, s2[3] = {0, 0, 0};
                float gs1 = 0.f, gs2 = 0.f;
                const Q* centre = nullptr;
                for (int dy = -1; dy <= 1; ++dy) {
                    for (int dx = -1; dx <= 1; ++dx) {
                        const int qx = clampi(qxc + dx, 0, GW - 1);
                        const Q& o = rows[(size_t)(dy + 1) * GW + qx];
                        const float wgt = wk[dy + 1] * wk[dx + 1];
                        for (int c = 0; c < 3; ++c) {
                            wsum[c] += wgt * o.rgb[c];
                            s1[c] += o.rgb[c];
                            s2[c] += o.lrgb[c];
                        }
                        gs1 += o.gq;
                        gs2 += o.gl;
                        if (dx == 0 && dy == 0) centre = &o;
                    }
                }
                float avg[3], rgbvar[3];
                for (int c = 0; c < 3; ++c) {
                    avg[c] = wsum[c] / 16.f;
                    const float m = s1[c] / 9.f;
                    rgbvar[c] = s2[c] / 9.f - m * m;
                }
                const float gm = gs1 / 18.f;
                const float gvar = gs2 / 18.f - gm * gm;
                const float luma = 0.25f * avg[0] + 0.5f * avg[1] + 0.25f * avg[2];
                float nz[4];
                lut_sample(u.lut, luma, 1, nz);
                const float gvn = 2.f * nz[1];
                float col[3], var;
                if (gvar > kGreenOnlyFactor * gvn) {
                    col[0] = avg[0];
                    col[1] = centre->rgb[1];
                    col[2] = avg[2];
                    var = -std::max(rgbvar[1], gvar);
                } else {
                    col[0] = avg[0];
                    col[1] = avg[1];
                    col[2] = avg[2];
                    var = (rgbvar[0] + rgbvar[1] + rgbvar[2]) / 3.f;
                }
                if (centre->rgb[1] >= u.clip) col[0] = col[1] = col[2] = kClipColour;
                uint16_t* o = &out.px[((size_t)gy * GW + gx) * 4];
                o[0] = f2h_bits(f16_rtz(col[0], false));
                o[1] = f2h_bits(f16_rtz(col[1], false));
                o[2] = f2h_bits(f16_rtz(col[2], false));
                o[3] = f2h_bits(f16_rtz(var, false));
            }
        });
    }

    // §4 BASE REFERENCE FILTER.
    void base_reference(const Tex4& g, Tex4& out) const {
        out.w = g.w;
        out.h = g.h;
        out.px.assign(g.px.size(), 0);
        parallel_rows(g.h, threads, [&](int y) {
            const float v = ((float)y + 0.5f) / (float)g.h;
            for (int x = 0; x < g.w; ++x) {
                const float uu = ((float)x + 0.5f) / (float)g.w;
                float s[4], b[4];
                bspline_abs4(g, uu, v, s, 0);
                bilinear4(g, uu * (float)g.w, v * (float)g.h, b);
                const float w = (b[3] < 0.f || std::signbit(b[3])) ? -std::fabs(s[3]) : std::fabs(s[3]);
                uint16_t* o = &out.px[((size_t)y * g.w + x) * 4];
                o[0] = f2h_bits(f16_rtz(std::fabs(s[0]), false));
                o[1] = f2h_bits(f16_rtz(std::fabs(s[1]), false));
                o[2] = f2h_bits(f16_rtz(std::fabs(s[2]), false));
                o[3] = f2h_bits(f16_rtz(w, false));
            }
        });
    }

    float unblocker_sample(float uu, float vv) const {
        const float x = uu * (float)OW - 0.5f, y = vv * (float)OH - 0.5f;
        const float x0f = std::floor(x), y0f = std::floor(y);
        const float ax = qfrac(x - x0f, 3), ay = qfrac(y - y0f, 3);
        const int xa = clampi((int)x0f, 0, OW - 1), xb = clampi((int)x0f + 1, 0, OW - 1);
        const int ya = clampi((int)y0f, 0, OH - 1), yb = clampi((int)y0f + 1, 0, OH - 1);
        auto t = [&](int xx, int yy) { return (float)unb[(size_t)yy * OW + xx] / 255.f; };
        const float top = t(xa, ya) * (1.f - ax) + t(xb, ya) * ax;
        const float bot = t(xa, yb) * (1.f - ax) + t(xb, yb) * ax;
        return top * (1.f - ay) + bot * ay;
    }

    // §7 REJECTION pass.
    void rejection(const Tex4& gk, const FlowTexture& fl, const FrameUniforms& u,
                   std::vector<uint8_t>& rej) const {
        rej.assign((size_t)GW * GH, 0);
        const float bx = kRejectBorderGuide / (float)GW, by = kRejectBorderGuide / (float)GH;
        const float thr_unb = info.unblocker_threshold, thr_mot = info.motion_threshold;
        parallel_rows(GH, threads, [&](int gy) {
            const float tcy = ((float)gy + 0.5f) / (float)GH;
            for (int gx = 0; gx < GW; ++gx) {
                const float tcx = ((float)gx + 0.5f) / (float)GW;
                // Flow texel, NEAREST at tc * scale + jitter.
                const float fu = tcx * fl.scale_x + fl.jitter_x;
                const float fv = tcy * fl.scale_y + fl.jitter_y;
                const int fx = clampi((int)std::floor(fu * (float)fl.tw), 0, fl.tw - 1);
                const int fy = clampi((int)std::floor(fv * (float)fl.th), 0, fl.th - 1);
                const float* f3 = &fl.rgb[((size_t)fy * fl.tw + fx) * 3];
                const float wu = mirror_coord(tcx + f3[0], bx);
                const float wv = mirror_coord(tcy + f3[1], by);
                float unbv = unblocker_sample(tcx, tcy);
                if (f3[2] < thr_unb) unbv = 0.f;
                const bool prior = f3[2] > thr_mot;
                const uint16_t* rp = base_ref.at(gx, gy);
                float R[4] = {h2f(rp[0]), h2f(rp[1]), h2f(rp[2]), h2f(rp[3])};
                const bool green_only = R[3] < 0.f;
                R[3] = std::fabs(R[3]);
                float C[4];
                bspline_abs4(gk, wu, wv, C, 1);
                const float luma = green_only ? R[1] : (R[0] + R[1] + R[2]) / 3.f;
                float nR[4], nC[4];
                lut_sample(u.lut, luma, 0, nR);
                lut_sample(u.lut, luma, 1, nC);
                const float k = green_only ? kFilterVarScaleGreen : kFilterVarScaleRgb;
                for (int c = 0; c < 4; ++c) {
                    nR[c] *= k;
                    nC[c] *= k;
                }
                R[3] *= k;
                C[3] *= k;
                const float pv = 2.f * std::min(R[3], C[3]);
                const float minv = green_only ? nR[1] : (nR[0] + nR[1] + nR[2]) / 3.f;
                const float boost = (R[3] > kBoostVarianceThreshold * minv && prior) ? kMotionBoost : 1.f;
                float d2[3];
                for (int c = 0; c < 3; ++c) {
                    const float nvar = nR[c] + nC[c];
                    const float diff = C[c] - R[c];
                    d2[c] = std::max(0.f, diff * diff - nvar) / std::max(pv, nvar);
                }
                const float dist = (green_only ? kColorDiffMultGreen * d2[1]
                                               : kColorDiffMultRgb * ((d2[0] + d2[1] + d2[2]) / 3.f)) *
                                   boost;
                const float w = std::exp2(std::min(-dist, 0.f));
                const float weight = std::min(1.f - unbv, w);
                rej[(size_t)gy * GW + gx] = unorm8(1.f - weight);
            }
        });
    }

    // §8 DILATE pass.
    void dilate(const std::vector<uint8_t>& rej, std::vector<uint8_t>& out) const {
        out.assign((size_t)QW * QH, 0);
        parallel_rows(QH, threads, [&](int qy) {
            for (int qx = 0; qx < QW; ++qx) {
                // Exact sum of the 25 stored values (A12); frame weight * 255 =
                // 255 - (sum - 0.2 * 255) / 2, stored unorm8 with ties rounded down (A11).
                int sum = 0;
                for (int j = -1; j <= 3; ++j) {
                    const int y = clampi(2 * qy + j, 0, GH - 1);
                    for (int i = -1; i <= 3; ++i) {
                        const int x = clampi(2 * qx + i, 0, GW - 1);
                        sum += rej[(size_t)y * GW + x];
                    }
                }
                // 0.2 * 255 = 51 exactly (taken exactly, not via the float 0.2f).
                const double dz255 = std::round((double)kDilateDeadZone * 255.0);
                const double v255 = 255.0 - ((double)sum - dz255) / (double)kDilateDivisor;
                int q = (int)std::ceil(v255 - 0.5);   // nearest, ties down
                q = q < 0 ? 0 : (q > 255 ? 255 : q);
                out[(size_t)qy * QW + qx] = (uint8_t)q;
            }
        });
    }

    // §9 ACCUMULATE pass.
    void accumulate(const std::vector<uint8_t>& d) {
        const float ws = (float)info.weight_scale;
        for (size_t i = 0; i < accum.size(); ++i) {
            const float src = f16_rtz(((float)d[i] / 255.f) / ws, false);
            accum[i] = f16_rne((double)accum[i] + (double)src);
        }
    }
};

Robustness::Robustness() : d_(new Impl) {}
Robustness::~Robustness() = default;

bool Robustness::init(const RawFrame& base, const Camera& cam, int n_frames, int num_threads) {
    Impl& d = *d_;
    d.ready = false;
    if (!base.dn || base.w < 4 || base.h < 4 || !(cam.white_level > 0.f)) return false;
    d.cam = cam;
    d.threads = num_threads;
    d.W = base.w;
    d.H = base.h;
    d.GW = base.w / 2;
    d.GH = base.h / 2;
    d.QW = d.GW / 2;
    d.QH = d.GH / 2;
    cfa_sites(cam.cfa, d.site_of);
    d.base_iso = base.iso;
    d.X0 = d.exposure_product(base);
    if (!(d.X0 > 0.f)) return false;

    // §1.1 MSL / SNR (base frame, green).
    const float black_g = (base.black[d.site_of[1]] + base.black[d.site_of[2]]) * 0.5f;
    mean_signal_level(base, cam.cfa, black_g, cam.white_level, cam.noise_s[1], cam.noise_o[1],
                      d.info.msl, d.info.snr);
    // §1.6 thresholds and weight scale.
    d.info.motion_threshold = (2016.f / (float)d.GW) * kMotionThresholdFactor;
    d.info.unblocker_threshold = (2016.f / (float)d.GW) * kMotionThresholdFactor;
    d.info.n_frames = n_frames;
    d.info.weight_scale = weight_scale_for(n_frames);
    // §1.4 reference noise model.
    for (int c = 0; c < 4; ++c) {
        const int col = kChannelColour[c];
        const float wb = cam.wb[col];
        d.read_ref[c] = wb * wb * cam.noise_o[col];
        d.shot_ref[c] = wb * cam.noise_s[col];
    }
    // §3 + §4 base guide and base reference.
    FrameUniforms u0;
    d.uniforms_for(base, d.X0, u0);
    d.guide_pass(base, u0, d.base_guide);
    d.base_reference(d.base_guide, d.base_ref);
    if (!d.keep) {
        d.base_guide.px.clear();
        d.base_guide.px.shrink_to_fit();
    }
    // §6 unblocker on the base frame raw (unblocker/SPEC.md parameter derivation).
    UnblockerParams up;
    up.green_on_even = (cam.cfa == Cfa::GRBG || cam.cfa == Cfa::GBRG);
    // Green sites in raster order.
    {
        int gs[2], n = 0;
        for (int s = 0; s < 4 && n < 2; ++s)
            if (s == d.site_of[1] || s == d.site_of[2]) gs[n++] = s;
        up.black_green = (base.black[gs[0]] + base.black[gs[1]]) * 0.5f;
    }
    const float range = cam.white_level - up.black_green;
    const float s_g = (cam.noise_s[1] + cam.noise_s[1]) / 2.f;
    const float o_g = (cam.noise_o[1] + cam.noise_o[1]) / 2.f;
    const float range2 = range * range;
    up.shot = s_g * range;
    up.read = o_g * range2;
    d.info.unb_shot = up.shot;
    d.info.unb_read = up.read;
    d.info.unb_black = up.black_green;
    d.unb = run_unblocker(base, up, d.OW, d.OH, num_threads);

    d.accum.assign((size_t)d.QW * d.QH, 0.f);
    d.dil.assign((size_t)d.QW * d.QH, 255);
    d.ready = true;
    return true;
}

bool Robustness::process(const RawFrame& f, const FlowTexture& flow,
                         std::vector<uint8_t>* rej_out, std::vector<uint8_t>* dil_out) {
    Impl& d = *d_;
    if (!d.ready || !f.dn || f.w != d.W || f.h != d.H || flow.tw <= 0 || flow.th <= 0 ||
        flow.rgb.size() < (size_t)flow.tw * flow.th * 3)
        return false;
    const float Xk = d.exposure_product(f);
    if (!(Xk > 0.f)) return false;
    FrameUniforms u;
    d.uniforms_for(f, Xk, u);
    d.last_lut.assign(u.lut, u.lut + 2 * kLutCols * 4);
    Tex4 gk;
    d.guide_pass(f, u, gk);
    std::vector<uint8_t> rej;
    d.rejection(gk, flow, u, rej);
    if (d.keep) d.cur_guide = std::move(gk);
    else gk = Tex4();
    std::vector<uint8_t> dil;
    d.dilate(rej, dil);
    d.accumulate(dil);
    d.dil = dil;
    if (rej_out) *rej_out = std::move(rej);
    if (dil_out) *dil_out = std::move(dil);
    return true;
}

float Robustness::merge_weight(float u, float v) const {
    const Impl& d = *d_;
    const float x = u * (float)d.QW - 0.5f, y = v * (float)d.QH - 0.5f;
    const float x0f = std::floor(x), y0f = std::floor(y);
    const float ax = qfrac(x - x0f, 4), ay = qfrac(y - y0f, 4);
    const int xa = clampi((int)x0f, 0, d.QW - 1), xb = clampi((int)x0f + 1, 0, d.QW - 1);
    const int ya = clampi((int)y0f, 0, d.QH - 1), yb = clampi((int)y0f + 1, 0, d.QH - 1);
    auto t = [&](int xx, int yy) { return (float)d.dil[(size_t)yy * d.QW + xx] / 255.f; };
    const float top = t(xa, ya) * (1.f - ax) + t(xb, ya) * ax;
    const float bot = t(xa, yb) * (1.f - ax) + t(xb, yb) * ax;
    return top * (1.f - ay) + bot * ay;
}

void Robustness::merge_weight_plane(int out_h, int out_w, float* dst) const {
    parallel_rows(out_h, d_->threads, [&](int y) {
        const float v = ((float)y + 0.5f) / (float)out_h;
        for (int x = 0; x < out_w; ++x)
            dst[(size_t)y * out_w + x] = merge_weight(((float)x + 0.5f) / (float)out_w, v);
    });
}

const std::vector<float>& Robustness::accumulated() const { return d_->accum; }

std::vector<uint8_t> Robustness::fraction_u8() const {
    const Impl& d = *d_;
    std::vector<uint8_t> out(d.accum.size(), 0);
    const float n = (float)std::max(1, d.info.n_frames);
    const float alpha_scale = (float)d.info.weight_scale / n, alpha_bias = 1.f / n;
    for (size_t i = 0; i < out.size(); ++i)
        out[i] = unorm8(d.accum[i] * alpha_scale + alpha_bias);
    return out;
}

bool Robustness::write_fraction_png(const std::string& path) const {
    if (!d_->ready) return false;
    const std::vector<uint8_t> px = fraction_u8();
    return write_png_gray8(path, px.data(), d_->QW, d_->QH);
}

const ShotInfo& Robustness::shot() const { return d_->info; }
int Robustness::guide_w() const { return d_->GW; }
int Robustness::guide_h() const { return d_->GH; }
int Robustness::quarter_w() const { return d_->QW; }
int Robustness::quarter_h() const { return d_->QH; }
const std::vector<uint16_t>& Robustness::base_guide_half() const { return d_->base_guide.px; }
const std::vector<uint16_t>& Robustness::base_ref_half() const { return d_->base_ref.px; }
const std::vector<uint16_t>& Robustness::last_guide_half() const { return d_->cur_guide.px; }
const std::vector<uint8_t>& Robustness::unblocker() const { return d_->unb; }
int Robustness::unblocker_w() const { return d_->OW; }
int Robustness::unblocker_h() const { return d_->OH; }
const std::vector<float>& Robustness::last_lut() const { return d_->last_lut; }
void Robustness::set_keep_intermediates(bool keep) { d_->keep = keep; }
std::vector<uint16_t> Robustness::test_base_reference(const std::vector<uint16_t>& g) const {
    Tex4 in, out;
    in.w = d_->GW;
    in.h = d_->GH;
    in.px = g;
    d_->base_reference(in, out);
    return out.px;
}

void Robustness::test_set_base_ref(const std::vector<uint16_t>& half_rgba) {
    if (half_rgba.size() == d_->base_ref.px.size()) d_->base_ref.px = half_rgba;
}

bool Robustness::test_process_textures(const std::vector<uint16_t>& guide_half_rgba,
                                       const float* lut2x10x4, const FlowTexture& flow,
                                       std::vector<uint8_t>* rej_out, std::vector<uint8_t>* dil_out) {
    Impl& d = *d_;
    if (!d.ready || guide_half_rgba.size() != (size_t)d.GW * d.GH * 4) return false;
    FrameUniforms u{};
    std::copy(lut2x10x4, lut2x10x4 + 2 * kLutCols * 4, u.lut);
    Tex4 gk;
    gk.w = d.GW;
    gk.h = d.GH;
    gk.px = guide_half_rgba;
    std::vector<uint8_t> rej, dil;
    d.rejection(gk, flow, u, rej);
    d.dilate(rej, dil);
    d.accumulate(dil);
    d.dil = dil;
    if (rej_out) *rej_out = std::move(rej);
    if (dil_out) *dil_out = std::move(dil);
    return true;
}

void Robustness::release_textures() {
    Impl& d = *d_;
    d.base_guide = Tex4();
    d.base_ref = Tex4();
    d.cur_guide = Tex4();
    std::vector<uint8_t>().swap(d.unb);
}

// ---------------------------------------------------------------------------------------
FlowTexture flow_texture_from_tiles(const float* dxdy, int nx, int ny, int tile_raw_px,
                                    int raw_w, int raw_h) {
    FlowTexture t;
    if (!dxdy || nx <= 0 || ny <= 0 || tile_raw_px <= 0 || raw_w <= 0 || raw_h <= 0) return t;
    t.tw = nx;
    t.th = ny;
    t.rgb.assign((size_t)nx * ny * 3, 0.f);
    std::vector<float> ux((size_t)nx * ny), uy((size_t)nx * ny);
    for (size_t i = 0; i < (size_t)nx * ny; ++i) {
        ux[i] = dxdy[2 * i + 0] / (float)raw_w;   // raw px -> UV
        uy[i] = dxdy[2 * i + 1] / (float)raw_h;
    }
    for (int ty = 0; ty < ny; ++ty)
        for (int tx = 0; tx < nx; ++tx) {
            float mnx = INFINITY, mxx = -INFINITY, mny = INFINITY, mxy = -INFINITY;
            for (int j = -1; j <= 1; ++j)
                for (int i = -1; i <= 1; ++i) {
                    const int yy = ty + j, xx = tx + i;
                    if (yy < 0 || yy >= ny || xx < 0 || xx >= nx) continue;
                    const size_t o = (size_t)yy * nx + xx;
                    mnx = std::min(mnx, ux[o]);
                    mxx = std::max(mxx, ux[o]);
                    mny = std::min(mny, uy[o]);
                    mxy = std::max(mxy, uy[o]);
                }
            const float ex = mxx - mnx, ey = mxy - mny;
            const size_t o = (size_t)ty * nx + tx;
            t.rgb[o * 3 + 0] = f16_rtz(ux[o], true);
            t.rgb[o * 3 + 1] = f16_rtz(uy[o], true);
            t.rgb[o * 3 + 2] = f16_rtz(std::sqrt(ex * ex + ey * ey), true);
        }
    // Lookup: texel = floor((tc * W / (tile * nx)) * nx), i.e. the tile containing the pixel.
    t.scale_x = (float)raw_w / ((float)tile_raw_px * (float)nx);
    t.scale_y = (float)raw_h / ((float)tile_raw_px * (float)ny);
    return t;
}

// ---------------------------------------------------------------------------------------
// PNG (grey 8-bit, zlib stream of stored blocks).
static uint32_t crc32_of(const uint8_t* p, size_t n, uint32_t crc = 0) {
    static uint32_t table[256];
    static bool init = [] {
        for (uint32_t i = 0; i < 256; ++i) {
            uint32_t c = i;
            for (int k = 0; k < 8; ++k) c = (c & 1) ? 0xedb88320u ^ (c >> 1) : c >> 1;
            table[i] = c;
        }
        return true;
    }();
    (void)init;
    crc = ~crc;
    for (size_t i = 0; i < n; ++i) crc = table[(crc ^ p[i]) & 0xffu] ^ (crc >> 8);
    return ~crc;
}

bool write_png_gray8(const std::string& path, const uint8_t* px, int w, int h) {
    if (!px || w <= 0 || h <= 0) return false;
    std::vector<uint8_t> raw;
    raw.reserve((size_t)(w + 1) * h);
    for (int y = 0; y < h; ++y) {
        raw.push_back(0);
        raw.insert(raw.end(), px + (size_t)y * w, px + (size_t)(y + 1) * w);
    }
    std::vector<uint8_t> z;
    z.push_back(0x78);
    z.push_back(0x01);
    size_t pos = 0;
    uint32_t a = 1, b = 0;
    for (uint8_t c : raw) {
        a = (a + c) % 65521u;
        b = (b + a) % 65521u;
    }
    do {
        const size_t len = std::min<size_t>(65535, raw.size() - pos);
        const bool last = pos + len == raw.size();
        z.push_back(last ? 1 : 0);
        z.push_back((uint8_t)(len & 0xff));
        z.push_back((uint8_t)(len >> 8));
        z.push_back((uint8_t)(~len & 0xff));
        z.push_back((uint8_t)((~len >> 8) & 0xff));
        z.insert(z.end(), raw.begin() + (long)pos, raw.begin() + (long)(pos + len));
        pos += len;
    } while (pos < raw.size());
    const uint32_t adler = (b << 16) | a;
    for (int s = 24; s >= 0; s -= 8) z.push_back((uint8_t)(adler >> s));

    FILE* fp = std::fopen(path.c_str(), "wb");
    if (!fp) return false;
    auto put32 = [&](std::vector<uint8_t>& v, uint32_t x) {
        for (int s = 24; s >= 0; s -= 8) v.push_back((uint8_t)(x >> s));
    };
    auto chunk = [&](const char* type, const std::vector<uint8_t>& data) {
        std::vector<uint8_t> c;
        put32(c, (uint32_t)data.size());
        std::vector<uint8_t> td(type, type + 4);
        td.insert(td.end(), data.begin(), data.end());
        c.insert(c.end(), td.begin(), td.end());
        put32(c, crc32_of(td.data(), td.size()));
        std::fwrite(c.data(), 1, c.size(), fp);
    };
    static const uint8_t sig[8] = {0x89, 'P', 'N', 'G', 0x0d, 0x0a, 0x1a, 0x0a};
    std::fwrite(sig, 1, 8, fp);
    std::vector<uint8_t> ihdr;
    put32(ihdr, (uint32_t)w);
    put32(ihdr, (uint32_t)h);
    ihdr.push_back(8);   // bit depth
    ihdr.push_back(0);   // grey
    ihdr.push_back(0);
    ihdr.push_back(0);
    ihdr.push_back(0);
    chunk("IHDR", ihdr);
    chunk("IDAT", z);
    chunk("IEND", {});
    const bool ok = std::ferror(fp) == 0;
    std::fclose(fp);
    return ok;
}

} // namespace rob84md
} // namespace hhsr
