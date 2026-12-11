// FRONT stages: PrepForStrayLight, the stray-light map estimate (C++), SubtractStrayLight (RCam 8.4 equivalents,
// our own code).
#include "f84_front.h"
#include "f84_front_common.h"

namespace f84 {

using namespace fr;

static inline int32_t rshr32(int64_t a, int n) { return (int32_t)((a + (1ll << (n - 1))) >> n); }

int g_prep_xmax_off = 2;   // test hook: last usable input column = W - g_prep_xmax_off

// log-linear code (ApplyGainMapAndCcm encoding) -> linear, as Prep decodes it (16-bit lanes)
static inline int16_t prep_decode(int32_t v32) {
    const int16_t v = (int16_t)v32;
    const uint16_t a = (uint16_t)(v < 0 ? -(int32_t)v : v);
    const int e = a >> 8;
    const int m = a & 0xff;
    const uint16_t p = (uint16_t)(e < 16 ? (1u << e) : 0u);
    const int16_t val = (int16_t)((int16_t)p + (int16_t)(((int32_t)(int16_t)p * m + 128) >> 8));
    if (v > 256) return val;
    if (v < -256) return (int16_t)-val;
    return (int16_t)((int16_t)(v + 64) >> 7);
}

// in: W x H x 3 i16 planar (log-linear codes); out: OW x OH x 3 i16 planar (OW = W >> k, OH = H >> k)
void prep_for_stray_light(const int16_t* in, int W, int H, int log2f, int16_t* out, int OW, int OH) {
    const int F = 1 << log2f;
    const size_t ip = (size_t)W * H, op = (size_t)OW * OH;
    const int xmax = W - g_prep_xmax_off;
    for (int c = 0; c < 3; ++c)
        for (int i = 0; i < OH; ++i) {
            for (int j = 0; j < OW; ++j) {
                int64_t sx = 0;
                for (int dx = 0; dx < F; ++dx) {
                    const int xx = std::min(std::max(F * j + dx, 0), std::max(xmax, 0));
                    int64_t sy = 0;
                    for (int dy = 0; dy < F; ++dy) {
                        const int yy = std::min(std::max(F * i + dy, 0), H - 1);
                        sy += in[c * ip + (size_t)yy * W + xx];
                    }
                    sx += rshr32(sy, log2f);
                }
                out[c * op + (size_t)i * OW + j] = prep_decode(rshr32(sx, log2f));
            }
        }
}

// exact float decode of a log-linear code (SubtractStrayLight)
static inline float ll_decode_f(int16_t v) {
    const uint16_t a = (uint16_t)(v < 0 ? -(int32_t)v : v);
    const float p2 = bits2f((uint32_t)((0x7f + (a >> 8)) & 0x1ff) << 23);
    const float m = (float)(a & 0xff);
    const float val = fma_(m * p2, bits2f(0x3b800000), p2);
    if (v > 256) return val;
    if (v < -256) return -val;
    return (float)v * bits2f(0x3c000000);
}

static inline int16_t ll_encode(float s) {
    const float lin = rne(s * 128.0f);
    const uint32_t ab = f2bits(std::fabs(s));
    const int32_t e = (int32_t)((ab >> 23) & 0xff) - 127;
    const int32_t code = (int32_t)(((uint32_t)e << 8) | ((ab >> 15) & 0xffu));
    const int16_t c16 = sat16(code);
    const int16_t sgn = s > 0.0f ? c16 : (int16_t)-c16;
    if (c16 > 256) return sgn;
    return (int16_t)fcvtzs(lin);
}

static inline int16_t lerp_u16s(int16_t a, int16_t b, uint16_t w) {
    // (a*(65535-w) + b*w) / 65535, rounded, on the offset-binary representation
    const uint32_t ua = (uint16_t)a ^ 0x8000u, ub = (uint16_t)b ^ 0x8000u;
    uint32_t t = ub * w + ua * (uint16_t)(w ^ 0xffffu) + 0x8000u;
    t = (t + (t >> 16)) >> 16;
    return (int16_t)((uint16_t)t ^ 0x8000u);
}

int g_sub_rate_mode = 0;

// in/out: W x H x 3 i16 planar log-linear codes (may alias); map: MW(=W) x MH x 3 i16 PLANAR (RCam passes it
// interleaved); per pixel the map is lerped along y; scale = (max(inmax - cs*mapmax, -1) + 1) / (max(inmax, 0) + 1);
// out_c = encode(scale * max(in_c - ls*map_c, 0)) (in_c decoded to linear).
void subtract_stray_light(const int16_t* in, int W, int H, const int16_t* map, int MW, int MH, int16_t* out,
                          float luma_strength, float chroma_strength) {
    const size_t n = (size_t)W * H, mn = (size_t)MW * MH;
    float rate;
    if (g_sub_rate_mode == 0) rate = (float)MH / (float)H;
    else rate = (float)(MH - 1) / (float)(H - 1 > 0 ? H - 1 : 1);
    for (int y = 0; y < H; ++y) {
        const float fy = rate * (float)y;
        const int iy = fcvtzs(std::floor(fy));
        const int j0 = std::min(std::max(iy, 0), MH - 1), j1 = std::min(std::max(iy + 1, 0), MH - 1);
        const uint16_t w = (uint16_t)fcvtzs((fy - (float)iy) * 65535.0f);
        for (int x = 0; x < W; ++x) {
            const size_t o = (size_t)y * W + x;
            const int mx = std::min(std::max(x, 0), MW - 1);
            float dec[3];
            int16_t mp[3];
            for (int c = 0; c < 3; ++c) {
                dec[c] = ll_decode_f(in[c * n + o]);
                mp[c] = lerp_u16s(map[c * mn + (size_t)j0 * MW + mx], map[c * mn + (size_t)j1 * MW + mx], w);
            }
            const float inmax = a_fmax(dec[0], a_fmax(dec[1], dec[2]));
            const int16_t mmax = std::max(mp[0], std::max(mp[1], mp[2]));
            const float den = a_fmax(inmax, 0.0f) + 1.0f;
            const float num = a_fmax(fma_(-chroma_strength, (float)mmax, inmax), -1.0f) + 1.0f;
            const float scale = num / den;
            for (int c = 0; c < 3; ++c) {
                const float d = a_fmax(fma_(-luma_strength, (float)mp[c], dec[c]), 0.0f);
                out[c * n + o] = ll_encode(scale * d);
            }
        }
    }
}

}  // namespace f84
