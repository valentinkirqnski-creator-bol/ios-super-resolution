#include "film_look.h"

#include "parallel.h"

#include <algorithm>
#include <cmath>
#include <vector>

namespace hhsr {
namespace {

constexpr int kN = 33;   // steps per channel of the colour table

float clamp01(float v) { return std::min(1.f, std::max(0.f, v)); }

// The presets' colours: least-squares fits in display sRGB. Per output channel: a constant, a line that may bend at nine
// brightness steps for each input channel, products of the channels, and terms of how coloured the pixel is and in
// which direction.
constexpr int kTerms = 68;
constexpr float kBend[9] = {0.f, .06f, .13f, .22f, .34f, .48f, .63f, .78f, .9f};
constexpr float kFit[kFilmPresets][kTerms][3] = {
    {   // Film1
        {0.10216f, 0.10344f, 0.15387f},
        {0.10024f, 0.00022f, 0.09764f},
        {0.11369f, -0.00243f, -0.09903f},
        {0.18344f, -0.08581f, 0.02382f},
        {0.49315f, 0.04503f, -0.00937f},
        {0.7124f, -0.05041f, -0.0544f},
        {-0.0222f, -0.07333f, 0.06244f},
        {-0.53368f, -0.01883f, -0.03406f},
        {-0.18163f, -0.08423f, 0.02873f},
        {0.15743f, -0.04954f, 0.01641f},
        {0.03807f, 0.11069f, -0.01353f},
        {-0.04759f, 0.11362f, -0.03129f},
        {0.02892f, 0.21228f, -0.01351f},
        {-0.00791f, 0.49551f, 0.06067f},
        {0.0742f, 0.65748f, 0.1175f},
        {0.06266f, 0.10115f, 0.0159f},
        {-0.01194f, -0.4566f, 0.01138f},
        {0.06008f, -0.10976f, 0.04619f},
        {0.02114f, 0.1237f, 0.07928f},
        {0.02277f, -0.0003f, -0.02674f},
        {-0.03281f, -0.01205f, 0.01981f},
        {-0.00982f, 0.00385f, 0.06992f},
        {0.0103f, 0.02461f, 0.21415f},
        {0.00578f, 0.03734f, 0.56262f},
        {-0.01552f, 0.06885f, 0.25025f},
        {0.01846f, 0.02425f, -0.00142f},
        {-0.01999f, 0.09937f, -0.21961f},
        {0.03372f, 0.07975f, 0.17679f},
        {0.28949f, -0.04379f, -0.14005f},
        {-0.05946f, 0.50946f, 1.25252f},
        {0.16776f, -0.03209f, -0.19869f},
        {-0.04575f, -0.00945f, 0.11361f},
        {-0.54053f, 0.55044f, -0.26005f},
        {0.22447f, -0.58155f, 0.31781f},
        {-0.24298f, -0.45139f, -0.62075f},
        {0.13243f, -0.09011f, -0.71198f},
        {-0.24799f, 0.02738f, 0.34144f},
        {0.0738f, -0.13268f, -0.23428f},
        {-0.00155f, 0.01696f, 0.01851f},
        {-0.00236f, -0.00084f, 0.01586f},
        {0.11722f, 0.13398f, 0.07273f},
        {-0.08588f, -0.08817f, -0.0446f},
        {0.03134f, 0.04581f, 0.02813f},
        {-0.19532f, -0.22059f, -0.11809f},
        {0.02487f, 0.00309f, -0.00082f},
        {0.18256f, 0.31507f, -0.14782f},
        {0.00377f, 0.01371f, 0.02285f},
        {-0.34767f, 0.03672f, -0.02106f},
        {0.06437f, -0.11239f, 0.03159f},
        {0.09063f, 0.10101f, -0.10464f},
        {-0.05531f, -0.05009f, 0.02373f},
        {0.06864f, 0.02113f, -0.04341f},
        {-0.02607f, -0.0148f, -0.03725f},
        {-0.08042f, 0.05461f, -0.03931f},
        {0.03103f, 0.03908f, 0.0792f},
        {-0.03731f, -0.10567f, -0.0591f},
        {-0.02972f, -0.00889f, -0.00505f},
        {-0.08012f, -0.01711f, -0.06329f},
        {-0.02439f, 0.05819f, 0.0101f},
        {-0.04799f, -0.05392f, 0.05011f},
        {-0.00041f, -0.02389f, 0.03277f},
        {0.03557f, 0.03224f, 0.04108f},
        {0.02788f, 0.03883f, -0.0458f},
        {-0.06421f, 0.01588f, 0.14982f},
        {-0.01369f, -0.05293f, -0.01329f},
        {-0.00683f, -0.03771f, 0.05848f},
        {-0.00841f, -0.03594f, -0.00465f},
        {-0.01449f, -0.02088f, 0.00014f},
    },
    {   // Film2
        {0.02163f, 0.024f, 0.02333f},
        {0.25297f, -0.02127f, -0.14205f},
        {0.48356f, 0.00497f, 0.02929f},
        {0.95134f, 0.14629f, 0.09864f},
        {0.34719f, 0.02851f, 0.08473f},
        {-0.50838f, -0.12347f, -0.04786f},
        {-0.3032f, -0.12852f, -0.05029f},
        {-0.08606f, -0.07179f, 0.03627f},
        {0.00754f, -0.09708f, -0.03685f},
        {0.0145f, -0.06016f, 0.0126f},
        {-0.06646f, 0.06156f, -0.00045f},
        {0.16664f, 0.29687f, 0.16995f},
        {0.20293f, 0.59266f, 0.20431f},
        {0.08076f, 0.22775f, 0.05197f},
        {-0.0917f, -0.20777f, 0.01912f},
        {0.05084f, -0.13878f, -0.03154f},
        {-0.01743f, 0.09251f, -0.01771f},
        {-0.04395f, 0.1463f, 0.02729f},
        {-0.07781f, 0.23041f, 0.05297f},
        {-0.05855f, 0.021f, -0.06066f},
        {0.07216f, 0.11456f, 0.12704f},
        {0.00906f, 0.11533f, 0.48533f},
        {-0.02559f, 0.15644f, 0.55497f},
        {0.12949f, -0.20582f, -0.14815f},
        {-0.00986f, -0.20834f, -0.3389f},
        {0.03447f, -0.09079f, 0.03704f},
        {-0.04483f, -0.02207f, 0.17961f},
        {0.02879f, -0.11387f, 0.13314f},
        {-1.04427f, -0.03648f, -0.69806f},
        {-0.44839f, 0.57431f, 0.43953f},
        {-0.00727f, -0.45598f, -0.03705f},
        {0.19642f, 0.11626f, 0.2712f},
        {0.13182f, -0.22988f, 0.2709f},
        {0.48306f, -0.19933f, -0.21085f},
        {-0.19283f, -0.56277f, 0.11095f},
        {0.46618f, -0.16891f, -0.66853f},
        {-0.39123f, 0.62792f, 0.16688f},
        {-0.13493f, 0.14264f, -0.29756f},
        {0.06655f, 0.04975f, 0.20198f},
        {0.07327f, 0.077f, 0.21327f},
        {-0.05084f, 0.0951f, -0.02982f},
        {0.03621f, -0.09746f, 0.00877f},
        {-0.01464f, -0.00237f, -0.02105f},
        {0.02779f, -0.12705f, -0.131f},
        {-0.26545f, 0.20504f, 0.1232f},
        {-0.51343f, -0.20925f, -0.30198f},
        {0.40933f, -0.33625f, -0.15185f},
        {0.18001f, 0.22847f, 0.46883f},
        {0.00088f, 0.00598f, -0.04555f},
        {-0.46445f, 0.00265f, 0.05336f},
        {-0.12122f, -0.10283f, -0.15961f},
        {-0.32736f, -0.02743f, -0.03593f},
        {0.15546f, 0.06907f, -0.00134f},
        {-0.17636f, -0.02334f, -0.27628f},
        {-0.12219f, -0.18943f, -0.0355f},
        {0.0031f, -0.06216f, 0.37515f},
        {0.14971f, 0.02521f, 0.07316f},
        {-0.06428f, 0.19744f, 0.15403f},
        {0.09753f, 0.02021f, 0.12115f},
        {-0.02236f, 0.06051f, 0.15757f},
        {0.12343f, -0.21961f, -0.09928f},
        {-0.52595f, 0.36287f, 0.51339f},
        {-0.31641f, 0.52095f, 0.14526f},
        {0.34768f, -0.10362f, -0.25061f},
        {0.07154f, -0.11358f, -0.14097f},
        {0.05333f, -0.08105f, -0.04278f},
        {-0.04882f, -0.10823f, -0.05553f},
        {-0.07944f, 0.08473f, 0.13723f},
    },
    {   // Film3
        {0.1854f, 0.17815f, 0.1265f},
        {-0.08473f, -0.05366f, -0.06312f},
        {0.23908f, -0.00126f, 0.02349f},
        {0.38449f, 0.12725f, 0.06981f},
        {0.25498f, 0.08733f, -0.06725f},
        {0.13811f, -0.01861f, -0.00488f},
        {-0.11769f, -0.05313f, -0.02083f},
        {-0.22341f, -0.17138f, -0.03878f},
        {0.1617f, 0.02385f, 0.03845f},
        {0.47637f, 0.17609f, 0.0771f},
        {-0.03313f, -0.1152f, -0.02582f},
        {-0.19054f, -0.03151f, -0.12039f},
        {-0.1237f, -0.00067f, 0.17148f},
        {0.05943f, 0.08794f, 0.09038f},
        {0.34455f, 0.57306f, 0.26259f},
        {-0.27097f, -0.04216f, -0.10196f},
        {0.11701f, -0.15655f, -0.03844f},
        {0.21209f, 0.01671f, 0.08727f},
        {0.10095f, 0.21547f, 0.14656f},
        {-0.06151f, -0.08431f, -0.02762f},
        {-0.03347f, -0.01044f, 0.095f},
        {-0.04953f, -0.04872f, 0.19708f},
        {0.0284f, 0.03551f, 0.24154f},
        {-0.01333f, 0.1145f, 0.2284f},
        {0.01187f, 0.11269f, 0.0527f},
        {-0.1261f, -0.10446f, -0.19436f},
        {0.00473f, -0.05476f, 0.04199f},
        {0.09707f, 0.12719f, 0.2104f},
        {0.84736f, 0.78384f, 0.13705f},
        {0.32678f, 1.0622f, 0.93943f},
        {0.77001f, 0.32738f, 0.28611f},
        {-0.17532f, -0.43402f, -0.25072f},
        {-0.87973f, -0.10103f, -0.13501f},
        {0.19042f, -0.21247f, -0.04242f},
        {-0.51866f, -0.76287f, -0.39047f},
        {0.23405f, -0.13459f, -0.45217f},
        {-0.57107f, -0.21531f, 0.35521f},
        {-0.16105f, 0.00582f, -0.56386f},
        {0.03416f, 0.04002f, 0.0222f},
        {0.03193f, 0.00995f, -0.01616f},
        {0.30691f, 0.24094f, 0.1953f},
        {-0.21906f, -0.14145f, -0.11011f},
        {0.08785f, 0.0995f, 0.08519f},
        {-0.51879f, -0.41591f, -0.36959f},
        {0.07331f, -0.03435f, -0.02399f},
        {0.29903f, 0.1619f, -0.16499f},
        {-0.04669f, 0.10916f, 0.0324f},
        {-0.43308f, -0.10385f, 0.08064f},
        {0.01997f, -0.02372f, -0.02998f},
        {-0.03378f, 0.00128f, -0.13357f},
        {-0.1003f, -0.00427f, -0.00737f},
        {0.0319f, 0.1363f, -0.01964f},
        {-0.02433f, 0.00764f, -0.00498f},
        {0.01767f, 0.21387f, -0.07612f},
        {0.10576f, 0.0268f, 0.05542f},
        {-0.20112f, -0.35302f, -0.06055f},
        {-0.00959f, 0.00751f, 0.07812f},
        {-0.06708f, 0.00487f, 0.01184f},
        {0.07734f, 0.11027f, 0.16367f},
        {0.06719f, 0.06554f, 0.13414f},
        {-0.05344f, -0.03344f, -0.04775f},
        {0.09731f, -0.12751f, -0.1242f},
        {0.11664f, 0.06304f, 0.08255f},
        {-0.15131f, 0.07725f, 0.31874f},
        {0.00959f, 0.02104f, -0.09309f},
        {0.02079f, -0.02175f, -0.00215f},
        {0.02612f, 0.02043f, -0.01937f},
        {-0.02952f, -0.08265f, -0.01563f},
    },
};

void film_colour(int preset, const float in[3], float out[3]) {
    const float r = in[0], g = in[1], b = in[2];
    float f[kTerms];
    int n = 0;
    f[n++] = 1.f;
    for (int c = 0; c < 3; ++c)
        for (float k : kBend) f[n++] = std::max(in[c] - k, 0.f);
    for (float v : {r * g, g * b, r * b, r * g * b, r * r * g, g * g * r, g * g * b, b * b * g, r * r * b, b * b * r}) f[n++] = v;
    const float lo = std::min(r, std::min(g, b)), hi = std::max(r, std::max(g, b)), s = hi - lo;
    for (float v : {lo, hi, s * s, s * lo, s * hi, s * s * hi}) f[n++] = v;
    for (float d : {r - g, g - b, r - b}) {
        const float e = std::fabs(d);
        for (float v : {e, e * d, e * hi, e * d * hi, std::max(d - .15f, 0.f), std::max(-d - .15f, 0.f),
                        std::max(d - .4f, 0.f), std::max(-d - .4f, 0.f)})
            f[n++] = v;
    }
    for (int c = 0; c < 3; ++c) {
        float v = 0.f;
        for (int i = 0; i < n; ++i) v += f[i] * kFit[preset][i][c];
        out[c] = clamp01(v);
    }
}

// A square of noise that repeats without a seam, smoothed by a Gaussian; mean 0, deviation 1.
struct Noise {
    int n = 0;
    std::vector<float> v;

    Noise(int size, float sigma, uint32_t seed) : n(size), v((size_t)size * size) {
        for (float& x : v) {   // sum of uniform numbers: close enough to normal, and the same on every phone
            float s = 0.f;
            for (int k = 0; k < 4; ++k) {
                seed ^= seed << 13;
                seed ^= seed >> 17;
                seed ^= seed << 5;
                s += (float)(seed >> 8) * (1.f / 16777216.f) - .5f;
            }
            x = s;
        }
        const int R = std::max(1, (int)std::ceil(3.f * sigma));
        std::vector<float> k((size_t)R + 1), t(v.size());
        for (int i = 0; i <= R; ++i) k[(size_t)i] = std::exp(-.5f * (float)(i * i) / (sigma * sigma));
        for (int y = 0; y < n; ++y)
            for (int x = 0; x < n; ++x) {
                float s = k[0] * at(x, y);
                for (int i = 1; i <= R; ++i) s += k[(size_t)i] * (at((x + i) % n, y) + at((x + n - i) % n, y));
                t[(size_t)y * n + x] = s;
            }
        v.swap(t);
        double sum = 0, sq = 0;
        for (int y = 0; y < n; ++y)
            for (int x = 0; x < n; ++x) {
                float s = k[0] * at(x, y);
                for (int i = 1; i <= R; ++i) s += k[(size_t)i] * (at(x, (y + i) % n) + at(x, (y + n - i) % n));
                t[(size_t)y * n + x] = s;
                sum += s;
                sq += (double)s * s;
            }
        v.swap(t);
        const double mean = sum / (double)v.size(), dev = std::sqrt(std::max(1e-20, sq / (double)v.size() - mean * mean));
        for (float& x : v) x = (float)((x - mean) / dev);
    }
    float at(int x, int y) const { return v[(size_t)y * n + x]; }
};

}  // namespace

void film_look_rgb8(uint8_t* rgb, int W, int H, int preset) {
    if (!rgb || W < 1 || H < 1 || preset < 1 || preset > kFilmPresets) return;
    constexpr float kStrength = .8f;   // of the colours
    std::vector<float> T((size_t)kN * kN * kN * 3);
    for (int r = 0, n = 0; r < kN; ++r)
        for (int g = 0; g < kN; ++g)
            for (int b = 0; b < kN; ++b, n += 3) {
                const float in[3] = {(float)r / (kN - 1), (float)g / (kN - 1), (float)b / (kN - 1)};
                float o[3];
                film_colour(preset - 1, in, o);
                for (int c = 0; c < 3; ++c) T[(size_t)(n + c)] = in[c] + kStrength * (o[c] - in[c]);
            }
    // The grain follows the picture's size, so 12MP and 48MP photos look alike at the same viewing size; in a small
    // preview it averages out, as it does when the full photo is shown small.
    const float scale = (float)std::max(W, H) / 4032.f;
    const Noise noise(1021, std::max(.3f, .76f * scale), 0x9e3779b9u);
    const float amp = 2.f * .0153f * std::min(1.f, scale);   // .0153 of full brightness in the mid-tones
    float A[256];   // by brightness: like silver grains, most in the middle; held back near black and white
    for (int i = 0; i < 256; ++i) {
        const float l = (float)i / 255.f;
        A[i] = amp * std::sqrt(l * (1.f - l)) * (1.f - .75f * std::exp(-139.f * l * l)) *
               (1.f - .75f * std::exp(-139.f * (1.f - l) * (1.f - l)));
    }

    parallel_rows(H, 0, [&](int y) {
        uint8_t* p = rgb + (size_t)y * W * 3u;
        // every repeat of the noise square starts somewhere else, so no pattern shows
        const int row = y % noise.n;
        const float* nz = &noise.v[(size_t)row * noise.n];
        int nx = (y / noise.n) * 389 % noise.n;
        for (int x = 0; x < W; ++x, p += 3) {
            const int l = (77 * p[0] + 150 * p[1] + 29 * p[2]) >> 8;
            const float d = A[l] * nz[nx];
            if (++nx == noise.n) nx = 0;
            constexpr float s = 1.f / 255.f;
            const float r = clamp01(p[0] * s + d) * (kN - 1), g = clamp01(p[1] * s + d) * (kN - 1),
                        b = clamp01(p[2] * s + d) * (kN - 1);
            const int i = std::min((int)r, kN - 2), j = std::min((int)g, kN - 2), k = std::min((int)b, kN - 2);
            const float u = r - (float)i, v = g - (float)j, w = b - (float)k;
            const float* q = &T[(size_t)(((i * kN + j) * kN + k) * 3)];
            constexpr int R = kN * kN * 3, G = kN * 3, B = 3;
            for (int c = 0; c < 3; ++c) {
                const float a0 = q[c] + (q[c + B] - q[c]) * w, a1 = q[c + G] + (q[c + G + B] - q[c + G]) * w,
                            b0 = q[c + R] + (q[c + R + B] - q[c + R]) * w,
                            b1 = q[c + R + G] + (q[c + R + G + B] - q[c + R + G]) * w;
                const float a = a0 + (a1 - a0) * v, e = b0 + (b1 - b0) * v;
                p[c] = (uint8_t)((a + (e - a) * u) * 255.f + .5f);
            }
        }
    });
}

}  // namespace hhsr
