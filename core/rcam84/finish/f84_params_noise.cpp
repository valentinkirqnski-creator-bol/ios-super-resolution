// Noise-model part of f84_params: the 3-channel spectral noise model RCam 8.4's ProcessRaw builds for the YUV
// denoisers, and the LumaDenoise shot / read noise buffers (CreateLumaDenoiseShotReadNoiseBuffers).
// Our own reimplementation of the arithmetic (float32, separate multiply / add, double where RCam uses double);
// constants are read from libgcastartup.so 8.4.167 at the addresses below.
#include "f84_params.h"

#include <cmath>
#include <cstring>

namespace f84 {

namespace {
constexpr uint64_t A_RGB2YUV = 0x9c901c;        // 3x3 float, row-major (rows Y, U, V)
constexpr uint64_t A_KERNEL_LO = 0x3697e0;      // 4 floats: first half of the 8-tap pyramid kernel
constexpr uint64_t A_KERNEL_HI = 0x36c300;      // 4 floats: second half
constexpr uint64_t A_TW_SCALE = 0x3660f8;       // double 2*pi
constexpr uint64_t A_TW_OFFSET = 0x364388;      // double -pi
constexpr uint64_t A_VAR_PHASE = 0x363540;      // double pi
constexpr uint64_t A_VAR_STEP = 0x2cf816c;      // MOVZ/MOVK x8 (4 instrs): double 2*pi/128
constexpr uint64_t A_ROWSUM_EPS[2] = {0x2cf4844, 0x2cf4854};   // MOVZ/MOVK w2: 1e-6f
constexpr int N = 128;

float cosf_d(float x) { return (float)std::cos((double)x); }
float sinf_d(float x) { return (float)std::sin((double)x); }
}  // namespace

struct NoiseModel3 {
    float read[3];
    float shot[3];
    float spec[N];
};

namespace {

// complex twiddles e^{-i w_k}, w_k = ((k + 0.5) * 2pi) / 128 - pi  (static table of 0x2cf6f80)
void twiddles(const Lib& lib, float tw[N][2]) {
    const double sc = lib.at<double>(A_TW_SCALE), off = lib.at<double>(A_TW_OFFSET);
    for (int k = 0; k < N; k++) {
        double d = (double)k + 0.5;
        d = d * sc;
        d = d * (1.0 / 128.0);
        d = d + off;
        const float w = (float)d;
        const float th = -w;
        tw[k][0] = 1.0f * cosf_d(th);
        tw[k][1] = 1.0f * sinf_d(th);
    }
}

// |H(w_k)|^2 of a real FIR kernel (0x2cf6f80)
void kernel_power(const Lib& lib, const std::vector<float>& kern, float out[N]) {
    float tw[N][2], A[N][2], B[N][2];
    twiddles(lib, tw);
    std::memcpy(A, tw, sizeof A);
    for (int f = 0; f < N; f++) { B[f][0] = kern[0]; B[f][1] = 0.0f; }
    const size_t n = kern.size();
    for (size_t t = 1; t < n; t++) {
        const float k = kern[t];
        const bool last = !(n > t + 1);
        for (int f = 0; f < N; f++) {
            const float ar = A[f][0], ai = A[f][1];
            const float br = k * ar + B[f][0];
            const float bi = k * ai + B[f][1];
            B[f][0] = br;
            B[f][1] = bi;
            if (!last) {
                const float tr = tw[f][0], ti = tw[f][1];
                const float re = ar * tr - ai * ti;
                const float im = ai * tr + ar * ti;
                A[f][0] = re;
                A[f][1] = im;
            }
        }
    }
    for (int f = 0; f < N; f++) out[f] = B[f][0] * B[f][0] + B[f][1] * B[f][1];
}

float spec_mean(const float s[N]) {
    float a = 0.0f;
    for (int k = 0; k < N; k++) a = a + s[k];
    return a * 0.0078125f;
}

// variance gain of the spectrum at box scales (a, b) (0x2cf813c)
float spec_var(const Lib& lib, const float s[N], int a, int b) {
    const double phase = (double)(a + b) * lib.at<double>(A_VAR_PHASE);
    const uint64_t stepbits = lib.mov_seq({A_VAR_STEP, A_VAR_STEP + 4, A_VAR_STEP + 8, A_VAR_STEP + 12});
    double step;
    std::memcpy(&step, &stepbits, 8);
    float c[N];
    for (int k = 0; k < N; k++) c[k] = (float)std::cos((double)k * step - phase);
    float acc = 0.0f;
    for (int j = 0; j < N; j++) {
        float inner = 0.0f;
        for (int i = 0; i < N; i++) {
            const float cc = c[(i * a + j * b) & 127];
            const float sq = cc * cc;
            float cm = cc + -1.0f;
            const float one_m = 1.0f - sq;
            cm = cm * cm;
            const float g = one_m + cm;
            inner = inner + s[i] * g;
        }
        inner = inner * s[j];
        acc = acc + inner;
    }
    return acc * 6.103515625e-05f;
}

// x2 decimation of the spectrum (0x2cf76dc)
void spec_decimate(const float s[N], float out[N]) {
    float t[2 * N];
    for (int i = 0; i < N; i++) {
        const int im = i == 0 ? 0 : i - 1, ip = i == N - 1 ? i : i + 1;
        const float m = s[i] * 0.75f;
        t[2 * i] = s[im] * 0.25f + m;
        t[2 * i + 1] = s[ip] * 0.25f + m;
    }
    for (int i = 0; i < N; i++) out[i] = (t[64 + i] + t[(i + 192) & 255]) * 0.5f;
}

void normalize(NoiseModel3& m) {   // spectrum to unit mean; variances absorb the factor (0x2cf7cf4 / 0x2cf7814)
    const float g = spec_mean(m.spec);
    const float inv = 1.0f / g;
    for (int k = 0; k < N; k++) m.spec[k] = m.spec[k] * inv;
    const float g2 = g * g;
    for (int c = 0; c < 3; c++) { m.read[c] = g2 * m.read[c]; m.shot[c] = g2 * m.shot[c]; }
}

// filter by the pyramid kernel (0x2cf49b8)
NoiseModel3 model_filter(const Lib& lib, const NoiseModel3& in, const std::vector<float>& kern) {
    NoiseModel3 m = in;
    double sum = 0.0;
    for (float k : kern) sum = sum + (double)k;
    float H[N];
    kernel_power(lib, kern, H);
    for (int k = 0; k < N; k++) m.spec[k] = in.spec[k] * H[k];
    const float r = (float)(1.0 / sum);
    const float r2 = r * r;
    for (int c = 0; c < 3; c++) m.shot[c] = r2 * m.shot[c];
    normalize(m);
    return m;
}

NoiseModel3 model_decimate(const NoiseModel3& in) {   // 0x2cf50f8
    NoiseModel3 m = in;
    spec_decimate(in.spec, m.spec);
    normalize(m);
    return m;
}

}  // namespace

// Builds the YUV noise model of the luma / chroma denoisers. S, O = DNG NoiseProfile; range = white - black of the
// merge; yuv_gain = RgbRawToYuv per-channel gains. mode bits select float orderings (for testing).
void params_noise_model(const Lib& lib, float S, float O, float range, const float yuv_gain[3], int mode,
                        float read_out[3], float shot_out[3]) {
    const float sdn = S * range;
    const float odn = (mode & 1) ? (O * range) * range : O * (range * range);
    float rd[3], sh[3];
    for (int c = 0; c < 3; c++) {
        const float g = yuv_gain[c];
        rd[c] = (mode & 2) ? (odn * g) * g : odn * (g * g);
        sh[c] = sdn * g;
    }
    float M[3][3];   // M[i][j], row-major in the library
    for (int i = 0; i < 3; i++)
        for (int j = 0; j < 3; j++) M[i][j] = lib.at<float>(A_RGB2YUV + 4 * (uint64_t)(3 * i + j));
    const float eps = [&] { uint32_t u = (uint32_t)lib.mov_seq({A_ROWSUM_EPS[0], A_ROWSUM_EPS[1]}); float f; std::memcpy(&f, &u, 4); return f; }();
    for (int i = 0; i < 3; i++) {
        float r = 0.0f, s = 0.0f;
        for (int j = 0; j < 3; j++) {
            if (mode & 4) {
                r = r + M[i][j] * (rd[j] * M[i][j]);
                s = s + M[i][j] * (sh[j] * M[i][j]);
            } else {
                r = r + (M[i][j] * rd[j]) * M[i][j];
                s = s + (M[i][j] * sh[j]) * M[i][j];
            }
        }
        float rs = M[i][0];
        for (int j = 1; j < 3; j++) rs = rs + M[i][j];
        read_out[i] = r;
        shot_out[i] = std::fabs(rs) < eps ? 0.0f : s / std::fabs(rs);
    }
}

// CreateLumaDenoiseShotReadNoiseBuffers (0x1ff68b4): x3 = shot[2][4], x4 = read[2][4]
void params_luma_noise(const Lib& lib, const float read0[3], const float shot0[3], const DenoiseLevel lv[5],
                       float shot_out[2][4], float read_out[2][4]) {
    NoiseModel3 m;
    std::memcpy(m.read, read0, sizeof m.read);
    std::memcpy(m.shot, shot0, sizeof m.shot);
    for (int k = 0; k < N; k++) m.spec[k] = 1.0f;
    std::vector<float> kern(8);
    for (int i = 0; i < 4; i++) {
        kern[i] = lib.at<float>(A_KERNEL_LO + 4 * (uint64_t)i);
        kern[4 + i] = lib.at<float>(A_KERNEL_HI + 4 * (uint64_t)i);
    }
    for (int k = 0; k < 4; k++) {
        const float s1 = lv[k + 1].strength;
        const float f1 = (s1 * s1) * 0.5f;
        read_out[0][k] = (m.read[0] * spec_var(lib, m.spec, 2, 0)) * f1;
        shot_out[0][k] = (m.shot[0] * spec_var(lib, m.spec, 2, 0)) * f1;
        const float s0 = lv[k].strength;
        const float f0 = s0 * s0;
        read_out[1][k] = (m.read[0] * spec_var(lib, m.spec, 1, 0)) * f0;
        shot_out[1][k] = (m.shot[0] * spec_var(lib, m.spec, 1, 0)) * f0;
        m = model_decimate(model_filter(lib, m, kern));
    }
}

}  // namespace f84
