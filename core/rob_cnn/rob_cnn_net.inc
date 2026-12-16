// rob_cnn_net.inc - the CNN Robustness network for ONE guide pixel, written once for both compilers:
//   * C++ (rob_cnn.cpp, the CPU path):  #define ROBCNN_EMIT(...) __VA_ARGS__        then #include this file
//   * Metal (rob_cnn_metal.mm):         #define ROBCNN_EMIT(...) "..." #__VA_ARGS__   (the text, compiled at run time)
// so the phone's kernel is the code the PC checks. No preprocessor lines or string literals inside ROBCNN_EMIT(...).
// The includer defines RC_INLINE, RC_IN (the input planes' pointer type), RC_WP (the weights' pointer type) and
// rc_exp / rc_log / rc_log2 / rc_sqrt / rc_maxf / rc_minf / rc_clampi.
//
// Inputs at guide resolution (GW x GH = raw / 2), planar float: R = the reference guide, C = the comparison frame's
// guide sampled at the merge's displacement, 3 planes each (sqrt of white-balanced R, (Gr + Gb) / 2, B, 1-2-1
// filtered); Z = the local flow variation (raw px). Per pixel 13 features: R * 2 - 1, C * 2 - 1, D / 4, E, Zf with
// D = (C - R) / sigma_d (clamped to +-30; sigma_d = the noise std of a guide difference from the DNG noise profile
// S, O and the white-balance gains g), E = sign(D^2 - 1) log(1 + |D^2 - 1|), Zf = log2(1 + Z / 0.25).
// Network: 3x3 conv 13 -> 48 (replicate border) + ReLU, three residual 1x1 layers (h += ReLU(W h + b)), 1x1 -> 1,
// sigmoid = the frame's weight at this pixel. Weights: rob_cnn_weights.h (layout there).
ROBCNN_EMIT(
RC_INLINE float rc_pixel(int x, int y, int GW, int GH, float g0, float g1, float g2, float S, float O,
                         RC_IN R, RC_IN C, RC_IN Z, RC_WP W) {
    const int N = GW * GH;
    float f[117];
    for (int ky = 0; ky < 3; ++ky) {
        for (int kx = 0; kx < 3; ++kx) {
            const int yy = rc_clampi(y + ky - 1, 0, GH - 1);
            const int xx = rc_clampi(x + kx - 1, 0, GW - 1);
            const int i = yy * GW + xx;
            const int k = ky * 3 + kx;
            for (int c = 0; c < 3; ++c) {
                const float r = R[c * N + i];
                const float q = C[c * N + i];
                const float g = c == 0 ? g0 : (c == 1 ? g1 : g2);
                const float dv = c == 1 ? 2.0f : 1.0f;
                const float yv = rc_maxf(r * r, 1e-5f);
                const float xv = yv / g;
                const float var = g * g * (S * xv + O) / dv;
                const float sd = rc_sqrt(2.0f * (9.0f / 64.0f) * var / (4.0f * yv));
                const float d = rc_minf(30.0f, rc_maxf(-30.0f, (q - r) / sd));
                const float e = d * d - 1.0f;
                f[c * 9 + k] = r * 2.0f - 1.0f;
                f[(3 + c) * 9 + k] = q * 2.0f - 1.0f;
                f[(6 + c) * 9 + k] = d * 0.25f;
                f[(9 + c) * 9 + k] = e >= 0.0f ? rc_log(1.0f + e) : -rc_log(1.0f - e);
            }
            f[12 * 9 + k] = rc_log2(1.0f + Z[i] / 0.25f);
        }
    }
    float h[48];
    for (int o = 0; o < 48; ++o) {
        float a = W[5616 + o];
        for (int j = 0; j < 117; ++j) a += W[o * 117 + j] * f[j];
        h[o] = rc_maxf(a, 0.0f);
    }
    int off = 5664;
    for (int l = 0; l < 3; ++l) {
        float t[48];
        for (int o = 0; o < 48; ++o) {
            float a = W[off + 2304 + o];
            for (int j = 0; j < 48; ++j) a += W[off + o * 48 + j] * h[j];
            t[o] = rc_maxf(a, 0.0f);
        }
        for (int o = 0; o < 48; ++o) h[o] += t[o];
        off += 2352;
    }
    float a = W[12768];
    for (int j = 0; j < 48; ++j) a += W[12720 + j] * h[j];
    return 1.0f / (1.0f + rc_exp(-a));
}
)
