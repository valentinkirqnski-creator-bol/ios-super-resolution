// ssr_kernels.inc - the GPU stages of the SSR merge (the reference's Slang shaders guide_image, local_stats_warp_filter,
// rejection_mask, rejection_mask_dilation, precision_matrices and fusion; MIT, see LICENSE), written ONCE for both
// compilers:
//   * C++ (ssr_twin.cpp, the PC / CPU twin):  #define SSR_EMIT(...) __VA_ARGS__        then #include this file
//   * Metal (ssr_metal.mm):                   #define SSR_EMIT(...) #__VA_ARGS__       (the text, compiled at run time
//                                             with fast math off and fp contract off)
// so the phone's kernels are the code the PC checks. No preprocessor lines or string literals inside SSR_EMIT(...).
// The uniforms struct SsrP is ssr_params.inc (included first). The includer defines SSR_INLINE, SSR_CDEV (read-only
// buffer pointer), SSR_DEV (writable), SSR_PARAM (the uniforms' pointer qualifier), SSR_TP (thread-local float array pointer), SSR_U32, SSR_U16 and ssr_fbits / ssr_bitsf
// (float <-> bits), ssr_floor, ssr_fma (exact fused multiply-add), ssr_sqrt_native.
//
// Determinism rules (identical results from the C++ twin and the Metal kernels):
//   * only IEEE single-precision +, -, *, each rounded on its own (no contraction), fma only through ssr_fma;
//   * division and square root go through ssr_div / ssr_sqrt, which correct the native result to the exactly
//     rounded one with fma remainders (window +-2 ulp around the native result, scanned upwards), so neither the GPU's nor the CPU's divider / sqrt unit decides the bits;
//   * exp2 is a fixed polynomial (ssr_exp2); results below 2^-100 are flushed to 0 where subnormals could arise;
//   * texture filtering is done in the kernel (ssr_tex*): bilinear with float weights, clamp to edge, point sampling
//     as floor(uv * size). The reference's hardware filter has 8-bit weights and differs between GPU vendors (the
//     reference on two D3D12 devices differs in 92.8% of its output pixels); this port uses the exact float filter.
//   * HLSL round = nearest, ties to even (ssr_rint); lerp(a, b, t) = a + t * (b - a).
// Buffers: frames are the sensor values (u16, W x H, flipped to RGGB) read through dnl = 4 x 65536 floats, the
// normalised white-balanced value per RGGB site (= the reference's f32 normalise then f32 x wb, a function of the DN and
// the site only); 4-channel textures are float4 rows (index * 4 + c). The precision buffer holds the window of guide
// rows P->py0 .. P->py0 + P->prows - 1 (fusion's band; reads outside the window clamp to it, the host sizes it so
// none happen).
SSR_EMIT(
SSR_INLINE int ssr_clampi(int v, int lo, int hi) { return v < lo ? lo : (v > hi ? hi : v); }
SSR_INLINE float ssr_maxf(float a, float b) { return a < b ? b : a; }
SSR_INLINE float ssr_minf(float a, float b) { return b < a ? b : a; }
SSR_INLINE float ssr_absf(float a) { return ssr_bitsf(ssr_fbits(a) & 0x7fffffffu); }
SSR_INLINE float ssr_sat(float a) { return ssr_minf(1.0f, ssr_maxf(0.0f, a)); }
SSR_INLINE bool ssr_signbit(float a) { return (ssr_fbits(a) >> 31) != 0u; }
SSR_INLINE float ssr_lerp(float a, float b, float t) { return a + t * (b - a); }
SSR_INLINE float ssr_raw(SSR_CDEV SSR_U16* dn, SSR_CDEV float* dnl, int W, int x, int y) {
    return dnl[(((y & 1) << 1) | (x & 1)) * 65536 + (int)dn[y * W + x]];
}

SSR_INLINE float ssr_next_up(float x) {
    SSR_U32 u = ssr_fbits(x);
    if ((u & 0x7fffffffu) == 0u) return ssr_bitsf(1u);
    return ssr_bitsf((u >> 31) != 0u ? u - 1u : u + 1u);
}
SSR_INLINE float ssr_next_down(float x) { return -ssr_next_up(-x); }
SSR_INLINE bool ssr_finite_normal(float x) {
    SSR_U32 e = (ssr_fbits(x) >> 23) & 255u;
    return e != 0u && e != 255u;
}

SSR_INLINE float ssr_div(float a, float b) {
    float q = a / b;
    if (!ssr_finite_normal(q) || !ssr_finite_normal(b) || !ssr_finite_normal(a)) return q;
    float c = ssr_next_down(ssr_next_down(q));
    float best = c;
    float br = ssr_absf(ssr_fma(-c, b, a));
    for (int i = 0; i < 4; ++i) {
        c = ssr_next_up(c);
        float r = ssr_absf(ssr_fma(-c, b, a));
        if (r < br) { best = c; br = r; }
    }
    return best;
}

SSR_INLINE float ssr_sqrt(float x) {
    if (!(x > 0.0f)) return x == 0.0f ? x : ssr_sqrt_native(x);
    float s = ssr_sqrt_native(x);
    if (!ssr_finite_normal(s) || !ssr_finite_normal(x)) return s;
    float c0 = ssr_next_down(ssr_next_down(s));
    float best = c0;
    float br = ssr_absf(ssr_fma(-c0, c0, x));
    float c = c0;
    for (int i = 0; i < 4; ++i) {
        c = ssr_next_up(c);
        float r = ssr_absf(ssr_fma(-c, c, x));
        if (r < br) { best = c; br = r; }
    }
    return best;
}

SSR_INLINE float ssr_rint(float x) {
    float r = ssr_floor(x);
    float d = x - r;
    if (d > 0.5f) return r + 1.0f;
    if (d < 0.5f) return r;
    int ri = (int)r;
    return (ri & 1) != 0 ? r + 1.0f : r;
}

SSR_INLINE float ssr_exp2(float x) {
    if (x != x) return x;
    if (x < -125.0f) return 0.0f;
    if (x > 127.0f) return ssr_bitsf(0x7f800000u);
    float n = ssr_floor(x + 0.5f);
    float f = x - n;
    float p = 1.5252733804059840e-05f;
    p = p * f; p = p + 1.5403530393381608e-04f;
    p = p * f; p = p + 1.3333558146428443e-03f;
    p = p * f; p = p + 9.6181291076284772e-03f;
    p = p * f; p = p + 5.5504108664821580e-02f;
    p = p * f; p = p + 2.4022650695910071e-01f;
    p = p * f; p = p + 6.9314718055994531e-01f;
    p = p * f; p = p + 1.0f;
    int ni = (int)n;
    return p * ssr_bitsf((SSR_U32)(ni + 127) << 23);
}

SSR_INLINE float ssr_flush(float x) { return ssr_absf(x) < 7.8886090522101181e-31f ? 0.0f : x; }

SSR_INLINE float ssr_tex1_bilinear(SSR_CDEV float* t, int w, int h, float u, float v) {
    float px = u * (float)w - 0.5f;
    float py = v * (float)h - 0.5f;
    float fx0 = ssr_floor(px);
    float fy0 = ssr_floor(py);
    float ax = px - fx0;
    float ay = py - fy0;
    int x0 = (int)fx0;
    int y0 = (int)fy0;
    int xa = ssr_clampi(x0, 0, w - 1);
    int xb = ssr_clampi(x0 + 1, 0, w - 1);
    int ya = ssr_clampi(y0, 0, h - 1);
    int yb = ssr_clampi(y0 + 1, 0, h - 1);
    float top = ssr_lerp(t[ya * w + xa], t[ya * w + xb], ax);
    float bot = ssr_lerp(t[yb * w + xa], t[yb * w + xb], ax);
    return ssr_lerp(top, bot, ay);
}

SSR_INLINE void ssr_tex4_bilinear(SSR_CDEV float* t, int w, int h, float u, float v, SSR_TP o) {
    float px = u * (float)w - 0.5f;
    float py = v * (float)h - 0.5f;
    float fx0 = ssr_floor(px);
    float fy0 = ssr_floor(py);
    float ax = px - fx0;
    float ay = py - fy0;
    int x0 = (int)fx0;
    int y0 = (int)fy0;
    int xa = ssr_clampi(x0, 0, w - 1);
    int xb = ssr_clampi(x0 + 1, 0, w - 1);
    int ya = ssr_clampi(y0, 0, h - 1);
    int yb = ssr_clampi(y0 + 1, 0, h - 1);
    for (int c = 0; c < 4; ++c) {
        float top = ssr_lerp(t[(ya * w + xa) * 4 + c], t[(ya * w + xb) * 4 + c], ax);
        float bot = ssr_lerp(t[(yb * w + xa) * 4 + c], t[(yb * w + xb) * 4 + c], ax);
        o[c] = ssr_lerp(top, bot, ay);
    }
}

SSR_INLINE void ssr_tex4_bilinear_rows(SSR_CDEV float* t, int w, int h, int y0, int rows, float u, float v, SSR_TP o) {
    float px = u * (float)w - 0.5f;
    float py = v * (float)h - 0.5f;
    float fx0 = ssr_floor(px);
    float fy0 = ssr_floor(py);
    float ax = px - fx0;
    float ay = py - fy0;
    int x0 = (int)fx0;
    int yi = (int)fy0;
    int xa = ssr_clampi(x0, 0, w - 1);
    int xb = ssr_clampi(x0 + 1, 0, w - 1);
    int ya = ssr_clampi(ssr_clampi(yi, 0, h - 1) - y0, 0, rows - 1);
    int yb = ssr_clampi(ssr_clampi(yi + 1, 0, h - 1) - y0, 0, rows - 1);
    for (int c = 0; c < 4; ++c) {
        float top = ssr_lerp(t[(ya * w + xa) * 4 + c], t[(ya * w + xb) * 4 + c], ax);
        float bot = ssr_lerp(t[(yb * w + xa) * 4 + c], t[(yb * w + xb) * 4 + c], ax);
        o[c] = ssr_lerp(top, bot, ay);
    }
}

SSR_INLINE int ssr_tex_point_index(int w, int h, float u, float v) {
    int x = ssr_clampi((int)ssr_floor(u * (float)w), 0, w - 1);
    int y = ssr_clampi((int)ssr_floor(v * (float)h), 0, h - 1);
    return y * w + x;
}

SSR_INLINE float ssr_lut_y(SSR_CDEV float* lut, int lw, float u, int ch) {
    float px = u * (float)lw - 0.5f;
    float fx0 = ssr_floor(px);
    float ax = px - fx0;
    int x0 = (int)fx0;
    int xa = ssr_clampi(x0, 0, lw - 1);
    int xb = ssr_clampi(x0 + 1, 0, lw - 1);
    return ssr_lerp(lut[xa * 4 + ch], lut[xb * 4 + ch], ax);
}

SSR_INLINE float ssr_lut_sample(SSR_CDEV float* lut, int lw, float u, float v, int ch) {
    float py = v * 3.0f - 0.5f;
    float fy0 = ssr_floor(py);
    float ay = py - fy0;
    int y0 = (int)fy0;
    int ya = ssr_clampi(y0, 0, 2);
    int yb = ssr_clampi(y0 + 1, 0, 2);
    float a = ssr_lut_y(lut + ya * lw * 4, lw, u, ch);
    float b = ssr_lut_y(lut + yb * lw * 4, lw, u, ch);
    return ssr_lerp(a, b, ay);
}

SSR_INLINE void ssr_k_guide(int ox, int oy, SSR_CDEV SSR_U16* dn, SSR_CDEV float* dnl, SSR_CDEV float* lut, SSR_PARAM SsrP* P, SSR_DEV float* out) {
    int maxx = P->gw - 1;
    int maxy = P->gh - 1;
    float avg0 = 0.0f; float avg1 = 0.0f; float avg2 = 0.0f;
    float m00 = 0.0f; float m01 = 0.0f; float m02 = 0.0f;
    float m10 = 0.0f; float m11 = 0.0f; float m12 = 0.0f;
    float m0g = 0.0f; float m1g = 0.0f;
    float center_green = 0.0f;
    for (int y = -1; y <= 1; ++y) {
        for (int x = -1; x <= 1; ++x) {
            int qx = ssr_clampi(ox + x, 0, maxx);
            int qy = ssr_clampi(oy + y, 0, maxy);
            float r = ssr_sqrt(ssr_maxf(0.0f, ssr_raw(dn, dnl, P->W, 2 * qx, 2 * qy)));
            float g1 = ssr_sqrt(ssr_maxf(0.0f, ssr_raw(dn, dnl, P->W, 2 * qx + 1, 2 * qy)));
            float g2 = ssr_sqrt(ssr_maxf(0.0f, ssr_raw(dn, dnl, P->W, 2 * qx, 2 * qy + 1)));
            float b = ssr_sqrt(ssr_maxf(0.0f, ssr_raw(dn, dnl, P->W, 2 * qx + 1, 2 * qy + 1)));
            float gs = g1 + g2;
            float g = 0.5f * gs;
            m00 = m00 + r; m01 = m01 + g; m02 = m02 + b;
            m10 = m10 + r * r; m11 = m11 + g * g; m12 = m12 + b * b;
            m0g = m0g + gs;
            float q1 = g1 * g1;
            float q2 = g2 * g2;
            m1g = m1g + (q1 + q2);
            float wx = x == 0 ? 0.5f : 0.25f;
            float wy = y == 0 ? 0.5f : 0.25f;
            float w = wx * wy;
            avg0 = avg0 + r * w; avg1 = avg1 + g * w; avg2 = avg2 + b * w;
            if (x == 0 && y == 0) center_green = g;
        }
    }
    m00 = ssr_div(m00, 9.0f); m01 = ssr_div(m01, 9.0f); m02 = ssr_div(m02, 9.0f);
    m10 = ssr_div(m10, 9.0f); m11 = ssr_div(m11, 9.0f); m12 = ssr_div(m12, 9.0f);
    float v0 = m10 - m00 * m00;
    float v1 = m11 - m01 * m01;
    float v2 = m12 - m02 * m02;
    m0g = ssr_div(m0g, 18.0f);
    m1g = ssr_div(m1g, 18.0f);
    float green_var = ssr_maxf(0.0f, m1g - m0g * m0g);
    float avg_luma = 0.25f * (avg0 + avg2) + 0.5f * avg1;
    float nu = (avg_luma - P->noise_off_x) * P->noise_scale_x;
    float nv = (0.0f - P->noise_off_y) * P->noise_scale_y;
    float green_var_noise = 2.0f * ssr_lut_sample(lut, P->lut_w, nu, nv, 1);
    bool use_green = green_var >= P->gvt * green_var_noise;
    float c0; float c1; float c2; float guide_var;
    if (use_green) {
        c0 = avg0; c1 = center_green; c2 = avg2;
        guide_var = ssr_maxf(v1, green_var);
    } else {
        c0 = avg0; c1 = avg1; c2 = avg2;
        guide_var = ssr_div((v0 + v1) + v2, 3.0f);
    }
    guide_var = ssr_maxf(0.0f, guide_var);
    if (P->is_ref != 0 && use_green) guide_var = -guide_var;
    int o = (oy * P->gw + ox) * 4;
    out[o] = c0; out[o + 1] = c1; out[o + 2] = c2; out[o + 3] = guide_var;
}

SSR_INLINE void ssr_k_blur_stats(int x, int y, SSR_CDEV float* st, SSR_PARAM SsrP* P, SSR_DEV float* out) {
    int w = P->gw;
    int h = P->gh;
    float side = 0.125f;
    float center = 1.0f - 2.0f * side;
    float f0 = 0.0f; float f1 = 0.0f; float f2 = 0.0f; float f3 = 0.0f;
    for (int dy = -1; dy <= 1; ++dy) {
        float wy = dy == 0 ? center : side;
        for (int dx = -1; dx <= 1; ++dx) {
            float wx = dx == 0 ? center : side;
            int nx = ssr_clampi(x + dx, 0, w - 1);
            int ny = ssr_clampi(y + dy, 0, h - 1);
            int i = (ny * w + nx) * 4;
            float ww = wx * wy;
            f0 = f0 + st[i] * ww;
            f1 = f1 + st[i + 1] * ww;
            f2 = f2 + st[i + 2] * ww;
            f3 = f3 + ssr_absf(st[i + 3]) * ww;
        }
    }
    int o = (y * w + x) * 4;
    bool use_green = ssr_signbit(st[o + 3]);
    out[o] = f0; out[o + 1] = f1; out[o + 2] = f2; out[o + 3] = use_green ? -f3 : f3;
}

SSR_INLINE void ssr_warp_biquadratic(SSR_CDEV float* t, int w, int h, float u, float v, float tsx, float tsy, SSR_TP o) {
    float px = ssr_div(u, tsx) - 0.5f;
    float py = ssr_div(v, tsy) - 0.5f;
    float bx = ssr_floor(px + 0.5f);
    float by = ssr_floor(py + 0.5f);
    float tx = px - bx;
    float ty = py - by;
    float lwx = 0.5f * (0.5f - tx) * (0.5f - tx);
    float lwy = 0.5f * (0.5f - ty) * (0.5f - ty);
    float hwx = 0.5f * (0.5f + tx) * (0.5f + tx);
    float hwy = 0.5f * (0.5f + ty) * (0.5f + ty);
    float lux = (bx + 0.5f - ssr_div(lwx, 1.0f - hwx)) * tsx;
    float luy = (by + 0.5f - ssr_div(lwy, 1.0f - hwy)) * tsy;
    float hux = (bx + 1.5f) * tsx;
    float huy = (by + 1.5f) * tsy;
    float s00[4]; float s10[4]; float s01[4]; float s11[4];
    ssr_tex4_bilinear(t, w, h, lux, luy, s00);
    ssr_tex4_bilinear(t, w, h, hux, luy, s10);
    ssr_tex4_bilinear(t, w, h, lux, huy, s01);
    ssr_tex4_bilinear(t, w, h, hux, huy, s11);
    for (int c = 0; c < 4; ++c) {
        float top = ssr_lerp(s00[c], s10[c], hwx);
        float bot = ssr_lerp(s01[c], s11[c], hwx);
        o[c] = ssr_lerp(top, bot, hwy);
    }
}

SSR_INLINE void ssr_k_reject(int x, int y, SSR_CDEV float* ref_stats, SSR_CDEV float* stats, SSR_CDEV float* flow,
                             SSR_CDEV float* lut, SSR_CDEV float* unb, SSR_PARAM SsrP* P, SSR_DEV float* out) {
    int w = P->gw;
    int h = P->gh;
    float tsx = ssr_div(1.0f, (float)w);
    float tsy = ssr_div(1.0f, (float)h);
    float u = ((float)x + 0.5f) * tsx;
    float v = ((float)y + 0.5f) * tsy;
    float fu = (u - P->flow_off_x) * P->flow_scale_x;
    float fv = (v - P->flow_off_y) * P->flow_scale_y;
    int fi = ssr_tex_point_index(P->fw, P->fh, fu, fv) * 4;
    float lfx = flow[fi];
    float lfy = flow[fi + 1];
    float lfz = flow[fi + 2];
    float mu = u + lfx;
    float mv = v + lfy;
    int ri = (y * w + x) * 4;
    float r0 = ref_stats[ri]; float r1 = ref_stats[ri + 1]; float r2 = ref_stats[ri + 2]; float r3 = ref_stats[ri + 3];
    bool is_green = ssr_signbit(r3);
    r3 = ssr_absf(r3);
    float ms[4];
    ssr_warp_biquadratic(stats, w, h, mu, mv, tsx, tsy, ms);
    float ref_luma = is_green ? r1 : ((r0 + r1) + r2) * 0.333333343f;
    float nu = (ref_luma - P->noise_off_x) * P->noise_scale_x;
    float nv = (0.0f - P->noise_off_y) * P->noise_scale_y;
    float n0 = ssr_lut_sample(lut, P->lut_w, nu, nv, 0);
    float n1 = ssr_lut_sample(lut, P->lut_w, nu, nv, 1);
    float n2 = ssr_lut_sample(lut, P->lut_w, nu, nv, 2);
    float kv = is_green ? P->k_var_green : P->k_var_rgb;
    n0 = n0 * kv; n1 = n1 * kv; n2 = n2 * kv;
    r3 = r3 * kv;
    float m3 = ms[3] * kv;
    float local_var = ssr_minf(r3, m3);
    float noise_floor = is_green ? n1 : ((n0 + n1) + n2) * 0.333333343f;
    n0 = n0 * 2.0f; n1 = n1 * 2.0f; n2 = n2 * 2.0f;
    local_var = local_var * 2.0f;
    float d0 = r0 - ms[0]; float d1 = r1 - ms[1]; float d2 = r2 - ms[2];
    d0 = d0 * d0; d1 = d1 * d1; d2 = d2 * d2;
    d0 = ssr_maxf(d0 - n0, 0.0f); d1 = ssr_maxf(d1 - n1, 0.0f); d2 = ssr_maxf(d2 - n2, 0.0f);
    d0 = ssr_div(d0, ssr_maxf(ssr_maxf(local_var, n0), 1e-30f));
    d1 = ssr_div(d1, ssr_maxf(ssr_maxf(local_var, n1), 1e-30f));
    d2 = ssr_div(d2, ssr_maxf(ssr_maxf(local_var, n2), 1e-30f));
    float cd = is_green ? d1 * P->rp_y : P->rp_x * ((d0 + d1) + d2) * 0.333333343f;
    if (lfz > P->rp_z && r3 > P->rp_w * noise_floor) cd = cd * P->r_boost;
    float weight = ssr_exp2(ssr_minf(-cd, 0.0f));
    float un = 0.0f;
    float uu = (u - P->unb_off_x) * P->unb_scale_x;
    float uv = (v - P->unb_off_y) * P->unb_scale_y;
    if (lfz >= P->unb_motion_th) un = ssr_tex1_bilinear(unb, P->uw, P->uh, uu, uv);
    out[y * w + x] = ssr_minf(1.0f - un, weight);
}

SSR_INLINE float ssr_dilated(int x, int y, SSR_CDEV float* src, SSR_PARAM SsrP* P) {
    int lx = P->gw - 1;
    int ly = P->gh - 1;
    int cx = 2 * x;
    int cy = 2 * y;
    if (P->soft != 0) {
        float rej = 0.0f;
        for (int dy = -2; dy <= 2; ++dy) {
            for (int dx = -2; dx <= 2; ++dx) {
                int tx = ssr_clampi(cx + dx, 0, lx);
                int ty = ssr_clampi(cy + dy, 0, ly);
                rej = rej + (1.0f - src[ty * P->gw + tx]);
            }
        }
        return ssr_sat(1.0f - (rej - 0.2f) * 0.5f);
    }
    float mn = src[cy * P->gw + cx];
    for (int dy = -2; dy <= 2; ++dy) {
        for (int dx = -2; dx <= 2; ++dx) {
            int tx = ssr_clampi(cx + dx, 0, lx);
            int ty = ssr_clampi(cy + dy, 0, ly);
            mn = ssr_minf(mn, src[ty * P->gw + tx]);
        }
    }
    return mn;
}

SSR_INLINE void ssr_k_dilate(int x, int y, SSR_CDEV float* src, SSR_PARAM SsrP* P, SSR_DEV float* out, SSR_DEV float* acc) {
    float wv = ssr_dilated(x, y, src, P);
    out[y * P->dw + x] = wv;
    acc[y * P->dw + x] = acc[y * P->dw + x] + wv;
}

SSR_INLINE void ssr_diag_add(float ne, float se, SSR_TP t) {
    t[0] = t[0] + ne * ne;
    t[1] = t[1] + se * se;
    t[2] = t[2] + ne * se;
}

SSR_INLINE void ssr_k_precision(int ox, int ly, SSR_CDEV SSR_U16* dn, SSR_CDEV float* dnl, SSR_CDEV float* lut, SSR_PARAM SsrP* P, SSR_DEV float* out) {
    int oy = ly + P->py0;
    int w = P->gw;
    int h = P->gh;
    float g1a[9]; float g2a[9];
    float mean_luma = 0.0f;
    float m0g = 0.0f;
    float m1g = 0.0f;
    for (int y = -1; y <= 1; ++y) {
        for (int x = -1; x <= 1; ++x) {
            int qx = ssr_clampi(ox + x, 0, w - 1);
            int qy = ssr_clampi(oy + y, 0, h - 1);
            float r = ssr_sqrt(ssr_maxf(0.0f, ssr_raw(dn, dnl, P->W, 2 * qx, 2 * qy)));
            float g1 = ssr_sqrt(ssr_maxf(0.0f, ssr_raw(dn, dnl, P->W, 2 * qx + 1, 2 * qy)));
            float g2 = ssr_sqrt(ssr_maxf(0.0f, ssr_raw(dn, dnl, P->W, 2 * qx, 2 * qy + 1)));
            float b = ssr_sqrt(ssr_maxf(0.0f, ssr_raw(dn, dnl, P->W, 2 * qx + 1, 2 * qy + 1)));
            g1a[(y + 1) * 3 + x + 1] = g1;
            g2a[(y + 1) * 3 + x + 1] = g2;
            float luma = 0.25f * (((r + g1) + g2) + b);
            float wt = (x == 0 ? 2.0f : 1.0f) * (y == 0 ? 2.0f : 1.0f) * 0.0625f;
            mean_luma = mean_luma + wt * luma;
            m0g = m0g + (g1 + g2);
            float q1 = g1 * g1;
            float q2 = g2 * g2;
            m1g = m1g + (q1 + q2);
        }
    }
    m0g = ssr_div(m0g, 18.0f);
    m1g = ssr_div(m1g, 18.0f);
    float green_var = ssr_maxf(0.0f, m1g - m0g * m0g);
    float t[3];
    t[0] = 0.0f; t[1] = 0.0f; t[2] = 0.0f;
    for (int y = 0; y < 2; ++y) {
        for (int x = 0; x < 2; ++x) {
            float g00 = g1a[y * 3 + x]; float g01 = g1a[y * 3 + x + 1];
            float g10 = g2a[y * 3 + x]; float g11 = g2a[y * 3 + x + 1];
            float g20 = g1a[(y + 1) * 3 + x]; float g21 = g1a[(y + 1) * 3 + x + 1];
            float g30 = g2a[(y + 1) * 3 + x]; float g31 = g2a[(y + 1) * 3 + x + 1];
            ssr_diag_add(0.5f * ((g00 - g10) + (g11 - g20)), 0.5f * ((g11 - g00) + (g20 - g10)), t);
            ssr_diag_add(0.5f * ((g21 - g31) + (g11 - g20)), 0.5f * ((g21 - g11) + (g31 - g20)), t);
            ssr_diag_add(0.5f * (g01 - g20), 0.5f * (g21 - g00), t);
            ssr_diag_add(0.5f * (g11 - g30), 0.5f * (g31 - g10), t);
        }
    }
    float a0 = t[0] * 0.0625f;
    float a1 = t[1] * 0.0625f;
    float a2 = t[2] * 0.0625f;
    float trace0 = a0 + a1;
    float txx = 0.5f * trace0 + a2;
    float tyy = 0.5f * trace0 - a2;
    float txy = 0.5f * (a1 - a0);
    float nu = (mean_luma - P->noise_off_x) * P->noise_scale_x;
    float nv = (0.0f - P->noise_off_y) * P->noise_scale_y;
    float gnv = 2.0f * ssr_lut_sample(lut, P->lut_w, nu, nv, 1);
    float tnv = 0.75f * gnv;
    float green_signal = 0.0f;
    if (green_var > 0.0f) green_signal = ssr_sqrt(green_var * ssr_div(green_var, green_var + gnv));
    float trace = txx + tyy;
    float delta = txx - tyy;
    float t2 = 2.0f * txy;
    float gap = ssr_sqrt(delta * delta + t2 * t2);
    float l1 = ssr_maxf(0.0f, 0.5f * (trace + gap));
    float l2 = ssr_maxf(0.0f, 0.5f * (trace - gap));
    float e1x = 1.0f;
    float e1y = 0.0f;
    if (gap > 0.0f) {
        float dx = delta >= 0.0f ? gap + delta : 2.0f * txy;
        float dy = delta >= 0.0f ? 2.0f * txy : gap - delta;
        float n = ssr_sqrt(dx * dx + dy * dy);
        e1x = ssr_div(dx, n);
        e1y = ssr_div(dy, n);
    }
    float e2x = -e1y;
    float e2y = e1x;
    float s1 = ssr_sqrt(l1);
    float s2 = ssr_sqrt(l2);
    float coherence = ssr_div(s1 - s2, (s1 + s2) + 1e-6f);
    if (l1 > 0.0f) l1 = l1 * ssr_div(l1, l1 + tnv);
    float strength = ssr_sqrt(l1);
    float blur_strength = ssr_maxf(strength, green_signal);
    float t_blurr = ssr_sat(1.0f - P->pp2_y * (blur_strength - P->pp1_z));
    float tshrink = ssr_minf(coherence, 5.0f * strength);
    float k1 = ssr_lerp(ssr_lerp(P->pp1_w, P->pp1_x, tshrink), P->pp2_x, t_blurr);
    float k2 = ssr_lerp(ssr_lerp(P->pp1_w, P->pp1_y, coherence), P->pp2_x, t_blurr);
    float kk1 = k1 * k1;
    float kk2 = k2 * k2;
    int o = (ly * w + ox) * 4;
    out[o] = kk1 * (e1x * e1x) + kk2 * (e2x * e2x);
    out[o + 1] = kk1 * (e1y * e1y) + kk2 * (e2y * e2y);
    out[o + 2] = kk1 * (e1x * e1y) + kk2 * (e2x * e2y);
    out[o + 3] = 0.0f;
}

SSR_INLINE void ssr_k_fusion(int x, int y, SSR_CDEV SSR_U16* dn, SSR_CDEV float* dnl, SSR_CDEV float* flow, SSR_CDEV float* prec,
                             SSR_CDEV float* rob, SSR_CDEV float* acc, SSR_PARAM SsrP* P, SSR_DEV float* num, SSR_DEV float* den) {
    int gy = y + P->band_y0;
    float u = ssr_div((float)x + 0.5f, (float)P->ow);
    float v = ssr_div((float)gy + 0.5f, (float)P->oh);
    float fu = (u - P->flow_off_x) * P->flow_scale_x;
    float fv = (v - P->flow_off_y) * P->flow_scale_y;
    int fi = ssr_tex_point_index(P->fw, P->fh, fu, fv) * 4;
    float ru = (u - P->r_off_x) * P->r_scale_x;
    float rv = (v - P->r_off_y) * P->r_scale_y;
    float r = P->is_ref != 0 ? 1.0f : ssr_tex1_bilinear(rob, P->dw, P->dh, ru, rv);
    float mu = u + flow[fi];
    float mv = v + flow[fi + 1];
    float pm[4];
    ssr_tex4_bilinear_rows(prec, P->gw, P->gh, P->py0, P->prows, mu, mv, pm);
    if (P->is_ref != 0 && ssr_tex1_bilinear(acc, P->dw, P->dh, ru, rv) < P->frame_t) {
        pm[0] = ssr_div(pm[0], P->ref_boost);
        pm[1] = ssr_div(pm[1], P->ref_boost);
        pm[2] = ssr_div(pm[2], P->ref_boost);
    }
    float jx = mu * (float)P->W - 0.5f;
    float jy = mv * (float)P->H - 0.5f;
    int cx = (int)ssr_rint(jx);
    int cy = (int)ssr_rint(jy);
    float n0 = 0.0f; float n1 = 0.0f; float n2 = 0.0f;
    float d0 = 0.0f; float d1 = 0.0f; float d2 = 0.0f;
    for (int di = -1; di <= 1; ++di) {
        for (int dj = -1; dj <= 1; ++dj) {
            int ix = cx + dj;
            int iy = cy + di;
            if (ix < 0 || iy < 0 || ix >= P->W || iy >= P->H) continue;
            int ch = (ix & 1) + (iy & 1);
            float dx = (float)ix - jx;
            float dy = (float)iy - jy;
            float mx = pm[0] * dx + pm[2] * dy;
            float my = pm[2] * dx + pm[1] * dy;
            float ds = dx * mx + dy * my;
            float wgt = ssr_flush(r * ssr_exp2(-0.5f * ds));
            float s = ssr_raw(dn, dnl, P->W, ix, iy);
            if (ch == 0) { n0 = n0 + wgt * s; d0 = d0 + wgt; }
            else if (ch == 1) { n1 = n1 + wgt * s; d1 = d1 + wgt; }
            else { n2 = n2 + wgt * s; d2 = d2 + wgt; }
        }
    }
    int o = (y * P->ow + x) * 3;
    num[o] = num[o] + n0; num[o + 1] = num[o + 1] + n1; num[o + 2] = num[o + 2] + n2;
    den[o] = den[o] + d0; den[o + 1] = den[o + 1] + d1; den[o + 2] = den[o + 2] + d2;
}
)
