// FRONT stage: the stray-light C++ of ProcessRaw (RCam 8.4 stray_light.cc equivalent, our own code):
// Prep (log-code average + decode to a medium-resolution linear image), generic Resample to a 32-pixel-wide low
// resolution (triangle kernel), recursive smoothing, a ratio histogram (medium image / smoothed map upsampled back)
// that sets the luma / chroma strengths, Resample of the smoothed map to full width (low rows), SubtractStrayLight.
#include "f84_front.h"
#include "f84_front_common.h"
#include <cstddef>

namespace f84 {

using namespace fr;

namespace {
// rcam generic Resample: separable, vertical pass first; int8 Q6 taps (kernel weights scaled by 64 / sum, rounded
// half away, the largest tap absorbing the residue, zero taps trimmed); int16 data, (acc + 32) >> 6 saturated per pass.
struct Taps {
    int start;
    std::vector<int> q;
};
float tri_kernel(float x) { return std::fmax(1.0f - std::fabs(x), 0.0f); }
std::vector<Taps> build_taps_tri(int n_in, int n_out) {
    const float scale = (float)n_out / (float)n_in;
    const float sm = std::min(scale, 1.0f);
    const int R = (int)(4.0 / (double)sm);
    std::vector<Taps> taps(n_out);
    std::vector<float> wv;
    std::vector<int> q;
    for (int o = 0; o < n_out; o++) {
        const float c = ((float)o + 0.5f) / scale + -0.5f;
        const long ci = (long)c;
        const long lo = std::max<long>(ci - R, 0), hi = std::min<long>(ci + R, (long)n_in - 1);
        wv.clear();
        float sum = 0.f;
        for (long j = lo; j <= hi; j++) {
            const float v = tri_kernel(((float)j - c) * sm);
            wv.push_back(v);
            sum = sum + v;
        }
        const float k = 64.0f / sum;
        q.assign(wv.size(), 0);
        long first = hi, last = lo;
        for (size_t i = 0; i < wv.size(); i++) {
            const long r = std::lround(k * wv[i]);
            q[i] = (int)std::max<long>(-128, std::min<long>(127, r));
            const long j = lo + (long)i;
            if (q[i] != 0) { first = std::min(first, j); last = std::max(last, j); }
        }
        Taps& t = taps[o];
        if (last < first) { t.start = (int)ci; t.q = {64}; continue; }
        t.start = (int)first;
        t.q.assign(q.begin() + (first - lo), q.begin() + (last - lo) + 1);
        size_t best = 0;
        int s = 0;
        for (size_t i = 0; i < t.q.size(); i++) {
            if (std::abs(t.q[i]) > std::abs(t.q[best])) best = i;
            s += t.q[i];
        }
        t.q[best] += 64 - s;
    }
    return taps;
}

// recursive smoothing along a (strided) line: f = f*0.777 + x*0.22299999 forward, then backward over the result
void iir_line(float* p, int n, std::ptrdiff_t st, std::vector<float>& tmp) {
    const float A = 0.777f, Bc = bits2f(0x3e645a1c);
    tmp.resize(n);
    float f = p[0];
    for (int k = 0; k < n; ++k) { f = f * A + p[(std::ptrdiff_t)k * st] * Bc; tmp[k] = f; }
    f = tmp[n - 1];
    for (int k = n - 1; k >= 0; --k) { f = f * A + tmp[k] * Bc; p[(std::ptrdiff_t)k * st] = f; }
}
}  // namespace

void resample_tri_i16(const int16_t* src, int w, int h, int nc, int16_t* dst, int ow, int oh) {
    const std::vector<Taps> tx = build_taps_tri(w, ow), ty = build_taps_tri(h, oh);
    std::vector<int16_t> mid((size_t)oh * w);
    std::vector<int32_t> acc(w);
    for (int c = 0; c < nc; ++c) {
        const int16_t* s = src + (size_t)c * w * h;
        for (int o = 0; o < oh; ++o) {
            std::fill(acc.begin(), acc.end(), 0);
            const Taps& t = ty[o];
            for (size_t i = 0; i < t.q.size(); ++i) {
                const int16_t* r = s + (size_t)(t.start + (int)i) * w;
                for (int x = 0; x < w; ++x) acc[x] += t.q[i] * r[x];
            }
            for (int x = 0; x < w; ++x) mid[(size_t)o * w + x] = sat16((acc[x] + 32) >> 6);
        }
        int16_t* d = dst + (size_t)c * ow * oh;
        for (int y = 0; y < oh; ++y)
            for (int o = 0; o < ow; ++o) {
                const Taps& t = tx[o];
                int32_t a = 0;
                for (size_t i = 0; i < t.q.size(); ++i) a += t.q[i] * mid[(size_t)y * w + t.start + (int)i];
                d[(size_t)y * ow + o] = sat16((a + 32) >> 6);
            }
    }
}

StrayLightResult stray_light(const int16_t* in, int W, int H, float log_sb, float p5, bool has_regions,
                             int16_t* out) {
    StrayLightResult res;
    const size_t n = (size_t)W * H;
    float sv = (log_sb + 6.5f) * 0.33333334f;
    sv = sv <= 1.0f ? sv : 1.0f;
    if (!(0.0f <= sv)) sv = 0.0f;
    res.strength_scale = sv;
    auto passthrough = [&]() { if (out != in) std::memcpy(out, in, sizeof(int16_t) * 3 * n); };
    if (sv == 0.0f) { passthrough(); return res; }
    float l = std::log2f(p5);
    if (!(l <= 1.0f)) l = 1.0f;
    if (!(0.0f <= l)) l = 0.0f;
    const float a = l * 0.52f + (1.0f - l) * 0.05f;
    const float b = l * 0.9f + (1.0f - l) * 0.9f;
    const float ls0 = has_regions ? a : a * 0.75f;
    const float cs0 = has_regions ? b : b * 0.0f;
    const int maxd = std::max(W, H);
    const long shl = std::lround(std::log2f((float)maxd * 0.00390625f));
    const int shift = (int)(shl < 0 ? 0 : shl);
    const float k32 = (1.0f / (float)maxd) * 32.0f;
    const int LW = (int)std::lround(k32 * (float)W), LH = (int)std::lround(k32 * (float)H);
    const int MW = W >> shift, MH = H >> shift;
    res.prep_shift = shift; res.low_w = LW; res.low_h = LH;
    std::vector<int16_t> med((size_t)3 * MW * MH), low((size_t)3 * LW * LH), sm((size_t)3 * LW * LH);
    prep_for_stray_light(in, W, H, shift, med.data(), MW, MH);
    resample_tri_i16(med.data(), MW, MH, 3, low.data(), LW, LH);
    {
        std::vector<float> f((size_t)3 * LW * LH), tmp;
        for (size_t i = 0; i < f.size(); ++i) f[i] = (float)low[i];
        for (int c = 0; c < 3; ++c) {
            float* pl = f.data() + (size_t)c * LW * LH;
            for (int y = 0; y < LH; ++y) iir_line(pl + (size_t)y * LW, LW, 1, tmp);
            for (int x = 0; x < LW; ++x) iir_line(pl + x, LH, LW, tmp);
        }
        for (size_t i = 0; i < f.size(); ++i) sm[i] = (int16_t)std::lround(f[i]);   // fcvtas: half away from zero
    }
    std::vector<int16_t> up((size_t)3 * MW * MH);
    resample_tri_i16(sm.data(), LW, LH, 3, up.data(), MW, MH);
    float s14 = 0.2f / ls0;
    const float kk = 255.0f / s14;
    std::vector<int> hist(256, 0);
    for (size_t i = 0; i < up.size(); ++i) {
        int m = up[i];
        if (m < 2) m = 1;
        long idx = std::lround(kk * ((1.0f / (float)m) * (float)med[i]));
        if (idx > 255) idx = 255;
        if (idx < 0) idx = 0;
        hist[idx]++;
    }
    const long N = (long)up.size();
    const int thr = fcvtzs((float)std::max<long>(N, 0) * bits2f(0x3b03126f));
    int cum = 0;
    for (int bb = 0; bb < 256; ++bb) {
        cum += hist[bb];
        if (cum >= thr) { s14 = s14 * ((float)bb * bits2f(0x3b808081)); break; }
    }
    const float off = bits2f(0xbc54fdf4);   // -0.013
    const float ls = sv * std::fmax(ls0 * s14 + off, 0.0f);
    const float cs = sv * std::fmax(cs0 * (s14 - ls) + off, 0.0f);
    res.luma_strength = ls; res.chroma_strength = cs;
    if (!((ls + cs) > 0.0f)) { passthrough(); return res; }
    res.applied = true;
    std::vector<int16_t> map((size_t)3 * W * LH);
    resample_tri_i16(sm.data(), LW, LH, 3, map.data(), W, LH);
    subtract_stray_light(in, W, H, map.data(), W, LH, out, ls, cs);
    return res;
}

}  // namespace f84
