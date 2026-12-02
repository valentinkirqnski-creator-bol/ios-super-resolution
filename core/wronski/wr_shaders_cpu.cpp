// CPU twin of the Metal shaders -- see wr_shaders_cpu.h.
#include "wr_shaders_cpu.h"

#include <cmath>

namespace wr {

namespace {

struct RawLoad {
    const Plane* p;
    float load(int x, int y) const {
        if (x < 0 || y < 0 || x >= p->w || y >= p->h) return 0.f;   // HLSL Load out of range -> 0
        return p->at(x, y);
    }
};

struct Load4 {
    const Tex4* t;
    WrV4 load(int x, int y) const { return t->at(x, y); }
};

// Bilinear, clamp-to-edge: texel centres at (i + 0.5) / size.
struct Linear4 {
    const Tex4* t;
    WrV4 sample(float u, float v) const {
        const float x = u * (float)t->w - 0.5f, y = v * (float)t->h - 0.5f;
        const float fx0 = std::floor(x), fy0 = std::floor(y);
        // GPU texture filtering weights are fixed point: 8 fractional bits, rounded (measured
        // against the reference's D3D12 run: bit-identical on half the texels, max 1e-5 otherwise).
        const float ax = std::nearbyint((x - fx0) * 256.f) / 256.f, ay = std::nearbyint((y - fy0) * 256.f) / 256.f;
        auto cl = [](int i, int n) { return i < 0 ? 0 : (i >= n ? n - 1 : i); };
        const int x0 = cl((int)fx0, t->w), x1 = cl((int)fx0 + 1, t->w);
        const int y0 = cl((int)fy0, t->h), y1 = cl((int)fy0 + 1, t->h);
        const WrV4 a = t->at(x0, y0), b = t->at(x1, y0), c = t->at(x0, y1), d = t->at(x1, y1);
        return wr_lerp4(wr_lerp4(a, b, ax), wr_lerp4(c, d, ax), ay);
    }
};

struct Point4 {
    const Tex4* t;
    WrV4 load(int x, int y) const { return t->at(x, y); }
    WrV4 sample(float u, float v) const {
        int x = (int)std::floor(u * (float)t->w), y = (int)std::floor(v * (float)t->h);
        x = x < 0 ? 0 : (x >= t->w ? t->w - 1 : x);
        y = y < 0 ? 0 : (y >= t->h ? t->h - 1 : y);
        return t->at(x, y);
    }
};

struct PlaneLoad {
    const Plane* p;
    float load(int x, int y) const { return p->at(x, y); }
};

Tex4 plane_to_tex(const Plane& p) {
    Tex4 t(p.w, p.h);
    for (size_t i = 0; i < p.d.size(); ++i) t.d[i * 4] = p.d[i];
    return t;
}

Tex4 flow_to_tex(const FlowTex& f) {
    Tex4 t(f.w, f.h);
    t.d = f.rgba;
    return t;
}

}  // namespace

NoiseLut make_noise_lut(const float* tex, int points) {
    NoiseLut L;
    L.tex = Tex4(points, 2);
    for (int r = 0; r < 2; ++r)
        for (int i = 0; i < points; ++i)
            for (int c = 0; c < 4; ++c) L.tex.d[((size_t)r * points + i) * 4 + c] = tex[((size_t)r * points + i) * 4 + c];
    // noise_lut.py: offset = (-0.5 / (points - 1), -0.5), scale = ((points - 1) / points, 0.5)
    L.offset_u = (float)(-0.5 / (points - 1));
    L.offset_v = -0.5f;
    L.scale_u = (float)((double)(points - 1) / points);
    L.scale_v = 0.5f;
    return L;
}

NoiseLut zero_noise_lut() {
    std::vector<float> z(2 * 10 * 4, 0.f);
    return make_noise_lut(z.data(), 10);
}

Tex4 compute_local_stats(const Plane& raw, float k) {
    WrGuideParams p = {raw.w / 2, raw.h / 2, k, 0};
    Tex4 out(p.out_w, p.out_h);
    RawLoad r{&raw};
    parallel_for(p.out_h, [&](int y) {
        for (int x = 0; x < p.out_w; ++x) out.set(x, y, wr_guide(r, x, y, p));
    });
    return out;
}

Tex4 blur_local_stats(const Tex4& s, int filter) {
    Tex4 out(s.w, s.h);
    Linear4 S{&s};
    parallel_for(s.h, [&](int y) {
        for (int x = 0; x < s.w; ++x) out.set(x, y, wr_blur_local_stats(x, y, s.w, s.h, S, filter));
    });
    return out;
}

Plane rejection_coeff(const Tex4& ref_stats, const Tex4& mov_stats, const FlowTex& flow, const NoiseLut& lut,
                      int filter, bool nc, float R_mult, float R_threshold, float M_th, float k_std, float R_boost,
                      const UnblockerGrid& unblocker, float unblocker_motion_threshold) {
    WrRejectParams p = {ref_stats.w, ref_stats.h, nc ? 1 : 0, filter,
                        lut.offset_u, lut.offset_v, lut.scale_u, lut.scale_v,
                        flow_map(flow),
                        R_mult, R_threshold, M_th, k_std, R_boost,
                        unblocker_motion_threshold, unblocker.uv_scale_u, unblocker.uv_scale_v};
    Plane out(p.w, p.h);
    Load4 L{&ref_stats};
    Linear4 M{&mov_stats};
    Tex4 ft = flow_to_tex(flow);
    Point4 F{&ft};
    Linear4 N{&lut.tex};
    Tex4 ut = plane_to_tex(unblocker.score);
    Linear4 U{&ut};
    parallel_for(p.h, [&](int y) {
        for (int x = 0; x < p.w; ++x) out.at(x, y) = wr_rejection(x, y, L, M, F, N, U, p);
    });
    return out;
}

Plane min5x5(const Plane& r) {
    Plane out(r.w, r.h);
    PlaneLoad L{&r};
    parallel_for(r.h, [&](int y) {
        for (int x = 0; x < r.w; ++x) out.at(x, y) = wr_min5x5(x, y, r.w, r.h, L);
    });
    return out;
}

Plane min5x5_accumulate(const Plane& r, Plane& acc) {
    Plane out(r.w, r.h);
    PlaneLoad L{&r};
    parallel_for(r.h, [&](int y) {
        for (int x = 0; x < r.w; ++x) {
            const float m = wr_min5x5(x, y, r.w, r.h, L);
            out.at(x, y) = m;
            acc.at(x, y) = acc.at(x, y) + m;
        }
    });
    return out;
}

Tex4 precision_matrices(const Plane& raw, const NoiseLut& lut, const WrPrecisionParams& params) {
    WrPrecisionParams p = params;
    p.w = raw.w / 2;
    p.h = raw.h / 2;
    p.noise_offset_u = lut.offset_u; p.noise_offset_v = lut.offset_v;
    p.noise_scale_u = lut.scale_u; p.noise_scale_v = lut.scale_v;
    Tex4 out(p.w, p.h);
    RawLoad r{&raw};
    Linear4 N{&lut.tex};
    parallel_for(p.h, [&](int y) {
        for (int x = 0; x < p.w; ++x) out.set(x, y, wr_precision(x, y, r, N, p));
    });
    return out;
}

Tex4 sabre_guide(const Plane& raw, const Tex4& lut, const WrSabreParams& p) {
    Tex4 out(p.gw, p.gh);
    RawLoad r{&raw};
    Load4 L{&lut};
    parallel_for(p.gh, [&](int y) {
        for (int x = 0; x < p.gw; ++x) out.set(x, y, wr_sabre_guide(r, L, x, y, p));
    });
    return out;
}

Tex4 sabre_base(const Tex4& guide) {
    Tex4 out(guide.w, guide.h);
    Linear4 S{&guide};
    Load4 L{&guide};
    struct Both {   // linear samples and texel loads of the same texture
        const Linear4* s;
        const Load4* l;
        WrV4 sample(float u, float v) const { return s->sample(u, v); }
        WrV4 load(int x, int y) const { return l->load(x, y); }
    } B{&S, &L};
    parallel_for(guide.h, [&](int y) {
        for (int x = 0; x < guide.w; ++x) out.set(x, y, wr_sabre_base(B, x, y, guide.w, guide.h));
    });
    return out;
}

Plane sabre_reject(const Tex4& base, const Tex4& alt, const FlowTex& flow, const UnblockerGrid& unblocker,
                   const Tex4& lut, const WrSabreParams& p, const Plane* grey_ref, const Plane* gn, const Plane* warped) {
    Plane out(p.gw, p.gh);
    const float* gr = grey_ref ? grey_ref->d.data() : nullptr;
    const float* gg = gn ? gn->d.data() : nullptr;
    const float* gw_ = warped ? warped->d.data() : nullptr;
    Load4 Bse{&base};
    Linear4 Alt{&alt};
    Tex4 ft = flow_to_tex(flow);
    Point4 F{&ft};
    Tex4 ut = plane_to_tex(unblocker.score);
    Linear4 U{&ut};
    Load4 L{&lut};
    parallel_for(p.gh, [&](int y) {
        for (int x = 0; x < p.gw; ++x) out.at(x, y) = wr_sabre_reject(x, y, Bse, Alt, F, U, L, gr, gg, gw_, p);
    });
    return out;
}

Plane es_normal_grad(const Plane& g) {
    Plane out(g.w, g.h);
    parallel_for(g.h, [&](int y) {
        for (int x = 0; x < g.w; ++x) out.at(x, y) = wr_es_normal_grad(g.d.data(), g.w, g.h, x, y);
    });
    return out;
}

Plane es_warp(const Plane& mov, const FlowTex& f, const WrSabreParams& p) {
    Plane out(mov.w, mov.h);
    Tex4 ft = flow_to_tex(f);
    Point4 F{&ft};
    const float* fdx = f.pdx.empty() ? nullptr : f.pdx.data();
    const float* fdy = f.pdy.empty() ? nullptr : f.pdy.data();
    parallel_for(mov.h, [&](int y) {
        for (int x = 0; x < mov.w; ++x) out.at(x, y) = wr_es_warp(mov.d.data(), mov.w, mov.h, fdx, fdy, F, p, x, y);
    });
    return out;
}

Plane es_weights(const Plane& ref, const Plane& gn, const Plane& wk, const WrSabreParams& p) {
    Plane out(ref.w, ref.h);
    parallel_for(ref.h, [&](int y) {
        for (int x = 0; x < ref.w; ++x)
            out.at(x, y) = wr_es_weight(ref.d.data(), gn.d.data(), wk.d.data(), ref.w, ref.h, x, y, p);
    });
    return out;
}

Plane sabre_dilate_accumulate(const Plane& rej, Plane& acc, float divisor) {
    Plane out(rej.w, rej.h);
    PlaneLoad L{&rej};
    parallel_for(rej.h, [&](int y) {
        for (int x = 0; x < rej.w; ++x) {
            const float m = wr_sabre_dilate(x, y, rej.w, rej.h, L, divisor);
            out.at(x, y) = m;
            acc.at(x, y) = acc.at(x, y) + m;
        }
    });
    return out;
}

void fusion_accumulate(const Plane& raw, const FlowTex& flow, const Tex4& precision, const Plane& robustness,
                       int out_w, int out_h, int band_y0, int band_h, float* num, float* den,
                       const Plane* accumulated, bool is_reference, float frame_t, float boost) {
    WrFusionParams p = {out_w, out_h, raw.w, raw.h, band_y0, band_h,
                        flow_map(flow),
                        (is_reference && accumulated) ? 1 : 0, frame_t, boost};
    RawLoad R{&raw};
    Tex4 ft = flow_to_tex(flow);
    Point4 F{&ft};
    Linear4 P{&precision};
    Tex4 rt = plane_to_tex(robustness);
    Linear4 Q{&rt};
    Tex4 at = p.is_reference ? plane_to_tex(*accumulated) : Tex4(1, 1);
    Linear4 A{&at};
    parallel_for(band_h, [&](int r) {
        const int y = band_y0 + r;
        for (int x = 0; x < out_w; ++x) {
            float n[3], d[3];
            wr_fusion(x, y, R, F, P, Q, A, p, n, d);
            float* np = num + ((size_t)r * out_w + x) * 3;
            float* dp = den + ((size_t)r * out_w + x) * 3;
            for (int c = 0; c < 3; ++c) {
                np[c] = np[c] + n[c];
                dp[c] = dp[c] + d[c];
            }
        }
    });
}

}  // namespace wr
