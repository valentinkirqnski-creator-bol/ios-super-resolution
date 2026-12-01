// The rejection shader (rejection_mask.slang incl. the unblocker) and min5x5AndAccumulate on the
// reference's OWN frame-1 inputs, isolating the shader from alignment / local-stats differences.
//   test_reject <ref_dir>     (tools/wronski/ref_unblocker_run.py output: stats_ref.npy, stats_1.npy,
//                              flowtex_1.npy, lut_tex.npy, unb_score.npy, unb_uv_scale.npy, rej_1.npy,
//                              rejmin_1.npy, acc_1.npy)
#include <cmath>
#include <cstdio>
#include <string>

#include "../../core/wronski/wr_shaders_cpu.h"
#include "npy.h"

static wr::Tex4 tex4(const npy::Array& a) {
    wr::Tex4 t((int)a.shape[1], (int)a.shape[0]);
    t.d = a.data;
    return t;
}

static void cmp(const char* name, const std::vector<float>& a, const std::vector<float>& b, const std::vector<char>* mask = nullptr) {
    size_t ex = 0, n = 0, big = 0;
    double md = 0, sd = 0;
    for (size_t i = 0; i < a.size(); ++i) {
        if (mask && !(*mask)[i]) continue;
        ++n;
        ex += a[i] == b[i];
        const double d = std::fabs((double)a[i] - b[i]);
        md = std::max(md, d);
        sd += d;
        big += d > 1e-3;
    }
    std::printf("%-28s n %9zu exact %8.4f%%  mean|d| %.3g  max|d| %.3g  |d|>1e-3 %.4f%%\n", name, n, n ? 100.0 * ex / n : 0.0,
                n ? sd / n : 0.0, md, n ? 100.0 * big / n : 0.0);
}

int main(int argc, char** argv) {
    const std::string d = argv[1];
    wr::Tex4 rs = tex4(npy::load(d + "/stats_ref.npy")), ms = tex4(npy::load(d + "/stats_1.npy"));
    npy::Array lutA = npy::load(d + "/lut_tex.npy");   // (2, points, 4)
    wr::NoiseLut lut = wr::make_noise_lut(lutA.data.data(), (int)lutA.shape[1]);
    npy::Array ftA = npy::load(d + "/flowtex_1.npy");
    wr::FlowTex ft = wr::zero_flow_tex(rs.w, rs.h);   // grey = guide size
    if ((size_t)ft.w != ftA.shape[1] || (size_t)ft.h != ftA.shape[0]) { std::printf("flow size mismatch\n"); return 1; }
    ft.rgba = ftA.data;
    npy::Array sc = npy::load(d + "/unb_score.npy"), uv = npy::load(d + "/unb_uv_scale.npy");
    wr::UnblockerGrid unb;
    unb.score = wr::Plane((int)sc.shape[1], (int)sc.shape[0]);
    unb.score.d = sc.data;
    unb.uv_scale_u = uv.data[0];
    unb.uv_scale_v = uv.data[1];
    wr::Plane rej = wr::rejection_coeff(rs, ms, ft, lut, 2, true, 1.0f, 0.0f, 1e-4f, 5.0f, 6.0f, unb, 1e-4f);
    wr::UnblockerGrid zero;
    zero.score = wr::Plane(unb.score.w, unb.score.h, 0.f);
    zero.uv_scale_u = unb.uv_scale_u;
    zero.uv_scale_v = unb.uv_scale_v;
    wr::Plane rej0 = wr::rejection_coeff(rs, ms, ft, lut, 2, true, 1.0f, 0.0f, 1e-4f, 5.0f, 6.0f, zero, 1e-4f);
    npy::Array r1 = npy::load(d + "/rej_1.npy");
    cmp("rej_1 (all)", r1.data, rej.d);
    std::vector<char> active(rej.d.size()), passive(rej.d.size());
    size_t na = 0;
    for (size_t i = 0; i < rej.d.size(); ++i) {
        active[i] = rej.d[i] != rej0.d[i];   // the unblocker lowered the weight
        passive[i] = !active[i];
        na += active[i];
    }
    std::printf("unblocker active (port) on %.3f%% of guide pixels\n", 100.0 * na / rej.d.size());
    cmp("rej_1 where unblocker acts", r1.data, rej.d, &active);
    cmp("rej_1 elsewhere", r1.data, rej.d, &passive);
    // 5x5 min + accumulate on the reference's own rejection
    wr::Plane rr((int)r1.shape[1], (int)r1.shape[0]);
    rr.d = r1.data;
    wr::Plane acc(rr.w, rr.h, 0.f);
    wr::Plane mn = wr::min5x5_accumulate(rr, acc);
    cmp("rejmin_1 (from ref rej_1)", npy::load(d + "/rejmin_1.npy").data, mn.d);
    cmp("acc_1 (from ref rej_1)", npy::load(d + "/acc_1.npy").data, acc.d);
    return 0;
}
