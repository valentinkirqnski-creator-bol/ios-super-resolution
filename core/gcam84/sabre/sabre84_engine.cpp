// sabre84_engine.cpp - see sabre84_engine.h. The orchestration follows the reference's run_frames()
// (C:/Users/valen/gcam84_repro/sabre/src/sabre84.cpp) step by step; the per-pixel GPU passes run on the SabreDevice84.
#include "sabre84_engine.h"

#include <algorithm>
#include <memory>
#include <array>
#include <atomic>
#include <cctype>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstring>
#include <dirent.h>
#include <exception>
#include <stdexcept>
#include <mutex>
#include <thread>

#include "cpu/lib84.h"
#include "cpu/mopt84.h"
#include "cpu/resolve84.h"
#include "cpu/select84.h"
#include "cpu/shot84.h"
#include "cpu/unblocker84.h"
#include "sabre84_alu.h"
#include "../../legacy88/l88_bridge.h"
// Bit-exactness: IEEE float / double, no contraction of a*b+c (PC: -ffp-contract=off; Xcode: these pragmas).
#if defined(__clang__)
#pragma clang fp contract(off)
#pragma STDC FP_CONTRACT OFF
#endif

namespace sabre84 {

LibData LIB;   // Google's tuning data (cpu/lib84.h), loaded per run and released as soon as everything is read

namespace {

double now_s() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

// gpu::rtz_f / gpu::frag_tc (coord_mode 6, the reference GPU's attribute interpolation), verbatim
float rtz_f(double v) {
    float r = (float)v;
    if (std::fabs((double)r) > std::fabs(v)) r = std::nextafter(r, 0.0f);
    return r;
}
float frag_tc(int x, int n) {
    const double a = (double)rtz_f(1.0 / (2.0 * (double)n));
    float i = rtz_f(((double)(x & ~1) + 0.5) * a);
    if (x & 1) i = rtz_f((double)i + a);
    return i * 2.0f;
}
std::vector<float> tc_table(int n) {
    std::vector<float> t((size_t)n);
    for (int x = 0; x < n; ++x) t[(size_t)x] = frag_tc(x, n);
    return t;
}
// a LUT lookup is exact in 64 bits when the non-zero products of two neighbouring texels are within 21 binades
// (sb84_f32_bilerp); true for every noise LUT (smooth), checked so the GPU never needs the flagged fallback
bool lut_exact(const std::vector<float> &lut) {
    auto close = [](float a, float b) {
        a = std::fabs(a); b = std::fabs(b);
        if (!std::isfinite(a) || !std::isfinite(b)) return false;
        if (a == 0.0f || b == 0.0f) return true;
        int ea, eb;
        std::frexp(a, &ea);
        std::frexp(b, &eb);
        return std::abs(ea - eb) <= 13;   // + 8 bits of weight -> < 21
    };
    for (int c = 0; c < 4; ++c)
        for (int r = 0; r < 2; ++r)
            for (int x = 0; x < 10; ++x) {
                const float v = lut[(size_t)(r * 10 + x) * 4 + c];
                if (x + 1 < 10 && !close(v, lut[(size_t)(r * 10 + x + 1) * 4 + c])) return false;
                if (r == 0 && !close(v, lut[(size_t)(10 + x) * 4 + c])) return false;
                if (r == 0 && x + 1 < 10 && !close(v, lut[(size_t)(10 + x + 1) * 4 + c])) return false;
            }
    return true;
}
// fp16 bits -> float (diagnostics only)
float half_bits_to_float(uint16_t h) {
    const int e = (h >> 10) & 31, m = h & 1023;
    const float v = e == 0 ? std::ldexp((float)m, -24) : (e == 31 ? HUGE_VALF : std::ldexp((float)(m | 1024), e - 25));
    return (h & 0x8000) ? -v : v;
}
uint8_t u8r(float v) {   // np.clip(np.rint(v), 0, 255) (post84.py)
    const float r = std::nearbyint(v);
    return (uint8_t)std::min(255.0f, std::max(0.0f, r));
}
void parallel_rows(int n, const std::function<void(int)> &body) {
    const int nt = std::max(1, std::min(n, (int)std::thread::hardware_concurrency()));
    std::vector<std::thread> th;
    for (int t = 0; t < nt; ++t)
        th.emplace_back([&, t] { for (int i = t; i < n; i += nt) body(i); });
    for (auto &x : th) x.join();
}

// ---- global pre-alignment (NOT Google's; EngineOptions::prealign)
// Robust global fit (affine, or similarity) to GCam's own tile flow of one alternate frame. Tile fx's vector was chosen on the window
// [S fx - tdx, S fx - tdx + tile) of the level-0 gray (absolute coordinates; tdx = jitter - shift, tile = min(2S, cap)),
// i.e. it measures the displacement at that window's centre. Coordinates of the model: guide pixels of the view
// (q = absolute gray - g0). Iteratively trimmed least squares (3 sigma of the median residual, clamped to [0.25, thr_cap]).
PrealignModel84 fit_similarity84(const gcam84::Flow &f, const gcam84::AlignParams &prm, int jx, int jy, int gx0, int gy0,
                                 int GW, int GH, bool affine, double thr_cap) {
    PrealignModel84 m;
    const gcam84::TileField &F = f.field;
    const int S = prm.flow_stride, cap = prm.tile_size, tile = std::min(2 * S, cap), shift = (cap - tile) / 2;
    const double half = (tile - 1) * 0.5, cx = GW * 0.5, cy = GH * 0.5;
    std::vector<double> px, py, qx, qy;   // p = window centre - image centre; q = p + displacement
    for (int ty = F.y0 + 2; ty < F.y0 + F.h - 2; ++ty)
        for (int tx = F.x0 + 2; tx < F.x0 + F.w - 2; ++tx) {
            const double X = (double)(S * tx - (jx - shift)) + half - gx0, Y = (double)(S * ty - (jy - shift)) + half - gy0;
            if (X < 8 || Y < 8 || X > GW - 9 || Y > GH - 9) continue;
            const double dx = F.at(0, tx, ty), dy = F.at(1, tx, ty);
            if (!std::isfinite(dx) || !std::isfinite(dy)) continue;
            px.push_back(X - cx); py.push_back(Y - cy);
            qx.push_back(X - cx + dx); qy.push_back(Y - cy + dy);
        }
    const size_t n = px.size();
    m.tiles = (int)n;
    if (n < 30) return m;
    std::vector<char> in(n, 1);
    std::vector<double> e(n);
    double a = 1, b = 0, tx = 0, ty = 0;
    if (affine) {   // general 2x3 affine (handles the keystone / shear part of a hand rotation about the other axes)
        double A6[6] = {1, 0, 0, 0, 1, 0};
        for (int it = 0; it < 8; ++it) {
            double M[3][3] = {{0, 0, 0}, {0, 0, 0}, {0, 0, 0}}, bx[3] = {0, 0, 0}, by[3] = {0, 0, 0};
            int ni0 = 0;
            for (size_t i = 0; i < n; ++i)
                if (in[i]) {
                    const double v[3] = {px[i], py[i], 1.0};
                    for (int r = 0; r < 3; ++r) {
                        for (int c = 0; c < 3; ++c) M[r][c] += v[r] * v[c];
                        bx[r] += v[r] * qx[i];
                        by[r] += v[r] * qy[i];
                    }
                    ++ni0;
                }
            if (ni0 < 30) return m;
            // 3x3 solve (Cramer)
            const double det = M[0][0] * (M[1][1] * M[2][2] - M[1][2] * M[2][1]) - M[0][1] * (M[1][0] * M[2][2] - M[1][2] * M[2][0]) +
                               M[0][2] * (M[1][0] * M[2][1] - M[1][1] * M[2][0]);
            if (!(std::fabs(det) > 0)) return m;
            auto solve = [&](const double *rhs, double *x) {
                for (int k = 0; k < 3; ++k) {
                    double T[3][3];
                    for (int r = 0; r < 3; ++r)
                        for (int c = 0; c < 3; ++c) T[r][c] = c == k ? rhs[r] : M[r][c];
                    x[k] = (T[0][0] * (T[1][1] * T[2][2] - T[1][2] * T[2][1]) - T[0][1] * (T[1][0] * T[2][2] - T[1][2] * T[2][0]) +
                            T[0][2] * (T[1][0] * T[2][1] - T[1][1] * T[2][0])) / det;
                }
            };
            solve(bx, A6);
            solve(by, A6 + 3);
            for (size_t i = 0; i < n; ++i) {
                const double ex = A6[0] * px[i] + A6[1] * py[i] + A6[2] - qx[i], ey = A6[3] * px[i] + A6[4] * py[i] + A6[5] - qy[i];
                e[i] = std::sqrt(ex * ex + ey * ey);
            }
            std::vector<double> s(e);
            std::nth_element(s.begin(), s.begin() + (ptrdiff_t)(n / 2), s.end());
            const double thr = std::max(0.25, std::min(thr_cap, 3.0 * 1.4826 * s[n / 2]));
            int ni = 0;
            double ss = 0;
            for (size_t i = 0; i < n; ++i) { in[i] = e[i] < thr; if (in[i]) { ++ni; ss += e[i] * e[i]; } }
            m.inliers = ni;
            m.rms = ni ? std::sqrt(ss / ni) : 0.0;
        }
        const double det2 = A6[0] * A6[4] - A6[1] * A6[3];
        m.scale = det2 > 0 ? std::sqrt(det2) : 0.0;
        m.rot_deg = std::atan2(A6[3] - A6[1], A6[0] + A6[4]) * 180.0 / 3.14159265358979323846;
        m.tx = A6[2]; m.ty = A6[5];
        if (m.inliers < std::max(30, (int)(0.25 * (double)n)) || std::fabs(m.rot_deg) > 10.0 || m.scale < 0.9 || m.scale > 1.1) return m;
        // alt(q) = c + A (q - c) + t
        m.m[0] = A6[0]; m.m[1] = A6[1]; m.m[2] = cx + A6[2] - (A6[0] * cx + A6[1] * cy);
        m.m[3] = A6[3]; m.m[4] = A6[4]; m.m[5] = cy + A6[5] - (A6[3] * cx + A6[4] * cy);
        m.on = true;
        return m;
    }
    for (int it = 0; it < 8; ++it) {
        double sw = 0, mpx = 0, mpy = 0, mqx = 0, mqy = 0;
        for (size_t i = 0; i < n; ++i)
            if (in[i]) { sw += 1; mpx += px[i]; mpy += py[i]; mqx += qx[i]; mqy += qy[i]; }
        if (sw < 30) return m;
        mpx /= sw; mpy /= sw; mqx /= sw; mqy /= sw;
        double num_a = 0, num_b = 0, den = 0;
        for (size_t i = 0; i < n; ++i)
            if (in[i]) {
                const double Px = px[i] - mpx, Py = py[i] - mpy, Qx = qx[i] - mqx, Qy = qy[i] - mqy;
                num_a += Px * Qx + Py * Qy;
                num_b += Px * Qy - Py * Qx;
                den += Px * Px + Py * Py;
            }
        if (!(den > 0)) return m;
        a = num_a / den; b = num_b / den;
        tx = mqx - (a * mpx - b * mpy); ty = mqy - (b * mpx + a * mpy);
        for (size_t i = 0; i < n; ++i) {
            const double ex = a * px[i] - b * py[i] + tx - qx[i], ey = b * px[i] + a * py[i] + ty - qy[i];
            e[i] = std::sqrt(ex * ex + ey * ey);
        }
        std::vector<double> s(e);
        std::nth_element(s.begin(), s.begin() + (ptrdiff_t)(n / 2), s.end());
        const double thr = std::max(0.25, std::min(thr_cap, 3.0 * 1.4826 * s[n / 2]));
        int ni = 0;
        double ss = 0;
        for (size_t i = 0; i < n; ++i) { in[i] = e[i] < thr; if (in[i]) { ++ni; ss += e[i] * e[i]; } }
        m.inliers = ni;
        m.rms = ni ? std::sqrt(ss / ni) : 0.0;
    }
    const double sc = std::sqrt(a * a + b * b), rot = std::atan2(b, a) * 180.0 / 3.14159265358979323846;
    m.scale = sc; m.rot_deg = rot; m.tx = tx; m.ty = ty;
    if (m.inliers < std::max(30, (int)(0.25 * (double)n)) || std::fabs(rot) > 10.0 || sc < 0.9 || sc > 1.1) return m;
    // alt(q) = c + A (q - c) + t  ->  A q + (c + t - A c)
    m.m[0] = a; m.m[1] = -b; m.m[2] = cx + tx - (a * cx - b * cy);
    m.m[3] = b; m.m[4] = a;  m.m[5] = cy + ty - (b * cx + a * cy);
    m.on = true;
    return m;
}

// the frames in merge order, moved out of the caller's vector and moved back at the end (keep_frames: a second run).
// A cropped view (zoom modes) keeps the full frame aside when the caller wants the frames back (keep_frames), so the
// second run crops the full frame again, not the crop.
struct OrderedFrames {
    std::vector<RawFrame> &src;
    std::vector<int> order;
    std::vector<RawFrame> v;
    std::vector<std::vector<uint16_t>> full;   // keep_frames + crop: the uncropped pixels
    std::vector<int> full_w, full_h;
    explicit OrderedFrames(std::vector<RawFrame> &s) : src(s) {}
    void take(const std::vector<int> &o) {
        order = o;
        for (int i : o) v.push_back(std::move(src[(size_t)i]));
    }
    // crop frame k to (cx0, cy0, cw, ch); keep = keep its full pixels for the caller
    void crop(size_t k, int cx0, int cy0, int cw, int ch, bool keep) {
        RawFrame &f = v[k];
        std::vector<uint16_t> c((size_t)cw * ch);
        for (int y = 0; y < ch; ++y) std::memcpy(&c[(size_t)y * cw], &f.px[(size_t)(y + cy0) * f.w + cx0], (size_t)cw * 2);
        if (keep) {
            if (full.size() < v.size()) { full.resize(v.size()); full_w.assign(v.size(), 0); full_h.assign(v.size(), 0); }
            full[k].swap(f.px);
            full_w[k] = f.w;
            full_h[k] = f.h;
        }
        f.px.swap(c);
        f.w = cw;
        f.h = ch;
    }
    ~OrderedFrames() {
        for (size_t i = 0; i < v.size(); ++i)
            if (i < full.size() && full_w[i] > 0) { v[i].px.swap(full[i]); v[i].w = full_w[i]; v[i].h = full_h[i]; }
        for (size_t i = 0; i < order.size() && i < v.size(); ++i) src[(size_t)order[i]] = std::move(v[i]);
    }
};

}  // namespace

bool read_burst_dir(const std::string &dir, int max_frames, std::vector<RawFrame> &frames, std::vector<std::string> &files,
                    std::string *why) {
    files.clear();
    DIR *d = opendir(dir.c_str());
    if (!d) { if (why) *why = "cannot open " + dir; return false; }
    while (dirent *e = readdir(d)) {
        std::string n = e->d_name, l = n;
        std::transform(l.begin(), l.end(), l.begin(), ::tolower);
        if (l.size() > 4 && l.substr(l.size() - 4) == ".dng") files.push_back(dir + "/" + n);
    }
    closedir(d);
    std::sort(files.begin(), files.end());
    if ((int)files.size() > max_frames) files.resize((size_t)max_frames);
    frames.assign(files.size(), RawFrame());
    for (size_t k = 0; k < files.size(); ++k)
        if (!read_raw_frame(files[k], frames[k])) { if (why) *why = "cannot read " + files[k]; return false; }
    if (frames.empty() && why) *why = "no DNG files in " + dir;
    return !frames.empty();
}

bool run_sabre84(std::vector<RawFrame> &frames_in, const std::vector<std::string> &files, const EngineOptions &opt,
                 SabreDevice84 &dev, EngineResult &res) {
    const double t0 = now_s();
    res = EngineResult();
    auto progress = [&](const std::string &s, float f) { if (opt.progress) opt.progress(s, f); };
    const char *mode_name = mode_name84(opt.mode);
    std::vector<SbBuf84> owned;   // released at the end
    // ---- diagnostics (EngineResult::diag) and the empty-output guard's counters
    size_t dg_total = 0, dg_max = 0;
    long long dg_zero_w = 0, dg_norm_zero = 0, dg_norm_nonfinite = 0, dg_norm_n = 0;
    long long dg_out_n = 0, dg_out_zero = 0, dg_out_black = 0;
    int dg_bands = 0, dg_empty_bands = 0, dg_first_empty = -1, dg_first_zero_w = -1;
    unsigned dg_out_min = 65535, dg_out_max = 0;
    double dg_out_sum = 0.0;
    float dg_norm_max = 0.0f;
    std::string dg_notes;
    auto make_diag = [&](const std::string &verdict) {
        std::string d;
        char b[600];
        std::snprintf(b, sizeof b, "SABRE 8.4 %s: %d frames %dx%d -> %dx%d, base file %d, order", mode_name, res.frames, res.W, res.H,
                      res.OW, res.OH, res.base_index);
        d += b;
        for (int i : res.frame_order) d += " " + std::to_string(i);
        std::snprintf(b, sizeof b, "; msl %.6g snr %.4g, align tile %d, merge tile %d, weight scale %.6g, levels %d/%d%s\n",
                      (double)res.msl, (double)res.snr, res.align_tile, res.merge_tile, (double)res.weight_scale, res.black, res.white,
                      res.gcam_would_use_sabre ? "" : " (GCam's SABRE gate would fail)");
        d += b;
        std::snprintf(b, sizeof b,
                      "  robustness %s: cdm %.9g/%.9g boost %.9g/%.9g motion %.9g (x %.9g) unblocker thr %.9g (x %.9g) scale %.9g offset %.9g "
                      "fvs %.9g/%.9g green ratio %.9g dilate %.9g/%.9g noise x%.9g\n",
                      opt.rob.enabled ? (opt.rob.is_default() ? "GCam" : "tuned") : "OFF", (double)res.rob.mult_rgb,
                      (double)res.rob.mult_green, (double)res.rob.boost, (double)res.rob.boost_var, (double)res.rob.motion_thresh,
                      (double)res.rob.motion_factor, (double)res.rob.unb_thresh, (double)res.rob.unb_factor, (double)res.rob.unb_scale,
                      (double)res.rob.unb_offset, (double)res.rob.fvs_green, (double)res.rob.fvs_rgb, (double)res.rob.green_ratio,
                      (double)res.rob.dilate_bias, (double)res.rob.dilate_div, (double)res.rob.noise_mult);
        d += b;
        if (res.alg6) {
            std::snprintf(b, sizeof b, "  robustness REPLACED by Algorithm 6 (NOT Google's): t %.4g s1 %.4g s2 %.4g Mt %.4g, CPU %.2f s; per frame "
                          "mean r / strict tiles / warped out:", (double)opt.alg6_prm.t, (double)opt.alg6_prm.s1,
                          (double)opt.alg6_prm.s2, (double)opt.alg6_prm.Mt, res.alg6_seconds);
            d += b;
            for (size_t k = 1; k < res.alg6_frames.size(); ++k) {
                std::snprintf(b, sizeof b, " [%zu] %.3f/%.3f/%.4f", k, res.alg6_frames[k].mean_r, res.alg6_frames[k].frac_s1,
                              res.alg6_frames[k].frac_oob);
                d += b;
            }
            d += "\n";
        }
        std::snprintf(b, sizeof b, "  merge kernel %s: k_detail %.6g k_denoise %.6g k_stretch %.6g k_shrink %.6g (GCam %.6g / %.6g / %.6g / %.6g)\n",
                      opt.kern.is_default() ? "GCam" : "OVERRIDDEN", (double)res.k_used[0], (double)res.k_used[1],
                      (double)res.k_used[2], (double)res.k_used[3], (double)res.k_gcam[0], (double)res.k_gcam[1],
                      (double)res.k_gcam[2], (double)res.k_gcam[3]);
        d += b;
        if (opt.prealign) {
            d += "  global pre-alignment (NOT Google's):";
            for (size_t k = 1; k < res.prealign.size(); ++k) {
                const PrealignModel84 &m = res.prealign[k];
                std::snprintf(b, sizeof b, " f%zu %s rot %.3f deg scale %.5f t (%.2f, %.2f) inliers %d/%d rms %.3f;", k,
                              m.on ? "on" : "OFF", m.rot_deg, m.scale, m.tx, m.ty, m.inliers, m.tiles, m.rms);
                d += b;
            }
            d += "\n";
        }
        const std::string inf = dev.info();
        d += "  device: " + (inf.empty() ? std::string(dev.name()) : inf) + "\n";
        std::snprintf(b, sizeof b, "  device buffers: %.1f MB allocated (peak %.1f MB), largest %.1f MB, ALU blob %.1f MB (file %.2f MB)\n",
                      dg_total / 1048576.0, dev.peak_bytes() / 1048576.0, dg_max / 1048576.0, res.alu_bytes / 1048576.0,
                      res.alu_file_bytes / 1048576.0);
        d += b;
        std::snprintf(b, sizeof b, "  merge: %d bands, pixels with a zero weight sum %lld (first row %d); mean fraction of frames merged %.4f\n",
                      dg_bands, dg_zero_w, dg_first_zero_w, res.accum_mean_fraction);
        d += b;
        std::snprintf(b, sizeof b,
                      "  normalised: %lld colour values, zeros %.4f%%, non-finite %lld, max %.4g, all-zero bands %d (first row %d)\n",
                      dg_norm_n, dg_norm_n ? 100.0 * (double)dg_norm_zero / (double)dg_norm_n : 0.0, dg_norm_nonfinite,
                      (double)dg_norm_max, dg_empty_bands, dg_first_empty);
        d += b;
        std::snprintf(b, sizeof b, "  output u16: %lld values, min %u max %u mean %.2f, zeros %lld, <= black %lld\n", dg_out_n,
                      dg_out_n ? dg_out_min : 0u, dg_out_max, dg_out_n ? dg_out_sum / (double)dg_out_n : 0.0, dg_out_zero,
                      dg_out_black);
        d += b;
        std::snprintf(b, sizeof b, "  GPU self-check: %lld of %lld texels differ%s%s\n", res.verify_mismatch, res.verify_checked,
                      res.verify_first.empty() ? "" : "; first: ", res.verify_first.substr(0, 200).c_str());
        d += b;
        if (res.wronski) {
            std::snprintf(b, sizeof b,
                          "  merge: Wronski (88759c3) on %s: k_detail %.4g k_denoise %.4g k_stretch %.4g k_shrink %.4g, GAT alpha %.6g "
                          "beta %.6g, brightness %.6g sigma %.6g SNR %.4g -> D_th %.6g D_tr %.6g; self-check %lld of %lld differ; "
                          "pixels with a zero channel weight %lld; %s\n",
                          res.wronski_device.c_str(), (double)opt.wronski_prm.k_detail, (double)opt.wronski_prm.k_denoise,
                          (double)opt.wronski_prm.k_stretch, (double)opt.wronski_prm.k_shrink, (double)res.wronski_d.alpha,
                          (double)res.wronski_d.beta, (double)res.wronski_d.brightness, (double)res.wronski_d.sigma,
                          (double)res.wronski_d.snr, (double)res.wronski_d.D_th, (double)res.wronski_d.D_tr, res.wronski_mismatch,
                          res.wronski_checked, res.wronski_den0,
                          opt.wronski_resolve ? "GCam resolve after Wronski ON" : "GCam resolve after Wronski OFF (pass-through)");
            d += b;
        }
        if (!dg_notes.empty()) d += "  notes: " + dg_notes + "\n";
        d += "  " + verdict + "\n";
        return d;
    };
    // alignment workers (joined on every exit)
    std::vector<std::thread> align_threads;
    std::atomic<bool> align_stop{false};
    auto join_align = [&]() {
        align_stop = true;
        for (auto &t : align_threads) if (t.joinable()) t.join();
        align_threads.clear();
    };
    auto fail = [&](const std::string &m) {
        join_align();
        res.diag = make_diag("failed: " + m.substr(0, 400));
        for (auto &b : owned) dev.release(b);
        owned.clear();
        LIB.release();
        res.ok = false;
        res.why = m;
        return false;
    };
    auto alloc = [&](size_t bytes) -> SbBuf84 {
        SbBuf84 b = dev.alloc(bytes);
        if (b) {
            owned.push_back(b);
            dg_total += bytes;
            dg_max = std::max(dg_max, bytes);
        }
        return b;
    };
    // ------------------------------------------------------------ inputs
    if ((int)frames_in.size() > opt.max_frames) frames_in.resize((size_t)opt.max_frames);
    if (frames_in.size() < 2) return fail("needs at least 2 frames");
    for (auto &f : frames_in)
        if (f.w != frames_in[0].w || f.h != frames_in[0].h || f.px.size() != (size_t)f.w * f.h || f.w < 64 || f.h < 64 ||
            (f.w & 1) || (f.h & 1))
            return fail("frames differ in size or are not decoded");
    {
        std::string why;
        if (!LIB.load(opt.lib_path, &why)) return fail(why);
    }
    AluBlob84 alu_blob;
    {
        std::string why;
        if (!alu_blob.open(opt.alu_path, &why)) return fail(why);
        res.alu_file_bytes = alu_blob.file_bytes();
    }
    const int SW = frames_in[0].w, SH = frames_in[0].h;
    const int bayer = bayer_enum(frames_in[0]);
    const double zoom = mode_is_zoom(opt.mode) ? 2.0 : 1.0;   // 1x and full2x: the full frame; zoom modes: GCam's 2x crop
    int cx0, cy0, cw, ch;
    mode_crop84(SW, SH, zoom, cx0, cy0, cw, ch);
    // ------------------------------------------------------------ shot-level frame selection (before Run)
    progress("SABRE 8.4: frame selection", 0.01f);
    std::vector<int> order(frames_in.size());
    for (size_t i = 0; i < order.size(); ++i) order[i] = (int)i;
    if (opt.frame_selection) {
        gcam84::select::Tuning st;
        std::string e2;
        if (!gcam84::select::load_select84_tuning_mem(LIB.data(), LIB.size(), &st, &e2)) return fail("select84 tuning: " + e2);
        int min_iso = frames_in[0].iso;
        for (auto &f : frames_in) min_iso = std::min(min_iso, f.iso);
        std::vector<gcam84::select::Frame> sf(frames_in.size());
        for (size_t i = 0; i < frames_in.size(); ++i) {
            auto &f = sf[i];
            f.raw = frames_in[i].px.data(); f.width = frames_in[i].w; f.height = frames_in[i].h; f.stride = frames_in[i].w;
            for (int c = 0; c < 4; ++c) { f.black[c] = frames_in[i].black[c]; f.noise_shot[c] = (float)frames_in[i].noise_s; f.noise_read[c] = (float)frames_in[i].noise_o; }
            f.exposure_ms = (float)(frames_in[i].exp_s * 1000.0);
            f.analog_gain = (float)((double)frames_in[i].iso / (double)min_iso);
            f.digital_gain = 1.0f;
            f.timestamp_ns = (int64_t)i * 33000000LL + 1000000000LL;
        }
        gcam84::select::Shot ss;
        ss.white_level = frames_in[0].white; ss.bayer = bayer;
        if (zoom != 1.0) { ss.crop.x0 = cx0; ss.crop.x1 = cx0 + cw; ss.crop.y0 = cy0; ss.crop.y1 = cy0 + ch; }
        gcam84::select::Result sr = gcam84::select::select84(sf, ss, st);
        if (sr.base >= 0 && !sr.merge_frames.empty()) order = sr.merge_frames;
        res.gcam_would_use_sabre = sr.use_sabre;
        if (!sr.use_sabre) {
            char b[200];
            std::snprintf(b, sizeof b, "GCam's SABRE gate fails (%d valid frames < %d): GCam would merge with method %d; merged with "
                          "SABRE anyway", sr.valid_frames, sr.min_valid_frames, sr.merge_method);
            dg_notes += b;
        }
    }
    OrderedFrames ofr(frames_in);   // moves the frames back into frames_in at the end
    ofr.take(order);
    std::vector<RawFrame> &frames = ofr.v;
    for (size_t k = 0; k < frames.size(); ++k)   // crop to the view (zoom: the centre crop; 1x / full2x: only a sensor
        if (cw != frames[k].w || ch != frames[k].h)   // that is not a multiple of 4)
            ofr.crop(k, cx0, cy0, cw, ch, opt.keep_frames);
    res.frame_order = order;
    res.base_index = order[0];
    const int NF = (int)frames.size();
    if (NF < 2) return fail("frame selection left fewer than 2 frames");
    // ------------------------------------------------------------ MergeOptions (MergeRaw caller): a real shot's
    const MergeOptions84 mo = real_merge_options84(SW, SH, true, false, (float)zoom);
    if (LIB.bad) return fail("libgcastartup.so: " + LIB.bad_what);
    res.merge_options = describe84(mo);
    if (mo.method != 1) return fail("MergeOptions merge method " + std::to_string(mo.method) + " is not reproduced (only 1, sabre)");
    if (mo.rect_c_union) return fail("MergeOptions rect-C union (+0x60) is not reproduced");
    if (mo.alignment_override != 0) return fail("MergeOptions alignment override (+0x64) is not reproduced");
    // ------------------------------------------------------------ shot setup
    progress("SABRE 8.4: shot setup", 0.02f);
    const int OS = mode_out_scale(opt.mode);   // output grid scale (2x grid: rects A / B and the merge framebuffer in 2x px)
    Shot84 s = setup_shot84(frames, SW, SH, cx0, cy0, bayer, &mo, OS);
    if (LIB.bad) return fail("libgcastartup.so: " + LIB.bad_what);
    const int W = s.W, H = s.H, GW = s.GW, GH = s.GH, QW = GW / 2, QH = GH / 2;
    const int OW = s.OW, OH = s.OH;   // merge framebuffer = rect A in output pixels
    const int tw = s.layout.tw, th = s.layout.th;
    res.W = W; res.H = H; res.GW = GW; res.GH = GH; res.QW = QW; res.QH = QH; res.OW = OW; res.OH = OH; res.frames = NF;
    res.sensor_w = SW; res.sensor_h = SH; res.crop_x0 = cx0; res.crop_y0 = cy0; res.bayer = bayer;
    // alignment tile size: GCam's SNR curve (auto), or forced 16 / 32 / 64 (the aligner's whole schedule and the final regrid
    // follow from it exactly as GCam's AlignBurst derives them from AlignOptions+0x08; the merge tile stays the MergeOptions one)
    res.align_tile_gcam = s.align_tile;
    if (opt.align_tile == 16 || opt.align_tile == 32 || opt.align_tile == 64) {
        s.align_tile = opt.align_tile;
        dg_notes += "alignment tile size forced to " + std::to_string(opt.align_tile) + " (GCam's curve: " +
                    std::to_string(res.align_tile_gcam) + "); ";
    }
    res.msl = s.msl; res.snr = s.snr; res.align_tile = s.align_tile; res.merge_tile = s.merge_tile;
    for (int i = 0; i < 4; ++i) { res.rectA[i] = s.rectA[i]; res.rectB[i] = s.rectB[i]; res.wb[i] = s.wb[i]; }
    // merge-kernel parameters: GCam's per-shot p0 / p1 / p4 / p5, optionally overridden (only the guide pass reads them)
    {
        static const int kp[4] = {0, 1, 4, 5};
        const float ov[4] = {opt.kern.k_detail, opt.kern.k_denoise, opt.kern.k_stretch, opt.kern.k_shrink};
        for (int i = 0; i < 4; ++i) {
            res.k_gcam[i] = s.p[kp[i]];
            if (ov[i] > 0.0f) s.p[kp[i]] = ov[i];
            res.k_used[i] = s.p[kp[i]];
        }
    }
    // kFilterVarianceScale (green-only, RGB) of the non-REJECTION_ONLY rejection shader, parsed from the shader text in
    // the library ("kFilterVarianceScale = green_only ? <g> : <rgb>;", second occurrence)
    float k_green = 0, k_rgb = 0;
    {
        const char *key = "kFilterVarianceScale = green_only ? ";
        const long long p = LIB.find_text(key, 1);
        char txt[64] = {0};
        if (p >= 0) {
            const size_t at = (size_t)p + std::strlen(key);
            std::memcpy(txt, LIB.data() + at, std::min<size_t>(63, LIB.size() - at));
        }
        if (p < 0 || std::sscanf(txt, "%f : %f", &k_green, &k_rgb) != 2) return fail("kFilterVarianceScale not found in the library");
    }
    gcam84::ResolveTuning rtun;
    if (!gcam84::load_resolve_tuning_mem(LIB.data(), LIB.size(), &rtun)) return fail("cannot read the resolve tuning from the library");
    // ------------------------------------------------------------ robustness values (GCam's, or the tuned ones)
    const RobustnessTuning84 &T = opt.rob;
    const float fr2016 = 2016.0f / (float)GW;
    RobustnessValues84 &RV = res.rob;
    RV.mult_rgb = T.mult_rgb >= 0.0f ? T.mult_rgb : s.p[14];
    RV.mult_green = T.mult_green >= 0.0f ? T.mult_green : s.p[15];
    RV.boost = T.boost >= 0.0f ? T.boost : s.p[16];
    RV.boost_var = T.boost_var >= 0.0f ? T.boost_var : s.p[17];
    RV.motion_factor = T.motion_factor >= 0.0f ? T.motion_factor : s.p[18];
    RV.motion_thresh = fr2016 * RV.motion_factor;
    RV.unb_factor = T.unb_factor >= 0.0f ? T.unb_factor : 0.0001f;
    RV.unb_thresh = fr2016 * RV.unb_factor;
    RV.unb_scale = T.unb_scale >= 0.0f ? T.unb_scale : s.unb_scale;
    RV.unb_offset = T.unb_offset >= 0.0f ? T.unb_offset : s.unb_offset;
    RV.fvs_green = T.fvs_green >= 0.0f ? T.fvs_green : k_green;
    RV.fvs_rgb = T.fvs_rgb >= 0.0f ? T.fvs_rgb : k_rgb;
    RV.green_ratio = T.green_ratio >= 0.0f ? T.green_ratio : 3.0f;
    RV.dilate_bias = T.dilate_bias >= 0.0f ? T.dilate_bias : 0.2f;
    RV.dilate_div = T.dilate_div > 0.0f ? T.dilate_div : 2.0f;
    RV.noise_mult = T.noise_mult >= 0.0f ? T.noise_mult : 1.0f;
    RV.weight_scale = T.wscale_mult >= 0.0f ? s.weight_scale * T.wscale_mult : s.weight_scale;
    res.weight_scale = RV.weight_scale;
    const float inv_div = T.dilate_div > 0.0f ? 1.0f / T.dilate_div : 0.5f;   // GCam: r / 2.0f == r * 0.5f
    // ------------------------------------------------------------ base frame: metadata (+ raw), finishing callback, tags
    {
        RawFrame &b = frames[0];
        res.base.w = b.w; res.base.h = b.h; res.base.white = b.white; res.base.exp_s = b.exp_s; res.base.iso = b.iso;
        res.base.noise_s = b.noise_s; res.base.noise_o = b.noise_o;
        for (int i = 0; i < 4; ++i) res.base.black[i] = b.black[i];
        for (int i = 0; i < 3; ++i) res.base.neutral[i] = b.neutral[i];
        for (int i = 0; i < 2; ++i) for (int j = 0; j < 2; ++j) res.base.cfa[i][j] = b.cfa[i][j];
        if (opt.keep_base_raw) res.base.px = b.px;   // rect A = the whole view
        if (opt.on_selected) opt.on_selected(b, order[0]);
    }
    std::vector<DngTag> dng_tags = opt.dng_tags;
    if (dng_tags.empty() && (size_t)order[0] < files.size()) dng_tags = dng_tags_from_source(files[(size_t)order[0]]);
    // ------------------------------------------------------------ CPU stages: noise LUTs, unblocker, resolve parameters
    std::vector<std::vector<float>> luts((size_t)NF);
    for (int k = 0; k < NF; ++k) {
        luts[(size_t)k] = noise_lut84(s, k);
        if (T.noise_mult >= 0.0f)
            for (float &v : luts[(size_t)k]) v = v * T.noise_mult;
        if (!lut_exact(luts[(size_t)k])) return fail("noise LUT outside the exact texture-filter model");
    }
    std::vector<uint8_t> unb;
    int uw = 0, uh = 0;
    {
        float S4[4], O4[4];
        for (int c = 0; c < 4; ++c) { S4[c] = (float)frames[0].noise_s; O4[c] = (float)frames[0].noise_o; }
        const Unblocker84Params up = unblocker84_params_from_dng((Cfa84)bayer, frames[0].black, frames[0].white, S4, O4, 8,
                                                                 RV.unb_scale, RV.unb_offset);
        if (!opt.alg6) unblocker84(frames[0].px.data(), W, H, W, up, unb, uw, uh);   // alg6: no SABRE robustness at all
        if (opt.unblocker_off) std::fill(unb.begin(), unb.end(), (uint8_t)0);   // NOT Google's: unblocker disabled
    }
    gcam84::ResolveParams rp;
    {
        gcam84::ResolveShot rs;
        rs.bayer = bayer; rs.white_level = s.white; rs.gray_scale = std::max(0x4000 / (s.white + 1), 1); rs.num_frames = NF;
        for (int c = 0; c < 4; ++c) { rs.wb_gains_rggb[c] = s.wb[c]; rs.black_levels_bayer[c] = frames[0].black[c]; }
        rs.snr = s.snr;
        rs.safe_gain = 1.0f;
        if (!gcam84::resolve_params_from_shot(rs, rtun, &rp)) return fail("resolve parameters");
        res.black = (int)std::lround(rp.final_black[1]);
        res.white = rp.white;
    }
    if (LIB.bad) return fail("libgcastartup.so: " + LIB.bad_what);
    LIB.release();   // every value is read: the 99 MB library is not needed any more
    // ------------------------------------------------------------ device buffers
    SbBuf84 b_alu = alloc(alu_blob.raw_bytes());
    if (!b_alu) return fail("out of GPU memory (ALU tables)");
    {
        std::string why;
        if (!alu_blob.inflate_into(b_alu.cpu, b_alu.bytes, &why)) return fail(why);
        res.alu_bytes = alu_blob.raw_bytes();
    }
    const std::vector<float> tgx = tc_table(GW), tgy = tc_table(GH), tqx = tc_table(QW), tqy = tc_table(QH), tox = tc_table(OW),
                             toy = tc_table(OH);
    SbBuf84 b_tgx = alloc(tgx.size() * 4), b_tgy = alloc(tgy.size() * 4), b_tqx = alloc(tqx.size() * 4), b_tqy = alloc(tqy.size() * 4);
    SbBuf84 b_tox = alloc(tox.size() * 4), b_toy = alloc(toy.size() * 4), b_unb = alloc((size_t)std::max(1, uw * uh));
    const size_t gpx = (size_t)GW * GH, qpx = (size_t)QW * QH;
    SbBuf84 b_guide0 = alloc(gpx * 8), b_baseref = alloc(gpx * 8), b_alt = alloc(gpx * 8), b_rej = alloc(gpx), b_accum = alloc(qpx);
    if (!b_tgx || !b_tgy || !b_tqx || !b_tqy || !b_tox || !b_toy || !b_unb || !b_guide0 || !b_baseref || !b_alt || !b_rej || !b_accum)
        return fail("out of GPU memory");
    std::memcpy(b_tgx.cpu, tgx.data(), tgx.size() * 4);
    std::memcpy(b_tgy.cpu, tgy.data(), tgy.size() * 4);
    std::memcpy(b_tqx.cpu, tqx.data(), tqx.size() * 4);
    std::memcpy(b_tqy.cpu, tqy.data(), tqy.size() * 4);
    std::memcpy(b_tox.cpu, tox.data(), tox.size() * 4);
    std::memcpy(b_toy.cpu, toy.data(), toy.size() * 4);
    if (uw * uh > 0) std::memcpy(b_unb.cpu, unb.data(), (size_t)uw * uh);
    std::vector<uint8_t>().swap(unb);
    std::vector<SbBuf84> b_raw((size_t)NF), b_cov((size_t)NF), b_dil((size_t)NF), b_flow((size_t)NF), b_lut((size_t)NF);
    // the frame weight the merge reads: GCam's dilated weight (QW x QH) or, with alg6, Algorithm 6's r at raw resolution
    const int DW = opt.alg6 ? W : QW, DH = opt.alg6 ? H : QH;
    const size_t dpx = (size_t)DW * DH;
    for (int k = 0; k < NF; ++k) {
        b_raw[(size_t)k] = alloc((size_t)W * H * 2);
        b_cov[(size_t)k] = alloc(gpx * 4);
        b_lut[(size_t)k] = alloc(80 * 4);
        if (k > 0) {
            b_dil[(size_t)k] = alloc(dpx);
            b_flow[(size_t)k] = alloc((size_t)tw * th * 8);
        }
        if (!b_raw[(size_t)k] || !b_cov[(size_t)k] || !b_lut[(size_t)k] || (k > 0 && (!b_dil[(size_t)k] || !b_flow[(size_t)k])))
            return fail("out of GPU memory");
        std::memcpy(b_lut[(size_t)k].cpu, luts[(size_t)k].data(), 80 * 4);
        // the frame moves to its device buffer (host-visible: the aligner reads it there)
        std::memcpy(b_raw[(size_t)k].cpu, frames[(size_t)k].px.data(), (size_t)W * H * 2);
        if (!opt.keep_frames) std::vector<uint16_t>().swap(frames[(size_t)k].px);
    }
    const sb84_u8 *alu_c = (const sb84_u8 *)b_alu.cpu;
    // ------------------------------------------------------------ uniforms (sabre84.cpp)
    const float gts[4] = {(float)GW, (float)GH, 1.0f / (float)GW, 1.0f / (float)GH};
    const int swz = bayer == 2 ? 1 : (bayer == 3 ? 2 : (bayer == 4 ? 3 : 0));
    const bool g01swap = bayer == 2 || bayer == 4;
    // frame_border_padded (guide 2.5, rejection / merge 1.5 raw px) from the INPUT size, also in full2x: GCam's full2x run
    // with the 7th size patch (0x2812ba0: s0 / s2 = rect-A size / out_scale; ground truth gcam84_google_sabre/burst12_full2x)
    const float b15[4] = {1.5f / (float)W, 1.5f / (float)H, 1.0f - 1.5f / (float)W, 1.0f - 1.5f / (float)H};
    const float nsb[4] = {9.0f / 10.0f, 1.0f / 2.0f, 0.5f / 10.0f, 0.5f / 2.0f};
    const float L_ = (float)s.flow_stride;
    auto guide_params = [&](int k) {
        Sb84GuideP P;
        std::memset(&P, 0, sizeof P);
        const float b25[4] = {2.5f / (float)W, 2.5f / (float)H, 1.0f - 2.5f / (float)W, 1.0f - 2.5f / (float)H};
        const float *p = s.p;
        const float c1[4] = {1.0f / (p[0] / p[5]), 1.0f / (p[0] * p[4]), p[2], 1.0f / p[0]};
        const float c2[4] = {1.0f / (p[0] * p[1]), 1.0f / p[3], 0, 0};
        const float a = 1.0f / (p[9] - p[8]), bb = 1.0f / (p[13] - p[12]);
        const float rgf[4] = {a * -p[8], a, (1.0f / (p[11] - p[10])) * -p[10], 1.0f / (p[11] - p[10])};
        for (int i = 0; i < 4; ++i) {
            P.ts[i] = gts[i]; P.gains[i] = s.gains[(size_t)k][(size_t)i]; P.blt[i] = s.blt[(size_t)k][(size_t)i];
            P.border[i] = b25[i]; P.nsb[i] = nsb[i]; P.cov1[i] = c1[i]; P.cov2[i] = c2[i]; P.cov_rg_f[i] = rgf[i];
        }
        P.cov_b_f[0] = bb * -p[12];
        P.cov_b_f[1] = bb;
        P.clip = s.clip[(size_t)k];
        P.force_rgb = s.force_rgb ? 1.0f : 0.0f;
        P.green_ratio = RV.green_ratio;
        P.W = W; P.H = H; P.GW = GW; P.GH = GH;
        P.swz = swz;
        P.g01swap = g01swap ? 1 : 0;
        return P;
    };
    auto fso_of = [&](int k, float *fso) {
        fso[0] = (float)GW / (L_ * (float)tw);
        fso[1] = (float)GH / (L_ * (float)th);
        fso[2] = (float)s.jx[(size_t)k] * (1.0f / (float)GW);
        fso[3] = (float)s.jy[(size_t)k] * (1.0f / (float)GH);
        if (opt.align88_grid) fso[2] = fso[3] = 0.0f;   // 88759c3's tile grid has no per-frame offset
    };
    // the pre-alignment model of frame k as the kernels' per-pixel displacement in texture units (u = (q + 0.5) / GW):
    // d_u = (m0 - 1) u + m1 (GH / GW) v + (m2 - 0.5 (m0 - 1) - 0.5 m1) / GW, d_v likewise; false = GCam's exact path
    auto pre_of = [&](int k, float *pre) -> bool {
        if (!opt.prealign || k <= 0 || (size_t)k >= res.prealign.size() || !res.prealign[(size_t)k].on) return false;
        const double *M = res.prealign[(size_t)k].m, gw = GW, gh = GH;
        pre[0] = (float)(M[0] - 1.0);
        pre[1] = (float)(M[1] * gh / gw);
        pre[2] = (float)((M[2] - 0.5 * (M[0] - 1.0) - 0.5 * M[1]) / gw);
        pre[3] = (float)(M[3] * gw / gh);
        pre[4] = (float)(M[4] - 1.0);
        pre[5] = (float)((M[5] - 0.5 * M[3] - 0.5 * (M[4] - 1.0)) / gh);
        return true;
    };
    auto reject_params = [&](int k) {
        Sb84RejectP R;
        std::memset(&R, 0, sizeof R);
        R.pre_on = pre_of(k, R.pre) ? 1 : 0;
        for (int i = 0; i < 4; ++i) { R.ts[i] = gts[i]; R.nsb[i] = nsb[i]; R.border[i] = b15[i]; }
        fso_of(k, R.fso);
        R.unb_scale[0] = R.unb_scale[1] = 1.0f;
        R.unb_thresh = RV.unb_thresh;
        R.boost = RV.boost; R.boost_var = RV.boost_var; R.motion_thresh = RV.motion_thresh;
        R.cdm[0] = RV.mult_rgb; R.cdm[1] = RV.mult_green;
        R.k_green = RV.fvs_green; R.k_rgb = RV.fvs_rgb;
        R.W = W; R.H = H; R.GW = GW; R.GH = GH; R.tw = tw; R.th = th; R.uw = uw; R.uh = uh;
        return R;
    };
    Sb84BaseRefP BP;
    std::memset(&BP, 0, sizeof BP);
    for (int i = 0; i < 4; ++i) BP.ts[i] = gts[i];
    BP.GW = GW; BP.GH = GH;
    Sb84DilateP DP;
    std::memset(&DP, 0, sizeof DP);
    for (int i = 0; i < 4; ++i) DP.ts[i] = gts[i];
    DP.bias = RV.dilate_bias; DP.inv_div = inv_div; DP.GW = GW; DP.GH = GH; DP.QW = QW; DP.QH = QH;
    Sb84AccumP AP;
    AP.scale = RV.weight_scale; AP.QW = DW; AP.QH = DH;   // QW / QH of the accumulate's DILATED-weight fetch
    // ------------------------------------------------------------ Algorithm 6 (NOT Google's): reference guide + noise curves
    alg6_84::Robustness alg6r;
    std::vector<float> a6_tcx, a6_tcy;
    if (opt.alg6) {
        progress("Algorithm 6 robustness: noise curves", 0.05f);
        const auto t0 = std::chrono::steady_clock::now();
        alg6_84::Shot sh;
        sh.W = W; sh.H = H; sh.swz = swz; sh.tw = tw; sh.th = th;
        sh.noise_s = (float)frames[0].noise_s; sh.noise_o = (float)frames[0].noise_o;
        for (int c = 0; c < 4; ++c) sh.wb[c] = s.wb[c];
        std::string why;
        if (!alg6r.begin(sh, opt.alg6_prm, (const uint16_t *)b_raw[0].cpu, s.gains[0].data(), s.blt[0].data(), &why)) return fail(why);
        a6_tcx = tc_table(W);
        a6_tcy = tc_table(H);
        res.alg6 = true;
        res.alg6_frames.assign((size_t)NF, alg6_84::FrameStats());
        res.alg6_seconds += std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    }
    // ------------------------------------------------------------ guide 0 + base reference filter (GPU)
    progress("SABRE 8.4: guides", 0.05f);
    dev.guide(guide_params(0), b_alu, b_raw[0], b_lut[0], b_tgx, b_tgy, b_guide0, b_cov[0]);
    dev.baseref(BP, b_alu, b_guide0, b_tgx, b_tgy, b_baseref);
    dev.commit();
    // ------------------------------------------------------------ alignment of every alternate frame (CPU workers)
    gcam84::AlignParams prm;
    prm.tile_size = s.align_tile; prm.flow_stride = s.flow_stride; prm.white_level = s.white;
    prm.out_w = tw; prm.out_h = th; prm.out_x0 = 0; prm.out_y0 = 0;
    std::vector<gcam84::RawFrame> araw((size_t)NF);
    for (int i = 0; i < NF; ++i) {
        gcam84::RawFrame &r = araw[(size_t)i];
        r.data = (const uint16_t *)b_raw[(size_t)i].cpu; r.width = W; r.height = H; r.stride = W;
        r.x0 = -2 * s.layout.ox; r.y0 = -2 * s.layout.oy;   // raw buffer min GCam hands to AlignBurst
        for (int c = 0; c < 4; ++c) r.black[c] = frames[(size_t)i].black[c];
        r.gain = s.X[0] / s.X[(size_t)i];
        r.grid_offset_x = s.jx[(size_t)i]; r.grid_offset_y = s.jy[(size_t)i];
    }
    gcam84::BasePyramid bp;
    try {
        if (!opt.align88_grid) bp = gcam84::build_base(araw[0], prm);   // align88_grid: GCam's aligner never runs
    } catch (const std::exception &e) {
        return fail(std::string("alignment (base pyramid): ") + e.what());
    } catch (...) {
        return fail("alignment (base pyramid) failed");
    }
    struct AlignOut { std::vector<uint16_t> tex; std::string err; bool done = false; PrealignModel84 pre; };
    std::vector<AlignOut> aout((size_t)NF);
    res.prealign.assign(opt.prealign ? (size_t)NF : 0, PrealignModel84());
    const int g_x0 = araw[0].x0 / 2, g_y0 = araw[0].y0 / 2;   // absolute gray coordinate of guide pixel (0, 0)
    // ---- "Alignment from 88759c3" (NOT Google's; EngineOptions::align88): the old app's aligner on the same frames.
    // l88_cx / l88_cy: for every flow texel, the centre (guide px) of the guide pixels whose merge / rejection fetch reads
    // it (NEAREST of tc * flow_scale_offset.xy + .zw, as the passes do), so 88759c3's vector is applied where it belongs.
    std::unique_ptr<hhsr88::L88Aligner> l88;
    std::mutex l88_mu;
    std::vector<std::vector<float>> l88_cx((size_t)NF), l88_cy((size_t)NF);
    if (opt.align88) {
        hhsr88::L88Shot sh;
        sh.W = W; sh.H = H;
        static const int kPat[4][4] = {{0, 1, 1, 2}, {2, 1, 1, 0}, {1, 0, 2, 1}, {1, 2, 0, 1}};   // RGGB BGGR GRBG GBRG
        const int *pp = kPat[std::max(1, std::min(4, (int)bayer)) - 1];
        float bsum[3] = {0, 0, 0};
        int bn[3] = {0, 0, 0};
        for (int i = 0; i < 4; ++i) {
            sh.cfa[i / 2][i % 2] = pp[i];
            bsum[pp[i]] += (float)frames[0].black[i];
            ++bn[pp[i]];
        }
        for (int c = 0; c < 3; ++c) {
            sh.black_rgb[c] = bn[c] ? bsum[c] / (float)bn[c] : 0.f;
            sh.wb_rgb[c] = (float)(1.0 / frames[0].neutral[c]);
        }
        sh.white = (float)frames[0].white;
        l88.reset(new hhsr88::L88Aligner());
        std::string why;
        progress("SABRE 8.4: aligning (88759c3) reference", 0.05f);
        if (!l88->set_reference(sh, (const uint16_t *)b_raw[0].cpu, W, &why)) return fail(why);
        const float fsx = (float)GW / (float)(s.flow_stride * tw), fsy = (float)GH / (float)(s.flow_stride * th);
        auto centres = [](int n, int G, float fs, int j, std::vector<float> &out) {
            std::vector<double> sum((size_t)n, 0.0);
            std::vector<int> cnt((size_t)n, 0);
            for (int x = 0; x < G; ++x) {
                const float u = ((float)x + 0.5f) / (float)G * fs + (float)j / (float)G;
                const int t = (int)std::floor(u * (float)n);
                if (t >= 0 && t < n) { sum[(size_t)t] += x; ++cnt[(size_t)t]; }
            }
            out.assign((size_t)n, -1.f);
            for (int t = 0; t < n; ++t)
                if (cnt[(size_t)t]) out[(size_t)t] = (float)(sum[(size_t)t] / cnt[(size_t)t]);
        };
        for (int k = 1; k < NF; ++k) {
            centres(tw, GW, fsx, s.jx[(size_t)k], l88_cx[(size_t)k]);
            centres(th, GH, fsy, s.jy[(size_t)k], l88_cy[(size_t)k]);
        }
    }
    // align88_grid: the flow texture (tw x th RGBA16F, GCam's ConvertAlignment layout) straight from 88759c3's raw tile
    // field. Texel (tx, ty) covers guide px [S tx, S tx + S) (flow_scale_offset without jitter) = raw px [2 S tx, ...):
    // the 88759c3 tile holding that texel's centre. xy = the vector in texture units (raw px / W, / H), z = the 3x3
    // range (max - min per axis, then the length) of the raw field around it; exported to fp16 toward zero as
    // ConvertAlignment does. No median: the vectors are used as 88759c3 (and rob84s) use them.
    auto l88_grid_texture = [&](const hhsr88::L88Aligner &A) {
        std::vector<uint16_t> t((size_t)tw * th * 4, 0);
        const int ts = std::max(1, A.tile_size()), S = s.flow_stride;
        auto tile_of = [&](int texel) { return (int)std::floor(((float)(2 * S * texel) + (float)S) / (float)ts); };
        const float iw = 1.0f / (float)W, ih = 1.0f / (float)H;
        for (int ty = 0; ty < th; ++ty)
            for (int tx = 0; tx < tw; ++tx) {
                const int X = std::max(0, std::min(A.tiles_x() - 1, tile_of(tx)));
                const int Y = std::max(0, std::min(A.tiles_y() - 1, tile_of(ty)));
                float lox = 1e30f, hix = -1e30f, loy = 1e30f, hiy = -1e30f, cx = 0.f, cy = 0.f;
                for (int a = -1; a <= 1; ++a)
                    for (int b = -1; b <= 1; ++b) {
                        float dx, dy;
                        A.tile_vector(X + b, Y + a, dx, dy);   // clamped to the field
                        const float ux = dx * iw, uy = dy * ih;
                        lox = std::min(lox, ux); hix = std::max(hix, ux);
                        loy = std::min(loy, uy); hiy = std::max(hiy, uy);
                        if (a == 0 && b == 0) { cx = ux; cy = uy; }
                    }
                const float ex = hix - lox, ey = hiy - loy;
                uint16_t *o = &t[((size_t)ty * tw + tx) * 4];
                o[0] = (uint16_t)sb84_f2h(cx, true);
                o[1] = (uint16_t)sb84_f2h(cy, true);
                o[2] = (uint16_t)sb84_f2h(std::sqrt(ex * ex + ey * ey), true);
                o[3] = 0;
            }
        return t;
    };
    std::mutex amu;
    std::condition_variable acv;
    std::atomic<int> anext{1};
    int l88_started = 0;   // align88: frames the old aligner has started (guarded by amu; drives the progress line)
    int l88_shown = 0;     // align88: the count last reported (main thread only)
    {
        const unsigned hw = std::max(1u, std::thread::hardware_concurrency());
        const int nthreads = std::max(1, std::min(NF - 1, opt.align_threads > 0 ? opt.align_threads : (int)std::min(hw, 4u)));
        for (int t = 0; t < nthreads; ++t)
            align_threads.emplace_back([&] {
                for (int k; !align_stop && (k = anext.fetch_add(1)) < NF;) {
                    std::vector<uint16_t> tex;
                    std::string err;
                    PrealignModel84 pm;
                    try {
                      if (opt.align88_grid) {   // NOT Google's: 88759c3's tile field is the flow texture, 1:1
                        std::lock_guard<std::mutex> lk88(l88_mu);   // the old aligner is run one frame at a time
                        {
                            std::lock_guard<std::mutex> lk(amu);
                            ++l88_started;
                        }
                        acv.notify_all();
                        std::string why88;
                        const float eg = (s.X[(size_t)k] > 0.0f) ? s.X[0] / s.X[(size_t)k] : 1.0f;   // 88759c3's exposure match
                        if (!l88->align((const uint16_t *)b_raw[(size_t)k].cpu, W, &why88, eg)) throw std::runtime_error(why88);
                        tex = l88_grid_texture(*l88);
                      } else {
                        gcam84::Flow f = gcam84::align_frame(bp, araw[(size_t)k], prm);
                        if (opt.align88) {   // NOT Google's: 88759c3's displacement at each texel's fetch centre
                            std::lock_guard<std::mutex> lk88(l88_mu);   // the old aligner is run one frame at a time
                            {
                                std::lock_guard<std::mutex> lk(amu);
                                ++l88_started;
                            }
                            acv.notify_all();
                            std::string why88;
                            if (!l88->align((const uint16_t *)b_raw[(size_t)k].cpu, W, &why88)) throw std::runtime_error(why88);
                            gcam84::TileField &F = f.field;
                            const std::vector<float> &cx = l88_cx[(size_t)k], &cy = l88_cy[(size_t)k];
                            for (int ty = F.y0; ty < F.y0 + F.h; ++ty)
                                for (int tx = F.x0; tx < F.x0 + F.w; ++tx) {
                                    const float gx = (tx >= 0 && tx < (int)cx.size()) ? cx[(size_t)tx] : -1.f;
                                    const float gy = (ty >= 0 && ty < (int)cy.size()) ? cy[(size_t)ty] : -1.f;
                                    if (gx < 0.f || gy < 0.f) continue;   // a texel no pixel fetches: keep GCam's value
                                    float dx = 0.f, dy = 0.f;
                                    l88->displacement(2.f * gx + 1.f, 2.f * gy + 1.f, dx, dy);   // guide px -> raw px
                                    F.at(0, tx, ty) = 0.5f * dx;   // raw px -> gray px
                                    F.at(1, tx, ty) = 0.5f * dy;
                                }
                        }
                        if (opt.prealign && !opt.align88) {   // NOT Google's: similarity from GCam's tile flow, then the residual alignment
                            pm = fit_similarity84(f, prm, s.jx[(size_t)k], s.jy[(size_t)k], g_x0, g_y0, GW, GH, opt.prealign_affine,
                                                  opt.prealign_thr_cap);
                            if (pm.on) {
                                const double *M = pm.m, gx = g_x0, gy = g_y0;   // view guide px -> absolute gray px
                                const double w[6] = {M[0], M[1], M[2] + gx - (M[0] * gx + M[1] * gy),
                                                     M[3], M[4], M[5] + gy - (M[3] * gx + M[4] * gy)};
                                f = gcam84::align_frame(bp, araw[(size_t)k], prm, w);
                            }
                        }
                        if (opt.flow_hook) opt.flow_hook(k, f);   // GCam's alignment-corruption hook (cpu/stress84.h) when set
                        tex = gcam84::to_flow_texture(f, 1.0f / (float)GW, 1.0f / (float)GH, true);
                        if (pm.on && opt.prealign_keep_prior) {
                            // GCam's motion prior / unblocker gate (plane 2: the 3x3 range of the median flow) from the
                            // TOTAL flow (residual + the model at each tile's window centre), so robustness decides as
                            // GCam would on this frame; only the geometry of the fetches changes
                            gcam84::Flow ft = f;
                            gcam84::TileField &F = ft.field;
                            const int S = prm.flow_stride, cap = prm.tile_size, tl = std::min(2 * S, cap), sh = (cap - tl) / 2;
                            const double half = (tl - 1) * 0.5;
                            for (int ty = F.y0; ty < F.y0 + F.h; ++ty)
                                for (int tx = F.x0; tx < F.x0 + F.w; ++tx) {
                                    const double X = (double)(S * tx - (s.jx[(size_t)k] - sh)) + half - g_x0;
                                    const double Y = (double)(S * ty - (s.jy[(size_t)k] - sh)) + half - g_y0;
                                    F.at(0, tx, ty) += (float)(pm.m[0] * X + pm.m[1] * Y + pm.m[2] - X);
                                    F.at(1, tx, ty) += (float)(pm.m[3] * X + pm.m[4] * Y + pm.m[5] - Y);
                                }
                            const std::vector<uint16_t> tt = gcam84::to_flow_texture(ft, 1.0f / (float)GW, 1.0f / (float)GH, true);
                            for (size_t i = 2; i < tex.size() && i < tt.size(); i += 4) tex[i] = tt[i];
                        }
                      }   // align88_grid
                    } catch (const std::exception &e) {
                        err = std::string("alignment: ") + e.what();
                    } catch (...) {
                        err = "alignment failed";
                    }
                    {
                        std::lock_guard<std::mutex> lk(amu);
                        aout[(size_t)k].tex.swap(tex);
                        aout[(size_t)k].err = err;
                        aout[(size_t)k].pre = pm;
                        aout[(size_t)k].done = true;
                    }
                    acv.notify_all();
                }
            });
    }
    // ------------------------------------------------------------ per-frame robustness (GPU)
    const int VS = opt.verify_stride;
    auto vcheck = [&](const char *what, int k, long long idx, uint32_t gpu, uint32_t cpu) {
        ++res.verify_checked;
        if (gpu == cpu) return;
        if (res.verify_mismatch++ == 0)
            res.verify_first = std::string(what) + " frame " + std::to_string(k) + " texel " + std::to_string(idx) + ": GPU " +
                               std::to_string(gpu) + " CPU " + std::to_string(cpu);
    };
    std::vector<uint8_t> accum_ref(VS > 0 ? qpx : 0, 0);   // the self-check's own accumulated mask (sampled texels)
    auto verify_frame = [&](int k) {   // guide k (+ base reference filter for k = 0), rejection, dilate, accumulate of frame k
        if (VS <= 0) return;
        const Sb84GuideP G = guide_params(k);
        const sb84_u16 *gk = (const sb84_u16 *)(k == 0 ? b_guide0.cpu : b_alt.cpu);
        for (long long i = (k * 131) % VS; i < (long long)gpx; i += VS) {
            const int x = (int)(i % GW), y = (int)(i / GW);
            sb84_u32 g4[4], cc = 0;
            sb84_guide_pixel(alu_c, G, (const sb84_u16 *)b_raw[(size_t)k].cpu, (const float *)b_lut[(size_t)k].cpu, tgx[(size_t)x],
                             tgy[(size_t)y], g4, cc);
            for (int c = 0; c < 4; ++c) vcheck("guide", k, i, gk[i * 4 + c], g4[c]);
            vcheck("covariance", k, i, ((const uint32_t *)b_cov[(size_t)k].cpu)[i], cc);
            if (k == 0) {
                sb84_u32 o4[4];
                sb84_baseref_pixel(alu_c, BP, gk, tgx[(size_t)x], tgy[(size_t)y], o4);
                for (int c = 0; c < 4; ++c) vcheck("base reference", 0, i, ((const sb84_u16 *)b_baseref.cpu)[i * 4 + c], o4[c]);
            } else if (T.enabled && !opt.alg6) {
                const Sb84RejectP R = reject_params(k);
                vcheck("rejection", k, i, ((const uint8_t *)b_rej.cpu)[i],
                       sb84_reject_pixel(alu_c, R, (const sb84_u16 *)b_baseref.cpu, gk, (const sb84_u16 *)b_flow[(size_t)k].cpu,
                                         (const sb84_u8 *)b_unb.cpu, (const float *)b_lut[(size_t)k].cpu, tgx[(size_t)x], tgy[(size_t)y]));
            }
        }
        if (k == 0 || opt.alg6) return;   // alg6: no dilate pass; its accumulate runs on the CPU (the same per-pixel code)
        for (long long i = (k * 37) % VS; i < (long long)qpx; i += VS) {
            const int x = (int)(i % QW), y = (int)(i / QW);
            vcheck("dilate", k, i, ((const uint8_t *)b_dil[(size_t)k].cpu)[i],
                   sb84_dilate_pixel(alu_c, DP, (const sb84_u8 *)b_rej.cpu, tqx[(size_t)x], tqy[(size_t)y]));
        }
        // accumulated mask: the sampled texels replayed frame by frame from the GPU's dilated weights
        for (long long i = 17 % VS; i < (long long)qpx; i += VS) {
            const int x = (int)(i % QW), y = (int)(i / QW);
            accum_ref[(size_t)i] = (uint8_t)sb84_accum_pixel(alu_c, AP, (const sb84_u8 *)b_dil[(size_t)k].cpu, tqx[(size_t)x],
                                                             tqy[(size_t)y], accum_ref[(size_t)i]);
            vcheck("accumulated mask", k, i, ((const uint8_t *)b_accum.cpu)[i], accum_ref[(size_t)i]);
        }
    };
    const bool want_masks = opt.save_masks || (bool)opt.on_mask;
    auto mask_name = [&](const std::string &suffix) { return opt.mask_dir + "/" + opt.mask_tag + "_gcam84emu_" + suffix; };
    {
        std::string why;
        if (!dev.wait(&why)) return fail("GPU: " + why);
    }
    verify_frame(0);
    for (int k = 1; k < NF; ++k) {
        progress("SABRE 8.4: frame " + std::to_string(k), 0.06f + 0.5f * (float)(k - 1) / (float)(NF - 1));
        {   // the frame's flow from the alignment workers
            std::unique_lock<std::mutex> lk(amu);
            if (opt.align88) {   // the old aligner runs one frame at a time: say which, so the UI never looks frozen
                bool waiting = true;   // re-show the line once when this frame has to wait ("frame k" replaced it)
                while (!aout[(size_t)k].done) {
                    if (l88_started != l88_shown || waiting) {
                        waiting = false;
                        l88_shown = l88_started;
                        if (l88_shown > 0) {
                            lk.unlock();
                            progress("SABRE 8.4: aligning (88759c3) frame " + std::to_string(l88_shown) + "/" + std::to_string(NF - 1),
                                     0.06f + 0.5f * (float)(l88_shown - 1) / (float)(NF - 1));
                            lk.lock();
                        }
                        continue;
                    }
                    acv.wait(lk);
                }
            } else {
                acv.wait(lk, [&] { return aout[(size_t)k].done; });
            }
            if (!aout[(size_t)k].err.empty()) { const std::string e = aout[(size_t)k].err; lk.unlock(); return fail(e); }
            if (opt.prealign) res.prealign[(size_t)k] = aout[(size_t)k].pre;
        }
        std::vector<uint16_t> fl;
        fl.swap(aout[(size_t)k].tex);
        if (fl.size() != (size_t)tw * th * 4) return fail("alignment output size");
        if (opt.on_flow) opt.on_flow(k, fl.data(), fl.size());
        std::memcpy(b_flow[(size_t)k].cpu, fl.data(), fl.size() * 2);
        dev.guide(guide_params(k), b_alu, b_raw[(size_t)k], b_lut[(size_t)k], b_tgx, b_tgy, b_alt, b_cov[(size_t)k]);
        if (opt.alg6) {   // NOT Google's: Algorithm 6 on the CPU (the guide pass above still makes the kernel covariance)
            dev.commit();
            const auto t0 = std::chrono::steady_clock::now();
            alg6_84::FrameIn fi;
            fi.raw = (const uint16_t *)b_raw[(size_t)k].cpu;
            for (int c = 0; c < 4; ++c) { fi.gains[c] = s.gains[(size_t)k][(size_t)c]; fi.blt[c] = s.blt[(size_t)k][(size_t)c]; }
            fi.flow = (const uint16_t *)b_flow[(size_t)k].cpu;
            fso_of(k, fi.fso);
            fi.pre_on = pre_of(k, fi.pre);
            fi.tcx = a6_tcx.data(); fi.tcy = a6_tcy.data();
            std::string why6;
            if (!alg6r.frame(fi, (uint8_t *)b_dil[(size_t)k].cpu, &res.alg6_frames[(size_t)k], &why6)) return fail(why6);
            std::string why;
            if (!dev.wait(&why)) return fail("GPU: " + why);   // the guide pass (b_alt / b_cov) before the next frame
            // GCam's accumulate pass (the same per-pixel code), here on the CPU: its dispatch is sized by the weight's QW
            uint8_t *acc = (uint8_t *)b_accum.cpu;
            const sb84_u8 *dl = (const sb84_u8 *)b_dil[(size_t)k].cpu;
            for (int y = 0; y < QH; ++y)
                for (int x = 0; x < QW; ++x) {
                    const size_t i = (size_t)y * QW + x;
                    acc[i] = (uint8_t)sb84_accum_pixel(alu_c, AP, dl, tqx[(size_t)x], tqy[(size_t)y], acc[i]);
                }
            res.alg6_seconds += std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        } else {
            if (T.enabled) dev.reject(reject_params(k), b_alu, b_baseref, b_alt, b_flow[(size_t)k], b_unb, b_lut[(size_t)k], b_tgx, b_tgy, b_rej);
            else std::memset(b_rej.cpu, 0, gpx);   // robustness off: rejection 0 everywhere (nothing on the GPU reads it yet)
            dev.dilate(DP, b_alu, b_rej, b_tqx, b_tqy, b_dil[(size_t)k]);
            dev.accum(AP, b_alu, b_dil[(size_t)k], b_tqx, b_tqy, b_accum);
            dev.commit();
            std::string why;
            if (!dev.wait(&why)) return fail("GPU: " + why);   // rej / alt are reused by the next frame
        }
        verify_frame(k);
        if (want_masks) {
            const uint8_t *rj = (const uint8_t *)b_rej.cpu, *dl = (const uint8_t *)b_dil[(size_t)k].cpu;
            if (opt.on_mask) {
                if (!opt.alg6) opt.on_mask("rej", k, rj, GW, GH);
                opt.on_mask("dil", k, dl, DW, DH);
            }
            if (opt.save_masks && !opt.masks_accum_only) {   // post84.py: u8(255 - rejection), u8(dilated)
                std::vector<uint8_t> w(gpx);
                for (size_t i = 0; i < gpx; ++i) w[i] = (uint8_t)(255 - rj[i]);
                const std::string a = mask_name("frame" + std::to_string(k) + "_rejection_weight.png");
                const std::string b = mask_name("frame" + std::to_string(k) + "_dilated_weight.png");
                if (!opt.alg6 && write_png_gray8(a, w.data(), GW, GH)) res.mask_files.push_back(a);
                if (write_png_gray8(b, dl, DW, DH)) res.mask_files.push_back(b);   // alg6: r (raw resolution)
            }
        }
    }
    join_align();
    bp = gcam84::BasePyramid();   // the aligner's base pyramid is not needed any more
    if (l88) {   // align88: the old aligner's reference grey / pyramid and (iOS) its GPU buffers, before the merge
        l88->release();
        l88.reset();
    }
    std::vector<AlignOut>().swap(aout);
    if (opt.on_mask) opt.on_mask("accum", NF - 1, (const uint8_t *)b_accum.cpu, QW, QH);
    {   // post84.py: frac = a / 255 * weight_scale / (N - 1) in float32, u8(rint(clip(frac) * 255))
        const uint8_t *a = (const uint8_t *)b_accum.cpu;
        std::vector<uint8_t> m(qpx);
        double fsum = 0.0;
        for (size_t i = 0; i < qpx; ++i) {
            const float f = (((float)a[i] / 255.0f) * RV.weight_scale) / (float)(NF - 1);
            const float fc = std::min(1.0f, std::max(0.0f, f));
            fsum += fc;
            m[i] = u8r(fc * 255.0f);
        }
        res.accum_mean_fraction = qpx ? fsum / (double)qpx : 0.0;
        if (opt.save_masks) {
            const std::string f = mask_name("fraction_of_frames_merged.png");
            if (write_png_gray8(f, m.data(), QW, QH)) res.mask_files.push_back(f);
        }
    }
    // ------------------------------------------------------------ merge + normalise (bands) + resolve + outputs
    std::vector<Sb84MergeP> MP((size_t)NF);
    for (int k = 0; k < NF; ++k) {
        Sb84MergeP &P = MP[(size_t)k];
        std::memset(&P, 0, sizeof P);
        for (int i = 0; i < 4; ++i) { P.ts[i] = gts[i]; P.gains[i] = s.gains[(size_t)k][(size_t)i]; P.blt[i] = s.blt[(size_t)k][(size_t)i]; P.border[i] = b15[i]; }
        fso_of(k, P.fso);
        P.cov_rg[0] = s.p[8]; P.cov_rg[1] = s.p[9] - s.p[8]; P.cov_rg[2] = s.p[10]; P.cov_rg[3] = s.p[11] - s.p[10];
        P.cov_b[0] = s.p[12]; P.cov_b[1] = s.p[13] - s.p[12];
        P.frame_w = k ? 1.0f : 0.0f;
        P.pre_on = pre_of(k, P.pre) ? 1 : 0;
        P.W = W; P.H = H; P.GW = GW; P.GH = GH; P.QW = k ? DW : QW; P.QH = k ? DH : QH; P.tw = tw; P.th = th;   // QW: dil fetch
        P.type_off_x = (bayer == 1 || bayer == 4) ? 1 : 0;
        P.type_off_y = (bayer == 1 || bayer == 3) ? 1 : 0;
        P.OW = OW;
        P.is_base = k == 0 ? 1 : 0;
    }
    Sb84NormP NP;
    std::memset(&NP, 0, sizeof NP);
    NP.a_scale = RV.weight_scale / (float)NF;
    NP.a_bias = 1.0f / (float)NF;
    NP.OW = OW; NP.QW = QW; NP.QH = QH;
    if (opt.on_debug) {
        DebugView84 v;
        v.NF = NF; v.W = W; v.H = H; v.GW = GW; v.GH = GH; v.QW = QW; v.QH = QH; v.OW = OW; v.OH = OH;
        v.alu = alu_c;
        for (int k = 0; k < NF; ++k) {
            v.raw.push_back((const uint16_t *)b_raw[(size_t)k].cpu);
            v.flow.push_back(k ? (const uint16_t *)b_flow[(size_t)k].cpu : nullptr);
            v.cov.push_back((const uint32_t *)b_cov[(size_t)k].cpu);
            v.dil.push_back(k ? (const uint8_t *)b_dil[(size_t)k].cpu : nullptr);
        }
        v.accum = (const uint8_t *)b_accum.cpu;
        v.tox = tox.data(); v.toy = toy.data();
        v.mp = MP;
        v.np = NP;
        opt.on_debug(v);
    }
    // the guides are not needed by the merge: freed before its band buffers are allocated
    alg6r.release();
    for (SbBuf84 *b : {&b_guide0, &b_baseref, &b_alt, &b_rej, &b_unb}) {
        for (auto it = owned.begin(); it != owned.end(); ++it)
            if (it->handle == b->handle && it->cpu == b->cpu) { owned.erase(it); break; }
        dg_total -= b->bytes;
        dev.release(*b);
    }
    const int BR = std::max(16, std::min(opt.band_rows, OH));
    // ---- Wronski merge (EngineOptions::wronski): kernel covariance of every frame, then the bands below
    std::unique_ptr<wr84::Device84> wdev;
    wr84::Setup wsu;
    std::vector<SbBuf84> b_wcov;
    SbBuf84 b_wnd;
    if (opt.wronski) {
        progress("Wronski merge: kernels", 0.58f);
        wr84::ShotIn wi;
        wi.W = W; wi.H = H; wi.OW = OW; wi.OH = OH; wi.scale = OS; wi.bayer = bayer; wi.tw = tw; wi.th = th; wi.QW = QW; wi.QH = QH;
        wi.noise_s = (float)res.base.noise_s; wi.noise_o = (float)res.base.noise_o;
        for (int i = 0; i < 4; ++i) wi.site[i] = s.site[i];
        for (int k = 0; k < NF; ++k) {
            std::array<float, 4> g, bl, f;
            std::array<float, 6> pr;
            for (int i = 0; i < 4; ++i) { g[(size_t)i] = MP[(size_t)k].gains[i]; bl[(size_t)i] = MP[(size_t)k].blt[i]; f[(size_t)i] = MP[(size_t)k].fso[i]; }
            for (int i = 0; i < 6; ++i) pr[(size_t)i] = MP[(size_t)k].pre[i];
            wi.gains.push_back(g); wi.blt.push_back(bl); wi.fso.push_back(f); wi.pre.push_back(pr);
            wi.pre_on.push_back(MP[(size_t)k].pre_on);
        }
        wi.a_scale = NP.a_scale; wi.a_bias = NP.a_bias;
        std::string why;
        if (!wr84::make_setup(wi, opt.wronski_prm, (const uint16_t *)b_raw[0].cpu, wsu, &why)) return fail(why);
        for (int k = 1; k < NF && opt.alg6; ++k) {   // the frame weight it fetches: Algorithm 6's r (raw resolution)
            wsu.merge[(size_t)k].QW = DW;
            wsu.merge[(size_t)k].QH = DH;
        }
        res.wronski = true;
        res.wronski_d = wsu.d;
        if (opt.wronski_device) wdev = opt.wronski_device(&why);
        if (!wdev) {
            if (opt.wronski_device) dg_notes += "Wronski merge: no GPU device (" + why.substr(0, 200) + "), ran on the CPU; ";
            wdev = wr84::make_cpu_device();
        }
        res.wronski_device = wdev->name();
        // SABRE's kernel covariance textures feed only its merge: released for the Wronski covariance
        for (int k = 0; k < NF; ++k) {
            SbBuf84 &b = b_cov[(size_t)k];
            for (auto it = owned.begin(); it != owned.end(); ++it)
                if (it->handle == b.handle && it->cpu == b.cpu) { owned.erase(it); break; }
            dg_total -= b.bytes;
            dev.release(b);
        }
        for (int k = 0; k < NF; ++k) {
            b_wcov.push_back(alloc(wr84::cov_bytes(W, H)));
            if (!b_wcov.back()) return fail("out of GPU memory (Wronski kernel covariance)");
            wdev->cov(wsu.cov[(size_t)k], b_raw[(size_t)k], b_wcov.back());
        }
        wdev->commit();
        if (!wdev->wait(&why)) return fail("Wronski merge (kernel covariance): " + why);
        if (VS > 0)   // self-check: sampled covariance entries on the CPU
            for (int k = 0; k < NF; ++k)
                for (long long i = (k * 53) % VS; i < (long long)GW * GH; i += VS) {
                    float c3[3];
                    wr84_cov_pixel((const sb84_u16 *)b_raw[(size_t)k].cpu, wsu.cov[(size_t)k], (int)(i / GW), (int)(i % GW), c3);
                    for (int c = 0; c < 3; ++c) {
                        ++res.wronski_checked;
                        if (std::memcmp(&c3[c], (const float *)b_wcov[(size_t)k].cpu + i * 3 + c, 4) != 0) ++res.wronski_mismatch;
                    }
                }
        b_wnd = alloc(wr84::nd_bytes(OW, BR));
        if (!b_wnd) return fail("out of GPU memory (Wronski merge band)");
    }
    SbBuf84 b_acc = opt.wronski ? SbBuf84() : alloc((size_t)OW * BR * 12), b_norm = alloc((size_t)OW * BR * 8);
    if ((!opt.wronski && !b_acc) || !b_norm) return fail("out of GPU memory (merge bands)");
    int PW = 0, PH = 0;
    dng_preview_size(OW, OH, opt.preview_max_side, PW, PH);
    AdobeDngWriter dng;
    if (!opt.dng_path.empty() && !dng.open(opt.dng_path, OW, OH, PW, PH, dng_tags, res.black, res.white, opt.software))
        return fail("cannot open " + opt.dng_path);
    if (opt.keep_rgb) res.rgb.assign((size_t)OW * OH * 3, 0);
    std::vector<float> plin((size_t)PW * PH * 3, 0.0f);
    const float pv_range = (float)(res.white - res.black), pv_g[3] = {s.wb[0], s.wb[1], s.wb[3]};
    // merge-count map (DecimateMergeMaskHalide) of the normalised texture: MCW x MCH, 256 per merged frame
    const int MCW = OW / 4, MCH = OH / 4;
    std::vector<uint16_t> merge_count((size_t)MCW * MCH, 0);
    int mc_done = 0;
    // rolling host copy of the normalised rows [nr_y0, nr_y1); rows [done, ...) still to resolve
    std::vector<uint16_t> nrows;
    int nr_y0 = 0, nr_y1 = 0, done = 0;
    std::vector<uint16_t> out16;
    auto resolve_until = [&](int y_end) -> bool {
        if (done >= y_end) return true;
        const int y1 = y_end, rows = y1 - done;
        out16.assign((size_t)rows * OW * 3, 0);
        if (opt.wronski && !opt.wronski_resolve)   // Wronski merge without GCam's resolve (EngineOptions::wronski_resolve)
            gcam84::resolve84_rows_passthrough(nrows.data(), nr_y0, OW, OH, 4, (ptrdiff_t)OW * 4, rp, done, y1, out16.data(), 3,
                                               (ptrdiff_t)OW * 3);
        else
            gcam84::resolve84_rows(nrows.data(), nr_y0, OW, OH, 4, (ptrdiff_t)OW * 4, rp, done, y1, out16.data(), 3, (ptrdiff_t)OW * 3, 0);
        for (const uint16_t v : out16) {   // diagnostics + guard (no value above black = empty)
            dg_out_min = std::min<unsigned>(dg_out_min, v);
            dg_out_max = std::max<unsigned>(dg_out_max, v);
            dg_out_sum += v;
            dg_out_zero += v == 0;
            dg_out_black += (int)v <= res.black;
        }
        dg_out_n += (long long)out16.size();
        if (!opt.dng_path.empty() && !dng.write_rows(out16.data(), rows)) return false;
        if (opt.keep_rgb) std::memcpy(&res.rgb[(size_t)done * OW * 3], out16.data(), out16.size() * 2);
        if (opt.on_rgb) opt.on_rgb(done, rows, out16.data());
        for (int py = 0; py < PH; ++py) {   // preview samples (nearest)
            const int y = std::min(OH - 1, (int)(((double)py + 0.5) * OH / PH));
            if (y < done || y >= y1) continue;
            for (int px = 0; px < PW; ++px) {
                const int x = std::min(OW - 1, (int)(((double)px + 0.5) * OW / PW));
                const uint16_t *v = &out16[((size_t)(y - done) * OW + x) * 3];
                for (int c = 0; c < 3; ++c)
                    plin[((size_t)py * PW + px) * 3 + c] = std::max(0.0f, ((float)v[c] - (float)res.black) / pv_range);   // camera RGB
            }
        }
        done = y1;
        return true;
    };
    for (int y0 = 0; y0 < OH; y0 += BR) {
        const int rows = std::min(BR, OH - y0);
        progress("SABRE 8.4: merge", 0.6f + 0.36f * (float)y0 / (float)OH);
        if (opt.wronski) {   // the Wronski merge writes the same normalised RGBA16F rows
            std::string why;
            if (!wr84::merge_band(*wdev, wsu, y0, rows, b_alu, b_raw, b_wcov, b_flow, b_dil, b_accum, b_tox, b_toy, b_wnd, b_norm, &why)) {
                dng.abort();
                return fail("Wronski merge: " + why);
            }
        } else {
        std::memset(b_acc.cpu, 0, (size_t)OW * rows * 12);
        for (int k = 0; k < NF; ++k) {
            Sb84MergeP P = MP[(size_t)k];
            P.y0 = y0;
            P.rows = rows;
            dev.merge(P, b_alu, b_raw[(size_t)k], b_cov[(size_t)k], k ? b_dil[(size_t)k] : b_accum, k ? b_flow[(size_t)k] : b_lut[0],
                      b_tox, b_toy, b_acc);
        }
        Sb84NormP N = NP;
        N.y0 = y0;
        N.rows = rows;
        dev.norm(N, b_alu, b_accum, b_tox, b_toy, b_acc, b_norm);
        dev.commit();
        std::string why;
        if (!dev.wait(&why)) { dng.abort(); return fail("GPU: " + why); }
        }
        const uint16_t *nb = (const uint16_t *)b_norm.cpu;
        if (opt.wronski) {   // empty-output guard (a pixel whose three weight sums are all 0) + diagnostics
            const float *wd = (const float *)b_wnd.cpu;
            const size_t np = (size_t)OW * rows;
            long long zn = 0;
            for (size_t i = 0; i < np; ++i) {
                const float *a = wd + i * 6;
                const uint16_t *v = nb + i * 4;
                const int z = (a[3] > 0.0f ? 0 : 1) + (a[4] > 0.0f ? 0 : 1) + (a[5] > 0.0f ? 0 : 1);
                if (z) ++res.wronski_den0;
                if (z == 3) {
                    if (dg_first_zero_w < 0) dg_first_zero_w = y0 + (int)(i / (size_t)OW);
                    ++dg_zero_w;
                }
                for (int c = 0; c < 3; ++c) {
                    const uint16_t h = (uint16_t)(v[c] & 0x7fff);
                    if (h == 0) ++zn;
                    else if (h >= 0x7c00) ++dg_norm_nonfinite;
                    else dg_norm_max = std::max(dg_norm_max, half_bits_to_float(h));
                }
            }
            dg_norm_zero += zn;
            dg_norm_n += (long long)np * 3;
            ++dg_bands;
            if (zn == (long long)np * 3) {
                if (dg_first_empty < 0) dg_first_empty = y0;
                ++dg_empty_bands;
            }
            if (VS > 0)   // self-check: every frame's contribution + normalise of sample texels, on the CPU
                for (long long i = (y0 * 7) % VS; i < (long long)np; i += VS) {
                    const int x = (int)(i % OW), yy = y0 + (int)(i / OW);
                    float a6[6] = {0, 0, 0, 0, 0, 0};
                    for (int k = 1; k < NF; ++k)
                        wr84_comp_pixel(alu_c, (const sb84_u16 *)b_raw[(size_t)k].cpu, (const float *)b_wcov[(size_t)k].cpu,
                                        (const sb84_u16 *)b_flow[(size_t)k].cpu, (const sb84_u8 *)b_dil[(size_t)k].cpu, wsu.merge[(size_t)k], yy,
                                        x, tox[(size_t)x], toy[(size_t)yy], a6);
                    wr84_ref_pixel((const sb84_u16 *)b_raw[0].cpu, (const float *)b_wcov[0].cpu, wsu.merge[0], yy, x, a6);
                    sb84_u32 o4[4];
                    wr84_norm_pixel(alu_c, wsu.norm, (const sb84_u8 *)b_accum.cpu, tox[(size_t)x], toy[(size_t)yy], a6, o4);
                    for (int c = 0; c < 4; ++c) {
                        ++res.wronski_checked;
                        if (nb[i * 4 + c] != o4[c]) ++res.wronski_mismatch;
                    }
                }
        } else {
        {   // empty-output guard + diagnostics
            const uint16_t *ac = (const uint16_t *)b_acc.cpu;
            const size_t np = (size_t)OW * rows;
            long long zn = 0;
            for (size_t i = 0; i < np; ++i) {
                const uint16_t *a = ac + i * 6, *v = nb + i * 4;
                if (!(a[3] & 0x7fff) || !(a[4] & 0x7fff) || !(a[5] & 0x7fff)) {
                    if (dg_first_zero_w < 0) dg_first_zero_w = y0 + (int)(i / (size_t)OW);
                    ++dg_zero_w;
                }
                for (int c = 0; c < 3; ++c) {
                    const uint16_t h = (uint16_t)(v[c] & 0x7fff);
                    if (h == 0) ++zn;
                    else if (h >= 0x7c00) ++dg_norm_nonfinite;
                    else dg_norm_max = std::max(dg_norm_max, half_bits_to_float(h));
                }
            }
            dg_norm_zero += zn;
            dg_norm_n += (long long)np * 3;
            ++dg_bands;
            if (zn == (long long)np * 3) {
                if (dg_first_empty < 0) dg_first_empty = y0;
                ++dg_empty_bands;
            }
        }
        if (VS > 0) {   // merge of every frame + normalise, on sample texels of the band
            const long long n = (long long)OW * rows;
            for (long long i = (y0 * 7) % VS; i < n; i += VS) {
                const int x = (int)(i % OW), yy = y0 + (int)(i / OW);
                sb84_u32 a6[6] = {0, 0, 0, 0, 0, 0}, o4[4];
                for (int k = 0; k < NF; ++k)
                    sb84_merge_pixel(alu_c, MP[(size_t)k], (const sb84_u16 *)b_raw[(size_t)k].cpu, (const sb84_u32 *)b_cov[(size_t)k].cpu,
                                     (const sb84_u8 *)(k ? b_dil[(size_t)k].cpu : b_accum.cpu),
                                     (const sb84_u16 *)(k ? b_flow[(size_t)k].cpu : b_lut[0].cpu), tox[(size_t)x], toy[(size_t)yy], a6);
                sb84_norm_pixel(alu_c, NP, (const sb84_u8 *)b_accum.cpu, tox[(size_t)x], toy[(size_t)yy], a6, o4);
                for (int c = 0; c < 4; ++c) vcheck("merge+normalise", NF - 1, (long long)yy * OW + x, nb[i * 4 + c], o4[c]);
            }
        }
        }   // SABRE merge guard + self-check
        if (opt.on_norm) opt.on_norm(y0, rows, nb);
        nrows.insert(nrows.end(), nb, nb + (size_t)OW * rows * 4);
        nr_y1 = y0 + rows;
        {   // merge-count rows whose source rows (4 i, 4 i + 2) are here
            int i1 = mc_done;
            while (i1 < MCH && (4 * i1 + 2 < nr_y1 || nr_y1 >= OH)) ++i1;
            if (i1 > mc_done) {
                gcam84::decimate_merge_count84_rows(nrows.data(), nr_y0, OW, OH, 4, (ptrdiff_t)OW * 4,
                                                    &merge_count[(size_t)mc_done * MCW], MCW, mc_done, i1, MCW);
                mc_done = i1;
            }
        }
        // resolve what has its 9-row look-ahead (resolve84_rows_needed), drop the rows nothing reads any more
        const int ready = nr_y1 >= OH ? OH : std::max(done, nr_y1 - 9);
        if (!resolve_until(ready)) { dng.abort(); return fail("cannot write the DNG"); }
        const int keep_from = std::max(0, std::min(done - 8, 4 * mc_done));
        if (keep_from > nr_y0) {
            nrows.erase(nrows.begin(), nrows.begin() + (ptrdiff_t)((size_t)(keep_from - nr_y0) * OW * 4));
            nr_y0 = keep_from;
        }
    }
    std::vector<uint16_t>().swap(nrows);
    if (dg_zero_w > 0 || dg_empty_bands > 0 || (int)dg_out_max <= res.black) {   // the GPU returned zeros: never a black DNG
        dng.abort();
        res.empty_output = true;
        char b[320];
        std::snprintf(b, sizeof b, "the GPU (%s) returned an empty merge (%lld pixels without merge weight, %d of %d bands all zero, "
                      "output max %u): nothing was saved", dev.name(), dg_zero_w, dg_empty_bands, dg_bands, dg_out_max);
        return fail(b);
    }
    if (opt.on_mask) opt.on_mask("count", NF - 1, (const uint8_t *)merge_count.data(), MCW * 2, MCH);
    if (opt.save_masks && !opt.masks_accum_only) {   // post84.py: merge-count map / (256 N), u8(rint(clip * 255))
        std::vector<uint8_t> m((size_t)MCW * MCH);
        const float den = (float)(256.0 * NF);
        for (size_t i = 0; i < m.size(); ++i) m[i] = u8r(std::min(1.0f, std::max(0.0f, (float)merge_count[i] / den)) * 255.0f);
        const std::string f = mask_name("merge_count_map.png");
        if (write_png_gray8(f, m.data(), MCW, MCH)) res.mask_files.push_back(f);
    }
    // preview (DNG IFD0 + the app's thumbnail), rendered from the DNG's own tags as a raw reader applies them
    // (sabre84_io.h dng_render_preview): camera matrix with the as-shot white (ForwardMatrix interpolated by
    // AsShotNeutral, or ColorMatrix^-1 + Bradford), the profile's hue/sat map and look table when the tags carry them,
    // a FIXED exposure of 2^BaselineExposure (no per-image stretch), sRGB. Was: white balance only + a 99th-percentile
    // stretch (unsaturated, brightened -- "pale").
    {
        const float neutral[3] = {1.0f / pv_g[0], 1.0f / pv_g[1], 1.0f / pv_g[2]};
        res.preview.resize(plin.size());
        dng_render_preview(dng_tags, neutral, plin.data(), plin.size() / 3, res.preview.data());
        res.PW = PW;
        res.PH = PH;
    }
    if (!opt.dng_path.empty() && !dng.close(res.preview.data())) return fail("cannot finish the DNG");
    res.device_peak = dev.peak_bytes();
    res.seconds = now_s() - t0;
    res.diag = make_diag("guard: ok");
    for (auto &b : owned) dev.release(b);
    owned.clear();
    res.ok = true;
    progress("SABRE 8.4: done", 1.0f);
    return true;
}

bool rect_b_merge(const EngineResult &res, std::vector<uint16_t> &out, int &bw, int &bh, int crop[4]) {
    if (res.rgb.size() != (size_t)res.OW * res.OH * 3 || res.W <= 0) return false;
    // the rects are in output pixels already (setup_shot84 scales them by the output scale)
    const int ax = res.rectA[0] - res.rectB[0], ay = res.rectA[2] - res.rectB[2];
    bw = res.rectB[1] - res.rectB[0];
    bh = res.rectB[3] - res.rectB[2];
    if (ax < 0 || ay < 0 || ax + res.OW > bw || ay + res.OH > bh) return false;
    out.assign((size_t)bw * bh * 3, 0);
    for (int y = 0; y < res.OH; ++y)
        std::memcpy(&out[((size_t)(ay + y) * bw + ax) * 3], &res.rgb[(size_t)y * res.OW * 3], (size_t)res.OW * 3 * 2);
    crop[0] = ax; crop[1] = ay; crop[2] = ax + res.OW; crop[3] = ay + res.OH;
    return true;
}

}  // namespace sabre84
