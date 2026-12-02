// Port of super_resolution.process / main -- see wr_pipeline.h.
#include <chrono>
#include <cstdio>
#include "wr_pipeline.h"

#include "wr_align_shared.h"
#include "wr_noise.h"
#include "../gcam63_align.h"

namespace wr {

// ---------------------------------------------------------------- CPU backend
bool CpuBackend::init(int raw_w, int raw_h, int out_w, int out_h, const NoiseLut& lut, const Config& cfg,
                      const WrPrecisionParams& prec) {
    ow_ = out_w;
    oh_ = out_h;
    lut_ = lut;
    cfg_ = cfg;
    prec_ = prec;
    num_.assign((size_t)out_w * out_h * 3, 0.f);
    den_.assign((size_t)out_w * out_h * 3, 0.f);
    accumulated_ = Plane(raw_w / 2, raw_h / 2, 0.f);
    return true;
}

bool CpuBackend::reference(const Plane& rggb, const RobustnessSetup& rs) {
    rs_ = rs;
    frame_ = 0;
    if (!cfg_.robustness_enabled) return true;
    if (cfg_.robustness_model == RobustnessModel::SABRE63) {
        FlowTex geom;
        tex_geometry(geom, rggb.w / 2, rggb.h / 2);
        const WrSabreParams sp = sabre_params(cfg_, rs_, geom, rggb.w, rggb.h);
        Tex4 g = sabre_guide(rggb, rs_.sabre_lut, sp);
        if (debug_dump) debug_dump("guide_ref_unfiltered", 0, g.d.data(), g.w, g.h, 4);
        ref_stats_ = sabre_base(g);
        if (debug_dump) debug_dump("guide_ref", 0, ref_stats_.d.data(), ref_stats_.w, ref_stats_.h, 4);
        if (cfg_.edge_shift_enabled) {
            es_ref_ = grey_decimating(rggb);   // the alignment grey
            es_gn_ = es_normal_grad(es_ref_);
        }
    } else {
        Tex4 s = compute_local_stats(rggb, cfg_.k_green_diff_impact);
        ref_stats_ = cfg_.local_stats_warp_filter == 0 ? s : blur_local_stats(s, cfg_.local_stats_warp_filter);
    }
    return true;
}

WrSabreParams sabre_params(const Config& cfg, const RobustnessSetup& rs, const FlowTex& f, int raw_w, int raw_h) {
    WrSabreParams p = {};
    p.gw = raw_w / 2;
    p.gh = raw_h / 2;
    p.rw = raw_w;
    p.rh = raw_h;
    p.gain0 = rs.gains[0];
    p.gain1 = rs.gains[1];
    p.gain2 = rs.gains[2];
    p.gain3 = rs.gains[3];
    p.flow = flow_map(f);
    p.unb_scale_u = rs.unblocker.uv_scale_u;
    p.unb_scale_v = rs.unblocker.uv_scale_v;
    const float per_width = 2016.0f / (float)f.threshold_grid_w;   // thresholds scale with the grid width
    p.unb_threshold = per_width * cfg.sabre_unblocker_factor;
    p.motion_threshold = per_width * cfg.sabre_motion_factor;
    p.mult_rgb = cfg.sabre_mult_rgb;
    p.mult_green = cfg.sabre_mult_green;
    p.boost = cfg.sabre_boost;
    p.boost_var_ratio = cfg.sabre_boost_var_ratio;
    p.green_only_ratio = cfg.sabre_green_only_ratio;
    p.dilate_divisor = cfg.sabre_dilate_divisor;
    p.es_enabled = cfg.edge_shift_enabled ? 1 : 0;
    p.flow_w = f.w;
    p.flow_h = f.h;
    p.es_tau = cfg.edge_shift_tau;
    p.es_rho_lo = cfg.edge_shift_rho_lo;
    p.es_rho_hi = cfg.edge_shift_rho_hi;
    p.es_alpha = rs.noise_alpha_mean;
    p.es_beta = rs.noise_beta_mean;
    return p;
}

bool CpuBackend::merge_reference(const Plane& rggb, const FlowTex& zero_flow) {
    Tex4 prec = precision_matrices(rggb, lut_, prec_);
    Plane ones(rggb.w / 2, rggb.h / 2, 1.0f);
    fusion_accumulate(rggb, zero_flow, prec, ones, ow_, oh_, 0, oh_, num_.data(), den_.data(), &accumulated_, true,
                      cfg_.frame_t, cfg_.reference_fallback_boost);
    return true;
}

bool CpuBackend::frame(const Plane& rggb, const FlowTex& flow) {
    Plane R;
    ++frame_;
    if (cfg_.robustness_enabled && cfg_.robustness_model == RobustnessModel::SABRE63) {
        const WrSabreParams sp = sabre_params(cfg_, rs_, flow, rggb.w, rggb.h);
        Tex4 alt = sabre_guide(rggb, rs_.sabre_lut, sp);
        Plane wk;
        if (sp.es_enabled) {
            if (flow.mode == 0 && flow.pdx.size() != (size_t)flow.w * flow.h) return false;
            wk = es_warp(grey_decimating(rggb), flow, sp);
        }
        Plane rej = sp.es_enabled ? sabre_reject(ref_stats_, alt, flow, rs_.unblocker, rs_.sabre_lut, sp, &es_ref_, &es_gn_, &wk)
                                  : sabre_reject(ref_stats_, alt, flow, rs_.unblocker, rs_.sabre_lut, sp);
        R = sabre_dilate_accumulate(rej, accumulated_, cfg_.sabre_dilate_divisor);
        if (debug_dump && sp.es_enabled) {
            Plane es = es_weights(es_ref_, es_gn_, wk, sp);
            debug_dump("es", frame_, es.d.data(), es.w, es.h, 1);
        }
        if (debug_dump) {
            debug_dump("rej", frame_, rej.d.data(), rej.w, rej.h, 1);
            debug_dump("dil", frame_, R.d.data(), R.w, R.h, 1);
        }
    } else if (cfg_.robustness_enabled) {
        Tex4 s = compute_local_stats(rggb, cfg_.k_green_diff_impact);
        Plane rej = rejection_coeff(ref_stats_, s, flow, lut_, cfg_.local_stats_warp_filter,
                                    cfg_.robustness_noise_correction, cfg_.R_mult, cfg_.R_threshold, cfg_.M_th,
                                    cfg_.k_std, cfg_.R_boost, rs_.unblocker, cfg_.unblocker_motion_threshold);
        R = min5x5_accumulate(rej, accumulated_);
    } else {
        R = Plane(rggb.w / 2, rggb.h / 2, 1.0f);
    }
    Tex4 prec = precision_matrices(rggb, lut_, prec_);
    fusion_accumulate(rggb, flow, prec, R, ow_, oh_, 0, oh_, num_.data(), den_.data());
    return true;
}

bool CpuBackend::read_rows(int y0, int h, float* num, float* den) {
    const size_t off = (size_t)y0 * ow_ * 3, n = (size_t)h * ow_ * 3;
    std::copy(num_.begin() + off, num_.begin() + off + n, num);
    std::copy(den_.begin() + off, den_.begin() + off + n, den);
    return true;
}

bool CpuBackend::read_accumulated(float* out) {
    std::copy(accumulated_.d.begin(), accumulated_.d.end(), out);
    return true;
}

void CpuBackend::release() {
    std::vector<float>().swap(num_);
    std::vector<float>().swap(den_);
    ref_stats_ = Tex4();
    accumulated_ = Plane();
    rs_ = RobustnessSetup();
    es_ref_ = Plane();
    es_gn_ = Plane();
}

// ---------------------------------------------------------------- pipeline
#ifdef WR_PROFILE
struct WrProf {
    std::chrono::steady_clock::time_point t = std::chrono::steady_clock::now();
    void lap(const char* what) {
        const auto n = std::chrono::steady_clock::now();
        std::fprintf(stderr, "  [wr prof] %-22s %8.1f ms\n", what, std::chrono::duration<double, std::milli>(n - t).count());
        t = n;
    }
};
#define WR_LAP(x) prof.lap(x)
#else
struct WrProf {};
#define WR_LAP(x) ((void)0)
#endif

void site_multipliers(const BurstInput& in, float m[4]) {
    for (int s = 0; s < 4; ++s) m[s] = 1.0f / in.site_div[s];
}

void apply_site_div(Plane& p, const BurstInput& in) {
    float m[4];
    site_multipliers(in, m);
    if (m[0] == 1.f && m[1] == 1.f && m[2] == 1.f && m[3] == 1.f) return;
    parallel_for(p.h, [&](int y) {
        float* row = &p.d[(size_t)y * p.w];
        const float a = m[(y & 1) * 2], b = m[(y & 1) * 2 + 1];
        for (int x = 0; x < p.w; x += 2) {
            row[x] = row[x] * a;
            row[x + 1] = row[x + 1] * b;
        }
    });
}

std::function<void(int k, const FlowTex& flow)> g_debug_flow;

float exposure_gain(const Config& cfg, double e_ref, double e_k) {
    if (!cfg.exposure_match || !(e_ref > 0) || !(e_k > 0)) return 1.f;
    const float g = std::min(1.5f, std::max(0.67f, (float)e_ref / (float)e_k));   // as the app (f32 exposures)
    return std::fabs(g - 1.f) > 0.002f ? g : 1.f;
}

void apply_exposure_gain(Plane& p, float g) {
    if (g == 1.f) return;
    parallel_for(p.h, [&](int y) {
        float* row = &p.d[(size_t)y * p.w];
        for (int x = 0; x < p.w; ++x) row[x] = wr_expo_gain(row[x], g, 1.0f);
    });
}

struct GcamAligner::Impl {
    gcam63::BasePyramid base;
    gcam63::AlignParams prm;
    GcamTileLayout L;
    FlowTex geom;
    int W = 0, H = 0, cfa[2][2] = {{0, 1}, {1, 2}};
    float black[4] = {0, 0, 0, 0}, white = 0;
    gcam63::RawFrame frame(const std::vector<uint16_t>& dn, float gain) const {
        gcam63::RawFrame r;
        r.format = gcam63::RawFormat::RAW16;
        r.data = dn.data();
        r.width = W;
        r.height = H;
        r.stride = W;
        r.x0 = -2 * L.off_x;   // SabreAlignBurst translates the raw buffer by the TileLayout offset
        r.y0 = -2 * L.off_y;
        for (int s = 0; s < 4; ++s) r.black[s] = black[s];
        r.gain = gain;
        return r;
    }
};

bool GcamAligner::begin(const Plane& ref_rggb, const BurstInput& in, int align_tile) {
    if (!(in.white > 0.f)) return false;
    impl_ = std::make_shared<Impl>();
    Impl& m = *impl_;
    m.W = ref_rggb.w;
    m.H = ref_rggb.h;
    for (int i = 0; i < 2; ++i)
        for (int j = 0; j < 2; ++j) m.cfa[i][j] = in.cfa[i][j];
    for (int s = 0; s < 4; ++s) m.black[s] = in.black[s];
    m.white = in.white;
    m.L = gcam_tile_layout(m.W / 2, m.H / 2, 16, 8);
    m.geom = gcam_flow_geometry(m.L, m.W / 2, m.H / 2, m.cfa);
    m.prm.tile_size = align_tile;
    m.prm.flow_stride = m.L.stride;
    m.prm.white_level = (int)std::lround(in.white);
    m.prm.out_x0 = 0;
    m.prm.out_y0 = 0;
    m.prm.out_w = m.L.tiles_w;
    m.prm.out_h = m.L.tiles_h;
    Plane cfa_ref = ref_rggb;
    cfa_to_rggb(cfa_ref, in.cfa);   // back to the original orientation (the flip is its own inverse)
    std::vector<uint16_t> dn;
    normalized_to_dn(cfa_ref, m.black, m.white, dn);
    m.base = gcam63::build_base(m.frame(dn, 1.0f), m.prm);
    return true;
}

FlowTex GcamAligner::align(const Plane& cfa_frame, float gain) const {
    const Impl& m = *impl_;
    std::vector<uint16_t> dn;
    normalized_to_dn(cfa_frame, m.black, m.white, dn);
    const gcam63::Flow f = gcam63::align_frame(m.base, m.frame(dn, gain), m.prm);
    const std::vector<uint16_t> tex =
        gcam63::to_flow_texture(f, 1.0f / (float)(m.W / 2), 1.0f / (float)(m.H / 2), true);
    return gcam_flow_tex(tex, m.L, m.W / 2, m.H / 2, m.cfa);
}

FlowTex GcamAligner::geometry() const { return impl_->geom; }
const GcamTileLayout& GcamAligner::layout() const { return impl_->L; }

void cfa_flips(const int cfa[2][2], bool& fx, bool& fy) {
    fx = (cfa[0][0] == 2) || (cfa[0][0] == 1 && cfa[0][1] == 0);    // BGGR, GBRG
    fy = (cfa[0][0] == 2) || (cfa[0][0] == 1 && cfa[0][1] == 2);    // BGGR, GRBG
}

bool prepare_burst(const BurstInput& in, const Config& cfg, BurstPrep& P, std::string& err, const Progress* progress) {
    auto report = [&](const std::string& s, float f) {
        if (progress && progress->report) progress->report(s, f);
    };
    WrProf prof;
    (void)prof;
    if (in.frame_count < 1 || !in.load) { err = "no frames"; return false; }
    // config.sanitize
    if (!std::isfinite(cfg.frame_t) || cfg.frame_t < 0) { err = "merging.frame_t must be finite and >= 0"; return false; }
    if (!std::isfinite(cfg.reference_fallback_boost) || cfg.reference_fallback_boost <= 0) {
        err = "merging.reference_fallback_boost must be finite and > 0";
        return false;
    }
    for (int s = 0; s < 4; ++s)
        if (!(in.site_div[s] > 0.f) || !std::isfinite(in.site_div[s])) { err = "site_div must be finite and > 0"; return false; }
    // reference frame, flipped to RGGB
    Plane& ref = P.ref;
    if (!in.load(0, ref) || ref.w != in.width || ref.h != in.height || (ref.w & 1) || (ref.h & 1)) {
        err = "cannot load the reference frame";
        return false;
    }
    WR_LAP("load ref");
    P.exposure_ref = in.exposure ? in.exposure(0) : 0.0;
    apply_site_div(ref, in);
    if (!cfa_to_rggb(ref, in.cfa)) { err = "unsupported CFA pattern"; return false; }

    // SNR-based parameters (config.resolve_snr)
    const float al[4] = {(float)in.alpha[0], (float)in.alpha[1], (float)in.alpha[2], (float)in.alpha[3]};
    const float be[4] = {(float)in.beta[0], (float)in.beta[1], (float)in.beta[2], (float)in.beta[3]};
    const double snr = cfg.force_snr > 0 ? cfg.force_snr : estimate_image_snr(ref, al, be);
    SnrParams sp = resolve_snr(snr, cfg.search_radii);
    if (cfg.tile_size > 0) {
        sp.tile_size = cfg.tile_size;
        // derive_tile_sizes from the forced base tile
        std::vector<int> t{cfg.tile_size};
        double cap = 64;
        for (size_t l = 1; l < cfg.search_radii.size(); ++l) {
            t.push_back((int)std::max(8.0, std::min((double)t.back(), cap)));
            cap /= cfg.search_radii[l] + 1;
        }
        sp.tile_sizes = t;
    }
    auto pick = [](float user, double snr_based) { return user > 0 ? (double)user : snr_based; };
    const double sd = pick(cfg.sigma_detail, sp.sigma_detail), kd = pick(cfg.k_denoise, sp.k_denoise);
    const double dth = pick(cfg.D_th, sp.D_th), dtr = pick(cfg.D_tr, sp.D_tr);
    const double kst = pick(cfg.k_stretch, sp.k_stretch), ksh = pick(cfg.k_shrink, sp.k_shrink);
    WR_LAP("snr");
    P.snr = snr;
    P.sp = sp;
    report("SNR " + std::to_string(snr) + ", tile " + std::to_string(sp.tile_size), 0.02f);

    // noise LUT (noise_lut.py / monte_carlo.py)
    P.lut = zero_noise_lut();
    if (cfg.robustness_noise_correction || cfg.covariance_noise_correction) {
        std::vector<float> tex;
        if (!generate_noise_lut(in.noise_draws_path, in.alpha, in.beta, tex)) {
            err = "noise LUT draws unavailable (" + in.noise_draws_path + ")";
            return false;
        }
        P.lut = make_noise_lut(tex.data(), 10);
    }

    WR_LAP("noise lut");
    WrPrecisionParams& prec = P.prec;
    prec = WrPrecisionParams{};
    prec.is_isotropic = cfg.covariance_isotropic ? 1 : 0;
    prec.enable_green_diff = cfg.enable_green_diff ? 1 : 0;
    prec.noise_correction = cfg.covariance_noise_correction ? 1 : 0;
    prec.p1x = (float)(ksh / sd);
    prec.p1y = (float)(1.0 / (kst * sd));
    prec.p1z = (float)dth;
    prec.p1w = (float)(1.0 / sd);
    prec.p2x = (float)(1.0 / (sd * kd));
    prec.p2y = (float)(1.0 / dtr);

    AlignOptions& ao = P.ao;
    ao.scale_factors = cfg.factors;
    ao.tile_sizes = sp.tile_sizes;
    ao.search_radii = cfg.search_radii;
    ao.norm = cfg.metrics;
    ao.ica_iterations = cfg.ica_iterations;

    // robustness setup (once per burst, from the reference)
    if (cfg.robustness_model == RobustnessModel::SABRE63) {
        for (int c = 0; c < 4; ++c)
            if (!(in.wb[c] > 0.f) || !std::isfinite(in.wb[c])) { err = "wb must be finite and > 0"; return false; }
        if (in.white > 0.f) {
            // GCam 6.3's own unblocker: in DN, in the sensor's CFA orientation (the RGGB flip is its own inverse)
            Plane ref_cfa = ref;
            cfa_to_rggb(ref_cfa, in.cfa);
            P.rob.unblocker = compute_unblocker_gcam63(ref_cfa, in.cfa, in.black, in.white, in.alpha[0], in.beta[0],
                                                       cfg.unblocker_enabled, cfg.sabre_unblocker_scale,
                                                       cfg.sabre_unblocker_offset);
        } else {
            P.rob.unblocker = compute_unblocker_sabre(ref, cfg.unblocker_enabled, in.alpha, in.beta,
                                                      cfg.sabre_unblocker_scale, cfg.sabre_unblocker_offset);
        }
        const std::vector<float> lut = sabre_noise_lut(in.alpha, in.beta, in.wb);
        P.rob.sabre_lut = Tex4(10, 1);
        P.rob.sabre_lut.d = lut;
        // RGGB sites (0,0) R, (1,0) G1, (0,1) G2, (1,1) B
        const float k = cfg.sabre_exposure_k;
        P.rob.gains[0] = in.wb[0] * k;
        P.rob.gains[1] = in.wb[1] * k;
        P.rob.gains[2] = in.wb[3] * k;
        P.rob.gains[3] = in.wb[2] * k;
        P.rob.noise_alpha_mean = (float)((in.alpha[0] + in.alpha[1] + in.alpha[2] + in.alpha[3]) / 4.0);
        P.rob.noise_beta_mean = (float)((in.beta[0] + in.beta[1] + in.beta[2] + in.beta[3]) / 4.0);
    } else {
        // unblocker.compute_unblocker_texture
        P.rob.unblocker = compute_unblocker(ref, cfg.unblocker_enabled, in.alpha, in.beta, cfg.unblocker_t,
                                            cfg.unblocker_s, cfg.unblocker_fallback_value);
        P.rob.sabre_lut = Tex4(10, 1);
    }
    WR_LAP("unblocker");
    return true;
}

bool process_burst(const BurstInput& in, const Config& cfg, Backend& gpu,
                   const std::function<bool(int, int, const float*)>& write_rows, int out_w, int out_h,
                   std::string& err, const Progress* progress, std::vector<float>* accumulated_out) {
    auto report = [&](const std::string& s, float f) {
        if (progress && progress->report) progress->report(s, f);
    };
    WrProf prof;
    (void)prof;
    BurstPrep P;
    if (!prepare_burst(in, cfg, P, err, progress)) return false;
    Plane& ref = P.ref;
    const AlignOptions& ao = P.ao;
    const int grey_w = ref.w / 2, grey_h = ref.h / 2;
    GcamAligner gal;
    const bool gcam = cfg.gcam63_align_enabled && gal.begin(ref, in, P.sp.tile_size);
    Pyramid ref_pyr;
    if (!gcam) {
        Plane ref_grey = grey_decimating(ref);
        ref_pyr = build_reference_pyramid(ref_grey, ao);
    }
    WR_LAP("ref grey + pyramid");
    if (!gpu.init(ref.w, ref.h, out_w, out_h, P.lut, cfg, P.prec)) { err = "GPU init failed"; return false; }
    report("Reference", 0.05f);
    if (!gpu.reference(ref, P.rob)) { err = "reference pass failed"; return false; }
    ref = Plane();
    WR_LAP("gpu init + reference");

    for (int k = 1; k < in.frame_count; ++k) {
        report("Frame " + std::to_string(k + 1), 0.05f + 0.8f * (float)k / std::max(1, in.frame_count - 1));
        Plane raw;
        if (!in.load(k, raw) || raw.w != in.width || raw.h != in.height) { err = "cannot load frame " + std::to_string(k); return false; }
        WR_LAP("load frame");
        apply_site_div(raw, in);
        const float g = exposure_gain(cfg, P.exposure_ref, in.exposure ? in.exposure(k) : 0.0);
        FlowTex ft;
        if (gcam) {   // the GCam aligner takes the unscaled frame (original orientation) and g as its gain
            ft = gal.align(raw, g);
            WR_LAP("gcam align");
        }
        apply_exposure_gain(raw, g);
        cfa_to_rggb(raw, in.cfa);
        WR_LAP("cfa flip");
        if (!gcam) {
            Plane grey = grey_decimating(raw);
            WR_LAP("grey");
            Pyramid mov = build_moving_pyramid(grey, ao);
            WR_LAP("pyramid");
            Flow flow = align(ref_pyr, mov);
            WR_LAP("align");
            ft = prepare_flow(flow, grey.w, grey.h);
            WR_LAP("flow tex");
        }
        if (g_debug_flow) g_debug_flow(k, ft);
        if (ft.rgba.empty()) { err = "flow texture size mismatch"; return false; }
        if (!gpu.frame(raw, ft)) { err = "frame pass failed"; return false; }
        WR_LAP("backend frame");
    }
    ref_pyr = Pyramid();

    // the reference merged last (super_resolution.main), with zero flow and the reference fallback
    report("Reference merge", 0.86f);
    if (!in.load(0, ref) || ref.w != in.width || ref.h != in.height) { err = "cannot reload the reference frame"; return false; }
    apply_site_div(ref, in);
    cfa_to_rggb(ref, in.cfa);
    WR_LAP("reload ref");
    if (!gpu.merge_reference(ref, zero_flow_tex(grey_w, grey_h))) { err = "reference merge failed"; return false; }
    ref = Plane();
    WR_LAP("backend ref merge");

    // output: num / den, NaN -> 0, clip [0, 1], back to the burst's CFA orientation (rggb_to_cfa)
    report("Output", 0.9f);
    bool fx = false, fy = false;
    cfa_flips(in.cfa, fx, fy);
    if (accumulated_out) {   // rggb_to_cfa of the guide-grid accumulated rejection
        const int gw = in.width / 2, gh = in.height / 2;
        std::vector<float> acc((size_t)gw * gh);
        if (!gpu.read_accumulated(acc.data())) { err = "accumulated rejection read back failed"; return false; }
        accumulated_out->resize(acc.size());
        for (int y = 0; y < gh; ++y) {
            const int sy = fy ? gh - 1 - y : y;
            for (int x = 0; x < gw; ++x) (*accumulated_out)[(size_t)y * gw + x] = acc[(size_t)sy * gw + (fx ? gw - 1 - x : x)];
        }
    }
    const int band = 256;
    std::vector<float> num((size_t)band * out_w * 3), den((size_t)band * out_w * 3), rows((size_t)band * out_w * 3);
    for (int y0 = 0; y0 < out_h; y0 += band) {
        const int h = std::min(band, out_h - y0);
        const int s0 = fy ? out_h - y0 - h : y0;                 // source (RGGB) rows
        if (!gpu.read_rows(s0, h, num.data(), den.data())) { err = "read back failed"; return false; }
        parallel_for(h, [&](int r) {
            const int sr = fy ? h - 1 - r : r;
            for (int x = 0; x < out_w; ++x) {
                const int sx = fx ? out_w - 1 - x : x;
                for (int c = 0; c < 3; ++c) {
                    const size_t si = ((size_t)sr * out_w + sx) * 3 + c;
                    rows[((size_t)r * out_w + x) * 3 + c] = wr_resolve(num[si], den[si]);
                }
            }
        });
        if (!write_rows(y0, h, rows.data())) { err = "output write failed"; return false; }
    }
    WR_LAP("output");
    gpu.release();
    return true;
}

}  // namespace wr
