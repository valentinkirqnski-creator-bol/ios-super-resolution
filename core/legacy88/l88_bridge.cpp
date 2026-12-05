// l88_bridge.cpp - see l88_bridge.h. Also provides the few 88759c3 helpers the vendored alignment needs from files that
// are not vendored (pipeline.cpp's pad_image_circular, no-op debug / profiling hooks, the noise curve only used by SNR
// auto-tune, which is off).
#include "l88_bridge.h"
#include "l88_stages.h"
#include "l88_snr_tuning.h"
#include "l88_debug_utils.h"
#include "l88_prof.h"
#ifdef __APPLE__
#include "l88_metal_gpu.h"
#endif
#include <algorithm>
#include <cmath>

namespace hhsr88 {

// ---- helpers normally defined in non-vendored 88759c3 files
bool debug_dumps_enabled() { return false; }
void debug_ensure_dir() {}
void debug_dump_bin(const std::string &, const float *, size_t) {}
void debug_dump_text(const std::string &, const std::string &) {}
bool prof_enabled() { return false; }
double prof_now_ms() { return 0.0; }
void prof_add_cpu(const char *, double) {}
void prof_add_gpu(const char *, double) {}
uint64_t prof_footprint_bytes() { return 0; }
uint64_t prof_available_bytes() { return 0; }
void prof_mark_memory(const char *) {}
uint64_t prof_peak_footprint_bytes() { return 0; }
uint64_t prof_min_available_bytes() { return 0; }
std::string prof_report() { return std::string(); }
std::string prof_save_report(const std::string &) { return std::string(); }
void prof_reset() {}
f32 noise_std_at_brightness(f32, const Config &) { return 0.f; }   // SNR auto-tune is off: never reached

int pad_image_circular_amount(const Image &img, int tile_size) {
    if (tile_size <= 0) return 0;
    const int pad_h = (tile_size - img.h % tile_size) % tile_size;
    const int pad_w = (tile_size - img.w % tile_size) % tile_size;
    return pad_h | pad_w;
}

Image pad_image_circular(const Image &img, int tile_size) {   // 88759c3 core/pipeline.cpp, verbatim
    int pad_h = (tile_size - img.h % tile_size) % tile_size;
    int pad_w = (tile_size - img.w % tile_size) % tile_size;
    if (pad_h == 0 && pad_w == 0) return img;
    Image padded(img.h + pad_h, img.w + pad_w, img.c);
    for (int y = 0; y < padded.h; ++y) {
        int src_y = y < img.h ? y : (y - img.h);
        for (int x = 0; x < padded.w; ++x) {
            int src_x = x < img.w ? x : (x - img.w);
            for (int ch = 0; ch < img.c; ++ch) padded.at(y, x, ch) = img.at(src_y, src_x, ch);
        }
    }
    return padded;
}

// ---- the aligner
struct L88Aligner::Impl {
    Config cfg;
    L88Shot shot;
    int tile = 16;
    Image ref_grey;
    Pyramid ref_pyr;
    FlowField flow;   // raw tile grid

    Image load(const uint16_t *px, int stride) const {   // 88759c3 core/raw_io.cpp normalisation
        float sb[2][2], sd[2][2], sw[2][2];
        for (int i = 0; i < 2; ++i)
            for (int j = 0; j < 2; ++j) {
                const int c = std::max(0, std::min(2, shot.cfa[i][j]));
                sb[i][j] = shot.black_rgb[c];
                sd[i][j] = shot.white - sb[i][j];
                if (!(sd[i][j] > 0.f) || !std::isfinite(sd[i][j])) { sb[i][j] = 0.f; sd[i][j] = shot.white > 0 ? shot.white : 65535.f; }
                sw[i][j] = shot.wb_rgb[c] / shot.wb_rgb[1];
            }
#ifdef __APPLE__
        {   // on device 88759c3 decoded every captured frame on the GPU (SRBridge.mm -> metal_decode_raw16_to_float, the
            // same formula in its raw16_to_float_bayer kernel); the CPU loop below is the fallback
            float fb[4], fd[4], fw[4];
            for (int i = 0; i < 2; ++i)
                for (int j = 0; j < 2; ++j) { fb[i * 2 + j] = sb[i][j]; fd[i * 2 + j] = sd[i][j]; fw[i * 2 + j] = sw[i][j]; }
            Image g;
            if (metal_decode_raw16_to_float(px, (size_t)stride * (size_t)shot.H * sizeof(uint16_t), shot.H, shot.W,
                                            stride * (int)sizeof(uint16_t), fb, fd, fw, 0, 0, shot.H, shot.W, -1, true, g) &&
                g.h == shot.H && g.w == shot.W && g.data.size() == (size_t)shot.H * (size_t)shot.W)
                return g;
        }
#endif
        Image img(shot.H, shot.W, 1);
        for (int y = 0; y < shot.H; ++y) {
            const uint16_t *row = px + (size_t)y * stride;
            for (int x = 0; x < shot.W; ++x) {
                const float sensor = (float)row[x] + 1e-4f;
                float v = (sensor - sb[y & 1][x & 1]) / sd[y & 1][x & 1];
                v *= sw[y & 1][x & 1];
                if (!std::isfinite(v)) v = 0.f;
                img.at(y, x) = std::max(v, 0.f);
            }
        }
        return img;
    }
};

L88Aligner::L88Aligner() : p_(new Impl) {}
L88Aligner::~L88Aligner() { release(); }

void L88Aligner::release() {
    if (!p_) return;
    Impl &I = *p_;
    I.ref_grey = Image();
    I.ref_pyr = Pyramid();
    I.flow = FlowField();
    clear_align_ref_ica_cache();   // the CPU path's reference gradients / Hessians (and, on iOS, the GPU's)
#ifdef __APPLE__
    l88_metal_release_burst();
#endif
}
int L88Aligner::tile_size() const { return p_->tile; }
int L88Aligner::tiles_x() const { return p_->flow.nx; }
int L88Aligner::tiles_y() const { return p_->flow.ny; }
void L88Aligner::tile_vector(int tx, int ty, float &dx, float &dy) const {
    const Impl &I = *p_;
    if (I.flow.nx <= 0 || I.flow.ny <= 0) { dx = dy = 0.f; return; }
    tx = std::max(0, std::min(I.flow.nx - 1, tx));
    ty = std::max(0, std::min(I.flow.ny - 1, ty));
    dx = I.flow.dx(ty, tx);
    dy = I.flow.dy(ty, tx);
}

bool L88Aligner::set_reference(const L88Shot &shot, const uint16_t *ref, int stride, std::string *why) {
    Impl &I = *p_;
    I.shot = shot;
    Config &c = I.cfg;
    c = Config();
    // 88759c3 app defaults (TuningParams -> SRBridge)
    c.bayer_mode = true;
    c.grey_method = GreyMethod::FFT;            // alignment_grey_fft = true
    c.flow_regularize_aperture_ratio = 0.15f;
    c.flow_reject_1d_ambiguity_ratio = 1.10f;
    c.flow_upsample_candidates = true;
    c.align_match_14 = false;
    c.snr_auto_tune = false;
    c.alignment_tile_size = 16;
    c.num_threads = shot.num_threads;
    for (int i = 0; i < 2; ++i)
        for (int j = 0; j < 2; ++j) c.cfa.p[i][j] = (uint8_t)shot.cfa[i][j];
    for (int k = 0; k < 3; ++k) { c.white_balance[k] = shot.wb_rgb[k]; c.black_levels[k] = shot.black_rgb[k]; }
    c.white_level = shot.white;
    c.has_black_levels = true;
    Image ref_raw = I.load(ref, stride);
    tune_config_snr(ref_raw, c, nullptr);       // auto-tune off: sets the 16 px tile schedule only
    I.tile = c.bm_tile_sizes.empty() ? 16 : c.bm_tile_sizes[0];
    I.ref_grey = compute_grey(ref_raw, c.bayer_mode, c.grey_method);
    I.ref_pyr = build_pyramid(pad_image_circular(I.ref_grey, c.grey_tile_size(I.tile)), c.bm_factors);
    if (I.ref_pyr.levels.empty()) { if (why) *why = "88759c3 alignment: empty reference pyramid"; return false; }
    clear_align_ref_ica_cache();
    return true;
}

bool L88Aligner::align(const uint16_t *mov, int stride, std::string *why, float exposure_gain) {
    Impl &I = *p_;
    if (I.ref_pyr.levels.empty()) { if (why) *why = "88759c3 alignment: no reference"; return false; }
    Image raw = I.load(mov, stride);
    // 88759c3's loader exposure match (pipeline_paths.cpp burst loader + raw_io.cpp apply_raw_gain): one gain for all
    // sites, clamped to [0.67, 1.5]; a brightened site is capped at its saturation wb[c] / wb[G] (where a clipped
    // sensor value lands after the normalisation above)
    if (std::isfinite(exposure_gain) && exposure_gain > 0.f) {
        const float g = std::min(1.5f, std::max(0.67f, exposure_gain));
        if (std::fabs(g - 1.f) > 0.002f) {
            for (int i = 0; i < 2; ++i)
                for (int j = 0; j < 2; ++j) {
                    const int c = std::max(0, std::min(2, I.shot.cfa[i][j]));
                    const float cap = I.shot.wb_rgb[1] > 0.f ? I.shot.wb_rgb[c] / I.shot.wb_rgb[1] : 0.f;
                    for (int y = i; y < raw.h; y += 2)
                        for (int x = j; x < raw.w; x += 2) {
                            float &p = raw.at(y, x);
                            const float q = p * g;
                            p = (g > 1.f && cap > 0.f && q > cap) ? std::max(p, cap) : q;
                        }
                }
        }
    }
    Image grey = compute_grey(raw, I.cfg.bayer_mode, I.cfg.grey_method);
    FlowField f = hhsr88::align(I.ref_pyr, I.ref_grey, grey, I.cfg, I.tile, 0.f, 0.f, 0.f);
    I.flow = flow_to_raw_tile_grid(f, raw.h, raw.w, grey.h, grey.w, I.tile, I.cfg.r_Mt, I.cfg.num_threads,
                                   I.cfg.grey_tile_size(I.tile));
    if (I.flow.nx <= 0 || I.flow.ny <= 0) { if (why) *why = "88759c3 alignment returned no flow"; return false; }
    return true;
}

void L88Aligner::displacement(float raw_x, float raw_y, float &dx, float &dy) const {
    const Impl &I = *p_;
    const int tx = std::max(0, std::min(I.flow.nx - 1, (int)std::floor(raw_x / (float)I.tile)));
    const int ty = std::max(0, std::min(I.flow.ny - 1, (int)std::floor(raw_y / (float)I.tile)));
    dx = I.flow.dx(ty, tx);
    dy = I.flow.dy(ty, tx);
}

}  // namespace hhsr88
