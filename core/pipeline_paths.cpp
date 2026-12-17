// Burst processing for memory-constrained mobile targets (iOS).
// Full-res (1×) and large bursts: spill comparison Bayer to disk after analyze.
// Lighter 2× crops keep RAW+analysis in RAM. Apple: GPU merge prefetch after analyze.
#include "pipeline.h"
#include "stages.h"
#include "dng_writer.h"
#include "snr_tuning.h"
#include "raw_io.h"
#include "parallel.h"
#include "debug_utils.h"
#include "prof.h"
#include "mps_fft.h"
#include "preset_lut.h"
#include "global_homography.h"
#include "flow_consensus.h"
#include "isa_prealign.h"
#include "structure_map.h"
#include "frame_gate.h"
#include "blur_gate.h"
#include "ref_demosaic.h"
#include "hfnn.h"
#include "mann.h"
#include "fb_confidence.h"
#include "burst_consensus.h"
#include "cref.h"
#include "rob63s/rob63s.h"
#include "rob84s/rob84s.h"
#if defined(__APPLE__) || defined(HHSR_WITH_RAWLENS)
#include "rawlens_pipeline.h"
#endif
#include "ssr/ssr_pipeline.h"
#include "rcam84/mfsr84_pipeline.h"
#include "rcam98/mfsr98_pipeline.h"
#include <cstdlib>
#include "grid_offset.h"
#if defined(__APPLE__)
#include "metal_gpu.h"
#include "neural_flow.h"
#endif
#include <vector>
#include <array>
#include <algorithm>
#include <filesystem>
#include <fstream>
#include <cstdio>
#include <cmath>
#include <future>
#include <mutex>
#include <memory>
#include <limits>
#include <sstream>
#if defined(__APPLE__)
#include <pthread/qos.h>
#endif
// Not Apple-gated: the noise-curve prewarm below runs on every platform.
#include <thread>

namespace fs = std::filesystem;

namespace hhsr {

// std::async and std::thread create raw pthreads. On Apple platforms those
// start at the default QoS instead of inheriting the dispatch queue that
// spawned them, so although the burst runs on a .userInitiated queue, the
// decode prefetch, the Bayer spill, kernel estimation and the DNG encode were
// all running a tier below the work that blocks on them. A lower QoS is also a
// scheduling hint toward efficiency cores, which have both lower clocks and
// less memory bandwidth -- and every one of these workers is bandwidth-bound.
//
// Purely a scheduling change: no computation is affected.
static inline void worker_qos() {
#if defined(__APPLE__)
    pthread_set_qos_class_self_np(QOS_CLASS_USER_INITIATED, 0);
#endif
}


namespace {

static bool save_image(const fs::path& p, const Image& im) {
    int32_t hdr[3] = {im.h, im.w, im.c};
    std::ofstream out(p, std::ios::binary);
    if (!out) return false;
    out.write((const char*)hdr, sizeof(hdr));
    out.write((const char*)im.data.data(), (std::streamsize)(im.data.size() * sizeof(f32)));
    return out.good();
}

static bool load_image(const fs::path& p, Image& im) {
    int32_t hdr[3];
    std::ifstream in(p, std::ios::binary);
    if (!in || !in.read((char*)hdr, sizeof(hdr))) return false;
    // Reuse storage when shape matches — avoids alloc+zero on every reload.
    if (im.h != hdr[0] || im.w != hdr[1] || im.c != hdr[2])
        im = Image(hdr[0], hdr[1], hdr[2]);
    return (bool)in.read((char*)im.data.data(), (std::streamsize)(im.data.size() * sizeof(f32)));
}

struct CachedCompFrame {
    FlowField flow;
    Image rob;
    Mask8 rob8;        // rcam_mfm_merge_res: 8-bit 48MP mask (rob stays empty then)
    CovField covs;
    Image comp;
    std::vector<uint8_t> rob_rows_nonzero;
    bool rob_has_nonzero = true;
    int index = 0;
};

struct CachedCompMeta {
    FlowField flow;
    Image rob;
    Mask8 rob8;        // rcam_mfm_merge_res: 8-bit 48MP mask (rob stays empty then)
    CovField covs;
    std::vector<uint8_t> rob_rows_nonzero;
    bool rob_has_nonzero = true;
    int index = 0;
};

static bool load_cached_comp_raw(const fs::path& cache, int k, Image& comp) {
    return load_image(cache / ("f" + std::to_string(k) + ".raw"), comp) && comp.h > 0;
}

// accept_frac (out): fraction of mask samples that are CONFIDENTLY accepted
// (R > kFrameAcceptTau) -- a per-frame alignment-confidence used by the optional
// frame-discard gate. Only computed when want_accept_frac, because it needs the
// full per-pixel pass (the row-activity test early-outs at the first non-zero);
// otherwise it is left at 1.0 (never discard). No allocation -- a scalar folded
// into the pass that already runs over the finished mask.
static constexpr f32 kFrameAcceptTau = 0.25f;
static bool robustness_row_activity(const Image& rob, std::vector<uint8_t>& rows,
                                    double* accept_frac = nullptr,
                                    bool want_accept_frac = false) {
    if (accept_frac) *accept_frac = 1.0;
    rows.assign((size_t)std::max(0, rob.h), 0u);
    if (rob.h <= 0 || rob.w <= 0 || rob.c <= 0 || rob.data.empty())
        return false;
    bool any = false;
    const int nc = std::max(1, rob.c);
    size_t accepted = 0;
    for (int y = 0; y < rob.h; ++y) {
        bool row_any = false;
        const size_t base = (size_t)y * (size_t)rob.w * (size_t)nc;
        const size_t count = (size_t)rob.w * (size_t)nc;
        if (want_accept_frac) {
            // Full pass: count confidently-accepted samples AND flag the row.
            for (size_t i = 0; i < count; ++i) {
                const f32 r = rob.data[base + i];
                if (r != 0.f) row_any = true;
                if (r > kFrameAcceptTau) ++accepted;
            }
        } else {
            for (size_t i = 0; i < count; ++i) {
                if (rob.data[base + i] != 0.f) { row_any = true; break; }
            }
        }
        rows[(size_t)y] = row_any ? 1u : 0u;
        any = any || row_any;
    }
    if (accept_frac && want_accept_frac) {
        const double total = (double)rob.h * (double)rob.w * (double)nc;
        *accept_frac = (total > 0.0) ? (double)accepted / total : 1.0;
    }
    return any;
}

// Same per-row activity + accept fraction for a compact 8-bit Mask8 (merge-res).
static bool robustness_row_activity_u8(const Mask8& m, std::vector<uint8_t>& rows,
                                       double* accept_frac = nullptr,
                                       bool want_accept_frac = false) {
    if (accept_frac) *accept_frac = 1.0;
    rows.assign((size_t)std::max(0, m.h), 0u);
    if (m.empty()) return false;
    const uint8_t tau = (uint8_t)(kFrameAcceptTau * 255.f);  // 0.25 -> 63
    bool any = false; size_t accepted = 0;
    for (int y = 0; y < m.h; ++y) {
        bool row_any = false;
        const size_t base = (size_t)y * m.w;
        for (int x = 0; x < m.w; ++x) {
            const uint8_t v = m.data[base + x];
            if (v != 0u) row_any = true;
            if (want_accept_frac) { if (v > tau) ++accepted; }
            else if (row_any) break;
        }
        rows[(size_t)y] = row_any ? 1u : 0u;
        any = any || row_any;
    }
    if (accept_frac && want_accept_frac) {
        const double total = (double)m.h * (double)m.w;
        *accept_frac = (total > 0.0) ? (double)accepted / total : 1.0;
    }
    return any;
}

static Image compute_robustness_and_activity(const Image& comp,
                                             const RefStats& ref_stats,
                                             const FlowField& flow,
                                             int tile_size,
                                             const Config& work,
                                             std::vector<uint8_t>& rows,
                                             bool& has_nonzero,
                                             Image* s_select_out = nullptr,
                                             int gpu_slot = -1,
                                             double* accept_frac = nullptr,
                                             Mask8* out8 = nullptr) {
    if (accept_frac) *accept_frac = 1.0;
    Image rob = compute_robustness(comp, ref_stats, flow, tile_size, work, s_select_out, out8);
    // merge-res: the mask is the 8-bit out8 (rob is empty). Row activity + accept
    // fraction come from the Mask8.
    if (out8 && !out8->empty()) {
        has_nonzero = robustness_row_activity_u8(*out8, rows, accept_frac,
                                                 work.frame_discard_enabled);
        return rob;
    }
#if defined(__APPLE__)
    // The mask stayed in its slice, so read the per-row activity from there --
    // a few KB, against pulling the whole 12MB plane back to test for non-zeros.
    if (gpu_slot >= 0 && rob.h > 0 && rob.data.empty()) {
        if (metal_frame_rob_rows(gpu_slot, rows, has_nonzero)) {
            // Resident mask: no host pixels, so don't pull the plane back (that
            // would add GPU/transfer). Use the already-read row flags as a free
            // COARSE confidence -- fraction of rows with any accepted sample.
            if (accept_frac && work.frame_discard_enabled && !rows.empty()) {
                size_t nz = 0; for (uint8_t r : rows) nz += (r != 0u);
                *accept_frac = (double)nz / (double)rows.size();
            }
            return rob;
        }
        // Could not read the flags. Assume the frame contributes rather than
        // silently dropping it: robustness_row_activity on a mask with no host
        // storage would report "all zero", which is a different burst.
        rows.clear();
        has_nonzero = true;
        return rob;
    }
#else
    (void)gpu_slot;
#endif
    has_nonzero = robustness_row_activity(rob, rows, accept_frac,
                                          work.frame_discard_enabled);
    return rob;
}

static inline int round_away_to_int(f32 x) {
    return (int)std::lround(x);
}

// The merge reads the robustness mask bilinearly (not nearest) -- the same condition as merge.cpp accumulate_comp
// rob_nearest (merge-res Mask8 masks are always read 1:1 and are handled as rob_is_output).
static bool robustness_fetch_bilinear(const Config& w) {
    return w.merge_robustness_bilinear || w.robustness_guide_res_bilinear ||
           (w.rcam_mfm_bilinear_upscale && !w.rcam_mfm_raw_res);
}

static bool robustness_band_can_contribute(const std::vector<uint8_t>& rows,
                                           int y0, int bh, float scale,
                                           bool bayer_mode, int raw_h, bool center = false,
                                           bool bilinear = false, bool rob63s_fetch = false) {
    if (rows.empty()) return true;
    const int rh = (int)rows.size();
    // RCam 6.3 robustness (Config::rob63s_mask_uv): the merge reads guide rows i0 and i0 + 1 (clamped) of the output
    // row's fixed-point coordinate (rob63s_fetch_shared.h); the band contributes if either is active
    // (the 8.4 robustness, Config::rob84s_enabled: the same fetch on its quarter-resolution mask)
    if (rob63s_fetch && bayer_mode && (rh == raw_h / 2 || rh == raw_h / 4)) {
        const int out_h = round_away_to_int((f32)raw_h * scale);
        for (int local_y = 0; local_y < bh; ++local_y) {
            const int i0 = rob63s::fetch_row(y0 + local_y, out_h);
            if (i0 == -1000) return true;   // no fetch table: never skip
            const int r0 = std::min(std::max(i0, 0), rh - 1), r1 = std::min(std::max(i0 + 1, 0), rh - 1);
            if (rows[(size_t)r0] || rows[(size_t)r1]) return true;
        }
        return false;
    }
    // Map the output band row to the mask row the SAME way the merge fetch does
    // (merge.cpp accumulate_comp): decided by the mask's ACTUAL resolution, not a
    // flag. A raw-resolution mask (rcam_mfm_raw_res, or the standard raw-res path)
    // has one row per raw/lr pixel (rh == raw_h) and is indexed at lr_y directly; a
    // guide-res mask has rh == raw_h/2 and is indexed at (lr_y-0.5)/2. Using the guide
    // mapping on a raw-res mask would only ever test the top half of the rows and
    // wrongly skip bands lower in the frame.
    const bool rob_is_raw = (rh == raw_h);
    // rcam_mfm_merge_res: one mask row per OUTPUT row (rh == raw_h*scale), indexed by
    // the output row directly (merge reads it 1:1).
    const int out_h = round_away_to_int((f32)raw_h * scale);
    const bool rob_is_output = (rh == out_h);
    for (int local_y = 0; local_y < bh; ++local_y) {
        const int out_y = y0 + local_y;
        // the merge's sample row (Config::merge_center_sample: the output pixel's centre)
        const f32 lr_y = center ? ((f32)out_y + 0.5f) / scale - 0.5f : (f32)out_y / scale;
        int ry;
        if (rob_is_output)
            ry = std::min(std::max(out_y, 0), rh - 1);
        else if (bilinear) {
            // bilinear mask fetch (merge.cpp sample_robustness_bilinear): rows floor(y) and floor(y) + 1 of the
            // clamped mask coordinate both carry weight, so the band can contribute if either is active
            f32 my = (bayer_mode && !rob_is_raw) ? (lr_y - 0.5f) / 2.f : lr_y;
            my = std::min(std::max(my, 0.f), (f32)(rh - 1));
            const int r0 = (int)std::floor(my), r1 = std::min(r0 + 1, rh - 1);
            if (rows[(size_t)r0] || rows[(size_t)r1]) return true;
            continue;
        } else if (bayer_mode && !rob_is_raw)
            ry = std::min(std::max(round_away_to_int((lr_y - 0.5f) / 2.f), 0), rh - 1);
        else
            ry = std::min(std::max(round_away_to_int(lr_y), 0), rh - 1);
        if (rows[(size_t)ry]) return true;
    }
    return false;
}

struct PrealignTransform {
    f32 dx = 0.f;      // reference raw/grey coordinate -> moving coordinate
    f32 dy = 0.f;
    f32 angle = 0.f;   // radians, positive = counter-clockwise about image center
    f32 score = -1.f;
    bool valid = false;
};

struct PrealignPlan {
    int reference_index = 0;
    std::vector<PrealignTransform> to_first;
    std::vector<PrealignTransform> from_reference;
};

static inline f32 sample_bilinear_clamped(const Image& im, f32 y, f32 x) {
    if (im.h <= 0 || im.w <= 0) return 0.f;
    x = clampf(x, 0.f, (f32)(im.w - 1));
    y = clampf(y, 0.f, (f32)(im.h - 1));
    const int fx = (int)std::floor(x);
    const int fy = (int)std::floor(y);
    const int cx = std::min(fx + 1, im.w - 1);
    const int cy = std::min(fy + 1, im.h - 1);
    const f32 tx = x - (f32)fx;
    const f32 ty = y - (f32)fy;
    const f32 top = im.at(fy, fx) + tx * (im.at(fy, cx) - im.at(fy, fx));
    const f32 bot = im.at(cy, fx) + tx * (im.at(cy, cx) - im.at(cy, fx));
    return top + ty * (bot - top);
}

static bool sample_bilinear_inside(const Image& im, f32 y, f32 x, f32& out) {
    if (im.h <= 1 || im.w <= 1 || x < 0.f || y < 0.f ||
        x > (f32)(im.w - 1) || y > (f32)(im.h - 1))
        return false;
    out = sample_bilinear_clamped(im, y, x);
    return true;
}

static Image make_prealign_thumbnail(const Image& raw, const Config& cfg) {
    if (raw.h <= 0 || raw.w <= 0) return Image();
    const int max_dim = std::max(96, std::min(512, cfg.global_prealignment_thumb_max_dim));
    int tw = max_dim;
    int th = max_dim;
    if (raw.w >= raw.h) {
        tw = max_dim;
        th = std::max(64, (int)std::lround((double)raw.h * (double)max_dim / (double)raw.w));
    } else {
        th = max_dim;
        tw = std::max(64, (int)std::lround((double)raw.w * (double)max_dim / (double)raw.h));
    }
    tw = std::min(tw, raw.w);
    th = std::min(th, raw.h);
    Image thumb(th, tw, 1);
    const f32 sx = (f32)raw.w / (f32)tw;
    const f32 sy = (f32)raw.h / (f32)th;
    constexpr int S = 4;
    parallel_rows(th, 0, [&](int y) {
        for (int x = 0; x < tw; ++x) {
            f32 sum = 0.f;
            for (int yy = 0; yy < S; ++yy) {
                for (int xx = 0; xx < S; ++xx) {
                    const f32 rx = ((f32)x + ((f32)xx + 0.5f) / (f32)S) * sx - 0.5f;
                    const f32 ry = ((f32)y + ((f32)yy + 0.5f) / (f32)S) * sy - 0.5f;
                    sum += sample_bilinear_clamped(raw, ry, rx);
                }
            }
            thumb.at(y, x) = sum * (1.f / (f32)(S * S));
        }
    });
    return gaussian_blur(thumb, 0.6f);
}

static f32 prealign_ncc_score(const Image& ref, const Image& mov,
                              f32 dx, f32 dy, f32 angle, int stride) {
    if (ref.h != mov.h || ref.w != mov.w || ref.h <= 8 || ref.w <= 8)
        return -std::numeric_limits<f32>::infinity();
    const f32 ca = std::cos(angle);
    const f32 sa = std::sin(angle);
    const f32 cx = 0.5f * (f32)(ref.w - 1);
    const f32 cy = 0.5f * (f32)(ref.h - 1);
    const int mx = std::max(4, ref.w / 12);
    const int my = std::max(4, ref.h / 12);
    double sr = 0.0, sm = 0.0, srr = 0.0, smm = 0.0, srm = 0.0;
    int count = 0;
    for (int y = my; y < ref.h - my; y += stride) {
        for (int x = mx; x < ref.w - mx; x += stride) {
            const f32 rx = (f32)x - cx;
            const f32 ry = (f32)y - cy;
            const f32 qx = cx + ca * rx - sa * ry + dx;
            const f32 qy = cy + sa * rx + ca * ry + dy;
            f32 mv = 0.f;
            if (!sample_bilinear_inside(mov, qy, qx, mv)) continue;
            const f32 rv = ref.at(y, x);
            sr += rv;
            sm += mv;
            srr += (double)rv * (double)rv;
            smm += (double)mv * (double)mv;
            srm += (double)rv * (double)mv;
            ++count;
        }
    }
    if (count < 64) return -std::numeric_limits<f32>::infinity();
    const double n = (double)count;
    const double cov = srm - (sr * sm) / n;
    const double vr = srr - (sr * sr) / n;
    const double vm = smm - (sm * sm) / n;
    const double denom = std::sqrt(std::max(0.0, vr) * std::max(0.0, vm));
    if (!(denom > 1e-12) || !std::isfinite(denom))
        return -std::numeric_limits<f32>::infinity();
    return (f32)(cov / denom);
}

static PrealignTransform estimate_prealign_transform(const Image& ref_thumb,
                                                     const Image& mov_thumb,
                                                     const Config& cfg) {
    PrealignTransform best;
    const int max_shift = std::max(0, std::min(64, cfg.global_prealignment_max_shift));
    const f32 range_deg = std::max(0.f, std::min(2.f, cfg.global_prealignment_rotation_range_deg));
    const f32 step_deg = std::max(0.05f, std::min(1.f, cfg.global_prealignment_rotation_step_deg));
    const int stride = std::max(1, (int)std::ceil(std::sqrt(
        (double)std::max(1, ref_thumb.h * ref_thumb.w) / 7000.0)));
    const f32 deg_to_rad = 3.14159265358979323846f / 180.f;
    auto consider = [&](f32 dx, f32 dy, f32 angle) {
        const f32 score = prealign_ncc_score(ref_thumb, mov_thumb, dx, dy, angle, stride);
        if (score > best.score) {
            best.dx = dx;
            best.dy = dy;
            best.angle = angle;
            best.score = score;
        }
    };

    std::vector<f32> angles;
    if (range_deg <= 0.0001f) {
        angles.push_back(0.f);
    } else {
        for (f32 deg = -range_deg; deg <= range_deg + 0.5f * step_deg; deg += step_deg)
            angles.push_back(deg * deg_to_rad);
        angles.push_back(0.f);
    }

    const int coarse_step = max_shift >= 8 ? 2 : 1;
    for (f32 a : angles) {
        for (int sy = -max_shift; sy <= max_shift; sy += coarse_step) {
            for (int sx = -max_shift; sx <= max_shift; sx += coarse_step) {
                consider((f32)sx, (f32)sy, a);
            }
        }
    }

    const PrealignTransform coarse = best;
    const f32 fine_angle_step = range_deg > 0.f ? 0.5f * step_deg * deg_to_rad : 1.f;
    const int fine_shift = std::max(1, coarse_step);
    for (f32 da = -fine_angle_step; da <= fine_angle_step + 0.25f * fine_angle_step;
         da += fine_angle_step) {
        const f32 a = (range_deg > 0.f)
            ? std::max(-range_deg * deg_to_rad,
                       std::min(range_deg * deg_to_rad, coarse.angle + da))
            : 0.f;
        for (int sy = (int)std::floor(coarse.dy) - fine_shift;
             sy <= (int)std::ceil(coarse.dy) + fine_shift; ++sy) {
            for (int sx = (int)std::floor(coarse.dx) - fine_shift;
                 sx <= (int)std::ceil(coarse.dx) + fine_shift; ++sx) {
                if (std::abs(sx) <= max_shift && std::abs(sy) <= max_shift)
                    consider((f32)sx, (f32)sy, a);
            }
        }
    }

    best.valid = std::isfinite(best.score) && best.score > 0.03f;
    if (!best.valid) best = PrealignTransform{};
    return best;
}

static PrealignPlan build_prealign_plan_from_first(
    int frame_count, const RawFrameLoaderFn& loader, Config& work,
    const Image& first_ref, const ProgressFn& progress) {
    PrealignPlan plan;
    plan.to_first.assign((size_t)frame_count, PrealignTransform{});
    plan.from_reference.assign((size_t)frame_count, PrealignTransform{});
    if (!work.global_prealignment_enabled || frame_count < 2 ||
        !loader || first_ref.h <= 0 || first_ref.w <= 0)
        return plan;
    // Integrated mode: the transform for a frame is computed in the analysis
    // loop, from the buffer that loop has already decoded, so this pass has
    // nothing to do and its decodes -- the entire cost of pre-alignment --
    // disappear. Only reference selection needs every transform up front, so
    // this is available exactly when that is off.
    if (work.prealign_use_decoded_frames && !work.global_prealignment_choose_reference)
        return plan;

    Image ref_thumb = make_prealign_thumbnail(first_ref, work);
    if (ref_thumb.h <= 0 || ref_thumb.w <= 0)
        return plan;

    plan.to_first[0].valid = true;
    plan.to_first[0].score = 1.f;
    const f32 thumb_to_raw_x = (f32)first_ref.w / (f32)ref_thumb.w;
    const f32 thumb_to_raw_y = (f32)first_ref.h / (f32)ref_thumb.h;

    // Measured on an 8-frame 12MP burst: the decode is 750ms per frame, the
    // thumbnail 7ms, and the 625-evaluation NCC search below the timer's
    // resolution. So this loop is entirely a decode loop, and the only thing
    // worth doing to it is overlapping the decodes.
    //
    // Each iteration is independent -- it reads only ref_thumb and writes only
    // its own slot -- and estimate_prealign_transform is deterministic, so the
    // result does not depend on execution order. Bit-identical to the serial
    // loop this replaces.
    //
    // Concurrency is bounded because a decoded 12MP frame is 48MB and this runs
    // before the merge accumulators are allocated but not before everything
    // else; 3 in flight is ~150MB, which is the most this can take without
    // moving the peak. Frames are freed the moment their thumbnail exists.
    const int conc = std::max(1, std::min(work.prealign_decode_concurrency,
                                          frame_count - 1));
    std::mutex progress_mu;
    int done = 0;
    auto do_frame = [&](int k) {
        Image comp = loader(k, work, false, first_ref.h, first_ref.w);
        if (comp.h <= 0 || comp.w <= 0) return;
        Image thumb = make_prealign_thumbnail(comp, work);
        comp = Image();
        if (thumb.h != ref_thumb.h || thumb.w != ref_thumb.w) return;
        PrealignTransform t = estimate_prealign_transform(ref_thumb, thumb, work);
        if (t.valid) {
            t.dx *= thumb_to_raw_x;
            t.dy *= thumb_to_raw_y;
        }
        plan.to_first[(size_t)k] = t;
        if (progress) {
            std::lock_guard<std::mutex> lk(progress_mu);
            ++done;
            progress("Pre-aligning frame " + std::to_string(done + 1),
                     0.025f + 0.035f * (float)done / std::max(1, frame_count - 1));
        }
    };
    if (conc <= 1) {
        for (int k = 1; k < frame_count; ++k) do_frame(k);
    } else {
        for (int k0 = 1; k0 < frame_count; k0 += conc) {
            const int k1 = std::min(frame_count, k0 + conc);
            std::vector<std::future<void>> batch;
            batch.reserve((size_t)(k1 - k0 - 1));
            for (int k = k0 + 1; k < k1; ++k)
                batch.push_back(std::async(std::launch::async, do_frame, k));
            do_frame(k0);                       // this thread takes one too
            for (auto& f : batch) f.get();
        }
    }

    if (work.global_prealignment_choose_reference) {
        std::vector<PrealignTransform> basic((size_t)std::max(0, frame_count - 1));
        bool all_adjacent_valid = true;
        for (int i = 1; i < frame_count; ++i) {
            const PrealignTransform a = plan.to_first[(size_t)i];
            const PrealignTransform b = plan.to_first[(size_t)i - 1u];
            all_adjacent_valid = all_adjacent_valid && a.valid && b.valid;
            if (a.valid && b.valid) {
                basic[(size_t)i - 1u].dx = a.dx - b.dx;
                basic[(size_t)i - 1u].dy = a.dy - b.dy;
                basic[(size_t)i - 1u].angle = a.angle - b.angle;
                basic[(size_t)i - 1u].valid = true;
            }
        }

        if (all_adjacent_valid && frame_count > 1) {
            f32 best_len = std::numeric_limits<f32>::infinity();
            int best_ref = 0;
            for (int i = 0; i < frame_count - 1; ++i) {
                f32 ax = 0.f, ay = 0.f;
                for (int j = 0; j < i; ++j) {
                    ax -= basic[(size_t)j].dx;
                    ay -= basic[(size_t)j].dy;
                }
                f32 bx = 0.f, by = 0.f;
                for (int j = i; j < frame_count - 1; ++j) {
                    bx += basic[(size_t)j].dx;
                    by += basic[(size_t)j].dy;
                }
                const f32 tx = ax + bx;
                const f32 ty = ay + by;
                const f32 len = std::sqrt(tx * tx + ty * ty);
                if (len < best_len) {
                    best_len = len;
                    best_ref = i;
                }
            }
            plan.reference_index = best_ref;
        }
    }

    const PrealignTransform ref_t = plan.to_first[(size_t)plan.reference_index];
    for (int k = 0; k < frame_count; ++k) {
        PrealignTransform rel;
        if (plan.to_first[(size_t)k].valid && ref_t.valid) {
            const PrealignTransform tk = plan.to_first[(size_t)k];
            rel.angle = tk.angle - ref_t.angle;
            const f32 ca = std::cos(rel.angle);
            const f32 sa = std::sin(rel.angle);
            rel.dx = tk.dx - (ca * ref_t.dx - sa * ref_t.dy);
            rel.dy = tk.dy - (sa * ref_t.dx + ca * ref_t.dy);
            rel.score = tk.score;
            rel.valid = true;
        }
        plan.from_reference[(size_t)k] = rel;
    }
    plan.from_reference[(size_t)plan.reference_index] = PrealignTransform{};
    plan.from_reference[(size_t)plan.reference_index].valid = true;
    plan.from_reference[(size_t)plan.reference_index].score = 1.f;
    return plan;
}

struct DebugImageStats {
    f32 min_v = std::numeric_limits<f32>::infinity();
    f32 max_v = -std::numeric_limits<f32>::infinity();
    double mean = 0.0;
    size_t nonfinite = 0;
};

static DebugImageStats image_stats(const Image& im) {
    DebugImageStats s;
    if (im.data.empty()) {
        s.min_v = 0.f;
        s.max_v = 0.f;
        return s;
    }
    double sum = 0.0;
    size_t finite_n = 0;
    for (f32 v : im.data) {
        if (!std::isfinite(v)) {
            ++s.nonfinite;
            continue;
        }
        s.min_v = std::min(s.min_v, v);
        s.max_v = std::max(s.max_v, v);
        sum += v;
        ++finite_n;
    }
    if (finite_n == 0) {
        s.min_v = 0.f;
        s.max_v = 0.f;
    }
    s.mean = finite_n ? sum / (double)finite_n : 0.0;
    return s;
}

struct DebugCovStats {
    f32 min_det = std::numeric_limits<f32>::infinity();
    f32 max_det = -std::numeric_limits<f32>::infinity();
    size_t det_nonfinite = 0;
    size_t det_nonpositive = 0;
    size_t det_tiny = 0;
};

static DebugCovStats cov_stats(const CovField& covs) {
    DebugCovStats s;
    if (covs.cov.empty()) {
        s.min_det = 0.f;
        s.max_det = 0.f;
        return s;
    }
    const size_t n = (size_t)covs.h * (size_t)covs.w;
    for (size_t i = 0; i < n; ++i) {
        const f32* c = &covs.cov[i * 4u];
        f32 det = c[0] * c[3] - c[1] * c[1];
        if (!std::isfinite(det)) {
            ++s.det_nonfinite;
            continue;
        }
        s.min_det = std::min(s.min_det, det);
        s.max_det = std::max(s.max_det, det);
        if (det <= 0.f) ++s.det_nonpositive;
        else if (det < 1e-12f) ++s.det_tiny;
    }
    if (!std::isfinite(s.min_det)) s.min_det = 0.f;
    if (!std::isfinite(s.max_det)) s.max_det = 0.f;
    return s;
}

struct MergeDebugStats {
    size_t pixels = 0;
    size_t channel_zero[3] = {0, 0, 0};
    size_t channel_tiny[3] = {0, 0, 0};
    size_t channel_nonfinite[3] = {0, 0, 0};
    size_t all_zero = 0;
    size_t only_green = 0;
    f32 min_den[3] = {
        std::numeric_limits<f32>::infinity(),
        std::numeric_limits<f32>::infinity(),
        std::numeric_limits<f32>::infinity()
    };
    f32 max_den[3] = {
        -std::numeric_limits<f32>::infinity(),
        -std::numeric_limits<f32>::infinity(),
        -std::numeric_limits<f32>::infinity()
    };
    std::string samples;
    size_t sample_count = 0;
};

static bool analyze_merge_band(const Image& num, const Image& den, int y0,
                               MergeDebugStats& total) {
    constexpr f32 tiny = 1e-12f;
    bool suspicious_band = false;
    const int nch = std::min(3, den.c);
    for (int y = 0; y < den.h; ++y) {
        for (int x = 0; x < den.w; ++x) {
            ++total.pixels;
            f32 d[3] = {0.f, 0.f, 0.f};
            f32 n[3] = {0.f, 0.f, 0.f};
            bool bad_pixel = false;
            for (int ch = 0; ch < nch; ++ch) {
                d[ch] = den.at(y, x, ch);
                n[ch] = num.at(y, x, ch);
                if (std::isfinite(d[ch])) {
                    total.min_den[ch] = std::min(total.min_den[ch], d[ch]);
                    total.max_den[ch] = std::max(total.max_den[ch], d[ch]);
                    if (d[ch] == 0.f) {
                        ++total.channel_zero[ch];
                        bad_pixel = true;
                    } else if (d[ch] > 0.f && d[ch] < tiny) {
                        ++total.channel_tiny[ch];
                        bad_pixel = true;
                    }
                } else {
                    ++total.channel_nonfinite[ch];
                    bad_pixel = true;
                }
            }
            const bool r_bad = nch > 0 && (!std::isfinite(d[0]) || d[0] <= tiny);
            const bool g_ok = nch > 1 && std::isfinite(d[1]) && d[1] > tiny;
            const bool b_bad = nch > 2 && (!std::isfinite(d[2]) || d[2] <= tiny);
            const bool all_bad = (nch == 1)
                ? r_bad
                : (r_bad && (!g_ok) && b_bad);
            const bool only_g = (nch >= 3 && r_bad && g_ok && b_bad);
            if (all_bad) {
                ++total.all_zero;
                bad_pixel = true;
            }
            if (only_g) {
                ++total.only_green;
                bad_pixel = true;
            }
            if (bad_pixel) {
                suspicious_band = true;
                if (total.sample_count < 2000) {
                    char line[320];
                    std::snprintf(line, sizeof(line),
                        "y=%d x=%d den=(%.9g,%.9g,%.9g) num=(%.9g,%.9g,%.9g)\n",
                        y0 + y, x, d[0], d[1], d[2], n[0], n[1], n[2]);
                    total.samples += line;
                    ++total.sample_count;
                }
            }
        }
    }
    return suspicious_band;
}

static void append_image_summary(std::ostringstream& ss, const char* name, const Image& im) {
    DebugImageStats s = image_stats(im);
    ss << name << " shape=" << im.h << "x" << im.w << "x" << im.c
       << " min=" << s.min_v << " max=" << s.max_v
       << " mean=" << s.mean << " nonfinite=" << s.nonfinite << "\n";
}

static void append_cov_summary(std::ostringstream& ss, const char* name, const CovField& covs) {
    DebugCovStats s = cov_stats(covs);
    ss << name << " shape=" << covs.h << "x" << covs.w
       << " det_min=" << s.min_det << " det_max=" << s.max_det
       << " det_nonfinite=" << s.det_nonfinite
       << " det_nonpositive=" << s.det_nonpositive
       << " det_tiny=" << s.det_tiny << "\n";
}

static void append_merge_summary(std::ostringstream& ss, const MergeDebugStats& s) {
    ss << "merge_pixels=" << s.pixels << "\n";
    const char* channel_name[3] = {"R", "G", "B"};
    for (int ch = 0; ch < 3; ++ch) {
        const f32 min_den = std::isfinite(s.min_den[ch]) ? s.min_den[ch] : 0.f;
        const f32 max_den = std::isfinite(s.max_den[ch]) ? s.max_den[ch] : 0.f;
        ss << "den_ch" << ch << "_" << channel_name[ch]
           << " min=" << min_den
           << " max=" << max_den
           << " zero=" << s.channel_zero[ch]
           << " tiny=" << s.channel_tiny[ch]
           << " nonfinite=" << s.channel_nonfinite[ch] << "\n";
    }
    ss << "den_all_zero=" << s.all_zero << "\n";
    ss << "den_only_green=" << s.only_green << "\n";
    ss << "den_sample_count=" << s.sample_count << "\n";
    if (!s.samples.empty()) {
        ss << "den_samples\n";
        ss << s.samples;
    }
}

static void absorb_robustness_sum(Image& acc_rob, const Image& rob, bool& have) {
    if (!have) {
        acc_rob = Image(rob.h, rob.w, 1);
        acc_rob.data = rob.data;
        have = true;
        return;
    }
    for (size_t i = 0; i < rob.data.size(); ++i)
        acc_rob.data[i] += rob.data[i];
}

// rcam_mfm_merge_res: the mask is cached 8-bit (Mask8); dequantise (v/255) into the
// fp32 accumulator for the save-mask dump. Same running sum as absorb_robustness_sum.
static void absorb_robustness_sum_u8(Image& acc_rob, const Mask8& m, bool& have) {
    if (m.empty()) return;
    const size_t n = m.data.size();
    if (!have) {
        acc_rob = Image(m.h, m.w, 1);
        for (size_t i = 0; i < n; ++i) acc_rob.data[i] = (f32)m.data[i] * (1.f / 255.f);
        have = true;
        return;
    }
    for (size_t i = 0; i < n && i < acc_rob.data.size(); ++i)
        acc_rob.data[i] += (f32)m.data[i] * (1.f / 255.f);
}

// Split the same sum by which motion prior scored each pixel. sel is 1 where
// the strict s1 applied and 0 where s2 did, so the two accumulators partition
// the robustness exactly: acc_s1 + acc_s2 == acc_rob, pixel for pixel.
static void absorb_robustness_split(Image& acc_s1, Image& acc_s2,
                                    const Image& rob, const Image& sel, bool& have) {
    if (sel.data.size() != rob.data.size()) return;
    if (!have) {
        acc_s1 = Image(rob.h, rob.w, 1);
        acc_s2 = Image(rob.h, rob.w, 1);
        have = true;
    }
    for (size_t i = 0; i < rob.data.size(); ++i) {
        const f32 on_s1 = sel.data[i];
        acc_s1.data[i] += rob.data[i] * on_s1;
        acc_s2.data[i] += rob.data[i] * (1.f - on_s1);
    }
}

static void build_robustness_sum(const std::vector<CachedCompFrame>& cached,
                                 const std::vector<CachedCompMeta>& cached_meta,
                                 bool stream_comp_raw,
                                 Image& acc_rob, bool& have) {
    if (stream_comp_raw) {
        for (const CachedCompMeta& meta : cached_meta)
            if (!meta.rob8.empty()) absorb_robustness_sum_u8(acc_rob, meta.rob8, have);
            else                    absorb_robustness_sum(acc_rob, meta.rob, have);
    } else {
        for (const CachedCompFrame& fc : cached)
            if (!fc.rob8.empty()) absorb_robustness_sum_u8(acc_rob, fc.rob8, have);
            else                  absorb_robustness_sum(acc_rob, fc.rob, have);
    }
}

// dng_rows_done: the caller has already produced this band's 16-bit rows (the
// GPU normalise wrote them straight out of the accumulator), so there is
// nothing to encode here and only the sparse preview sample is left.
// One preview sample, from NORMALIZED camera RGB.
//
// Shared by the num/den path and the fused merge, which hands back exactly these
// three values for the sampled pixels because it never stores num/den. Keeping
// one copy is what makes the two thumbnails identical rather than merely similar.
static void preview_store_sample(Image& preview, int py, int px,
                                 f32 cn0, f32 cn1, f32 cn2,
                                 const Config& work, int nch) {
    auto to_srgb = [](f32 v) {
        v = clampf(v, 0.f, 1.f);
        return v <= 0.0031308f ? 12.92f * v : 1.055f * std::pow(v, 1.f / 2.4f) - 0.055f;
    };
    const bool bake = work.bake_srgb && nch >= 3;
    const f32* m = work.cam_to_srgb;
    const f32 wb0 = work.raw_prewhitened ? 1.f : work.white_balance[0];
    const f32 wb1 = work.raw_prewhitened ? 1.f : work.white_balance[1];
    const f32 wb2 = work.raw_prewhitened ? 1.f : work.white_balance[2];
    const bool prev_color = !bake && nch >= 3 && work.has_cam_to_srgb;

    f32 lin0, lin1, lin2;
    if (bake) {
        const f32 wr = cn0 * wb0, wg = cn1 * wb1, wbv = cn2 * wb2;
        lin0 = m[0] * wr + m[1] * wg + m[2] * wbv;
        lin1 = m[3] * wr + m[4] * wg + m[5] * wbv;
        lin2 = m[6] * wr + m[7] * wg + m[8] * wbv;
    } else if (nch >= 3) {
        lin0 = cn0; lin1 = cn1; lin2 = cn2;
    } else {
        lin0 = lin1 = lin2 = cn0;
    }

    f32 preview_lin[3] = {lin0, lin1, lin2};
    if (prev_color) {
        const f32 wr = cn0 * wb0, wg = cn1 * wb1, wbv = cn2 * wb2;
        preview_lin[0] = m[0] * wr + m[1] * wg + m[2] * wbv;
        preview_lin[1] = m[3] * wr + m[4] * wg + m[5] * wbv;
        preview_lin[2] = m[6] * wr + m[7] * wg + m[8] * wbv;
    } else if (!bake && nch >= 3) {
        preview_lin[0] = cn0 * wb0;
        preview_lin[1] = cn1 * wb1;
        preview_lin[2] = cn2 * wb2;
    }

    if (preset_lut_enabled()) {
        // The LUT was fitted from the DNG's linear values straight to final sRGB,
        // so it already contains white balance, the colour matrix and gamma. Feed
        // it the unmodified merge rather than the matrixed preview_lin above, or
        // those steps get applied twice.
        const f32 dng_lin[3] = {lin0, lin1, lin2};
        f32 srgb[3];
        preset_lut_apply(dng_lin, srgb);
        for (int k = 0; k < 3; ++k)
            preview.at(py, px, k) = clampf(srgb[k], 0.f, 1.f);
    } else {
        for (int k = 0; k < 3; ++k)
            preview.at(py, px, k) = to_srgb(clampf(preview_lin[k], 0.f, 1.f));
    }
}

static void encode_band_rows_ptr(const f32* nump, const f32* denp, int y0, int bh,
                                 const Config& work, int nch, Image& preview, float pscale,
                                 int ph, int pw, int Ws, std::vector<uint16_t>& row16,
                                 bool dng_rows_done = false) {
    // Same num/den → RGB16 math as before; pointer loops + sparse preview only.
    auto to_srgb = [](f32 v) {
        v = clampf(v, 0.f, 1.f);
        return v <= 0.0031308f ? 12.92f * v : 1.055f * std::pow(v, 1.f / 2.4f) - 0.055f;
    };
    const int x_step = std::max(1, (int)std::ceil(1.f / std::max(pscale, 1e-6f)));
    // Preview is UI-only; sample a bit more sparsely (DNG pixels unchanged).
    const int y_step = std::max(1, x_step);
    const bool bake = work.bake_srgb && nch >= 3;
    const f32* m = work.cam_to_srgb;
    // Pre-whitened RAW already has WB baked in (Python utils_dng order).
    const f32 wb0 = work.raw_prewhitened ? 1.f : work.white_balance[0];
    const f32 wb1 = work.raw_prewhitened ? 1.f : work.white_balance[1];
    const f32 wb2 = work.raw_prewhitened ? 1.f : work.white_balance[2];
    const bool prev_color = !bake && nch >= 3 && work.has_cam_to_srgb;
    // Un-white-balance the STORED rows only (Config::dng_store_unwhitened, for
    // highlight headroom); the preview keeps the white-balanced values.
    float sg[3];
    dng_unwhiten_gains(work, nch, sg);

#if defined(__APPLE__)
    // Dense DNG band on GPU (1:1); sparse preview stays on CPU below.
    const bool gpu_rgb = dng_rows_done ||
        metal_normalize_band_rgb16_ptr(nump, denp, bh, Ws, nch, work, row16);
#else
    const bool gpu_rgb = dng_rows_done;
    (void)dng_rows_done;
#endif
    uint16_t* outp = row16.data();
    if (!gpu_rgb) {
        row16.resize((size_t)bh * (size_t)Ws * 3u);
        outp = row16.data();
    }

    // num/den -> linear camera RGB for one output pixel. Shared by the dense and
    // sparse passes below so the two cannot drift apart.
    struct Lin { f32 cn0, cn1, cn2, l0, l1, l2; };
    auto load_linear = [&](size_t pi) -> Lin {
        Lin r;
        f32 d0 = denp[pi];
        r.cn0 = (d0 > 0.f) ? nump[pi] / d0 : 0.f;
        r.cn1 = 0.f;
        r.cn2 = 0.f;
        if (nch >= 2) {
            f32 d1 = denp[pi + 1];
            r.cn1 = (d1 > 0.f) ? nump[pi + 1] / d1 : 0.f;
        }
        if (nch >= 3) {
            f32 d2 = denp[pi + 2];
            r.cn2 = (d2 > 0.f) ? nump[pi + 2] / d2 : 0.f;
        }
        if (bake) {
            f32 wr = r.cn0 * wb0, wg = r.cn1 * wb1, wbv = r.cn2 * wb2;
            r.l0 = m[0] * wr + m[1] * wg + m[2] * wbv;
            r.l1 = m[3] * wr + m[4] * wg + m[5] * wbv;
            r.l2 = m[6] * wr + m[7] * wg + m[8] * wbv;
        } else if (nch >= 3) {
            r.l0 = r.cn0; r.l1 = r.cn1; r.l2 = r.cn2;
        } else {
            r.l0 = r.l1 = r.l2 = r.cn0;
        }
        return r;
    };

    auto store_preview = [&](int py, int px, const Lin& v) {
        preview_store_sample(preview, py, px, v.cn0, v.cn1, v.cn2, work, nch);
    };

    if (gpu_rgb) {
        // The dense DNG rows are already done on the GPU, so all that is left is
        // the sparse preview sample -- 252 x 15 pixels of an 8064 x 480 band at a
        // 256px preview. Walking all 3.9M pixels of the band and testing
        // x % x_step to discard 99.9% of them cost 48.8M iterations and 48.8M
        // integer modulos per burst. Stride straight to the sampled pixels: the
        // same (py, px) set, the same values, nothing else read.
        const int first = (y_step - (y0 % y_step)) % y_step;
        const int nrows = (bh > first) ? ((bh - first + y_step - 1) / y_step) : 0;
        parallel_rows(nrows, work.num_threads, [&](int k) {
            const int i = first + k * y_step;
            if (i >= bh) return;
            const int gy = y0 + i;
            const int py = std::min(ph - 1, (int)(gy * pscale));
            const size_t row_off = (size_t)i * (size_t)Ws * (size_t)nch;
            for (int x = 0; x < Ws; x += x_step) {
                const int px = std::min(pw - 1, (int)(x * pscale));
                store_preview(py, px, load_linear(row_off + (size_t)x * (size_t)nch));
            }
        });
        return;
    }

    parallel_rows(bh, work.num_threads, [&](int i) {
        const int gy = y0 + i;
        const bool do_prev_row = ((gy % y_step) == 0);
        const int py = std::min(ph - 1, (int)(gy * pscale));
        const size_t row_off = (size_t)i * (size_t)Ws * (size_t)nch;
        for (int x = 0; x < Ws; ++x) {
            const Lin v = load_linear(row_off + (size_t)x * (size_t)nch);
            const f32 v0 = bake ? to_srgb(v.l0) : clampf(v.l0 * sg[0], 0.f, 1.f);
            const f32 v1 = bake ? to_srgb(v.l1) : clampf(v.l1 * sg[1], 0.f, 1.f);
            const f32 v2 = bake ? to_srgb(v.l2) : clampf(v.l2 * sg[2], 0.f, 1.f);
            const size_t base = ((size_t)i * (size_t)Ws + (size_t)x) * 3u;
            outp[base + 0] = (uint16_t)(v0 * 65535.f + 0.5f);
            outp[base + 1] = (uint16_t)(v1 * 65535.f + 0.5f);
            outp[base + 2] = (uint16_t)(v2 * 65535.f + 0.5f);
            if (do_prev_row && (x % x_step) == 0)
                store_preview(py, std::min(pw - 1, (int)(x * pscale)), v);
        }
    });
}

// RCam 8.4 merge (Config::rcam84_merge_active): rows [y0, y0 + bh) of RCam 8.4's normalised merge (rob84s, via the
// shot) through the same encoder as the app's num / den bands (den = 1).
static bool encode_merge84_band(const rob84s::Shot& shot, int y0, int bh, const Config& work, int nch,
                                Image& preview, float pscale, int ph, int pw, int Ws,
                                std::vector<uint16_t>& row16, std::string* why) {
    const int mw = rob84s::out_w(shot), mh = rob84s::out_h(shot);
    if (nch != 3 || mw != Ws || y0 + bh > mh) {
        if (why) *why = "8.4 merge grid " + std::to_string(mw) + "x" + std::to_string(mh) + " differs from the output";
        return false;
    }
    std::vector<f32> num((size_t)bh * (size_t)Ws * 3u);
    if (!rob84s::merged_rows(shot, y0, bh, num.data(), nullptr, why)) return false;
    const std::vector<f32> den(num.size(), 1.f);
    if (row16.size() < num.size()) row16.resize(num.size());
    encode_band_rows_ptr(num.data(), den.data(), y0, bh, work, nch, preview, pscale, ph, pw, Ws, row16);
    return true;
}

// Banded callers hold a band-shaped image; the online caller holds the whole
// accumulator and offsets a row into it.
static void encode_band_rows(const Image& num_band, const Image& den_band, int y0, int bh,
                             const Config& work, int nch, Image& preview, float pscale,
                             int ph, int pw, int Ws, std::vector<uint16_t>& row16) {
    encode_band_rows_ptr(num_band.data.data(), den_band.data.data(), y0, bh,
                         work, nch, preview, pscale, ph, pw, Ws, row16);
}

// Working set of each merge architecture, so the cheaper one can be picked
// rather than assumed. Banded keeps every frame's flow/cov/robustness (and the
// Bayer too unless it is spilled) alive across the whole merge; online keeps
// one accumulator sized to the output plus the single frame in flight.
//
// "Flat in frame count" is not automatically "smaller": the online accumulator
// scales with OUTPUT pixels, so at 2x it costs 4x what it does at 1x and loses
// to banding until the burst is long.
// Frames committed per command buffer.
//
// One. Committing several together lets merge_flush_pending reach the fusion
// threshold in metal_gpu.mm, so a group shares one read-modify-write of the
// accumulator instead of one each -- worth roughly 700ms across a 15-frame
// burst at 48 MP. But each queued frame's GPU upload stays alive until the
// commit, and the online accumulator is already resident alongside the whole
// analysis working set, so those frames land directly on the peak. Three extra
// frames are 313MB on a ceiling that decides whether online is usable at all.
//
// Memory wins: the ceiling is what does not move with burst length, and the
// traffic cost is spread across a burst already running for seconds.
static constexpr int kOnlineFuse = 1;


// Burst length at or above which the merge goes online.
static constexpr int kOnlineMinFrames = 6;

static bool choose_online_merge(int mode, int Hs, int Ws, int nch, int n,
                                bool spill, int band_rows, int raw_h, int raw_w,
                                bool fft_grey) {
    if (mode == 1) return false;              // forced banded
    if (mode == 2) return true;               // forced online

    if (n < kOnlineMinFrames) return false;

    const size_t f = sizeof(f32);
    const size_t raw = (size_t)raw_h * (size_t)raw_w * f;
    const size_t half = (size_t)(raw_h / 2) * (size_t)(raw_w / 2);
    const size_t covs = half * 4 * f;
    const size_t rob = half * f;
    // What one comparison frame costs across the whole banded merge.
    //
    // Not reduced by spilling. Spilling writes the host Bayer to disk, but the
    // frame has already been uploaded to the GPU by metal_merge_prefetch_frame
    // and stays there so every band can reuse it -- and on unified memory that
    // is the same RAM. Charging only covs+rob here understated a 13-frame burst
    // by 528MB, which was enough to pick banding and then peak at 2144MB.
    (void)spill;
    const size_t frame = raw + covs + rob;
    const size_t in_flight = frame;

    // Reference-side state that survives into the merge.
    const size_t fixed = raw + covs + rob;
    // Reference-side state released only when the analysis loop ends: the grey,
    // its pyramid, the local statistics, the FFT scratch, and the frame being
    // decoded plus the one prefetched behind it.
    //
    // This term is why the comparison below is between peaks and not between
    // merge working sets. Online allocates its accumulator on the first frame,
    // which is inside the analysis loop, so the accumulator and all of this are
    // resident at the same time -- they never were under banding, where the
    // accumulator is band-sized and only appears after this has been freed.
    // Ignoring the overlap is what put a 48 MP burst at 2240 MB.
    const size_t temp = half * f                 // grey
                      + half * f * 4 / 3         // pyramid
                      + 2 * half * 3 * f         // means + vars, 3 channels
                      // The FFT grey needs a full-res complex scratch; the 2x2
                      // Bayer quad grey does not, and that 93MB at 12MP sits
                      // directly on the online peak because it is alive while
                      // the accumulator is.
                      + (fft_grey ? raw * 2 : 0)
                      + raw * 2;                 // current + prefetched frame

    const size_t acc_full = (size_t)Hs * Ws * nch * f * 2;
    // Bands exist twice over: the double-buffered host images the encoder reads
    // and the matching pair of GPU accumulator slots, plus the two staging
    // buffers of 16-bit output rows.
    const size_t band_host = (size_t)band_rows * Ws * nch * f * 2 * 2;
    const size_t band_acc = band_host * 2 + (size_t)band_rows * Ws * 3 * 2 * 2;
    const size_t frames = (size_t)std::max(0, n - 1) * frame;

    const size_t banded_peak = std::max(fixed + temp + frames, fixed + band_acc + frames);
    const size_t online_peak = fixed + temp + acc_full
                             + (size_t)kOnlineFuse * in_flight;
    if (online_peak >= banded_peak) return false;

    // Hard fallback: if the peak will not fit at all, banding is the only thing
    // that runs. 0 means the query is unavailable, i.e. no known constraint.
    const uint64_t avail = prof_available_bytes();
    constexpr uint64_t kOnlineHeadroom = 400ull * 1024ull * 1024ull;
    if (avail != 0 && (uint64_t)online_peak + kOnlineHeadroom > avail) return false;
    return true;
}

// Global pre-alignment transform for one comparison frame: homography
// (Config::global_homography_enabled) or rigid ISA/gyro seed + sub-pixel LK
// refine (Config::isa_prealign_enabled / gyro_prealign_enabled), both gated to
// the full-resolution host grey. Returns the transform H (lr/raw coords), whether
// a warp applies, and the warped grey. DETERMINISTIC in (ref_grey, comp_grey,
// work, frame_index) -- the trajectory-consensus pre-pass and the main analyze
// loop both call this so they pre-align each frame identically, and the residual
// the consensus measures is the same residual the per-tile match cleans up.
struct GlobalWarp {
    f32 H[9] = {1.f, 0.f, 0.f, 0.f, 1.f, 0.f, 0.f, 0.f, 1.f};
    bool warped = false;
    Image warped_grey;   // populated only when warped
};

// Config::align_grid_offset_enabled applies only when every stage that reads the flow tiles reads them through the
// offset: the merge, the standard robustness (the Dodgson-upscaled raw-resolution mask, and the guide-resolution
// one) and the RCam robustness (CPU and Metal). Any other flow reader -- the RCam unblocker / structure match /
// merge-resolution / bilinear-upscale options, HF-artifact rejection, NN masks, bilinear / affine / dense flow, flow
// refinements, consensus, FB confidence, global pre-alignment -- switches it off.
static bool grid_offset_supported(const Config& w) {
    return w.align_grid_offset_enabled && w.bayer_mode && w.grey_method == GreyMethod::FFT &&
           !(w.robustness_rcam_enabled && (w.rcam_unblocker_enabled || w.rcam_mfm_merge_res ||
                                           w.rcam_mfm_bilinear_upscale)) &&
           !w.hf_artifact_removal_enabled &&
           !w.rcam_flow_bilinear_active() && !w.affine_flow_enabled && !w.dense_flow_enabled &&
           !w.halftile_refine_enabled && !w.feat_metric_refine_enabled && !w.flow_consensus_enabled &&
           !w.fb_conf_enabled && !w.fb_consensus_enabled && !w.rob_mask_nn_enabled && !w.cref_enabled &&
           !w.hfnn_enabled && !w.mann_enabled && !w.robust_nn_enabled && !w.rcam_structure_match &&
           !w.global_homography_enabled && !w.isa_prealign_enabled && !w.gyro_prealign_enabled &&
           !w.flow_fb_consistency_enabled && !w.lk_every_level_enabled && !w.bm_subpixel_enabled;
}

static GlobalWarp estimate_global_warp(const Image& ref_grey, const Image& comp_grey,
                                       int raw_h, int raw_w, int frame_index,
                                       const Config& work) {
    GlobalWarp g;
    const bool full_res =
        comp_grey.h == raw_h && comp_grey.w == raw_w &&
        ref_grey.h == raw_h && ref_grey.w == raw_w &&
        ref_grey.data.size() == (size_t)ref_grey.h * ref_grey.w * ref_grey.c &&
        comp_grey.data.size() == (size_t)comp_grey.h * comp_grey.w * comp_grey.c;
    if (!full_res) return g;
    if (work.global_homography_enabled) {
        estimate_global_homography(ref_grey, comp_grey, work, g.H);
        g.warped_grey = warp_grey_by_homography(comp_grey, g.H);
        g.warped = true;
        return g;
    }
    if (work.isa_prealign_enabled || work.gyro_prealign_enabled) {
        float idx = 0.f, idy = 0.f, irot = 0.f;
        bool seeded = false;
        f32 gdx = 0.f, gdy = 0.f, grot = 0.f;
        if (work.gyro_seed_for(frame_index, gdx, gdy, grot)) {
            idx = gdx; idy = gdy; irot = grot; seeded = true;
        } else if (work.isa_prealign_enabled) {
            seeded = estimate_isa_prealign(ref_grey, comp_grey, work, idx, idy, irot);
        }
        if (seeded) {
            refine_global_rigid_seed(ref_grey, comp_grey, work, idx, idy, irot);
            const f32 cx = 0.5f * (f32)(ref_grey.w - 1);
            const f32 cy = 0.5f * (f32)(ref_grey.h - 1);
            const f32 cs = std::cos(irot), sn = std::sin(irot);
            g.H[0] = cs; g.H[1] = -sn; g.H[2] = cx + idx - cs * cx + sn * cy;
            g.H[3] = sn; g.H[4] =  cs; g.H[5] = cy + idy - sn * cx - cs * cy;
            g.H[6] = 0.f; g.H[7] = 0.f; g.H[8] = 1.f;
            g.warped_grey = warp_grey_by_homography(comp_grey, g.H);
            g.warped = true;
        }
    }
    return g;
}

// ---- build-105 NN mask refiner: multi-frame consensus pre-pass -------------
//
// The net's key feature is each comparison frame's deviation from the mean of
// ALL aligned comparison greys -- a signal that does not exist until every
// frame is aligned, hence a 2-pass. This standalone pass decodes + greys +
// aligns each comparison frame exactly as the main loop does (same
// estimate_global_warp + align + flow_to_raw_tile_grid), warps its grey into
// the reference frame, and accumulates the per-pixel mean. It touches none of
// the merge/residency state (align() is a self-contained call), so it is a
// pure addition gated on Config::rob_mask_nn_enabled. Returns an empty Image on
// any failure -> the refine then no-ops. CPU/harness only in this build (see
// the call site); the device Metal twin consumes the same consensus next.
static f32 sample_bilinear_clamp_1ch(const Image& im, f32 y, f32 x) {
    if (im.h <= 0 || im.w <= 0) return 0.f;
    y = std::min(std::max(y, 0.f), (f32)(im.h - 1));
    x = std::min(std::max(x, 0.f), (f32)(im.w - 1));
    const int y0 = (int)y, x0 = (int)x;
    const int y1 = std::min(y0 + 1, im.h - 1), x1 = std::min(x0 + 1, im.w - 1);
    const f32 fy = y - (f32)y0, fx = x - (f32)x0;
    const f32 t = im.at(y0, x0) + (im.at(y0, x1) - im.at(y0, x0)) * fx;
    const f32 b = im.at(y1, x0) + (im.at(y1, x1) - im.at(y1, x0)) * fx;
    return t + (b - t) * fy;
}

// aligned(p) = comp_grey sampled at the merge's comp position H*(p + flow(p)),
// in grey coords (FFT path: grey == raw). Nearest tile flow, bilinear sample.
static Image warp_comp_grey_to_ref(const Image& comp_grey, const FlowField& flow,
                                   int tile_size, int num_threads) {
    Image out(comp_grey.h, comp_grey.w, 1);
    const int ny = flow.ny, nx = flow.nx;
    parallel_rows(comp_grey.h, num_threads, [&](int y) {
        const int ty = (ny > 0 && tile_size > 0) ? std::min(y / tile_size, ny - 1) : 0;
        for (int x = 0; x < comp_grey.w; ++x) {
            f32 fx = 0.f, fy = 0.f;
            if (ny > 0 && nx > 0 && tile_size > 0) {
                const int tx = std::min(x / tile_size, nx - 1);
                fx = flow.dx(ty, tx); fy = flow.dy(ty, tx);
            }
            f32 cx = (f32)x + fx, cy = (f32)y + fy;
            if (flow.has_global_h) {
                f32 hx, hy; apply_homography(flow.global_h, cx, cy, hx, hy);
                cx = hx; cy = hy;
            }
            out.at(y, x) = sample_bilinear_clamp_1ch(comp_grey, cy, cx);
        }
    });
    return out;
}

// Box-average a single-channel grey by an integer factor D (decimate-style),
// for the dense-flow solve (keeps its working set ~1/D^2 of the full FFT grey
// so it fits device memory). Returns the grey unchanged for D<=1.
static Image downsample_box_grey(const Image& g, int D) {
    if (D <= 1 || g.h < D || g.w < D) return g;
    const int gh = g.h / D, gw = g.w / D;
    Image out(gh, gw, 1);
    const f32 inv = 1.f / (f32)(D * D);
    parallel_rows(gh, 0, [&](int y) {
        for (int x = 0; x < gw; ++x) {
            f32 s = 0.f;
            for (int dy = 0; dy < D; ++dy)
                for (int dx = 0; dx < D; ++dx)
                    s += g.at(y * D + dy, x * D + dx);
            out.at(y, x) = s * inv;
        }
    });
    return out;
}

static Image compute_mask_nn_consensus(const RawFrameLoaderFn& loader,
                                       const std::vector<int>& comp_indices,
                                       const Image& ref_grey, const Pyramid& ref_pyr,
                                       int tile_size, int cons_ts,
                                       int ref_h, int ref_w, Config& work) {
    if (ref_grey.h <= 0 || ref_grey.w <= 0) return Image();
    std::vector<double> sum((size_t)ref_grey.h * ref_grey.w, 0.0);
    int cnt = 0;
    for (int pos = 0; pos < (int)comp_indices.size(); ++pos) {
        const int k = comp_indices[(size_t)pos];
        Image comp = loader(k, work, false, ref_h, ref_w);
        if (comp.h <= 0 || comp.w <= 0) continue;
        Image comp_grey = compute_grey(comp, work.bayer_mode, work.grey_method);
        GlobalWarp gw = estimate_global_warp(ref_grey, comp_grey, comp.h, comp.w, k, work);
        const Image* align_comp = gw.warped ? &gw.warped_grey : &comp_grey;
        FlowField flow = align(ref_pyr, ref_grey, *align_comp, work, tile_size, 0.f, 0.f, 0.f);
        flow = flow_to_raw_tile_grid(flow, comp.h, comp.w, comp_grey.h, comp_grey.w,
                                     cons_ts, work.r_Mt, work.num_threads,
                                     work.grey_tile_size(cons_ts));
        if (gw.warped) { for (int i = 0; i < 9; ++i) flow.global_h[i] = gw.H[i]; flow.has_global_h = true; }
        // The consensus is built from the flow the merge will use (RCam: 3x3 median).
        if (work.robustness_rcam_enabled) median3x3_tile_flow(flow);
        Image aligned = warp_comp_grey_to_ref(comp_grey, flow, cons_ts, work.num_threads);
        if (aligned.h != ref_grey.h || aligned.w != ref_grey.w) continue;
        for (size_t i = 0; i < sum.size(); ++i) sum[i] += (double)aligned.data[i];
        ++cnt;
    }
    if (cnt <= 0) return Image();
    Image con(ref_grey.h, ref_grey.w, 1);
    const double inv = 1.0 / (double)cnt;
    for (size_t i = 0; i < sum.size(); ++i) con.data[i] = (f32)(sum[i] * inv);
    return con;
}

} // namespace

// RawLens MFSR adapter (rawlens_pipeline.cpp): the same preview sample as every other path.
void rawlens_preview_store_sample(Image& preview, int py, int px, f32 cn0, f32 cn1, f32 cn2,
                                  const Config& work, int nch) {
    preview_store_sample(preview, py, px, cn0, cn1, cn2, work, nch);
}

static Image process_burst_loader_to_dng_impl(int frame_count, const RawFrameLoaderFn& loader_in,
                                              const Config& cfg, const std::string& dng_path,
                                              const ProgressFn& progress, int maxPreviewDim,
                                              int* ref_index_out) {
    if (frame_count < 2 || !loader_in) return Image();
    // Every frame of the burst comes through this loader (reference, prealign thumbnails, analysis and merge
    // passes), so brightness matching here covers the DNG and ZSL paths alike. The gain is the ratio of the
    // frames' own exposure metadata (shutter x ISO), one gain for all channels; nothing happens when either
    // frame lacks it or the exposures are equal (locked bursts). The reference is the most recent reference
    // load (frame 0 first, then the selected reference).
    float exp_ref_med[4] = {0.f, 0.f, 0.f, 0.f}, exp_ref_max[4] = {0.f, 0.f, 0.f, 0.f};
    f32 exp_ref = 0.f;
    const RawFrameLoaderFn loader = [&](int index, Config& c, bool is_reference, int crop_h, int crop_w) {
        Image im = loader_in(index, c, is_reference, crop_h, crop_w);
        if (!cfg.exposure_match_enabled || im.h <= 0) return im;
        if (is_reference) {
            exp_ref = im.exposure;
            if (exp_ref > 0.f) raw_site_stats(im, exp_ref_med, exp_ref_max);
        } else if (exp_ref > 0.f && im.exposure > 0.f) {
            const float g = std::min(1.5f, std::max(0.67f, exp_ref / im.exposure));
            if (std::fabs(g - 1.f) > 0.002f) {
                // Brightened pixels are capped at each CFA site's SATURATION: the loader delivers
                // (v - black) / (white - black) * wb[c] / wb[G], so a saturated site sits at wb[c] / wb[G].
                // (Capping at the reference's observed per-site maximum instead - scene content, sampled
                // on a sparse grid, different for every site - clipped bright areas of the brightened frames
                // at four unrelated levels and tinted highlights cyan / purple in the merged DNG.)
                float sat[4];
                const bool wb_ok = std::isfinite(c.white_balance[1]) && c.white_balance[1] > 0.f;
                for (int s = 0; s < 4; ++s) {
                    int col = (int)c.cfa.p[s / 2][s % 2];
                    if (col < 0) col = 0;
                    if (col > 2) col = 1;
                    const bool ok = wb_ok && std::isfinite(c.white_balance[col]) && c.white_balance[col] > 0.f;
                    sat[s] = ok ? c.white_balance[col] / c.white_balance[1] : exp_ref_max[s];
                }
                apply_raw_gain(im, g, sat);
                im.raw_gain = g;   // RCam robustness recovers sensor values through it when it has no copy (Image::dn)
            }
        }
        return im;
    };

    prof_reset();
    prof_mark_memory("burst:begin");
    const double t_burst = prof_now_ms();

    Config work = cfg;
    // RCam robustness section options: only while RCam robustness is on
    if (!(work.robustness_enabled && work.robustness_rcam_enabled)) {
        work.ref_demosaic_hard = false;
        work.blur_drop_enabled = false;
    }
    // RCam robustness toggle = RCam 6.3.017 MFM's exact robustness (core/rob63s). Only the robustness changes: the
    // older RCam operator's knobs that reach the merge or the flow are pinned off (the 6.3 weight is graded on the tile
    // flow the merge reads, nearest per tile), and rcam_mfm_raw_res keeps the frames' host pixels / the non-resident
    // merge, which uploads the 6.3 mask with its fetch table. If rob63s cannot run on this burst, the burst fails (below).
    work.rob63s_mask_uv = false;
    if (work.robustness_enabled && work.robustness_rcam_enabled) {
        work.rcam_mfm_merge_res = false;
        work.rcam_mfm_bilinear_upscale = false;
        work.rcam_mfm_flow_bilinear = false;
        work.rcam_unblocker_enabled = false;
        work.rcam_structure_match = false;
        work.rcam_mfm_raw_res = true;
        work.merge_robustness_bilinear = false;
        work.robustness_guide_res_bilinear = false;
        work.rob63s_mask_uv = true;
    }
    // "RCam 6.3 Alignment (exact)" (Config::rcam63_align_enabled): only with the RCam robustness (rob63s). The comparison
    // frames' flow is then RCam 6.3's own aligner's (rob63s::align_frame) and reaches the robustness and the merge as RCam
    // 6.3's flow texture, so everything that reads THIS app's tile flow or seeds this app's aligner is pinned off: this
    // app's own per-frame grid offset mechanism (the 6.3 path ALWAYS applies RCam 8.4's grid jitter itself, in the 6.3
    // aligner and the frame's flow_scale_offset: rob63s::align_frame), the flow refinements, flow consensus / FB
    // confidence, the NN mask refiners and the global pre-alignment warps.
#if !defined(__APPLE__)
    // PC verification (environment variable ROB63S_INJECT_DIR): the same path, the 6.3 engine's exported flow textures
    // in place of the aligner's output (rob63s::inject_flow)
    if (work.rob63s_mask_uv && std::getenv("ROB63S_INJECT_DIR")) work.rcam63_align_enabled = true;
#endif
    if (!work.rob63s_mask_uv || !work.bayer_mode) work.rcam63_align_enabled = false;
#if defined(__APPLE__)
    // "Save Debug Data" (Config::rob63s_dump_dir): the Metal merge hashes its RCam fetch per frame into the same folder
    metal_set_fetch_probe_dir(work.rob63s_mask_uv ? work.rob63s_dump_dir : std::string());
#endif
    if (work.rcam63_align_enabled) {
        work.align_grid_offset_enabled = false;
        work.affine_flow_enabled = false;
        work.dense_flow_enabled = false;
        work.halftile_refine_enabled = false;
        work.feat_metric_refine_enabled = false;
        work.flow_consensus_enabled = false;
        work.fb_conf_enabled = false;
        work.fb_consensus_enabled = false;
        work.rob_mask_nn_enabled = false;
        work.cref_enabled = false;
        work.hfnn_enabled = false;
        work.mann_enabled = false;
        work.global_homography_enabled = false;
        work.isa_prealign_enabled = false;
        work.gyro_prealign_enabled = false;
    }
    // Save Reference pass: with a "Demosaic + Bicubic Reference" toggle on (hard or soft rule), the reference alone,
    // demosaiced everywhere -- the hard rule on, and (below) the identical copy contributes no merge weight, so no
    // pixel has comparison weight and every pixel takes the demosaic. With both toggles off, the pass is the plain
    // merge of the reference with its copy (each colour from its own Bayer samples), as before.
    const bool ref_pass_demosaic = work.internal_reference_pass && work.bayer_mode &&
                                   (work.ref_demosaic_hard || work.ref_demosaic_fallback);
    if (ref_pass_demosaic) work.ref_demosaic_hard = true;
    // The Save Reference pass demosaics the reference alone with this app's merge (no RCam 8.4 merge).
    if (ref_pass_demosaic) work.rcam84_merge_enabled = false;
    work.rcam84_merge_active = false;
    // The HF-artifact NN replaces the HF rejection rule (exclusive) on every mask path.
    if (work.hfnn_enabled) work.hf_artifact_removal_enabled = false;
    // The misalignment NN replaces all three (HF rule, HF NN, MFM Unblocker).
    if (work.mann_enabled) {
        work.hf_artifact_removal_enabled = false;
        work.hfnn_enabled = false;
        work.rcam_unblocker_enabled = false;
    }
    // Drives the reference-kernel enlargement; not a tuning knob.
    work.burst_frame_count = frame_count;
    // Raise the robustness threshold r_t at higher ISO: from ISO 100 up, noise
    // makes aligned tiles read as more different, so a larger threshold keeps
    // them merged. capture_iso comes from the reference frame's EXIF (0 when
    // unknown, e.g. imported files without the tag, which then keep the tuned
    // r_t). Applied here so it reaches both the CPU and Metal robustness.
    if (work.capture_iso >= 100.f) work.r_t = 0.25f;
    // A failed burst used to produce no hhsr_profile at all: the report is
    // written at the very end of this function and all thirteen error exits
    // return before it. That is backwards -- the runs worth a report are exactly
    // the ones that did not finish. This guard writes one on the way out unless
    // the success path already has.
    //
    // Declared before pref_fut and friends so it is destroyed LAST: a
    // std::future from std::async blocks in its destructor, so every worker has
    // joined by the time this reads `work`.
    bool prof_written = false;
    struct ProfOnExit {
        const bool* written;
        const Config* work;
        double t0;
        int n;
        ~ProfOnExit() {
            if (*written || !prof_enabled() || work->internal_reference_pass) return;
            char hdr[224];
            std::snprintf(hdr, sizeof(hdr),
                          "\nburst FAILED after %.1f ms over %d frames\n",
                          prof_now_ms() - t0, n);
            std::string prof = prof_report() + hdr;
            if (!work->debug_string_capture.empty())
                prof += "\n=== Metadata ===\n" + work->debug_string_capture + "\n";
            std::printf("%s", prof.c_str());
            std::fflush(stdout);
            prof_save_report(prof);
        }
    } prof_on_exit{&prof_written, &work, t_burst, frame_count};

    auto report = [&](const std::string& s, float f) { if (progress) progress(s, f); };
    const bool debug = debug_dumps_enabled();
    std::ostringstream debug_summary;
    if (debug) debug_summary << "cpp_debug_summary\n";

    report("Loading first frame", 0.02f);
    const double t_first = prof_now_ms();
    Image first_ref = loader(0, work, true, 0, 0);
    prof_add_cpu("ref:decode", prof_now_ms() - t_first);
    if (first_ref.h <= 0 || first_ref.w <= 0) return Image();

    const double t_prealign = prof_now_ms();
    PrealignPlan prealign = build_prealign_plan_from_first(
        frame_count, loader, work, first_ref, progress);
    prof_add_cpu("setup:prealign", prof_now_ms() - t_prealign);
    const int ref_index = std::max(0, std::min(frame_count - 1, prealign.reference_index));
    if (ref_index_out) *ref_index_out = ref_index;
    Image ref;
    if (ref_index == 0) {
        ref = std::move(first_ref);
    } else {
        report("Loading selected reference frame", 0.06f);
        ref = loader(ref_index, work, true, 0, 0);
        first_ref = Image();
    }
    if (ref.h <= 0 || ref.w <= 0) return Image();

    // MPSGraph compiles its FFT plan on first use (~1100ms at 12MP), and that
    // landed squarely on the reference grey. Start it here, as soon as the
    // dimensions are known, so it overlaps everything up to that point. Only a
    // partial hide -- the compile is longer than the work ahead of it -- so the
    // real fix is calling mps_fft_prewarm when the camera configures, well
    // before the shutter. Harmless when MPSGraph is unavailable.
    std::future<void> mps_warm = std::async(std::launch::async, [&]() {
        worker_qos();
        mps_fft_prewarm(ref.h, ref.w);
    });

    // The robustness mask's noise curves are a ~1e5-patch Monte Carlo per
    // brightness bin, per guide channel, plus the linear curve the status line
    // and SNR tuning read. Built lazily they landed on the first comparison
    // frame -- measured at roughly 3s of a 14.4s burst, and invisible in the
    // profile because comp:robustness averaged it over seven calls.
    //
    // They depend only on the reference frame's NoiseProfile, white balance and
    // CFA, all of which the loader has just written into `work`, so start them
    // here and let them overlap the reference grey, pyramid, statistics and
    // kernels. prewarm_noise_curves holds the curve-cache lock across its
    // build, so the first comparison frame waits for this rather than starting
    // the same Monte Carlo again.
    //
    // Detached with a Config COPY, not a reference: the loader takes Config by
    // non-const reference and comparison decodes write to it, and this must not
    // observe that. The noise fields are final now -- only the reference decode
    // fills them (FillReferenceMetadataFromRawFrame) -- so the copy carries the
    // same keys the burst will ask for.
    {
        Config curve_cfg = work;
        std::thread([curve_cfg]() {
            worker_qos();
            prewarm_noise_curves(curve_cfg);
        }).detach();
    }

    clear_align_ref_ica_cache();
    debug_dump_bin("cpp_raw_ref", ref.data.data(), ref.data.size());
    if (debug) append_image_summary(debug_summary, "raw_ref", ref);
    if (debug) {
        std::string listing = "ref_index=" + std::to_string(ref_index) + "\n";
        for (int i = 0; i < frame_count; ++i) {
            listing += std::to_string(i) + " provider_frame";
            if (i < (int)prealign.from_reference.size()) {
                const PrealignTransform& t = prealign.from_reference[(size_t)i];
                listing += " pre_dx=" + std::to_string(t.dx);
                listing += " pre_dy=" + std::to_string(t.dy);
                listing += " pre_angle_rad=" + std::to_string(t.angle);
                listing += " score=" + std::to_string(t.score);
            }
            listing += "\n";
        }
        debug_dump_text("cpp_burst_paths", listing);
    }
    // Prefetch state for the comparison decodes. The first one is launched
    // below, once SNR tuning has been joined.
    int pref_k = -1;
    std::future<Image> pref_fut;

    // Accumulated robustness. Summed inside the loop on the streamed path so
    // each frame's mask can be released as soon as it is on the GPU, rather
    // than every mask being held until after the loop.
    Image acc_rob;
    bool have_acc_rob = false;
    // The only consumers of the accumulated mask are the save-mask PGM export
    // and the debug summary, both off by default. Summing it regardless read and
    // rewrote a 3MP plane for every comparison frame to produce a value nothing
    // looked at -- and it is the one stage that still needs the mask on the
    // host, so gating it is what lets the mask stay GPU-resident.
    const bool want_acc_rob = cfg.robustness_save_mask || debug_dumps_enabled();
    // Same sum, partitioned by which motion prior scored each pixel. Debug only,
    // and only meaningful alongside the combined mask, so it follows the same
    // save flag. Accumulated in the loop for the same reason acc_rob is.
    const bool want_s_masks = false; // s1/s2 split-mask output removed
    Image acc_rob_s1, acc_rob_s2;
    bool have_acc_rob_split = false;

    const double t_snr = prof_now_ms();
    f32 ref_brightness = 0.f;
    // The SNR scan is a serial sum over 12.2M floats. It cannot be vectorized
    // (float addition is not associative) and must not be parallelized: its
    // result picks the alignment tile size and k_detail/k_denoise/D_th/D_tr, so
    // the summation order is load-bearing. What it can do is run while the GPU
    // computes the reference grey.
    //
    // Safe because the two touch disjoint state: compute_grey reads only
    // work.bayer_mode and work.grey_method, while tune_config_snr writes only
    // k_detail, k_denoise, D_th, D_tr and bm_tile_sizes. Distinct non-bitfield
    // members are separate memory locations, so there is no race, and the sum
    // itself is byte-for-byte the same sum in the same order.
    std::future<void> snr_fut = std::async(std::launch::async, [&]() {
        worker_qos();
        tune_config_snr(ref, work, &ref_brightness);
    });

    // Reference grey on the GPU, overlapping the scan above.
    report("Reference: grey + pyramid", 0.07f);
    prof_mark_memory("ref:start");
    const double t_ref_grey = prof_now_ms();
#if defined(__APPLE__)
    // Global homography estimation runs on the CPU and reads the grey pixels, so
    // the grey must be materialised host-side even on the resident GPU path.
    // Every feature that reads GREY PIXELS on the host must be in this set, or
    // on-device (where the grey is otherwise GPU-resident / header-only) its
    // host-side stage silently no-ops behind its own data-size guard:
    //   - global homography / ISA / gyro warp estimation (estimate_global_warp),
    //   - the measured per-tile affine (affine_ica_refine, build 89 -- without
    //     this it silently fell back to the inferred fit, which is also why the
    //     toggle "did almost nothing" on device),
    //   - the FB backward align and the trajectory-consensus coarse matches.
    metal_set_grey_force_host(work.global_homography_enabled ||
                              work.isa_prealign_enabled ||
                              work.gyro_prealign_enabled ||
                              work.affine_flow_enabled ||
                              work.flow_fb_consistency_enabled ||
                              work.flow_consensus_enabled ||
                              work.halftile_refine_enabled ||
                              work.dense_flow_enabled ||
                              work.feat_metric_refine_enabled ||
                              work.rob_mask_nn_enabled || work.cref_enabled ||
                              work.hfnn_enabled || work.mann_enabled ||
                              work.fb_conf_enabled || work.frame_drop_enabled ||
                              // per-frame grid offset: shifts the host greys
                              grid_offset_supported(work));
#endif
    // 460-main block matching circular-pads the reference before pyramid construction.
    // RCam 6.3 Alignment (exact) aligns on its own grey (core/rcam63/align) and turns off everything else that reads
    // this one (this app's aligner, flow refiners, consensus, NN masks, global pre-alignment), so it is built only for
    // the coarse frame gate (the full-resolution FFT grey is the burst's biggest setup cost otherwise).
    Image ref_grey;
    if (!work.rcam63_align_enabled || work.frame_drop_enabled)
        ref_grey = compute_grey(ref, work.bayer_mode, work.grey_method);
    debug_dump_bin("cpp_ref_grey", ref_grey.data.data(), ref_grey.data.size());

    prof_add_cpu("ref:grey(gpu)", prof_now_ms() - t_ref_grey);

    // Everything below needs the tuned tile size, so join here. Timed on its
    // own: this is the residual wait after the grey, not the scan's whole
    // duration. Previously this bucket and ref:grey+pyramid both spanned the
    // grey, so the two double-counted it and the report read as a regression.
    const double t_snr_join = prof_now_ms();
    snr_fut.get();
    prof_add_cpu("setup:snr-join(residual)", prof_now_ms() - t_snr_join);

    // The alignment tile size is final once the SNR scan is joined, and it sizes
    // the flow slices, so the residency buffers open here -- before the first
    // prefetch decode, which would otherwise miss its slice and fall back to the
    // host path for that one frame.
    const int frames_tile_size = work.bm_tile_sizes.empty() ? 16 : work.bm_tile_sizes[0];
    bool frames_resident = false;
#if defined(__APPLE__)
    // merge_arch == 2 is an explicit request for the online accumulator, which
    // consumes the reference covariances from a HOST CovField. Residency hands
    // those back dimensions-only, so the two cannot be combined -- an explicit
    // online run keeps the whole pre-residency path.
    // The NN mask refiner (Config::rob_mask_nn_enabled) refines the mask HOST-
    // side (the verified rob_mask_nn_refine), which needs the mask materialised
    // on the host, not left in a GPU slice. Residency is off by default anyway;
    // this makes it explicit so the refined host mask is what the banded merge
    // uploads -- the whole net path then runs host-side with no Metal kernel and
    // the device result is bit-identical to the CPU path.
    // The HF NN, the misalignment NN and the forward-backward confidence edit the HOST
    // mask. With RCam that mask is host-side anyway (RCam returns a host mask, and it is
    // pushed into the frame's slot by metal_frame_put_rob only AFTER those steps), so they
    // keep residency there; only the Wronski resident path (mask produced inside a GPU
    // slice, no host copy) still has to give it up for them.
    const bool host_mask_editors = work.hfnn_enabled || work.mann_enabled || work.fb_conf_enabled;
    frames_resident = (work.merge_arch != 2) && !work.rob_mask_nn_enabled && !work.cref_enabled &&
                      !(host_mask_editors && !work.robustness_rcam_enabled) &&
                      metal_frames_begin(frame_count, ref.h, ref.w,
                                         frames_tile_size, work);
    if (frames_resident) {
        // The reference decode kept its host pixels (tune_config_snr sums them,
        // the pyramid is built from them), so its slice is seeded here. One
        // memcpy per burst, against the merge otherwise uploading the plane again.
        if (!metal_frame_put_raw(ref_index, ref)) {
            metal_frames_end();
            frames_resident = false;
        }
    }
    prof_mark_memory(frames_resident ? "frames:resident-open" : "frames:host");
    // The slices are the largest allocation in the burst, and this function has a
    // dozen error exits. A guard frees them on all of them rather than leaving the
    // next burst's metal_frames_begin to do it one shot late.
    struct FramesGuard {
        bool armed = false;
        ~FramesGuard() { if (armed) metal_frames_end(); }
    } frames_guard;
    frames_guard.armed = frames_resident;
#endif

    // Start the first comparison decode now. It used to run synchronously at
    // the top of the comparison loop (comp:decode(sync), ~187ms with nothing
    // overlapping it); the pyramid build plus robustness and kernel estimation
    // now cover it.
    //
    // Deliberately after snr_fut.get() rather than before the reference stage:
    // the loader takes Config by non-const reference and may write to it, while
    // tune_config_snr reads cfg.alpha and cfg.beta. Overlapping those two could
    // race on the noise model, changing the SNR and therefore the alignment
    // tile size -- an algorithm change, not an optimization.
    //
    // Costs one extra resident Bayer frame (~49MB) during the reference stage.
    // Peak footprint is at merge:band (1861MB), not here, so the peak is
    // unchanged; headroom to jetsam was 1211MB.
    for (int i = 0; i < frame_count; ++i) {
        if (i == ref_index) continue;
        pref_k = i;
        pref_fut = std::async(std::launch::async, [&, i]() {
            worker_qos();
            return loader(i, work, false, ref.h, ref.w);
        });
        break;
    }

    // Same UI status line as "Frame N: analyze" (CameraModel.statusText).
    {
        // Same value tune_config_snr just computed. It used to be summed again
        // here, and the two scans together were the single largest CPU stage in
        // the burst -- 325ms of serial float adds over 12.2M samples, which the
        // compiler cannot vectorize because float addition is not associative.
        // Reusing the result is bit-identical; a parallel reduction would not be.
        const f32 brightness = ref_brightness;
        const f32 sigma = noise_std_at_brightness(brightness, work);
        const f32 snr = (sigma > 1e-8f) ? brightness / sigma : 0.f;
        char buf[288];
        const int t0 = work.bm_tile_sizes.size() > 0 ? work.bm_tile_sizes[0] : -1;
        std::snprintf(buf, sizeof(buf),
            "Noise %s α=%.3g β=%.3g  b=%.2f σ=%.2e SNR=%.1f  T=%d  r_t=%.2f",
            work.has_noise_profile ? "OK" : "FALLBACK",
            work.noise_alpha(), work.noise_beta(), brightness, sigma, snr, t0,
            work.r_t);
        report(buf, 0.065f);
    }
    (void)t_snr;

    const int ref_h = ref.h, ref_w = ref.w;
    // Integrated pre-alignment: one thumbnail of the reference, reused by every
    // comparison frame. ~7ms, against the ~750ms per-frame decode the separate
    // pass costs. With reference selection off the reference is frame 0, so
    // from_reference[k] == to_first[k] identically (ref_t is the identity and
    // the composition below reduces to rel = tk) -- this produces the same two
    // thumbnails through the same search, so the result is unchanged.
    const bool prealign_inline =
        work.global_prealignment_enabled && work.prealign_use_decoded_frames &&
        !work.global_prealignment_choose_reference;
    Image prealign_ref_thumb;
    f32 prealign_to_raw_x = 1.f, prealign_to_raw_y = 1.f;
    if (prealign_inline) {
        const double t_pt = prof_now_ms();
        prealign_ref_thumb = make_prealign_thumbnail(ref, work);
        if (prealign_ref_thumb.w > 0 && prealign_ref_thumb.h > 0) {
            prealign_to_raw_x = (f32)ref_w / (f32)prealign_ref_thumb.w;
            prealign_to_raw_y = (f32)ref_h / (f32)prealign_ref_thumb.h;
        }
        prof_add_cpu("setup:prealign-ref-thumb", prof_now_ms() - t_pt);
    }
    const int n = frame_count;
    const int tile_size = work.bm_tile_sizes.empty() ? 16 : work.bm_tile_sizes[0];
    // Grid the flow consumers (grey->raw regrid, robustness, merge) index at.
    const int cons_ts = tile_size;
    // Half-tile final refinement subdivides the finished raw-grid flow 2x2, so
    // everything that CONSUMES the flow (robustness + merge) indexes it at half
    // the tile; alignment itself and flow_to_raw_tile_grid stay on the parent.
    // Half-tile subdivision depth, derived from the TARGET tile size against the
    // ACTUAL alignment tile (cons_ts), so "refine to ts=4" is ts=4 at any tile
    // size (16->2, 32->3, 64->4 levels) and with Auto. target<=0 => one level
    // (ts/2, legacy). Capped at 4; at least one level when enabled.
    int halftile_levels = 0;
    if (work.halftile_refine_enabled) {
        const int target = work.halftile_refine_target_ts;
        if (target <= 0) {
            halftile_levels = 1;
        } else {
            int t = cons_ts;
            while (t > target && halftile_levels < 4) { t >>= 1; ++halftile_levels; }
            if (halftile_levels < 1) halftile_levels = 1;
        }
    }
    const int merge_ts = std::max(1, cons_ts >> halftile_levels);
    // the merge reads the mask bilinearly: the band skip must test both rows of the bilinear pair
    const bool rob_fetch_bilinear = robustness_fetch_bilinear(work);
    // Output dimensions are known as soon as the reference is, and the online
    // merge needs its accumulator before the first frame is analyzed.
    const int out_h = (int)std::lround(work.scale * (f32)ref_h);
    const int out_w = (int)std::lround(work.scale * (f32)ref_w);
    const int out_nch = work.bayer_mode ? 3 : 1;
    const int nch = work.bayer_mode ? 3 : 1;
    std::vector<int> comp_indices;
    comp_indices.reserve((size_t)std::max(0, n - 1));
    for (int i = 0; i < n; ++i) {
        if (i != ref_index) comp_indices.push_back(i);
    }

    // RCam 6.3 Alignment (exact): this app's aligner does not run; the reference pyramid is built only for the coarse
    // frame gate
    const bool a63 = work.rcam63_align_enabled;
    const double t_pyr = prof_now_ms();
    Pyramid ref_pyr;
    if (!a63 || work.frame_drop_enabled) {
        Image ref_grey_padded = pad_image_circular(ref_grey, work.grey_tile_size(tile_size));
        ref_pyr = build_pyramid(ref_grey_padded, work.bm_factors);
    }
    prof_add_cpu("ref:pad+pyramid", prof_now_ms() - t_pyr);
    if (debug && !ref_pyr.levels.empty()) {
        // Match Python py_pyramid_0: first after pyramid[::-1] = coarsest.
        const Image& coarse = ref_pyr.levels.back();
        debug_dump_bin("cpp_pyramid_0", coarse.data.data(), coarse.data.size());
    }
    // Full-res (~12MP Bayer) cannot hold every comparison RAW + dual Metal peaks.
    const bool full_res =
        ((size_t)ref_h * (size_t)ref_w) >= 8ull * 1000ull * 1000ull;

    // Same math; sequential on Apple Metal (rob + kernels both GPU — overlap
    // doubles peak and races shared scratch). Light crops may still overlap.
    RefStats ref_stats;
    // RCam 8.4 merge's state (rob84s), kept when ref_stats is released before the merge stage
    std::shared_ptr<rob84s::Shot> merge84;
    CovField ref_covs;
    const double t_ref_analyze = prof_now_ms();
#if defined(__APPLE__)
    // The reference's covariances belong in its slice: the fused merge reads them
    // there, so nothing has to upload them again at merge time. init_robustness
    // deliberately does not use the slot -- it pins its own means and variances
    // for the whole burst.
    if (frames_resident) metal_set_active_frame(ref_index);
#endif
    // Structure maps (Config::structure_map_save): the reference first -- it sets the
    // burst-wide brightness scale every comparison frame's map then shares. After the
    // active-frame switch: on the capture path the frame lives only in its GPU slot.
    float structure_map_scale = 0.f;
    if (work.structure_map_save) {
        const double t_sm = prof_now_ms();
        write_structure_map(ref, work, dng_path, ref_index, true, structure_map_scale);
        prof_add_cpu("debug:structure-map", prof_now_ms() - t_sm);
    }
    // Demosaiced-reference fallback (Config::ref_demosaic_fallback): demosaic the
    // reference once, here -- after the active-frame switch, because on the capture
    // path the frame lives only in its GPU slot. The merge's reference step reads it.
    merge_clear_ref_demosaic();
#if defined(__APPLE__)
    metal_clear_ref_demosaic();
#endif
    if (work.ref_demosaic_active()) {
        const double t_dm = prof_now_ms();
        const Image* src = &ref;
        Image ref_host;
#if defined(__APPLE__)
        if (ref.data.size() < (size_t)ref.h * (size_t)ref.w &&
            metal_fetch_host_raw(ref_host) && ref_host.h == ref.h && ref_host.w == ref.w)
            src = &ref_host;
#endif
        if (src->data.size() >= (size_t)src->h * (size_t)src->w) {
            Image dm = demosaic_ref_rgb(*src, work);
#if defined(__APPLE__)
            if (dm.h > 0) metal_set_ref_demosaic(dm);   // half RGB on the GPU; no host copy
#else
            if (dm.h > 0) merge_set_ref_demosaic(std::move(dm));
#endif
        }
        prof_add_cpu("ref:demosaic-fallback", prof_now_ms() - t_dm);
    }
    if (full_res) {
        ref_stats = init_robustness(ref, work);
        ref_covs = estimate_kernels(ref, work);
    } else {
        std::future<CovField> ref_cov_fut =
            std::async(std::launch::async, [&]() { worker_qos(); return estimate_kernels(ref, work); });
        ref_stats = init_robustness(ref, work);
        ref_covs = ref_cov_fut.get();
    }
    // RCam robustness is RCam 6.3's (user choice "replace"): if it cannot run, the burst fails with the reason -- no
    // other operator stands in for it.
    if (work.rob63s_mask_uv && !ref_stats.rob63s) {
        const std::string why = rob63s::last_error();
        report("Error: RCam MFM Robustness (RCam 6.3) cannot run: " + (why.empty() ? std::string("unknown reason") : why), 1.f);
        return Image();
    }
    // RCam 8.4 merge: the shot merged the reference already and merges each comparison frame with its robustness
    // (rob84s); this app's merge passes are skipped and the output rows are RCam 8.4's normalised merge.
    if (work.rob63s_mask_uv && ref_stats.rob63s && rob63s::merge84_active(*ref_stats.rob63s)) {
        merge84 = rob63s::merge84_shot(*ref_stats.rob63s);
        const int mw = rob84s::out_w(*merge84), mh = rob84s::out_h(*merge84);
        if (mw == out_w && mh == out_h && out_nch == 3) {
            work.rcam84_merge_active = true;
        } else {
            std::fprintf(stderr, "[merge84] grid %dx%d != output %dx%d x%d: this app's merge runs\n", mw, mh, out_w, out_h,
                         out_nch);
            merge84.reset();
        }
    } else if (work.rob63s_mask_uv && ref_stats.rob63s && work.rcam84_merge_enabled && work.rob84s_enabled) {
        std::fprintf(stderr, "[merge84] not run (%s): this app's merge runs\n",
                     rob63s::merge84_why_not(*ref_stats.rob63s).c_str());
    }
    if (work.rcam84_merge_active) std::fprintf(stderr, "[merge84] RCam 8.4 merge active (%dx%d)\n", out_w, out_h);
    prof_add_cpu("ref:robustness+kernels", prof_now_ms() - t_ref_analyze);
    prof_mark_memory("ref:analyzed");
    if (debug) append_cov_summary(debug_summary, "cov_ref", ref_covs);
#if defined(__APPLE__)
    // GPU already holds ref means/vars; drop host copies to cut peak RAM.
    metal_release_host_ref_stats(ref_stats);
#endif

    // Built once per burst, reused for every comparison frame below --
    // compute_guide(ref, ...) doesn't change per comp frame. Only touched
    // when the Settings toggle is on and the model actually loaded, so this
    // costs nothing on the classical path.

    // Keep ref Bayer in RAM for merge (avoids a second LibRaw decode).
    // Peak during analyze ≈ ref + one comparison (+ optional prefetch on 2×).

    fs::path cache = fs::path(dng_path).parent_path() /
                     (fs::path(dng_path).stem().string() + "_cache");
    std::error_code ec;
    fs::remove_all(cache, ec);

    // Stream Bayer on full-res (any burst size) or when comps > 8. Keeps flow/R/cov.
    std::vector<CachedCompFrame> cached;
    std::vector<CachedCompMeta> cached_meta;
    const bool stream_comp_raw = full_res || (n - 1) > 8;
    const bool cache_streamed_comp_raw =
        stream_comp_raw && !work.stream_comp_raw_from_loader;
    auto load_streamed_comp_raw = [&](int frame_index, Image& comp) -> bool {
        if (cache_streamed_comp_raw)
            return load_cached_comp_raw(cache, frame_index, comp);
        comp = loader(frame_index, work, false, ref_h, ref_w);
        return comp.h > 0 && comp.w > 0;
    };
    if (cache_streamed_comp_raw)
        fs::create_directories(cache, ec);

    // Online merges each frame into one full-size accumulator and drops it
    // immediately, so the working set stops growing with the burst. It is not
    // free: that accumulator scales with OUTPUT pixels, so at 2x it costs four
    // times what it does at 1x and loses to banding until the burst is long.
    // choose_online_merge compares the two rather than assuming.
    bool use_online = false;
#if defined(__APPLE__)
    use_online = choose_online_merge(work.merge_arch, out_h, out_w, out_nch, n,
                                     cache_streamed_comp_raw, 480, ref_h, ref_w,
                                     work.grey_method == GreyMethod::FFT);
    // Residency settles the architecture: with every frame already in GPU memory,
    // the fused band merge costs one 22.5MB output buffer where online costs a
    // 1.17GB num/den pair at 48MP, and it reads the accumulators from registers
    // instead of pushing them through DRAM once per frame. Only an explicit
    // merge_arch == 2 still asks for online.
    if (frames_resident) use_online = false;   // never both (see metal_frames_begin)
    // Save Reference pass: no comparison frame merges, and the online accumulator is only allocated by the first
    // comparison flush -- the banded / fused merges handle zero comparison frames.
    if (ref_pass_demosaic) use_online = false;
    // Burst consensus scales each frame's mask AFTER every frame is aligned; online would
    // already have merged them. An explicit merge_arch == 2 keeps online (check skipped).
    if (work.fb_consensus_enabled && work.merge_arch != 2) use_online = false;
    if (work.rcam84_merge_active) use_online = false;   // RCam 8.4 merge: no app accumulator at all
    // Residency could not get its slices, so do not escalate to the accumulator
    // that wants five times as much.
    //
    // The choice above compares estimated PEAKS, which is the wrong comparison
    // when the thing that fails is one huge contiguous allocation. Residency
    // asks for a single n_frames x raw buffer -- 390MB for 8 frames at 12MP,
    // 488MB for 10 -- and a refusal there is direct evidence that the online
    // accumulator's 1.17GB num/den pair at 48MP will be refused too. The
    // asymmetry is what makes this worth acting on: residency failing is
    // recoverable, while online failing is not. metal_merge_begin_online only
    // sets flags, so the accumulator is allocated lazily inside the first flush
    // -- by which point frames have been merged and the only exit is
    // "Error: GPU merge failed (memory?)". Banded keeps its accumulator
    // band-sized and can still run. Slower, and it finishes.
    //
    // Gated on an ALLOCATION refusal, not any refusal: declining on policy
    // (raw-resolution robustness) says nothing about free memory, and those
    // bursts keep choosing online exactly as before. merge_arch == 2 is an
    // explicit request and is still honoured.
    if (!frames_resident && use_online && work.merge_arch != 2 &&
        metal_frames_alloc_refused())
        use_online = false;
#endif
    // Every comparison frame's slice has to be complete before the fused kernel
    // can read them, which is only true on the resident path.
    bool use_fused = false;
#if defined(__APPLE__)
    use_fused = frames_resident && !use_online;
#endif
    // The architecture actually chosen, and the inputs to the choice.
    //
    // Recorded because a burst that dies in the merge is otherwise
    // indistinguishable from one that never reached it. Residency being off
    // sends the merge to the online accumulator, whose num/den pair is 1.17GB at
    // 48MP and is allocated LAZILY inside the first flush -- so the failure
    // surfaces as "GPU merge failed" on the first comparison frame, seconds in,
    // with nothing in the report saying which path was taken or why.
#if defined(__APPLE__)
    prof_add_cpu("merge#frames-resident", frames_resident ? 1.0 : 0.0);
    prof_add_cpu("merge#arch-fused", use_fused ? 1.0 : 0.0);
    prof_add_cpu("merge#arch-online", use_online ? 1.0 : 0.0);
    prof_add_cpu("merge#frames", (double)frame_count);
    prof_add_cpu("merge#avail-mb",
                 (double)prof_available_bytes() / (1024.0 * 1024.0));
    prof_add_cpu("merge#online-acc-mb",
                 (double)((size_t)out_h * out_w * out_nch * sizeof(f32) * 2u) /
                     (1024.0 * 1024.0));
#endif

    // No host accumulator: the GPU buffer is shared storage, so it is read in
    // place. Allocating a matching host image would double the largest
    // allocation in the pipeline to hold the same bytes twice.
    Image num_sink, den_sink;
    std::vector<int> online_pending;   // frames queued but not yet committed
    int online_skip_rejected = 0, online_skip_nodata = 0, online_skip_gpu = 0;
    // Why a comparison frame contributed nothing, counted on EVERY merge
    // architecture. The three online_skip_* counters above only increment on the
    // online path, so a fused or banded burst used to fail reporting 0/0/0 --
    // true, and useless. These separate the two cases that look identical from
    // the outside and have completely different causes:
    //   rob_empty  : compute_robustness returned a 0x0 image, i.e. it bailed
    //                before producing a mask at all (a guard, a shape mismatch
    //                against the reference stats, or a GPU refusal).
    //   rob_zero   : a real mask was computed and every pixel in it is <= 0,
    //                i.e. the algorithm rejected the whole frame.
    int skip_rob_empty = 0, skip_rob_zero = 0, comp_seen = 0;
    // Comparison frames the loader delivered: the saved mask's normaliser. A streamed (astrophotography) capture
    // plans more frames than it may take, and the frames it never took arrive empty and are skipped.
    int comp_loaded = 0;
    const int online_fuse = kOnlineFuse;

    cached.reserve(use_online ? 0 : (size_t)std::max(0, n - 1));
    cached_meta.reserve(use_online ? 0 : (size_t)std::max(0, n - 1));

    // ---- Multi-frame trajectory consensus pre-pass (Config::flow_consensus_*) -
    // Build the coarse per-tile DIRECT shifts (reference->f) and the adjacent-
    // frame CHAIN shifts (f->f+1) over the whole burst, then robustly solve each
    // tile's trajectory. The redundancy -- direct ref->f versus chained
    // ref->(f-1)->f -- lets a block-match BLUNDER be out-voted and corrected
    // while parallax, consistent across both paths, is preserved. Consumed as a
    // correction on each frame's host flow in the loop below, so both the CPU and
    // the Metal merges pick it up with no kernel change. Costs an extra coarse
    // decode + match per frame; the extra RAM is a rolling pair of greys plus the
    // tiny per-frame flow fields. Off by default. See core/flow_consensus.*.
    TrajectoryConsensus traj;
    bool traj_ready = false;
    if (work.flow_consensus_enabled && n >= 3 && ref_grey.h > 0 && ref_grey.w > 0) {
        report("Trajectory consensus", 0.07f);
        const int gts = std::max(1, work.grey_tile_size(tile_size));
        const int rad = std::max(1, work.flow_consensus_search_radius);
        std::vector<CoarseFlow> direct((size_t)n), chain((size_t)n);
        // Rolling: the previous frame's grey, already pre-aligned into the
        // reference frame (so the chain match measures the residual trajectory,
        // the same frame the per-tile flow lives in).
        Image prev_grey;
        bool have_prev = false;
        for (int f = 0; f < n; ++f) {
            Image match_grey;          // grey warped into the reference frame
            if (f == ref_index) {
                match_grey = ref_grey;              // identity: it IS the reference
            } else {
                Image raw_f = loader(f, work, false, ref_h, ref_w);
                if (raw_f.h > 0 && raw_f.w > 0) {
                    Image grey_f = compute_grey(raw_f, work.bayer_mode, work.grey_method);
                    const int rfh = raw_f.h, rfw = raw_f.w;
                    raw_f = Image();   // free the raw before the (cheap) warp
                    // SAME transform the analyze loop will apply to this frame, so
                    // the consensus measures the residual the per-tile match sees.
                    GlobalWarp gw_f = estimate_global_warp(ref_grey, grey_f, rfh, rfw,
                                                           f, work);
                    match_grey = gw_f.warped ? std::move(gw_f.warped_grey)
                                             : std::move(grey_f);
                }
            }
            if (match_grey.h <= 0 || match_grey.w <= 0) { have_prev = false; continue; }
            if (f != ref_index)
                direct[(size_t)f] = coarse_block_match(ref_grey, match_grey, gts, rad,
                                                       0.f, 0.f, work.num_threads);
            if (have_prev)
                chain[(size_t)(f - 1)] = coarse_block_match(prev_grey, match_grey, gts,
                                                            rad, 0.f, 0.f,
                                                            work.num_threads);
            prev_grey = std::move(match_grey);
            have_prev = true;
        }
        traj = solve_trajectory_consensus(direct, chain, ref_index,
                                          work.flow_consensus_robust_c,
                                          /*iters=*/8, work.num_threads);
        traj_ready = !traj.flow.empty();
    }

    // Speed (same values), RCam 6.3 Alignment (exact): the aligner of the NEXT comparison frame runs on the decode-prefetch
    // thread right after its decode, so it overlaps this frame's robustness, kernels and merge upload (mostly GPU waits)
    // instead of running after them. rob63s::align_frame reads only the shot's base pyramid / layout (fixed after the
    // reference stage) and the frame's own sensor values, so its flow is the same whichever thread runs it and when.
    // Only frames whose decode kept the sensor values (Image::dn) are pre-aligned; the others are aligned in the loop as
    // before (on Apple they may need the GPU slice of the frame being analysed). The first comparison frame's decode is
    // launched before the shot exists, so it is aligned in the loop.
    struct PreAlign63 {
        int k = -1;
        bool done = false, ok = false;
        FlowField flow;
        std::string why;
        double ms = 0.0;
    };
    std::shared_ptr<PreAlign63> pre63_next, pre63_cur;
    // pref_k / pref_fut are declared above: the first comparison decode is
    // already in flight, launched before the reference analysis began.
    std::future<bool> spill_fut;
    bool spill_pending = false;
    int n_comp_ok = 0;
    // Coarse gradient-overlay frame gate (Config::frame_drop_enabled): the reference's
    // coarsest pyramid level, the tile size block matching uses there, and the counters.
    const bool gate_on = work.frame_drop_enabled && !ref_pyr.levels.empty();
    const Image* gate_ref_coarse = gate_on ? &ref_pyr.levels.back() : nullptr;
    const int gate_ts = gate_on ? std::max(1, work.grey_tile_size(work.bm_tile_sizes.empty()
                                     ? tile_size : work.bm_tile_sizes.back())) : 1;
    int gate_kept = 0, gate_dropped = 0;
    // Blurry-frame drop (Config::blur_drop_enabled, core/blur_gate.h): the reference's sharpness, once.
    const bool blur_on = work.blur_drop_enabled && work.bayer_mode;
    FrameSharpness blur_ref;
    int blur_dropped = 0;
    if (blur_on) {
        if (ref.data.size() >= (size_t)ref.h * (size_t)ref.w) blur_ref = measure_frame_sharpness(ref, work, 1.f);
        if (!sharpness_judgeable(blur_ref))
            report("Blurry-frame drop: the reference has too little detail against its noise to judge; no frame dropped",
                   0.08f);
    }
#if defined(__APPLE__)
    // Opened here, not at merge time, so each comparison frame can be uploaded
    // as soon as it is analyzed. set_single_acc_slot must precede begin_burst,
    // which derives the initial write slot from it.
    metal_merge_set_single_acc_slot(false);
    // false: the reference robustness statistics live only on the GPU by now
    // (metal_release_host_ref_stats above), and the analyze trim would clear
    // them. The trim still runs later, once analysis is finished.
    metal_merge_begin_burst(/*trim_analyze_scratch*/ false);
    // After begin_burst, which clears online state along with the rest of the
    // merge globals.
    if (use_online) metal_merge_begin_online(out_h, out_w, out_nch);
    prof_mark_memory(use_online ? "merge:online-armed" : "merge:banded-armed");
#endif

    // Burst consensus (Config::fb_consensus_enabled): every analysed frame's final merge
    // tile vectors (raw px) and its burst index, for the check after the loop.
    std::vector<std::vector<float>> cons_flows;
    std::vector<int> cons_frames;
    int cons_ny = 0, cons_nx = 0;

    auto drain_spill = [&]() {
        if (!spill_fut.valid()) return;
        const bool ok = spill_fut.get();
        if (!ok && spill_pending && !cached_meta.empty()) {
            cached_meta.pop_back();
            n_comp_ok = std::max(0, n_comp_ok - 1);
        }
        spill_pending = false;
    };

    // ---- build-105 NN mask refiner: consensus pre-pass (Config::
    // rob_mask_nn_enabled). Builds the multi-frame consensus grey the refiner's
    // key feature needs (see compute_mask_nn_consensus). CPU/harness only in
    // this build: on device the robustness mask is a GPU slice, so the host
    // refine is a no-op there and the Metal apply twin -- which will consume
    // this same consensus -- lands next. Decodes + aligns every frame again, so
    // it is strictly opt-in. An empty result disables the refine downstream.
    Image mask_nn_consensus;
    if (work.rob_mask_nn_enabled || work.cref_enabled) {
        const double t_cons = prof_now_ms();
        mask_nn_consensus = compute_mask_nn_consensus(loader, comp_indices, ref_grey,
                                                      ref_pyr, tile_size, cons_ts,
                                                      ref_h, ref_w, work);
        prof_add_cpu("mask_nn:consensus-ms", prof_now_ms() - t_cons);
        prof_add_cpu("mask_nn:consensus-ok", mask_nn_consensus.h > 0 ? 1.0 : 0.0);
    }
    for (int pos = 0; pos < (int)comp_indices.size(); ++pos) {
#if defined(__APPLE__)
        // Frees this frame's autoreleased Metal objects (command buffers, and through them the frame's GPU uploads) when
        // the frame is done, so a long streamed capture stays flat (metal_gpu.h, MetalAutoreleaseScope).
        MetalAutoreleaseScope frame_pool;
#endif
        const double t_frame_total = prof_now_ms();
        const int k = comp_indices[(size_t)pos];
        const double t_rep = prof_now_ms();
        report("Frame " + std::to_string(k + 1) + ": analyze",
               0.08f + 0.35f * (float)pos / std::max(1, n - 1));
        prof_add_cpu("comp:progress-report", prof_now_ms() - t_rep);
        const double t_spill = prof_now_ms();
        drain_spill();
        prof_add_cpu("comp:spill-drain", prof_now_ms() - t_spill);

        Image comp;
        const double t_decode = prof_now_ms();
        if (pref_k == k && pref_fut.valid()) {
            comp = pref_fut.get();
            pre63_cur = std::move(pre63_next);   // the prefetch thread's pre-alignment of this frame (or none)
            pre63_next.reset();
            pref_k = -1;
            // Stall only. Near-zero here means the prefetch fully hid the decode.
            prof_add_cpu("comp:decode-wait(prefetched)", prof_now_ms() - t_decode);
        } else {
            comp = loader(k, work, false, ref_h, ref_w);
            prof_add_cpu("comp:decode(sync)", prof_now_ms() - t_decode);
        }
        if (comp.h <= 0) continue;
        ++comp_loaded;
        debug_dump_bin("cpp_raw_comp_" + std::to_string(pos),
                       comp.data.data(), comp.data.size());
        if (debug) {
            const std::string raw_name = "raw_comp_" + std::to_string(pos);
            append_image_summary(debug_summary, raw_name.c_str(), comp);
        }

        // Launch the next decode here on both paths, immediately after this
        // frame's decode, so it overlaps grey + align + robustness + kernels
        // (~440ms) instead of only robustness + kernels (~55ms). The full-res
        // path used to defer until after align to hold peak RAM down, and the
        // cost was comp:decode-wait sitting at 460ms per burst: a ~190ms decode
        // with ~55ms of cover.
        //
        // The extra resident frame is ~49MB of normalized Bayer held across
        // grey. Peak footprint is reached at merge:band (1861MB), not during
        // analyze, so this does not move the peak; headroom to jetsam was
        // 1211MB. Scheduling only -- the same frames are decoded in the same
        // order and produce the same values.
        if (pos + 1 < (int)comp_indices.size()) {
            const double t_pf = prof_now_ms();
            const int nk = comp_indices[(size_t)pos + 1u];
            pref_k = nk;
            std::shared_ptr<PreAlign63> pa;
            int njit = pos + 2;   // the frame's RCam 8.4 grid jitter index: its position among the comparison frames + 1
            bool pre_ok = a63 && ref_stats.rob63s != nullptr;
#if !defined(__APPLE__)
            if (std::getenv("ROB63S_INJECT_DIR")) pre_ok = false;
            if (std::getenv("ROB63S_JITTER0")) njit = 0;
            if (std::getenv("ROB63S_NO_PREALIGN")) pre_ok = false;   // PC: the loop-only order, for comparison
#endif
            if (pre_ok) {
                pa = std::make_shared<PreAlign63>();
                pa->k = nk;
            }
            pre63_next = pa;
            pref_fut = std::async(std::launch::async, [&, nk, pa, njit]() {
                worker_qos();
                Image im = loader(nk, work, false, ref_h, ref_w);
                if (pa && im.h > 0 && im.dn && im.dn->size() == (size_t)im.h * (size_t)im.w) {
                    pa->ok = rob63s::align_frame(im, *ref_stats.rob63s, work, pa->flow, &pa->why, &pa->ms, njit);
                    pa->done = true;
                }
                return im;
            });
            prof_add_cpu("comp:prefetch-launch", prof_now_ms() - t_pf);
        }

#if defined(__APPLE__)
        // Every stage below reads and writes this frame's slice. Set after the
        // decode, which was handed its slot explicitly -- it runs on the prefetch
        // thread for a different frame and must not consult this.
        if (frames_resident) {
            metal_set_active_frame(k);
            // Seed the slice from the host plane when the decode did not fill it.
            //
            // Only the capture path fills it during decode: DecodeRawFrameDictionary
            // hands the uint16 sensor buffer to metal_decode_raw16_to_float, which
            // writes normalized floats straight into the slot and sets have_raw.
            // An imported DNG is unpacked by LibRaw on the CPU and arrives as a
            // host Image, so nothing ever wrote its slice -- and have_raw being
            // clear makes bf_raw_buffer() return nil, which in turn refuses
            // COVARIANCE and ROBUSTNESS residency for the frame. Three of the four
            // readiness flags then stay clear and the fused merge refuses the frame
            // on its first band, which is the entire "GPU merge failed" on imports:
            // not memory, just a plane that was never uploaded. The reference is
            // already seeded exactly this way next to metal_frames_begin.
            //
            // Has to happen here, before grey/align/robustness/kernels, so that
            // the covariance and mask kernels see a resident raw and write their
            // results into the slices instead of returning host copies.
            if (!metal_frame_has_raw(k) && !comp.data.empty()) {
                const double t_seed = prof_now_ms();
                const bool seeded = metal_frame_put_raw(k, comp);
                prof_add_cpu("comp:seed-slice", prof_now_ms() - t_seed);
                prof_add_cpu("comp#seed-slice-ok", seeded ? 1.0 : 0.0);
            }
        }
#endif
        // Blurry-frame drop: this frame's fine-detail energy against the reference's (core/blur_gate.h). A frame
        // clearly blurrier than the reference (camera shake, missed focus) is not aligned or merged.
        if (blur_on && sharpness_judgeable(blur_ref)) {
            const double t_bl = prof_now_ms();
            const Image* bsrc = &comp;
            Image bhost;
            float bgain = 1.f;
            if (comp.data.size() >= (size_t)comp.h * (size_t)comp.w) {
                // the gain the loader's exposure match applied to this frame (same rule as the loader)
                if (work.exposure_match_enabled && ref.exposure > 0.f && comp.exposure > 0.f) {
                    const float g = std::min(1.5f, std::max(0.67f, ref.exposure / comp.exposure));
                    if (std::fabs(g - 1.f) > 0.002f) bgain = g;
                }
            } else {
                bsrc = nullptr;
#if defined(__APPLE__)
                if (metal_fetch_host_raw(bhost) && bhost.h == comp.h && bhost.w == comp.w) bsrc = &bhost;
#endif
            }
            if (bsrc) {
                const FrameSharpness bs = measure_frame_sharpness(*bsrc, work, bgain);
                prof_add_cpu("blur:measure", prof_now_ms() - t_bl);
                if (bs.ok && blur_ref.rel() > 0.0) {
                    const double rel = bs.rel() / blur_ref.rel();
                    prof_add_cpu("blur#relative-sharpness-pct", 100.0 * rel);
                    if (rel < (double)work.blur_drop_ratio) {
                        ++blur_dropped;
                        prof_add_cpu("blur#dropped", 1.0);
                        char why[160];
                        std::snprintf(why, sizeof(why), "Frame %d dropped: blurry (%.0f%% of the reference's sharpness)",
                                      k + 1, 100.0 * rel);
                        report(why, 0.08f + 0.35f * (float)(pos + 1) / std::max(1, n - 1));
                        continue;
                    }
                }
            }
        }
        // Structure map of this frame (after the active-frame switch, see the reference).
        if (work.structure_map_save) {
            const double t_sm = prof_now_ms();
            write_structure_map(comp, work, dng_path, k, false, structure_map_scale);
            prof_add_cpu("debug:structure-map", prof_now_ms() - t_sm);
        }
        const double t_comp_grey = prof_now_ms();
        // (RCam 6.3 Alignment: the 6.3 aligner builds its own grey from the sensor values; this one only for the gate)
        Image comp_grey = (a63 && !gate_on) ? Image() : compute_grey(comp, work.bayer_mode, work.grey_method);
        prof_add_cpu("comp:grey", prof_now_ms() - t_comp_grey);
        debug_dump_bin("cpp_mov_grey_" + std::to_string(pos),
                       comp_grey.data.data(), comp_grey.data.size());
        // Coarse gradient-overlay gate: coarsest-level block matching only (radius
        // frame_drop_radius) on the two gradient images, then the overlay. Edges that still do
        // not coincide = rotation or parallax -> this frame is not merged. The pyramid is built
        // exactly as align() builds it, so the coarse level is the alignment's own.
        if (gate_on && comp_grey.data.size() >= (size_t)comp_grey.h * comp_grey.w &&
            comp_grey.h > 0 && comp_grey.w > 0) {
            const double t_gate = prof_now_ms();
            const Pyramid comp_pyr = build_pyramid(
                pad_image_circular(comp_grey, work.grey_tile_size(tile_size)), work.bm_factors);
            FrameGateResult gr;
            if (!comp_pyr.levels.empty() && comp_pyr.levels.back().h == gate_ref_coarse->h &&
                comp_pyr.levels.back().w == gate_ref_coarse->w)
                gr = frame_gate_coarse(*gate_ref_coarse, comp_pyr.levels.back(), gate_ts,
                                       work.frame_drop_radius, work.frame_drop_tile_score, work);
            prof_add_cpu("gate:coarse-overlay", prof_now_ms() - t_gate);
            prof_add_cpu("gate#bad-tiles", (double)gr.bad_tiles);
            const bool misaligned = gr.judged_tiles > 0 &&
                100.f * gr.bad_fraction > std::max(0.f, work.frame_drop_max_bad_pct);
            // Never below frame_drop_min_frames merged frames (reference included).
            const int remaining = (int)comp_indices.size() - pos - 1;
            const bool may_drop = gate_kept + remaining >= std::max(1, work.frame_drop_min_frames - 1);
            if (misaligned && may_drop) {
                ++gate_dropped;
                prof_add_cpu("gate#dropped", 1.0);
                char why[200];
                std::snprintf(why, sizeof(why),
                              "Frame %d dropped: %d of %d edge tiles not aligned after coarse matching "
                              "(rotation / parallax)", k + 1, gr.bad_tiles, gr.judged_tiles);
                report(why, 0.08f + 0.35f * (float)(pos + 1) / std::max(1, n - 1));
                continue;
            }
            ++gate_kept;
        }
        PrealignTransform init;
        if (!a63 && prealign_inline && prealign_ref_thumb.w > 0 && comp.h > 0 && comp.w > 0) {
            // comp is already decoded and still resident -- this is the whole
            // point. Thumbnail plus the NCC search, no decode.
            const double t_pa = prof_now_ms();
            Image thumb = make_prealign_thumbnail(comp, work);
            if (thumb.h == prealign_ref_thumb.h && thumb.w == prealign_ref_thumb.w) {
                init = estimate_prealign_transform(prealign_ref_thumb, thumb, work);
                if (init.valid) {
                    init.dx *= prealign_to_raw_x;
                    init.dy *= prealign_to_raw_y;
                }
            }
            prof_add_cpu("comp:prealign", prof_now_ms() - t_pa);
        } else if (k >= 0 && k < (int)prealign.from_reference.size()) {
            init = prealign.from_reference[(size_t)k];
        }
        const f32 grey_scale_x = ref_w > 0 ? (f32)ref_grey.w / (f32)ref_w : 1.f;
        const f32 grey_scale_y = ref_h > 0 ? (f32)ref_grey.h / (f32)ref_h : 1.f;
        // Counters, not timings. A prior that does nothing looks identical from
        // the outside to one that is working and simply not needed, and there
        // are three ways it silently becomes zero: pre-alignment disabled, the
        // NCC score falling under the 0.03 validity gate, or the transform
        // being valid but genuinely near zero. These separate them.
        prof_add_cpu("prealign#frames", 1.0);
        if (init.valid) prof_add_cpu("prealign#valid", 1.0);
        prof_add_cpu("prealign#score-sum", (double)init.score);
        prof_add_cpu("prealign#dx-abs-sum", std::fabs((double)init.dx));
        prof_add_cpu("prealign#dy-abs-sum", std::fabs((double)init.dy));
        prof_add_cpu("prealign#angle-abs-sum-deg",
                     std::fabs((double)init.angle) * 180.0 / 3.14159265358979323846);
        // What actually reaches align(), in grey pixels -- if this is zero the
        // prior cannot be influencing anything downstream.
        prof_add_cpu("prealign#grey-dx-abs-sum",
                     std::fabs((double)(init.dx * grey_scale_x)));
        const double t_align = prof_now_ms();
        // Global pre-alignment (homography, or rigid ISA/gyro seed + LK refine):
        // warp the comparison grey into the reference frame so the per-tile match
        // only cleans up the residual. Gated to the full-resolution host grey,
        // where H is already in the lr/raw coords the merge and robustness sample
        // in. H is stored on the flow and composed back at sample time. Factored
        // into estimate_global_warp so the consensus pre-pass pre-aligns each
        // frame identically (see GlobalWarp).
        GlobalWarp gw = estimate_global_warp(ref_grey, comp_grey, comp.h, comp.w,
                                             k, work);
        const Image* align_comp = gw.warped ? &gw.warped_grey : &comp_grey;
#if defined(__APPLE__)
        // When the comp was warped, align_metal must re-upload the warped host
        // grey rather than reuse the pinned (unwarped) sticky grey -- otherwise
        // it aligns the unwarped grey and global_h is composed a second time.
        if (align_comp != &comp_grey) metal_invalidate_sticky_grey();
#endif
        // A warped comp is already globally registered, so the per-tile match
        // starts from zero; otherwise seed from the thumbnail pre-align.
        const bool warped = gw.warped;
        // Config::align_grid_offset_enabled: RCam's per-frame flow-grid offset (core/grid_offset.h). The reference
        // and comparison greys are shifted by the frame's offset (edge-clamped) so the tile grid starts at a
        // different place in every frame; the vectors do not change with the shift. By the frame's position among
        // the comparison frames; the offset is the table's fraction of the alignment tile (any of 8 / 16 / 32 / 64,
        // 16 = RCam's exact values). The flow consumers index the tiles through it at that same tile size (merge_ts
        // == tile_size here: half-tile refinement switches the offset off).
        int ao_x = 0, ao_y = 0;
        if (grid_offset_supported(work) && !warped && tile_size >= 8 && merge_ts == tile_size &&
            ref_grey.w == comp.w && ref_grey.h == comp.h && align_comp->w == comp.w && align_comp->h == comp.h &&
            !ref_grey.data.empty() && align_comp->data.size() >= (size_t)comp.w * (size_t)comp.h)
            rcam_grid_offset_raw(pos + 1, ao_x, ao_y, tile_size);
        FlowField flow;
        if (a63) {
            // RCam 6.3 Alignment (exact): RCam 6.3's own aligner on this frame's sensor values against the reference
            // (rob63s::align_frame), its flow texture as the FlowField the robustness and the merge read. No fallback:
            // a frame it cannot align fails the burst with the reason.
            std::string awhy;
            double a_ms = 0.0;
            bool a_ok = false;
#if !defined(__APPLE__)
            // PC verification only (environment variable ROB63S_INJECT_DIR): the 6.3 engine's own exported flow texture
            // for this frame in place of the aligner's output, through the same flow_from_texture
            if (const char* idir = std::getenv("ROB63S_INJECT_DIR"))
                a_ok = rob63s::inject_flow(idir, k, *ref_stats.rob63s, flow, &awhy);
            else
#endif
            {
                // the frame's pixels on the host (as the RCam robustness takes them, compute_robustness)
                const Image* asrc = &comp;
#if defined(__APPLE__)
                Image ahost;
                const bool have_dn = comp.dn && comp.dn->size() == (size_t)comp.h * (size_t)comp.w;
                if (!have_dn && comp.data.size() < (size_t)comp.h * (size_t)comp.w && metal_fetch_host_raw(ahost)) {
                    ahost.exposure = comp.exposure;
                    ahost.shutter_s = comp.shutter_s;
                    ahost.iso = comp.iso;
                    ahost.raw_gain = comp.raw_gain;
                    asrc = &ahost;
                }
#endif
                // RCam 8.4's per-frame grid jitter, always, by the frame's position among the comparison frames (8.4:
                // frame index, base 0). PC verification only: environment variable ROB63S_JITTER0 = no jitter
                // (RCam 6.3's own alignment exactly).
                int jitter_index = pos + 1;
#if !defined(__APPLE__)
                if (std::getenv("ROB63S_JITTER0")) jitter_index = 0;
#endif
                if (pre63_cur && pre63_cur->k == k && pre63_cur->done) {   // aligned on the prefetch thread
                    a_ok = pre63_cur->ok;
                    flow = std::move(pre63_cur->flow);
                    awhy = pre63_cur->why;
                    a_ms = pre63_cur->ms;
                    prof_add_cpu("comp:align63(prefetched)", 1.0);
                } else {
                    a_ok = rob63s::align_frame(*asrc, *ref_stats.rob63s, work, flow, &awhy, &a_ms, jitter_index);
                }
                pre63_cur.reset();
            }
            if (!a_ok) {
                report(std::string("Error: RCam ") + (work.rcam84_align_enabled ? "8.4" : "6.3") + " Alignment failed on frame " + std::to_string(k + 1) + ": " +
                           (awhy.empty() ? std::string("unknown reason") : awhy), 1.f);
                if (cache_streamed_comp_raw) fs::remove_all(cache, ec);
                return Image();
            }
            prof_add_cpu("comp:align63", a_ms);
            std::fprintf(stderr, "[rob63s] frame %d: RCam %s alignment %.1f ms (flow texture %dx%d, fso.zw %.9g %.9g)\n",
                         k + 1, work.rcam84_align_enabled ? "8.4" : "6.3", a_ms, flow.rcam_tw, flow.rcam_th, (double)flow.rcam_fso[2], (double)flow.rcam_fso[3]);
        } else if (ao_x != 0 || ao_y != 0) {
            auto shifted = [&](const Image& in) {
                Image o(in.h, in.w, 1);
                for (int y = 0; y < in.h; ++y) {
                    const int sy = std::min(in.h - 1, std::max(0, y - ao_y));
                    for (int x = 0; x < in.w; ++x)
                        o.data[(size_t)y * in.w + x] = in.data[(size_t)sy * in.w + std::min(in.w - 1, std::max(0, x - ao_x))];
                }
                return o;
            };
            const Image ref_s = shifted(ref_grey), comp_s = shifted(*align_comp);
            const Pyramid pyr_s = build_pyramid(pad_image_circular(ref_s, work.grey_tile_size(tile_size)), work.bm_factors);
            // the reference ICA / level caches are keyed on the pyramid's host addresses (CPU and GPU): drop them
            // around the shifted call; on device also the pinned moving grey, so the shifted one is uploaded
            clear_align_ref_ica_cache();
#if defined(__APPLE__)
            metal_invalidate_sticky_grey();
#endif
            flow = align(pyr_s, ref_s, comp_s, work, tile_size, init.dx * grey_scale_x, init.dy * grey_scale_y, init.angle);
            clear_align_ref_ica_cache();
#if defined(__APPLE__)
            metal_invalidate_sticky_grey();
#endif
            flow.tile_off_x = ao_x;
            flow.tile_off_y = ao_y;
        } else {
            flow = align(ref_pyr, ref_grey, *align_comp, work, tile_size,
                               warped ? 0.f : init.dx * grey_scale_x,
                               warped ? 0.f : init.dy * grey_scale_y,
                               warped ? 0.f : init.angle);
        }
        // Multi-frame trajectory consensus correction: replace blunder tiles in
        // this frame's grey-grid flow with the burst-wide consensus before it is
        // remapped to the raw grid (so the correction, in grey px, is carried
        // through by flow_to_raw_tile_grid like any other flow). Works for both
        // the plain and the globally-warped paths: the pre-pass pre-aligns each
        // frame with the SAME estimate_global_warp the loop just used, so when
        // this frame is warped its consensus is the residual trajectory in the
        // same warped frame, matching the residual `flow` tile for tile.
        // apply_consensus_correction only touches tiles that are trusted
        // (redundantly measured) AND disagree beyond the reject threshold, so a
        // clean sub-pixel offset or an unverifiable tile is left untouched.
        if (work.flow_consensus_enabled && traj_ready &&
            k >= 0 && k < (int)traj.flow.size() && traj.flow[(size_t)k].ny > 0) {
            apply_consensus_correction(flow, traj.flow[(size_t)k],
                                       traj.trusted[(size_t)k],
                                       work.flow_consensus_reject_px);
        }
        // Alignment ran on the grey. With the Bayer quad average that is half
        // resolution, so the flow is on a half-res tile grid with half-res
        // displacements, while robustness and merge both index it as
        // raw_coordinate / tile_size and add raw pixels. Convert here, before
        // anything downstream sees it. No-op when the grey is full resolution,
        // so the FFT path is unaffected.
        if (!a63)   // (RCam 6.3's flow texture is already in raw px per texel)
            flow = flow_to_raw_tile_grid(flow, comp.h, comp.w,
                                         comp_grey.h, comp_grey.w, cons_ts,
                                         work.r_Mt, work.num_threads,
                                         work.grey_tile_size(cons_ts));
        // Carry the global transform (lr/raw coords) so the merge and robustness
        // compose it back: comp_pos = H * (lr + flow).
        if (gw.warped) {
            for (int i = 0; i < 9; ++i) flow.global_h[i] = gw.H[i];
            flow.has_global_h = true;
        }
        // Per-tile affine motion model on the finalized raw-grid flow, before it
        // is uploaded to the GPU slice (metal_frame_set_flow) and before
        // robustness/merge consume it. align() now MEASURES it per tile against
        // the pixels (affine_ica_refine, seeded by fit_affine) on the grey grid
        // and flow_to_raw_tile_grid carries the Jacobian here, so the inferred
        // fit below is only the fallback for a flow that arrived without one
        // (e.g. a header-only grey skipped the measurement). Off by default
        // (Config::affine_flow_enabled); leaves flow.affine_jac empty otherwise
        // so every consumer keeps the plain per-tile vector.
        if (work.affine_flow_enabled && !flow.has_affine()) flow.fit_affine();
        // Half-tile final refinement (Config::halftile_refine_enabled): children
        // affine-seeded, parent statistics carried, gated LK polish. Each level
        // halves the tile; halftile_levels is derived from the target tile size
        // above (0 -> 1 level = ts/2; ts=4 -> as many halvings as needed). The
        // chained call re-subdivides the already-finer grid; each level's LK
        // polish runs while the child tile stays >= 6 grey px (so ts=8 is pixel-
        // refined, ts=4 carries that motion + affine, LK skipped there). From
        // here on the flow is a (2^levels) grid indexed at merge_ts.
        for (int lvl = 0; lvl < halftile_levels; ++lvl) {
            const int level_ts = std::max(2, cons_ts >> lvl);  // 16, 8, ...
            // Drop the per-tile affine Jacobian on the FINAL level when the tile
            // is small (<=4px): the tile vectors already carry the rotation
            // there, so the Jacobian is redundant (~4 floats/tile of RAM saved).
            // Intermediate levels keep it -- the next subdivision seeds from it.
            const bool last = (lvl == halftile_levels - 1);
            const bool emit_affine = !(last && merge_ts <= 4);
            halftile_subdivide_refine(flow, ref_grey,
                                      gw.warped ? gw.warped_grey : comp_grey,
                                      work, level_ts, comp.h, comp.w, emit_affine);
        }
        // Dense per-pixel optical flow (Config::dense_flow_enabled): refine the
        // finalized tile/affine/half-tile flow to one vector per grey pixel
        // (windowed Lucas-Kanade, eigenvalue-gated, accept-gated vs the seed).
        // The seed grid tile size is cons_ts, halved when half-tile ran. Runs on
        // the same (possibly globally-warped) grey the other refiners used; the
        // merge/robustness then sample flow.dense per pixel. Must precede the
        // comp_grey free below.
        if (work.dense_flow_enabled) {
            // The dense LK solves on a grey DOWNSAMPLED by dense_flow_downsample
            // (not the full FFT grey): the per-pixel solve allocates ~15 working
            // planes, so at full res that is ~16x the grey (~780MB at 12MP) and
            // the guard below used to skip it on every device frame -- "dense on"
            // did nothing. At 1/2 the working set is ~1/4, so it fits and runs.
            // The field is stored at the downsampled resolution (dense_sx/sy
            // carry the scale); the full-res merge/mask sample it via
            // sample_dense with no Metal change. Block match / affine / mask /
            // merge still use the full-res FFT grey -- only this solve is coarse.
            const int Dd = std::max(1, work.dense_flow_downsample);
            // Memory guard sized to the DOWNSAMPLED working set. On a jetsam-
            // sensitive device a transient peak over the kill threshold aborts
            // the burst, so a frame that would exceed it keeps its tile/affine/
            // half-tile flow (merge and mask fall back consistently). 0 = query
            // unavailable (e.g. harness) -> proceed.
            const uint64_t avail = prof_available_bytes();
            const size_t need = (size_t)(ref_grey.h / Dd) * (ref_grey.w / Dd) * sizeof(float);
            const uint64_t kDenseHeadroom = (uint64_t)need * 16ull + 300ull * 1024 * 1024;
            if (avail != 0 && avail < kDenseHeadroom) {
                prof_add_cpu("dense#skipped-lowmem", 1.0);
            } else {
                // The flow grid is now at merge_ts (cons_ts >> halftile levels),
                // so the dense seed samples the affine model at that tile size.
                const int seed_ts = merge_ts;
                const Image& cg = gw.warped ? gw.warped_grey : comp_grey;
                if (Dd > 1) {
                    // dense_lk_refine derives the raw/grey scale from the grey
                    // dims vs raw_h/raw_w, so handing it the 1/Dd greys makes it
                    // solve + store at that resolution automatically.
                    Image ref_ds = downsample_box_grey(ref_grey, Dd);
                    Image comp_ds = downsample_box_grey(cg, Dd);
                    dense_lk_refine(flow, ref_ds, comp_ds, work, seed_ts, comp.h, comp.w);
                } else {
                    dense_lk_refine(flow, ref_grey, cg, work, seed_ts, comp.h, comp.w);
                }
            }
        }
        // Feature-metric refinement (Config::feat_metric_refine_enabled): a tiny
        // learned CNN maps the greys to feature planes and a per-tile affine LK
        // refines the flow on those features (feat_metric.cpp). Alternative dense
        // source to dense_lk_refine; runs AFTER it so it wins when both are on.
        // Host-side like dense: memory-guarded + downsampled (the feature planes
        // and the warped-feature working set are a few FM_NF-channel planes, so
        // at full 12MP res the transient would threaten jetsam -- 1/2 grey keeps
        // it to ~150-250MB and, being nearer the grey scale the net trained on,
        // is also the more faithful feature scale).
        if (work.feat_metric_refine_enabled) {
            const int Dd = std::max(1, work.feat_metric_downsample);
            const uint64_t avail = prof_available_bytes();
            const size_t need = (size_t)(ref_grey.h / Dd) * (ref_grey.w / Dd) * sizeof(float);
            const uint64_t kFeatHeadroom = (uint64_t)need * 20ull + 300ull * 1024 * 1024;
            if (avail != 0 && avail < kFeatHeadroom) {
                prof_add_cpu("featmetric#skipped-lowmem", 1.0);
            } else {
                const int seed_ts = merge_ts;
                const Image& cg = gw.warped ? gw.warped_grey : comp_grey;
                if (Dd > 1) {
                    Image ref_ds = downsample_box_grey(ref_grey, Dd);
                    Image comp_ds = downsample_box_grey(cg, Dd);
                    feat_metric_refine(flow, ref_ds, comp_ds, work, seed_ts, comp.h, comp.w);
                } else {
                    feat_metric_refine(flow, ref_grey, cg, work, seed_ts, comp.h, comp.w);
                }
            }
        }
        prof_add_cpu("comp:align", prof_now_ms() - t_align);
        prof_mark_memory("analyze:after-align");
        debug_dump_bin("cpp_flow_" + std::to_string(pos),
                       flow.flow.data(), flow.flow.size());
        // NN mask refiner (Config::rob_mask_nn_enabled): capture this frame's
        // comp grey warped to the reference frame (the correspondence the merge
        // fetches) BEFORE comp_grey is freed; the refine consumes it against the
        // consensus below. Empty consensus (pre-pass skipped/failed, incl. the
        // device path) leaves it empty and the refine no-ops.
        // RCam MFM (§4.1): clean the finalized per-tile flow with a 3x3
        // per-component median before anyone reads it. Both robustness AND merge
        // consume the median-filtered field (nothing downstream reads the raw
        // flow), which is what rejects the tile-edge / rotation / parallax
        // outliers. Applied to the shared flow by design, gated on the rcam
        // toggle so every other path keeps its exact flow. Done before the GPU
        // upload below so the resident merge reads the same median field, and
        // before the aligned-grey capture so the refiners see the merged flow.
        // (Not on RCam 6.3's flow texture: its ConvertAlignment medians are in it already, and the texture is what the
        // robustness reads.)
        if (work.robustness_rcam_enabled && !a63 && flow.ny > 0 && flow.nx > 0 && !flow.flow.empty())
            median3x3_tile_flow(flow);
        Image mask_nn_aligned_grey;
        // (The HF-artifact NN needs only this frame's warped grey -- no consensus, no pre-pass.)
        if ((((work.rob_mask_nn_enabled || work.cref_enabled) && mask_nn_consensus.h > 0) ||
             work.hfnn_enabled || work.mann_enabled) &&
            !comp_grey.data.empty())
            mask_nn_aligned_grey = warp_comp_grey_to_ref(comp_grey, flow, merge_ts,
                                                         work.num_threads);
        // Forward-backward flow confidence (Config::fb_conf_enabled): per-tile round-trip
        // error of the FINAL merge flow (after the RCam median), measured now while the
        // comparison grey still exists; applied to the mask after every mask stage below.
        if (work.fb_consensus_enabled && !use_online && flow.ny > 0 && flow.nx > 0 &&
            flow.flow.size() >= (size_t)flow.ny * (size_t)flow.nx * 2u) {
            if (cons_flows.empty()) { cons_ny = flow.ny; cons_nx = flow.nx; }
            if (flow.ny == cons_ny && flow.nx == cons_nx) {
                cons_flows.emplace_back(flow.flow.begin(),
                                        flow.flow.begin() + (size_t)flow.ny * (size_t)flow.nx * 2u);
                cons_frames.push_back(k);
            }
        }
        std::vector<float> fb_err;
        if (work.fb_conf_enabled && !comp_grey.data.empty() && flow.ny > 0 && flow.nx > 0) {
            const double t_fb = prof_now_ms();
            fb_err = fb_tile_error(ref_grey, comp_grey, flow, comp.h, comp.w, merge_ts, work);
            prof_add_cpu("comp:fb-conf", prof_now_ms() - t_fb);
        }
        const double t_freeg = prof_now_ms();
        comp_grey = Image(); // free before robustness/kernels peak
        prof_add_cpu("comp:free-grey", prof_now_ms() - t_freeg);
        if (flow.ny <= 0 || flow.nx <= 0 || flow.flow.empty()) {
            report("Frame " + std::to_string(k + 1) + ": Metal alignment failed",
                   0.08f + 0.35f * (float)(pos + 1) / std::max(1, n - 1));
            continue;
        }

        // (The RCam 3x3 flow median ran above, before the aligned-grey capture.)

#if defined(__APPLE__)
        // The flow is the one per-frame analysis result the host still owns: the
        // CPU genuinely reads it (compute_motion_irregular, rob_compute_s) and it
        // is ~0.4MB. Copy it into the slice so the merge can reach it by offset.
        if (frames_resident && !metal_frame_set_flow(k, flow)) {
            report("Error: GPU frame state unavailable", 1.f);
            return Image();
        }
#endif
        Image rob;
        Mask8 rob8;   // rcam_mfm_merge_res: operator writes the 48MP mask here at 8-bit
        CovField covs;
        std::vector<uint8_t> rob_rows_nonzero;
        bool rob_has_nonzero = true;
        double rob_accept_frac = 1.0;   // per-frame alignment confidence (frame discard)
        // Per-frame, freed at the end of this iteration once folded into the
        // running split. Only allocated when the debug masks are requested.
        Image rob_s_select;
        Image* rob_s_select_ptr = want_s_masks ? &rob_s_select : nullptr;
        if (full_res) {
            // Keep rob ∥ kernels serialized — dual Metal peaks jetsam on 1×.
            const double t_rob = prof_now_ms();
            rob = compute_robustness_and_activity(comp, ref_stats, flow,
                                                  merge_ts, work,
                                                  rob_rows_nonzero,
                                                  rob_has_nonzero,
                                                  rob_s_select_ptr,
                                                  frames_resident ? k : -1,
                                                  &rob_accept_frac, &rob8);
            prof_add_cpu("comp:robustness", prof_now_ms() - t_rob);
            // robustness_row_activity is a pure CPU pass over the finished mask,
            // while estimate_kernels is GPU, so these two can run together. This
            // is NOT the case the comment above warns about: only one Metal
            // workload is in flight, so there is no dual Metal peak.
            //
            // Kernels are now computed unconditionally instead of behind
            // rob_has_nonzero. That is not a behaviour change: covs is already
            // discarded downstream when the mask is empty
            // (meta.covs = rob_has_nonzero ? std::move(covs) : CovField()), so
            // the result was never used in that case. It costs a wasted GPU pass
            // only when a comparison frame's mask is entirely zero, which means
            // the frame contributes nothing at all -- rare, and it does not
            // raise the peak because the allocation happens either way here.
            const double t_kern = prof_now_ms();
            std::future<CovField> cov_fut =
                std::async(std::launch::async, [&]() { worker_qos(); return estimate_kernels(comp, work); });
            covs = cov_fut.get();
            prof_add_cpu("comp:kernels", prof_now_ms() - t_kern);
        } else {
            // Same math; overlap only when peak RAM is affordable (2× crop).
            std::future<CovField> cov_fut =
                std::async(std::launch::async, [&]() { worker_qos(); return estimate_kernels(comp, work); });
            rob = compute_robustness_and_activity(comp, ref_stats, flow,
                                                  merge_ts, work,
                                                  rob_rows_nonzero,
                                                  rob_has_nonzero,
                                                  rob_s_select_ptr,
                                                  frames_resident ? k : -1,
                                                  &rob_accept_frac, &rob8);
            covs = cov_fut.get();
        }
        // RCam robustness (RCam 6.3, rob63s): a frame it could not grade fails the burst (no other operator stands
        // in). A frame without alignment contributes nothing, as on every robustness path.
        if (work.rob63s_mask_uv && (rob.h <= 0 || rob.w <= 0) && flow.ny > 0 && flow.nx > 0) {
            const std::string why = rob63s::last_error();
            report("Error: RCam MFM Robustness (RCam 6.3) failed on frame " + std::to_string(k + 1) + ": " +
                       (why.empty() ? std::string("unknown reason") : why), 1.f);
            if (cache_streamed_comp_raw) fs::remove_all(cache, ec);
            return Image();
        }
        // Consensus refiner (Config::cref_enabled): refine the finished host mask from
        // this frame's warped grey vs the reference and the leave-one-out consensus.
        // It can RAISE the mask, so the row activity is recomputed afterwards (the merge
        // skips rows it believes are all zero). Not on the 8-bit merge-res mask.
        if (work.cref_enabled && mask_nn_consensus.h > 0 && rob8.empty() &&
            mask_nn_aligned_grey.h == ref_grey.h && mask_nn_aligned_grey.w == ref_grey.w &&
            rob.h > 0 && rob.data.size() == (size_t)rob.h * rob.w * rob.c) {
            const double t_cref = prof_now_ms();
            if (cref_refine(rob, ref_grey, mask_nn_aligned_grey, mask_nn_consensus,
                            (int)comp_indices.size(), flow, merge_ts, work))
                rob_has_nonzero = robustness_row_activity(rob, rob_rows_nonzero, &rob_accept_frac,
                                                          work.frame_discard_enabled);
            prof_add_cpu("comp:cref", prof_now_ms() - t_cref);
        }
        // HF-artifact NN (Config::hfnn_enabled): refines the mask only in HF / repeated-
        // pattern areas from this frame's warped grey (no consensus). Can raise the mask,
        // so row activity is recomputed. Not on the 8-bit merge-res mask.
        if (work.hfnn_enabled && rob8.empty() &&
            mask_nn_aligned_grey.h == ref_grey.h && mask_nn_aligned_grey.w == ref_grey.w &&
            rob.h > 0 && rob.data.size() == (size_t)rob.h * rob.w * rob.c) {
            const double t_hfnn = prof_now_ms();
            if (hfnn_refine(rob, ref_grey, mask_nn_aligned_grey, flow, merge_ts, work))
                rob_has_nonzero = robustness_row_activity(rob, rob_rows_nonzero, &rob_accept_frac,
                                                          work.frame_discard_enabled);
            prof_add_cpu("comp:hfnn", prof_now_ms() - t_hfnn);
        }
        // Misalignment-artifact NN (Config::mann_enabled): refines the mask only on tiles
        // with irregular flow (shifted / doubled edges, tile stairs) from this frame's
        // warped grey (no consensus). Can raise the mask, so row activity is recomputed.
        if (work.mann_enabled && rob8.empty() &&
            mask_nn_aligned_grey.h == ref_grey.h && mask_nn_aligned_grey.w == ref_grey.w &&
            rob.h > 0 && rob.data.size() == (size_t)rob.h * rob.w * rob.c) {
            const double t_mann = prof_now_ms();
            if (mann_refine(rob, ref_grey, mask_nn_aligned_grey, flow, merge_ts, work))
                rob_has_nonzero = robustness_row_activity(rob, rob_rows_nonzero, &rob_accept_frac,
                                                          work.frame_discard_enabled);
            prof_add_cpu("comp:mann", prof_now_ms() - t_mann);
        }
        // Forward-backward confidence: multiply the finished mask (host fp32 and/or the
        // 8-bit merge-res mask) by C(e). Last, so no refiner can raise it back.
        if (!fb_err.empty()) {
            const double t_fba = prof_now_ms();
            const bool host_rob = rob.h > 0 && rob.data.size() == (size_t)rob.h * rob.w * rob.c;
            const double mean_c = fb_apply_confidence(host_rob ? &rob : nullptr,
                                                      rob8.empty() ? nullptr : &rob8,
                                                      fb_err, flow, comp.h, comp.w, merge_ts, work);
            if (host_rob)
                rob_has_nonzero = robustness_row_activity(rob, rob_rows_nonzero, &rob_accept_frac,
                                                          work.frame_discard_enabled);
            prof_add_cpu("comp:fb-apply", prof_now_ms() - t_fba);
            prof_add_cpu("fb#mean-conf", mean_c);
        }
        // rcam_mfm_merge_res: the operator wrote the 48MP mask straight into rob8 at
        // 8-bit (~48MB/frame, the raw-res budget) -- no 48MP fp32 mask was ever built,
        // so the per-frame transient stays small. rob is empty here.
        // Frame discard (Config::frame_discard_enabled): a comparison frame whose
        // alignment confidence -- the fraction of mask samples confidently
        // accepted -- is below the threshold cannot be aligned (motion blur, a
        // hand over the lens, a scene change, motion beyond the search range), so
        // drop it entirely. Routed through rob_has_nonzero=false, the existing
        // no-contribution path: the merge is SKIPPED and the frame's flow/covs
        // are not cached -- this REMOVES work, never adds RAM or GPU. The
        // reference and the kept frames still merge.
        if (work.frame_discard_enabled && rob_has_nonzero &&
            rob_accept_frac < (double)work.frame_discard_min_fraction) {
            rob_has_nonzero = false;
            prof_add_cpu("frame#discarded-unalignable", 1.0);
        }
        // Save Reference pass: the comparison frame is the reference's own copy; it merges nothing (see the
        // ref_demosaic_hard setup), through the same no-contribution path as a discarded frame.
        if (ref_pass_demosaic) rob_has_nonzero = false;
        // NN mask refiner: darken the mask per the net (Config::rob_mask_nn_
        // enabled). No-op unless the mask is host-resident AND the consensus +
        // this frame's aligned grey were built (CPU/harness path); on device the
        // mask is a GPU slice and this returns immediately (the Metal apply twin
        // handles it). rob_mask_nn_refine re-checks every precondition.
        if (work.rob_mask_nn_enabled && mask_nn_consensus.h > 0 &&
            mask_nn_aligned_grey.h == ref_grey.h && mask_nn_aligned_grey.w == ref_grey.w &&
            rob.h == ref_grey.h && rob.w == ref_grey.w)
            rob_mask_nn_refine(rob, ref_grey, mask_nn_aligned_grey, mask_nn_consensus,
                               flow, merge_ts, work);
#if defined(__APPLE__)
        // RCam MFM returns a HOST mask (guide resolution); the resident fused
        // merge reads the GPU rob slot, which the rcam path never wrote (the
        // standard resident robustness writes it in-kernel). Push the finished mask
        // into slot k and mark its robustness ready, so the fused merge accepts the
        // frame instead of refusing it ("rob 0"). No-op off the resident path --
        // there the online / non-fused merge consumes the host mask directly.
        if (work.robustness_rcam_enabled && frames_resident && rob_has_nonzero &&
            !rob.data.empty())
            metal_frame_put_rob(k, rob);
#endif
        // Folded in here rather than beside absorb_robustness_sum, because that
        // call is made in only two of the three stash branches -- the cached
        // banded path defers to build_robustness_sum after the loop, and would
        // otherwise be missing from the split entirely. Frame order matches, and
        // rob*sel + rob*(1-sel) == rob exactly for sel in {0,1}, so the two
        // accumulators still partition acc_rob.
        ++comp_seen;
        if (!rob_has_nonzero) {
            if (rob.h <= 0 || rob.w <= 0) ++skip_rob_empty;
            else                          ++skip_rob_zero;
        }
        if (want_s_masks)
            absorb_robustness_split(acc_rob_s1, acc_rob_s2, rob, rob_s_select,
                                    have_acc_rob_split);
        debug_dump_bin("cpp_mask_" + std::to_string(pos),
                       rob.data.data(), rob.data.size());
        if (debug) {
            const std::string mask_name = "mask_" + std::to_string(pos);
            const std::string cov_name = "cov_comp_" + std::to_string(pos);
            append_image_summary(debug_summary, mask_name.c_str(), rob);
            append_cov_summary(debug_summary, cov_name.c_str(), covs);
        }
        const double t_stash = prof_now_ms();
        if (work.rcam84_merge_active) {
            // RCam 8.4 merge: rob84s merged this frame already (in burst order) -- nothing is kept for a merge here
            if (want_acc_rob) {
                if (!rob8.empty()) absorb_robustness_sum_u8(acc_rob, rob8, have_acc_rob);
                else               absorb_robustness_sum(acc_rob, rob, have_acc_rob);
            }
            comp = Image();
            rob = Image();
            covs = CovField();
            flow = FlowField();
            rob_rows_nonzero.clear();
            rob_rows_nonzero.shrink_to_fit();
            if (rob_has_nonzero) n_comp_ok++;
        } else if (use_online) {
#if defined(__APPLE__)
            // Same frames in the same order the banded path walks, so the
            // robustness sum is float-for-float what it produces.
            if (want_acc_rob) {
                if (!rob8.empty()) absorb_robustness_sum_u8(acc_rob, rob8, have_acc_rob);
                else               absorb_robustness_sum(acc_rob, rob, have_acc_rob);
            }
            bool merged = true;
            bool contributed = false;
            if (!rob_has_nonzero) {
                online_skip_rejected++;
            } else if (comp.h <= 0 || comp.w <= 0) {
                online_skip_nodata++;
            } else if (!merge_comp_band(comp, flow, covs, rob, merge_ts,
                                        num_sink, den_sink, 0, work, k, &rob8)) {
                // The GPU refused the frame -- geometry, an allocation, or the
                // upload. Dropping that silently is how a burst ends up as the
                // reference frame alone with nothing reported anywhere.
                online_skip_gpu++;
            } else {
                contributed = true;
                online_pending.push_back(k);
                // Commit in groups, not per frame: the accumulator fusion needs
                // several frames queued together, and a frame's GPU buffers
                // cannot be released until its work has run.
                if ((int)online_pending.size() >= online_fuse) {
                    merged = metal_merge_flush_online();
                    for (int fk : online_pending) metal_merge_release_frame(fk);
                    online_pending.clear();
                }
            }
            // Everything this frame owned goes here. Nothing is carried to the
            // merge phase, which is what makes the working set flat in n.
            comp = Image();
            rob = Image();
            covs = CovField();
            flow = FlowField();
            rob_rows_nonzero.clear();
            rob_rows_nonzero.shrink_to_fit();
            if (!merged) {
                report("Error: GPU merge failed (memory?)", 1.f);
                metal_merge_end_online();
                if (cache_streamed_comp_raw) fs::remove_all(cache, ec);
                return Image();
            }
            // Only frames that reached the accumulator count. Counting every
            // analyzed frame meant a burst where none of them merged still
            // looked fully analysed, and the output -- the reference alone --
            // came out with no error at all.
            if (contributed) n_comp_ok++;
            prof_mark_memory("merge:online-frame");
#endif
        } else if (stream_comp_raw) {
            // Keep flow/R/cov in RAM. For DNG-file input, spill normalized Bayer
            // async; for direct RAW, reload the original uint16 frame later.
            // Grow-only L2/Alg.5 scratch stays until merge.
            // Hand the frame to the GPU now. It has to go there before the
            // merge either way, and doing it here replaces a 48.8MB write to
            // disk plus the matching read back (comp:spill-drain plus most of
            // merge:gpu-upload) with the upload that was going to happen anyway.
            //
            // Peak footprint is unaffected: these buffers are resident during
            // merge:band regardless, which is where the peak occurs. This only
            // moves the allocation earlier, into a phase whose working set is
            // well below that peak.
            bool uploaded_to_gpu = false;
#if defined(__APPLE__)
            // Uploading each frame as it is analyzed removes the disk round
            // trip, but residency grows with the burst -- roughly 110MB per
            // comparison frame at 12MP once image, covariance and mask are
            // counted. A 15-frame burst would add about 770MB over an 8-frame
            // one, which is more than the headroom allows.
            //
            // So stop when headroom gets tight and fall back to spilling. A long
            // burst then degrades in speed rather than being killed, and short
            // bursts are unaffected. prof_available_bytes returns 0 when the
            // query is unavailable, which is treated as no constraint.
            constexpr uint64_t kMinHeadroomForUpload = 700ull * 1024ull * 1024ull;
            const uint64_t avail = prof_available_bytes();
            const bool headroom_ok = (avail == 0) || (avail > kMinHeadroomForUpload);
            // On the resident path the frame is already in its slice and the fused
            // merge reads it there. Uploading it again into the per-frame merge
            // cache would duplicate ~110MB per frame for nothing.
            if (frames_resident) {
                uploaded_to_gpu = true;
            } else if (rob_has_nonzero && comp.h > 0 && comp.w > 0 && headroom_ok) {
                uploaded_to_gpu = metal_merge_prefetch_frame(comp, flow, covs, rob, k);
            }
#endif
            if (uploaded_to_gpu) {
                comp = Image();
            } else if (cache_streamed_comp_raw && rob_has_nonzero) {
                const int sk = k;
                auto spill_img = std::make_shared<Image>(std::move(comp));
                const fs::path spill_path = cache / ("f" + std::to_string(sk) + ".raw");
                spill_fut = std::async(std::launch::async, [spill_path, spill_img]() {
                    worker_qos();
                    return save_image(spill_path, *spill_img);
                });
                spill_pending = true;
            } else {
                comp = Image();
            }
            // Same frames in the same order build_robustness_sum walked, so
            // the sum is float-for-float what it produced.
            if (want_acc_rob) {
                if (!rob8.empty()) absorb_robustness_sum_u8(acc_rob, rob8, have_acc_rob);
                else               absorb_robustness_sum(acc_rob, rob, have_acc_rob);
            }

            CachedCompMeta meta;
            meta.index = k;
            if (uploaded_to_gpu) {
                // The GPU holds img, flow, cov and rob for this frame, and
                // acquire_frame_gpu serves them from that cache for every band,
                // so the host copies are dead weight from here to the merge --
                // about 61MB per frame, 427MB across a burst. Peak footprint
                // moved to analyze:frame-end once frames began uploading during
                // analysis, which is exactly where this was accumulating.
                meta.flow = FlowField();
                meta.rob = Image();
                meta.covs = CovField();
            } else {
                meta.flow = rob_has_nonzero ? std::move(flow) : FlowField();
                meta.rob = std::move(rob);
                meta.rob8 = rob_has_nonzero ? std::move(rob8) : Mask8();
                meta.covs = rob_has_nonzero ? std::move(covs) : CovField();
            }
            meta.rob_rows_nonzero = std::move(rob_rows_nonzero);
            meta.rob_has_nonzero = rob_has_nonzero;
            cached_meta.push_back(std::move(meta));
            if (rob_has_nonzero) n_comp_ok++;
        } else {
            CachedCompFrame fc;
            fc.index = k;
            fc.flow = rob_has_nonzero ? std::move(flow) : FlowField();
            fc.rob = std::move(rob);
            fc.rob8 = rob_has_nonzero ? std::move(rob8) : Mask8();
            fc.covs = rob_has_nonzero ? std::move(covs) : CovField();
            fc.comp = rob_has_nonzero ? std::move(comp) : Image();
            fc.rob_rows_nonzero = std::move(rob_rows_nonzero);
            fc.rob_has_nonzero = rob_has_nonzero;
            cached.push_back(std::move(fc));
            if (rob_has_nonzero) n_comp_ok++;
        }
        prof_add_cpu("comp:stash+free-raw", prof_now_ms() - t_stash);
        prof_add_cpu("comp:frame(total)", prof_now_ms() - t_frame_total);
        prof_mark_memory("analyze:frame-end");
    }
    drain_spill();
    if (mps_warm.valid()) mps_warm.get();
    if (pref_fut.valid()) (void)pref_fut.get(); // drain unused prefetch

    // Save Reference pass: no comparison frame merges by design (the reference alone, demosaiced).
    if (n_comp_ok < 1 && !ref_pass_demosaic) {
        if (cache_streamed_comp_raw) fs::remove_all(cache, ec);
        char why[256];
        std::snprintf(why, sizeof(why),
                      "Error: no comparison frame merged (%d seen; mask empty %d, "
                      "mask all-zero %d; online: rejected %d, no data %d, gpu %d)",
                      comp_seen, skip_rob_empty, skip_rob_zero,
                      online_skip_rejected, online_skip_nodata, online_skip_gpu);
        report(why, 1.f);
#if defined(__APPLE__)
        metal_merge_end_online();
#endif
        return Image();
    }

    // Burst consensus: now that every frame's vectors exist, test each frame's shift per
    // tile against the other frames, and scale its stored mask (host, 8-bit, or already
    // in the GPU merge cache) by the confidence before the merge reads it.
    if (work.fb_consensus_enabled && !use_online && cons_flows.size() >= 3u) {
        const double t_cons = prof_now_ms();
        const std::vector<float> tstruct =
            consensus_tile_structure(ref_grey, ref_h, ref_w, cons_ny, cons_nx, merge_ts, work);
        const std::vector<std::vector<float>> cerr =
            burst_consensus_error(cons_flows, cons_frames, ref_index, cons_ny, cons_nx,
                                  merge_ts, tstruct, work);
        // The mask of burst frame fk, wherever it is stored now.
        auto mask_of = [&](int fk, float*& d, int& h, int& w, int& c, uint8_t*& d8, int& h8, int& w8) {
            d = nullptr; d8 = nullptr; h = w = c = h8 = w8 = 0;
            Image* rp = nullptr;
            Mask8* mp = nullptr;
            for (CachedCompFrame& fc : cached) if (fc.index == fk) { rp = &fc.rob; mp = &fc.rob8; }
            for (CachedCompMeta& m : cached_meta) if (m.index == fk) { rp = &m.rob; mp = &m.rob8; }
            if (rp && rp->h > 0 && rp->w > 0 && rp->data.size() == (size_t)rp->h * rp->w * rp->c) {
                d = rp->data.data(); h = rp->h; w = rp->w; c = rp->c;
            }
            if (mp && !mp->empty()) { d8 = mp->data.data(); h8 = mp->h; w8 = mp->w; }
#if defined(__APPLE__)
            if (!d && !d8) d = metal_merge_frame_rob(fk, h, w, c);   // uploaded during analysis
#endif
        };
        double csum = 0.0;
        int capplied = 0;
        for (size_t i = 0; i < cons_frames.size() && i < cerr.size(); ++i) {
            if (cerr[i].empty()) continue;
            float* d; uint8_t* d8; int h, w, c, h8, w8;
            mask_of(cons_frames[i], d, h, w, c, d8, h8, w8);
            if (!d && !d8) continue;
            csum += fb_apply_confidence_raw(d, h, w, c, d8, h8, w8, cerr[i], cons_ny, cons_nx,
                                            ref_h, ref_w, merge_ts, /*subdiv=*/1,
                                            work.fb_consensus_tau_px, work);
            ++capplied;
        }
        // Save-mask: the streamed path summed the masks inside the loop (before this
        // check), so rebuild the sum from the scaled masks; the cached path sums later.
        if (want_acc_rob && stream_comp_raw && capplied > 0) {
            acc_rob = Image();
            have_acc_rob = false;
            for (const CachedCompMeta& m : cached_meta) {
                float* d; uint8_t* d8; int h, w, c, h8, w8;
                mask_of(m.index, d, h, w, c, d8, h8, w8);
                if (d8) {
                    Mask8 tmp; tmp.h = h8; tmp.w = w8; tmp.data.assign(d8, d8 + (size_t)h8 * w8);
                    absorb_robustness_sum_u8(acc_rob, tmp, have_acc_rob);
                } else if (d) {
                    Image tmp(h, w, c);
                    std::copy(d, d + (size_t)h * w * c, tmp.data.begin());
                    absorb_robustness_sum(acc_rob, tmp, have_acc_rob);
                }
            }
        }
        prof_add_cpu("merge:burst-consensus", prof_now_ms() - t_cons);
        prof_add_cpu("consensus#frames", (double)capplied);
        if (capplied > 0) prof_add_cpu("consensus#mean-conf", csum / capplied);
    }

    // Release reference-side helpers not needed during merge.
    // The grey FFT is finished for this burst, so everything MPSGraph holds --
    // the compiled plan as well as the staging buffers -- is dead weight through
    // the merge, which is where peak footprint occurs. Rebuilt after the burst
    // below, off the shutter path.
    // Buffers only. Releasing the compiled graph as well meant the next burst
    // recompiled it (~1100ms at 12MP) on its reference frame whenever the
    // detached prewarm had not finished -- which is the intermittent slow FFT.
    // The buffers are the memory that has to go before the merge peak.
    mps_fft_release_buffers();
    clear_align_ref_ica_cache();
    ref_grey = Image();
    ref_pyr = Pyramid();
    ref_stats = RefStats();

    if (ref.h <= 0) {
        if (cache_streamed_comp_raw) fs::remove_all(cache, ec);
        report("Error: reference frame missing for merge", 1.f);
#if defined(__APPLE__)
        metal_merge_end_online();
#endif
        return Image();
    }

    const int Hs = (int)std::lround(work.scale * ref.h);
    const int Ws = (int)std::lround(work.scale * ref.w);

    // Only the save-mask debug path needs the accumulated robustness now that
    // the adaptive denoiser is removed.
    const bool accumulate_r = work.robustness_save_mask;
    const double t_accrob = prof_now_ms();
    // Streamed frames were summed in the loop above, as each was released.
    if (want_acc_rob && !stream_comp_raw)
        build_robustness_sum(cached, cached_meta, stream_comp_raw, acc_rob, have_acc_rob);
    prof_add_cpu("merge:acc-rob-sum", prof_now_ms() - t_accrob);
    const Image* acc_rob_ptr = (accumulate_r && have_acc_rob) ? &acc_rob : nullptr;
    if (have_acc_rob) {
        debug_dump_bin("cpp_acc_rob", acc_rob.data.data(), acc_rob.data.size());
        if (debug) append_image_summary(debug_summary, "acc_rob", acc_rob);
    }

    const double t_open = prof_now_ms();
    DngStreamWriter writer;
    const std::string& model = work.camera_model.empty() ? std::string("HandheldSR-x2") : work.camera_model;
    const std::string& make = work.camera_make.empty() ? std::string("HandheldSR") : work.camera_make;
    const CaptureExif dng_exif = DngStreamWriter::exif_from_config(work);
    if (!writer.open(dng_path, Ws, Hs, model, work.orientation,
                     work.has_color_matrix ? work.color_matrix : nullptr,
                     work.white_balance,
                     work.bake_srgb, make,
                     work.has_cam_to_srgb ? work.cam_to_srgb : nullptr,
                     // Unwhitened rows are true camera-space raw again: the writer
                     // then emits AsShotNeutral=1/gain and stores the real gains in
                     // the private tag for the app render.
                     work.raw_prewhitened && !dng_unwhiten_active(work, nch),
                     work.dng_codec, &dng_exif, work.num_threads)) {
        if (cache_streamed_comp_raw) fs::remove_all(cache, ec);
        report("Error: cannot open output DNG", 1.f);
#if defined(__APPLE__)
        metal_merge_end_online();
#endif
        return Image();
    }

    const float pscale = std::min(1.f, (float)maxPreviewDim / (float)std::max(Hs, Ws));
    const int ph = std::max(1, (int)(Hs * pscale));
    const int pw = std::max(1, (int)(Ws * pscale));
    Image preview(ph, pw, 3);

    // Band size: both 1× and 2× double-buffer GPU+host.
    //
    // Accumulator RAM is (band_budget x slot_count), so a half-size band with
    // two slots costs exactly what one full-size slot cost before, while
    // letting band N+1 encode against slot B while band N is still executing
    // in slot A. Single-slot 1× had to waitUntilCompleted before every band
    // (ensure_acc_buffers), which serialized the whole merge.
    //
    // Host side shrinks outright: num/den dual bands are 4 x band bytes, so
    // halving the band halves that too (~370MB -> ~185MB at full-res scale-2).
    // Same math: band height never affects a pixel's accumulation order.
    const size_t out_px = (size_t)Hs * (size_t)Ws;
    const bool heavy_1x = out_px >= 28ull * 1000ull * 1000ull; // ~full-res scale-2
#if defined(__APPLE__)
    const size_t band_budget = heavy_1x ? (96u * 1024u * 1024u) : (384u * 1024u * 1024u);
#else
    const size_t band_budget = 64u * 1024u * 1024u;
#endif
    const size_t bytes_per_row = (size_t)Ws * nch * 4 * 2; // num+den float row
    int band_rows = (int)std::max<size_t>(4, band_budget / std::max<size_t>(1, bytes_per_row));
    band_rows = std::min(band_rows, Hs);
    // ~480 rows fits the 96MB per-slot budget at full-res scale-2 (2 slots).
    if (heavy_1x) band_rows = std::min(band_rows, 480);
    // Only the num/den paths stage 16-bit rows on the host; the fused merge hands
    // back a pooled GPU buffer the writer reads in place.
    std::vector<uint16_t> row16;
    if (!use_fused) row16.resize((size_t)band_rows * (size_t)Ws * 3u);
    prof_add_cpu("merge:open+alloc", prof_now_ms() - t_open);
    // Which codec the strip actually got. Recorded because the one time this was
    // wrong -- a stale saved preset pinning it to 0 -- the only symptom was a
    // 292MB file, and nothing in the report said so.
    prof_add_cpu("out:dng-codec#", (double)work.dng_codec);

    Image comp_scratch;
#if defined(__APPLE__)
    // Upload comparison frames to GPU before the band loop so merge isn't
    // stalled on the first band's PCIe copies. On full-res, drop host R/cov
    // after each upload so we never hold host+GPU copies of every frame.
    report("Preparing GPU merge", 0.46f);
    const double t_prefetch = prof_now_ms();
    // Double-buffered on 1× too: the band was halved above to keep peak
    // accumulator RAM identical while restoring cross-band GPU overlap.
    // begin_burst already ran before the analysis loop and would clear the
    // frames uploaded there. All that is still wanted here is the scratch trim
    // it used to do, so merge is not fighting the analyze temporaries.
    metal_trim_analyze_scratch();
    if (use_fused) {
        // Nothing to prepare: every frame is in its slice, and the reload branch
        // below would call the loader again and decode the burst a second time.
    } else if (stream_comp_raw) {
        for (CachedCompMeta& meta : cached_meta) {
            if (!meta.rob_has_nonzero) continue;
            if (metal_merge_has_frame(meta.index)) {
                // Uploaded during analysis; nothing to reload.
                if (heavy_1x) {
                    meta.rob = Image();
                    meta.covs = CovField();
                    meta.flow = FlowField();
                }
                continue;
            }
            if (!load_streamed_comp_raw(meta.index, comp_scratch)) continue;
            if (metal_merge_prefetch_frame(comp_scratch, meta.flow, meta.covs, meta.rob,
                                           meta.index)) {
                meta.rob = Image();
                meta.covs = CovField();
                meta.flow = FlowField();
            }
            if (heavy_1x) comp_scratch = Image();
        }
        comp_scratch = Image();
    } else {
        for (CachedCompFrame& fc : cached) {
            if (!fc.rob_has_nonzero) continue;
            if (metal_merge_prefetch_frame(fc.comp, fc.flow, fc.covs, fc.rob, fc.index)) {
                fc.comp = Image();
                if (heavy_1x) {
                    fc.rob = Image();
                    fc.covs = CovField();
                    fc.flow = FlowField();
                }
            }
        }
    }
    // Includes the disk reload / re-decode of every comparison frame on 1×.
    prof_add_cpu("merge:gpu-upload", prof_now_ms() - t_prefetch);
    prof_mark_memory("merge:frames-resident");
#endif

    AccumDiag diag;
    MergeDebugStats merge_debug;
    if (work.rcam84_merge_active) {
        // RCam 8.4 merge: every frame is merged already; encode RCam 8.4's normalised rows band by band
        report("Merging output", 0.48f);
        for (int y0 = 0; y0 < Hs; y0 += band_rows) {
            const int bh = std::min(band_rows, Hs - y0);
            std::string why;
            if (!encode_merge84_band(*merge84, y0, bh, work, nch, preview, pscale, ph, pw, Ws, row16, &why)) {
                report("Error: RCam 8.4 merge: " + why, 1.f);
                writer.close();
                if (cache_streamed_comp_raw) fs::remove_all(cache, ec);
                return Image();
            }
            writer.write_rows(row16.data(), bh);
            report("Merging output", 0.48f + 0.50f * (float)(y0 + bh) / Hs);
        }
    } else {
#if defined(__APPLE__)
    // Dual host bands + async Deflate for both 1× and 2×. 1× still uses a
    // single GPU acc slot (ensure_acc waits/readbacks before reuse).
    Image num_bands[2], den_bands[2];
    std::vector<uint16_t> row16_async[2];
    if (!use_fused && !use_online) {
        row16_async[0].resize(row16.size());
        row16_async[1].resize(row16.size());
    }
    if (use_online) {
        // The reference is the last contribution, and it needs the accumulated
        // robustness, which only exists once every frame has been merged.
        report("Merging output", 0.48f);
        const double t_ref_online = prof_now_ms();
        if (!online_pending.empty()) {
            if (!metal_merge_flush_online()) {
                report("Error: GPU merge failed (memory?)", 1.f);
                metal_merge_end_online();
                writer.close();
                if (cache_streamed_comp_raw) fs::remove_all(cache, ec);
                return Image();
            }
            for (int fk : online_pending) metal_merge_release_frame(fk);
            online_pending.clear();
        }
        merge_ref_band(ref, ref_covs, num_sink, den_sink, 0, work, acc_rob_ptr);
        const f32* nump = nullptr;
        const f32* denp = nullptr;
        const bool got = metal_merge_map_online(&nump, &denp, nullptr);
        prof_add_cpu("merge:online-ref+readback", prof_now_ms() - t_ref_online);
        prof_mark_memory("merge:online");
        if (!got) {
            report("Error: GPU merge failed (memory?)", 1.f);
            metal_merge_end_online();
            writer.close();
            if (cache_streamed_comp_raw) fs::remove_all(cache, ec);
            return Image();
        }
        // Was untimed, and it is a serial scan of the whole output: 48.8M
        // pixels, both accumulators, six isfinite tests each, to produce one
        // status line. Now chunked inside accumulate_diag_ptr (counts, so any
        // order gives the same numbers) and on the record.
        const double t_diag = prof_now_ms();
        accumulate_diag_ptr(nump, denp, (size_t)Hs * (size_t)Ws, nch, diag);
        prof_add_cpu("out:accum-diag", prof_now_ms() - t_diag);

        // Rows come out of one finished accumulator, so encoding is a plain
        // top-to-bottom sweep. Nothing to overlap it with -- the GPU is idle by
        // now -- which is the cost of not banding.
        //
        // This loop was the single largest untimed block in the burst. The
        // normalise used to take the accumulator through
        // metal_normalize_band_rgb16_ptr, which allocated a fresh 46.4MB buffer
        // for num, another for den and a 23.2MB output, then memcpyd the
        // accumulator into them -- from one Shared buffer into another, thirteen
        // times over. metal_normalize_online_rows_rgb16 binds the accumulator
        // where it already lives and hands back the 16-bit rows in a pooled GPU
        // buffer the writer reads in place: no allocation, no copies, same bytes.
        const double t_encode = prof_now_ms();
        const size_t stride = (size_t)Ws * (size_t)nch;
        for (int y0 = 0; y0 < Hs; y0 += band_rows) {
            const int bh = std::min(band_rows, Hs - y0);
            const uint16_t* gpu_rows = nullptr;
#if defined(__APPLE__)
            (void)metal_normalize_online_rows_rgb16(y0, bh, Ws, nch, work, &gpu_rows);
#endif
            if (gpu_rows) {
                encode_band_rows_ptr(nump + (size_t)y0 * stride,
                                     denp + (size_t)y0 * stride,
                                     y0, bh, work, nch, preview, pscale, ph, pw, Ws,
                                     row16, /*dng_rows_done*/true);
                writer.write_rows(gpu_rows, bh);
            } else {
                if (row16.size() < (size_t)bh * (size_t)Ws * 3u)
                    row16.resize((size_t)bh * (size_t)Ws * 3u);
                encode_band_rows_ptr(nump + (size_t)y0 * stride,
                                     denp + (size_t)y0 * stride,
                                     y0, bh, work, nch, preview, pscale, ph, pw, Ws, row16);
                writer.write_rows(row16.data(), bh);
            }
            report("Merging output", 0.48f + 0.50f * (float)(y0 + bh) / Hs);
        }
        prof_add_cpu("out:online-encode+write", prof_now_ms() - t_encode);
        // Accumulator released with the burst, not before: nump/denp point
        // into it and are used above.
        metal_merge_end_online();
    } else if (use_fused) {
        // One dispatch per band: every comparison frame and then the reference,
        // accumulated in registers and written straight out as 16-bit rows. No
        // num/den anywhere, so the band accumulators and the host band images are
        // both gone, and so is the read-modify-write traffic that dominated the
        // merge's GPU time.
        report("Merging output", 0.48f);
        metal_merge_fused_reset_diag();

        std::vector<int> fused_slots;
        fused_slots.reserve(cached_meta.size() + cached.size());
        for (const CachedCompMeta& meta : cached_meta)
            if (meta.rob_has_nonzero) fused_slots.push_back(meta.index);
        for (const CachedCompFrame& fc : cached)
            if (fc.rob_has_nonzero) fused_slots.push_back(fc.index);

        // Same sample grid the host loop used: step = ceil(1/pscale), and both
        // preview indices truncated from the absolute output coordinate.
        const int prev_step = std::max(1, (int)std::ceil(1.f / std::max(pscale, 1e-6f)));

        // The DNG write runs on its own thread against the band the GPU has
        // finished, while the next band is produced into the other pooled output
        // buffer -- which is why metal_merge_band_fused takes a slot.
        std::thread write_thr;
        auto join_write = [&]() { if (write_thr.joinable()) write_thr.join(); };
        bool fused_ok = true;
        int band_index = 0;
        const double t_fused = prof_now_ms();
        for (int y0 = 0; y0 < Hs; y0 += band_rows, ++band_index) {
            const int bh = std::min(band_rows, Hs - y0);
            const uint16_t* rows = nullptr;
            const bool got = metal_merge_band_fused(
                fused_slots.data(), (int)fused_slots.size(), ref_index,
                y0, bh, Hs, Ws, nch, merge_ts, work,
                prev_step, ph, pw, pscale, band_index & 1, &rows);
            if (!got || !rows) { fused_ok = false; break; }
            // Wait for the write two bands back before handing out a new one: the
            // buffer this band used is the one that write was reading.
            join_write();
            write_thr = std::thread([&writer, rows, bh]() {
                worker_qos();
                writer.write_rows(rows, bh);
            });
            report("Merging output", 0.48f + 0.50f * (float)(y0 + bh) / Hs);
        }
        join_write();
        prof_add_cpu("merge:band-fused(total)", prof_now_ms() - t_fused);
        prof_mark_memory("merge:band-fused");

        if (!fused_ok) {
            // Say which guard refused. "(memory?)" was a guess, and on the burst
            // that exposed this it was wrong by 1.5GB.
            report(std::string("Error: fused merge refused - ") +
                       metal_merge_fused_refusal(),
                   1.f);
            writer.close();
            if (cache_streamed_comp_raw) fs::remove_all(cache, ec);
            return Image();
        }

        metal_merge_fused_read_diag(diag, (size_t)Hs * (size_t)Ws);

        // The thumbnail, from the normalized camera RGB the kernel sampled. Same
        // pixels, same transform as the num/den path -- see preview_store_sample.
        if (const float* pv = metal_merge_fused_preview()) {
            const double t_prev = prof_now_ms();
            for (int py = 0; py < ph; ++py) {
                for (int px = 0; px < pw; ++px) {
                    const size_t o = ((size_t)py * (size_t)pw + (size_t)px) * 3u;
                    preview_store_sample(preview, py, px, pv[o], pv[o + 1], pv[o + 2],
                                         work, nch);
                }
            }
            prof_add_cpu("out:preview-transform", prof_now_ms() - t_prev);
        }
    } else {
    int cur = 0;
    bool have_ready = false;
    int ready = 0, ready_y0 = 0, ready_bh = 0;
    std::thread encode_thr;
    auto join_encode = [&]() {
        if (encode_thr.joinable()) encode_thr.join();
    };
    report("Merging output", 0.48f);
    for (int y0 = 0; y0 < Hs; y0 += band_rows) {
        const double t_band = prof_now_ms();
        const int bh = std::min(band_rows, Hs - y0);
        cur ^= 1;
        const double t_join = prof_now_ms();
        join_encode();
        prof_add_cpu("merge:wait-dng-encode", prof_now_ms() - t_join);
        Image& num_band = num_bands[cur];
        Image& den_band = den_bands[cur];
        if (num_band.h != bh || num_band.w != Ws || num_band.c != nch) {
            try {
                num_band = Image(bh, Ws, nch);
                den_band = Image(bh, Ws, nch);
            } catch (...) {
                report("Error: out of memory during merge", 1.f);
                join_encode();
                metal_merge_set_single_acc_slot(false);
                writer.close();
                if (cache_streamed_comp_raw) fs::remove_all(cache, ec);
                return Image();
            }
        }

        // On 1× (single acc slot) the previous band's waitUntilCompleted +
        // readback happens inside the first ensure_acc_buffers below, so this
        // bucket is "GPU stall + encode", not encode alone.
        const double t_comp_bands = prof_now_ms();
        if (stream_comp_raw) {
            for (const CachedCompMeta& meta : cached_meta) {
                if (!meta.rob_has_nonzero ||
                    !robustness_band_can_contribute(meta.rob_rows_nonzero, y0, bh,
                                                    work.scale, work.bayer_mode, ref_h,
                                                    work.merge_center_sample, rob_fetch_bilinear,
                                                    work.rob63s_mask_uv))
                    continue;
                if (metal_merge_has_frame(meta.index)) {
                    Image empty;
                    merge_comp_band(empty, meta.flow, meta.covs, meta.rob, merge_ts,
                                    num_band, den_band, y0, work, meta.index, &meta.rob8);
                    continue;
                }
                if (!load_streamed_comp_raw(meta.index, comp_scratch)) continue;
                merge_comp_band(comp_scratch, meta.flow, meta.covs, meta.rob, merge_ts,
                                num_band, den_band, y0, work, meta.index, &meta.rob8);
            }
        } else {
            for (const CachedCompFrame& fc : cached) {
                if (!fc.rob_has_nonzero ||
                    !robustness_band_can_contribute(fc.rob_rows_nonzero, y0, bh,
                                                    work.scale, work.bayer_mode, ref_h,
                                                    work.merge_center_sample, rob_fetch_bilinear,
                                                    work.rob63s_mask_uv))
                    continue;
                if (metal_merge_has_frame(fc.index)) {
                    Image empty;
                    merge_comp_band(empty, fc.flow, fc.covs, fc.rob, merge_ts,
                                    num_band, den_band, y0, work, fc.index, &fc.rob8);
                    continue;
                }
                if (fc.comp.h <= 0) continue;
                merge_comp_band(fc.comp, fc.flow, fc.covs, fc.rob, merge_ts,
                                num_band, den_band, y0, work, fc.index, &fc.rob8);
            }
        }

        prof_add_cpu("merge:comp-encode+gpu-stall", prof_now_ms() - t_comp_bands);

        const double t_ref_band = prof_now_ms();
        const bool ref_band_ok =
            merge_ref_band_metal(ref, ref_covs, num_band, den_band, y0, work, acc_rob_ptr);
        prof_add_cpu("merge:ref-encode+commit", prof_now_ms() - t_ref_band);
        if (!ref_band_ok) {
            report("Error: GPU merge failed (memory?)", 1.f);
            join_encode();
            metal_merge_set_single_acc_slot(false);
            writer.close();
            if (cache_streamed_comp_raw) fs::remove_all(cache, ec);
            return Image();
        }

        // Previous band is resident on host once ensure_acc waited (1×) or
        // ping-pong resolved (2×). Encode it while this band's GPU runs.
        if (have_ready) {
            const int er = ready, ey0 = ready_y0, ebh = ready_bh;
            if (debug && analyze_merge_band(num_bands[er], den_bands[er], ey0, merge_debug)) {
                const std::string ys = std::to_string(ey0);
                debug_dump_bin("cpp_num_bad_band_y" + ys,
                               num_bands[er].data.data(), num_bands[er].data.size());
                debug_dump_bin("cpp_den_bad_band_y" + ys,
                               den_bands[er].data.data(), den_bands[er].data.size());
            }
            std::vector<uint16_t>& out16 = row16_async[er];
            if (out16.size() < (size_t)ebh * (size_t)Ws * 3u)
                out16.resize((size_t)ebh * (size_t)Ws * 3u);
            encode_thr = std::thread([&, er, ey0, ebh]() {
                worker_qos();
                encode_band_rows(num_bands[er], den_bands[er], ey0, ebh, work, nch,
                                 preview, pscale, ph, pw, Ws, out16);
                writer.write_rows(out16.data(), ebh);
            });
            report("Merging output", 0.48f + 0.50f * (float)(ey0 + ebh) / Hs);
        }
        ready = cur;
        ready_y0 = y0;
        ready_bh = bh;
        have_ready = true;
        prof_add_cpu("merge:band(total)", prof_now_ms() - t_band);
        prof_mark_memory("merge:band");
    }
    join_encode();
    if (have_ready && metal_merge_wait_inflight()) {
        Image& rn = num_bands[ready];
        Image& rd = den_bands[ready];
        accumulate_diag(rn, rd, diag);
        if (debug && analyze_merge_band(rn, rd, ready_y0, merge_debug)) {
            const std::string ys = std::to_string(ready_y0);
            debug_dump_bin("cpp_num_bad_band_y" + ys, rn.data.data(), rn.data.size());
            debug_dump_bin("cpp_den_bad_band_y" + ys, rd.data.data(), rd.data.size());
        }
        if (row16.size() < (size_t)ready_bh * (size_t)Ws * 3u)
            row16.resize((size_t)ready_bh * (size_t)Ws * 3u);
        encode_band_rows(rn, rd, ready_y0, ready_bh, work, nch, preview, pscale, ph, pw, Ws, row16);
        writer.write_rows(row16.data(), ready_bh);
        report("Merging output", 0.48f + 0.50f * (float)(ready_y0 + ready_bh) / Hs);
    }
    metal_merge_set_single_acc_slot(false);
    }   // else (banded)
#else
    Image num_band, den_band;
    report("Merging output", 0.48f);
    for (int y0 = 0; y0 < Hs; y0 += band_rows) {
        const int bh = std::min(band_rows, Hs - y0);
        if (num_band.h != bh || num_band.w != Ws || num_band.c != nch) {
            num_band = Image(bh, Ws, nch);
            den_band = Image(bh, Ws, nch);
        } else {
            std::fill(num_band.data.begin(), num_band.data.end(), 0.f);
            std::fill(den_band.data.begin(), den_band.data.end(), 0.f);
        }

        if (stream_comp_raw) {
            for (const CachedCompMeta& meta : cached_meta) {
                if (!meta.rob_has_nonzero ||
                    !robustness_band_can_contribute(meta.rob_rows_nonzero, y0, bh,
                                                    work.scale, work.bayer_mode, ref_h,
                                                    work.merge_center_sample, rob_fetch_bilinear,
                                                    work.rob63s_mask_uv))
                    continue;
                if (!load_streamed_comp_raw(meta.index, comp_scratch)) continue;
                merge_comp_band(comp_scratch, meta.flow, meta.covs, meta.rob, merge_ts,
                                num_band, den_band, y0, work, meta.index, &meta.rob8);
            }
        } else {
            for (const CachedCompFrame& fc : cached) {
                if (!fc.rob_has_nonzero ||
                    !robustness_band_can_contribute(fc.rob_rows_nonzero, y0, bh,
                                                    work.scale, work.bayer_mode, ref_h,
                                                    work.merge_center_sample, rob_fetch_bilinear,
                                                    work.rob63s_mask_uv))
                    continue;
                merge_comp_band(fc.comp, fc.flow, fc.covs, fc.rob, merge_ts,
                                num_band, den_band, y0, work, fc.index, &fc.rob8);
            }
        }

        merge_ref_band(ref, ref_covs, num_band, den_band, y0, work, acc_rob_ptr);
        if (y0 + bh >= Hs)
            accumulate_diag(num_band, den_band, diag);
        if (debug && analyze_merge_band(num_band, den_band, y0, merge_debug)) {
            const std::string ys = std::to_string(y0);
            debug_dump_bin("cpp_num_bad_band_y" + ys,
                           num_band.data.data(), num_band.data.size());
            debug_dump_bin("cpp_den_bad_band_y" + ys,
                           den_band.data.data(), den_band.data.size());
        }

        encode_band_rows(num_band, den_band, y0, bh, work, nch, preview, pscale, ph, pw, Ws, row16);
        writer.write_rows(row16.data(), bh);
        report("Merging output", 0.48f + 0.50f * (float)(y0 + bh) / Hs);
    }
#endif
    }   // else (this app's merge)

    const double t_close = prof_now_ms();
    writer.close();
    prof_add_cpu("out:dng-close(flush)", prof_now_ms() - t_close);
    merge_clear_ref_demosaic();
#if defined(__APPLE__)
    metal_clear_ref_demosaic();
#endif
    const double t_tail = prof_now_ms();
    if (work.robustness_save_mask && have_acc_rob) {
        // Save at raw resolution (nearest-upsampled from the guide grid),
        // matching 1.4's full-res mask export. No-op if already raw-res.
        // rcam_mfm_merge_res: the mask is already at the output grid (48MP) --
        // dump it natively so the per-output-pixel detail is preserved, instead of
        // downsampling it back to raw.
        const int rob_tgt_h = work.rcam_mfm_merge_res ? acc_rob.h : ref.h;
        const int rob_tgt_w = work.rcam_mfm_merge_res ? acc_rob.w : ref.w;
        if (write_robustness_mask_pgm(acc_rob, comp_loaded, dng_path, "", rob_tgt_h, rob_tgt_w))
            report("Wrote robustness mask", 0.985f);
        // Same normalisation as the combined mask, so the three are directly
        // comparable: a pixel is bright in exactly one of _s1 and _s2, at the
        // value it contributed to the combined one.
        if (want_s_masks && have_acc_rob_split) {
            write_robustness_mask_pgm(acc_rob_s1, comp_loaded, dng_path, "_s1", rob_tgt_h, rob_tgt_w);
            write_robustness_mask_pgm(acc_rob_s2, comp_loaded, dng_path, "_s2", rob_tgt_h, rob_tgt_w);
            report("Wrote s1/s2 robustness masks", 0.986f);
        }
    }
    cached.clear();
    cached_meta.clear();
#if defined(__APPLE__)
    // Frame slices are the largest allocation left by this point; the next burst
    // must not start with them still charged to the process. Done here rather than
    // left to the guard so the profile's memory marks show the drop.
    metal_frames_end();
    frames_guard.armed = false;
    prof_mark_memory("frames:released");
#endif
    ref = Image();
    ref_covs = CovField();
    if (cache_streamed_comp_raw) fs::remove_all(cache, ec);
    prof_add_cpu("out:mask-pgm+teardown", prof_now_ms() - t_tail);
    report(format_accum_diag(diag), 0.99f);
    if (debug) {
        append_merge_summary(debug_summary, merge_debug);
        debug_dump_text("cpp_debug_summary", debug_summary.str());
    }
    // Rebuild the FFT plan now that the burst is done and memory is at its
    // lowest, so the next shot finds it warm. Detached and by-value so it can
    // outlive this frame; std::async would block in its future destructor and
    // defeat the point.
    if (ref_h > 0 && ref_w > 0) {
        const int pw_h = ref_h, pw_w = ref_w;
        std::thread([pw_h, pw_w]() {
            worker_qos();
            mps_fft_prewarm(pw_h, pw_w);
        }).detach();
    }

    prof_mark_memory("burst:end");
    if (prof_enabled() && !work.internal_reference_pass) {
        // Wall time reported separately: the buckets above overlap (async
        // decode/encode threads) and must not be summed against it.
        const double wall = prof_now_ms() - t_burst;
        char hdr[192];
        std::snprintf(hdr, sizeof(hdr),
                      "\nburst wall %.1f ms over %d frames (%.1f ms/frame)\n",
                      wall, n, wall / std::max(1, n));
        std::string prof = prof_report() + hdr;
        // `work`, not `cfg`: the loader writes the capture metadata into the
        // working copy, so reading cfg here printed nothing, ever.
        if (!work.debug_string_capture.empty()) {
            prof += "\n=== Metadata ===\n" + work.debug_string_capture + "\n";
        }
        std::printf("%s", prof.c_str());
        std::fflush(stdout);
        prof_save_report(prof);
        // Also surface on-device: a sideloaded build has no attached console.
        char one_line[192];
        std::snprintf(one_line, sizeof(one_line),
                      "%.1fs total, %.0f ms/frame - peak %.0f MB, headroom %.0f MB",
                      wall / 1000.0, wall / std::max(1, n),
                      (double)prof_peak_footprint_bytes() / (1024.0 * 1024.0),
                      (double)prof_min_available_bytes() / (1024.0 * 1024.0));
        report(one_line, 0.995f);
    }
    prof_written = true;
    report("Done", 1.f);
    return preview;
}

Image process_burst_loader_to_dng(int frame_count, const RawFrameLoaderFn& loader_in,
                                  const Config& cfg, const std::string& dng_path,
                                  const ProgressFn& progress, int maxPreviewDim,
                                  int* ref_index_out) {
    // <stem>_reference.dng beside the output: removed first so a file from an earlier run (imports reuse
    // one output name) is never saved with this one.
    const fs::path ref_dng = fs::path(dng_path).parent_path() /
                             (fs::path(dng_path).stem().string() + "_reference.dng");
    std::error_code ec;
    fs::remove(ref_dng, ec);

    Config main_cfg = cfg;
    main_cfg.internal_reference_pass = false;
    int ref_index = 0;
    Image preview;
    // Config::ssr_merge_enabled: the whole burst through the Handheld MFSR Merge (core/ssr). No fallback: a failure
    // ends the burst with the reason.
    // Config::mfsr98_enabled: the whole burst through the RCam 9.8 MFSR engine (core/rcam98/mfsr98_pipeline.h), always a
    // 2x DNG. No fallback: a failure ends the burst with the reason. Before 8.4 (it takes precedence).
    if (cfg.mfsr98_enabled) {
        std::string why;
        preview = process_burst_mfsr98_loader(frame_count, loader_in, main_cfg, dng_path, progress, &why);
        if (preview.h <= 0 && progress) progress("RCam 9.8 MFSR failed: " + why, 1.f);
        if (ref_index_out) *ref_index_out = 0;
        return preview;
    }
    // Config::mfsr84_enabled: the whole burst through the RCam 8.4 MFSR engine (core/rcam84/mfsr84_pipeline.h), always a
    // 2x DNG. No fallback: a failure ends the burst with the reason.
    if (cfg.mfsr84_enabled) {
        std::string why;
        preview = process_burst_mfsr84_loader(frame_count, loader_in, main_cfg, dng_path, progress, &why);
        if (preview.h <= 0 && progress) progress("RCam 8.4 MFSR failed: " + why, 1.f);
        if (ref_index_out) *ref_index_out = 0;
        return preview;
    }
    if (cfg.ssr_merge_enabled) {
        std::string why;
        preview = process_burst_ssr_to_dng(frame_count, loader_in, main_cfg, dng_path, progress, maxPreviewDim, &why);
        if (preview.h <= 0 && progress) progress("Handheld MFSR Merge failed: " + why, 1.f);
        if (ref_index_out) *ref_index_out = 0;
        return preview;
    }
#if defined(__APPLE__) || defined(HHSR_WITH_RAWLENS)
    // Config::rawlens_mfsr_enabled: the whole burst through RawLens's MFSR (core/rawlens, Vulkan via MoltenVK),
    // reference = frame 0. If it cannot run, the standard merge below produces the DNG and the status says why.
    if (cfg.rawlens_mfsr_enabled) {
        std::string why;
        preview = process_burst_rawlens_mfsr_to_dng(frame_count, loader_in, main_cfg, dng_path, progress,
                                                    maxPreviewDim, &why);
        if (preview.h <= 0 && progress)
            progress("RawLens MFSR unavailable (" + why + "), using the standard merge", 0.01f);
    }
#endif
    if (preview.h <= 0)
        preview = process_burst_loader_to_dng_impl(frame_count, loader_in, main_cfg, dng_path, progress,
                                                   maxPreviewDim, &ref_index);
    if (ref_index_out) *ref_index_out = ref_index;
    if (preview.h <= 0 || !cfg.robustness_rcam_enabled || !cfg.rcam_save_reference) return preview;

    // Save Reference Frame: the reference alone through the same merge. The merge needs a comparison frame,
    // so the reference is loaded as both: the copy aligns at zero motion and adds exactly the reference's own
    // samples, so each output pixel is the reference's value at any weight the copy gets. Same Config, so the
    // kernels, output size and DNG encoding are the output's; no side files, no profile report.
    Config rc = main_cfg;
    rc.internal_reference_pass = true;
    rc.robustness_save_mask = false;
    rc.structure_map_save = false;
    rc.global_prealignment_choose_reference = false;
    const int ri = ref_index;
    const RawFrameLoaderFn ref_loader = [&loader_in, ri](int, Config& c, bool is_reference, int crop_h, int crop_w) {
        return loader_in(ri, c, is_reference, crop_h, crop_w);
    };
    // Statuses prefixed so the app shows them as a second step and never reads them as the output's error.
    const ProgressFn ref_progress = [&progress](const std::string& s, float f) {
        if (progress) progress("Reference frame: " + s, f);
    };
    const Image ref_preview = process_burst_loader_to_dng_impl(2, ref_loader, rc, ref_dng.string(), ref_progress,
                                                               std::max(1, std::min(maxPreviewDim, 64)), nullptr);
    if (ref_preview.h <= 0) fs::remove(ref_dng, ec);
    if (progress) progress(ref_preview.h > 0 ? "Wrote reference frame DNG" : "Reference frame DNG failed", 1.f);
    return preview;
}

Image process_burst_paths_to_dng(const std::vector<std::string>& paths, const Config& cfg_in,
                                 const std::string& dng_path, const ProgressFn& progress,
                                 int maxPreviewDim, int* ref_index_out) {
    // RCam robustness (core/rob63s): RCam's exposure normalisation divides every frame's ISO by the burst's lowest
    // (cpu/shot.cpp setup_shot); the frames are decoded one at a time, so it is read from the files' EXIF up front
    // Config::mfsr98_enabled: the DNGs straight into the RCam 9.8 MFSR engine (its output DNG copies the selected base
    // DNG's own camera profile). No fallback. Before 8.4 (it takes precedence).
    if (cfg_in.mfsr98_enabled) {
        std::string why;
        Image preview = process_burst_mfsr98_paths(paths, cfg_in, dng_path, progress, &why);
        if (preview.h <= 0 && progress) progress("RCam 9.8 MFSR failed: " + why, 1.f);
        if (ref_index_out) *ref_index_out = 0;
        return preview;
    }
    // Config::mfsr84_enabled: the DNGs straight into the RCam 8.4 MFSR engine, read as the 8.4 reference program reads them
    // (its output DNG copies the selected base DNG's own camera profile). No fallback.
    if (cfg_in.mfsr84_enabled) {
        std::string why;
        Image preview = process_burst_mfsr84_paths(paths, cfg_in, dng_path, progress, &why);
        if (preview.h <= 0 && progress) progress("RCam 8.4 MFSR failed: " + why, 1.f);
        if (ref_index_out) *ref_index_out = 0;
        return preview;
    }
    Config cfg = cfg_in;
    if (cfg.robustness_enabled && cfg.robustness_rcam_enabled && cfg.rcam_rob_min_iso <= 0.0) {
        int mn = 0;
        for (const std::string& p : paths) {
            double t = 0.0;
            int iso = 0;
            if (!read_exif_exposure_iso(p, &t, &iso) || iso <= 0) { mn = 0; break; }
            mn = mn == 0 ? iso : std::min(mn, iso);
        }
        cfg.rcam_rob_min_iso = (double)mn;
    }
    return process_burst_loader_to_dng(
        (int)paths.size(),
        [&](int index, Config& work, bool is_reference, int crop_h, int crop_w) {
            if (index < 0 || index >= (int)paths.size()) return Image();
            return load_raw_frame(paths[(size_t)index], work, is_reference, crop_h, crop_w);
        },
        cfg, dng_path, progress, maxPreviewDim, ref_index_out);
}

} // namespace hhsr
