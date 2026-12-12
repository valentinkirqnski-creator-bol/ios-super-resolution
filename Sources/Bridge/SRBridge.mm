#import "SRBridge.h"
#import <UIKit/UIKit.h>
#import <ImageIO/ImageIO.h>
#import <CoreGraphics/CoreGraphics.h>

#include <algorithm>
#include <string>
#include <vector>
#include <cmath>
#include <cstring>
#include <exception>
#include <mutex>

#include "core/types.h"
#include "core/pipeline.h"
#include "core/metal_gpu.h"
#include "core/mps_fft.h"
#include "core/preset_lut.h"
#include "core/render_isp.h"
#include "core/finish_hdr.h"
#include "core/dng_writer.h"
#include "core/parallel.h"
#include "core/rcam84_jpeg.h"
#include "core/rcam71_jpeg.h"
#include "core/rcam84/mfm/mfm84_libimport.h"
#include "core/rcam84/mfm/mfm84_metal.h"
#include "core/lowlight84_app.h"
#include "core/lowlight71_app.h"
#include "core/rcam71/mfm/mfm71_device.h"
#include "core/rob63s/rob63s.h"
#include "core/devnoise.h"
#include "core/raw_io.h"
#include <sys/sysctl.h>

using namespace hhsr;

static UIImage* UIImageFromPreview(const Image& preview) {
    if (preview.h <= 0 || preview.w <= 0 || preview.c < 3) return nil;

    const int w = preview.w, h = preview.h;
    std::vector<uint8_t> rgba((size_t)w * h * 4);
    for (int y = 0; y < h; ++y) {
        for (int x = 0; x < w; ++x) {
            size_t o = ((size_t)y * w + x) * 4;
            // Preview is already sRGB-encoded by the pipeline.
            rgba[o + 0] = (uint8_t)std::lround(clampf(preview.at(y, x, 0), 0.f, 1.f) * 255.f);
            rgba[o + 1] = (uint8_t)std::lround(clampf(preview.at(y, x, 1), 0.f, 1.f) * 255.f);
            rgba[o + 2] = (uint8_t)std::lround(clampf(preview.at(y, x, 2), 0.f, 1.f) * 255.f);
            rgba[o + 3] = 255;
        }
    }

    CGColorSpaceRef cs = CGColorSpaceCreateWithName(kCGColorSpaceSRGB);
    if (!cs) cs = CGColorSpaceCreateDeviceRGB();
    NSData* nsData = [NSData dataWithBytes:rgba.data() length:rgba.size()];
    CGDataProviderRef provider = CGDataProviderCreateWithCFData((__bridge CFDataRef)nsData);
    CGImageRef cg = CGImageCreate(
        w, h, 8, 32, w * 4, cs,
        kCGBitmapByteOrder32Big | kCGImageAlphaPremultipliedLast,
        provider, NULL, false, kCGRenderingIntentDefault);
    UIImage* img = cg ? [UIImage imageWithCGImage:cg] : nil;
    if (cg) CGImageRelease(cg);
    CGDataProviderRelease(provider);
    CGColorSpaceRelease(cs);
    return img;
}

static inline float to_srgb_gamma(float v) {
    v = clampf(v, 0.f, 1.f);
    return v <= 0.0031308f ? 12.92f * v : 1.055f * std::pow(v, 1.f / 2.4f) - 0.055f;
}

static inline float render_luminance(float r, float g, float b) {
    return std::max(0.f, 0.2126f * r + 0.7152f * g + 0.0722f * b);
}

static inline float render_aces_filmic(float x) {
    x = std::max(0.f, x);
    constexpr float a = 2.51f;
    constexpr float b = 0.03f;
    constexpr float c = 2.43f;
    constexpr float d = 0.59f;
    constexpr float e = 0.14f;
    return clampf((x * (a * x + b)) / (x * (c * x + d) + e), 0.f, 1.f);
}

static inline void render_desaturate_to_luma(float& r, float& g, float& b, float amount) {
    amount = clampf(amount, 0.f, 1.f);
    const float y = render_luminance(r, g, b);
    r = y + (r - y) * (1.f - amount);
    g = y + (g - y) * (1.f - amount);
    b = y + (b - y) * (1.f - amount);
}

static inline float render_s_curve_luma(float y) {
    y = clampf(y, 0.f, 1.f);
    const float smooth = y * y * (3.f - 2.f * y);
    y = y * 0.72f + smooth * 0.28f;
    return clampf((y - 0.5f) * 1.08f + 0.5f, 0.f, 1.f);
}

// Soft over-range rolloff (linear > 1) before display gamma.
static inline float highlight_rolloff_overrange(float v) {
    if (v <= 1.f) return clampf(v, 0.f, 1.f);
    return 1.f - 1.f / (1.f + (v - 1.f) * 2.5f);
}

// Approximate Lightroom Highlights −100: compress upper tones aggressively.
static inline float apply_highlights_neg(float v, float amount) {
    v = clampf(v, 0.f, 1.f);
    amount = clampf(amount, 0.f, 1.f);
    if (amount <= 0.f) return v;
    const float knee = 0.35f; // start compressing earlier than before
    if (v <= knee) return v;
    float t = (v - knee) / (1.f - knee); // 0..1 in highlight zone
    // Stronger curve: cube for aggressive rolloff on the brightest tones.
    float t3 = t * t * t;
    float compressed = knee + (v - knee) * (1.f - amount * 0.78f * t3);
    return clampf(compressed, 0.f, 1.f);
}

// Approximate Lightroom Shadows +60: lift dark tones without washing out mids.
static inline float apply_shadows_lift(float v, float amount) {
    v = clampf(v, 0.f, 1.f);
    if (amount <= 0.f) return v;
    // Only boost below the upper shoulder (keep highlights untouched).
    const float shoulder = 0.55f;
    if (v >= shoulder) return v;
    float t = 1.f - v / shoulder; // 1 at black, 0 at shoulder
    float lift = amount * t * t * 0.28f; // quadratic fade-in from darks
    return clampf(v + lift, 0.f, shoulder);
}

// Display S-curve + mild midtone contrast (LR Contrast-ish, no CI filters).
static inline float tone_s_curve(float v) {
    v = clampf(v, 0.f, 1.f);
    const float s = v * v * (3.f - 2.f * v);
    v = clampf(v * 0.30f + s * 0.70f, 0.f, 1.f);
    // Gentler pivot contrast so shadows don't get re-crushed.
    v = clampf((v - 0.5f) * 1.06f + 0.5f, 0.f, 1.f);
    return v;
}

// Vibrance-like chroma lift in display space (keeps neutrals).
static inline void apply_vibrance_rgb(float& r, float& g, float& b, float amount) {
    const float y = 0.2126f * r + 0.7152f * g + 0.0722f * b;
    const float mx = std::max(r, std::max(g, b));
    const float mn = std::min(r, std::min(g, b));
    const float sat = (mx > 1e-6f) ? (mx - mn) / mx : 0.f;
    const float boost = 1.f + amount * (1.f - sat);
    r = clampf(y + (r - y) * boost, 0.f, 1.f);
    g = clampf(y + (g - y) * boost, 0.f, 1.f);
    b = clampf(y + (b - y) * boost, 0.f, 1.f);
}

// Luminance-preserving gamut mapping for the final display pixel. Channels that
// fall outside [0,1] -- from the colour matrix, a fitted preset LUT, vibrance,
// or merge over-range -- are pulled toward the pixel's own luminance (neutral)
// by the SMALLEST amount that brings every channel back into gamut, preserving
// luminance and hue direction while reducing saturation. A fully blown colour
// highlight therefore desaturates toward white instead of having one channel
// clipped on its own (which shifts hue into the pink/magenta highlight cast the
// DNG never shows). Pixels already inside [0,1] are returned unchanged (t == 0).
//
// This also closes a real defect at the call sites: the uint8 cast was
// lround(c*255) with NO clamp, so an out-of-range channel (e.g. 1.2 -> 306)
// WRAPPED modulo 256 to a low value while the in-range channels stayed high --
// a bright highlight flipping to saturated pink/cyan. Running this first
// guarantees [0,1] before the cast.
static inline void finalize_display_rgb(float& r, float& g, float& b) {
    float Y = clampf(0.2126f * r + 0.7152f * g + 0.0722f * b, 0.f, 1.f);
    const float mx = std::max(r, std::max(g, b));
    const float mn = std::min(r, std::min(g, b));
    float t = 0.f;
    if (mx > 1.f) t = std::max(t, (mx - 1.f) / std::max(mx - Y, 1e-6f));
    if (mn < 0.f) t = std::max(t, (-mn)      / std::max(Y - mn, 1e-6f));
    t = clampf(t, 0.f, 1.f);
    if (t > 0.f) {
        r = Y + (r - Y) * (1.f - t);
        g = Y + (g - Y) * (1.f - t);
        b = Y + (b - Y) * (1.f - t);
    }
    r = clampf(r, 0.f, 1.f);
    g = clampf(g, 0.f, 1.f);
    b = clampf(b, 0.f, 1.f);
}

// Legacy fallback for non-app DNGs with non-neutral WB metadata.
static inline void tone_map_legacy_camera_rgb(float& sr, float& sg, float& sb) {
    sr = std::max(0.f, sr);
    sg = std::max(0.f, sg);
    sb = std::max(0.f, sb);

    constexpr float kExposure = 1.18f;
    sr *= kExposure;
    sg *= kExposure;
    sb *= kExposure;

    const float hi = std::max(sr, std::max(sg, sb));
    if (hi > 0.82f)
        render_desaturate_to_luma(sr, sg, sb, 0.80f * smoothstepf(0.82f, 1.02f, hi));

    const float old_y = render_luminance(sr, sg, sb);
    float new_y = render_aces_filmic(old_y);
    const float shadow = 1.f - smoothstepf(0.10f, 0.48f, new_y);
    new_y = clampf(new_y * (1.f + 0.38f * shadow), 0.f, 1.f);
    new_y = render_s_curve_luma(new_y);

    const float lum_scale = new_y / (old_y + 1e-6f);
    sr *= lum_scale;
    sg *= lum_scale;
    sb *= lum_scale;

    const float y = render_luminance(sr, sg, sb);
    const float mx0 = std::max(sr, std::max(sg, sb));
    const float mn0 = std::min(sr, std::min(sg, sb));
    const float sat = (mx0 > 1e-6f) ? (mx0 - mn0) / (mx0 + 1e-6f) : 0.f;
    const float vibrance = 1.f + 0.35f * (1.f - sat); // raised for a more vibrant JPEG (tune on device)
    sr = y + (sr - y) * vibrance;
    sg = y + (sg - y) * vibrance;
    sb = y + (sb - y) * vibrance;

    sr = std::max(0.f, sr);
    sg = std::max(0.f, sg);
    sb = std::max(0.f, sb);
    float mx = std::max(sr, std::max(sg, sb));
    if (mx > 1.f) {
        render_desaturate_to_luma(sr, sg, sb, smoothstepf(1.f, 1.35f, mx));
        mx = std::max(sr, std::max(sg, sb));
        if (mx > 1.f) {
            const float s = 1.f / mx;
            sr *= s;
            sg *= s;
            sb *= s;
        }
    }

    sr = to_srgb_gamma(sr);
    sg = to_srgb_gamma(sg);
    sb = to_srgb_gamma(sb);
    return;
#if 0
    // Clamp negative channels BEFORE rolloff — after the cam→sRGB matrix,
    // R or B can go negative while G stays positive, producing green speckles.
    sr = std::max(0.f, sr);
    sg = std::max(0.f, sg);
    sb = std::max(0.f, sb);
    sr = highlight_rolloff_overrange(sr);
    sg = highlight_rolloff_overrange(sg);
    sb = highlight_rolloff_overrange(sb);
    sr = to_srgb_gamma(sr);
    sg = to_srgb_gamma(sg);
    sb = to_srgb_gamma(sb);
    constexpr float kHighlightsNeg = 1.00f; // Lightroom Highlights −100
    sr = apply_highlights_neg(sr, kHighlightsNeg);
    sg = apply_highlights_neg(sg, kHighlightsNeg);
    sb = apply_highlights_neg(sb, kHighlightsNeg);
    constexpr float kShadowsLift = 1.00f; // Lightroom Shadows +60
    sr = apply_shadows_lift(sr, kShadowsLift);
    sg = apply_shadows_lift(sg, kShadowsLift);
    sb = apply_shadows_lift(sb, kShadowsLift);
    sr = tone_s_curve(sr);
    sg = tone_s_curve(sg);
    sb = tone_s_curve(sb);
    apply_vibrance_rgb(sr, sg, sb, 0.48f);
#endif
}

// Render settings for exportJPEGFromLinearDNG / embedJPEGPreviewInDNG. Those
// take only a path -- there is no Config to thread through -- so the values are
// parked here when the tuning dictionary is parsed.
static hhsr::IspParams g_isp;
// When true, exportJPEGFromLinearDNG / the preview render the frame with
// Python 1.4's postprocess (render_match_python14) instead of the calibrated
// Lightroom-fitted path. Parked here like g_isp (the export entry points take
// only a path).
static bool g_jpeg_match_14 = false;
// Parameters for the HDR JPG export (core/finish_hdr). Parked here for the same
// reason as g_isp: the export entry points are handed a path and nothing else.
static hhsr::FinishHdrParams g_hdr;

// Capture EXIF for the exported JPEG. The DNG already carries these in its Exif
// sub-IFD (dng_writer), but exportJPEGFromLinearDNG / embedJPEGPreviewInDNG only
// receive a path, not a Config -- this session cache is how the JPEG gets the
// same Make/Model/ISO/shutter/etc. without re-parsing the DNG's own tags.
// Populated in FillReferenceMetadataFromRawFrame; g_capture_meta_path is set to
// the output DNG once a capture succeeds, and gates the cache by path.
struct CaptureMetaCache {
    std::string make, model, lens_model, datetime;
    float iso = 0.f, exposure_seconds = 0.f, f_number = 0.f, focal_length_mm = 0.f;
};
static CaptureMetaCache g_capture_meta;
static std::string g_capture_meta_path;

static inline bool render_wb_is_neutral(const float wb[3]) {
    return std::fabs(wb[0] - 1.f) < 1e-4f &&
           std::fabs(wb[1] - 1.f) < 1e-4f &&
           std::fabs(wb[2] - 1.f) < 1e-4f;
}

// An un-white-balanced DNG (Config::dng_store_unwhitened) stores true
// camera-space raw with the real gains in the private WB tag. The render chain
// was calibrated for PRE-white-balanced input, so re-apply the gains here and
// hand it neutral wb: the rendered JPEG/preview is then bit-identical to what
// the old prewhitened container produced. Old prewhitened DNGs carry wb={1,1,1}
// and pass through untouched.
static void ReapplyWhiteBalanceIfStored(std::vector<uint16_t>& rgb, int W, int H,
                                        float wb[3]) {
    if (rgb.empty() || W <= 0 || H <= 0) return;
    if (!(wb[1] > 1e-6f)) return;
    const float g0 = wb[0] / wb[1], g2 = wb[2] / wb[1];
    if (std::fabs(g0 - 1.f) < 1e-4f && std::fabs(g2 - 1.f) < 1e-4f) return;
    // Re-apply the stored gains, but instead of hard-clipping the over-range at
    // white (which threw the recovered highlight headroom away and skewed the
    // clip magenta), SOFT-ROLL-OFF using the brightest channel so the whole
    // pixel compresses toward white together -- hue preserved, highlight detail
    // kept as compressed tone that both render paths then see. kKnee below is
    // where the rolloff starts (tuning knob).
    constexpr float kKnee = 0.80f;
    const float span = 1.f - kKnee;
    hhsr::parallel_rows(H, 0, [&](int y) {
        uint16_t* row = rgb.data() + (size_t)y * (size_t)W * 3u;
        for (int x = 0; x < W; ++x) {
            const float inv = 1.f / 65535.f;
            float rn = row[x * 3 + 0] * g0 * inv;   // white-balanced, may exceed 1
            float gn = row[x * 3 + 1] * inv;         // green gain == 1
            float bn = row[x * 3 + 2] * g2 * inv;
            const float mx = std::max(rn, std::max(gn, bn));
            if (mx > kKnee) {
                const float over = mx - kKnee;
                const float rolled = kKnee + span * (over / (over + span)); // ->1
                const float f = rolled / mx;         // same factor for all -> hue kept
                rn *= f; gn *= f; bn *= f;
            }
            row[x * 3 + 0] = (uint16_t)std::min(65535.f, rn * 65535.f + 0.5f);
            row[x * 3 + 1] = (uint16_t)std::min(65535.f, gn * 65535.f + 0.5f);
            row[x * 3 + 2] = (uint16_t)std::min(65535.f, bn * 65535.f + 0.5f);
        }
    });
    wb[0] = wb[1] = wb[2] = 1.f;
}

static inline void tone_map_calibrated_display_rgb(float& sr, float& sg, float& sb) {
    sr = std::max(0.f, sr);
    sg = std::max(0.f, sg);
    sb = std::max(0.f, sb);

    const float mx = std::max(sr, std::max(sg, sb));
    if (mx > 1.f) {
        render_desaturate_to_luma(sr, sg, sb, smoothstepf(1.f, 1.25f, mx));
        const float mx2 = std::max(sr, std::max(sg, sb));
        if (mx2 > 1.f) {
            const float inv = 1.f / mx2;
            sr *= inv;
            sg *= inv;
            sb *= inv;
        }
    }

    // Punchier JPEG (tune on device): saturation-preserving vibrance, then a
    // mild contrast S-curve, before the display gamma. Vibrance is faded to zero
    // in the brightest tones: a near-clip highlight that the block above just
    // desaturated toward neutral must NOT be re-saturated here, or any residual
    // channel imbalance (the magenta/pink highlight cast) gets amplified back in.
    const float vib_y = render_luminance(sr, sg, sb);
    const float vib = 0.55f * (1.f - smoothstepf(0.60f, 0.95f, vib_y));
    apply_vibrance_rgb(sr, sg, sb, vib);
    sr = tone_s_curve(sr);
    sg = tone_s_curve(sg);
    sb = tone_s_curve(sb);

    sr = to_srgb_gamma(sr);
    sg = to_srgb_gamma(sg);
    sb = to_srgb_gamma(sb);
}

static inline void render_linear_dng_pixel(float r, float g, float b,
                                           const float wb[3], const float m[9],
                                           bool has_color,
                                           float& sr, float& sg, float& sb) {
    if (has_color && render_wb_is_neutral(wb) && preset_lut_enabled()) {
        // The fitted table subsumes the matrix and tone curve below: it was
        // fitted from this exact input -- pre-white-balanced linear DNG RGB --
        // straight to the target JPEG, so nothing else may be applied on top.
        //
        // Gated on the same neutral-white-balance condition as the calibrated
        // branch, because that is the case it was fitted for. A DNG carrying
        // real WB gains falls through to the legacy path below.
        const float lin[3] = {r, g, b};
        float out[3];
        preset_lut_apply(lin, out);
        sr = out[0];
        sg = out[1];
        sb = out[2];
        return;
    }

    if (has_color && render_wb_is_neutral(wb)) {
        // Calibrated from the supplied HandheldSR linear DNG -> Lightroom iOS JPEG pair.
        // The SR output is already pre-white-balanced, so using the DNG camera matrix
        // directly here double-pushes color and causes magenta/green highlight casts.
        constexpr float kDisplayMatrix[9] = {
             1.2466443f, -0.4477117f, -0.1773365f,
            -0.1616100f,  0.8074801f, -0.0321825f,
            -0.1166101f, -0.1502432f,  0.8686564f
        };
        sr = kDisplayMatrix[0] * r + kDisplayMatrix[1] * g + kDisplayMatrix[2] * b;
        sg = kDisplayMatrix[3] * r + kDisplayMatrix[4] * g + kDisplayMatrix[5] * b;
        sb = kDisplayMatrix[6] * r + kDisplayMatrix[7] * g + kDisplayMatrix[8] * b;
        tone_map_calibrated_display_rgb(sr, sg, sb);
        return;
    }

    const float wr = r * wb[0];
    const float wg = g * wb[1];
    const float wb_ = b * wb[2];
    if (has_color) {
        sr = m[0] * wr + m[1] * wg + m[2] * wb_;
        sg = m[3] * wr + m[4] * wg + m[5] * wb_;
        sb = m[6] * wr + m[7] * wg + m[8] * wb_;
    } else {
        sr = wr;
        sg = wg;
        sb = wb_;
    }
    tone_map_legacy_camera_rgb(sr, sg, sb);
}

// Python-1.4 parity for the DISPLAY PREVIEW. Reproduces render_match_python14's
// colour pipeline per pixel -- WB (green-normalised straight multiply) -> camera
// ->sRGB matrix -> per-channel clip -> IEC sRGB transfer -- and deliberately
// OMITS only the unsharp mask (a spatial op that is imperceptible on a
// downscaled thumbnail and would otherwise force a full-res float buffer). No
// tone map, no gamut desaturation: exactly like 1.4, so the preview shows the
// same neutral (not magenta/pink) clipped highlights the exported 1.4 JPEG does.
static inline void render_python14_pixel(float r, float g, float b,
                                         const float wb[3], const float m[9],
                                         bool has_color,
                                         float& sr, float& sg, float& sb) {
    const float gG = (wb && wb[1] > 1e-8f) ? wb[1] : 1.f;
    const float wr = (wb ? wb[0] : 1.f) / gG, wgc = 1.f, wbb = (wb ? wb[2] : 1.f) / gG;
    r *= wr; g *= wgc; b *= wbb;
    if (has_color) {
        sr = m[0] * r + m[1] * g + m[2] * b;
        sg = m[3] * r + m[4] * g + m[5] * b;
        sb = m[6] * r + m[7] * g + m[8] * b;
    } else { sr = r; sg = g; sb = b; }
    sr = to_srgb_gamma(clampf(sr, 0.f, 1.f));
    sg = to_srgb_gamma(clampf(sg, 0.f, 1.f));
    sb = to_srgb_gamma(clampf(sb, 0.f, 1.f));
}

// Pending gyro rigid seed (4 floats/frame: dx,dy,rot,valid), set by +setGyroSeed:
// and consumed by the next ApplyTuningParams. Static because the seed is runtime
// capture data, not a tuning scalar, and the process entry points are one-shot.
static std::vector<float> g_pending_gyro_seed;

static void ApplyTuningParams(NSDictionary<NSString *, NSNumber *> *tuning, Config& cfg) {
    // Gyro seed is applied even when `tuning` is nil, then cleared (one-shot).
    if (tuning && tuning[@"gyro_prealign_enabled"])
        cfg.gyro_prealign_enabled = tuning[@"gyro_prealign_enabled"].boolValue;
    if (cfg.gyro_prealign_enabled && !g_pending_gyro_seed.empty())
        cfg.gyro_seed = g_pending_gyro_seed;
    g_pending_gyro_seed.clear();  // consume: one seed per process call
    if (!tuning) return;
    if (tuning[@"r_t"]) cfg.r_t = tuning[@"r_t"].floatValue;
    if (tuning[@"r_s1"]) cfg.r_s1 = tuning[@"r_s1"].floatValue;
    if (tuning[@"r_s2"]) cfg.r_s2 = tuning[@"r_s2"].floatValue;
    if (tuning[@"r_Mt"]) cfg.r_Mt = tuning[@"r_Mt"].floatValue;
    // Alignment grey: FFT low-pass at full resolution, or the 2x2 Bayer quad
    // average at half resolution that Wronski et al. describe. The quad average
    // also constrains displacements to multiples of 2 Bayer pixels, so shifted
    // samples keep coincident colors.
    if (tuning[@"align_grid_offset_enabled"])
        cfg.align_grid_offset_enabled = tuning[@"align_grid_offset_enabled"].boolValue;
    if (tuning[@"alignment_grey_fft"])
        cfg.grey_method = tuning[@"alignment_grey_fft"].boolValue
                              ? GreyMethod::FFT : GreyMethod::Decimate;
    // One toggle: half-res decimate alignment + dense per-pixel flow. Forces the
    // decimate grey (overriding alignment_grey_fft above) and runs the per-pixel
    // dense refinement of the plain block-match vectors (no affine).
    if (tuning[@"decimate_dense_align_enabled"]) {
        cfg.decimate_dense_align_enabled = tuning[@"decimate_dense_align_enabled"].boolValue;
        if (cfg.decimate_dense_align_enabled) cfg.grey_method = GreyMethod::Decimate;
    }
    if (tuning[@"hf_min_texture_snr"])
        cfg.hf_min_texture_snr = tuning[@"hf_min_texture_snr"].floatValue;
    if (tuning[@"flow_regularize_aperture_ratio"])
        cfg.flow_regularize_aperture_ratio =
            std::max(0.f, std::min(1.f, tuning[@"flow_regularize_aperture_ratio"].floatValue));
    if (tuning[@"flow_reject_1d_ambiguity_ratio"])
        cfg.flow_reject_1d_ambiguity_ratio =
            std::max(1.f, tuning[@"flow_reject_1d_ambiguity_ratio"].floatValue);
    if (tuning[@"k_detail"]) cfg.k_detail = tuning[@"k_detail"].floatValue;
    if (tuning[@"k_denoise"]) cfg.k_denoise = tuning[@"k_denoise"].floatValue;
    if (tuning[@"k_stretch"]) cfg.k_stretch = tuning[@"k_stretch"].floatValue;
    if (tuning[@"k_shrink"]) cfg.k_shrink = tuning[@"k_shrink"].floatValue;
    if (tuning[@"kernel_tensor16"]) cfg.kernel_tensor16 = tuning[@"kernel_tensor16"].boolValue;
    if (tuning[@"frame_drop_enabled"]) cfg.frame_drop_enabled = tuning[@"frame_drop_enabled"].boolValue;
    if (tuning[@"frame_drop_radius"])
        cfg.frame_drop_radius = std::max(1, std::min(16, tuning[@"frame_drop_radius"].intValue));
    if (tuning[@"frame_drop_tile_score"]) cfg.frame_drop_tile_score = tuning[@"frame_drop_tile_score"].floatValue;
    if (tuning[@"frame_drop_max_bad_pct"]) cfg.frame_drop_max_bad_pct = tuning[@"frame_drop_max_bad_pct"].floatValue;
    if (tuning[@"frame_drop_min_frames"])
        cfg.frame_drop_min_frames = std::max(2, tuning[@"frame_drop_min_frames"].intValue);
    if (tuning[@"snr_auto_tune"]) cfg.snr_auto_tune = tuning[@"snr_auto_tune"].boolValue;
    if (tuning[@"alignment_tile_size"]) {
        const int ts = tuning[@"alignment_tile_size"].intValue;
        cfg.alignment_tile_size =
            (ts == 8 || ts == 16 || ts == 32 || ts == 64) ? ts : 0;
    }
    if (tuning[@"coarsest_search_radius_delta"])
        cfg.coarsest_search_radius_delta =
            std::max(-5, std::min(5, tuning[@"coarsest_search_radius_delta"].intValue));
    if (tuning[@"coarsest_search_radius_fixed4"])
        cfg.coarsest_search_radius_fixed4 = tuning[@"coarsest_search_radius_fixed4"].boolValue;
    if (tuning[@"global_prealignment_enabled"])
        cfg.global_prealignment_enabled = tuning[@"global_prealignment_enabled"].boolValue;
    if (tuning[@"global_prealignment_choose_reference"])
        cfg.global_prealignment_choose_reference =
            tuning[@"global_prealignment_choose_reference"].boolValue;
    if (tuning[@"global_prealignment_rotation_range_deg"])
        cfg.global_prealignment_rotation_range_deg =
            std::max(0.f, std::min(2.f,
                tuning[@"global_prealignment_rotation_range_deg"].floatValue));
    if (tuning[@"global_prealignment_rotation_step_deg"])
        cfg.global_prealignment_rotation_step_deg =
            std::max(0.05f, std::min(1.f,
                tuning[@"global_prealignment_rotation_step_deg"].floatValue));
    if (tuning[@"global_prealignment_max_shift"])
        cfg.global_prealignment_max_shift =
            std::max(0, std::min(64, tuning[@"global_prealignment_max_shift"].intValue));
    if (tuning[@"robustness_enabled"])
        cfg.robustness_enabled = tuning[@"robustness_enabled"].boolValue;
    if (tuning[@"robustness_save_mask"])
        cfg.robustness_save_mask = tuning[@"robustness_save_mask"].boolValue;
    if (tuning[@"structure_map_save"])
        cfg.structure_map_save = tuning[@"structure_map_save"].boolValue;
    if (tuning[@"cref_enabled"])
        cfg.cref_enabled = tuning[@"cref_enabled"].boolValue;
    if (tuning[@"hfnn_enabled"])
        cfg.hfnn_enabled = tuning[@"hfnn_enabled"].boolValue;
    if (tuning[@"hfnn_gate"])
        cfg.hfnn_gate = tuning[@"hfnn_gate"].floatValue;
    if (tuning[@"hfnn_strictness"])
        cfg.hfnn_strictness = tuning[@"hfnn_strictness"].floatValue;
    if (tuning[@"mann_enabled"])
        cfg.mann_enabled = tuning[@"mann_enabled"].boolValue;
    if (tuning[@"mann_gate"])
        cfg.mann_gate = tuning[@"mann_gate"].floatValue;
    if (tuning[@"mann_strictness"])
        cfg.mann_strictness = tuning[@"mann_strictness"].floatValue;
    if (tuning[@"fb_conf_enabled"])
        cfg.fb_conf_enabled = tuning[@"fb_conf_enabled"].boolValue;
    if (tuning[@"fb_conf_full"])
        cfg.fb_conf_full = tuning[@"fb_conf_full"].boolValue;
    if (tuning[@"fb_conf_tau_px"])
        cfg.fb_conf_tau_px = tuning[@"fb_conf_tau_px"].floatValue;
    if (tuning[@"fb_conf_subdiv"])
        cfg.fb_conf_subdiv = std::max(1, std::min(8, tuning[@"fb_conf_subdiv"].intValue));
    if (tuning[@"fb_consensus_enabled"])
        cfg.fb_consensus_enabled = tuning[@"fb_consensus_enabled"].boolValue;
    if (tuning[@"fb_consensus_tau_px"])
        cfg.fb_consensus_tau_px = tuning[@"fb_consensus_tau_px"].floatValue;
    if (tuning[@"fb_conf_along_edges"])
        cfg.fb_conf_along_edges = tuning[@"fb_conf_along_edges"].boolValue;
    if (tuning[@"ref_demosaic_fallback"])
        cfg.ref_demosaic_fallback = tuning[@"ref_demosaic_fallback"].boolValue;
    if (tuning[@"ref_demosaic_share_lo"])
        cfg.ref_demosaic_share_lo = tuning[@"ref_demosaic_share_lo"].floatValue;
    if (tuning[@"ref_demosaic_share_hi"])
        cfg.ref_demosaic_share_hi = tuning[@"ref_demosaic_share_hi"].floatValue;
    if (tuning[@"ref_demosaic_steered"])
        cfg.ref_demosaic_steered = tuning[@"ref_demosaic_steered"].boolValue;
    if (tuning[@"ref_demosaic_steer_h"])
        cfg.ref_demosaic_steer_h = std::min(2.f, std::max(0.5f, tuning[@"ref_demosaic_steer_h"].floatValue));
    // dng_codec is the current knob (0 = none, 1 = lossless JPEG, 2 = Deflate).
    // dng_lossless_compress is the older boolean and still honoured for saved
    // tuning presets; "lossless" now means the codec that actually earns it.
    if (tuning[@"dng_lossless_compress"])
        cfg.dng_codec = tuning[@"dng_lossless_compress"].boolValue
                            ? hhsr::Config::DNG_CODEC_LJPEG
                            : hhsr::Config::DNG_CODEC_NONE;
    if (tuning[@"dng_codec"])
        cfg.dng_codec = std::max(0, std::min(2, tuning[@"dng_codec"].intValue));
    if (tuning[@"dng_store_unwhitened"])
        cfg.dng_store_unwhitened = tuning[@"dng_store_unwhitened"].boolValue;
    if (tuning[@"merge_arch"]) cfg.merge_arch = tuning[@"merge_arch"].intValue;
    if (tuning[@"jpeg_match_python14"]) cfg.jpeg_match_python14 = tuning[@"jpeg_match_python14"].boolValue;
    g_jpeg_match_14 = cfg.jpeg_match_python14;
    if (tuning[@"isp_enabled"])        cfg.isp.enabled = tuning[@"isp_enabled"].boolValue;
    if (tuning[@"isp_exposure_ev"])    cfg.isp.exposure_ev = tuning[@"isp_exposure_ev"].floatValue;
    if (tuning[@"isp_highlight_knee"]) cfg.isp.highlight_knee = tuning[@"isp_highlight_knee"].floatValue;
    if (tuning[@"hdr_shadow_lift"])       g_hdr.shadow_lift       = tuning[@"hdr_shadow_lift"].floatValue;
    if (tuning[@"hdr_highlight_rolloff"]) g_hdr.highlight_rolloff = tuning[@"hdr_highlight_rolloff"].floatValue;
    if (tuning[@"hdr_local_strength"])    g_hdr.local_strength    = tuning[@"hdr_local_strength"].floatValue;
    if (tuning[@"hdr_contrast"])          g_hdr.contrast          = tuning[@"hdr_contrast"].floatValue;
    if (tuning[@"hdr_vibrance"])          g_hdr.vibrance          = tuning[@"hdr_vibrance"].floatValue;
    // Clamped to the range the render itself honours, so a stored preset from a
    // future build cannot push it somewhere finish_hdr would just clamp anyway.
    if (tuning[@"hdr_black_percentile"])
        g_hdr.display_black_percentile =
            std::min(0.05f, std::max(0.f, tuning[@"hdr_black_percentile"].floatValue));
    if (tuning[@"hdr_exposure_ev"])       g_hdr.exposure_ev       = tuning[@"hdr_exposure_ev"].floatValue;
    if (tuning[@"hdr_chroma_denoise"])    g_hdr.chroma_denoise    = tuning[@"hdr_chroma_denoise"].floatValue;
    if (tuning[@"isp_local_strength"]) cfg.isp.local_strength = tuning[@"isp_local_strength"].floatValue;
    if (tuning[@"isp_highlight"])      cfg.isp.highlight_rolloff = tuning[@"isp_highlight"].floatValue;
    if (tuning[@"isp_shadow"])         cfg.isp.shadow_lift = tuning[@"isp_shadow"].floatValue;
    if (tuning[@"isp_black_point"])    cfg.isp.black_point = tuning[@"isp_black_point"].floatValue;
    if (tuning[@"isp_warmth"])         cfg.isp.warmth = tuning[@"isp_warmth"].floatValue;
    if (tuning[@"isp_colour_strength"]) cfg.isp.colour_strength = tuning[@"isp_colour_strength"].floatValue;
    if (tuning[@"isp_contrast"])       cfg.isp.contrast = tuning[@"isp_contrast"].floatValue;
    if (tuning[@"isp_vibrance"])       cfg.isp.vibrance = tuning[@"isp_vibrance"].floatValue;
    if (tuning[@"isp_chroma_denoise"]) cfg.isp.chroma_denoise = tuning[@"isp_chroma_denoise"].floatValue;
    if (tuning[@"isp_chroma_radius"])  cfg.isp.chroma_denoise_radius = tuning[@"isp_chroma_radius"].floatValue;
    if (tuning[@"isp_saturation"])     cfg.isp.saturation = tuning[@"isp_saturation"].floatValue;
    if (tuning[@"isp_local_contrast"]) cfg.isp.local_contrast = tuning[@"isp_local_contrast"].floatValue;
    if (tuning[@"isp_skin_protect"])   cfg.isp.skin_protect = tuning[@"isp_skin_protect"].boolValue;
    g_isp = cfg.isp;
    if (tuning[@"align_match_14"])
        cfg.align_match_14 = tuning[@"align_match_14"].boolValue;
    if (tuning[@"affine_flow_enabled"])
        cfg.affine_flow_enabled = tuning[@"affine_flow_enabled"].boolValue;
    if (tuning[@"global_homography_enabled"])
        cfg.global_homography_enabled = tuning[@"global_homography_enabled"].boolValue;
    if (tuning[@"isa_prealign_enabled"])
        cfg.isa_prealign_enabled = tuning[@"isa_prealign_enabled"].boolValue;
    if (tuning[@"isa_prealign_rot_range_deg"])
        cfg.isa_prealign_rot_range_deg = tuning[@"isa_prealign_rot_range_deg"].floatValue;
    if (tuning[@"isa_prealign_refine_dim"])
        cfg.isa_prealign_refine_dim = tuning[@"isa_prealign_refine_dim"].intValue;
    if (tuning[@"flow_upsample_candidates"])
        cfg.flow_upsample_candidates = tuning[@"flow_upsample_candidates"].boolValue;
    if (tuning[@"bm_subpixel_enabled"])
        cfg.bm_subpixel_enabled = tuning[@"bm_subpixel_enabled"].boolValue;
    if (tuning[@"lk_every_level_enabled"])
        cfg.lk_every_level_enabled = tuning[@"lk_every_level_enabled"].boolValue;
    if (tuning[@"halftile_refine_enabled"])
        cfg.halftile_refine_enabled = tuning[@"halftile_refine_enabled"].boolValue;
    if (tuning[@"halftile_refine_target_ts"])
        cfg.halftile_refine_target_ts = tuning[@"halftile_refine_target_ts"].intValue;
    if (tuning[@"dense_flow_enabled"])
        cfg.dense_flow_enabled = tuning[@"dense_flow_enabled"].boolValue;
    if (tuning[@"feat_metric_refine_enabled"])
        cfg.feat_metric_refine_enabled = tuning[@"feat_metric_refine_enabled"].boolValue;
    if (tuning[@"real_rgb_guide"])
        cfg.real_rgb_guide = tuning[@"real_rgb_guide"].boolValue;
    if (tuning[@"guide_white_balance"])
        cfg.guide_white_balance = tuning[@"guide_white_balance"].boolValue;
    if (tuning[@"guide_color_matrix"])
        cfg.guide_color_matrix = tuning[@"guide_color_matrix"].boolValue;
    if (tuning[@"guide_curve"])
        cfg.guide_curve = tuning[@"guide_curve"].intValue;
    if (tuning[@"robustness_per_channel"])
        cfg.robustness_per_channel = tuning[@"robustness_per_channel"].boolValue;
    if (tuning[@"robustness_perceptual_sqrt"])
        cfg.robustness_perceptual_sqrt = tuning[@"robustness_perceptual_sqrt"].boolValue;
    if (tuning[@"hf_artifact_removal_enabled"])
        cfg.hf_artifact_removal_enabled = tuning[@"hf_artifact_removal_enabled"].boolValue;
    if (tuning[@"hf_variance_loss_threshold"])
        cfg.hf_variance_loss_threshold = tuning[@"hf_variance_loss_threshold"].floatValue;
    if (tuning[@"flow_consensus_enabled"])
        cfg.flow_consensus_enabled = tuning[@"flow_consensus_enabled"].boolValue;
    if (tuning[@"flow_consensus_reject_px"])
        cfg.flow_consensus_reject_px = tuning[@"flow_consensus_reject_px"].floatValue;
    if (tuning[@"flow_consensus_search_radius"])
        cfg.flow_consensus_search_radius = tuning[@"flow_consensus_search_radius"].intValue;
    if (tuning[@"flow_consensus_robust_c"])
        cfg.flow_consensus_robust_c = tuning[@"flow_consensus_robust_c"].floatValue;
    if (tuning[@"flow_fb_consistency_enabled"])
        cfg.flow_fb_consistency_enabled = tuning[@"flow_fb_consistency_enabled"].boolValue;
    if (tuning[@"flow_fb_alpha"])
        cfg.flow_fb_alpha = tuning[@"flow_fb_alpha"].floatValue;
    if (tuning[@"flow_fb_beta"])
        cfg.flow_fb_beta = tuning[@"flow_fb_beta"].floatValue;
    if (tuning[@"motion_geom_reject_enabled"])
        cfg.motion_geom_reject_enabled = tuning[@"motion_geom_reject_enabled"].boolValue;
    if (tuning[@"robustness_gcam_enabled"])
        cfg.robustness_rcam_enabled = tuning[@"robustness_gcam_enabled"].boolValue;
    if (tuning[@"gcam_mult"])       cfg.rcam_mult = tuning[@"gcam_mult"].floatValue;
    if (tuning[@"gcam_thresh"])     cfg.rcam_thresh = tuning[@"gcam_thresh"].floatValue;
    if (tuning[@"gcam_boost"])      cfg.rcam_boost = tuning[@"gcam_boost"].floatValue;
    if (tuning[@"gcam_tex_gate"])   cfg.rcam_tex_gate = tuning[@"gcam_tex_gate"].floatValue;
    if (tuning[@"gcam_irr_gate"])   cfg.rcam_irr_gate = tuning[@"gcam_irr_gate"].floatValue;
    if (tuning[@"gcam_green_k"])    cfg.rcam_green_k = tuning[@"gcam_green_k"].floatValue;
    if (tuning[@"gcam_dilate_soft"]) cfg.rcam_dilate_soft = tuning[@"gcam_dilate_soft"].floatValue;
    if (tuning[@"gcam_filter_var_scale"]) cfg.rcam_filter_var_scale = tuning[@"gcam_filter_var_scale"].floatValue;
    // RCam MFM exact path (active whenever robustness_rcam_enabled).
    if (tuning[@"gcam_sabre_green_factor"])   cfg.rcam_mfm_green_factor = tuning[@"gcam_sabre_green_factor"].floatValue;
    if (tuning[@"gcam_sabre_clip_point"])     cfg.rcam_mfm_clip_point = tuning[@"gcam_sabre_clip_point"].floatValue;
    if (tuning[@"gcam_sabre_k_rgb"])          cfg.rcam_mfm_k_rgb = tuning[@"gcam_sabre_k_rgb"].floatValue;
    if (tuning[@"gcam_sabre_k_green"])        cfg.rcam_mfm_k_green = tuning[@"gcam_sabre_k_green"].floatValue;
    if (tuning[@"gcam_sabre_rob_noise"])      cfg.rcam_mfm_rob_noise = tuning[@"gcam_sabre_rob_noise"].floatValue;
    if (tuning[@"gcam_sabre_mult_rgb"])       cfg.rcam_mfm_mult_rgb = tuning[@"gcam_sabre_mult_rgb"].floatValue;
    if (tuning[@"gcam_sabre_mult_green"])     cfg.rcam_mfm_mult_green = tuning[@"gcam_sabre_mult_green"].floatValue;
    if (tuning[@"gcam_sabre_boost"])          cfg.rcam_mfm_boost = tuning[@"gcam_sabre_boost"].floatValue;
    if (tuning[@"gcam_sabre_boost_var_mult"]) cfg.rcam_mfm_boost_var_mult = tuning[@"gcam_sabre_boost_var_mult"].floatValue;
    if (tuning[@"gcam_sabre_motion_thresh"])  cfg.rcam_mfm_motion_thresh = tuning[@"gcam_sabre_motion_thresh"].floatValue;
    if (tuning[@"gcam_sabre_dilate_deadzone"]) cfg.rcam_mfm_dilate_deadzone = tuning[@"gcam_sabre_dilate_deadzone"].floatValue;
    if (tuning[@"gcam_sabre_dilate_div"])     cfg.rcam_mfm_dilate_div = tuning[@"gcam_sabre_dilate_div"].floatValue;
    if (tuning[@"gcam_sabre_gpu"])            cfg.rcam_mfm_gpu = tuning[@"gcam_sabre_gpu"].boolValue;
    if (tuning[@"gcam_sabre_gpu_guide"])      cfg.rcam_mfm_gpu_guide = tuning[@"gcam_sabre_gpu_guide"].boolValue;
    if (tuning[@"gcam_sabre_raw_res"])        cfg.rcam_mfm_raw_res = tuning[@"gcam_sabre_raw_res"].boolValue;
    if (tuning[@"gcam_save_reference"])       cfg.rcam_save_reference = tuning[@"gcam_save_reference"].boolValue;
    if (tuning[@"gcam_sabre_bilinear_upscale"]) cfg.rcam_mfm_bilinear_upscale = tuning[@"gcam_sabre_bilinear_upscale"].boolValue;
    if (tuning[@"gcam_sabre_min5x5"]) cfg.rcam_mfm_min5x5 = tuning[@"gcam_sabre_min5x5"].boolValue;
    if (tuning[@"gcam_sabre_merge_res"]) cfg.rcam_mfm_merge_res = tuning[@"gcam_sabre_merge_res"].boolValue;
    if (tuning[@"gcam_sabre_min_window"])
        cfg.rcam_mfm_min_window = std::max(1, std::min(31, tuning[@"gcam_sabre_min_window"].intValue));
    if (tuning[@"gcam_sabre_noise_model"])    cfg.rcam_mfm_noise_model = tuning[@"gcam_sabre_noise_model"].boolValue;
    if (tuning[@"gcam_sabre_dilate_2x"])      cfg.rcam_mfm_dilate_2x = tuning[@"gcam_sabre_dilate_2x"].boolValue;
    if (tuning[@"gcam_sabre_rejection_only"]) cfg.rcam_mfm_rejection_only = tuning[@"gcam_sabre_rejection_only"].boolValue;
    if (tuning[@"gcam_sabre_flow_bilinear"]) cfg.rcam_mfm_flow_bilinear = tuning[@"gcam_sabre_flow_bilinear"].boolValue;
    // RCam MFM robustness (core/rob63s = RCam 6.3.017 MFM's robustness passes): its GPU-model tables
    {
        NSString *alu = [[NSBundle mainBundle] pathForResource:@"mfm63_alu" ofType:@"bin"];
        if (alu) cfg.rcam_rob63_alu_path = alu.UTF8String;
    }
    if (tuning[@"gcam_structure_match"]) cfg.rcam_structure_match = tuning[@"gcam_structure_match"].boolValue;
    if (tuning[@"ref_demosaic_hard"]) cfg.ref_demosaic_hard = tuning[@"ref_demosaic_hard"].boolValue;
    if (tuning[@"blur_drop_enabled"]) cfg.blur_drop_enabled = tuning[@"blur_drop_enabled"].boolValue;
    if (tuning[@"gcam_unblocker_enabled"]) cfg.rcam_unblocker_enabled = tuning[@"gcam_unblocker_enabled"].boolValue;
    if (tuning[@"gcam63_unblocker"]) cfg.rcam63_unblocker = tuning[@"gcam63_unblocker"].boolValue;
    if (tuning[@"gcam63_rob_exact"]) cfg.rcam63_rob_exact = tuning[@"gcam63_rob_exact"].boolValue;
    // Settings > GCam SABRE Robustness > Robustness Values (defaults = RCam 6.3's constants)
    if (tuning[@"gcam63_rob_cdm_rgb"]) cfg.rcam63_rob_cdm_rgb = tuning[@"gcam63_rob_cdm_rgb"].floatValue;
    if (tuning[@"gcam63_rob_cdm_green"]) cfg.rcam63_rob_cdm_green = tuning[@"gcam63_rob_cdm_green"].floatValue;
    if (tuning[@"gcam63_rob_noise_scale"]) cfg.rcam63_rob_noise_scale = tuning[@"gcam63_rob_noise_scale"].floatValue;
    if (tuning[@"gcam63_rob_boost"]) cfg.rcam63_rob_boost = tuning[@"gcam63_rob_boost"].floatValue;
    if (tuning[@"gcam63_rob_boost_var"]) cfg.rcam63_rob_boost_var = tuning[@"gcam63_rob_boost_var"].floatValue;
    if (tuning[@"gcam63_rob_motion_thresh"]) cfg.rcam63_rob_motion_thresh = tuning[@"gcam63_rob_motion_thresh"].floatValue;
    if (tuning[@"gcam63_rob_unb_thresh"]) cfg.rcam63_rob_unb_thresh = tuning[@"gcam63_rob_unb_thresh"].floatValue;
    if (tuning[@"gcam63_rob_unb_scale"]) cfg.rcam63_rob_unb_scale = tuning[@"gcam63_rob_unb_scale"].floatValue;
    if (tuning[@"gcam63_rob_unb_offset"]) cfg.rcam63_rob_unb_offset = tuning[@"gcam63_rob_unb_offset"].floatValue;
    if (tuning[@"gcam63_rob_dilate_div"]) cfg.rcam63_rob_dilate_div = tuning[@"gcam63_rob_dilate_div"].floatValue;
    // Debug: RCam Robustness -- the passes on the CPU, and per-burst debug data in Documents/RCamRobustnessDebug/<time>
    if (tuning[@"gcam63_rob_cpu"]) cfg.rcam63_rob_cpu = tuning[@"gcam63_rob_cpu"].boolValue;
    if (tuning[@"rob63s_debug_dump"].boolValue) {
        NSString *docs = NSSearchPathForDirectoriesInDomains(NSDocumentDirectory, NSUserDomainMask, YES).firstObject;
        if (docs) {
            NSDateFormatter *df = [NSDateFormatter new];
            df.dateFormat = @"yyyyMMdd-HHmmss";
            NSString *dir = [[docs stringByAppendingPathComponent:@"GCamRobustnessDebug"]
                stringByAppendingPathComponent:[df stringFromDate:[NSDate date]]];
            if ([NSFileManager.defaultManager createDirectoryAtPath:dir withIntermediateDirectories:YES attributes:nil error:nil])
                cfg.rob63s_dump_dir = dir.UTF8String;
        }
    }
    // RCam 6.3 Alignment (exact): RCam 6.3.017 MFM's own aligner (core/rcam63/align) feeds the RCam robustness + merge
    if (tuning[@"gcam63_align"]) cfg.rcam63_align_enabled = tuning[@"gcam63_align"].boolValue;
    // RawLens MFSR Merge (core/rawlens_pipeline.h): the whole burst through RawLens's MFSR; its SPIR-V modules ship
    // in the bundle as the folder "spv".
    if (tuning[@"rawlens_mfsr"]) cfg.rawlens_mfsr_enabled = tuning[@"rawlens_mfsr"].boolValue;
    if (cfg.rawlens_mfsr_enabled) {
        NSString *spv = [[NSBundle mainBundle] pathForResource:@"spv" ofType:nil];
        if (spv) cfg.rawlens_spv_dir = spv.UTF8String;
    }
    // Least-Squares SR Merge (core/merge.cpp lsq_refine): refines the kernel merge toward the weighted least-squares
    // fit of every frame's raw samples; iterations 1..8.
    if (tuning[@"lsq_merge"]) cfg.lsq_merge_enabled = tuning[@"lsq_merge"].boolValue;
    if (tuning[@"lsq_merge_cycles"]) cfg.lsq_merge_cycles = std::max(1, std::min(8, tuning[@"lsq_merge_cycles"].intValue));
    if (tuning[@"gcam_unblocker_scale"]) cfg.rcam_unblocker_scale = tuning[@"gcam_unblocker_scale"].floatValue;
    if (tuning[@"gcam_unblocker_offset"]) cfg.rcam_unblocker_offset = tuning[@"gcam_unblocker_offset"].floatValue;
    if (tuning[@"gcam_structure_tau_strength"]) cfg.rcam_structure_tau_strength = tuning[@"gcam_structure_tau_strength"].floatValue;
    if (tuning[@"gcam_structure_tau_angle"]) cfg.rcam_structure_tau_angle = tuning[@"gcam_structure_tau_angle"].floatValue;
    if (tuning[@"gcam_structure_noise_k"]) cfg.rcam_structure_noise_k = tuning[@"gcam_structure_noise_k"].floatValue;
    if (tuning[@"gcam_structure_min_window"]) cfg.rcam_structure_min_window = std::max(1, tuning[@"gcam_structure_min_window"].intValue);
    if (tuning[@"gcam_sabre_kernel"])        cfg.rcam_mfm_kernel = tuning[@"gcam_sabre_kernel"].boolValue;
    if (tuning[@"gcam_cov_scale"])           cfg.rcam_cov_scale = tuning[@"gcam_cov_scale"].floatValue;
    if (tuning[@"robustness_guide_res_bilinear"])
        cfg.robustness_guide_res_bilinear = tuning[@"robustness_guide_res_bilinear"].boolValue;
    if (tuning[@"merge_robustness_bilinear"])
        cfg.merge_robustness_bilinear = tuning[@"merge_robustness_bilinear"].boolValue;
    if (tuning[@"robustness_bicubic_guide"])
        cfg.robustness_bicubic_guide = tuning[@"robustness_bicubic_guide"].boolValue;
    if (tuning[@"motion_geom_reject_threshold"])
        cfg.motion_geom_reject_threshold = tuning[@"motion_geom_reject_threshold"].floatValue;
    if (tuning[@"motion_geom_relative"])
        cfg.motion_geom_relative = tuning[@"motion_geom_relative"].boolValue;
    if (tuning[@"motion_geom_noise_floor_mult"])
        cfg.motion_geom_noise_floor_mult = tuning[@"motion_geom_noise_floor_mult"].floatValue;
    if (tuning[@"motion_geom_reject_threshold_relative"])
        cfg.motion_geom_reject_threshold_relative = tuning[@"motion_geom_reject_threshold_relative"].floatValue;
    if (tuning[@"edge_misalign_enabled"])
        cfg.edge_misalign_enabled = tuning[@"edge_misalign_enabled"].boolValue;
    if (tuning[@"edge_misalign_edge_snr"])
        cfg.edge_misalign_edge_snr = tuning[@"edge_misalign_edge_snr"].floatValue;
    if (tuning[@"edge_misalign_radius"])
        cfg.edge_misalign_radius = tuning[@"edge_misalign_radius"].intValue;
    if (tuning[@"edge_misalign_shift_z"])
        cfg.edge_misalign_shift_z = tuning[@"edge_misalign_shift_z"].floatValue;
    if (tuning[@"edge_misalign_ghost_z"])
        cfg.edge_misalign_ghost_z = tuning[@"edge_misalign_ghost_z"].floatValue;
    if (tuning[@"edge_misalign_min_conf"])
        cfg.edge_misalign_min_conf = tuning[@"edge_misalign_min_conf"].floatValue;
    if (tuning[@"align_ambiguous_fallback_enabled"])
        cfg.align_ambiguous_fallback_enabled = tuning[@"align_ambiguous_fallback_enabled"].boolValue;
    if (tuning[@"frame_discard_enabled"])
        cfg.frame_discard_enabled = tuning[@"frame_discard_enabled"].boolValue;
    if (tuning[@"frame_discard_min_fraction"])
        cfg.frame_discard_min_fraction = tuning[@"frame_discard_min_fraction"].floatValue;
    if (tuning[@"debug_noise_model_disabled"])
        cfg.debug_noise_model_disabled = tuning[@"debug_noise_model_disabled"].boolValue;
    if (tuning[@"kernel_selection_linear"])
        cfg.selection = tuning[@"kernel_selection_linear"].boolValue
            ? hhsr::SelectionLaw::Linear : hhsr::SelectionLaw::HardThreshold;
    if (tuning[@"robustness_raw_resolution_enabled"])
        cfg.robustness_raw_resolution_enabled = tuning[@"robustness_raw_resolution_enabled"].boolValue;
    if (tuning[@"use_neural_robustness"])
        cfg.use_neural_robustness = tuning[@"use_neural_robustness"].boolValue;
    if (tuning[@"robustness_refine_nn_enabled"])
        cfg.robustness_refine_nn_enabled = tuning[@"robustness_refine_nn_enabled"].boolValue;
    if (tuning[@"rob_mask_nn_enabled"])
        cfg.rob_mask_nn_enabled = tuning[@"rob_mask_nn_enabled"].boolValue;
    if (tuning[@"robust_nn_enabled"])
        cfg.robust_nn_enabled = tuning[@"robust_nn_enabled"].boolValue;
    if (tuning[@"exposure_match_enabled"])
        cfg.exposure_match_enabled = tuning[@"exposure_match_enabled"].boolValue;
    if (tuning[@"robust_nn_v15_enabled"])
        cfg.robust_nn_v15_enabled = tuning[@"robust_nn_v15_enabled"].boolValue;
    if (tuning[@"robust_nn_reject_below"])
        cfg.robust_nn_reject_below = tuning[@"robust_nn_reject_below"].floatValue;
    if (tuning[@"robust_nn_accept_above"])
        cfg.robust_nn_accept_above = tuning[@"robust_nn_accept_above"].floatValue;
    if (tuning[@"robustness_refine_max_reduction"])
        cfg.robustness_refine_max_reduction = tuning[@"robustness_refine_max_reduction"].floatValue;
    if (tuning[@"robustness_refine_deadzone"])
        cfg.robustness_refine_deadzone = tuning[@"robustness_refine_deadzone"].floatValue;
}

static std::string NSStringToStd(id value) {
    if (![value isKindOfClass:NSString.class]) return std::string();
    return std::string([(NSString *)value UTF8String]);
}

static NSDictionary *DictValue(NSDictionary *dict, NSString *key) {
    id v = dict[key];
    return [v isKindOfClass:NSDictionary.class] ? (NSDictionary *)v : nil;
}

static id FirstValueForKeys(NSDictionary *dict, NSArray<NSString *> *keys) {
    if (!dict) return nil;
    for (NSString *key in keys) {
        id v = dict[key];
        if (v) return v;
    }
    return nil;
}

static void CollectNumbers(id obj, std::vector<double>& out) {
    if (!obj || obj == (id)kCFNull) return;
    if ([obj isKindOfClass:NSNumber.class]) {
        out.push_back([(NSNumber *)obj doubleValue]);
    } else if ([obj isKindOfClass:NSArray.class]) {
        for (id item in (NSArray *)obj) CollectNumbers(item, out);
    }
}

static float FirstNumber(id obj, float fallback) {
    std::vector<double> vals;
    CollectNumbers(obj, vals);
    if (vals.empty() || !std::isfinite(vals[0])) return fallback;
    return (float)vals[0];
}

static NSDictionary *DNGMetadata(NSDictionary *metadata) {
    if (!metadata) return nil;
    NSDictionary *dng = DictValue(metadata, (__bridge NSString *)kCGImagePropertyDNGDictionary);
    if (dng) return dng;
    return DictValue(metadata, @"{DNG}");
}

static NSDictionary *TIFFMetadata(NSDictionary *metadata) {
    if (!metadata) return nil;
    NSDictionary *tiff = DictValue(metadata, (__bridge NSString *)kCGImagePropertyTIFFDictionary);
    if (tiff) return tiff;
    return DictValue(metadata, @"{TIFF}");
}

static NSDictionary *EXIFMetadata(NSDictionary *metadata) {
    if (!metadata) return nil;
    NSDictionary *exif = DictValue(metadata, (__bridge NSString *)kCGImagePropertyExifDictionary);
    if (exif) return exif;
    return DictValue(metadata, @"{Exif}");
}

// Settings > Noise Model (core/devnoise.h): the per-camera noise tables imported from the Project Indigo app (its
// .ipa), converted to our text table at Application Support/devnoise/ (excluded from backup). Never bundled.
static NSString *DeviceNoisePath(BOOL create_dir) {
    NSURL *dir = [[NSFileManager.defaultManager URLsForDirectory:NSApplicationSupportDirectory inDomains:NSUserDomainMask]
                     .firstObject URLByAppendingPathComponent:@"devnoise" isDirectory:YES];
    if (!dir) return nil;
    if (create_dir) [NSFileManager.defaultManager createDirectoryAtURL:dir withIntermediateDirectories:YES attributes:nil error:nil];
    return [dir URLByAppendingPathComponent:@"device_noise.txt"].path;
}

// Load the imported table once; the switch follows UserDefaults "device_noise_model" (CameraModel.deviceNoiseModel,
// default on). Called by every path that reads a frame's noise model.
static void DeviceNoiseSync() {
    static std::once_flag once;
    std::call_once(once, [] {
        NSString *p = DeviceNoisePath(NO);
        if (p && [NSFileManager.defaultManager fileExistsAtPath:p]) hhsr::devnoise::load(p.UTF8String);
    });
    id v = [NSUserDefaults.standardUserDefaults objectForKey:@"device_noise_model"];
    hhsr::devnoise::set_enabled([v isKindOfClass:NSNumber.class] ? [(NSNumber *)v boolValue] : YES);
}

// The camera this phone captured with, for devnoise::lookup: its identifier ("iPhone15,4") + the DNG Model.
static std::string DeviceNoiseCamera(const std::string &model) {
    std::string id;
    size_t len = 0;
    if (sysctlbyname("hw.machine", nullptr, &len, nullptr, 0) == 0 && len > 0) {
        id.assign(len, '\0');
        if (sysctlbyname("hw.machine", &id[0], &len, nullptr, 0) != 0) id.clear();
        while (!id.empty() && id.back() == '\0') id.pop_back();
    }
    return model.empty() ? id : id + " " + model;
}

static void FillReferenceMetadataFromRawFrame(NSDictionary *frame, Config& cfg) {
    DeviceNoiseSync();
    NSDictionary *metadata = DictValue(frame, @"metadata");
    NSDictionary *dng = DNGMetadata(metadata);
    NSDictionary *tiff = TIFFMetadata(metadata);
    NSDictionary *exif = EXIFMetadata(metadata);

    cfg.camera_make = NSStringToStd(FirstValueForKeys(tiff, @[
        (__bridge NSString *)kCGImagePropertyTIFFMake, @"Make"
    ]));
    cfg.camera_model = NSStringToStd(FirstValueForKeys(tiff, @[
        (__bridge NSString *)kCGImagePropertyTIFFModel, @"Model"
    ]));

    // Capture-time EXIF → Config::capture_* → the output DNG's Exif sub-IFD, so
    // the merged file records the ISO / shutter / aperture / lens / date it was
    // actually shot at, like any camera's own raw output.
    id isoVal = FirstValueForKeys(exif, @[
        (__bridge NSString *)kCGImagePropertyExifISOSpeedRatings, @"ISOSpeedRatings"
    ]);
    if ([isoVal isKindOfClass:NSArray.class] && [(NSArray *)isoVal count] > 0)
        isoVal = ((NSArray *)isoVal).firstObject;
    if ([isoVal isKindOfClass:NSNumber.class]) cfg.capture_iso = [(NSNumber *)isoVal floatValue];

    id expVal = FirstValueForKeys(exif, @[
        (__bridge NSString *)kCGImagePropertyExifExposureTime, @"ExposureTime"
    ]);
    if ([expVal isKindOfClass:NSNumber.class]) cfg.capture_exposure_seconds = [(NSNumber *)expVal floatValue];

    id fVal = FirstValueForKeys(exif, @[
        (__bridge NSString *)kCGImagePropertyExifFNumber, @"FNumber"
    ]);
    if ([fVal isKindOfClass:NSNumber.class]) cfg.capture_f_number = [(NSNumber *)fVal floatValue];

    id flVal = FirstValueForKeys(exif, @[
        (__bridge NSString *)kCGImagePropertyExifFocalLength, @"FocalLength"
    ]);
    if ([flVal isKindOfClass:NSNumber.class]) cfg.capture_focal_length_mm = [(NSNumber *)flVal floatValue];

    cfg.capture_lens_model = NSStringToStd(FirstValueForKeys(exif, @[
        (__bridge NSString *)kCGImagePropertyExifLensModel, @"LensModel"
    ]));
    cfg.capture_datetime = NSStringToStd(FirstValueForKeys(exif, @[
        (__bridge NSString *)kCGImagePropertyExifDateTimeOriginal, @"DateTimeOriginal"
    ]));

    // Mirror into the JPEG-export session cache: this is the only point with the
    // capture metadata dictionary in hand (the pipeline takes Config by value
    // from here on, so cfg's fields don't reach the JPEG exporter otherwise).
    g_capture_meta.make = cfg.camera_make;
    g_capture_meta.model = cfg.camera_model;
    g_capture_meta.iso = cfg.capture_iso;
    g_capture_meta.exposure_seconds = cfg.capture_exposure_seconds;
    g_capture_meta.f_number = cfg.capture_f_number;
    g_capture_meta.focal_length_mm = cfg.capture_focal_length_mm;
    g_capture_meta.lens_model = cfg.capture_lens_model;
    g_capture_meta.datetime = cfg.capture_datetime;

    id orientation = FirstValueForKeys(metadata, @[
        (__bridge NSString *)kCGImagePropertyOrientation, @"Orientation"
    ]);
    if (!orientation) orientation = FirstValueForKeys(tiff, @[@"Orientation"]);
    if ([orientation isKindOfClass:NSNumber.class])
        cfg.orientation = [(NSNumber *)orientation intValue];

    NSArray *cfa = frame[@"cfa"];
    if ([cfa isKindOfClass:NSArray.class] && cfa.count >= 4) {
        for (int i = 0; i < 2; ++i) {
            for (int j = 0; j < 2; ++j) {
                int c = [cfa[(NSUInteger)(i * 2 + j)] intValue];
                cfg.cfa.p[i][j] = (uint8_t)std::max(0, std::min(2, c));
            }
        }
    }

    std::vector<double> neutral;
    CollectNumbers(FirstValueForKeys(dng, @[@"AsShotNeutral"]), neutral);
    cfg.has_as_shot_neutral = false;
    if (neutral.size() >= 3 && neutral[0] > 0.0 && neutral[1] > 0.0 && neutral[2] > 0.0) {
        cfg.white_balance[0] = (float)(1.0 / neutral[0]);
        cfg.white_balance[1] = (float)(1.0 / neutral[1]);
        cfg.white_balance[2] = (float)(1.0 / neutral[2]);
        // RCam robustness (core/rob63s): the neutral itself (RCam's white-balance gains are f32(1 / neutral))
        cfg.has_as_shot_neutral = true;
        for (int i = 0; i < 3; ++i) cfg.as_shot_neutral[i] = neutral[(size_t)i];
    } else {
        cfg.white_balance[0] = 1.f;
        cfg.white_balance[1] = 1.f;
        cfg.white_balance[2] = 1.f;
    }

    bool wb_ok = std::isfinite(cfg.white_balance[1]) && cfg.white_balance[1] > 0.f;
    for (int i = 0; i < 3; ++i)
        wb_ok = wb_ok && std::isfinite(cfg.white_balance[i]) && cfg.white_balance[i] > 0.f;
    if (!wb_ok) {
        cfg.white_balance[0] = 1.f;
        cfg.white_balance[1] = 1.f;
        cfg.white_balance[2] = 1.f;
    }

    std::vector<double> black;
    CollectNumbers(FirstValueForKeys(dng, @[@"BlackLevel"]), black);
    if (black.size() >= 4) {
        double sum[3] = {0.0, 0.0, 0.0};
        int count[3] = {0, 0, 0};
        for (int i = 0; i < 2; ++i) {
            for (int j = 0; j < 2; ++j) {
                int c = (int)cfg.cfa.p[i][j];
                c = std::max(0, std::min(2, c));
                sum[c] += black[(size_t)(i * 2 + j)];
                count[c] += 1;
            }
        }
        for (int c = 0; c < 3; ++c)
            cfg.black_levels[c] = count[c] > 0 ? (float)(sum[c] / (double)count[c]) : 0.f;
        cfg.has_black_levels = true;
    } else if (black.size() >= 3) {
        cfg.black_levels[0] = (float)black[0];
        cfg.black_levels[1] = (float)black[1];
        cfg.black_levels[2] = (float)black[2];
        cfg.has_black_levels = true;
    } else if (black.size() == 1) {
        cfg.black_levels[0] = cfg.black_levels[1] = cfg.black_levels[2] = (float)black[0];
        cfg.has_black_levels = true;
    } else {
        cfg.black_levels[0] = cfg.black_levels[1] = cfg.black_levels[2] = 0.f;
        cfg.has_black_levels = true;
    }
    cfg.white_level = FirstNumber(FirstValueForKeys(dng, @[@"WhiteLevel"]), 65535.f);
    if (!(cfg.white_level > 0.f) || !std::isfinite(cfg.white_level))
        cfg.white_level = 65535.f;

    std::vector<double> noise;
    CollectNumbers(FirstValueForKeys(dng, @[@"NoiseProfile"]), noise);
    std::string noise_log;
    if (noise.size() >= 2) {
        const size_t nplanes = noise.size() / 2u;
        // Read per-channel [R, G, B] noise without averaging, preserving differences.
        // If fewer than 3 planes, replicate the last one.
        bool ok = true;
        for (int c = 0; c < 3; ++c) {
            size_t src_plane = (c < (int)nplanes) ? c : (nplanes - 1);
            cfg.alpha_dng[c] = (float)noise[src_plane * 2u + 0u];
            cfg.beta_dng[c] = (float)noise[src_plane * 2u + 1u];
            if (!(cfg.alpha_dng[c] > 0.f && std::isfinite(cfg.alpha_dng[c]) &&
                  std::isfinite(cfg.beta_dng[c])))
                ok = false;
        }
        cfg.has_noise_profile = ok;
        if (ok) {
            char buf[256];
            std::snprintf(buf, sizeof(buf),
                         "NoiseProfile: nplanes=%zu alpha_dng=[%.6g,%.6g,%.6g] "
                         "beta_dng=[%.6g,%.6g,%.6g]",
                         nplanes, cfg.alpha_dng[0], cfg.alpha_dng[1], cfg.alpha_dng[2],
                         cfg.beta_dng[0], cfg.beta_dng[1], cfg.beta_dng[2]);
            noise_log = buf;
        }
    } else {
        cfg.has_noise_profile = false;
        char buf[256];
        std::snprintf(buf, sizeof(buf), "NoiseProfile: NOT FOUND (metadata size %zu)", noise.size());
        noise_log = buf;
    }
    // Save log alongside the DNG for inspection on device
    char full_log[512];
    std::snprintf(full_log, sizeof(full_log),
                 "%s\nwhite_balance: R=%.6g G=%.6g B=%.6g\nblack_levels: R=%.1f G=%.1f B=%.1f\nwhite_level: %.1f",
                 noise_log.c_str(),
                 cfg.white_balance[0], cfg.white_balance[1], cfg.white_balance[2],
                 cfg.black_levels[0], cfg.black_levels[1], cfg.black_levels[2],
                 cfg.white_level);
    cfg.debug_string_capture = full_log;
    // Settings > Noise Model: the phone's calibrated model at the capture ISO replaces the NoiseProfile (cfg.cfa set
    // above); off / no table / unknown camera: unchanged
    hhsr::apply_device_noise(cfg, DeviceNoiseCamera(cfg.camera_model), cfg.capture_lens_model, cfg.capture_iso);

    std::vector<double> color;
    CollectNumbers(FirstValueForKeys(dng, @[@"ColorMatrix1", @"ColorMatrix2"]), color);
    if (color.size() >= 9) {
        cfg.has_color_matrix = true;
        for (int i = 0; i < 9; ++i) cfg.color_matrix[i] = (float)color[(size_t)i];
    }
}

// gpu_slot is the burst frame index, so the decode can write straight into that
// frame's resident slice. It has to be passed rather than read from a global:
// the comparison prefetch decodes frame N+1 on its own thread while frame N is
// being analysed, so "the active frame" is the wrong answer here.
static Image DecodeRawFrameDictionary(NSDictionary *frame, Config& cfg,
                                      bool is_reference, int crop_h, int crop_w,
                                      int gpu_slot) {
    Image img;
    NSData *data = frame[@"data"];
    if (![data isKindOfClass:NSData.class]) {
        NSString *path = frame[@"path"];
        if ([path isKindOfClass:NSString.class]) {
            data = [NSData dataWithContentsOfFile:path
                                          options:NSDataReadingMappedIfSafe
                                            error:nil];
        }
    }
    NSNumber *wn = frame[@"width"];
    NSNumber *hn = frame[@"height"];
    NSNumber *bn = frame[@"bytesPerRow"];
    if (![data isKindOfClass:NSData.class] ||
        ![wn isKindOfClass:NSNumber.class] ||
        ![hn isKindOfClass:NSNumber.class] ||
        ![bn isKindOfClass:NSNumber.class])
        return img;

    const int w = wn.intValue;
    const int h = hn.intValue;
    const int bytes_per_row = bn.intValue;
    if (w <= 0 || h <= 0 || bytes_per_row < w * 2 ||
        data.length < (NSUInteger)((size_t)bytes_per_row * (size_t)h))
        return img;

    if (is_reference)
        FillReferenceMetadataFromRawFrame(frame, cfg);
    // This frame's exposure (shutter seconds x ISO) for brightness matching within the burst; 0 = unknown.
    NSDictionary *frame_exif = EXIFMetadata(DictValue(frame, @"metadata"));
    const float frame_shutter = FirstNumber(FirstValueForKeys(frame_exif, @[
        (__bridge NSString *)kCGImagePropertyExifExposureTime, @"ExposureTime"]), 0.f);
    const float frame_iso = FirstNumber(FirstValueForKeys(frame_exif, @[
        (__bridge NSString *)kCGImagePropertyExifISOSpeedRatings, @"ISOSpeedRatings"]), 0.f);
    const float frame_exposure = (frame_shutter > 0.f && frame_iso > 0.f) ? frame_shutter * frame_iso : 0.f;
    // RCam robustness (core/rob63s): the exposure time in double and the ISO as RCam 6.3 takes them
    double frame_shutter_d = 0.0;
    {
        std::vector<double> v;
        CollectNumbers(FirstValueForKeys(frame_exif, @[
            (__bridge NSString *)kCGImagePropertyExifExposureTime, @"ExposureTime"]), v);
        if (!v.empty() && std::isfinite(v[0]) && v[0] > 0.0) frame_shutter_d = v[0];
    }

    float maxv = cfg.has_black_levels ? cfg.white_level : 65535.f;
    float site_black[2][2];
    float site_denom[2][2];
    float site_wb[2][2];
    float flat_black[4];
    float flat_denom[4];
    float flat_wb[4];
    for (int i = 0; i < 2; ++i) {
        for (int j = 0; j < 2; ++j) {
            int c = (int)cfg.cfa.p[i][j];
            c = std::max(0, std::min(2, c));
            const float bl = cfg.has_black_levels ? cfg.black_levels[c] : 0.f;
            float denom = maxv - bl;
            if (!(denom > 0.f) || !std::isfinite(denom) || !std::isfinite(bl)) {
                site_black[i][j] = 0.f;
                site_denom[i][j] = (std::isfinite(maxv) && maxv > 0.f) ? maxv : 65535.f;
            } else {
                site_black[i][j] = bl;
                site_denom[i][j] = denom;
            }
            site_wb[i][j] = cfg.white_balance[c] / cfg.white_balance[1];
            const int site = i * 2 + j;
            flat_black[site] = site_black[i][j];
            flat_denom[site] = site_denom[i][j];
            flat_wb[site] = site_wb[i][j];
        }
    }

    // Compose the two crops the host used to apply after decoding, so the decode
    // kernel can read straight out of the cropped window: input_crop_zoom takes a
    // centred, even-aligned box, and crop_h/crop_w then takes the TOP-LEFT of
    // that. Composed, the origin is the zoom crop's and the extent is the
    // element-wise minimum -- which is what the two sequential copies produced.
    int src_y0 = 0, src_x0 = 0, out_h = h, out_w = w;
    if (cfg.input_crop_zoom > 1.f) {
        const float z = cfg.input_crop_zoom;
        // Every extent and offset forced even: an odd origin shifts the Bayer
        // phase, so the CFA under the crop would no longer be the CFA the
        // pipeline is told it has. The epsilon stops an exact ratio landing just
        // under the integer and losing two rows.
        const int ch = (int)((float)h / z + 1e-4f) & ~1;
        const int cw = (int)((float)w / z + 1e-4f) & ~1;
        if (ch > 0 && cw > 0) {
            src_y0 = ((h - ch) / 2) & ~1;
            src_x0 = ((w - cw) / 2) & ~1;
            out_h = ch;
            out_w = cw;
        }
    }
    if (crop_h > 0 && crop_w > 0 && (out_h > crop_h || out_w > crop_w)) {
        out_h = std::min(out_h, crop_h);
        out_w = std::min(out_w, crop_w);
    }

    // The reference keeps its host pixels: tune_config_snr sums them and the
    // alignment pyramid is built from them. Comparison frames do not need them
    // anywhere, so they come back as dimensions only.
    const bool frames_resident = hhsr::metal_frames_active() && gpu_slot >= 0;
    const int decode_slot = frames_resident ? gpu_slot : -1;

    const uint8_t *base = (const uint8_t *)data.bytes;
    // RCam robustness (core/rob63s = RCam 6.3 MFM's robustness passes) reads the frame's own sensor values, shutter
    // and ISO: kept beside the decoded plane (the final crop window), attached to the returned Image below
    std::shared_ptr<const std::vector<uint16_t>> keep_dn;
    if (cfg.robustness_enabled && cfg.robustness_rcam_enabled && out_h > 0 && out_w > 0) {
        auto v = std::make_shared<std::vector<uint16_t>>((size_t)out_h * (size_t)out_w);
        for (int y = 0; y < out_h; ++y)
            std::memcpy(v->data() + (size_t)y * out_w, base + (size_t)(src_y0 + y) * (size_t)bytes_per_row + (size_t)src_x0 * 2u,
                        (size_t)out_w * 2u);
        keep_dn = v;
    }
    auto attach_rcam = [&](Image &im) {
        if (!keep_dn || im.h != out_h || im.w != out_w) return;
        im.dn = keep_dn;
        im.shutter_s = frame_shutter_d > 0.0 ? frame_shutter_d : (double)frame_shutter;
        im.iso = (double)std::lround((double)frame_iso);
    };
    if (!metal_decode_raw16_to_float(base, (size_t)data.length, h, w, bytes_per_row,
                                     flat_black, flat_denom, flat_wb,
                                     src_y0, src_x0, out_h, out_w,
                                     decode_slot, /*keep_host*/is_reference, img)) {
        img = Image(h, w, 1);
        parallel_rows(h, 0, [&](int y) {
            const uint8_t *row = base + (size_t)y * (size_t)bytes_per_row;
            const int fi = y & 1;
            for (int x = 0; x < w; ++x) {
                uint16_t rawv = 0;
                std::memcpy(&rawv, row + (size_t)x * 2u, sizeof(rawv));
                const int fj = x & 1;
                float v = ((float)rawv - site_black[fi][fj]) / site_denom[fi][fj];
                v *= site_wb[fi][fj];
                if (!std::isfinite(v)) v = 0.f;
                // No upper clip -- see load_raw_dng in raw_io.cpp.
                img.at(y, x) = std::max(v, 0.f);
            }
        });
    }
    cfg.raw_prewhitened = true;

    // The Metal path cropped inside the kernel, so `img` is already the final
    // extent (or dimensions-only). Only the CPU fallback, which decodes the whole
    // plane, still needs these.
    if (img.h == out_h && img.w == out_w) {
        img.exposure = frame_exposure;
        attach_rcam(img);
        return img;
    }

    if (cfg.input_crop_zoom > 1.f) {
        const float z = cfg.input_crop_zoom;
        // Every extent and offset is forced even. Not tidiness: an odd origin
        // shifts the Bayer phase, so the CFA under the crop would no longer be
        // the CFA the pipeline is told it has. The epsilon stops an exact ratio
        // landing just under the integer and losing two rows.
        int ch = (int)((float)img.h / z + 1e-4f) & ~1;
        int cw = (int)((float)img.w / z + 1e-4f) & ~1;
        int y0 = ((img.h - ch) / 2) & ~1;
        int x0 = ((img.w - cw) / 2) & ~1;
        if (ch > 0 && cw > 0) {
            Image cropped(ch, cw, 1);
            for (int y = 0; y < ch; ++y)
                for (int x = 0; x < cw; ++x)
                    cropped.at(y, x) = img.at(y0 + y, x0 + x);
            img = std::move(cropped);
        }
    }

    if (crop_h > 0 && crop_w > 0 && (img.h > crop_h || img.w > crop_w)) {
        int mh = std::min(img.h, crop_h);
        int mw = std::min(img.w, crop_w);
        Image c(mh, mw, 1);
        for (int y = 0; y < mh; ++y)
            for (int x = 0; x < mw; ++x)
                c.at(y, x) = img.at(y, x);
        img = std::move(c);
    }
    img.exposure = frame_exposure;
    attach_rcam(img);
    return img;
}

// ---------------------------------------------------------------------------------------------------------------
// RCam 8.4 JPEG finishing (core/rcam84_jpeg.h): our clean-room reproduction of Google Camera 8.4.167's finishing
// (core/rcam84/finish) applied to this app's merged DNG, with RCam's denoisers off. Google's libgcastartup.so is never
// bundled: the user imports it once in Settings (the .so, the RCam 8.4.167 APK or the APKMirror .apkm bundle), it is
// md5-checked and kept in Application Support/rcam84/ (excluded from backup). The base frame (the merge's reference
// frame: its metadata + raw) is taken right after the merge returns -- while its DNG file / capture buffer still
// exists -- and kept until the JPEG is written (+releaseRcam84BaseFrame).

static NSString *Rcam84LibraryPath(BOOL create_dir) {
    NSURL *dir = [[NSFileManager.defaultManager URLsForDirectory:NSApplicationSupportDirectory inDomains:NSUserDomainMask]
                     .firstObject URLByAppendingPathComponent:@"gcam84" isDirectory:YES];
    if (!dir) return nil;
    if (create_dir) [NSFileManager.defaultManager createDirectoryAtURL:dir withIntermediateDirectories:YES attributes:nil error:nil];
    return [dir URLByAppendingPathComponent:@"libgcastartup.so"].path;
}

// Settings > Low Light > Import Google Camera 7.1 library: libgcastartup.so 7.1.015 (core/rcam71_jpeg.h), only for
// the Low Light / Astrophotography finishing. Never bundled; kept next to the 8.4 library, excluded from backup.
static NSString *Rcam71LibraryPath(BOOL create_dir) {
    NSURL *dir = [[NSFileManager.defaultManager URLsForDirectory:NSApplicationSupportDirectory inDomains:NSUserDomainMask]
                     .firstObject URLByAppendingPathComponent:@"rcam71" isDirectory:YES];
    if (!dir) return nil;
    if (create_dir) [NSFileManager.defaultManager createDirectoryAtURL:dir withIntermediateDirectories:YES attributes:nil error:nil];
    return [dir URLByAppendingPathComponent:@"libgcastartup.so"].path;
}

// Settings > Low Light > Finishing (CameraModel.lowLightFinishing, UserDefaults "lowlight_finishing": "v71" default,
// "v84"): the imported 7.1 library's path when the 7.1 finishing is chosen and imported, "" = the 8.4 finishing.
static std::string LowLightFinish71Lib() {
    id v = [NSUserDefaults.standardUserDefaults objectForKey:@"lowlight_finishing"];
    if ([v isKindOfClass:NSString.class] && [(NSString *)v isEqualToString:@"v84"]) return std::string();
    NSString *p = Rcam71LibraryPath(NO);
    if (!p || ![NSFileManager.defaultManager fileExistsAtPath:p]) return std::string();
    return std::string(p.UTF8String);
}

static std::mutex g_rcam84_mu;
static bool g_rcam84_jpeg_requested = false;   // +setRcam84JPEGRequested:, consumed by the next process call
static hhsr::RcamBaseFrame g_rcam84_base;       // the last burst's base frame (empty unless requested and kept)
static std::string g_rcam84_base_dng;           // the merged DNG that base frame belongs to
static std::string g_rcam84_base_why;           // why there is no base frame for the last burst
static std::string g_rcam84_note;               // +rcam84LastJPEGNote
static bool g_jpeg_builtin = true;              // +setJPEGFinishingBuiltin: (FuzeFrame finishing, no library)
static bool g_jpeg_night = false;               // +setJPEGFinishingLowLight: (RCam 8.4 Low Light finishing)
static std::string g_rcam84_label;              // +rcam84LastJPEGLabel (short text for the save message)

static double FirstDouble(id obj, double fallback) {
    std::vector<double> vals;
    CollectNumbers(obj, vals);
    if (vals.empty() || !std::isfinite(vals[0])) return fallback;
    return vals[0];
}

// Frees the kept base frame (before a new merge, and once the JPEGs are written).
static void Rcam84ResetBase() {
    std::lock_guard<std::mutex> lk(g_rcam84_mu);
    g_rcam84_base.clear();
    g_rcam84_base_dng.clear();
    g_rcam84_base_why.clear();
}

// Start of a process call: frees the previous burst's base frame and consumes +setRcam84JPEGRequested:.
static bool Rcam84TakeRequest() {
    std::lock_guard<std::mutex> lk(g_rcam84_mu);
    g_rcam84_base.clear();
    g_rcam84_base_dng.clear();
    g_rcam84_base_why.clear();
    const bool r = g_rcam84_jpeg_requested;
    g_rcam84_jpeg_requested = false;
    return r;
}

static void Rcam84StoreBase(hhsr::RcamBaseFrame &base, bool ok, const std::string &why, const std::string &out_dng) {
    std::lock_guard<std::mutex> lk(g_rcam84_mu);
    g_rcam84_base.clear();
    if (ok) std::swap(g_rcam84_base, base);
    g_rcam84_base_dng = out_dng;
    g_rcam84_base_why = ok ? std::string() : (why.empty() ? std::string("no base frame") : why);
}

// The DNG fields f84's DNG reader takes, from a captured frame's metadata (the in-memory base frame).
static bool Rcam84RawMetaFromFrame(NSDictionary *frame, hhsr::RcamRawMeta &md, std::string &why) {
    NSDictionary *metadata = DictValue(frame, @"metadata");
    NSDictionary *dng = DNGMetadata(metadata);
    NSDictionary *exif = EXIFMetadata(metadata);
    if (!dng) { why = "the capture has no DNG metadata"; return false; }
    md.exposure_time_s = FirstDouble(FirstValueForKeys(exif, @[
        (__bridge NSString *)kCGImagePropertyExifExposureTime, @"ExposureTime"]), 0.0);
    md.iso = (int)FirstDouble(FirstValueForKeys(exif, @[
        (__bridge NSString *)kCGImagePropertyExifISOSpeedRatings, @"ISOSpeedRatings"]), 0.0);
    std::vector<double> v;
    CollectNumbers(FirstValueForKeys(dng, @[@"AsShotNeutral"]), v);
    if (v.size() < 3) { why = "no AsShotNeutral"; return false; }
    for (int i = 0; i < 3; ++i) md.as_shot_neutral[i] = v[(size_t)i];
    v.clear();
    CollectNumbers(FirstValueForKeys(dng, @[@"NoiseProfile"]), v);
    if (v.size() < 2) { why = "no NoiseProfile"; return false; }
    md.noise_profile[0] = v[0];
    md.noise_profile[1] = v[1];
    v.clear();
    // f84's DNG reader: ColorMatrix2, else ColorMatrix1 (and the same for ForwardMatrix)
    CollectNumbers(FirstValueForKeys(dng, @[@"ColorMatrix2", @"ColorMatrix1"]), v);
    if (v.size() < 9) { why = "no ColorMatrix"; return false; }
    for (int i = 0; i < 9; ++i) md.color_matrix[i] = v[(size_t)i];
    v.clear();
    CollectNumbers(FirstValueForKeys(dng, @[@"ForwardMatrix2", @"ForwardMatrix1"]), v);
    if (v.size() >= 9)
        for (int i = 0; i < 9; ++i) md.forward_matrix[i] = v[(size_t)i];
    v.clear();
    CollectNumbers(FirstValueForKeys(dng, @[@"BlackLevel"]), v);
    if (v.empty()) { why = "no BlackLevel"; return false; }
    for (int i = 0; i < 4; ++i) md.black_level[i] = (float)(v.size() >= 4 ? v[(size_t)i] : v[0]);
    md.white_level = (int)FirstDouble(FirstValueForKeys(dng, @[@"WhiteLevel"]), 0.0);
    NSArray *cfa = frame[@"cfa"];
    if (![cfa isKindOfClass:NSArray.class] || cfa.count < 4) { why = "no CFA pattern"; return false; }
    for (int i = 0; i < 4; ++i) md.cfa[i] = [cfa[(NSUInteger)i] intValue];
    // Settings > Noise Model: the phone's calibrated model per CFA position (the RCam engines read it per site; the
    // single pair = its green mean, for the parts that take one)
    DeviceNoiseSync();
    hhsr::devnoise::Eval ev;
    const std::string model = NSStringToStd(FirstValueForKeys(TIFFMetadata(metadata), @[
        (__bridge NSString *)kCGImagePropertyTIFFModel, @"Model"]));
    const std::string lens = NSStringToStd(FirstValueForKeys(exif, @[
        (__bridge NSString *)kCGImagePropertyExifLensModel, @"LensModel"]));
    if (hhsr::devnoise::lookup(DeviceNoiseCamera(model), lens, (float)md.iso, ev)) {
        md.device_noise = true;
        double gs = 0, go = 0;
        int ng = 0;
        for (int k = 0; k < 4; ++k) {
            md.device_noise_s[k] = ev.scale[k];
            md.device_noise_o[k] = ev.offset[k];
            if (md.cfa[k] == 1) { gs += ev.scale[k]; go += ev.offset[k]; ++ng; }
        }
        if (ng > 0) { md.noise_profile[0] = gs / ng; md.noise_profile[1] = go / ng; }
    }
    return true;
}

// Base frame of a captured burst: frame `index` (the merge's reference) from its pixel buffer copy + metadata.
static void Rcam84KeepBaseFromFrame(NSDictionary *frame, int index, float scale, float zoom, const std::string &out_dng) {
    hhsr::RcamBaseFrame base;
    std::string why;
    bool ok = false;
    @autoreleasepool {
        NSData *data = [frame isKindOfClass:NSDictionary.class] ? frame[@"data"] : nil;
        if (![data isKindOfClass:NSData.class]) {
            NSString *path = [frame isKindOfClass:NSDictionary.class] ? frame[@"path"] : nil;
            if ([path isKindOfClass:NSString.class])
                data = [NSData dataWithContentsOfFile:path options:NSDataReadingMappedIfSafe error:nil];
        }
        NSNumber *wn = frame[@"width"], *hn = frame[@"height"], *bn = frame[@"bytesPerRow"];
        hhsr::RcamRawMeta md;
        if (![data isKindOfClass:NSData.class] || ![wn isKindOfClass:NSNumber.class] ||
            ![hn isKindOfClass:NSNumber.class] || ![bn isKindOfClass:NSNumber.class]) {
            why = "the reference frame's pixels are gone";
        } else if (Rcam84RawMetaFromFrame(frame, md, why)) {
            const int w = wn.intValue, h = hn.intValue, bpr = bn.intValue;
            if (w <= 0 || h <= 0 || bpr < w * 2 || (bpr & 1) ||
                data.length < (NSUInteger)((size_t)bpr * (size_t)h)) {
                why = "unexpected raw buffer layout";
            } else {
                char src[48];
                std::snprintf(src, sizeof src, "captured frame %d", index);
                ok = hhsr::rcam_base_from_raw((const uint16_t *)data.bytes, w, h, (size_t)bpr / 2, md, scale, zoom,
                                              src, base, &why);
            }
        }
    }
    Rcam84StoreBase(base, ok, why, out_dng);
}

// "<stem>_reference.dng" beside the output (Save Reference Frame): the same merge geometry and reference frame.
static std::string Rcam84ReferenceSibling(const std::string &dng) {
    if (dng.size() < 4) return std::string();
    return dng.substr(0, dng.size() - 4) + "_reference.dng";
}


// ---------------------------------------------------------------------------------------------------------------
// Low Light mode (core/lowlight84_app.h): RCam 8.4.167's whole Low Light shot -- planner on a metering RAW frame,
// frame selection (ux_mode 4), RCam AWB, hot pixels, the RCam 8.4 MFM merge (Metal), the Low Light finishing.
// Needs the user-imported library (the same file as the RCam 8.4 JPEG) and Resources/rcam84/mfm84_alu.bin.

// RCam 8.4.167's Java side of the tripod flag (core/lowlight84_app.h AstroJava): fed per viewfinder frame from the
// camera queue; its own lock (the Low Light processing holds g_ns_mu for seconds).
static std::mutex g_aj_mu;
static hhsr::AstroJava g_aj;
static double g_aj_last_try = -1e9;
static bool AstroJavaReady(double now_s) {
    if (g_aj.ready()) return true;
    if (now_s - g_aj_last_try < 10.0) return false;   // the library read (99 MB) at most every 10 s while it fails
    g_aj_last_try = now_s;
    NSString *lib = Rcam84LibraryPath(NO);
    if (!lib || ![NSFileManager.defaultManager fileExistsAtPath:lib]) return false;
    std::string why;
    return g_aj.init(lib.UTF8String, &why);
}

static std::mutex g_ns_mu;
static std::string g_ns_note;   // +lowLightLastNote: summary or the reason it failed
static std::string g_ns_log;    // +lowLightLastLog: the stage log

// A captured frame dictionary (CameraModel.rawFrameDictionary: "data" or a "path" to its .raw16, + metadata / cfa) as
// a LowLightFrame. `keep` holds the NSData (memory-mapped for a path) while the C++ side reads the pointer.
static bool NightFrameFromDictionary(NSDictionary *frame, NSMutableArray *keep, hhsr::LowLightFrame &out,
                                     std::string &why) {
    if (![frame isKindOfClass:NSDictionary.class]) { why = "bad frame"; return false; }
    NSData *data = frame[@"data"];
    if (![data isKindOfClass:NSData.class]) {
        NSString *path = frame[@"path"];
        data = [path isKindOfClass:NSString.class]
                   ? [NSData dataWithContentsOfFile:path options:NSDataReadingMappedIfSafe error:nil] : nil;
    }
    NSNumber *wn = frame[@"width"], *hn = frame[@"height"], *bn = frame[@"bytesPerRow"];
    if (![data isKindOfClass:NSData.class] || ![wn isKindOfClass:NSNumber.class] || ![hn isKindOfClass:NSNumber.class] ||
        ![bn isKindOfClass:NSNumber.class]) { why = "a frame's pixels are missing"; return false; }
    const int w = wn.intValue, h = hn.intValue, bpr = bn.intValue;
    if (w <= 0 || h <= 0 || bpr < w * 2 || (bpr & 1) || data.length < (NSUInteger)((size_t)bpr * (size_t)h)) {
        why = "unexpected raw buffer layout";
        return false;
    }
    if (!Rcam84RawMetaFromFrame(frame, out.md, why)) return false;
    [keep addObject:data];
    out.raw = (const uint16_t *)data.bytes;
    out.w = w;
    out.h = h;
    out.stride = (size_t)bpr / 2;
    return true;
}

// Exif of the JPEG and IFD0 tags of the DNG from a captured frame (no source DNG for captured frames).
// Settings > Low Light > Noise Reduction (CameraModel.lowLightNR, UserDefaults "lowlight_nr"; NOT RCam): the
// finishing's luma / chroma denoise strength, 1 = RCam's own, 0 = off. Default 0.05 (almost none).
static float LowLightNR() {
    id v = [NSUserDefaults.standardUserDefaults objectForKey:@"nightsight_nr"];
    const double d = [v isKindOfClass:NSNumber.class] ? [(NSNumber *)v doubleValue] : 0.05;
    return std::isfinite(d) ? (float)std::min(1.0, std::max(0.0, d)) : 0.05f;
}

// Settings > Night Sight > Alignment Tile (CameraModel.lowLightAlignTile, UserDefaults "lowlight_align_tile"; NOT
// RCam): the Night Sight / Astrophotography merge's alignment tile, 64 by default; 0 = RCam's SNR curve.
static int LowLightAlignTile() {
    id v = [NSUserDefaults.standardUserDefaults objectForKey:@"lowlight_align_tile"];
    const int t = [v isKindOfClass:NSNumber.class] ? [(NSNumber *)v intValue] : 64;
    return (t == 0 || t == 16 || t == 32 || t == 64) ? t : 64;
}

// Settings > Night Sight > Merge Sharpness (NOT RCam): the merge-parameter SNR x 1 (GCam) / 2 / 4
static float LowLightMergeSNRScale() {
    id v = [NSUserDefaults.standardUserDefaults objectForKey:@"lowlight_merge_snr_scale"];
    const float s = [v isKindOfClass:NSNumber.class] ? [(NSNumber *)v floatValue] : 1.0f;
    return (s == 2.0f || s == 4.0f) ? s : 1.0f;
}

// Settings > Night Sight > 48MP: Smooth Edges (NOT RCam; GCam 7.1 pipeline at 48MP only): the 2x-grid SABRE merge
// with wider kernels (green x2, red / blue x3) instead of GCam's 1x kernels, which stair-step edges on the 2x grid
static bool LowLight48SmoothEdges() {
    return [NSUserDefaults.standardUserDefaults boolForKey:@"lowlight_48mp_smooth_edges"];
}

// Settings > Night Sight > Hot Pixels (NOT RCam): 0 = GCam, 1 = off, 2 = gentle
static int LowLightHotPixels() {
    const NSInteger h = [NSUserDefaults.standardUserDefaults integerForKey:@"lowlight_hot_pixels"];
    return (h == 1 || h == 2) ? (int)h : 0;
}

static void NightCaptureOptions(NSDictionary *frame0, const hhsr::LowLightFrame &nf0, hhsr::LowLightOptions &o) {
    // capture metadata: Exif of the JPEG, IFD0 tags of the DNG (no source DNG for captured frames)
    Config cfg;
    FillReferenceMetadataFromRawFrame(frame0, cfg);
    o.exif_fields.make = cfg.camera_make;
    o.exif_fields.model = cfg.camera_model;
    o.exif_fields.datetime = cfg.capture_datetime;
    o.exif_fields.lens_model = cfg.capture_lens_model;
    o.exif_fields.f_number = cfg.capture_f_number;
    o.exif_fields.focal_mm = cfg.capture_focal_length_mm;
    o.exif_fields.iso = (float)nf0.md.iso;
    o.exif_fields.exposure_s = (float)nf0.md.exposure_time_s;
    o.exif_fields.orientation = (cfg.orientation >= 1 && cfg.orientation <= 8) ? cfg.orientation : 0;
    if (!cfg.camera_make.empty()) o.capture_tags.push_back(mfm84::dng_tag_ascii(271, cfg.camera_make));
    if (!cfg.camera_model.empty()) {
        o.capture_tags.push_back(mfm84::dng_tag_ascii(272, cfg.camera_model));
        o.capture_tags.push_back(mfm84::dng_tag_ascii(
            50708, (cfg.camera_make.empty() ? std::string() : cfg.camera_make + " ") + cfg.camera_model));
    }
    o.capture_tags.push_back(mfm84::dng_tag_short(274, {(uint16_t)std::max(1, std::min(8, cfg.orientation))}));
    {
        std::vector<int32_t> m;
        for (int i = 0; i < 9; ++i) {
            m.push_back((int32_t)std::lround(nf0.md.color_matrix[i] * 10000.0));
            m.push_back(10000);
        }
        o.capture_tags.push_back(mfm84::dng_tag_srational(50721, m));
        o.capture_tags.push_back(mfm84::dng_tag_short(50778, {21}));   // D65 (ColorMatrix2 of the capture)
    }
    {
        std::vector<uint32_t> nn;
        for (int i = 0; i < 3; ++i) {
            nn.push_back((uint32_t)std::llround(nf0.md.as_shot_neutral[i] * 1000000000.0));
            nn.push_back(1000000000u);
        }
        o.capture_tags.push_back(mfm84::dng_tag_rational(50728, nn));
    }
    o.capture_tags.push_back(mfm84::dng_tag_short(50831, {1}));
}

// Settings > Low Light > Low Light Pipeline (CameraModel.lowLightPipeline, UserDefaults "lowlight_pipeline":
// "v71" / "v84", absent = automatic: RCam 7.1 when its library is imported, else RCam 8.4). Returns the imported 7.1
// library's path when the RCam 7.1 pipeline (core/lowlight71_app.h) runs, "" for RCam 8.4. *why: set when RCam 7.1
// was chosen explicitly but cannot run (then RCam 8.4 runs, and the log says so).
static std::string LowLightPipeline71Lib(std::string *why) {
    id v = [NSUserDefaults.standardUserDefaults objectForKey:@"lowlight_pipeline"];
    NSString *s = [v isKindOfClass:NSString.class] ? (NSString *)v : nil;
    if ([s isEqualToString:@"v84"]) return std::string();
    NSString *p = Rcam71LibraryPath(NO);
    if (!p || ![NSFileManager.defaultManager fileExistsAtPath:p]) {
        if ([s isEqualToString:@"v71"] && why)
            *why = "Night Sight Pipeline is GCam 7.1 but the Google Camera 7.1 library is not imported: GCam 8.4 instead";
        return std::string();
    }
    return std::string(p.UTF8String);
}

// What the app requests for each planned frame (+setLowLightRequestedExposures:isos:, capture order), consumed by the
// next RCam 7.1 shot (its TET-mismatch frame check); g_ns_mu.
static std::vector<double> g_ns_req_exposure;
static std::vector<float> g_ns_req_iso;
static std::string g_ns_pipeline = "v84";   // +lowLightLastPipeline

// the Low Light settings for the RCam 7.1 pipeline (the same keys as RCam 8.4's)
static void LowLight71CommonOptions(hhsr::LowLight71Options &o, const std::string &lib71, NSString *alu) {
    o.lib_path = lib71;
    o.alu_path = alu.length ? std::string(alu.UTF8String) : std::string();
    o.nr_luma = o.nr_chroma = LowLightNR();
    o.align_tile = LowLightAlignTile();           // Settings > Low Light > Alignment Tile (default 64)
    o.merge_snr_scale = LowLightMergeSNRScale();  // Settings > Low Light > Merge Sharpness (default RCam)
    o.hot_pixels = LowLightHotPixels();           // Settings > Low Light > Hot Pixels (default RCam)
    // the MFM merge on Metal (bit-identical to the CPU emulation, which runs if Metal is unavailable)
    o.make_device = [](std::string *why) { return mfm71::make_metal_device71(why); };
}

// Settings > Night Sight > "Save Robustness Mask" / "Save Raw Before Resolve" (keys lowlight_save_mask /
// lowlight_save_unresolved; NOT RCam): files next to the merge DNG, picked up by CameraModel.lowLightDebugOutputs
static void LowLight71DebugOutputs(hhsr::LowLight71Options &o, NSString *outPath) {
    if (outPath.length == 0) return;
    NSString *stem = outPath.stringByDeletingPathExtension;
    NSUserDefaults *d = NSUserDefaults.standardUserDefaults;
    if ([d boolForKey:@"lowlight_save_mask"])
        o.mask_path = std::string([stem stringByAppendingString:@"_robustness.pgm"].UTF8String);
    if ([d boolForKey:@"lowlight_save_unresolved"])
        o.unresolved_dng_path = std::string([stem stringByAppendingString:@"_unresolved.dng"].UTF8String);
}

// the debug files of a failed 7.1 shot (GCam 8.4 then takes the photo; it writes neither)
static void RemoveLowLight71DebugOutputs(const hhsr::LowLight71Options &o) {
    for (const std::string &p : {o.mask_path, o.unresolved_dng_path})
        if (!p.empty()) [NSFileManager.defaultManager removeItemAtPath:[NSString stringWithUTF8String:p.c_str()] error:nil];
}

static void NightCaptureOptions71(NSDictionary *frame0, const hhsr::LowLightFrame &nf0, hhsr::LowLight71Options &o) {
    hhsr::LowLightOptions t;
    NightCaptureOptions(frame0, nf0, t);
    o.exif_fields = t.exif_fields;
    o.capture_tags = t.capture_tags;
}

static UIImage *UIImageFromRGB8(const std::vector<uint8_t> &rgb, int w, int h) {
    if (w <= 0 || h <= 0 || rgb.size() < (size_t)w * h * 3) return nil;
    Image im(h, w, 3);
    for (size_t i = 0; i < im.data.size(); ++i) im.data[i] = (float)rgb[i] / 255.0f;
    return UIImageFromPreview(im);
}


// ---------------------------------------------------------------------------------------------------------------
// Astrophotography (core/lowlight84_app.h LowLightStream): the frames are merged as they arrive. The first
// prefix frames are kept (their .raw16 files) until there are enough to start RCam's stage 1; every later frame is
// merged and its file deleted at once. All calls on one serial queue (CameraModel's processing queue).
struct AstroSession {
    bool active = false, started = false, failed = false;
    int planned = 0, prefix_n = 8, received = 0;
    std::string why;
    hhsr::LowLightOptions opt;
    std::unique_ptr<hhsr::LowLightStream> stream;
    hhsr::LowLightResult res;
    NSMutableArray *prefix = nil;   // frame dictionaries waiting for the stream to start
    // Low Light Pipeline RCam 7.1 (core/lowlight71_app.h LowLight71Stream); opt above stays set when the 8.4
    // library is there (the fallback if the 7.1 stream cannot start)
    bool v71 = false;
    hhsr::LowLight71Options opt71;
    std::unique_ptr<hhsr::LowLight71Stream> stream71;
    std::string why71;              // RCam 7.1 chosen but not used: why (logged)
};
static AstroSession g_astro;

static void AstroDeleteFile(NSDictionary *frame) {
    NSString *path = [frame isKindOfClass:NSDictionary.class] ? frame[@"path"] : nil;
    if ([path isKindOfClass:NSString.class]) [NSFileManager.defaultManager removeItemAtPath:path error:nil];
}

// starts the stream with the kept prefix frames (>= 2); deletes their files
static bool AstroStart() {
    AstroSession &A = g_astro;
    if (A.started) return true;
    NSMutableArray *keep = [NSMutableArray array];
    std::vector<hhsr::LowLightFrame> nf(A.prefix.count);
    std::string why;
    bool ok = A.prefix.count >= 2;
    if (!ok) why = "fewer than 2 frames captured";
    for (NSUInteger k = 0; ok && k < A.prefix.count; ++k)
        if (!NightFrameFromDictionary(A.prefix[k], keep, nf[k], why)) { why = "frame " + std::to_string(k) + ": " + why; ok = false; }
    if (ok && A.v71) {
        NightCaptureOptions71(A.prefix[0], nf[0], A.opt71);
        A.stream71.reset(new hhsr::LowLight71Stream());
        try {
            ok = A.stream71->begin(nf, std::max(A.planned, (int)nf.size()), A.opt71, A.res);
        } catch (const std::exception &e) {
            ok = false;
            A.res.why = std::string("Astrophotography (GCam 7.1): ") + e.what();
        }
        if (!ok) {
            const std::string r71 = A.res.why.empty() ? std::string("unknown error") : A.res.why;
            A.stream71.reset();
            if (!A.opt.lib_path.empty()) {   // the RCam 8.4 library is there: its stream instead
                A.why71 = "GCam 7.1 Astrophotography could not start (" + r71 + "): GCam 8.4 instead";
                A.v71 = false;
                A.res = hhsr::LowLightResult();
                ok = true;
            } else {
                why = r71;
            }
        }
    }
    if (ok && !A.v71) {
        NightCaptureOptions(A.prefix[0], nf[0], A.opt);
        A.stream.reset(new hhsr::LowLightStream());
        try {
            ok = A.stream->begin(nf, std::max(A.planned, (int)nf.size()), A.opt, A.res);
        } catch (const std::exception &e) {
            ok = false;
            A.res.why = std::string("Astrophotography: ") + e.what();
        }
        if (!ok) why = A.res.why;
    }
    [keep removeAllObjects];
    for (NSDictionary *f in A.prefix) AstroDeleteFile(f);
    [A.prefix removeAllObjects];
    A.started = true;
    if (!ok) { A.failed = true; A.why = why.empty() ? std::string("could not start the merge") : why; }
    return ok;
}

@implementation SRBridge

+ (NSString *)importRcam84LibraryFromPath:(NSString *)path {
    NSString *dst = Rcam84LibraryPath(YES);
    if (!dst || path.length == 0) return @"Library: not installed";
    std::string status;
    const auto r = mfm84::import_rcam84_library(path.UTF8String, dst.UTF8String, &status);
    if (r == mfm84::LibImportResult::Installed) {
        NSURL *u = [NSURL fileURLWithPath:dst];
        [u setResourceValue:@YES forKey:NSURLIsExcludedFromBackupKey error:nil];
    }
    return [NSString stringWithFormat:@"Library: %s", status.c_str()];
}

+ (NSString *)rcam84LibraryStatus {
    NSString *p = Rcam84LibraryPath(NO);
    if (!p) return @"Library: not installed";
    return [NSString stringWithFormat:@"Library: %s", mfm84::rcam84_library_status(p.UTF8String).c_str()];
}

+ (BOOL)rcam84LibraryInstalled {
    NSString *p = Rcam84LibraryPath(NO);
    return p && [NSFileManager.defaultManager fileExistsAtPath:p];
}

+ (NSString *)importRcam71LibraryFromPath:(NSString *)path {
    NSString *dst = Rcam71LibraryPath(YES);
    if (!dst || path.length == 0) return @"Library: not installed";
    std::string status;
    if (hhsr::rcam71_import_library(path.UTF8String, dst.UTF8String, &status)) {
        NSURL *u = [NSURL fileURLWithPath:dst];
        [u setResourceValue:@YES forKey:NSURLIsExcludedFromBackupKey error:nil];
    }
    return [NSString stringWithFormat:@"Library: %s", status.c_str()];
}

+ (NSString *)rcam71LibraryStatus {
    NSString *p = Rcam71LibraryPath(NO);
    if (!p) return @"Library: not installed";
    return [NSString stringWithFormat:@"Library: %s", hhsr::rcam71_library_status(p.UTF8String).c_str()];
}

+ (BOOL)rcam71LibraryInstalled {
    NSString *p = Rcam71LibraryPath(NO);
    return p && [NSFileManager.defaultManager fileExistsAtPath:p];
}

+ (NSString *)importDeviceNoiseFromPath:(NSString *)path {
    NSString *dst = DeviceNoisePath(YES);
    if (!dst || path.length == 0) return @"Noise tables: not installed";
    std::string status;
    if (hhsr::devnoise::import_indigo(path.UTF8String, dst.UTF8String, &status)) {
        NSURL *u = [NSURL fileURLWithPath:dst];
        [u setResourceValue:@YES forKey:NSURLIsExcludedFromBackupKey error:nil];
    }
    return [NSString stringWithFormat:@"Noise tables: %s", status.c_str()];
}

+ (NSString *)deviceNoiseStatus {
    NSString *p = DeviceNoisePath(NO);
    if (!p) return @"Noise tables: not installed";
    DeviceNoiseSync();
    std::string s = hhsr::devnoise::status(p.UTF8String);
    hhsr::devnoise::Eval ev;
    if (hhsr::devnoise::loaded()) {
        const bool found = hhsr::devnoise::lookup_table(DeviceNoiseCamera(std::string()), "back camera", 100.f, ev);
        s += found ? std::string("; this phone: ") + ev.label.substr(0, ev.label.rfind(',')) : std::string("; this phone: not in the tables");
    }
    return [NSString stringWithFormat:@"Noise tables: %s", s.c_str()];
}

+ (void)setRcam84JPEGRequested:(BOOL)requested {
    std::lock_guard<std::mutex> lk(g_rcam84_mu);
    g_rcam84_jpeg_requested = requested;
}

+ (void)setJPEGFinishingBuiltin:(BOOL)builtin {
    std::lock_guard<std::mutex> lk(g_rcam84_mu);
    g_jpeg_builtin = builtin;
}

+ (void)setJPEGFinishingLowLight:(BOOL)night {
    std::lock_guard<std::mutex> lk(g_rcam84_mu);
    g_jpeg_night = night;
}

+ (NSString *)rcam84LastJPEGLabel {
    std::lock_guard<std::mutex> lk(g_rcam84_mu);
    return [NSString stringWithUTF8String:g_rcam84_label.c_str()] ?: @"";
}

+ (void)releaseRcam84BaseFrame {
    Rcam84ResetBase();
}

+ (NSString *)rcam84LastJPEGNote {
    std::lock_guard<std::mutex> lk(g_rcam84_mu);
    return [NSString stringWithUTF8String:g_rcam84_note.c_str()] ?: @"";
}

+ (BOOL)exportRcam84JPEGFromLinearDNG:(NSString *)dngPath toPath:(NSString *)jpgPath {
    std::lock_guard<std::mutex> lk(g_rcam84_mu);
    g_rcam84_note.clear();
    g_rcam84_label.clear();
    NSString *lib = Rcam84LibraryPath(NO);
    const bool have_lib = lib && [NSFileManager.defaultManager fileExistsAtPath:lib];
    // "RCam 8.4 Low Light" needs the library like "RCam 8.4"; without it the FuzeFrame finishing runs and the save
    // message says why (never silently)
    const bool night_no_lib = g_jpeg_night && !have_lib;
    const bool builtin = (g_jpeg_builtin && !g_jpeg_night) || !have_lib;
    const bool night = g_jpeg_night && !builtin;
    if (dngPath.length == 0 || jpgPath.length == 0) { g_rcam84_note = "no file"; return NO; }
    const std::string dng = dngPath.UTF8String;
    if (!g_rcam84_base.valid() || (dng != g_rcam84_base_dng && dng != Rcam84ReferenceSibling(g_rcam84_base_dng))) {
        g_rcam84_note = (g_rcam84_base_dng == dng && !g_rcam84_base_why.empty()) ? g_rcam84_base_why
                                                                                 : std::string("no base frame for this shot");
        return NO;
    }
    hhsr::RcamJpegOptions opt;          // RCam's LumaDenoise / ChromaDenoise off (nr 0), quality 95, no RAISR
    if (night) {
        // RCam 8.4 Low Light finishing: RCam's own denoisers ON (nr 1), as commit 868d09e's Low Light JPEG (Google's
        // byte-identical result). Night scenes are where RCam's LumaDenoise / ChromaDenoise do most of the work.
        opt.lowlight = true;
        opt.nr_luma = 1.f;
        opt.nr_chroma = 1.f;
    }
    // EXIF: ISO / shutter of the base frame itself; for a captured burst also the capture's camera, lens and date
    // (g_capture_meta is filled only from captured frames, so it is not used for DNG input).
    opt.exif_fields.iso = (float)g_rcam84_base.meta.iso;
    opt.exif_fields.exposure_s = (float)g_rcam84_base.meta.exposure_time_s;
    const bool captured = g_rcam84_base.source.rfind("DNG ", 0) != 0;
    if (captured && !g_capture_meta_path.empty() &&
        (g_capture_meta_path == dng || Rcam84ReferenceSibling(g_capture_meta_path) == dng)) {
        const CaptureMetaCache &m = g_capture_meta;
        opt.exif_fields.make = m.make;
        opt.exif_fields.model = m.model;
        opt.exif_fields.datetime = m.datetime;
        opt.exif_fields.lens_model = m.lens_model;
        opt.exif_fields.f_number = m.f_number;
        opt.exif_fields.focal_mm = m.focal_length_mm;
    }
    std::vector<uint8_t> jpeg;
    f84::FinishStats st;
    hhsr::RcamFinishInfo finfo;
    std::string why;
    bool ok = false;
    try {
        if (builtin) {
            double ms = 0;
            ok = hhsr::ff_finish_linear_dng(g_rcam84_base, dng, opt, jpeg, &st.note, &ms, &st.out_w, &st.out_h, &why);
            st.ms_total = ms;
        } else {
            ok = hhsr::rcam_finish_linear_dng(lib.UTF8String, g_rcam84_base, dng, opt, jpeg, &st, &why, &finfo);
        }
    } catch (const std::exception &e) {
        ok = false;
        why = std::string(builtin ? "FuzeFrame finishing: " : "GCam finishing: ") + e.what();
    }
    if (!ok || jpeg.empty()) {
        g_rcam84_note = why.empty() ? std::string(builtin ? "FuzeFrame finishing failed" : "GCam finishing failed") : why;
        return NO;
    }
    NSData *d = [NSData dataWithBytes:jpeg.data() length:jpeg.size()];
    std::vector<uint8_t>().swap(jpeg);
    if (![d writeToFile:jpgPath atomically:YES]) {
        g_rcam84_note = "cannot write the JPEG";
        return NO;
    }
    char b[400];
    if (builtin) {
        std::snprintf(b, sizeof b, "FuzeFrame finishing (%dx%d, %.1f s)%s", st.out_w, st.out_h, st.ms_total / 1000.0,
                      night_no_lib ? "; GCam 8.4 Night Sight needs the Google Camera 8.4 library (Settings > JPEG Finishing)" : "");
        g_rcam84_label = night_no_lib ? "FuzeFrame finishing (GCam Night Sight needs the GCam 8.4 library)" : "FuzeFrame finishing";
    } else if (finfo.lowlight) {
        std::snprintf(b, sizeof b, "GCam 8.4 Night Sight finishing (%dx%d, %.1f s; GCam AWB R %.3f B %.3f)", st.out_w, st.out_h,
                      st.ms_total / 1000.0, (double)finfo.awb_gains[0], (double)finfo.awb_gains[3]);
        g_rcam84_label = "GCam 8.4 Night Sight finishing";
    } else if (night) {
        std::snprintf(b, sizeof b, "GCam 8.4 finishing (Night Sight's white balance could not run: %s) (%dx%d, %.1f s)",
                      finfo.night_fallback.c_str(), st.out_w, st.out_h, st.ms_total / 1000.0);
        g_rcam84_label = "GCam 8.4 finishing (Night Sight AWB unavailable: " + finfo.night_fallback + ")";
    } else {
        std::snprintf(b, sizeof b, "GCam 8.4 finishing, denoise off (%dx%d, %.1f s)", st.out_w, st.out_h, st.ms_total / 1000.0);
        g_rcam84_label = "GCam 8.4 finishing";
    }
    g_rcam84_note = b;
    return YES;
}


+ (NSDictionary<NSString *, id> *)planLowLightWithMeteringFrame:(NSDictionary<NSString *, id> *)frame
                                    gyroRadPerSec:(double)gyro
                                      minExposure:(double)minExposure
                                      maxExposure:(double)maxExposure
                                           minISO:(float)minISO
                                           maxISO:(float)maxISO
                                          focalPx:(double)focalPx
                                            astro:(BOOL)astro {
    std::lock_guard<std::mutex> lk(g_ns_mu);
    std::string why71;
    const std::string lib71 = LowLightPipeline71Lib(&why71);   // Settings > Low Light > Low Light Pipeline
    NSString *lib = Rcam84LibraryPath(NO);
    const bool have84 = lib && [NSFileManager.defaultManager fileExistsAtPath:lib];
    if (lib71.empty() && !have84)
        return @{@"ok": @NO, @"why": @"Night Sight needs the Google Camera 8.4 library (Settings > JPEG Finishing > Import)"};
    NSMutableArray *keep = [NSMutableArray array];
    hhsr::LowLightFrame nf;
    std::string why;
    if (!NightFrameFromDictionary(frame, keep, nf, why))
        return @{@"ok": @NO, @"why": [NSString stringWithFormat:@"metering frame: %s", why.c_str()]};
    hhsr::LowLightPlanRequest req;
    req.gyro_rad_s = (float)gyro;
    req.astro = astro;
    {
        std::lock_guard<std::mutex> lk2(g_aj_mu);
        if (g_aj.ready()) req.astro_max_handheld_ms = g_aj.max_handheld_ms();
    }
    hhsr::LowLightDevice dev;
    dev.min_exposure_s = minExposure;
    dev.max_exposure_s = maxExposure;
    dev.min_iso = minISO;
    dev.max_iso = maxISO;
    dev.focal_px = (float)focalPx;
    if (!lib71.empty()) {
        // RCam 7.1's planner (core/lowlight71_app.h: the 7.1 AE on this RAW frame, the gyro into 7.1's gyro table)
        hhsr::LowLight71Plan plan71;
        bool ok71 = false;
        try {
            ok71 = hhsr::lowlight71_plan_shot(lib71, nf, req, dev, plan71);
        } catch (const std::exception &e) {
            ok71 = false;
            plan71.why = std::string("planner: ") + e.what();
        }
        if (ok71) {
            g_ns_pipeline = "v71";
            NSMutableArray *frames = [NSMutableArray array];
            for (const hhsr::LowLightPlannedFrame &f : plan71.frames)
                [frames addObject:@{@"exposure": @(f.exposure_s), @"iso": @(f.iso), @"clamped": @(f.clamped)}];
            return @{@"ok": @YES,
                     @"note": [NSString stringWithUTF8String:plan71.note.c_str()] ?: @"",
                     @"tripod": @(plan71.tripod),
                     @"pipeline": @"v71",
                     @"frames": frames};
        }
        const std::string r71 = plan71.why.empty() ? std::string("the planner failed") : plan71.why;
        if (!have84) return @{@"ok": @NO, @"why": [NSString stringWithUTF8String:("GCam 7.1 planner: " + r71).c_str()] ?: @""};
        why71 = "GCam 7.1 planner failed (" + r71 + "): GCam 8.4 instead";
    }
    hhsr::RcamBaseFrame base;
    if (!hhsr::rcam_base_from_raw(nf.raw, nf.w, nf.h, nf.stride, nf.md, 1.f, 1.f, "metering frame", base, &why))
        return @{@"ok": @NO, @"why": [NSString stringWithFormat:@"metering frame: %s", why.c_str()]};
    hhsr::LowLightPlan plan;
    bool ok = false;
    try {
        ok = hhsr::lowlight84_plan_shot(lib.UTF8String, base, req, dev, plan);
    } catch (const std::exception &e) {
        ok = false;
        plan.why = std::string("planner: ") + e.what();
    }
    if (!ok)
        return @{@"ok": @NO, @"why": [NSString stringWithUTF8String:(plan.why.empty() ? "the planner failed" : plan.why.c_str())] ?: @""};
    g_ns_pipeline = "v84";
    NSMutableArray *frames = [NSMutableArray array];
    for (const hhsr::LowLightPlannedFrame &f : plan.frames)
        [frames addObject:@{@"exposure": @(f.exposure_s), @"iso": @(f.iso), @"clamped": @(f.clamped)}];
    const std::string note = why71.empty() ? plan.note : plan.note + " (" + why71 + ")";
    return @{@"ok": @YES,
             @"note": [NSString stringWithUTF8String:note.c_str()] ?: @"",
             @"tripod": @(plan.tripod),
             @"pipeline": @"v84",
             @"frames": frames};
}

+ (BOOL)processLowLightRawFrames:(NSArray<NSDictionary<NSString *, id> *> *)frames
                          dngPaths:(NSArray<NSString *> *)dngPaths
                            toPath:(NSString *)outPath
                          jpegPath:(NSString *)jpegPath
                         gridScale:(NSInteger)gridScale
                          progress:(void (^)(NSString *, float))progress
                      previewImage:(UIImage * _Nullable * _Nullable)previewOut {
    std::lock_guard<std::mutex> lk(g_ns_mu);
    DeviceNoiseSync();   // Settings > Noise Model (the DNG reader and the frame metadata look the camera up)
    g_ns_note.clear();
    g_ns_log.clear();
    if (previewOut) *previewOut = nil;
    std::vector<double> req_exposure;
    std::vector<float> req_iso;
    req_exposure.swap(g_ns_req_exposure);   // consumed by this shot
    req_iso.swap(g_ns_req_iso);
    std::string why71, log71;
    const std::string lib71 = LowLightPipeline71Lib(&why71);   // Settings > Low Light > Low Light Pipeline
    NSString *lib = Rcam84LibraryPath(NO);
    const bool have84 = lib && [NSFileManager.defaultManager fileExistsAtPath:lib];
    if (lib71.empty() && !have84) {
        g_ns_note = "Night Sight needs the Google Camera 8.4 library (Settings > JPEG Finishing > Import)";
        return NO;
    }
    NSString *alu = [[NSBundle mainBundle] pathForResource:@"mfm84_alu" ofType:@"bin"];
    if (alu.length == 0) {
        g_ns_note = "sabre84_alu.bin is missing from the app bundle";
        return NO;
    }
    if (!lib71.empty()) {
        // RCam 7.1.015's whole Low Light shot (core/lowlight71_app.h): selection, AWB, hot pixels, MFM merge on the
        // CPU (Wiener merge for < 6 frames), 7.1 finishing
        hhsr::LowLight71Options o71;
        LowLight71CommonOptions(o71, lib71, alu);
        o71.dng_path = outPath.length ? std::string(outPath.UTF8String) : std::string();
        o71.jpeg_path = jpegPath.length ? std::string(jpegPath.UTF8String) : std::string();
        LowLight71DebugOutputs(o71, outPath);   // Save Robustness Mask / Save Raw Before Resolve
        o71.software = "FuzeFrame Night Sight (GCam 7.1.015 Night Sight replica: frame selection, AWB, hot pixels, SABRE merge, finishing)";
        o71.grid_scale = gridScale >= 2 ? 2 : 1;   // the 12MP | 48MP pill: 48MP = the SABRE merge on a 2x grid
        if (o71.grid_scale > 1 && LowLight48SmoothEdges()) {
            o71.grid_kernel_width_g = 2.0f;    // Settings > Night Sight > 48MP: Smooth Edges
            o71.grid_kernel_width_rb = 3.0f;
        }
        if (o71.grid_scale > 1)
            o71.software = "FuzeFrame Night Sight 48MP (GCam 7.1.015 Night Sight replica; SABRE merge on a 2x grid with GCam's non-Android shader)";
        if (progress) {
            o71.progress = [progress](const std::string &stage, float f) {
                @autoreleasepool {
                    progress([NSString stringWithUTF8String:stage.c_str()] ?: @"", f);
                }
            };
        }
        hhsr::LowLightResult r71;
        bool ok71 = false;
        try {
            if (frames.count >= 2) {
                NSMutableArray *keep = [NSMutableArray array];
                std::vector<hhsr::LowLightFrame> nf(frames.count);
                std::string why;
                for (NSUInteger k = 0; k < frames.count; ++k)
                    if (!NightFrameFromDictionary(frames[k], keep, nf[k], why)) {
                        g_ns_note = "frame " + std::to_string(k) + ": " + why;
                        return NO;
                    }
                NightCaptureOptions71(frames[0], nf[0], o71);
                // RCam's frame validity: what was requested for each captured frame (the plan, as captured)
                if (req_exposure.size() == frames.count && req_iso.size() == frames.count) {
                    o71.requested_exposure_s = req_exposure;
                    o71.requested_iso = req_iso;
                }
                ok71 = hhsr::lowlight71_run_frames(nf, o71, r71);
            } else if (dngPaths.count >= 2) {
                std::vector<std::string> paths;
                for (NSString *p in dngPaths) paths.emplace_back(p.UTF8String);
                ok71 = hhsr::lowlight71_run_dngs(paths, o71, r71);
            } else {
                g_ns_note = "Night Sight needs at least 2 frames";
                return NO;
            }
        } catch (const std::exception &e) {
            ok71 = false;
            r71.why = std::string("GCam 7.1 Night Sight: ") + e.what();
        }
        if (ok71) {
            g_ns_pipeline = "v71";
            g_ns_log = r71.log;
            g_ns_note = r71.note;
            if (previewOut) *previewOut = UIImageFromRGB8(r71.preview, r71.PW, r71.PH);
            return YES;
        }
        const std::string r = r71.why.empty() ? std::string("unknown error") : r71.why;
        if (!have84) {
            g_ns_log = r71.log;
            g_ns_note = "GCam 7.1 Night Sight: " + r;
            return NO;
        }
        why71 = "GCam 7.1 Night Sight failed (" + r + "): GCam 8.4 instead";
        log71 = r71.log;
        if (outPath.length) [NSFileManager.defaultManager removeItemAtPath:outPath error:nil];
        if (jpegPath.length) [NSFileManager.defaultManager removeItemAtPath:jpegPath error:nil];
        RemoveLowLight71DebugOutputs(o71);
    }
    if (!have84) {
        g_ns_note = "Night Sight needs the Google Camera 8.4 library (Settings > JPEG Finishing > Import)";
        return NO;
    }
    hhsr::LowLightOptions o;
    o.lib_path = lib.UTF8String;
    o.alu_path = alu.UTF8String;
    o.dng_path = outPath.length ? std::string(outPath.UTF8String) : std::string();
    o.jpeg_path = jpegPath.length ? std::string(jpegPath.UTF8String) : std::string();
    o.software = "FuzeFrame Night Sight (GCam 8.4.167 Night Sight replica: planner, frame selection, AWB, hot pixels, SABRE)";
    o.nr_luma = o.nr_chroma = LowLightNR();
    o.align_tile = LowLightAlignTile();   // Settings > Night Sight > Alignment Tile (default 64)
    o.merge_snr_scale = LowLightMergeSNRScale();   // Settings > Night Sight > Merge Sharpness (default GCam)
    o.hot_pixels = LowLightHotPixels();            // Settings > Night Sight > Hot Pixels (default GCam)
    o.lib71_path = LowLightFinish71Lib();   // RCam 7.1 finishing (Settings > Low Light > Finishing)
    o.make_device = [](std::string *why) { return mfm84::make_metal_device(why); };
    if (progress) {
        o.progress = [progress](const std::string &stage, float f) {
            @autoreleasepool {
                progress([NSString stringWithUTF8String:stage.c_str()] ?: @"", f);
            }
        };
    }
    hhsr::LowLightResult r;
    bool ok = false;
    try {
        if (frames.count >= 2) {
            NSMutableArray *keep = [NSMutableArray array];
            std::vector<hhsr::LowLightFrame> nf(frames.count);
            std::string why;
            for (NSUInteger k = 0; k < frames.count; ++k)
                if (!NightFrameFromDictionary(frames[k], keep, nf[k], why)) {
                    g_ns_note = "frame " + std::to_string(k) + ": " + why;
                    return NO;
                }
            NightCaptureOptions(frames[0], nf[0], o);
            ok = hhsr::lowlight84_run_frames(nf, o, r);
        } else if (dngPaths.count >= 2) {
            std::vector<std::string> paths;
            for (NSString *p in dngPaths) paths.emplace_back(p.UTF8String);
            ok = hhsr::lowlight84_run_dngs(paths, o, r);
        } else {
            g_ns_note = "Night Sight needs at least 2 frames";
            return NO;
        }
    } catch (const std::exception &e) {
        ok = false;
        r.why = std::string("Night Sight: ") + e.what();
    }
    g_ns_pipeline = "v84";
    g_ns_log = (why71.empty() ? std::string() : "[pipeline] " + why71 + "\n" + log71) + r.log;
    if (!ok) {
        g_ns_note = r.why.empty() ? std::string("Night Sight failed") : r.why;
        return NO;
    }
    g_ns_note = why71.empty() ? r.note : r.note + " (" + why71 + ")";
    if (previewOut) *previewOut = UIImageFromRGB8(r.preview, r.PW, r.PH);
    return YES;
}

+ (NSString *)beginAstroWithPlannedFrames:(NSInteger)planned
                             prefixFrames:(NSInteger)prefix
                                   toPath:(NSString *)outPath
                                 jpegPath:(NSString *)jpegPath {
    std::lock_guard<std::mutex> lk(g_ns_mu);
    AstroSession &A = g_astro;
    for (NSDictionary *f in A.prefix) AstroDeleteFile(f);
    A.stream.reset();
    A = AstroSession();
    std::vector<double> req_exposure;
    std::vector<float> req_iso;
    req_exposure.swap(g_ns_req_exposure);   // consumed by this shot
    req_iso.swap(g_ns_req_iso);
    std::string why71;
    const std::string lib71 = LowLightPipeline71Lib(&why71);   // Settings > Low Light > Low Light Pipeline
    NSString *lib = Rcam84LibraryPath(NO);
    const bool have84 = lib && [NSFileManager.defaultManager fileExistsAtPath:lib];
    if (lib71.empty() && !have84)
        return @"Astrophotography needs the Google Camera 8.4 library (Settings > JPEG Finishing > Import)";
    NSString *alu = [[NSBundle mainBundle] pathForResource:@"mfm84_alu" ofType:@"bin"];
    if (alu.length == 0) return @"sabre84_alu.bin is missing from the app bundle";
    A.active = true;
    A.planned = (int)std::max<NSInteger>(2, planned);
    A.prefix_n = (int)std::max<NSInteger>(2, std::min<NSInteger>(prefix, planned));
    A.prefix = [NSMutableArray array];
    A.why71 = why71;
    if (!lib71.empty()) {
        // RCam 7.1.015's Astrophotography (core/lowlight71_app.h LowLight71Stream): the merge on Metal, frame by frame
        A.v71 = true;
        LowLight71CommonOptions(A.opt71, lib71, alu);
        A.opt71.astro = true;
        A.opt71.dng_path = outPath.length ? std::string(outPath.UTF8String) : std::string();
        A.opt71.jpeg_path = jpegPath.length ? std::string(jpegPath.UTF8String) : std::string();
        LowLight71DebugOutputs(A.opt71, outPath);   // Save Robustness Mask / Save Raw Before Resolve
        A.opt71.software = "FuzeFrame Astrophotography (GCam 7.1.015 Night Sight replica, tripod plan, streaming SABRE merge, sky)";
        if ((NSInteger)req_exposure.size() == A.planned && (NSInteger)req_iso.size() == A.planned) {
            A.opt71.requested_exposure_s = req_exposure;
            A.opt71.requested_iso = req_iso;
        }
    }
    if (!have84) return @"";   // RCam 7.1 only (no 8.4 fallback)
    A.opt.lib_path = lib.UTF8String;
    A.opt.alu_path = alu.UTF8String;
    A.opt.sky = true;   // RCam's sky processing (SegmentSky, DarkenSky, sky denoise) in the Low Light finishing
    A.opt.nr_luma = A.opt.nr_chroma = LowLightNR();
    A.opt.align_tile = LowLightAlignTile();   // Settings > Night Sight > Alignment Tile (default 64)
    A.opt.merge_snr_scale = LowLightMergeSNRScale();   // Settings > Night Sight > Merge Sharpness (default GCam)
    A.opt.hot_pixels = LowLightHotPixels();            // Settings > Night Sight > Hot Pixels (default GCam)
    A.opt.lib71_path = LowLightFinish71Lib();   // RCam 7.1 finishing (Settings > Low Light > Finishing)
    A.opt.dng_path = outPath.length ? std::string(outPath.UTF8String) : std::string();
    A.opt.jpeg_path = jpegPath.length ? std::string(jpegPath.UTF8String) : std::string();
    A.opt.software = "FuzeFrame Astrophotography (GCam 8.4.167 Night Sight replica, tripod plan, streaming SABRE merge, sky)";
    A.opt.make_device = [](std::string *why) { return mfm84::make_metal_device(why); };
    return @"";
}

+ (BOOL)astroAddFrame:(NSDictionary<NSString *, id> *)frame {
    std::lock_guard<std::mutex> lk(g_ns_mu);
    AstroSession &A = g_astro;
    if (!A.active || A.failed) { AstroDeleteFile(frame); return NO; }
    ++A.received;
    if (!A.started) {
        [A.prefix addObject:frame];
        if ((int)A.prefix.count >= A.prefix_n) return AstroStart() ? YES : NO;
        return YES;
    }
    bool ok = false;
    std::string why;
    @autoreleasepool {
        NSMutableArray *keep = [NSMutableArray array];
        hhsr::LowLightFrame nf;
        ok = NightFrameFromDictionary(frame, keep, nf, why);
        if (ok) {
            try {
                ok = A.v71 ? A.stream71->add(nf, &why) : A.stream->add(nf, &why);
            } catch (const std::exception &e) {
                ok = false;
                why = e.what();
            }
        }
        [keep removeAllObjects];
    }
    AstroDeleteFile(frame);
    if (!ok) { A.failed = true; A.why = "frame " + std::to_string(A.received) + ": " + why; }
    return ok ? YES : NO;
}

+ (NSInteger)astroFramesMerged {
    std::lock_guard<std::mutex> lk(g_ns_mu);
    if (g_astro.v71) return g_astro.stream71 ? g_astro.stream71->frames_merged() : 0;
    return g_astro.stream ? g_astro.stream->frames_merged() : 0;
}

+ (BOOL)finishAstroWithProgress:(void (^)(NSString *, float))progress previewImage:(UIImage * _Nullable * _Nullable)previewOut {
    std::lock_guard<std::mutex> lk(g_ns_mu);
    AstroSession &A = g_astro;
    g_ns_note.clear();
    g_ns_log.clear();
    if (previewOut) *previewOut = nil;
    if (!A.active) { g_ns_note = "no Astrophotography capture"; return NO; }
    if (progress)
        A.opt.progress = [progress](const std::string &stage, float f) {
            @autoreleasepool { progress([NSString stringWithUTF8String:stage.c_str()] ?: @"", f); }
        };
    bool ok = !A.failed && (A.started || AstroStart());
    if (ok) {
        try {
            ok = A.v71 ? A.stream71->finish(A.res) : A.stream->finish(A.res);
        } catch (const std::exception &e) {
            ok = false;
            A.res.why = std::string("Astrophotography: ") + e.what();
        }
        if (!ok) A.why = A.res.why;
    }
    g_ns_pipeline = A.v71 ? "v71" : "v84";
    g_ns_log = (A.why71.empty() ? std::string() : "[pipeline] " + A.why71 + "\n") + A.res.log;
    if (!ok) g_ns_note = A.why.empty() ? std::string("Astrophotography failed") : A.why;
    else {
        g_ns_note = A.res.note;
        if (previewOut) *previewOut = UIImageFromRGB8(A.res.preview, A.res.PW, A.res.PH);
    }
    for (NSDictionary *f in A.prefix) AstroDeleteFile(f);
    A.stream.reset();
    A.stream71.reset();
    A = AstroSession();
    return ok ? YES : NO;
}

+ (void)abortAstro {
    std::lock_guard<std::mutex> lk(g_ns_mu);
    for (NSDictionary *f in g_astro.prefix) AstroDeleteFile(f);
    g_astro.stream.reset();
    g_astro.stream71.reset();
    g_astro = AstroSession();
}

+ (NSDictionary<NSString *, id> *)astroViewfinderFrameAtTime:(double)seconds
                                                gyroRadPerSec:(float)gyro
                                              exposureSeconds:(double)exposure
                                                          iso:(float)iso
                                                        front:(BOOL)front
                                                         zoom:(float)zoom
                                                   lowLight:(BOOL)lowLight
                                                 astroAllowed:(BOOL)astroAllowed {
    std::lock_guard<std::mutex> lk(g_aj_mu);
    if (!AstroJavaReady(seconds)) return @{@"ready": @NO};
    hhsr::AstroJava::Frame f;
    f.t_ns = (int64_t)std::llround(seconds * 1e9);
    f.gyro_rad_s = gyro;
    f.exposure_ns = (int64_t)std::llround(exposure * 1e9);
    f.iso = (int)std::lround(iso);
    f.boost = 100;   // iOS applies no post-RAW sensitivity boost
    f.front = front;
    f.zoom = zoom;
    f.lowlight = lowLight;
    f.astro_allowed = astroAllowed;
    const hhsr::AstroJava::State st = g_aj.frame(f);
    return @{@"ready": @YES, @"tripod": @(st.tripod), @"dark": @(st.dark), @"braced": @(st.braced),
             @"tripodDetector": @(st.tripod_detector)};
}

+ (void)astroFreeze:(BOOL)frozen {
    std::lock_guard<std::mutex> lk(g_aj_mu);
    g_aj.freeze(frozen);
}

+ (void)astroResetDetectors {
    std::lock_guard<std::mutex> lk(g_aj_mu);
    g_aj.reset();
}

+ (BOOL)astroTripodFlag {
    std::lock_guard<std::mutex> lk(g_aj_mu);
    return g_aj.tripod() ? YES : NO;
}

+ (void)setLowLightRequestedExposures:(NSArray<NSNumber *> *)exposures isos:(NSArray<NSNumber *> *)isos {
    std::lock_guard<std::mutex> lk(g_ns_mu);
    g_ns_req_exposure.clear();
    g_ns_req_iso.clear();
    if (exposures.count != isos.count) return;
    for (NSUInteger k = 0; k < exposures.count; ++k) {
        g_ns_req_exposure.push_back(exposures[k].doubleValue);
        g_ns_req_iso.push_back(isos[k].floatValue);
    }
}

+ (NSString *)lowLightLastPipeline {
    std::lock_guard<std::mutex> lk(g_ns_mu);
    return [NSString stringWithUTF8String:g_ns_pipeline.c_str()] ?: @"v84";
}

+ (NSString *)lowLightLastNote {
    std::lock_guard<std::mutex> lk(g_ns_mu);
    return [NSString stringWithUTF8String:g_ns_note.c_str()] ?: @"";
}

+ (NSString *)lowLightLastLog {
    std::lock_guard<std::mutex> lk(g_ns_mu);
    return [NSString stringWithUTF8String:g_ns_log.c_str()] ?: @"";
}

+ (void)setGyroSeed:(NSArray<NSNumber *> *)seed {
    g_pending_gyro_seed.clear();
    if (seed.count == 0) return;
    g_pending_gyro_seed.reserve(seed.count);
    for (NSNumber *n in seed) g_pending_gyro_seed.push_back(n.floatValue);
}

+ (BOOL)processDNGs:(NSArray<NSString *> *)paths
             toPath:(NSString *)outPath
              scale:(float)scale
           cropZoom:(float)cropZoom
       tuningParams:(NSDictionary<NSString *, NSNumber *> *)tuning
           progress:(void (^)(NSString *, float))progress
        previewImage:(UIImage * _Nullable * _Nullable)previewOut {
    const bool want_rcam84_base = Rcam84TakeRequest();   // also frees the previous burst's base frame
    if (paths.count < 2) return NO;
    DeviceNoiseSync();   // Settings > Noise Model (core/raw_io.cpp looks the DNG's camera up)
    if (previewOut) *previewOut = nil;

    // Grey-FFT + L2 BM + merge accumulate require Metal (no CPU fallback).
    if (!metal_gpu_init()) return NO;

    std::vector<std::string> vpaths;
    vpaths.reserve(paths.count);
    for (NSString *p in paths) vpaths.emplace_back(p.UTF8String);

    Config cfg;
    cfg.scale = scale;
    cfg.input_crop_zoom = std::max(1.f, cropZoom);
    cfg.bayer_mode = true;
    cfg.bake_srgb = false;   // linear camera RGB in DNG; WB applied only for in-app preview / JPEG
    cfg.use_gpu = false;
    cfg.num_threads = 0;     // all CPU cores during active processing
    // Same as the camera path. The loader can re-read the DNG, so there is no
    // need to spill a normalized copy of every comparison frame to disk.
    //
    // This used to be left false because re-decoding a DNG (~190ms) cost more
    // than reading back a spilled .raw (~85ms). That trade is gone: comparison
    // frames are uploaded to the GPU as they are analyzed, so neither the spill
    // nor the reload happens in the normal case, and the reload is only a
    // fallback for a failed upload.
    cfg.stream_comp_raw_from_loader = true;

    ApplyTuningParams(tuning, cfg);

    ProgressFn cb = nullptr;
    if (progress) {
        cb = [progress](const std::string &stage, float f) {
            @autoreleasepool {
                progress([NSString stringWithUTF8String:stage.c_str()], f);
            }
        };
    }

    Image preview;
    int ref_index = 0;
    @autoreleasepool {
        preview = process_burst_paths_to_dng(
            vpaths, cfg, std::string(outPath.UTF8String), cb, 256, &ref_index);
    }

    if (preview.w <= 0) return NO;

    // RCam 8.4 JPEG: the merge's reference frame, read now (captured DNGs are deleted right after this call).
    if (want_rcam84_base && ref_index >= 0 && ref_index < (int)vpaths.size()) {
        hhsr::RcamBaseFrame base;
        std::string why;
        const bool ok = hhsr::rcam_base_from_dng(vpaths[(size_t)ref_index], cfg.scale, cfg.input_crop_zoom, base, &why);
        Rcam84StoreBase(base, ok, why, std::string(outPath.UTF8String));
    }

    // The capture succeeded and wrote `outPath`; let the JPEG exporter attach
    // this shot's EXIF (matched by path in BuildJpegExportOpts).
    g_capture_meta_path = outPath.UTF8String;
    if (previewOut) *previewOut = UIImageFromPreview(preview);
    return YES;
}

+ (BOOL)processRawFrames:(NSArray<NSDictionary<NSString *, id> *> *)frames
                  toPath:(NSString *)outPath
                   scale:(float)scale
                cropZoom:(float)cropZoom
            tuningParams:(NSDictionary<NSString *, NSNumber *> *)tuning
                progress:(void (^)(NSString *, float))progress
             previewImage:(UIImage * _Nullable * _Nullable)previewOut {
    const bool want_rcam84_base = Rcam84TakeRequest();   // also frees the previous burst's base frame
    if (frames.count < 2) return NO;
    if (previewOut) *previewOut = nil;

    if (!metal_gpu_init()) return NO;

    Config cfg;
    cfg.scale = scale;
    cfg.input_crop_zoom = std::max(1.f, cropZoom);
    cfg.bayer_mode = true;
    cfg.bake_srgb = false;
    cfg.use_gpu = false;
    cfg.num_threads = 0;
    cfg.stream_comp_raw_from_loader = true;
    ApplyTuningParams(tuning, cfg);
    // RCam robustness (core/rob63s): RCam's exposure normalisation divides every frame's ISO by the burst's lowest
    if (cfg.robustness_enabled && cfg.robustness_rcam_enabled) {
        double mn = 0.0;
        for (NSDictionary *frame in frames) {
            if (![frame isKindOfClass:NSDictionary.class]) { mn = 0.0; break; }
            NSDictionary *fx = EXIFMetadata(DictValue(frame, @"metadata"));
            const double iso = (double)std::lround((double)FirstNumber(FirstValueForKeys(fx, @[
                (__bridge NSString *)kCGImagePropertyExifISOSpeedRatings, @"ISOSpeedRatings"]), 0.f));
            if (!(iso > 0.0)) { mn = 0.0; break; }
            mn = mn > 0.0 ? std::min(mn, iso) : iso;
        }
        cfg.rcam_rob_min_iso = mn;
    }

    ProgressFn cb = nullptr;
    if (progress) {
        cb = [progress](const std::string &stage, float f) {
            @autoreleasepool {
                progress([NSString stringWithUTF8String:stage.c_str()], f);
            }
        };
    }

    NSArray<NSDictionary<NSString *, id> *> *heldFrames = frames;
    RawFrameLoaderFn loader =
        [heldFrames](int index, Config& work, bool is_reference, int crop_h, int crop_w) {
            if (index < 0 || index >= (int)heldFrames.count) return Image();
            NSDictionary *frame = heldFrames[(NSUInteger)index];
            if (![frame isKindOfClass:NSDictionary.class]) return Image();
            return DecodeRawFrameDictionary(frame, work, is_reference, crop_h, crop_w,
                                            index);
        };

    Image preview;
    int ref_index = 0;
    @autoreleasepool {
        preview = process_burst_loader_to_dng(
            (int)frames.count, loader, cfg, std::string(outPath.UTF8String), cb, 256, &ref_index);
    }

    if (preview.w <= 0) return NO;

    // RCam 8.4 JPEG: the merge's reference frame from its pixel buffer + capture metadata, copied now (the
    // .raw16 files are deleted right after this call).
    if (want_rcam84_base) {
        NSDictionary *refFrame = (ref_index >= 0 && ref_index < (int)frames.count) ? frames[(NSUInteger)ref_index] : nil;
        if ([refFrame isKindOfClass:NSDictionary.class]) {
            Rcam84KeepBaseFromFrame(refFrame, ref_index, cfg.scale, cfg.input_crop_zoom, std::string(outPath.UTF8String));
        } else {
            hhsr::RcamBaseFrame none;
            Rcam84StoreBase(none, false, "the reference frame is missing", std::string(outPath.UTF8String));
        }
    }

    // The capture succeeded and wrote `outPath`; let the JPEG exporter attach
    // this shot's EXIF (matched by path in BuildJpegExportOpts).
    g_capture_meta_path = outPath.UTF8String;
    if (previewOut) *previewOut = UIImageFromPreview(preview);
    return YES;
}

+ (void)prewarmFFTWidth:(NSInteger)width height:(NSInteger)height {
    hhsr::mps_fft_prewarm((int)height, (int)width);
}

+ (void)prewarmGPU {
    // metal_gpu_init builds the device, the library and ~62 MTLComputePipelineState
    // objects behind a std::once_flag. The first thing to call it was
    // processRawFrames:, i.e. after the shutter had already been pressed.
    (void)hhsr::metal_gpu_init();
    // RCam robustness: the fast 6.3 kernels' run-time Metal compile (once per process), off the shutter path
    rob63s::prewarm(true);
}

// Properties for CGImageDestinationAddImage: the compression quality, plus --
// when dngPath is the just-finished capture (g_capture_meta_path) -- Make/Model/
// ISO/shutter/aperture/focal length/lens/date, so the JPEG carries the same
// metadata the DNG does. No match (e.g. an imported/older file) just means no
// camera metadata on the JPEG; quality is always set.
static NSDictionary* BuildJpegExportOpts(NSString* dngPath, float quality) {
    NSMutableDictionary* opts = [NSMutableDictionary dictionaryWithObject:@(quality)
        forKey:(__bridge NSString*)kCGImageDestinationLossyCompressionQuality];
    if (!dngPath || g_capture_meta_path.empty() ||
        g_capture_meta_path != std::string(dngPath.UTF8String))
        return opts;
    const CaptureMetaCache& m = g_capture_meta;
    NSMutableDictionary* tiff = [NSMutableDictionary dictionary];
    if (!m.make.empty())  tiff[(__bridge NSString*)kCGImagePropertyTIFFMake]  = @(m.make.c_str());
    if (!m.model.empty()) tiff[(__bridge NSString*)kCGImagePropertyTIFFModel] = @(m.model.c_str());
    if (!m.datetime.empty()) tiff[(__bridge NSString*)kCGImagePropertyTIFFDateTime] = @(m.datetime.c_str());
    if (tiff.count) opts[(__bridge NSString*)kCGImagePropertyTIFFDictionary] = tiff;

    NSMutableDictionary* exif = [NSMutableDictionary dictionary];
    if (m.iso > 0.f)              exif[(__bridge NSString*)kCGImagePropertyExifISOSpeedRatings] = @[@(m.iso)];
    if (m.exposure_seconds > 0.f) exif[(__bridge NSString*)kCGImagePropertyExifExposureTime]   = @(m.exposure_seconds);
    if (m.f_number > 0.f)         exif[(__bridge NSString*)kCGImagePropertyExifFNumber]         = @(m.f_number);
    if (m.focal_length_mm > 0.f)  exif[(__bridge NSString*)kCGImagePropertyExifFocalLength]     = @(m.focal_length_mm);
    if (!m.lens_model.empty())    exif[(__bridge NSString*)kCGImagePropertyExifLensModel]       = @(m.lens_model.c_str());
    if (!m.datetime.empty())      exif[(__bridge NSString*)kCGImagePropertyExifDateTimeOriginal] = @(m.datetime.c_str());
    if (exif.count) opts[(__bridge NSString*)kCGImagePropertyExifDictionary] = exif;
    return opts;
}

+ (BOOL)exportJPEGFromLinearDNG:(NSString *)dngPath toPath:(NSString *)jpgPath {
    if (dngPath.length == 0 || jpgPath.length == 0) return NO;

    std::vector<uint16_t> rgb;
    int W = 0, H = 0;
    float wb[3] = {1.f, 1.f, 1.f};
    float m[9] = {1,0,0, 0,1,0, 0,0,1};
    bool has_color = false;
    if (!load_linear_dng_rgb16_color(std::string(dngPath.UTF8String), rgb, W, H, wb, m, has_color) ||
        W <= 0 || H <= 0)
        return NO;

    std::vector<uint8_t> srgb;
    if (g_jpeg_match_14) {
        // Python-1.4 parity: whole-image postprocess (WB -> matrix -> clip ->
        // unsharp r=3/a=1.5 -> clip -> sRGB), no tone-map / preset LUT. Pass the
        // stored WB gains straight through so render_match_python14 applies them
        // by multiply-then-hard-clip exactly like 1.4 -- do NOT run
        // ReapplyWhiteBalanceIfStored, whose soft highlight roll-off is an app
        // addition 1.4 has no equivalent of and would break the 1:1 match.
        hhsr::render_match_python14(rgb.data(), W, H, wb, m, has_color,
                                    /*unsharp_radius*/ 3.f, /*unsharp_amount*/ 1.5f,
                                    /*do_srgb*/ true, srgb);
        rgb.clear();
        rgb.shrink_to_fit();
    } else {
    ReapplyWhiteBalanceIfStored(rgb, W, H, wb);
    // One analysis pass over the whole image before any pixel is rendered: the
    // ISP needs a global view for automatic exposure and the local gain map.
    // Before isp_analyse, so the automatic exposure and the local gain map are
    // derived from the cleaned image rather than from the noise.
    if (g_isp.enabled)
        hhsr::isp_denoise_chroma(rgb.data(), W, H, g_isp);
    hhsr::IspState isp;
    const bool use_isp = g_isp.enabled &&
                         hhsr::isp_analyse(rgb.data(), W, H, has_color ? m : nullptr, g_isp, isp);

    // Row-parallel: 48MP through a scalar loop on one core was the difference
    // between a JPEG appearing at once and taking seconds. Rows are independent
    // -- the gain map is read-only by now -- so this needs no synchronisation.
    // RGB, not RGBA. The alpha byte was 255 everywhere and JPEG has no use for
    // it, so at 48MP it cost 48MB of allocation and a quarter of the store
    // traffic for nothing.
    srgb.resize((size_t)W * (size_t)H * 3);
    hhsr::parallel_rows(H, 0, [&](int y) {
        const size_t row = (size_t)y * (size_t)W;
        for (int x = 0; x < W; ++x) {
            const size_t i = row + (size_t)x;
            float r = rgb[i * 3 + 0] * (1.f / 65535.f);
            float g = rgb[i * 3 + 1] * (1.f / 65535.f);
            float b = rgb[i * 3 + 2] * (1.f / 65535.f);
            float sr, sg, sb;
            if (use_isp)
                hhsr::isp_render(isp, r, g, b, x, y, sr, sg, sb);
            else
                render_linear_dng_pixel(r, g, b, wb, m, has_color, sr, sg, sb);
            // Luminance-preserving gamut map + clamp: desaturate out-of-gamut
            // highlights toward white (no pink cast) and guarantee [0,1] before
            // the cast, which would otherwise wrap an over-range channel.
            finalize_display_rgb(sr, sg, sb);
            srgb[i * 3 + 0] = (uint8_t)std::lround(sr * 255.f);
            srgb[i * 3 + 1] = (uint8_t)std::lround(sg * 255.f);
            srgb[i * 3 + 2] = (uint8_t)std::lround(sb * 255.f);
        }
    });
    rgb.clear();
    rgb.shrink_to_fit();
    }

    CGColorSpaceRef cs = CGColorSpaceCreateWithName(kCGColorSpaceSRGB);
    if (!cs) cs = CGColorSpaceCreateDeviceRGB();
    if (!cs) return NO;
    NSData* data = [NSData dataWithBytes:srgb.data() length:srgb.size()];
    srgb.clear();
    srgb.shrink_to_fit();

    CGDataProviderRef provider = CGDataProviderCreateWithCFData((__bridge CFDataRef)data);
    CGImageRef cgOut = CGImageCreate(
        W, H, 8, 24, W * 3, cs,
        kCGBitmapByteOrderDefault | kCGImageAlphaNone,
        provider, NULL, false, kCGRenderingIntentDefault);
    CGDataProviderRelease(provider);
    CGColorSpaceRelease(cs);
    if (!cgOut) return NO;

    NSURL* url = [NSURL fileURLWithPath:jpgPath];
    CGImageDestinationRef dest = CGImageDestinationCreateWithURL(
        (__bridge CFURLRef)url, CFSTR("public.jpeg"), 1, NULL);
    if (!dest) {
        CGImageRelease(cgOut);
        return NO;
    }
    // 0.92 keeps 4:4:4 chroma and produced ~15MB at 48MP. Measured against that
    // output, 0.82 lands at 46% of the size for 2.8 LSB RMS -- ImageIO drops to
    // 4:2:0 below ~0.90, which is where most of the saving comes from, and
    // chroma subsampling is not visible on a photograph at this resolution.
    NSDictionary* opts = BuildJpegExportOpts(dngPath, 0.82f);
    CGImageDestinationAddImage(dest, cgOut, (__bridge CFDictionaryRef)opts);
    BOOL ok = CGImageDestinationFinalize(dest);
    CFRelease(dest);
    CGImageRelease(cgOut);
    return ok;
}

// Frees the vector a data provider was given ownership of, below.
static void ReleaseRGB8Backing(void* info, const void* /*data*/, size_t /*size*/) {
    delete static_cast<std::vector<uint8_t>*>(info);
}

// Wrap interleaved 8-bit sRGB in a CGImage. The caller owns the returned ref.
//
// The pixels are MOVED in, not copied: at 48MP this buffer is 145MB, and handing
// CoreGraphics a copy would hold 290MB for as long as both were alive, on a
// pipeline whose whole margin to jetsam is about 300MB. The vector goes onto the
// heap and the data provider owns it from there -- CGImageCreate retains the
// provider, and the callback above frees the vector when the image is released.
static CGImageRef CGImageFromRGB8(std::vector<uint8_t>&& rgb, int W, int H) {
    if (W <= 0 || H <= 0 || rgb.size() < (size_t)W * (size_t)H * 3u) return NULL;
    CGColorSpaceRef cs = CGColorSpaceCreateWithName(kCGColorSpaceSRGB);
    if (!cs) cs = CGColorSpaceCreateDeviceRGB();
    if (!cs) return NULL;
    auto* owned = new std::vector<uint8_t>(std::move(rgb));
    CGDataProviderRef provider = CGDataProviderCreateWithData(
        owned, owned->data(), owned->size(), ReleaseRGB8Backing);
    if (!provider) {
        delete owned;
        CGColorSpaceRelease(cs);
        return NULL;
    }
    CGImageRef cg = CGImageCreate(W, H, 8, 24, (size_t)W * 3u, cs,
                                  kCGBitmapByteOrderDefault | kCGImageAlphaNone,
                                  provider, NULL, false, kCGRenderingIntentDefault);
    CGDataProviderRelease(provider);
    CGColorSpaceRelease(cs);
    return cg;
}

+ (BOOL)exportHDRJPEGFromLinearDNG:(NSString *)dngPath toPath:(NSString *)jpgPath {
    if (dngPath.length == 0 || jpgPath.length == 0) return NO;

    std::vector<uint8_t> srgb;
    int W = 0, H = 0, orientation = 1;
    if (!hhsr::finish_hdr_from_dng(std::string(dngPath.UTF8String), g_hdr,
                                   srgb, W, H, orientation))
        return NO;

    CGImageRef cgOut = CGImageFromRGB8(std::move(srgb), W, H);
    if (!cgOut) return NO;

    NSURL* url = [NSURL fileURLWithPath:jpgPath];
    CGImageDestinationRef dest = CGImageDestinationCreateWithURL(
        (__bridge CFURLRef)url, CFSTR("public.jpeg"), 1, NULL);
    if (!dest) {
        CGImageRelease(cgOut);
        return NO;
    }
    // 0.99. All of 0.92 upward keep 4:4:4 -- ImageIO only drops to 4:2:0 below
    // ~0.90 -- so this is purely the quantization tables, which is exactly where
    // a super-resolution merge shows its losses: ringing around the
    // high-contrast edges the merge exists to recover. Measured on three real
    // 1024x1024 crops of a 48MP render, 4:4:4, against the project's own q98
    // reference:
    //
    //   0.92  220 KB/Mpx  10.5MB  43.6 dB   <- was here
    //   0.97  441 KB/Mpx  21.0MB  46.8 dB
    //   0.98  517 KB/Mpx  24.6MB  49.9 dB
    //   0.99  626 KB/Mpx  29.8MB  54.0 dB   <- now here
    //   1.00  762 KB/Mpx  36.3MB  57.1 dB
    //
    // 0.99 is ~3x the bytes of 0.92 for +10.4 dB, and lands above the reference
    // render's own 26.9MB. 1.00 is the only step left after it and buys 3.1 dB
    // for another 6.5MB, so this is the last point where the file is still
    // paying for visible quality rather than for the noise floor.
    NSMutableDictionary* opts =
        [BuildJpegExportOpts(dngPath, 0.99f) mutableCopy];
    // Carry the DNG's orientation. Without it a portrait capture (tag 6 on this
    // sensor) exports as a landscape JPEG lying on its side -- the pixels are
    // right and only the tag is missing.
    if (orientation >= 1 && orientation <= 8) {
        opts[(__bridge NSString*)kCGImagePropertyOrientation] = @(orientation);
        NSMutableDictionary* tiff =
            [(opts[(__bridge NSString*)kCGImagePropertyTIFFDictionary] ?: @{}) mutableCopy];
        tiff[(__bridge NSString*)kCGImagePropertyTIFFOrientation] = @(orientation);
        opts[(__bridge NSString*)kCGImagePropertyTIFFDictionary] = tiff;
    }
    CGImageDestinationAddImage(dest, cgOut, (__bridge CFDictionaryRef)opts);
    BOOL ok = CGImageDestinationFinalize(dest);
    CFRelease(dest);
    CGImageRelease(cgOut);
    return ok;
}

+ (UIImage *)embedJPEGPreviewInDNG:(NSString *)dngPath maxSide:(NSInteger)maxSide {
    if (dngPath.length == 0) return nil;
    if (maxSide < 256) maxSide = 256;

    // The SAME render as the JPG export, downscaled.
    //
    // This is the preview Photos shows for a DNG-only asset (ImageIO cannot
    // decode a LinearRaw IFD0 itself), so it is what a DNG shot looks like in the
    // library. It used to be the older render_isp / python-1.4 path, which meant
    // one shot previewed with one look while a JPG shot of the same scene showed
    // another. Now the app thumbnail, the Photos preview and a JPG export of the
    // same capture all come from finish_hdr and agree.
    std::vector<uint8_t> full;
    int W = 0, H = 0, orientation = 1;
    if (!hhsr::finish_hdr_from_dng(std::string(dngPath.UTF8String), g_hdr,
                                   full, W, H, orientation) ||
        W <= 0 || H <= 0)
        return nil;
    // The preview carries no orientation of its own: the DNG's IFD0 Orientation
    // governs how a reader presents it, and tagging the SubIFD as well would
    // rotate it twice.
    (void)orientation;

    const int long_side = std::max(W, H);
    const float scale = (long_side > (int)maxSide)
        ? ((float)maxSide / (float)long_side) : 1.f;
    const int ow = std::max(1, (int)std::lround(W * scale));
    const int oh = std::max(1, (int)std::lround(H * scale));

    std::vector<uint8_t> srgb;
    if (ow == W && oh == H) {
        srgb = std::move(full);
    } else {
        // Box average, not point sampling. The old code took the nearest source
        // pixel, and at 48MP into a 4096 preview that discards three pixels in
        // four -- which aliases fine detail into moire in exactly the small image
        // this produces. Averaging the footprint costs one pass and no memory
        // beyond the destination.
        srgb.resize((size_t)ow * (size_t)oh * 3u);
        hhsr::parallel_rows(oh, 0, [&](int y) {
            const int y0 = (int)((double)y * H / (double)oh);
            const int y1 = std::min(H, std::max(y0 + 1,
                                    (int)((double)(y + 1) * H / (double)oh)));
            for (int x = 0; x < ow; ++x) {
                const int x0 = (int)((double)x * W / (double)ow);
                const int x1 = std::min(W, std::max(x0 + 1,
                                        (int)((double)(x + 1) * W / (double)ow)));
                uint32_t acc[3] = {0u, 0u, 0u};
                uint32_t n = 0u;
                for (int sy = y0; sy < y1; ++sy) {
                    const uint8_t* row = full.data() + (size_t)sy * (size_t)W * 3u;
                    for (int sx = x0; sx < x1; ++sx) {
                        acc[0] += row[(size_t)sx * 3u + 0];
                        acc[1] += row[(size_t)sx * 3u + 1];
                        acc[2] += row[(size_t)sx * 3u + 2];
                        ++n;
                    }
                }
                const size_t o = ((size_t)y * (size_t)ow + (size_t)x) * 3u;
                if (n) {
                    srgb[o + 0] = (uint8_t)((acc[0] + n / 2u) / n);
                    srgb[o + 1] = (uint8_t)((acc[1] + n / 2u) / n);
                    srgb[o + 2] = (uint8_t)((acc[2] + n / 2u) / n);
                }
            }
        });
        // The full-resolution render is 145MB at 48MP and nothing below reads it.
        full.clear();
        full.shrink_to_fit();
    }

    CGImageRef cgOut = CGImageFromRGB8(std::move(srgb), ow, oh);
    if (!cgOut) return nil;

    NSMutableData* jpegData = [NSMutableData data];
    CGImageDestinationRef dest = CGImageDestinationCreateWithData(
        (__bridge CFMutableDataRef)jpegData, CFSTR("public.jpeg"), 1, NULL);
    if (!dest) {
        CGImageRelease(cgOut);
        return nil;
    }
    // Embedded DNG preview: a thumbnail source, so it can be leaner still.
    NSDictionary* opts = BuildJpegExportOpts(dngPath, 0.80f);
    CGImageDestinationAddImage(dest, cgOut, (__bridge CFDictionaryRef)opts);
    BOOL enc_ok = CGImageDestinationFinalize(dest);
    CFRelease(dest);
    // What the app shows in-app, and the same bytes Photos will show.
    UIImage* img = [UIImage imageWithCGImage:cgOut];
    CGImageRelease(cgOut);
    if (!enc_ok || jpegData.length < 4) return nil;

    const bool embedded = embed_dng_jpeg_preview(std::string(dngPath.UTF8String),
                                                 (const uint8_t*)jpegData.bytes,
                                                 (size_t)jpegData.length, ow, oh);
    return embedded ? img : nil;
}

@end
