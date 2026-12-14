#import "SRBridge.h"
#import <UIKit/UIKit.h>
#import <ImageIO/ImageIO.h>
#import <CoreGraphics/CoreGraphics.h>

#include <algorithm>
#include <string>
#include <vector>
#include <cmath>
#include <cstring>
#include <cstdio>

#include "core/types.h"
#include "core/pipeline.h"
#include "core/metal_gpu.h"
#include "core/mps_fft.h"
#include "core/preset_lut.h"
#include "core/render_isp.h"
#include "core/finish_hdr.h"
#include "core/dng_writer.h"
#include "core/parallel.h"
#include "core/raw_io.h"
#include "core/hdrplus/hdrplus.h"
#include "core/rcam84/fz84_finish.h"
#include "core/rcam84/mfm/mfm84_libimport.h"
#include "core/rob63s/rob63s.h"
#include "core/night/night_plan.h"
#include "core/devnoise.h"
#include "core/learned_rob.h"
#include "core/learned_rob_coreml.h"
#include "core/zip_extract.h"
#include <mutex>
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

// HDR+ mode tone-map knobs (core/hdrplus finish). Distinct from g_hdr, which is
// the normal pipeline's finish_hdr. Defaults match the HDR+ CLI, but the app
// overrides them from the "HDR Look" settings with lower values suited to a
// normally-exposed burst (HDR+'s defaults assume an under-exposed one).
static float g_hdrplus_gain = 0.69f;
static float g_hdrplus_compression = 2.4f;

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

// HDR+ finished render, stashed by the HDR capture path so the JPEG export and
// the DNG Photos-preview can reuse it (the merged output is a Bayer DNG, which
// finish_hdr_from_dng cannot decode — the HDR+ finish IS the render here).
static std::vector<uint8_t> g_hdr_rgb;     // sRGB8 interleaved, g_hdr_w*g_hdr_h*3
static int g_hdr_w = 0, g_hdr_h = 0, g_hdr_orientation = 1;
static std::string g_hdr_path;             // the DNG path this render belongs to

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

// Application Support/<name>/ (created on request). The user's imports live there, excluded from backup, never
// bundled.
static NSURL *AppSupportSubdir(NSString *name, BOOL create_dir) {
    NSURL *dir = [[NSFileManager.defaultManager URLsForDirectory:NSApplicationSupportDirectory inDomains:NSUserDomainMask]
                     .firstObject URLByAppendingPathComponent:name isDirectory:YES];
    if (!dir) return nil;
    if (create_dir) [NSFileManager.defaultManager createDirectoryAtURL:dir withIntermediateDirectories:YES attributes:nil error:nil];
    return dir;
}

// Settings > Calibrated Noise Model (core/devnoise.h): the user's device noise table (text), copied to
// Application Support/devnoise/device_noise.txt.
static NSString *DeviceNoisePath(BOOL create_dir) {
    NSURL *dir = AppSupportSubdir(@"devnoise", create_dir);
    return dir ? [dir URLByAppendingPathComponent:@"device_noise.txt"].path : nil;
}

static std::mutex g_devnoise_mu;
static bool g_devnoise_tried = false;

// Load the imported table once (again after an import); the switch = the setting.
static void DeviceNoiseSync(bool on) {
    {
        std::lock_guard<std::mutex> lk(g_devnoise_mu);
        if (!g_devnoise_tried) {
            g_devnoise_tried = true;
            NSString *p = DeviceNoisePath(NO);
            if (p && [NSFileManager.defaultManager fileExistsAtPath:p]) hhsr::devnoise::load(p.UTF8String);
        }
    }
    hhsr::devnoise::set_enabled(on);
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

// Settings > Learned Robustness (core/learned_rob.h): the user's compiled Core ML model, kept at
// Application Support/learned_robustness/model.mlmodelc.
static NSString *LearnedModelPath(BOOL create_dir) {
    NSURL *dir = AppSupportSubdir(@"learned_robustness", create_dir);
    return dir ? [dir URLByAppendingPathComponent:@"model.mlmodelc" isDirectory:YES].path : nil;
}

static std::mutex g_learned_mu;
static bool g_learned_tried = false;
static std::string g_learned_status = "not imported";

// Load the imported model once (again after an import) and register it as the runner. Without it the burst fails
// with the reason set here.
static void LearnedRobSyncLocked() {
    if (g_learned_tried) return;
    g_learned_tried = true;
    NSString *p = LearnedModelPath(NO);
    BOOL is_dir = NO;
    if (!p || ![NSFileManager.defaultManager fileExistsAtPath:p isDirectory:&is_dir] || !is_dir) {
        learned_rob::coreml_uninstall();
        g_learned_status = "not imported";
        learned_rob::set_unavailable_reason("no learned model imported (Settings > Learned Robustness)");
        return;
    }
    std::string why;
    if (learned_rob::coreml_install(p.UTF8String, &why)) {
        g_learned_status = "installed";
    } else {
        g_learned_status = "cannot load (" + why + ")";
        learned_rob::set_unavailable_reason("the imported learned model cannot be loaded: " + why);
    }
}
static void LearnedRobSync() {
    std::lock_guard<std::mutex> lk(g_learned_mu);
    LearnedRobSyncLocked();
}

static void ApplyTuningParams(NSDictionary<NSString *, NSNumber *> *tuning, Config& cfg) {
    if (tuning[@"hdr_mode"]) cfg.hdr_mode = tuning[@"hdr_mode"].boolValue;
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
    if (tuning[@"hdrplus_gain"])          g_hdrplus_gain          = tuning[@"hdrplus_gain"].floatValue;
    if (tuning[@"hdrplus_compression"])   g_hdrplus_compression   = tuning[@"hdrplus_compression"].floatValue;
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
    if (tuning[@"gcam_structure_match"]) cfg.rcam_structure_match = tuning[@"gcam_structure_match"].boolValue;
    if (tuning[@"ref_demosaic_hard"]) cfg.ref_demosaic_hard = tuning[@"ref_demosaic_hard"].boolValue;
    if (tuning[@"blur_drop_enabled"]) cfg.blur_drop_enabled = tuning[@"blur_drop_enabled"].boolValue;
    if (tuning[@"gcam_unblocker_enabled"]) cfg.rcam_unblocker_enabled = tuning[@"gcam_unblocker_enabled"].boolValue;
    // RCam MFM robustness (core/rob63s = RCam 6.3.017 MFM's robustness passes): its GPU-model tables
    {
        NSString *alu = [[NSBundle mainBundle] pathForResource:@"mfm63_alu" ofType:@"bin"];
        if (alu) cfg.rcam_rob63_alu_path = alu.UTF8String;
    }
    if (tuning[@"gcam63_unblocker"]) cfg.rcam63_unblocker = tuning[@"gcam63_unblocker"].boolValue;
    if (tuning[@"gcam63_rob_exact"]) cfg.rcam63_rob_exact = tuning[@"gcam63_rob_exact"].boolValue;
    if (tuning[@"gcam63_rob_cpu"]) cfg.rcam63_rob_cpu = tuning[@"gcam63_rob_cpu"].boolValue;
    // Biquadratic Sampling: the robustness samples |texel| with the 3 x 3 biquadratic instead of the bicubic
    if (tuning[@"rcam_biquadratic"]) cfg.rcam_biquadratic_enabled = tuning[@"rcam_biquadratic"].boolValue;
    // No Noise Model: the 6.3 rejection allows nothing for noise (the guide and the SNR keep the noise model)
    if (tuning[@"rcam63_rob_noise_blind"]) cfg.rcam63_rob_noise_blind = tuning[@"rcam63_rob_noise_blind"].boolValue;
    // Base Frame Selection / Drop Blurry Frames (core/rcam63_frame_select.h): RCam 6.3's reference choice and
    // blurry-frame release before the merge
    if (tuning[@"rcam63_base_select"]) cfg.rcam63_base_select_enabled = tuning[@"rcam63_base_select"].boolValue;
    if (tuning[@"rcam63_blur_drop"]) cfg.rcam63_blur_drop_enabled = tuning[@"rcam63_blur_drop"].boolValue;
    if (tuning[@"rcam63_rough_index"]) cfg.rcam63_rough_index = tuning[@"rcam63_rough_index"].intValue;
    // Calibrated Noise Model (core/devnoise.h): the imported device noise table replaces the frames' NoiseProfile
    if (tuning[@"device_noise_model"]) DeviceNoiseSync(tuning[@"device_noise_model"].boolValue);
    // Learned Robustness (core/learned_rob.h): the imported learned model's weight replaces the 6.3 mask per frame
    if (tuning[@"learned_rob"]) cfg.learned_rob_enabled = tuning[@"learned_rob"].boolValue;
    if (cfg.learned_rob_enabled) LearnedRobSync();
    // Robustness Values (Settings > Robustness Values): "rcam63_rob_<name>" (hhsr::RobValues)
    for (int i = 0; i < hhsr::RobValues::kCount; ++i) {
        NSNumber *v63 = tuning[[@"rcam63_rob_" stringByAppendingString:@(hhsr::RobValues::name(i))]];
        if ([v63 isKindOfClass:NSNumber.class]) cfg.rcam63_rob.at(i) = v63.floatValue;
    }
    // RCam 6.3 Alignment (exact): RCam 6.3.017 MFM's own aligner (core/rcam63/align) feeds the RCam robustness + merge
    if (tuning[@"gcam63_align"]) cfg.rcam63_align_enabled = tuning[@"gcam63_align"].boolValue;
    if (tuning[@"gcam63_align_tile"]) {
        const int t = tuning[@"gcam63_align_tile"].intValue;
        cfg.rcam63_align_tile = (t == 16 || t == 32 || t == 64) ? t : 0;
    }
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

// ----------------------------------------------------------------------------------------------------------------------
// MFM profile: this branch runs the burst algorithm of commit 81860f1 (FuzeFrame, branch fuzeframe-c78-rcam-options)
// in place of the Wronski et al. pipeline, with these settings fixed: Per-frame Grid Offset ON, RCam MFM Robustness
// (exact) ON (core/rob63s: RCam 6.3.017 MFM's robustness passes as the native fast Metal kernels), Unblocker ON (RCam
// 6.3's), Exact GPU Rounding OFF, RCam 6.3 Alignment (exact) ON. Every other algorithm value is 81860f1's app default
// (its TuningParams, through the same ApplyTuningParams mapping). Applied after the app's own tuning, so it overrides the
// algorithm keys; the JPG look, DNG options and debug saves (Save Robustness Mask) stay the app's. 12 MP = 1x, 48 MP = 2x.
static NSDictionary<NSString *, NSNumber *> *MfmProfile() {
    static NSDictionary<NSString *, NSNumber *> *d = @{
        @"affine_flow_enabled": @NO,
        @"align_ambiguous_fallback_enabled": @NO,
        @"align_grid_offset_enabled": @YES,   // fixed setting
        @"align_match_14": @NO,
        @"alignment_grey_fft": @YES,
        @"alignment_tile_size": @(16),
        @"bm_subpixel_enabled": @NO,
        @"coarsest_search_radius_delta": @(0),
        @"coarsest_search_radius_fixed4": @NO,
        @"cref_enabled": @NO,
        @"debug_noise_model_disabled": @NO,
        @"decimate_dense_align_enabled": @NO,
        @"dense_flow_enabled": @NO,
        @"edge_misalign_edge_snr": @(4.0f),
        @"edge_misalign_enabled": @NO,
        @"edge_misalign_ghost_z": @(3.0f),
        @"edge_misalign_min_conf": @(0.0f),
        @"edge_misalign_radius": @(3),
        @"edge_misalign_shift_z": @(2.0f),
        @"exposure_match_enabled": @YES,
        @"fb_conf_along_edges": @NO,
        @"fb_conf_enabled": @NO,
        @"fb_conf_full": @NO,
        @"fb_conf_subdiv": @(4),
        @"fb_conf_tau_px": @(0.75f),
        @"fb_consensus_enabled": @NO,
        @"fb_consensus_tau_px": @(0.75f),
        @"feat_metric_refine_enabled": @NO,
        @"flow_consensus_enabled": @NO,
        @"flow_consensus_reject_px": @(3.0f),
        @"flow_fb_alpha": @(0.05f),
        @"flow_fb_beta": @(1.0f),
        @"flow_fb_consistency_enabled": @NO,
        @"flow_regularize_aperture_ratio": @(0.15f),
        @"flow_reject_1d_ambiguity_ratio": @(1.1f),
        @"flow_upsample_candidates": @YES,
        @"frame_discard_enabled": @NO,
        @"frame_discard_min_fraction": @(0.25f),
        @"frame_drop_enabled": @NO,
        @"frame_drop_max_bad_pct": @(0.0f),
        @"frame_drop_min_frames": @(2),
        @"frame_drop_radius": @(9),
        @"frame_drop_tile_score": @(0.7f),
        @"gcam_boost": @(8.0f),
        @"gcam_cov_scale": @(1.0f),
        @"gcam_dilate_soft": @(1.0f),
        @"gcam_filter_var_scale": @(1.0f),
        @"gcam_green_k": @(0.0f),
        @"gcam_irr_gate": @(0.5f),
        @"gcam_mult": @(1.0f),
        @"gcam_sabre_bilinear_upscale": @NO,
        @"gcam_sabre_boost": @(6.0f),
        @"gcam_sabre_boost_var_mult": @(25.0f),
        @"gcam_sabre_clip_point": @(1.0f),
        @"gcam_sabre_dilate_2x": @NO,
        @"gcam_sabre_dilate_deadzone": @(0.2f),
        @"gcam_sabre_dilate_div": @(2.0f),
        @"gcam_sabre_flow_bilinear": @NO,
        @"gcam_sabre_gpu": @YES,
        @"gcam_sabre_gpu_guide": @YES,
        @"gcam_sabre_green_factor": @(3.0f),
        @"gcam_sabre_k_green": @(0.211665f),
        @"gcam_sabre_k_rgb": @(0.0898866f),
        @"gcam_sabre_kernel": @NO,
        @"gcam_sabre_merge_res": @NO,
        @"gcam_sabre_min5x5": @NO,
        @"gcam_sabre_min_window": @(5),
        @"gcam_sabre_motion_thresh": @(0.00019236641f),
        @"gcam_sabre_mult_green": @(0.35f),
        @"gcam_sabre_mult_rgb": @(0.07f),
        @"gcam_sabre_noise_model": @NO,
        @"gcam_sabre_raw_res": @YES,
        @"gcam_sabre_rejection_only": @NO,
        @"gcam_sabre_rob_noise": @(0.0f),
        @"gcam_structure_match": @NO,
        @"gcam_structure_min_window": @(3),
        @"gcam_structure_noise_k": @(1.0f),
        @"gcam_structure_tau_angle": @(0.35f),
        @"gcam_structure_tau_strength": @(0.7f),
        @"gcam_tex_gate": @(1.5f),
        @"gcam_thresh": @(0.5f),
        @"gcam_unblocker_enabled": @NO,
        @"gcam_unblocker_offset": @(0.15f),
        @"gcam_unblocker_scale": @(8.0f),
        @"gcam63_align": @YES,   // fixed setting
        @"gcam63_rob_cpu": @NO,
        @"gcam63_rob_exact": @NO,   // fixed setting
        @"gcam63_unblocker": @YES,   // fixed setting
        @"global_homography_enabled": @NO,
        @"global_prealignment_choose_reference": @NO,
        @"global_prealignment_enabled": @NO,
        @"global_prealignment_max_shift": @(24),
        @"global_prealignment_rotation_range_deg": @(0.0f),
        @"global_prealignment_rotation_step_deg": @(0.25f),
        @"guide_color_matrix": @NO,
        @"guide_curve": @(0),
        @"guide_white_balance": @NO,
        @"gyro_prealign_enabled": @NO,
        @"halftile_refine_enabled": @NO,
        @"halftile_refine_target_ts": @(0),
        @"hf_artifact_removal_enabled": @NO,
        @"hf_min_texture_snr": @(4.0f),
        @"hf_variance_loss_threshold": @(0.75f),
        @"hfnn_enabled": @NO,
        @"hfnn_gate": @(0.35f),
        @"hfnn_strictness": @(0.0f),
        @"isa_prealign_enabled": @NO,
        @"isa_prealign_refine_dim": @(384),
        @"isa_prealign_rot_range_deg": @(3.0f),
        @"k_denoise": @(1.0f),
        @"k_detail": @(0.17f),
        @"k_shrink": @(1.0f),
        @"k_stretch": @(3.0f),
        @"kernel_selection_linear": @YES,
        @"kernel_tensor16": @YES,
        @"lk_every_level_enabled": @NO,
        @"mann_enabled": @NO,
        @"mann_gate": @(1.0f),
        @"mann_strictness": @(0.0f),
        @"merge_arch": @(1),
        @"merge_robustness_bilinear": @NO,
        @"motion_geom_noise_floor_mult": @(1.5f),
        @"motion_geom_reject_enabled": @NO,
        @"motion_geom_reject_threshold": @(0.0045f),
        @"motion_geom_reject_threshold_relative": @(0.04f),
        @"motion_geom_relative": @NO,
        @"r_Mt": @(0.8f),
        @"r_s1": @(2.0f),
        @"r_s2": @(12.0f),
        @"r_t": @(0.12f),
        @"real_rgb_guide": @NO,
        @"blur_drop_enabled": @NO,
        @"ref_demosaic_fallback": @NO,
        @"ref_demosaic_hard": @NO,
        @"ref_demosaic_share_hi": @(0.9f),
        @"ref_demosaic_share_lo": @(0.5f),
        @"rob_mask_nn_enabled": @NO,
        @"robust_nn_accept_above": @(0.9f),
        @"robust_nn_enabled": @NO,
        @"robust_nn_reject_below": @(0.2f),
        @"robust_nn_v15_enabled": @NO,
        @"robustness_bicubic_guide": @NO,
        @"robustness_enabled": @YES,   // fixed setting
        @"robustness_gcam_enabled": @YES,   // fixed setting
        @"robustness_guide_res_bilinear": @NO,
        @"robustness_per_channel": @NO,
        @"robustness_perceptual_sqrt": @NO,
        @"robustness_raw_resolution_enabled": @NO,
        @"robustness_refine_deadzone": @(0.05f),
        @"robustness_refine_max_reduction": @(1.0f),
        @"robustness_refine_nn_enabled": @NO,
        @"snr_auto_tune": @NO,
        @"use_neural_robustness": @NO,
    };
    return d;
}
static void ApplyMfmProfile(Config& cfg) { ApplyTuningParams(MfmProfile(), cfg); }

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

static void FillReferenceMetadataFromRawFrame(NSDictionary *frame, Config& cfg) {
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
    // Settings > Calibrated Noise Model: this phone's calibrated model at the capture ISO replaces the NoiseProfile
    // (cfg.cfa set above); off / no table / camera not in the table: unchanged
    hhsr::apply_device_noise(cfg, DeviceNoiseCamera(cfg.camera_model), cfg.capture_lens_model, cfg.capture_iso);

    std::vector<double> color;
    CollectNumbers(FirstValueForKeys(dng, @[@"ColorMatrix1", @"ColorMatrix2"]), color);
    if (color.size() >= 9) {
        cfg.has_color_matrix = true;
        for (int i = 0; i < 9; ++i) cfg.color_matrix[i] = (float)color[(size_t)i];
    }
}

// RCam 6.3 frame selection's view of a capture dictionary (core/rcam63_frame_select.h): the sensor values in place
// (no copy; the NSData is retained by the view), cropped to the window the merge decodes (input_crop_zoom), the
// frame's own black / white / CFA / NoiseProfile, EXIF exposure and ISO, and its capture time ("timestamp",
// seconds, AVCapturePhoto.timestamp). False when any of them is missing.
static bool RawViewFromFrameDictionary(NSDictionary *frame, const Config& base_cfg, double min_iso,
                                       hhsr::fs63::RawFrame& f) {
    if (![frame isKindOfClass:NSDictionary.class]) return false;
    NSNumber *tsn = frame[@"timestamp"];
    if (![tsn isKindOfClass:NSNumber.class] || !std::isfinite(tsn.doubleValue)) return false;
    NSData *data = frame[@"data"];
    if (![data isKindOfClass:NSData.class]) {
        NSString *path = frame[@"path"];
        if ([path isKindOfClass:NSString.class])
            data = [NSData dataWithContentsOfFile:path options:NSDataReadingMappedIfSafe error:nil];
    }
    NSNumber *wn = frame[@"width"], *hn = frame[@"height"], *bn = frame[@"bytesPerRow"];
    if (![data isKindOfClass:NSData.class] || ![wn isKindOfClass:NSNumber.class] ||
        ![hn isKindOfClass:NSNumber.class] || ![bn isKindOfClass:NSNumber.class])
        return false;
    const int w = wn.intValue, h = hn.intValue, bpr = bn.intValue;
    if (w <= 0 || h <= 0 || bpr < w * 2 || (bpr & 1) || ((uintptr_t)data.bytes & 1u) ||
        data.length < (NSUInteger)((size_t)bpr * (size_t)h))
        return false;
    // the crop DecodeRawFrameDictionary takes for input_crop_zoom (centred, even extents and origin)
    int y0 = 0, x0 = 0, oh = h, ow = w;
    if (base_cfg.input_crop_zoom > 1.f) {
        const float z = base_cfg.input_crop_zoom;
        const int ch = (int)((float)h / z + 1e-4f) & ~1;
        const int cw = (int)((float)w / z + 1e-4f) & ~1;
        if (ch > 0 && cw > 0) {
            y0 = ((h - ch) / 2) & ~1;
            x0 = ((w - cw) / 2) & ~1;
            oh = ch;
            ow = cw;
        }
    }
    Config c = base_cfg;
    FillReferenceMetadataFromRawFrame(frame, c);
    NSDictionary *fx = EXIFMetadata(DictValue(frame, @"metadata"));
    std::vector<double> ev;
    CollectNumbers(FirstValueForKeys(fx, @[(__bridge NSString *)kCGImagePropertyExifExposureTime, @"ExposureTime"]), ev);
    const double shutter = (!ev.empty() && std::isfinite(ev[0]) && ev[0] > 0.0) ? ev[0] : 0.0;
    const double iso = (double)std::lround((double)FirstNumber(FirstValueForKeys(fx, @[
        (__bridge NSString *)kCGImagePropertyExifISOSpeedRatings, @"ISOSpeedRatings"]), 0.f));
    CFTypeRef held = CFBridgingRetain(data);
    f.keep = std::shared_ptr<const void>(data.bytes, [held](const void *) { CFRelease(held); });
    f.dn = (const uint16_t *)((const uint8_t *)data.bytes + (size_t)y0 * (size_t)bpr + (size_t)x0 * 2u);
    f.w = ow;
    f.h = oh;
    f.stride = (size_t)bpr / 2u;
    hhsr::fs63::fill_meta(f, c, shutter, iso, min_iso);
    f.ts_ns = (int64_t)std::llround(tsn.doubleValue * 1e9);
    return true;
}

// The burst's lowest EXIF ISO (RCam's exposure normalisation), 0 if a frame has none.
static double BurstMinIso(NSArray<NSDictionary<NSString *, id> *> *frames) {
    double mn = 0.0;
    for (NSDictionary *frame in frames) {
        if (![frame isKindOfClass:NSDictionary.class]) return 0.0;
        NSDictionary *fx = EXIFMetadata(DictValue(frame, @"metadata"));
        const double iso = (double)std::lround((double)FirstNumber(FirstValueForKeys(fx, @[
            (__bridge NSString *)kCGImagePropertyExifISOSpeedRatings, @"ISOSpeedRatings"]), 0.f));
        if (!(iso > 0.0)) return 0.0;
        mn = mn > 0.0 ? std::min(mn, iso) : iso;
    }
    return mn;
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

// ---------------------------------------------------------------------------
// HDR+ capture path (core/hdrplus). Routed here when cfg.hdr_mode is set. Reads
// the raw u16 Bayer frames straight from the capture dictionaries (NOT the
// normalized float the MFSR path uses — HDR+ does its own black/white/WB in
// finish), merges + finishes, writes the merged Bayer DNG, and stashes the
// finished sRGB render for the JPEG export / Photos preview. Returns a small
// sRGB preview Image (empty on failure).

// ColorMatrix1 (XYZ->cam) -> camera->sRGB for WHITE-BALANCED input, transposed
// into HDR+ ccm layout (out_c = sum_r ccm[r*3+c] * in_r). Mirrors finish_hdr's
// build_render_matrix with total_gain = the WB gains HDR+ applies.
static bool BuildHdrCcm(const Config& cfg, float wb_r, float wb_b, float ccm[9]) {
    // identity fallback
    for (int i = 0; i < 9; ++i) ccm[i] = (i % 4 == 0) ? 1.f : 0.f;
    if (!cfg.has_color_matrix) return true;
    const float* m = cfg.color_matrix;             // XYZ -> camera
    // invert 3x3
    const float a=m[0],b=m[1],c=m[2],d=m[3],e=m[4],f=m[5],g=m[6],h=m[7],i=m[8];
    const float det = a*(e*i-f*h) - b*(d*i-f*g) + c*(d*h-e*g);
    if (!(std::fabs(det) > 1e-9f) || !std::isfinite(det)) return true;
    const float s = 1.f/det;
    float cam2xyz[9] = {
        (e*i-f*h)*s, (c*h-b*i)*s, (b*f-c*e)*s,
        (f*g-d*i)*s, (a*i-c*g)*s, (c*d-a*f)*s,
        (d*h-e*g)*s, (b*g-a*h)*s, (a*e-b*d)*s };
    static const float kXyzToSrgb[9] = {
         3.2404542f,-1.5371385f,-0.4985314f,
        -0.9692660f, 1.8760108f, 0.0415560f,
         0.0556434f,-0.2040259f, 1.0572252f };
    float M[9];
    for (int r = 0; r < 3; ++r)
        for (int col = 0; col < 3; ++col)
            M[r*3+col] = kXyzToSrgb[r*3+0]*cam2xyz[0*3+col] +
                         kXyzToSrgb[r*3+1]*cam2xyz[1*3+col] +
                         kXyzToSrgb[r*3+2]*cam2xyz[2*3+col];
    // Divide out the WB gains per input channel so the matrix expects WB'd input.
    const float gain[3] = {wb_r, 1.f, wb_b};
    for (int col = 0; col < 3; ++col) {
        if (!(std::fabs(gain[col]) > 1e-6f) || !std::isfinite(gain[col])) return true;
        for (int r = 0; r < 3; ++r) M[r*3+col] /= gain[col];
    }
    // Normalise rows to sum 1 (neutral -> neutral).
    for (int r = 0; r < 3; ++r) {
        float sum = M[r*3+0]+M[r*3+1]+M[r*3+2];
        if (!(std::fabs(sum) > 1e-6f) || !std::isfinite(sum)) return true;
        for (int col = 0; col < 3; ++col) M[r*3+col] /= sum;
    }
    // HDR+ ccm is the transpose: ccm[in*3+out] = M[out*3+in].
    for (int in = 0; in < 3; ++in)
        for (int out = 0; out < 3; ++out) ccm[in*3+out] = M[out*3+in];
    return true;
}

static int MapCfaToHdrPlus(const CFA& cfa) {
    const uint8_t a=cfa.p[0][0],b=cfa.p[0][1],c=cfa.p[1][0],d=cfa.p[1][1];
    if (a==0&&b==1&&c==1&&d==2) return hhsr::hdrplus::CFA_RGGB;
    if (a==1&&b==0&&c==2&&d==1) return hhsr::hdrplus::CFA_GRBG;
    if (a==2&&b==1&&c==1&&d==0) return hhsr::hdrplus::CFA_BGGR;
    if (a==1&&b==2&&c==0&&d==1) return hhsr::hdrplus::CFA_GBRG;
    return hhsr::hdrplus::CFA_RGGB;
}

// Pull one frame dictionary's raw u16 Bayer into a contiguous OW*OH buffer,
// de-padding rows and applying the centred, even-aligned crop. Returns false if
// the frame's dimensions don't match the reference.
static bool GatherRawU16(NSDictionary* frame, int w0, int h0,
                         int ox0, int oy0, int OW, int OH,
                         std::vector<uint16_t>& out) {
    NSData* data = frame[@"data"];
    if (![data isKindOfClass:NSData.class]) {
        NSString* path = frame[@"path"];
        if ([path isKindOfClass:NSString.class])
            data = [NSData dataWithContentsOfFile:path options:NSDataReadingMappedIfSafe error:nil];
    }
    NSNumber* wn=frame[@"width"]; NSNumber* hn=frame[@"height"]; NSNumber* bn=frame[@"bytesPerRow"];
    if (![data isKindOfClass:NSData.class] || ![wn isKindOfClass:NSNumber.class] ||
        ![hn isKindOfClass:NSNumber.class] || ![bn isKindOfClass:NSNumber.class]) return false;
    if (wn.intValue != w0 || hn.intValue != h0) return false;
    const int bpr = bn.intValue;
    if (bpr < w0*2 || data.length < (NSUInteger)((size_t)bpr*h0)) return false;
    const uint8_t* base = (const uint8_t*)data.bytes;
    out.assign((size_t)OW*OH, 0);
    for (int y = 0; y < OH; ++y)
        std::memcpy(&out[(size_t)y*OW],
                    base + (size_t)(oy0+y)*bpr + (size_t)ox0*2,
                    (size_t)OW*2);
    return true;
}

// Bilinear CFA demosaic of a raw Bayer frame into finish_hdr's input domain:
// camera-native linear RGB16, black-subtracted and white-normalized to
// [0,65535], PRE white balance -- exactly what the Wronski LinearRaw DNG stores
// and finish_hdr renders. Lets the HDR+ merge go through the same DNG->JPEG
// finish as the Wronski path. The same-colour 3x3 average IS the bilinear
// Bayer reconstruction (G at an R/B site averages its 4 orthogonal G neighbours;
// R at a B site its 4 diagonal R neighbours; etc.).
static void DemosaicHdrBayerToLinearRGB16(const uint16_t* bayer, int W, int H,
                                          const Config& cfg,
                                          std::vector<uint16_t>& out_rgb16) {
    out_rgb16.assign((size_t)W * H * 3u, 0);
    float black[3], denom[3];
    for (int c = 0; c < 3; ++c) {
        black[c] = cfg.has_black_levels ? cfg.black_levels[c] : 0.f;
        float d = (float)cfg.white_level - black[c];
        denom[c] = (d > 1.f && std::isfinite(d)) ? d
                   : ((cfg.white_level > 0.f) ? (float)cfg.white_level : 65535.f);
    }
    const uint8_t cfa00 = cfg.cfa.p[0][0], cfa01 = cfg.cfa.p[0][1],
                  cfa10 = cfg.cfa.p[1][0], cfa11 = cfg.cfa.p[1][1];
    auto colorAt = [=](int y, int x) -> int {
        return (int)((y & 1) ? ((x & 1) ? cfa11 : cfa10)
                             : ((x & 1) ? cfa01 : cfa00));
    };
    hhsr::parallel_rows(H, 0, [&](int y) {
        auto px = [&](int yy, int xx) -> float {
            if (xx < 0) xx = 0; else if (xx >= W) xx = W - 1;
            if (yy < 0) yy = 0; else if (yy >= H) yy = H - 1;
            return (float)bayer[(size_t)yy * W + xx];
        };
        for (int x = 0; x < W; ++x) {
            float ch[3];
            for (int tc = 0; tc < 3; ++tc) {
                if (colorAt(y, x) == tc) { ch[tc] = px(y, x); continue; }
                float sum = 0.f; int n = 0;
                for (int dy = -1; dy <= 1; ++dy)
                    for (int dx = -1; dx <= 1; ++dx) {
                        if (dx == 0 && dy == 0) continue;
                        if (colorAt(y + dy, x + dx) == tc) { sum += px(y + dy, x + dx); ++n; }
                    }
                ch[tc] = n > 0 ? sum / (float)n : px(y, x);
            }
            size_t o = ((size_t)y * W + x) * 3u;
            for (int c = 0; c < 3; ++c) {
                float v = (ch[c] - black[c]) / denom[c] * 65535.f;
                long iv = std::lround(v);
                if (iv < 0) iv = 0; else if (iv > 65535) iv = 65535;
                out_rgb16[o + c] = (uint16_t)iv;
            }
        }
    });
}

// Shared HDR+ merge tail: build Params from cfg, run the HDR+ pipeline on the
// given raw-u16 Bayer frames, write the merged Bayer DNG, render the JPEG/preview
// through the Wronski finish (finish_hdr), stash it, and return a small sRGB
// preview. Used by both the capture path (RunHdrPlusFromRawFrames) and the import
// path (RunHdrPlusFromDNGPaths), so the two produce identical output.
static Image FinishHdrPlusMerge(const std::vector<const uint16_t*>& ptrs,
                                int OW, int OH, Config& cfg,
                                const std::string& outPath) {
    if (ptrs.size() < 2 || OW < 32 || OH < 32) return Image();

    hhsr::hdrplus::Params p;
    float black4[4];
    for (int i = 0; i < 2; ++i)
        for (int j = 0; j < 2; ++j) {
            int c = std::max(0, std::min(2, (int)cfg.cfa.p[i][j]));
            black4[i*2+j] = cfg.has_black_levels ? cfg.black_levels[c] : 0.f;
        }
    float bp_min = std::min(std::min(black4[0],black4[1]), std::min(black4[2],black4[3]));
    p.black_point = (uint16_t)std::max(0L, std::lround(bp_min));
    p.white_point = (uint16_t)std::max(1L, std::lround((double)cfg.white_level));
    const float wb_g = (cfg.white_balance[1] > 1e-6f) ? cfg.white_balance[1] : 1.f;
    const float wb_r = cfg.white_balance[0] / wb_g;
    const float wb_b = cfg.white_balance[2] / wb_g;
    p.wb_r = (std::isfinite(wb_r) && wb_r > 0.f) ? wb_r : 1.f;
    p.wb_g0 = 1.f; p.wb_g1 = 1.f;
    p.wb_b = (std::isfinite(wb_b) && wb_b > 0.f) ? wb_b : 1.f;
    p.cfa_pattern = MapCfaToHdrPlus(cfg.cfa);
    BuildHdrCcm(cfg, p.wb_r, p.wb_b, p.ccm);
    // Tone-map gain / compression from the "HDR Look" settings. HDR+'s CLI
    // defaults (1.1 / 3.8) assume an under-exposed burst and render a normally
    // exposed one too bright, so the app ships lower values; guard the ranges.
    if (std::isfinite(g_hdrplus_gain) && g_hdrplus_gain > 0.f)
        p.gain = std::min(4.f, g_hdrplus_gain);
    if (std::isfinite(g_hdrplus_compression) && g_hdrplus_compression >= 1.f)
        p.compression = std::min(6.f, g_hdrplus_compression);

    std::vector<uint16_t> merged;
    std::vector<uint8_t> finished;
    if (!hhsr::hdrplus::process(ptrs, OW, OH, p, merged, finished)) return Image();

    // Write the merged Bayer DNG (native scale, original CFA).
    uint8_t cfa4[4] = { cfg.cfa.p[0][0], cfg.cfa.p[0][1], cfg.cfa.p[1][0], cfg.cfa.p[1][1] };
    float neutral[3];
    for (int c = 0; c < 3; ++c) {
        float wbx = cfg.white_balance[c];
        neutral[c] = (wbx > 1e-6f && std::isfinite(wbx)) ? (1.f / wbx) : 1.f;
    }
    const float* cm = cfg.has_color_matrix ? cfg.color_matrix : nullptr;
    hhsr::write_bayer_dng(outPath, merged.data(), OW, OH, cfa4, black4,
                          (float)cfg.white_level, neutral, cm,
                          cfg.orientation, cfg.camera_make,
                          cfg.camera_model.empty() ? std::string("HandheldSR-HDR") : cfg.camera_model);

    // Render the JPEG/preview through the SAME finish as the Wronski DNG->JPEG
    // path (finish_hdr / the "JPG Look" settings) rather than HDR+'s own
    // exposure-fusion tone-map, so the two match. Demosaic the merged Bayer into
    // finish_hdr's camera-native linear domain and build the colour info the way
    // the Wronski DNG read would (camera-native pre-WB samples; renderer applies
    // WB + ColorMatrix1). Falls back to HDR+'s own render if finish_hdr fails.
    std::vector<uint16_t> lin;
    DemosaicHdrBayerToLinearRGB16(merged.data(), OW, OH, cfg, lin);
    hhsr::LinearDngColorInfo info;
    info.has_as_shot_neutral = true;
    info.has_wb = true;
    for (int c = 0; c < 3; ++c) {
        float wbx = cfg.white_balance[c];
        info.as_shot_neutral[c] = (wbx > 1e-6f && std::isfinite(wbx)) ? (1.f / wbx) : 1.f;
        info.wb[c] = (wbx > 1e-6f && std::isfinite(wbx)) ? wbx : 1.f;
    }
    if (cfg.has_color_matrix) {
        info.has_color_matrix = true;
        for (int i = 0; i < 9; ++i) info.color_matrix[i] = cfg.color_matrix[i];
    }
    if (cfg.has_cam_to_srgb) {
        info.has_cam_to_srgb = true;
        for (int i = 0; i < 9; ++i) info.cam_to_srgb[i] = cfg.cam_to_srgb[i];
    }
    info.orientation = cfg.orientation;

    std::vector<uint8_t> jpg_rgb;
    if (hhsr::finish_hdr_from_linear_rgb16(lin, OW, OH, info, g_hdr, jpg_rgb) &&
        jpg_rgb.size() == (size_t)OW * (size_t)OH * 3u) {
        g_hdr_rgb = std::move(jpg_rgb);
    } else {
        g_hdr_rgb = std::move(finished);   // fall back to HDR+'s own finish
    }
    g_hdr_w = OW; g_hdr_h = OH; g_hdr_orientation = cfg.orientation;
    g_hdr_path = outPath;

    // Downscaled sRGB preview (longest side <= 256).
    const int longest = std::max(OW, OH);
    int step = std::max(1, (longest + 255) / 256);
    const int pw = std::max(1, OW / step), ph = std::max(1, OH / step);
    Image preview(ph, pw, 3);
    for (int y = 0; y < ph; ++y)
        for (int x = 0; x < pw; ++x) {
            const size_t so = ((size_t)(y*step) * OW + (size_t)(x*step)) * 3;
            preview.at(y, x, 0) = g_hdr_rgb[so + 0] / 255.f;
            preview.at(y, x, 1) = g_hdr_rgb[so + 1] / 255.f;
            preview.at(y, x, 2) = g_hdr_rgb[so + 2] / 255.f;
        }
    return preview;
}

static Image RunHdrPlusFromRawFrames(NSArray<NSDictionary<NSString *, id> *> *frames,
                                     Config& cfg, const std::string& outPath) {
    if (frames.count < 2) return Image();
    NSDictionary* ref = frames[0];
    if (![ref isKindOfClass:NSDictionary.class]) return Image();
    FillReferenceMetadataFromRawFrame(ref, cfg);

    NSNumber* wn=ref[@"width"]; NSNumber* hn=ref[@"height"];
    if (![wn isKindOfClass:NSNumber.class] || ![hn isKindOfClass:NSNumber.class]) return Image();
    const int w0 = wn.intValue, h0 = hn.intValue;
    if (w0 < 32 || h0 < 32) return Image();

    // Centred, even-aligned crop (zoom), matching DecodeRawFrameDictionary.
    int OW = w0, OH = h0, ox0 = 0, oy0 = 0;
    if (cfg.input_crop_zoom > 1.f) {
        const float z = cfg.input_crop_zoom;
        const int cw = (int)((float)w0 / z + 1e-4f) & ~1;
        const int ch = (int)((float)h0 / z + 1e-4f) & ~1;
        if (cw > 0 && ch > 0) { ox0=((w0-cw)/2)&~1; oy0=((h0-ch)/2)&~1; OW=cw; OH=ch; }
    }

    std::vector<std::vector<uint16_t>> bufs;
    bufs.reserve(frames.count);
    std::vector<const uint16_t*> ptrs;
    for (NSUInteger n = 0; n < frames.count; ++n) {
        if (![frames[n] isKindOfClass:NSDictionary.class]) continue;
        std::vector<uint16_t> b;
        if (!GatherRawU16(frames[n], w0, h0, ox0, oy0, OW, OH, b)) {
            if (n == 0) return Image();   // reference must decode
            continue;                     // skip an odd comp frame
        }
        bufs.push_back(std::move(b));
        ptrs.push_back(bufs.back().data());
    }
    if (ptrs.size() < 2) return Image();
    return FinishHdrPlusMerge(ptrs, OW, OH, cfg, outPath);
}

// HDR+ import path: decode the picked DNGs to raw u16 Bayer and run the HDR+
// merge. Routed here from processDNGs when cfg.hdr_mode is set. Reuses the
// tested MFSR loader (load_raw_burst, which also fills cfg from the reference)
// and inverts its per-site normalization -- v = (raw-black)/(white-black) *
// wb[c]/wb[1] -- to recover the sensor u16 the HDR+ pipeline expects.
static Image RunHdrPlusFromDNGPaths(const std::vector<std::string>& paths,
                                    Config& cfg, const std::string& outPath) {
    if (paths.size() < 2) return Image();
    std::vector<Image> imgs = hhsr::load_raw_burst(paths, cfg);
    if (imgs.size() < 2) return Image();
    const int OW = imgs[0].w, OH = imgs[0].h;
    if (OW < 32 || OH < 32) return Image();

    float site_black[2][2], site_denom[2][2], site_wb[2][2];
    const float wb_g = (cfg.white_balance[1] > 1e-6f) ? cfg.white_balance[1] : 1.f;
    for (int i = 0; i < 2; ++i)
        for (int j = 0; j < 2; ++j) {
            int c = std::max(0, std::min(2, (int)cfg.cfa.p[i][j]));
            float bl = cfg.has_black_levels ? cfg.black_levels[c] : 0.f;
            float denom = (float)cfg.white_level - bl;
            if (!(denom > 0.f) || !std::isfinite(denom) || !std::isfinite(bl)) {
                bl = 0.f;
                denom = (cfg.white_level > 0.f) ? (float)cfg.white_level : 65535.f;
            }
            float g = cfg.white_balance[c] / wb_g;
            if (!(g > 0.f) || !std::isfinite(g)) g = 1.f;
            site_black[i][j] = bl; site_denom[i][j] = denom; site_wb[i][j] = g;
        }

    std::vector<std::vector<uint16_t>> bufs;
    bufs.reserve(imgs.size());
    std::vector<const uint16_t*> ptrs;
    for (const Image& im : imgs) {
        if (im.w != OW || im.h != OH || im.c < 1) continue;
        std::vector<uint16_t> b((size_t)OW * OH);
        hhsr::parallel_rows(OH, 0, [&](int y) {
            const int fi = y & 1;
            for (int x = 0; x < OW; ++x) {
                const int fj = x & 1;
                float norm = im.at(y, x);
                float raw = norm / site_wb[fi][fj] * site_denom[fi][fj] + site_black[fi][fj];
                long iv = std::lround(raw);
                if (iv < 0) iv = 0; else if (iv > 65535) iv = 65535;
                b[(size_t)y * OW + x] = (uint16_t)iv;
            }
        });
        bufs.push_back(std::move(b));
        ptrs.push_back(bufs.back().data());
    }
    if (ptrs.size() < 2) return Image();
    return FinishHdrPlusMerge(ptrs, OW, OH, cfg, outPath);
}

// ---------------------------------------------------------------- RCam 8.4 finishing for JPEG output
// (core/rcam84/fz84_finish: the RCam 8.4.167 finishing reproduction the FuzeFrame MFM replica uses). Runs right
// after a successful merge when the tuning says JPEG ("rcam84_finish_jpeg"), while the reference frame (DNG or
// captured raw) still exists, and writes <out stem>.rcam84.jpg next to the merged DNG; the app's JPEG export uses
// that file. g_rcam84_finish_note: why it did not run when it was asked to (empty otherwise).
static std::string g_rcam84_finish_note;

static NSString *Rcam84LibraryPath(BOOL create_dir) {
    NSURL *dir = [[NSFileManager.defaultManager URLsForDirectory:NSApplicationSupportDirectory inDomains:NSUserDomainMask]
                     .firstObject URLByAppendingPathComponent:@"gcam84" isDirectory:YES];
    if (!dir) return nil;
    if (create_dir) [NSFileManager.defaultManager createDirectoryAtURL:dir withIntermediateDirectories:YES attributes:nil error:nil];
    return [dir URLByAppendingPathComponent:@"libgcastartup.so"].path;
}

static std::string Rcam84JpegPathFor(const std::string &dng) {
    std::string p = dng;
    const std::string suf = ".dng";
    if (p.size() >= suf.size() && p.compare(p.size() - suf.size(), suf.size(), suf) == 0) p.resize(p.size() - suf.size());
    return p + ".gcam84.jpg";
}

// The merge's reference (frame 0) from a captured raw frame dictionary: tight u16 Bayer + its DNG / EXIF metadata.
static bool Rcam84BaseFrameFromDictionary(NSDictionary *frame, fz84::BaseFrame &b, std::string *why) {
    if (![frame isKindOfClass:NSDictionary.class]) { *why = "the reference frame is missing"; return false; }
    NSData *data = frame[@"data"];
    if (![data isKindOfClass:NSData.class]) {
        NSString *path = frame[@"path"];
        if ([path isKindOfClass:NSString.class])
            data = [NSData dataWithContentsOfFile:path options:NSDataReadingMappedIfSafe error:nil];
    }
    NSNumber *wn = frame[@"width"], *hn = frame[@"height"], *bn = frame[@"bytesPerRow"];
    if (![data isKindOfClass:NSData.class] || ![wn isKindOfClass:NSNumber.class] || ![hn isKindOfClass:NSNumber.class] ||
        ![bn isKindOfClass:NSNumber.class]) { *why = "the reference frame's raw buffer is missing"; return false; }
    const int w = wn.intValue, h = hn.intValue;
    const size_t bpr = (size_t)bn.unsignedIntegerValue;
    if (w <= 0 || h <= 0 || bpr < (size_t)w * 2 || data.length < bpr * (size_t)h) { *why = "the reference frame's raw buffer is too small"; return false; }
    b.w = w; b.h = h;
    b.raw.resize((size_t)w * h);
    const uint8_t *src = (const uint8_t *)data.bytes;
    for (int y = 0; y < h; ++y) std::memcpy(&b.raw[(size_t)y * w], src + (size_t)y * bpr, (size_t)w * 2);
    NSArray *cfa = frame[@"cfa"];
    if ([cfa isKindOfClass:NSArray.class] && cfa.count >= 4)
        for (int i = 0; i < 4; ++i) b.cfa[i] = std::max(0, std::min(2, [cfa[(NSUInteger)i] intValue]));
    NSDictionary *md = DictValue(frame, @"metadata");
    NSDictionary *dng = DNGMetadata(md);
    NSDictionary *exif = EXIFMetadata(md);
    std::vector<double> n, np, bl, wl, cm, v;
    CollectNumbers(FirstValueForKeys(dng, @[@"AsShotNeutral"]), n);
    CollectNumbers(FirstValueForKeys(dng, @[@"NoiseProfile"]), np);
    CollectNumbers(FirstValueForKeys(dng, @[@"BlackLevel"]), bl);
    CollectNumbers(FirstValueForKeys(dng, @[@"WhiteLevel"]), wl);
    CollectNumbers(FirstValueForKeys(dng, @[@"ColorMatrix2", @"ColorMatrix1"]), cm);
    if (n.size() < 3 || np.size() < 2 || cm.size() < 9) {
        *why = "the capture metadata lacks AsShotNeutral / NoiseProfile / ColorMatrix";
        return false;
    }
    for (int c = 0; c < 3; ++c) b.neutral[c] = n[(size_t)c];
    b.noise_s = np[0];
    b.noise_o = np[1];
    for (int i = 0; i < 9; ++i) b.color_matrix[i] = cm[(size_t)i];
    for (int s = 0; s < 4; ++s) b.black[s] = bl.empty() ? 0.f : (float)bl[bl.size() >= 4 ? (size_t)s : 0];
    const double white = wl.empty() ? 4095.0 : wl[0];
    b.white = (white > 0.0 && std::isfinite(white)) ? (int)std::lround(white) : 4095;
    CollectNumbers(FirstValueForKeys(exif, @[(__bridge NSString *)kCGImagePropertyExifExposureTime, @"ExposureTime"]), v);
    b.exposure_s = v.empty() ? 0.0 : v[0];
    v.clear();
    CollectNumbers(FirstValueForKeys(exif, @[(__bridge NSString *)kCGImagePropertyExifISOSpeedRatings, @"ISOSpeedRatings"]), v);
    b.iso = v.empty() ? 0 : (int)std::lround(v[0]);
    return true;
}

// base_dng: the reference DNG (DNG input) or empty (base_frame: the captured reference)
static void RunRcam84Finishing(NSDictionary<NSString *, NSNumber *> *tuning, const std::string &out_dng,
                               const std::string &base_dng, NSDictionary *base_frame) {
    g_rcam84_finish_note.clear();
    const std::string jp = Rcam84JpegPathFor(out_dng);
    std::remove(jp.c_str());
    if (!tuning || ![tuning[@"gcam84_finish_jpeg"] boolValue]) return;
    const bool night = tuning[@"gcam84_nightsight"] ? [tuning[@"gcam84_nightsight"] boolValue] : true;
    NSString *lib = Rcam84LibraryPath(NO);
    if (!lib || ![NSFileManager.defaultManager fileExistsAtPath:lib]) {
        g_rcam84_finish_note = "the RCam 8.4 library is not imported (Settings > RCam 8.4 finishing)";
        return;
    }
    std::string why;
    fz84::BaseFrame bf;
    const fz84::BaseFrame *bp = nullptr;
    if (base_dng.empty()) {
        if (!Rcam84BaseFrameFromDictionary(base_frame, bf, &why)) { g_rcam84_finish_note = why; return; }
        bp = &bf;
    }
    fz84::Result r;
    bool ok = false;
    @autoreleasepool {
        ok = fz84::finish_merged_dng(out_dng, base_dng, bp, lib.UTF8String, night, 0, "FuzeFrame (e9b2a6e merge)", r, &why);
    }
    if (!ok) { g_rcam84_finish_note = why.empty() ? std::string("RCam 8.4 finishing failed") : why; return; }
    FILE *f = std::fopen(jp.c_str(), "wb");
    const bool wrote = f && std::fwrite(r.jpeg.data(), 1, r.jpeg.size(), f) == r.jpeg.size();
    if (f) std::fclose(f);
    if (!wrote) { std::remove(jp.c_str()); g_rcam84_finish_note = "could not write the RCam 8.4 JPEG"; }
}

@implementation SRBridge

+ (NSString *)importRcam84LibraryFromPath:(NSString *)path {
    NSString *dst = Rcam84LibraryPath(YES);
    if (!dst || path.length == 0) return @"Library: not installed";
    std::string status;
    const auto res = mfm84::import_rcam84_library(path.UTF8String, dst.UTF8String, &status);
    if (res == mfm84::LibImportResult::Installed) {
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

+ (NSString *)rcam84LastFinishNote {
    NSString *s = [NSString stringWithUTF8String:g_rcam84_finish_note.c_str()];
    return s ? s : @"";
}

// the first folder at or below dir holding a compiled Core ML model (coremldata.bin), nil if none
static NSString *FindCompiledModel(NSString *dir) {
    NSFileManager *fm = NSFileManager.defaultManager;
    if ([fm fileExistsAtPath:[dir stringByAppendingPathComponent:@"coremldata.bin"]]) return dir;
    NSDirectoryEnumerator<NSString *> *en = [fm enumeratorAtPath:dir];
    for (NSString *rel in en) {
        if (![rel.lastPathComponent isEqualToString:@"coremldata.bin"]) continue;
        NSString *parent = [[dir stringByAppendingPathComponent:rel] stringByDeletingLastPathComponent];
        if ([parent.lastPathComponent isEqualToString:@"analytics"]) continue;   // the model's own sub-folder
        return parent;
    }
    return nil;
}

+ (NSString *)importLearnedRobustnessModelFromPath:(NSString *)path {
    std::lock_guard<std::mutex> lk(g_learned_mu);
    NSFileManager *fm = NSFileManager.defaultManager;
    NSString *dst = LearnedModelPath(YES);
    if (!dst || path.length == 0) return @"Learned model: not imported";
    NSString *tmp = [[dst stringByDeletingLastPathComponent] stringByAppendingPathComponent:@"import"];
    [fm removeItemAtPath:tmp error:nil];
    [fm createDirectoryAtPath:tmp withIntermediateDirectories:YES attributes:nil error:nil];
    BOOL is_dir = NO;
    if (![fm fileExistsAtPath:path isDirectory:&is_dir]) return @"Learned model: cannot open the file";
    NSError *err = nil;
    if (is_dir) {   // the .mlmodelc folder itself
        if (![fm copyItemAtPath:path toPath:[tmp stringByAppendingPathComponent:@"model.mlmodelc"] error:&err]) {
            [fm removeItemAtPath:tmp error:nil];
            return [NSString stringWithFormat:@"Learned model: cannot copy the folder (%@)", err.localizedDescription];
        }
    } else {        // a .zip of it
        std::string why;
        if (!hhsr::zip_extract_all(path.UTF8String, tmp.UTF8String, &why)) {
            [fm removeItemAtPath:tmp error:nil];
            return [NSString stringWithFormat:@"Learned model: %s", why.c_str()];
        }
    }
    NSString *found = FindCompiledModel(tmp);
    if (!found) {
        [fm removeItemAtPath:tmp error:nil];
        return @"Learned model: no compiled Core ML model (.mlmodelc) in it";
    }
    learned_rob::coreml_uninstall();
    [fm removeItemAtPath:dst error:nil];
    if (![fm moveItemAtPath:found toPath:dst error:&err]) {
        [fm removeItemAtPath:tmp error:nil];
        g_learned_tried = false;
        LearnedRobSyncLocked();
        return [NSString stringWithFormat:@"Learned model: cannot store it (%@)", err.localizedDescription];
    }
    [fm removeItemAtPath:tmp error:nil];
    [[NSURL fileURLWithPath:dst isDirectory:YES] setResourceValue:@YES forKey:NSURLIsExcludedFromBackupKey error:nil];
    g_learned_tried = false;
    LearnedRobSyncLocked();
    if (g_learned_status != "installed") [fm removeItemAtPath:dst error:nil];   // not a usable model: keep nothing
    return [NSString stringWithFormat:@"Learned model: %s", g_learned_status.c_str()];
}

+ (NSString *)learnedRobustnessStatus {
    LearnedRobSync();
    std::lock_guard<std::mutex> lk(g_learned_mu);
    return [NSString stringWithFormat:@"Learned model: %s", g_learned_status.c_str()];
}

+ (NSString *)importDeviceNoiseFromPath:(NSString *)path {
    NSString *dst = DeviceNoisePath(YES);
    if (!dst || path.length == 0) return @"Noise table: not installed";
    std::string status;
    {
        std::lock_guard<std::mutex> lk(g_devnoise_mu);
        g_devnoise_tried = true;   // import_table loads it
        if (hhsr::devnoise::import_table(path.UTF8String, dst.UTF8String, &status))
            [[NSURL fileURLWithPath:dst] setResourceValue:@YES forKey:NSURLIsExcludedFromBackupKey error:nil];
    }
    return [NSString stringWithFormat:@"Noise table: %s", status.c_str()];
}

+ (NSString *)deviceNoiseStatus {
    NSString *p = DeviceNoisePath(NO);
    if (!p) return @"Noise table: not installed";
    DeviceNoiseSync(hhsr::devnoise::enabled());
    std::string s = hhsr::devnoise::status(p.UTF8String);
    hhsr::devnoise::Eval ev;
    if (hhsr::devnoise::loaded()) {
        const bool found = hhsr::devnoise::lookup_table(DeviceNoiseCamera(std::string()), "back camera", 100.f, ev);
        s += found ? std::string("; this phone: ") + ev.label.substr(0, ev.label.rfind(','))
                   : std::string("; this phone: not in the table");
    }
    return [NSString stringWithFormat:@"Noise table: %s", s.c_str()];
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
    if (paths.count < 2) return NO;
    if (previewOut) *previewOut = nil;
    g_rcam84_finish_note.clear();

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
    ApplyMfmProfile(cfg);   // the 81860f1 algorithm with the fixed settings (MfmProfile)

    // HDR mode: stack the imported DNGs with the HDR+ pipeline instead of the
    // super-resolution path, matching what the shutter does in HDR mode. Native
    // 12 MP (HDR+ ignores the 12/48 choice); DNG = merged Bayer, JPG = HDR+
    // render stashed for the exporter.
    if (cfg.hdr_mode) {
        cfg.scale = 1.f;
        if (progress) progress(@"HDR+ merge", 0.2f);
        Image hp;
        @autoreleasepool { hp = RunHdrPlusFromDNGPaths(vpaths, cfg, std::string(outPath.UTF8String)); }
        if (hp.w <= 0) return NO;
        g_capture_meta_path = outPath.UTF8String;
        if (progress) progress(@"HDR+ done", 1.0f);
        if (previewOut) *previewOut = UIImageFromPreview(hp);
        return YES;
    }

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

    // JPEG: RCam 8.4 finishing while the reference DNG still exists (<out>.rcam84.jpg); with frame selection
    // (Base Frame Selection / Drop Blurry Frames), the file it chose as the reference
    std::string finishRef = vpaths.front();
    if ((cfg.rcam63_base_select_enabled || cfg.rcam63_blur_drop_enabled) && ref_index >= 0 &&
        ref_index < (int)vpaths.size())
        finishRef = vpaths[(size_t)ref_index];
    RunRcam84Finishing(tuning, std::string(outPath.UTF8String), finishRef, nil);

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
    if (frames.count < 2) return NO;
    if (previewOut) *previewOut = nil;
    g_rcam84_finish_note.clear();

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
    ApplyMfmProfile(cfg);   // the 81860f1 algorithm with the fixed settings (MfmProfile)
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

    // HDR mode: a completely different algorithm (core/hdrplus). Reads the raw
    // u16 Bayer straight from the capture dictionaries, writes the merged Bayer
    // DNG + stashes the HDR+ render for the JPEG/preview. Forced to native scale.
    if (cfg.hdr_mode) {
        cfg.scale = 1.f;
        if (progress) progress(@"HDR+ merge", 0.2f);
        Image hp;
        @autoreleasepool { hp = RunHdrPlusFromRawFrames(frames, cfg, std::string(outPath.UTF8String)); }
        if (hp.w <= 0) return NO;
        g_capture_meta_path = outPath.UTF8String;
        if (progress) progress(@"HDR+ done", 1.0f);
        if (previewOut) *previewOut = UIImageFromPreview(hp);
        return YES;
    }

    // Base Frame Selection / Drop Blurry Frames: RCam 6.3's selection reads the frames in place, then the merge gets
    // them in the selected order (reference first, dropped frames left out). Reordered here, not by the pipeline:
    // the loader's index is the frame's GPU slot, so it must be the merge's own position.
    NSArray<NSDictionary<NSString *, id> *> *heldFrames = frames;
    const bool select63 = cfg.rcam63_base_select_enabled || cfg.rcam63_blur_drop_enabled;
    if (select63) {
        const Config view_cfg = cfg;
        const double view_min_iso = cfg.rcam_rob_min_iso > 0.0 ? cfg.rcam_rob_min_iso : BurstMinIso(frames);
        const hhsr::fs63::RawFrameFn raw_view = [frames, view_cfg, view_min_iso](int k, hhsr::fs63::RawFrame& f) {
            if (k < 0 || k >= (int)frames.count) return false;
            @autoreleasepool {
                return RawViewFromFrameDictionary(frames[(NSUInteger)k], view_cfg, view_min_iso, f);
            }
        };
        std::vector<int> order;
        bool selected = false;
        @autoreleasepool { selected = select_burst_frames_rcam63((int)frames.count, raw_view, cfg, cb, &order); }
        if (!selected) return NO;
        NSMutableArray<NSDictionary<NSString *, id> *> *ordered = [NSMutableArray arrayWithCapacity:order.size()];
        for (int k : order) [ordered addObject:frames[(NSUInteger)k]];
        heldFrames = ordered;
        cfg.rcam63_base_select_enabled = false;   // applied: the merge takes heldFrames as given
        cfg.rcam63_blur_drop_enabled = false;
    }
    RawFrameLoaderFn loader =
        [heldFrames](int index, Config& work, bool is_reference, int crop_h, int crop_w) {
            if (index < 0 || index >= (int)heldFrames.count) return Image();
            NSDictionary *frame = heldFrames[(NSUInteger)index];
            if (![frame isKindOfClass:NSDictionary.class]) return Image();
            return DecodeRawFrameDictionary(frame, work, is_reference, crop_h, crop_w,
                                            index);
        };

    Image preview;
    @autoreleasepool {
        preview = process_burst_loader_to_dng(
            (int)heldFrames.count, loader, cfg, std::string(outPath.UTF8String), cb, 256);
    }

    if (preview.w <= 0) return NO;

    // JPEG: RCam 8.4 finishing while the captured reference frame still exists (<out>.rcam84.jpg); with frame
    // selection, the frame it chose as the reference (first of heldFrames)
    RunRcam84Finishing(tuning, std::string(outPath.UTF8String), std::string(), heldFrames.firstObject);

    // The capture succeeded and wrote `outPath`; let the JPEG exporter attach
    // this shot's EXIF (matched by path in BuildJpegExportOpts).
    g_capture_meta_path = outPath.UTF8String;
    if (previewOut) *previewOut = UIImageFromPreview(preview);
    return YES;
}

+ (NSString *)capturePhotoCatchingException:(AVCapturePhotoOutput *)output
                                   settings:(AVCapturePhotoSettings *)settings
                                   delegate:(id<AVCapturePhotoCaptureDelegate>)delegate {
    @try {
        [output capturePhotoWithSettings:settings delegate:delegate];
        return nil;
    } @catch (NSException *e) {
        NSString *why = e.reason.length ? e.reason : e.name;
        return why.length ? why : @"capture request refused";
    }
}

+ (NSDictionary<NSString *, id> *)planNightShot:(NSDictionary<NSString *, NSNumber *> *)input
                                            why:(NSString * _Nullable * _Nullable)why {
    auto num = [&](NSString* k, double d) -> double {
        NSNumber* n = input[k];
        return [n isKindOfClass:[NSNumber class]] ? n.doubleValue : d;
    };
    nightmode::Metering m;
    m.exposure_s = num(@"exposure_s", 0);
    m.iso = (float)num(@"iso", 0);
    m.target_offset_ev = (float)num(@"target_offset_ev", 0);
    nightmode::Device d;
    d.min_exposure_s = num(@"min_exposure_s", 0);
    d.max_exposure_s = num(@"max_exposure_s", 0);
    d.min_iso = (float)num(@"min_iso", 0);
    d.max_iso = (float)num(@"max_iso", 0);
    d.focal_px = (float)num(@"focal_px", 0);
    const nightmode::Shot s = nightmode::plan_shot(m, d, (float)num(@"gyro_rad_s", -1));
    if (!s.ok || s.frames < 1) {
        if (why) *why = [NSString stringWithUTF8String:(s.why.empty() ? "no plan" : s.why.c_str())];
        return nil;
    }
    return @{
        @"frames": @(s.frames),
        @"exposure_s": @(s.exposure_s),
        @"iso": @(s.iso),
        @"tet_ms": @(s.tet_ms),
        @"clamped": @(s.clamped),
        @"note": [NSString stringWithUTF8String:s.note.c_str()] ?: @"",
    };
}

+ (BOOL)processRawFrameStream:(NSInteger)plannedFrames
                     provider:(NSDictionary<NSString *, id> * _Nullable (^)(NSInteger index))provider
                       toPath:(NSString *)outPath
                        scale:(float)scale
                     cropZoom:(float)cropZoom
                 tuningParams:(NSDictionary<NSString *, NSNumber *> *)tuning
                     progress:(void (^)(NSString *, float))progress
                 previewImage:(UIImage * _Nullable * _Nullable)previewOut {
    if (plannedFrames < 2 || !provider) return NO;
    if (previewOut) *previewOut = nil;
    g_rcam84_finish_note.clear();
    if (!metal_gpu_init()) return NO;

    // Astrophotography: the same algorithm as processRawFrames (MfmProfile), fed frame by frame while the camera
    // is still capturing. The provider blocks until frame `index` exists and returns nil once the capture has ended
    // without it; the merge skips such frames (an empty comparison frame contributes nothing), so a capture stopped
    // early merges exactly the frames it took.
    Config cfg;
    cfg.scale = scale;
    cfg.input_crop_zoom = std::max(1.f, cropZoom);
    cfg.bayer_mode = true;
    cfg.bake_srgb = false;
    cfg.use_gpu = false;
    cfg.num_threads = 0;
    cfg.stream_comp_raw_from_loader = true;
    ApplyTuningParams(tuning, cfg);
    ApplyMfmProfile(cfg);   // the 81860f1 algorithm with the fixed settings (MfmProfile)
    cfg.hdr_mode = false;     // astro always merges with the burst algorithm
    // The online merge: every frame goes into the accumulator as soon as it is analysed and is then dropped, so
    // memory stays flat however long the capture runs (the banded merge keeps every frame's flow / mask / weights
    // and reloads every frame per band).
    cfg.merge_arch = 2;
    cfg.rcam_save_reference = false;
    // nor the Robustness Values: astro keeps RCam's
    cfg.rcam63_rob = hhsr::RobValues::defaults63();
    cfg.rcam_biquadratic_enabled = false;
    cfg.rcam63_rob_noise_blind = false;
    // nor frame selection: the frames are merged as they arrive (and no raw view of the whole burst exists)
    cfg.rcam63_base_select_enabled = false;
    cfg.rcam63_blur_drop_enabled = false;
    // nor Learned Robustness: astro keeps the 6.3 mask
    cfg.learned_rob_enabled = false;
    // RCam robustness: the burst's lowest ISO. An astro capture runs at one locked exposure, so frame 0's ISO.
    NSDictionary *first = provider(0);
    if (![first isKindOfClass:NSDictionary.class]) return NO;
    if (cfg.robustness_enabled && cfg.robustness_rcam_enabled) {
        NSDictionary *fx = EXIFMetadata(DictValue(first, @"metadata"));
        const double iso = (double)std::lround((double)FirstNumber(FirstValueForKeys(fx, @[
            (__bridge NSString *)kCGImagePropertyExifISOSpeedRatings, @"ISOSpeedRatings"]), 0.f));
        cfg.rcam_rob_min_iso = iso > 0.0 ? iso : 0.0;
    }

    ProgressFn cb = nullptr;
    if (progress) {
        cb = [progress](const std::string &stage, float f) {
            @autoreleasepool {
                progress([NSString stringWithUTF8String:stage.c_str()], f);
            }
        };
    }

    NSDictionary<NSString *, id> * _Nullable (^heldProvider)(NSInteger) = provider;
    RawFrameLoaderFn loader =
        [heldProvider, first](int index, Config& work, bool is_reference, int crop_h, int crop_w) {
            @autoreleasepool {
                NSDictionary *frame = index == 0 ? first : heldProvider((NSInteger)index);
                if (![frame isKindOfClass:NSDictionary.class]) return Image();
                return DecodeRawFrameDictionary(frame, work, is_reference, crop_h, crop_w, index);
            }
        };

    Image preview;
    @autoreleasepool {
        preview = process_burst_loader_to_dng(
            (int)plannedFrames, loader, cfg, std::string(outPath.UTF8String), cb, 256);
    }
    if (preview.w <= 0) return NO;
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
    // HDR capture: the DNG is a Bayer mosaic that finish_hdr_from_dng cannot
    // decode -- the HDR+ finish IS the render, stashed by the capture path.
    if (!g_hdr_path.empty() && g_hdr_path == std::string(dngPath.UTF8String) &&
        !g_hdr_rgb.empty() && g_hdr_w > 0 && g_hdr_h > 0) {
        srgb = g_hdr_rgb; W = g_hdr_w; H = g_hdr_h; orientation = g_hdr_orientation;
    } else if (!hhsr::finish_hdr_from_dng(std::string(dngPath.UTF8String), g_hdr,
                                          srgb, W, H, orientation)) {
        return NO;
    }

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
    // HDR capture: use the stashed HDR+ render (Bayer DNG is not decodable here).
    if (!g_hdr_path.empty() && g_hdr_path == std::string(dngPath.UTF8String) &&
        !g_hdr_rgb.empty() && g_hdr_w > 0 && g_hdr_h > 0) {
        full = g_hdr_rgb; W = g_hdr_w; H = g_hdr_h; orientation = g_hdr_orientation;
    } else if (!hhsr::finish_hdr_from_dng(std::string(dngPath.UTF8String), g_hdr,
                                          full, W, H, orientation) ||
               W <= 0 || H <= 0) {
        return nil;
    }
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
