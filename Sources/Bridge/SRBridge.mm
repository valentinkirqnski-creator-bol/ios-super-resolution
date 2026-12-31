#import "SRBridge.h"
#import "HHSRDebugLog.h"
#import <UIKit/UIKit.h>
#import <ImageIO/ImageIO.h>
#import <CoreGraphics/CoreGraphics.h>
#import <os/proc.h>

#include <algorithm>
#include <string>
#include <vector>
#include <cmath>
#include <cstring>
#include <cstdio>
#include <memory>
#include <mutex>

#include "core/types.h"
#include "core/pipeline.h"
#include "core/photo_look.h"
#include "core/rcam84/finish/f84_raisr.h"
#include "core/dng_writer.h"
#include "core/parallel.h"
#include "core/night/night_plan.h"
#include "core/rcam71/night/astro71.h"
#include "core/rcam61/rcam61_pipeline.h"
#include "core/rcam84/rcam84_libimport.h"
#include "core/rcam84_jpeg.h"
#include "core/rcam71_jpeg.h"

using namespace hhsr;

static UIImage* UIImageFromPreview(const Image& preview) {
    if (preview.h <= 0 || preview.w <= 0 || preview.c < 3) return nil;

    const int w = preview.w, h = preview.h;
    std::vector<uint8_t> rgba((size_t)w * h * 4);
    for (int y = 0; y < h; ++y) {
        for (int x = 0; x < w; ++x) {
            size_t o = ((size_t)y * w + x) * 4;
            // Preview is already sRGB-encoded by the engine.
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

// The JPG look (core/photo_look): the render behind the JPG export and the DNG's Photos preview. Those entry points
// take only a path -- there is no Config to thread through -- so the values are parked here when the tuning
// dictionary is parsed.
static hhsr::PhotoLookParams g_look;
static bool g_look_corners = true;   // JPG Look > Correct Dark Corners

// The lens behind the last merged DNG, for the corner correction: `zoom` = sensor width / width of the merged window
// (1 = all of it), 0 = a lens the fall-off is not known for. Written by the merge entry points, read by path.
static std::string g_look_dng;
static float g_look_zoom = 0.f;
// Night mode: how many stops darker than the metering that merge's frames were taken (tuning "night_ev"); the look adds them.
static float g_look_night_ev = 0.f;
// RCam 7.1 Night Finishing's look (Settings): vibrance, contrast, noise reduction (1 = the finishing's own).
static bool g_rcam84_raisr = false;   // RCam 8.4 Finishing > RAISR Upscale (tuning "rcam84_raisr")
static float g_night71_vibrance = 1.f, g_night71_contrast = 1.f, g_night71_nr = 1.f, g_night71_brightness = 1.f, g_night71_sharpness = 0.f;
static float g_night71_pixel_colours = 0.f;
static bool g_night71_area_nr = false;
static bool g_astro71 = false;   // the last burst was an astro shot like 7.1's: finished with the scene's real darkness

// The iPhone 15 / 15 Plus main camera, the one lens core/photo_look knows the fall-off of, by its EXIF LensModel
// ("iPhone 15 back dual wide camera 5.96mm f/1.6"; the 15 Pro's is 6.765 mm).
static bool IsKnownMainLens(const std::string &lens) {
    return lens.find("iPhone 15") != std::string::npos && lens.find("5.96mm") != std::string::npos;
}

static void SetLookLens(NSString *outPath, const std::string &lens, float zoom) {
    g_look_dng = outPath.UTF8String;
    g_look_zoom = IsKnownMainLens(lens) ? std::max(1.f, zoom) : 0.f;
}

// Capture EXIF for the exported JPEG. exportHDRJPEGFromLinearDNG / embedJPEGPreviewInDNG only receive a path, not a
// Config -- this session cache is how the JPEG gets the same Make/Model/ISO/shutter/etc. without re-parsing the
// DNG's own tags. Populated in FillReferenceMetadataFromRawFrame; g_capture_meta_path is set to the output DNG once a
// capture succeeds, and gates the cache by path.
struct CaptureMetaCache {
    std::string make, model, lens_model, datetime;
    float iso = 0.f, exposure_seconds = 0.f, f_number = 0.f, focal_length_mm = 0.f;
};
static CaptureMetaCache g_capture_meta;
static std::string g_capture_meta_path;

static NSString *Rcam71LibraryPath(BOOL create_dir);

// The tuning dictionary (CameraModel.makeTuningDict) -> Config. Every burst entry point calls this.
static void ApplyTuningParams(NSDictionary<NSString *, NSNumber *> *tuning, Config& cfg) {
    // RCam 6.1 MFM's mask tables (Resources/rcam61/mfm61_mask.bin, copied to the bundle root)
    {
        NSString *mask = [[NSBundle mainBundle] pathForResource:@"mfm61_mask" ofType:@"bin"];
        if (mask) cfg.rcam61_mask_path = mask.UTF8String;
        NSString *few = [[NSBundle mainBundle] pathForResource:@"few_frame_clean" ofType:@"bin"];   // Few-Frame Clean-Up's network
        if (few) cfg.rcam61_few_frame_path = few.UTF8String;
        NSString *lrn = [[NSBundle mainBundle] pathForResource:@"learned_rob_fast" ofType:@"bin"];   // Learned Robustness' network
        if (lrn) cfg.rcam61_learned_rob_path = lrn.UTF8String;
    }
    g_look_night_ev = 0.f;
    if (!tuning) return;
    if (tuning[@"night_ev"]) cfg.night_ev = g_look_night_ev = std::min(5.f, std::max(0.f, tuning[@"night_ev"].floatValue));
    // RCam 6.1 MFM (Settings > RCam 6.1 MFM)
    if (tuning[@"rcam61"]) cfg.rcam61_enabled = tuning[@"rcam61"].boolValue;
    if (tuning[@"rcam61_save_reference"]) cfg.rcam61_save_reference = tuning[@"rcam61_save_reference"].boolValue;
    if (tuning[@"rcam61_grid_offset"]) cfg.rcam61_grid_offset = tuning[@"rcam61_grid_offset"].boolValue;
    if (tuning[@"rcam61_grid_offset_fix3"]) cfg.rcam61_grid_offset_fix3 = tuning[@"rcam61_grid_offset_fix3"].boolValue;
    if (tuning[@"rcam61_centred_lookup"]) cfg.rcam61_centred_lookup = tuning[@"rcam61_centred_lookup"].boolValue;
    if (tuning[@"rcam61_sharp_base"]) cfg.rcam61_sharp_base = tuning[@"rcam61_sharp_base"].boolValue;
    if (tuning[@"rcam61_sharp_base_frames"]) cfg.rcam61_sharp_base_frames = std::min(15, std::max(1, tuning[@"rcam61_sharp_base_frames"].intValue));
    if (tuning[@"rcam61_prealign"]) cfg.rcam61_prealign = tuning[@"rcam61_prealign"].boolValue;
    if (tuning[@"rcam61_rigid_flow"]) cfg.rcam61_rigid_flow = tuning[@"rcam61_rigid_flow"].boolValue;
    if (tuning[@"rcam61_robustness_off"]) cfg.rcam61_robustness_off = tuning[@"rcam61_robustness_off"].boolValue;
    if (tuning[@"rcam61_learned_rob"]) cfg.rcam61_learned_rob = tuning[@"rcam61_learned_rob"].boolValue;
    if (tuning[@"rcam61_green_impact"]) cfg.rcam61_green_impact = tuning[@"rcam61_green_impact"].floatValue;
    if (tuning[@"rcam61_hhsr_merge"]) cfg.rcam61_hhsr_merge = tuning[@"rcam61_hhsr_merge"].boolValue;
    cfg.astro71 = tuning[@"astro71"].boolValue;
    g_astro71 = cfg.astro71;
    if (tuning[@"hot_pixels"]) cfg.hot_pixels = tuning[@"hot_pixels"].boolValue;
    if (tuning[@"night71_area_nr"]) g_night71_area_nr = tuning[@"night71_area_nr"].boolValue;
    if (tuning[@"rcam71_rigid_flow"]) cfg.rcam71_rigid_flow = tuning[@"rcam71_rigid_flow"].boolValue;
    if (tuning[@"rcam71_merge"].boolValue) {
        cfg.rcam71_merge = true;
        NSString *lib = Rcam71LibraryPath(NO);
        if (lib && [NSFileManager.defaultManager fileExistsAtPath:lib]) cfg.rcam71_lib_path = lib.UTF8String;
    }
    if (tuning[@"rcam61_sr_merge"]) cfg.rcam61_sr_merge = tuning[@"rcam61_sr_merge"].boolValue;
    if (tuning[@"rcam61_resolve"]) cfg.rcam61_resolve = tuning[@"rcam61_resolve"].boolValue;
    if (tuning[@"rcam61_few_frame"]) cfg.rcam61_few_frame = tuning[@"rcam61_few_frame"].boolValue;
    if (tuning[@"rcam61_few_frame_all"]) cfg.rcam61_few_frame_all = tuning[@"rcam61_few_frame_all"].boolValue;
    if (tuning[@"rcam61_wr_k_detail"]) cfg.rcam61_wr_k_detail = tuning[@"rcam61_wr_k_detail"].floatValue;
    if (tuning[@"rcam61_wr_ref_kernel"]) cfg.rcam61_wr_ref_kernel = tuning[@"rcam61_wr_ref_kernel"].boolValue;
    if (tuning[@"rcam61_wr_k_denoise"]) cfg.rcam61_wr_k_denoise = tuning[@"rcam61_wr_k_denoise"].floatValue;
    if (tuning[@"robustness_save_mask"]) cfg.robustness_save_mask = tuning[@"robustness_save_mask"].boolValue;
    if (tuning[@"rcam84_raisr"]) g_rcam84_raisr = tuning[@"rcam84_raisr"].boolValue;
    if (tuning[@"night71_vibrance"]) g_night71_vibrance = std::min(2.f, std::max(0.5f, tuning[@"night71_vibrance"].floatValue));
    if (tuning[@"night71_contrast"]) g_night71_contrast = std::min(1.5f, std::max(0.7f, tuning[@"night71_contrast"].floatValue));
    if (tuning[@"night71_brightness"]) g_night71_brightness = std::min(2.f, std::max(0.5f, tuning[@"night71_brightness"].floatValue));
    if (tuning[@"night71_sharpness"]) g_night71_sharpness = std::min(3.f, std::max(0.f, tuning[@"night71_sharpness"].floatValue));
    if (tuning[@"night71_pixel_colours"]) g_night71_pixel_colours = std::min(1.f, std::max(0.f, tuning[@"night71_pixel_colours"].floatValue));
    if (tuning[@"night71_nr"]) g_night71_nr = std::min(1.5f, std::max(0.f, tuning[@"night71_nr"].floatValue));
    // JPG Look (Settings > JPG Look)
    if (tuning[@"look_exposure"]) g_look.exposure_ev = std::min(1.f, std::max(-3.f, tuning[@"look_exposure"].floatValue));
    if (tuning[@"look_corners"]) g_look_corners = tuning[@"look_corners"].boolValue;
}

// The Config every burst starts from: the output scale, the digital-zoom crop and the tuning.
static Config BurstConfig(float scale, float cropZoom, NSDictionary<NSString *, NSNumber *> *tuning) {
    Config cfg;
    cfg.scale = scale;
    cfg.input_crop_zoom = std::max(1.f, cropZoom);
    cfg.num_threads = 0;     // all CPU cores during active processing
    ApplyTuningParams(tuning, cfg);
    return cfg;
}

// The burst index of the frame the last merge used as its reference (Sharpest Reference Frame; else 0).
static size_t MergedBaseIndex(size_t count) {
    const int b = hhsr::rcam61_last_base_index();
    return b > 0 && (size_t)b < count ? (size_t)b : 0;
}

// The merge's part of the debug log (HHSRDebugLog): the engine's own report and the size of the DNG it wrote.
static void LogMergeReport(NSString *outPath) {
    NSString *report = [NSString stringWithUTF8String:hhsr::rcam61_take_report().c_str()];
    if (report.length > 0) [HHSRDebugLog addSection:@"Merge engine" text:report];
    const unsigned long long n = [NSFileManager.defaultManager attributesOfItemAtPath:outPath error:nil].fileSize;
    if (n > 0)
        [HHSRDebugLog addSection:@"Output" text:[NSString stringWithFormat:@"Merged DNG: %.1f MB", (double)n / 1048576.0]];
}

static ProgressFn BurstProgress(void (^progress)(NSString *, float)) {
    if (!progress) return nullptr;
    return [progress](const std::string &stage, float f) {
        @autoreleasepool {
            NSString *s = [NSString stringWithUTF8String:stage.c_str()];
            if (s) [HHSRDebugLog stage:s];
            progress(s ?: @"", f);
        }
    };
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

// The burst's metadata from the reference (first) captured frame: camera tags, capture EXIF, orientation, CFA,
// AsShotNeutral / white balance, black and white levels, NoiseProfile, ColorMatrix.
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

    // Capture-time EXIF -> Config::capture_*, so the merged file and its JPEG record the ISO / shutter / aperture /
    // lens / date it was actually shot at.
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

    // Mirror into the JPEG-export session cache: this is the only point with the capture metadata dictionary in hand.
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
        // the neutral itself (the engine's white-balance gains are 1 / neutral)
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
    // the tag's doubles as stored (the merge engine reads them): up to 4 (S, O) planes
    cfg.noise_profile_pairs = 0;
    if (noise.size() >= 2 && noise.size() % 2u == 0) {
        const size_t keep = std::min<size_t>(noise.size() / 2u, 4u);
        for (size_t i = 0; i < 2u * keep; ++i) cfg.noise_profile_raw[i] = noise[i];
        cfg.noise_profile_pairs = (int)keep;
    }
    std::string noise_log;
    if (noise.size() >= 2) {
        const size_t nplanes = noise.size() / 2u;
        // Per-channel [R, G, B] noise without averaging; fewer than 3 planes: the last one repeated.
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
    char full_log[512];
    std::snprintf(full_log, sizeof(full_log),
                 "%s\nwhite_balance: R=%.6g G=%.6g B=%.6g\nblack_levels: R=%.1f G=%.1f B=%.1f\nwhite_level: %.1f",
                 noise_log.c_str(),
                 cfg.white_balance[0], cfg.white_balance[1], cfg.white_balance[2],
                 cfg.black_levels[0], cfg.black_levels[1], cfg.black_levels[2],
                 cfg.white_level);
    cfg.debug_string_capture = full_log;

    std::vector<double> color;
    CollectNumbers(FirstValueForKeys(dng, @[@"ColorMatrix1", @"ColorMatrix2"]), color);
    if (color.size() >= 9) {
        cfg.has_color_matrix = true;
        for (int i = 0; i < 9; ++i) cfg.color_matrix[i] = (float)color[(size_t)i];
    }
}

// One captured frame for the merge engine: its sensor values (Image::dn, the digital-zoom crop and the size cap
// applied), its exposure time and ISO. The engine reads only those, so the Image carries no float plane (h / w set,
// data empty). The first frame (is_reference) also fills cfg with the burst's metadata.
static Image DecodeRawFrameDictionary(NSDictionary *frame, Config& cfg,
                                      bool is_reference, int crop_h, int crop_w) {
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
    // This frame's exposure time and ISO (the engine's exposure normalisation); 0 = unknown.
    NSDictionary *frame_exif = EXIFMetadata(DictValue(frame, @"metadata"));
    const float frame_shutter = FirstNumber(FirstValueForKeys(frame_exif, @[
        (__bridge NSString *)kCGImagePropertyExifExposureTime, @"ExposureTime"]), 0.f);
    const float frame_iso = FirstNumber(FirstValueForKeys(frame_exif, @[
        (__bridge NSString *)kCGImagePropertyExifISOSpeedRatings, @"ISOSpeedRatings"]), 0.f);
    double frame_shutter_d = 0.0;   // the exposure time in double
    {
        std::vector<double> v;
        CollectNumbers(FirstValueForKeys(frame_exif, @[
            (__bridge NSString *)kCGImagePropertyExifExposureTime, @"ExposureTime"]), v);
        if (!v.empty() && std::isfinite(v[0]) && v[0] > 0.0) frame_shutter_d = v[0];
    }

    // The window the merge receives: input_crop_zoom takes a centred, even-aligned box (digital zoom), and
    // crop_h / crop_w (the first frame's size) then cap it from the top-left of that box. Every extent and offset is
    // even: an odd origin would shift the Bayer phase, so the CFA under the crop would no longer be the CFA the
    // engine is told it has. The epsilon stops an exact ratio landing just under the integer and losing two rows.
    int src_y0 = 0, src_x0 = 0, out_h = h, out_w = w;
    if (cfg.input_crop_zoom > 1.f) {
        const float z = cfg.input_crop_zoom;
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
    if (out_h <= 0 || out_w <= 0) return img;

    const uint8_t *base = (const uint8_t *)data.bytes;
    auto dn = std::make_shared<std::vector<uint16_t>>((size_t)out_h * (size_t)out_w);
    uint16_t *dst = dn->data();
    parallel_rows(out_h, 0, [&](int y) {
        std::memcpy(dst + (size_t)y * (size_t)out_w,
                    base + (size_t)(src_y0 + y) * (size_t)bytes_per_row + (size_t)src_x0 * 2u,
                    (size_t)out_w * 2u);
    });
    img.h = out_h;
    img.w = out_w;
    img.c = 1;
    img.dn = dn;
    img.shutter_s = frame_shutter_d > 0.0 ? frame_shutter_d : (double)frame_shutter;
    img.iso = (double)std::lround((double)frame_iso);
    img.exposure = (frame_shutter > 0.f && frame_iso > 0.f) ? frame_shutter * frame_iso : 0.f;
    return img;
}

// ---------------------------------------------------------------------------------------------------------------
// RCam 8.4 Finishing for JPG export (core/rcam84_jpeg.h): our clean-room reproduction of the 8.4 finishing
// (core/rcam84/finish) applied to this app's merged DNG, with its own noise reduction. The 8.4 library is never bundled: the
// user imports it once in Settings (the .so, the 8.4.167 APK or an .apkm bundle; core/rcam84/rcam84_libimport.h), it is
// md5-checked and kept in Application Support/rcam84/ (excluded from backup). The base frame (frame 0 of the burst: its
// metadata + raw) is taken right after the merge returns -- while its DNG file / capture buffer still exists -- when
// +setRcam84JPEGRequested: asked for it, and kept until the JPEGs are written (+releaseRcam84BaseFrame).

// RCam 7.1 Night Finishing (core/rcam71_jpeg.h) works the same way with the 7.1.015 library (Application Support/rcam71/)
// and shares the base frame, the request and the note below.

static NSString *FinishLibraryPath(NSString *name, BOOL create_dir) {
    NSURL *dir = [[NSFileManager.defaultManager URLsForDirectory:NSApplicationSupportDirectory inDomains:NSUserDomainMask]
                     .firstObject URLByAppendingPathComponent:name isDirectory:YES];
    if (!dir) return nil;
    if (create_dir) {
        [NSFileManager.defaultManager createDirectoryAtURL:dir withIntermediateDirectories:YES attributes:nil error:nil];
        [dir setResourceValue:@YES forKey:NSURLIsExcludedFromBackupKey error:nil];
    }
    return [dir URLByAppendingPathComponent:[name stringByAppendingString:@"_library.so"]].path;
}
static NSString *Rcam84LibraryPath(BOOL create_dir) { return FinishLibraryPath(@"rcam84", create_dir); }
static NSString *Rcam71LibraryPath(BOOL create_dir) { return FinishLibraryPath(@"rcam71", create_dir); }

static std::mutex g_rcam84_mu;
static bool g_rcam84_requested = false;        // +setRcam84JPEGRequested:, consumed by the next process call
static hhsr::RcamBaseFrame g_rcam84_base;      // the last burst's base frame (empty unless requested and kept)
static int g_rcam84_frames = 0;                // how many frames that burst's merge used
static std::vector<float> g_rcam84_counts;      // and its frame count map (rcam61_last_counts)
static int g_rcam84_counts_w = 0, g_rcam84_counts_h = 0;
static std::string g_rcam84_base_dng;          // the merged DNG that base frame belongs to
static std::string g_rcam84_base_why;          // why there is no base frame for the last burst
static std::string g_rcam84_note;              // +rcam84LastJPEGNote

static double FirstDouble(id obj, double fallback) {
    std::vector<double> vals;
    CollectNumbers(obj, vals);
    if (vals.empty() || !std::isfinite(vals[0])) return fallback;
    return vals[0];
}

// Start of a process call: frees the previous burst's base frame and consumes +setRcam84JPEGRequested:.
static bool Rcam84TakeRequest() {
    std::lock_guard<std::mutex> lk(g_rcam84_mu);
    g_rcam84_base.clear();
    g_rcam84_base_dng.clear();
    g_rcam84_base_why.clear();
    const bool r = g_rcam84_requested;
    g_rcam84_requested = false;
    return r;
}

static void Rcam84StoreBase(hhsr::RcamBaseFrame &base, bool ok, const std::string &why, const std::string &out_dng) {
    std::lock_guard<std::mutex> lk(g_rcam84_mu);
    g_rcam84_base.clear();
    if (ok) g_rcam84_base = std::move(base);
    g_rcam84_base_dng = out_dng;
    g_rcam84_frames = hhsr::rcam61_last_frames();
    hhsr::rcam61_last_counts(g_rcam84_counts, g_rcam84_counts_w, g_rcam84_counts_h);
    g_rcam84_base_why = ok ? std::string() : (why.empty() ? std::string("no base frame") : why);
}

// "<stem>_reference.dng" beside the output (Save Reference Frame): the same merge geometry and base frame.
static std::string Rcam84ReferenceSibling(const std::string &dng) {
    if (dng.size() < 4) return std::string();
    return dng.substr(0, dng.size() - 4) + "_reference.dng";
}

// The JPG look's settings for one DNG: the corners only for a DNG (or its saved reference frame) of the last merge.
static hhsr::PhotoLookParams LookParamsFor(NSString *dngPath) {
    hhsr::PhotoLookParams p = g_look;
    const std::string dng = dngPath.UTF8String;
    const bool known = !g_look_dng.empty() && (dng == g_look_dng || dng == Rcam84ReferenceSibling(g_look_dng));
    p.corner_zoom = (g_look_corners && known) ? g_look_zoom : 0.f;
    if (known) p.exposure_ev += g_look_night_ev;
    return p;
}

// EXIF LensModel of a DNG file ("" when it has none).
static std::string LensModelOfFile(const std::string &path) {
    @autoreleasepool {
        NSURL *url = [NSURL fileURLWithPath:[NSString stringWithUTF8String:path.c_str()]];
        CGImageSourceRef src = CGImageSourceCreateWithURL((__bridge CFURLRef)url, NULL);
        if (!src) return std::string();
        NSDictionary *props = CFBridgingRelease(CGImageSourceCopyPropertiesAtIndex(src, 0, NULL));
        CFRelease(src);
        NSDictionary *exif = props[(__bridge NSString *)kCGImagePropertyExifDictionary];
        NSString *lens = [exif isKindOfClass:NSDictionary.class] ? exif[(__bridge NSString *)kCGImagePropertyExifLensModel] : nil;
        return [lens isKindOfClass:NSString.class] ? std::string(lens.UTF8String) : std::string();
    }
}

// The fields the finishing's DNG reader takes, from a captured frame's metadata.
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
    // the finishing's DNG reader: ColorMatrix2, else ColorMatrix1 (and the same for ForwardMatrix)
    CollectNumbers(FirstValueForKeys(dng, @[@"ColorMatrix2", @"ColorMatrix1"]), v);
    if (v.size() < 9) { why = "no ColorMatrix"; return false; }
    for (int i = 0; i < 9; ++i) md.color_matrix[i] = v[(size_t)i];
    v.clear();
    if (FirstValueForKeys(dng, @[@"ColorMatrix2"])) CollectNumbers(FirstValueForKeys(dng, @[@"ColorMatrix1"]), v);
    if (v.size() >= 9)
        for (int i = 0; i < 9; ++i) md.color_matrix_lamp[i] = v[(size_t)i];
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
    return true;
}

// Base frame of a captured burst: frame 0 (the merge's base frame) from its pixel buffer copy + metadata. A frame
// cropped at capture (2x mode, "captureCrop" > 1) carries its place on the sensor ("sensorWidth" / "sensorHeight" /
// "cropX0" / "cropY0"); pre_crop: the bridge's own crop of it before the merge (processRawFrames' cropZoom).
static void Rcam84KeepBaseFromFrame(NSDictionary *frame, float scale, float pre_crop, const std::string &out_dng) {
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
            why = "the base frame's pixels are gone";
        } else if (Rcam84RawMetaFromFrame(frame, md, why)) {
            const int w = wn.intValue, h = hn.intValue, bpr = bn.intValue;
            const int crop = std::max(1, [frame[@"captureCrop"] isKindOfClass:NSNumber.class] ? [frame[@"captureCrop"] intValue] : 1);
            int sw = w, sh = h, x0 = 0, y0 = 0;
            if (crop > 1) {
                NSNumber *swn = frame[@"sensorWidth"], *shn = frame[@"sensorHeight"], *xn = frame[@"cropX0"], *yn = frame[@"cropY0"];
                if ([swn isKindOfClass:NSNumber.class] && [shn isKindOfClass:NSNumber.class] &&
                    [xn isKindOfClass:NSNumber.class] && [yn isKindOfClass:NSNumber.class]) {
                    sw = swn.intValue; sh = shn.intValue; x0 = xn.intValue; y0 = yn.intValue;
                } else {
                    why = "the capture crop's place on the sensor is unknown";
                }
            }
            hhsr::RcamMergeView v;
            if (!why.empty()) {
            } else if (w <= 0 || h <= 0 || bpr < w * 2 || (bpr & 1) ||
                       data.length < (NSUInteger)((size_t)bpr * (size_t)h)) {
                why = "unexpected raw buffer layout";
            } else if (hhsr::rcam_merge_view(sw, sh, x0, y0, w, h, md.cfa, (float)crop, pre_crop, 1.f, scale, v, &why)) {
                ok = hhsr::rcam_base_from_raw((const uint16_t *)data.bytes, (size_t)bpr / 2, md, v, "captured frame 1", base,
                                              &why);
            }
        }
    }
    Rcam84StoreBase(base, ok, why, out_dng);
}

// The JPEG of one merged DNG through the 8.4 finishing, or (night71) the 7.1 night finishing. NO: g_rcam84_note says why.
// full_w x full_h (0 = off): the size a smaller, zoomed picture is enlarged to.
static BOOL ExportFinishedJPEG(NSString *dngPath, NSString *jpgPath, bool night71, int full_w, int full_h) {
    std::lock_guard<std::mutex> lk(g_rcam84_mu);
    g_rcam84_note.clear();
    if (dngPath.length == 0 || jpgPath.length == 0) { g_rcam84_note = "no file"; return NO; }
    NSString *lib = night71 ? Rcam71LibraryPath(NO) : Rcam84LibraryPath(NO);
    if (!lib || ![NSFileManager.defaultManager fileExistsAtPath:lib]) {
        g_rcam84_note = night71 ? "the 7.1 library is not imported (Settings > RCam 7.1 Night Finishing)"
                                : "the 8.4 library is not imported (Settings > RCam 8.4 Finishing)";
        return NO;
    }
    const std::string dng = dngPath.UTF8String;
    if (!g_rcam84_base.valid() || (dng != g_rcam84_base_dng && dng != Rcam84ReferenceSibling(g_rcam84_base_dng))) {
        g_rcam84_note = (g_rcam84_base_dng == dng && !g_rcam84_base_why.empty()) ? g_rcam84_base_why
                                                                                 : std::string("no base frame for this shot");
        return NO;
    }
    hhsr::RcamJpegOptions opt;   // LumaDenoise / ChromaDenoise at the finishing's own strength (nr 1), quality 95, no RAISR
    opt.full_w = full_w;
    opt.full_h = full_h;
    const bool full = opt.enlarges(g_rcam84_base.meta.merge_w, g_rcam84_base.meta.merge_h);
    // RAISR needs about 40 bytes per output pixel (1.8 GB for 48 MP); keep 300 MB free
    const double room = ((double)os_proc_available_memory() - 300e6) / 40.0;
    opt.raisr_max_pixels = std::min(opt.raisr_max_pixels, (size_t)std::max(0.0, room));
    // Exif: ISO / shutter of the base frame itself; for a captured burst also the capture's camera, lens and date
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
    int out_w = 0, out_h = 0;
    double seconds = 0;
    std::string why;
    bool ok = false, raisr_skipped = false;
    try {
        if (night71) {
            hhsr::Rcam71Stats st;
            opt.merged_frames = dng == g_rcam84_base_dng ? g_rcam84_frames : 1;   // the saved reference is one frame
            opt.look_vibrance = g_night71_vibrance;
            opt.look_contrast = g_night71_contrast;
            opt.look_brightness = g_night71_brightness;
            if (g_night71_area_nr && dng == g_rcam84_base_dng) {
                opt.others = g_rcam84_counts;
                opt.others_w = g_rcam84_counts_w;
                opt.others_h = g_rcam84_counts_h;
            }
            opt.look_sharpness = g_night71_sharpness;
            opt.pixel_colours = g_night71_pixel_colours;
            opt.corner_zoom = LookParamsFor(dngPath).corner_zoom;
            if (g_astro71) opt.analog_gain = std::max(0.1f, (float)g_rcam84_base.meta.iso / hhsr::kAstroBaseIso);
            opt.nr_luma = opt.nr_chroma = g_night71_nr;
            NSString *lib84 = full ? Rcam84LibraryPath(NO) : nil;
            if (lib84 && [NSFileManager.defaultManager fileExistsAtPath:lib84]) opt.lib84 = lib84.UTF8String;
            ok = hhsr::rcam71_finish_linear_dng(lib.UTF8String, g_rcam84_base, dng, opt, jpeg, &st, &why);
            out_w = st.out_w; out_h = st.out_h; seconds = st.ms_total / 1000.0;
        } else {
            f84::FinishStats st;
            opt.raisr = g_rcam84_raisr;
            ok = hhsr::rcam_finish_linear_dng(lib.UTF8String, g_rcam84_base, dng, opt, jpeg, &st, &why);
            raisr_skipped = ok && !st.raisr && (full ? full_w >= 2 * g_rcam84_base.meta.merge_w : opt.raisr);
            out_w = st.out_w; out_h = st.out_h; seconds = st.ms_total / 1000.0;
        }
    } catch (const std::exception &e) {
        ok = false;
        why = std::string(night71 ? "7.1 finishing: " : "8.4 finishing: ") + e.what();
    }
    if (!ok || jpeg.empty()) {
        g_rcam84_note = why.empty() ? std::string("the finishing failed") : why;
        return NO;
    }
    NSData *d = [NSData dataWithBytes:jpeg.data() length:jpeg.size()];
    std::vector<uint8_t>().swap(jpeg);
    if (![d writeToFile:jpgPath atomically:YES]) {
        g_rcam84_note = "cannot write the JPEG";
        return NO;
    }
    char b[200];
    std::snprintf(b, sizeof b, "RCam %s finishing (%dx%d, %.1f s)", night71 ? "7.1 night" : "8.4", out_w, out_h, seconds);
    g_rcam84_note = raisr_skipped ? "RAISR skipped: the picture is too large or memory is short" : b;
    return YES;
}

@implementation SRAstroStack {
    std::unique_ptr<hhsr::FrameStack> _stack;
    NSDictionary *_first;
    NSInteger _parts;
    double _seconds;   // of the exposures in the unfinished frame
}

- (instancetype)initWithParts:(NSInteger)parts {
    if ((self = [super init])) {
        _parts = std::max<NSInteger>(1, parts);
        _failed = @"";
    }
    return self;
}

static double AstroExposure(NSDictionary *frame) {
    return FirstDouble(FirstValueForKeys(EXIFMetadata(DictValue(frame, @"metadata")), @[
        (__bridge NSString *)kCGImagePropertyExifExposureTime, @"ExposureTime"]), 0.0);
}

// the first exposure's dictionary with the pixels of `n` of them, `seconds` long together
- (NSDictionary *)longFrame:(const std::vector<uint16_t> &)px exposures:(int)n seconds:(double)seconds path:(NSString *)path {
    NSData *d = [NSData dataWithBytesNoCopy:(void *)px.data() length:px.size() * 2 freeWhenDone:NO];
    if (n < 1 || ![d writeToFile:path options:0 error:nil]) {
        _failed = @"a long frame could not be saved";
        return nil;
    }
    NSDictionary *meta = DictValue(_first, @"metadata");
    NSMutableDictionary *m = [meta mutableCopy];
    NSMutableDictionary *exif = [EXIFMetadata(meta) mutableCopy], *dng = [DNGMetadata(meta) mutableCopy];
    if (!m || !exif || !dng) {
        _failed = @"a frame has no metadata";
        return nil;
    }
    const double iso = FirstDouble(FirstValueForKeys(exif, @[
        (__bridge NSString *)kCGImagePropertyExifISOSpeedRatings, @"ISOSpeedRatings"]), 0.0);
    exif[(__bridge NSString *)kCGImagePropertyExifExposureTime] = @(seconds);
    exif[(__bridge NSString *)kCGImagePropertyExifISOSpeedRatings] = @[@(std::max(1L, std::lround(iso / n)))];
    std::vector<double> np;
    CollectNumbers(FirstValueForKeys(dng, @[@"NoiseProfile"]), np);
    NSMutableArray *noise = [NSMutableArray array];
    for (double v : np) [noise addObject:@(v / n)];
    if (noise.count) dng[@"NoiseProfile"] = noise;
    m[(__bridge NSString *)kCGImagePropertyExifDictionary] = exif;
    m[(__bridge NSString *)kCGImagePropertyDNGDictionary] = dng;
    NSMutableDictionary *f = [_first mutableCopy];
    [f removeObjectForKey:@"data"];
    f[@"metadata"] = m;
    f[@"path"] = path;
    f[@"bytesPerRow"] = @(_stack->width() * 2);
    return f;
}

- (NSDictionary<NSString *, id> *)addFrame:(NSDictionary<NSString *, id> *)frame toPath:(NSString *)path {
    NSData *data = frame[@"data"];
    const int w = [frame[@"width"] intValue], h = [frame[@"height"] intValue], bpr = [frame[@"bytesPerRow"] intValue];
    if (![data isKindOfClass:NSData.class] || w <= 0 || h <= 0 || bpr < w * 2 || (bpr & 1) ||
        data.length < (NSUInteger)((size_t)bpr * (size_t)h) ||
        (_stack && (_stack->width() != w || _stack->height() != h))) {
        _failed = @"unexpected RAW frame";
        return nil;
    }
    if (!_stack) _stack.reset(new hhsr::FrameStack(w, h, (int)_parts));
    if (_stack->count() == 0) {
        NSMutableDictionary *f = [frame mutableCopy];
        [f removeObjectForKey:@"data"];
        _first = f;
        _seconds = 0;
    }
    _seconds += AstroExposure(frame);
    if (!_stack->add((const uint16_t *)data.bytes, (size_t)bpr / 2)) return nil;
    const int n = _stack->count();
    std::vector<uint16_t> px((size_t)w * h);
    _stack->take(px.data());
    return [self longFrame:px exposures:n seconds:_seconds path:path];
}

- (NSArray<NSDictionary<NSString *, id> *> *)finishWithPaths:(NSArray<NSString *> *)paths halves:(BOOL)halves {
    if (!_stack || _stack->count() < (halves ? 2 : 1) || paths.count < (halves ? 2u : 1u)) return @[];
    const int n = _stack->count();
    const double each_s = _seconds / n;
    std::vector<uint16_t> a((size_t)_stack->width() * _stack->height());
    NSMutableArray *out = [NSMutableArray array];
    if (halves) {
        std::vector<uint16_t> b(a.size());
        int each = 0;
        if (!_stack->take_halves(a.data(), b.data(), each)) return @[];
        NSDictionary *x = [self longFrame:a exposures:n - each seconds:each_s * (n - each) path:paths[0]];
        NSDictionary *y = [self longFrame:b exposures:each seconds:each_s * each path:paths[1]];
        if (x && y) [out addObjectsFromArray:@[x, y]];
    } else {
        _stack->take(a.data());
        NSDictionary *x = [self longFrame:a exposures:n seconds:each_s * n path:paths[0]];
        if (x) [out addObject:x];
    }
    return out;
}
@end

@implementation SRBridge

+ (NSInteger)maxMergeFrames {
    return (NSInteger)hhsr::kRcam61MaxFrames;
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
    // An import carries no captured EXIF (the engine copies the base DNG's own tags): no stale capture metadata on
    // its JPEG.
    g_capture_meta = CaptureMetaCache();
    g_capture_meta_path.clear();

    std::vector<std::string> vpaths;
    vpaths.reserve(paths.count);
    for (NSString *p in paths) vpaths.emplace_back(p.UTF8String);
    const bool want_rcam84 = Rcam84TakeRequest();

    const Config cfg = BurstConfig(scale, cropZoom, tuning);
    const ProgressFn cb = BurstProgress(progress);
    Image preview;
    @autoreleasepool {
        preview = process_burst_paths_to_dng(vpaths, cfg, std::string(outPath.UTF8String), cb);
        LogMergeReport(outPath);
    }
    if (preview.w <= 0) return NO;
    if (want_rcam84) {
        // the base frame (the merge's reference: its DNG) for the RCam 8.4 JPEG, while the file is still there
        hhsr::RcamBaseFrame base;
        std::string why;
        const bool ok = hhsr::rcam_base_from_dng(vpaths[MergedBaseIndex(vpaths.size())], cfg.scale, cfg.input_crop_zoom, base, &why);
        Rcam84StoreBase(base, ok, why, std::string(outPath.UTF8String));
    }

    SetLookLens(outPath, LensModelOfFile(vpaths[0]), cropZoom);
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

    const Config cfg = BurstConfig(scale, cropZoom, tuning);
    const ProgressFn cb = BurstProgress(progress);
    const bool want_rcam84 = Rcam84TakeRequest();

    NSArray<NSDictionary<NSString *, id> *> *heldFrames = frames;
    RawFrameLoaderFn loader =
        [heldFrames](int index, Config& work, bool is_reference, int crop_h, int crop_w) {
            @autoreleasepool {
                if (index < 0 || index >= (int)heldFrames.count) return Image();
                NSDictionary *frame = heldFrames[(NSUInteger)index];
                if (![frame isKindOfClass:NSDictionary.class]) return Image();
                return DecodeRawFrameDictionary(frame, work, is_reference, crop_h, crop_w);
            }
        };

    Image preview;
    @autoreleasepool {
        preview = process_burst_loader_to_dng((int)frames.count, loader, cfg,
                                              std::string(outPath.UTF8String), cb);
        LogMergeReport(outPath);
    }
    if (preview.w <= 0) return NO;
    if (want_rcam84) {
        // the base frame (the merge's reference: its pixels + metadata) for the RCam 8.4 JPEG, while the capture still exists
        Rcam84KeepBaseFromFrame(frames[MergedBaseIndex(frames.count)], cfg.scale, cfg.input_crop_zoom, std::string(outPath.UTF8String));
    }

    {
        // a 2x-mode frame is itself a centred crop of the sensor ("captureCrop")
        NSNumber *cc = [frames.firstObject isKindOfClass:NSDictionary.class] ? frames.firstObject[@"captureCrop"] : nil;
        const float capture_crop = [cc isKindOfClass:NSNumber.class] ? std::max(1.f, cc.floatValue) : 1.f;
        SetLookLens(outPath, g_capture_meta.lens_model, capture_crop * std::max(1.f, cropZoom));
    }
    // The capture succeeded and wrote `outPath`; let the JPEG exporter attach this shot's EXIF (matched by path in
    // BuildJpegExportOpts).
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

+ (NSNumber *)nightProtectedExposure:(NSDictionary<NSString *, id> *)frame
                             metered:(double)metered
                       frameExposure:(double)frameExposure
                               level:(float *)level {
    @autoreleasepool {
        NSData *data = frame[@"data"];
        NSNumber *wn = frame[@"width"], *hn = frame[@"height"], *bn = frame[@"bytesPerRow"];
        if (![data isKindOfClass:NSData.class] || ![wn isKindOfClass:NSNumber.class] ||
            ![hn isKindOfClass:NSNumber.class] || ![bn isKindOfClass:NSNumber.class]) return nil;
        const int w = wn.intValue, h = hn.intValue, bpr = bn.intValue;
        if (w <= 0 || h <= 0 || bpr < w * 2 || (bpr & 1) || data.length < (NSUInteger)((size_t)bpr * (size_t)h)) return nil;
        hhsr::RcamRawMeta md;
        std::string why;
        if (!Rcam84RawMetaFromFrame(frame, md, why)) return nil;
        const float v = nightmode::highlight_level((const uint16_t *)data.bytes, w, h, bpr / 2, md.black_level, md.white_level);
        if (v < 0.f) return nil;
        if (level) *level = v;
        return @(nightmode::protected_exposure(metered, frameExposure, v));
    }
}

+ (NSDictionary<NSString *, id> *)planAstroShot:(NSDictionary<NSString *, id> *)frame
                                          input:(NSDictionary<NSString *, NSNumber *> *)input
                                            why:(NSString * _Nullable * _Nullable)why {
    @autoreleasepool {
        auto fail = [&](const std::string &s) -> NSDictionary * {
            if (why) *why = [NSString stringWithUTF8String:(s.empty() ? "no plan" : s.c_str())];
            return nil;
        };
        NSString *lib = Rcam71LibraryPath(NO);
        if (!lib || ![NSFileManager.defaultManager fileExistsAtPath:lib]) return fail("the 7.1 library is not imported");
        NSData *data = frame[@"data"];
        const int w = [frame[@"width"] intValue], h = [frame[@"height"] intValue], bpr = [frame[@"bytesPerRow"] intValue];
        if (![data isKindOfClass:NSData.class] || w <= 0 || h <= 0 || bpr < w * 2 || (bpr & 1) ||
            data.length < (NSUInteger)((size_t)bpr * (size_t)h)) return fail("the metering frame cannot be read");
        hhsr::RcamRawMeta md;
        std::string e;
        if (!Rcam84RawMetaFromFrame(frame, md, e)) return fail(e);
        hhsr::RcamMergeView v;
        hhsr::RcamBaseFrame base;
        if (!hhsr::rcam_merge_view(w, h, 0, 0, w, h, md.cfa, 1.f, 1.f, 1.f, 1.f, v, &e) ||
            !hhsr::rcam_base_from_raw((const uint16_t *)data.bytes, (size_t)bpr / 2, md, v, "metering frame", base, &e)) return fail(e);
        hhsr::AstroDevice d;
        d.min_exposure_s = input[@"min_exposure_s"].doubleValue;
        d.max_exposure_s = input[@"max_exposure_s"].doubleValue;
        d.min_iso = input[@"min_iso"].floatValue;
        d.max_iso = input[@"max_iso"].floatValue;
        const hhsr::AstroPlan p = hhsr::astro_plan(lib.UTF8String, base, d, input[@"target_offset_ev"].floatValue);
        if (!p.ok) return fail(p.why);
        return @{@"frames": @(p.frames), @"parts": @(p.parts), @"part_s": @(p.part_s), @"iso": @(p.iso),
                 @"frame_s": @(p.frame_s), @"dark": @(p.dark), @"note": [NSString stringWithUTF8String:p.note.c_str()] ?: @""};
    }
}

+ (NSDictionary<NSString *, id> *)nightImageMotion:(NSDictionary<NSString *, id> *)first
                                           second:(NSDictionary<NSString *, id> *)second
                                     milliseconds:(double)ms {
    @autoreleasepool {
        NSData *a = first[@"data"], *b = second[@"data"];
        const int w = [first[@"width"] intValue], h = [first[@"height"] intValue], bpr = [first[@"bytesPerRow"] intValue];
        if (![a isKindOfClass:NSData.class] || ![b isKindOfClass:NSData.class] || w <= 0 || h <= 0 || bpr < w * 2 || (bpr & 1) ||
            [second[@"width"] intValue] != w || [second[@"height"] intValue] != h || [second[@"bytesPerRow"] intValue] != bpr ||
            a.length < (NSUInteger)((size_t)bpr * (size_t)h) || b.length < (NSUInteger)((size_t)bpr * (size_t)h)) return nil;
        hhsr::RcamRawMeta md;
        std::string why;
        if (!Rcam84RawMetaFromFrame(first, md, why)) return nil;
        const nightmode::ImageMotion r = nightmode::image_motion((const uint16_t *)a.bytes, (const uint16_t *)b.bytes, w, h, bpr / 2,
                                                                 md.black_level, md.white_level, ms);
        return @{@"ok": @(r.ok), @"subject": @(r.subject), @"hand": @(r.hand),
                 @"note": [NSString stringWithUTF8String:(r.ok ? r.note : "picture motion: " + r.note).c_str()] ?: @""};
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
    m.short_tet_ms = (float)num(@"short_tet_ms", 0);
    nightmode::Device d;
    d.min_exposure_s = num(@"min_exposure_s", 0);
    d.max_exposure_s = num(@"max_exposure_s", 0);
    d.min_iso = (float)num(@"min_iso", 0);
    d.max_iso = (float)num(@"max_iso", 0);
    d.focal_px = (float)num(@"focal_px", 0);
    nightmode::ImageMotion im;   // subject_px_ms: from nightImageMotion, when it was measured
    im.ok = input[@"subject_px_ms"] != nil;
    im.subject = (float)std::max(0.0, num(@"subject_px_ms", 0));
    const nightmode::Shot s = nightmode::plan_shot(m, d, (float)num(@"gyro_rad_s", -1), num(@"tripod", 0) > 0.5, &im);
    if (!s.ok || s.frames < 1) {
        if (why) *why = [NSString stringWithUTF8String:(s.why.empty() ? "no plan" : s.why.c_str())];
        return nil;
    }
    return @{
        @"frames": @(s.frames),
        @"exposure_s": @(s.exposure_s),
        @"iso": @(s.iso),
        @"tet_ms": @(s.tet_ms),
        @"under_ev": @(s.under_ev),
        @"clamped": @(s.clamped),
        @"note": [NSString stringWithUTF8String:s.note.c_str()] ?: @"",
    };
}

// Properties for CGImageDestinationAddImage: the compression quality, plus -- when dngPath is the just-finished
// capture (g_capture_meta_path) -- Make/Model/ISO/shutter/aperture/focal length/lens/date, so the JPEG carries the same
// metadata the DNG does. No match (e.g. an imported/older file) just means no camera metadata on the JPEG; quality is
// always set.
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

// Frees the vector a data provider was given ownership of, below.
static void ReleaseRGB8Backing(void* info, const void* /*data*/, size_t /*size*/) {
    delete static_cast<hhsr::Pixels8*>(info);
}

// Wrap interleaved 8-bit sRGB in a CGImage. The caller owns the returned ref.
//
// The pixels are MOVED in, not copied: at 48MP this buffer is 145MB, and handing CoreGraphics a copy would hold 290MB
// for as long as both were alive. The vector goes onto the heap and the data provider owns it from there --
// CGImageCreate retains the provider, and the callback above frees the vector when the image is released.
static CGImageRef CGImageFromRGB8(hhsr::Pixels8&& rgb, int W, int H) {
    if (W <= 0 || H <= 0 || rgb.size() < (size_t)W * (size_t)H * 3u) return NULL;
    CGColorSpaceRef cs = CGColorSpaceCreateWithName(kCGColorSpaceSRGB);
    if (!cs) cs = CGColorSpaceCreateDeviceRGB();
    if (!cs) return NULL;
    auto* owned = new hhsr::Pixels8(std::move(rgb));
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

+ (BOOL)exportHDRJPEGFromLinearDNG:(NSString *)dngPath toPath:(NSString *)jpgPath
                         fullWidth:(NSInteger)fullWidth fullHeight:(NSInteger)fullHeight {
    if (dngPath.length == 0 || jpgPath.length == 0) return NO;

    hhsr::Pixels8 srgb;
    int W = 0, H = 0, orientation = 1;
    if (!hhsr::photo_look_from_dng(std::string(dngPath.UTF8String), LookParamsFor(dngPath),
                                   srgb, W, H, orientation)) {
        return NO;
    }

    hhsr::RcamJpegOptions size;
    size.full_w = (int)fullWidth;
    size.full_h = (int)fullHeight;
    if (size.enlarges(W, H)) {
        // Lanczos-3 only: this look does no sharpening, and RAISR sharpens
        std::vector<uint8_t> up;
        std::string err;
        if (f84::enlarge_rgb8(nullptr, false, srgb.data(), W, H, size.full_w, size.full_h, up, err)) {
            srgb.assign(up.begin(), up.end());
            W = size.full_w;
            H = size.full_h;
        }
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
    // 0.99: all of 0.92 upward keep 4:4:4 (ImageIO only drops to 4:2:0 below ~0.90), so this is purely the
    // quantization tables -- exactly where a merge shows its losses: ringing around the high-contrast edges the merge
    // exists to recover.
    NSMutableDictionary* opts =
        [BuildJpegExportOpts(dngPath, 0.99f) mutableCopy];
    // Carry the DNG's orientation. Without it a portrait capture exports as a landscape JPEG lying on its side.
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

+ (NSString *)importRcam84LibraryFromPath:(NSString *)path {
    NSString *dst = Rcam84LibraryPath(YES);
    if (!dst || path.length == 0) return @"Library: not installed";
    std::string status;
    const auto r = rcam84::import_library(path.UTF8String, dst.UTF8String, &status);
    if (r == rcam84::LibImportResult::Installed) {
        NSURL *u = [NSURL fileURLWithPath:dst];
        [u setResourceValue:@YES forKey:NSURLIsExcludedFromBackupKey error:nil];
    }
    return [NSString stringWithFormat:@"Library: %s", status.c_str()];
}

+ (NSString *)rcam84LibraryStatus {
    NSString *p = Rcam84LibraryPath(NO);
    if (!p) return @"Library: not installed";
    return [NSString stringWithFormat:@"Library: %s", rcam84::library_status(p.UTF8String).c_str()];
}

+ (BOOL)rcam84LibraryInstalled {
    NSString *p = Rcam84LibraryPath(NO);
    return p && [NSFileManager.defaultManager fileExistsAtPath:p];
}

+ (NSString *)importRcam71LibraryFromPath:(NSString *)path {
    NSString *dst = Rcam71LibraryPath(YES);
    if (!dst || path.length == 0) return @"Library: not installed";
    std::string status;
    if (rcam84::import_library71(path.UTF8String, dst.UTF8String, &status) == rcam84::LibImportResult::Installed) {
        NSURL *u = [NSURL fileURLWithPath:dst];
        [u setResourceValue:@YES forKey:NSURLIsExcludedFromBackupKey error:nil];
    }
    return [NSString stringWithFormat:@"Library: %s", status.c_str()];
}

+ (NSString *)rcam71LibraryStatus {
    NSString *p = Rcam71LibraryPath(NO);
    if (!p) return @"Library: not installed";
    return [NSString stringWithFormat:@"Library: %s", rcam84::library71_status(p.UTF8String).c_str()];
}

+ (BOOL)rcam71LibraryInstalled {
    NSString *p = Rcam71LibraryPath(NO);
    return p && [NSFileManager.defaultManager fileExistsAtPath:p];
}

+ (void)setRcam84JPEGRequested:(BOOL)requested {
    std::lock_guard<std::mutex> lk(g_rcam84_mu);
    g_rcam84_requested = requested;
}

+ (void)releaseRcam84BaseFrame {
    std::lock_guard<std::mutex> lk(g_rcam84_mu);
    g_rcam84_base.clear();
    g_rcam84_base_dng.clear();
    g_rcam84_base_why.clear();
}

+ (NSString *)rcam84LastJPEGNote {
    std::lock_guard<std::mutex> lk(g_rcam84_mu);
    return [NSString stringWithUTF8String:g_rcam84_note.c_str()] ?: @"";
}

+ (BOOL)exportRcam84JPEGFromLinearDNG:(NSString *)dngPath toPath:(NSString *)jpgPath
                            fullWidth:(NSInteger)fullWidth fullHeight:(NSInteger)fullHeight {
    return ExportFinishedJPEG(dngPath, jpgPath, false, (int)fullWidth, (int)fullHeight);
}

+ (BOOL)exportRcam71JPEGFromLinearDNG:(NSString *)dngPath toPath:(NSString *)jpgPath
                            fullWidth:(NSInteger)fullWidth fullHeight:(NSInteger)fullHeight {
    return ExportFinishedJPEG(dngPath, jpgPath, true, (int)fullWidth, (int)fullHeight);
}

+ (nullable UIImage *)embedJPEGPreviewInDNG:(NSString *)dngPath maxSide:(NSInteger)maxSide {
    if (dngPath.length == 0) return nil;
    if (maxSide < 256) maxSide = 256;

    // The SAME render as the JPG export (photo_look), downscaled: the preview Photos shows for a DNG-only asset
    // (ImageIO cannot decode a LinearRaw IFD0 itself), the in-app thumbnail and a JPG export of the same capture agree.
    hhsr::Pixels8 full;
    int W = 0, H = 0, orientation = 1;
    if (!hhsr::photo_look_from_dng(std::string(dngPath.UTF8String), LookParamsFor(dngPath),
                                   full, W, H, orientation) ||
        W <= 0 || H <= 0) {
        return nil;
    }
    // The preview carries no orientation of its own: the DNG's IFD0 Orientation governs how a reader presents it,
    // and tagging the SubIFD as well would rotate it twice.
    (void)orientation;

    const int long_side = std::max(W, H);
    const float scale = (long_side > (int)maxSide)
        ? ((float)maxSide / (float)long_side) : 1.f;
    const int ow = std::max(1, (int)std::lround(W * scale));
    const int oh = std::max(1, (int)std::lround(H * scale));

    hhsr::Pixels8 srgb;
    if (ow == W && oh == H) {
        srgb = std::move(full);
    } else {
        // Box average, not point sampling: averaging the footprint keeps fine detail from aliasing into moire.
        srgb.resize((size_t)ow * (size_t)oh * 3u);
        std::vector<int> cx0((size_t)ow), cx1((size_t)ow);   // each output column's source columns
        for (int x = 0; x < ow; ++x) {
            cx0[(size_t)x] = (int)((double)x * W / (double)ow);
            cx1[(size_t)x] = std::min(W, std::max(cx0[(size_t)x] + 1, (int)((double)(x + 1) * W / (double)ow)));
        }
        hhsr::parallel_rows(oh, 0, [&](int y) {
            const int y0 = (int)((double)y * H / (double)oh);
            const int y1 = std::min(H, std::max(y0 + 1,
                                    (int)((double)(y + 1) * H / (double)oh)));
            for (int x = 0; x < ow; ++x) {
                const int x0 = cx0[(size_t)x], x1 = cx1[(size_t)x];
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
