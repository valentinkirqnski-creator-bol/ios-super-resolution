#import "SRBridge.h"
#import <UIKit/UIKit.h>
#import <ImageIO/ImageIO.h>
#import <CoreGraphics/CoreGraphics.h>
#import <Metal/Metal.h>

#include <sys/utsname.h>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <string>
#include <vector>

#include "core/types.h"
#include "core/gcam84/sabre/sabre84_app.h"
#include "core/gcam84/sabre/sabre84_libimport.h"

using namespace hhsr;

// Why GCam 8.4 SABRE did not run for the last burst (shown by the app); empty = it ran.
static std::string g_gcam84_last_why;
// Why the GCam 8.4 finishing (JPEG) failed for the last burst although SABRE ran; empty = JPEG written / not requested.
static std::string g_gcam84_last_finish_error;
// File name of the last report in Documents (<timestamp>_gcam84_error.txt, else _gcam84_diag.txt); empty = none.
static std::string g_gcam84_last_report;
// Every file the last run wrote (hhsr::gcam84_last_outputs(), save order); empty when nothing was written.
static std::vector<Gcam84Output> g_gcam84_last_outputs;
// Stress test: the robustness-OFF run's preview (hhsr::gcam84_last_preview_off()); empty Image otherwise. Kept as the
// engine's Image (a C++ value, no ObjC ownership rules) and converted to a UIImage when asked for.
static Image g_gcam84_last_preview_off;

// The engine's preview (sRGB-encoded RGB, 0..1) as a UIImage.
static UIImage *UIImageFromPreview(const Image &preview) {
    if (preview.h <= 0 || preview.w <= 0 || preview.c < 3) return nil;
    const int w = preview.w, h = preview.h;
    std::vector<uint8_t> rgba((size_t)w * h * 4);
    for (int y = 0; y < h; ++y) {
        for (int x = 0; x < w; ++x) {
            const size_t o = ((size_t)y * w + x) * 4;
            for (int ch = 0; ch < 3; ++ch) {
                const float v = std::min(1.f, std::max(0.f, preview.at(y, x, ch)));
                rgba[o + (size_t)ch] = (uint8_t)std::lround(v * 255.f);
            }
            rgba[o + 3] = 255;
        }
    }
    CGColorSpaceRef cs = CGColorSpaceCreateWithName(kCGColorSpaceSRGB);
    if (!cs) cs = CGColorSpaceCreateDeviceRGB();
    NSData *nsData = [NSData dataWithBytes:rgba.data() length:rgba.size()];
    CGDataProviderRef provider = CGDataProviderCreateWithCFData((__bridge CFDataRef)nsData);
    CGImageRef cg = CGImageCreate(w, h, 8, 32, (size_t)w * 4, cs, kCGBitmapByteOrder32Big | kCGImageAlphaPremultipliedLast,
                                  provider, NULL, false, kCGRenderingIntentDefault);
    UIImage *img = cg ? [UIImage imageWithCGImage:cg] : nil;
    if (cg) CGImageRelease(cg);
    CGDataProviderRelease(provider);
    CGColorSpaceRelease(cs);
    return img;
}

// Application Support/gcam84/libgcastartup.so: the user-imported Google Camera 8.4.167 library (never in the bundle).
static NSString *Gcam84LibraryPath(BOOL create_dir) {
    NSURL *dir = [[NSFileManager.defaultManager URLsForDirectory:NSApplicationSupportDirectory inDomains:NSUserDomainMask]
                     .firstObject URLByAppendingPathComponent:@"gcam84" isDirectory:YES];
    if (!dir) return nil;
    if (create_dir) [NSFileManager.defaultManager createDirectoryAtURL:dir withIntermediateDirectories:YES attributes:nil error:nil];
    return [dir URLByAppendingPathComponent:@"libgcastartup.so"].path;
}

static void ApplyTuningParams(NSDictionary<NSString *, NSNumber *> *tuning, Config &cfg) {
    if (tuning) {
        if (tuning[@"gcam84_sabre_save_mask"]) cfg.gcam84_sabre_save_mask = tuning[@"gcam84_sabre_save_mask"].boolValue;
        if (tuning[@"gcam84_sabre_jpeg"]) cfg.gcam84_sabre_jpeg = tuning[@"gcam84_sabre_jpeg"].boolValue;
        if (tuning[@"gcam84_frame_selection"]) cfg.gcam84_frame_selection = tuning[@"gcam84_frame_selection"].boolValue;
        if (tuning[@"gcam84_robustness"]) cfg.gcam84_robustness = tuning[@"gcam84_robustness"].boolValue;
        if (tuning[@"gcam84_stress"]) cfg.gcam84_stress = tuning[@"gcam84_stress"].boolValue;
        if (tuning[@"gcam84_rob_mult_rgb"]) cfg.gcam84_rob_mult_rgb = tuning[@"gcam84_rob_mult_rgb"].floatValue;
        if (tuning[@"gcam84_rob_mult_green"]) cfg.gcam84_rob_mult_green = tuning[@"gcam84_rob_mult_green"].floatValue;
        if (tuning[@"gcam84_rob_boost"]) cfg.gcam84_rob_boost = tuning[@"gcam84_rob_boost"].floatValue;
        if (tuning[@"gcam84_rob_boost_var"]) cfg.gcam84_rob_boost_var = tuning[@"gcam84_rob_boost_var"].floatValue;
        if (tuning[@"gcam84_rob_motion_factor"]) cfg.gcam84_rob_motion_factor = tuning[@"gcam84_rob_motion_factor"].floatValue;
        if (tuning[@"gcam84_rob_unb_factor"]) cfg.gcam84_rob_unb_factor = tuning[@"gcam84_rob_unb_factor"].floatValue;
        if (tuning[@"gcam84_rob_unb_scale"]) cfg.gcam84_rob_unb_scale = tuning[@"gcam84_rob_unb_scale"].floatValue;
        if (tuning[@"gcam84_rob_unb_offset"]) cfg.gcam84_rob_unb_offset = tuning[@"gcam84_rob_unb_offset"].floatValue;
        if (tuning[@"gcam84_rob_fvs_green"]) cfg.gcam84_rob_fvs_green = tuning[@"gcam84_rob_fvs_green"].floatValue;
        if (tuning[@"gcam84_rob_fvs_rgb"]) cfg.gcam84_rob_fvs_rgb = tuning[@"gcam84_rob_fvs_rgb"].floatValue;
        if (tuning[@"gcam84_rob_green_ratio"]) cfg.gcam84_rob_green_ratio = tuning[@"gcam84_rob_green_ratio"].floatValue;
        if (tuning[@"gcam84_rob_dilate_bias"]) cfg.gcam84_rob_dilate_bias = tuning[@"gcam84_rob_dilate_bias"].floatValue;
        if (tuning[@"gcam84_rob_dilate_div"]) cfg.gcam84_rob_dilate_div = tuning[@"gcam84_rob_dilate_div"].floatValue;
        if (tuning[@"gcam84_rob_noise_mult"]) cfg.gcam84_rob_noise_mult = tuning[@"gcam84_rob_noise_mult"].floatValue;
        if (tuning[@"gcam84_rob_wscale_mult"]) cfg.gcam84_rob_wscale_mult = tuning[@"gcam84_rob_wscale_mult"].floatValue;
        if (tuning[@"gcam84_stress_p"]) cfg.gcam84_stress_p = tuning[@"gcam84_stress_p"].floatValue;
        if (tuning[@"gcam84_stress_sigma"]) cfg.gcam84_stress_sigma = tuning[@"gcam84_stress_sigma"].floatValue;
        // GCam's 2x digital zoom (centre crop), RAISR x2 after the finishing (12 MP pill only), the non-Google global
        // pre-alignment, and the capture's OIS state (recorded in the DNG provenance and the diagnostics)
        if (tuning[@"gcam84_zoom2x"]) cfg.gcam84_zoom2x = tuning[@"gcam84_zoom2x"].boolValue;
        if (tuning[@"gcam84_raisr"]) cfg.gcam84_raisr = tuning[@"gcam84_raisr"].boolValue;
        if (tuning[@"gcam84_nightsight"]) cfg.gcam84_nightsight = tuning[@"gcam84_nightsight"].boolValue;
        if (tuning[@"gcam84_prealign"]) cfg.gcam84_prealign = tuning[@"gcam84_prealign"].boolValue;
        if (tuning[@"gcam84_align88"]) cfg.gcam84_align88 = tuning[@"gcam84_align88"].boolValue;
        if (tuning[@"gcam84_align88_grid"]) cfg.gcam84_align88_grid = tuning[@"gcam84_align88_grid"].boolValue;
        if (tuning[@"gcam84_unblocker_off"]) cfg.gcam84_unblocker_off = tuning[@"gcam84_unblocker_off"].boolValue;
        if (tuning[@"gcam84_alg6"]) cfg.gcam84_alg6 = tuning[@"gcam84_alg6"].boolValue;
        if (tuning[@"gcam84_ois"]) cfg.gcam84_ois = tuning[@"gcam84_ois"].intValue;
        if (tuning[@"gcam84_ois_active_frames"]) cfg.gcam84_ois_active_frames = tuning[@"gcam84_ois_active_frames"].intValue;
        if (tuning[@"gcam84_ois_frames"]) cfg.gcam84_ois_frames = tuning[@"gcam84_ois_frames"].intValue;
        // Merge kernel overrides (-1 = GCam auto), alignment tile (0 = GCam auto), JPEG look (1 = GCam)
        if (tuning[@"gcam84_k_detail"]) cfg.gcam84_k_detail = tuning[@"gcam84_k_detail"].floatValue;
        if (tuning[@"gcam84_k_denoise"]) cfg.gcam84_k_denoise = tuning[@"gcam84_k_denoise"].floatValue;
        if (tuning[@"gcam84_k_stretch"]) cfg.gcam84_k_stretch = tuning[@"gcam84_k_stretch"].floatValue;
        if (tuning[@"gcam84_k_shrink"]) cfg.gcam84_k_shrink = tuning[@"gcam84_k_shrink"].floatValue;
        if (tuning[@"gcam84_align_tile"]) cfg.gcam84_align_tile = tuning[@"gcam84_align_tile"].intValue;
        // Wronski merge (commit 88759c3's kernel regression in place of SABRE's merge; fixed k values)
        if (tuning[@"gcam84_wronski"]) cfg.gcam84_wronski = tuning[@"gcam84_wronski"].boolValue;
        if (tuning[@"gcam84_wronski_resolve"]) cfg.gcam84_wronski_resolve = tuning[@"gcam84_wronski_resolve"].boolValue;
        if (tuning[@"gcam84_wronski_k_detail"]) cfg.gcam84_wronski_k_detail = tuning[@"gcam84_wronski_k_detail"].floatValue;
        if (tuning[@"gcam84_wronski_k_denoise"]) cfg.gcam84_wronski_k_denoise = tuning[@"gcam84_wronski_k_denoise"].floatValue;
        if (tuning[@"gcam84_wronski_k_stretch"]) cfg.gcam84_wronski_k_stretch = tuning[@"gcam84_wronski_k_stretch"].floatValue;
        if (tuning[@"gcam84_wronski_k_shrink"]) cfg.gcam84_wronski_k_shrink = tuning[@"gcam84_wronski_k_shrink"].floatValue;
        if (tuning[@"gcam84_look_saturation"]) cfg.gcam84_look_saturation = tuning[@"gcam84_look_saturation"].floatValue;
        if (tuning[@"gcam84_look_contrast"]) cfg.gcam84_look_contrast = tuning[@"gcam84_look_contrast"].floatValue;
        if (tuning[@"gcam84_nr_luma"]) cfg.gcam84_nr_luma = tuning[@"gcam84_nr_luma"].floatValue;
        if (tuning[@"gcam84_nr_chroma"]) cfg.gcam84_nr_chroma = tuning[@"gcam84_nr_chroma"].floatValue;
    }
    // Google's 8.4.167 library the user imported in Settings (md5-checked by the engine; empty = not installed) and
    // the bundled GPU-model tables
    NSString *lib = Gcam84LibraryPath(NO);
    NSString *alu = [[NSBundle mainBundle] pathForResource:@"sabre84_alu" ofType:@"bin"];
    if (lib && [NSFileManager.defaultManager fileExistsAtPath:lib]) cfg.gcam84_lib_path = lib.UTF8String;
    if (alu) cfg.gcam84_alu_path = alu.UTF8String;
}

static std::string NSStringToStd(id value) {
    if (![value isKindOfClass:NSString.class]) return std::string();
    const char *s = [(NSString *)value UTF8String];
    return s ? std::string(s) : std::string();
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

static void CollectNumbers(id obj, std::vector<double> &out) {
    if (!obj || obj == (id)kCFNull) return;
    if ([obj isKindOfClass:NSNumber.class]) {
        out.push_back([(NSNumber *)obj doubleValue]);
    } else if ([obj isKindOfClass:NSArray.class]) {
        for (id item in (NSArray *)obj) CollectNumbers(item, out);
    }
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

// The base frame's capture metadata: camera make / model, orientation and colour matrix for the output DNG's IFD0
// (Config), and what the reference reads from a DNG (AsShotNeutral, NoiseProfile, BlackLevel, WhiteLevel, CFA) for
// the engine (meta). Returns false with *why when the metadata the engine needs is missing.
static bool FillBaseFrameMetadata(NSDictionary *frame, Config &cfg, Gcam84CaptureMeta &meta, std::string *why) {
    NSDictionary *metadata = DictValue(frame, @"metadata");
    NSDictionary *dng = DNGMetadata(metadata);
    NSDictionary *tiff = TIFFMetadata(metadata);

    cfg.camera_make = NSStringToStd(FirstValueForKeys(tiff, @[(__bridge NSString *)kCGImagePropertyTIFFMake, @"Make"]));
    cfg.camera_model = NSStringToStd(FirstValueForKeys(tiff, @[(__bridge NSString *)kCGImagePropertyTIFFModel, @"Model"]));
    id orientation = FirstValueForKeys(metadata, @[(__bridge NSString *)kCGImagePropertyOrientation, @"Orientation"]);
    if (!orientation) orientation = FirstValueForKeys(tiff, @[@"Orientation"]);
    if ([orientation isKindOfClass:NSNumber.class]) cfg.orientation = [(NSNumber *)orientation intValue];
    std::vector<double> color;
    CollectNumbers(FirstValueForKeys(dng, @[@"ColorMatrix1", @"ColorMatrix2"]), color);
    if (color.size() >= 9) {
        cfg.has_color_matrix = true;
        for (int i = 0; i < 9; ++i) cfg.color_matrix[i] = (float)color[(size_t)i];
    }

    NSArray *cfa = frame[@"cfa"];
    if ([cfa isKindOfClass:NSArray.class] && cfa.count >= 4) {
        for (int i = 0; i < 2; ++i)
            for (int j = 0; j < 2; ++j) meta.cfa[i][j] = std::max(0, std::min(2, [cfa[(NSUInteger)(i * 2 + j)] intValue]));
    }
    std::vector<double> n, np, bl, wl;
    CollectNumbers(FirstValueForKeys(dng, @[@"AsShotNeutral"]), n);
    CollectNumbers(FirstValueForKeys(dng, @[@"NoiseProfile"]), np);
    CollectNumbers(FirstValueForKeys(dng, @[@"BlackLevel"]), bl);
    CollectNumbers(FirstValueForKeys(dng, @[@"WhiteLevel"]), wl);
    if (n.size() < 3 || np.size() < 2) {
        if (why) *why = "the capture metadata lacks AsShotNeutral / NoiseProfile";
        return false;
    }
    for (int c = 0; c < 3; ++c) meta.neutral[c] = n[(size_t)c];
    meta.noise_s = np[0];
    meta.noise_o = np[1];
    for (int s = 0; s < 4; ++s) meta.black[s] = bl.empty() ? 0.f : (float)bl[bl.size() >= 4 ? (size_t)s : 0];
    double white = wl.empty() ? 65535.0 : wl[0];
    if (!(white > 0.0) || !std::isfinite(white)) white = 65535.0;
    meta.white = (int)std::lround(white);
    return true;
}

// GCam 8.4 SABRE on captured raw buffers: the reference reads 16-bit samples and the DNG tags (AsShotNeutral,
// NoiseProfile, BlackLevel, WhiteLevel, ExposureTime, ISO); here they come from the capture's own metadata.
static Image ProcessRawFramesGcam84Sabre(NSArray<NSDictionary<NSString *, id> *> *frames, Config &cfg,
                                         const std::string &out, const ProgressFn &cb, std::string *why,
                                         std::string *finish_error) {
    std::vector<Gcam84CaptureFrame> in;
    std::vector<NSData *> keep;   // keeps mapped file data alive
    Gcam84CaptureMeta meta;
    for (NSUInteger k = 0; k < frames.count && k < 8; ++k) {
        NSDictionary *frame = frames[k];
        if (![frame isKindOfClass:NSDictionary.class]) {
            if (why) *why = "bad frame";
            return Image();
        }
        NSData *data = frame[@"data"];
        if (![data isKindOfClass:NSData.class]) {
            NSString *path = frame[@"path"];
            if ([path isKindOfClass:NSString.class])
                data = [NSData dataWithContentsOfFile:path options:NSDataReadingMappedIfSafe error:nil];
        }
        NSNumber *wn = frame[@"width"];
        NSNumber *hn = frame[@"height"];
        NSNumber *bn = frame[@"bytesPerRow"];
        if (![data isKindOfClass:NSData.class] || ![wn isKindOfClass:NSNumber.class] || ![hn isKindOfClass:NSNumber.class] ||
            ![bn isKindOfClass:NSNumber.class] || data.length < (NSUInteger)bn.integerValue * (NSUInteger)hn.integerValue) {
            if (why) *why = "raw buffer missing";
            return Image();
        }
        keep.push_back(data);
        Gcam84CaptureFrame f;
        f.data = (const uint8_t *)data.bytes;
        f.w = wn.intValue;
        f.h = hn.intValue;
        f.bytes_per_row = bn.intValue;
        NSDictionary *exif = EXIFMetadata(DictValue(frame, @"metadata"));
        std::vector<double> v;
        CollectNumbers(FirstValueForKeys(exif, @[(__bridge NSString *)kCGImagePropertyExifExposureTime, @"ExposureTime"]), v);
        f.exposure_s = v.empty() ? 0.0 : v[0];
        v.clear();
        CollectNumbers(FirstValueForKeys(exif, @[(__bridge NSString *)kCGImagePropertyExifISOSpeedRatings, @"ISOSpeedRatings"]), v);
        f.iso = v.empty() ? 0 : (int)std::lround(v[0]);
        in.push_back(f);
        if (k == 0 && !FillBaseFrameMetadata(frame, cfg, meta, why)) return Image();
    }
    return process_burst_gcam84_sabre_capture(in, meta, cfg, out, cb, why, finish_error);
}

static ProgressFn MakeProgress(void (^progress)(NSString *, float)) {
    if (!progress) return nullptr;
    return [progress](const std::string &stage, float f) {
        @autoreleasepool {
            NSString *s = [NSString stringWithUTF8String:stage.c_str()];
            progress(s ? s : @"", f);
        }
    };
}

static NSString *StdToNSString(const std::string &s) {
    if (s.empty()) return @"";
    NSString *r = [NSString stringWithUTF8String:s.c_str()];
    return r ? r : @"";
}

// The input as the report lists it: captured raw buffers (size, stride, exposure, ISO) ...
static std::string DescribeRawFrames(NSArray<NSDictionary<NSString *, id> *> *frames) {
    NSMutableString *s = [NSMutableString stringWithFormat:@"%lu captured raw frames (the first 8 are used)",
                                                           (unsigned long)frames.count];
    NSUInteger k = 0;
    for (NSDictionary *frame in frames) {
        if (![frame isKindOfClass:NSDictionary.class]) {
            [s appendFormat:@"\n  frame %lu: not a dictionary", (unsigned long)k++];
            continue;
        }
        NSDictionary *exif = EXIFMetadata(DictValue(frame, @"metadata"));
        std::vector<double> e, iso;
        CollectNumbers(FirstValueForKeys(exif, @[(__bridge NSString *)kCGImagePropertyExifExposureTime, @"ExposureTime"]), e);
        CollectNumbers(FirstValueForKeys(exif, @[(__bridge NSString *)kCGImagePropertyExifISOSpeedRatings, @"ISOSpeedRatings"]), iso);
        id w = frame[@"width"];
        id h = frame[@"height"];
        id b = frame[@"bytesPerRow"];
        [s appendFormat:@"\n  frame %lu: %@ x %@, %@ bytes/row, exposure %g s, ISO %g, %@", (unsigned long)k++,
                        w ? w : @"?", h ? h : @"?", b ? b : @"?", e.empty() ? 0.0 : e[0], iso.empty() ? 0.0 : iso[0],
                        [frame[@"data"] isKindOfClass:NSData.class] ? @"in memory" : @"file"];
    }
    return std::string(s.UTF8String ? s.UTF8String : "");
}

// ... or DNG files (name, size).
static std::string DescribeDNGs(NSArray<NSString *> *paths) {
    NSMutableString *s = [NSMutableString stringWithFormat:@"%lu DNG files (the first 8 are used)", (unsigned long)paths.count];
    NSUInteger k = 0;
    for (NSString *p in paths) {
        NSDictionary *a = [NSFileManager.defaultManager attributesOfItemAtPath:p error:nil];
        [s appendFormat:@"\n  frame %lu: %@ (%llu bytes)", (unsigned long)k++, p.lastPathComponent,
                        (unsigned long long)[a fileSize]];
    }
    return std::string(s.UTF8String ? s.UTF8String : "");
}

// The capture's OIS state for the report's "mode:" line (Config::gcam84_ois: -1 n/a, 0 off, 1 on, 2 unsupported).
static NSString *OisDescription(const Config &cfg) {
    switch (cfg.gcam84_ois) {
        case 0: return @"off";
        case 1:
            return [NSString stringWithFormat:@"requested, active on %d/%d frames", cfg.gcam84_ois_active_frames,
                                              cfg.gcam84_ois_frames];
        case 2: return @"requested but not supported by this camera/format (or ZSL frames)";
        default: return @"not applicable (imported DNGs)";
    }
}

// Merge-kernel overrides, alignment tile and JPEG look for the report's "mode:" line: only the values that differ from
// GCam auto (-1 / 0) or 1.0; "GCam auto" when none does.
static NSString *TuningOverridesDescription(const Config &cfg) {
    NSMutableArray<NSString *> *parts = [NSMutableArray array];
    if (cfg.gcam84_k_detail >= 0.f) [parts addObject:[NSString stringWithFormat:@"k_detail %g", (double)cfg.gcam84_k_detail]];
    if (cfg.gcam84_k_denoise >= 0.f) [parts addObject:[NSString stringWithFormat:@"k_denoise %g", (double)cfg.gcam84_k_denoise]];
    if (cfg.gcam84_k_stretch >= 0.f) [parts addObject:[NSString stringWithFormat:@"k_stretch %g", (double)cfg.gcam84_k_stretch]];
    if (cfg.gcam84_k_shrink >= 0.f) [parts addObject:[NSString stringWithFormat:@"k_shrink %g", (double)cfg.gcam84_k_shrink]];
    if (cfg.gcam84_align_tile > 0) [parts addObject:[NSString stringWithFormat:@"align tile %d", cfg.gcam84_align_tile]];
    if (cfg.gcam84_wronski)
        [parts addObject:[NSString stringWithFormat:@"merge: Wronski (88759c3) k %g / %g / %g / %g", (double)cfg.gcam84_wronski_k_detail,
                                                    (double)cfg.gcam84_wronski_k_denoise, (double)cfg.gcam84_wronski_k_stretch,
                                                    (double)cfg.gcam84_wronski_k_shrink]];
    if (cfg.gcam84_wronski && cfg.gcam84_wronski_resolve) [parts addObject:@"GCam resolve after Wronski"];
    if (cfg.gcam84_look_saturation != 1.f)
        [parts addObject:[NSString stringWithFormat:@"saturation %g", (double)cfg.gcam84_look_saturation]];
    if (cfg.gcam84_look_contrast != 1.f)
        [parts addObject:[NSString stringWithFormat:@"contrast %g", (double)cfg.gcam84_look_contrast]];
    if (cfg.gcam84_nr_luma != 1.f) [parts addObject:[NSString stringWithFormat:@"luma NR %g", (double)cfg.gcam84_nr_luma]];
    if (cfg.gcam84_nr_chroma != 1.f)
        [parts addObject:[NSString stringWithFormat:@"chroma NR %g", (double)cfg.gcam84_nr_chroma]];
    return parts.count ? [parts componentsJoinedByString:@", "] : @"GCam auto";
}

// Report <yyyyMMdd-HHmmss>_gcam84_<kind>.txt in the app's Documents folder (visible in the Files app:
// UIFileSharingEnabled + LSSupportsOpeningDocumentsInPlace): kind "error" = failure report, "diag" = diagnostics
// written when an empty-output guard fired (the GPU returned zeros). Returns the file name, or "" if not written.
static std::string WriteReport(const char *kind, const std::string &what, const std::string &why, const Config &cfg,
                               const std::string &input) {
    @autoreleasepool {
        NSURL *docs = [NSFileManager.defaultManager URLsForDirectory:NSDocumentDirectory inDomains:NSUserDomainMask].firstObject;
        if (!docs) return std::string();
        NSDateFormatter *df = [NSDateFormatter new];
        df.locale = [NSLocale localeWithLocaleIdentifier:@"en_US_POSIX"];
        df.dateFormat = @"yyyyMMdd-HHmmss";
        NSDate *now = [NSDate date];
        NSString *name = [NSString stringWithFormat:@"%@_gcam84_%s.txt", [df stringFromDate:now], kind];
        df.dateFormat = @"yyyy-MM-dd HH:mm:ss ZZZZZ";

        struct utsname u;
        std::memset(&u, 0, sizeof u);
        uname(&u);
        id<MTLDevice> gpu = MTLCreateSystemDefaultDevice();
        NSDictionary *info = NSBundle.mainBundle.infoDictionary;
        NSString *libPath = Gcam84LibraryPath(NO);
        NSString *libStatus = libPath ? StdToNSString(sabre84::gcam84_library_status(libPath.UTF8String)) : @"not installed";
        NSString *alu = @"missing from the app bundle";
        if (!cfg.gcam84_alu_path.empty()) {
            NSDictionary *a = [NSFileManager.defaultManager attributesOfItemAtPath:StdToNSString(cfg.gcam84_alu_path) error:nil];
            alu = [NSString stringWithFormat:@"%llu bytes", (unsigned long long)[a fileSize]];
        }
        NSMutableString *t = [NSMutableString string];
        [t appendFormat:@"FuzeFrame - GCam 8.4 SABRE replica %@\n",
                        std::strcmp(kind, "diag") == 0 ? @"diagnostics (empty-output guard)" : @"failure report"];
        [t appendFormat:@"time: %@\n", [df stringFromDate:now]];
        [t appendFormat:@"what: %@\n", StdToNSString(what)];
        [t appendFormat:@"app: %@ (%@)\n", info[@"CFBundleShortVersionString"], info[@"CFBundleVersion"]];
        [t appendFormat:@"device: %s, %@\n", u.machine, NSProcessInfo.processInfo.operatingSystemVersionString];
        [t appendFormat:@"GPU: %@\n", gpu ? gpu.name : @"none (MTLCreateSystemDefaultDevice returned nil)"];
        [t appendFormat:@"Google Camera 8.4.167 library (libgcastartup.so): %@\n", libStatus];
        [t appendFormat:@"sabre84_alu.bin: %@\n", alu];
        [t appendFormat:@"alignment: %@, unblocker: %@\n",
                        cfg.gcam84_align88_grid ? @"88759c3, rob84s grid (not Google)" : cfg.gcam84_align88 ? @"88759c3 (not Google)" : @"GCam 8.4",
                        cfg.gcam84_unblocker_off ? @"off (not Google)" : @"on"];
        [t appendFormat:@"mode: %@, %@, output %@, RAISR %@, global prealign %@, OIS %@, frame selection %@, "
                        @"robustness %@, stress test %@ (p %g, sigma %g), save masks %@, kernel / tile / look %@\n",
                        cfg.scale > 1.5f ? @"2x (48 MP grid)" : @"1x (12 MP)",
                        cfg.gcam84_zoom2x ? (cfg.scale > 1.5f ? @"2x zoom (centre crop, 12 MP out)"
                                                              : @"2x zoom (centre crop, 3 MP out)")
                                          : @"1x zoom (full frame)",
                        cfg.gcam84_sabre_jpeg ? @"JPEG" : @"DNG",
                        cfg.gcam84_raisr ? (cfg.scale > 1.5f ? @"on (ignored at 48 MP)" : @"on") : @"off",
                        cfg.gcam84_prealign ? @"on (not Google)" : @"off", OisDescription(cfg),
                        cfg.gcam84_frame_selection ? @"on" : @"off", cfg.gcam84_robustness ? @"on" : @"off",
                        cfg.gcam84_stress ? @"on" : @"off", (double)cfg.gcam84_stress_p, (double)cfg.gcam84_stress_sigma,
                        cfg.gcam84_sabre_save_mask ? @"on" : @"off", TuningOverridesDescription(cfg)];
        [t appendFormat:@"input: %@\n", StdToNSString(input)];
        [t appendFormat:@"\n%@:\n%@\n", std::strcmp(kind, "diag") == 0 ? @"diagnostics" : @"reason (full)", StdToNSString(why)];
        NSURL *url = [docs URLByAppendingPathComponent:name];
        if (![t writeToURL:url atomically:YES encoding:NSUTF8StringEncoding error:nil]) return std::string();
        return std::string(name.UTF8String ? name.UTF8String : "");
    }
}

// Records the outcome of one run for +gcam84LastFailure / +gcam84LastFinishError / +gcam84LastReportName and writes
// the failure report when SABRE or its finishing failed; true = SABRE ran (its DNG exists).
static bool RecordRun(const Image &preview, const std::string &why, const std::string &finish_error, const Config &cfg,
                      const std::string &input) {
    // Both engine calls return AND clear their state: read them after every run (also a failed one, so nothing stale
    // is left for the next burst).
    g_gcam84_last_outputs = gcam84_last_outputs();
    g_gcam84_last_preview_off = gcam84_last_preview_off();
    const bool ok = preview.w > 0 && preview.h > 0;
    g_gcam84_last_why = ok ? std::string() : (why.empty() ? std::string("unknown error") : why);
    g_gcam84_last_finish_error = ok ? finish_error : std::string();
    g_gcam84_last_report.clear();
    if (!ok)
        g_gcam84_last_report = WriteReport("error", "GCam 8.4 SABRE could not run; nothing was saved", g_gcam84_last_why, cfg, input);
    else if (!finish_error.empty())
        g_gcam84_last_report = WriteReport("error", "GCam 8.4 finishing (JPEG) failed; the SABRE DNG was saved instead",
                                           finish_error, cfg, input);
    // the GPU returned an empty (all-zero) result somewhere: the diagnostics go to <time>_gcam84_diag.txt as well
    bool guard = false;
    const std::string diag = gcam84_last_run_diag(&guard);
    if (guard) {
        const std::string what = !ok ? "the GPU returned an empty SABRE merge; nothing was saved"
                                     : "the GPU returned an empty or failed finishing; the JPEG was re-made on the CPU (if it was "
                                       "written, it is correct)";
        const std::string name = WriteReport("diag", what, diag, cfg, input);
        if (g_gcam84_last_report.empty()) g_gcam84_last_report = name;
    }
    return ok;
}

@implementation SRBridge

+ (NSString *)importGcam84LibraryFromPath:(NSString *)path {
    NSString *dst = Gcam84LibraryPath(YES);
    if (!dst || path.length == 0) return @"Library: not installed";
    std::string status;
    const auto r = sabre84::import_gcam84_library(path.UTF8String, dst.UTF8String, &status);
    if (r == sabre84::LibImportResult::Installed) {
        NSURL *u = [NSURL fileURLWithPath:dst];
        [u setResourceValue:@YES forKey:NSURLIsExcludedFromBackupKey error:nil];
    }
    return [NSString stringWithFormat:@"Library: %s", status.c_str()];
}

+ (NSString *)gcam84LibraryStatus {
    NSString *p = Gcam84LibraryPath(NO);
    if (!p) return @"Library: not installed";
    return [NSString stringWithFormat:@"Library: %s", sabre84::gcam84_library_status(p.UTF8String).c_str()];
}

+ (NSString *)gcam84LastFailure {
    return StdToNSString(g_gcam84_last_why);
}

+ (NSString *)gcam84LastReportName {
    return StdToNSString(g_gcam84_last_report);
}

+ (NSString *)gcam84LastFinishError {
    return StdToNSString(g_gcam84_last_finish_error);
}

+ (NSArray<NSDictionary<NSString *, NSString *> *> *)gcam84LastOutputs {
    NSMutableArray<NSDictionary<NSString *, NSString *> *> *out =
        [NSMutableArray arrayWithCapacity:g_gcam84_last_outputs.size()];
    for (const Gcam84Output &o : g_gcam84_last_outputs) {
        if (o.path.empty()) continue;
        [out addObject:@{@"path": StdToNSString(o.path), @"kind": StdToNSString(o.kind), @"label": StdToNSString(o.label)}];
    }
    return out;
}

+ (nullable UIImage *)gcam84LastStressOffPreview {
    return UIImageFromPreview(g_gcam84_last_preview_off);
}

+ (nullable NSArray<NSNumber *> *)gcam84LastKernelValues {
    float k[4] = {0.f, 0.f, 0.f, 0.f};
    if (!gcam84_last_kernel_values(k)) return nil;
    return @[@(k[0]), @(k[1]), @(k[2]), @(k[3])];
}

+ (NSInteger)gcam84LastAlignTile {
    return (NSInteger)gcam84_last_align_tile();
}

+ (BOOL)processDNGs:(NSArray<NSString *> *)paths
             toPath:(NSString *)outPath
              scale:(float)scale
       tuningParams:(NSDictionary<NSString *, NSNumber *> *)tuning
           progress:(void (^)(NSString *, float))progress
        previewImage:(UIImage * _Nullable * _Nullable)previewOut {
    if (previewOut) *previewOut = nil;
    g_gcam84_last_finish_error.clear();
    std::vector<std::string> vpaths;
    vpaths.reserve(paths.count);
    for (NSString *p in paths) vpaths.emplace_back(p.UTF8String);

    Config cfg;
    cfg.scale = scale;
    ApplyTuningParams(tuning, cfg);
    const ProgressFn cb = MakeProgress(progress);

    Image preview;
    std::string why, finish_error;
    @autoreleasepool {
        preview = process_burst_gcam84_sabre_paths(vpaths, cfg, std::string(outPath.UTF8String), cb, &why, &finish_error);
    }
    if (!RecordRun(preview, why, finish_error, cfg, DescribeDNGs(paths))) return NO;
    if (previewOut) *previewOut = UIImageFromPreview(preview);
    return YES;
}

+ (BOOL)processRawFrames:(NSArray<NSDictionary<NSString *, id> *> *)frames
                  toPath:(NSString *)outPath
                   scale:(float)scale
            tuningParams:(NSDictionary<NSString *, NSNumber *> *)tuning
                progress:(void (^)(NSString *, float))progress
             previewImage:(UIImage * _Nullable * _Nullable)previewOut {
    if (previewOut) *previewOut = nil;
    g_gcam84_last_finish_error.clear();
    Config cfg;
    cfg.scale = scale;
    ApplyTuningParams(tuning, cfg);
    const ProgressFn cb = MakeProgress(progress);

    Image preview;
    std::string why, finish_error;
    @autoreleasepool {
        preview = ProcessRawFramesGcam84Sabre(frames, cfg, std::string(outPath.UTF8String), cb, &why, &finish_error);
    }
    if (!RecordRun(preview, why, finish_error, cfg, DescribeRawFrames(frames))) return NO;
    if (previewOut) *previewOut = UIImageFromPreview(preview);
    return YES;
}

@end
