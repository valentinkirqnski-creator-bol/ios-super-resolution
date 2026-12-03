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
#include "core/gcam63/sabre/sabre63_app.h"
#include "core/gcam63/sabre/sabre63_libimport.h"

using namespace hhsr;

// Why GCam 6.3 SABRE did not run for the last burst (shown by the app); empty = it ran.
static std::string g_gcam63_last_why;
// Why the GCam 6.3 finishing (JPEG) failed for the last burst although SABRE ran; empty = JPEG written / not requested.
static std::string g_gcam63_last_finish_error;
// File name of the last report in Documents (<timestamp>_gcam63_error.txt, else _gcam63_diag.txt); empty = none.
static std::string g_gcam63_last_report;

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

// Application Support/gcam63/libgcam_jni.so: the user-imported Google Camera 6.3.017 library (never in the bundle).
static NSString *Gcam63LibraryPath(BOOL create_dir) {
    NSURL *dir = [[NSFileManager.defaultManager URLsForDirectory:NSApplicationSupportDirectory inDomains:NSUserDomainMask]
                     .firstObject URLByAppendingPathComponent:@"gcam63" isDirectory:YES];
    if (!dir) return nil;
    if (create_dir) [NSFileManager.defaultManager createDirectoryAtURL:dir withIntermediateDirectories:YES attributes:nil error:nil];
    return [dir URLByAppendingPathComponent:@"libgcam_jni.so"].path;
}

static void ApplyTuningParams(NSDictionary<NSString *, NSNumber *> *tuning, Config &cfg) {
    if (tuning) {
        if (tuning[@"gcam63_sabre_save_mask"]) cfg.gcam63_sabre_save_mask = tuning[@"gcam63_sabre_save_mask"].boolValue;
        if (tuning[@"gcam63_sabre_jpeg"]) cfg.gcam63_sabre_jpeg = tuning[@"gcam63_sabre_jpeg"].boolValue;
        if (tuning[@"gcam63_robustness"]) cfg.gcam63_robustness = tuning[@"gcam63_robustness"].boolValue;
        if (tuning[@"gcam63_rob_mult_rgb"]) cfg.gcam63_rob_mult_rgb = tuning[@"gcam63_rob_mult_rgb"].floatValue;
        if (tuning[@"gcam63_rob_mult_green"]) cfg.gcam63_rob_mult_green = tuning[@"gcam63_rob_mult_green"].floatValue;
        if (tuning[@"gcam63_rob_green_ratio"]) cfg.gcam63_rob_green_ratio = tuning[@"gcam63_rob_green_ratio"].floatValue;
        if (tuning[@"gcam63_rob_boost"]) cfg.gcam63_rob_boost = tuning[@"gcam63_rob_boost"].floatValue;
        if (tuning[@"gcam63_rob_boost_var"]) cfg.gcam63_rob_boost_var = tuning[@"gcam63_rob_boost_var"].floatValue;
        if (tuning[@"gcam63_rob_motion_factor"]) cfg.gcam63_rob_motion_factor = tuning[@"gcam63_rob_motion_factor"].floatValue;
        if (tuning[@"gcam63_rob_unb_factor"]) cfg.gcam63_rob_unb_factor = tuning[@"gcam63_rob_unb_factor"].floatValue;
        if (tuning[@"gcam63_rob_unb_scale"]) cfg.gcam63_rob_unb_scale = tuning[@"gcam63_rob_unb_scale"].floatValue;
        if (tuning[@"gcam63_rob_unb_offset"]) cfg.gcam63_rob_unb_offset = tuning[@"gcam63_rob_unb_offset"].floatValue;
        if (tuning[@"gcam63_rob_dilate_div"]) cfg.gcam63_rob_dilate_div = tuning[@"gcam63_rob_dilate_div"].floatValue;
        if (tuning[@"gcam63_rob_noise_mult"]) cfg.gcam63_rob_noise_mult = tuning[@"gcam63_rob_noise_mult"].floatValue;
        if (tuning[@"gcam63_rob_wscale_mult"]) cfg.gcam63_rob_wscale_mult = tuning[@"gcam63_rob_wscale_mult"].floatValue;
        if (tuning[@"gcam63_stress"]) cfg.gcam63_stress = tuning[@"gcam63_stress"].boolValue;
        if (tuning[@"gcam63_stress_p"]) cfg.gcam63_stress_p = tuning[@"gcam63_stress_p"].floatValue;
        if (tuning[@"gcam63_stress_sigma"]) cfg.gcam63_stress_sigma = tuning[@"gcam63_stress_sigma"].floatValue;
    }
    // Google's 6.3.017 library the user imported in Settings (md5-checked by the engine; empty = not installed) and
    // the bundled GPU-model tables
    NSString *lib = Gcam63LibraryPath(NO);
    NSString *alu = [[NSBundle mainBundle] pathForResource:@"sabre63_alu" ofType:@"bin"];
    if (lib && [NSFileManager.defaultManager fileExistsAtPath:lib]) cfg.gcam63_lib_path = lib.UTF8String;
    if (alu) cfg.gcam63_alu_path = alu.UTF8String;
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
static bool FillBaseFrameMetadata(NSDictionary *frame, Config &cfg, Gcam63CaptureMeta &meta, std::string *why) {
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

// GCam 6.3 SABRE on captured raw buffers: the reference reads 16-bit samples and the DNG tags (AsShotNeutral,
// NoiseProfile, BlackLevel, WhiteLevel, ExposureTime, ISO); here they come from the capture's own metadata.
static Image ProcessRawFramesGcam63Sabre(NSArray<NSDictionary<NSString *, id> *> *frames, Config &cfg,
                                         const std::string &out, const ProgressFn &cb, std::string *why,
                                         std::string *finish_error) {
    std::vector<Gcam63CaptureFrame> in;
    std::vector<NSData *> keep;   // keeps mapped file data alive
    Gcam63CaptureMeta meta;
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
        Gcam63CaptureFrame f;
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
    return process_burst_gcam63_sabre_capture(in, meta, cfg, out, cb, why, finish_error);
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

// Report <yyyyMMdd-HHmmss>_gcam63_<kind>.txt in the app's Documents folder (visible in the Files app:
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
        NSString *name = [NSString stringWithFormat:@"%@_gcam63_%s.txt", [df stringFromDate:now], kind];
        df.dateFormat = @"yyyy-MM-dd HH:mm:ss ZZZZZ";

        struct utsname u;
        std::memset(&u, 0, sizeof u);
        uname(&u);
        id<MTLDevice> gpu = MTLCreateSystemDefaultDevice();
        NSDictionary *info = NSBundle.mainBundle.infoDictionary;
        NSString *libPath = Gcam63LibraryPath(NO);
        NSString *libStatus = libPath ? StdToNSString(sabre63::gcam_library_status(libPath.UTF8String)) : @"not installed";
        NSString *alu = @"missing from the app bundle";
        if (!cfg.gcam63_alu_path.empty()) {
            NSDictionary *a = [NSFileManager.defaultManager attributesOfItemAtPath:StdToNSString(cfg.gcam63_alu_path) error:nil];
            alu = [NSString stringWithFormat:@"%llu bytes", (unsigned long long)[a fileSize]];
        }
        NSMutableString *t = [NSMutableString string];
        [t appendFormat:@"FuzeFrame - GCam 6.3 SABRE replica %@\n",
                        std::strcmp(kind, "diag") == 0 ? @"diagnostics (empty-output guard)" : @"failure report"];
        [t appendFormat:@"time: %@\n", [df stringFromDate:now]];
        [t appendFormat:@"what: %@\n", StdToNSString(what)];
        [t appendFormat:@"app: %@ (%@)\n", info[@"CFBundleShortVersionString"], info[@"CFBundleVersion"]];
        [t appendFormat:@"device: %s, %@\n", u.machine, NSProcessInfo.processInfo.operatingSystemVersionString];
        [t appendFormat:@"GPU: %@\n", gpu ? gpu.name : @"none (MTLCreateSystemDefaultDevice returned nil)"];
        [t appendFormat:@"Google Camera 6.3 library: %@\n", libStatus];
        [t appendFormat:@"sabre63_alu.bin: %@\n", alu];
        [t appendFormat:@"mode: %@, output %@, robustness %@, stress test %@, save masks %@\n",
                        cfg.scale > 1.5f ? @"2x" : @"1x", cfg.gcam63_sabre_jpeg ? @"JPEG" : @"DNG",
                        cfg.gcam63_robustness ? @"on" : @"off", cfg.gcam63_stress ? @"on" : @"off",
                        cfg.gcam63_sabre_save_mask ? @"on" : @"off"];
        [t appendFormat:@"input: %@\n", StdToNSString(input)];
        [t appendFormat:@"\n%@:\n%@\n", std::strcmp(kind, "diag") == 0 ? @"diagnostics" : @"reason (full)", StdToNSString(why)];
        NSURL *url = [docs URLByAppendingPathComponent:name];
        if (![t writeToURL:url atomically:YES encoding:NSUTF8StringEncoding error:nil]) return std::string();
        return std::string(name.UTF8String ? name.UTF8String : "");
    }
}

// Records the outcome of one run for +gcam63LastFailure / +gcam63LastFinishError / +gcam63LastReportName and writes
// the failure report when SABRE or its finishing failed; true = SABRE ran (its DNG exists).
static bool RecordRun(const Image &preview, const std::string &why, const std::string &finish_error, const Config &cfg,
                      const std::string &input) {
    const bool ok = preview.w > 0 && preview.h > 0;
    g_gcam63_last_why = ok ? std::string() : (why.empty() ? std::string("unknown error") : why);
    g_gcam63_last_finish_error = ok ? finish_error : std::string();
    g_gcam63_last_report.clear();
    if (!ok)
        g_gcam63_last_report = WriteReport("error", "GCam 6.3 SABRE could not run; nothing was saved", g_gcam63_last_why, cfg, input);
    else if (!finish_error.empty())
        g_gcam63_last_report = WriteReport("error", "GCam 6.3 finishing (JPEG) failed; the SABRE DNG was saved instead",
                                           finish_error, cfg, input);
    // the GPU returned an empty (all-zero) result somewhere: the diagnostics go to <time>_gcam63_diag.txt as well
    bool guard = false;
    const std::string diag = gcam63_last_run_diag(&guard);
    if (guard) {
        const std::string what = !ok ? "the GPU returned an empty SABRE merge; nothing was saved"
                                     : "the GPU returned an empty or failed finishing; the JPEG was re-made on the CPU (if it was "
                                       "written, it is correct)";
        const std::string name = WriteReport("diag", what, diag, cfg, input);
        if (g_gcam63_last_report.empty()) g_gcam63_last_report = name;
    }
    return ok;
}

@implementation SRBridge

+ (NSString *)importGcam63LibraryFromPath:(NSString *)path {
    NSString *dst = Gcam63LibraryPath(YES);
    if (!dst || path.length == 0) return @"Library: not installed";
    std::string status;
    const auto r = sabre63::import_gcam_library(path.UTF8String, dst.UTF8String, &status);
    if (r == sabre63::LibImportResult::Installed) {
        NSURL *u = [NSURL fileURLWithPath:dst];
        [u setResourceValue:@YES forKey:NSURLIsExcludedFromBackupKey error:nil];
    }
    return [NSString stringWithFormat:@"Library: %s", status.c_str()];
}

+ (NSString *)gcam63LibraryStatus {
    NSString *p = Gcam63LibraryPath(NO);
    if (!p) return @"Library: not installed";
    return [NSString stringWithFormat:@"Library: %s", sabre63::gcam_library_status(p.UTF8String).c_str()];
}

+ (NSString *)gcam63LastFailure {
    return StdToNSString(g_gcam63_last_why);
}

+ (NSString *)gcam63LastReportName {
    return StdToNSString(g_gcam63_last_report);
}

+ (NSString *)gcam63LastFinishError {
    return StdToNSString(g_gcam63_last_finish_error);
}

+ (BOOL)processDNGs:(NSArray<NSString *> *)paths
             toPath:(NSString *)outPath
              scale:(float)scale
       tuningParams:(NSDictionary<NSString *, NSNumber *> *)tuning
           progress:(void (^)(NSString *, float))progress
        previewImage:(UIImage * _Nullable * _Nullable)previewOut {
    if (previewOut) *previewOut = nil;
    g_gcam63_last_finish_error.clear();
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
        preview = process_burst_gcam63_sabre_paths(vpaths, cfg, std::string(outPath.UTF8String), cb, &why, &finish_error);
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
    g_gcam63_last_finish_error.clear();
    Config cfg;
    cfg.scale = scale;
    ApplyTuningParams(tuning, cfg);
    const ProgressFn cb = MakeProgress(progress);

    Image preview;
    std::string why, finish_error;
    @autoreleasepool {
        preview = ProcessRawFramesGcam63Sabre(frames, cfg, std::string(outPath.UTF8String), cb, &why, &finish_error);
    }
    if (!RecordRun(preview, why, finish_error, cfg, DescribeRawFrames(frames))) return NO;
    if (previewOut) *previewOut = UIImageFromPreview(preview);
    return YES;
}

@end
