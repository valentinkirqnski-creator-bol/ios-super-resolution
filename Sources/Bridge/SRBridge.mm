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
#include <memory>

#include "core/types.h"
#include "core/pipeline.h"
#include "core/finish_hdr.h"
#include "core/dng_writer.h"
#include "core/parallel.h"
#include "core/night/night_plan.h"
#include "core/rcam61/rcam61_pipeline.h"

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

// The JPG look (core/finish_hdr): the render behind the JPG export and the DNG's Photos preview. Those entry points
// take only a path -- there is no Config to thread through -- so the values are parked here when the tuning
// dictionary is parsed.
static hhsr::FinishHdrParams g_hdr;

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

// The tuning dictionary (CameraModel.makeTuningDict) -> Config. Every burst entry point calls this.
static void ApplyTuningParams(NSDictionary<NSString *, NSNumber *> *tuning, Config& cfg) {
    // RCam 6.1 MFM's exact-path tables (Resources/rcam61/mfm61_alu.bin, copied to the bundle root)
    {
        NSString *alu = [[NSBundle mainBundle] pathForResource:@"mfm61_alu" ofType:@"bin"];
        if (alu) cfg.rcam61_alu_path = alu.UTF8String;
    }
    if (!tuning) return;
    // RCam 6.1 MFM (Settings > RCam 6.1 MFM)
    if (tuning[@"rcam61"]) cfg.rcam61_enabled = tuning[@"rcam61"].boolValue;
    if (tuning[@"rcam61_exact"]) cfg.rcam61_exact = tuning[@"rcam61_exact"].boolValue;
    if (tuning[@"rcam61_save_reference"]) cfg.rcam61_save_reference = tuning[@"rcam61_save_reference"].boolValue;
    if (tuning[@"rcam61_grid_offset"]) cfg.rcam61_grid_offset = tuning[@"rcam61_grid_offset"].boolValue;
    if (tuning[@"rcam61_grid_offset_fix3"]) cfg.rcam61_grid_offset_fix3 = tuning[@"rcam61_grid_offset_fix3"].boolValue;
    if (tuning[@"rcam61_centred_lookup"]) cfg.rcam61_centred_lookup = tuning[@"rcam61_centred_lookup"].boolValue;
    if (tuning[@"rcam61_robustness_off"]) cfg.rcam61_robustness_off = tuning[@"rcam61_robustness_off"].boolValue;
    if (tuning[@"rcam61_hhsr_merge"]) cfg.rcam61_hhsr_merge = tuning[@"rcam61_hhsr_merge"].boolValue;
    if (tuning[@"robustness_save_mask"]) cfg.robustness_save_mask = tuning[@"robustness_save_mask"].boolValue;
    // JPG Look (Settings > JPG Look). Clamped to the range the render itself honours.
    if (tuning[@"hdr_black_percentile"])
        g_hdr.display_black_percentile =
            std::min(0.05f, std::max(0.f, tuning[@"hdr_black_percentile"].floatValue));
    if (tuning[@"hdr_vibrance"]) g_hdr.vibrance = tuning[@"hdr_vibrance"].floatValue;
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

static ProgressFn BurstProgress(void (^progress)(NSString *, float)) {
    if (!progress) return nullptr;
    return [progress](const std::string &stage, float f) {
        @autoreleasepool {
            NSString *s = [NSString stringWithUTF8String:stage.c_str()];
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

    const Config cfg = BurstConfig(scale, cropZoom, tuning);
    const ProgressFn cb = BurstProgress(progress);
    Image preview;
    @autoreleasepool {
        preview = process_burst_paths_to_dng(vpaths, cfg, std::string(outPath.UTF8String), cb);
    }
    if (preview.w <= 0) return NO;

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
    }
    if (preview.w <= 0) return NO;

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
    delete static_cast<std::vector<uint8_t>*>(info);
}

// Wrap interleaved 8-bit sRGB in a CGImage. The caller owns the returned ref.
//
// The pixels are MOVED in, not copied: at 48MP this buffer is 145MB, and handing CoreGraphics a copy would hold 290MB
// for as long as both were alive. The vector goes onto the heap and the data provider owns it from there --
// CGImageCreate retains the provider, and the callback above frees the vector when the image is released.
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

+ (nullable UIImage *)embedJPEGPreviewInDNG:(NSString *)dngPath maxSide:(NSInteger)maxSide {
    if (dngPath.length == 0) return nil;
    if (maxSide < 256) maxSide = 256;

    // The SAME render as the JPG export (finish_hdr), downscaled: the preview Photos shows for a DNG-only asset
    // (ImageIO cannot decode a LinearRaw IFD0 itself), the in-app thumbnail and a JPG export of the same capture agree.
    std::vector<uint8_t> full;
    int W = 0, H = 0, orientation = 1;
    if (!hhsr::finish_hdr_from_dng(std::string(dngPath.UTF8String), g_hdr,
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

    std::vector<uint8_t> srgb;
    if (ow == W && oh == H) {
        srgb = std::move(full);
    } else {
        // Box average, not point sampling: averaging the footprint keeps fine detail from aliasing into moire.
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
