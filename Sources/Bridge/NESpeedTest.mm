// NESpeedTest.mm - see NESpeedTest.h.
#import "NESpeedTest.h"
#import "HHSRDebugLog.h"

#import <CoreML/CoreML.h>
#import <CoreVideo/CoreVideo.h>
#import <QuartzCore/QuartzCore.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>

namespace {

std::atomic<bool> g_started{false}, g_cancel{false};

const int kChannels = 68, kIn = 544, kHalo = 20;   // the biggest tile: 504 x 504 guide pixels + 20 on every side

float half_to_float(uint16_t h) {
    const int e = (h >> 10) & 31, m = h & 1023;
    const float v = e == 0 ? std::ldexp((float)m, -24) : e == 31 ? NAN : std::ldexp((float)(m + 1024), e - 25);
    return (h & 0x8000) ? -v : v;
}

// the o x o weights as floats, whatever type and row stride Core ML returned them with
std::vector<float> read_output(MLMultiArray *a, int o) {
    std::vector<float> v;
    const NSUInteger n = a.shape.count;
    if (n < 2 || a.shape[n - 1].intValue != o || a.shape[n - 2].intValue != o) return v;
    const bool half = a.dataType == MLMultiArrayDataTypeFloat16;
    if (!half && a.dataType != MLMultiArrayDataTypeFloat32) return v;
    const long sx = a.strides[n - 1].longValue, sy = a.strides[n - 2].longValue;
    v.resize((size_t)o * o);
    const void *p = a.dataPointer;
    for (int y = 0; y < o; ++y)
        for (int x = 0; x < o; ++x) {
            const long i = y * sy + x * sx;
            v[(size_t)y * o + x] = half ? half_to_float(((const uint16_t *)p)[i]) : ((const float *)p)[i];
        }
    return v;
}

}  // namespace

@implementation NESpeedTest

+ (void)cancel {
    g_cancel.store(true);
}

+ (void)runOnce {
    if (@available(iOS 16.0, *)) {
        if (g_started.exchange(true)) return;
        g_cancel.store(false);
        dispatch_after(dispatch_time(DISPATCH_TIME_NOW, 4 * NSEC_PER_SEC), dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^{
            @autoreleasepool {
                NSMutableString *log = [NSMutableString string];
                const BOOL whole = [self measure:log];
                if (!whole) {   // interrupted by a new shot: again after it
                    g_started.store(false);
                    return;
                }
                NSDateFormatter *f = [[NSDateFormatter alloc] init];
                f.locale = [NSLocale localeWithLocaleIdentifier:@"en_US_POSIX"];
                f.dateFormat = @"yyyy-MM-dd HH-mm-ss";
                NSString *dir = [HHSRDebugLog directoryPath];
                [NSFileManager.defaultManager createDirectoryAtPath:dir withIntermediateDirectories:YES attributes:nil error:nil];
                NSString *name = [NSString stringWithFormat:@"Neural Engine speed test %@.txt", [f stringFromDate:[NSDate date]]];
                [log writeToFile:[dir stringByAppendingPathComponent:name] atomically:YES encoding:NSUTF8StringEncoding error:nil];
            }
        });
    }
}

/// One size of tile: s x s guide pixels in, (s - 40) x (s - 40) out.
static int tiles_per_photo(int s) {
    const int o = s - 2 * kHalo;
    return ((2016 + o - 1) / o) * ((1512 + o - 1) / o) * 7;   // 2016 x 1512 guide pixels, 7 comparison frames
}

/// Made-up features, +-0.5 .. 2, a fixed function of the place in the 544 tile: a smaller tile is a cut-out of the big one,
/// so its weights have to be the same numbers.
static MLMultiArray *make_input(int s, int oy, int ox, CVPixelBufferRef *pb, NSError **err) API_AVAILABLE(ios(16.0)) {
    // memory the Neural Engine can read without a copy
    NSDictionary *attr = @{ (id)kCVPixelBufferIOSurfacePropertiesKey : @{} };
    if (CVPixelBufferCreate(kCFAllocatorDefault, (size_t)s, (size_t)kChannels * s, kCVPixelFormatType_OneComponent16Half,
                            (__bridge CFDictionaryRef)attr, pb) != kCVReturnSuccess) {
        *pb = nullptr;
    }
    MLMultiArray *plain = nil;
    uint8_t *base;
    size_t row;
    if (*pb) {
        CVPixelBufferLockBaseAddress(*pb, 0);
        base = (uint8_t *)CVPixelBufferGetBaseAddress(*pb);
        row = CVPixelBufferGetBytesPerRow(*pb);
    } else {   // too tall for shared memory: ordinary memory
        plain = [[MLMultiArray alloc] initWithShape:@[ @1, @(kChannels), @(s), @(s) ] dataType:MLMultiArrayDataTypeFloat16 error:err];
        if (!plain) return nil;
        base = (uint8_t *)plain.dataPointer;
        row = (size_t)s * 2;
    }
    for (int c = 0; c < kChannels; ++c)
        for (int y = 0; y < s; ++y) {
            uint16_t *q = (uint16_t *)(base + ((size_t)c * s + y) * row);
            for (int x = 0; x < s; ++x) {
                uint32_t h = (uint32_t)((c * kIn + y + oy) * kIn + x + ox) * 2654435761u;
                h ^= h >> 15;
                h *= 2246822519u;
                h ^= h >> 13;
                q[x] = (uint16_t)(0x3800u + ((h >> 12) & 0x7FFu) + ((h >> 31) << 15));
            }
        }
    if (plain) return plain;
    CVPixelBufferUnlockBaseAddress(*pb, 0);
    return [[MLMultiArray alloc] initWithPixelBuffer:*pb shape:@[ @1, @(kChannels), @(s), @(s) ]];
}

/// NO: cancelled.
+ (BOOL)measure:(NSMutableString *)log API_AVAILABLE(ios(16.0)) {
    NSProcessInfo *pi = NSProcessInfo.processInfo;
    [log appendFormat:@"Neural Engine speed test 2 (learned robustness network, several ways of writing the same maths; no photo is changed)\n"
                       "%@\nLow Power Mode: %@, thermal state %ld (0 = normal)\nTimes are for the network alone, without its inputs.\n",
                      pi.operatingSystemVersionString, pi.lowPowerModeEnabled ? @"on" : @"off", (long)pi.thermalState];
    struct Variant { const char *name; int s; };
    const Variant all[] = {{"dil", 544}, {"dil", 352}, {"dil", 256}, {"dil", 160}, {"plain", 544}, {"plain", 256}};
    std::vector<float> ref;   // the processor's weights of the 544 tile
    for (const Variant &v : all) {
        @autoreleasepool {
            NSString *name = [NSString stringWithFormat:@"%s_%d", v.name, v.s];
            [log appendFormat:@"\n=== %@: %s, tiles of %d, %d per photo ===\n", name,
                              v.name[0] == 'd' ? "layers as trained" : "ordinary layers on rearranged data", v.s, tiles_per_photo(v.s)];
            NSError *err = nil;
            NSURL *url = [self compile:name error:&err];
            if (!url) {
                [log appendFormat:@"compiling failed: %@\n", err.localizedDescription];
                continue;
            }
            const BOOL go = [self runModel:url size:v.s reference:&ref log:log];
            [NSFileManager.defaultManager removeItemAtURL:url error:nil];
            if (!go) return NO;
        }
    }
    [log appendFormat:@"\nthermal state at the end: %ld\n", (long)pi.thermalState];
    return YES;
}

/// The file is compiled here, not by Xcode; Core ML wants the .mlmodel ending.
+ (NSURL *)compile:(NSString *)name error:(NSError **)err API_AVAILABLE(ios(16.0)) {
    NSString *res = [NSBundle.mainBundle pathForResource:[@"learned_rob_" stringByAppendingString:name] ofType:@"bin"];
    if (!res) return nil;
    NSString *tmp = [NSTemporaryDirectory() stringByAppendingPathComponent:[NSString stringWithFormat:@"learned_rob_%@.mlmodel", name]];
    [NSFileManager.defaultManager removeItemAtPath:tmp error:nil];
    if (![NSFileManager.defaultManager copyItemAtPath:res toPath:tmp error:err]) return nil;
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
    NSURL *url = [MLModel compileModelAtURL:[NSURL fileURLWithPath:tmp] error:err];
#pragma clang diagnostic pop
    [NSFileManager.defaultManager removeItemAtPath:tmp error:nil];
    return url;
}

+ (MLModel *)load:(NSURL *)url units:(MLComputeUnits)units error:(NSError **)err API_AVAILABLE(ios(16.0)) {
    MLModelConfiguration *c = [[MLModelConfiguration alloc] init];
    c.computeUnits = units;
    return [MLModel modelWithContentsOfURL:url configuration:c error:err];
}

/// NO: cancelled.
+ (BOOL)runModel:(NSURL *)url size:(int)s reference:(std::vector<float> *)ref log:(NSMutableString *)log API_AVAILABLE(ios(16.0)) {
    const int oy = s == kIn ? 0 : 100, ox = s == kIn ? 0 : 60, o = s - 2 * kHalo, per = tiles_per_photo(s);
    NSError *err = nil;
    CVPixelBufferRef pb = nullptr;
    MLMultiArray *x = make_input(s, oy, ox, &pb, &err);
    MLDictionaryFeatureProvider *in = x ? [[MLDictionaryFeatureProvider alloc]
        initWithDictionary:@{ @"features" : [MLFeatureValue featureValueWithMultiArray:x] } error:&err] : nil;
    BOOL go = YES;
    if (!in) {
        [log appendFormat:@"input failed: %@\n", err.localizedDescription];
    } else {
        [log appendFormat:@"input in %s memory\n", pb ? "shared" : "ordinary"];
        go = [self runModel:url input:in size:s out:o oy:oy ox:ox perPhoto:per reference:ref log:log];
    }
    in = nil;
    x = nil;
    if (pb) CVPixelBufferRelease(pb);
    return go;
}

+ (BOOL)runModel:(NSURL *)url input:(MLDictionaryFeatureProvider *)in size:(int)s out:(int)o oy:(int)oy ox:(int)ox
        perPhoto:(int)per reference:(std::vector<float> *)ref log:(NSMutableString *)log API_AVAILABLE(ios(16.0)) {
    NSError *err = nil;
    if (ref->empty() && s == kIn) {
        MLModel *cpu = [self load:url units:MLComputeUnitsCPUOnly error:&err];
        MLMultiArray *w = [[cpu predictionFromFeatures:in error:&err] featureValueForName:@"weight"].multiArrayValue;
        if (w) *ref = read_output(w, o);
        if (ref->empty()) [log appendFormat:@"no reference from the processor: %@\n", err.localizedDescription];
    }
    CFTimeInterval t = CACurrentMediaTime();
    MLModel *a = [self load:url units:MLComputeUnitsCPUAndNeuralEngine error:&err];
    if (!a) {
        [log appendFormat:@"loading failed: %@\n", err.localizedDescription];
        return YES;
    }
    const double load = CACurrentMediaTime() - t;
    t = CACurrentMediaTime();
    MLMultiArray *w = [[a predictionFromFeatures:in error:&err] featureValueForName:@"weight"].multiArrayValue;
    if (!w) {
        [log appendFormat:@"running failed: %@\n", err.localizedDescription];
        return YES;
    }
    [log appendFormat:@"loading %.0f ms, first tile %.0f ms\n", load * 1000.0, (CACurrentMediaTime() - t) * 1000.0];
    const std::vector<float> got = read_output(w, o);
    if (!ref->empty() && !got.empty()) {
        const int ro = kIn - 2 * kHalo;
        float e = 0;
        for (int y = 0; y < o; ++y)
            for (int q = 0; q < o; ++q) {
                const float d = std::fabs(got[(size_t)y * o + q] - (*ref)[(size_t)(y + oy) * ro + q + ox]);
                if (!(d <= e)) e = d;   // a NaN sticks out too
            }
        [log appendFormat:@"largest difference of a weight from the original on the processor: %.4f\n", e];
    } else {
        [log appendString:@"weights not compared\n"];
    }
    MLModel *b = [self load:url units:MLComputeUnitsCPUAndNeuralEngine error:&err];
    if (b) [b predictionFromFeatures:in error:nil];
    MLModel *models[2] = {a, b};
    const int n = std::min(per, 120);
    for (int lanes = 1; lanes <= (b ? 2 : 1); ++lanes) {   // two lanes: the next tile is ready when one ends
        std::atomic<int> next{0}, failed{0};
        std::atomic<int> *pn = &next, *pf = &failed;
        MLModel *const __strong *pm = models;
        t = CACurrentMediaTime();
        dispatch_apply((size_t)lanes, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t k) {
            while (pn->fetch_add(1) < n && !g_cancel.load()) {
                @autoreleasepool {
                    if (![pm[k] predictionFromFeatures:in error:nil]) pf->fetch_add(1);
                }
            }
        });
        const double d = (CACurrentMediaTime() - t) / n;
        if (g_cancel.load()) return NO;
        [log appendFormat:@"%d at a time: %.2f ms per tile -> %.2f s per photo%@%@\n", lanes, d * 1000.0, d * per,
                          n == per ? @"" : @" (projected)", failed.load() ? @"  SOME TILES FAILED" : @""];
    }
    return YES;
}

@end
