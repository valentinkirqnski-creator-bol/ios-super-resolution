// NESpeedTest.mm - see NESpeedTest.h.
#import "NESpeedTest.h"
#import "HHSRDebugLog.h"

#import <CoreML/CoreML.h>
#import <QuartzCore/QuartzCore.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>

namespace {

std::atomic<bool> g_started{false}, g_cancel{false};

const int kChannels = 68, kIn = 544, kOut = 504;   // one tile: 504 x 504 guide pixels + 20 on every side
const int kTiles = 4 * 3 * 7;                      // 2016 x 1512 guide pixels, 7 comparison frames

float half_to_float(uint16_t h) {
    const int e = (h >> 10) & 31, m = h & 1023;
    const float v = e == 0 ? std::ldexp((float)m, -24) : e == 31 ? NAN : std::ldexp((float)(m + 1024), e - 25);
    return (h & 0x8000) ? -v : v;
}

// the network's answer as floats, whatever type and row stride Core ML returned it with
std::vector<float> read_output(MLMultiArray *a, bool half) {
    std::vector<float> v;
    const NSUInteger n = a.shape.count;
    if (n < 2 || a.shape[n - 1].intValue != kOut || a.shape[n - 2].intValue != kOut) return v;
    const long sx = a.strides[n - 1].longValue, sy = a.strides[n - 2].longValue;
    v.resize((size_t)kOut * kOut);
    const void *p = a.dataPointer;
    for (int y = 0; y < kOut; ++y)
        for (int x = 0; x < kOut; ++x) {
            const long i = y * sy + x * sx;
            v[(size_t)y * kOut + x] = half ? half_to_float(((const uint16_t *)p)[i]) : ((const float *)p)[i];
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

/// NO: cancelled.
+ (BOOL)measure:(NSMutableString *)log API_AVAILABLE(ios(16.0)) {
    NSProcessInfo *pi = NSProcessInfo.processInfo;
    [log appendFormat:@"Neural Engine speed test (learned robustness network; no photo is changed)\n%@\nLow Power Mode: %@, thermal state %ld (0 = normal)\n"
                       "One photo = %d tiles\n",
                      pi.operatingSystemVersionString, pi.lowPowerModeEnabled ? @"on" : @"off", (long)pi.thermalState, kTiles];
    for (NSString *kind in @[ @"fp16", @"fp32" ]) {   // fp32 input only when the half-precision one does not load or run
        const bool half = [kind isEqualToString:@"fp16"];
        [log appendFormat:@"\n=== %@ input ===\n", half ? @"16-bit" : @"32-bit"];
        NSString *res = [NSBundle.mainBundle pathForResource:[@"learned_rob_" stringByAppendingString:kind] ofType:@"bin"];
        if (!res) {
            [log appendString:@"model file missing in the app\n"];
            continue;
        }
        // the file is compiled here, not by Xcode; Core ML wants the .mlmodel ending
        NSString *tmp = [NSTemporaryDirectory() stringByAppendingPathComponent:[NSString stringWithFormat:@"learned_rob_%@.mlmodel", kind]];
        [NSFileManager.defaultManager removeItemAtPath:tmp error:nil];
        NSError *err = nil;
        if (![NSFileManager.defaultManager copyItemAtPath:res toPath:tmp error:&err]) {
            [log appendFormat:@"copy failed: %@\n", err.localizedDescription];
            continue;
        }
        CFTimeInterval t = CACurrentMediaTime();
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
        NSURL *compiled = [MLModel compileModelAtURL:[NSURL fileURLWithPath:tmp] error:&err];
#pragma clang diagnostic pop
        [NSFileManager.defaultManager removeItemAtPath:tmp error:nil];
        if (!compiled) {
            [log appendFormat:@"compiling failed: %@\n", err.localizedDescription];
            continue;
        }
        [log appendFormat:@"compiling the model: %.0f ms (once per installation in a finished version)\n", (CACurrentMediaTime() - t) * 1000.0];
        BOOL cancelled = NO;
        const BOOL ok = [self runModel:compiled half:half log:log cancelled:&cancelled];
        [NSFileManager.defaultManager removeItemAtURL:compiled error:nil];
        if (cancelled) return NO;
        if (ok) break;
    }
    [log appendFormat:@"\nthermal state at the end: %ld\n", (long)pi.thermalState];
    return YES;
}

/// NO: this input type does not work on the Neural Engine setting.
+ (BOOL)runModel:(NSURL *)url half:(bool)half log:(NSMutableString *)log cancelled:(BOOL *)cancelled API_AVAILABLE(ios(16.0)) {
    NSError *err = nil;
    MLMultiArray *x = [[MLMultiArray alloc] initWithShape:@[ @1, @(kChannels), @(kIn), @(kIn) ]
                                                 dataType:half ? MLMultiArrayDataTypeFloat16 : MLMultiArrayDataTypeFloat32
                                                    error:&err];
    if (!x) {
        [log appendFormat:@"input failed: %@\n", err.localizedDescription];
        return NO;
    }
    {   // made-up features, +-0.5 .. 2, the same on every run
        const size_t n = (size_t)kChannels * kIn * kIn;
        uint32_t s = 12345;
        void *p = x.dataPointer;
        for (size_t i = 0; i < n; ++i) {
            s = s * 1664525u + 1013904223u;
            const uint16_t h = (uint16_t)(0x3800u + ((s >> 12) & 0x7FFu) + ((s >> 31) << 15));
            if (half) ((uint16_t *)p)[i] = h;
            else ((float *)p)[i] = half_to_float(h);
        }
    }
    MLDictionaryFeatureProvider *in =
        [[MLDictionaryFeatureProvider alloc] initWithDictionary:@{ @"features" : [MLFeatureValue featureValueWithMultiArray:x] } error:&err];
    if (!in) {
        [log appendFormat:@"input failed: %@\n", err.localizedDescription];
        return NO;
    }
    struct Mode { MLComputeUnits units; const char *name; int tiles; };
    const Mode modes[] = {{MLComputeUnitsCPUAndNeuralEngine, "Neural Engine", kTiles},
                          {MLComputeUnitsCPUAndGPU, "GPU", 12},
                          {MLComputeUnitsCPUOnly, "processor only", 3}};
    std::vector<float> first;
    BOOL worked = NO;
    for (const Mode &m : modes) {
        @autoreleasepool {
            MLModelConfiguration *c = [[MLModelConfiguration alloc] init];
            c.computeUnits = m.units;
            CFTimeInterval t = CACurrentMediaTime();
            MLModel *model = [MLModel modelWithContentsOfURL:url configuration:c error:&err];
            if (!model) {
                [log appendFormat:@"%s: loading failed: %@\n", m.name, err.localizedDescription];
                if (&m == &modes[0]) return NO;
                continue;
            }
            const double load = CACurrentMediaTime() - t;
            double warm = 0, sum = 0, worst = 0;
            int done = 0;
            for (int i = 0; i <= m.tiles; ++i) {   // tile 0 is the warm-up
                if (g_cancel.load()) {
                    *cancelled = YES;
                    return NO;
                }
                @autoreleasepool {
                    t = CACurrentMediaTime();
                    id<MLFeatureProvider> out = [model predictionFromFeatures:in error:&err];
                    const double d = CACurrentMediaTime() - t;
                    MLMultiArray *w = [out featureValueForName:@"weight"].multiArrayValue;
                    if (!w) {
                        [log appendFormat:@"%s: running failed: %@\n", m.name, err.localizedDescription];
                        break;
                    }
                    if (i == 0) {
                        warm = d;
                        std::vector<float> v = read_output(w, w.dataType == MLMultiArrayDataTypeFloat16);
                        if (first.empty()) {
                            first.swap(v);
                        } else if (v.size() == first.size()) {
                            float e = 0;
                            for (size_t q = 0; q < v.size(); ++q) e = std::max(e, std::fabs(v[q] - first[q]));
                            [log appendFormat:@"%s: largest difference of a weight from the Neural Engine setting: %.4f\n", m.name, e];
                        }
                    } else {
                        sum += d;
                        worst = std::max(worst, d);
                        ++done;
                    }
                }
            }
            if (done == 0) {
                if (&m == &modes[0]) return NO;
                continue;
            }
            worked = YES;
            [log appendFormat:@"%s: loading %.0f ms, first tile %.0f ms, then %.1f ms per tile (slowest %.1f, %d tiles) -> %.2f s per photo%@\n",
                              m.name, load * 1000.0, warm * 1000.0, sum / done * 1000.0, worst * 1000.0, done, sum / done * kTiles,
                              done == kTiles ? @"" : @" (projected)"];
        }
    }
    return worked;
}

@end
