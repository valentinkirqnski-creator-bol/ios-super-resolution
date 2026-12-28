// BSRTSpeedTest.mm - see BSRTSpeedTest.h.
#import "BSRTSpeedTest.h"
#import "HHSRDebugLog.h"

#import <CoreML/CoreML.h>
#import <QuartzCore/QuartzCore.h>
#include <os/proc.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <vector>

namespace {

std::atomic<bool> g_started{false}, g_cancel{false};

const int kFrames = 8;
// one network: its input tile in packed raw pixels (planes: R, G1, G2, B and, for the compact ones, the noise level),
// and how many overlapping tiles cover the picture
struct Net { const char *name, *what; int planes, h, w, tiles; };
const Net kNets[] = {
    {"light", "BSRT small with the light alignment block; 3 MP crop (2x zoom), 4x output", 4, 96, 128, 90},
    {"light_2x", "the same with 2x output", 4, 96, 128, 90},
    {"fast", "compact network, UNTRAINED; full 12 MP, 2x output", 5, 288, 320, 42},
    {"base", "larger compact network, UNTRAINED; full 12 MP, 2x output", 5, 288, 320, 42},
};
const int kMaxTiles = 30;   // timed tiles; the time of the whole picture is projected from them

float half_to_float(uint16_t h) {
    const int e = (h >> 10) & 31, m = h & 1023;
    const float v = e == 0 ? std::ldexp((float)m, -24) : e == 31 ? NAN : std::ldexp((float)(m + 1024), e - 25);
    return (h & 0x8000) ? -v : v;
}

// every 7th pixel of the 1 x 3 x h x w picture as floats, whatever type and strides Core ML returned it with
std::vector<float> read_picture(MLMultiArray *a) {
    std::vector<float> v;
    if (a.shape.count != 4) return v;
    const bool half = a.dataType == MLMultiArrayDataTypeFloat16;
    if (!half && a.dataType != MLMultiArrayDataTypeFloat32) return v;
    const long c = a.shape[1].longValue, h = a.shape[2].longValue, w = a.shape[3].longValue;
    const long sc = a.strides[1].longValue, sy = a.strides[2].longValue, sx = a.strides[3].longValue;
    const void *p = a.dataPointer;
    for (long k = 0; k < c; ++k)
        for (long y = 0; y < h; y += 7)
            for (long x = 0; x < w; x += 7) {
                const long i = k * sc + y * sy + x * sx;
                v.push_back(half ? half_to_float(((const uint16_t *)p)[i]) : ((const float *)p)[i]);
            }
    return v;
}

NSString *g_logPath = nil;

// The log is written before every step, so that a crash leaves it behind.
void save_log(NSString *log) {
    if (g_logPath) [log writeToFile:g_logPath atomically:YES encoding:NSUTF8StringEncoding error:nil];
}

// Two small files: the step under way, and the steps the app did not survive on earlier starts. Those are skipped.
NSString *state_file(NSString *name) {
    NSString *d = NSSearchPathForDirectoriesInDomains(NSApplicationSupportDirectory, NSUserDomainMask, YES).firstObject;
    [NSFileManager.defaultManager createDirectoryAtPath:d withIntermediateDirectories:YES attributes:nil error:nil];
    return [d stringByAppendingPathComponent:name];
}
NSArray<NSString *> *skipped_steps() {
    NSString *t = [NSString stringWithContentsOfFile:state_file(@"bsrt_test_skip.txt") encoding:NSUTF8StringEncoding error:nil];
    return t.length ? [t componentsSeparatedByString:@"\n"] : @[];
}
bool begin_step(NSString *step, NSMutableString *log) {
    if ([skipped_steps() containsObject:step]) {
        [log appendFormat:@"%@: SKIPPED, the app ended during this step on an earlier start\n", step];
        save_log(log);
        return false;
    }
    [step writeToFile:state_file(@"bsrt_test_step.txt") atomically:YES encoding:NSUTF8StringEncoding error:nil];
    [log appendFormat:@"[%@, free memory %.0f MB]\n", step, os_proc_available_memory() / 1048576.0];
    save_log(log);
    return true;
}
void end_step(NSMutableString *log) {
    [NSFileManager.defaultManager removeItemAtPath:state_file(@"bsrt_test_step.txt") error:nil];
    save_log(log);
}
void remember_crash(NSMutableString *log) {
    NSString *step = [NSString stringWithContentsOfFile:state_file(@"bsrt_test_step.txt") encoding:NSUTF8StringEncoding error:nil];
    if (!step.length) return;
    NSArray *all = [skipped_steps() arrayByAddingObject:step];
    [[all componentsJoinedByString:@"\n"] writeToFile:state_file(@"bsrt_test_skip.txt") atomically:YES encoding:NSUTF8StringEncoding error:nil];
    [NSFileManager.defaultManager removeItemAtPath:state_file(@"bsrt_test_step.txt") error:nil];
    [log appendFormat:@"Last time the app ended during: %@\n", step];
}

}  // namespace

@implementation BSRTSpeedTest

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
                NSDateFormatter *f = [[NSDateFormatter alloc] init];
                f.locale = [NSLocale localeWithLocaleIdentifier:@"en_US_POSIX"];
                f.dateFormat = @"yyyy-MM-dd HH-mm-ss";
                NSString *dir = [HHSRDebugLog directoryPath];
                [NSFileManager.defaultManager createDirectoryAtPath:dir withIntermediateDirectories:YES attributes:nil error:nil];
                g_logPath = [dir stringByAppendingPathComponent:
                    [NSString stringWithFormat:@"BSRT speed test %@.txt", [f stringFromDate:[NSDate date]]]];
                remember_crash(log);
                const BOOL whole = [self measure:log];
                if (!whole) [log appendString:@"\ninterrupted by a new shot: starts again after it\n"];
                end_step(log);
                if (!whole) g_started.store(false);
            }
        });
    }
}

/// NO: cancelled.
+ (BOOL)measure:(NSMutableString *)log API_AVAILABLE(ios(16.0)) {
    NSProcessInfo *pi = NSProcessInfo.processInfo;
    [log appendFormat:@"Burst super-resolution networks, speed only: made-up input, no photo is changed\n"
                       "%@\nLow Power Mode: %@, thermal state %ld (0 = normal)\n"
                       "8 raw frames in. Network alone, without preparing its input or writing the DNG.\n",
                      pi.operatingSystemVersionString, pi.lowPowerModeEnabled ? @"on" : @"off", (long)pi.thermalState];
    for (const Net &n : kNets) {
        @autoreleasepool {
            if (![self measureNet:n log:log]) return NO;
        }
    }
    [log appendFormat:@"\nthermal state at the end: %ld\n", (long)pi.thermalState];
    return YES;
}

/// NO: cancelled.
+ (BOOL)measureNet:(const Net &)net log:(NSMutableString *)log API_AVAILABLE(ios(16.0)) {
    NSString *name = @(net.name);
    [log appendFormat:@"\n=== %s: %s ===\n", net.name, net.what];
    NSError *err = nil;
    MLMultiArray *x = [[MLMultiArray alloc] initWithShape:@[ @(kFrames), @(net.planes), @(net.h), @(net.w) ]
                                                 dataType:MLMultiArrayDataTypeFloat16 error:&err];
    if (!x) {
        [log appendFormat:@"input failed: %@\n", err.localizedDescription];
        return YES;
    }
    uint16_t *q = (uint16_t *)x.dataPointer;
    for (uint32_t i = 0; i < (uint32_t)(kFrames * net.planes * net.h * net.w); ++i) {   // made-up numbers, 0.5 .. 1
        uint32_t h = i * 2654435761u;
        h ^= h >> 15;
        h *= 2246822519u;
        h ^= h >> 13;
        q[i] = (uint16_t)(0x3800u + ((h >> 12) & 0x3FFu));
    }
    MLDictionaryFeatureProvider *in = [[MLDictionaryFeatureProvider alloc]
        initWithDictionary:@{ @"burst" : [MLFeatureValue featureValueWithMultiArray:x] } error:&err];
    if (!in) {
        [log appendFormat:@"input failed: %@\n", err.localizedDescription];
        return YES;
    }
    if (!begin_step([name stringByAppendingString:@" compiling"], log)) return YES;
    NSString *pkg = [self package:name error:&err];
    NSURL *url = nil;
    if (pkg) {
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
        url = [MLModel compileModelAtURL:[NSURL fileURLWithPath:pkg] error:&err];
#pragma clang diagnostic pop
        [NSFileManager.defaultManager removeItemAtPath:pkg error:nil];
    }
    if (!url) {
        [log appendFormat:@"compiling failed: %@\n", err];
        end_step(log);
        return YES;
    }
    end_step(log);
    if (begin_step([name stringByAppendingString:@" layer placement"], log)) {
        [self placement:url log:log];
        end_step(log);
    }
    const BOOL go = [self run:url name:name input:in tiles:net.tiles log:log];
    [NSFileManager.defaultManager removeItemAtURL:url error:nil];
    return go;
}

/// Puts the .mlpackage folder together from its two bundled files (bundled as .bin, so Xcode does not compile them).
+ (NSString *)package:(NSString *)name error:(NSError **)err {
    NSBundle *b = NSBundle.mainBundle;
    NSString *spec = [b pathForResource:[NSString stringWithFormat:@"bsrt_%@_model", name] ofType:@"bin"];
    NSString *weights = [b pathForResource:[NSString stringWithFormat:@"bsrt_%@_weight", name] ofType:@"bin"];
    if (!spec || !weights) {
        if (err) *err = [NSError errorWithDomain:@"BSRTSpeedTest" code:1 userInfo:@{ NSLocalizedDescriptionKey : @"not in the app" }];
        return nil;
    }
    NSFileManager *fm = NSFileManager.defaultManager;
    NSString *root = [NSTemporaryDirectory() stringByAppendingPathComponent:[NSString stringWithFormat:@"bsrt_%@.mlpackage", name]];
    NSString *data = [root stringByAppendingPathComponent:@"Data/com.apple.CoreML"];
    [fm removeItemAtPath:root error:nil];
    if (![fm createDirectoryAtPath:[data stringByAppendingPathComponent:@"weights"] withIntermediateDirectories:YES attributes:nil error:err] ||
        ![fm copyItemAtPath:spec toPath:[data stringByAppendingPathComponent:@"model.mlmodel"] error:err] ||
        ![fm copyItemAtPath:weights toPath:[data stringByAppendingPathComponent:@"weights/weight.bin"] error:err]) return nil;
    NSString *a = NSUUID.UUID.UUIDString, *w = NSUUID.UUID.UUIDString;
    NSDictionary *manifest = @{
        @"fileFormatVersion" : @"1.0.0",
        @"rootModelIdentifier" : a,
        @"itemInfoEntries" : @{
            a : @{ @"author" : @"com.apple.CoreML", @"description" : @"CoreML Model Specification",
                   @"name" : @"model.mlmodel", @"path" : @"com.apple.CoreML/model.mlmodel" },
            w : @{ @"author" : @"com.apple.CoreML", @"description" : @"CoreML Model Weights",
                   @"name" : @"weights", @"path" : @"com.apple.CoreML/weights" }
        }
    };
    NSData *json = [NSJSONSerialization dataWithJSONObject:manifest options:0 error:err];
    if (!json || ![json writeToFile:[root stringByAppendingPathComponent:@"Manifest.json"] options:0 error:err]) return nil;
    return root;
}

/// Which layers Core ML intends to run off the Neural Engine.
+ (void)placement:(NSURL *)url log:(NSMutableString *)log API_AVAILABLE(ios(16.0)) {
    if (@available(iOS 17.4, *)) {
        MLModelConfiguration *c = [[MLModelConfiguration alloc] init];
        c.computeUnits = MLComputeUnitsCPUAndNeuralEngine;
        dispatch_semaphore_t done = dispatch_semaphore_create(0);
        __block MLComputePlan *plan = nil;
        [MLComputePlan loadContentsOfURL:url configuration:c completionHandler:^(MLComputePlan *p, NSError *e) {
            plan = p;
            dispatch_semaphore_signal(done);
        }];
        dispatch_semaphore_wait(done, dispatch_time(DISPATCH_TIME_NOW, 120 * NSEC_PER_SEC));
        MLModelStructureProgramFunction *fn = plan.modelStructure.program.functions[@"main"];
        if (!fn) {
            [log appendString:@"layer placement not available\n"];
            return;
        }
        int ne = 0;
        NSCountedSet *off = [NSCountedSet set];
        for (MLModelStructureProgramOperation *op in fn.block.operations) {
            MLComputePlanDeviceUsage *u = [plan computeDeviceUsageForMLProgramOperation:op];
            if (!u) continue;   // constants
            if ([(NSObject *)u.preferredComputeDevice isKindOfClass:[MLNeuralEngineComputeDevice class]]) ++ne;
            else [off addObject:op.operatorName];
        }
        [log appendFormat:@"layers on the Neural Engine: %d, elsewhere:", ne];
        for (NSString *k in off) [log appendFormat:@" %@ x%lu", k, (unsigned long)[off countForObject:k]];
        [log appendString:off.count ? @"\n" : @" none\n"];
    }
}

/// NO: cancelled.
+ (BOOL)run:(NSURL *)url name:(NSString *)name input:(MLDictionaryFeatureProvider *)in tiles:(int)total log:(NSMutableString *)log API_AVAILABLE(ios(16.0)) {
    struct Unit { const char *name; MLComputeUnits u; int tiles; };
    const Unit units[] = {{"Neural Engine", MLComputeUnitsCPUAndNeuralEngine, kMaxTiles},
                          {"GPU", MLComputeUnitsCPUAndGPU, 8}};
    std::vector<float> ref;
    for (const Unit &u : units) {
        @autoreleasepool {
            if (g_cancel.load()) return NO;
            NSError *err = nil;
            if (!begin_step([NSString stringWithFormat:@"%@ on the %s", name, u.name], log)) continue;
            MLModelConfiguration *c = [[MLModelConfiguration alloc] init];
            c.computeUnits = u.u;
            CFTimeInterval t = CACurrentMediaTime();
            MLModel *m = [MLModel modelWithContentsOfURL:url configuration:c error:&err];
            const double load = CACurrentMediaTime() - t;
            t = CACurrentMediaTime();
            MLMultiArray *o = [[m predictionFromFeatures:in error:&err] featureValueForName:@"image"].multiArrayValue;
            const double first = CACurrentMediaTime() - t;
            if (!o) {
                [log appendFormat:@"%s: failed: %@\n", u.name, err];
                end_step(log);
                continue;
            }
            const std::vector<float> got = read_picture(o);
            [log appendFormat:@"%s: loading %.0f ms, first tile %.0f ms", u.name, load * 1000.0, first * 1000.0];
            save_log(log);
            std::vector<double> ms;
            t = CACurrentMediaTime();
            for (int i = 0; i < u.tiles; ++i) {
                @autoreleasepool {
                    if (g_cancel.load()) return NO;
                    const CFTimeInterval a = CACurrentMediaTime();
                    if (![m predictionFromFeatures:in error:nil]) break;
                    ms.push_back((CACurrentMediaTime() - a) * 1000.0);
                }
            }
            const double all = CACurrentMediaTime() - t;
            if (ms.size() != (size_t)u.tiles) {
                [log appendString:@"; a later tile FAILED\n"];
                end_step(log);
                continue;
            }
            std::sort(ms.begin(), ms.end());
            [log appendFormat:@"; per tile %.1f ms (middle), %.1f (slowest) -> %.2f s for all %d tiles (projected)\n", ms[ms.size() / 2], ms.back(),
                              all / u.tiles * total, total];
            if (!ref.empty() && ref.size() == got.size()) {
                float e = 0;
                double sum = 0;
                for (size_t i = 0; i < ref.size(); ++i) {
                    const float d = std::fabs(got[i] - ref[i]);
                    if (!(d <= e)) e = d;   // a NaN sticks out too
                    sum += d;
                }
                [log appendFormat:@"    difference from the Neural Engine's picture: average %.5f, largest %.4f\n", sum / ref.size(), e];
            }
            if (ref.empty()) ref = got;
            end_step(log);
        }
    }
    return YES;
}

@end
