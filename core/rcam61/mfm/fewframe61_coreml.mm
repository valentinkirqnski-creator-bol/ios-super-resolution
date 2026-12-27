// fewframe61_coreml.mm - the Few-Frame Clean-Up network (fewframe61.h) through Core ML, on the Neural Engine. Each lane has
// its own copy of the loaded model. In, out and weights are 16-bit floats: the output is a small correction that is added
// to the full-precision image.
#import <CoreML/CoreML.h>
#import <Foundation/Foundation.h>

#include "fewframe61.h"

#include <cmath>
#include <cstdint>

namespace mfm61 {
namespace {

constexpr int N = FewFrameNet61::kTile, kLanes = 2;

class API_AVAILABLE(ios(16.0)) CoreMLNet : public FewFrameNet61 {
public:
    int lanes() const override { return kLanes; }

    bool load(const std::string &path, std::string *why) {
        @autoreleasepool {
            NSError *err = nil;
            // the file is compiled here, not by Xcode; Core ML wants the .mlmodel ending
            NSString *tmp = [NSTemporaryDirectory() stringByAppendingPathComponent:[NSUUID.UUID.UUIDString stringByAppendingString:@".mlmodel"]];
            bool ok = false;
            if ([NSFileManager.defaultManager copyItemAtPath:@(path.c_str()) toPath:tmp error:&err]) {
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
                NSURL *url = [MLModel compileModelAtURL:[NSURL fileURLWithPath:tmp] error:&err];
#pragma clang diagnostic pop
                [NSFileManager.defaultManager removeItemAtPath:tmp error:nil];
                if (url) {
                    MLModelConfiguration *c = [[MLModelConfiguration alloc] init];
                    c.computeUnits = MLComputeUnitsCPUAndNeuralEngine;
                    ok = true;
                    for (int k = 0; k < kLanes && ok; ++k) {
                        model_[k] = [MLModel modelWithContentsOfURL:url configuration:c error:&err];
                        in_[k] = [[MLMultiArray alloc] initWithShape:@[ @1, @(kIn), @(N), @(N) ] dataType:MLMultiArrayDataTypeFloat16 error:&err];
                        if (in_[k]) feed_[k] = [[MLDictionaryFeatureProvider alloc] initWithDictionary:@{ @"cells" : [MLFeatureValue featureValueWithMultiArray:in_[k]] } error:&err];
                        ok = model_[k] && feed_[k];
                    }
                    [NSFileManager.defaultManager removeItemAtURL:url error:nil];
                }
            }
            if (!ok && why) *why = err.localizedDescription ? std::string(err.localizedDescription.UTF8String) : std::string("cannot load the network");
            return ok;
        }
    }

    bool run(int lane, const float *in, float *change) override {
        @autoreleasepool {
            __fp16 *p = (__fp16 *)in_[lane].dataPointer;
            const long sc = in_[lane].strides[1].longValue, sy = in_[lane].strides[2].longValue;
            if (in_[lane].strides[3].longValue != 1) return false;
            for (int c = 0; c < kIn; ++c)
                for (int y = 0; y < N; ++y) {
                    __fp16 *q = p + c * sc + y * sy;
                    const float *f = in + ((size_t)c * N + y) * N;
                    for (int x = 0; x < N; ++x) q[x] = (__fp16)f[x];
                }
            id<MLFeatureProvider> out = [model_[lane] predictionFromFeatures:feed_[lane] error:nil];
            MLMultiArray *a = [out featureValueForName:@"change"].multiArrayValue;
            if (!a || a.dataType != MLMultiArrayDataTypeFloat16 || a.shape.count != 4 || a.shape[1].intValue != kChange || a.shape[2].intValue != N ||
                a.shape[3].intValue != N || a.strides[3].longValue != 1)
                return false;
            const __fp16 *r = (const __fp16 *)a.dataPointer;
            const long oc = a.strides[1].longValue, oy = a.strides[2].longValue;
            for (int c = 0; c < kChange; ++c)
                for (int y = 0; y < N; ++y) {
                    const __fp16 *q = r + c * oc + y * oy;
                    float *f = change + ((size_t)c * N + y) * N;
                    for (int x = 0; x < N; ++x) f[x] = (float)q[x];
                }
            return true;
        }
    }

private:
    MLModel *model_[kLanes];
    MLMultiArray *in_[kLanes];
    MLDictionaryFeatureProvider *feed_[kLanes];
};

}  // namespace

std::unique_ptr<FewFrameNet61> make_few_frame_net(const std::string &path, std::string *why) {
    if (@available(iOS 16.0, *)) {
        std::unique_ptr<CoreMLNet> n(new CoreMLNet());
        if (n->load(path, why)) return n;
        return nullptr;
    }
    if (why) *why = "needs iOS 16";
    return nullptr;
}

}  // namespace mfm61
