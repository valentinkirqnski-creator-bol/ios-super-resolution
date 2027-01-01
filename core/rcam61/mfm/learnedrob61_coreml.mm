// learnedrob61_coreml.mm - the Learned Robustness network (learnedrob61.h) through Core ML, on the Neural Engine. In, out and
// weights are 16-bit floats.
#import <CoreML/CoreML.h>
#import <Foundation/Foundation.h>

#include "learnedrob61.h"

namespace mfm61 {
namespace {

constexpr int N = LearnedNet61::kTile, M = LearnedNet61::kOut;

class API_AVAILABLE(ios(16.0)) CoreMLNet : public LearnedNet61 {
public:
    bool load(const std::string &path, std::string *why) {
        @autoreleasepool {
            NSError *err = nil;
            // the file is compiled here, not by Xcode; Core ML wants the .mlmodel ending
            NSString *tmp = [NSTemporaryDirectory() stringByAppendingPathComponent:[NSUUID.UUID.UUIDString stringByAppendingString:@".mlmodel"]];
            if ([NSFileManager.defaultManager copyItemAtPath:@(path.c_str()) toPath:tmp error:&err]) {
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
                NSURL *url = [MLModel compileModelAtURL:[NSURL fileURLWithPath:tmp] error:&err];
#pragma clang diagnostic pop
                [NSFileManager.defaultManager removeItemAtPath:tmp error:nil];
                if (url) {
                    MLModelConfiguration *c = [[MLModelConfiguration alloc] init];
                    c.computeUnits = MLComputeUnitsCPUAndNeuralEngine;
                    model_ = [MLModel modelWithContentsOfURL:url configuration:c error:&err];
                    [NSFileManager.defaultManager removeItemAtURL:url error:nil];
                }
            }
            if (!model_ && why) *why = err.localizedDescription ? std::string(err.localizedDescription.UTF8String) : std::string("cannot load the network");
            return model_ != nil;
        }
    }

    bool run(const uint16_t *in, float *weight) override {
        @autoreleasepool {
            // the device buffer itself: no copy here
            MLMultiArray *x = [[MLMultiArray alloc] initWithDataPointer:(void *)in
                                                                  shape:@[ @1, @(kIn), @(N), @(N) ]
                                                               dataType:MLMultiArrayDataTypeFloat16
                                                                strides:@[ @(kIn * N * N), @(N * N), @(N), @1 ]
                                                            deallocator:nil
                                                                  error:nil];
            if (!x) return false;
            MLDictionaryFeatureProvider *f = [[MLDictionaryFeatureProvider alloc]
                initWithDictionary:@{ @"features" : [MLFeatureValue featureValueWithMultiArray:x] } error:nil];
            if (!f) return false;
            id<MLFeatureProvider> out = [model_ predictionFromFeatures:f error:nil];
            MLMultiArray *a = [out featureValueForName:@"weight"].multiArrayValue;
            if (!a || a.dataType != MLMultiArrayDataTypeFloat16 || a.shape.count != 4 || a.shape[2].intValue != M || a.shape[3].intValue != M ||
                a.strides[3].longValue != 1)
                return false;
            const __fp16 *r = (const __fp16 *)a.dataPointer;
            const long sy = a.strides[2].longValue;
            for (int y = 0; y < M; ++y)
                for (int q = 0; q < M; ++q) weight[(size_t)y * M + q] = (float)r[y * sy + q];
            return true;
        }
    }

private:
    MLModel *model_ = nil;
};

}  // namespace

std::unique_ptr<LearnedNet61> make_learned_net(const std::string &path, std::string *why) {
    if (@available(iOS 16.0, *)) {
        std::unique_ptr<CoreMLNet> n(new CoreMLNet());
        if (n->load(path, why)) return n;
        return nullptr;
    }
    if (why) *why = "needs iOS 16";
    return nullptr;
}

}  // namespace mfm61
