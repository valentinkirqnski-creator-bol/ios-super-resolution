// learned_rob_coreml.mm - see learned_rob_coreml.h
#include "learned_rob_coreml.h"
#include "learned_rob.h"

#include <cstring>
#include <memory>
#include <mutex>
#include <vector>

#ifdef __APPLE__
#import <Accelerate/Accelerate.h>
#import <CoreML/CoreML.h>
#import <Foundation/Foundation.h>

namespace learned_rob {
namespace {

constexpr int kH = kTileH, kW = kTileW;

struct Model {
    std::mutex mu;   // one prediction at a time (the input buffers are reused)
    MLModel *model = nil;
    MLMultiArray *base = nil, *image = nil, *off = nil, *dummy = nil;
};

std::string ns(NSError *e) { return e ? std::string(e.localizedDescription.UTF8String ?: "unknown error") : "unknown error"; }

bool shape_is(MLFeatureDescription *d, NSArray<NSNumber *> *want) {
    if (!d || d.type != MLFeatureTypeMultiArray || !d.multiArrayConstraint) return false;
    NSArray<NSNumber *> *s = d.multiArrayConstraint.shape;
    if (s.count != want.count) return false;
    for (NSUInteger i = 0; i < s.count; ++i)
        if (s[i].integerValue != want[i].integerValue) return false;
    return true;
}

// planar float [ch][kH][kW] -> the 1 x 1 x ch x kH x kW array (Float16 or Float32, any strides)
API_AVAILABLE(ios(16.0)) bool fill(MLMultiArray *a, const float *src, int ch) {
    if (a.shape.count != 5 || a.strides.count != 5) return false;
    const NSInteger sc = a.strides[2].integerValue, sy = a.strides[3].integerValue, sx = a.strides[4].integerValue;
    const bool f16 = a.dataType == MLMultiArrayDataTypeFloat16;
    if (!f16 && a.dataType != MLMultiArrayDataTypeFloat32) return false;
    __block bool ok = false;
    [a getMutableBytesWithHandler:^(void *ptr, NSInteger len, NSArray<NSNumber *> *strides) {
        (void)strides;
        const NSInteger need = ((NSInteger)(ch - 1) * sc + (NSInteger)(kH - 1) * sy + (NSInteger)(kW - 1) * sx + 1) *
                               (f16 ? 2 : 4);
        if (len < need) return;
        for (int c = 0; c < ch; ++c)
            for (int y = 0; y < kH; ++y) {
                const float *s = src + ((size_t)c * kH + y) * kW;
                if (f16) {
                    uint16_t *d = (uint16_t *)ptr + c * sc + y * sy;
                    if (sx == 1) {
                        vImage_Buffer in = {(void *)s, 1, (vImagePixelCount)kW, (size_t)kW * 4};
                        vImage_Buffer out = {d, 1, (vImagePixelCount)kW, (size_t)kW * 2};
                        vImageConvert_PlanarFtoPlanar16F(&in, &out, kvImageNoFlags);
                    } else {
                        for (int x = 0; x < kW; ++x) {
                            const _Float16 h = (_Float16)s[x];
                            std::memcpy(d + x * sx, &h, 2);
                        }
                    }
                } else {
                    float *d = (float *)ptr + c * sc + y * sy;
                    for (int x = 0; x < kW; ++x) d[x * sx] = s[x];
                }
            }
        ok = true;
    }];
    return ok;
}

// the 1 x 1 x 4 x kH x kW output -> planar float [4][kH][kW]
API_AVAILABLE(ios(16.0)) bool read_out(MLMultiArray *a, float *dst) {
    if (a.shape.count != 5 || a.strides.count != 5 || a.shape[2].integerValue != 4 || a.shape[3].integerValue != kH ||
        a.shape[4].integerValue != kW)
        return false;
    const NSInteger sc = a.strides[2].integerValue, sy = a.strides[3].integerValue, sx = a.strides[4].integerValue;
    const bool f16 = a.dataType == MLMultiArrayDataTypeFloat16;
    if (!f16 && a.dataType != MLMultiArrayDataTypeFloat32) return false;
    __block bool ok = false;
    [a getBytesWithHandler:^(const void *ptr, NSInteger len) {
        const NSInteger need = (3 * sc + (NSInteger)(kH - 1) * sy + (NSInteger)(kW - 1) * sx + 1) * (f16 ? 2 : 4);
        if (len < need) return;
        for (int c = 0; c < 4; ++c)
            for (int y = 0; y < kH; ++y) {
                float *d = dst + ((size_t)c * kH + y) * kW;
                if (f16) {
                    const uint16_t *s = (const uint16_t *)ptr + c * sc + y * sy;
                    if (sx == 1) {
                        vImage_Buffer in = {(void *)s, 1, (vImagePixelCount)kW, (size_t)kW * 2};
                        vImage_Buffer out = {d, 1, (vImagePixelCount)kW, (size_t)kW * 4};
                        vImageConvert_Planar16FtoPlanarF(&in, &out, kvImageNoFlags);
                    } else {
                        for (int x = 0; x < kW; ++x) {
                            _Float16 h;
                            std::memcpy(&h, s + x * sx, 2);
                            d[x] = (float)h;
                        }
                    }
                } else {
                    const float *s = (const float *)ptr + c * sc + y * sy;
                    for (int x = 0; x < kW; ++x) d[x] = s[x * sx];
                }
            }
        ok = true;
    }];
    return ok;
}

}  // namespace

bool coreml_install(const std::string &dir, std::string *why) {
    auto fail = [&](const std::string &m) {
        set_runner(nullptr);
        if (why) *why = m;
        return false;
    };
    if (@available(iOS 16.0, *)) {
        auto M = std::make_shared<Model>();
        @autoreleasepool {
            NSURL *url = [NSURL fileURLWithPath:[NSString stringWithUTF8String:dir.c_str()] isDirectory:YES];
            MLModelConfiguration *conf = [[MLModelConfiguration alloc] init];
            conf.computeUnits = MLComputeUnitsAll;
            NSError *err = nil;
            M->model = [MLModel modelWithContentsOfURL:url configuration:conf error:&err];
            if (!M->model) return fail("cannot load the model (" + ns(err) + ")");
            NSDictionary<NSString *, MLFeatureDescription *> *in = M->model.modelDescription.inputDescriptionsByName;
            NSDictionary<NSString *, MLFeatureDescription *> *out = M->model.modelDescription.outputDescriptionsByName;
            NSArray<NSNumber *> *s4 = @[ @1, @1, @4, @(kH), @(kW) ], *s2 = @[ @1, @1, @2, @(kH), @(kW) ];
            if (in.count != 4 || !shape_is(in[@"image_base"], s4) || !shape_is(in[@"image"], s4) ||
                !shape_is(in[@"offsets"], s2) || !shape_is(in[@"dummy"], @[ @1, @1 ]) || !shape_is(out[@"weights"], s4))
                return fail("not the expected model (inputs image_base / image / offsets / dummy, output weights)");
            auto make = [&](MLFeatureDescription *d) -> MLMultiArray * {
                if (@available(iOS 16.0, *)) {
                    NSError *e = nil;
                    const MLMultiArrayDataType t = d.multiArrayConstraint.dataType == MLMultiArrayDataTypeFloat32
                                                       ? MLMultiArrayDataTypeFloat32
                                                       : MLMultiArrayDataTypeFloat16;
                    return [[MLMultiArray alloc] initWithShape:d.multiArrayConstraint.shape dataType:t error:&e];
                }
                return nil;
            };
            M->base = make(in[@"image_base"]);
            M->image = make(in[@"image"]);
            M->off = make(in[@"offsets"]);
            M->dummy = make(in[@"dummy"]);
            if (!M->base || !M->image || !M->off || !M->dummy) return fail("cannot allocate the model's inputs");
            [M->dummy setObject:@0 forKeyedSubscript:@[ @0, @0 ]];
        }
        set_runner([M](const float *base, const float *image, const float *off, float *dst, std::string *w) -> bool {
            std::lock_guard<std::mutex> lk(M->mu);
            if (@available(iOS 16.0, *)) {
                @autoreleasepool {
                    if (!fill(M->base, base, 4) || !fill(M->image, image, 4) || !fill(M->off, off, 2)) {
                        if (w) *w = "cannot fill the model's inputs";
                        return false;
                    }
                    NSError *err = nil;
                    MLDictionaryFeatureProvider *fp = [[MLDictionaryFeatureProvider alloc]
                        initWithDictionary:@{
                            @"image_base" : [MLFeatureValue featureValueWithMultiArray:M->base],
                            @"image" : [MLFeatureValue featureValueWithMultiArray:M->image],
                            @"offsets" : [MLFeatureValue featureValueWithMultiArray:M->off],
                            @"dummy" : [MLFeatureValue featureValueWithMultiArray:M->dummy]
                        }
                                     error:&err];
                    if (!fp) {
                        if (w) *w = "model inputs: " + ns(err);
                        return false;
                    }
                    id<MLFeatureProvider> res = [M->model predictionFromFeatures:fp error:&err];
                    if (!res) {
                        if (w) *w = "model prediction failed (" + ns(err) + ")";
                        return false;
                    }
                    MLMultiArray *o = [res featureValueForName:@"weights"].multiArrayValue;
                    if (!o || !read_out(o, dst)) {
                        if (w) *w = "unexpected model output";
                        return false;
                    }
                }
                return true;
            }
            if (w) *w = "needs iOS 16 or later";
            return false;
        });
        return true;
    }
    return fail("needs iOS 16 or later");
}

void coreml_uninstall() { set_runner(nullptr); }

}  // namespace learned_rob

#else

namespace learned_rob {
bool coreml_install(const std::string &, std::string *why) {
    if (why) *why = "Core ML is not available on this platform";
    return false;
}
void coreml_uninstall() { set_runner(nullptr); }
}  // namespace learned_rob

#endif
