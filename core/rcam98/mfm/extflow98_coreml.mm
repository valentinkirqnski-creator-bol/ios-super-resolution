// extflow98_coreml.mm - Core ML runner of the External Flow Model (extflow98.h): loads a compiled model folder
// (.mlmodelc) the user copied into the app's Documents and evaluates one tile per call. Written without a Core ML runtime
// to test against on the PC (the tiling / planes / texture code around it is PC-tested, extflow98.cpp).
#import <CoreML/CoreML.h>
#import <Foundation/Foundation.h>

#include "extflow98.h"

#include <cstring>

namespace mfm98 {
namespace {

// float <-> IEEE half (round to nearest even), portable (no __fp16 / _Float16)
uint16_t f2h(float f) {
    uint32_t x;
    std::memcpy(&x, &f, 4);
    const uint32_t sign = (x >> 16) & 0x8000u;
    const uint32_t ax = x & 0x7fffffffu;
    if (ax >= 0x7f800000u) return (uint16_t)(sign | 0x7c00u | (ax > 0x7f800000u ? 0x200u : 0));   // inf / nan
    if (ax >= 0x477ff000u) return (uint16_t)(sign | 0x7c00u);                                     // overflow -> inf
    if (ax < 0x38800000u) {   // subnormal half (or zero)
        if (ax < 0x33000000u) return (uint16_t)sign;
        const uint32_t e = ax >> 23, m = (ax & 0x7fffffu) | 0x800000u;
        const uint32_t shift = 126 - e;   // 14 + (113 - e)
        uint32_t h = m >> shift;
        const uint32_t rem = m & ((1u << shift) - 1), half = 1u << (shift - 1);
        if (rem > half || (rem == half && (h & 1u))) ++h;
        return (uint16_t)(sign | h);
    }
    uint32_t h = ((ax - 0x38000000u) >> 13);
    const uint32_t rem = ax & 0x1fffu;
    if (rem > 0x1000u || (rem == 0x1000u && (h & 1u))) ++h;
    return (uint16_t)(sign | h);
}
float h2f(uint16_t h) {
    const uint32_t sign = (uint32_t)(h & 0x8000u) << 16;
    uint32_t e = (h >> 10) & 0x1fu, m = h & 0x3ffu, x;
    if (e == 0) {
        if (m == 0) x = sign;
        else {
            e = 113;
            while (!(m & 0x400u)) { m <<= 1; --e; }
            x = sign | (e << 23) | ((m & 0x3ffu) << 13);
        }
    } else if (e == 31) x = sign | 0x7f800000u | (m << 13);
    else x = sign | ((e + 112) << 23) | (m << 13);
    float f;
    std::memcpy(&f, &x, 4);
    return f;
}

std::string ns2s(NSString *s) { return s ? std::string(s.UTF8String) : std::string(); }

bool shape_is(MLMultiArrayConstraint *c, int ch, int n, std::string *got) {
    NSArray<NSNumber *> *sh = c.shape;
    std::string g = "[";
    for (NSUInteger i = 0; i < sh.count; ++i) g += (i ? ", " : "") + std::to_string(sh[i].longValue);
    *got = g + "]";
    return sh.count == 5 && sh[0].longValue == 1 && sh[1].longValue == 1 && sh[2].longValue == ch && sh[3].longValue == n &&
           sh[4].longValue == n;
}

class CoreMLFlowRunner98 final : public FlowTileRunner98 {
public:
    bool load(const std::string &path, std::string *why) {
        @autoreleasepool {
            NSURL *url = [NSURL fileURLWithPath:[NSString stringWithUTF8String:path.c_str()] isDirectory:YES];
            MLModelConfiguration *cfg = [[MLModelConfiguration alloc] init];
            cfg.computeUnits = MLComputeUnitsAll;
            NSError *err = nil;
            MLModel *m = [MLModel modelWithContentsOfURL:url configuration:cfg error:&err];
            if (!m) { *why = "cannot load the model: " + ns2s(err.localizedDescription); return false; }
            NSDictionary<NSString *, MLFeatureDescription *> *in = m.modelDescription.inputDescriptionsByName;
            NSDictionary<NSString *, MLFeatureDescription *> *out = m.modelDescription.outputDescriptionsByName;
            MLFeatureDescription *a = in[@"image_base"], *b = in[@"image"], *o = out[@"offsets"];
            if (!a || !b || !o || a.type != MLFeatureTypeMultiArray || b.type != MLFeatureTypeMultiArray || o.type != MLFeatureTypeMultiArray) {
                *why = "the model needs multi-array inputs \"image_base\" and \"image\" and a multi-array output \"offsets\"";
                return false;
            }
            MLMultiArrayConstraint *ca = a.multiArrayConstraint, *cb = b.multiArrayConstraint, *co = o.multiArrayConstraint;
            NSArray<NSNumber *> *sa = ca.shape;
            if (sa.count != 5) { *why = "input \"image_base\" is not 5-D"; return false; }
            T_ = (int)sa[3].longValue;
            NSArray<NSNumber *> *so = co.shape;
            if (so.count != 5) { *why = "output \"offsets\" is not 5-D"; return false; }
            C_ = (int)so[3].longValue;
            std::string g;
            if (!shape_is(ca, 4, T_, &g)) { *why = "input \"image_base\" shape " + g + " (needs [1, 1, 4, T, T])"; return false; }
            if (!shape_is(cb, 4, T_, &g)) { *why = "input \"image\" shape " + g + " (needs [1, 1, 4, T, T])"; return false; }
            if (!shape_is(co, 2, C_, &g)) { *why = "output \"offsets\" shape " + g + " (needs [1, 1, 2, C, C])"; return false; }
            if (C_ <= 0 || T_ < C_ || (T_ - C_) % 2) { *why = "tile sizes T " + std::to_string(T_) + ", C " + std::to_string(C_); return false; }
            in_half_ = false;
            if (@available(iOS 16.0, macOS 13.0, *)) in_half_ = ca.dataType == MLMultiArrayDataTypeFloat16;
            model_ = m;
            return true;
        }
    }
    int in_size() const override { return T_; }
    int out_size() const override { return C_; }
    bool run(const float *image_base, const float *image, float *offsets, std::string *why) override {
        @autoreleasepool {
            NSError *err = nil;
            MLMultiArray *a = make(image_base, &err), *b = a ? make(image, &err) : nil;
            if (!a || !b) { *why = "input array: " + ns2s(err.localizedDescription); return false; }
            MLDictionaryFeatureProvider *fp =
                [[MLDictionaryFeatureProvider alloc] initWithDictionary:@{@"image_base": a, @"image": b} error:&err];
            if (!fp) { *why = "inputs: " + ns2s(err.localizedDescription); return false; }
            id<MLFeatureProvider> r = [model_ predictionFromFeatures:fp error:&err];
            if (!r) { *why = "prediction failed: " + ns2s(err.localizedDescription); return false; }
            MLMultiArray *o = [r featureValueForName:@"offsets"].multiArrayValue;
            if (!o || o.shape.count != 5 || o.strides.count != 5 || o.shape[2].longValue != 2 || o.shape[3].longValue != C_ ||
                o.shape[4].longValue != C_) {
                *why = "output \"offsets\" missing or of another shape";
                return false;
            }
            const long s2 = o.strides[2].longValue, s3 = o.strides[3].longValue, s4 = o.strides[4].longValue;
            const MLMultiArrayDataType dt = o.dataType;
            const void *p = o.dataPointer;
            for (int c = 0; c < 2; ++c)
                for (int y = 0; y < C_; ++y)
                    for (int x = 0; x < C_; ++x) {
                        const long i = c * s2 + y * s3 + x * s4;
                        float v;
                        if (dt == MLMultiArrayDataTypeFloat32) v = ((const float *)p)[i];
                        else if (dt == MLMultiArrayDataTypeDouble) v = (float)((const double *)p)[i];
                        else if ((int)dt == (0x10000 | 16)) v = h2f(((const uint16_t *)p)[i]);   // MLMultiArrayDataTypeFloat16
                        else { *why = "output \"offsets\" has an unsupported data type"; return false; }
                        offsets[((size_t)c * C_ + y) * C_ + x] = v;
                    }
            return true;
        }
    }

private:
    MLMultiArray *make(const float *src, NSError **err) {
        NSArray<NSNumber *> *shape = @[@1, @1, @4, @(T_), @(T_)];
        MLMultiArray *m = nil;
        if (in_half_) {
            if (@available(iOS 16.0, macOS 13.0, *)) m = [[MLMultiArray alloc] initWithShape:shape dataType:MLMultiArrayDataTypeFloat16 error:err];
        } else {
            m = [[MLMultiArray alloc] initWithShape:shape dataType:MLMultiArrayDataTypeFloat32 error:err];
        }
        if (!m || m.strides.count != 5) return nil;
        const long s2 = m.strides[2].longValue, s3 = m.strides[3].longValue, s4 = m.strides[4].longValue;
        void *p = m.dataPointer;
        for (int c = 0; c < 4; ++c)
            for (int y = 0; y < T_; ++y)
                for (int x = 0; x < T_; ++x) {
                    const float v = src[((size_t)c * T_ + y) * T_ + x];
                    const long i = c * s2 + y * s3 + x * s4;
                    if (in_half_) ((uint16_t *)p)[i] = f2h(v);
                    else ((float *)p)[i] = v;
                }
        return m;
    }
    MLModel *model_ = nil;
    int T_ = 0, C_ = 0;
    bool in_half_ = false;
};

}  // namespace

std::shared_ptr<FlowTileRunner98> make_coreml_flow_runner98(const std::string &mlmodelc_path, std::string *why) {
    auto r = std::make_shared<CoreMLFlowRunner98>();
    std::string e;
    if (!r->load(mlmodelc_path, &e)) {
        if (why) *why = e;
        return nullptr;
    }
    return r;
}

}  // namespace mfm98
